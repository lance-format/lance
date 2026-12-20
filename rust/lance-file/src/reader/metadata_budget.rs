// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::mem::size_of;

use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_core::{Error, Result, datatypes::Field};
use lance_encoding::{
    decoder::{ColumnInfo, PageInfo},
    format::{metadata, pb21},
};
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};

use crate::format::{pb, pbfile};

/// Inspect the flat field roster without materializing protobuf types. Only
/// the scalar/list schema used by inverted indexes is sized by this path.
pub(super) fn index_schema_workspace(wire: &[u8]) -> Result<u64> {
    let mut fields = 0u64;
    let mut entries = 0u64;
    let mut ext_entries = 0u64;
    let mut raw_metadata_value_bytes = 0u64;
    visit_bytes(wire, |tag, schema| {
        if tag != 1 {
            return Ok(());
        }
        visit_bytes(schema, |tag, bytes| {
            match tag {
                1 => {
                    fields += 1;
                    visit_bytes(bytes, |tag, value| {
                        match tag {
                            5 if !is_index_logical_type(value) => {
                                return Err(Error::backpressure(
                                    "cannot size the index schema's field type",
                                ));
                            }
                            8 => {
                                return Err(Error::backpressure(
                                    "cannot size a deprecated dictionary field",
                                ));
                            }
                            9 => {
                                if std::str::from_utf8(value).is_err() {
                                    return Err(Error::corrupt_file_named(
                                        "file descriptor",
                                        "non-UTF-8 field extension_name",
                                    ));
                                }
                                if !value.is_empty() {
                                    entries += 1;
                                    ext_entries += 1;
                                }
                            }
                            10 => {
                                entries += 1;
                                check_metadata_entry(value, &mut raw_metadata_value_bytes)?;
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                }
                5 => {
                    entries += 1;
                    check_metadata_entry(bytes, &mut raw_metadata_value_bytes)?;
                }
                _ => {}
            }
            Ok(())
        })
    })?;

    // The Prost field Vec can hold both capacities during growth. Six slots
    // per field include the minimum Vec capacity for short messages.
    let protobuf_per_field = 6 * size_of::<pb::Field>() as u64;
    // The Lance field arena, Option slots, child/root vectors, and index
    // vectors can coexist. Child/root Vec allocations can use four slots per
    // element when reserved from empty. Include traversal and child rosters
    // and two field copies when constructing the reader's base projection.
    #[allow(clippy::manual_bits)]
    let arena_per_field = (7 * size_of::<Field>()
        + size_of::<Option<Field>>()
        + size_of::<Vec<usize>>()
        + 8 * size_of::<usize>()) as u64;
    // Hash table growth can hold old and new bucket arrays at once. Each
    // nonempty table has overhead for its minimum bucket array and control
    // group. Field IDs use one index and metadata uses two maps during
    // conversion from Prost to the Lance schema.
    let bytes_per_field = protobuf_per_field
        + arena_per_field
        + hash_slots::<(i32, Option<usize>)>()
        + hash_slots::<(u32, u32)>();
    let bytes_per_entry = hash_slots::<(String, Vec<u8>)>() + 2 * hash_slots::<(String, String)>();
    // Strings and byte vectors have room for growth during wire parsing and
    // for copies during schema construction. Map keys and `extension_name` are
    // UTF-8 strings; arbitrary metadata value bytes convert with
    // `String::from_utf8_lossy`, where each invalid byte can expand to a
    // 3-byte U+FFFD sequence across temporary and owned schema/projection maps.
    let strings = (wire.len() as u64).checked_mul(6);
    let ext_key_bytes = ext_entries.checked_mul((ARROW_EXT_NAME_KEY.len() as u64) * 8);
    let lossy_metadata_expansion = raw_metadata_value_bytes.checked_mul(16);
    [
        fields.checked_mul(bytes_per_field),
        entries.checked_mul(bytes_per_entry),
        strings,
        ext_key_bytes,
        lossy_metadata_expansion,
    ]
    .into_iter()
    .try_fold(size_of::<pb::FileDescriptor>() as u64, |total, bytes| {
        total.checked_add(bytes?)
    })
    .ok_or_else(|| Error::backpressure("index schema allocation bound overflow"))
}

fn hash_slots<T>() -> u64 {
    12 * (size_of::<T>() + 1) as u64 + 64
}

/// Size the decoded protobuf and normalized reader descriptors for one v2.2
/// index column. This does not size page payload decoding.
pub(super) fn index_column_workspace(wire: &[u8]) -> Result<u64> {
    let mut pages = 0u64;
    let mut codecs = 0u64;
    visit_bytes(wire, |tag, value| match tag {
        // Index columns use the ordinary Values column encoding.
        1 => visit_direct(value, b"/lance.encodings.ColumnEncoding", |value| {
            visit_bytes(value, |tag, _| {
                if tag != 1 {
                    return Err(unsupported_column());
                }
                Ok(())
            })
        }),
        2 => {
            pages += 1;
            visit_bytes(value, |tag, field| {
                if tag == 4 {
                    visit_direct(field, b"/lance.encodings21.PageLayout", |page| {
                        visit_bytes(page, |tag, layout| {
                            let codec_tags = match tag {
                                1 => 1..=4,
                                2 => 7..=8,
                                3 => 7..=7,
                                _ => return Err(unsupported_column()),
                            };
                            visit_bytes(layout, |tag, codec| {
                                if codec_tags.contains(&tag) {
                                    count_codec_nodes(codec, 32, &mut codecs)?;
                                }
                                Ok(())
                            })
                        })
                    })?;
                }
                Ok(())
            })
        }
        _ => Ok(()),
    })?;

    // A repeated value consumes at least one wire byte. Reserve Vec growth
    // for the wire offset/size/level arrays and both the Vec and Arc slice
    // holding the normalized offset-size pairs. Include copies of bytes
    // fields in the Prost encoding and normalized layout.
    let bytes_per_wire = (6 * size_of::<u64>() + 2 * size_of::<(u64, u64)>() + 4) as u64;
    // The raw Page Vec is live during normalized PageInfo construction and
    // during the conversion of the PageInfo Vec into an Arc slice.
    let bytes_per_page = (6 * size_of::<pbfile::column_metadata::Page>()
        + 7 * size_of::<PageInfo>()
        + size_of::<metadata::PageLayout>()
        + 2 * size_of::<usize>()) as u64;
    [
        (wire.len() as u64).checked_mul(bytes_per_wire),
        pages.checked_mul(bytes_per_page),
        Some(codecs),
    ]
    .into_iter()
    .try_fold(
        (6 * size_of::<pbfile::ColumnMetadata>()
            + size_of::<ColumnInfo>()
            + 10 * size_of::<usize>()) as u64,
        |total, bytes| total.checked_add(bytes?),
    )
    .ok_or_else(|| Error::backpressure("index column metadata allocation bound overflow"))
}

fn unsupported_column() -> Error {
    Error::backpressure("cannot size the index column's metadata layout")
}

fn visit_direct(
    wire: &[u8],
    type_name: &[u8],
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    visit_bytes(wire, |tag, direct| {
        if tag != 2 {
            return Err(unsupported_column());
        }
        visit_bytes(direct, |tag, any| {
            if tag == 1 {
                visit_bytes(any, |tag, value| match tag {
                    1 if !value.ends_with(type_name) => Err(unsupported_column()),
                    2 => visit(value),
                    _ => Ok(()),
                })?;
            }
            Ok(())
        })
    })
}

fn count_codec_nodes(wire: &[u8], depth: usize, bytes: &mut u64) -> Result<()> {
    if depth == 0 {
        return Err(unsupported_column());
    }
    // During normalization, the source and destination codec can coexist.
    add_codec_bytes::<pb21::CompressiveEncoding, metadata::CompressiveEncoding>(bytes)?;
    visit_bytes(wire, |tag, body| {
        // This is the stable 2.2 grammar for scalar and binary values.
        // The table locates nested CompressiveEncoding fields within each
        // selected compression. Fixed-size lists and packed structs are
        // outside the index reader's admitted layout.
        let children = match tag {
            1 | 3 | 5 => return Ok(()),
            2 => {
                add_codec_bytes::<pb21::Variable, metadata::Variable>(bytes)?;
                1..=1
            }
            4 => {
                add_codec_bytes::<pb21::OutOfLineBitpacking, metadata::OutOfLineBitpacking>(bytes)?;
                3..=3
            }
            6 => {
                add_codec_bytes::<pb21::Fsst, metadata::Fsst>(bytes)?;
                2..=2
            }
            7 => {
                add_codec_bytes::<pb21::Dictionary, metadata::Dictionary>(bytes)?;
                1..=2
            }
            8 => {
                add_codec_bytes::<pb21::Rle, metadata::Rle>(bytes)?;
                1..=2
            }
            9 => {
                add_codec_bytes::<pb21::ByteStreamSplit, metadata::ByteStreamSplit>(bytes)?;
                1..=1
            }
            10 => {
                add_codec_bytes::<pb21::General, metadata::General>(bytes)?;
                3..=3
            }
            _ => return Err(unsupported_column()),
        };
        visit_bytes(body, |tag, codec| {
            if children.contains(&tag) {
                count_codec_nodes(codec, depth - 1, bytes)?;
            }
            Ok(())
        })
    })
}

fn add_codec_bytes<Wire, Normalized>(bytes: &mut u64) -> Result<()> {
    *bytes = bytes
        .checked_add((size_of::<Wire>() + size_of::<Normalized>()) as u64)
        .ok_or_else(|| Error::backpressure("index codec metadata allocation bound overflow"))?;
    Ok(())
}

fn is_index_logical_type(bytes: &[u8]) -> bool {
    matches!(
        bytes,
        b"bool"
            | b"int8"
            | b"uint8"
            | b"int16"
            | b"uint16"
            | b"int32"
            | b"uint32"
            | b"int64"
            | b"uint64"
            | b"float"
            | b"double"
            | b"string"
            | b"large_string"
            | b"binary"
            | b"large_binary"
            | b"list"
            | b"large_list"
    )
}

fn check_metadata_entry(bytes: &[u8], raw_value_bytes: &mut u64) -> Result<()> {
    visit_bytes(bytes, |tag, value| {
        match tag {
            1 if std::str::from_utf8(value).is_err() => {
                return Err(Error::corrupt_file_named(
                    "file descriptor",
                    "non-UTF-8 schema metadata key",
                ));
            }
            2 => {
                *raw_value_bytes = raw_value_bytes
                    .checked_add(value.len() as u64)
                    .ok_or_else(|| Error::backpressure("index schema allocation bound overflow"))?;
            }
            _ => {}
        }
        Ok(())
    })
}

fn visit_bytes(mut wire: &[u8], mut visit: impl FnMut(u32, &[u8]) -> Result<()>) -> Result<()> {
    while !wire.is_empty() {
        let (tag, kind) = decode_key(&mut wire)?;
        if kind == WireType::LengthDelimited {
            let size = decode_varint(&mut wire)?;
            if size > wire.len() as u64 {
                return Err(Error::corrupt_file_named(
                    "file descriptor",
                    "short protobuf field",
                ));
            }
            let (field, rest) = wire.split_at(size as usize);
            visit(tag, field)?;
            wire = rest;
        } else {
            skip_field(kind, tag, &mut wire, DecodeContext::default())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use prost::Message;

    use super::*;

    fn descriptor(logical_type: &str, metadata: Vec<u8>) -> Vec<u8> {
        pb::FileDescriptor {
            schema: Some(pb::Schema {
                fields: vec![
                    pb::Field {
                        id: 0,
                        parent_id: -1,
                        name: "postings".to_owned(),
                        logical_type: "list".to_owned(),
                        ..Default::default()
                    },
                    pb::Field {
                        id: 1,
                        parent_id: 0,
                        name: "item".to_owned(),
                        logical_type: logical_type.to_owned(),
                        ..Default::default()
                    },
                ],
                metadata: HashMap::from([("index_version".to_owned(), metadata)]),
            }),
            length: 16,
        }
        .encode_to_vec()
    }

    #[test]
    fn bounds_the_schema_of_a_list_posting_column() {
        let bytes = descriptor("large_binary", b"3".to_vec());
        let required = index_schema_workspace(&bytes).unwrap();
        assert!(required > 2 * size_of::<pb::Field>() as u64 + bytes.len() as u64);
        let longer = descriptor("large_binary", vec![b'a'; 256]);
        assert!(index_schema_workspace(&longer).unwrap() > required + 255);
    }

    #[test]
    fn refuses_schema_conversions_with_unbounded_layouts() {
        let unsupported = descriptor("dict:string:int32:false", b"3".to_vec());
        assert!(
            index_schema_workspace(&unsupported)
                .unwrap_err()
                .is_backpressure()
        );
        let deprecated_dict = pb::FileDescriptor {
            schema: Some(pb::Schema {
                fields: vec![pb::Field {
                    id: 0,
                    parent_id: -1,
                    name: "legacy".to_owned(),
                    logical_type: "string".to_owned(),
                    dictionary: Some(pb::Dictionary {
                        offset: 0,
                        length: 8,
                    }),
                    ..Default::default()
                }],
                metadata: HashMap::new(),
            }),
            length: 4,
        }
        .encode_to_vec();
        assert!(
            index_schema_workspace(&deprecated_dict)
                .unwrap_err()
                .is_backpressure()
        );
    }

    #[test]
    fn bounds_non_utf8_metadata_values_and_extension_name_fields() {
        let ascii = descriptor("large_binary", vec![b'a'; 64]);
        let non_utf8 = pb::FileDescriptor {
            schema: Some(pb::Schema {
                fields: vec![
                    pb::Field {
                        id: 0,
                        parent_id: -1,
                        name: "postings".to_owned(),
                        logical_type: "list".to_owned(),
                        extension_name: "lance.test.postings".to_owned(),
                        metadata: HashMap::from([("raw_field_meta".to_owned(), vec![0xff, 0xfe])]),
                        ..Default::default()
                    },
                    pb::Field {
                        id: 1,
                        parent_id: 0,
                        name: "item".to_owned(),
                        logical_type: "large_binary".to_owned(),
                        ..Default::default()
                    },
                ],
                metadata: HashMap::from([("index_version".to_owned(), vec![0xff; 64])]),
            }),
            length: 16,
        }
        .encode_to_vec();
        let ascii_bound = index_schema_workspace(&ascii).unwrap();
        let non_utf8_bound = index_schema_workspace(&non_utf8).unwrap();
        // Worst-case U+FFFD replacement (3x) plus synthesized ARROW:extension:name entry.
        assert!(non_utf8_bound > ascii_bound + 64 * 12 + ARROW_EXT_NAME_KEY.len() as u64);

        // Invalid UTF-8 in a metadata map key (tag 1 of Schema.metadata tag 5) is corrupt wire input.
        let bad_entry = [0x0au8, 0x02, 0xff, 0xfe, 0x12, 0x01, b'v'];
        let mut bad_schema = Vec::new();
        bad_schema.extend_from_slice(&[0x2a, bad_entry.len() as u8]);
        bad_schema.extend_from_slice(&bad_entry);
        let mut bad_descriptor = Vec::new();
        bad_descriptor.extend_from_slice(&[0x0a, bad_schema.len() as u8]);
        bad_descriptor.extend_from_slice(&bad_schema);
        assert!(matches!(
            index_schema_workspace(&bad_descriptor).unwrap_err(),
            Error::CorruptFile { .. }
        ));
    }

    fn direct<M: Message + prost::Name>(message: &M) -> pbfile::Encoding {
        let any = prost_types::Any::from_msg(message).unwrap();
        pbfile::Encoding {
            location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                encoding: any.encode_to_vec(),
            })),
        }
    }

    #[test]
    fn sizes_stable_inline_page_metadata() {
        use lance_encoding::format::pb as pbenc;

        let mut column = pbfile::ColumnMetadata {
            encoding: Some(direct(&pbenc::ColumnEncoding {
                column_encoding: Some(pbenc::column_encoding::ColumnEncoding::Values(())),
            })),
            pages: vec![pbfile::column_metadata::Page {
                encoding: Some(direct(&pb21::PageLayout {
                    layout: Some(pb21::page_layout::Layout::ConstantLayout(
                        pb21::ConstantLayout {
                            inline_value: Some(1u32.to_le_bytes().to_vec().into()),
                            ..Default::default()
                        },
                    )),
                })),
                length: 16,
                ..Default::default()
            }],
            ..Default::default()
        };
        let single_page = index_column_workspace(&column.encode_to_vec()).unwrap();
        column.pages.push(column.pages[0].clone());
        let two_pages = index_column_workspace(&column.encode_to_vec()).unwrap();
        assert!(two_pages >= single_page + size_of::<PageInfo>() as u64);

        column.pages[0].encoding = Some(direct(&pb21::PageLayout {
            layout: Some(pb21::page_layout::Layout::BlobLayout(Box::default())),
        }));
        assert!(
            index_column_workspace(&column.encode_to_vec())
                .unwrap_err()
                .is_backpressure()
        );
    }
}
