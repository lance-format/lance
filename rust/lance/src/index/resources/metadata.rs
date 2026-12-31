// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Wire preflight for publication metadata.
//!
//! The file scheduler charges raw bytes independently of decoding. Preflight
//! traverses borrowed wire slices under a fixed 64 KiB allowance. It checks
//! Roaring bitmap framing before decoding can allocate descriptor, offset, or
//! run tables. Known message nesting is fixed, and skipped protobuf groups
//! have a depth limit.
//!
//! The structural allowance covers protobuf and native descriptors, primitive
//! repeated fields, map entries, and copied text. Ordinary values allow 32
//! live copies and a factor of two for capacity growth. Map sizing allows for
//! sparse tables and simultaneous old and new allocations during a resize.
//! Fragments, schema descriptors, opaque index details, bitmaps, and transaction
//! bodies other than `CreateIndex` use the conservative encoded-size allowance.
//! Preflight takes the smaller of the structural and full-message allowances,
//! each of which has a 1 MiB floor.
//!
//! `rust/lance/tests/resource_test/metadata_allocations.rs` measures catalog
//! decoding, conversion, and eight native catalog copies independently of
//! preflight. The tests in this module exercise malformed wire framing.

use std::mem::size_of;

use lance_core::{Error, Result};
use lance_table::{
    format::{IndexFile, IndexMetadata, Manifest, pb},
    transaction::Transaction,
};
use prost::encoding::{
    DecodeContext, WireType, check_wire_type, decode_key, decode_varint, skip_field,
};

// Keep the prior bookkeeping/invalid-header floor and opaque expansion bound.
const FLOOR: usize = 1024 * 1024;
// Simultaneously retained ordinary representations; see the copy audit.
const COPIES: usize = 32;
// Vector/string growth and temporary old/new allocations during resizing.
const CAPACITY: usize = 2;
const OPAQUE_EXPANSION: usize = 2048;
// Match prost's default bound, independently of feature unification enabling
// its no-recursion-limit option. Unknown groups must not grow our stack.
const MAX_GROUP_DEPTH: usize = 100;

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    IndexSection,
    Manifest,
    Transaction,
}

#[derive(Clone, Copy)]
enum Message {
    Catalog,
    Index,
    File,
    Any,
    Manifest,
    Transaction,
    CreateIndex,
    Map,
}

enum Role {
    Message(Message),
    Literal,
    Bitmap,
    Opaque,
    Integers,
    Ignore,
}

#[derive(Default)]
struct Charges {
    ordinary: usize,
    opaque: usize,
}

impl Charges {
    fn ordinary(&mut self, bytes: usize) -> Result<()> {
        self.ordinary = self.ordinary.checked_add(bytes).ok_or_else(overflow)?;
        Ok(())
    }

    fn literal(&mut self, bytes: usize) -> Result<()> {
        self.ordinary(bytes.checked_mul(COPIES * CAPACITY).ok_or_else(overflow)?)
    }

    fn opaque(&mut self, bytes: usize) -> Result<()> {
        self.opaque = self.opaque.checked_add(bytes).ok_or_else(overflow)?;
        Ok(())
    }

    fn record(&mut self, message: Message) -> Result<()> {
        let bytes = match message {
            Message::Catalog => size_of::<pb::IndexSection>() + size_of::<Vec<IndexMetadata>>(),
            Message::Index => size_of::<pb::IndexMetadata>() + size_of::<IndexMetadata>(),
            Message::File => size_of::<pb::IndexFile>() + size_of::<IndexFile>(),
            Message::Any => 2 * size_of::<prost_types::Any>() + 2 * size_of::<usize>(),
            Message::Manifest => size_of::<pb::Manifest>() + size_of::<Manifest>(),
            Message::Transaction => size_of::<pb::Transaction>() + size_of::<Transaction>(),
            Message::CreateIndex => {
                size_of::<pb::transaction::CreateIndex>() + 2 * size_of::<Vec<IndexMetadata>>()
            }
            // Eight slots per entry cover minimum hash-table capacity, growth,
            // control bytes and old/new tables during a rehash (including maps
            // with only one entry). Both protobuf and native headers are charged.
            Message::Map => 8 * (4 * size_of::<String>() + 2 * size_of::<usize>()),
        };
        self.literal(bytes)
    }

    fn finish(self, encoded: usize) -> Result<usize> {
        let structural = self
            .opaque
            .checked_mul(OPAQUE_EXPANSION)
            .and_then(|bytes| bytes.checked_add(self.ordinary))
            .and_then(|bytes| bytes.checked_add(FLOOR))
            .ok_or_else(overflow)?;
        // The unchanged legacy envelope is also a bound. Keeping the smaller
        // proven bound avoids new refusals for dense/duplicate map encodings.
        Ok(structural.min(legacy(encoded)?))
    }
}

fn overflow() -> Error {
    Error::invalid_input("index metadata sizing overflow")
}

/// Unchanged envelope for bodies whose expanding representation stays opaque.
pub(super) fn legacy(bytes: usize) -> Result<usize> {
    bytes
        .checked_mul(OPAQUE_EXPANSION)
        .and_then(|bytes| bytes.checked_add(FLOOR))
        .ok_or_else(overflow)
}

/// Compute the complete allowance before prost or conversion allocates.
pub(super) fn estimate(kind: Kind, bytes: &[u8]) -> Result<usize> {
    let message = match kind {
        Kind::IndexSection => Message::Catalog,
        Kind::Manifest => Message::Manifest,
        Kind::Transaction => Message::Transaction,
    };
    let mut charges = Charges::default();
    walk(message, bytes, &mut charges, true)?;
    charges.finish(bytes.len())
}

// Keep this table in sync with the length-delimited fields in table.proto and
// transaction.proto. A newly added known field needs a role before bounded
// publication can decode it; Ignore is only safe for fields prost also skips.
fn role(message: Message, tag: u32) -> Role {
    match message {
        Message::Catalog => match tag {
            1 => Role::Message(Message::Index),
            _ => Role::Ignore,
        },
        Message::Index => match tag {
            1 | 3 => Role::Literal, // UUID's fixed fields; name.
            2 | 11 => Role::Integers,
            5 => Role::Bitmap,
            6 => Role::Message(Message::Any),
            10 => Role::Message(Message::File),
            13 => Role::Message(Message::Map),
            14 => Role::Opaque,
            _ => Role::Ignore,
        },
        Message::File => match tag {
            1 => Role::Literal,
            _ => Role::Ignore,
        },
        Message::Any => match tag {
            1 => Role::Literal,
            2 => Role::Opaque,
            _ => Role::Ignore,
        },
        Message::Manifest => match tag {
            8 | 12 | 20 => Role::Literal, // tag, transaction filename, branch.
            16 | 19 => Role::Message(Message::Map), // config, table metadata.
            1 | 2 | 5 | 7 | 13 | 15 | 18 | 22 | 25 | 27 => Role::Opaque,
            _ => Role::Ignore,
        },
        Message::Transaction => match tag {
            2 | 3 => Role::Literal, // UUID and tag.
            4 => Role::Message(Message::Map),
            103 => Role::Message(Message::CreateIndex),
            100..=116 => Role::Opaque,
            _ => Role::Ignore,
        },
        Message::CreateIndex => match tag {
            1 | 2 => Role::Message(Message::Index),
            _ => Role::Ignore,
        },
        Message::Map => match tag {
            1 | 2 => Role::Literal,
            _ => Role::Ignore,
        },
    }
}

struct Field<'a> {
    tag: u32,
    wire: WireType,
    bytes: &'a [u8],
    encoded: usize,
}

fn skip(wire: WireType, tag: u32, input: &mut &[u8]) -> Result<()> {
    if wire != WireType::StartGroup {
        skip_field(wire, tag, input, DecodeContext::default())?;
        return Ok(());
    }
    let mut tags = [0; MAX_GROUP_DEPTH];
    tags[0] = tag;
    let mut depth = 1;
    while depth != 0 {
        let (tag, wire) = decode_key(input)?;
        match wire {
            WireType::StartGroup => {
                if depth == MAX_GROUP_DEPTH {
                    return Err(Error::io("index metadata protobuf recursion limit reached"));
                }
                tags[depth] = tag;
                depth += 1;
            }
            WireType::EndGroup => {
                if tags[depth - 1] != tag {
                    return Err(Error::io(
                        "index metadata protobuf unexpected end group tag",
                    ));
                }
                depth -= 1;
            }
            // Scalar skipping cannot recurse. Length-delimited contents remain
            // opaque, matching protobuf's handling of unknown fields.
            _ => skip_field(wire, tag, input, DecodeContext::default())?,
        }
    }
    Ok(())
}

fn next<'a>(input: &mut &'a [u8]) -> Result<Field<'a>> {
    let original = *input;
    let (tag, wire) = decode_key(input)?;
    let bytes = if wire == WireType::LengthDelimited {
        let length = usize::try_from(decode_varint(input)?).map_err(|_| overflow())?;
        if length > input.len() {
            return Err(Error::io("index metadata protobuf buffer underflow"));
        }
        let (bytes, rest) = input.split_at(length);
        *input = rest;
        bytes
    } else {
        let value = *input;
        skip(wire, tag, input)?;
        &value[..value.len() - input.len()]
    };
    Ok(Field {
        tag,
        wire,
        bytes,
        encoded: original.len() - input.len(),
    })
}

fn walk(message: Message, mut input: &[u8], charges: &mut Charges, validate: bool) -> Result<()> {
    charges.record(message)?;
    let mut bitmap = None;
    let mut last_operation = None;
    let mut create_tail = &input[..0];
    while !input.is_empty() {
        let start = input;
        let field = next(&mut input)?;
        if matches!(message, Message::Transaction) && (100..=116).contains(&field.tag) {
            if field.tag == 103 && last_operation != Some(103) {
                create_tail = start;
            }
            last_operation = Some(field.tag);
        }
        match role(message, field.tag) {
            Role::Ignore => {}
            Role::Integers => {
                let mut values = field.bytes;
                if field.wire == WireType::Varint {
                    decode_varint(&mut values)?;
                    charges.ordinary(COPIES * 8 * size_of::<u64>())?;
                } else {
                    check_wire_type(WireType::LengthDelimited, field.wire)?;
                    while !values.is_empty() {
                        decode_varint(&mut values)?;
                        // Covers copied primitive vectors, covering-field
                        // validation sets and contextual error formatting.
                        charges.ordinary(COPIES * 8 * size_of::<u64>())?;
                    }
                }
            }
            Role::Message(child) => {
                check_wire_type(WireType::LengthDelimited, field.wire)?;
                // Oneof operations may be overwritten later. Size every wire
                // occurrence, but validate bitmaps only in the surviving arm.
                let validate_child = validate && !matches!(message, Message::Transaction);
                walk(child, field.bytes, charges, validate_child)?;
            }
            Role::Literal => {
                check_wire_type(WireType::LengthDelimited, field.wire)?;
                charges.literal(field.bytes.len())?;
            }
            Role::Bitmap => {
                check_wire_type(WireType::LengthDelimited, field.wire)?;
                charges.opaque(field.bytes.len())?;
                bitmap = Some(field.bytes);
            }
            Role::Opaque => {
                check_wire_type(WireType::LengthDelimited, field.wire)?;
                let bytes = if matches!(message, Message::Any) {
                    field.bytes.len()
                } else {
                    field.encoded
                };
                charges.opaque(bytes)?;
            }
        }
    }
    if validate {
        if let Some(bitmap) = bitmap.filter(|bytes| !bytes.is_empty()) {
            validate_bitmap(bitmap)?;
        }
        if matches!(message, Message::Transaction) && last_operation == Some(103) {
            while !create_tail.is_empty() {
                let field = next(&mut create_tail)?;
                if field.tag == 103 {
                    walk(
                        Message::CreateIndex,
                        field.bytes,
                        &mut Charges::default(),
                        true,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn bitmap_take<'a>(input: &mut &'a [u8], bytes: usize) -> std::io::Result<&'a [u8]> {
    if bytes > input.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "truncated index fragment bitmap",
        ));
    }
    let (value, rest) = input.split_at(bytes);
    *input = rest;
    Ok(value)
}

/// Validate framing before roaring allocates descriptor/offset/run tables.
/// Match its accepted cookies and ignored offsets/trailing bytes; leave value
/// ordering and cardinality validation to its existing checked decoder.
fn validate_bitmap(mut input: &[u8]) -> std::io::Result<()> {
    let cookie = u32::from_le_bytes(
        bitmap_take(&mut input, 4)?
            .try_into()
            .map_err(|_| std::io::Error::other("invalid bitmap cookie"))?,
    );
    let runs = cookie as u16 == 12347;
    let count = if cookie == 12346 {
        u32::from_le_bytes(
            bitmap_take(&mut input, 4)?
                .try_into()
                .map_err(|_| std::io::Error::other("invalid bitmap count"))?,
        ) as usize
    } else if runs {
        ((cookie >> 16) + 1) as usize
    } else {
        return Err(std::io::Error::other("unknown cookie value"));
    };
    if count > 65536 {
        return Err(std::io::Error::other("size is greater than supported"));
    }
    let run_flags = if runs {
        bitmap_take(&mut input, count.div_ceil(8))?
    } else {
        &[]
    };
    let descriptions = bitmap_take(&mut input, count * 4)?;
    if !runs || count >= 4 {
        bitmap_take(&mut input, count * 4)?;
    }
    for index in 0..count {
        let cardinality = usize::from(u16::from_le_bytes([
            descriptions[index * 4 + 2],
            descriptions[index * 4 + 3],
        ])) + 1;
        let run = runs && run_flags[index / 8] & (1 << (index % 8)) != 0;
        let bytes = if run {
            let count = u16::from_le_bytes(
                bitmap_take(&mut input, 2)?
                    .try_into()
                    .map_err(|_| std::io::Error::other("invalid bitmap run count"))?,
            );
            if count == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "run container with zero runs",
                ));
            }
            usize::from(count) * 4
        } else if cardinality <= 4096 {
            cardinality * 2
        } else {
            8192
        };
        bitmap_take(&mut input, bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message as _;
    use roaring::RoaringBitmap;
    use rstest::rstest;

    fn field(tag: u32, value: &[u8]) -> Vec<u8> {
        let mut result = Vec::new();
        prost::encoding::encode_key(tag, WireType::LengthDelimited, &mut result);
        prost::encoding::encode_varint(value.len() as u64, &mut result);
        result.extend_from_slice(value);
        result
    }

    fn assert_io(error: Error, context: &str) {
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains(context), "{error}");
    }

    #[rstest]
    #[case::catalog(Kind::IndexSection)]
    #[case::manifest(Kind::Manifest)]
    #[case::transaction(Kind::Transaction)]
    fn ordinary_and_opaque_bounds(#[case] kind: Kind) {
        let literal = vec![b'x'; 128 << 10];
        let bytes = match kind {
            Kind::IndexSection => field(1, &field(3, &literal)),
            Kind::Manifest => field(16, &field(2, &literal)),
            Kind::Transaction => field(4, &field(2, &literal)),
        };
        let bound = estimate(kind, &bytes).unwrap();
        assert!(bound < 10 << 20, "{bound}");
        assert!(legacy(bytes.len()).unwrap() > 256 << 20);
    }

    #[rstest]
    #[case::sparse(false, false)]
    #[case::runs(true, false)]
    #[case::dense(false, true)]
    fn bitmap_framing(#[case] optimize: bool, #[case] dense: bool) {
        let mut bitmap: RoaringBitmap = if dense {
            (0..65536).collect()
        } else {
            [1, 65536, 131072].into_iter().collect()
        };
        if optimize {
            bitmap = (0..65536).collect();
            bitmap.optimize();
        }
        let mut bytes = Vec::new();
        bitmap.serialize_into(&mut bytes).unwrap();
        validate_bitmap(&bytes).unwrap();
        for length in 0..bytes.len() {
            let error = validate_bitmap(&bytes[..length]).unwrap_err();
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::UnexpectedEof,
                "length={length}"
            );
            assert!(
                error
                    .to_string()
                    .contains("truncated index fragment bitmap")
            );
        }
        bytes.extend_from_slice(&[0, 1, 2]);
        validate_bitmap(&bytes).unwrap();
        assert_eq!(
            RoaringBitmap::deserialize_from(bytes.as_slice()).unwrap(),
            bitmap
        );
    }

    #[test]
    fn duplicates_and_unknown_fields_preserve_protobuf_behavior() {
        let mut bitmap = Vec::new();
        RoaringBitmap::new().serialize_into(&mut bitmap).unwrap();
        let mut index = field(5, &[1, 2]);
        index.extend(field(5, &bitmap));
        estimate(Kind::IndexSection, &field(1, &index)).unwrap();
        index.extend(field(5, &[1, 2]));
        assert_io(
            estimate(Kind::IndexSection, &field(1, &index)).unwrap_err(),
            "truncated index fragment bitmap",
        );
        let create = field(103, &field(1, &index));
        let mut transaction = create.clone();
        transaction.extend(field(100, &[]));
        estimate(Kind::Transaction, &transaction).unwrap();
        transaction.extend(create);
        assert_io(
            estimate(Kind::Transaction, &transaction).unwrap_err(),
            "truncated index fragment bitmap",
        );
        let mut unknown = field(999, &[0xff; 8]);
        prost::encoding::encode_key(998, WireType::StartGroup, &mut unknown);
        unknown.extend(field(1, b"ignored"));
        prost::encoding::encode_key(998, WireType::EndGroup, &mut unknown);
        estimate(Kind::IndexSection, &unknown).unwrap();
        pb::IndexSection::decode(unknown.as_slice()).unwrap();
        unknown.pop();
        assert_io(
            estimate(Kind::IndexSection, &unknown).unwrap_err(),
            "decode Protobuf",
        );
    }

    #[test]
    fn packed_unpacked_and_overflow() {
        let packed = field(1, &field(2, &[1, 2, 3]));
        let unpacked = field(1, &[16, 1, 16, 2, 16, 3]);
        let mut packed_charge = Charges::default();
        let mut unpacked_charge = Charges::default();
        walk(Message::Catalog, &packed, &mut packed_charge, true).unwrap();
        walk(Message::Catalog, &unpacked, &mut unpacked_charge, true).unwrap();
        assert_eq!(packed_charge.ordinary, unpacked_charge.ordinary);
        assert_io(
            estimate(Kind::IndexSection, &[10, 255]).unwrap_err(),
            "decode Protobuf",
        );
        assert_io(
            estimate(Kind::IndexSection, &[10, 4, 0]).unwrap_err(),
            "protobuf buffer underflow",
        );
        assert_io(
            estimate(Kind::IndexSection, &field(1, &[18, 1, 255])).unwrap_err(),
            "decode Protobuf",
        );
        let mut charges = Charges {
            ordinary: usize::MAX,
            opaque: 0,
        };
        for result in [
            legacy(usize::MAX).map(|_| ()),
            charges.ordinary(1),
            charges.literal(usize::MAX),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("index metadata sizing overflow"));
        }
    }

    #[test]
    fn audited_protobuf_schema() {
        // Exhaustive patterns force an accounting review when fields are added.
        let pb::IndexSection { indices: _ } = pb::IndexSection::default();
        let pb::IndexMetadata {
            uuid: _,
            fields: _,
            name: _,
            dataset_version: _,
            fragment_bitmap: _,
            index_details: _,
            index_version: _,
            created_at: _,
            base_id: _,
            files: _,
            covering_fields: _,
            clustering_id: _,
            metadata: _,
            local_fragment_aliases: _,
            index_feature_flags: _,
            minor_version: _,
        } = pb::IndexMetadata::default();
        let pb::IndexFile {
            path: _,
            size_bytes: _,
            file_metadata_size_bytes: _,
        } = pb::IndexFile::default();
        let pb::Manifest {
            fields: _,
            fragments: _,
            fragment_tree: _,
            version: _,
            version_aux_data: _,
            schema_metadata: _,
            index_section: _,
            timestamp: _,
            tag: _,
            reader_feature_flags: _,
            writer_feature_flags: _,
            max_fragment_id: _,
            transaction_file: _,
            writer_version: _,
            next_row_id: _,
            data_format: _,
            config: _,
            base_paths: _,
            table_metadata: _,
            branch: _,
            transaction_section_deprecated: _,
            transaction_section: _,
            max_allocated_field_id: _,
            clustering: _,
            max_clustering_id: _,
            table_uuid: _,
        } = pb::Manifest::default();
        let pb::Transaction {
            read_version: _,
            uuid: _,
            tag: _,
            transaction_properties: _,
            operation: _,
        } = pb::Transaction::default();
        let pb::transaction::CreateIndex {
            new_indices: _,
            removed_indices: _,
        } = pb::transaction::CreateIndex::default();
        fn operation_tag(operation: pb::transaction::Operation) -> u32 {
            use pb::transaction::Operation;
            match operation {
                Operation::Append(_) => 100,
                Operation::Delete(_) => 101,
                Operation::Overwrite(_) => 102,
                Operation::CreateIndex(_) => 103,
                Operation::Rewrite(_) => 104,
                Operation::Merge(_) => 105,
                Operation::Restore(_) => 106,
                Operation::ReserveFragments(_) => 107,
                Operation::Update(_) => 108,
                Operation::Project(_) => 109,
                Operation::UpdateConfig(_) => 110,
                Operation::DataReplacement(_) => 111,
                Operation::UpdateMemWalState(_) => 112,
                Operation::Clone(_) => 113,
                Operation::UpdateBases(_) => 114,
                Operation::DataOverlay(_) => 115,
                Operation::CompositeOperation(_) => 116,
            }
        }
        assert_eq!(
            operation_tag(pb::transaction::Operation::CreateIndex(Default::default())),
            103
        );
    }

    #[rstest]
    #[case::unknown_cookie(vec![0; 8], std::io::ErrorKind::Other, "unknown cookie")]
    #[case::too_many_containers([12346u32.to_le_bytes(), 65537u32.to_le_bytes()].concat(), std::io::ErrorKind::Other, "size is greater")]
    #[case::missing_descriptors([12346u32.to_le_bytes(), 65536u32.to_le_bytes()].concat(), std::io::ErrorKind::UnexpectedEof, "truncated index fragment bitmap")]
    #[case::empty_run(vec![59, 48, 0, 0, 1, 0, 0, 0, 0, 0, 0], std::io::ErrorKind::InvalidData, "zero runs")]
    fn malformed_bitmap_headers(
        #[case] bytes: Vec<u8>,
        #[case] kind: std::io::ErrorKind,
        #[case] context: &str,
    ) {
        let error = validate_bitmap(&bytes).unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(error.to_string().contains(context));
    }

    #[test]
    fn unknown_group_nesting_is_bounded() {
        let mut bytes = Vec::new();
        for _ in 0..128 {
            prost::encoding::encode_key(99, WireType::StartGroup, &mut bytes);
        }
        for _ in 0..128 {
            prost::encoding::encode_key(99, WireType::EndGroup, &mut bytes);
        }
        assert_io(
            estimate(Kind::IndexSection, &bytes).unwrap_err(),
            "recursion",
        );
        let mut bytes = Vec::new();
        for (tag, wire) in [
            (99, WireType::StartGroup),
            (98, WireType::StartGroup),
            (99, WireType::EndGroup),
            (98, WireType::EndGroup),
        ] {
            prost::encoding::encode_key(tag, wire, &mut bytes);
        }
        assert_io(
            estimate(Kind::IndexSection, &bytes).unwrap_err(),
            "unexpected end group tag",
        );
    }

    #[test]
    fn opaque_fragment_payload_keeps_legacy_envelope() {
        // Row IDs and overlays are inside this opaque fragment body. Their
        // compressed encodings must not receive the ordinary string discount.
        let bytes = field(2, &[0; 4096]);
        assert_eq!(
            estimate(Kind::Manifest, &bytes).unwrap(),
            legacy(bytes.len()).unwrap()
        );
    }
}
