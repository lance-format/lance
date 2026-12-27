// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading and writing column-group manifest objects (unstable).
//!
//! A group manifest object is framed as
//! `[payload length: u32 LE][canonical payload][position: i64 LE][major: i16 LE][minor: i16 LE][magic: 4]`.
//!
//! The payload is the canonical protobuf encoding of a [`ColumnManifest`]:
//! fields are emitted in ascending field-number order and the entries of every
//! known map field are sorted by their raw bytes. The object path is derived
//! from the raw payload: `_column_manifests/<first two hex digits>/<blake3(payload)>.manifest`.
//! Readers hash the raw payload bytes and check that address before decoding,
//! so a replaced, truncated, or non-canonical object fails closed. Unknown
//! protobuf fields are opaque to the canonical-form check and remain readable
//! (the address still covers their raw bytes); writers only emit payloads that
//! round-trip through decode and canonical re-encoding.

use std::borrow::Cow;

use byteorder::{ByteOrder, LittleEndian};
use futures::TryStreamExt;
use prost::Message;
use prost::encoding::{WireType, decode_varint, encode_key, encode_varint};
use tokio::io::AsyncWriteExt;

use lance_core::{Error, Result};
use lance_io::storage::{Path, Storage, join_relative_path};
use lance_io::traits::{WriteExt, Writer};
use lance_io::utils::{METADATA_READ_CHUNK_SIZE, read_range_in_chunks_u64};

use crate::format::column_manifest::{COLUMN_MANIFESTS_DIR, ColumnManifest};
use crate::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION, pb};

/// Trailer: `[position: i64][major: i16][minor: i16][magic: 4]`.
const TRAILER_LEN: u64 = 16;
/// The u32 little-endian payload length that precedes the payload.
const LENGTH_PREFIX_LEN: u64 = 4;
/// Smallest possible framed object: an empty payload plus its prefix and trailer.
const MIN_OBJECT_LEN: u64 = LENGTH_PREFIX_LEN + TRAILER_LEN;
/// Objects up to this size are fetched in a single range request.
const PREFETCH_LEN: u64 = 64 * 1024;

/// Resolve a dataset-root-relative group manifest path against `base`.
///
/// `Path::join` takes one path part, so joining a slash-separated string would
/// percent-encode the separators. Append the parsed parts instead.
pub fn resolve_column_manifest_path(base: &Path, relative: &str) -> Path {
    join_relative_path(base, relative)
}

// Field numbers of the messages reachable from `ColumnManifest` that contain
// map fields. If a map field is added to one of these messages, it must be
// added here; otherwise the canonical encoding would depend on `HashMap`
// iteration order and the writer's round-trip guard would refuse to write it.
const COLUMN_MANIFEST_FRAGMENTS_TAG: u32 = 3;
const COLUMN_MANIFEST_FIELDS_TAG: u32 = 4;
const COLUMN_MANIFEST_INDICES_TAG: u32 = 5;
const COLUMN_FRAGMENT_FILES_TAG: u32 = 2;
const FILE_FIELD_DICTIONARY_TAG: u32 = 8;
const FILE_FIELD_METADATA_TAG: u32 = 10;
const INDEX_METADATA_UUID_TAG: u32 = 1;
const INDEX_METADATA_DETAILS_TAG: u32 = 6;
const INDEX_METADATA_FILES_TAG: u32 = 10;
const INDEX_METADATA_TAG: u32 = 13;
const INDEX_LOCAL_FRAGMENT_ALIASES_TAG: u32 = 14;
const FILE_FIELD_MAP_TAGS: &[u32] = &[FILE_FIELD_METADATA_TAG];
const INDEX_MAP_TAGS: &[u32] = &[INDEX_METADATA_TAG, INDEX_LOCAL_FRAGMENT_ALIASES_TAG];

/// How to canonicalize the wire payload of one known protobuf message.
struct CanonicalMessageSpec {
    /// Length-delimited fields whose entries are map entries and must be
    /// gathered into one sorted run.
    map_tags: &'static [u32],
    /// Length-delimited fields holding nested messages that are canonicalized
    /// recursively. Fields not listed here are opaque and preserved verbatim.
    nested: &'static [(u32, &'static Self)],
}

static DATA_FILE_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[],
};
static COLUMN_FRAGMENT_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[(COLUMN_FRAGMENT_FILES_TAG, &DATA_FILE_SPEC)],
};
static DICTIONARY_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[],
};
static FILE_FIELD_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: FILE_FIELD_MAP_TAGS,
    nested: &[(FILE_FIELD_DICTIONARY_TAG, &DICTIONARY_SPEC)],
};
static UUID_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[],
};
static ANY_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[],
};
static INDEX_FILE_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[],
};
static INDEX_METADATA_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: INDEX_MAP_TAGS,
    nested: &[
        (INDEX_METADATA_UUID_TAG, &UUID_SPEC),
        (INDEX_METADATA_DETAILS_TAG, &ANY_SPEC),
        (INDEX_METADATA_FILES_TAG, &INDEX_FILE_SPEC),
    ],
};
static COLUMN_MANIFEST_SPEC: CanonicalMessageSpec = CanonicalMessageSpec {
    map_tags: &[],
    nested: &[
        (COLUMN_MANIFEST_FRAGMENTS_TAG, &COLUMN_FRAGMENT_SPEC),
        (COLUMN_MANIFEST_FIELDS_TAG, &FILE_FIELD_SPEC),
        (COLUMN_MANIFEST_INDICES_TAG, &INDEX_METADATA_SPEC),
    ],
};

struct ProtoField<'a> {
    tag: u32,
    wire_type: WireType,
    raw: &'a [u8],
    payload: &'a [u8],
}

fn invalid_group_manifest_wire(message: impl Into<String>) -> Error {
    Error::internal(format!(
        "invalid column-group manifest protobuf: {}",
        message.into()
    ))
}

fn split_proto_fields(bytes: &[u8]) -> Result<Vec<ProtoField<'_>>> {
    let mut fields = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let start = pos;
        let mut key_bytes = &bytes[pos..];
        let key = decode_varint(&mut key_bytes)
            .map_err(|err| invalid_group_manifest_wire(format!("invalid field key: {err}")))?;
        pos = bytes.len() - key_bytes.len();
        let tag = u32::try_from(key >> 3)
            .map_err(|_| invalid_group_manifest_wire("field tag does not fit in u32"))?;
        if tag == 0 {
            return Err(invalid_group_manifest_wire("field tag 0 is invalid"));
        }
        let wire_type = WireType::try_from(key & 0x07)
            .map_err(|_| invalid_group_manifest_wire("invalid wire type"))?;
        let mut payload = &bytes[0..0];

        match wire_type {
            WireType::Varint => {
                let mut value = &bytes[pos..];
                decode_varint(&mut value).map_err(|err| {
                    invalid_group_manifest_wire(format!("invalid varint value: {err}"))
                })?;
                pos = bytes.len() - value.len();
            }
            WireType::SixtyFourBit => {
                pos = pos
                    .checked_add(8)
                    .filter(|end| *end <= bytes.len())
                    .ok_or_else(|| invalid_group_manifest_wire("truncated 64-bit field"))?;
            }
            WireType::LengthDelimited => {
                let mut length_bytes = &bytes[pos..];
                let len = decode_varint(&mut length_bytes).map_err(|err| {
                    invalid_group_manifest_wire(format!("invalid length delimiter: {err}"))
                })?;
                pos = bytes.len() - length_bytes.len();
                let len = usize::try_from(len)
                    .map_err(|_| invalid_group_manifest_wire("length does not fit in usize"))?;
                let end = pos
                    .checked_add(len)
                    .filter(|end| *end <= bytes.len())
                    .ok_or_else(|| {
                        invalid_group_manifest_wire("truncated length-delimited field")
                    })?;
                payload = &bytes[pos..end];
                pos = end;
            }
            WireType::ThirtyTwoBit => {
                pos = pos
                    .checked_add(4)
                    .filter(|end| *end <= bytes.len())
                    .ok_or_else(|| invalid_group_manifest_wire("truncated 32-bit field"))?;
            }
            WireType::StartGroup | WireType::EndGroup => {
                return Err(invalid_group_manifest_wire(
                    "protobuf groups are not supported",
                ));
            }
        }

        fields.push(ProtoField {
            tag,
            wire_type,
            raw: &bytes[start..pos],
            payload,
        });
    }
    Ok(fields)
}

enum CanonicalField<'a> {
    Raw { tag: u32, bytes: Cow<'a, [u8]> },
    Map { tag: u32, entries: Vec<&'a [u8]> },
}

/// Rewrite one known message payload into its canonical wire form.
///
/// Known fields are emitted in ascending field-number order (stable for
/// repeated fields). Runs of every known map field are gathered and their
/// entries sorted by raw bytes, independent of `HashMap` iteration order.
/// Unknown fields pass through verbatim in field-number order, so objects from
/// newer writers stay readable.
fn canonicalize_message(payload: &[u8], spec: &CanonicalMessageSpec) -> Result<Vec<u8>> {
    let fields = split_proto_fields(payload)?;
    let mut items: Vec<CanonicalField<'_>> = Vec::with_capacity(fields.len());
    let mut map_positions: Vec<(u32, usize)> = Vec::with_capacity(spec.map_tags.len());

    for field in fields {
        let is_map =
            field.wire_type == WireType::LengthDelimited && spec.map_tags.contains(&field.tag);
        if is_map {
            if let Some((_, position)) = map_positions
                .iter()
                .find(|&&(tag, _)| tag == field.tag)
                .copied()
            {
                match &mut items[position] {
                    CanonicalField::Map { entries, .. } => entries.push(field.raw),
                    CanonicalField::Raw { .. } => {
                        return Err(invalid_group_manifest_wire(
                            "internal error: map field recorded as a raw field",
                        ));
                    }
                }
            } else {
                map_positions.push((field.tag, items.len()));
                items.push(CanonicalField::Map {
                    tag: field.tag,
                    entries: vec![field.raw],
                });
            }
            continue;
        }

        let nested_spec = if field.wire_type == WireType::LengthDelimited {
            spec.nested
                .iter()
                .find(|(tag, _)| *tag == field.tag)
                .map(|(_, nested)| *nested)
        } else {
            None
        };
        let bytes: Cow<'_, [u8]> = match nested_spec {
            Some(nested_spec) => {
                let nested = canonicalize_message(field.payload, nested_spec)?;
                if nested.as_slice() == field.payload {
                    Cow::Borrowed(field.raw)
                } else {
                    let mut raw =
                        Vec::with_capacity(field.raw.len() - field.payload.len() + nested.len());
                    encode_key(field.tag, WireType::LengthDelimited, &mut raw);
                    encode_varint(nested.len() as u64, &mut raw);
                    raw.extend_from_slice(&nested);
                    Cow::Owned(raw)
                }
            }
            None => Cow::Borrowed(field.raw),
        };
        items.push(CanonicalField::Raw {
            tag: field.tag,
            bytes,
        });
    }

    // Stable sort: repeated fields keep their relative order.
    items.sort_by_key(|item| match item {
        CanonicalField::Raw { tag, .. } | CanonicalField::Map { tag, .. } => *tag,
    });

    let mut out = Vec::with_capacity(payload.len());
    for item in items {
        match item {
            CanonicalField::Raw { bytes, .. } => out.extend_from_slice(&bytes),
            CanonicalField::Map { mut entries, .. } => {
                entries.sort_unstable();
                for entry in entries {
                    out.extend_from_slice(entry);
                }
            }
        }
    }
    Ok(out)
}

/// Canonical wire bytes of a `ColumnManifest` payload.
fn canonicalize_payload(payload: &[u8]) -> Result<Vec<u8>> {
    canonicalize_message(payload, &COLUMN_MANIFEST_SPEC)
}

/// Encode a column-group manifest into its canonical protobuf bytes.
///
/// This is both the payload that is written on disk and the input to the
/// content address. A manifest without any reachable map field keeps the plain
/// prost encoding, so its address is `blake3(prost encoding)`.
fn canonical_column_manifest_bytes(manifest: &pb::ColumnManifest) -> Result<Vec<u8>> {
    canonicalize_payload(&manifest.encode_to_vec())
}

/// Content-addressed object path for a canonical payload.
fn column_manifest_path_for_payload(payload: &[u8]) -> Path {
    let hash = blake3::hash(payload).to_hex().to_string();
    Path::from(format!(
        "{}/{}/{}.manifest",
        COLUMN_MANIFESTS_DIR,
        &hash[..2],
        hash
    ))
}

/// Path of a group manifest relative to the dataset root, derived from the
/// canonical payload so unchanged groups are stable and retries are idempotent.
pub fn column_manifest_path(manifest: &ColumnManifest) -> Result<Path> {
    let proto: pb::ColumnManifest = manifest.into();
    let payload = canonical_column_manifest_bytes(&proto)?;
    Ok(column_manifest_path_for_payload(&payload))
}

/// Verify that a payload written by a group-object writer is stable under
/// decode and canonical re-encoding.
///
/// A writer only publishes payloads whose protobuf round-trip reproduces the
/// exact canonical bytes. This fails closed if a reachable map field is missing
/// from the canonicalization tables or if a payload carries data the in-memory
/// manifest cannot represent (for example unknown fields): such an object could
/// not be rewritten without changing its content address.
fn verify_canonical_payload_roundtrip(payload: &[u8]) -> Result<()> {
    let decoded = pb::ColumnManifest::decode(payload).map_err(|err| {
        Error::internal(format!(
            "canonical column-group manifest payload cannot be decoded: {err}"
        ))
    })?;
    let reencoded = canonical_column_manifest_bytes(&decoded)?;
    if reencoded != payload {
        return Err(Error::internal(
            "column-group manifest payload is not stable under decode and canonical re-encoding",
        ));
    }
    Ok(())
}

/// Write a canonical group manifest under `base` and return its
/// dataset-root-relative content address and object size.
///
/// The written payload is byte-identical to the bytes hashed into the path, and
/// the writer refuses to publish a payload that does not round-trip through
/// decode plus canonical re-encoding.
pub async fn write_column_manifest(
    storage: &Storage,
    base: &Path,
    manifest: &ColumnManifest,
) -> Result<(Path, u64)> {
    manifest.validate()?;
    let proto: pb::ColumnManifest = manifest.into();
    let payload = canonical_column_manifest_bytes(&proto)?;
    verify_canonical_payload_roundtrip(&payload)?;
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        Error::invalid_input(format!(
            "column-group manifest payload is {} bytes, exceeding the u32 framing limit",
            payload.len()
        ))
    })?;

    let path = column_manifest_path_for_payload(&payload);
    let full_path = resolve_column_manifest_path(base, path.as_ref());

    let mut writer = storage.create(&full_path).await?;
    let pos = writer.tell().await?;
    writer.write_all(&payload_len.to_le_bytes()).await?;
    writer.write_all(&payload).await?;
    writer
        .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
        .await?;
    let result = Writer::shutdown(&mut writer).await?;
    Ok((path, result.size as u64))
}

/// Whether `path` ends with `relative` at a path-component boundary.
fn path_matches_content_address(path: &Path, relative: &str) -> bool {
    let full = path.as_ref();
    full == relative
        || full
            .strip_suffix(relative)
            .is_some_and(|prefix| prefix.ends_with('/'))
}

/// Raw canonical payload of a group manifest object.
struct RawColumnManifest {
    payload: Vec<u8>,
}

/// Read and validate the framing of a group manifest object, returning its raw
/// payload without decoding it.
///
/// `known_size` is the expected object size (`manifest_size` from the root
/// reference). When present it must match the object exactly; it is never used
/// merely as a hint, because the reference records the content-addressed
/// object's length.
async fn read_raw_column_manifest(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<RawColumnManifest> {
    let actual_size = storage.stat(path).await?.size;
    if let Some(expected) = known_size
        && actual_size != expected
    {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "column manifest object is {actual_size} bytes but the root reference records {expected} bytes"
            ),
        ));
    }
    if actual_size < MIN_OBJECT_LEN {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "column manifest is {actual_size} bytes, smaller than its length prefix and trailer"
            ),
        ));
    }

    let prefetch_len = actual_size.min(PREFETCH_LEN);
    let prefetch_start = actual_size - prefetch_len;
    let prefetch = storage
        .read_range(path, prefetch_start..actual_size)
        .await?;
    if prefetch.len() as u64 != prefetch_len {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "column manifest tail read returned {} bytes, expected {prefetch_len}",
                prefetch.len()
            ),
        ));
    }
    if !prefetch.ends_with(MAGIC) {
        return Err(Error::corrupt_file(
            path.clone(),
            "column manifest magic number does not match".to_string(),
        ));
    }
    // Trailer: [position: i64][major: i16][minor: i16][magic: 4]. Group objects
    // start with the payload length prefix at offset 0, so the recorded payload
    // position must be zero.
    let trailer = &prefetch[prefetch.len() - TRAILER_LEN as usize..];
    let payload_pos = LittleEndian::read_i64(&trailer[..8]);
    if payload_pos != 0 {
        return Err(Error::corrupt_file(
            path.clone(),
            format!("column manifest payload offset must be 0, found {payload_pos}"),
        ));
    }

    let payload_len = if prefetch_start == 0 {
        LittleEndian::read_u32(&prefetch[..LENGTH_PREFIX_LEN as usize]) as u64
    } else {
        let length = storage.read_range(path, 0..LENGTH_PREFIX_LEN).await?;
        if length.len() as u64 != LENGTH_PREFIX_LEN {
            return Err(Error::corrupt_file(
                path.clone(),
                format!(
                    "column manifest length prefix read returned {} bytes, expected {LENGTH_PREFIX_LEN}",
                    length.len()
                ),
            ));
        }
        LittleEndian::read_u32(&length) as u64
    };
    let framed_len = LENGTH_PREFIX_LEN
        .checked_add(payload_len)
        .and_then(|len| len.checked_add(TRAILER_LEN))
        .ok_or_else(|| {
            Error::corrupt_file(
                path.clone(),
                format!("column manifest payload length {payload_len} overflows"),
            )
        })?;
    if framed_len != actual_size {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "column manifest payload length {payload_len} implies {framed_len} bytes, but the object is {actual_size} bytes"
            ),
        ));
    }
    if payload_len == 0 {
        return Err(Error::corrupt_file(
            path.clone(),
            "column manifest payload is empty".to_string(),
        ));
    }

    let payload_start = LENGTH_PREFIX_LEN;
    let payload_end = LENGTH_PREFIX_LEN + payload_len;
    let payload = if prefetch_start <= payload_start {
        // The whole payload is already in the prefetched tail.
        let start = (payload_start - prefetch_start) as usize;
        let end = (payload_end - prefetch_start) as usize;
        prefetch.slice(start..end).to_vec()
    } else {
        // Large object: fetch the payload in bounded concurrent chunks.
        let payload_capacity = usize::try_from(payload_len).map_err(|_| {
            Error::corrupt_file(
                path.clone(),
                format!("column manifest payload length {payload_len} does not fit in memory"),
            )
        })?;
        let reader = storage.open_with_size_u64(path, actual_size).await?;
        let mut chunks = read_range_in_chunks_u64(
            reader.as_ref(),
            payload_start..payload_end,
            METADATA_READ_CHUNK_SIZE,
        );
        let mut payload = Vec::with_capacity(payload_capacity);
        while let Some(chunk) = chunks.try_next().await? {
            payload.extend_from_slice(&chunk);
        }
        if payload.len() as u64 != payload_len {
            return Err(Error::corrupt_file(
                path.clone(),
                format!(
                    "column manifest payload read returned {} bytes, expected {payload_len}",
                    payload.len()
                ),
            ));
        }
        payload
    };
    Ok(RawColumnManifest { payload })
}

/// Verify the canonical-form invariants and decode a raw payload.
///
/// The content address must already have been checked against the raw bytes:
/// this function verifies that the payload is canonical (ascending field
/// numbers, sorted maps, unknown fields left opaque) and then decodes it.
fn decode_canonical_column_manifest(path: &Path, payload: &[u8]) -> Result<ColumnManifest> {
    let canonical = canonicalize_payload(payload).map_err(|err| {
        Error::corrupt_file(
            path.clone(),
            format!("column manifest payload is not valid protobuf: {err}"),
        )
    })?;
    if canonical != payload {
        return Err(Error::corrupt_file(
            path.clone(),
            "column manifest payload is not canonical: expected ascending field numbers and sorted map entries",
        ));
    }
    let proto = pb::ColumnManifest::decode(payload).map_err(|err| {
        Error::corrupt_file(
            path.clone(),
            format!("cannot decode column manifest protobuf: {err}"),
        )
    })?;
    ColumnManifest::try_from(proto).map_err(|err| {
        Error::corrupt_file(
            path.clone(),
            format!("column manifest failed validation: {err}"),
        )
    })
}

/// Read a group manifest and verify that its raw payload hashes to the path
/// the root references.
///
/// Group objects are content-addressed: the payload bytes are hashed first and
/// must match the path (and the reference's recorded size) before the payload
/// is decoded. Tampered, truncated, non-canonical, or mis-addressed objects
/// are rejected. `known_size` is the expected object size from the root
/// reference; when absent the size is looked up.
pub async fn read_column_manifest_checked(
    storage: &Storage,
    full_path: &Path,
    relative_path: &str,
    known_size: Option<u64>,
) -> Result<ColumnManifest> {
    let raw = read_raw_column_manifest(storage, full_path, known_size).await?;
    let expected = column_manifest_path_for_payload(&raw.payload);
    if expected.as_ref() != relative_path {
        return Err(Error::corrupt_file(
            full_path.clone(),
            format!("column-group manifest at '{relative_path}' hashes to '{expected}'"),
        ));
    }
    if !path_matches_content_address(full_path, relative_path) {
        return Err(Error::corrupt_file(
            full_path.clone(),
            format!(
                "column-group manifest resolved to '{}', which does not end with its content address '{relative_path}'",
                full_path.as_ref()
            ),
        ));
    }
    decode_canonical_column_manifest(full_path, &raw.payload)
}

/// Read and decode a group manifest from its full object path.
///
/// The path must end with the content address derived from the raw payload
/// (`_column_manifests/<2>/<blake3>.manifest`), which is verified before the
/// payload is decoded. Callers holding a root [`crate::format::ColumnManifestRef`]
/// should use [`read_column_manifest_checked`], which also validates the
/// reference's relative path and recorded object size.
pub async fn read_column_manifest(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<ColumnManifest> {
    let raw = read_raw_column_manifest(storage, path, known_size).await?;
    let expected = column_manifest_path_for_payload(&raw.payload);
    if !path_matches_content_address(path, expected.as_ref()) {
        return Err(Error::corrupt_file(
            path.clone(),
            format!(
                "column-group manifest at '{}' does not match its content address '{expected}'",
                path.as_ref()
            ),
        ));
    }
    decode_canonical_column_manifest(path, &raw.payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::column_manifest::ColumnFragmentData;
    use crate::format::{DataFile, IndexMetadata};
    use lance_file::version::ConcreteFileVersion;
    use std::collections::{BTreeMap, HashMap};

    fn sample() -> ColumnManifest {
        ColumnManifest {
            group_id: 0,
            field_ids: vec![0],
            fragments: vec![ColumnFragmentData {
                fragment_id: 0,
                files: vec![DataFile::new(
                    "data/a.lance".to_string(),
                    vec![0],
                    vec![0],
                    ConcreteFileVersion::V2_1,
                    None,
                    None,
                )],
            }],
            fields: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// A manifest covering both map-bearing messages reachable from
    /// `ColumnManifest`: `Field.metadata` and `IndexMetadata.metadata` /
    /// `local_fragment_aliases`.
    fn map_bearing_sample(reverse_metadata: bool) -> ColumnManifest {
        use arrow_schema::DataType;
        use lance_core::datatypes::Field;

        let mut label = Field::new_arrow("label", DataType::Int32, true).unwrap();
        label.id = 1;
        let entries = [("alpha", "one"), ("beta", "two"), ("gamma", "three")];
        if reverse_metadata {
            for (key, value) in entries.iter().rev() {
                label
                    .metadata
                    .insert((*key).to_string(), (*value).to_string());
            }
        } else {
            for (key, value) in entries {
                label.metadata.insert(key.to_string(), value.to_string());
            }
        }
        let mut other = Field::new_arrow("other", DataType::Int32, true).unwrap();
        other.id = 2;

        let index = IndexMetadata {
            uuid: uuid::Uuid::from_u128(0x1234_5678_9abc_def0_1234_5678_9abc_def0),
            fields: vec![1],
            covering_fields: Vec::new(),
            name: "idx_label".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: HashMap::from([
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "2".to_string()),
            ]),
            local_fragment_aliases: BTreeMap::from([(1, 11), (2, 22)]),
            minor_version: 0,
            column_group_id: None,
            content_digest: None,
        };
        ColumnManifest {
            group_id: 1,
            field_ids: vec![1, 2],
            fragments: Vec::new(),
            fields: vec![label, other],
            indices: vec![index],
        }
    }

    fn framed(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 20);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&0i64.to_le_bytes());
        out.extend_from_slice(&MAJOR_VERSION.to_le_bytes());
        out.extend_from_slice(&MINOR_VERSION.to_le_bytes());
        out.extend_from_slice(MAGIC);
        out
    }

    fn payload_of(object: &[u8]) -> &[u8] {
        let len = u32::from_le_bytes(object[..4].try_into().unwrap()) as usize;
        &object[4..4 + len]
    }

    async fn put_object(store: &Storage, path: &Path, bytes: impl Into<Vec<u8>>) {
        let bytes = bytes.into();
        store.put(path, &bytes).await.unwrap();
    }

    /// Put a framed payload at its own content address and return the relative
    /// path it lands on.
    async fn put_content_addressed(store: &Storage, base: &Path, payload: &[u8]) -> String {
        let relative = column_manifest_path_for_payload(payload);
        let full = resolve_column_manifest_path(base, relative.as_ref());
        put_object(store, &full, framed(payload)).await;
        relative.as_ref().to_string()
    }

    fn length_delimited(tag: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        encode_key(tag, WireType::LengthDelimited, &mut out);
        encode_varint(payload.len() as u64, &mut out);
        out.extend_from_slice(payload);
        out
    }

    fn string_bytes_entry(key: &str, value: &[u8]) -> Vec<u8> {
        let mut out = length_delimited(1, key.as_bytes());
        out.extend_from_slice(&length_delimited(2, value));
        out
    }

    fn string_string_entry(key: &str, value: &str) -> Vec<u8> {
        let mut out = length_delimited(1, key.as_bytes());
        out.extend_from_slice(&length_delimited(2, value.as_bytes()));
        out
    }

    fn u32_u32_entry(key: u32, value: u32) -> Vec<u8> {
        let mut out = Vec::new();
        encode_key(1, WireType::Varint, &mut out);
        encode_varint(key as u64, &mut out);
        encode_key(2, WireType::Varint, &mut out);
        encode_varint(value as u64, &mut out);
        out
    }

    /// Reverse the map entries inside the first length-delimited `message_tag`
    /// field, keeping all other bytes and the decoded content unchanged.
    fn reverse_first_map_entries(payload: &[u8], message_tag: u32, map_tag: u32) -> Vec<u8> {
        let fields = split_proto_fields(payload).unwrap();
        let mut out = Vec::with_capacity(payload.len());
        let mut done = false;
        for field in fields {
            if field.tag == message_tag && field.wire_type == WireType::LengthDelimited && !done {
                let nested = split_proto_fields(field.payload).unwrap();
                let mut entries: Vec<&[u8]> = nested
                    .iter()
                    .filter(|entry| {
                        entry.tag == map_tag && entry.wire_type == WireType::LengthDelimited
                    })
                    .map(|entry| entry.raw)
                    .collect();
                assert!(
                    entries.len() >= 2,
                    "need at least two map entries to build a non-canonical payload"
                );
                entries.reverse();
                let mut rebuilt = Vec::with_capacity(field.payload.len());
                let mut emitted = false;
                for entry in &nested {
                    if entry.tag == map_tag && entry.wire_type == WireType::LengthDelimited {
                        if !emitted {
                            for raw in &entries {
                                rebuilt.extend_from_slice(raw);
                            }
                            emitted = true;
                        }
                    } else {
                        rebuilt.extend_from_slice(entry.raw);
                    }
                }
                out.extend_from_slice(&length_delimited(field.tag, &rebuilt));
                done = true;
            } else {
                out.extend_from_slice(field.raw);
            }
        }
        assert!(done, "message tag {message_tag} not found");
        out
    }

    /// Swap the first two top-level fields, keeping the decoded content.
    fn swap_first_two_fields(payload: &[u8]) -> Vec<u8> {
        let fields = split_proto_fields(payload).unwrap();
        assert!(fields.len() >= 2);
        let mut out = Vec::with_capacity(payload.len());
        out.extend_from_slice(fields[1].raw);
        out.extend_from_slice(fields[0].raw);
        for field in &fields[2..] {
            out.extend_from_slice(field.raw);
        }
        out
    }

    /// Append an encoded unknown field after the first `fields` entry.
    fn append_unknown_to_first_field(payload: &[u8], unknown: &[u8]) -> Vec<u8> {
        let fields = split_proto_fields(payload).unwrap();
        let mut out = Vec::with_capacity(payload.len() + unknown.len());
        let mut done = false;
        for field in fields {
            if field.tag == COLUMN_MANIFEST_FIELDS_TAG
                && field.wire_type == WireType::LengthDelimited
                && !done
            {
                let mut nested = field.payload.to_vec();
                nested.extend_from_slice(unknown);
                out.extend_from_slice(&length_delimited(field.tag, &nested));
                done = true;
            } else {
                out.extend_from_slice(field.raw);
            }
        }
        assert!(done);
        out
    }

    /// Append `encoding` (Field tag 7) at the end of the first `fields` entry,
    /// mirroring prost's declaration order where tag 7 follows tag 10.
    fn append_encoding_to_first_field(payload: &[u8], encoding: u64) -> Vec<u8> {
        let fields = split_proto_fields(payload).unwrap();
        let mut out = Vec::with_capacity(payload.len() + 4);
        let mut done = false;
        for field in fields {
            if field.tag == COLUMN_MANIFEST_FIELDS_TAG
                && field.wire_type == WireType::LengthDelimited
                && !done
            {
                let mut nested = field.payload.to_vec();
                encode_key(7, WireType::Varint, &mut nested);
                encode_varint(encoding, &mut nested);
                out.extend_from_slice(&length_delimited(field.tag, &nested));
                done = true;
            } else {
                out.extend_from_slice(field.raw);
            }
        }
        assert!(done);
        out
    }

    #[tokio::test]
    async fn roundtrip_and_idempotent_path() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = map_bearing_sample(false);
        let expected = column_manifest_path(&manifest).unwrap();

        // A8 path shape: _column_manifests/<2 hex>/<blake3(payload)>.manifest.
        let parts: Vec<&str> = expected.as_ref().split('/').collect();
        assert_eq!(parts.len(), 3, "unexpected path: {expected}");
        assert_eq!(parts[0], COLUMN_MANIFESTS_DIR);
        assert_eq!(parts[1], &parts[2][..2]);
        let expected_hash = parts[2].strip_suffix(".manifest").unwrap();
        assert_eq!(expected_hash.len(), 64);

        let (path, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        assert_eq!(path, expected);
        let full = resolve_column_manifest_path(&base, path.as_ref());
        let object = store.read_one_all(&full).await.unwrap();
        assert_eq!(object.len() as u64, size, "write returns the object size");
        let payload = payload_of(&object);
        assert_eq!(size, (payload.len() + 4 + 16) as u64);
        assert_eq!(
            blake3::hash(payload).to_hex().to_string(),
            expected_hash,
            "path must be blake3(raw payload)"
        );
        let proto: pb::ColumnManifest = (&manifest).into();
        let canonical = canonical_column_manifest_bytes(&proto).unwrap();
        assert_eq!(
            payload,
            canonical.as_slice(),
            "on-disk payload is canonical"
        );
        assert_eq!(canonicalize_payload(payload).unwrap(), payload);

        // Writing the same content lands on the same object with the same size.
        let (path_again, size_again) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        assert_eq!(path_again, path);
        assert_eq!(size_again, size);

        let back = read_column_manifest_checked(&store, &full, path.as_ref(), Some(size))
            .await
            .unwrap();
        assert_eq!(back, manifest);
        let back_from_path = read_column_manifest(&store, &full, Some(size))
            .await
            .unwrap();
        assert_eq!(back_from_path, manifest);
    }

    #[tokio::test]
    async fn resolves_a_nested_base_without_encoding_separators() {
        let store = Storage::memory();
        let base = Path::from("datasets/wide");
        let manifest = sample();
        let (path, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, path.as_ref());
        assert!(
            !full.as_ref().contains("%2F"),
            "group path separators must not be percent-encoded: {full}"
        );
        assert!(
            full.as_ref()
                .starts_with("datasets/wide/_column_manifests/")
        );
        assert_eq!(full.parts().count(), 5);
        let back = read_column_manifest_checked(&store, &full, path.as_ref(), Some(size))
            .await
            .unwrap();
        assert_eq!(back, manifest);
        let back_from_path = read_column_manifest(&store, &full, Some(size))
            .await
            .unwrap();
        assert_eq!(back_from_path, manifest);
    }

    #[tokio::test]
    async fn rejects_content_that_does_not_match_its_path() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = sample();
        let (path, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, path.as_ref());

        // A ref whose path carries a different hash is rejected before decoding.
        let err = read_column_manifest_checked(
            &store,
            &full,
            "_column_manifests/00/not-the-hash.manifest",
            Some(size),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("hashes to"), "{err}");

        // A well-formed path that is not the payload's address is rejected too.
        let wrong = column_manifest_path_for_payload(b"another payload");
        let err = read_column_manifest_checked(&store, &full, wrong.as_ref(), Some(size))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("hashes to"), "{err}");

        // The full-path reader enforces the address embedded in the path: the
        // same object stored under a wrong name is rejected.
        let object = store.read_one_all(&full).await.unwrap();
        let wrong_full = resolve_column_manifest_path(&base, wrong.as_ref());
        put_object(&store, &wrong_full, object.to_vec()).await;
        let err = read_column_manifest(&store, &wrong_full, Some(size))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("content address"), "{err}");
    }

    #[tokio::test]
    async fn rejects_garbage() {
        let store = Storage::memory();
        let path = Path::from("not_a_group_manifest");
        store.put(&path, &[0u8; 32]).await.unwrap();
        let err = read_column_manifest(&store, &path, None).await.unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // A correctly framed object with undecodable protobuf bytes fails.
        let base = Path::from("");
        let payload = b"\xff\xff\xff\xffnot a protobuf";
        let relative = put_content_addressed(&store, &base, payload).await;
        let full = resolve_column_manifest_path(&base, &relative);
        let err = read_column_manifest_checked(
            &store,
            &full,
            &relative,
            Some(framed(payload).len() as u64),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    }

    #[tokio::test]
    async fn rejects_truncated_empty_and_misframed_objects() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = sample();
        let (relative, _size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, relative.as_ref());
        let object = store.read_one_all(&full).await.unwrap().to_vec();
        let payload_len = u32::from_le_bytes(object[..4].try_into().unwrap()) as usize;

        // An object shorter than its prefix and trailer.
        put_object(&store, &full, vec![0u8; 16]).await;
        let err = read_column_manifest_checked(&store, &full, relative.as_ref(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("smaller than"), "{err}");

        // A truncated object no longer ends in the magic number.
        put_object(&store, &full, object[..object.len() - 4].to_vec()).await;
        let err = read_column_manifest_checked(&store, &full, relative.as_ref(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("magic"), "{err}");

        // The length prefix declares more payload than the object holds.
        let mut overlong = object.clone();
        overlong[..4].copy_from_slice(&((payload_len + 1) as u32).to_le_bytes());
        put_object(&store, &full, overlong).await;
        let err = read_column_manifest_checked(&store, &full, relative.as_ref(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("payload length"), "{err}");

        // The trailer must record the payload at offset 0.
        let mut misplaced = object.clone();
        misplaced[object.len() - 16..object.len() - 8].copy_from_slice(&4i64.to_le_bytes());
        put_object(&store, &full, misplaced).await;
        let err = read_column_manifest_checked(&store, &full, relative.as_ref(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("payload offset"), "{err}");

        // An empty payload is never a valid manifest.
        let empty_relative = column_manifest_path_for_payload(&[]);
        let empty_full = resolve_column_manifest_path(&base, empty_relative.as_ref());
        put_object(&store, &empty_full, framed(&[])).await;
        let err = read_column_manifest_checked(
            &store,
            &empty_full,
            empty_relative.as_ref(),
            Some(MIN_OBJECT_LEN),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("empty"), "{err}");
    }

    #[tokio::test]
    async fn rejects_size_that_does_not_match_the_reference() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = sample();
        let (relative, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, relative.as_ref());
        for bad_size in [size - 1, size + 1] {
            let err =
                read_column_manifest_checked(&store, &full, relative.as_ref(), Some(bad_size))
                    .await
                    .unwrap_err();
            assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
            assert!(err.to_string().contains("reference records"), "{err}");
        }
    }

    #[tokio::test]
    async fn rejects_payload_bytes_that_changed_under_the_same_address() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = map_bearing_sample(false);
        let (relative, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, relative.as_ref());
        let mut object = store.read_one_all(&full).await.unwrap().to_vec();

        // Flip one byte inside the payload without touching the framing.
        object[4 + 1] ^= 0x01;
        put_object(&store, &full, object).await;

        let err = read_column_manifest_checked(&store, &full, relative.as_ref(), Some(size))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("hashes to"), "{err}");

        // The full-path reader also rejects the modified object at the old path.
        let err = read_column_manifest(&store, &full, Some(size))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("content address"), "{err}");
    }

    #[tokio::test]
    async fn rejects_non_canonical_payloads_with_matching_content_address() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = map_bearing_sample(false);
        let proto: pb::ColumnManifest = (&manifest).into();
        let canonical = canonical_column_manifest_bytes(&proto).unwrap();
        assert_eq!(canonicalize_payload(&canonical).unwrap(), canonical);

        // Same decoded content, but the map entries are emitted out of order.
        // The object is stored at the address of its own (non-canonical) bytes,
        // so the hash check passes and only the canonical-form check can reject.
        let out_of_order = reverse_first_map_entries(
            &canonical,
            COLUMN_MANIFEST_FIELDS_TAG,
            FILE_FIELD_METADATA_TAG,
        );
        assert_ne!(out_of_order, canonical);
        assert_eq!(
            pb::ColumnManifest::decode(out_of_order.as_slice()).unwrap(),
            pb::ColumnManifest::decode(canonical.as_slice()).unwrap(),
            "the non-canonical payload must decode to the same manifest"
        );
        let relative = put_content_addressed(&store, &base, &out_of_order).await;
        let full = resolve_column_manifest_path(&base, &relative);
        let err = read_column_manifest_checked(
            &store,
            &full,
            &relative,
            Some(framed(&out_of_order).len() as u64),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("not canonical"), "{err}");

        // Reordered top-level fields decode to the same content but are not
        // canonical either.
        let reordered = swap_first_two_fields(&canonical);
        assert_eq!(
            pb::ColumnManifest::decode(reordered.as_slice()).unwrap(),
            pb::ColumnManifest::decode(canonical.as_slice()).unwrap()
        );
        let relative = put_content_addressed(&store, &base, &reordered).await;
        let full = resolve_column_manifest_path(&base, &relative);
        let err = read_column_manifest_checked(
            &store,
            &full,
            &relative,
            Some(framed(&reordered).len() as u64),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
        assert!(err.to_string().contains("not canonical"), "{err}");
    }

    #[tokio::test]
    async fn unknown_fields_are_readable_and_content_address_covers_raw_bytes() {
        let store = Storage::memory();
        let base = Path::from("");
        let manifest = map_bearing_sample(false);
        let proto: pb::ColumnManifest = (&manifest).into();
        let canonical = canonical_column_manifest_bytes(&proto).unwrap();

        // Add unknown fields at the top level and inside a Field message, both
        // in ascending field-number position (tags above the known ones).
        let unknown_value = b"future";
        let mut raw = canonical.clone();
        raw.extend_from_slice(&length_delimited(99, unknown_value));
        raw = append_unknown_to_first_field(&raw, &length_delimited(99, unknown_value));
        assert_ne!(raw, canonical);
        assert_eq!(
            canonicalize_payload(&raw).unwrap(),
            raw,
            "unknown fields are opaque and must not break the canonical form"
        );

        let canonical_path = column_manifest_path_for_payload(&canonical);
        let raw_path = column_manifest_path_for_payload(&raw);
        assert_ne!(
            canonical_path, raw_path,
            "the content address must cover the raw bytes of unknown fields"
        );
        let relative = put_content_addressed(&store, &base, &raw).await;
        assert_eq!(relative, raw_path.as_ref());
        let full = resolve_column_manifest_path(&base, &relative);
        let size = framed(&raw).len() as u64;

        let read = read_column_manifest_checked(&store, &full, &relative, Some(size))
            .await
            .unwrap();
        assert_eq!(read, manifest);
        let read_from_path = read_column_manifest(&store, &full, Some(size))
            .await
            .unwrap();
        assert_eq!(read_from_path, manifest);

        // The canonical (unknown-free) address does not name this object.
        let err = read_column_manifest_checked(&store, &full, canonical_path.as_ref(), Some(size))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("hashes to"), "{err}");
    }

    #[test]
    fn path_is_stable_when_field_metadata_maps_are_reencoded() {
        use arrow_schema::DataType;
        use lance_core::datatypes::Field;

        let mut field = Field::new_arrow("label", DataType::Int32, true).unwrap();
        field.id = 1;
        field.metadata = HashMap::from([
            (
                "lance.column_group".to_string(),
                "traffic_light".to_string(),
            ),
            ("lance.column_group_version".to_string(), "v1".to_string()),
            (
                "lance.extension.extra.one".to_string(),
                "metadata-one".to_string(),
            ),
            (
                "lance.extension.extra.two".to_string(),
                "metadata-two".to_string(),
            ),
        ]);
        let manifest = ColumnManifest {
            group_id: 1,
            field_ids: vec![1],
            fragments: Vec::new(),
            fields: vec![field],
            indices: Vec::new(),
        };

        let first = column_manifest_path(&manifest).unwrap();
        let payload = canonical_column_manifest_bytes(&(&manifest).into()).unwrap();
        for attempt in 0..32 {
            assert_eq!(
                column_manifest_path(&manifest).unwrap(),
                first,
                "manifest path changed after re-encoding maps (attempt {attempt})"
            );
            let proto: pb::ColumnManifest = (&manifest).into();
            assert_eq!(
                canonical_column_manifest_bytes(&proto).unwrap(),
                payload,
                "canonical payload changed after re-encoding maps (attempt {attempt})"
            );
        }
    }

    #[test]
    fn canonical_map_entry_order_is_deterministic() {
        let name = length_delimited(2, b"label");
        let field_a = length_delimited(
            FILE_FIELD_METADATA_TAG,
            &string_bytes_entry("alpha", b"one"),
        );
        let field_b =
            length_delimited(FILE_FIELD_METADATA_TAG, &string_bytes_entry("beta", b"two"));
        let mut field_ab = name.clone();
        field_ab.extend_from_slice(&field_a);
        field_ab.extend_from_slice(&field_b);
        let mut field_ba = name.clone();
        field_ba.extend_from_slice(&field_b);
        field_ba.extend_from_slice(&field_a);
        // Map entries split by a non-map field are gathered back into one run.
        let mut field_split = field_a.clone();
        field_split.extend_from_slice(&name);
        field_split.extend_from_slice(&field_b);

        // "beta" sorts before "alpha" by raw entry bytes: both entries encode
        // key tag 1, then a length byte (4 < 5), so field_ba is canonical.
        let canonical = canonicalize_message(&field_ba, &FILE_FIELD_SPEC).unwrap();
        assert_eq!(
            canonicalize_message(&field_ab, &FILE_FIELD_SPEC).unwrap(),
            canonical
        );
        assert_eq!(
            canonicalize_message(&field_split, &FILE_FIELD_SPEC).unwrap(),
            canonical
        );
        assert_eq!(canonical, field_ba);

        let meta_a = length_delimited(INDEX_METADATA_TAG, &string_string_entry("a", "1"));
        let meta_b = length_delimited(INDEX_METADATA_TAG, &string_string_entry("b", "2"));
        let alias_a = length_delimited(INDEX_LOCAL_FRAGMENT_ALIASES_TAG, &u32_u32_entry(1, 11));
        let alias_b = length_delimited(INDEX_LOCAL_FRAGMENT_ALIASES_TAG, &u32_u32_entry(2, 22));
        let mut index_ab = Vec::new();
        index_ab.extend_from_slice(&meta_a);
        index_ab.extend_from_slice(&meta_b);
        index_ab.extend_from_slice(&alias_a);
        index_ab.extend_from_slice(&alias_b);
        let mut index_ba = Vec::new();
        index_ba.extend_from_slice(&meta_b);
        index_ba.extend_from_slice(&meta_a);
        index_ba.extend_from_slice(&alias_b);
        index_ba.extend_from_slice(&alias_a);
        let mut index_expected = Vec::new();
        index_expected.extend_from_slice(&meta_a);
        index_expected.extend_from_slice(&meta_b);
        index_expected.extend_from_slice(&alias_a);
        index_expected.extend_from_slice(&alias_b);
        assert_eq!(
            canonicalize_message(&index_ab, &INDEX_METADATA_SPEC).unwrap(),
            index_expected
        );
        assert_eq!(
            canonicalize_message(&index_ba, &INDEX_METADATA_SPEC).unwrap(),
            index_expected
        );
    }

    #[test]
    fn canonical_order_handles_fields_whose_prost_order_differs() {
        // `lance.file.Field` declares its deprecated `encoding` field (tag 7)
        // after `metadata` (tag 10), so prost emits tag 7 after tag 10. The
        // canonical payload orders by field number, and the writer round-trip
        // guard accepts that canonical form.
        let name = length_delimited(2, b"label");
        let mut encoding = Vec::new();
        encode_key(7, WireType::Varint, &mut encoding);
        encode_varint(1, &mut encoding);
        let meta = length_delimited(
            FILE_FIELD_METADATA_TAG,
            &string_bytes_entry("alpha", b"one"),
        );
        let mut prost_order = name.clone();
        prost_order.extend_from_slice(&meta);
        prost_order.extend_from_slice(&encoding);
        let mut canonical_order = name;
        canonical_order.extend_from_slice(&encoding);
        canonical_order.extend_from_slice(&meta);
        assert_eq!(
            canonicalize_message(&prost_order, &FILE_FIELD_SPEC).unwrap(),
            canonical_order
        );
        assert_eq!(
            canonicalize_message(&canonical_order, &FILE_FIELD_SPEC).unwrap(),
            canonical_order
        );

        // A payload carrying such a field is decodable by the writer guard and
        // canonicalizes to a fixed point even though prost re-emits tag 7 last.
        // `DataType::Null` maps to a `Field` with no encoding, so tag 7 is not
        // already present when we append it in prost's declaration position.
        use arrow_schema::DataType;
        use lance_core::datatypes::Field;

        let mut field = Field::new_arrow("label", DataType::Null, true).unwrap();
        field.id = 1;
        field
            .metadata
            .insert("alpha".to_string(), "one".to_string());
        let manifest = ColumnManifest {
            group_id: 1,
            field_ids: vec![1],
            fragments: Vec::new(),
            fields: vec![field],
            indices: Vec::new(),
        };
        let proto: pb::ColumnManifest = (&manifest).into();
        let base_payload = canonical_column_manifest_bytes(&proto).unwrap();
        let fields = split_proto_fields(&base_payload).unwrap();
        let first_field = fields
            .iter()
            .find(|field| field.tag == COLUMN_MANIFEST_FIELDS_TAG)
            .unwrap();
        assert!(
            !split_proto_fields(first_field.payload)
                .unwrap()
                .iter()
                .any(|field| field.tag == 7),
            "test fixture must not already carry Field.encoding"
        );
        let with_encoding = append_encoding_to_first_field(&base_payload, 1);
        let canonical = canonicalize_payload(&with_encoding).unwrap();
        assert_ne!(canonical, with_encoding);
        assert_eq!(canonicalize_payload(&canonical).unwrap(), canonical);
        verify_canonical_payload_roundtrip(&canonical)
            .expect("canonical payload with non-ascending prost declaration order must pass the writer guard");
    }

    #[test]
    fn manifests_without_maps_keep_their_legacy_hash_input() {
        // Under the 4A clean switch old prototype objects are not supported.
        // This pins the canonical payload definition for a map-free manifest:
        // canonicalization leaves the prost encoding untouched, so the content
        // address is blake3(prost encoding).
        use arrow_schema::DataType;
        use lance_core::datatypes::Field;

        let mut field = Field::new_arrow("label", DataType::Int32, true).unwrap();
        field.id = 1;
        let manifest = ColumnManifest {
            group_id: 1,
            field_ids: vec![1],
            fragments: Vec::new(),
            fields: vec![field],
            indices: Vec::new(),
        };
        let proto: pb::ColumnManifest = (&manifest).into();
        let encoded = proto.encode_to_vec();
        assert_eq!(canonical_column_manifest_bytes(&proto).unwrap(), encoded);
        assert_eq!(
            column_manifest_path(&manifest).unwrap(),
            column_manifest_path_for_payload(&encoded)
        );
    }

    #[tokio::test]
    async fn canonical_maps_keep_path_and_bytes_stable_across_encodings() {
        let store = Storage::memory();
        let base = Path::from("");
        let forward = map_bearing_sample(false);
        let reversed = map_bearing_sample(true);
        assert_eq!(forward, reversed, "the two samples are the same manifest");

        let first_path = column_manifest_path(&forward).unwrap();
        assert_eq!(column_manifest_path(&reversed).unwrap(), first_path);

        let (path, size) = write_column_manifest(&store, &base, &forward)
            .await
            .unwrap();
        let full = resolve_column_manifest_path(&base, path.as_ref());
        let first_bytes = store.read_one_all(&full).await.unwrap();

        let (path_again, size_again) = write_column_manifest(&store, &base, &reversed)
            .await
            .unwrap();
        assert_eq!(path_again, path);
        assert_eq!(size_again, size);
        let second_bytes = store.read_one_all(&full).await.unwrap();
        assert_eq!(
            first_bytes, second_bytes,
            "map insertion order must not change the on-disk canonical payload"
        );

        let payload = payload_of(&first_bytes);
        assert_eq!(payload, canonicalize_payload(payload).unwrap());
        let read = read_column_manifest_checked(&store, &full, path.as_ref(), Some(size))
            .await
            .unwrap();
        assert_eq!(read, forward);
    }

    #[tokio::test]
    async fn roundtrips_a_large_payload_through_the_chunked_reader() {
        use arrow_schema::DataType;
        use lance_core::datatypes::Field;

        let store = Storage::memory();
        let base = Path::from("datasets/large");
        let mut field = Field::new_arrow("label", DataType::Int32, true).unwrap();
        field.id = 1;
        field
            .metadata
            .insert("large_value".to_string(), "x".repeat(70 * 1024));
        let manifest = ColumnManifest {
            group_id: 1,
            field_ids: vec![1],
            fragments: Vec::new(),
            fields: vec![field],
            indices: Vec::new(),
        };
        let (path, size) = write_column_manifest(&store, &base, &manifest)
            .await
            .unwrap();
        assert!(
            size > PREFETCH_LEN,
            "the test object must exceed the prefetch window: {size}"
        );
        let full = resolve_column_manifest_path(&base, path.as_ref());
        let back = read_column_manifest_checked(&store, &full, path.as_ref(), Some(size))
            .await
            .unwrap();
        assert_eq!(back, manifest);
        let back_from_path = read_column_manifest(&store, &full, Some(size))
            .await
            .unwrap();
        assert_eq!(back_from_path, manifest);
    }

    #[test]
    fn writer_rejects_payloads_that_do_not_round_trip() {
        let manifest = map_bearing_sample(false);
        let proto: pb::ColumnManifest = (&manifest).into();
        let payload = canonical_column_manifest_bytes(&proto).unwrap();
        assert!(verify_canonical_payload_roundtrip(&payload).is_ok());

        // Unknown fields are readable (see the read test), but a writer cannot
        // re-encode them from the decoded manifest: publishing such bytes would
        // not be stable under decode plus canonical re-encoding, so it is
        // refused.
        let mut raw = payload;
        raw.extend_from_slice(&length_delimited(99, b"future"));
        let err = verify_canonical_payload_roundtrip(&raw).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err}");
        assert!(err.to_string().contains("not stable under decode"), "{err}");
    }
}
