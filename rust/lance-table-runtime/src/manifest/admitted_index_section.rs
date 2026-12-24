// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use futures::TryStreamExt;
use lance_core::{Error, Result};
use lance_io::scheduler::PayloadReadBudget;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use prost::Message;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use uuid::Uuid;

use super::{MAGIC, Manifest, ManifestLocation, ReadOptions, Storage, strong_etag};

const FOOTER_BYTES: u64 = 16;
const LENGTH_BYTES: u64 = 4;

/// Read the pinned manifest message without prefetching any index, dictionary,
/// or history sections. Its caller retains the construction lease with the
/// resulting table, including its fragment and schema bindings.
#[doc(hidden)]
pub async fn read_admitted_manifest(
    store: &Storage,
    location: &ManifestLocation,
    budget: &dyn PayloadReadBudget,
) -> Result<(Manifest, Box<dyn Send + Sync>)> {
    let (size, etag) = admitted_location(location)?;
    let _request = reserve_manifest_request(location, etag, budget)?;
    let (offset, body_start) = {
        let _probe = budget.reserve(2 * (FOOTER_BYTES + LENGTH_BYTES))?;
        let footer = read_exact(store, location, size - FOOTER_BYTES..size, size, etag).await?;
        let offset = manifest_offset(&footer, size)?;
        (offset, offset + LENGTH_BYTES)
    };
    let body_end = {
        let _probe = budget.reserve(2 * LENGTH_BYTES)?;
        let length = read_exact(store, location, offset..body_start, size, etag).await?;
        let length = u32::from_le_bytes(length.as_slice().try_into().unwrap()) as u64;
        body_start
            .checked_add(length)
            .filter(|end| *end == size - FOOTER_BYTES)
            .ok_or_else(|| bad_listing("manifest message does not end at its footer"))?
    };
    let length = body_end - body_start;
    let _wire = budget.reserve(2 * length)?;
    let raw = read_exact(store, location, body_start..body_end, size, etag).await?;
    let mut workspace = 64 * 1024 + 128 * length;
    visit_fields(&raw, |tag, value| {
        match tag {
            1 => workspace += 8192,
            2 => {
                workspace += 8192;
                visit_fields(value, |tag, _| {
                    if tag == 2 {
                        workspace += 4096;
                    } else if matches!(tag, 3 | 11) {
                        return Err(Error::backpressure(
                            "admitted FTS does not support deletion or overlay manifests",
                        ));
                    }
                    Ok(())
                })?;
            }
            22 => {
                return Err(Error::backpressure(
                    "admitted FTS does not support fragment trees",
                ));
            }
            _ => {}
        }
        Ok(())
    })?;
    let memory = budget.reserve(workspace)?;
    let proto = lance_table::format::pb::Manifest::decode(raw.as_slice())?;
    if proto.version != location.version || proto.branch.is_some() || !proto.base_paths.is_empty() {
        return Err(Error::backpressure(
            "admitted FTS requires a pinned main-branch manifest with a single base path",
        ));
    }
    // Scalar field descriptors keep schema construction linear in the
    // admitted message. Dictionary values and nested schemas have separate
    // readers and allocation shapes.
    if proto
        .fields
        .iter()
        .any(|field| field.parent_id != -1 || field.logical_type.starts_with("dict:"))
    {
        return Err(Error::backpressure(
            "admitted FTS requires scalar fields without dictionary values",
        ));
    }
    let manifest = Manifest::try_from(proto)?;
    if manifest.schema.has_dictionary_types() {
        return Err(Error::backpressure(
            "admitted FTS requires a dictionary-free schema",
        ));
    }
    Ok((manifest, memory))
}

/// The raw index listing of one verified manifest object generation. Inspect
/// unselected entries without starting their decoders or opening their files.
#[doc(hidden)]
pub struct AdmittedIndexSection {
    raw: Vec<u8>,
    _memory: Box<dyn Send + Sync>,
}

impl AdmittedIndexSection {
    /// Read a manifest section whose offset was obtained from the pinned
    /// manifest. Each range must return the same strong object generation.
    pub async fn open(
        store: &Storage,
        location: &ManifestLocation,
        position: usize,
        budget: &dyn PayloadReadBudget,
    ) -> Result<Self> {
        let (size, etag) = admitted_location(location)?;
        let _request_workspace = reserve_manifest_request(location, etag, budget)?;
        let position = position as u64;
        let (manifest_offset, section_start) = {
            let probe_bytes = 2 * (FOOTER_BYTES + LENGTH_BYTES);
            let _probe = budget.reserve(probe_bytes)?;
            let footer = read_exact(store, location, size - FOOTER_BYTES..size, size, etag).await?;
            let offset = manifest_offset(&footer, size)?;
            if position
                .checked_add(LENGTH_BYTES)
                .is_none_or(|end| end > offset)
            {
                return Err(bad_listing("index section is outside the manifest payload"));
            }
            (offset, position + LENGTH_BYTES)
        };
        let section_end = {
            let _probe = budget.reserve(2 * LENGTH_BYTES)?;
            let length = read_exact(store, location, position..section_start, size, etag).await?;
            let length = u32::from_le_bytes(length.as_slice().try_into().unwrap()) as u64;
            section_start
                .checked_add(length)
                .filter(|end| *end <= manifest_offset)
                .ok_or_else(|| bad_listing("index section length exceeds the manifest payload"))?
        };
        let bytes = section_end - section_start;
        let memory = budget.reserve(2 * bytes)?;
        let raw = read_exact(store, location, section_start..section_end, size, etag).await?;
        let section = Self {
            raw,
            _memory: memory,
        };
        // Both generations of FRI use the same reserved name. Reject either
        // before decoding the listing or handing out a selected index.
        section.visit_entries(|entry| {
            visit_fields(entry, |tag, value| {
                if tag == 3 && value == FRAG_REUSE_INDEX_NAME.as_bytes() {
                    return Err(Error::backpressure(
                        "admitted FTS does not support fragment reuse history",
                    ));
                }
                Ok(())
            })
        })?;
        Ok(section)
    }

    /// Return only the encoded entry for the selected UUID. The returned bytes
    /// borrow the admitted section. Selecting it does not decode its contents.
    fn find(&self, uuid: Uuid) -> Result<Option<&[u8]>> {
        let mut found = None;
        self.visit_entries(|entry| {
            visit_fields(entry, |tag, value| {
                if tag == 1 {
                    visit_fields(value, |tag, bytes| {
                        if tag == 1 && bytes == uuid.as_bytes() && found.replace(entry).is_some() {
                            return Err(bad_listing("selected index UUID appears more than once"));
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })
        })?;
        Ok(found)
    }

    /// Return a selected raw entry and the workspace needed to decode its known
    /// native layout and build the two file-size maps. The caller admits this
    /// workspace before decoding the entry.
    pub fn fts_entry(&self, uuid: Uuid) -> Result<Option<(&[u8], u64)>> {
        let Some(entry) = self.find(uuid)? else {
            return Ok(None);
        };
        Ok(Some((entry, Self::fts_entry_workspace(entry)?)))
    }

    /// Check a reserved system index name without decoding any index entry.
    #[doc(hidden)]
    pub fn contains_name(&self, name: &str) -> Result<bool> {
        let mut found = false;
        self.visit_entries(|entry| {
            visit_fields(entry, |tag, value| {
                found |= tag == 3 && value == name.as_bytes();
                Ok(())
            })
        })?;
        Ok(found)
    }

    /// Inspect the schema key and details type without constructing metadata
    /// for objects outside the selected native inverted index.
    pub fn visit_fts_entries(
        &self,
        field_id: i32,
        is_inverted: impl Fn(&str) -> bool,
        mut visit: impl FnMut(&[u8], u64) -> Result<()>,
    ) -> Result<()> {
        self.visit_entries(|entry| {
            let mut fields = 0_usize;
            let mut first = None;
            let mut inverted = false;
            let mut wire = entry;
            while !wire.is_empty() {
                let (tag, kind) = decode_key(&mut wire)?;
                match (tag, kind) {
                    (2, WireType::Varint) => {
                        let value = decode_varint(&mut wire)? as i32;
                        first.get_or_insert(value);
                        fields += 1;
                    }
                    (2 | 6, WireType::LengthDelimited) => {
                        let bytes = decode_varint(&mut wire)?;
                        if bytes > wire.len() as u64 {
                            return Err(bad_listing("truncated index selector field"));
                        }
                        let (mut value, rest) = wire.split_at(bytes as usize);
                        wire = rest;
                        if tag == 2 {
                            while !value.is_empty() {
                                let value = decode_varint(&mut value)? as i32;
                                first.get_or_insert(value);
                                fields += 1;
                            }
                        } else {
                            visit_fields(value, |tag, value| {
                                if tag == 1 {
                                    inverted = std::str::from_utf8(value).is_ok_and(&is_inverted);
                                }
                                Ok(())
                            })?;
                        }
                    }
                    (.., WireType::StartGroup | WireType::EndGroup) => {
                        return Err(bad_listing("protobuf groups are unsupported"));
                    }
                    _ => skip_field(kind, tag, &mut wire, DecodeContext::default())?,
                }
            }
            if inverted && fields == 1 && first == Some(field_id) {
                visit(entry, Self::fts_entry_workspace(entry)?)?;
            }
            Ok(())
        })
    }

    fn fts_entry_workspace(entry: &[u8]) -> Result<u64> {
        // Fixed entry, Any and UUID owners, string copies, and capacity overlap
        // of packed integer fields. Add per-file and per-map-entry owners
        // separately because valid entries with empty strings are short.
        let mut workspace = 1024 + 32 * entry.len() as u64;
        visit_fields(entry, |tag, value| {
            match tag {
                5 => workspace += bitmap_workspace(value)?,
                10 | 13 => workspace += 1024,
                11 | 14 if !value.is_empty() => {
                    return Err(Error::backpressure(
                        "admitted FTS does not yet support covering fields or fragment aliases",
                    ));
                }
                _ => {}
            }
            Ok(())
        })?;
        Ok(workspace)
    }

    fn visit_entries<'a>(&'a self, mut visit: impl FnMut(&'a [u8]) -> Result<()>) -> Result<()> {
        visit_fields(&self.raw, |tag, entry| {
            if tag == 1 {
                visit(entry)?;
            }
            Ok(())
        })
    }
}

fn admitted_location(location: &ManifestLocation) -> Result<(u64, &str)> {
    let (Some(size), Some(etag)) = (location.size, location.e_tag.as_deref()) else {
        return Err(Error::backpressure(
            "admitted FTS requires a pinned manifest generation",
        ));
    };
    if !strong_etag(etag) || size < FOOTER_BYTES + LENGTH_BYTES {
        return Err(Error::backpressure(
            "admitted FTS lacks a verifiable manifest footer",
        ));
    }
    Ok((size, etag))
}

fn reserve_manifest_request(
    location: &ManifestLocation,
    etag: &str,
    budget: &dyn PayloadReadBudget,
) -> Result<Box<dyn Send + Sync>> {
    let bytes = (location.path.as_ref().len() as u64)
        .checked_add(etag.len() as u64)
        .and_then(|bytes| bytes.checked_mul(8))
        .and_then(|bytes| bytes.checked_add(1024))
        .ok_or_else(|| Error::backpressure("manifest request metadata exceeds its size bound"))?;
    budget.reserve(bytes)
}

fn manifest_offset(footer: &[u8], size: u64) -> Result<u64> {
    let offset = u64::from_le_bytes(footer[..8].try_into().unwrap());
    if !footer.ends_with(MAGIC) || offset > size - FOOTER_BYTES - LENGTH_BYTES {
        return Err(bad_listing("invalid manifest footer"));
    }
    Ok(offset)
}

fn bitmap_workspace(bitmap: &[u8]) -> Result<u64> {
    if bitmap.is_empty() {
        return Ok(0);
    }
    let (cookie, bitmap) = bitmap
        .split_first_chunk::<4>()
        .ok_or_else(|| bad_listing("missing Roaring cookie"))?;
    let cookie = u32::from_le_bytes(*cookie);
    let (count, has_offsets, run_map, mut tail) = match cookie {
        12346 => {
            let (count, rest) = bitmap
                .split_first_chunk::<4>()
                .ok_or_else(|| bad_listing("missing Roaring container count"))?;
            (u32::from_le_bytes(*count) as usize, true, &[][..], rest)
        }
        cookie if cookie as u16 == 12347 => {
            let count = ((cookie >> 16) + 1) as usize;
            let (run_map, rest) = bitmap
                .split_at_checked(count.div_ceil(8))
                .ok_or_else(|| bad_listing("truncated Roaring run map"))?;
            (count, count >= 4, run_map, rest)
        }
        _ => return Err(bad_listing("unsupported Roaring cookie")),
    };
    if count > (1 << 16) {
        return Err(bad_listing("too many Roaring containers"));
    }
    let (descriptions, data) = tail
        .split_at_checked(count * 4)
        .ok_or_else(|| bad_listing("truncated Roaring descriptions"))?;
    tail = if has_offsets {
        data.get(count * 4..)
            .ok_or_else(|| bad_listing("truncated Roaring offsets"))?
    } else {
        data
    };
    // Container owners including inline fields, the description and offset
    // vectors, and the bitmap header. Adds both run representations below.
    let mut bytes = 128 + count as u64 * 128;
    for (index, description) in descriptions.as_chunks::<4>().0.iter().enumerate() {
        let cardinality = u16::from_le_bytes([description[2], description[3]]) as usize + 1;
        let has_runs = run_map
            .get(index / 8)
            .is_some_and(|flags| flags & (1 << (index % 8)) != 0);
        let body_size = if has_runs {
            let (runs, rest) = tail
                .split_first_chunk::<2>()
                .ok_or_else(|| bad_listing("missing Roaring interval count"))?;
            tail = rest;
            usize::from(u16::from_le_bytes(*runs)) * 4
        } else if cardinality <= 4096 {
            cardinality * 2
        } else {
            8192
        };
        tail = tail
            .get(body_size..)
            .ok_or_else(|| bad_listing("truncated Roaring container"))?;
        bytes += 3 * body_size as u64;
    }
    if !tail.is_empty() {
        return Err(bad_listing("Roaring bitmap has trailing bytes"));
    }
    Ok(bytes)
}

fn bad_listing(message: &str) -> Error {
    Error::corrupt_file_named("manifest index section", message.to_owned())
}

fn visit_fields<'a>(
    mut wire: &'a [u8],
    mut visit: impl FnMut(u32, &'a [u8]) -> Result<()>,
) -> Result<()> {
    while !wire.is_empty() {
        let (tag, kind) = decode_key(&mut wire)?;
        match kind {
            WireType::LengthDelimited => {
                let size = decode_varint(&mut wire)?;
                if size > wire.len() as u64 {
                    return Err(bad_listing("truncated field"));
                }
                let (value, rest) = wire.split_at(size as usize);
                visit(tag, value)?;
                wire = rest;
            }
            WireType::StartGroup | WireType::EndGroup => {
                return Err(bad_listing("protobuf groups are unsupported"));
            }
            _ => skip_field(kind, tag, &mut wire, DecodeContext::default())?,
        }
    }
    Ok(())
}

async fn read_exact(
    store: &Storage,
    location: &ManifestLocation,
    range: Range<u64>,
    size: u64,
    etag: &str,
) -> Result<Vec<u8>> {
    let length = usize::try_from(range.end - range.start)
        .map_err(|_| Error::backpressure("manifest range does not fit in usize"))?;
    if length == 0 {
        return Ok(Vec::new());
    }
    let options = ReadOptions {
        span: lance_io::storage::ReadSpan::Range(range.clone()),
        guard: Some(lance_io::storage::ReadGuard::IfMatch(etag.to_owned())),
        ..Default::default()
    };
    let (meta, observed, mut body) = store
        .read_snapshot_stream(&location.path, options)
        .await
        .map_err(|error| match error {
            lance_io::storage::Error::Precondition { .. } => Error::RefConflict {
                message: format!(
                    "manifest {} changed while reading its index section",
                    location.path
                ),
            },
            _ => Error::from(error),
        })?;
    if observed != range || meta.size != size || meta.e_tag.as_deref() != Some(etag) {
        return Err(Error::RefConflict {
            message: format!(
                "manifest {} changed while reading its index section",
                location.path
            ),
        });
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|error| {
        Error::backpressure(format!("cannot allocate admitted index listing: {error}"))
    })?;
    while let Some(chunk) = body.try_next().await? {
        if chunk.len() > length - bytes.len() {
            return Err(bad_listing("range returned more bytes than admitted"));
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() != length {
        return Err(bad_listing("range ended before its declared length"));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use lance_table::format::pb;
    use lance_table::io::commit::ManifestNamingScheme;
    use prost::Message;

    use super::*;

    #[derive(Debug, Default)]
    struct Budget(Arc<AtomicU64>);

    struct Lease(Arc<AtomicU64>, u64);

    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.fetch_sub(self.1, Ordering::Relaxed);
        }
    }

    impl PayloadReadBudget for Budget {
        fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>> {
            self.0.fetch_add(bytes, Ordering::Relaxed);
            Ok(Box::new(Lease(self.0.clone(), bytes)))
        }
    }

    async fn put_section(
        store: &Storage,
        indices: Vec<pb::IndexMetadata>,
    ) -> Result<ManifestLocation> {
        let section = pb::IndexSection { indices }.encode_to_vec();
        let mut object = Vec::new();
        object.extend_from_slice(&(section.len() as u32).to_le_bytes());
        object.extend_from_slice(&section);
        let manifest_offset = object.len() as u64;
        object.extend_from_slice(&0_u32.to_le_bytes());
        object.extend_from_slice(&manifest_offset.to_le_bytes());
        object.extend_from_slice(&[0; 4]);
        object.extend_from_slice(MAGIC);
        let path = "admitted-index.manifest".into();
        store.put(&path, &object).await?;
        let meta = store.stat(&path).await?;
        Ok(ManifestLocation {
            version: 1,
            path,
            size: Some(meta.size),
            e_tag: meta.e_tag,
            identity: None,
            last_modified: None,
            naming_scheme: ManifestNamingScheme::V2,
        })
    }

    #[tokio::test]
    async fn raw_listing_is_generation_bound_and_refuses_fragment_reuse() -> Result<()> {
        let store = Storage::memory();
        let budget = Budget::default();
        let id = Uuid::new_v4();
        let selected = pb::IndexMetadata {
            uuid: Some(pb::Uuid {
                uuid: id.as_bytes().to_vec(),
            }),
            name: "text_fts".into(),
            ..Default::default()
        };
        let location = put_section(&store, vec![selected.clone()]).await?;
        let raw = AdmittedIndexSection::open(&store, &location, 0, &budget).await?;
        assert!(budget.0.load(Ordering::Relaxed) > 0);
        assert_eq!(raw.find(id)?, Some(selected.encode_to_vec().as_slice()));
        assert!(raw.find(Uuid::new_v4())?.is_none());
        drop(raw);
        assert_eq!(budget.0.load(Ordering::Relaxed), 0);

        let fri = put_section(
            &store,
            vec![
                selected,
                pb::IndexMetadata {
                    name: FRAG_REUSE_INDEX_NAME.to_owned(),
                    ..Default::default()
                },
            ],
        )
        .await?;
        assert!(matches!(
            AdmittedIndexSection::open(&store, &location, 0, &budget).await,
            Err(Error::RefConflict { .. })
        ));
        assert!(matches!(
            AdmittedIndexSection::open(&store, &fri, 0, &budget).await,
            Err(error) if error.is_backpressure()
        ));
        assert_eq!(budget.0.load(Ordering::Relaxed), 0);
        Ok(())
    }
}
