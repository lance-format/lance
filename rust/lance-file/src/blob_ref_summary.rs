// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optional, file-local Managed Blob reference index. All integers are little-endian.
//! `LBRS | version:u16 | flags:u16 | CRC32C(payload):u32` precedes the payload:
//! `field_count:u32`, then `field_id:i32 | object_count:u32` and that field's objects.
//! Each object is `kind:u8 | blob_id:u32 | uri_len:u32 | uri:utf8 | has_size:u8 |
//! [object_size:u64] | max_end:u64`. Counts exclude omitted fields. No trailing bytes.

use std::collections::BTreeMap;

use bytes::{Buf, BufMut, Bytes};
use lance_core::datatypes::{BlobKind, Schema};

use crate::raw_section::crc32c_bytes;
use crate::reader::FileReader;

pub(crate) const PREFIX: &str = "lance:blob_v2_ref_summary_";
pub(crate) const KEY: &str = "lance:blob_v2_ref_summary_v1";
const HEADER: &[u8] = b"LBRS\x01\x00\x00\x00";

pub(crate) fn strip(schema: &mut Schema) {
    schema.metadata.retain(|key, _| !key.starts_with(PREFIX));
}

/// Complete references per Lance field ID. A missing field requires a scan,
/// while an empty map proves the field contains no Managed references.
pub type ManagedBlobRefSummary = BTreeMap<i32, BTreeMap<ManagedBlobObject, ManagedBlobExtent>>;

/// Physical descriptor identity, before resolving the file's table base.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ManagedBlobObject {
    /// None for kind 4, Some for kind 5 (including explicit base zero).
    pub base_id: Option<u32>,
    /// Raw relative URI, without path normalization.
    pub blob_uri: String,
}

/// Byte accounting for one object referenced by a field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ManagedBlobExtent {
    /// Full length when known to the writer, otherwise None for reused ranges.
    pub object_size: Option<u64>,
    /// Largest exclusive range end in this field, a lower bound on object size.
    pub max_end: u64,
}

impl FileReader {
    /// Read the optional Managed Blob index without reading column pages.
    /// Missing or invalid summaries return None. Scan any field absent from the index.
    ///
    /// ```
    /// # async fn example(reader: &lance_file::reader::FileReader, field_id: i32) -> lance_core::Result<()> {
    /// let summary = reader.read_managed_blob_ref_summary().await?;
    /// let needs_scan = summary.as_ref().is_none_or(|fields| !fields.contains_key(&field_id));
    /// # Ok(()) }
    /// ```
    pub async fn read_managed_blob_ref_summary(
        &self,
    ) -> lance_core::Result<Option<ManagedBlobRefSummary>> {
        let Some(index) = self
            .schema()
            .metadata
            .get(KEY)
            .and_then(|value| value.parse::<u32>().ok())
        else {
            return Ok(None);
        };
        if index == 0 || index as usize >= self.metadata().file_buffers.len() {
            return Ok(None);
        }
        Ok(decode(&self.read_global_buffer(index).await?))
    }
}

pub(crate) fn encode(summary: &ManagedBlobRefSummary) -> Option<Bytes> {
    if summary.is_empty() {
        return None;
    }
    let mut bytes = HEADER.to_vec();
    bytes.put_u32_le(0);
    bytes.put_u32_le(summary.len().try_into().ok()?);
    for (&id, objects) in summary {
        bytes.put_i32_le(id);
        bytes.put_u32_le(objects.len().try_into().ok()?);
        for (object, extent) in objects {
            let kind = if object.base_id.is_some() {
                BlobKind::ManagedWithBase
            } else {
                BlobKind::Managed
            };
            bytes.put_u8(kind as u8);
            bytes.put_u32_le(object.base_id.unwrap_or_default());
            bytes.put_u32_le(object.blob_uri.len().try_into().ok()?);
            bytes.extend_from_slice(object.blob_uri.as_bytes());
            bytes.put_u8(extent.object_size.is_some().into());
            if let Some(size) = extent.object_size {
                bytes.put_u64_le(size);
            }
            bytes.put_u64_le(extent.max_end);
        }
    }
    let checksum = crc32c_bytes(&bytes[12..]);
    bytes[8..12].copy_from_slice(&checksum.to_le_bytes());
    Some(bytes.into())
}

pub(crate) fn decode(bytes: &[u8]) -> Option<ManagedBlobRefSummary> {
    let mut data = bytes.strip_prefix(HEADER)?;
    let checksum = data.try_get_u32_le().ok()?;
    if crc32c_bytes(data) != checksum {
        return None;
    }
    // Never reserve memory from unchecked counts or lengths.
    let mut summary = ManagedBlobRefSummary::new();
    for _ in 0..data.try_get_u32_le().ok()? {
        let id = data.try_get_i32_le().ok()?;
        let mut objects = BTreeMap::new();
        for _ in 0..data.try_get_u32_le().ok()? {
            let kind = BlobKind::try_from(*data.split_off_first()?).ok()?;
            let blob_id = data.try_get_u32_le().ok()?;
            let base_id = match kind {
                BlobKind::Managed if blob_id == 0 => None,
                BlobKind::ManagedWithBase => Some(blob_id),
                _ => return None,
            };
            let len = data.try_get_u32_le().ok()? as usize;
            let blob_uri = std::str::from_utf8(data.split_off(..len)?).ok()?.to_owned();
            let object_size = match *data.split_off_first()? {
                0 => None,
                1 => Some(data.try_get_u64_le().ok()?),
                _ => return None,
            };
            let max_end = data.try_get_u64_le().ok()?;
            lance_core::utils::blob::validate_managed_reference(&blob_uri, 0, max_end).ok()?;
            if object_size.is_some_and(|size| size < max_end) {
                return None;
            }
            let object = ManagedBlobObject { base_id, blob_uri };
            if objects
                .insert(
                    object,
                    ManagedBlobExtent {
                        object_size,
                        max_end,
                    },
                )
                .is_some()
            {
                return None;
            }
        }
        if summary.insert(id, objects).is_some() {
            return None;
        }
    }
    (data.is_empty() && !summary.is_empty()).then_some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FsFixture, open_lance_file};
    use crate::version::ConcreteFileVersion;
    use crate::versions::create_writer;
    use arrow_array::record_batch;
    use rstest::rstest;

    #[test]
    fn summary_v1_distinguishes_implicit_and_explicit_zero() {
        // Independent wire fixture. Both objects have URI "a" and wire ID zero.
        let bytes = b"LBRS\x01\0\0\0\xcc\xdd\x92\x54\
            \x01\0\0\0\x07\0\0\0\x02\0\0\0\
            \x04\0\0\0\0\x01\0\0\0a\x01\x10\0\0\0\0\0\0\0\x09\0\0\0\0\0\0\0\
            \x05\0\0\0\0\x01\0\0\0a\0\x03\0\0\0\0\0\0\0";
        let object = |base_id| ManagedBlobObject {
            base_id,
            blob_uri: "a".into(),
        };
        let objects = BTreeMap::from([
            (
                object(None),
                ManagedBlobExtent {
                    object_size: Some(16),
                    max_end: 9,
                },
            ),
            (
                object(Some(0)),
                ManagedBlobExtent {
                    object_size: None,
                    max_end: 3,
                },
            ),
        ]);
        let summary = BTreeMap::from([(7, objects)]);
        assert_eq!(encode(&summary).unwrap().as_ref(), bytes);
        assert_eq!(decode(bytes), Some(summary));
    }

    #[rstest]
    #[case::magic(Some(0), 1)]
    #[case::version(Some(4), 1)]
    #[case::flags(Some(6), 1)]
    #[case::checksum(Some(8), 1)]
    #[case::truncated(None, 1)]
    #[case::out_of_bounds(None, 2)]
    #[case::schema_buffer(None, 0)]
    #[tokio::test]
    async fn invalid_summary_falls_back(#[case] corrupt_byte: Option<usize>, #[case] index: u32) {
        let fs = FsFixture::default();
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_3,
            fs.object_store.create(&fs.tmp_path).await.unwrap(),
            schema,
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let mut bytes = encode(&BTreeMap::from([(0, BTreeMap::new())]))
            .unwrap()
            .to_vec();
        assert!(decode(&bytes).is_some());
        if let Some(offset) = corrupt_byte {
            bytes[offset] ^= 1;
        } else if index == 1 {
            // A valid checksum must not mask a truncated entry.
            bytes.pop();
            let crc = crc32c_bytes(&bytes[12..]);
            bytes[8..12].copy_from_slice(&crc.to_le_bytes());
        }
        writer.add_global_buffer(bytes.into()).await.unwrap();
        let crate::writer::FileWriter::V2_3(inner) = &mut writer else {
            unreachable!()
        };
        inner.set_blob_ref_summary_index(index);
        writer.finish().await.unwrap();
        let reader = open_lance_file(&fs, Default::default(), Default::default()).await;
        assert_eq!(reader.schema().metadata[KEY], index.to_string());
        assert_eq!(reader.read_managed_blob_ref_summary().await.unwrap(), None);
    }

    #[tokio::test]
    async fn rewrite_drops_inherited_summary_locators() {
        let fs = FsFixture::default();
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_2,
            fs.object_store.create(&fs.tmp_path).await.unwrap(),
            schema,
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer
            .add_global_buffer(Bytes::from_static(b"other"))
            .await
            .unwrap();
        writer
            .finish_with_managed_blob_ref_summary(&BTreeMap::from([(0, BTreeMap::new())]))
            .await
            .unwrap();
        let reader = open_lance_file(&fs, Default::default(), Default::default()).await;
        let mut inherited = reader.schema().as_ref().clone();
        assert_eq!(inherited.metadata[KEY], "2");
        inherited
            .metadata
            .insert("lance:blob_v2_ref_summary_v9".into(), "3".into());
        let out = FsFixture::default();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_3,
            out.object_store.create(&out.tmp_path).await.unwrap(),
            inherited,
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.add_schema_metadata(KEY, "1");
        writer
            .finish_with_managed_blob_ref_summary(&BTreeMap::new())
            .await
            .unwrap();
        let reader = open_lance_file(&out, Default::default(), Default::default()).await;
        assert!(reader.schema().metadata.is_empty());
        assert_eq!(reader.metadata().file_buffers.len(), 1);
        assert_eq!(reader.read_managed_blob_ref_summary().await.unwrap(), None);
    }
}
