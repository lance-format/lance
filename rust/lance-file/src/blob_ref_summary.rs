// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optional, file-local Managed Blob reference index. All integers are little-endian.
//! `LBRS | version:u16 | flags:u16 | CRC32C(payload):u32` precedes the payload:
//! `field_count:u32`, then `field_id:i32 | object_count:u32` and that field's objects.
//! Each object is `kind:u8 | blob_id:u32 | uri_len:u32 | uri:utf8 | has_size:u8 |
//! [object_size:u64] | max_end:u64`. Counts exclude omitted fields. No trailing bytes.

use std::collections::BTreeMap;

use bytes::{Buf, BufMut, Bytes};
use lance_core::datatypes::{BlobKind, FieldId, Schema};

use crate::raw_section::crc32c_bytes;
use crate::reader::{
    FileReader, chunked_read, file_context,
    structural::{has_blob_v2_descriptor_layout, stored_physical_fields},
};
use lance_encoding::{
    decoder::PageEncoding,
    format::{
        metadata::{
            compressive_encoding::Compression, page_layout::Layout,
            variable_packed_struct::field_encoding::Layout as PackedLayout,
        },
        pb23::value_plane::Codec,
    },
};
use lance_io::scheduler::FileScheduler;

pub(crate) const PREFIX: &str = "lance:blob_v2_ref_summary";
pub(crate) const KEY: &str = "lance:blob_v2_ref_summary_v1";
const HEADER: &[u8] = b"LBRS\x01\x00\x00\x00";

pub(crate) fn strip(schema: &mut Schema) {
    schema.metadata.retain(|key, _| !key.starts_with(PREFIX));
}

/// Managed blob objects referenced by one field, keyed by descriptor.
pub type ManagedBlobObjects = BTreeMap<ManagedBlobObject, ManagedBlobExtent>;

/// Complete references keyed by file-local field IDs from the file's footer schema.
///
/// Merge, overwrite or import may remap manifest IDs in `DataFile.fields`. Translate
/// them through physical column indices before lookup, or scan if unmappable.
/// A missing field requires a scan. An empty summary proves absence of Managed
/// references.
///
/// The keys are field IDs, not column positions. A summary keyed by physical columns is
/// a [`PhysicalBlobRefSummary`]; neither type can be used where the other is expected.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FieldIdBlobRefSummary(BTreeMap<FieldId, ManagedBlobObjects>);

/// Complete references keyed by physical column index within one file.
///
/// A physical column is what `DataFile.column_indices` maps a manifest field slot to,
/// which is the form cleanup needs once manifest IDs have been remapped. This is only
/// built by the remap that validates the file layout, so a field ID cannot end up here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhysicalBlobRefSummary(BTreeMap<i32, ManagedBlobObjects>);

#[deprecated(
    note = "use FieldIdBlobRefSummary or PhysicalBlobRefSummary; field IDs and physical columns are different key spaces"
)]
pub type ManagedBlobRefSummary = FieldIdBlobRefSummary;

impl FieldIdBlobRefSummary {
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The objects referenced by `field_id`, or None when the field is absent.
    pub fn get(&self, field_id: FieldId) -> Option<&ManagedBlobObjects> {
        self.0.get(&field_id)
    }

    pub fn contains_key(&self, field_id: FieldId) -> bool {
        self.0.contains_key(&field_id)
    }

    pub fn insert(
        &mut self,
        field_id: FieldId,
        objects: ManagedBlobObjects,
    ) -> Option<ManagedBlobObjects> {
        self.0.insert(field_id, objects)
    }

    /// The objects referenced by `field_id`, created empty when absent.
    pub fn get_or_insert_default(&mut self, field_id: FieldId) -> &mut ManagedBlobObjects {
        self.0.entry(field_id).or_default()
    }

    pub fn iter(&self) -> impl Iterator<Item = (FieldId, &ManagedBlobObjects)> {
        self.0
            .iter()
            .map(|(&field_id, objects)| (field_id, objects))
    }

    pub fn values(&self) -> impl Iterator<Item = &ManagedBlobObjects> {
        self.0.values()
    }

    pub(crate) fn remove(&mut self, field_id: FieldId) -> Option<ManagedBlobObjects> {
        self.0.remove(&field_id)
    }
}

impl From<BTreeMap<FieldId, ManagedBlobObjects>> for FieldIdBlobRefSummary {
    fn from(fields: BTreeMap<FieldId, ManagedBlobObjects>) -> Self {
        Self(fields)
    }
}

impl<const N: usize> From<[(FieldId, ManagedBlobObjects); N]> for FieldIdBlobRefSummary {
    fn from(fields: [(FieldId, ManagedBlobObjects); N]) -> Self {
        Self(fields.into_iter().collect())
    }
}

impl FromIterator<(FieldId, ManagedBlobObjects)> for FieldIdBlobRefSummary {
    fn from_iter<T: IntoIterator<Item = (FieldId, ManagedBlobObjects)>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl PhysicalBlobRefSummary {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The objects referenced by `column`, or None when the column has no summary.
    pub fn get(&self, column: i32) -> Option<&ManagedBlobObjects> {
        self.0.get(&column)
    }

    pub fn contains_key(&self, column: i32) -> bool {
        self.0.contains_key(&column)
    }

    pub fn iter(&self) -> impl Iterator<Item = (i32, &ManagedBlobObjects)> {
        self.0.iter().map(|(&column, objects)| (column, objects))
    }

    pub fn values(&self) -> impl Iterator<Item = &ManagedBlobObjects> {
        self.0.values()
    }

    pub(crate) fn insert(&mut self, column: i32, objects: ManagedBlobObjects) {
        self.0.insert(column, objects);
    }

    pub(crate) fn remove(&mut self, column: i32) -> Option<ManagedBlobObjects> {
        self.0.remove(&column)
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(i32) -> bool) {
        self.0.retain(|&column, _| keep(column));
    }
}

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

fn physical_summary(
    schema: &Schema,
    count: u32,
    mut fields: FieldIdBlobRefSummary,
) -> Option<PhysicalBlobRefSummary> {
    let stored = stored_physical_fields(schema, count).ok()?;
    // Two incorrect packing markers can cancel in the total column count.
    if stored
        .iter()
        .any(|f| f.is_packed_struct() && !f.is_blob_v2())
    {
        return None;
    }
    let mut ids = std::collections::HashSet::new();
    if stored
        .iter()
        .any(|field| !field.id.is_schema() || !ids.insert(field.id))
    {
        return None;
    }
    let mut columns = PhysicalBlobRefSummary::default();
    for (index, field) in stored.into_iter().enumerate() {
        if field.is_blob_v2()
            && field.is_packed_struct()
            && has_blob_v2_descriptor_layout(field)
            && let Some(objects) = fields.remove(field.id)
        {
            columns.insert(i32::try_from(index).ok()?, objects);
        }
    }
    Some(columns)
}

fn is_descriptor_page(page: &PageEncoding) -> bool {
    let encoding = match page {
        PageEncoding::Structural(layout) => match &layout.layout {
            Some(Layout::FullZipLayout(zip)) => zip.value_compression.as_ref(),
            _ => None,
        },
        PageEncoding::Planar(layout) => match layout.values.as_ref().and_then(|v| v.codec.as_ref())
        {
            Some(Codec::Zipped(zip)) => zip.compression.as_ref(),
            _ => None,
        },
        _ => None,
    };
    let Some(Compression::VariablePackedStruct(packed)) =
        encoding.and_then(|e| e.compression.as_ref())
    else {
        return false;
    };
    // kind, position, size, blob_id, blob_uri. A constant can occupy zero bits.
    packed.fields.len() == 5
        && packed
            .fields
            .iter()
            .zip([8, 64, 64, 32, 0])
            .all(|(field, width)| match field.layout {
                Some(PackedLayout::BitsPerValue(0)) => matches!(
                    field.value.as_ref().and_then(|v| v.compression.as_ref()),
                    Some(Compression::Constant(_))
                ),
                Some(PackedLayout::BitsPerValue(bits)) => bits == width,
                Some(PackedLayout::BitsPerLength(_)) => width == 0,
                None => false,
            })
}

fn summary_index(schema: &Schema, count: usize) -> Option<u32> {
    let index = schema.metadata.get(KEY)?.parse::<u32>().ok()?;
    (index != 0 && (index as usize) < count).then_some(index)
}

impl FileReader {
    /// Look up a physical column using only the stored schema and global buffers.
    /// Returns None when the column cannot be mapped or has no valid summary.
    ///
    /// ```
    /// # async fn example(file: &lance_io::scheduler::FileScheduler) -> lance_core::Result<()> {
    /// let refs = lance_file::reader::FileReader::read_managed_blob_column_summary(file, 0).await?;
    /// # Ok(()) }
    /// ```
    pub async fn read_managed_blob_column_summary(
        file: &FileScheduler,
        column: i32,
    ) -> lance_core::Result<Option<ManagedBlobObjects>> {
        Ok(Self::read_managed_blob_columns(file, usize::MAX)
            .await?
            .remove(column))
    }

    /// Read the index once, keyed by physical column. Missing columns require
    /// descriptor scans. Skip oversized buffers before allocating or decoding.
    ///
    /// ```
    /// # async fn example(file: &lance_io::scheduler::FileScheduler) -> lance_core::Result<()> {
    /// let columns = lance_file::reader::FileReader::read_managed_blob_columns(file, 1 << 20).await?;
    /// # Ok(()) }
    /// ```
    pub async fn read_managed_blob_columns(
        file: &FileScheduler,
        budget: usize,
    ) -> lance_core::Result<PhysicalBlobRefSummary> {
        let (schema, buffers, version, footer) = Self::read_schema_layout(file)
            .await
            .map_err(file_context(file))?;
        let Some(index) = summary_index(&schema, buffers.len()) else {
            return Ok(Default::default());
        };
        if !matches!(
            version,
            crate::version::ConcreteFileVersion::V2_2 | crate::version::ConcreteFileVersion::V2_3
        ) {
            return Ok(Default::default());
        }
        let range = buffers[index as usize]
            .checked_range(index as usize, file.reader().size_u64().await?)?;
        // Allow for tree nodes, including sparsely populated per-field maps.
        if range.end - range.start > (budget / 64) as u64 {
            return Ok(Default::default());
        }
        let bytes = chunked_read::read_range_chunked_scheduler(file, range, 0).await?;
        let Some(mut summaries) =
            decode(&bytes).and_then(|fields| physical_summary(&schema, footer.num_columns, fields))
        else {
            return Ok(Default::default());
        };
        let metadata = footer.column_meta_start..footer.global_buff_offsets_start;
        if summaries.is_empty() || metadata.end - metadata.start > (budget / 8) as u64 {
            return Ok(Default::default());
        }
        let bytes = chunked_read::read_range_chunked_scheduler(file, metadata, 0).await?;
        let Ok(columns) = Self::read_all_column_metadata(bytes, &footer) else {
            return Ok(Default::default());
        };
        let projection = crate::versions::read_projection(version)?;
        let Some(decode_column) = projection.structural_column_decoder() else {
            return Ok(Default::default());
        };
        summaries.retain(|index| {
            decode_column(index as u32, &columns[index as usize]).is_ok_and(|column| {
                matches!(
                    column.encoding.column_encoding,
                    Some(lance_encoding::format::pb::column_encoding::ColumnEncoding::Values(()))
                ) && !column.page_infos.is_empty()
                    && column
                        .page_infos
                        .iter()
                        .all(|page| is_descriptor_page(&page.encoding))
            })
        });
        Ok(summaries)
    }

    /// Read the optional Managed Blob index without reading column pages.
    /// Keys are file-local field IDs from this reader's footer schema. After a
    /// merge, overwrite or import remaps `DataFile.fields`, translate manifest IDs
    /// via physical column indices. Scan if the mapping is ambiguous or missing,
    /// even if a manifest ID happens to match a key. Missing or invalid summaries
    /// return None. Scan any field absent from the index.
    ///
    /// ```
    /// # async fn example(reader: &lance_file::reader::FileReader, file_field_id: lance_core::FieldId) -> lance_core::Result<()> {
    /// let summary = reader.read_managed_blob_ref_summary().await?;
    /// let needs_scan = summary.as_ref().is_none_or(|fields| !fields.contains_key(file_field_id));
    /// # Ok(()) }
    /// ```
    pub async fn read_managed_blob_ref_summary(
        &self,
    ) -> lance_core::Result<Option<FieldIdBlobRefSummary>> {
        let Some(index) = summary_index(self.schema(), self.metadata().file_buffers.len()) else {
            return Ok(None);
        };
        Ok(decode(&self.read_global_buffer(index).await?))
    }
}

pub(crate) fn encode(summary: &FieldIdBlobRefSummary) -> Option<Bytes> {
    if summary.is_empty() {
        return None;
    }
    let mut bytes = HEADER.to_vec();
    bytes.put_u32_le(0);
    bytes.put_u32_le(summary.len().try_into().ok()?);
    for (id, objects) in summary.iter() {
        bytes.put_i32_le(id.get());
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

pub(crate) fn decode(bytes: &[u8]) -> Option<FieldIdBlobRefSummary> {
    let mut data = bytes.strip_prefix(HEADER)?;
    let checksum = data.try_get_u32_le().ok()?;
    if crc32c_bytes(data) != checksum {
        return None;
    }
    // Never reserve memory from unchecked counts or lengths.
    let mut summary = FieldIdBlobRefSummary::new();
    for _ in 0..data.try_get_u32_le().ok()? {
        let id = FieldId::from(data.try_get_i32_le().ok()?);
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
    fn physical_columns_use_only_file_local_ids() {
        let batch = record_batch!(("a", Int32, [1]), ("b", Int32, [2])).unwrap();
        let mut schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        schema.fields[0].id = FieldId::from(1);
        schema.fields[1].id = FieldId::from(0);
        let empty = || FieldIdBlobRefSummary::from([(FieldId::from(0), BTreeMap::new())]);
        assert!(physical_summary(&schema, 1, empty()).is_none());
        assert!(physical_summary(&schema, 2, empty()).unwrap().is_empty());
        schema.fields[0].id = FieldId::from(0);
        assert!(physical_summary(&schema, 2, empty()).is_none());
    }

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
        let summary = FieldIdBlobRefSummary::from([(FieldId::from(7), objects)]);
        assert_eq!(encode(&summary).unwrap().as_ref(), bytes);
        assert_eq!(decode(bytes), Some(summary));
    }

    #[rstest]
    #[case::duplicate_field(0, 2, &[7, 0, 0, 0, 0, 0, 0, 0])]
    #[case::duplicate_object(8, 2, OBJECT)]
    #[case::invalid_kind(12, 255, &[])]
    #[case::implicit_nonzero_id(13, 1, &[])]
    #[case::invalid_utf8(21, 255, &[])]
    #[case::invalid_has_size(22, 2, &[])]
    #[case::huge_field_count(3, 255, &[])]
    #[case::huge_object_count(11, 255, &[])]
    #[case::huge_uri_length(20, 255, &[])]
    #[case::trailing_bytes(0, 1, &[0])]
    #[case::short_object(23, 8, &[])]
    fn malformed_summary_payload(#[case] offset: usize, #[case] value: u8, #[case] suffix: &[u8]) {
        // One field (7), one implicit object ("a"), size 16, end 9.
        let mut bytes = HEADER.to_vec();
        bytes.put_u32_le(0);
        bytes.put_u32_le(1);
        bytes.put_i32_le(7);
        bytes.put_u32_le(1);
        bytes.extend_from_slice(OBJECT);
        let crc = crc32c_bytes(&bytes[12..]);
        bytes[8..12].copy_from_slice(&crc.to_le_bytes());
        assert!(decode(&bytes).is_some());
        bytes[12 + offset] = value;
        bytes.extend_from_slice(suffix);
        let crc = crc32c_bytes(&bytes[12..]);
        bytes[8..12].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(decode(&bytes), None);
    }

    const OBJECT: &[u8] = b"\x04\0\0\0\0\x01\0\0\0a\x01\x10\0\0\0\0\0\0\0\x09\0\0\0\0\0\0\0";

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
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            schema,
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let mut bytes = encode(&FieldIdBlobRefSummary::from([(
            FieldId::from(0),
            BTreeMap::new(),
        )]))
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
    async fn summary_read_propagates_io_error() {
        use lance_core::{Error, Result};
        use std::{ops::Range, sync::Arc};

        #[derive(Debug)]
        struct FailSummaryRead(Range<u64>);
        impl lance_encoding::EncodingsIo for FailSummaryRead {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _: u64,
            ) -> futures::future::BoxFuture<'static, Result<Vec<Bytes>>> {
                assert_eq!(ranges, std::slice::from_ref(&self.0));
                Box::pin(async { Err(Error::io("summary read failed".to_string())) })
            }
        }
        let fs = FsFixture::default();
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_3,
            fs.storage.create(&fs.tmp_path).await.unwrap(),
            Schema::try_from(batch.schema_ref().as_ref()).unwrap(),
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer
            .finish_with_managed_blob_ref_summary(&[(FieldId::from(0), BTreeMap::new())].into())
            .await
            .unwrap();
        let reader = open_lance_file(&fs, Default::default(), Default::default()).await;
        let metadata = reader.metadata().without_retained_global_buffers();
        let buffer = &metadata.file_buffers[1];
        let reader = FileReader::try_open_with_file_metadata(
            Arc::new(FailSummaryRead(
                buffer.position..buffer.position + buffer.size,
            )),
            (*fs.tmp_path).clone(),
            None,
            Default::default(),
            metadata,
            &crate::testing::test_cache(),
            Default::default(),
        )
        .await
        .unwrap();
        let error = reader.read_managed_blob_ref_summary().await.unwrap_err();
        assert!(error.to_string().contains("summary read failed"));
    }

    #[tokio::test]
    async fn rewrite_drops_inherited_summary_locators() {
        let fs = FsFixture::default();
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_2,
            fs.storage.create(&fs.tmp_path).await.unwrap(),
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
            .finish_with_managed_blob_ref_summary(&[(FieldId::from(0), BTreeMap::new())].into())
            .await
            .unwrap();
        let reader = open_lance_file(&fs, Default::default(), Default::default()).await;
        let mut inherited = reader.schema().as_ref().clone();
        assert_eq!(inherited.metadata[KEY], "2");
        let reserved = ["lance:blob_v2_ref_summary", "lance:blob_v2_ref_summary_v99"];
        for key in reserved {
            inherited.metadata.insert(key.into(), "3".into());
        }
        let out = FsFixture::default();
        let mut writer = create_writer(
            ConcreteFileVersion::V2_3,
            out.storage.create(&out.tmp_path).await.unwrap(),
            inherited,
            Default::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        for key in reserved.into_iter().chain([KEY]) {
            writer.add_schema_metadata(key, "1");
        }
        writer
            .finish_with_managed_blob_ref_summary(&FieldIdBlobRefSummary::new())
            .await
            .unwrap();
        let reader = open_lance_file(&out, Default::default(), Default::default()).await;
        assert!(reader.schema().metadata.is_empty());
        assert_eq!(reader.metadata().file_buffers.len(), 1);
        assert_eq!(reader.read_managed_blob_ref_summary().await.unwrap(), None);
    }
}
