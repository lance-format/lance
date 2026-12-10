// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{Array, BinaryArray, RecordBatch, UInt64Array};
use geo_traits::{CoordTrait, RectTrait};
use geoarrow_array::array::{RectArray, from_arrow_array};
use geoarrow_array::{GeoArrowArray, GeoArrowArrayAccessor};
use lance_core::cache::{
    CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
    KeyBuilder,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_select::{RowAddrTreeMap, RowSetOps};

use crate::bbox::{BoundingBox, bounding_box};
use crate::rtree::{RTREE_NULLS_NAME, RTREE_PAGES_NAME};

const CACHE_ENTRY_TAG_PAGE: u8 = 0;
const CACHE_ENTRY_TAG_NULLS: u8 = 1;

#[derive(Debug, Clone)]
pub enum RTreeCacheKey {
    Page(u64),
    Nulls,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub(super) struct DecodedRTreePage {
    minx: Box<[f64]>,
    miny: Box<[f64]>,
    maxx: Box<[f64]>,
    maxy: Box<[f64]>,
    ids: Box<[u64]>,
}

impl DecodedRTreePage {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }

    pub(super) fn from_batch(batch: &RecordBatch) -> Result<Self> {
        if batch.num_columns() != 2 {
            return Err(Error::corrupt_file_named(
                RTREE_PAGES_NAME,
                format!(
                    "expected 2 columns in RTree page batch, found {}",
                    batch.num_columns()
                ),
            ));
        }

        let id_array = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                Error::corrupt_file_named(RTREE_PAGES_NAME, "expected UInt64Array for RTree ids")
            })?;
        if id_array.null_count() != 0 {
            return Err(Error::corrupt_file_named(
                RTREE_PAGES_NAME,
                "RTree page id column contains nulls",
            ));
        }

        let geo_array = from_arrow_array(batch.column(0).as_ref(), batch.schema().field(0))
            .map_err(|e| {
                Error::index(format!(
                    "Construct GeoArrowArray from an Arrow Array failed: {}",
                    e
                ))
            })?;
        let owned_rect_array;
        let rect_array = match geo_array.as_any().downcast_ref::<RectArray>() {
            Some(rects) => rects,
            None => {
                owned_rect_array = bounding_box(geo_array.as_ref())?;
                &owned_rect_array
            }
        };

        let n = rect_array.len();
        if n != id_array.len() {
            return Err(Error::corrupt_file_named(
                RTREE_PAGES_NAME,
                format!(
                    "RTree page column length mismatch: {} rects vs {} ids",
                    n,
                    id_array.len()
                ),
            ));
        }
        if rect_array.logical_null_count() != 0 {
            return Err(Error::corrupt_file_named(
                RTREE_PAGES_NAME,
                "RTree page bbox column contains nulls",
            ));
        }

        let mut minx = Vec::with_capacity(n);
        let mut miny = Vec::with_capacity(n);
        let mut maxx = Vec::with_capacity(n);
        let mut maxy = Vec::with_capacity(n);

        for i in 0..n {
            let rect = rect_array.value(i).map_err(|e| {
                Error::corrupt_file_named(
                    RTREE_PAGES_NAME,
                    format!("failed to read RTree bounding box at row {i}: {e}"),
                )
            })?;
            let lo = rect.min();
            let hi = rect.max();
            let (x0, y0, x1, y1) = (lo.x(), lo.y(), hi.x(), hi.y());
            if x0 <= x1 && y0 <= y1 {
                // Non-inverted, non-NaN bounds preserve identical intersection semantics
                // to `BoundingBox::new_with_rect` (signed-zero bits compare equal).
                minx.push(x0);
                miny.push(y0);
                maxx.push(x1);
                maxy.push(y1);
            } else {
                // Normalize inverted or NaN bounds using the exact same rules as
                // `extract_bounding_boxes` (`BoundingBox::add_rect`).
                let normalized = BoundingBox::new_with_rect(&rect);
                minx.push(normalized.minx());
                miny.push(normalized.miny());
                maxx.push(normalized.maxx());
                maxy.push(normalized.maxy());
            }
        }

        let ids = id_array.values().to_vec().into_boxed_slice();
        Ok(Self {
            minx: minx.into_boxed_slice(),
            miny: miny.into_boxed_slice(),
            maxx: maxx.into_boxed_slice(),
            maxy: maxy.into_boxed_slice(),
            ids,
        })
    }

    #[inline]
    pub(super) fn scan_intersects(&self, bbox: &BoundingBox, mut on_match: impl FnMut(u64)) {
        let q_minx = bbox.minx();
        let q_miny = bbox.miny();
        let q_maxx = bbox.maxx();
        let q_maxy = bbox.maxy();
        let minx = &self.minx;
        let miny = &self.miny;
        let maxx = &self.maxx;
        let maxy = &self.maxy;
        let ids = &self.ids;
        let n = ids.len();
        debug_assert_eq!(minx.len(), n);
        debug_assert_eq!(miny.len(), n);
        debug_assert_eq!(maxx.len(), n);
        debug_assert_eq!(maxy.len(), n);

        for i in 0..n {
            // Exact `BoundingBox::rect_intersects` condition (`bbox.rs:202`):
            // disjoint iff `q.maxx < r.minx || q.maxy < r.miny || q.minx > r.maxx || q.miny > r.maxy`.
            if !(q_maxx < minx[i] || q_maxy < miny[i] || q_minx > maxx[i] || q_miny > maxy[i]) {
                on_match(ids[i]);
            }
        }
    }
}

impl DeepSizeOf for DecodedRTreePage {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.minx.len() * std::mem::size_of::<f64>()
            + self.miny.len() * std::mem::size_of::<f64>()
            + self.maxx.len() * std::mem::size_of::<f64>()
            + self.maxy.len() * std::mem::size_of::<f64>()
            + self.ids.len() * std::mem::size_of::<u64>()
    }
}

fn decode_null_map_exact(bytes: &[u8]) -> Result<RowAddrTreeMap> {
    let mut cursor = bytes;
    let null_map = RowAddrTreeMap::deserialize_from(&mut cursor)?;
    if !cursor.is_empty() {
        return Err(Error::corrupt_file_named(
            RTREE_NULLS_NAME,
            format!("trailing {} bytes in RTree null map", cursor.len()),
        ));
    }
    Ok(null_map)
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq))]
enum RTreeCacheEntry {
    Page(DecodedRTreePage),
    Nulls(Arc<RowAddrTreeMap>),
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub struct RTreeCacheValue(RTreeCacheEntry);

impl RTreeCacheValue {
    pub(super) fn from_page_batch(batch: &RecordBatch) -> Result<Self> {
        Ok(Self(RTreeCacheEntry::Page(DecodedRTreePage::from_batch(
            batch,
        )?)))
    }

    pub(super) fn from_nulls_batch(batch: &RecordBatch) -> Result<Self> {
        if batch.num_columns() != 1 {
            return Err(Error::corrupt_file_named(
                RTREE_NULLS_NAME,
                format!(
                    "expected 1 column in RTree nulls batch, found {}",
                    batch.num_columns()
                ),
            ));
        }
        let null_map = match batch.num_rows() {
            0 => RowAddrTreeMap::default(),
            1 => {
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<BinaryArray>()
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            RTREE_NULLS_NAME,
                            "expected BinaryArray for RTree nulls column",
                        )
                    })?;
                if col.is_null(0) {
                    return Err(Error::corrupt_file_named(
                        RTREE_NULLS_NAME,
                        "RTree nulls bitmap value is null",
                    ));
                }
                decode_null_map_exact(col.value(0))?
            }
            rows => {
                return Err(Error::corrupt_file_named(
                    RTREE_NULLS_NAME,
                    format!("expected at most 1 row in RTree nulls batch, found {rows}"),
                ));
            }
        };
        Ok(Self(RTreeCacheEntry::Nulls(Arc::new(null_map))))
    }

    pub(super) fn as_page(&self) -> Result<&DecodedRTreePage> {
        match &self.0 {
            RTreeCacheEntry::Page(page) => Ok(page),
            RTreeCacheEntry::Nulls(_) => Err(Error::internal(
                "unexpected RTree nulls cache entry for page key",
            )),
        }
    }

    pub(super) fn as_nulls(&self) -> Result<&Arc<RowAddrTreeMap>> {
        match &self.0 {
            RTreeCacheEntry::Nulls(nulls) => Ok(nulls),
            RTreeCacheEntry::Page(_) => Err(Error::internal(
                "unexpected RTree page cache entry for nulls key",
            )),
        }
    }
}

impl DeepSizeOf for RTreeCacheValue {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        match &self.0 {
            RTreeCacheEntry::Page(page) => page.deep_size_of_children(context),
            RTreeCacheEntry::Nulls(nulls) => nulls.deep_size_of_children(context),
        }
    }
}

fn write_f64_raw(writer: &mut CacheEntryWriter<'_>, values: &[f64]) -> Result<()> {
    let mut buf = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    writer.write_raw(&buf)
}

fn write_u64_raw(writer: &mut CacheEntryWriter<'_>, values: &[u64]) -> Result<()> {
    let mut buf = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    writer.write_raw(&buf)
}

fn decode_f64_raw(bytes: &[u8], expected_len: usize) -> Result<Box<[f64]>> {
    if bytes.len() != expected_len * std::mem::size_of::<f64>() {
        return Err(Error::io(format!(
            "invalid RTree cached coordinate slice length: expected {} bytes, got {}",
            expected_len * std::mem::size_of::<f64>(),
            bytes.len()
        )));
    }
    let out: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect();
    Ok(out.into_boxed_slice())
}

fn decode_u64_raw(bytes: &[u8], expected_len: usize) -> Result<Box<[u64]>> {
    if bytes.len() != expected_len * std::mem::size_of::<u64>() {
        return Err(Error::io(format!(
            "invalid RTree cached id slice length: expected {} bytes, got {}",
            expected_len * std::mem::size_of::<u64>(),
            bytes.len()
        )));
    }
    let out: Vec<u64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| u64::from_le_bytes(*chunk))
        .collect();
    Ok(out.into_boxed_slice())
}

impl CacheCodecImpl for RTreeCacheValue {
    const TYPE_ID: &'static str = "lance.scalar.RTreeCacheValue";
    const CURRENT_VERSION: u32 = 2;

    fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
        match &self.0 {
            RTreeCacheEntry::Page(page) => {
                writer.write_u8(CACHE_ENTRY_TAG_PAGE)?;
                write_f64_raw(writer, &page.minx)?;
                write_f64_raw(writer, &page.miny)?;
                write_f64_raw(writer, &page.maxx)?;
                write_f64_raw(writer, &page.maxy)?;
                write_u64_raw(writer, &page.ids)
            }
            RTreeCacheEntry::Nulls(nulls) => {
                writer.write_u8(CACHE_ENTRY_TAG_NULLS)?;
                if nulls.is_empty() {
                    writer.write_raw(&[])
                } else {
                    let mut buf = Vec::new();
                    nulls.serialize_into(&mut buf)?;
                    writer.write_raw(&buf)
                }
            }
        }
    }

    fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
        match reader.version() {
            1 => {
                let batch = reader.read_ipc()?;
                if !reader.body().is_empty() {
                    return Err(Error::io(format!(
                        "unexpected {} trailing bytes in v1 RTreeCacheValue",
                        reader.body().len()
                    )));
                }
                match batch.num_columns() {
                    1 => Self::from_nulls_batch(&batch),
                    2 => Self::from_page_batch(&batch),
                    cols => Err(Error::io(format!(
                        "unexpected column count {cols} in v1 RTreeCacheValue"
                    ))),
                }
            }
            Self::CURRENT_VERSION => {
                let tag = reader.read_u8()?;
                let value = match tag {
                    CACHE_ENTRY_TAG_PAGE => {
                        let minx_raw = reader.read_raw()?;
                        let miny_raw = reader.read_raw()?;
                        let maxx_raw = reader.read_raw()?;
                        let maxy_raw = reader.read_raw()?;
                        let ids_raw = reader.read_raw()?;
                        if !reader.body().is_empty() {
                            return Err(Error::io(format!(
                                "unexpected {} trailing bytes in RTree page cache entry",
                                reader.body().len()
                            )));
                        }
                        if minx_raw.len() % 8 != 0 {
                            return Err(Error::io(format!(
                                "RTree page cache entry length {} is not a multiple of 8",
                                minx_raw.len()
                            )));
                        }
                        let len = minx_raw.len() / 8;
                        let page = DecodedRTreePage {
                            minx: decode_f64_raw(&minx_raw, len)?,
                            miny: decode_f64_raw(&miny_raw, len)?,
                            maxx: decode_f64_raw(&maxx_raw, len)?,
                            maxy: decode_f64_raw(&maxy_raw, len)?,
                            ids: decode_u64_raw(&ids_raw, len)?,
                        };
                        Self(RTreeCacheEntry::Page(page))
                    }
                    CACHE_ENTRY_TAG_NULLS => {
                        let raw = reader.read_raw()?;
                        if !reader.body().is_empty() {
                            return Err(Error::io(format!(
                                "unexpected {} trailing bytes in RTree nulls cache entry",
                                reader.body().len()
                            )));
                        }
                        let nulls = if raw.is_empty() {
                            RowAddrTreeMap::default()
                        } else {
                            decode_null_map_exact(&raw)?
                        };
                        Self(RTreeCacheEntry::Nulls(Arc::new(nulls)))
                    }
                    other => {
                        return Err(Error::io(format!("unknown RTreeCacheValue tag {other}")));
                    }
                };
                Ok(value)
            }
            version => Err(Error::io(format!(
                "unsupported RTreeCacheValue version {version}"
            ))),
        }
    }
}

impl CacheKey for RTreeCacheKey {
    type ValueType = RTreeCacheValue;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Page(page_id) => format!("page-{}", page_id).into(),
            Self::Nulls => "nulls".into(),
        }
    }

    fn type_name() -> &'static str {
        "RTree"
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<RTreeCacheValue>())
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.rtree-entry-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        match self {
            Self::Page(page_id) => {
                builder.write_variant(0);
                builder.write_u64(*page_id);
            }
            Self::Nulls => builder.write_variant(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use arrow_array::{ArrayRef, BinaryArray, RecordBatch, UInt64Array};
    use arrow_schema::Schema;
    use bytes::Bytes;
    use datafusion_common::ScalarValue;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use geo_types::{Rect, coord};
    use geoarrow_array::GeoArrowArray;
    use geoarrow_array::builder::RectBuilder;
    use geoarrow_schema::{Dimension, RectType};
    use lance_core::ROW_ADDR;
    use lance_core::cache::{
        CacheCodec, CacheCodecImpl, CacheDecode, CacheEntry, CacheEntryReader, CacheEntryWriter,
        CacheKey, CacheMissReason, LanceCache,
    };
    use lance_core::deepsize::DeepSizeOf;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_index::Index;
    use lance_index::metrics::MetricsCollector;
    use lance_index::progress::noop_progress;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::registry::{BasicTrainer, VALUE_COLUMN_NAME};
    use lance_index::scalar::{ScalarIndex, SearchResult};
    use lance_io::object_store::ObjectStore;
    use lance_select::RowAddrTreeMap;

    use super::*;
    use crate::query::{GeoQuery, RelationQuery};
    use crate::rtree::{
        BBOX_ROWADDR_SCHEMA, RTREE_NULLS_SCHEMA, RTREE_PAGE_SCHEMA, RTreeIndex, RTreeIndexPlugin,
        RTreeParameters, RTreeTrainingRequest, extract_bounding_boxes,
    };

    /// Helper codec simulating a persisted v1 Arrow IPC `RTreeCacheValue` entry on disk.
    struct LegacyV1RTreeCacheValue(Arc<RecordBatch>);

    impl CacheCodecImpl for LegacyV1RTreeCacheValue {
        const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
        const CURRENT_VERSION: u32 = 1;

        fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
            writer.write_ipc(&self.0)
        }

        fn deserialize(reader: &mut CacheEntryReader<'_>) -> Result<Self> {
            Ok(Self(Arc::new(reader.read_ipc()?)))
        }
    }

    /// Helper codec simulating a future v3 `RTreeCacheValue` entry on disk.
    struct FutureV3RTreeCacheValue;

    impl CacheCodecImpl for FutureV3RTreeCacheValue {
        const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
        const CURRENT_VERSION: u32 = 3;

        fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
            writer.write_u8(0)
        }

        fn deserialize(_reader: &mut CacheEntryReader<'_>) -> Result<Self> {
            Ok(Self)
        }
    }

    fn serialize_with_codec<T: CacheCodecImpl + 'static>(val: T) -> Bytes {
        let codec = CacheCodec::from_impl::<T>();
        let entry: CacheEntry = Arc::new(val);
        let mut buf = Vec::new();
        codec.serialize(&entry, &mut buf).unwrap();
        Bytes::from(buf)
    }

    fn make_understated_null_map_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        RowAddrTreeMap::from_iter([7_u64, (2_u64 << 32) | 9])
            .serialize_into(&mut bytes)
            .unwrap();
        // `RowAddrTreeMap` writes a 4-byte LE fragment count first (`2` here).
        // Understating it to `1` leaves the second fragment's serialized bytes
        // trailing in the payload.
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 2);
        bytes[0..4].copy_from_slice(&1_u32.to_le_bytes());
        bytes
    }

    #[rstest::rstest]
    #[case::leaf("leaf")]
    #[case::internal("internal")]
    #[case::nulls("nulls")]
    #[case::empty_leaf("empty_leaf")]
    #[case::empty_nulls("empty_nulls")]
    fn test_rtree_cache_codec_reads_legacy_v1_entries(#[case] kind: &str) {
        let batch = if kind.ends_with("nulls") {
            let mut bitmap = Vec::new();
            RowAddrTreeMap::from_iter([7_u64, (2_u64 << 32) | 9])
                .serialize_into(&mut bitmap)
                .unwrap();
            RecordBatch::try_new(
                RTREE_NULLS_SCHEMA.clone(),
                vec![Arc::new(BinaryArray::from_vec(vec![bitmap.as_slice()]))],
            )
            .unwrap()
        } else {
            let mut rects = RectBuilder::new(RectType::new(Dimension::XY, Default::default()));
            for i in 0..3 {
                rects.push_rect(Some(&Rect::new(
                    coord! { x: i as f64, y: -1.0 },
                    coord! { x: i as f64 + 0.5, y: 1.0 },
                )));
            }
            RecordBatch::try_new(
                if kind == "internal" {
                    RTREE_PAGE_SCHEMA.clone()
                } else {
                    BBOX_ROWADDR_SCHEMA.clone()
                },
                vec![
                    rects.finish().to_array_ref(),
                    Arc::new(UInt64Array::from(vec![0, 7, u64::MAX])),
                ],
            )
            .unwrap()
            .slice(1, 2)
        };
        let batch = if kind.starts_with("empty") {
            batch.slice(0, 0)
        } else {
            batch
        };

        let expected = if kind.ends_with("nulls") {
            RTreeCacheValue::from_nulls_batch(&batch).unwrap()
        } else {
            RTreeCacheValue::from_page_batch(&batch).unwrap()
        };

        let v1_bytes = serialize_with_codec(LegacyV1RTreeCacheValue(Arc::new(batch)));
        let codec = RTreeCacheKey::codec().unwrap();
        let restored = codec.deserialize(&v1_bytes).hit().unwrap();
        let restored = restored.downcast_ref::<RTreeCacheValue>().unwrap();
        assert_eq!(restored, &expected);
    }

    #[test]
    fn test_rtree_cache_codec_rejects_understated_null_map_v1_and_v2() {
        let codec = RTreeCacheKey::codec().unwrap();
        let corrupt_map = make_understated_null_map_bytes();

        // Direct v1 single-row IPC payload with understated fragment count -> BodyError.
        let v1_batch = RecordBatch::try_new(
            RTREE_NULLS_SCHEMA.clone(),
            vec![Arc::new(BinaryArray::from_vec(vec![
                corrupt_map.as_slice(),
            ]))],
        )
        .unwrap();
        let v1_bytes = serialize_with_codec(LegacyV1RTreeCacheValue(Arc::new(v1_batch)));
        assert!(matches!(
            codec.deserialize(&v1_bytes),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        // Direct v1 single-row IPC payload with empty 0-byte binary value -> BodyError
        // (empty-byte shortcut applies only to v2).
        let v1_empty_row = RecordBatch::try_new(
            RTREE_NULLS_SCHEMA.clone(),
            vec![Arc::new(BinaryArray::from_vec(vec![&[][..]]))],
        )
        .unwrap();
        let v1_empty_bytes = serialize_with_codec(LegacyV1RTreeCacheValue(Arc::new(v1_empty_row)));
        assert!(matches!(
            codec.deserialize(&v1_empty_bytes),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        // v2 raw blob with understated fragment count -> BodyError.
        struct CorruptV2Nulls(Vec<u8>);
        impl CacheCodecImpl for CorruptV2Nulls {
            const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
            const CURRENT_VERSION: u32 = RTreeCacheValue::CURRENT_VERSION;
            fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
                writer.write_u8(CACHE_ENTRY_TAG_NULLS)?;
                writer.write_raw(&self.0)
            }
            fn deserialize(_reader: &mut CacheEntryReader<'_>) -> Result<Self> {
                unreachable!()
            }
        }
        let v2_bytes = serialize_with_codec(CorruptV2Nulls(corrupt_map));
        assert!(matches!(
            codec.deserialize(&v2_bytes),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));
    }

    #[test]
    fn test_rtree_cache_codec_rejects_malformed_v2_and_future_version() {
        let codec = RTreeCacheKey::codec().unwrap();

        // Future version -> VersionTooNew.
        let v3_bytes = serialize_with_codec(FutureV3RTreeCacheValue);
        assert!(matches!(
            codec.deserialize(&v3_bytes),
            CacheDecode::Miss(CacheMissReason::VersionTooNew)
        ));

        // Unknown variant tag -> BodyError.
        struct BadTag;
        impl CacheCodecImpl for BadTag {
            const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
            const CURRENT_VERSION: u32 = RTreeCacheValue::CURRENT_VERSION;
            fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
                writer.write_u8(99)
            }
            fn deserialize(_reader: &mut CacheEntryReader<'_>) -> Result<Self> {
                unreachable!()
            }
        }
        assert!(matches!(
            codec.deserialize(&serialize_with_codec(BadTag)),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        // Mismatched column lengths in v2 Page -> BodyError.
        struct MismatchedPage;
        impl CacheCodecImpl for MismatchedPage {
            const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
            const CURRENT_VERSION: u32 = RTreeCacheValue::CURRENT_VERSION;
            fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
                writer.write_u8(CACHE_ENTRY_TAG_PAGE)?;
                writer.write_raw(&[0u8; 16])?;
                writer.write_raw(&[0u8; 16])?;
                writer.write_raw(&[0u8; 16])?;
                writer.write_raw(&[0u8; 16])?;
                writer.write_raw(&[0u8; 8]) // 1 id vs 2 rects
            }
            fn deserialize(_reader: &mut CacheEntryReader<'_>) -> Result<Self> {
                unreachable!()
            }
        }
        assert!(matches!(
            codec.deserialize(&serialize_with_codec(MismatchedPage)),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        // Non-8-byte-aligned page coordinates -> BodyError.
        struct UnalignedPage;
        impl CacheCodecImpl for UnalignedPage {
            const TYPE_ID: &'static str = <RTreeCacheValue as CacheCodecImpl>::TYPE_ID;
            const CURRENT_VERSION: u32 = RTreeCacheValue::CURRENT_VERSION;
            fn serialize(&self, writer: &mut CacheEntryWriter<'_>) -> Result<()> {
                writer.write_u8(CACHE_ENTRY_TAG_PAGE)?;
                for _ in 0..5 {
                    writer.write_raw(&[0u8; 5])?;
                }
                Ok(())
            }
            fn deserialize(_reader: &mut CacheEntryReader<'_>) -> Result<Self> {
                unreachable!()
            }
        }
        assert!(matches!(
            codec.deserialize(&serialize_with_codec(UnalignedPage)),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        // Trailing garbage byte after valid v2 Page and v2 Nulls -> BodyError.
        let empty_nulls = RTreeCacheValue(RTreeCacheEntry::Nulls(Arc::new(RowAddrTreeMap::new())));
        let mut with_trailing = serialize_with_codec(empty_nulls).to_vec();
        with_trailing.push(0xAA);
        assert!(matches!(
            codec.deserialize(&Bytes::from(with_trailing)),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));

        let empty_page = RTreeCacheValue(RTreeCacheEntry::Page(DecodedRTreePage {
            minx: Box::new([]),
            miny: Box::new([]),
            maxx: Box::new([]),
            maxy: Box::new([]),
            ids: Box::new([]),
        }));
        let mut page_trailing = serialize_with_codec(empty_page).to_vec();
        page_trailing.push(0x55);
        assert!(matches!(
            codec.deserialize(&Bytes::from(page_trailing)),
            CacheDecode::Miss(CacheMissReason::BodyError)
        ));
    }

    #[test]
    fn test_decoded_rtree_page_edge_case_parity_and_deepsize() {
        let mut builder = RectBuilder::new(RectType::new(Dimension::XY, Default::default()));
        // 0: normal finite rect
        builder.push_rect(Some(&Rect::new(
            coord! { x: -10.5, y: 2.0 },
            coord! { x: 3.25, y: 8.5 },
        )));
        // 1: infinite X span, finite Y [0, 1]
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NEG_INFINITY, y: 0.0 },
            coord! { x: f64::INFINITY, y: 1.0 },
        )));
        // 2: inverted/empty rect
        builder.push_rect(Some(&BoundingBox::new()));
        // 3: partial-NaN rect (NaN, 0)..(NaN, 1)
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NAN, y: 0.0 },
            coord! { x: f64::NAN, y: 1.0 },
        )));
        // 4: all-NaN rect
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NAN, y: f64::NAN },
            coord! { x: f64::NAN, y: f64::NAN },
        )));
        // 5: tiny subnormal / negative zero
        builder.push_rect(Some(&Rect::new(
            coord! { x: -0.0, y: -1e-300 },
            coord! { x: 0.0, y: 1e-300 },
        )));

        let ids: Vec<u64> = vec![10, 20, 30, 40, 50, 60];
        let full_batch = RecordBatch::try_new(
            RTREE_PAGE_SCHEMA.clone(),
            vec![
                builder.finish().to_array_ref(),
                Arc::new(UInt64Array::from(ids)),
            ],
        )
        .unwrap();

        for batch in [full_batch.clone(), full_batch.slice(1, 4)] {
            let decoded = DecodedRTreePage::from_batch(&batch).unwrap();
            assert_eq!(decoded.len(), batch.num_rows());
            assert_eq!(
                RTreeCacheValue(RTreeCacheEntry::Page(
                    DecodedRTreePage::from_batch(&batch).unwrap()
                ))
                .deep_size_of_children(&mut Default::default()),
                batch.num_rows() * 40
            );

            let stock_boxes =
                extract_bounding_boxes(batch.column(0).as_ref(), batch.schema().field(0)).unwrap();
            let stock_ids = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();

            let queries = [
                BoundingBox::new_with_coords(&[
                    coord! { x: -1.0, y: -1.0 },
                    coord! { x: 1.0, y: 1.0 },
                ]),
                BoundingBox::new_with_coords(&[
                    coord! { x: 0.0, y: 0.0 },
                    coord! { x: 0.0, y: 0.0 },
                ]),
                BoundingBox::new_with_coords(&[
                    coord! { x: 100.0, y: 100.0 },
                    coord! { x: 200.0, y: 200.0 },
                ]),
                BoundingBox::new(), // empty query
                BoundingBox::new_with_coords(&[
                    coord! { x: f64::NEG_INFINITY, y: f64::NEG_INFINITY },
                    coord! { x: f64::INFINITY, y: f64::INFINITY },
                ]),
            ];

            for q in queries {
                let mut stock_hits = Vec::new();
                for i in 0..stock_boxes.len() {
                    let rect = stock_boxes.value(i).unwrap();
                    if q.rect_intersects(&rect) {
                        stock_hits.push(stock_ids.value(i));
                    }
                }
                let mut decoded_hits = Vec::new();
                decoded.scan_intersects(&q, |id| decoded_hits.push(id));
                assert_eq!(decoded_hits, stock_hits, "mismatch for query {q:?}");
            }
        }
    }

    #[derive(Default)]
    struct CountingMetrics {
        hits: AtomicU64,
        misses: AtomicU64,
        parts: AtomicU64,
    }

    impl MetricsCollector for CountingMetrics {
        fn record_comparisons(&self, _comparisons: usize) {}
        fn record_part_load(&self) {
            self.parts.fetch_add(1, Ordering::Relaxed);
        }
        fn record_parts_loaded(&self, num_parts: usize) {
            self.parts.fetch_add(num_parts as u64, Ordering::Relaxed);
        }
        fn record_index_loads(&self, _num_indexes: usize) {}
        fn record_index_cache_hit(&self) {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        fn record_index_cache_miss(&self) {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn test_partial_nan_query_excludes_infinite_x_row_at_search() {
        let rect_type = RectType::new(Dimension::XY, Default::default());
        let mut builder = RectBuilder::new(rect_type.clone());
        // Row 0: spans X [-∞, +∞] and Y [0, 1].
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NEG_INFINITY, y: 0.0 },
            coord! { x: f64::INFINITY, y: 1.0 },
        )));
        // Row 1: finite rect in [0, 1] x [0, 1].
        builder.push_rect(Some(&Rect::new(
            coord! { x: 0.0, y: 0.0 },
            coord! { x: 1.0, y: 1.0 },
        )));
        // Row 2: NULL geometry to also verify nulls come back cleanly.
        builder.push_null();

        let arr = builder.finish();
        let field = rect_type.to_field(VALUE_COLUMN_NAME, true);
        let schema = Arc::new(Schema::new(vec![
            field.clone(),
            arrow_schema::Field::new(ROW_ADDR, arrow_schema::DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                arr.into_array_ref() as ArrayRef,
                Arc::new(UInt64Array::from(vec![0_u64, 1, 2])) as ArrayRef,
            ],
        )
        .unwrap();

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ));
        RTreeIndexPlugin
            .train_index(
                data,
                store.as_ref(),
                Box::new(RTreeTrainingRequest::new(RTreeParameters {
                    page_size: Some(4),
                })),
                None,
                noop_progress(),
            )
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(8 << 20);
        let index = RTreeIndex::load(store, None, &cache).await.unwrap();
        index.prewarm().await.unwrap();

        // Query rectangle (NaN, 0)..(NaN, 1): stock `extract_bounding_boxes`
        // discards the inverted X bounds, so neither row 0 nor row 1 may match.
        let mut q_builder = RectBuilder::new(rect_type.clone());
        q_builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NAN, y: 0.0 },
            coord! { x: f64::NAN, y: 1.0 },
        )));
        let q_scalar =
            ScalarValue::try_from_array(q_builder.finish().to_array_ref().as_ref(), 0).unwrap();
        let query = GeoQuery::IntersectQuery(RelationQuery {
            value: q_scalar,
            field: rect_type.to_field("bbox", false),
        });

        let metrics = CountingMetrics::default();
        let SearchResult::AtMost(res) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected AtMost result");
        };
        assert_eq!(res.true_rows(), RowAddrTreeMap::default());
        assert_eq!(res.null_rows(), &RowAddrTreeMap::from_iter([2_u64]));
        assert!(metrics.hits.load(Ordering::Relaxed) >= 1);
        assert_eq!(metrics.misses.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_multilevel_prewarm_warm_cache_and_fri_remapping() {
        use lance_index::frag_reuse::{
            FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle,
        };
        use std::collections::HashMap;

        let rect_type = RectType::new(Dimension::XY, Default::default());
        let mut builder = RectBuilder::new(rect_type.clone());
        let mut expected_intersect_raw = Vec::new();
        let mut expected_nulls_raw = Vec::new();

        // 500 rows with page_size=16 -> 3 levels (leaves -> internal -> root).
        let total_rows = 500_u64;
        for i in 0..total_rows {
            if i % 25 == 0 {
                builder.push_null();
                expected_nulls_raw.push(i);
            } else {
                let x = (i % 50) as f64;
                let y = (i / 50) as f64;
                builder.push_rect(Some(&Rect::new(
                    coord! { x: x, y: y },
                    coord! { x: x + 0.5, y: y + 0.5 },
                )));
                if (10.0..=15.0).contains(&x) && (2.0..=5.0).contains(&y) {
                    expected_intersect_raw.push(i);
                }
            }
        }

        let field = rect_type.to_field(VALUE_COLUMN_NAME, true);
        let schema = Arc::new(Schema::new(vec![
            field,
            arrow_schema::Field::new(ROW_ADDR, arrow_schema::DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                builder.finish().into_array_ref() as ArrayRef,
                Arc::new(UInt64Array::from_iter_values(0..total_rows)) as ArrayRef,
            ],
        )
        .unwrap();

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ));
        RTreeIndexPlugin
            .train_index(
                data,
                store.as_ref(),
                Box::new(RTreeTrainingRequest::new(RTreeParameters {
                    page_size: Some(16),
                })),
                None,
                noop_progress(),
            )
            .await
            .unwrap();

        // Map every row i -> (1 << 32) | (i + 1000), dropping even-numbered null rows.
        let remap_addr = |i: u64| -> Option<u64> {
            if i.is_multiple_of(50) {
                None
            } else {
                Some((1_u64 << 32) | (i + 1000))
            }
        };
        let mapping: HashMap<u64, Option<u64>> =
            (0..total_rows).map(|i| (i, remap_addr(i))).collect();
        let fri = Arc::new(FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
            uuid::Uuid::new_v4(),
            vec![mapping],
            FragReuseIndexDetails { versions: vec![] },
        ))));

        let cache = LanceCache::with_capacity(16 << 20);
        let index = RTreeIndex::load(store, Some(fri), &cache).await.unwrap();
        assert!(index.metadata.num_pages > 17, "expected multi-level tree");
        index.prewarm().await.unwrap();

        let mut q_builder = RectBuilder::new(rect_type.clone());
        q_builder.push_rect(Some(&Rect::new(
            coord! { x: 10.0, y: 2.0 },
            coord! { x: 15.0, y: 5.0 },
        )));
        let q_scalar =
            ScalarValue::try_from_array(q_builder.finish().to_array_ref().as_ref(), 0).unwrap();
        let intersect_query = GeoQuery::IntersectQuery(RelationQuery {
            value: q_scalar,
            field: rect_type.to_field("bbox", false),
        });

        let expected_hits: RowAddrTreeMap = expected_intersect_raw
            .iter()
            .filter_map(|&i| remap_addr(i))
            .collect();
        let expected_nulls: RowAddrTreeMap = expected_nulls_raw
            .iter()
            .filter_map(|&i| remap_addr(i))
            .collect();

        // Run IntersectQuery twice on prewarmed cache: 0 misses, 0 part loads, exact hits & nulls.
        for _ in 0..2 {
            let metrics = CountingMetrics::default();
            let SearchResult::AtMost(res) = index.search(&intersect_query, &metrics).await.unwrap()
            else {
                panic!("expected AtMost result");
            };
            assert_eq!(res.true_rows(), expected_hits);
            assert_eq!(res.null_rows(), &expected_nulls);
            assert_eq!(metrics.misses.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.parts.load(Ordering::Relaxed), 0);
            assert!(metrics.hits.load(Ordering::Relaxed) >= 3);
        }

        // Run IsNull on prewarmed cache: 0 misses, 0 part loads, exact remapped nulls.
        let metrics = CountingMetrics::default();
        let SearchResult::Exact(res) = index.search(&GeoQuery::IsNull, &metrics).await.unwrap()
        else {
            panic!("expected Exact result");
        };
        assert_eq!(res.true_rows(), expected_nulls);
        assert_eq!(res.null_rows(), &RowAddrTreeMap::default());
        assert_eq!(metrics.misses.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.parts.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.hits.load(Ordering::Relaxed), 1);
    }
}
