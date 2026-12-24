// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::bbox::{BoundingBox, bounding_box, total_bounds};
use crate::query::{GeoQuery, GeoQueryParser};
use crate::rtree::sort::Sorter;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, BinaryArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion_common::DataFusionError;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::future::BoxFuture;
use futures::{FutureExt, Stream, StreamExt, TryFutureExt, TryStreamExt, stream};
use geo_types::Coord;
use geoarrow_array::GeoArrowArray;
use geoarrow_array::array::{RectArray, from_arrow_array};
use geoarrow_array::builder::RectBuilder;
use geoarrow_schema::{Dimension, RectType};
use lance_arrow::RecordBatchExt;
use lance_core::cache::{CacheLoadOrigin, LanceCache, WeakLanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tempfile::TempDir;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion_exec::chunker::chunk_concat_stream;
use lance_derive::async_trait;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::progress::{
    IndexBuildProgress, NoopIndexBuildProgress, noop_progress, stage_until_first_batch,
};
use lance_index::scalar::expression::ScalarQueryParser;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{
    BasicTrainer, ScalarIndexPlugin, TrainingCriteria, TrainingOrdering, TrainingRequest,
};
use lance_index::scalar::{
    AnyQuery, BuiltinIndexType, CreatedIndex, IndexFile, IndexReader, IndexStore, IndexWriter,
    OldIndexDataFilter, RowIdRemapper, ScalarIndex, ScalarIndexParams, SearchResult,
    UpdateCriteria,
};
use lance_index::{Index, IndexType, pb};
use lance_index_core::remapping::{
    BatchRowIdRemapper, remap_record_batch_async, remap_row_addrs_tree_map_async,
};
use lance_index_core::remapping::{RowAddrTranslator, RowAddrTranslatorRef};
use lance_io::storage::Storage;
use lance_select::{NullableRowAddrSet, RowAddrTreeMap, RowSetOps};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sort::hilbert_sort::HilbertSorter;
use std::any::Any;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

mod cache;
mod sort;

pub use cache::{RTreeCacheKey, RTreeCacheValue};

pub const DEFAULT_RTREE_PAGE_SIZE: u32 = 4096;
/// RTree index format version 0: the index stores row ids (`_rowid`).
///
/// A row id and a row address are the same value on a dataset that does not
/// use stable row ids, so a freshly built index is still labeled this version
/// there even though training always scans addresses -- see
/// `build_scalar_index`'s override of the trained version. That keeps a user
/// who never turns on stable row ids from seeing any forward-compatibility
/// impact from the address-domain migration: old builds already understand
/// this version.
pub const RTREE_ROW_ID_DOMAIN_VERSION: u32 = 0;
/// RTree index format version 1: the index stores physical row addresses
/// (`_rowaddr`).
pub const RTREE_ROW_ADDR_DOMAIN_VERSION: u32 = 1;
/// The latest index format version
const RTREE_INDEX_VERSION: u32 = RTREE_ROW_ADDR_DOMAIN_VERSION;

/// The format version that records `results_are_row_addresses`.
fn rtree_index_version(results_are_row_addresses: bool) -> u32 {
    if results_are_row_addresses {
        RTREE_ROW_ADDR_DOMAIN_VERSION
    } else {
        RTREE_ROW_ID_DOMAIN_VERSION
    }
}
const RTREE_PAGES_NAME: &str = "page_data.lance";

/// Footer and schema facts from a native RTree segment.
#[derive(Debug)]
pub struct RTreeScanSummary {
    pub num_items: Option<u64>,
    pub num_pages: Option<u64>,
    pub page_size: Option<u64>,
    pub bounds: Option<([f64; 2], [f64; 2])>,
}

#[derive(Debug)]
struct PageLayout {
    page_size: Option<u32>,
    num_items: Option<usize>,
}

// Every page except the root has one entry in its parent.
fn packed_pages(items: usize, rows: usize) -> u64 {
    if items == 0 {
        0
    } else {
        (rows - items) as u64 + 1
    }
}

fn packed_rows(mut items: usize, page_size: usize) -> Option<usize> {
    if page_size == 0 || (page_size == 1 && items > 1) {
        return None;
    }
    let mut rows = items;
    while items > page_size {
        items = items.div_ceil(page_size);
        rows = rows.checked_add(items)?;
    }
    Some(rows)
}

fn lower_bound(mut low: usize, mut high: usize, reached: impl Fn(usize) -> bool) -> usize {
    while low < high {
        let mid = low + (high - low) / 2;
        if reached(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

fn page_layout(metadata: &HashMap<String, String>, rows: usize) -> Result<PageLayout> {
    let corrupt = |message| Error::corrupt_file_named(RTREE_PAGES_NAME, message);
    let parse = |key| -> Result<Option<u64>> {
        metadata
            .get(key)
            .map(|value| {
                value
                    .parse()
                    .map_err(|error| corrupt(format!("invalid {key}: {error}")))
            })
            .transpose()
    };
    let page_size = parse("page_size")?;
    let num_items = parse("num_items")?;
    if page_size.is_some_and(|size| size == 0 || size > u64::from(u32::MAX))
        || num_items.is_some_and(|items| items > rows as u64 || (items == 0 && rows != 0))
    {
        return Err(corrupt(format!(
            "invalid RTree item count {num_items:?} or page size {page_size:?} for {rows} rows"
        )));
    }
    let num_items = num_items.map(|n| n as usize);
    // Older writers could overcount num_pages. Use the actual packed length instead.
    let (items, size) = match (num_items, page_size.map(|p| p as usize)) {
        (Some(items), Some(size)) => (items, size),
        (None, Some(size)) => {
            // Each additional leaf item strictly increases the packed row count.
            let items = lower_bound(rows.min(size), rows, |n| {
                packed_rows(n, size).is_none_or(|total| total >= rows)
            });
            (items, size)
        }
        (Some(items), None) if items < rows => {
            // Larger pages never increase the row count. Two adjacent matches
            // mean the file length alone cannot determine page boundaries.
            let max_size = items.min(u32::MAX as usize);
            let size = lower_bound(2, max_size, |p| {
                packed_rows(items, p).is_some_and(|total| total <= rows)
            });
            if size < max_size && packed_rows(items, size + 1) == Some(rows) {
                return Ok(PageLayout {
                    page_size: None,
                    num_items,
                });
            }
            (items, size)
        }
        (_, None) => {
            // The smallest tree with a branch has three leaf entries and two child pointers.
            return Ok(PageLayout {
                page_size: None,
                num_items: num_items.or((rows < 5).then_some(rows)),
            });
        }
    };
    if packed_rows(items, size) != Some(rows) {
        return Err(corrupt(format!(
            "invalid packed RTree with {rows} rows, page_size {page_size:?} and num_items {num_items:?}"
        )));
    }
    Ok(PageLayout {
        page_size: Some(size as u32),
        num_items: Some(items),
    })
}

/// Read the bounds of a stored total bbox, in `minx, miny, maxx, maxy` order.
/// A bound that was written as JSON null (a non-finite value) is `None`.
///
/// The number text is parsed with `str::parse`, which is exact. serde_json
/// rounds while it parses unless its `float_roundtrip` feature is on, and can
/// return the float next to the one that was written. A bbox read back one
/// step too small hides the rows on its edge.
fn stored_bbox_bounds(encoded: &str) -> std::result::Result<[Option<f64>; 4], String> {
    let fields: HashMap<String, Box<RawValue>> =
        serde_json::from_str(encoded).map_err(|error| format!("invalid bbox: {error}"))?;
    let mut bounds = [None; 4];
    for (key, bound) in ["minx", "miny", "maxx", "maxy"]
        .into_iter()
        .zip(&mut bounds)
    {
        *bound = match fields.get(key).map(|raw| raw.get()) {
            // JSON serializes non-finite floating point coordinates as null.
            Some("null") => None,
            // Every other JSON value starts with a letter, a quote or a bracket.
            Some(number) if number.starts_with(|c: char| c == '-' || c.is_ascii_digit()) => {
                number.parse().ok()
            }
            _ => return Err(format!("invalid bbox coordinate {key} in {encoded}")),
        };
    }
    Ok(bounds)
}

/// Inspect stored RTree structure without reading nodes or leaf items.
pub async fn read_rtree_scan_summary(store: &dyn IndexStore) -> Result<RTreeScanSummary> {
    let reader = store.open_index_file(RTREE_PAGES_NAME).await?;
    let metadata = &reader.schema().metadata;
    let corrupt = |message| Error::corrupt_file_named(RTREE_PAGES_NAME, message);
    let expected = lance_core::datatypes::Schema::try_from(RTREE_PAGE_SCHEMA.as_ref())?;
    reader
        .schema()
        .check_compatible(&expected, &Default::default())
        .map_err(|error| corrupt(format!("invalid RTree page schema: {error}")))?;
    let rows = reader.num_rows();
    let layout = page_layout(metadata, rows)?;
    let bounds = metadata
        .get("bbox")
        .filter(|_| rows != 0)
        .map(|encoded| {
            let [Some(minx), Some(miny), Some(maxx), Some(maxy)] =
                stored_bbox_bounds(encoded).map_err(corrupt)?
            else {
                return Ok(None);
            };
            let lower = [minx, miny];
            let upper = [maxx, maxy];
            if lower
                .iter()
                .zip(upper)
                .any(|(&min, max)| !min.is_finite() || !max.is_finite() || min > max)
            {
                return Err(corrupt(format!("invalid bbox {encoded}")));
            }
            Ok(Some((lower, upper)))
        })
        .transpose()?
        .flatten();
    Ok(RTreeScanSummary {
        num_items: layout.num_items.map(|n| n as u64),
        num_pages: layout.num_items.map(|n| packed_pages(n, rows)),
        page_size: layout.page_size.map(u64::from),
        bounds,
    })
}
const RTREE_NULLS_NAME: &str = "nulls.lance";

fn validate_page_size(page_size: u32) -> Result<()> {
    if page_size < 2 {
        return Err(Error::invalid_input(
            "RTree page_size must be at least 2".to_string(),
        ));
    }
    Ok(())
}

static BBOX_FIELD: LazyLock<Arc<ArrowField>> = LazyLock::new(|| {
    let bbox_type = RectType::new(Dimension::XY, Default::default());
    Arc::new(bbox_type.to_field("bbox", false))
});
static BBOX_ROWADDR_SCHEMA: LazyLock<Arc<ArrowSchema>> = LazyLock::new(|| {
    let rowaddr_field = ArrowField::new(ROW_ADDR, DataType::UInt64, false);
    Arc::new(ArrowSchema::new(vec![
        BBOX_FIELD.clone(),
        rowaddr_field.into(),
    ]))
});
static RTREE_PAGE_SCHEMA: LazyLock<Arc<ArrowSchema>> = LazyLock::new(|| {
    let id_field = ArrowField::new("id", DataType::UInt64, false);
    Arc::new(ArrowSchema::new(vec![BBOX_FIELD.clone(), id_field.into()]))
});

static RTREE_NULLS_SCHEMA: LazyLock<Arc<ArrowSchema>> = LazyLock::new(|| {
    Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "nulls",
        DataType::Binary,
        false,
    )]))
});

/// A stream that reads the original training data back out of the index
struct IndexReaderStream {
    reader: Arc<dyn IndexReader>,
    batch_size: u64,
    offset: u64,
    limit: u64,
}

impl IndexReaderStream {
    async fn new(reader: Arc<dyn IndexReader>, batch_size: u64) -> Self {
        let limit = reader.num_rows() as u64;
        Self::new_with_limit(reader, batch_size, limit).await
    }

    async fn new_with_limit(reader: Arc<dyn IndexReader>, batch_size: u64, limit: u64) -> Self {
        Self {
            reader,
            batch_size,
            offset: 0,
            limit,
        }
    }
}

impl Stream for IndexReaderStream {
    type Item = BoxFuture<'static, Result<RecordBatch>>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.offset >= this.limit {
            return std::task::Poll::Ready(None);
        }
        let read_start = this.offset;
        let read_end = this.limit.min(this.offset + this.batch_size);
        this.offset = read_end;
        let reader_copy = this.reader.clone();

        let read_task = async move {
            reader_copy
                .read_range(read_start as usize..read_end as usize, None)
                .await
        }
        .boxed();
        std::task::Poll::Ready(Some(read_task))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RTreeMetadata {
    pub(crate) page_size: Option<u32>,
    pub(crate) num_pages: u64,
    pub(crate) num_items: usize,
    pub(crate) bbox: BoundingBox,
    pub(crate) page_offsets: Vec<usize>,
}

impl RTreeMetadata {
    pub fn new(page_size: u32, num_pages: u64, num_items: usize, bbox: BoundingBox) -> Self {
        let page_offsets = Self::calculate_page_offsets(num_items, page_size);
        if page_size >= 2 {
            debug_assert_eq!(page_offsets.len(), num_pages as usize);
        }
        Self {
            page_size: Some(page_size),
            num_pages,
            num_items,
            bbox,
            page_offsets,
        }
    }

    fn calculate_page_offsets(num_items: usize, page_size: u32) -> Vec<usize> {
        if page_size == 0 || (page_size == 1 && num_items > 1) {
            return Vec::new();
        }
        let mut page_offsets = vec![];
        let mut cur_level_items = num_items;
        let mut cur_offset = 0;
        while cur_level_items > 0 {
            if cur_level_items <= page_size as usize {
                page_offsets.push(cur_offset);
                break;
            }
            for off in (0..cur_level_items).step_by(page_size as usize) {
                page_offsets.push(cur_offset + off);
            }
            cur_offset += cur_level_items;
            cur_level_items = cur_level_items.div_ceil(page_size as usize);
        }

        page_offsets
    }

    fn into_map(self) -> HashMap<String, String> {
        let mut metadata = HashMap::from([
            ("num_pages".to_owned(), self.num_pages.to_string()),
            ("num_items".to_owned(), self.num_items.to_string()),
            ("bbox".to_owned(), serde_json::json!(self.bbox).to_string()),
        ]);
        if let Some(size) = self.page_size {
            metadata.insert("page_size".to_owned(), size.to_string());
        }
        metadata
    }
}

impl From<&HashMap<String, String>> for RTreeMetadata {
    fn from(metadata: &HashMap<String, String>) -> Self {
        let page_size = metadata
            .get("page_size")
            .map(|bs| bs.parse().unwrap_or(DEFAULT_RTREE_PAGE_SIZE))
            .unwrap_or(DEFAULT_RTREE_PAGE_SIZE);
        let num_items = metadata
            .get("num_items")
            .map(|bs| bs.parse().unwrap_or(0))
            .unwrap_or(0);
        Self::from_layout(metadata, page_size, num_items)
    }
}

impl RTreeMetadata {
    fn from_layout(metadata: &HashMap<String, String>, page_size: u32, num_items: usize) -> Self {
        let page_offsets = Self::calculate_page_offsets(num_items, page_size);
        Self {
            page_size: Some(page_size),
            num_pages: page_offsets.len() as u64,
            num_items,
            bbox: Self::stored_bbox(metadata),
            page_offsets,
        }
    }

    fn stored_bbox(metadata: &HashMap<String, String>) -> BoundingBox {
        // Search uses the total bbox only to skip the tree. serde_json writes an
        // infinite bound as null, which does not parse back, so a bbox that
        // cannot be read must cover every query instead of none.
        metadata
            .get("bbox")
            .and_then(|bs| match stored_bbox_bounds(bs) {
                Ok([Some(minx), Some(miny), Some(maxx), Some(maxy)])
                    if [minx, miny, maxx, maxy]
                        .iter()
                        .all(|bound| bound.is_finite()) =>
                {
                    Some(BoundingBox::from_bounds(minx, miny, maxx, maxy))
                }
                _ => None,
            })
            .unwrap_or_else(|| {
                BoundingBox::new_with_coords(&[
                    Coord {
                        x: f64::NEG_INFINITY,
                        y: f64::NEG_INFINITY,
                    },
                    Coord {
                        x: f64::INFINITY,
                        y: f64::INFINITY,
                    },
                ])
            })
    }
}

/// Extract bounding boxes from geometry columns
pub fn extract_bounding_boxes(
    geometry_array: &dyn Array,
    geometry_field: &ArrowField,
) -> Result<RectArray> {
    let geo_array = from_arrow_array(geometry_array, geometry_field).map_err(|e| {
        Error::index(format!(
            "Construct GeoArrowArray from an Arrow Array failed: {}",
            e
        ))
    })?;
    let rect_array = bounding_box(geo_array.as_ref())?;

    Ok(rect_array)
}

struct BboxStreamStats {
    null_map: RowAddrTreeMap,
    total_bbox: BoundingBox,
    // Number of indexable items
    num_items: usize,
}

#[derive(Clone)]
pub struct RTreeIndex {
    pub(crate) metadata: Arc<RTreeMetadata>,
    store: Arc<dyn IndexStore>,
    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
    index_cache: WeakLanceCache,
    pages_reader: Arc<dyn IndexReader>,
    nulls_reader: Arc<dyn IndexReader>,
    /// Whether this segment stores physical row addresses (`true`) or row ids
    /// directly (`false`, a segment persisted before
    /// [`RTREE_ROW_ADDR_DOMAIN_VERSION`]). See
    /// [`ScalarIndex::results_are_row_addresses`].
    results_are_row_addresses: bool,
}

impl std::fmt::Debug for RTreeIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RTreeIndex")
            .field("metadata", &self.metadata)
            .field("store", &self.store)
            .finish()
    }
}

impl RTreeIndex {
    /// Load a segment written in the current format
    /// ([`RTREE_ROW_ADDR_DOMAIN_VERSION`]), which stores physical row
    /// addresses.
    ///
    /// This does not inspect the segment's `index_version`, so the result
    /// always reports [`ScalarIndex::results_are_row_addresses`] as `true`.
    /// A segment written before [`RTREE_ROW_ADDR_DOMAIN_VERSION`] stores row
    /// ids; load it through [`RTreeIndexPlugin`]'s
    /// [`ScalarIndexPlugin::load_index`] with the manifest's `index_version`
    /// so its results are not misread as row addresses on a dataset with
    /// stable row ids.
    pub async fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
    ) -> Result<Arc<Self>> {
        Self::load_inner(store, frag_reuse_index, None, index_cache, true).await
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        Self::load_inner(
            store,
            None,
            remapping,
            index_cache,
            results_are_row_addresses,
        )
        .await
    }

    async fn load_inner(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        debug_assert!(
            frag_reuse_index.is_none() || batch_remapper.is_none(),
            "RTree legacy and batch remappers are mutually exclusive"
        );
        let pages_reader = store.open_index_file(RTREE_PAGES_NAME).await?;
        let rows = pages_reader.num_rows();
        let stored = &pages_reader.schema().metadata;
        let layout = page_layout(stored, rows)?;
        let num_items = layout.num_items.ok_or_else(|| {
            Error::not_supported(format!(
                "cannot identify RTree leaves without num_items and page_size for {rows} rows"
            ))
        })?;
        let metadata = match layout.page_size {
            Some(size) => RTreeMetadata::from_layout(stored, size, num_items),
            // Leaves always occupy the prefix. Read it in bounded chunks instead
            // of using an assumed fanout to interpret branch pointers.
            None => RTreeMetadata {
                page_size: None,
                num_pages: packed_pages(num_items, rows),
                num_items,
                bbox: RTreeMetadata::stored_bbox(stored),
                page_offsets: Vec::new(),
            },
        };
        let mut index_cache = WeakLanceCache::from(index_cache);
        if layout.page_size.is_none() {
            index_cache =
                index_cache.with_key_prefix(&format!("leaf-scan-{DEFAULT_RTREE_PAGE_SIZE}"));
        } else if layout.page_size == Some(1) || !stored.contains_key("page_size") {
            // Older readers cached different page ranges for these layouts.
            index_cache = index_cache.with_key_prefix("recovered-layout");
        }
        let nulls_reader = store.open_index_file(RTREE_NULLS_NAME).await?;

        Ok(Arc::new(Self {
            metadata: Arc::new(metadata),
            store,
            frag_reuse_index,
            batch_remapper,
            index_cache,
            pages_reader,
            nulls_reader,
            results_are_row_addresses,
        }))
    }

    fn read_page_count(&self) -> u64 {
        if self.metadata.page_size.is_none() {
            self.metadata
                .num_items
                .div_ceil(DEFAULT_RTREE_PAGE_SIZE as usize) as u64
        } else {
            self.metadata.num_pages
        }
    }

    async fn page_range(&self, page_idx: u64) -> Result<Range<usize>> {
        if self.metadata.page_size.is_none() {
            let size = DEFAULT_RTREE_PAGE_SIZE as usize;
            let start = page_idx as usize * size;
            return Ok(start..start.saturating_add(size).min(self.metadata.num_items));
        }
        let start = match self.metadata.page_offsets.get(page_idx as usize) {
            None => self.pages_reader.num_rows(),
            Some(start) => *start,
        };
        let end = match self.metadata.page_offsets.get((page_idx + 1) as usize) {
            None => self.pages_reader.num_rows(),
            Some(end) => *end,
        };
        Ok(start..end)
    }

    async fn search_bbox(
        &self,
        bbox: BoundingBox,
        metrics: &dyn MetricsCollector,
    ) -> Result<RowAddrTreeMap> {
        if self.metadata.num_items == 0 || !self.metadata.bbox.rect_intersects(&bbox) {
            return Ok(RowAddrTreeMap::default());
        }

        let mut row_addrs = RowAddrTreeMap::new();
        // Siblings found in a scanned parent are fetched with bounded
        // concurrency instead of one awaited page at a time; the
        // root-to-leaf chain stays serial because a page is only enqueued
        // once its parent batch has been scanned. Results accumulate into a
        // set, so completion order does not matter. Popping the most recently
        // found page walks depth-first, so the queue holds the unvisited
        // siblings along the current paths rather than every intersecting page
        // of a level.
        let io_parallelism = self.store.io_parallelism().max(1);
        let mut deferred_pages: Vec<u64> = Vec::new();
        let mut pending_pages = stream::FuturesUnordered::new();
        let pages = self.read_page_count();
        let mut roots = if self.metadata.page_size.is_some() {
            pages - 1..pages
        } else {
            0..pages
        };

        loop {
            while pending_pages.len() < io_parallelism {
                let Some(page_id) = deferred_pages.pop().or_else(|| roots.next()) else {
                    break;
                };
                pending_pages.push(self.fetch_page(page_id, metrics));
            }
            let Some(result) = pending_pages.next().await else {
                break;
            };
            let (is_leaf, cached) = result?;
            let page = cached.as_page()?;
            if is_leaf {
                page.scan_intersects(&bbox, |row_addr| {
                    row_addrs.insert(row_addr);
                });
            } else {
                page.scan_intersects(&bbox, |page_id| {
                    deferred_pages.push(page_id);
                });
            }
        }

        Ok(row_addrs)
    }

    /// Fetch one page through the per-page cache, recording the part-load and
    /// cache hit/miss metrics every visited page owes. Returns the page's
    /// leaf flag alongside the cached decoded entry.
    async fn fetch_page(
        &self,
        page_idx: u64,
        metrics: &dyn MetricsCollector,
    ) -> Result<(bool, Arc<RTreeCacheValue>)> {
        let range = self.page_range(page_idx).await?;
        let is_leaf = range.start < self.metadata.num_items;
        let result = self
            .index_cache
            .get_or_insert_with_key_hit(RTreeCacheKey::Page(page_idx), move || async move {
                let batch = self.pages_reader.read_range(range, None).await?;
                metrics.record_part_load();
                RTreeCacheValue::from_page_batch(&batch)
            })
            .await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        Ok((is_leaf, result?.0))
    }

    async fn search_null_arc(&self, metrics: &dyn MetricsCollector) -> Result<Arc<RowAddrTreeMap>> {
        let result = self
            .index_cache
            .get_or_insert_with_key_hit(RTreeCacheKey::Nulls, move || async move {
                // Only one row
                let batch = self.nulls_reader.read_range(0..1, None).await?;
                metrics.record_part_load();
                RTreeCacheValue::from_nulls_batch(&batch)
            })
            .await;
        match &result {
            Ok((_, true)) => metrics.record_index_cache_hit(),
            _ => metrics.record_index_cache_miss(),
        }
        result?.0.as_nulls().map(Arc::clone)
    }

    async fn search_null(&self, metrics: &dyn MetricsCollector) -> Result<RowAddrTreeMap> {
        let null_map = self.search_null_arc(metrics).await?;
        Ok(Arc::unwrap_or_clone(null_map))
    }

    async fn remap_row_addrs(&self, row_addrs: RowAddrTreeMap) -> Result<RowAddrTreeMap> {
        if let Some(remapper) = &self.frag_reuse_index {
            Ok(remapper.remap_row_addrs_tree_map(&row_addrs))
        } else if let Some(remapper) = &self.batch_remapper {
            remap_row_addrs_tree_map_async(remapper.as_ref(), &row_addrs).await
        } else {
            Ok(row_addrs)
        }
    }

    async fn remap_row_addrs_ref(&self, row_addrs: &RowAddrTreeMap) -> Result<RowAddrTreeMap> {
        if let Some(remapper) = &self.frag_reuse_index {
            Ok(remapper.remap_row_addrs_tree_map(row_addrs))
        } else if let Some(remapper) = &self.batch_remapper {
            remap_row_addrs_tree_map_async(remapper.as_ref(), row_addrs).await
        } else {
            Ok(row_addrs.clone())
        }
    }

    /// Merge caller-selected RTree segments into one self-contained segment.
    ///
    /// With `new_data = None`, only the stored entries are merged.
    /// Source filters and remapping apply only to stored entries. New data must contain
    /// geometry and row addresses, as for [`ScalarIndex::update`], in the sources' row
    /// identifier domain: if the sources store row IDs, the new row addresses must equal
    /// their row IDs.
    ///
    /// Sources may be laid out with different `page_size`s. Page size controls only the
    /// output layout, so the merged segment is repacked with the first source's
    /// `page_size`, which must be at least 2.
    ///
    /// Every source must store the same kind of row identifier (see
    /// [`ScalarIndex::results_are_row_addresses`]); the merged index keeps it.
    ///
    /// `progress` reports when merging starts and when the output has been written.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::sync::Arc;
    ///
    /// use datafusion_execution::SendableRecordBatchStream;
    /// use lance_core::Result;
    /// use lance_geo::rtree::RTreeIndex;
    /// use lance_index::progress::noop_progress;
    /// use lance_index::scalar::{IndexStore, OldIndexDataFilter};
    ///
    /// async fn append(
    ///     sources: &[Arc<RTreeIndex>],
    ///     new_data: SendableRecordBatchStream,
    ///     destination: &dyn IndexStore,
    ///     filters: &[Option<OldIndexDataFilter>],
    /// ) -> Result<()> {
    ///     RTreeIndex::merge_segments(sources, Some(new_data), destination, filters, noop_progress()).await?;
    ///     Ok(())
    /// }
    /// ```
    pub async fn merge_segments(
        source_indices: &[Arc<Self>],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<OldIndexDataFilter>],
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        lance_index::resources::admission::check_unscoped_index_build("R-tree segment merge")?;
        if source_indices.is_empty() {
            return Err(Error::invalid_input(
                "RTree merge requires at least one source index",
            ));
        }
        if source_indices.len() != old_data_filters.len() {
            return Err(Error::invalid_input(format!(
                "RTree merge received {} source indices but {} filters",
                source_indices.len(),
                old_data_filters.len()
            )));
        }

        // Page size controls only the output layout, not the meaning of a leaf entry.
        let page_size = source_indices[0]
            .metadata
            .page_size
            .unwrap_or(DEFAULT_RTREE_PAGE_SIZE);
        validate_page_size(page_size)?;
        // This function is public, so a direct caller -- not just the one
        // in-repo wrapper, which already enforces this via `shared_segment_domain`
        // before opening any segment -- could supply sources that disagree.
        // Each source already carries its own `results_are_row_addresses`; check
        // them here too, rather than silently combining row ids and row
        // addresses in the same column.
        let results_are_row_addresses = source_indices[0].results_are_row_addresses;
        if source_indices
            .iter()
            .any(|source| source.results_are_row_addresses != results_are_row_addresses)
        {
            return Err(Error::invalid_input(
                "cannot merge RTree segments that disagree on whether they store row ids or row \
                 addresses -- rebuild them into one segment first",
            ));
        }
        progress
            .stage_start("merge_rtree_segments", None, "")
            .await?;
        let mut data_streams =
            Vec::with_capacity(source_indices.len() + usize::from(new_data.is_some()));
        let mut null_map = RowAddrTreeMap::new();

        for (source, filter) in source_indices.iter().zip(old_data_filters) {
            if filter_keeps_nothing(filter) {
                continue;
            }
            let (data, source_nulls) = source.retained_data(filter.as_ref()).await?;
            data_streams.push(data);
            null_map |= &source_nulls;
        }

        if let Some(new_data) = new_data {
            data_streams.push(RTreeIndexPlugin::convert_bbox_stream(new_data)?);
        }

        let combined = Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            stream::select_all(data_streams),
        ));
        let tmpdir = Arc::new(TempDir::default());
        let spill_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let (bbox_data, mut stats) =
            RTreeIndexPlugin::process_and_analyze_bbox_stream(combined, page_size, spill_store)
                .await?;
        stats.null_map |= &null_map;
        // `merge_rtree_segments` is open, and only one stage may be active at a time.
        let files = RTreeIndexPlugin::train_rtree_index(
            bbox_data,
            stats,
            page_size,
            dest_store,
            &NoopIndexBuildProgress,
        )
        .await?;
        progress.stage_complete("merge_rtree_segments").await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::RTreeIndexDetails::default())?,
            // Preserve the sources' own domain rather than the latest version this
            // build can write: merging row-id-domain segments (valid without
            // stable row ids) must not silently flip the result to address domain.
            index_version: rtree_index_version(results_are_row_addresses),
            files,
        })
    }

    /// Prepare old entries in the current row-ID domain before filtering either
    /// representation. New input must bypass this helper, even when it reuses old IDs.
    async fn retained_data(
        &self,
        old_data_filter: Option<&OldIndexDataFilter>,
    ) -> Result<(SendableRecordBatchStream, RowAddrTreeMap)> {
        let null_map = self.search_null(&NoOpMetricsCollector).await?;
        let mut null_map = self.remap_row_addrs(null_map).await?;
        if let Some(filter) = old_data_filter {
            filter.retain_old_rows(&mut null_map);
        }

        let mut data = self.clone().into_data_stream().await?;
        if let Some(remapper) = self.frag_reuse_index.clone() {
            data = remap_rtree_data(data, remapper);
        } else if let Some(remapper) = self.batch_remapper.clone() {
            data = remap_rtree_data_async(data, remapper);
        }
        if let Some(filter) = old_data_filter {
            data = filter_rtree_data(data, filter.clone());
        }
        Ok((data, null_map))
    }

    /// Create a stream of all the data in the index, in the format (bbox, row_id)
    async fn into_data_stream(self) -> Result<SendableRecordBatchStream> {
        let reader = self.store.open_index_file(RTREE_PAGES_NAME).await?;
        let reader_stream = IndexReaderStream::new_with_limit(
            reader,
            self.metadata.page_size.unwrap_or(DEFAULT_RTREE_PAGE_SIZE) as u64,
            self.metadata.num_items as u64,
        )
        .await;
        let batches = reader_stream
            .map(|fut| {
                fut.map_ok(|batch| {
                    RecordBatch::try_new(BBOX_ROWADDR_SCHEMA.clone(), batch.columns().into())
                        .unwrap()
                })
            })
            .map(|fut| fut.map_err(DataFusionError::from))
            .buffered(self.store.io_parallelism())
            .boxed();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            batches,
        )))
    }
}

impl RTreeIndex {
    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    ///
    /// Moving a row changes neither its bounding box nor whether it is null,
    /// so the stored entries are translated as they are and deleted rows are
    /// dropped. The tree is then rebuilt, because dropping rows can shrink the
    /// total bounds and the leaf layout.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        lance_index::resources::admission::check_unscoped_index_build("R-tree remap")?;
        // A legacy segment may store a page size of 1, which is only valid
        // while it holds at most one item. Such a tree is a single page at any
        // page size, so repack it with the smallest one the writer accepts
        // rather than failing the compaction that remaps it.
        let page_size = self
            .metadata
            .page_size
            .unwrap_or(DEFAULT_RTREE_PAGE_SIZE)
            .max(2);
        let null_map =
            remap_null_map(&self.search_null(&NoOpMetricsCollector).await?, mapping).await?;

        // The translator is borrowed, so the remapped entries are spilled and
        // read back as the owned stream the tree builder consumes.
        let tmpdir = Arc::new(TempDir::default());
        let spill_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut writer = spill_store
            .new_index_file("remap.tmp", BBOX_ROWADDR_SCHEMA.clone())
            .await?;
        let mut total_bbox = BoundingBox::new();
        let mut num_items = 0;
        let mut data = self.clone().into_data_stream().await?;
        while let Some(batch) = data.try_next().await? {
            let row_addrs = batch
                .column_by_name(ROW_ADDR)
                .and_then(|column| column.as_primitive_opt::<UInt64Type>())
                .ok_or_else(|| Error::internal("expected UInt64Array for RTree row addresses"))?;
            let remapped = mapping.remap_row_addrs(row_addrs.values()).await?;
            let mut retained = Vec::with_capacity(remapped.len());
            let mut new_row_addrs = Vec::with_capacity(remapped.len());
            for (position, row_addr) in remapped.into_iter().enumerate() {
                if let Some(row_addr) = row_addr {
                    retained.push(position as u32);
                    new_row_addrs.push(row_addr);
                }
            }
            if retained.is_empty() {
                continue;
            }
            let bboxes = if retained.len() == batch.num_rows() {
                batch.column(0).clone()
            } else {
                arrow_select::take::take(batch.column(0), &UInt32Array::from(retained), None)?
            };
            let remapped_batch = RecordBatch::try_new(
                BBOX_ROWADDR_SCHEMA.clone(),
                vec![bboxes, Arc::new(UInt64Array::from(new_row_addrs))],
            )?;
            total_bbox.add_geo_arrow_array(&extract_bounding_boxes(
                remapped_batch.column(0).as_ref(),
                BBOX_ROWADDR_SCHEMA.field(0),
            )?)?;
            num_items += remapped_batch.num_rows();
            writer.write_record_batch(remapped_batch).await?;
        }
        writer.finish().await?;

        let reader = spill_store.open_index_file("remap.tmp").await?;
        let stream = IndexReaderStream::new(reader, page_size as u64)
            .await
            .map(|fut| fut.map_err(DataFusionError::from))
            .buffered(spill_store.io_parallelism())
            .boxed();
        let remapped_data = Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            stream,
        ));
        let stats = BboxStreamStats {
            null_map,
            total_bbox,
            num_items,
        };
        let files = RTreeIndexPlugin::train_rtree_index(
            remapped_data,
            stats,
            page_size,
            dest_store,
            &NoopIndexBuildProgress,
        )
        .await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::RTreeIndexDetails::default())?,
            // Preserve this segment's own domain: remapping a row-id-domain
            // segment (valid without stable row ids, where a row id already
            // is a row address) must not silently flip it to address domain.
            index_version: rtree_index_version(self.results_are_row_addresses),
            files,
        })
    }
}

/// Translate a stored null map through `mapping`, dropping deleted rows.
///
/// Addresses are translated in bounded slices, so the temporary storage does
/// not grow with the number of null rows.
async fn remap_null_map(
    null_map: &RowAddrTreeMap,
    mapping: RowAddrTranslatorRef<'_>,
) -> Result<RowAddrTreeMap> {
    const TRANSLATION_SLICE: usize = 64 * 1024;
    let Some(row_addrs) = null_map.row_addrs() else {
        return Err(Error::invalid_input(
            "RTree null map selects whole fragments, so it cannot be remapped row by row",
        ));
    };
    let mut row_addrs = row_addrs.map(u64::from);
    let mut remapped = RowAddrTreeMap::new();
    let mut slice = Vec::with_capacity(TRANSLATION_SLICE.min(null_map.len().unwrap_or(0) as usize));
    loop {
        slice.clear();
        slice.extend(row_addrs.by_ref().take(TRANSLATION_SLICE));
        if slice.is_empty() {
            return Ok(remapped);
        }
        for row_addr in mapping.remap_row_addrs(&slice).await?.into_iter().flatten() {
            remapped.insert(row_addr);
        }
    }
}

fn filter_keeps_nothing(filter: &Option<OldIndexDataFilter>) -> bool {
    match filter {
        Some(
            OldIndexDataFilter::Fragments { to_keep, .. }
            | OldIndexDataFilter::RowAddresses { to_keep, .. },
        ) => to_keep.is_empty(),
        Some(OldIndexDataFilter::RowIds(valid)) => valid.is_empty(),
        None => false,
    }
}

fn filter_rtree_data(
    data: SendableRecordBatchStream,
    filter: OldIndexDataFilter,
) -> SendableRecordBatchStream {
    let schema = data.schema();
    let filtered = data.map(move |batch_result| {
        let batch = batch_result?;
        let row_ids = batch
            .column_by_name(ROW_ADDR)
            .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
            .ok_or_else(|| Error::internal("expected UInt64Array for RTree row addresses"))?;
        let mask = filter.filter_row_ids(row_ids);
        Ok(arrow_select::filter::filter_record_batch(&batch, &mask)?)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, filtered))
}

fn remap_rtree_data(
    data: SendableRecordBatchStream,
    remapper: Arc<dyn RowIdRemapper>,
) -> SendableRecordBatchStream {
    let schema = data.schema();
    let remapped = data.map(move |batch_result| {
        let batch = batch_result?;
        // The row address is column 1 in BBOX_ROWADDR_SCHEMA.
        Ok(remapper.remap_row_ids_record_batch(batch, 1)?)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, remapped))
}

fn remap_rtree_data_async(
    data: SendableRecordBatchStream,
    remapper: Arc<dyn BatchRowIdRemapper>,
) -> SendableRecordBatchStream {
    let schema = data.schema();
    let remapped = data.and_then(move |batch| {
        let remapper = remapper.clone();
        // The row address is column 1 in BBOX_ROWADDR_SCHEMA.
        async move { Ok(remap_record_batch_async(remapper.as_ref(), batch, 1).await?) }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, remapped))
}

/// Merge caller-selected RTree segments into one self-contained segment.
///
/// Use [`RTreeIndex::merge_segments`] with `new_data = None` for the same operation.
#[deprecated(note = "use RTreeIndex::merge_segments with new_data = None")]
pub async fn merge_rtree_indices(
    source_indices: &[Arc<RTreeIndex>],
    dest_store: &dyn IndexStore,
    old_data_filters: &[Option<OldIndexDataFilter>],
) -> Result<CreatedIndex> {
    lance_index::resources::admission::check_unscoped_index_build("R-tree segment merge")?;
    RTreeIndex::merge_segments(
        source_indices,
        None,
        dest_store,
        old_data_filters,
        noop_progress(),
    )
    .await
}

impl DeepSizeOf for RTreeIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        let mut total_size = 0;

        total_size += self.store.deep_size_of_children(context);

        total_size
    }
}

#[async_trait]
impl Index for RTreeIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        serde_json::to_value(self.metadata.clone())
            .map_err(|e| Error::internal(format!("Error serializing statistics: {}", e)))
    }

    async fn prewarm(&self) -> Result<()> {
        // One awaited read per page serializes prewarm into num_pages round
        // trips on remote storage. Buffer the per-page reads at the store's
        // IO parallelism so the round trips overlap. Each future reads exactly
        // its page's range, because uniform page_size batches would straddle
        // level boundaries.
        let mut page_reads = stream::iter(0..self.read_page_count())
            .map(|page_id| async move {
                let range = self.page_range(page_id).await?;
                let batch = self.pages_reader.read_range(range, None).await?;
                let entry = Arc::new(RTreeCacheValue::from_page_batch(&batch)?);
                self.index_cache
                    .with_load_origin(CacheLoadOrigin::Warm)
                    .insert_with_key(&RTreeCacheKey::Page(page_id), entry)
                    .await;
                Ok::<(), Error>(())
            })
            .buffer_unordered(self.store.io_parallelism().max(1));
        while let Some(result) = page_reads.next().await {
            result?;
        }

        let batch = self.nulls_reader.read_range(0..1, None).await?;
        let entry = Arc::new(RTreeCacheValue::from_nulls_batch(&batch)?);
        self.index_cache
            .with_load_origin(CacheLoadOrigin::Warm)
            .insert_with_key(&RTreeCacheKey::Nulls, entry)
            .await;

        Ok(())
    }

    fn index_type(&self) -> IndexType {
        IndexType::RTree
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        let mut frag_ids = RoaringBitmap::default();

        let mut reader_stream = self.clone().into_data_stream().await?;
        if let Some(remapper) = self.frag_reuse_index.clone() {
            reader_stream = remap_rtree_data(reader_stream, remapper);
        } else if let Some(remapper) = self.batch_remapper.clone() {
            reader_stream = remap_rtree_data_async(reader_stream, remapper);
        }
        while let Some(page) = reader_stream.try_next().await? {
            let mut page_frag_ids = page
                .column(1)
                .as_primitive::<UInt64Type>()
                .iter()
                .flatten()
                .map(|row_addr| RowAddress::from(row_addr).fragment_id())
                .collect::<Vec<_>>();
            page_frag_ids.sort();
            page_frag_ids.dedup();
            frag_ids |= RoaringBitmap::from_sorted_iter(page_frag_ids).unwrap();
        }
        Ok(frag_ids)
    }
}

#[async_trait]
impl ScalarIndex for RTreeIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query.as_any().downcast_ref::<GeoQuery>().unwrap();
        match query {
            GeoQuery::IntersectQuery(query) => {
                let geo_array =
                    extract_bounding_boxes(query.value.to_array()?.as_ref(), &query.field)?;
                let bbox = total_bounds(&geo_array)?;
                let rowids = self.search_bbox(bbox, metrics).await?;
                let null_map = self.search_null_arc(metrics).await?;
                let rowids = self.remap_row_addrs(rowids).await?;
                let null_map = self.remap_row_addrs_ref(null_map.as_ref()).await?;
                Ok(SearchResult::AtMost(NullableRowAddrSet::new(
                    rowids, null_map,
                )))
            }
            GeoQuery::IsNull => {
                let null_map = self.search_null_arc(metrics).await?;
                let null_map = self.remap_row_addrs_ref(null_map.as_ref()).await?;
                Ok(SearchResult::Exact(NullableRowAddrSet::new(
                    null_map,
                    RowAddrTreeMap::default(),
                )))
            }
        }
    }

    fn can_remap(&self) -> bool {
        true
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(mapping.into(), dest_store).await
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.remap_with(translator.as_ref(), dest_store).await
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        lance_index::resources::admission::check_unscoped_index_build("R-tree update")?;
        Self::merge_segments(
            &[Arc::new(self.clone())],
            Some(new_data),
            dest_store,
            &[old_data_filter],
            noop_progress(),
        )
        .await
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(TrainingCriteria::new(TrainingOrdering::None).with_row_addr())
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        let params = serde_json::to_value(RTreeParameters {
            page_size: self.metadata.page_size,
        })?;
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::RTree).with_params(&params))
    }
}

/// Parameters for a rtree index
#[derive(Debug, Serialize, Deserialize, Clone)]
struct RTreeParameters {
    /// The number of rows to include in each page
    pub page_size: Option<u32>,
}

pub struct RTreeTrainingRequest {
    parameters: RTreeParameters,
    criteria: TrainingCriteria,
}

impl RTreeTrainingRequest {
    fn new(parameters: RTreeParameters) -> Self {
        Self {
            parameters,
            // RTree indexes store physical row addresses rather than row ids,
            // so an FRI can repair them after a rewrite.
            criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        }
    }
}

impl Default for RTreeTrainingRequest {
    fn default() -> Self {
        Self::new(RTreeParameters {
            page_size: Some(DEFAULT_RTREE_PAGE_SIZE),
        })
    }
}

impl TrainingRequest for RTreeTrainingRequest {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

#[derive(Debug, Default)]
pub struct RTreeIndexPlugin;

impl RTreeIndexPlugin {
    fn validate_schema(schema: &ArrowSchema) -> Result<()> {
        if schema.fields().len() != 2 {
            return Err(Error::invalid_input_source(
                "RTree index schema must have exactly two fields".into(),
            ));
        }

        let row_addr_field = schema.field_with_name(ROW_ADDR)?;
        if *row_addr_field.data_type() != DataType::UInt64 {
            return Err(Error::invalid_input_source(
                "Second field in RTree index schema must be of type UInt64".into(),
            ));
        }
        Ok(())
    }

    fn convert_bbox_stream(source: SendableRecordBatchStream) -> Result<SendableRecordBatchStream> {
        let bbox_stream = source
            .map_err(DataFusionError::into)
            .and_then(move |batch| async move {
                let schema = batch.schema();
                let geometry_field = schema.field(0);
                let geometry_array = batch.column(0);
                let bbox_array = extract_bounding_boxes(geometry_array, geometry_field)?;

                let bbox_schema = Arc::new(ArrowSchema::new(vec![
                    // Index bounds use a fixed schema; CRS metadata stays on the
                    // dataset's geometry field.
                    BBOX_FIELD.as_ref().clone().with_nullable(true),
                    ArrowField::new(ROW_ADDR, DataType::UInt64, false),
                ]));
                RecordBatch::try_new(
                    bbox_schema,
                    vec![bbox_array.into_array_ref(), batch.column(1).clone()],
                )
                .map_err(DataFusionError::from)
            });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            bbox_stream,
        )))
    }

    /// Processes a bounding box data stream, separating null and empty elements, and collects
    /// statistics about indexable elements.
    async fn process_and_analyze_bbox_stream(
        mut data: SendableRecordBatchStream,
        page_size: u32,
        spill_store: Arc<LanceIndexStore>,
    ) -> Result<(SendableRecordBatchStream, BboxStreamStats)> {
        let mut null_rowaddrs = RowAddrTreeMap::new();
        let mut total_bbox = BoundingBox::new();
        let mut num_items = 0;

        let schema = data.schema();

        let mut writer = spill_store
            .new_index_file("analyze.tmp", BBOX_ROWADDR_SCHEMA.clone())
            .await?;

        while let Some(batch) = data.try_next().await? {
            let bbox_array = extract_bounding_boxes(&batch.column(0), batch.schema().field(0))?;
            let rowaddr_array = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();

            total_bbox.add_geo_arrow_array(&bbox_array)?;

            let num_rows = bbox_array.len();

            let mut indexable_indices = Vec::with_capacity(num_rows);
            let lower = bbox_array.lower().raw_buffers();
            let upper = bbox_array.upper().raw_buffers();
            let (min_x, min_y) = (&lower[0][..num_rows], &lower[1][..num_rows]);
            let (max_x, max_y) = (&upper[0][..num_rows], &upper[1][..num_rows]);
            let x_bounds = min_x.iter().zip(max_x);
            let y_bounds = min_y.iter().zip(max_y);

            for (i, ((minx, maxx), (miny, maxy))) in x_bounds.zip(y_bounds).enumerate() {
                if bbox_array.is_null(i) {
                    let rowaddr = rowaddr_array.value(i);
                    null_rowaddrs.insert(rowaddr);
                } else if !(minx > maxx || miny > maxy) {
                    indexable_indices.push(i as u32);
                }
            }

            let new_batch = if indexable_indices.is_empty() {
                // No indexable bounds, skip write.
                continue;
            } else if indexable_indices.len() == num_rows {
                batch
            } else {
                batch.take(&UInt32Array::from(indexable_indices))?
            };

            num_items += new_batch.num_rows();
            writer.write_record_batch(new_batch).await?;
        }
        writer.finish().await?;
        let reader = spill_store.open_index_file("analyze.tmp").await?;
        let stream = IndexReaderStream::new(reader, page_size as u64)
            .await
            .map(|fut| fut.map_err(DataFusionError::from))
            .buffered(spill_store.io_parallelism())
            .boxed();
        let new_data = RecordBatchStreamAdapter::new(schema.clone(), stream);

        Ok((
            Box::pin(new_data),
            BboxStreamStats {
                null_map: null_rowaddrs,
                total_bbox,
                num_items,
            },
        ))
    }

    async fn train_rtree_page(
        batch: RecordBatch,
        page_id: u64,
        writer: &mut dyn IndexWriter,
    ) -> Result<EncodedBatch> {
        let geo_array = extract_bounding_boxes(batch.column(0).as_ref(), batch.schema().field(0))?;
        let bbox = total_bounds(&geo_array)?;
        let new_batch = RecordBatch::try_new(
            RTREE_PAGE_SCHEMA.clone(),
            vec![batch.column(0).clone(), batch.column(1).clone()],
        )?;
        writer.write_record_batch(new_batch).await?;
        Ok(EncodedBatch { bbox, page_id })
    }

    fn encoded_batches_into_batch_stream(
        batches: Vec<EncodedBatch>,
        batch_size: u32,
    ) -> SendableRecordBatchStream {
        let batches = batches
            .chunks(batch_size as usize)
            .map(|chunk| {
                let bbox_type = RectType::new(Dimension::XY, Default::default());
                let mut bbox_builder = RectBuilder::with_capacity(bbox_type, chunk.len());
                let mut page_ids = UInt64Array::builder(chunk.len());

                for item in chunk {
                    bbox_builder.push_rect(Some(&item.bbox));
                    page_ids.append_value(item.page_id);
                }

                RecordBatch::try_new(
                    RTREE_PAGE_SCHEMA.clone(),
                    vec![
                        bbox_builder.finish().into_array_ref(),
                        Arc::new(page_ids.finish()),
                    ],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();

        Box::pin(RecordBatchStreamAdapter::new(
            RTREE_PAGE_SCHEMA.clone(),
            stream::iter(batches).map(Ok).boxed(),
        ))
    }

    pub async fn write_index(
        sorted_data: SendableRecordBatchStream,
        num_items: usize,
        total_bbox: BoundingBox,
        store: &dyn IndexStore,
        page_size: u32,
    ) -> Result<IndexFile> {
        validate_page_size(page_size)?;
        let mut page_idx: u64 = 0;
        let mut writer = store
            .new_index_file(RTREE_PAGES_NAME, RTREE_PAGE_SCHEMA.clone())
            .await?;

        if num_items > 0 {
            let mut current_level = Some((sorted_data, num_items));
            while let Some((data, num_items)) = current_level.take() {
                if num_items <= page_size as usize {
                    // A tree that fits in one page reaches here straight from
                    // the sorter, in its batch size rather than page_size, so
                    // concatenate it like the levels below: the root must be a
                    // single page or `num_pages` disagrees with the layout
                    // readers derive from `num_items`.
                    let mut root = chunk_concat_stream(data, page_size as usize);
                    while let Some(batch) = root.try_next().await? {
                        Self::train_rtree_page(batch, page_idx, writer.as_mut()).await?;
                        page_idx += 1;
                    }
                } else {
                    let mut next_level = vec![];
                    let mut paged_source = chunk_concat_stream(data, page_size as usize);
                    while let Some(batch) = paged_source.try_next().await? {
                        let encoded_batch =
                            Self::train_rtree_page(batch, page_idx, writer.as_mut()).await?;
                        page_idx += 1;
                        next_level.push(encoded_batch);
                    }
                    if !next_level.is_empty() {
                        let next_num_items = next_level.len();
                        current_level = Some((
                            Self::encoded_batches_into_batch_stream(next_level, page_size),
                            next_num_items,
                        ));
                    }
                }
            }
        }

        writer
            .finish_with_metadata(
                RTreeMetadata::new(page_size, page_idx, num_items, total_bbox).into_map(),
            )
            .await
    }

    pub async fn write_nulls(
        store: &dyn IndexStore,
        null_map: RowAddrTreeMap,
    ) -> Result<IndexFile> {
        let mut writer = store
            .new_index_file(RTREE_NULLS_NAME, RTREE_NULLS_SCHEMA.clone())
            .await?;
        let mut bytes = Vec::new();
        null_map.serialize_into(&mut bytes)?;
        let batch = RecordBatch::try_new(
            RTREE_NULLS_SCHEMA.clone(),
            vec![Arc::new(BinaryArray::from_vec(vec![&bytes]))],
        )?;

        writer.write_record_batch(batch).await?;
        writer.finish().await
    }

    async fn train_rtree_index(
        bbox_data: SendableRecordBatchStream,
        stats: BboxStreamStats,
        page_size: u32,
        store: &dyn IndexStore,
        progress: &dyn IndexBuildProgress,
    ) -> Result<Vec<IndexFile>> {
        // `write_index` checks this too, but only after the sort has run.
        validate_page_size(page_size)?;
        // new sorted stream
        let sorter = HilbertSorter::new(stats.total_bbox);
        let sorted_data = sorter.sort(bbox_data).await?;
        let sorted_data = stage_until_first_batch(progress, "sort_bboxes", sorted_data).await?;

        progress
            .stage_start("write_rtree_index", None, "files")
            .await?;
        let page_file = Self::write_index(
            sorted_data,
            stats.num_items,
            stats.total_bbox,
            store,
            page_size,
        )
        .await?;

        let nulls_file = Self::write_nulls(store, stats.null_map).await?;
        progress.stage_complete("write_rtree_index").await?;

        Ok(vec![page_file, nulls_file])
    }
}

#[async_trait]
impl BasicTrainer for RTreeIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        _field: &ArrowField,
    ) -> Result<Box<dyn TrainingRequest>> {
        let params = serde_json::from_str::<RTreeParameters>(params)?;
        if let Some(page_size) = params.page_size {
            validate_page_size(page_size)?;
        }
        Ok(Box::new(RTreeTrainingRequest::new(params)))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn lance_index::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        lance_index::resources::admission::check_unscoped_index_build("rtree trainer")?;
        Self::validate_schema(&data.schema())?;

        let request = request
            .as_any()
            .downcast_ref::<RTreeTrainingRequest>()
            .unwrap();
        let page_size = request
            .parameters
            .page_size
            .unwrap_or(DEFAULT_RTREE_PAGE_SIZE);
        validate_page_size(page_size)?;

        let bbox_data = Self::convert_bbox_stream(data)?;
        let tmpdir = Arc::new(TempDir::default());
        let spill_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        progress.stage_start("compute_bboxes", None, "rows").await?;
        let (bbox_data, stats) =
            Self::process_and_analyze_bbox_stream(bbox_data, page_size, spill_store.clone())
                .await?;
        progress.stage_complete("compute_bboxes").await?;

        let files =
            Self::train_rtree_index(bbox_data, stats, page_size, index_store, progress.as_ref())
                .await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pb::RTreeIndexDetails::default())?,
            index_version: RTREE_INDEX_VERSION,
            files,
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for RTreeIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "RTree"
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        RTREE_INDEX_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(GeoQueryParser::new(
            index_name,
            self.name().to_string(),
        )))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= RTREE_ROW_ADDR_DOMAIN_VERSION;
        Ok(RTreeIndex::load_inner(
            index_store,
            frag_reuse_index,
            None,
            cache,
            results_are_row_addresses,
        )
        .await? as Arc<dyn ScalarIndex>)
    }
    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(RTREE_ROW_ADDR_DOMAIN_VERSION)
    }

    fn supports_eager_remap(&self) -> bool {
        true
    }

    fn supports_merge(&self) -> bool {
        true
    }

    fn old_data_address_domain(&self, _reference_index: &dyn ScalarIndex) -> bool {
        true
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= RTREE_ROW_ADDR_DOMAIN_VERSION;
        Ok(RTreeIndex::load_with_remapping(
            index_store,
            remapping,
            cache,
            results_are_row_addresses,
        )
        .await?)
    }
}

struct EncodedBatch {
    bbox: BoundingBox,
    page_id: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::is_empty_rect;
    use arrow_array::ArrayRef;
    use arrow_schema::Schema;
    use geo_types::{LineString, Rect, coord, line_string};
    use geoarrow_array::GeoArrowArrayAccessor;
    use geoarrow_array::builder::{LineStringBuilder, PointBuilder, RectBuilder};
    use geoarrow_schema::{Dimension, LineStringType, PointType, RectType};
    use lance_core::cache::{CacheDecode, CacheEntry, CacheKey, CacheMissReason};
    use lance_core::utils::tempfile::TempObjDir;
    use lance_index::frag_reuse::{FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::registry::VALUE_COLUMN_NAME;
    use rand::Rng;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[rstest::rstest]
    #[case::leaf("leaf")]
    #[case::internal("internal")]
    #[case::nulls("nulls")]
    #[case::empty_leaf("empty_leaf")]
    #[case::empty_nulls("empty_nulls")]
    fn test_rtree_cache_codec(#[case] kind: &str) {
        let codec = RTreeCacheKey::codec().expect("RTree entries must support disk caching");
        let batch = if kind.ends_with("nulls") {
            let mut bitmap = Vec::new();
            RowAddrTreeMap::from_iter([7, (2_u64 << 32) | 9])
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
            Arc::new(RTreeCacheValue::from_nulls_batch(&batch).unwrap())
        } else {
            Arc::new(RTreeCacheValue::from_page_batch(&batch).unwrap())
        };
        let entry: CacheEntry = expected.clone();
        let dir = TempDir::default();
        let path = dir.std_path().join("rtree.cache");
        codec
            .serialize(&entry, &mut std::fs::File::create(&path).unwrap())
            .unwrap();
        drop(entry);
        let bytes = bytes::Bytes::from(std::fs::read(path).unwrap());
        let restored = codec.deserialize(&bytes).hit().unwrap();
        let restored = restored.downcast_ref::<RTreeCacheValue>().unwrap();
        assert_eq!(restored, expected.as_ref());
        if !kind.ends_with("nulls") {
            assert_eq!(restored.as_page().unwrap().len(), batch.num_rows());
        }
        // The complete envelope ends at byte 39; truncating anywhere inside the
        // body must fail as a BodyError cache miss.
        for len in (39..bytes.len()).step_by((bytes.len().saturating_sub(39) / 16).max(1)) {
            assert!(
                matches!(
                    codec.deserialize(&bytes.slice(..len)),
                    CacheDecode::Miss(CacheMissReason::BodyError)
                ),
                "truncated {kind} entry with {len} bytes must be a cache miss"
            );
        }
    }

    fn expected_num_pages(num_items: usize, page_size: u32) -> u64 {
        RTreeMetadata::calculate_page_offsets(num_items, page_size).len() as u64
    }

    #[test]
    fn test_rejects_page_size_that_cannot_reduce_tree_levels() {
        let plugin = RTreeIndexPlugin;
        let field = ArrowField::new("geometry", DataType::Null, true);
        let error = plugin
            .new_training_request(r#"{"page_size":1}"#, &field)
            .err()
            .unwrap();
        assert!(error.to_string().contains("page_size must be at least 2"));
    }

    #[rstest::rstest]
    #[case::non_reducing(1, 2, None)]
    #[case::zero_size(0, 0, None)]
    #[case::impossible_total(2, 3, None)]
    #[case::zero_count(2, 5, Some("0"))]
    #[case::malformed(2, 5, Some("unknown"))]
    #[case::wrong_count(2, 5, Some("4"))]
    fn test_invalid_rtree_layout(
        #[case] size: usize,
        #[case] rows: usize,
        #[case] items: Option<&str>,
    ) {
        let mut metadata = HashMap::from([("page_size".to_owned(), size.to_string())]);
        if let Some(items) = items {
            metadata.insert("num_items".to_owned(), items.to_owned());
        }
        let error = page_layout(&metadata, rows).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        let message = error.to_string();
        if items == Some("unknown") {
            assert!(message.contains("invalid num_items"));
        } else {
            assert!(message.contains(&format!("{rows} rows")));
        }
    }

    #[test]
    fn test_rtree_without_page_size() {
        let metadata = HashMap::new();
        assert_eq!(page_layout(&metadata, 0).unwrap().num_items, Some(0));
        assert_eq!(page_layout(&metadata, 4).unwrap().num_items, Some(4));
        // Five rows may be a single leaf or three items plus two child pointers.
        assert_eq!(page_layout(&metadata, 5).unwrap().num_items, None);
        let legacy = HashMap::from([("page_size".to_owned(), "1".to_owned())]);
        assert_eq!(page_layout(&legacy, 0).unwrap().num_items, Some(0));
    }

    #[rstest::rstest]
    #[case::unique(3, 5, Some(2))]
    #[case::default(16_773_121, 16_777_217, Some(DEFAULT_RTREE_PAGE_SIZE))]
    #[case::ambiguous(5, 7, None)]
    fn test_rtree_derive_page_size(
        #[case] items: usize,
        #[case] rows: usize,
        #[case] expected: Option<u32>,
    ) {
        let metadata = HashMap::from([("num_items".to_owned(), items.to_string())]);
        let layout = page_layout(&metadata, rows).unwrap();
        assert_eq!(layout.page_size, expected);
        assert_eq!(layout.num_items, Some(items));
    }

    /// Loading follows the layout derived from `num_items` and `page_size`, so an
    /// absent key and the page per sorter batch older writers stored both load as
    /// one page, including legacy single-item trees.
    #[rstest::rstest]
    #[case::absent(10_000, 9000, None)]
    #[case::one_page_per_sorter_batch(10_000, 9000, Some("2"))]
    #[case::legacy_page_size_one(1, 1, Some("1"))]
    fn test_metadata_num_pages(
        #[case] page_size: u32,
        #[case] num_items: usize,
        #[case] stored: Option<&str>,
    ) {
        let mut metadata = HashMap::from([
            ("page_size".to_owned(), page_size.to_string()),
            ("num_items".to_owned(), num_items.to_string()),
        ]);
        if let Some(value) = stored {
            metadata.insert("num_pages".to_owned(), value.to_owned());
        }
        assert_eq!(RTreeMetadata::from(&metadata).num_pages, 1);
    }

    #[rstest::rstest]
    #[case::missing(None, false)]
    #[case::invalid(Some("two"), true)]
    #[case::zero(Some("0"), true)]
    #[tokio::test]
    async fn test_rtree_scan_summary_page_size(
        #[case] page_size: Option<&str>,
        #[case] is_invalid: bool,
    ) {
        let tmpdir = TempObjDir::default();
        let store = LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let mut writer = store
            .new_index_file(RTREE_PAGES_NAME, RTREE_PAGE_SCHEMA.clone())
            .await
            .unwrap();
        let metadata = page_size
            .map(|size| ("page_size".to_owned(), size.to_owned()))
            .into_iter()
            .collect();
        writer.finish_with_metadata(metadata).await.unwrap();

        match read_rtree_scan_summary(&store).await {
            Ok(summary) => {
                assert!(!is_invalid);
                assert_eq!((summary.num_items, summary.num_pages), (Some(0), Some(0)));
                assert_eq!((summary.page_size, summary.bounds), (None, None));
            }
            Err(error) => {
                assert!(is_invalid);
                assert!(matches!(error, Error::CorruptFile { .. }));
                assert!(
                    error.to_string().contains("page size")
                        || error.to_string().contains("page_size")
                );
            }
        }
    }

    fn convert_bbox_rowid_batch_stream(
        geo_array: &dyn GeoArrowArray,
        row_id_array: ArrayRef,
    ) -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            geo_array.data_type().to_field(VALUE_COLUMN_NAME, true),
            ArrowField::new(ROW_ADDR, DataType::UInt64, false),
        ]));

        let batch =
            RecordBatch::try_new(schema.clone(), vec![geo_array.to_array_ref(), row_id_array])
                .unwrap();

        let stream = stream::once(async move { Ok(batch) });
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    async fn train_index(
        geo_array: &dyn GeoArrowArray,
        page_size: Option<u32>,
    ) -> (Arc<RTreeIndex>, Arc<LanceIndexStore>, TempObjDir) {
        let page_size = page_size.unwrap_or(DEFAULT_RTREE_PAGE_SIZE);
        let bbox_array = bounding_box(geo_array).unwrap();
        let num_items = (0..bbox_array.len())
            .filter(|i| !bbox_array.is_null(*i) && !is_empty_rect(&bbox_array.value(*i).unwrap()))
            .count();

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let stream = convert_bbox_rowid_batch_stream(
            geo_array,
            Arc::new(UInt64Array::from(
                (0..geo_array.len() as u64).collect::<Vec<_>>(),
            )),
        );

        let plugin = RTreeIndexPlugin;
        plugin
            .train_index(
                stream,
                store.as_ref(),
                Box::new(RTreeTrainingRequest::new(RTreeParameters {
                    page_size: Some(page_size),
                })),
                None,
                lance_index::progress::noop_progress(),
            )
            .await
            .unwrap();

        let pages_reader = store.open_index_file(RTREE_PAGES_NAME).await.unwrap();
        let stored = &pages_reader.schema().metadata;
        let metadata = RTreeMetadata::from(stored);
        assert_eq!(metadata.num_items, num_items);
        let scan = read_rtree_scan_summary(store.as_ref()).await.unwrap();
        assert_eq!(scan.num_items, Some(num_items as u64));
        assert_eq!(
            scan.num_pages,
            Some(expected_num_pages(num_items, page_size))
        );
        assert_eq!(scan.page_size, Some(u64::from(page_size)));
        assert_eq!(
            scan.bounds.is_some(),
            num_items != 0 && serde_json::from_str::<BoundingBox>(&stored["bbox"]).is_ok()
        );
        // Loading derives the page count, so check the key the writer stored:
        // older readers still start their page walk from it.
        assert_eq!(
            stored["num_pages"],
            expected_num_pages(num_items, page_size).to_string()
        );

        (
            RTreeIndex::load(store.clone(), None, &LanceCache::no_cache())
                .await
                .unwrap(),
            store,
            tmpdir,
        )
    }

    // Spill-enabled index builds share the cached DataFusion memory pool within the
    // test process, so keep them in one resource group. A page_size above the
    // sorter's 8192-row batches keeps all 10000 items in a single root page.
    #[rstest::rstest]
    #[case::multi_level(16)]
    #[case::single_page(10_000)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_bbox(#[case] page_size: u32) {
        let bbox_type = RectType::new(Dimension::XY, Default::default());

        let mut rng = rand::rng();
        let mut rect_builder = RectBuilder::new(bbox_type.clone());
        let num_items = 10000;

        for _ in 0..num_items {
            let x1 = rng.random_range(-1000.0..1000.0);
            let y1 = rng.random_range(-1000.0..1000.0);
            let x2 = rng.random_range(x1..x1 + 10.0);
            let y2 = rng.random_range(y1..y1 + 10.0);

            rect_builder.push_rect(Some(&Rect::new(
                coord! { x: x1, y: y1 },
                coord! { x: x2, y: y2 },
            )));
        }
        let rect_arr = rect_builder.finish();

        let (rtree_index, _store, _tmpdir) = train_index(&rect_arr, Some(page_size)).await;

        let mut search_bbox = BoundingBox::new();
        search_bbox.add_rect(&Rect::new(
            coord! { x: 10.5, y: 1.5 },
            coord! { x: 99.5, y: 200.5 },
        ));
        let row_ids = rtree_index
            .search_bbox(search_bbox, &NoOpMetricsCollector)
            .await
            .unwrap();

        let mut expected_row_ids = RowAddrTreeMap::new();
        for i in 0..rect_arr.len() {
            let mut bbox = BoundingBox::new();
            bbox.add_rect(&rect_arr.value(i).unwrap());
            if search_bbox.rect_intersects(&bbox) {
                expected_row_ids.insert(i as u64);
            }
        }
        assert_eq!(row_ids, expected_row_ids);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_null() {
        let point_type = PointType::new(Dimension::XY, Default::default());

        let mut rng = rand::rng();
        let num_points = 10000;
        let null_probability = 0.001; // 0.1%

        let mut expected_nulls = Vec::new();
        let mut point_builder = PointBuilder::new(point_type.clone());

        for i in 0..num_points {
            if rng.random_bool(null_probability) {
                point_builder.push_null();
                expected_nulls.push(RowAddress::new_from_parts(0, i as u32));
            } else {
                let x = rng.random_range(-1000.0..1000.0);
                let y = rng.random_range(-1000.0..1000.0);
                point_builder.push_point(Some(&geo_types::point!(x: x, y: y)));
            }
        }
        let point_arr = point_builder.finish();

        let (rtree_index, _store, _tmpdir) = train_index(&point_arr, None).await;
        let row_addrs = rtree_index
            .search_null(&NoOpMetricsCollector)
            .await
            .unwrap();

        let mut actual_nulls = row_addrs.row_addrs().unwrap().collect::<Vec<_>>();
        actual_nulls.sort();
        expected_nulls.sort();

        assert_eq!(actual_nulls, expected_nulls);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_empty_geometries_are_not_indexed() {
        let line_string_type = LineStringType::new(Dimension::XY, Default::default());
        let mut builder = LineStringBuilder::new(line_string_type);
        builder
            .push_line_string(Some(&line_string![(x: 1.0, y: 2.0), (x: 3.0, y: 4.0)]))
            .unwrap();
        builder
            .push_line_string(Some(&line_string![(x: 2.0, y: 3.0)]))
            .unwrap();
        builder
            .push_line_string(Some(&LineString::new(vec![])))
            .unwrap();
        builder.push_line_string(None::<&LineString>).unwrap();
        let geometries = builder.finish();

        let (rtree_index, _store, _tmpdir) = train_index(&geometries, Some(4)).await;

        assert_eq!(rtree_index.metadata.num_items, 2);
        assert_eq!(rtree_index.metadata.bbox.minx(), 1.0);
        assert_eq!(rtree_index.metadata.bbox.miny(), 2.0);
        assert_eq!(rtree_index.metadata.bbox.maxx(), 3.0);
        assert_eq!(rtree_index.metadata.bbox.maxy(), 4.0);

        let query = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 0.0, y: 0.0 },
            coord! { x: 5.0, y: 5.0 },
        ));
        let mut expected_match = RowAddrTreeMap::new();
        expected_match.insert(0);
        expected_match.insert(1);
        assert_eq!(
            rtree_index
                .search_bbox(query, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected_match
        );

        let mut expected_null = RowAddrTreeMap::new();
        expected_null.insert(3);
        assert_eq!(
            rtree_index
                .search_null(&NoOpMetricsCollector)
                .await
                .unwrap(),
            expected_null
        );

        let line_string_type = LineStringType::new(Dimension::XY, Default::default());
        let mut builder = LineStringBuilder::new(line_string_type);
        builder.push_empty();
        builder.push_empty();
        let empty_geometries = builder.finish();

        let (empty_index, _store, _tmpdir) = train_index(&empty_geometries, Some(4)).await;
        assert_eq!(empty_index.metadata.num_items, 0);
        assert_eq!(empty_index.metadata.num_pages, 0);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_non_finite_bounds_are_not_treated_as_empty() {
        let rect_type = RectType::new(Dimension::XY, Default::default());
        let mut builder = RectBuilder::new(rect_type);
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NAN, y: 1.0 },
            coord! { x: 2.0, y: 3.0 },
        )));
        let bounds = builder.finish();
        assert!(!is_empty_rect(&bounds.value(0).unwrap()));

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let batch = RecordBatch::try_new(
            BBOX_ROWADDR_SCHEMA.clone(),
            vec![
                bounds.into_array_ref(),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            stream::once(async move { Ok(batch) }),
        ));

        let (mut analyzed, stats) =
            RTreeIndexPlugin::process_and_analyze_bbox_stream(stream, 4, store)
                .await
                .unwrap();

        assert_eq!(stats.num_items, 1);
        assert_eq!(analyzed.try_next().await.unwrap().unwrap().num_rows(), 1);
        assert!(analyzed.try_next().await.unwrap().is_none());
    }

    /// An infinite coordinate makes the stored total bbox unreadable (serde_json
    /// writes the bound as null). After a reload the index must still search
    /// the tree instead of treating the dataset as empty.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_after_reload_with_infinite_bound() {
        let rect_type = RectType::new(Dimension::XY, Default::default());
        let mut builder = RectBuilder::new(rect_type);
        builder.push_rect(Some(&Rect::new(
            coord! { x: f64::NEG_INFINITY, y: 1.0 },
            coord! { x: 2.0, y: 3.0 },
        )));
        builder.push_rect(Some(&Rect::new(
            coord! { x: 10.0, y: 10.0 },
            coord! { x: 11.0, y: 11.0 },
        )));
        let bounds = builder.finish();

        let (index, store, _tmpdir) = train_index(&bounds, Some(4)).await;
        let pages_reader = store.open_index_file(RTREE_PAGES_NAME).await.unwrap();
        assert!(pages_reader.schema().metadata["bbox"].contains("null"));
        let scan = read_rtree_scan_summary(store.as_ref()).await.unwrap();
        assert_eq!(scan.num_items, Some(2));
        assert_eq!(scan.bounds, None);

        let query = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 9.0, y: 9.0 },
            coord! { x: 12.0, y: 12.0 },
        ));
        let mut expected = RowAddrTreeMap::new();
        expected.insert(1);
        assert_eq!(
            index
                .search_bbox(query, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected
        );

        // The row holding the infinite coordinate must be found too.
        let query = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: -5.0, y: 1.0 },
            coord! { x: -1.0, y: 2.0 },
        ));
        let mut expected = RowAddrTreeMap::new();
        expected.insert(0);
        assert_eq!(
            index
                .search_bbox(query, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected
        );
    }

    /// serde_json can parse a stored bound to the float next to the one that was
    /// written. A total bbox read back one step too small made a search skip
    /// the rows on its edge after a reload.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_edge_rows_after_reload() {
        // serde_json parses each of these to its neighbour nearer zero unless
        // its `float_roundtrip` feature is on.
        let (min, max) = (-122.41941550000001, 94.60000000000001);
        let mut builder = PointBuilder::new(PointType::new(Dimension::XY, Default::default()));
        for edge in [min, 1.0, max] {
            builder.push_point(Some(&geo_types::point!(x: edge, y: edge)));
        }
        let points = builder.finish();

        let (index, store, _tmpdir) = train_index(&points, Some(4)).await;

        for (row, edge) in [(0, min), (2, max)] {
            let query = BoundingBox::new_with_coords(&[coord! { x: edge, y: edge }]);
            let mut expected = RowAddrTreeMap::new();
            expected.insert(row);
            assert_eq!(
                index
                    .search_bbox(query, &NoOpMetricsCollector)
                    .await
                    .unwrap(),
                expected
            );
        }

        let bbox = index.metadata.bbox;
        assert_eq!(
            [bbox.minx(), bbox.miny(), bbox.maxx(), bbox.maxy()].map(f64::to_bits),
            [min, min, max, max].map(f64::to_bits)
        );
        let scan = read_rtree_scan_summary(store.as_ref()).await.unwrap();
        assert_eq!(scan.bounds, Some(([min, min], [max, max])));
    }

    #[rstest::rstest]
    #[case::unmapped_rows("none", "rows")]
    #[case::sync_rows("sync", "rows")]
    #[case::async_rows("async", "rows")]
    #[case::unmapped_fragments("none", "fragments")]
    #[case::sync_fragments("sync", "fragments")]
    #[case::async_fragments("async", "fragments")]
    #[case::all_filtered("none", "all_filtered")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_merge_segments_filters_rows_and_nulls(
        #[case] remapping: &str,
        #[case] filter_kind: &str,
    ) {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut first_builder = PointBuilder::new(point_type.clone());
        first_builder.push_point(Some(&geo_types::point!(x: 10.0, y: 10.0)));
        first_builder.push_null();
        first_builder.push_point(Some(&geo_types::point!(x: 50.0, y: 50.0)));
        first_builder.push_null();
        let first = first_builder.finish();
        // Use two source fragments so even the unmapped fragment filter retains
        // only part of each stored representation.
        let source_ids: Vec<u64> = (0..4)
            .map(|id| RowAddress::new_from_parts(id / 2, id % 2).into())
            .collect();
        let first_tmpdir = TempObjDir::default();
        let first_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            first_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        RTreeIndexPlugin
            .train_index(
                convert_bbox_rowid_batch_stream(
                    &first,
                    Arc::new(UInt64Array::from(source_ids.clone())),
                ),
                first_store.as_ref(),
                Box::new(RTreeTrainingRequest::new(RTreeParameters {
                    page_size: Some(4),
                })),
                None,
                lance_index::progress::noop_progress(),
            )
            .await
            .unwrap();
        let first_index = RTreeIndex::load(first_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let mut first_index = first_index.as_ref().clone();
        let mapped_ids: Vec<u64> = (0..4)
            .map(|id| {
                if remapping == "none" {
                    source_ids[id as usize]
                } else {
                    RowAddress::new_from_parts(2 + id / 2, id % 2).into()
                }
            })
            .collect();
        match remapping {
            "sync" => {
                first_index.frag_reuse_index = Some(Arc::new(FragReuseIndexHandle(Arc::new(
                    FragReuseIndex::new(
                        uuid::Uuid::new_v4(),
                        vec![
                            source_ids
                                .iter()
                                .copied()
                                .zip(mapped_ids.iter().copied().map(Some))
                                .collect(),
                        ],
                        FragReuseIndexDetails { versions: vec![] },
                    ),
                ))));
            }
            "async" => first_index.batch_remapper = Some(Arc::new(TestRemapper)),
            _ => {}
        }
        let filter = match filter_kind {
            "rows" => OldIndexDataFilter::RowIds(mapped_ids[..2].iter().copied().collect()),
            "fragments" => OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::from_iter([if remapping == "none" { 0 } else { 2 }]),
                to_remove: RoaringBitmap::from_iter([1, 3]),
            },
            _ => OldIndexDataFilter::RowIds(
                [u64::from(RowAddress::new_from_parts(9, 0))]
                    .into_iter()
                    .collect(),
            ),
        };
        let empty = PointBuilder::new(point_type.clone()).finish();
        let (empty_index, _empty_store, _empty_tmpdir) = train_index(&empty, Some(8)).await;
        let mut second_builder = PointBuilder::new(point_type);
        second_builder.push_point(Some(&geo_types::point!(x: 100.0, y: 100.0)));
        second_builder.push_null();
        // A fully excluded source contributes neither geometry nor nulls.
        let (second_index, _second_store, _second_tmpdir) =
            train_index(&second_builder.finish(), Some(8)).await;
        let merged_tmpdir = TempObjDir::default();
        let merged_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            merged_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        RTreeIndex::merge_segments(
            &[empty_index, Arc::new(first_index), second_index],
            None,
            merged_store.as_ref(),
            &[
                None,
                Some(filter),
                Some(OldIndexDataFilter::RowIds(RowAddrTreeMap::new())),
            ],
            noop_progress(),
        )
        .await
        .unwrap();
        let merged = RTreeIndex::load(merged_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        let mut expected_geometry = RowAddrTreeMap::new();
        let mut expected_nulls = RowAddrTreeMap::new();
        if filter_kind == "all_filtered" {
            assert_eq!(merged.metadata.num_items, 0);
            assert_eq!(merged.metadata.num_pages, 0);
        } else {
            expected_geometry.insert(mapped_ids[0]);
            expected_nulls.insert(mapped_ids[1]);
            assert_eq!(merged.metadata.num_items, 1);
            assert_eq!(merged.metadata.bbox.minx(), 10.0);
            assert_eq!(merged.metadata.bbox.miny(), 10.0);
            assert_eq!(merged.metadata.bbox.maxx(), 10.0);
            assert_eq!(merged.metadata.bbox.maxy(), 10.0);
        }
        let bounds = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 0.0, y: 0.0 },
            coord! { x: 101.0, y: 101.0 },
        ));
        assert_eq!(
            merged
                .search_bbox(bounds, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected_geometry
        );
        assert_eq!(
            merged.search_null(&NoOpMetricsCollector).await.unwrap(),
            expected_nulls
        );
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_removes_pre_fix_empty_entries() {
        let rect_type = RectType::new(Dimension::XY, Default::default());
        let mut builder = RectBuilder::new(rect_type);
        builder.push_rect(Some(&BoundingBox::new()));
        let empty_bounds = builder.finish();

        let old_tmpdir = TempObjDir::default();
        let old_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            old_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let old_batch = RecordBatch::try_new(
            BBOX_ROWADDR_SCHEMA.clone(),
            vec![
                empty_bounds.clone().into_array_ref(),
                Arc::new(UInt64Array::from(vec![0])),
            ],
        )
        .unwrap();
        let old_stream = Box::pin(RecordBatchStreamAdapter::new(
            BBOX_ROWADDR_SCHEMA.clone(),
            stream::once(async move { Ok(old_batch) }),
        ));
        RTreeIndexPlugin::train_rtree_index(
            old_stream,
            BboxStreamStats {
                null_map: RowAddrTreeMap::new(),
                total_bbox: BoundingBox::new(),
                num_items: 1,
            },
            4,
            old_store.as_ref(),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let old_index = RTreeIndex::load(old_store, None, &LanceCache::no_cache())
            .await
            .unwrap();

        let new_tmpdir = TempObjDir::default();
        let new_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            new_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let new_stream = convert_bbox_rowid_batch_stream(
            &empty_bounds,
            Arc::new(UInt64Array::from(vec![u64::from(
                RowAddress::new_from_parts(1, 0),
            )])),
        );
        old_index
            .update(new_stream, new_store.as_ref(), None)
            .await
            .unwrap();

        let updated = RTreeIndex::load(new_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(updated.metadata.num_items, 0);
        assert_eq!(updated.metadata.num_pages, 0);
    }

    #[derive(Debug)]
    struct MapRemapper(HashMap<u64, Option<u64>>);

    #[async_trait]
    impl BatchRowIdRemapper for MapRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids
                .iter()
                .map(|id| self.0.get(id).copied().unwrap_or(Some(*id)))
                .collect())
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_remap(
        #[values("legacy", "sync", "batch")] translator: &str,
        #[values(false, true)] delete_all: bool,
    ) {
        let addr =
            |fragment: u32, offset: u32| u64::from(RowAddress::new_from_parts(fragment, offset));
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut points = PointBuilder::new(point_type);
        for id in 0..20 {
            if id % 5 == 0 {
                points.push_null();
            } else {
                let xy = id as f64;
                points.push_point(Some(&geo_types::point!(x: xy, y: xy)));
            }
        }
        // A small page size gives the stored tree several levels.
        let (index, _store, _tmpdir) = train_index(&points.finish(), Some(4)).await;
        assert!(
            RTreeIndexPlugin
                .can_remap(&prost_types::Any::default())
                .unwrap()
        );

        // Rows 0..10 move to fragment 7, a point (1) and a NULL (5) among
        // them are deleted, and so is the last point (19), so the bounds
        // shrink. Rows the mapping does not name keep their address.
        let mapping: HashMap<u64, Option<u64>> = if delete_all {
            (0..20).map(|id| (id, None)).collect()
        } else {
            (0..10)
                .map(|id| (id, Some(addr(7, id as u32))))
                .chain([(1, None), (5, None), (19, None)])
                .collect()
        };
        let remapped_tmpdir = TempObjDir::default();
        let remapped_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            remapped_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let created = match translator {
            "legacy" => index
                .remap(&RowAddrRemap::direct(mapping), remapped_store.as_ref())
                .await
                .unwrap(),
            "sync" => index
                .remap_streaming(
                    &RowAddrTranslator::sync(RowAddrRemap::direct(mapping)),
                    remapped_store.as_ref(),
                )
                .await
                .unwrap(),
            _ => index
                .remap_streaming(
                    &RowAddrTranslator::batch(Arc::new(MapRemapper(mapping))),
                    remapped_store.as_ref(),
                )
                .await
                .unwrap(),
        };
        assert_eq!(
            created.index_version,
            rtree_index_version(index.results_are_row_addresses)
        );
        let remapped = RTreeIndex::load(remapped_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(remapped.metadata.page_size, Some(4));

        let everything = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: -100.0, y: -100.0 },
            coord! { x: 100.0, y: 100.0 },
        ));
        let geometry = remapped
            .search_bbox(everything, &NoOpMetricsCollector)
            .await
            .unwrap();
        let nulls = remapped.search_null(&NoOpMetricsCollector).await.unwrap();
        if delete_all {
            assert_eq!(remapped.metadata.num_items, 0);
            assert_eq!(remapped.metadata.num_pages, 0);
            assert_eq!(geometry, RowAddrTreeMap::new());
            assert_eq!(nulls, RowAddrTreeMap::new());
            return;
        }
        let expected_geometry: RowAddrTreeMap = [2, 3, 4, 6, 7, 8, 9]
            .into_iter()
            .map(|id| addr(7, id))
            .chain([11, 12, 13, 14, 16, 17, 18])
            .collect();
        assert_eq!(geometry, expected_geometry);
        assert_eq!(nulls, RowAddrTreeMap::from_iter([addr(7, 0), 10, 15]));
        assert_eq!(remapped.metadata.num_items, 14);
        assert_eq!(remapped.metadata.num_pages, expected_num_pages(14, 4));
        assert_eq!(remapped.metadata.bbox.minx(), 2.0);
        assert_eq!(remapped.metadata.bbox.miny(), 2.0);
        assert_eq!(remapped.metadata.bbox.maxx(), 18.0);
        assert_eq!(remapped.metadata.bbox.maxy(), 18.0);

        // A query narrower than the whole tree still finds the moved rows.
        let narrow = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 2.5, y: 2.5 },
            coord! { x: 6.5, y: 6.5 },
        ));
        assert_eq!(
            remapped
                .search_bbox(narrow, &NoOpMetricsCollector)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([addr(7, 3), addr(7, 4), addr(7, 6)])
        );
    }

    #[rstest::rstest]
    #[case::default(4096)]
    #[case::even_split(2500)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_rtree_ambiguous_page_size(#[case] page_size: u32) {
        let mut points = PointBuilder::new(PointType::new(Dimension::XY, Default::default()));
        for i in 0..5000 {
            points.push_point(Some(&geo_types::point!(x: i as f64, y: i as f64)));
        }
        let (original, store, _dir) = train_index(&points.finish(), Some(page_size)).await;
        let pages = original
            .pages_reader
            .read_range(0..5002, None)
            .await
            .unwrap();
        let mut writer = store
            .new_index_file(RTREE_PAGES_NAME, RTREE_PAGE_SCHEMA.clone())
            .await
            .unwrap();
        writer.write_record_batch(pages).await.unwrap();
        writer
            .finish_with_metadata(HashMap::from([("num_items".to_owned(), "5000".to_owned())]))
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(1 << 20);
        let index = RTreeIndex::load(store, None, &cache).await.unwrap();
        let stats = index.statistics().unwrap();
        assert_eq!(stats["num_pages"], 3);
        assert!(stats["page_size"].is_null());
        let metrics = lance_index::metrics::LocalMetricsCollector::default();
        let query = BoundingBox::new_with_coords(&[Coord { x: 3000., y: 3000. }]);
        assert_eq!(
            index.search_bbox(query, &metrics).await.unwrap(),
            RowAddrTreeMap::from_iter([3000])
        );
        assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 2);
        cache.clear().await;
        index.prewarm().await.unwrap();
        assert_eq!(
            index
                .search_bbox(original.metadata.bbox, &metrics)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter(0..5000)
        );
        assert_eq!(metrics.index_cache_hits(), 2);
        // The two branch pointers must never be decoded as row addresses.
        let (_, last) = index.fetch_page(1, &metrics).await.unwrap();
        assert_eq!(last.as_page().unwrap().len(), 904);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_remap_legacy_single_item_page_size() {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut points = PointBuilder::new(point_type);
        points.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
        points.push_null();
        let (index, store, _tmpdir) = train_index(&points.finish(), Some(2)).await;
        // Older writers accepted a page size of 1 for a single item.
        let page = index.pages_reader.read_range(0..1, None).await.unwrap();
        let mut writer = store
            .new_index_file(RTREE_PAGES_NAME, RTREE_PAGE_SCHEMA.clone())
            .await
            .unwrap();
        writer.write_record_batch(page).await.unwrap();
        writer
            .finish_with_metadata(HashMap::from([("page_size".to_owned(), "1".to_owned())]))
            .await
            .unwrap();
        let legacy = RTreeIndex::load(store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(
            legacy
                .search_bbox(index.metadata.bbox, &NoOpMetricsCollector)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([0])
        );

        let moved = u64::from(RowAddress::new_from_parts(3, 0));
        let moved_null = u64::from(RowAddress::new_from_parts(3, 1));
        let remapped_tmpdir = TempObjDir::default();
        let remapped_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            remapped_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        legacy
            .remap(
                &RowAddrRemap::direct(HashMap::from([(0, Some(moved)), (1, Some(moved_null))])),
                remapped_store.as_ref(),
            )
            .await
            .unwrap();
        let remapped = RTreeIndex::load(remapped_store, None, &LanceCache::no_cache())
            .await
            .unwrap();
        assert_eq!(remapped.metadata.num_items, 1);
        assert_eq!(remapped.metadata.num_pages, 1);
        let everything = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: -100.0, y: -100.0 },
            coord! { x: 100.0, y: 100.0 },
        ));
        assert_eq!(
            remapped
                .search_bbox(everything, &NoOpMetricsCollector)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([moved])
        );
        assert_eq!(
            remapped.search_null(&NoOpMetricsCollector).await.unwrap(),
            RowAddrTreeMap::from_iter([moved_null])
        );
    }

    #[derive(Debug)]
    struct TestRemapper;

    #[async_trait]
    impl BatchRowIdRemapper for TestRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids
                .iter()
                .map(|id| {
                    let address = RowAddress::from(*id);
                    let fragment = address.fragment_id();
                    let offset = address.row_offset();
                    Some(RowAddress::new_from_parts(2 + fragment + offset / 2, offset % 2).into())
                })
                .collect())
        }
    }

    #[rstest::rstest]
    #[case::row_ids("rows")]
    #[case::fragments("fragments")]
    #[case::empty_row_ids("empty_rows")]
    #[case::empty_fragments("empty_fragments")]
    #[case::unfiltered("none")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_filters_old_rows(
        #[case] filter_kind: &str,
        #[values("mixed", "empty", "all_null")] new_input: &str,
        #[values("none", "sync", "async")] remapping: &str,
    ) {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut builder = PointBuilder::new(point_type.clone());
        builder.push_null();
        builder.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
        builder.push_null();
        builder.push_point(Some(&geo_types::point!(x: 3.0, y: 3.0)));
        let (index, _store, _tmpdir) = train_index(&builder.finish(), Some(4)).await;
        let mut index = index.as_ref().clone();
        let old_ids: Vec<u64> = (0..4)
            .map(|id| {
                if remapping == "none" {
                    id
                } else {
                    RowAddress::new_from_parts(2 + (id / 2) as u32, (id % 2) as u32).into()
                }
            })
            .collect();
        match remapping {
            "sync" => {
                index.frag_reuse_index = Some(Arc::new(FragReuseIndexHandle(Arc::new(
                    FragReuseIndex::new(
                        uuid::Uuid::new_v4(),
                        vec![(0..4).zip(old_ids.iter().copied().map(Some)).collect()],
                        FragReuseIndexDetails { versions: vec![] },
                    ),
                ))));
            }
            "async" => index.batch_remapper = Some(Arc::new(TestRemapper)),
            _ => {}
        }
        let retained_ids = old_ids[2..].iter().copied().collect::<RowAddrTreeMap>();
        let filter = match filter_kind {
            "rows" => Some(OldIndexDataFilter::RowIds(retained_ids)),
            "empty_rows" => Some(OldIndexDataFilter::RowIds(RowAddrTreeMap::new())),
            "fragments" | "empty_fragments" => Some(OldIndexDataFilter::Fragments {
                to_keep: if filter_kind == "fragments" && remapping != "none" {
                    RoaringBitmap::from_iter([3])
                } else {
                    RoaringBitmap::new()
                },
                to_remove: RoaringBitmap::from_iter([0, 2]),
            }),
            _ => None,
        };
        let mut new_builder = PointBuilder::new(point_type);
        if new_input != "empty" {
            if new_input == "mixed" {
                new_builder.push_point(Some(&geo_types::point!(x: 10.0, y: 10.0)));
            } else {
                new_builder.push_null();
            }
            new_builder.push_null();
        }
        // Both replacements reuse excluded old IDs. The old-data filter must not
        // remove the new point or the new NULL at those IDs.
        let new_ids = if new_input == "empty" {
            vec![]
        } else {
            old_ids[..2].to_vec()
        };
        let new_stream = convert_bbox_rowid_batch_stream(
            &new_builder.finish(),
            Arc::new(UInt64Array::from(new_ids)),
        );
        let dest_tmpdir = TempObjDir::default();
        let dest_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            dest_tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        index
            .update(new_stream, dest_store.as_ref(), filter)
            .await
            .unwrap();
        let updated = RTreeIndex::load(dest_store, None, &LanceCache::no_cache())
            .await
            .unwrap();

        let mut expected_nulls = RowAddrTreeMap::new();
        let mut expected_points = RowAddrTreeMap::new();
        if filter_kind == "none" {
            expected_nulls.insert(old_ids[0]);
            expected_points.insert(old_ids[1]);
        }
        if filter_kind == "none"
            || filter_kind == "rows"
            || (filter_kind == "fragments" && remapping != "none")
        {
            expected_nulls.insert(old_ids[2]);
            expected_points.insert(old_ids[3]);
        }
        if new_input != "empty" {
            expected_nulls.insert(old_ids[1]);
            if new_input == "all_null" {
                expected_nulls.insert(old_ids[0]);
            } else {
                expected_points.insert(old_ids[0]);
            }
        }
        let null_result = updated
            .search(&GeoQuery::IsNull, &NoOpMetricsCollector)
            .await
            .unwrap();
        let SearchResult::Exact(nulls) = null_result else {
            panic!("NULL search must be exact")
        };
        assert_eq!(
            nulls,
            NullableRowAddrSet::new(expected_nulls, RowAddrTreeMap::new())
        );
        let bounds = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 0.0, y: 0.0 },
            coord! { x: 11.0, y: 11.0 },
        ));
        assert_eq!(
            updated
                .search_bbox(bounds, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected_points
        );
        let obsolete_bounds = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: 0.5, y: 0.5 },
            coord! { x: 1.5, y: 1.5 },
        ));
        let mut expected_obsolete = RowAddrTreeMap::new();
        if filter_kind == "none" {
            expected_obsolete.insert(old_ids[1]);
        }
        assert_eq!(
            updated
                .search_bbox(obsolete_bounds, &NoOpMetricsCollector)
                .await
                .unwrap(),
            expected_obsolete
        );
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_update_and_search() {
        fn gen_data(num_items: u32, frag_id: u32, nulls_addrs: &mut RowAddrTreeMap) -> RectArray {
            let bbox_type = RectType::new(Dimension::XY, Default::default());

            let mut rng = rand::rng();
            let null_probability = 0.001;
            let mut rect_builder = RectBuilder::new(bbox_type);

            for i in 0..num_items {
                if rng.random_bool(null_probability) {
                    rect_builder.push_null();
                    nulls_addrs.insert(RowAddress::new_from_parts(frag_id, i).into());
                } else {
                    let x1 = rng.random_range(-1000.0..1000.0);
                    let y1 = rng.random_range(-1000.0..1000.0);
                    let x2 = rng.random_range(x1..x1 + 10.0);
                    let y2 = rng.random_range(y1..y1 + 10.0);

                    rect_builder.push_rect(Some(&Rect::new(
                        coord! { x: x1, y: y1 },
                        coord! { x: x2, y: y2 },
                    )));
                }
            }
            rect_builder.finish()
        }

        let mut nulls_addrs = RowAddrTreeMap::default();

        let frag_id = 0;
        let rect_arr = gen_data(10000, frag_id, &mut nulls_addrs);

        let (rtree_index, _store, _tmpdir) = train_index(&rect_arr, Some(16)).await;

        let tmpdir = TempObjDir::default();
        let new_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let new_frag_id = 1;
        let new_rect_arr = gen_data(10000, 1, &mut nulls_addrs);
        let new_rowaddr_arr = (0..new_rect_arr.len())
            .map(|off| RowAddress::new_from_parts(new_frag_id, off as u32).into())
            .collect::<Vec<_>>();
        let stream = convert_bbox_rowid_batch_stream(
            &new_rect_arr,
            Arc::new(UInt64Array::from(new_rowaddr_arr.clone())),
        );
        rtree_index
            .update(stream, new_store.as_ref(), None)
            .await
            .unwrap();

        let new_rtree_index = RTreeIndex::load(new_store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();

        let mut search_bbox = BoundingBox::new();
        search_bbox.add_rect(&Rect::new(
            coord! { x: 10.5, y: 1.5 },
            coord! { x: 99.5, y: 200.5 },
        ));
        let row_addrs = new_rtree_index
            .search_bbox(search_bbox, &NoOpMetricsCollector)
            .await
            .unwrap();

        let mut expected_row_addrs = RowAddrTreeMap::new();
        for i in 0..rect_arr.len() {
            if !rect_arr.is_null(i) {
                let bbox = BoundingBox::new_with_rect(&rect_arr.value(i).unwrap());
                if search_bbox.rect_intersects(&bbox) {
                    expected_row_addrs.insert(i as u64);
                }
            }
        }
        for i in 0..new_rect_arr.len() {
            if !new_rect_arr.is_null(i) {
                let bbox = BoundingBox::new_with_rect(&new_rect_arr.value(i).unwrap());
                if search_bbox.rect_intersects(&bbox) {
                    expected_row_addrs.insert(new_rowaddr_arr.get(i).copied().unwrap());
                }
            }
        }

        assert_eq!(row_addrs, expected_row_addrs);

        let actual_nulls = new_rtree_index
            .search_null(&NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(actual_nulls, nulls_addrs);
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_prewarm() {
        let point_type = PointType::new(Dimension::XY, Default::default());

        let mut rng = rand::rng();
        let num_points = 1000;
        let null_probability = 0.1;

        let mut point_builder = PointBuilder::new(point_type.clone());

        for _ in 0..num_points {
            if rng.random_bool(null_probability) {
                point_builder.push_null();
            } else {
                let x = rng.random_range(-1000.0..1000.0);
                let y = rng.random_range(-1000.0..1000.0);
                point_builder.push_point(Some(&geo_types::point!(x: x, y: y)));
            }
        }
        let point_arr = point_builder.finish();

        let (_, store, _tmpdir) = train_index(&point_arr, Some(32)).await;

        let cache = LanceCache::with_capacity(10 << 20);
        let mut rtree_index = RTreeIndex::load(store, None, &cache)
            .await
            .unwrap()
            .as_ref()
            .clone();
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        rtree_index.pages_reader = InFlightCountingReader::wrap(
            rtree_index.pages_reader.clone(),
            Arc::new(AtomicUsize::new(0)),
            peak_in_flight.clone(),
            None,
        );

        rtree_index.prewarm().await.unwrap();

        assert!(
            peak_in_flight.load(Ordering::SeqCst) > 1 || rtree_index.store.io_parallelism() == 1,
            "prewarm issued its page reads strictly serially"
        );
        // Every page lands under its own key, sized to its row range.
        for page_id in 0..rtree_index.metadata.num_pages {
            let cached = rtree_index
                .index_cache
                .get_with_key(&RTreeCacheKey::Page(page_id))
                .await
                .expect("prewarm must cache every page");
            assert_eq!(
                cached.as_page().unwrap().len(),
                rtree_index.page_range(page_id).await.unwrap().len()
            );
        }

        assert!(
            rtree_index
                .index_cache
                .get_with_key(&RTreeCacheKey::Nulls)
                .await
                .is_some()
        )
    }

    /// Delegating reader that tracks how many `read_range` calls are in
    /// flight at once, so tests can assert whether a caller overlaps its page
    /// reads, and can fail the read of the range starting at `fail_at`. Each
    /// read yields once before delegating so concurrent reads overlap.
    struct InFlightCountingReader {
        inner: Arc<dyn IndexReader>,
        in_flight: Arc<AtomicUsize>,
        peak_in_flight: Arc<AtomicUsize>,
        fail_at: Option<usize>,
    }

    impl InFlightCountingReader {
        fn wrap(
            inner: Arc<dyn IndexReader>,
            in_flight: Arc<AtomicUsize>,
            peak_in_flight: Arc<AtomicUsize>,
            fail_at: Option<usize>,
        ) -> Arc<dyn IndexReader> {
            Arc::new(Self {
                inner,
                in_flight,
                peak_in_flight,
                fail_at,
            })
        }
    }

    #[async_trait]
    impl IndexReader for InFlightCountingReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_range(
            &self,
            range: std::ops::Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(now, Ordering::SeqCst);
            tokio::task::yield_now().await;
            let result = if self.fail_at == Some(range.start) {
                Err(Error::io("injected page read failure".to_string()))
            } else {
                self.inner.read_range(range, projection).await
            };
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_search_bbox_fans_out_sibling_page_reads() {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut builder = PointBuilder::new(point_type.clone());
        // Two spatially separated clusters: at page_size 2 the 8 items build
        // 4 leaf pages, 2 interior pages (one per cluster) and a root, so a
        // query spanning both clusters meets two intersecting root children.
        for (x, y) in [(0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (1.5, 0.5)] {
            builder.push_point(Some(&geo_types::point!(x: x, y: y)));
        }
        for (x, y) in [
            (100.0, 100.0),
            (100.5, 100.5),
            (101.0, 100.0),
            (101.5, 100.5),
        ] {
            builder.push_point(Some(&geo_types::point!(x: x, y: y)));
        }
        let points = builder.finish();

        let (_, store, _tmpdir) = train_index(&points, Some(2)).await;
        let query = BoundingBox::new_with_rect(&Rect::new(
            coord! { x: -1.0, y: -1.0 },
            coord! { x: 200.0, y: 200.0 },
        ));
        let load = |fail_at: Option<usize>| {
            let store = store.clone();
            async move {
                let cache = LanceCache::with_capacity(10 << 20);
                let mut index = RTreeIndex::load(store, None, &cache)
                    .await
                    .unwrap()
                    .as_ref()
                    .clone();
                let peak_in_flight = Arc::new(AtomicUsize::new(0));
                index.pages_reader = InFlightCountingReader::wrap(
                    index.pages_reader.clone(),
                    Arc::new(AtomicUsize::new(0)),
                    peak_in_flight.clone(),
                    fail_at,
                );
                (index, peak_in_flight)
            }
        };

        let (index, peak_in_flight) = load(None).await;
        let hits = index
            .search_bbox(query, &NoOpMetricsCollector)
            .await
            .unwrap();
        let mut expected = RowAddrTreeMap::new();
        for row_id in 0..points.len() as u64 {
            expected.insert(row_id);
        }
        assert_eq!(hits, expected);
        assert!(
            peak_in_flight.load(Ordering::SeqCst) > 1 || index.store.io_parallelism() == 1,
            "search_bbox fetched sibling pages one at a time"
        );

        // A failed leaf read surfaces as the search error instead of being dropped.
        let (index, _) = load(Some(0)).await;
        let err = index
            .search_bbox(query, &NoOpMetricsCollector)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected page read failure"),
            "{err}"
        );
    }

    /// `results_are_row_addresses` is stamped at train/merge time from the
    /// segment's own domain and read back at load time from the caller's
    /// `index_version`; pin that round trip, and that merging keeps (or
    /// rejects) the sources' shared domain, without a full dataset-level
    /// test -- the query-time translation itself is shared with BTree/Bitmap.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_version_domain_round_trip_and_merge() {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut builder = PointBuilder::new(point_type);
        builder.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
        let (index, store, _tmpdir) = train_index(&builder.finish(), None).await;

        // A freshly trained segment is address-domain.
        assert!(index.results_are_row_addresses());

        // Load the same store through the plugin at each manifest
        // index_version: the plugin's version -> domain mapping is the only
        // thing that tells a query whether to translate a segment's results.
        let details = prost_types::Any::from_msg(&pb::RTreeIndexDetails::default()).unwrap();
        let load_at = |index_version: u32| {
            let store = store.clone();
            let details = details.clone();
            async move {
                let index = RTreeIndexPlugin
                    .load_index(
                        store,
                        &details,
                        index_version,
                        None,
                        &LanceCache::no_cache(),
                    )
                    .await
                    .unwrap();
                Arc::new(index.as_any().downcast_ref::<RTreeIndex>().unwrap().clone())
            }
        };
        let addr_domain = load_at(RTREE_ROW_ADDR_DOMAIN_VERSION).await;
        assert!(addr_domain.results_are_row_addresses());
        let id_domain = load_at(RTREE_ROW_ID_DOMAIN_VERSION).await;
        assert!(!id_domain.results_are_row_addresses());

        let merge = |sources: Vec<Arc<RTreeIndex>>| async move {
            let tmpdir = TempObjDir::default();
            let dest_store = Arc::new(LanceIndexStore::new(
                Arc::new(Storage::local()),
                tmpdir.clone(),
                Arc::new(LanceCache::no_cache()),
            ));
            let filters = vec![None; sources.len()];
            let result = RTreeIndex::merge_segments(
                &sources,
                None,
                dest_store.as_ref(),
                &filters,
                noop_progress(),
            )
            .await;
            (result, tmpdir)
        };

        // Merging keeps the sources' shared domain, both ways.
        let (created, _tmpdir) = merge(vec![id_domain.clone(), id_domain.clone()]).await;
        assert_eq!(created.unwrap().index_version, RTREE_ROW_ID_DOMAIN_VERSION);
        let (created, _tmpdir) = merge(vec![addr_domain.clone(), addr_domain.clone()]).await;
        assert_eq!(
            created.unwrap().index_version,
            RTREE_ROW_ADDR_DOMAIN_VERSION
        );

        // Mixed domains are rejected rather than silently combined: this
        // function is public, so a direct caller (not just the one in-repo
        // wrapper that already checks this beforehand) could supply them.
        let (result, _tmpdir) = merge(vec![id_domain, addr_domain]).await;
        let Err(err) = result else {
            panic!("merging mismatched domains must be rejected");
        };
        assert!(err.to_string().contains("disagree"), "{err}");
    }

    #[rstest::rstest]
    #[case::sync("sync")]
    #[case::async_batch("async")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_rtree_calculate_included_frags_remaps_row_addresses(#[case] remapping: &str) {
        let point_type = PointType::new(Dimension::XY, Default::default());
        let mut builder = PointBuilder::new(point_type);
        builder.push_point(Some(&geo_types::point!(x: 0.0, y: 0.0)));
        builder.push_point(Some(&geo_types::point!(x: 1.0, y: 1.0)));
        builder.push_point(Some(&geo_types::point!(x: 2.0, y: 2.0)));
        builder.push_point(Some(&geo_types::point!(x: 3.0, y: 3.0)));
        let (index, _store, _tmpdir) = train_index(&builder.finish(), Some(4)).await;
        let mut index = index.as_ref().clone();

        // Without a remapper, all four points live in fragment 0.
        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter([0])
        );

        match remapping {
            "sync" => {
                let mapped: Vec<Option<u64>> = (0..4)
                    .map(|id| {
                        Some(
                            RowAddress::new_from_parts(2 + (id / 2) as u32, (id % 2) as u32).into(),
                        )
                    })
                    .collect();
                index.frag_reuse_index = Some(Arc::new(FragReuseIndexHandle(Arc::new(
                    FragReuseIndex::new(
                        uuid::Uuid::new_v4(),
                        vec![(0..4).zip(mapped).collect()],
                        FragReuseIndexDetails { versions: vec![] },
                    ),
                ))));
            }
            "async" => index.batch_remapper = Some(Arc::new(TestRemapper)),
            _ => unreachable!(),
        }

        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter([2, 3])
        );
    }
}
