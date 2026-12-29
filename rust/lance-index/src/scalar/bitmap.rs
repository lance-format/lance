// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::RowAddrTranslatorRef;
use crate::scalar::in_list_bytes::{BorrowedBytes, dictionary_value_at};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::RowAddrTranslator;
use lance_index_core::remapping::{BatchRowIdRemapper, remap_row_addrs_tree_map_async};
use std::{
    any::Any,
    borrow::{Borrow, Cow},
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BinaryHeap, HashMap},
    fmt::Debug,
    ops::Bound,
    pin::Pin,
    sync::{Arc, OnceLock},
};

use arrow::array::{
    ArrayBuilder, BinaryBuilder, BinaryViewBuilder, LargeBinaryBuilder, LargeStringBuilder,
    StringBuilder, StringViewBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowPrimitiveType, Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, BinaryArray, RecordBatch, UInt64Array, new_null_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use datafusion_common::ScalarValue;
use datafusion_physical_plan::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt, stream, stream::BoxStream};
use lance_core::deepsize::DeepSizeOf;
use lance_core::memory::cgroup_memory_limit_bytes;
use lance_core::{
    Error, ROW_ADDR, Result,
    cache::{
        CacheCodec, CacheCodecImpl, CacheEntryReader, CacheEntryWriter, CacheKey, CacheKeySchema,
        CacheLoadOrigin, KeyBuilder, LanceCache, WeakLanceCache,
    },
    error::LanceOptionExt,
    utils::tokio::get_num_compute_intensive_cpus,
};
use lance_derive::async_trait;
use lance_index_utils::filter_keeps_nothing;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::stream::RecordBatchStream;
use lance_select::{
    NullableRowAddrSet, RowAddrSelection, RowAddrTreeMap, RowAddrTreeMapBuilder, RowSetOps,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use tracing::instrument;

use super::lance_format::{BinaryReadWindow, CurrentIndexReader, LanceIndexStore, OpenedIndexFile};
use super::{
    AnyQuery, IndexFile, IndexStore, LOOKUP_BATCH_SIZE, ScalarIndex, SearchOptions, lookup_batch,
};
use super::{
    BuiltinIndexType, SargableQuery, ScalarIndexParams, SearchResult, TextQuery,
    btree::OrderableScalarValue, compute_next_prefix,
};
use crate::cache_pb::BitmapIndexHeader;
use crate::metrics::{Held, MetricsCollector, NoOpMetricsCollector, get_or_load};
use crate::pbold;
use crate::{Index, IndexType};
use crate::{
    progress::{IndexBuildProgress, stage_until_first_batch},
    scalar::{
        CreatedIndex, RowIdRemapper, UpdateCriteria,
        expression::SargableQueryParser,
        registry::{
            BasicTrainer, DefaultTrainingRequest, QueryDomain, ScalarIndexLoad, ScalarIndexPlugin,
            TrainingCriteria, TrainingOrdering, TrainingRequest, VALUE_COLUMN_NAME,
            single_flight_open,
        },
    },
};
use crate::{scalar::IndexReader, scalar::expression::ScalarQueryParser};

pub const BITMAP_LOOKUP_NAME: &str = "bitmap_page_lookup.lance";

/// The first column of [`BITMAP_LOOKUP_NAME`]: the key each bitmap is
/// stored under. Its type is the type every key in the index is stored as,
/// which is what [`BitmapIndex::load`] and
/// [`BitmapIndexPlugin::recover_query_domain`] both read the value type from.
const BITMAP_LOOKUP_KEYS_COLUMN: &str = "keys";
pub const INDEX_STATS_METADATA_KEY: &str = "lance:index_stats";

/// Maximum bytes a [`BitmapBatchWriter`] buffers before flushing a record
/// batch.
///
/// Charged for the keys as well as the serialized bitmaps, so it limits this
/// writer's buffered state independently of how many keys the index has. A
/// flush temporarily makes another copy to build the Arrow arrays, and a single
/// entry can exceed the threshold because it is checked after serialization.
/// Memory held by the caller, input pipeline, caches, or merge state is outside
/// this writer limit.
///
/// It also keeps both output columns far below the `i32` offset ceiling of
/// Arrow's `Binary`/`Utf8` layouts.
const MAX_BUFFERED_BYTES: usize = 32 * 1024 * 1024;

/// Maximum key bytes in one record batch of a serialized [`BitmapIndexState`].
///
/// The lookup keys are written as several bounded batches because one `Utf8`
/// or `Binary` array cannot hold 2 GiB of key bytes, while a large label-list
/// index can have more than that across its distinct keys.
const MAX_STATE_LOOKUP_BATCH_BYTES: usize = 32 * 1024 * 1024;

const MAX_ROWS_PER_CHUNK: usize = 2 * 1024;
/// Cap concurrent `BitmapIndex::prewarm` chunk reads to bound peak transient
/// `RecordBatch` and bitmap remap memory on high-parallelism object stores.
const MAX_PREWARM_CONCURRENCY: usize = 4;
/// Permit granularity for byte-budgeted `BitmapIndex::prewarm` admission
/// against `MAX_BUFFERED_BYTES`.
const PREWARM_PERMIT_UNIT_BYTES: usize = 1024 * 1024;

/// Bound the rows submitted together, independently of the size of their payload.
const RANGE_READ_ROWS: usize = 512;
/// Only take the batched path when a run can amortize planning and decoding.
const MIN_IN_LIST_POSTING_RUN: usize = 8;
/// Limit transient posting I/O and decode memory even with no user read budget.
const POSTING_READ_BYTES: u64 = 128 * 1024 * 1024;
const BITMAP_PROJECTION: &[&str] = &["bitmaps"];

/// Estimate serialized bytes for `rows` from sorted non-overlapping page
/// `(row_range, buffer_bytes)` metadata. Whole skipped pages contribute their
/// exact byte size; partial pages scale proportionally by overlapped rows.
fn estimate_row_range_bytes(
    pages: &[(std::ops::Range<usize>, u64)],
    rows: std::ops::Range<usize>,
) -> u64 {
    if rows.is_empty() {
        return 0;
    }
    let idx = pages.partition_point(|(page_rows, _)| page_rows.end <= rows.start);
    let mut total = 0u64;
    for (page_rows, page_bytes) in &pages[idx..] {
        if page_rows.start >= rows.end {
            break;
        }
        let overlap = page_rows.end.min(rows.end) - page_rows.start.max(rows.start);
        let page_len = page_rows.end - page_rows.start;
        if overlap >= page_len {
            total = total.saturating_add(*page_bytes);
        } else if page_len > 0 {
            let scaled =
                ((*page_bytes as u128) * (overlap as u128)).div_ceil(page_len as u128) as u64;
            total = total.saturating_add(scaled);
        }
    }
    total
}

/// The window of `windows` that holds `row`. Windows are sorted and disjoint.
fn posting_window(windows: &[BinaryReadWindow], row: usize) -> Option<&BinaryReadWindow> {
    windows
        .get(windows.partition_point(|window| window.rows.end <= row))
        .filter(|window| window.rows.start <= row)
}

fn same_posting_window(windows: &[BinaryReadWindow], left: usize, right: usize) -> bool {
    posting_window(windows, left) == posting_window(windows, right)
}

/// Partition sorted, unique misses into runs of adjacent rows, and tell which
/// of them one batch may read. The others lie outside of all windows.
fn posting_run_chunks<'a>(
    misses: &'a [usize],
    windows: &'a [BinaryReadWindow],
) -> impl Iterator<Item = (&'a [usize], bool)> {
    misses
        .chunk_by(|&left, &right| {
            left.checked_add(1) == Some(right) && same_posting_window(windows, left, right)
        })
        .flat_map(|run| run.chunks(RANGE_READ_ROWS))
        .map(|run| (run, posting_window(windows, run[0]).is_some()))
}

/// Whether batching wins for the entire mixed plan of an IN list.
/// Charge two serial read waves per batch (offsets and payload) and one wave
/// per available lane for point reads. This is a conservative comparison,
/// not a latency prediction; ties keep the concurrent point path.
fn in_list_batches_win(misses: &[usize], windows: &[BinaryReadWindow], parallelism: usize) -> bool {
    let (mut batches, mut points) = (0usize, 0usize);
    for (run, in_window) in posting_run_chunks(misses, windows) {
        if run.len() < MIN_IN_LIST_POSTING_RUN || !in_window {
            points += run.len();
        } else {
            batches += 1;
        }
    }
    let mixed_waves = batches.saturating_mul(2) + points.div_ceil(parallelism);
    batches != 0 && mixed_waves < misses.len().div_ceil(parallelism)
}

mod posting_union;
use posting_union::{MAX_UNION_SCRATCH_BYTES, PostingUnion};

#[derive(Clone)]
struct PostingRangePlan {
    reader: Arc<CurrentIndexReader>,
    /// The windows a batch may read. A batch never spans two of them.
    windows: Arc<[BinaryReadWindow]>,
    /// Shorter runs of a range are left to concurrent point reads.
    min_run: usize,
    union_scratch_bytes: u64,
}

/// Distinct postings to read concurrently, one window after the other.
pub(super) struct ParallelPostingReads {
    pub(super) width: usize,
    /// Memory charge that covers any one window.
    pub(super) bytes: u64,
    windows: Vec<BinaryReadWindow>,
}

impl ParallelPostingReads {
    /// Group offsets by the window that holds them.
    pub(super) fn windows(&self, mut offsets: Vec<usize>) -> Vec<Vec<usize>> {
        offsets.sort_unstable();
        offsets
            .chunk_by(|&left, &right| same_posting_window(&self.windows, left, right))
            .map(<[usize]>::to_vec)
            .collect()
    }
}

#[derive(Clone)]
enum AdmittedRangeRead {
    Batch(PostingRangePlan),
    Points,
}

/// Bitmap index format version 0: the index stores row ids (`_rowid`).
///
/// A row id and a row address are the same value on a dataset that does not
/// use stable row ids, so a freshly built index is still labeled this version
/// there even though training always scans addresses -- see
/// `build_scalar_index`'s Bitmap-specific
/// override of the trained version. That keeps a user who never turns on
/// stable row ids from seeing any forward-compatibility impact from the
/// address-domain migration: old builds already understand this version.
pub const BITMAP_ROW_ID_DOMAIN_VERSION: u32 = 0;
/// Bitmap index format version 1: the index stores physical row addresses
/// (`_rowaddr`).
///
/// The older version (0) stored row ids (`_rowid`).
pub const BITMAP_ROW_ADDR_DOMAIN_VERSION: u32 = 1;
/// The latest index format version (mainly used in tests that don't want to
/// target a specific version)
const BITMAP_INDEX_VERSION: u32 = BITMAP_ROW_ADDR_DOMAIN_VERSION;

/// The index format version for a segment of the given domain: preserve a
/// segment's own domain (row-id or row-address) rather than always writing
/// the latest version this build can produce.
fn bitmap_version_for_domain(results_are_row_addresses: bool) -> u32 {
    if results_are_row_addresses {
        BITMAP_ROW_ADDR_DOMAIN_VERSION
    } else {
        BITMAP_ROW_ID_DOMAIN_VERSION
    }
}

// We only need to open a file reader if we need to load a bitmap. If all
// bitmaps are cached we don't open it. If we do open it we should only open it once.
#[derive(Clone)]
struct LazyIndexReader {
    index_reader: Arc<tokio::sync::Mutex<Option<OpenedIndexFile>>>,
    store: Arc<dyn IndexStore>,
}

impl std::fmt::Debug for LazyIndexReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyIndexReader")
            .field("store", &self.store)
            .finish()
    }
}

impl LazyIndexReader {
    fn new(store: Arc<dyn IndexStore>) -> Self {
        Self {
            index_reader: Arc::new(tokio::sync::Mutex::new(None)),
            store,
        }
    }

    async fn get(&self) -> Result<Arc<dyn IndexReader>> {
        Ok(self.opened().await?.into_reader())
    }

    async fn opened(&self) -> Result<OpenedIndexFile> {
        let mut reader = self.index_reader.lock().await;
        if reader.is_none() {
            *reader = Some(
                if let Some(store) = self.store.as_any().downcast_ref::<LanceIndexStore>() {
                    store.open_bitmap_postings(BITMAP_LOOKUP_NAME).await?
                } else {
                    OpenedIndexFile::Other(self.store.open_index_file(BITMAP_LOOKUP_NAME).await?)
                },
            );
        }
        Ok(reader.as_ref().unwrap().clone())
    }
}

fn posting_read_limit(metrics: &dyn MetricsCollector) -> u64 {
    metrics.read_budget().map_or(POSTING_READ_BYTES, |budget| {
        budget.unit_bytes().min(POSTING_READ_BYTES)
    })
}

// BTreeMap requires its stored keys and its lookup keys to share an Ord
// implementation through Borrow. Expose the byte contents of either key
// without making a temporary owned ScalarValue for each query string.
#[derive(Clone, Copy)]
enum BitmapKeyRef<'a> {
    Bytes(BorrowedBytes<'a>),
    Scalar(&'a ScalarValue),
}

trait BitmapLookupKey {
    fn as_key(&self) -> BitmapKeyRef<'_>;
}

impl BitmapLookupKey for OrderableScalarValue {
    fn as_key(&self) -> BitmapKeyRef<'_> {
        let mut value = &self.0;
        while let ScalarValue::Dictionary(_, inner) = value {
            value = inner;
        }
        if let Some(bytes) = BorrowedBytes::from_scalar(value) {
            BitmapKeyRef::Bytes(bytes)
        } else {
            BitmapKeyRef::Scalar(value)
        }
    }
}

impl BitmapLookupKey for BitmapKeyRef<'_> {
    fn as_key(&self) -> BitmapKeyRef<'_> {
        *self
    }
}

impl<'a> Borrow<dyn BitmapLookupKey + 'a> for OrderableScalarValue {
    fn borrow(&self) -> &(dyn BitmapLookupKey + 'a) {
        self
    }
}

impl Ord for dyn BitmapLookupKey + '_ {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.as_key(), other.as_key()) {
            (BitmapKeyRef::Bytes(a), BitmapKeyRef::Bytes(b)) => a.cmp(&b),
            (BitmapKeyRef::Scalar(a), BitmapKeyRef::Scalar(b)) => {
                OrderableScalarValue::cmp_values(a, b)
            }
            // A bitmap stores one key type. On a byte-valued index the
            // only scalar comparable to the bytes would be a NULL.
            (BitmapKeyRef::Scalar(_), BitmapKeyRef::Bytes(_)) => Ordering::Less,
            (BitmapKeyRef::Bytes(_), BitmapKeyRef::Scalar(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for dyn BitmapLookupKey + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for dyn BitmapLookupKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for dyn BitmapLookupKey + '_ {}

fn in_list_offset(
    index_map: &BTreeMap<OrderableScalarValue, usize>,
    values: &dyn Array,
    row: usize,
) -> Result<Option<usize>> {
    let Some((leaf, row)) = dictionary_value_at(values, row) else {
        return Ok(None);
    };
    let offset = if let Some(bytes) = BorrowedBytes::from_array(leaf, row) {
        index_map.get(&BitmapKeyRef::Bytes(bytes) as &dyn BitmapLookupKey)
    } else {
        let value = ScalarValue::try_from_array(leaf, row)?;
        if value.is_null() {
            return Ok(None);
        }
        if matches!(values.data_type(), DataType::Dictionary(_, _)) {
            index_map.get(&BitmapKeyRef::Scalar(&value) as &dyn BitmapLookupKey)
        } else {
            index_map.get(&OrderableScalarValue(value))
        }
    };
    Ok(offset.copied())
}

/// A scalar index that stores a bitmap for each possible value
///
/// This index works best for low-cardinality columns, where the number of unique values is small.
/// The bitmap stores a list of row ids where the value is present.
///
/// Equality and IN searches follow SQL three-valued logic. When NULL tracking is enabled,
/// equality to NULL and IN lists containing NULL read all postings to identify
/// rows where the result is unknown. Use [`SargableQuery::IsNull`] to find NULL values.
#[derive(Clone, Debug)]
pub struct BitmapIndex {
    /// Maps each unique value to its bitmap location in the index file
    /// The usize value is the row offset in the bitmap_page_lookup.lance file
    /// for quickly locating the row and reading it out
    index_map: Arc<BTreeMap<OrderableScalarValue, usize>>,

    null_map: Arc<RowAddrTreeMap>,

    value_type: DataType,

    store: Arc<dyn IndexStore>,

    index_cache: WeakLanceCache,

    /// Legacy synchronous remapper (index_version 0). Mutually exclusive with
    /// `batch_remapper`; both `None` means no translation is needed.
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,

    /// Asynchronous batch remapper (tagged histories).
    batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,

    lazy_reader: LazyIndexReader,

    /// Whether this segment's bitmaps hold physical row addresses (`true`)
    /// or row ids directly (`false`, a legacy segment persisted before
    /// [`BITMAP_ROW_ADDR_DOMAIN_VERSION`]). Passed in at load time from
    /// `IndexMetadata::index_version`; see
    /// [`ScalarIndex::results_are_row_addresses`].
    results_are_row_addresses: bool,
}

#[derive(Debug, Clone)]
pub struct BitmapKey {
    row_offset: u64,
}

impl BitmapKey {
    fn try_new(row_offset: usize) -> Result<Self> {
        let row_offset = u64::try_from(row_offset).map_err(|_| {
            Error::internal(format!(
                "bitmap row offset {row_offset} does not fit in u64"
            ))
        })?;
        Ok(Self { row_offset })
    }
}

impl CacheKey for BitmapKey {
    type ValueType = RowAddrTreeMap;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        self.row_offset.to_string().into()
    }

    fn type_name() -> &'static str {
        "Bitmap"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bitmap-row-offset-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.row_offset);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<RowAddrTreeMap>())
    }
}

#[derive(Clone)]
struct BitmapRangeKey {
    first: BitmapKey,
    last: BitmapKey,
}

impl CacheKey for BitmapRangeKey {
    type ValueType = RowAddrTreeMap;

    fn key(&self) -> Cow<'_, str> {
        format!("{}:{}", self.first.row_offset, self.last.row_offset).into()
    }

    fn type_name() -> &'static str {
        "BitmapRange"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bitmap-range-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.first.write_key(builder);
        self.last.write_key(builder);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<RowAddrTreeMap>())
    }
}

/// The serializable state of a [`BitmapIndex`].
///
/// `BitmapIndex` holds non-serializable infrastructure (an `IndexStore`, a
/// cache handle, a lazy reader, a fragment-reuse index). `BitmapIndexState`
/// captures just the data needed to rebuild it: the value→file-offset map,
/// the null bitmap, and the value type.
///
/// The state shares the index's parsed `index_map` and builds its Arrow form
/// only in [`CacheCodecImpl::serialize`]. Opening an index therefore never
/// copies every key into one array, which would overflow the `i32` offsets
/// of `Utf8`/`Binary` keys once they reach 2 GiB.
#[derive(Debug, Clone)]
pub struct BitmapIndexState {
    /// Already-remapped null bitmap (remapping is applied during load, so the
    /// cached state matches the in-memory representation).
    null_map: Arc<RowAddrTreeMap>,
    /// Kept separately from `index_map` for the empty-index case, where no key
    /// carries the column type.
    value_type: DataType,
    /// Value-to-row-offset lookup. Stored as `Arc` so cloning into a new
    /// [`BitmapIndex`] is O(1).
    index_map: Arc<BTreeMap<OrderableScalarValue, usize>>,
    /// See [`BitmapIndex::results_are_row_addresses`].
    results_are_row_addresses: bool,
}

impl DeepSizeOf for BitmapIndexState {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.null_map.deep_size_of_children(context) + self.index_map.deep_size_of_children(context)
    }
}

impl BitmapIndexState {
    pub(crate) fn from_index(index: &BitmapIndex) -> Self {
        Self {
            null_map: index.null_map.clone(),
            value_type: index.value_type.clone(),
            index_map: index.index_map.clone(),
            results_are_row_addresses: index.results_are_row_addresses,
        }
    }

    fn from_scalar_index(index: &dyn ScalarIndex) -> Result<Self> {
        let bitmap = index
            .as_any()
            .downcast_ref::<BitmapIndex>()
            .ok_or_else(|| {
                Error::internal(
                    "BitmapIndexState::from_scalar_index called with a non-bitmap index",
                )
            })?;
        Ok(Self::from_index(bitmap))
    }

    pub(crate) fn to_bitmap_index(
        &self,
        store: Arc<dyn IndexStore>,
        index_cache: &LanceCache,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Arc<BitmapIndex>> {
        Ok(Arc::new(BitmapIndex::new(
            self.index_map.clone(),
            self.null_map.clone(),
            self.value_type.clone(),
            store,
            WeakLanceCache::from(index_cache),
            frag_reuse_index,
            self.results_are_row_addresses,
        )))
    }

    /// Build a state directly from its parts, for codec tests in sibling
    /// modules (e.g. the label-list index, which nests a bitmap state).
    #[cfg(test)]
    pub(crate) fn new_for_test(
        index_map: BTreeMap<OrderableScalarValue, usize>,
        null_map: RowAddrTreeMap,
        value_type: DataType,
    ) -> Self {
        Self {
            null_map: Arc::new(null_map),
            value_type,
            index_map: Arc::new(index_map),
            // Every caller of this test helper (bitmap and label-list codec
            // tests alike) exercises the row-id-domain shape.
            results_are_row_addresses: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn index_map(&self) -> &BTreeMap<OrderableScalarValue, usize> {
        &self.index_map
    }

    #[cfg(test)]
    pub(crate) fn null_map(&self) -> &RowAddrTreeMap {
        &self.null_map
    }

    /// Encode `index_map` as `(keys, offsets)` batches in key order, starting a
    /// new batch before its keys would exceed `max_batch_bytes`. Always returns
    /// at least one batch so an empty index still records its value type.
    fn lookup_batches(&self, max_batch_bytes: usize) -> Result<Vec<RecordBatch>> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(BITMAP_LOOKUP_KEYS_COLUMN, self.value_type.clone(), true),
            Field::new("offsets", DataType::UInt64, false),
        ]));
        let mut batches = Vec::new();
        let mut keys = Vec::new();
        let mut offsets = Vec::new();
        let mut batch_bytes = 0;
        for (key, offset) in self.index_map.iter() {
            let key_bytes = key.0.size();
            if !keys.is_empty() && batch_bytes + key_bytes > max_batch_bytes {
                batches.push(Self::lookup_batch(
                    schema.clone(),
                    std::mem::take(&mut keys),
                    std::mem::take(&mut offsets),
                )?);
                batch_bytes = 0;
            }
            keys.push(key.0.clone());
            offsets.push(*offset as u64);
            batch_bytes += key_bytes;
        }
        if !keys.is_empty() {
            batches.push(Self::lookup_batch(schema.clone(), keys, offsets)?);
        }
        if batches.is_empty() {
            batches.push(RecordBatch::new_empty(schema));
        }
        Ok(batches)
    }

    fn lookup_batch(
        schema: SchemaRef,
        keys: Vec<ScalarValue>,
        offsets: Vec<u64>,
    ) -> Result<RecordBatch> {
        let keys = ScalarValue::iter_to_array(keys)?;
        let offsets = Arc::new(UInt64Array::from(offsets));
        Ok(RecordBatch::try_new(schema, vec![keys, offsets])?)
    }
}

fn parse_lookup_batch(
    batch: &RecordBatch,
    index_map: &mut BTreeMap<OrderableScalarValue, usize>,
) -> Result<()> {
    let keys = batch.column(0);
    let offsets = batch
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            Error::internal("BitmapIndexState: expected UInt64 offsets column".to_string())
        })?;
    for idx in 0..batch.num_rows() {
        let value = OrderableScalarValue(ScalarValue::try_from_array(keys, idx)?);
        index_map.insert(value, offsets.value(idx) as usize);
    }
    Ok(())
}

impl CacheCodecImpl for BitmapIndexState {
    const TYPE_ID: &'static str = "lance.scalar.BitmapIndexState";
    /// Version 1 wrote the lookup as a single-batch IPC stream, with no
    /// header (every segment was still row-id domain). Version 2 writes
    /// several bounded batches instead, which version-1 readers reject, so
    /// they must see these entries as unsupported and miss; this build still
    /// reads version 1, since a one-batch stream is a multi-batch stream.
    /// Version 3 adds the header carrying `results_are_row_addresses`;
    /// versions 1 and 2 predate the row-address migration and so have no
    /// header section at all, and are read back as row-id domain.
    ///
    /// [`deserialize`](Self::deserialize) branches on `r.version()` to decide
    /// whether the header is present, and `LabelListIndexState` embeds this
    /// body as-is and forwards its own reader's version unchanged, so
    /// `LabelListIndexState::CURRENT_VERSION` must stay in lockstep with this
    /// one.
    const CURRENT_VERSION: u32 = 3;

    /// Wire format:
    /// ```text
    /// HEADER    : BitmapIndexHeader proto (results_are_row_addresses, v3+ only)
    /// RAW_BLOB  : null_map (roaring tree map, portable encoding)
    /// ARROW_IPC : one or more (keys: <value_type>, offsets: UInt64) batches
    /// ```
    /// Batches are in key order and each holds at most
    /// `MAX_STATE_LOOKUP_BATCH_BYTES` of keys, except that a single larger
    /// key takes a batch of its own. The value type is recovered from the IPC
    /// section schema.
    fn serialize(&self, w: &mut CacheEntryWriter<'_>) -> Result<()> {
        let header = BitmapIndexHeader {
            results_are_row_addresses: self.results_are_row_addresses,
        };
        w.write_header(&header)?;
        let mut null_bytes = Vec::with_capacity(self.null_map.serialized_size());
        self.null_map.serialize_into(&mut null_bytes)?;
        w.write_raw(&null_bytes)?;
        w.write_ipc_batches(self.lookup_batches(MAX_STATE_LOOKUP_BATCH_BYTES)?)?;
        Ok(())
    }

    fn deserialize(r: &mut CacheEntryReader<'_>) -> Result<Self> {
        // Versions 1 and 2 predate the header section entirely (and predate
        // row-address-domain bitmap segments), so there is nothing to read.
        let results_are_row_addresses = if r.version() >= 3 {
            let header: BitmapIndexHeader = r.read_header()?;
            header.results_are_row_addresses
        } else {
            false
        };
        let null_bytes = r.read_raw()?;
        let null_map = Arc::new(RowAddrTreeMap::deserialize_from(null_bytes.as_ref())?);
        let lookup_batches = r.read_ipc_batches()?;
        let value_type = lookup_batches
            .first()
            .ok_or_else(|| {
                Error::internal("BitmapIndexState: lookup section has no batches".to_string())
            })?
            .schema()
            .field(0)
            .data_type()
            .clone();
        let mut index_map = BTreeMap::new();
        for batch in &lookup_batches {
            parse_lookup_batch(batch, &mut index_map)?;
        }
        Ok(Self {
            null_map,
            value_type,
            index_map: Arc::new(index_map),
            results_are_row_addresses,
        })
    }
}

/// Cache key for a [`BitmapIndexState`]. The cache is already namespaced
/// per-index by the caller, so a constant key suffices.
struct BitmapIndexStateKey;

impl CacheKey for BitmapIndexStateKey {
    type ValueType = BitmapIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }

    fn type_name() -> &'static str {
        "BitmapIndexState"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.bitmap-index-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }

    fn codec() -> Option<CacheCodec> {
        Some(CacheCodec::from_impl::<BitmapIndexState>())
    }
}

impl BitmapIndex {
    #[allow(clippy::too_many_arguments)]
    fn new(
        index_map: Arc<BTreeMap<OrderableScalarValue, usize>>,
        null_map: Arc<RowAddrTreeMap>,
        value_type: DataType,
        store: Arc<dyn IndexStore>,
        index_cache: WeakLanceCache,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        results_are_row_addresses: bool,
    ) -> Self {
        let lazy_reader = LazyIndexReader::new(store.clone());
        Self {
            index_map,
            null_map,
            value_type,
            store,
            index_cache,
            frag_reuse_index,
            batch_remapper: None,
            lazy_reader,
            results_are_row_addresses,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_batch_remapping(
        index_map: Arc<BTreeMap<OrderableScalarValue, usize>>,
        null_map: Arc<RowAddrTreeMap>,
        value_type: DataType,
        store: Arc<dyn IndexStore>,
        index_cache: WeakLanceCache,
        batch_remapper: Option<Arc<dyn BatchRowIdRemapper>>,
        results_are_row_addresses: bool,
    ) -> Self {
        let mut index = Self::new(
            index_map,
            null_map,
            value_type,
            store,
            index_cache,
            None,
            results_are_row_addresses,
        );
        index.batch_remapper = batch_remapper;
        debug_assert!(index.frag_reuse_index.is_none() || index.batch_remapper.is_none());
        index
    }

    pub(crate) async fn load(
        store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        let page_lookup_file = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
        let total_rows = page_lookup_file.num_rows();
        let value_type = page_lookup_file.schema().fields[0].data_type();

        if total_rows == 0 {
            return Ok(Arc::new(Self::new(
                Arc::new(BTreeMap::new()),
                Arc::new(RowAddrTreeMap::default()),
                value_type,
                store,
                WeakLanceCache::from(index_cache),
                frag_reuse_index,
                results_are_row_addresses,
            )));
        }

        let (index_map, null_location) =
            Self::load_key_map(page_lookup_file.as_ref(), total_rows).await?;
        let mut null_map = Arc::new(RowAddrTreeMap::default());
        if let Some(null_loc) = null_location {
            let mut bitmap = Self::read_null_bitmap(page_lookup_file.as_ref(), null_loc).await?;
            // Apply fragment remapping if needed
            if let Some(fri) = &frag_reuse_index {
                bitmap = fri.remap_row_addrs_tree_map(&bitmap);
            }
            null_map = Arc::new(bitmap);
        }

        Ok(Arc::new(Self::new(
            Arc::new(index_map),
            null_map,
            value_type,
            store,
            WeakLanceCache::from(index_cache),
            frag_reuse_index,
            results_are_row_addresses,
        )))
    }

    /// Additive sibling of [`Self::load`] for mappings that require
    /// asynchronous batch row-ID translation.
    pub(crate) async fn load_with_remapping(
        store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        index_cache: &LanceCache,
        results_are_row_addresses: bool,
    ) -> Result<Arc<Self>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        let page_lookup_file = store.open_index_file(BITMAP_LOOKUP_NAME).await?;
        let total_rows = page_lookup_file.num_rows();
        let value_type = page_lookup_file.schema().fields[0].data_type();

        if total_rows == 0 {
            return Ok(Arc::new(Self::new_with_batch_remapping(
                Arc::new(BTreeMap::new()),
                Arc::new(RowAddrTreeMap::default()),
                value_type,
                store,
                WeakLanceCache::from(index_cache),
                remapping,
                results_are_row_addresses,
            )));
        }

        let (index_map, null_location) =
            Self::load_key_map(page_lookup_file.as_ref(), total_rows).await?;
        let mut null_map = Arc::new(RowAddrTreeMap::default());
        if let Some(null_loc) = null_location {
            let mut bitmap = Self::read_null_bitmap(page_lookup_file.as_ref(), null_loc).await?;
            // Apply fragment remapping if needed
            if let Some(remapper) = &remapping {
                bitmap = remap_row_addrs_tree_map_async(remapper.as_ref(), &bitmap).await?;
            }
            null_map = Arc::new(bitmap);
        }

        Ok(Arc::new(Self::new_with_batch_remapping(
            Arc::new(index_map),
            null_map,
            value_type,
            store,
            WeakLanceCache::from(index_cache),
            remapping,
            results_are_row_addresses,
        )))
    }

    /// Stream the page lookup file's keys column in bounded batches (never the
    /// whole column at once) into the value -> row offset map, reporting the
    /// row offset of the null entry when the index has one. Shared by
    /// [`Self::load`] and [`Self::load_with_remapping`], which differ only in
    /// how the null bitmap is remapped afterwards.
    async fn load_key_map(
        page_lookup_file: &dyn super::IndexReader,
        total_rows: usize,
    ) -> Result<(BTreeMap<OrderableScalarValue, usize>, Option<usize>)> {
        let mut index_map: BTreeMap<OrderableScalarValue, usize> = BTreeMap::new();
        let mut null_location: Option<usize> = None;
        let mut keys_stream = page_lookup_file
            .read_range_stream(0..total_rows, Some(&["keys"]), 4096, 2)
            .await?;
        let mut row_offset: usize = 0;
        while let Some(keys_batch) = keys_stream.try_next().await? {
            let dict_keys = keys_batch.column(0);
            for idx in 0..keys_batch.num_rows() {
                let key = OrderableScalarValue(ScalarValue::try_from_array(dict_keys, idx)?);
                if key.0.is_null() {
                    null_location = Some(row_offset);
                } else {
                    index_map.insert(key, row_offset);
                }
                row_offset += 1;
            }
        }
        Ok((index_map, null_location))
    }

    /// Read the stored null-row bitmap at `null_loc`, before any remapping. A
    /// bitmap that fails to deserialize is a corrupt index file, not a panic.
    async fn read_null_bitmap(
        page_lookup_file: &dyn super::IndexReader,
        null_loc: usize,
    ) -> Result<RowAddrTreeMap> {
        let batch = page_lookup_file
            .read_range(null_loc..null_loc + 1, Some(&["bitmaps"]))
            .await?;
        let binary_bitmaps = batch
            .column(0)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| Error::internal("Invalid bitmap column type".to_string()))?;
        deserialize_bitmap(binary_bitmaps.value(0), BITMAP_LOOKUP_NAME)
    }

    async fn load_bitmap(
        &self,
        key: &OrderableScalarValue,
        metrics: Option<&dyn MetricsCollector>,
    ) -> Result<Held<RowAddrTreeMap>> {
        if key.0.is_null() {
            return Ok(Held::unheld(self.null_map.clone()));
        }

        // A value that isn't in `index_map` never reaches the loader or the
        // cache, so it should not touch the per-query cache counters either.
        // Checking here (before the cached-lookup fast path) also avoids
        // returning an unmapped-value response as a spurious cache hit if a
        // prior insert somehow ended up under `cache_key`.
        let Some(row_offset) = self.bitmap_offset(key) else {
            return Ok(Held::unheld(Arc::new(RowAddrTreeMap::default())));
        };
        self.load_bitmap_at(row_offset, metrics, true).await
    }

    pub(super) fn bitmap_offset(&self, key: &OrderableScalarValue) -> Option<usize> {
        self.index_map.get(key).copied()
    }

    /// Seek in the in-memory dictionary without loading the corresponding postings.
    pub(super) fn entries_in_range<'a>(
        &'a self,
        start: Bound<&ScalarValue>,
        end: Bound<&ScalarValue>,
    ) -> impl Iterator<Item = (&'a ScalarValue, usize)> + use<'a> {
        let start = start.cloned().map(OrderableScalarValue);
        let end = end.cloned().map(OrderableScalarValue);
        // BTreeMap::range panics on inverted bounds or equal excluded bounds.
        let empty = match (&start, &end) {
            (Bound::Included(lower), Bound::Included(upper)) => lower > upper,
            (Bound::Included(lower), Bound::Excluded(upper))
            | (Bound::Excluded(lower), Bound::Included(upper))
            | (Bound::Excluded(lower), Bound::Excluded(upper)) => lower >= upper,
            _ => false,
        };
        (!empty)
            .then(|| self.index_map.range((start, end)))
            .into_iter()
            .flatten()
            .map(|(key, &offset)| (&key.0, offset))
    }

    /// Read a resolved non-null key, without propagating the NULL-key bitmap.
    pub(super) async fn search_exact_at(
        &self,
        row_offset: usize,
        metrics: &dyn MetricsCollector,
        reserve: bool,
    ) -> Result<Held<RowAddrTreeMap>> {
        metrics.record_comparisons(1);
        self.load_bitmap_at(row_offset, Some(metrics), reserve)
            .await
    }

    /// The concurrency, windows and conservative memory charge for distinct
    /// label reads. Translation is left to the existing single-posting path
    /// when it can allocate a second, differently sized row map.
    pub(super) async fn parallel_posting_reads(
        &self,
        offsets: &[usize],
        cap: usize,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<ParallelPostingReads>> {
        let width = self.store.io_parallelism().min(cap).min(offsets.len());
        if width < 2 || self.frag_reuse_index.is_some() || self.batch_remapper.is_some() {
            return Ok(None);
        }
        // Index state can be rehydrated with all of its postings already in
        // RAM. In that case a new file reader would only add metadata I/O.
        if self.lazy_reader.index_reader.lock().await.is_none() && self.index_cache.is_enabled() {
            let mut residents = 0;
            for &offset in offsets {
                if self
                    .index_cache
                    .get_resident_with_key(&BitmapKey::try_new(offset)?)
                    .await
                    .is_none()
                {
                    break;
                }
                residents += 1;
            }
            if residents == offsets.len() {
                return Ok(None);
            }
        }
        let reader = self.lazy_reader.opened().await?;
        let mut windows =
            reader.plain_binary_read_windows("bitmaps", width, width, posting_read_limit(metrics));
        if offsets
            .iter()
            .any(|&row| posting_window(&windows, row).is_none())
        {
            return Ok(None);
        }
        windows.retain(|window| offsets.iter().any(|row| window.rows.contains(row)));
        Ok(windows
            .iter()
            .map(|window| window.bytes)
            .max()
            .map(|bytes| ParallelPostingReads {
                width,
                bytes,
                windows,
            }))
    }

    /// The row set at `row_offset`; `reserve` is false inside a cache loader,
    /// whose caller reserved already.
    async fn load_bitmap_at(
        &self,
        row_offset: usize,
        metrics: Option<&dyn MetricsCollector>,
        reserve: bool,
    ) -> Result<Held<RowAddrTreeMap>> {
        let budget = metrics.filter(|_| reserve).unwrap_or(&NoOpMetricsCollector);
        // Concurrent misses on one value share a single load, and the caller
        // gets the cached bitmap rather than a second copy of it.
        let (bitmap, hit) = get_or_load(
            &self.index_cache,
            BitmapKey::try_new(row_offset)?,
            budget,
            || async {
                self.lazy_reader
                    .get()
                    .await?
                    .estimate_read(&[row_offset..row_offset + 1], Some(&["bitmaps"]))
                    .await
            },
            || async move {
                if let Some(metrics) = metrics {
                    metrics.record_part_load();
                }
                self.read_bitmap_at(row_offset).await
            },
        )
        .await?;
        if let Some(metrics) = metrics {
            if hit {
                metrics.record_index_cache_hit();
            } else {
                metrics.record_index_cache_miss();
            }
        }
        Ok(bitmap)
    }

    async fn load_contiguous_range(
        &self,
        mut offsets: Vec<usize>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RowAddrTreeMap> {
        let (first, last) = match offsets.as_slice() {
            [] => return Ok(RowAddrTreeMap::default()),
            [row] => {
                return self
                    .load_bitmap_at(*row, Some(metrics), true)
                    .await
                    .map(Held::into_owned);
            }
            [first, .., last] => (*first, *last),
        };
        // The cache key identifies the logical key-order endpoints, including
        // on files whose physical postings are written in a different order.
        let cache_key = BitmapRangeKey {
            first: BitmapKey::try_new(first)?,
            last: BitmapKey::try_new(last)?,
        };
        offsets.sort_unstable();
        let first = offsets[0];
        let last = offsets[offsets.len() - 1];
        // A budgeted range loader may batch only with the plan observed by
        // its reservation. In particular, retrying a failed reader open in
        // the point fallback cannot enable batching without admission.
        let admitted_plan = OnceLock::new();
        let (bitmap, hit) = get_or_load(
            &self.index_cache,
            cache_key,
            metrics,
            || async {
                // Historical files can have out-of-order row offsets. Estimate
                // their enclosing span with ascending bounds, without charging
                // separately or waiting for admission in the range loader.
                let reader = self.lazy_reader.opened().await?;
                let plan = self.posting_range_plan(&reader, &offsets, metrics);
                let estimate = reader
                    .into_reader()
                    .estimate_read(&[first..last + 1], Some(BITMAP_PROJECTION))
                    .await;
                let (plan, estimate) = match plan {
                    Some((plan, bytes)) => (
                        AdmittedRangeRead::Batch(plan),
                        Ok(estimate.map_or(bytes, |estimated| estimated.max(bytes))),
                    ),
                    None => (AdmittedRangeRead::Points, estimate),
                };
                // An unknown or zero estimate skips the outer reservation.
                if estimate.as_ref().is_ok_and(|bytes| *bytes > 0) {
                    let _ = admitted_plan.set(plan);
                }
                estimate
            },
            || async {
                self.union_postings(&offsets, metrics, admitted_plan.get().cloned())
                    .await
            },
        )
        .await?;
        if hit {
            metrics.record_index_cache_hit();
        } else {
            metrics.record_index_cache_miss();
        }
        Ok(bitmap.into_owned())
    }

    async fn load_all_rows(&self, metrics: &dyn MetricsCollector) -> Result<RowAddrTreeMap> {
        let offsets = self.index_map.values().copied().collect();
        let mut rows = self.load_contiguous_range(offsets, metrics).await?;
        rows |= self.null_map.as_ref();
        Ok(rows)
    }

    /// Batch-load a set of posting offsets (used by `StringContains` and `LikePrefix`).
    ///
    /// Serves cache hits first, then coalesces sorted misses into bounded
    /// `read_range` spans using page-level byte metadata so high-match predicates
    /// on remote storage avoid one RPC per distinct key without overreading large
    /// intervening non-matching postings.
    async fn load_offsets(
        &self,
        mut offsets: Vec<usize>,
        metrics: &dyn MetricsCollector,
    ) -> Result<RowAddrTreeMap> {
        const MAX_BATCHED_POSTING_SPAN: usize = 128;
        const MAX_BATCHED_SPAN_BYTES: u64 = 4 * 1024 * 1024;
        const MAX_POSTING_GAP: usize = 4;
        const MAX_GAP_OVERREAD_BYTES: u64 = 16 * 1024;
        const MAX_SPAN_OVERREAD_BYTES: u64 = 64 * 1024;
        const MIN_OVERREAD_FLOOR_BYTES: u64 = 512;
        const MAX_BATCHED_CONCURRENCY: usize = 4;

        if offsets.is_empty() {
            return Ok(RowAddrTreeMap::default());
        }
        if offsets.len() == 1 {
            return self
                .load_bitmap_at(offsets[0], Some(metrics), true)
                .await
                .map(Held::into_owned);
        }

        offsets.sort_unstable();
        offsets.dedup();

        // Preserve existing per-posting admission when an explicit read budget is active.
        if metrics.read_budget().is_some() {
            let bitmaps: Vec<_> = stream::iter(offsets.into_iter().map(|offset| async move {
                self.load_bitmap_at(offset, Some(metrics), true).await
            }))
            .buffer_unordered(get_num_compute_intensive_cpus())
            .try_collect()
            .await?;
            let bitmap_refs: Vec<_> = bitmaps.iter().map(|bitmap| bitmap.as_ref()).collect();
            return Ok(RowAddrTreeMap::union_all(&bitmap_refs));
        }

        let cache_enabled = self.index_cache.is_enabled();
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for row in offsets {
            if cache_enabled
                && let Some(value) = self
                    .index_cache
                    .get_with_key(&BitmapKey::try_new(row)?)
                    .await
            {
                metrics.record_index_cache_hit();
                hits.push(value);
            } else {
                misses.push(row);
            }
        }

        let mut result = if hits.is_empty() {
            RowAddrTreeMap::default()
        } else {
            let refs: Vec<_> = hits.iter().map(Arc::as_ref).collect();
            RowAddrTreeMap::union_all(&refs)
        };
        if misses.is_empty() {
            return Ok(result);
        }

        // Group nearby sorted misses into byte-bounded spans using page metadata.
        // Contiguous runs (`gap == 0`) always coalesce up to the row/byte cap;
        // bridging non-empty gaps is allowed only when page metadata shows the
        // skipped bytes stay within tight absolute and proportional bounds.
        let mut batched_spans: Vec<Vec<usize>> = Vec::new();
        let mut point_misses: Vec<usize> = Vec::new();
        let page_lookup_file = if misses.len() >= MIN_IN_LIST_POSTING_RUN {
            let opened = self.lazy_reader.opened().await?;
            let page_row_bytes = opened.binary_page_row_bytes("bitmaps");
            let mut cur = vec![misses[0]];
            let mut cur_matched = page_row_bytes.as_deref().map_or(0, |pages| {
                estimate_row_range_bytes(pages, misses[0]..misses[0] + 1)
            });
            let mut cur_overread = 0u64;
            for &row in &misses[1..] {
                let prev = *cur.last().unwrap();
                let start = cur[0];
                let row_bytes = page_row_bytes
                    .as_deref()
                    .map_or(0, |pages| estimate_row_range_bytes(pages, row..row + 1));
                let can_merge = if row - start >= MAX_BATCHED_POSTING_SPAN {
                    false
                } else if row == prev + 1 {
                    cur_matched
                        .saturating_add(row_bytes)
                        .saturating_add(cur_overread)
                        <= MAX_BATCHED_SPAN_BYTES
                } else if row - prev <= MAX_POSTING_GAP + 1
                    && let Some(pages) = page_row_bytes.as_deref()
                {
                    let gap_bytes = estimate_row_range_bytes(pages, (prev + 1)..row);
                    let new_overread = cur_overread.saturating_add(gap_bytes);
                    let new_matched = cur_matched.saturating_add(row_bytes);
                    gap_bytes <= MAX_GAP_OVERREAD_BYTES
                        && new_overread <= MAX_SPAN_OVERREAD_BYTES
                        && new_overread
                            <= new_matched.saturating_mul(2).max(MIN_OVERREAD_FLOOR_BYTES)
                        && new_matched.saturating_add(new_overread) <= MAX_BATCHED_SPAN_BYTES
                } else {
                    false
                };
                if can_merge {
                    if row > prev + 1
                        && let Some(pages) = page_row_bytes.as_deref()
                    {
                        cur_overread = cur_overread
                            .saturating_add(estimate_row_range_bytes(pages, (prev + 1)..row));
                    }
                    cur_matched = cur_matched.saturating_add(row_bytes);
                    cur.push(row);
                } else {
                    if cur.len() >= MIN_IN_LIST_POSTING_RUN {
                        batched_spans.push(cur);
                    } else {
                        point_misses.extend(cur);
                    }
                    cur = vec![row];
                    cur_matched = row_bytes;
                    cur_overread = 0;
                }
            }
            if cur.len() >= MIN_IN_LIST_POSTING_RUN {
                batched_spans.push(cur);
            } else {
                point_misses.extend(cur);
            }
            if !batched_spans.is_empty() {
                Some(opened.into_reader().clone())
            } else {
                None
            }
        } else {
            point_misses = misses;
            None
        };

        if let Some(page_lookup_file) = page_lookup_file {
            let span_bitmaps: Vec<RowAddrTreeMap> =
                stream::iter(batched_spans.into_iter().map(|span_rows| {
                    let reader = page_lookup_file.clone();
                    async move {
                        let start = span_rows[0];
                        let end = *span_rows.last().unwrap() + 1;
                        let batch = reader.read_range(start..end, Some(&["bitmaps"])).await?;
                        metrics.record_batch_read();
                        let values = batch
                            .column_by_name("bitmaps")
                            .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
                            .ok_or_else(|| {
                                Error::corrupt_file_named(
                                    BITMAP_LOOKUP_NAME,
                                    "invalid bitmap column type",
                                )
                            })?;
                        let mut decoded = Vec::with_capacity(span_rows.len());
                        for row in span_rows {
                            let idx = row - start;
                            if idx >= values.len() || values.is_null(idx) {
                                return Err(Error::corrupt_file_named(
                                    BITMAP_LOOKUP_NAME,
                                    format!("missing bitmap at row {row}"),
                                ));
                            }
                            let raw = deserialize_bitmap(values.value(idx), BITMAP_LOOKUP_NAME)?;
                            let bitmap = Arc::new(self.remap_stored_bitmap(raw).await?);
                            if cache_enabled {
                                self.index_cache
                                    .insert_with_key(&BitmapKey::try_new(row)?, bitmap.clone())
                                    .await;
                            }
                            metrics.record_part_load();
                            metrics.record_index_cache_miss();
                            decoded.push(bitmap);
                        }
                        let refs: Vec<_> = decoded.iter().map(Arc::as_ref).collect();
                        Ok::<_, Error>(RowAddrTreeMap::union_all(&refs))
                    }
                }))
                .buffer_unordered(MAX_BATCHED_CONCURRENCY)
                .try_collect()
                .await?;
            for bm in span_bitmaps {
                result |= bm;
            }
        }

        if !point_misses.is_empty() {
            let bitmaps: Vec<_> =
                stream::iter(point_misses.into_iter().map(|row| async move {
                    self.load_bitmap_at(row, Some(metrics), false).await
                }))
                .buffer_unordered(get_num_compute_intensive_cpus())
                .try_collect()
                .await?;
            let refs: Vec<_> = bitmaps.iter().map(|b| b.as_ref()).collect();
            result |= RowAddrTreeMap::union_all(&refs);
        }

        Ok(result)
    }

    async fn load_in_list(
        &self,
        values: &dyn Array,
        metrics: &dyn MetricsCollector,
    ) -> Result<RowAddrTreeMap> {
        let mut offsets = (0..values.len())
            .filter_map(|row| in_list_offset(&self.index_map, values, row).transpose())
            .collect::<Result<Vec<_>>>()?;
        // Reuse range decoding only for exact runs of physical posting offsets.
        // Do not reuse the range result cache: equal endpoints can describe
        // different IN sets. Explicitly budgeted reads retain their existing
        // per-posting admission.
        if offsets.len() >= MIN_IN_LIST_POSTING_RUN && metrics.read_budget().is_none() {
            offsets.sort_unstable();
            offsets.dedup();
            if offsets
                .chunk_by(|left, right| *left + 1 == *right)
                .any(|run| run.len() >= MIN_IN_LIST_POSTING_RUN)
            {
                let parallelism =
                    get_num_compute_intensive_cpus().min(self.store.io_parallelism().max(1));
                return self.union_in_postings(&offsets, metrics, parallelism).await;
            }
        }

        let bitmaps: Vec<_> =
            stream::iter(offsets.into_iter().map(|offset| async move {
                self.load_bitmap_at(offset, Some(metrics), true).await
            }))
            .buffer_unordered(get_num_compute_intensive_cpus())
            .try_collect()
            .await?;
        let bitmap_refs: Vec<_> = bitmaps.iter().map(|bitmap| bitmap.as_ref()).collect();
        Ok(RowAddrTreeMap::union_all(&bitmap_refs))
    }

    /// Plan batched reads of the sorted `offsets`, with the memory charge that
    /// covers any one batch. Some offsets can be left to point reads.
    fn posting_range_plan(
        &self,
        file: &OpenedIndexFile,
        offsets: &[usize],
        metrics: &dyn MetricsCollector,
    ) -> Option<(PostingRangePlan, u64)> {
        let OpenedIndexFile::Current(reader) = file else {
            return None;
        };
        let limit = posting_read_limit(metrics);
        let rows = offsets.len().min(RANGE_READ_ROWS);
        let mut windows = file.plain_binary_read_windows("bitmaps", rows, 0, limit);
        // Postings of a column too large for one window can be large themselves.
        // Batches run one at a time, so there a batch has to replace more than
        // two waves of concurrent point reads.
        let min_run = match &windows[..] {
            [window] if window.rows == (0..reader.num_rows()) => 2,
            _ => 2 * get_num_compute_intensive_cpus() + 1,
        };
        // Don't charge for windows without a batch.
        windows.retain(|window| {
            let start = offsets.partition_point(|&row| row < window.rows.start);
            let end = offsets.partition_point(|&row| row < window.rows.end);
            end - start >= min_run
        });
        let read_bytes = windows.iter().map(|window| window.bytes).max()?;
        let remaining = limit.checked_sub(read_bytes)?;
        let union_scratch_bytes =
            if self.frag_reuse_index.is_none() && self.batch_remapper.is_none() {
                remaining.min(MAX_UNION_SCRATCH_BYTES)
            } else {
                0
            };
        Some((
            PostingRangePlan {
                reader: reader.clone(),
                windows: windows.into(),
                min_run,
                union_scratch_bytes,
            },
            read_bytes.checked_add(union_scratch_bytes)?,
        ))
    }

    async fn union_in_postings(
        &self,
        offsets: &[usize],
        metrics: &dyn MetricsCollector,
        parallelism: usize,
    ) -> Result<RowAddrTreeMap> {
        let mut result = RowAddrTreeMap::default();
        let mut misses = Vec::new();
        let mut hits = Vec::new();
        // Merge hits in bounded chunks, but keep one miss layout for the
        // entire selection. Planning per chunk could waste point-read waves
        // at chunk boundaries or choose many serial reads across the query.
        for chunk in offsets.chunks(RANGE_READ_ROWS) {
            for &row in chunk {
                if let Some(value) = self
                    .index_cache
                    .get_with_key(&BitmapKey::try_new(row)?)
                    .await
                {
                    metrics.record_index_cache_hit();
                    hits.push(value);
                } else {
                    misses.push(row);
                }
            }
            if !hits.is_empty() {
                let refs: Vec<_> = hits.iter().map(Arc::as_ref).collect();
                let merged = RowAddrTreeMap::union_all(&refs);
                if result.is_empty() {
                    result = merged;
                } else {
                    result |= merged;
                }
                hits.clear();
            }
        }

        let plan = if misses.len() >= MIN_IN_LIST_POSTING_RUN {
            let reader = self.lazy_reader.opened().await?;
            self.posting_range_plan(&reader, &misses, metrics)
                .map(|(plan, _)| plan)
                .filter(|plan| in_list_batches_win(&misses, &plan.windows, parallelism))
        } else {
            None
        };
        let points = if let Some(plan) = plan {
            let cache_enabled = self.index_cache.is_enabled();
            let mut points = Vec::new();
            for (run, in_window) in posting_run_chunks(&misses, &plan.windows) {
                if run.len() >= MIN_IN_LIST_POSTING_RUN
                    && in_window
                    && let [first, .., last] = run
                {
                    self.union_posting_run(
                        *first..*last + 1,
                        &plan,
                        cache_enabled,
                        metrics,
                        &mut result,
                    )
                    .await?;
                } else {
                    points.extend_from_slice(run);
                }
            }
            points
        } else {
            misses
        };
        self.union_point_postings(points, parallelism, metrics, &mut result)
            .await?;
        Ok(result)
    }

    async fn union_postings(
        &self,
        offsets: &[usize],
        metrics: &dyn MetricsCollector,
        admitted_plan: Option<AdmittedRangeRead>,
    ) -> Result<RowAddrTreeMap> {
        let mut result = RowAddrTreeMap::default();
        let budgeted = metrics.read_budget().is_some();
        // Preserve the point loader's previous parallelism under the range
        // reservation. Read serially when a budget exists but sizing failed.
        let point_parallelism = if budgeted && admitted_plan.is_none() {
            1
        } else {
            get_num_compute_intensive_cpus()
        };
        let mut batch_plan = match admitted_plan {
            Some(AdmittedRangeRead::Batch(plan)) => Some(Some(plan)),
            _ if budgeted => Some(None),
            _ => None,
        };
        let cache_enabled = self.index_cache.is_enabled();
        let mut misses = Vec::with_capacity(offsets.len().min(RANGE_READ_ROWS));
        let mut points = Vec::with_capacity(misses.capacity());
        for chunk in offsets.chunks(RANGE_READ_ROWS) {
            for &row in chunk {
                // The outer range reservation covers both cold reads and cache
                // entries that have to be brought back from spill storage.
                let key = BitmapKey::try_new(row)?;
                if let Some(value) = self.index_cache.get_with_key(&key).await {
                    metrics.record_index_cache_hit();
                    result |= value.as_ref();
                } else {
                    misses.push(row);
                }
            }
            if batch_plan.is_none() && misses.len() > 1 {
                let reader = self.lazy_reader.opened().await?;
                batch_plan = Some(
                    self.posting_range_plan(&reader, offsets, metrics)
                        .map(|(plan, _)| plan),
                );
            }
            if let Some(Some(plan)) = &batch_plan {
                for (run, in_window) in posting_run_chunks(&misses, &plan.windows) {
                    if run.len() >= plan.min_run
                        && in_window
                        && let [first, .., last] = run
                    {
                        self.union_posting_run(
                            *first..*last + 1,
                            plan,
                            cache_enabled,
                            metrics,
                            &mut result,
                        )
                        .await?;
                    } else {
                        points.extend_from_slice(run);
                    }
                }
            } else {
                points.extend_from_slice(&misses);
            }
            self.union_point_postings(points.drain(..), point_parallelism, metrics, &mut result)
                .await?;
            misses.clear();
        }
        Ok(result)
    }

    async fn union_posting_run(
        &self,
        range: std::ops::Range<usize>,
        plan: &PostingRangePlan,
        cache_enabled: bool,
        metrics: &dyn MetricsCollector,
        result: &mut RowAddrTreeMap,
    ) -> Result<()> {
        let mut batches = plan
            .reader
            .read_posting_stream(range.clone(), BITMAP_PROJECTION)
            .await?;
        let mut group = PostingUnion::new(plan.union_scratch_bytes);
        metrics.record_batch_read();
        for row in range {
            let batch = batches.try_next().await?.ok_or_else(|| {
                Error::corrupt_file_named(
                    BITMAP_LOOKUP_NAME,
                    format!("bitmap range ended before row {row}"),
                )
            })?;
            let bitmap = Arc::new(self.remap_stored_bitmap(decode_posting(&batch)?).await?);
            if cache_enabled {
                self.index_cache
                    .insert_with_key(&BitmapKey::try_new(row)?, bitmap.clone())
                    .await;
            }
            group.push(bitmap, result);
            metrics.record_part_load();
            metrics.record_index_cache_miss();
        }
        if batches.try_next().await?.is_some() {
            return Err(Error::corrupt_file_named(
                BITMAP_LOOKUP_NAME,
                "bitmap range returned excess rows",
            ));
        }
        group.flush(result);
        Ok(())
    }

    async fn union_point_postings(
        &self,
        points: impl IntoIterator<Item = usize>,
        parallelism: usize,
        metrics: &dyn MetricsCollector,
        result: &mut RowAddrTreeMap,
    ) -> Result<()> {
        let mut loaded = std::pin::pin!(
            stream::iter(points)
                .map(|row| self.load_bitmap_at(row, Some(metrics), false))
                .buffer_unordered(parallelism)
        );
        while let Some(bitmap) = loaded.try_next().await? {
            *result |= bitmap.as_ref();
        }
        Ok(())
    }

    /// Read one row set straight from the lookup file, remapped through the
    /// fragment-reuse index but neither served from nor written to the index
    /// cache.
    async fn read_bitmap_at(&self, row_offset: usize) -> Result<RowAddrTreeMap> {
        let page_lookup_file = self.lazy_reader.get().await?;
        let batch = page_lookup_file
            .read_range(row_offset..row_offset + 1, Some(&["bitmaps"]))
            .await?;

        self.remap_stored_bitmap(decode_posting(&batch)?).await
    }

    /// Translate a bitmap as stored in the lookup file into current row
    /// addresses, through whichever remapping this index was loaded with.
    async fn remap_stored_bitmap(&self, bitmap: RowAddrTreeMap) -> Result<RowAddrTreeMap> {
        if let Some(fri) = &self.frag_reuse_index {
            // Legacy synchronous remapping path.
            Ok(fri.remap_row_addrs_tree_map(&bitmap))
        } else if let Some(remapper) = &self.batch_remapper {
            // Tagged asynchronous path.
            remap_row_addrs_tree_map_async(remapper.as_ref(), &bitmap).await
        } else {
            Ok(bitmap)
        }
    }

    /// Whether the lookup file stores this index's values in `index_map` order,
    /// so that merges and remaps can read the bitmaps in one pass over the file. Index
    /// files written before spill-based builds may be unsorted on disk.
    fn rows_follow_key_order(&self) -> bool {
        self.index_map
            .values()
            .zip(self.index_map.values().skip(1))
            .all(|(row, next_row)| row < next_row)
    }

    pub fn value_type(&self) -> &DataType {
        &self.value_type
    }

    /// Whether this segment stores physical row addresses rather than row ids.
    pub fn stores_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    /// Every stored value and its membership bitmap, including the null key.
    ///
    /// Bitmaps are remapped through this index's fragment-reuse mapping, the
    /// same way query loads are. The canonical [`BITMAP_LOOKUP_NAME`] file is
    /// read, matching query opens; leftover `part_*` shards are ignored.
    /// Callers receive decoded [`RowAddrTreeMap`]s, never the serialized bytes.
    pub async fn value_bitmaps(&self) -> Result<Vec<(ScalarValue, RowAddrTreeMap)>> {
        let reader = self.store.open_index_file(BITMAP_LOOKUP_NAME).await?;
        self.decode_lookup_bitmaps(reader.as_ref()).await
    }

    async fn decode_lookup_bitmaps(
        &self,
        reader: &dyn IndexReader,
    ) -> Result<Vec<(ScalarValue, RowAddrTreeMap)>> {
        let mut merged: BTreeMap<OrderableScalarValue, RowAddrTreeMap> = BTreeMap::new();
        let total_rows = reader.num_rows();
        if total_rows > 0 {
            let mut stream =
                stream_lookup_rows(reader, 0..total_rows, &["keys", "bitmaps"], 4096, 2).await?;
            while let Some(batch) = stream.try_next().await? {
                let keys = batch.column_by_name("keys").ok_or_else(|| {
                    Error::corrupt_file_named(
                        BITMAP_LOOKUP_NAME,
                        "bitmap lookup file is missing the keys column",
                    )
                })?;
                let bitmaps = batch
                    .column_by_name("bitmaps")
                    .and_then(|column| column.as_any().downcast_ref::<BinaryArray>())
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            BITMAP_LOOKUP_NAME,
                            "bitmap lookup file has an invalid bitmaps column",
                        )
                    })?;
                for idx in 0..batch.num_rows() {
                    if bitmaps.is_null(idx) {
                        return Err(Error::corrupt_file_named(
                            BITMAP_LOOKUP_NAME,
                            format!("bitmap lookup row {idx} has a null bitmap"),
                        ));
                    }
                    let key = OrderableScalarValue(ScalarValue::try_from_array(keys, idx)?);
                    let bitmap = self
                        .remap_stored_bitmap(deserialize_bitmap(
                            bitmaps.value(idx),
                            BITMAP_LOOKUP_NAME,
                        )?)
                        .await?;
                    merged
                        .entry(key)
                        .and_modify(|existing| *existing |= &bitmap)
                        .or_insert(bitmap);
                }
            }
        }
        Ok(merged
            .into_iter()
            .map(|(key, bitmap)| (key.0, bitmap))
            .collect())
    }

    /// Merge N source bitmap segments plus an additional `new_data` stream into a
    /// single bitmap index under `dest_store`, without re-reading the dataset.
    ///
    /// `old_data_filters` carries one filter per source segment, in the same
    /// order. A segment whose filter keeps nothing contributes no postings, so
    /// none of its bitmaps are read.
    pub async fn merge_segments(
        segments: &[Arc<Self>],
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filters: &[Option<super::OldIndexDataFilter>],
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("bitmap merge segments")?;
        let Some(first) = segments.first() else {
            return Err(Error::invalid_input(
                "cannot merge bitmap index without at least one source segment".to_string(),
            ));
        };

        if old_data_filters.len() != segments.len() {
            return Err(Error::invalid_input(format!(
                "Bitmap merge: expected one old-data filter per source segment \
                 (segments={}, filters={})",
                segments.len(),
                old_data_filters.len()
            )));
        }

        for segment in segments.iter().skip(1) {
            if segment.value_type != first.value_type {
                return Err(Error::invalid_input(format!(
                    "cannot merge bitmap segments with different value types ({:?} vs {:?})",
                    first.value_type, segment.value_type
                )));
            }
            if segment.results_are_row_addresses != first.results_are_row_addresses {
                return Err(Error::index(
                    "cannot merge bitmap segments that disagree on whether they store row \
                     ids or row addresses -- rebuild them into one segment first"
                        .to_string(),
                ));
            }
        }

        let new_schema = new_data.schema();
        let new_value_type = new_schema
            .field(new_schema.index_of(VALUE_COLUMN_NAME)?)
            .data_type();
        if new_value_type != &first.value_type {
            return Err(Error::invalid_input(format!(
                "Bitmap merge: new_data value column type {:?} does not match \
                 segment value type {:?}",
                new_value_type, first.value_type
            )));
        }

        let old_segments = segments
            .iter()
            .zip(old_data_filters)
            .filter(|(_, filter)| !filter_keeps_nothing(filter))
            .map(|(segment, filter)| OldSegment {
                index: segment.as_ref(),
                filter: filter.as_ref(),
            })
            .collect();

        let file = BitmapIndexPlugin::streaming_build_and_write(
            new_data,
            old_segments,
            dest_store,
            BITMAP_LOOKUP_NAME,
        )
        .await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BitmapIndexDetails::default())
                .unwrap(),
            // Preserve the source segments' own domain (checked above to
            // agree) rather than the latest version this build can write:
            // merging row-id-domain segments (valid on a dataset without
            // stable row ids) must not silently flip the result to
            // address-domain.
            index_version: bitmap_version_for_domain(first.results_are_row_addresses),
            files: vec![file],
        })
    }
}

impl DeepSizeOf for BitmapIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.index_map.deep_size_of_children(context) + self.store.deep_size_of_children(context)
    }
}

#[derive(Serialize)]
struct BitmapStatistics {
    num_bitmaps: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BitmapParameters {
    /// Legacy shard identifier. Supplying a value is rejected: Bitmap builds
    /// produce independent index segments and no longer support shard files.
    pub shard_id: Option<u32>,
}

/// Bitmap indexes store physical row addresses rather than row ids, so an FRI
/// can repair them after a rewrite.
///
/// Boolean input is grouped in memory instead of sorted: DataFusion merges
/// boolean sort keys through row-format cursors whose memory is not spillable,
/// so a large boolean sort can exhaust the pool instead of spilling.
fn bitmap_training_criteria(value_type: &DataType) -> TrainingCriteria {
    let ordering = if value_type == &DataType::Boolean {
        TrainingOrdering::None
    } else {
        TrainingOrdering::Values
    };
    TrainingCriteria::new(ordering).with_row_addr()
}

#[async_trait]
impl Index for BitmapIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    async fn prewarm(&self) -> Result<()> {
        let page_lookup_file = self.lazy_reader.get().await?;
        let total_rows = page_lookup_file.num_rows();

        if total_rows == 0 {
            return Ok(());
        }

        if total_rows <= MAX_ROWS_PER_CHUNK {
            return self
                .prewarm_chunk(page_lookup_file.as_ref(), 0, total_rows)
                .await;
        }

        let concurrency = self
            .store
            .io_parallelism()
            .clamp(1, MAX_PREWARM_CONCURRENCY);
        if concurrency == 1 {
            for start_row in (0..total_rows).step_by(MAX_ROWS_PER_CHUNK) {
                let end_row = (start_row + MAX_ROWS_PER_CHUNK).min(total_rows);
                self.prewarm_chunk(page_lookup_file.as_ref(), start_row, end_row)
                    .await?;
            }
            return Ok(());
        }

        let max_permits = (MAX_BUFFERED_BYTES / PREWARM_PERMIT_UNIT_BYTES).max(1);
        let byte_budget = Arc::new(tokio::sync::Semaphore::new(max_permits));

        // Decode, remap, and insert inside each chunk future so completed
        // chunks waiting behind a slower earlier chunk drop their RecordBatch
        // and bitmap allocations before resolving to `()`.
        // Acquire a byte-budget permit from `estimate_read` before materializing
        // each chunk so large bitmaps serialize instead of exhausting memory.
        // `buffered` preserves chunk order so the first failing chunk wins.
        let mut tasks = stream::iter((0..total_rows).step_by(MAX_ROWS_PER_CHUNK))
            .map(|start_row| {
                let end_row = (start_row + MAX_ROWS_PER_CHUNK).min(total_rows);
                let page_lookup_file = page_lookup_file.as_ref();
                let byte_budget = byte_budget.clone();
                async move {
                    let est_bytes = page_lookup_file
                        .estimate_read(&[start_row..end_row], None)
                        .await?;
                    let permits = usize::try_from(est_bytes)
                        .unwrap_or(usize::MAX)
                        .div_ceil(PREWARM_PERMIT_UNIT_BYTES)
                        .clamp(1, max_permits) as u32;
                    let _permit = byte_budget
                        .acquire_many(permits)
                        .await
                        .expect("prewarm byte budget semaphore is never closed");
                    self.prewarm_chunk(page_lookup_file, start_row, end_row)
                        .await
                }
            })
            .buffered(concurrency);

        while let Some(()) = tasks.try_next().await? {}

        Ok(())
    }

    fn index_type(&self) -> IndexType {
        IndexType::Bitmap
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let stats = BitmapStatistics {
            num_bitmaps: self.index_map.len() + if !self.null_map.is_empty() { 1 } else { 0 },
        };
        serde_json::to_value(stats).map_err(|e| {
            Error::internal(format!(
                "failed to serialize bitmap index statistics: {}",
                e
            ))
        })
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        // Trained with `with_row_id`, so the index keys its rows by row id,
        // which no longer identifies a fragment once stable row ids are
        // enabled; the fragment bitmap recorded in the index metadata is
        // authoritative. Return not_supported like MinHash LSH rather than
        // derive a wrong set here (`migrate_indices` handles the error).
        Err(Error::not_supported(
            "bitmap indices do not recalculate fragment coverage from their files; \
             the fragment bitmap of the index metadata is authoritative"
                .to_string(),
        ))
    }
}

impl BitmapIndex {
    async fn prewarm_chunk(
        &self,
        page_lookup_file: &dyn IndexReader,
        start_row: usize,
        end_row: usize,
    ) -> Result<()> {
        let chunk = page_lookup_file
            .read_range(start_row..end_row, None)
            .await?;

        if chunk.num_rows() == 0 {
            return Ok(());
        }

        let dict_keys = chunk.column(0);
        let binary_bitmaps = chunk.column(1);
        let bitmap_binary_array = binary_bitmaps
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();

        for idx in 0..chunk.num_rows() {
            let key = OrderableScalarValue(ScalarValue::try_from_array(dict_keys, idx)?);

            if key.0.is_null() {
                continue;
            }

            let bitmap_bytes = bitmap_binary_array.value(idx);
            let mut bitmap = RowAddrTreeMap::deserialize_from(bitmap_bytes).unwrap();

            if let Some(frag_reuse_index_ref) = self.frag_reuse_index.as_ref() {
                // Legacy synchronous remapping path.
                bitmap = frag_reuse_index_ref.remap_row_addrs_tree_map(&bitmap);
            } else if let Some(remapper) = self.batch_remapper.as_ref() {
                // Tagged asynchronous path.
                bitmap = remap_row_addrs_tree_map_async(remapper.as_ref(), &bitmap).await?;
            }

            let row_offset = start_row.checked_add(idx).ok_or_else(|| {
                Error::internal(format!(
                    "bitmap row offset overflow: start_row={start_row}, idx={idx}"
                ))
            })?;
            let cache_key = BitmapKey::try_new(row_offset)?;
            self.index_cache
                .with_load_origin(CacheLoadOrigin::Warm)
                .insert_with_key(&cache_key, Arc::new(bitmap))
                .await;
        }

        Ok(())
    }

    /// The one remap implementation: the legacy `remap` (an in-memory
    /// mapping, borrowed as a synchronous translator) and `remap_streaming`
    /// both come here, so neither copies a map nor delegates to the other.
    async fn remap_with(
        &self,
        mapping: RowAddrTranslatorRef<'_>,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("Bitmap remap")?;
        let mut writer = new_bounded_bitmap_batch_writer(
            dest_store,
            BITMAP_LOOKUP_NAME,
            &self.value_type,
            cgroup_memory_limit_bytes(),
        )
        .await?;
        remap_index_map(self, &mut PostingRemap::new(mapping), &mut writer).await?;
        let file = writer.finish().await?;

        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BitmapIndexDetails::default())
                .unwrap(),
            // Preserve this segment's own domain rather than the latest
            // version this build can write: remapping a row-id-domain
            // segment (valid on a dataset without stable row ids, where a
            // row id already is a row address) must not silently flip it to
            // address-domain.
            index_version: bitmap_version_for_domain(self.results_are_row_addresses),
            files: vec![file],
        })
    }
}

#[async_trait]
impl ScalarIndex for BitmapIndex {
    #[instrument(name = "bitmap_search", level = "debug", skip_all)]
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let tracked_null_rows = || {
            if options.track_nulls() && !self.null_map.is_empty() {
                Some((*self.null_map).clone())
            } else {
                None
            }
        };

        fn extract_str(mut val: &ScalarValue) -> Option<&str> {
            while let ScalarValue::Dictionary(_, inner) = val {
                val = inner.as_ref();
            }
            match val {
                ScalarValue::Utf8(Some(s))
                | ScalarValue::LargeUtf8(Some(s))
                | ScalarValue::Utf8View(Some(s)) => Some(s.as_str()),
                _ => None,
            }
        }

        fn wrap_str_for_type(s: String, dt: &DataType) -> Option<ScalarValue> {
            match dt {
                DataType::Utf8 => Some(ScalarValue::Utf8(Some(s))),
                DataType::LargeUtf8 => Some(ScalarValue::LargeUtf8(Some(s))),
                DataType::Utf8View => Some(ScalarValue::Utf8View(Some(s))),
                DataType::Dictionary(k, v) => Some(ScalarValue::Dictionary(
                    k.clone(),
                    Box::new(wrap_str_for_type(s, v)?),
                )),
                _ => None,
            }
        }

        if let Some(text_query) = query.as_any().downcast_ref::<TextQuery>() {
            let offsets: Vec<usize> = match text_query {
                TextQuery::StringContains(needle) => {
                    metrics.record_comparisons(self.index_map.len());
                    self.index_map
                        .iter()
                        .filter_map(|(key, &offset)| {
                            extract_str(&key.0)
                                .filter(|s| s.contains(needle.as_str()))
                                .map(|_| offset)
                        })
                        .collect()
                }
                TextQuery::Regex(_) => {
                    return Err(Error::not_supported_source(
                        "regex queries are not supported for bitmap indexes".into(),
                    ));
                }
            };
            let result = self.load_offsets(offsets, metrics).await?;
            let selection =
                NullableRowAddrSet::new(result, tracked_null_rows().unwrap_or_default());
            return Ok(SearchResult::Exact(selection));
        }

        let query = query
            .as_any()
            .downcast_ref::<SargableQuery>()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Bitmap index requires a SargableQuery or TextQuery, got {:?}",
                    query
                ))
            })?;

        let (row_ids, null_row_ids) = match query {
            SargableQuery::Equals(val) => {
                metrics.record_comparisons(1);
                if val.is_null() {
                    let null_rows = if options.track_nulls() {
                        Some(self.load_all_rows(metrics).await?)
                    } else {
                        None
                    };
                    (RowAddrTreeMap::default(), null_rows)
                } else {
                    let key = OrderableScalarValue(val.clone());
                    let bitmap = self.load_bitmap(&key, Some(metrics)).await?;
                    ((*bitmap).clone(), tracked_null_rows())
                }
            }
            SargableQuery::Range(start, end) => {
                let offsets: Vec<_> = self
                    .entries_in_range(start.as_ref(), end.as_ref())
                    .map(|(_, offset)| offset)
                    .collect();

                metrics.record_comparisons(offsets.len());

                let result = self.load_contiguous_range(offsets, metrics).await?;

                (result, tracked_null_rows())
            }
            SargableQuery::IsIn(values) => {
                metrics.record_comparisons(values.len());

                let result = self.load_in_list(values.as_ref(), metrics).await?;
                let null_rows = if values.is_empty() {
                    None
                } else if options.track_nulls() && values.logical_null_count() > 0 {
                    // NULL in the list makes every non-matching row unknown.
                    Some(self.load_all_rows(metrics).await? - &result)
                } else {
                    tracked_null_rows()
                };
                (result, null_rows)
            }
            SargableQuery::IsNull() => {
                metrics.record_comparisons(1);
                // Querying FOR nulls - they are the TRUE result, not NULL result
                ((*self.null_map).clone(), None)
            }
            SargableQuery::FullTextSearch(_) => {
                return Err(Error::not_supported_source(
                    "full text search is not supported for bitmap indexes".into(),
                ));
            }
            SargableQuery::LikePrefix(val) => {
                if val.is_null() {
                    metrics.record_comparisons(1);
                    let null_rows = if options.track_nulls() {
                        Some(self.load_all_rows(metrics).await?)
                    } else {
                        None
                    };
                    (RowAddrTreeMap::default(), null_rows)
                } else {
                    let prefix_str = extract_str(val).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "LIKE prefix query requires a string literal, got {val:?}"
                        ))
                    })?;
                    let lower_val = wrap_str_for_type(prefix_str.to_string(), &self.value_type)
                        .ok_or_else(|| {
                            Error::invalid_input(format!(
                                "LIKE prefix query requires a string bitmap index, got {:?}",
                                self.value_type
                            ))
                        })?;
                    let lower = Bound::Included(lower_val);
                    let upper = match compute_next_prefix(prefix_str) {
                        Some(next) => Bound::Excluded(
                            wrap_str_for_type(next, &self.value_type).expect("validated string"),
                        ),
                        None => Bound::Unbounded,
                    };
                    let offsets: Vec<_> = self
                        .entries_in_range(lower.as_ref(), upper.as_ref())
                        .map(|(_, offset)| offset)
                        .collect();
                    metrics.record_comparisons(offsets.len().max(1));
                    let result = self.load_offsets(offsets, metrics).await?;
                    (result, tracked_null_rows())
                }
            }
        };

        let selection = NullableRowAddrSet::new(row_ids, null_row_ids.unwrap_or_default());
        Ok(SearchResult::Exact(selection))
    }

    fn lookup<'a>(
        &'a self,
        keys: ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        if keys.data_type() != &self.value_type {
            return Err(Error::invalid_input(format!(
                "bitmap lookup keys have type {} but the index has type {}",
                keys.data_type(),
                self.value_type
            )));
        }
        if u32::try_from(keys.len()).is_err() {
            return Err(Error::invalid_input(format!(
                "bitmap lookup takes at most {} keys per call, got {}",
                u32::MAX,
                keys.len()
            )));
        }
        metrics.record_comparisons(keys.len());

        // Group repeated keys so each bitmap is loaded once.
        let mut key_positions: BTreeMap<OrderableScalarValue, Vec<u32>> = BTreeMap::new();
        for idx in (0..keys.len()).filter(|idx| keys.is_valid(*idx)) {
            let key = OrderableScalarValue(ScalarValue::try_from_array(&keys, idx)?);
            if self.index_map.contains_key(&key) {
                key_positions.entry(key).or_default().push(idx as u32);
            }
        }

        let results_are_row_addresses = self.results_are_row_addresses();
        Ok(stream::iter(key_positions)
            .map(move |(key, positions)| async move {
                let bitmap = self.load_bitmap(&key, Some(metrics)).await?;
                if bitmap.row_addrs().is_none() {
                    return Err(Error::internal(format!(
                        "bitmap for value {key} covers whole fragments, so its rows cannot be listed"
                    )));
                }
                Ok((bitmap, positions))
            })
            .buffer_unordered(get_num_compute_intensive_cpus())
            .map_ok(move |(bitmap, positions)| {
                // A value can match many rows, and repeat many times in `keys`,
                // so its matches are built as they are consumed, in bounded
                // batches, instead of expanded all at once.
                // The rows are read lazily, so the iterator keeps the charge.
                let (bitmap, charge) = bitmap.into_parts();
                let mut rows = Arc::unwrap_or_clone(bitmap).into_addr_iter().peekable();
                let mut next_position = 0;
                stream::iter(std::iter::from_fn(move || {
                    let _charge = &charge;
                    let mut key_indices = Vec::new();
                    let mut matched_rows = Vec::new();
                    while key_indices.len() < LOOKUP_BATCH_SIZE
                        && let Some(&row) = rows.peek()
                    {
                        let taken = (positions.len() - next_position)
                            .min(LOOKUP_BATCH_SIZE - key_indices.len());
                        key_indices
                            .extend_from_slice(&positions[next_position..next_position + taken]);
                        matched_rows.extend(std::iter::repeat_n(row, taken));
                        next_position += taken;
                        if next_position == positions.len() {
                            rows.next();
                            next_position = 0;
                        }
                    }
                    (!key_indices.is_empty()).then(|| {
                        lookup_batch(results_are_row_addresses, key_indices, matched_rows)
                    })
                }))
            })
            .try_flatten()
            .boxed())
    }

    fn can_remap(&self) -> bool {
        true
    }

    /// Remap the row ids, creating a new remapped version of this index in `dest_store`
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

    /// Add the new data into the index, creating an updated version of the index in `dest_store`
    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<super::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("bitmap update")?;
        // Updating is the single-segment case of a segment merge: union this
        // index's data with `new_data` into one segment. Delegating here (rather
        // than duplicating the write) is what makes the result preserve this
        // segment's own domain instead of always writing the latest version.
        Self::merge_segments(
            &[Arc::new(self.clone())],
            new_data,
            dest_store,
            &[old_data_filter],
        )
        .await
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::only_new_data(bitmap_training_criteria(&self.value_type))
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap))
    }

    fn training_data_type(&self) -> Option<DataType> {
        Some(self.value_type.clone())
    }

    async fn is_all_null(&self) -> Result<bool> {
        Ok(self.index_map.is_empty())
    }
}

/// Contiguous key accumulator for [`BitmapBatchWriter`].
///
/// Variable-width string/binary types write directly into Arrow builders so
/// high-cardinality builds avoid per-key heap allocations and the flush-time
/// copy of `ScalarValue::iter_to_array`. Fixed-width and composite scalars stay
/// in `Vec<ScalarValue>` and charge `ScalarValue::size()` directly.
enum BitmapKeyBuffer {
    Utf8(StringBuilder),
    LargeUtf8(LargeStringBuilder),
    Utf8View(StringViewBuilder),
    Binary(BinaryBuilder),
    LargeBinary(LargeBinaryBuilder),
    BinaryView(BinaryViewBuilder),
    Generic(Vec<ScalarValue>),
}

impl BitmapKeyBuffer {
    fn new(value_type: &DataType) -> Self {
        match value_type {
            DataType::Utf8 => Self::Utf8(StringBuilder::new()),
            DataType::LargeUtf8 => Self::LargeUtf8(LargeStringBuilder::new()),
            DataType::Utf8View => Self::Utf8View(StringViewBuilder::new()),
            DataType::Binary => Self::Binary(BinaryBuilder::new()),
            DataType::LargeBinary => Self::LargeBinary(LargeBinaryBuilder::new()),
            DataType::BinaryView => Self::BinaryView(BinaryViewBuilder::new()),
            _ => Self::Generic(Vec::new()),
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Utf8(b) => b.is_empty(),
            Self::LargeUtf8(b) => b.is_empty(),
            Self::Utf8View(b) => b.is_empty(),
            Self::Binary(b) => b.is_empty(),
            Self::LargeBinary(b) => b.is_empty(),
            Self::BinaryView(b) => b.is_empty(),
            Self::Generic(v) => v.is_empty(),
        }
    }

    fn check_single_entry_fits(&self, key: &ScalarValue) -> Result<()> {
        match (self, key) {
            (Self::Utf8(_), ScalarValue::Utf8(Some(s))) if s.len() > i32::MAX as usize => {
                Err(Error::internal(format!(
                    "bitmap Utf8 key length ({} bytes) exceeds Arrow Utf8 i32 offset limit",
                    s.len()
                )))
            }
            (Self::Binary(_), ScalarValue::Binary(Some(b))) if b.len() > i32::MAX as usize => {
                Err(Error::internal(format!(
                    "bitmap Binary key length ({} bytes) exceeds Arrow Binary i32 offset limit",
                    b.len()
                )))
            }
            _ => Ok(()),
        }
    }

    fn would_overflow_i32(&self, key: &ScalarValue) -> bool {
        match (self, key) {
            (Self::Utf8(b), ScalarValue::Utf8(Some(s))) => {
                b.values_slice().len().saturating_add(s.len()) > i32::MAX as usize
            }
            (Self::Binary(b), ScalarValue::Binary(Some(v))) => {
                b.values_slice().len().saturating_add(v.len()) > i32::MAX as usize
            }
            _ => false,
        }
    }

    fn entry_bytes(&self, key: &ScalarValue) -> Result<usize> {
        match (self, key) {
            (Self::Utf8(_), ScalarValue::Utf8(opt)) => Ok(opt
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(std::mem::size_of::<i32>() + 1)),
            (Self::LargeUtf8(_), ScalarValue::LargeUtf8(opt)) => Ok(opt
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(std::mem::size_of::<i64>() + 1)),
            (Self::Utf8View(_), ScalarValue::Utf8View(opt)) => {
                let out_of_line = opt
                    .as_ref()
                    .map_or(0, |s| if s.len() > 12 { s.len() } else { 0 });
                Ok(std::mem::size_of::<u128>()
                    .saturating_add(out_of_line)
                    .saturating_add(1))
            }
            (Self::Binary(_), ScalarValue::Binary(opt)) => Ok(opt
                .as_ref()
                .map_or(0, Vec::len)
                .saturating_add(std::mem::size_of::<i32>() + 1)),
            (Self::LargeBinary(_), ScalarValue::LargeBinary(opt)) => Ok(opt
                .as_ref()
                .map_or(0, Vec::len)
                .saturating_add(std::mem::size_of::<i64>() + 1)),
            (Self::BinaryView(_), ScalarValue::BinaryView(opt)) => {
                let out_of_line = opt
                    .as_ref()
                    .map_or(0, |b| if b.len() > 12 { b.len() } else { 0 });
                Ok(std::mem::size_of::<u128>()
                    .saturating_add(out_of_line)
                    .saturating_add(1))
            }
            (Self::Generic(_), _) => Ok(key.size()),
            (_, other) => Err(Error::internal(format!(
                "bitmap writer key type mismatch: unexpected scalar value {other:?}"
            ))),
        }
    }

    fn push(&mut self, key: ScalarValue) -> Result<()> {
        const EXACT_RESERVE_THRESHOLD: usize = 1024 * 1024;
        match (self, key) {
            (Self::Utf8(b), ScalarValue::Utf8(opt)) => {
                if b.is_empty()
                    && let Some(s) = opt.as_deref()
                    && s.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = StringBuilder::with_capacity(1, s.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::LargeUtf8(b), ScalarValue::LargeUtf8(opt)) => {
                if b.is_empty()
                    && let Some(s) = opt.as_deref()
                    && s.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = LargeStringBuilder::with_capacity(1, s.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::Utf8View(b), ScalarValue::Utf8View(opt)) => b.append_option(opt.as_deref()),
            (Self::Binary(b), ScalarValue::Binary(opt)) => {
                if b.is_empty()
                    && let Some(v) = opt.as_deref()
                    && v.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = BinaryBuilder::with_capacity(1, v.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::LargeBinary(b), ScalarValue::LargeBinary(opt)) => {
                if b.is_empty()
                    && let Some(v) = opt.as_deref()
                    && v.len() >= EXACT_RESERVE_THRESHOLD
                {
                    *b = LargeBinaryBuilder::with_capacity(1, v.len());
                }
                b.append_option(opt.as_deref());
            }
            (Self::BinaryView(b), ScalarValue::BinaryView(opt)) => b.append_option(opt.as_deref()),
            (Self::Generic(v), key) => v.push(key),
            (_, other) => {
                return Err(Error::internal(format!(
                    "bitmap writer key type mismatch: unexpected scalar value {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<ArrayRef> {
        let array: ArrayRef = match self {
            Self::Utf8(b) => Arc::new(b.finish()),
            Self::LargeUtf8(b) => Arc::new(b.finish()),
            Self::Utf8View(b) => Arc::new(b.finish()),
            Self::Binary(b) => Arc::new(b.finish()),
            Self::LargeBinary(b) => Arc::new(b.finish()),
            Self::BinaryView(b) => Arc::new(b.finish()),
            Self::Generic(v) => ScalarValue::iter_to_array(std::mem::take(v))?,
        };
        Ok(array)
    }
}

/// Buffers serialized (key, bitmap) pairs into contiguous Arrow builders and
/// flushes them as record batches to the index file once they reach
/// `max_buffered_bytes`.
pub(crate) struct BitmapBatchWriter {
    file: Box<dyn super::IndexWriter>,
    keys: BitmapKeyBuffer,
    bitmaps_builder: BinaryBuilder,
    bytes: usize,
    num_bitmaps: usize,
    max_buffered_bytes: usize,
    trim_on_flush: bool,
    /// Record batches handed to `file` so far, so tests can assert the writer
    /// actually flushed rather than buffering everything.
    #[cfg(test)]
    batches_written: usize,
    /// Global-buffer keys and the buffer index each was written to. Recorded
    /// as file metadata at finish so readers can find them.
    buffer_indices: HashMap<String, String>,
}

impl BitmapBatchWriter {
    fn new(file: Box<dyn super::IndexWriter>, value_type: &DataType) -> Self {
        Self {
            file,
            keys: BitmapKeyBuffer::new(value_type),
            bitmaps_builder: BinaryBuilder::new(),
            bytes: 0,
            num_bitmaps: 0,
            max_buffered_bytes: MAX_BUFFERED_BYTES,
            trim_on_flush: false,
            #[cfg(test)]
            batches_written: 0,
            buffer_indices: HashMap::new(),
        }
    }

    pub(super) fn with_max_buffered_bytes(mut self, bytes: usize) -> Self {
        self.max_buffered_bytes = bytes.min(MAX_BUFFERED_BYTES);
        self
    }

    pub(super) fn with_trim_on_flush(mut self, trim: bool) -> Self {
        self.trim_on_flush = trim;
        self
    }

    #[cfg(test)]
    pub(crate) fn batches_written(&self) -> usize {
        self.batches_written
    }

    /// Attach a global buffer to the file, recording its index under `key` so
    /// that a reader can find it from the file metadata.
    ///
    /// Callable at any point: the underlying writer records the current offset
    /// and writes the buffer immediately, so its position relative to the data
    /// pages does not matter.
    pub(crate) async fn add_global_buffer(&mut self, key: String, data: Bytes) -> Result<()> {
        let buffer_idx = self.file.add_global_buffer(data).await?;
        self.buffer_indices.insert(key, buffer_idx.to_string());
        Ok(())
    }

    /// Serialize and buffer a single (key, bitmap) pair, flushing the current
    /// batch to disk if adding it would exceed `max_buffered_bytes` or Arrow's
    /// `i32` offset ceiling.
    ///
    /// A key whose bitmap is empty is not written at all. This is the single
    /// choke point for every write path, so it is the one rule for all of them.
    pub(crate) async fn emit(&mut self, key: ScalarValue, bitmap: &RowAddrTreeMap) -> Result<()> {
        // An old-data filter or a remap can remove every row of a key. Writing
        // that key anyway would put it back into `index_map` on load -- which is
        // built from the keys column alone and so cannot tell it from a live key
        // -- where nothing prunes it, and each later merge would re-read and
        // re-emit it. Absent and present-but-empty are query-equivalent, since
        // both match no rows. Both filter variants drop emptied fragments, so an
        // `is_empty` set really holds no rows.
        if bitmap.is_empty() {
            return Ok(());
        }
        self.emit_serialized(key, bitmap.serialized_size(), |w| bitmap.serialize_into(w))
            .await
    }

    /// Serialize and buffer a `(key, posting)` directly from a reusable
    /// [`RowAddrTreeMapBuilder`] without constructing intermediate `RoaringBitmap`
    /// containers.
    pub(crate) async fn emit_builder(
        &mut self,
        key: ScalarValue,
        builder: &mut RowAddrTreeMapBuilder,
    ) -> Result<()> {
        if builder.is_empty() {
            return Ok(());
        }
        let prepared = builder.prepare();
        self.emit_serialized(key, prepared.serialized_size(), |w| {
            prepared.serialize_into(w)
        })
        .await
    }

    async fn emit_serialized(
        &mut self,
        key: ScalarValue,
        serialized_len: usize,
        write_fn: impl FnOnce(&mut BinaryBuilder) -> Result<()>,
    ) -> Result<()> {
        if serialized_len > i32::MAX as usize {
            return Err(Error::internal(format!(
                "bitmap posting serialized size ({serialized_len} bytes) exceeds Arrow Binary i32 offset limit"
            )));
        }
        self.keys.check_single_entry_fits(&key)?;
        let key_bytes = self.keys.entry_bytes(&key)?;
        let entry_bytes = key_bytes
            .saturating_add(serialized_len)
            .saturating_add(std::mem::size_of::<i32>());

        if !self.keys.is_empty()
            && (self.bytes.saturating_add(entry_bytes) > self.max_buffered_bytes
                || self
                    .bitmaps_builder
                    .values_slice()
                    .len()
                    .saturating_add(serialized_len)
                    > i32::MAX as usize
                || self.keys.would_overflow_i32(&key))
        {
            self.flush().await?;
        }

        // Write posting bytes straight into the contiguous BinaryBuilder buffer
        // via `std::io::Write` (zero per-key Vec<u8> allocation and zero flush copy).
        write_fn(&mut self.bitmaps_builder)?;
        self.bitmaps_builder.append_value(b"");
        self.keys.push(key)?;
        self.bytes = self.bytes.saturating_add(entry_bytes);
        self.num_bitmaps += 1;
        // Flush immediately once a batch reaches the buffer threshold (e.g. an
        // oversized key larger than `max_buffered_bytes`) so its builder storage
        // is released before the next key is materialized.
        if self.bytes >= self.max_buffered_bytes {
            self.flush().await?;
        }
        Ok(())
    }

    /// Write the current batch to disk.
    async fn flush(&mut self) -> Result<()> {
        if self.keys.is_empty() {
            return Ok(());
        }
        let keys_array = self.keys.finish()?;
        let bitmaps_array = Arc::new(self.bitmaps_builder.finish()) as Arc<dyn Array>;
        let batch = BitmapIndexPlugin::get_batch_from_arrays(keys_array, bitmaps_array)?;
        self.file.write_record_batch(batch).await?;
        self.bytes = 0;
        if self.trim_on_flush {
            lance_core::memory::trim_glibc_heap();
        }
        #[cfg(test)]
        {
            self.batches_written += 1;
        }
        Ok(())
    }

    /// Flush any remaining data, write index statistics and any global-buffer
    /// indices, and finalize the file.
    pub(crate) async fn finish(mut self) -> Result<IndexFile> {
        self.flush().await?;
        let stats_json = serde_json::to_string(&BitmapStatistics {
            num_bitmaps: self.num_bitmaps,
        })
        .map_err(|e| Error::internal(format!("failed to serialize bitmap statistics: {e}")))?;
        let mut metadata = std::mem::take(&mut self.buffer_indices);
        metadata.insert(INDEX_STATS_METADATA_KEY.to_string(), stats_json);
        self.file.finish_with_metadata(metadata).await
    }
}

fn decode_posting(batch: &RecordBatch) -> Result<RowAddrTreeMap> {
    let values = batch
        .column_by_name("bitmaps")
        .and_then(|column| column.as_any().downcast_ref::<BinaryArray>())
        .ok_or_else(|| {
            Error::corrupt_file_named(BITMAP_LOOKUP_NAME, "invalid bitmap column type")
        })?;
    if values.len() != 1 || values.is_null(0) {
        return Err(Error::corrupt_file_named(
            BITMAP_LOOKUP_NAME,
            "expected one non-null bitmap",
        ));
    }
    deserialize_bitmap(values.value(0), BITMAP_LOOKUP_NAME)
}

pub(super) fn deserialize_bitmap(bitmap_bytes: &[u8], file_name: &str) -> Result<RowAddrTreeMap> {
    RowAddrTreeMap::deserialize_from(bitmap_bytes).map_err(|error| {
        Error::corrupt_file(
            Path::from(file_name),
            format!("Failed to deserialize bitmap bytes: {error}"),
        )
    })
}

pub(crate) async fn new_bitmap_batch_writer(
    index_store: &dyn IndexStore,
    file_name: &str,
    value_type: &DataType,
) -> Result<BitmapBatchWriter> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(BITMAP_LOOKUP_KEYS_COLUMN, value_type.clone(), true),
        Field::new("bitmaps", DataType::Binary, true),
    ]));
    let index_file = index_store.new_index_file(file_name, schema).await?;
    Ok(BitmapBatchWriter::new(index_file, value_type))
}

/// Create a [`BitmapBatchWriter`] whose staging buffer and underlying file
/// writer cache are tightened under constrained Linux cgroup limits.
///
/// At 2 GiB+ cgroups or on uncapped hosts (`memory_limit == None`), preserves
/// the existing 32 MiB writer buffer and 16 MiB (8 MiB × 2 columns) file
/// encoder cache unchanged.
pub(super) async fn new_bounded_bitmap_batch_writer(
    index_store: &dyn IndexStore,
    file_name: &str,
    value_type: &DataType,
    memory_limit: Option<u64>,
) -> Result<BitmapBatchWriter> {
    let bitmap_buffer = memory_limit.map(|limit| (limit / 64).max(1));
    // The lookup file has two columns with a default cache of 8 MiB each.
    let bounded_store = if let Some(bytes) = bitmap_buffer.filter(|bytes| *bytes < (16 << 20)) {
        match index_store.with_write_buffer_size(bytes) {
            Ok(store) => Some(store),
            Err(Error::NotSupported { .. }) => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let store = bounded_store.as_deref().unwrap_or(index_store);
    let mut writer = new_bitmap_batch_writer(store, file_name, value_type).await?;
    if let Some(bytes) = bitmap_buffer {
        writer = writer.with_max_buffered_bytes(usize::try_from(bytes).unwrap_or(usize::MAX));
    }
    if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
        writer = writer.with_trim_on_flush(true);
    }
    Ok(writer)
}

#[derive(Debug, Default)]
pub struct BitmapIndexPlugin;

/// Drop the rows an old posting should no longer expose -- rows whose fragment
/// was removed, or (under stable row ids) rows rewritten by an update -- keeping
/// only those `filter` still considers valid. A no-op when `filter` is `None`.
fn retain_valid<'a>(
    bitmap: Cow<'a, RowAddrTreeMap>,
    filter: Option<&super::OldIndexDataFilter>,
) -> Cow<'a, RowAddrTreeMap> {
    match filter {
        Some(filter) => {
            let mut bitmap = bitmap.into_owned();
            filter.retain_old_rows(&mut bitmap);
            Cow::Owned(bitmap)
        }
        // Passes the input through uncopied. Worth a `Cow` rather than an owned
        // parameter because the update path walks one old posting per key and
        // never has a filter, so an owned parameter deep-copied every posting in
        // the index just to hand it straight back to `emit`.
        None => bitmap,
    }
}

/// One source segment on the old side of a bitmap build, with the filter that
/// decides which of its rows survive. `None` keeps every row.
pub(crate) struct OldSegment<'a> {
    pub(crate) index: &'a BitmapIndex,
    pub(crate) filter: Option<&'a super::OldIndexDataFilter>,
}

/// The already-indexed side of a bitmap build: K source segments presented as a
/// single ascending-key stream of filtered postings.
///
/// Drives each source through its `index_map` -- a sorted `BTreeMap` rebuilt at
/// load time -- rather than through the rows of its file. Bitmap lookup files are
/// not reliably key-sorted on disk: LabelList files written before spill-based
/// builds landed are unsorted, and an update appends an old-only null row last.
/// `index_map` order can be trusted for old and new files alike, which is what
/// makes this work without an index version bump.
///
/// Sources whose file rows follow key order are streamed in one pass through
/// [`SequentialBitmapReader`]. When too many sources can pin local file
/// descriptors, those sources use bounded range reads. Unsorted files read
/// individual rows. All paths apply fragment-reuse remapping and skip the
/// index cache: every source entry is read exactly once
/// and the sources are retired right after, so caching would only evict live
/// entries. Reading raw bytes without remapping would emit addresses pointing
/// at fragments compaction has already retired.
///
/// Every source is sorted, so the smallest key any of them is currently
/// positioned on is the next key overall. A min-heap holding one entry per live
/// source finds it in `log(sources)`. Entries borrow their key from the source's
/// `index_map` rather than cloning it: seeding the heap touches every source key,
/// so cloning would cost an allocation per key per source for string keys.
///
/// The transient state is the merged bitmap for the current key plus one loaded
/// bitmap per participating source. Each source's `index_map`, decoded reader
/// batches and readahead, and the output writer stay outside it.
struct OldSegments<'a> {
    segments: Vec<OldSegment<'a>>,
    key_iters: Vec<std::collections::btree_map::Iter<'a, OrderableScalarValue, usize>>,
    heap: BinaryHeap<Reverse<(&'a OrderableScalarValue, usize, usize)>>,
    readers: Vec<MergeBitmapReader<'a>>,
    /// Source entries drained so far: one per (source, key) pair, the unit
    /// [`merge_source_entry_count`] declares up front.
    consumed: u64,
    null_taken: bool,
}

impl<'a> OldSegments<'a> {
    async fn new(segments: Vec<OldSegment<'a>>) -> Result<Self> {
        let mut key_iters: Vec<_> = segments
            .iter()
            .map(|segment| segment.index.index_map.iter())
            .collect();
        let mut heap = BinaryHeap::with_capacity(segments.len());
        let mut readers = Vec::with_capacity(segments.len());
        let bound_local_readers = segments
            .iter()
            .filter(|s| {
                !s.index.index_map.is_empty() && s.index.store.readers_may_pin_local_files()
            })
            .count()
            > MAX_OPEN_LOCAL_MERGE_SOURCES;
        for (source_idx, keys) in key_iters.iter_mut().enumerate() {
            if let Some((key, row_offset)) = keys.next() {
                heap.push(Reverse((key, source_idx, *row_offset)));
            }
            let index = segments[source_idx].index;
            let reader = if bound_local_readers && index.store.readers_may_pin_local_files() {
                MergeBitmapReader::Window {
                    window: BitmapWindow::default(),
                    rows_per_read: if index.rows_follow_key_order() {
                        MERGE_BITMAP_BATCH_ROWS as usize
                    } else {
                        1
                    },
                }
            } else if let Some(reader) = SequentialBitmapReader::open_if_sorted(index).await? {
                MergeBitmapReader::Stream(reader)
            } else {
                MergeBitmapReader::Random
            };
            readers.push(reader);
        }
        Ok(Self {
            segments,
            key_iters,
            heap,
            readers,
            consumed: 0,
            null_taken: false,
        })
    }

    fn consumed(&self) -> u64 {
        self.consumed
    }

    fn has_pending_keys(&self) -> bool {
        !self.heap.is_empty()
    }

    /// Union every source's filtered posting for the smallest pending key, if
    /// that key satisfies `predicate`. `None` when no source has a pending key or
    /// the smallest one fails the predicate; the postings stay pending then.
    ///
    /// Drains only the sources positioned on that key. A source's next key is
    /// strictly greater, so re-pushing it cannot re-enter the same key.
    async fn take_smallest_if(
        &mut self,
        predicate: impl FnOnce(&OrderableScalarValue) -> bool,
    ) -> Result<Option<(ScalarValue, RowAddrTreeMap)>> {
        let Some(Reverse((key, _, _))) = self.heap.peek().copied() else {
            return Ok(None);
        };
        if !predicate(key) {
            return Ok(None);
        }

        let mut merged = RowAddrTreeMap::default();
        while let Some(Reverse((next, source_idx, row_offset))) = self.heap.peek().copied() {
            if next != key {
                break;
            }
            self.heap.pop();
            self.consumed += 1;
            let segment = &self.segments[source_idx];
            let mut bitmap = self.readers[source_idx]
                .read(segment.index, row_offset)
                .await?;
            if let Some(filter) = segment.filter {
                filter.retain_old_rows(&mut bitmap);
            }
            merged |= &bitmap;
            if let Some((next, row_offset)) = self.key_iters[source_idx].next() {
                self.heap.push(Reverse((next, source_idx, *row_offset)));
            }
        }

        // The one clone per emitted key, because the writer takes an owned key.
        Ok(Some((key.0.clone(), merged)))
    }

    /// Union of every source's filtered null posting, or `None` once taken or if
    /// no source stores any. Nulls live in `null_map`, outside `index_map`, so
    /// they are not part of the key merge and are unioned in one step.
    fn take_null_bitmap(&mut self) -> Option<RowAddrTreeMap> {
        if self.null_taken {
            return None;
        }
        self.null_taken = true;

        let mut merged: Option<RowAddrTreeMap> = None;
        for segment in &self.segments {
            if segment.index.null_map.is_empty() {
                continue;
            }
            let nulls = retain_valid(
                Cow::Borrowed(segment.index.null_map.as_ref()),
                segment.filter,
            );
            match &mut merged {
                Some(acc) => *acc |= &*nulls,
                None => merged = Some(nulls.into_owned()),
            }
        }
        merged
    }
}

impl BitmapIndexPlugin {
    fn get_batch_from_arrays(
        keys: Arc<dyn Array>,
        binary_bitmaps: Arc<dyn Array>,
    ) -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("keys", keys.data_type().clone(), true),
            Field::new("bitmaps", binary_bitmaps.data_type().clone(), true),
        ]));

        let columns = vec![keys, binary_bitmaps];

        Ok(RecordBatch::try_new(schema, columns)?)
    }

    pub async fn train_bitmap_index(
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        crate::resources::admission::check_unscoped_index_build("bitmap build")?;
        Self::streaming_build_and_write(data, Vec::new(), index_store, BITMAP_LOOKUP_NAME).await
    }

    /// Builds and writes a bitmap index in a streaming fashion from value-sorted
    /// input. Only one new value's aggregate bitmap is held at a time instead of
    /// an aggregate map containing every value. The input pipeline, the existing
    /// segments and their cache, and the output writer retain separate memory.
    ///
    /// `old_segments` are merged with the new data via a k-way sorted merge-join
    /// (each segment's `index_map` is a `BTreeMap`, already sorted by value), so
    /// the old side holds one posting per segment for the key being unioned, plus
    /// that union, rather than all of them at once.
    async fn streaming_build_and_write(
        data_source: SendableRecordBatchStream,
        old_segments: Vec<OldSegment<'_>>,
        index_store: &dyn IndexStore,
        output_file_name: &str,
    ) -> Result<IndexFile> {
        let value_type = data_source.schema().field(0).data_type().clone();
        let mut writer = new_bounded_bitmap_batch_writer(
            index_store,
            output_file_name,
            &value_type,
            cgroup_memory_limit_bytes(),
        )
        .await?;
        // A genuine Bitmap index always trains on physical row addresses --
        // see `BITMAP_ROW_ADDR_DOMAIN_VERSION`.
        build_index_map(data_source, old_segments, &mut writer, ROW_ADDR).await?;
        writer.finish().await
    }

    /// Flush a completed value-run from the new data stream, emitting any
    /// old-only entries that sort before it and merging the old postings if the
    /// key exists on both sides. Clears `posting` on completion so its scratch
    /// buffers can be reused for the next key.
    async fn finish_run(
        key: ScalarValue,
        posting: &mut RowAddrTreeMapBuilder,
        old: &mut OldSegments<'_>,
        emitted_null: &mut bool,
        writer: &mut BitmapBatchWriter,
    ) -> Result<()> {
        let old_bitmap = if key.is_null() {
            // Null values are stored separately in each old segment's null_map.
            let old_nulls = old.take_null_bitmap();
            *emitted_null = true;
            old_nulls
        } else if old.has_pending_keys() {
            let orderable = OrderableScalarValue(key.clone());

            // Emit old-only entries that sort before this key.
            while let Some((old_key, old_bitmap)) =
                old.take_smallest_if(|old_key| *old_key < orderable).await?
            {
                writer.emit(old_key, &old_bitmap).await?;
            }

            // If the old side also has this key, merge its postings.
            old.take_smallest_if(|old_key| *old_key == orderable)
                .await?
                .map(|(_, bitmap)| bitmap)
        } else {
            None
        };

        if let Some(old_bitmap) = old_bitmap {
            let mut bitmap = old_bitmap;
            bitmap |= posting.prepare().into_tree_map()?;
            writer.emit(key, &bitmap).await
        } else {
            let res = writer.emit_builder(key, posting).await;
            posting.clear();
            res
        }
    }
}

/// The shared-directory Bitmap shard workflow has been retired.
#[deprecated(note = "build independent Bitmap segments and use commit_existing_index_segments")]
pub async fn merge_index_files(
    _storage: &Storage,
    _index_dir: &Path,
    _store: Arc<dyn IndexStore>,
    _progress: Arc<dyn IndexBuildProgress>,
) -> Result<()> {
    Err(Error::not_supported(
        "Bitmap shard files are no longer supported. Rebuild the selected fragments as \
         independent segments and publish them with commit_existing_index_segments.",
    ))
}

/// Enforce the ordering a bitmap build requires, once per value change.
///
/// A run is a maximal group of equal keys, so reopening a run for a key already
/// written loses rows silently: the old-key cursor has advanced past it on an
/// earlier, larger run, so it leaves as an old-only row and returns later
/// carrying only new rows, and `BitmapIndex::load` keys `index_map` by value
/// and keeps only the last of the two file offsets. The same holds for nulls,
/// which `load` funnels into `null_map` from the last null entry it sees.
///
/// Only the non-null keys have to ascend. Nulls are collected separately rather
/// than merge-joined by value, so a single null run is correct wherever it
/// falls, which lets a caller sort nulls first or last. `null_run_closed` says
/// whether one has already been flushed, making a second run detectable.
/// `last_non_null` is the most recent non-null key, carried across a null run,
/// so that a value reappearing on the far side of the nulls is still caught.
///
/// Both keys come from the same column, so they share a `ScalarValue` variant
/// and `OrderableScalarValue`'s `Ord` cannot panic comparing them.
fn check_run_order(
    last_non_null: Option<&ScalarValue>,
    next: &ScalarValue,
    null_run_closed: bool,
) -> Result<()> {
    if next.is_null() {
        if null_run_closed {
            return Err(Error::invalid_input(
                "bitmap index: input is not sorted by value, it has more than one run of nulls"
                    .to_string(),
            ));
        }
        return Ok(());
    }
    let Some(previous) = last_non_null else {
        return Ok(());
    };
    if OrderableScalarValue(next.clone()) <= OrderableScalarValue(previous.clone()) {
        return Err(Error::invalid_input(format!(
            "bitmap index: input must be sorted by value, but {next} follows {previous}"
        )));
    }
    Ok(())
}

/// Build a bitmap index map from value-sorted `(value, row_id)` input, emitting
/// one key at a time into `writer`.
///
/// Takes the writer rather than creating the file so that a caller needing its
/// own global buffers in the same file can reuse this. `LabelListIndex` does
/// exactly that for its `list_nulls` set.
///
/// Input must be sorted ascending by value, with nulls in a single run that may
/// lead or trail; see [`check_run_order`] for what is rejected. This function's
/// transient aggregation state is one key's bitmap at a time. Boolean input is
/// the exception: it may be unordered, and is grouped into at most three
/// bitmaps, all resident at once, before anything is written. `old_segments`
/// are merge-joined in through [`OldSegments`], loading each old bitmap on
/// demand; their already-loaded `index_map`s remain resident separately,
/// outside that state.
pub(crate) async fn build_index_map(
    mut data_source: SendableRecordBatchStream,
    old_segments: Vec<OldSegment<'_>>,
    writer: &mut BitmapBatchWriter,
    id_column: &str,
) -> Result<()> {
    let value_type = data_source.schema().field(0).data_type().clone();

    let mut old = OldSegments::new(old_segments).await?;

    // Track whether we emitted a null bitmap (old index stores nulls
    // separately in null_map, not in index_map).
    let mut emitted_null = false;

    if value_type == DataType::Boolean {
        for (key, mut posting) in group_boolean_runs(&mut data_source, id_column).await? {
            BitmapIndexPlugin::finish_run(key, &mut posting, &mut old, &mut emitted_null, writer)
                .await?;
        }
    } else {
        emit_sorted_runs(
            &mut data_source,
            id_column,
            &mut old,
            &mut emitted_null,
            writer,
        )
        .await?;
    }

    // Emit any remaining old-only entries.
    while let Some((key, bitmap)) = old.take_smallest_if(|_| true).await? {
        writer.emit(key, &bitmap).await?;
    }

    // Emit old null bitmap if we didn't already merge it with new nulls.
    if !emitted_null && let Some(null_bitmap) = old.take_null_bitmap() {
        let null_key = new_null_array(&value_type, 1);
        let null_key = ScalarValue::try_from_array(null_key.as_ref(), 0)?;
        writer.emit(null_key, &null_bitmap).await?;
    }

    Ok(())
}

/// Zero-allocation equality check between row `row` of `values` and the active
/// run's `current` scalar for null and byte-valued (including dictionary-backed
/// byte-valued) arrays. Returns `None` for non-byte types so the caller falls
/// back to `ScalarValue::try_from_array`.
fn array_value_matches_scalar(
    values: &dyn Array,
    row: usize,
    current: &ScalarValue,
) -> Option<bool> {
    let Some((leaf, leaf_row)) = dictionary_value_at(values, row) else {
        return Some(current.is_null());
    };
    if current.is_null() {
        return Some(false);
    }
    let array_bytes = BorrowedBytes::from_array(leaf, leaf_row)?;
    let scalar_bytes = BorrowedBytes::from_scalar(current)?;
    Some(array_bytes == scalar_bytes)
}

/// Scan forward from `start` while primitive values match `target` (including
/// null equality).
fn primitive_run_end<T>(values: &dyn Array, start: usize, target: Option<T::Native>) -> usize
where
    T: ArrowPrimitiveType,
    T::Native: PartialEq,
{
    let Some(arr) = values.as_primitive_opt::<T>() else {
        return start;
    };
    let len = arr.len();
    match target {
        None => {
            if arr.null_count() == 0 {
                return start;
            }
            if arr.null_count() == len {
                return len;
            }
            let mut end = start;
            while end < len && arr.is_null(end) {
                end += 1;
            }
            end
        }
        Some(target_val) => {
            let slice = arr.values();
            if arr.null_count() == 0 {
                let mut end = start;
                while end < len && slice[end] == target_val {
                    end += 1;
                }
                end
            } else {
                let mut end = start;
                while end < len && arr.is_valid(end) && slice[end] == target_val {
                    end += 1;
                }
                end
            }
        }
    }
}

/// Find the exclusive end index (`>= start`) of a contiguous run equal to
/// `current` for common integer, date, and byte/dictionary-byte arrays.
/// Returns `None` for other types so the caller falls back to per-row
/// `ScalarValue::try_from_array`.
fn same_value_run_end(values: &dyn Array, start: usize, current: &ScalarValue) -> Option<usize> {
    match current {
        ScalarValue::Int8(v) => Some(primitive_run_end::<Int8Type>(values, start, *v)),
        ScalarValue::Int16(v) => Some(primitive_run_end::<Int16Type>(values, start, *v)),
        ScalarValue::Int32(v) => Some(primitive_run_end::<Int32Type>(values, start, *v)),
        ScalarValue::Int64(v) => Some(primitive_run_end::<Int64Type>(values, start, *v)),
        ScalarValue::UInt8(v) => Some(primitive_run_end::<UInt8Type>(values, start, *v)),
        ScalarValue::UInt16(v) => Some(primitive_run_end::<UInt16Type>(values, start, *v)),
        ScalarValue::UInt32(v) => Some(primitive_run_end::<UInt32Type>(values, start, *v)),
        ScalarValue::UInt64(v) => Some(primitive_run_end::<UInt64Type>(values, start, *v)),
        ScalarValue::Date32(v) => Some(primitive_run_end::<Date32Type>(values, start, *v)),
        ScalarValue::Date64(v) => Some(primitive_run_end::<Date64Type>(values, start, *v)),
        _ => {
            let matched = array_value_matches_scalar(values, start, current)?;
            if !matched {
                return Some(start);
            }
            let mut end = start + 1;
            while end < values.len()
                && array_value_matches_scalar(values, end, current) == Some(true)
            {
                end += 1;
            }
            Some(end)
        }
    }
}

/// Emit the runs of value-sorted new data, merging each with `old`.
async fn emit_sorted_runs(
    data_source: &mut SendableRecordBatchStream,
    id_column: &str,
    old: &mut OldSegments<'_>,
    emitted_null: &mut bool,
    writer: &mut BitmapBatchWriter,
) -> Result<()> {
    // Current value being accumulated from the new data stream.
    let mut current_key: Option<ScalarValue> = None;
    let mut current_posting = RowAddrTreeMapBuilder::new();
    // The most recent non-null key, kept across a null run so the ordering check
    // still sees the whole non-null sequence.
    let mut last_non_null_key: Option<ScalarValue> = None;

    while let Some(batch) = data_source.try_next().await? {
        let values = batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?;
        let row_ids = batch.column_by_name(id_column).expect_ok()?;
        debug_assert_eq!(row_ids.data_type(), &DataType::UInt64);
        let row_id_column = row_ids.as_any().downcast_ref::<UInt64Array>().unwrap();
        let row_id_values = row_id_column.values();

        let mut i = 0;
        while i < values.len() {
            if let Some(cur) = current_key.as_ref()
                && let Some(run_end) = same_value_run_end(values.as_ref(), i, cur)
                && run_end > i
            {
                current_posting.extend_from_slice(&row_id_values[i..run_end]);
                i = run_end;
                continue;
            }

            let row_id = row_id_values[i];
            let key = ScalarValue::try_from_array(values.as_ref(), i)?;
            i += 1;

            match &current_key {
                Some(cur) if *cur == key => {
                    current_posting.push(row_id);
                }
                _ => {
                    // Value changed — flush the previous run.
                    if let Some(prev_key) = current_key.take() {
                        // When `prev_key` is non-null it is the most recent non-null key,
                        // avoiding a duplicate full-key clone on every run boundary.
                        let prev_non_null = if prev_key.is_null() {
                            last_non_null_key.as_ref()
                        } else {
                            Some(&prev_key)
                        };
                        check_run_order(prev_non_null, &key, *emitted_null)?;
                        if key.is_null() && !prev_key.is_null() {
                            last_non_null_key = Some(prev_key.clone());
                        } else if !key.is_null() {
                            last_non_null_key = None;
                        }
                        BitmapIndexPlugin::finish_run(
                            prev_key,
                            &mut current_posting,
                            old,
                            emitted_null,
                            writer,
                        )
                        .await?;
                    }
                    current_key = Some(key);
                    current_posting.push(row_id);
                }
            }
        }
    }

    // Flush the last accumulated run from new data.
    if let Some(last_key) = current_key.take() {
        BitmapIndexPlugin::finish_run(last_key, &mut current_posting, old, emitted_null, writer)
            .await?;
    }
    Ok(())
}

/// Drains `data_source` into one row set per boolean key, in index order
/// (null, false, true); input order does not matter.
async fn group_boolean_runs(
    data_source: &mut SendableRecordBatchStream,
    id_column: &str,
) -> Result<Vec<(ScalarValue, RowAddrTreeMapBuilder)>> {
    // 16,384 × 8 B = 128 KiB per slot (384 KiB total across all three slots).
    const BOOLEAN_CHUNK_CAPACITY: usize = 16_384;
    let mut groups = [
        RowAddrTreeMapBuilder::with_chunk_capacity(BOOLEAN_CHUNK_CAPACITY),
        RowAddrTreeMapBuilder::with_chunk_capacity(BOOLEAN_CHUNK_CAPACITY),
        RowAddrTreeMapBuilder::with_chunk_capacity(BOOLEAN_CHUNK_CAPACITY),
    ];
    while let Some(batch) = data_source.try_next().await? {
        let values = batch.column_by_name(VALUE_COLUMN_NAME).expect_ok()?;
        let values = values.as_boolean_opt().ok_or_else(|| {
            Error::internal(format!(
                "bitmap index: expected boolean values, got {}",
                values.data_type()
            ))
        })?;
        let row_ids = batch.column_by_name(id_column).expect_ok()?;
        let row_ids = row_ids.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
            Error::internal(format!(
                "bitmap index: expected UInt64 {id_column}, got {}",
                row_ids.data_type()
            ))
        })?;
        let row_id_values = row_ids.values();
        if values.null_count() == 0 {
            for (is_true, &row_id) in values.values().iter().zip(row_id_values.iter()) {
                groups[1 + usize::from(is_true)].push(row_id);
            }
        } else {
            for (value, &row_id) in values.iter().zip(row_id_values.iter()) {
                let slot = match value {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                };
                groups[slot].push(row_id);
            }
        }
    }
    let keys = [
        ScalarValue::Boolean(None),
        ScalarValue::Boolean(Some(false)),
        ScalarValue::Boolean(Some(true)),
    ];
    Ok(keys
        .into_iter()
        .zip(groups)
        .filter(|(_, posting)| !posting.is_empty())
        .collect())
}

/// Apply `mapping` to every row address in `index` without materializing every
/// bitmap payload at once, writing the result through `writer`.
///
/// This helper's transient aggregation state is one bitmap at a time. The
/// loaded `index_map`, index cache, mapping, and output writer remain resident
/// separately. Nulls live outside `index_map`, in `null_map`, so they are
/// remapped separately and emitted first -- a null sorts below every value.
///
/// A key whose remapped bitmap comes out empty (every one of its rows deleted)
/// is not written, the rule [`BitmapBatchWriter::emit`] applies to every path.
pub(super) async fn remap_index_map(
    index: &BitmapIndex,
    mapping: &mut PostingRemap<'_>,
    writer: &mut BitmapBatchWriter,
) -> Result<()> {
    if !index.null_map.is_empty() {
        let null_key = new_null_array(index.value_type(), 1);
        let null_key = ScalarValue::try_from_array(null_key.as_ref(), 0)?;
        writer
            .emit(null_key, &mapping.apply(&index.null_map).await?)
            .await?;
    }

    let mut reader = SequentialBitmapReader::open_if_sorted(index).await?;
    for (key, &row) in index.index_map.iter() {
        let remapped = if let Some(reader) = &mut reader {
            mapping.apply(&reader.read(row).await?).await?
        } else {
            let bitmap = index.load_bitmap_at(row, None, true).await?;
            mapping.apply(&bitmap).await?
        };
        writer.emit(key.0.clone(), &remapped).await?;
    }
    Ok(())
}

/// Share the source fragment filter across all postings, including nulls.
/// A direct map takes one visit per mapped address to build the filter. Defer
/// that cost until the postings justify it (a sparse index may never do so).
pub(super) struct PostingRemap<'a> {
    translator: RowAddrTranslatorRef<'a>,
    affected: Option<RoaringBitmap>,
    rows_before_filter: u64,
}

impl<'a> PostingRemap<'a> {
    pub(super) fn new(translator: RowAddrTranslatorRef<'a>) -> Self {
        let rows_before_filter = match translator {
            RowAddrTranslatorRef::Sync(RowAddrRemap::Direct(map)) => map.len() as u64,
            _ => 0,
        };
        Self {
            translator,
            affected: None,
            rows_before_filter,
        }
    }

    pub(super) async fn apply(&mut self, bitmap: &RowAddrTreeMap) -> Result<RowAddrTreeMap> {
        match self.translator {
            RowAddrTranslatorRef::Sync(mapping) => {
                if self.affected.is_none() {
                    self.rows_before_filter = self
                        .rows_before_filter
                        .saturating_sub(bitmap.len().unwrap_or(0));
                    if self.rows_before_filter == 0 {
                        self.affected = Some(mapping.affected_fragments());
                    }
                }
                remap_posting(bitmap, mapping, self.affected.as_ref())
            }
            RowAddrTranslatorRef::Batch(remapper) => {
                remap_row_addrs_tree_map_async(remapper, bitmap).await
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::not_supported(
                "this build does not know how to translate through this row address translator",
            )),
        }
    }
}

fn remap_posting(
    bitmap: &RowAddrTreeMap,
    mapping: &RowAddrRemap,
    affected: Option<&RoaringBitmap>,
) -> Result<RowAddrTreeMap> {
    let mut moved = RowAddrTreeMap::new();
    let mut unchanged = RowAddrTreeMap::new();
    for (&fragment, selection) in bitmap.iter() {
        let RowAddrSelection::Partial(offsets) = selection else {
            return Err(Error::invalid_input(
                "Cannot remap a bitmap posting holding a whole-fragment selection; its individual row addresses are not enumerable".to_string(),
            ));
        };
        if affected.is_some_and(|ids| !ids.contains(fragment)) {
            if !offsets.is_empty() {
                unchanged.insert_bitmap(fragment, offsets.clone());
            }
        } else {
            let base = u64::from(fragment) << 32;
            moved.extend(offsets.iter().filter_map(|offset| {
                let addr = base | u64::from(offset);
                mapping.get(addr).unwrap_or(Some(addr))
            }));
        }
    }
    // A mapped address can land in a fragment which was not a source.
    // Union (rather than replacing that fragment) preserves both sets.
    if unchanged.is_empty() {
        Ok(moved)
    } else {
        unchanged |= moved;
        Ok(unchanged)
    }
}

/// Total source entries a merge of `sources` will consume.
///
/// The exact denominator for the merge's progress: known before the merge
/// starts, at no I/O cost since every `index_map` is already loaded, and reached
/// exactly, because the merge drains each source's keys and advances every one
/// of them once. Counting entries rather than emitted keys is what makes it
/// exact -- a key held by three sources costs three loads and yields one output
/// row, and a key with no rows left after filtering yields none.
///
/// Nulls are excluded, matching how the merge treats them everywhere else: they
/// live in `null_map`, outside `index_map`, and are unioned in one step.
pub(crate) fn merge_source_entry_count<'a>(sources: impl Iterator<Item = &'a BitmapIndex>) -> u64 {
    sources.map(|s| s.index_map.len() as u64).sum()
}

/// Maximum rows per batch when streaming the bitmaps column. A bitmap can
/// be a few bytes on a high-cardinality column or large on a low-cardinality
/// one, so batches stay small; the file reader plans the underlying reads over
/// the whole range, so the batch size does not set the request count.
const MERGE_BITMAP_BATCH_ROWS: u64 = 1024;
/// Batches of a source's bitmaps a merge may decode ahead of the merge itself.
const MERGE_BITMAP_READAHEAD: u32 = 2;

// Above this many local sources, buffer decoded windows so open files do not
// grow with fan-in. Remote readers can coalesce reads across the whole file.
const MAX_OPEN_LOCAL_MERGE_SOURCES: usize = 32;

enum MergeBitmapReader<'a> {
    Stream(SequentialBitmapReader<'a>),
    Random,
    Window {
        window: BitmapWindow,
        rows_per_read: usize,
    },
}

/// Decoded bytes per batch when streaming the bitmaps column. A merge holds a
/// few batches of every source, so this stays small; it still fits thousands of
/// the short postings of a column with many values.
const BITMAP_BATCH_BYTES: u64 = 1024 * 1024;

/// Stream a range of the lookup file in batches of up to `batch_rows` rows.
///
/// A single posting can approach the i32 offset limit of a BinaryArray, so the
/// batches also end at [`BITMAP_BATCH_BYTES`]. A reader that cannot limit them
/// by size decodes one row at a time. The I/O covers the full range either way.
async fn stream_lookup_rows(
    reader: &dyn IndexReader,
    range: std::ops::Range<usize>,
    columns: &[&str],
    batch_rows: u64,
    readahead: u32,
) -> Result<Pin<Box<dyn RecordBatchStream>>> {
    let limited = if reader.guarantees_byte_splitting() {
        None
    } else {
        reader.with_batch_size_bytes(BITMAP_BATCH_BYTES)
    };
    let reader = limited.as_deref().unwrap_or(reader);
    let batch_rows = if reader.guarantees_byte_splitting() {
        batch_rows
    } else {
        1
    };
    reader
        .read_range_stream(range, Some(columns), batch_rows, readahead)
        .await
}

// Binary offsets are relative to one Arrow array. Keep the decoded batches
// separate even when their combined payload exceeds the i32 offset range.
#[derive(Default)]
struct BitmapWindow {
    range: std::ops::Range<usize>,
    batches: Vec<(usize, BinaryArray)>,
}

impl BitmapWindow {
    async fn load(reader: &dyn IndexReader, range: std::ops::Range<usize>) -> Result<Self> {
        let batch_rows = range.len() as u64;
        let mut stream =
            stream_lookup_rows(reader, range.clone(), &["bitmaps"], batch_rows, 1).await?;
        let mut batches = Vec::new();
        let mut next = range.start;
        while let Some(batch) = stream.try_next().await? {
            let values = batch
                .column_by_name("bitmaps")
                .expect_ok()?
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| Error::internal("Invalid bitmap column type".to_string()))?;
            if values.len() > range.end - next {
                return Err(Error::corrupt_file(
                    Path::from(BITMAP_LOOKUP_NAME),
                    "excess rows in bitmap range",
                ));
            }
            if !values.is_empty() {
                batches.push((next, values.clone()));
                next += values.len();
            }
        }
        if next != range.end {
            return Err(Error::corrupt_file(
                Path::from(BITMAP_LOOKUP_NAME),
                "incomplete bitmap range",
            ));
        }
        Ok(Self { range, batches })
    }

    fn bitmap(&self, row: usize) -> Result<RowAddrTreeMap> {
        let position = self.batches.partition_point(|(start, _)| *start <= row);
        let (start, batch) = &self.batches[position - 1];
        deserialize_bitmap(batch.value(row - start), BITMAP_LOOKUP_NAME)
    }
}

impl MergeBitmapReader<'_> {
    async fn read(&mut self, index: &BitmapIndex, row: usize) -> Result<RowAddrTreeMap> {
        match self {
            Self::Stream(reader) => reader.read(row).await,
            Self::Random => index.read_bitmap_at(row).await,
            Self::Window {
                window,
                rows_per_read,
            } => {
                if !window.range.contains(&row) {
                    let reader = index.store.open_index_file(BITMAP_LOOKUP_NAME).await?;
                    let first = row / *rows_per_read * *rows_per_read;
                    let end = first.saturating_add(*rows_per_read).min(reader.num_rows());
                    if row >= end {
                        return Err(Error::corrupt_file(
                            Path::from(BITMAP_LOOKUP_NAME),
                            format!("bitmap row {row} exceeds lookup file length"),
                        ));
                    }
                    *window = BitmapWindow::load(reader.as_ref(), first..end).await?;
                }
                let bitmap = window.bitmap(row)?;
                index.remap_stored_bitmap(bitmap).await
            }
        }
    }
}

/// Merges and remaps visit every key in order. Stream the bitmap column in
/// batches to avoid one range request per key. Skip any intervening null row,
/// which is handled separately. Each bitmap is used once, bypassing the cache.
struct SequentialBitmapReader<'a> {
    index: &'a BitmapIndex,
    batches: Pin<Box<dyn RecordBatchStream>>,
    batch: Option<BinaryArray>,
    /// Row offset of the first row of `batch`.
    batch_start: usize,
    /// Row offset of the first row after `batch`.
    batch_end: usize,
}

impl<'a> SequentialBitmapReader<'a> {
    async fn open_if_sorted(index: &'a BitmapIndex) -> Result<Option<Self>> {
        if index.index_map.is_empty() || !index.rows_follow_key_order() {
            return Ok(None);
        }

        let page_lookup_file = index.lazy_reader.get().await?;
        let num_rows = page_lookup_file.num_rows();
        let batches = stream_lookup_rows(
            page_lookup_file.as_ref(),
            0..num_rows,
            &["bitmaps"],
            MERGE_BITMAP_BATCH_ROWS,
            MERGE_BITMAP_READAHEAD,
        )
        .await?;
        Ok(Some(Self {
            index,
            batches,
            batch: None,
            batch_start: 0,
            batch_end: 0,
        }))
    }

    /// Read the bitmap stored at `row_offset`. Offsets must be requested in
    /// increasing order.
    async fn read(&mut self, row_offset: usize) -> Result<RowAddrTreeMap> {
        if row_offset < self.batch_start {
            return Err(Error::internal(format!(
                "sequential bitmap read went backwards: row {row_offset} requested after the \
                 reader passed row {}",
                self.batch_start
            )));
        }
        while row_offset >= self.batch_end {
            let Some(batch) = self.batches.try_next().await? else {
                return Err(Error::corrupt_file(
                    Path::from(BITMAP_LOOKUP_NAME),
                    format!(
                        "bitmap lookup file ended at row {} before row {row_offset}",
                        self.batch_end
                    ),
                ));
            };
            let bitmaps = batch
                .column_by_name("bitmaps")
                .expect_ok()?
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| Error::internal("Invalid bitmap column type".to_string()))?
                .clone();
            self.batch_start = self.batch_end;
            self.batch_end += bitmaps.len();
            self.batch = Some(bitmaps);
        }
        let Some(bitmaps) = self.batch.as_ref() else {
            return Err(Error::internal(format!(
                "no bitmap batch loaded for row {row_offset}"
            )));
        };
        let bitmap = deserialize_bitmap(
            bitmaps.value(row_offset - self.batch_start),
            BITMAP_LOOKUP_NAME,
        )?;
        self.index.remap_stored_bitmap(bitmap).await
    }
}

/// Merge loaded bitmap indexes into `writer` without materializing all source
/// bitmap payloads at once, applying each source's old-data filter.
/// See [`OldSegments`] for the merge itself.
///
/// Null keys live outside `index_map`, in each source's `null_map`, so they are
/// unioned separately and emitted first -- a null sorts below every value.
///
/// `progress` reports source entries consumed, against the total from
/// [`merge_source_entry_count`]. Not segments: the merge is key-driven and
/// touches every source on every key, so no source is ever "done" to report.
/// Not emitted keys either: those have no denominator that can be known up front
/// or reached exactly. Entries have both, and are the unit the merge's cost is
/// actually in, since it loads one bitmap per entry.
///
/// A key whose merged bitmap comes out empty (every one of its rows retired by
/// its source filters) is not written, the rule [`BitmapBatchWriter::emit`]
/// applies to every path.
pub(crate) async fn merge_index_maps(
    sources: Vec<OldSegment<'_>>,
    writer: &mut BitmapBatchWriter,
    progress: Option<(&dyn IndexBuildProgress, &str)>,
) -> Result<()> {
    let Some(first) = sources.first() else {
        return Err(Error::invalid_input(
            "Bitmap index merge requires at least one source index".to_string(),
        ));
    };
    let value_type = first.index.value_type().clone();
    let entry_count = merge_source_entry_count(sources.iter().map(|source| source.index));
    let mut old = OldSegments::new(sources).await?;

    if let Some(merged_nulls) = old.take_null_bitmap() {
        let null_key = new_null_array(&value_type, 1);
        let null_key = ScalarValue::try_from_array(null_key.as_ref(), 0)?;
        writer.emit(null_key, &merged_nulls).await?;
    }

    // Cap reporting at roughly a hundred times across the merge. `stage_progress`
    // is `#[async_trait]`, so every call boxes a future, and a real reporter does
    // more: the Python one allocates and sends, the Java one makes a JNI upcall.
    // One per key is millions of those on a high-cardinality column. Scaling the
    // interval to the total rather than fixing it means a merge of fewer than a
    // hundred keys still reports every key, which costs nothing at that size.
    let report_every = (entry_count / 100).max(1);
    let mut last_reported = 0u64;

    while let Some((key, merged)) = old.take_smallest_if(|_| true).await? {
        writer.emit(key, &merged).await?;

        // Counted whether or not `emit` wrote the key: one the filter emptied
        // still consumed its source entries, and skipping it would stall the
        // count.
        let consumed = old.consumed();
        if consumed - last_reported >= report_every
            && let Some((progress, stage)) = progress
        {
            last_reported = consumed;
            progress.stage_progress(stage, consumed).await?;
        }
    }

    // Always reported, so the declared total is reached exactly whatever the
    // throttle above skipped -- including when there were no keys at all (every
    // list null or empty), where the loop never runs.
    if let Some((progress, stage)) = progress {
        progress.stage_progress(stage, old.consumed()).await?;
    }

    Ok(())
}

/// Merge bitmap segments with no new data and no old-data filters.
///
/// Forwards to [`BitmapIndex::merge_segments`], which is the replacement: it
/// also takes a new-data stream and one filter per source segment. Kept with
/// its original signature and progress stages; progress for the merge stage is
/// reported once, at completion, rather than as entries are consumed.
#[deprecated(note = "use BitmapIndex::merge_segments")]
pub async fn merge_bitmap_indices(
    source_indices: &[Arc<BitmapIndex>],
    dest_store: &dyn IndexStore,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<CreatedIndex> {
    crate::resources::admission::check_unscoped_index_build("bitmap segment merge")?;
    let Some(first) = source_indices.first() else {
        return Err(Error::invalid_input(
            "Bitmap segment merge requires at least one source segment".to_string(),
        ));
    };
    let entry_count = merge_source_entry_count(source_indices.iter().map(Arc::as_ref));
    progress
        .stage_start("merge_bitmap_segments", Some(entry_count), "entries")
        .await?;

    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, first.value_type().clone(), true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let no_new_data: SendableRecordBatchStream =
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::empty()));
    let no_filters = vec![None; source_indices.len()];
    let created_index =
        BitmapIndex::merge_segments(source_indices, no_new_data, dest_store, &no_filters).await?;

    progress
        .stage_progress("merge_bitmap_segments", entry_count)
        .await?;
    progress.stage_complete("merge_bitmap_segments").await?;
    progress
        .stage_start("write_bitmap_index", Some(1), "files")
        .await?;
    progress.stage_progress("write_bitmap_index", 1).await?;
    progress.stage_complete("write_bitmap_index").await?;

    Ok(created_index)
}

#[async_trait]
impl BasicTrainer for BitmapIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        if field.data_type().is_nested() {
            return Err(Error::invalid_input_source(
                "A bitmap index can only be created on a non-nested field.".into(),
            ));
        }
        let params = if params.is_empty() {
            BitmapParameters::default()
        } else {
            serde_json::from_str::<BitmapParameters>(params)?
        };
        if let Some(shard_id) = params.shard_id {
            return Err(Error::invalid_input(format!(
                "Bitmap shard_id={shard_id} is no longer supported. Omit shard_id when building \
                 independent index segments"
            )));
        }
        Ok(Box::new(DefaultTrainingRequest::new(
            bitmap_training_criteria(field.data_type()),
        )))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        _request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("bitmap trainer")?;
        let data = stage_until_first_batch(progress.as_ref(), "sort_values", data).await?;
        progress
            .stage_start("write_bitmap_index", None, "files")
            .await?;
        let file = Self::train_bitmap_index(data, index_store).await?;
        progress.stage_complete("write_bitmap_index").await?;
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&pbold::BitmapIndexDetails::default())
                .unwrap(),
            index_version: BITMAP_INDEX_VERSION,
            files: vec![file],
        })
    }
}

#[async_trait]
impl ScalarIndexPlugin for BitmapIndexPlugin {
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Bitmap"
    }

    fn provides_exact_answer(&self) -> bool {
        true
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        BITMAP_INDEX_VERSION
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        // Bitmap indexes keep their full distinct-value dictionary in memory, so
        // they can answer prefix (`LIKE 'p%'`, `starts_with`) and substring
        // (`contains`, literal `LIKE '%s%'`) queries directly against `index_map`
        // without false positives.
        Some(Box::new(
            SargableQueryParser::new(index_name, self.name().to_string(), false)
                .with_string_contains(),
        ))
    }

    fn query_domain_recovery_support(&self, _index_details: &prost_types::Any) -> Option<bool> {
        Some(true)
    }

    async fn recover_query_domain(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
        _index_version: u32,
        index_store: Arc<dyn IndexStore>,
    ) -> Result<Option<(Box<dyn ScalarQueryParser>, QueryDomain)>> {
        // The value type is in the lookup file's schema, so answering costs one
        // file open and no row reads.
        let lookup = index_store.open_index_file(BITMAP_LOOKUP_NAME).await?;
        let schema = lookup.schema();
        let Some(field) = schema.fields.first() else {
            return Ok(None);
        };
        if field.name != BITMAP_LOOKUP_KEYS_COLUMN {
            return Ok(None);
        }
        let Some(parser) = self.new_query_parser(index_name, index_details) else {
            return Ok(None);
        };
        Ok(Some((
            parser,
            QueryDomain {
                data_type: field.data_type(),
                identity: None,
            },
        )))
    }

    /// Load an index from storage
    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let results_are_row_addresses = index_version >= BITMAP_ROW_ADDR_DOMAIN_VERSION;
        Ok(BitmapIndex::load(
            index_store,
            frag_reuse_index,
            cache,
            results_are_row_addresses,
        )
        .await? as Arc<dyn ScalarIndex>)
    }

    fn supports_batch_row_id_remapping(&self) -> bool {
        true
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(BITMAP_ROW_ADDR_DOMAIN_VERSION)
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
        let results_are_row_addresses = index_version >= BITMAP_ROW_ADDR_DOMAIN_VERSION;
        Ok(BitmapIndex::load_with_remapping(
            index_store,
            remapping,
            cache,
            results_are_row_addresses,
        )
        .await?)
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&BitmapIndexStateKey).await else {
            return Ok(None);
        };
        let index = state.to_bitmap_index(index_store, cache, frag_reuse_index)?;
        Ok(Some(index as Arc<dyn ScalarIndex>))
    }

    async fn put_in_cache(
        &self,
        _index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        let state = BitmapIndexState::from_scalar_index(index.as_ref())?;
        cache
            .insert_with_key(&BitmapIndexStateKey, Arc::new(state))
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        single_flight_open(
            cache,
            BitmapIndexStateKey,
            load,
            BitmapIndexState::from_scalar_index,
            move |state| {
                Ok(state.to_bitmap_index(index_store, cache, frag_reuse_index)?
                    as Arc<dyn ScalarIndex>)
            },
        )
        .await
    }

    async fn load_statistics(
        &self,
        index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
    ) -> Result<Option<serde_json::Value>> {
        let reader = index_store.open_index_file(BITMAP_LOOKUP_NAME).await?;
        if let Some(value) = reader.schema().metadata.get(INDEX_STATS_METADATA_KEY) {
            let stats = serde_json::from_str(value).map_err(|e| {
                Error::internal(format!("failed to parse bitmap statistics metadata: {e}"))
            })?;
            Ok(Some(stats))
        } else {
            Ok(None)
        }
    }
}

/// Fixtures shared by the tests of every module that writes this file format.
#[cfg(test)]
pub(crate) mod test_util {
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, BinaryArray, Int32Array, RecordBatch, builder::BinaryBuilder,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_encoding::constants::{
        COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
    };
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Storage;
    use lance_select::RowAddrTreeMap;

    use super::{BITMAP_LOOKUP_KEYS_COLUMN, BITMAP_LOOKUP_NAME, BitmapIndex};
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::{IndexReader, IndexStore};

    /// A local index store in a fresh temporary directory. The directory is
    /// returned because dropping it deletes the store.
    pub fn index_store() -> (TempObjDir, Arc<dyn IndexStore>) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        (tmpdir, store)
    }

    pub async fn set_posting_reader(index: &BitmapIndex, reader: Arc<dyn IndexReader>) {
        *index.lazy_reader.index_reader.lock().await = Some(super::OpenedIndexFile::Other(reader));
    }

    pub async fn full_zip_posting_store(
        keys: ArrayRef,
        bitmaps: &[RowAddrTreeMap],
    ) -> (TempObjDir, Arc<LanceIndexStore>) {
        full_zip_posting_pages(keys, bitmaps, bitmaps.len()).await
    }

    /// Like [`full_zip_posting_store`], with `rows_per_page` postings a page.
    pub async fn full_zip_posting_pages(
        keys: ArrayRef,
        bitmaps: &[RowAddrTreeMap],
        rows_per_page: usize,
    ) -> (TempObjDir, Arc<LanceIndexStore>) {
        let directory = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            directory.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new(BITMAP_LOOKUP_KEYS_COLUMN, keys.data_type().clone(), true),
            Field::new("bitmaps", DataType::Binary, true).with_metadata(
                [
                    (
                        STRUCTURAL_ENCODING_META_KEY.into(),
                        STRUCTURAL_ENCODING_FULLZIP.into(),
                    ),
                    (COMPRESSION_META_KEY.into(), "none".into()),
                ]
                .into(),
            ),
        ]));
        let mut postings = BinaryBuilder::new();
        for bitmap in bitmaps {
            bitmap.serialize_into(&mut postings).unwrap();
            postings.append_value(b"");
        }
        let batch =
            RecordBatch::try_new(schema.clone(), vec![keys, Arc::new(postings.finish())]).unwrap();
        // The writer flushes a page as soon as a batch exceeds its buffer.
        let mut writer = store
            .with_write_buffer_size(1)
            .unwrap()
            .new_index_file(BITMAP_LOOKUP_NAME, schema)
            .await
            .unwrap();
        for start in (0..batch.num_rows()).step_by(rows_per_page) {
            let rows = rows_per_page.min(batch.num_rows() - start);
            writer
                .write_record_batch(batch.slice(start, rows))
                .await
                .unwrap();
        }
        writer.finish().await.unwrap();
        (directory, store)
    }

    /// A row in all of [`four_page_postings`].
    pub const SHARED_ROW: u64 = 1 << 40;

    /// 150 postings in pages of 40. An ordinary page fits the 1 MiB unit of a
    /// 16 MiB read budget, but two of them don't, and one posting makes the
    /// third page too large for it.
    pub async fn four_page_postings() -> (TempObjDir, Arc<LanceIndexStore>, Vec<RowAddrTreeMap>) {
        let postings: Vec<_> = (0..150u64)
            .map(|key| {
                let fragments = if key == 100 { 64 } else { 1 };
                let rows = (0..fragments).flat_map(|fragment| {
                    (0..4000).map(move |row| (fragment << 32) + 150 * row + key)
                });
                RowAddrTreeMap::from_iter(rows.chain([SHARED_ROW]))
            })
            .collect();
        let keys = Arc::new(Int32Array::from_iter_values(0..150));
        let (directory, store) = full_zip_posting_pages(keys, &postings, 40).await;
        (directory, store, postings)
    }

    /// Every `(key, bitmap)` row of a bitmap-shaped index file, in file order.
    ///
    /// File order matters to callers: a fresh build emits the null key first (its
    /// input is nulls-first sorted) then keys ascending, while indexes written
    /// before spill-based builds are in arbitrary order, and some tests assert on
    /// which of the two they are looking at.
    ///
    /// An update is the one exception: if the existing index has a null posting
    /// and the new data contributes none, `build_index_map` appends that null key
    /// last, after the ascending old-only tail. `BitmapIndex::load` finds the null
    /// row by scanning.
    pub async fn read_key_bitmaps(
        store: &dyn IndexStore,
        file_name: &str,
    ) -> Vec<(Option<String>, RowAddrTreeMap)> {
        let reader = store.open_index_file(file_name).await.unwrap();
        let total = reader.num_rows();
        if total == 0 {
            return Vec::new();
        }
        let batch = reader.read_range(0..total, None).await.unwrap();
        let bitmaps = batch
            .column(1)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        (0..batch.num_rows())
            .map(|idx| {
                let key = match ScalarValue::try_from_array(batch.column(0), idx).unwrap() {
                    ScalarValue::Utf8(value) => value,
                    other => panic!("unexpected key type {other:?}"),
                };
                let bitmap = RowAddrTreeMap::deserialize_from(bitmaps.value(idx)).unwrap();
                (key, bitmap)
            })
            .collect()
    }

    /// A bitmap's row addresses, ascending. Empty for a bitmap with no
    /// enumerable addresses.
    pub fn row_addrs(bitmap: &RowAddrTreeMap) -> Vec<u64> {
        bitmap
            .row_addrs()
            .map(|iter| iter.map(u64::from).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::LocalMetricsCollector;
    use crate::scalar::OldIndexDataFilter;
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::lookup_test_util::{CompactedToFragmentOne, lookup_pairs};
    use arrow_array::{
        BooleanArray, Int32Array, RecordBatch, StringArray, UInt64Array, new_empty_array,
        new_null_array, record_batch,
    };
    use arrow_schema::{DataType, Field, Schema};
    use std::collections::HashSet;

    /// Sort a (value, row_id) RecordBatch by the value column so that unit tests
    /// match the ordering the production scanner applies via TrainingOrdering::Values.
    fn sort_batch_by_value(batch: &RecordBatch) -> RecordBatch {
        use arrow::compute::SortOptions;
        let values = batch.column(0);
        let row_ids = batch.column(1);
        let options = SortOptions {
            descending: false,
            nulls_first: true,
        };
        let indices = arrow::compute::sort_to_indices(values, Some(options), None).unwrap();
        let sorted_values = arrow::compute::take(values.as_ref(), &indices, None).unwrap();
        let sorted_row_ids = arrow::compute::take(row_ids.as_ref(), &indices, None).unwrap();
        RecordBatch::try_new(batch.schema(), vec![sorted_values, sorted_row_ids]).unwrap()
    }
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use lance_core::utils::{address::RowAddress, tempfile::TempObjDir};
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Storage;
    use lance_select::RowSetOps;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use rstest::rstest;

    #[rstest]
    #[case::utf8_view(ScalarValue::Utf8(Some("é".into())), ScalarValue::Utf8View(Some("é".into())))]
    #[case::large_binary(ScalarValue::Binary(Some(vec![0, 255])), ScalarValue::LargeBinary(Some(vec![0, 255])))]
    #[case::fixed_size_binary(ScalarValue::FixedSizeBinary(2, Some(vec![0, 255])), ScalarValue::FixedSizeBinary(2, Some(vec![0, 255])))]
    #[case::dictionary(
        ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::from("dictionary value"))
        ),
        ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::from("dictionary value"))
        )
    )]
    fn borrowed_in_list_key_matches_stored_key(
        #[case] stored: ScalarValue,
        #[case] probe: ScalarValue,
    ) {
        let index_map = BTreeMap::from([(OrderableScalarValue(stored), 7_usize)]);
        let array = probe.to_array_of_size(2).unwrap().slice(1, 1);
        assert_eq!(
            in_list_offset(&index_map, array.as_ref(), 0).unwrap(),
            Some(7)
        );
    }

    #[test]
    fn numeric_dictionary_in_list_uses_dictionary_values() {
        let index_map = [-7_i64, 11, 42]
            .into_iter()
            .enumerate()
            .map(|(offset, v)| {
                let key = ScalarValue::Dictionary(Box::new(DataType::Int8), Box::new(v.into()));
                (OrderableScalarValue(key), offset)
            })
            .collect();
        let keys = Int32Array::from(vec![Some(2), Some(3), Some(0), None, Some(1)]);
        let values = arrow_array::Int64Array::from(vec![Some(-7), None, Some(42), Some(9)]);
        let probes = arrow_array::DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            keys,
            Arc::new(values),
        )
        .unwrap();

        let offsets = (0..probes.len())
            .map(|row| in_list_offset(&index_map, &probes, row))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(offsets, vec![Some(2), None, Some(0), None, None]);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn test_legacy_bitmap_merge_returns_segment_guidance() {
        let dir = TempObjDir::default();
        let storage = Arc::new(Storage::local());
        let store = Arc::new(LanceIndexStore::new(
            storage.clone(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        storage.io_stats_incremental();
        let err = merge_index_files(&storage, &dir, store, crate::progress::noop_progress())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("commit_existing_index_segments"));
        let io = storage.io_stats_incremental();
        assert_eq!((io.read_iops, io.write_iops), (0, 0));
    }

    /// `calculate_included_frags` reports that coverage cannot be rebuilt from
    /// the index files rather than panicking (it was `unimplemented!()`): the
    /// index keys its rows by row id, which does not identify a fragment once
    /// stable row ids are enabled. `migrate_indices` relies on this error to
    /// keep the authoritative fragment bitmap recorded in the index metadata.
    #[tokio::test]
    async fn test_bitmap_calculate_included_frags_is_unsupported() {
        use arrow_array::UInt32Array;
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let values = vec![Some(1u32), Some(2u32), None];
        let row_addrs: Vec<u64> = vec![
            RowAddress::new_from_parts(1, 0).into(),
            RowAddress::new_from_parts(2, 0).into(),
            RowAddress::new_from_parts(3, 0).into(),
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::UInt32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(values)),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap();
        let batch = sort_batch_by_value(&batch);
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let err = index.calculate_included_frags().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("do not recalculate fragment coverage from their files"),
            "bitmap coverage recovery must be not_supported, got: {err}"
        );
    }

    fn assert_state_roundtrips(state: &BitmapIndexState) {
        let mut buf = Vec::new();
        state
            .serialize(&mut CacheEntryWriter::new(&mut buf))
            .unwrap();
        let data = bytes::Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, BitmapIndexState::CURRENT_VERSION);
        let restored = BitmapIndexState::deserialize(&mut reader).unwrap();
        assert_eq!(restored.index_map, state.index_map);
        assert_eq!(&*restored.null_map, &*state.null_map);
        assert_eq!(restored.value_type, state.value_type);
        assert_eq!(
            restored.results_are_row_addresses,
            state.results_are_row_addresses
        );
    }

    fn utf8_state(num_keys: usize, key_len: usize) -> BitmapIndexState {
        let index_map = (0..num_keys)
            .map(|i| {
                let mut key = format!("{i:08}");
                key.extend(std::iter::repeat_n('x', key_len.saturating_sub(key.len())));
                (OrderableScalarValue(ScalarValue::Utf8(Some(key))), i)
            })
            .collect();
        BitmapIndexState::new_for_test(index_map, RowAddrTreeMap::new(), DataType::Utf8)
    }

    #[test]
    fn test_bitmap_index_state_codec_roundtrip() {
        // Non-empty state with a few keys and a populated null map.
        let mut index_map = BTreeMap::new();
        index_map.insert(OrderableScalarValue(ScalarValue::Int32(Some(1))), 0);
        index_map.insert(OrderableScalarValue(ScalarValue::Int32(Some(7))), 1);
        index_map.insert(OrderableScalarValue(ScalarValue::Int32(Some(42))), 2);
        let mut null_map = RowAddrTreeMap::new();
        null_map.insert(RowAddress::new_from_parts(0, 3).into());
        null_map.insert(RowAddress::new_from_parts(0, 5).into());
        // Row-address-domain state.
        assert_state_roundtrips(&BitmapIndexState {
            null_map: Arc::new(null_map),
            value_type: DataType::Int32,
            index_map: Arc::new(index_map),
            results_are_row_addresses: true,
        });

        // Empty, row-id-domain state: no keys, empty null map. Schema still
        // carries the type.
        assert_state_roundtrips(&BitmapIndexState::new_for_test(
            BTreeMap::new(),
            RowAddrTreeMap::new(),
            DataType::Utf8,
        ));

        // Keys spanning several serialized batches.
        let state = utf8_state(100, 1024);
        assert_eq!(
            state
                .lookup_batches(MAX_STATE_LOOKUP_BATCH_BYTES)
                .unwrap()
                .len(),
            1
        );
        assert!(state.lookup_batches(16 * 1024).unwrap().len() > 1);
        assert_state_roundtrips(&state);
    }

    /// Lookup batches must split by key bytes and keep global key order, so
    /// no single `Utf8` array has to hold every key.
    #[test]
    fn test_bitmap_index_state_lookup_batches_are_bounded() {
        const KEY_LEN: usize = 1024;
        const MAX_BATCH_BYTES: usize = 8 * KEY_LEN;
        let state = utf8_state(100, KEY_LEN);

        let batches = state.lookup_batches(MAX_BATCH_BYTES).unwrap();
        assert!(batches.len() > 1, "expected several lookup batches");
        let mut restored = BTreeMap::new();
        let mut previous_key: Option<String> = None;
        for batch in &batches {
            let keys = arrow::array::AsArray::as_string::<i32>(batch.column(0));
            assert!(keys.value_data().len() <= MAX_BATCH_BYTES);
            for key in keys.iter().flatten() {
                if let Some(previous_key) = &previous_key {
                    assert!(previous_key.as_str() < key, "lookup batches out of order");
                }
                previous_key = Some(key.to_string());
            }
            parse_lookup_batch(batch, &mut restored).unwrap();
        }
        assert_eq!(&restored, state.index_map());
    }

    /// Version-1 entries wrote the whole lookup as one IPC batch. They must
    /// still decode after the switch to multi-batch sections.
    #[test]
    fn test_bitmap_index_state_reads_version_1_entries() {
        let state = utf8_state(10, 16);
        let schema = Arc::new(Schema::new(vec![
            Field::new("keys", DataType::Utf8, true),
            Field::new("offsets", DataType::UInt64, false),
        ]));
        let lookup_batch = BitmapIndexState::lookup_batch(
            schema,
            state.index_map.keys().map(|k| k.0.clone()).collect(),
            state.index_map.values().map(|v| *v as u64).collect(),
        )
        .unwrap();

        let mut buf = Vec::new();
        let mut writer = CacheEntryWriter::new(&mut buf);
        let mut null_bytes = Vec::new();
        state.null_map.serialize_into(&mut null_bytes).unwrap();
        writer.write_raw(&null_bytes).unwrap();
        writer.write_ipc(&lookup_batch).unwrap();

        let data = bytes::Bytes::from(buf);
        let mut reader = CacheEntryReader::new(&data, 0, 1);
        let restored = BitmapIndexState::deserialize(&mut reader).unwrap();
        assert_eq!(restored.index_map, state.index_map);
        assert_eq!(restored.value_type, DataType::Utf8);
    }

    #[tokio::test]
    async fn test_bitmap_cache_key_uses_row_offset_identity() {
        let cache = LanceCache::with_capacity(1024);
        let first = BitmapKey::try_new(3).unwrap();
        let second = BitmapKey::try_new(4).unwrap();

        cache
            .insert_with_key(&first, Arc::new(RowAddrTreeMap::default()))
            .await;

        assert!(cache.get_with_key(&second).await.is_none());
    }

    /// A row set loaded for a search or a lookup keeps its read charge while
    /// held, unless the cache keeps it in RAM.
    #[tokio::test]
    async fn test_loaded_row_set_keeps_its_charge_while_held() {
        use crate::scalar::budget_test_util::{
            assert_charge_while_held, budgeted, ram_and_below_ram_caches,
        };
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["blue", "red", "red"])),
                Arc::new(UInt64Array::from(vec![1u64, 0, 2])),
            ],
        )
        .unwrap();
        let stream = stream::once(async move { Ok(batch) });
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(schema, stream)),
            store.as_ref(),
        )
        .await
        .unwrap();

        let red = OrderableScalarValue(ScalarValue::Utf8(Some("red".to_string())));
        for (cache, kept_in_ram) in ram_and_below_ram_caches() {
            let index = BitmapIndex::load(store.clone(), None, &cache, true)
                .await
                .unwrap();
            let (budget, metrics) = budgeted();
            let rows = index.load_bitmap(&red, Some(&metrics)).await.unwrap();
            assert_eq!(rows.len(), Some(2));
            assert_charge_while_held(&budget, kept_in_ram);
            drop(rows);
            assert_eq!(budget.reserved_bytes(), 0);

            // A lookup lists the rows as it is read, so it keeps the charge
            // until it is dropped.
            let (budget, metrics) = budgeted();
            let keys: ArrayRef = Arc::new(StringArray::from(vec!["blue"]));
            let mut lookup = index.lookup(keys, &metrics).unwrap();
            let batch = futures::TryStreamExt::try_next(&mut lookup)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(batch.num_rows(), 1);
            assert_charge_while_held(&budget, kept_in_ram);
            drop(lookup);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn test_bitmap_lazy_loading_and_cache() {
        // Create a temporary directory for the index
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create test data with low cardinality column
        let colors = vec![
            "red", "blue", "green", "red", "yellow", "blue", "red", "green", "blue", "yellow",
            "red", "red", "blue", "green", "yellow",
        ];

        let row_ids = (0u64..15u64).collect::<Vec<_>>();

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(colors.clone())),
                Arc::new(UInt64Array::from(row_ids.clone())),
            ],
        )
        .unwrap();

        let batch = sort_batch_by_value(&batch);
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));

        // Train and write the bitmap index
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        // Create a cache with limited capacity
        let cache = LanceCache::with_capacity(1024 * 1024); // 1MB cache

        // Load the index (should only load metadata, not bitmaps)
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        assert_eq!(index.index_map.len(), 4); // 4 non-null unique values (red, blue, green, yellow)
        assert!(index.null_map.is_empty()); // No nulls in test data

        // Test 1: Search for "red"
        let query = SargableQuery::Equals(ScalarValue::Utf8(Some("red".to_string())));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        // Verify results
        let expected_red_rows = vec![0u64, 3, 6, 10, 11];
        if let SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|id| id.into())
                .collect();
            actual.sort();
            assert_eq!(actual, expected_red_rows);
        } else {
            panic!("Expected exact search result");
        }

        // Test 2: Search for "red" again - should hit cache
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        if let SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|id| id.into())
                .collect();
            actual.sort();
            assert_eq!(actual, expected_red_rows);
        }

        // Test 3: Range query
        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Utf8(Some("blue".to_string()))),
            std::ops::Bound::Included(ScalarValue::Utf8(Some("green".to_string()))),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        let expected_range_rows = vec![1u64, 2, 5, 7, 8, 12, 13];
        if let SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|id| id.into())
                .collect();
            actual.sort();
            assert_eq!(actual, expected_range_rows);
        }

        // Test 3b: Inverted range query should return empty result
        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Utf8(Some("green".to_string()))),
            std::ops::Bound::Included(ScalarValue::Utf8(Some("blue".to_string()))),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        if let SearchResult::Exact(row_ids) = result {
            assert!(row_ids.true_rows().is_empty());
        } else {
            panic!("Expected exact search result");
        }

        // Test 4: IsIn query
        let query = SargableQuery::IsIn(Arc::new(arrow_array::StringArray::from(vec![
            "red", "yellow",
        ])));
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        let expected_in_rows = vec![0u64, 3, 4, 6, 9, 10, 11, 14];
        if let SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|id| id.into())
                .collect();
            actual.sort();
            assert_eq!(actual, expected_in_rows);
        }
    }

    #[test]
    fn test_bitmap_in_plans_the_full_miss_layout() {
        let window = |rows| BinaryReadWindow { rows, bytes: 0 };
        let whole = [window(0..10_000)];
        let wins = |misses: &[usize], parallelism| in_list_batches_win(misses, &whole, parallelism);
        assert!(!wins(&(0..7).collect::<Vec<_>>(), 1));
        let exact_threshold = (0..8).collect::<Vec<_>>();
        assert!(wins(&exact_threshold, 2));
        assert!(!wins(&exact_threshold, 4)); // tie
        assert!(!wins(&[], 8));
        let scattered = (0..1024).step_by(2).collect::<Vec<_>>();
        assert!(!wins(&scattered, 1));

        let every_ninth_hit = (0..72).filter(|row| row % 9 != 0).collect::<Vec<_>>();
        assert!(wins(&every_ninth_hit, 2));
        assert!(!wins(&every_ninth_hit, 8));
        assert!(!wins(&every_ninth_hit, 16));

        // There are both short and eligible runs, and the last run crosses
        // the reader's chunk limit. Only actual physical neighbors can batch.
        let mixed = (0..7)
            .chain(20..28)
            .chain(40..40 + RANGE_READ_ROWS + 8)
            .collect::<Vec<_>>();
        let chunks = |windows: &[BinaryReadWindow]| {
            posting_run_chunks(&mixed, windows)
                .map(|(run, in_window)| (run.len(), in_window))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            chunks(&whole),
            [7, 8, RANGE_READ_ROWS, 8].map(|len| (len, true))
        );
        assert!(wins(&mixed, 16));

        // A batch never spans two windows, and rows in no window need points.
        let split = [window(0..100), window(100..200), window(300..10_000)];
        assert_eq!(
            chunks(&split),
            [
                (7, true),
                (8, true),
                (60, true),
                (100, true),
                (100, false),
                (260, true)
            ]
        );
        assert!(in_list_batches_win(&mixed, &split, 16));
        assert!(!in_list_batches_win(&mixed, &[window(300..10_000)], 512));
        assert!(!in_list_batches_win(&mixed, &[], 1));

        // A nine-posting run alone wins at width four, but the scattered
        // points can make the complete mixed plan tie the all-point plan.
        assert!(wins(&(0..9).collect::<Vec<_>>(), 4));
        let mostly_scattered = (0..9).chain([20, 22, 24]).collect::<Vec<_>>();
        assert!(!wins(&mostly_scattered, 4));
    }

    #[rstest]
    #[case::without_null(false)]
    #[case::with_null(true)]
    #[tokio::test]
    async fn test_bitmap_in_batches_only_selected_posting_runs(#[case] has_null: bool) {
        let (_dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Int32)
                .await
                .unwrap();
        // A null inside the posting file and a reversed physical key order
        // ensure the scan groups by posting position, not by key order.
        for key in (16..40)
            .rev()
            .map(Some)
            .chain([None])
            .chain((0..16).rev().map(Some))
        {
            let mut rows = RowAddrTreeMap::default();
            rows.insert(key.map_or(100, |value| value as u64));
            writer.emit(ScalarValue::Int32(key), &rows).await.unwrap();
        }
        writer.finish().await.unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();

        let selected = (1..10).chain(20..29).collect::<Vec<_>>();
        let mut keys = selected.iter().copied().rev().map(Some).collect::<Vec<_>>();
        keys.extend([Some(1), Some(99)]);
        if has_null {
            keys.push(None);
        }
        let query = SargableQuery::IsIn(Arc::new(Int32Array::from(keys)));
        for batches in [2, 0] {
            let metrics = LocalMetricsCollector::default();
            let result = lance_core::utils::tokio::with_compute_concurrency(
                std::num::NonZeroUsize::new(2).unwrap(),
                index.search_with_options(
                    &query,
                    SearchOptions::default().with_track_nulls(!has_null),
                    &metrics,
                ),
            )
            .await
            .unwrap();
            let SearchResult::Exact(rows) = result else {
                panic!("expected exact IN result");
            };
            assert_eq!(
                test_util::row_addrs(&rows.true_rows()),
                selected.iter().map(|&key| key as u64).collect::<Vec<_>>()
            );
            assert_eq!(
                test_util::row_addrs(rows.null_rows()),
                if has_null { vec![] } else { vec![100] }
            );
            assert_eq!(metrics.batch_reads(), batches);
        }

        if has_null {
            let SearchResult::Exact(rows) =
                index.search(&query, &NoOpMetricsCollector).await.unwrap()
            else {
                panic!("expected exact IN result");
            };
            assert_eq!(
                test_util::row_addrs(&rows.true_rows()),
                selected.iter().map(|&key| key as u64).collect::<Vec<_>>()
            );
            assert_eq!(
                test_util::row_addrs(rows.null_rows()),
                (0..40)
                    .filter(|key| !selected.contains(key))
                    .map(|key| key as u64)
                    .chain([100])
                    .collect::<Vec<_>>()
            );
        }

        // Same endpoints, different interior. Reuse point postings if cached,
        // but never reuse the previous union.
        let scattered = (1..29).step_by(3).collect::<Vec<_>>();
        let query = SargableQuery::IsIn(Arc::new(Int32Array::from_iter_values(
            scattered.iter().copied(),
        )));
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(rows) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact IN result");
        };
        assert_eq!(
            test_util::row_addrs(&rows.true_rows()),
            scattered
                .into_iter()
                .map(|key| key as u64)
                .collect::<Vec<_>>()
        );
        assert_eq!(test_util::row_addrs(rows.null_rows()), vec![100]);
        assert_eq!(metrics.batch_reads(), 0);
    }

    #[rstest::rstest]
    #[case::two_misses(300, 3)]
    #[case::eight_misses(72, 9)]
    #[tokio::test]
    async fn test_bitmap_in_keeps_short_cache_miss_runs_concurrent(
        #[case] rows: usize,
        #[case] cache_every: usize,
    ) {
        use std::time::Duration;

        use crate::scalar::budget_test_util::PausedBitmapLoads;

        let (_dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Int32)
                .await
                .unwrap();
        for row in 0..rows {
            let mut posting = RowAddrTreeMap::default();
            posting.insert(row as u64);
            writer
                .emit(ScalarValue::Int32(Some(row as i32)), &posting)
                .await
                .unwrap();
        }
        writer.finish().await.unwrap();
        let paused = Arc::new(PausedBitmapLoads::with_capacity(1024 * 1024));
        let cache = LanceCache::with_backend(paused.clone());
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        // Both cases start as one large run, but cache hits break it into
        // short runs. Eight misses meet the minimum batch size on their own.
        for row in (0..rows).step_by(cache_every) {
            let mut posting = RowAddrTreeMap::default();
            posting.insert(row as u64);
            index
                .index_cache
                .insert_with_key(&BitmapKey::try_new(row).unwrap(), Arc::new(posting))
                .await;
        }
        let offsets = (0..rows).collect::<Vec<_>>();
        let metrics = LocalMetricsCollector::default();
        // An explicit width keeps the concurrency proof independent of CI
        // CPU count. The public search passes its compute/store limit here.
        let mut search = Box::pin(index.union_in_postings(&offsets, &metrics, 8));
        let width = 2;
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut search => panic!("query finished without concurrent point misses: {result:?}"),
                started = paused.started.acquire_many(width) => started.unwrap().forget(),
            }
        })
        .await
        .expect("all available point-load slots should start before any is released");
        let expected_misses = rows - rows.div_ceil(cache_every);
        paused.resume.add_permits(expected_misses);
        let found = tokio::time::timeout(Duration::from_secs(5), search)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            test_util::row_addrs(&found),
            (0..rows as u64).collect::<Vec<_>>()
        );
        assert_eq!(metrics.batch_reads(), 0);
        assert_eq!(metrics.index_cache_hits(), rows.div_ceil(cache_every));
        assert_eq!(metrics.index_cache_misses(), expected_misses);
    }

    #[tokio::test]
    async fn test_bitmap_range_cache_bounds_nulls_and_eviction() {
        let (_dir, store) = test_util::index_store();
        let values = vec![None, Some(1), Some(10), Some(20), Some(30), Some(40)];
        let addresses = vec![0, 1, 1 << 32, (1 << 32) + 1, 2 << 32, (2 << 32) + 1];
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(values)),
                Arc::new(UInt64Array::from(addresses)),
            ],
        )
        .unwrap();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::once(async move { Ok(batch) }),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let value = |v| ScalarValue::Int32(Some(v));
        let query = SargableQuery::Range(Bound::Included(value(2)), Bound::Included(value(30)));
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(tracked) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact range result");
        };
        assert_eq!(
            test_util::row_addrs(&tracked.true_rows()),
            vec![1 << 32, (1 << 32) + 1, 2 << 32]
        );
        assert_eq!(test_util::row_addrs(tracked.null_rows()), vec![0]);
        assert_eq!(metrics.index_cache_misses(), 4);
        assert_eq!(metrics.batch_reads(), 1);
        assert_eq!(
            metrics
                .parts_loaded
                .load(std::sync::atomic::Ordering::Relaxed),
            3
        );

        let equivalent =
            SargableQuery::Range(Bound::Excluded(value(1)), Bound::Excluded(value(40)));
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(untracked) = index
            .search_with_options(
                &equivalent,
                SearchOptions::default().with_track_nulls(false),
                &metrics,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact range result");
        };
        assert_eq!(untracked.true_rows(), tracked.true_rows());
        assert!(untracked.null_rows().is_empty());
        assert_eq!(metrics.index_cache_hits(), 1);
        assert_eq!(metrics.index_cache_misses(), 0);
        assert_eq!(
            metrics
                .parts_loaded
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        for (query, expected) in [
            (
                SargableQuery::Range(Bound::Included(value(10)), Bound::Included(value(20))),
                vec![1 << 32, (1 << 32) + 1],
            ),
            (
                SargableQuery::Range(Bound::Included(value(20)), Bound::Included(value(20))),
                vec![(1 << 32) + 1],
            ),
            (
                SargableQuery::Range(Bound::Excluded(value(20)), Bound::Included(value(20))),
                vec![],
            ),
            (
                SargableQuery::Range(Bound::Included(value(30)), Bound::Included(value(10))),
                vec![],
            ),
            (
                SargableQuery::Range(Bound::Included(value(50)), Bound::Unbounded),
                vec![],
            ),
            (
                SargableQuery::Range(Bound::Unbounded, Bound::Excluded(value(10))),
                vec![1],
            ),
        ] {
            assert_eq!(search_addrs_for(&index, query).await, expected);
        }
        cache.clear().await;
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(reloaded) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact range result");
        };
        assert_eq!(reloaded, tracked);
        assert_eq!(metrics.index_cache_misses(), 4);
    }

    #[tokio::test]
    async fn test_bitmap_range_reads_selected_offsets_in_an_unordered_file() {
        let (_dir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Int32)
                .await
                .unwrap();
        // The logical endpoints occur in reverse physical order. A distinct
        // excluded key and a null key occupy holes between selected offsets.
        for (key, address) in [
            (Some(30), 30),
            (Some(20), 20),
            (None, 0),
            (Some(50), 50),
            (Some(10), 10),
        ] {
            let mut rows = RowAddrTreeMap::default();
            rows.insert(address);
            writer.emit(ScalarValue::Int32(key), &rows).await.unwrap();
        }
        writer.finish().await.unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(10))),
            Bound::Included(ScalarValue::Int32(Some(30))),
        );
        let metrics = LocalMetricsCollector::default();
        let SearchResult::Exact(rows) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact range result");
        };
        assert_eq!(test_util::row_addrs(&rows.true_rows()), vec![10, 20, 30]);
        assert_eq!(test_util::row_addrs(rows.null_rows()), vec![0]);
        assert_eq!(metrics.batch_reads(), 1);

        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::Equals(ScalarValue::Int32(Some(20)));
        let SearchResult::Exact(rows) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact point result");
        };
        assert_eq!(test_util::row_addrs(&rows.true_rows()), vec![20]);
        assert_eq!(metrics.index_cache_hits(), 1);
        assert_eq!(metrics.index_cache_misses(), 0);

        // A reconstructed index already backed by resident postings must not
        // open its lazy reader just to choose the LabelList read width.
        *index.lazy_reader.index_reader.lock().await = None;
        assert!(
            index
                .parallel_posting_reads(&[0, 1], 8, &metrics)
                .await
                .unwrap()
                .is_none()
        );
        assert!(index.lazy_reader.index_reader.lock().await.is_none());
    }

    struct BudgetedMetrics(lance_io::read_budget::BudgetReader, LocalMetricsCollector);

    impl MetricsCollector for BudgetedMetrics {
        fn record_parts_loaded(&self, _: usize) {}
        fn record_index_loads(&self, _: usize) {}
        fn record_comparisons(&self, _: usize) {}
        fn record_batch_reads(&self, reads: usize) {
            self.1.record_batch_reads(reads);
        }
        fn read_budget(&self) -> Option<lance_io::read_budget::BudgetReader> {
            Some(self.0.sibling())
        }
    }

    #[rstest::rstest]
    #[case::one_batch_per_window(3..145, 3, 512 * 1024..=4096 * 1024)]
    #[case::points_replace_short_batches(36..44, 0, 1..=256 * 1024)]
    #[tokio::test]
    async fn test_bitmap_range_batches_within_the_windows_of_a_large_column(
        #[case] keys: std::ops::Range<usize>,
        #[case] batches: usize,
        #[case] charge: std::ops::RangeInclusive<u64>,
    ) {
        use lance_io::read_budget::{QueryId, ReadMemoryBudget};

        let (_directory, store, postings) = test_util::four_page_postings().await;
        let cache = LanceCache::with_capacity(64 << 20);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let budget = Arc::new(ReadMemoryBudget::new(16 << 20));
        let opened = index.lazy_reader.opened().await.unwrap();
        let windows = |limit| {
            opened
                .plain_binary_read_windows("bitmaps", 142, 0, limit)
                .into_iter()
                .map(|window| window.rows)
                .collect::<Vec<_>>()
        };
        assert_eq!(windows(budget.unit_bytes()), [0..40, 40..80, 120..150]);
        assert_eq!(windows(u64::MAX), [0..150]);
        assert!(windows(1024).is_empty());

        let metrics = BudgetedMetrics(
            budget.reader(QueryId::unique()),
            LocalMetricsCollector::default(),
        );
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::from(keys.start as i32)),
            Bound::Excluded(ScalarValue::from(keys.end as i32)),
        );
        let SearchResult::Exact(found) = lance_core::utils::tokio::with_compute_concurrency(
            std::num::NonZeroUsize::new(2).unwrap(),
            index.search(&query, &metrics),
        )
        .await
        .unwrap() else {
            panic!("expected exact range result");
        };
        let expected = RowAddrTreeMap::union_all(&postings[keys].iter().collect::<Vec<_>>());
        assert_eq!(found.true_rows(), expected);
        assert_eq!(metrics.1.batch_reads(), batches);
        let peak = budget.stats().peak_reserved_bytes;
        assert!(charge.contains(&peak), "{peak} bytes reserved");
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// Postings of a few rows are written in mini-block pages, which hold many
    /// postings per chunk.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_bitmap_range_batches_small_postings(
        #[values(ConcreteFileVersion::V2_1, ConcreteFileVersion::V2_2)]
        version: ConcreteFileVersion,
    ) {
        let directory = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            directory.clone(),
            Arc::new(LanceCache::no_cache()),
            version,
        ));
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Int32)
                .await
                .unwrap();
        const KEYS: u64 = 3000;
        for key in 0..KEYS {
            let rows = RowAddrTreeMap::from_iter((0..=key % 7).map(|row| row * KEYS + key));
            let key = ScalarValue::Int32(Some(key as i32));
            writer.emit(key, &rows).await.unwrap();
        }
        writer.finish().await.unwrap();

        let cache = LanceCache::with_capacity(64 << 20);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::from(5)),
            Bound::Excluded(ScalarValue::from(2905)),
        );
        let SearchResult::Exact(found) = index.search(&query, &metrics).await.unwrap() else {
            panic!("expected exact range result");
        };
        let expected = (5..2905u64)
            .flat_map(|key| (0..=key % 7).map(move |row| row * KEYS + key))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            test_util::row_addrs(&found.true_rows()),
            expected.into_iter().collect::<Vec<_>>()
        );
        assert_eq!(metrics.batch_reads(), 2900usize.div_ceil(RANGE_READ_ROWS));
    }

    #[tokio::test]
    async fn test_parallel_posting_reads_take_one_window_at_a_time() {
        use lance_io::read_budget::{QueryId, ReadMemoryBudget};

        let (_directory, store, _) = test_util::four_page_postings().await;
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let budget = Arc::new(ReadMemoryBudget::new(16 << 20));
        let budgeted = BudgetedMetrics(
            budget.reader(QueryId::unique()),
            LocalMetricsCollector::default(),
        );
        let offsets = [140, 40, 7, 79, 1, 39];
        let reads = index
            .parallel_posting_reads(&offsets, 4, &budgeted)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(reads.width, 4);
        // The charge covers the largest window that is read.
        let windows = index
            .lazy_reader
            .opened()
            .await
            .unwrap()
            .plain_binary_read_windows("bitmaps", 4, 4, budget.unit_bytes());
        let largest = windows.iter().map(|window| window.bytes).max().unwrap();
        assert!(windows.iter().any(|window| window.bytes < largest));
        assert_eq!(reads.bytes, largest);
        assert_eq!(
            reads.windows(offsets.to_vec()),
            [vec![1, 7, 39], vec![40, 79], vec![140]]
        );

        // Without a budget all pages fit one window.
        let reads = index
            .parallel_posting_reads(&offsets, 4, &NoOpMetricsCollector)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            reads.windows(offsets.to_vec()),
            [vec![1, 7, 39, 40, 79, 140]]
        );

        // The page with the large posting is in no window.
        let reads = index
            .parallel_posting_reads(&[1, 7, 81], 4, &budgeted)
            .await
            .unwrap();
        assert!(reads.is_none());
    }

    #[tokio::test]
    async fn test_full_zip_bitmap_range_admission_with_skew_and_no_metadata_cache() {
        use std::time::Duration;

        use lance_io::read_budget::{QueryId, ReadMemoryBudget};
        use tokio::time::timeout;

        use crate::scalar::budget_test_util::PausedBitmapLoads;

        let mut large = RowAddrTreeMap::default();
        for fragment in 1..=64u64 {
            for offset in (0..10000).step_by(2) {
                large.insert((fragment << 32) + offset);
            }
        }
        let postings: Vec<_> = std::iter::once(large.clone())
            .chain((1..500u64).map(|key| {
                let mut posting = RowAddrTreeMap::default();
                posting.insert(key);
                posting
            }))
            .collect();
        let (_directory, store) = test_util::full_zip_posting_store(
            Arc::new(Int32Array::from_iter_values(0..500)),
            &postings,
        )
        .await;

        let paused = Arc::new(PausedBitmapLoads::new());
        let cache = LanceCache::with_backend(paused.clone());
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let opened = index.lazy_reader.opened().await.unwrap();
        let windows = opened.plain_binary_read_windows("bitmaps", 2, 0, u64::MAX);
        let [BinaryReadWindow { bytes: bound, .. }] = windows[..] else {
            panic!("expected one window, got {windows:?}");
        };
        let estimate = opened
            .into_reader()
            .estimate_read(&[0..2], Some(BITMAP_PROJECTION))
            .await
            .unwrap();
        let small_budget = Arc::new(ReadMemoryBudget::new(16 << 20));
        assert!(estimate < small_budget.unit_bytes());
        assert!(small_budget.unit_bytes() < bound);

        for (budget, end, batches) in [
            (small_budget, 1, 0),
            (Arc::new(ReadMemoryBudget::new(256 << 20)), 499, 1),
        ] {
            let metrics = BudgetedMetrics(
                budget.reader(QueryId::unique()),
                LocalMetricsCollector::default(),
            );
            let query = SargableQuery::Range(
                Bound::Included(ScalarValue::from(0)),
                Bound::Included(ScalarValue::from(end)),
            );
            let mut search = Box::pin(index.search(&query, &metrics));
            if batches == 0 {
                let width = get_num_compute_intensive_cpus().min(2) as u32;
                timeout(Duration::from_secs(5), async {
                    tokio::select! {
                        result = &mut search => panic!("point fallback completed before release: {result:?}"),
                        started = paused.started.acquire_many(width) => started.unwrap().forget(),
                    }
                })
                .await
                .expect("the point fallback did not start its bounded parallel reads");
                assert!(budget.reserved_bytes() > 0);
                paused.resume.add_permits(2);
            }
            let SearchResult::Exact(found) = timeout(Duration::from_secs(5), search)
                .await
                .unwrap()
                .unwrap()
            else {
                panic!("expected exact range result");
            };
            let mut expected = large.clone();
            for key in 1..=end {
                expected.insert(key as u64);
            }
            assert_eq!(found.true_rows(), expected);
            assert_eq!(metrics.1.batch_reads(), batches);
            assert!(budget.stats().peak_reserved_bytes > 0);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test]
    async fn test_bitmap_range_cache_coalesces_loads_and_respects_namespace() {
        let (_dir, store) = test_util::index_store();
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(UInt64Array::from(vec![0, 1 << 32, 2 << 32])),
            ],
        )
        .unwrap();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::once(async move { Ok(batch) }),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let first_cache = cache.with_key_prefix("first");
        let index = BitmapIndex::load(store.clone(), None, &first_cache, true)
            .await
            .unwrap();
        let query = SargableQuery::Range(Bound::Unbounded, Bound::Unbounded);
        let metrics = LocalMetricsCollector::default();
        let results = futures::future::try_join_all((0..8).map(|_| index.search(&query, &metrics)))
            .await
            .unwrap();
        for result in results {
            let SearchResult::Exact(rows) = result else {
                panic!("expected exact range result");
            };
            assert_eq!(
                test_util::row_addrs(&rows.true_rows()),
                vec![0, 1 << 32, 2 << 32]
            );
        }
        assert_eq!(metrics.index_cache_misses(), 4);
        assert_eq!(metrics.index_cache_hits(), 7);
        assert_eq!(metrics.batch_reads(), 1);
        assert_eq!(
            metrics
                .parts_loaded
                .load(std::sync::atomic::Ordering::Relaxed),
            3
        );

        let second_cache = cache.with_key_prefix("second");
        let other = BitmapIndex::load(store.clone(), None, &second_cache, true)
            .await
            .unwrap();
        let range_key = BitmapRangeKey {
            first: BitmapKey::try_new(*other.index_map.values().next().unwrap()).unwrap(),
            last: BitmapKey::try_new(*other.index_map.values().last().unwrap()).unwrap(),
        };
        first_cache
            .insert_with_key(&range_key, Arc::new(RowAddrTreeMap::default()))
            .await;
        assert!(second_cache.get_with_key(&range_key).await.is_none());
        assert_eq!(
            search_addrs_for(&other, query.clone()).await,
            vec![0, 1 << 32, 2 << 32]
        );

        let no_cache = LanceCache::no_cache();
        let uncached = BitmapIndex::load(store, None, &no_cache, true)
            .await
            .unwrap();
        assert_eq!(
            search_addrs_for(&uncached, query).await,
            vec![0, 1 << 32, 2 << 32]
        );
        assert_eq!(no_cache.size().await, 0);
    }

    /// Regression test for the review fix that gates `load_bitmap` on
    /// `index_map.contains_key` before recording a miss: a value that is
    /// not present in the index must short-circuit before touching the
    /// per-query cache counters. Previously an Equals query for a missing
    /// value would silently bump `index_cache_misses` and `parts_loaded`
    /// on every call even though no bitmap page was actually loaded.
    #[tokio::test]
    async fn test_bitmap_absent_value_records_no_cache_activity() {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let colors = vec!["red", "blue", "green", "yellow"];
        let row_ids = (0u64..4u64).collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(colors)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .unwrap();
        let batch = sort_batch_by_value(&batch);
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        // Keep the `LanceCache` alive in test scope so the `WeakLanceCache`
        // inside `BitmapIndex` can upgrade during search.
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        // Equals on a value that is not in `index_map` must not touch
        // the cache counters and must not report a part load.
        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::Equals(ScalarValue::Utf8(Some("purple".to_string())));
        let result = index.search(&query, &metrics).await.unwrap();
        if let SearchResult::Exact(row_ids) = result {
            assert!(row_ids.true_rows().is_empty());
        } else {
            panic!("Expected exact search result");
        }
        assert_eq!(
            metrics.index_cache_hits(),
            0,
            "absent value must not record any cache hits",
        );
        assert_eq!(
            metrics.index_cache_misses(),
            0,
            "absent value must not record a cache miss (no loader ran)",
        );

        // IsIn covering only absent values also stays at 0/0.
        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::IsIn(Arc::new(arrow_array::StringArray::from(vec![
            "purple", "teal",
        ])));
        let result = index.search(&query, &metrics).await.unwrap();
        if let SearchResult::Exact(row_ids) = result {
            assert!(row_ids.true_rows().is_empty());
        } else {
            panic!("Expected exact search result");
        }
        assert_eq!(metrics.index_cache_hits(), 0);
        assert_eq!(metrics.index_cache_misses(), 0);

        // Sanity: a present value on the same cold cache still records
        // exactly one miss, proving the counters are wired up and the
        // absent-value path above is not silently no-op.
        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::Equals(ScalarValue::Utf8(Some("red".to_string())));
        index.search(&query, &metrics).await.unwrap();
        assert_eq!(metrics.index_cache_hits(), 0);
        assert_eq!(metrics.index_cache_misses(), 1);
    }

    /// Concurrent searches for one uncached value share a single load.
    #[tokio::test]
    async fn test_bitmap_concurrent_misses_load_once() {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["red", "blue", "red"])),
                Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
            ],
        )
        .unwrap();
        let batch = sort_batch_by_value(&batch);
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        let metrics = LocalMetricsCollector::default();
        let query = SargableQuery::Equals(ScalarValue::Utf8(Some("red".to_string())));
        futures::future::try_join_all((0..8).map(|_| index.search(&query, &metrics)))
            .await
            .unwrap();
        assert_eq!(
            metrics
                .parts_loaded
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(metrics.index_cache_misses(), 1);
        assert_eq!(metrics.index_cache_hits(), 7);
    }

    // Regression test for the O(N log N) warm-cache rebuild introduced in
    // commit 4de5ce67d.  BitmapIndexState now caches the parsed Arc<BTreeMap>
    // so that get_from_cache skips parse_lookup_batch on warm hits.
    // IS NULL is the worst case: the actual bitmap lookup is O(1) but
    // reconstruction of the BTreeMap touched every row in the lookup batch.
    #[tokio::test]
    async fn test_bitmap_cache_fast_path() {
        use arrow_array::Int32Array;

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // High-cardinality: 1 000 unique integers + 5 null rows.
        const N: u64 = 1_000;
        const NULL_COUNT: u64 = 5;
        // nulls first (sorted batch: nulls precede values)
        let null_values: Vec<Option<i32>> =
            std::iter::repeat_n(None, NULL_COUNT as usize).collect();
        let non_null_values: Vec<Option<i32>> = (0..N as i32).map(Some).collect();
        let all_values: Vec<Option<i32>> = null_values.into_iter().chain(non_null_values).collect();
        let all_row_ids: Vec<u64> = (0..N + NULL_COUNT).collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(all_values)),
                Arc::new(UInt64Array::from(all_row_ids)),
            ],
        )
        .unwrap();
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(16 * 1024 * 1024);
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        let plugin = BitmapIndexPlugin;
        let index_arc: Arc<dyn ScalarIndex> = index.clone() as Arc<dyn ScalarIndex>;
        plugin
            .put_in_cache(store.clone(), &cache, index_arc)
            .await
            .unwrap();

        // get_from_cache must return Some, and the BitmapIndexState's OnceLock
        // must have been populated by put_in_cache so no parse_lookup_batch occurs.
        let cached = plugin
            .get_from_cache(store.clone(), None, &cache)
            .await
            .unwrap()
            .expect("get_from_cache must return Some after put_in_cache");

        // IS NULL: trivial work once the index is in hand.
        let query = SargableQuery::IsNull();
        match cached.search(&query, &NoOpMetricsCollector).await.unwrap() {
            SearchResult::Exact(row_set) => {
                let mut null_rows: Vec<u64> = row_set
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                null_rows.sort();
                let expected: Vec<u64> = (0..NULL_COUNT).collect();
                assert_eq!(null_rows, expected);
            }
            _ => panic!("Expected Exact result for IS NULL"),
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_big_bitmap_index() {
        // WARNING: This test allocates a huge state to force overflow over int32 on BinaryArray
        // You must run it only on a machine with enough resources (or skip it normally).
        use super::{BITMAP_LOOKUP_NAME, BitmapIndex};
        use crate::scalar::IndexStore;
        use crate::scalar::lance_format::LanceIndexStore;
        use arrow_schema::DataType;
        use datafusion_common::ScalarValue;
        use lance_core::cache::LanceCache;
        use lance_io::storage::Storage;
        use lance_select::RowAddrTreeMap;
        use std::sync::Arc;

        // Adjust these numbers so that:
        //     m * (serialized size per bitmap) > 2^31 bytes.
        //
        // For example, if we assume each bitmap serializes to ~1000 bytes,
        // you need m > 2.1e6.
        let m: u32 = 2_500_000;
        let per_bitmap_size = 1000; // assumed bytes per bitmap

        // Create a temporary store.
        let tmpdir = TempObjDir::default();
        let test_store = LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        );

        // This should never trigger a "byte array offset overflow" error, since
        // the writer flushes a batch once it reaches MAX_BUFFERED_BYTES, which is
        // far below the i32 offset ceiling of either output column.
        let mut writer =
            new_bitmap_batch_writer(&test_store, BITMAP_LOOKUP_NAME, &DataType::UInt32)
                .await
                .unwrap();
        for i in 0..m {
            // Create a bitmap that contains, say, 1000 row IDs.
            let bitmap = RowAddrTreeMap::from_iter(0..per_bitmap_size);
            writer
                .emit(ScalarValue::UInt32(Some(i)), &bitmap)
                .await
                .unwrap();
        }
        let result = writer.finish().await;

        assert!(
            result.is_ok(),
            "Failed to write bitmap index: {:?}",
            result.err()
        );

        // Verify the index file exists
        let index_file = test_store.open_index_file(BITMAP_LOOKUP_NAME).await;
        assert!(
            index_file.is_ok(),
            "Failed to open index file: {:?}",
            index_file.err()
        );
        let index_file = index_file.unwrap();

        // Print stats about the index file
        tracing::info!(
            "Index file contains {} rows in total",
            index_file.num_rows()
        );

        // Load the index using BitmapIndex::load
        tracing::info!("Loading index from disk...");
        let loaded_index =
            BitmapIndex::load(Arc::new(test_store), None, &LanceCache::no_cache(), true)
                .await
                .expect("Failed to load bitmap index");

        // Verify the loaded index has the correct number of entries
        assert_eq!(
            loaded_index.index_map.len(),
            m as usize,
            "Loaded index has incorrect number of keys (expected {}, got {})",
            m,
            loaded_index.index_map.len()
        );

        // Manually verify specific keys without using search()
        let test_keys = [0, m / 2, m - 1]; // Beginning, middle, and end
        for &key_val in &test_keys {
            let key = OrderableScalarValue(ScalarValue::UInt32(Some(key_val)));
            // Load the bitmap for this key
            let bitmap = loaded_index
                .load_bitmap(&key, None)
                .await
                .unwrap_or_else(|_| panic!("Key {} should exist", key_val));

            // Convert RowAddrTreeMap to a vector for easier assertion
            let row_addrs: Vec<u64> = bitmap.row_addrs().unwrap().map(u64::from).collect();

            // Verify length
            assert_eq!(
                row_addrs.len(),
                per_bitmap_size as usize,
                "Bitmap for key {} has wrong size",
                key_val
            );

            // Verify first few and last few elements
            for i in 0..5.min(per_bitmap_size) {
                assert!(
                    row_addrs.contains(&i),
                    "Bitmap for key {} should contain row_id {}",
                    key_val,
                    i
                );
            }

            for i in (per_bitmap_size - 5)..per_bitmap_size {
                assert!(
                    row_addrs.contains(&i),
                    "Bitmap for key {} should contain row_id {}",
                    key_val,
                    i
                );
            }

            // Verify exact range
            let expected_range: Vec<u64> = (0..per_bitmap_size).collect();
            assert_eq!(
                row_addrs, expected_range,
                "Bitmap for key {} doesn't contain expected values",
                key_val
            );

            tracing::info!(
                "✓ Verified bitmap for key {}: {} rows as expected",
                key_val,
                row_addrs.len()
            );
        }

        tracing::info!("Test successful! Index properly contains {} keys", m);
    }

    #[tokio::test]
    async fn test_bitmap_prewarm() {
        // Create a temporary directory for the index
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create test data with low cardinality
        let colors = vec![
            "red", "blue", "green", "red", "yellow", "blue", "red", "green", "blue", "yellow",
            "red", "red", "blue", "green", "yellow",
        ];

        let row_ids = (0u64..15u64).collect::<Vec<_>>();

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(colors.clone())),
                Arc::new(UInt64Array::from(row_ids.clone())),
            ],
        )
        .unwrap();

        let batch = sort_batch_by_value(&batch);
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));

        // Train and write the bitmap index
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        // Create a cache with metrics tracking
        let cache = LanceCache::with_capacity(1024 * 1024); // 1MB cache

        // Load the index (should only load metadata, not bitmaps)
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        // Verify no bitmaps are cached yet
        let red = OrderableScalarValue(ScalarValue::Utf8(Some("red".to_string())));
        let blue = OrderableScalarValue(ScalarValue::Utf8(Some("blue".to_string())));
        let cache_key_red = BitmapKey::try_new(*index.index_map.get(&red).unwrap()).unwrap();
        let cache_key_blue = BitmapKey::try_new(*index.index_map.get(&blue).unwrap()).unwrap();

        assert!(
            cache
                .get_with_key::<BitmapKey>(&cache_key_red)
                .await
                .is_none()
        );
        assert!(
            cache
                .get_with_key::<BitmapKey>(&cache_key_blue)
                .await
                .is_none()
        );

        // Call prewarm
        index.prewarm().await.unwrap();

        // Verify all bitmaps are now cached
        assert!(
            cache
                .get_with_key::<BitmapKey>(&cache_key_red)
                .await
                .is_some()
        );
        assert!(
            cache
                .get_with_key::<BitmapKey>(&cache_key_blue)
                .await
                .is_some()
        );

        // Verify cached bitmaps have correct content
        let cached_red = cache
            .get_with_key::<BitmapKey>(&cache_key_red)
            .await
            .unwrap();
        let red_rows: Vec<u64> = cached_red.row_addrs().unwrap().map(u64::from).collect();
        assert_eq!(red_rows, vec![0, 3, 6, 10, 11]);

        // Call prewarm again - should be idempotent
        index.prewarm().await.unwrap();

        // Verify cache still contains the same items
        let cached_red_2 = cache
            .get_with_key::<BitmapKey>(&cache_key_red)
            .await
            .unwrap();
        let red_rows_2: Vec<u64> = cached_red_2.row_addrs().unwrap().map(u64::from).collect();
        assert_eq!(red_rows_2, vec![0, 3, 6, 10, 11]);
    }

    #[derive(Clone)]
    struct PrewarmTestReader {
        total_rows: usize,
        in_flight: Arc<std::sync::atomic::AtomicUsize>,
        peak_in_flight: Arc<std::sync::atomic::AtomicUsize>,
        delay_ms: u64,
        estimated_chunk_bytes: u64,
        fail_chunks: Vec<(usize, u64, &'static str)>,
    }

    #[async_trait]
    impl IndexReader for PrewarmTestReader {
        async fn read_range_stream(
            &self,
            _: std::ops::Range<usize>,
            _: Option<&[&str]>,
            _: u64,
            _: u32,
        ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
            unreachable!()
        }

        async fn read_record_batch(&self, _: u64, _: u64) -> Result<RecordBatch> {
            unreachable!()
        }

        async fn read_range(
            &self,
            range: std::ops::Range<usize>,
            _: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            let cur = self
                .in_flight
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak_in_flight
                .fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
            struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);
            impl Drop for InFlightGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
            let _guard = InFlightGuard(self.in_flight.clone());

            if let Some((_, delay, msg)) = self
                .fail_chunks
                .iter()
                .find(|(start, _, _)| *start == range.start)
            {
                if *delay > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(*delay)).await;
                }
                return Err(Error::internal((*msg).to_string()));
            }

            if self.delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
            }

            let schema = Arc::new(Schema::new(vec![
                Field::new("keys", DataType::Utf8, true),
                Field::new("bitmaps", DataType::Binary, false),
            ]));
            let mut keys = StringBuilder::new();
            let mut bitmaps = BinaryBuilder::new();
            for offset in range.clone() {
                if offset % MAX_ROWS_PER_CHUNK == 1 {
                    keys.append_null();
                } else {
                    keys.append_value(format!("k{offset}"));
                }
                let mut buf = Vec::new();
                RowAddrTreeMap::from_iter([offset as u64]).serialize_into(&mut buf)?;
                bitmaps.append_value(buf);
            }
            Ok(RecordBatch::try_new(
                schema,
                vec![Arc::new(keys.finish()), Arc::new(bitmaps.finish())],
            )?)
        }

        async fn estimate_read(
            &self,
            _: &[std::ops::Range<usize>],
            _: Option<&[&str]>,
        ) -> Result<u64> {
            Ok(self.estimated_chunk_bytes)
        }

        async fn num_batches(&self, _: u64) -> u32 {
            unreachable!()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            unreachable!()
        }

        fn num_rows(&self) -> usize {
            self.total_rows
        }
    }

    fn make_prewarm_test_index(
        reader: PrewarmTestReader,
        io_parallelism: usize,
        cache: &LanceCache,
    ) -> BitmapIndex {
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(
                Storage::memory()
                    .with_io_parallelism(io_parallelism)
                    .unwrap(),
            ),
            Path::from("prewarm-test"),
            Arc::new(LanceCache::no_cache()),
        ));
        let lazy_reader = LazyIndexReader {
            index_reader: Arc::new(tokio::sync::Mutex::new(Some(OpenedIndexFile::Other(
                Arc::new(reader),
            )))),
            store: store.clone(),
        };
        BitmapIndex {
            index_map: Arc::new(BTreeMap::new()),
            null_map: Arc::new(RowAddrTreeMap::default()),
            value_type: DataType::Utf8,
            store,
            index_cache: WeakLanceCache::from(cache),
            frag_reuse_index: None,
            batch_remapper: None,
            lazy_reader,
            results_are_row_addresses: true,
        }
    }

    #[tokio::test]
    async fn test_bitmap_prewarm_concurrent_chunks_respects_cap() {
        let num_chunks = 6;
        let total_rows = MAX_ROWS_PER_CHUNK * num_chunks;

        for (io_parallelism, expected_cap) in [(2, 2), (16, MAX_PREWARM_CONCURRENCY)] {
            let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let peak_in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let reader = PrewarmTestReader {
                total_rows,
                in_flight: in_flight.clone(),
                peak_in_flight: peak_in_flight.clone(),
                delay_ms: 25,
                estimated_chunk_bytes: 0,
                fail_chunks: Vec::new(),
            };
            let cache = LanceCache::with_capacity(64 * 1024 * 1024);
            let index = make_prewarm_test_index(reader, io_parallelism, &cache);

            index.prewarm().await.unwrap();

            let peak = peak_in_flight.load(std::sync::atomic::Ordering::SeqCst);
            assert!(
                (2..=expected_cap).contains(&peak),
                "io_parallelism={io_parallelism}: expected peak in 2..={expected_cap}, got {peak}"
            );
            assert_eq!(in_flight.load(std::sync::atomic::Ordering::SeqCst), 0);

            for chunk in 0..num_chunks {
                let first = chunk * MAX_ROWS_PER_CHUNK;
                let cached = cache
                    .get_with_key::<BitmapKey>(&BitmapKey::try_new(first).unwrap())
                    .await
                    .unwrap();
                assert_eq!(
                    cached
                        .row_addrs()
                        .unwrap()
                        .map(u64::from)
                        .collect::<Vec<_>>(),
                    vec![first as u64]
                );
                assert!(
                    cache
                        .get_with_key::<BitmapKey>(&BitmapKey::try_new(first + 1).unwrap())
                        .await
                        .is_none(),
                    "null key at offset {} must not be cached",
                    first + 1
                );
            }
        }
    }

    #[tokio::test]
    async fn test_bitmap_prewarm_preserves_first_error_order() {
        let reader = PrewarmTestReader {
            total_rows: MAX_ROWS_PER_CHUNK * 3,
            in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            peak_in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            delay_ms: 0,
            estimated_chunk_bytes: 0,
            fail_chunks: vec![
                (0, 40, "chunk 0 failed"),
                (MAX_ROWS_PER_CHUNK, 0, "chunk 1 failed"),
            ],
        };
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = make_prewarm_test_index(reader, 2, &cache);

        let err = index.prewarm().await.unwrap_err();
        assert!(
            err.to_string().contains("chunk 0 failed"),
            "expected first chunk error, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_bitmap_prewarm_serializes_large_estimated_chunks() {
        let num_chunks = 3;
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak_in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let reader = PrewarmTestReader {
            total_rows: MAX_ROWS_PER_CHUNK * num_chunks,
            in_flight: in_flight.clone(),
            peak_in_flight: peak_in_flight.clone(),
            delay_ms: 20,
            // Larger than MAX_BUFFERED_BYTES (32 MiB) so each chunk must
            // acquire all permits and run serially without deadlocking.
            estimated_chunk_bytes: 128 * 1024 * 1024,
            fail_chunks: Vec::new(),
        };
        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let index = make_prewarm_test_index(reader, 16, &cache);

        index.prewarm().await.unwrap();

        assert_eq!(peak_in_flight.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(in_flight.load(std::sync::atomic::Ordering::SeqCst), 0);
        for chunk in 0..num_chunks {
            let first = chunk * MAX_ROWS_PER_CHUNK;
            assert!(
                cache
                    .get_with_key::<BitmapKey>(&BitmapKey::try_new(first).unwrap())
                    .await
                    .is_some()
            );
        }
    }

    // frags 1 and 2 (3 rows each) are compacted into frag 3: the 6 rows are
    // rewritten in order to frag 3 offsets 0..6.
    fn bitmap_remap_compact() -> RowAddrRemap {
        use lance_core::utils::row_addr_remap::GroupInput;
        use roaring::RoaringTreemap;
        RowAddrRemap::compact([GroupInput {
            rewritten_old_row_addrs: RoaringTreemap::from_iter(
                (0..3)
                    .map(|o| u64::from(RowAddress::new_from_parts(1, o)))
                    .chain((0..3).map(|o| u64::from(RowAddress::new_from_parts(2, o)))),
            ),
            old_frag_ids: vec![1, 2],
            new_frags: vec![(3, 6)],
        }])
        .unwrap()
    }

    fn bitmap_remap_explicit() -> RowAddrRemap {
        // The same mapping, listed out explicitly.
        RowAddrRemap::direct(
            (0..6u32)
                .map(|i| {
                    let (f, o) = if i < 3 { (1, i) } else { (2, i - 3) };
                    (
                        u64::from(RowAddress::new_from_parts(f, o)),
                        Some(u64::from(RowAddress::new_from_parts(3, i))),
                    )
                })
                .collect(),
        )
    }

    #[tokio::test]
    async fn posting_remap_preserves_unaffected_offsets_and_unions_destinations() {
        let addr = |f, o| u64::from(RowAddress::new_from_parts(f, o));
        let mapping = RowAddrRemap::direct(HashMap::from([
            (addr(2, 0), Some(addr(1, 0))),
            (addr(2, 1), Some(addr(3, 0))),
            (addr(2, 2), None),
        ]));
        let mut remap = PostingRemap::new((&mapping).into());
        let sparse = RowAddrTreeMap::from_iter([addr(1, 0)]);
        assert_eq!(remap.apply(&sparse).await.unwrap(), sparse);
        let mut mixed = RowAddrTreeMap::from_iter([
            addr(1, 0),
            addr(1, 1),
            addr(2, 0),
            addr(2, 1),
            addr(2, 2),
            addr(2, 3),
            addr(3, 1),
        ]);
        mixed.insert_bitmap(4, RoaringBitmap::new());
        assert_eq!(
            remap.apply(&mixed).await.unwrap(),
            RowAddrTreeMap::from_iter(
                [addr(1, 0), addr(1, 1), addr(2, 3), addr(3, 0), addr(3, 1),]
            )
        );
        mixed.insert_fragment(4);
        assert!(
            remap
                .apply(&mixed)
                .await
                .unwrap_err()
                .to_string()
                .contains("whole-fragment selection")
        );
    }

    // remap must behave identically whether the mapping is compact or explicit.
    #[rstest]
    #[case(bitmap_remap_compact())]
    #[case(bitmap_remap_explicit())]
    #[tokio::test]
    async fn test_remap_bitmap_with_null(#[case] remap: RowAddrRemap) {
        use arrow_array::UInt32Array;

        // Create a temporary store.
        let tmpdir = TempObjDir::default();
        let test_store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Create test data that simulates:
        // frag 1 - { 0: null, 1: null, 2: 1 }
        // frag 2 - { 0: 1, 1: 2, 2: 2 }
        // We'll create this data with specific row addresses
        let values = vec![
            None,       // row 0: null (will be at address (1,0))
            None,       // row 1: null (will be at address (1,1))
            Some(1u32), // row 2: 1    (will be at address (1,2))
            Some(1u32), // row 3: 1    (will be at address (2,0))
            Some(2u32), // row 4: 2    (will be at address (2,1))
            Some(2u32), // row 5: 2    (will be at address (2,2))
        ];

        // Create row IDs with specific fragment addresses
        let row_ids: Vec<u64> = vec![
            RowAddress::new_from_parts(1, 0).into(),
            RowAddress::new_from_parts(1, 1).into(),
            RowAddress::new_from_parts(1, 2).into(),
            RowAddress::new_from_parts(2, 0).into(),
            RowAddress::new_from_parts(2, 1).into(),
            RowAddress::new_from_parts(2, 2).into(),
        ];

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::UInt32, true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(values)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .unwrap();

        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));

        // Create the bitmap index
        BitmapIndexPlugin::train_bitmap_index(stream, test_store.as_ref())
            .await
            .unwrap();

        // Load the index
        let index = BitmapIndex::load(test_store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .expect("Failed to load bitmap index");

        // Verify initial state
        assert_eq!(index.index_map.len(), 2); // 2 non-null values (1 and 2)
        assert!(!index.null_map.is_empty()); // Should have null values

        // Perform remap
        index.remap(&remap, test_store.as_ref()).await.unwrap();

        // Reload and check
        let reloaded_idx = BitmapIndex::load(test_store, None, &LanceCache::no_cache(), true)
            .await
            .expect("Failed to load remapped bitmap index");

        // Verify the null bitmap was remapped correctly
        let expected_null_addrs: Vec<u64> = vec![
            RowAddress::new_from_parts(3, 0).into(),
            RowAddress::new_from_parts(3, 1).into(),
        ];
        let actual_null_addrs: Vec<u64> = reloaded_idx
            .null_map
            .row_addrs()
            .unwrap()
            .map(u64::from)
            .collect();
        assert_eq!(
            actual_null_addrs, expected_null_addrs,
            "Null bitmap not remapped correctly"
        );

        // Search for value 1 and verify remapped addresses
        let query = SargableQuery::Equals(ScalarValue::UInt32(Some(1)));
        let result = reloaded_idx
            .search(&query, &NoOpMetricsCollector)
            .await
            .unwrap();
        if let crate::scalar::SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect();
            actual.sort();
            let expected: Vec<u64> = vec![
                RowAddress::new_from_parts(3, 2).into(),
                RowAddress::new_from_parts(3, 3).into(),
            ];
            assert_eq!(actual, expected, "Value 1 bitmap not remapped correctly");
        }

        // Search for value 2 and verify remapped addresses
        let query = SargableQuery::Equals(ScalarValue::UInt32(Some(2)));
        let result = reloaded_idx
            .search(&query, &NoOpMetricsCollector)
            .await
            .unwrap();
        if let crate::scalar::SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect();
            actual.sort();
            let expected: Vec<u64> = vec![
                RowAddress::new_from_parts(3, 4).into(),
                RowAddress::new_from_parts(3, 5).into(),
            ];
            assert_eq!(actual, expected, "Value 2 bitmap not remapped correctly");
        }

        // Search for null values
        let query = SargableQuery::IsNull();
        let result = reloaded_idx
            .search(&query, &NoOpMetricsCollector)
            .await
            .unwrap();
        if let crate::scalar::SearchResult::Exact(row_ids) = result {
            let mut actual: Vec<u64> = row_ids
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .collect();
            actual.sort();
            assert_eq!(
                actual, expected_null_addrs,
                "Null search results not correct"
            );
        }
    }

    /// Remap must put every address of every source key, nulls included, through
    /// the same mapping, and drop a key whose rows were all deleted rather than
    /// write it with an empty bitmap -- the one rule `BitmapBatchWriter::emit`
    /// applies to every path.
    #[tokio::test]
    async fn test_bitmap_remap_matches_materialized_path() {
        // frag 1 - { 0: null, 1: "a", 2: "b" }
        // frag 2 - { 0: "a",  1: "c", 2: null }
        let addrs: Vec<u64> = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into())
            .collect();
        let values = [None, Some("a"), Some("b"), Some("a"), Some("c"), None];

        let (_src_dir, src_store) = test_util::index_store();
        let stream = utf8_value_stream(values, addrs.clone());
        BitmapIndexPlugin::train_bitmap_index(stream, src_store.as_ref())
            .await
            .unwrap();
        let index = BitmapIndex::load(src_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // One key per arm of the mapping's tri-state: "a" keeps a remapped row
        // and loses a deleted one, "b" loses its only row, "c" is absent from the
        // mapping and passes through unchanged, and the null bitmap -- which lives
        // outside `index_map` -- sees both a remap and a delete.
        let mapping = RowAddrRemap::direct(HashMap::from([
            (addrs[0], Some(RowAddress::new_from_parts(3, 0).into())),
            (addrs[1], None),
            (addrs[2], None),
            (addrs[3], Some(RowAddress::new_from_parts(3, 1).into())),
            (addrs[5], None),
        ]));

        let (_dest_dir, dest_store) = test_util::index_store();
        index.remap(&mapping, dest_store.as_ref()).await.unwrap();

        // Read in file order, so this pins the emitted order as well as the
        // contents: the null key first, then keys ascending.
        let frag_3 =
            |offset: u32| -> Vec<u64> { vec![RowAddress::new_from_parts(3, offset).into()] };
        let written: Vec<(Option<String>, Vec<u64>)> =
            test_util::read_key_bitmaps(dest_store.as_ref(), BITMAP_LOOKUP_NAME)
                .await
                .into_iter()
                .map(|(key, bitmap)| (key, test_util::row_addrs(&bitmap)))
                .collect();
        assert_eq!(
            written,
            vec![
                (None, frag_3(0)),
                (Some("a".to_string()), frag_3(1)),
                // Every row of "b" was deleted, so "b" is not written at all.
                (Some("c".to_string()), vec![addrs[4]]),
            ]
        );

        // The emptied key does not come back as a directory entry either.
        let reloaded = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(reloaded.index_map.len(), 2);
        assert!(
            !reloaded
                .index_map
                .contains_key(&OrderableScalarValue(ScalarValue::Utf8(Some(
                    "b".to_string()
                )))),
            "an emptied key must not survive the remap"
        );
    }

    /// A built-in index streams through a batch translator itself: it never
    /// asks the translator for fragment sizes or a budget (the in-memory
    /// fallback of `remap_streaming` is for indices that only implement the
    /// legacy `remap`), and it writes what the legacy `remap` writes for the
    /// same translation.
    #[tokio::test]
    async fn test_bitmap_remap_streaming_never_enters_the_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// Fragment 1 rows move to fragment 3 (offset 1 deleted); fragment 2
        /// is dropped whole.
        #[derive(Debug)]
        struct Hops {
            translations: AtomicUsize,
            sizings: AtomicUsize,
        }
        #[async_trait]
        impl BatchRowIdRemapper for Hops {
            async fn remap_row_ids(&self, ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.translations.fetch_add(1, Ordering::Relaxed);
                Ok(ids
                    .iter()
                    .map(|&address| {
                        let address = RowAddress::from(address);
                        match (address.fragment_id(), address.row_offset()) {
                            (1, 1) => None,
                            (1, offset) => Some(RowAddress::new_from_parts(3, offset).into()),
                            _ => None,
                        }
                    })
                    .collect())
            }
            fn fragment_physical_rows(&self, _: u32) -> Option<u64> {
                self.sizings.fetch_add(1, Ordering::Relaxed);
                None
            }
            fn materialization_budget_bytes(&self) -> u64 {
                0
            }
        }

        let addrs: Vec<u64> = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
            .into_iter()
            .map(|(frag, offset)| RowAddress::new_from_parts(frag, offset).into())
            .collect();
        let values = [Some("a"), Some("a"), None, Some("b"), Some("a")];
        let (_src_dir, src_store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            utf8_value_stream(values, addrs.clone()),
            src_store.as_ref(),
        )
        .await
        .unwrap();
        let index = BitmapIndex::load(src_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let hops = Arc::new(Hops {
            translations: AtomicUsize::new(0),
            sizings: AtomicUsize::new(0),
        });
        let (_streamed_dir, streamed_store) = test_util::index_store();
        index
            .remap_streaming(
                &RowAddrTranslator::Batch(hops.clone()),
                streamed_store.as_ref(),
            )
            .await
            .unwrap();
        assert_eq!(hops.sizings.load(Ordering::Relaxed), 0, "no fallback");
        assert!(hops.translations.load(Ordering::Relaxed) > 0);

        let legacy = RowAddrRemap::direct(HashMap::from([
            (addrs[0], Some(RowAddress::new_from_parts(3, 0).into())),
            (addrs[1], None),
            (addrs[2], Some(RowAddress::new_from_parts(3, 2).into())),
            (addrs[3], None),
            (addrs[4], None),
        ]));
        let (_legacy_dir, legacy_store) = test_util::index_store();
        index.remap(&legacy, legacy_store.as_ref()).await.unwrap();

        async fn written(store: &dyn IndexStore) -> Vec<(Option<String>, Vec<u64>)> {
            test_util::read_key_bitmaps(store, BITMAP_LOOKUP_NAME)
                .await
                .into_iter()
                .map(|(key, bitmap)| (key, test_util::row_addrs(&bitmap)))
                .collect()
        }
        let streamed = written(streamed_store.as_ref()).await;
        assert_eq!(streamed, written(legacy_store.as_ref()).await);
        let frag_3 =
            |offset: u32| -> Vec<u64> { vec![RowAddress::new_from_parts(3, offset).into()] };
        // A key whose bitmap comes out empty is not written, on every path.
        assert_eq!(
            streamed,
            vec![(None, frag_3(2)), (Some("a".to_string()), frag_3(0)),]
        );
    }

    /// A bitmap over row -> value: 10 -> null, 0/3 -> "a", 1 -> "b", 2 -> "c".
    async fn train_lookup_bitmap() -> (TempObjDir, Arc<LanceIndexStore>) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let batch = record_batch!(
            (
                "value",
                Utf8,
                [None, Some("a"), Some("a"), Some("b"), Some("c")]
            ),
            ("_rowaddr", UInt64, [10, 0, 3, 1, 2])
        )
        .unwrap();
        let schema = batch.schema();
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();
        (tmpdir, store)
    }

    #[tokio::test]
    async fn test_bitmap_lookup() {
        let (_tmpdir, store) = train_lookup_bitmap().await;
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();

        // Repeated, null (never matches the null row), and absent keys.
        let keys = StringArray::from(vec![Some("a"), None, Some("c"), Some("z"), Some("a")]);
        assert_eq!(
            lookup_pairs(index.as_ref(), Arc::new(keys)).await,
            vec![(0, 0), (0, 3), (2, 2), (4, 0), (4, 3)]
        );
        let no_keys = new_empty_array(&DataType::Utf8);
        assert!(lookup_pairs(index.as_ref(), no_keys).await.is_empty());
        let null_keys = new_null_array(&DataType::Utf8, 3);
        assert!(lookup_pairs(index.as_ref(), null_keys).await.is_empty());

        let err = index
            .lookup(Arc::new(UInt64Array::from(vec![1])), &NoOpMetricsCollector)
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("bitmap lookup keys have type UInt64 but the index has type Utf8"),
            "{err}"
        );
    }

    /// A key repeated more often than a batch holds is still split across
    /// batches.
    #[tokio::test]
    async fn test_bitmap_lookup_bounds_repeated_keys() {
        let (_tmpdir, store) = train_lookup_bitmap().await;
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let repeats = LOOKUP_BATCH_SIZE + 1;
        let keys: ArrayRef = Arc::new(StringArray::from(vec!["a"; repeats]));

        let batches = lookup_batches(&index, keys.clone()).await;
        assert!(
            batches
                .iter()
                .all(|batch| batch.num_rows() <= LOOKUP_BATCH_SIZE)
        );
        // "a" is on rows 0 and 3.
        let expected = (0..repeats as u32)
            .flat_map(|key| [(key, 0), (key, 3)])
            .collect::<Vec<_>>();
        assert_eq!(lookup_pairs(index.as_ref(), keys).await, expected);
    }

    #[tokio::test]
    async fn test_bitmap_lookup_applies_remapping() {
        let (_tmpdir, store) = train_lookup_bitmap().await;
        let remapper = CompactedToFragmentOne {
            deleted: HashSet::from([3]),
        };
        let index = BitmapIndex::load(
            store,
            Some(Arc::new(remapper)),
            &LanceCache::no_cache(),
            true,
        )
        .await
        .unwrap();

        let keys = StringArray::from(vec!["a", "c"]);
        let moved = CompactedToFragmentOne::moved;
        assert_eq!(
            lookup_pairs(index.as_ref(), Arc::new(keys)).await,
            vec![(0, moved(0)), (1, moved(2))]
        );
    }

    async fn lookup_batches(index: &BitmapIndex, keys: ArrayRef) -> Vec<RecordBatch> {
        index
            .lookup(keys, &NoOpMetricsCollector)
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn test_bitmap_lookup_bounds_batches() {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        // One value on more rows than fit in a lookup batch.
        let num_rows = 2 * LOOKUP_BATCH_SIZE as u64 + 100;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("value", DataType::Int32, false),
                Field::new(ROW_ADDR, DataType::UInt64, false),
            ])),
            vec![
                Arc::new(Int32Array::from(vec![7; num_rows as usize])),
                Arc::new(UInt64Array::from_iter_values(0..num_rows)),
            ],
        )
        .unwrap();
        let schema = batch.schema();
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // The key repeats, so every row is matched twice.
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![7, 7]));
        let batches = lookup_batches(&index, keys.clone()).await;
        assert!(batches.len() > 1);
        assert!(
            batches
                .iter()
                .all(|batch| batch.num_rows() <= LOOKUP_BATCH_SIZE)
        );
        let expected = [0_u32, 1]
            .into_iter()
            .flat_map(|key| (0..num_rows).map(move |row| (key, row)))
            .collect::<Vec<_>>();
        assert_eq!(lookup_pairs(index.as_ref(), keys).await, expected);
    }

    #[rstest]
    #[case::equals_null(SargableQuery::Equals(ScalarValue::Int32(None)), &[], &[0, 1, 2])]
    #[case::equals_untyped_null(SargableQuery::Equals(ScalarValue::Null), &[], &[0, 1, 2])]
    #[case::in_value(SargableQuery::IsIn(Arc::new(Int32Array::from(vec![0]))), &[1], &[0])]
    #[case::in_value_and_null(
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(0), None]))),
        &[1], &[0, 2]
    )]
    #[case::in_missing_and_null(
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(99), None]))),
        &[], &[0, 1, 2]
    )]
    #[case::in_all_null(
        SargableQuery::IsIn(new_null_array(&DataType::Int32, 2)), &[], &[0, 1, 2]
    )]
    #[case::in_untyped_null(
        SargableQuery::IsIn(new_null_array(&DataType::Null, 1)), &[], &[0, 1, 2]
    )]
    #[case::in_empty(SargableQuery::IsIn(new_empty_array(&DataType::Int32)), &[], &[])]
    #[case::in_empty_untyped(SargableQuery::IsIn(new_empty_array(&DataType::Null)), &[], &[])]
    #[case::is_null(SargableQuery::IsNull(), &[0], &[])]
    #[tokio::test]
    async fn test_bitmap_null_literals(
        #[case] query: SargableQuery,
        #[case] true_indices: &[usize],
        #[case] null_indices: &[usize],
        #[values(0, 1, 3)] num_rows: usize,
        #[values(false, true)] track_nulls: bool,
    ) {
        let (_dir, store) = test_util::index_store();
        // Slices exercise an empty index, an all-NULL column, and mixed values.
        let batch = record_batch!(
            ("value", Int32, [None, Some(0), Some(5)]),
            (ROW_ADDR, UInt64, [addr(0, 0), addr(1, 0), addr(1, 1)])
        )
        .unwrap()
        .slice(0, num_rows);
        let row_addrs = batch[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .clone();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::once(async move { Ok(batch) }),
        ));
        BitmapIndexPlugin::train_bitmap_index(data, store.as_ref())
            .await
            .unwrap();
        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        let expected_rows = |indices: &[usize]| {
            indices
                .iter()
                .filter(|&&idx| idx < num_rows)
                .map(|&idx| row_addrs[idx])
                .collect::<Vec<_>>()
        };

        // Check both cold and warm caches, and the default search entry point.
        for _ in 0..2 {
            let result = if track_nulls {
                index.search(&query, &NoOpMetricsCollector).await
            } else {
                index
                    .search_with_options(
                        &query,
                        SearchOptions::default().with_track_nulls(false),
                        &NoOpMetricsCollector,
                    )
                    .await
            }
            .unwrap();
            let SearchResult::Exact(rows) = result else {
                panic!("expected exact search result");
            };
            assert_eq!(
                test_util::row_addrs(&rows.true_rows()),
                expected_rows(true_indices)
            );
            assert_eq!(
                test_util::row_addrs(rows.null_rows()),
                expected_rows(if track_nulls { null_indices } else { &[] })
            );
        }
    }

    #[tokio::test]
    async fn test_bitmap_null_handling_in_queries() {
        // Test that bitmap index correctly returns null_list for queries
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // Row id -> value: 0 -> 0, 1 -> 5, 2 -> null. Listed value-sorted,
        // nulls first, as `build_index_map` requires; row id order need not
        // match value order.
        let batch = record_batch!(
            ("value", Int64, [None, Some(0), Some(5)]),
            ("_rowaddr", UInt64, [2, 0, 1])
        )
        .unwrap();
        let schema = batch.schema();
        let stream = stream::once(async move { Ok(batch) });
        let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));

        // Train and write the bitmap index
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        let cache = LanceCache::with_capacity(1024 * 1024);
        let index = BitmapIndex::load(store.clone(), None, &cache, true)
            .await
            .unwrap();

        // Test 1: A caller that does not need NULL bookkeeping should receive
        // the same true rows without cloning the null bitmap.
        let query = SargableQuery::Equals(ScalarValue::Int64(Some(5)));
        let result = index
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        match result {
            SearchResult::Exact(row_ids) => {
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![1]);
                assert!(row_ids.null_rows().is_empty());
            }
            _ => panic!("Expected Exact search result"),
        }

        // The existing API keeps NULL rows for three-valued logic.
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_ids) => {
                let actual_rows: Vec<u64> = row_ids
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![1], "Should find row 1 where value == 5");

                let null_row_ids = row_ids.null_rows();
                // Check that null_row_ids contains row 2
                assert!(!null_row_ids.is_empty(), "null_row_ids should be Some");
                let null_rows: Vec<u64> =
                    null_row_ids.row_addrs().unwrap().map(u64::from).collect();
                assert_eq!(null_rows, vec![2], "Should report row 2 as null");
            }
            _ => panic!("Expected Exact search result"),
        }
        let entries_after_value_lookup = cache.size().await;

        // Test 2: Search for null values - should return allow=[2], null=None
        let query = SargableQuery::IsNull();
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_addrs) => {
                let actual_rows: Vec<u64> = row_addrs
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(
                    actual_rows,
                    vec![2],
                    "IsNull should find row 2 where value is null"
                );

                let null_row_ids = row_addrs.null_rows();
                // When querying FOR nulls, null_row_ids should be None (nulls are the TRUE result)
                assert!(
                    null_row_ids.is_empty(),
                    "null_row_ids should be None for IsNull query"
                );
            }
            _ => panic!("Expected Exact search result"),
        }
        assert_eq!(
            cache.size().await,
            entries_after_value_lookup,
            "null bitmap lookup should bypass the per-value cache"
        );

        // Test 3: Range query - should return matching rows and null_list
        let query = SargableQuery::Range(
            std::ops::Bound::Included(ScalarValue::Int64(Some(0))),
            std::ops::Bound::Included(ScalarValue::Int64(Some(3))),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();

        match result {
            SearchResult::Exact(row_addrs) => {
                let actual_rows: Vec<u64> = row_addrs
                    .true_rows()
                    .row_addrs()
                    .unwrap()
                    .map(u64::from)
                    .collect();
                assert_eq!(actual_rows, vec![0], "Should find row 0 where value == 0");

                // Should report row 2 as null
                let null_row_ids = row_addrs.null_rows();
                assert!(!null_row_ids.is_empty(), "null_row_ids should be Some");
                let null_rows: Vec<u64> =
                    null_row_ids.row_addrs().unwrap().map(u64::from).collect();
                assert_eq!(null_rows, vec![2], "Should report row 2 as null");
            }
            _ => panic!("Expected Exact search result"),
        }
    }

    /// Merging bitmap segments must equal a single build over the same rows,
    /// including the null bitmap, which lives outside `index_map`. The
    /// deprecated `merge_bitmap_indices` must produce the same file.
    #[tokio::test]
    #[allow(deprecated)]
    async fn test_bitmap_segment_merge_matches_single_build() {
        let values: Vec<Option<String>> = (0..600)
            .map(|i| {
                if i % 13 == 0 {
                    None
                } else {
                    Some(format!("v-{:03}", i % 50))
                }
            })
            .collect();

        async fn build(
            values: &[Option<String>],
            offset: u64,
        ) -> (TempObjDir, Arc<dyn IndexStore>) {
            let (tmpdir, store) = test_util::index_store();
            let stream = utf8_value_stream(
                values.iter().cloned(),
                (0..values.len() as u64).map(|i| i + offset),
            );
            BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
                .await
                .unwrap();
            (tmpdir, store)
        }

        let (_all_dir, all_store) = build(&values, 0).await;
        let expected = read_bitmap_contents(all_store.as_ref()).await;
        assert!(
            expected.iter().any(|(key, _)| key.is_none()),
            "fixture must exercise the null bitmap"
        );

        let (_left_dir, left_store) = build(&values[..300], 0).await;
        let (_right_dir, right_store) = build(&values[300..], 300).await;
        let left = BitmapIndex::load(left_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let right = BitmapIndex::load(right_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[left.clone(), right.clone()],
            value_row_addr_stream(&[]),
            dest_store.as_ref(),
            &[None, None],
        )
        .await
        .unwrap();
        assert_eq!(expected, read_bitmap_contents(dest_store.as_ref()).await);

        let (_shim_dir, shim_store) = test_util::index_store();
        merge_bitmap_indices(
            &[left, right],
            shim_store.as_ref(),
            crate::progress::noop_progress(),
        )
        .await
        .unwrap();
        assert_eq!(expected, read_bitmap_contents(shim_store.as_ref()).await);
    }

    fn addr(fragment: u32, offset: u32) -> u64 {
        RowAddress::new_from_parts(fragment, offset).into()
    }

    /// `utf8_value_stream` over `(value, row_addr)` pairs.
    fn value_row_addr_stream(rows: &[(Option<&str>, u64)]) -> SendableRecordBatchStream {
        utf8_value_stream(
            rows.iter().map(|(value, _)| *value),
            rows.iter().map(|(_, row_addr)| *row_addr),
        )
    }

    /// The Boolean counterpart of [`utf8_value_stream`], likewise sorted.
    fn bool_value_row_addr_stream(rows: &[(Option<bool>, u64)]) -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Boolean, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(BooleanArray::from_iter(
                    rows.iter().map(|(value, _)| *value),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    rows.iter().map(|(_, row_addr)| *row_addr),
                )),
            ],
        )
        .unwrap();
        let batch = sort_batch_by_value(&batch);
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ))
    }

    /// Train a standalone bitmap segment over `data`, keeping its temp dir alive.
    async fn train_bitmap_segment_from(
        data: SendableRecordBatchStream,
    ) -> (TempObjDir, Arc<BitmapIndex>) {
        let (tmpdir, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(data, store.as_ref())
            .await
            .unwrap();
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        (tmpdir, index)
    }

    async fn train_bitmap_segment(rows: &[(Option<&str>, u64)]) -> (TempObjDir, Arc<BitmapIndex>) {
        train_bitmap_segment_from(value_row_addr_stream(rows)).await
    }

    async fn search_addrs_for(index: &BitmapIndex, query: SargableQuery) -> Vec<u64> {
        let SearchResult::Exact(selection) =
            index.search(&query, &NoOpMetricsCollector).await.unwrap()
        else {
            panic!("expected an exact bitmap search result");
        };
        let mut addrs = selection
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(u64::from)
            .collect::<Vec<_>>();
        addrs.sort_unstable();
        addrs
    }

    async fn search_addrs(index: &BitmapIndex, value: Option<&str>) -> Vec<u64> {
        let query = match value {
            Some(value) => SargableQuery::Equals(ScalarValue::Utf8(Some(value.to_string()))),
            None => SargableQuery::IsNull(),
        };
        search_addrs_for(index, query).await
    }

    async fn search_bool_addrs(index: &BitmapIndex, value: Option<bool>) -> Vec<u64> {
        let query = match value {
            Some(value) => SargableQuery::Equals(ScalarValue::Boolean(Some(value))),
            None => SargableQuery::IsNull(),
        };
        search_addrs_for(index, query).await
    }

    /// Boolean columns are trained and updated from unordered input; others stay value-sorted.
    #[tokio::test]
    async fn test_bitmap_boolean_training_order() {
        let ordering = |data_type| {
            BitmapIndexPlugin
                .new_training_request("", &Field::new("v", data_type, true))
                .unwrap()
                .criteria()
                .ordering
        };
        assert_eq!(ordering(DataType::Boolean), TrainingOrdering::None);
        assert_eq!(ordering(DataType::Utf8), TrainingOrdering::Values);

        let (_bool_dir, bool_index) =
            train_bitmap_segment_from(bool_value_row_addr_stream(&[(Some(true), addr(0, 0))]))
                .await;
        assert_eq!(
            bool_index.update_criteria().data_criteria.ordering,
            TrainingOrdering::None
        );
        let (_utf8_dir, utf8_index) = train_bitmap_segment(&[(Some("a"), addr(0, 0))]).await;
        assert_eq!(
            utf8_index.update_criteria().data_criteria.ordering,
            TrainingOrdering::Values
        );
    }

    type BoolRows = Vec<(Option<bool>, u64)>;

    /// Boolean training data arrives unsorted and across batches, for a fresh
    /// build (`old`) and an update of that build with `new`.
    #[rstest]
    #[case::mixed(
        vec![
            vec![(Some(true), addr(0, 0)), (None, addr(0, 1))],
            vec![(Some(false), addr(0, 2)), (Some(true), addr(0, 3))],
        ],
        vec![
            vec![(Some(false), addr(1, 0)), (None, addr(1, 1))],
            vec![(Some(true), addr(1, 2)), (Some(false), addr(1, 3))],
        ],
    )]
    #[case::all_nulls(
        vec![vec![(None, addr(0, 0))], vec![(None, addr(0, 1))]],
        vec![vec![(None, addr(1, 0))]],
    )]
    #[case::only_true(
        vec![vec![(Some(true), addr(0, 0)), (Some(true), addr(0, 1))]],
        vec![vec![(Some(true), addr(1, 0))]],
    )]
    #[case::only_false(
        vec![vec![(Some(false), addr(0, 0))]],
        vec![vec![(Some(false), addr(1, 0)), (Some(false), addr(1, 1))]],
    )]
    #[case::nulls_and_true(
        vec![vec![(Some(true), addr(0, 0)), (None, addr(0, 1))]],
        vec![vec![(None, addr(1, 0)), (Some(true), addr(1, 1))]],
    )]
    #[case::empty(vec![], vec![])]
    #[case::empty_new(
        vec![vec![(Some(false), addr(0, 0)), (None, addr(0, 1)), (Some(true), addr(0, 2))]],
        vec![],
    )]
    #[case::old_only_false_and_nulls(
        vec![vec![(Some(false), addr(0, 0)), (None, addr(0, 1))], vec![(Some(true), addr(0, 2))]],
        vec![vec![(Some(true), addr(1, 0))]],
    )]
    #[case::old_only_true_and_nulls(
        vec![vec![(Some(true), addr(0, 0)), (None, addr(0, 1))], vec![(Some(false), addr(0, 2))]],
        vec![vec![(Some(false), addr(1, 0))]],
    )]
    #[tokio::test]
    async fn test_bitmap_boolean_unsorted_input(
        #[case] old_batches: Vec<BoolRows>,
        #[case] new_batches: Vec<BoolRows>,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Boolean, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let unsorted = |batches: &[BoolRows]| -> SendableRecordBatchStream {
            let batches = batches
                .iter()
                .map(|rows| {
                    RecordBatch::try_new(
                        schema.clone(),
                        vec![
                            Arc::new(BooleanArray::from_iter(
                                rows.iter().map(|(value, _)| *value),
                            )),
                            Arc::new(UInt64Array::from_iter_values(
                                rows.iter().map(|(_, addr)| *addr),
                            )),
                        ],
                    )
                })
                .collect::<Vec<_>>();
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::iter(batches.into_iter().map(|batch| batch.map_err(Into::into))),
            ))
        };
        let expected = |batches: &[&[BoolRows]], key: Option<bool>| {
            let mut addrs = batches
                .iter()
                .flat_map(|side| side.iter().flatten())
                .filter(|(value, _)| *value == key)
                .map(|(_, addr)| *addr)
                .collect::<Vec<_>>();
            addrs.sort_unstable();
            addrs
        };
        let keys = [None, Some(false), Some(true)];

        let (_old_dir, old) = train_bitmap_segment_from(unsorted(&old_batches)).await;
        for key in keys {
            assert_eq!(
                search_bool_addrs(&old, key).await,
                expected(&[&old_batches], key),
                "fresh build, key {key:?}"
            );
        }

        let (_dest_dir, dest_store) = test_util::index_store();
        old.update(unsorted(&new_batches), dest_store.as_ref(), None)
            .await
            .unwrap();
        let updated = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        for key in keys {
            assert_eq!(
                search_bool_addrs(&updated, key).await,
                expected(&[&old_batches, &new_batches], key),
                "update, key {key:?}"
            );
        }
    }

    /// A 4-way segment merge: three contributing segments plus one whose filter
    /// keeps nothing, one deleted row masked by a row-id allow-list, nulls on
    /// two segments, and a new-data stream on top.
    #[tokio::test]
    async fn test_bitmap_merge_k_segments() {
        let (_dir0, seg0) = train_bitmap_segment(&[
            (Some("red"), addr(0, 0)),
            (Some("red"), addr(0, 1)),
            (Some("blue"), addr(0, 2)),
            (None, addr(0, 3)),
        ])
        .await;
        let (_dir1, seg1) = train_bitmap_segment(&[
            (Some("blue"), addr(1, 0)),
            (Some("green"), addr(1, 1)),
            (Some("red"), addr(1, 2)),
        ])
        .await;
        let (_dir2, seg2) = train_bitmap_segment(&[
            (Some("yellow"), addr(2, 0)),
            (Some("red"), addr(2, 1)),
            (None, addr(2, 2)),
        ])
        .await;
        let (_dir3, seg3) = train_bitmap_segment(&[(Some("purple"), addr(4, 0))]).await;

        // seg1's row (1,2) is deleted: the allow-list omits it.
        let mut still_valid = RowAddrTreeMap::new();
        still_valid.insert(addr(1, 0));
        still_valid.insert(addr(1, 1));
        // seg3 covers a compacted-away fragment, so it keeps nothing at all.
        let filters = vec![
            None,
            Some(OldIndexDataFilter::RowIds(still_valid)),
            None,
            Some(OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::new(),
                to_remove: RoaringBitmap::from_iter([4u32]),
            }),
        ];

        let new_rows = [(Some("green"), addr(3, 0)), (Some("blue"), addr(3, 1))];
        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[seg0.clone(), seg1.clone(), seg2.clone(), seg3.clone()],
            value_row_addr_stream(&new_rows),
            dest_store.as_ref(),
            &filters,
        )
        .await
        .unwrap();
        let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Every value the sources knew about, minus the two filtered-out sources'
        // contributions, plus the new data.
        for value in [
            Some("red"),
            Some("blue"),
            Some("green"),
            Some("yellow"),
            None,
        ] {
            let mut expected = Vec::new();
            for segment in [&seg0, &seg1, &seg2] {
                expected.extend(search_addrs(segment, value).await);
            }
            expected.retain(|a| *a != addr(1, 2));
            for (new_value, new_addr) in new_rows {
                if new_value == value {
                    expected.push(new_addr);
                }
            }
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(
                search_addrs(&merged, value).await,
                expected,
                "merged postings differ for {value:?}"
            );
        }

        // The deleted row and the kept-nothing segment leave no trace.
        assert!(
            !search_addrs(&merged, Some("red"))
                .await
                .contains(&addr(1, 2))
        );
        assert!(search_addrs(&merged, Some("purple")).await.is_empty());
        assert_eq!(merged.index_map.len(), 4);
    }

    /// A K-way merge with no new data at all: pure consolidation.
    #[tokio::test]
    async fn test_bitmap_merge_k_segments_without_new_data() {
        let (_dir0, seg0) = train_bitmap_segment(&[(Some("a"), addr(0, 0))]).await;
        let (_dir1, seg1) = train_bitmap_segment(&[(Some("b"), addr(1, 0))]).await;
        let (_dir2, seg2) =
            train_bitmap_segment(&[(Some("a"), addr(2, 0)), (None, addr(2, 1))]).await;

        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[seg0, seg1, seg2],
            value_row_addr_stream(&[]),
            dest_store.as_ref(),
            &[None, None, None],
        )
        .await
        .unwrap();
        let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(
            search_addrs(&merged, Some("a")).await,
            vec![addr(0, 0), addr(2, 0)]
        );
        assert_eq!(search_addrs(&merged, Some("b")).await, vec![addr(1, 0)]);
        assert_eq!(search_addrs(&merged, None).await, vec![addr(2, 1)]);
    }

    /// A K-way merge where the NEW data stream also contains nulls: the null run
    /// (sorted first) must pull in every old segment's null_map exactly once,
    /// respecting per-segment filters, and not emit a second null entry.
    #[tokio::test]
    async fn test_bitmap_merge_k_segments_with_new_nulls() {
        let (_dir0, seg0) = train_bitmap_segment(&[
            (Some("red"), addr(0, 0)),
            (None, addr(0, 1)),
            (None, addr(0, 2)),
        ])
        .await;
        let (_dir1, seg1) =
            train_bitmap_segment(&[(Some("blue"), addr(1, 0)), (None, addr(1, 1))]).await;
        // seg2's null survives, so two old segments contribute nulls and the fold
        // cannot pass by reading only the first.
        let (_dir2, seg2) =
            train_bitmap_segment(&[(Some("green"), addr(2, 0)), (None, addr(2, 1))]).await;

        // seg1's null row (1,1) is deleted: the allow-list omits it.
        let mut still_valid = RowAddrTreeMap::new();
        still_valid.insert(addr(1, 0));
        let filters = vec![None, Some(OldIndexDataFilter::RowIds(still_valid)), None];

        let new_rows = [
            (None, addr(3, 0)),
            (Some("red"), addr(3, 1)),
            (None, addr(3, 2)),
        ];
        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[seg0, seg1, seg2],
            value_row_addr_stream(&new_rows),
            dest_store.as_ref(),
            &filters,
        )
        .await
        .unwrap();
        let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(
            search_addrs(&merged, None).await,
            vec![addr(0, 1), addr(0, 2), addr(2, 1), addr(3, 0), addr(3, 2)]
        );
        assert_eq!(
            search_addrs(&merged, Some("red")).await,
            vec![addr(0, 0), addr(3, 1)]
        );
        assert_eq!(search_addrs(&merged, Some("blue")).await, vec![addr(1, 0)]);
        assert_eq!(search_addrs(&merged, Some("green")).await, vec![addr(2, 0)]);
        assert_eq!(merged.index_map.len(), 3, "nulls must not enter index_map");
    }

    /// A K-way merge over a Boolean key column, the shape of a flag column whose
    /// full rescan is the most expensive relative to the index it produces.
    #[tokio::test]
    async fn test_bitmap_merge_k_segments_boolean_keys() {
        let (_dir0, seg0) = train_bitmap_segment_from(bool_value_row_addr_stream(&[
            (Some(true), addr(0, 0)),
            (Some(false), addr(0, 1)),
            (None, addr(0, 2)),
        ]))
        .await;
        let (_dir1, seg1) = train_bitmap_segment_from(bool_value_row_addr_stream(&[
            (Some(false), addr(1, 0)),
            (Some(true), addr(1, 1)),
        ]))
        .await;
        let (_dir2, seg2) =
            train_bitmap_segment_from(bool_value_row_addr_stream(&[(Some(true), addr(2, 0))]))
                .await;

        let new_rows = [(Some(false), addr(3, 0)), (None, addr(3, 1))];
        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[seg0, seg1, seg2],
            bool_value_row_addr_stream(&new_rows),
            dest_store.as_ref(),
            &[None, None, None],
        )
        .await
        .unwrap();
        let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(
            search_bool_addrs(&merged, Some(true)).await,
            vec![addr(0, 0), addr(1, 1), addr(2, 0)]
        );
        assert_eq!(
            search_bool_addrs(&merged, Some(false)).await,
            vec![addr(0, 1), addr(1, 0), addr(3, 0)]
        );
        assert_eq!(
            search_bool_addrs(&merged, None).await,
            vec![addr(0, 2), addr(3, 1)]
        );
        assert_eq!(merged.value_type, DataType::Boolean);
    }

    /// Does `filter` keep `row_addr`? Mirrors
    /// [`OldIndexDataFilter::retain_old_rows`], deliberately reimplemented so
    /// the oracle below is independent of the merge.
    fn oracle_keeps(filter: &Option<OldIndexDataFilter>, row_addr: u64) -> bool {
        match filter {
            Some(OldIndexDataFilter::Fragments { to_keep, .. }) => {
                to_keep.contains(RowAddress::from(row_addr).fragment_id())
            }
            Some(OldIndexDataFilter::RowIds(valid)) => valid.contains(row_addr),
            Some(OldIndexDataFilter::RowAddresses {
                to_keep,
                deleted_rows,
                ..
            }) => {
                to_keep.contains(RowAddress::from(row_addr).fragment_id())
                    && !deleted_rows.contains(row_addr)
            }
            None => true,
        }
    }

    /// The merge's contract is that its output is the union of its filtered inputs.
    /// Check exactly that against a brute-force union over many pseudo-random
    /// shapes: 1-4 segments over a small vocabulary and address space so keys and
    /// row addresses collide across segments, every filter variant including ones
    /// that keep nothing, and nulls on either side.
    ///
    /// Assertions read `index_map`/`null_map` rather than `search`, to compare what
    /// the merge wrote and not how a query later resolves a row that is both null
    /// and non-null.
    #[tokio::test]
    async fn test_bitmap_merge_matches_brute_force_union() {
        const VOCAB: [&str; 5] = ["a", "b", "c", "d", "e"];
        const FRAGMENTS: u32 = 4;

        for seed in 0..200u64 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let rand_row = |rng: &mut SmallRng| {
                let value = rng
                    .random_bool(0.8)
                    .then(|| VOCAB[rng.random_range(0..VOCAB.len())]);
                let row_addr = addr(rng.random_range(0..FRAGMENTS), rng.random_range(0..8u32));
                (value, row_addr)
            };

            let num_segments = rng.random_range(1..=4usize);
            let mut segment_rows = Vec::with_capacity(num_segments);
            let mut filters = Vec::with_capacity(num_segments);
            for _ in 0..num_segments {
                let rows = (0..rng.random_range(1..=8))
                    .map(|_| rand_row(&mut rng))
                    .collect::<Vec<_>>();
                filters.push(match rng.random_range(0..5) {
                    0 => None,
                    1 => Some(OldIndexDataFilter::Fragments {
                        // The bitmap merge reads only `to_keep`.
                        to_keep: (0..FRAGMENTS).filter(|_| rng.random_bool(0.6)).collect(),
                        to_remove: RoaringBitmap::new(),
                    }),
                    2 => Some(OldIndexDataFilter::RowIds(
                        rows.iter()
                            .filter(|_| rng.random_bool(0.6))
                            .map(|(_, row_addr)| *row_addr)
                            .collect(),
                    )),
                    3 => Some(OldIndexDataFilter::RowAddresses {
                        to_keep: (0..FRAGMENTS).filter(|_| rng.random_bool(0.6)).collect(),
                        to_remove: RoaringBitmap::new(),
                        deleted_rows: rows
                            .iter()
                            .filter(|_| rng.random_bool(0.4))
                            .map(|(_, row_addr)| *row_addr)
                            .collect(),
                    }),
                    _ => Some(OldIndexDataFilter::Fragments {
                        to_keep: RoaringBitmap::new(),
                        to_remove: RoaringBitmap::new(),
                    }),
                });
                segment_rows.push(rows);
            }
            let new_rows = (0..rng.random_range(0..=6))
                .map(|_| rand_row(&mut rng))
                .collect::<Vec<_>>();

            // Brute-force union: surviving old rows plus every new row.
            let mut expected: HashMap<Option<&str>, RowAddrTreeMap> = HashMap::new();
            for (rows, filter) in segment_rows.iter().zip(&filters) {
                for (value, row_addr) in rows {
                    if oracle_keeps(filter, *row_addr) {
                        expected.entry(*value).or_default().insert(*row_addr);
                    }
                }
            }
            for (value, row_addr) in &new_rows {
                expected.entry(*value).or_default().insert(*row_addr);
            }

            let mut segments = Vec::with_capacity(num_segments);
            let mut _dirs = Vec::with_capacity(num_segments);
            for rows in &segment_rows {
                let (dir, segment) = train_bitmap_segment(rows).await;
                _dirs.push(dir);
                segments.push(segment);
            }

            let (_dest_dir, dest_store) = test_util::index_store();
            BitmapIndex::merge_segments(
                &segments,
                value_row_addr_stream(&new_rows),
                dest_store.as_ref(),
                &filters,
            )
            .await
            .unwrap();
            let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap();

            // Exactly the keys with at least one surviving row are materialised:
            // a key whose rows were all filtered out is not written.
            for value in VOCAB {
                let key = OrderableScalarValue(ScalarValue::Utf8(Some(value.to_string())));
                let want = expected.get(&Some(value)).cloned().unwrap_or_default();
                let got = merged.load_bitmap(&key, None).await.unwrap();
                assert_eq!(*got, want, "seed {seed}: row sets differ for {value:?}");
                assert_eq!(
                    merged.index_map.contains_key(&key),
                    !want.is_empty(),
                    "seed {seed}: key {value:?} materialised iff it has rows"
                );
            }
            assert_eq!(
                *merged.null_map,
                expected.get(&None).cloned().unwrap_or_default(),
                "seed {seed}: null row sets differ"
            );
        }
    }

    /// A key whose every row the filter removes must not be materialised: `load`
    /// builds `index_map` from the keys column alone, so it would come back as a
    /// live directory entry that nothing prunes.
    #[tokio::test]
    async fn test_bitmap_merge_drops_emptied_keys() {
        let (_dir, segment) = train_bitmap_segment(&[
            (Some("kept"), addr(0, 0)),
            (Some("gone"), addr(5, 0)),
            (None, addr(5, 1)),
        ])
        .await;

        // Fragment 5 is retired, so "gone" and the null row lose every row.
        let filters = vec![Some(OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([0u32]),
            to_remove: RoaringBitmap::from_iter([5u32]),
        })];

        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[segment],
            value_row_addr_stream(&[]),
            dest_store.as_ref(),
            &filters,
        )
        .await
        .unwrap();
        let merged = BitmapIndex::load(dest_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(
            merged
                .index_map
                .keys()
                .map(|key| key.0.to_string())
                .collect::<Vec<_>>(),
            vec!["kept"],
            "an emptied key must not be materialised"
        );
        assert_eq!(search_addrs(&merged, Some("kept")).await, vec![addr(0, 0)]);
        assert!(
            merged.null_map.is_empty(),
            "an emptied null row must not be materialised"
        );
    }

    /// A merge must not populate the index cache with the source segments' row
    /// sets: it reads each one once, and the commit that follows retires those
    /// segments, so the entries would only evict live ones.
    #[tokio::test]
    async fn test_bitmap_merge_does_not_cache_source_bitmaps() {
        let cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(cache.clone()),
        ));
        BitmapIndexPlugin::train_bitmap_index(
            value_row_addr_stream(&[(Some("red"), addr(0, 0)), (Some("blue"), addr(0, 1))]),
            store.as_ref(),
        )
        .await
        .unwrap();
        let segment = BitmapIndex::load(store, None, &cache, true).await.unwrap();
        // Whatever `load` itself caches is the baseline; the merge must add
        // nothing on top of it.
        let after_load = cache.size().await;

        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            std::slice::from_ref(&segment),
            value_row_addr_stream(&[(Some("green"), addr(1, 0))]),
            dest_store.as_ref(),
            &[None],
        )
        .await
        .unwrap();
        assert_eq!(
            cache.size().await,
            after_load,
            "the merge cached the source segment's row sets"
        );

        // A query on the same segment still caches, so the bypass is scoped to
        // the merge rather than disabling caching for the index.
        let query = SargableQuery::Equals(ScalarValue::Utf8(Some("red".to_string())));
        segment.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert!(
            cache.size().await > after_load,
            "queries must still cache row sets"
        );
    }

    /// Unsorted input must be rejected. It would reopen a run for a key already
    /// written, and `load` keeps only the last file offset per key, so the earlier
    /// row set would vanish silently. Nulls may lead or trail, but only once.
    #[rstest]
    #[case::value_reappears(vec![Some("a"), Some("b"), Some("a")], "a follows b")]
    #[case::two_null_runs(vec![None, Some("a"), None], "more than one run of nulls")]
    // The null run must not reset the ordering: the non-null sequence on either
    // side of it is one sequence.
    #[case::value_reappears_across_null(vec![Some("a"), None, Some("a")], "a follows a")]
    #[case::value_descends_across_null(vec![Some("b"), None, Some("a")], "a follows b")]
    #[tokio::test]
    async fn test_bitmap_build_rejects_unsorted_input(
        #[case] values: Vec<Option<&str>>,
        #[case] expected: &str,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let row_addrs = (0..values.len() as u32)
            .map(|i| addr(0, i))
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(values)),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap();
        // Deliberately not sorted, unlike `utf8_value_stream`.
        let unsorted: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ));

        let (_tmpdir, store) = test_util::index_store();
        let Err(err) = BitmapIndexPlugin::train_bitmap_index(unsorted, store.as_ref()).await else {
            panic!("expected unsorted input to be rejected");
        };
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        let message = err.to_string();
        assert!(message.contains("sorted by value"), "{message}");
        assert!(message.contains(expected), "{message}");
    }

    /// The other side of the ordering check: valid input must still be accepted.
    /// The check runs in release builds, so a false rejection would fail
    /// `optimize_indices` outright. Nulls are collected separately from the value
    /// runs, so a single null run is correct whether it leads or trails, and the
    /// stream is hand-built rather than sorted here so the trailing run survives.
    #[rstest]
    #[case::nulls_first(
        vec![None, Some("a"), Some("a"), Some("b")],
        vec![(None, vec![0]), (Some("a"), vec![1, 2]), (Some("b"), vec![3])],
    )]
    #[case::nulls_last(
        vec![Some("a"), Some("a"), Some("b"), None],
        vec![(None, vec![3]), (Some("a"), vec![0, 1]), (Some("b"), vec![2])],
    )]
    #[tokio::test]
    async fn test_bitmap_build_accepts_sorted_input(
        #[case] values: Vec<Option<&str>>,
        #[case] expected: Vec<(Option<&str>, Vec<u32>)>,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let row_addrs = (0..values.len() as u32)
            .map(|i| addr(0, i))
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(values)),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap();
        let sorted: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ));

        let (_tmpdir, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(sorted, store.as_ref())
            .await
            .unwrap();

        let expected = expected
            .into_iter()
            .map(|(key, offsets)| {
                (
                    key.map(str::to_string),
                    offsets.into_iter().map(|i| addr(0, i)).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(read_bitmap_contents(store.as_ref()).await, expected);
    }

    /// Merges and remaps read each sorted source in one pass over its file: a
    /// handful of object store requests whatever the key count, instead of at
    /// least one request per key, which on a high-cardinality column is tens of
    /// millions of sequential round trips.
    #[rstest]
    #[case::byte_splitting(ConcreteFileVersion::V2_0)]
    #[case::row_count_only(ConcreteFileVersion::V2_2)]
    #[tokio::test]
    async fn test_bitmap_merge_and_remap_read_sources_sequentially(
        #[case] version: ConcreteFileVersion,
    ) {
        const KEYS: u64 = 2_000;

        async fn build(
            storage: &Arc<Storage>,
            first_row: u64,
            version: ConcreteFileVersion,
        ) -> (TempObjDir, Arc<BitmapIndex>) {
            let tmpdir = TempObjDir::default();
            let store = Arc::new(LanceIndexStore::with_format_version(
                storage.clone(),
                tmpdir.clone(),
                Arc::new(LanceCache::no_cache()),
                version,
            ));
            let values = (0..KEYS).map(|i| Some(format!("k-{i:05}")));
            let stream = utf8_value_stream(values, (0..KEYS).map(|i| first_row + i));
            BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
                .await
                .unwrap();
            let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap();
            (tmpdir, index)
        }

        let storage = Arc::new(Storage::local());
        let (_left_dir, left) = build(&storage, 0, version).await;
        let (_right_dir, right) = build(&storage, KEYS, version).await;

        // Baseline: loading the bitmaps one key at a time costs a request per key.
        storage.io_stats_incremental();
        for key in left.index_map.keys() {
            left.load_bitmap(key, None).await.unwrap();
        }
        let per_key_iops = storage.io_stats_incremental().read_iops;
        assert!(
            per_key_iops >= KEYS,
            "expected >= {KEYS} requests for per-key reads, got {per_key_iops}"
        );

        // Delete the first key and move the last key in a later batch.
        let mapping = RowAddrRemap::direct(HashMap::from([(0, None), (KEYS - 1, Some(KEYS))]));
        let (_remap_dir, remap_store) = test_util::index_store();
        storage.io_stats_incremental();
        left.remap(&mapping, remap_store.as_ref()).await.unwrap();
        let remap_iops = storage.io_stats_incremental().read_iops;
        assert!(
            remap_iops < KEYS / 100,
            "remapping {KEYS} keys issued {remap_iops} requests (per-key path: {per_key_iops})"
        );
        let expected: Vec<_> = (1..KEYS)
            .map(|i| {
                (
                    Some(format!("k-{i:05}")),
                    vec![if i == KEYS - 1 { KEYS } else { i }],
                )
            })
            .collect();
        assert_eq!(expected, read_bitmap_contents(remap_store.as_ref()).await);

        // Small postings share a batch, whatever ends one before its offsets overflow.
        {
            let mut reader = SequentialBitmapReader::open_if_sorted(&left)
                .await
                .unwrap()
                .unwrap();
            reader.read(0).await.unwrap();
            assert!(reader.batch_end > 1);
        }

        let (_dest_dir, dest_store) = test_util::index_store();
        storage.io_stats_incremental();
        BitmapIndex::merge_segments(
            &[left, right],
            utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
            dest_store.as_ref(),
            &[None, None],
        )
        .await
        .unwrap();
        let merge_iops = storage.io_stats_incremental().read_iops;
        assert!(
            merge_iops < KEYS / 100,
            "merging two sources of {KEYS} keys issued {merge_iops} requests \
             (per-key path: {per_key_iops} for one source)"
        );

        let expected: Vec<(Option<String>, Vec<u64>)> = (0..KEYS)
            .map(|i| (Some(format!("k-{i:05}")), vec![i, KEYS + i]))
            .collect();
        assert_eq!(expected, read_bitmap_contents(dest_store.as_ref()).await);
    }

    #[tokio::test]
    async fn test_wide_bitmap_merge_does_not_pin_source_files() {
        let keys = MERGE_BITMAP_BATCH_ROWS + 1;
        let mut dirs = Vec::new();
        let mut sources = Vec::new();
        for source in 0..=MAX_OPEN_LOCAL_MERGE_SOURCES as u64 {
            let (dir, store) = test_util::index_store();
            let values = (0..keys).map(|i| Some(format!("k-{i:05}")));
            let stream = utf8_value_stream(values, (0..keys).map(|i| source * keys + i));
            BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
                .await
                .unwrap();
            let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
                .await
                .unwrap();
            dirs.push(dir);
            sources.push(index);
        }

        let (_dir, dest) = test_util::index_store();
        BitmapIndex::merge_segments(
            &sources,
            utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
            dest.as_ref(),
            &vec![None; sources.len()],
        )
        .await
        .unwrap();
        for index in &sources {
            assert!(index.lazy_reader.index_reader.lock().await.is_none());
        }
        let expected = (0..keys)
            .map(|i| {
                (
                    Some(format!("k-{i:05}")),
                    (0..sources.len() as u64)
                        .map(|source| source * keys + i)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(read_bitmap_contents(dest.as_ref()).await, expected);
    }

    #[tokio::test]
    async fn bitmap_window_reads_postings_across_a_decoder_split() -> Result<()> {
        struct SplitReader;
        #[async_trait]
        impl IndexReader for SplitReader {
            async fn read_range_stream(
                &self,
                range: std::ops::Range<usize>,
                projection: Option<&[&str]>,
                batch_size: u64,
                _: u32,
            ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
                assert_eq!(range, 8..12);
                assert_eq!(projection, Some(&["bitmaps"][..]));
                assert_eq!(batch_size, 4);
                let mut batches = Vec::new();
                for start in [8, 10] {
                    let mut builder = BinaryBuilder::new();
                    for row in start..start + 2 {
                        let mut bytes = Vec::new();
                        RowAddrTreeMap::from_iter([row]).serialize_into(&mut bytes)?;
                        builder.append_value(bytes);
                    }
                    batches.push(RecordBatch::try_from_iter([(
                        "bitmaps",
                        Arc::new(builder.finish()) as ArrayRef,
                    )])?);
                }
                Ok(Box::pin(lance_io::stream::RecordBatchStreamAdapter::new(
                    batches[0].schema(),
                    stream::iter(batches.into_iter().map(Ok)),
                )))
            }
            fn guarantees_byte_splitting(&self) -> bool {
                true
            }
            async fn read_record_batch(&self, _: u64, _: u64) -> Result<RecordBatch> {
                unreachable!()
            }
            async fn read_range(
                &self,
                _: std::ops::Range<usize>,
                _: Option<&[&str]>,
            ) -> Result<RecordBatch> {
                unreachable!()
            }
            async fn num_batches(&self, _: u64) -> u32 {
                unreachable!()
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                unreachable!()
            }
            fn num_rows(&self) -> usize {
                12
            }
        }
        let window = BitmapWindow::load(&SplitReader, 8..12).await?;
        for row in [10, 9, 11, 8] {
            assert_eq!(window.bitmap(row)?, RowAddrTreeMap::from_iter([row as u64]));
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_value_bitmaps_uses_byte_aware_batch_rows() {
        // V2.1+ lookup files split by row count alone. The reader takes a byte
        // limit for them, and falls back to one posting at a time without it.
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        ));
        BitmapIndexPlugin::train_bitmap_index(
            utf8_value_stream([Some("a"), Some("b"), Some("c"), None], [0, 1, 2, 3]),
            store.as_ref(),
        )
        .await
        .unwrap();
        let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await.unwrap();
        assert!(
            !reader.guarantees_byte_splitting(),
            "current BITMAP lookup files split by row count alone"
        );
        let batches = stream_lookup_rows(reader.as_ref(), 0..4, &["bitmaps"], 4096, 1)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1, "small postings share a batch");

        struct RecordingReader {
            inner: Arc<dyn IndexReader>,
            batch_sizes: std::sync::Mutex<Vec<u64>>,
        }

        #[async_trait]
        impl IndexReader for RecordingReader {
            async fn read_range_stream(
                &self,
                range: std::ops::Range<usize>,
                projection: Option<&[&str]>,
                batch_size: u64,
                batch_readahead: u32,
            ) -> Result<Pin<Box<dyn RecordBatchStream>>> {
                self.batch_sizes.lock().unwrap().push(batch_size);
                self.inner
                    .read_range_stream(range, projection, batch_size, batch_readahead)
                    .await
            }
            fn guarantees_byte_splitting(&self) -> bool {
                self.inner.guarantees_byte_splitting()
            }
            async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
                self.inner.read_record_batch(n, batch_size).await
            }
            async fn read_range(
                &self,
                range: std::ops::Range<usize>,
                projection: Option<&[&str]>,
            ) -> Result<RecordBatch> {
                self.inner.read_range(range, projection).await
            }
            async fn num_batches(&self, batch_size: u64) -> u32 {
                self.inner.num_batches(batch_size).await
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                self.inner.schema()
            }
            fn num_rows(&self) -> usize {
                self.inner.num_rows()
            }
        }

        let recording = RecordingReader {
            inner: reader,
            batch_sizes: std::sync::Mutex::new(Vec::new()),
        };
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        let decoded = index.decode_lookup_bitmaps(&recording).await.unwrap();
        assert_eq!(decoded.len(), 4);
        assert_eq!(*recording.batch_sizes.lock().unwrap(), vec![1]);

        let values = index.value_bitmaps().await.unwrap();
        assert_eq!(values.len(), 4);
    }

    #[tokio::test]
    async fn test_wide_bitmap_merge_streams_remote_source() {
        use lance_io::storage::BackendConfig;
        use lance_io::storage::{
            StorageParams, StorageProvider, StorageRegistry, providers::memory::MemoryStoreProvider,
        };
        use lance_io::utils::testing::{DelayConfig, DelayedBackend};

        const KEYS: u64 = 65_537;

        #[derive(Debug)]
        struct DelayedCloudMemoryProvider {
            delayed: std::sync::Mutex<Option<Arc<DelayedBackend>>>,
        }

        #[async_trait]
        impl StorageProvider for DelayedCloudMemoryProvider {
            async fn new_backend(
                &self,
                base_path: url::Url,
                params: &StorageParams,
            ) -> Result<BackendConfig> {
                let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
                let delayed = Arc::new(DelayedBackend::new(config.backend, DelayConfig::default()));
                *self.delayed.lock().unwrap() = Some(delayed.clone());
                config.backend = delayed;
                config.scheme = "s3".to_string();
                config.is_local = false;
                config.is_remote = true;
                config.block_size = 64 * 1024;
                config.io_parallelism = 64;
                config.list_is_lexically_ordered = true;
                Ok(config)
            }
        }

        let provider = Arc::new(DelayedCloudMemoryProvider {
            delayed: std::sync::Mutex::new(None),
        });
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("s3", provider.clone());
        let (remote, _) =
            Storage::from_uri_and_params(registry, "s3://bitmap-test/", &StorageParams::default())
                .await
                .unwrap();
        let throttle = provider.delayed.lock().unwrap().clone().unwrap();
        let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
        let store = LanceIndexStore::new(remote.clone(), Path::from("remote"), cache.clone());
        let stream = utf8_value_stream((0..KEYS).map(|i| Some(format!("k-{i:06}"))), 0..KEYS);
        let file = BitmapIndexPlugin::train_bitmap_index(stream, &store)
            .await
            .unwrap();
        let store = store.with_file_sizes(HashMap::from([(
            BITMAP_LOOKUP_NAME.to_owned(),
            file.size_bytes,
        )]));
        let cloud_source = BitmapIndex::load(Arc::new(store), None, &cache, true)
            .await
            .unwrap();

        // Enough local segments to require bounded readers even in a mixed merge.
        let mut dirs = Vec::new();
        let mut sources = vec![cloud_source];
        for n in 0..=MAX_OPEN_LOCAL_MERGE_SOURCES as u64 {
            let (dir, store) = test_util::index_store();
            let stream = utf8_value_stream([Some("local")], [KEYS + n]);
            BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
                .await
                .unwrap();
            sources.push(
                BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
                    .await
                    .unwrap(),
            );
            dirs.push(dir);
        }

        let (_dir, dest) = test_util::index_store();
        throttle
            .config_mut(|config| config.wait_get_per_call = std::time::Duration::from_millis(25));
        remote.io_stats_incremental();
        BitmapIndex::merge_segments(
            &sources,
            utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
            dest.as_ref(),
            &vec![None; sources.len()],
        )
        .await
        .unwrap();
        let remote_reads = remote.io_stats_incremental().read_iops;

        let output = read_bitmap_contents(dest.as_ref()).await;
        assert_eq!(output.len(), KEYS as usize + 1);
        for (i, (key, rows)) in output.iter().take(KEYS as usize).enumerate() {
            assert_eq!(key.as_ref().unwrap(), &format!("k-{i:06}"));
            assert_eq!(rows, &[i as u64]);
        }
        assert_eq!(
            output.last().unwrap(),
            &(
                Some("local".to_owned()),
                (KEYS..KEYS + sources.len() as u64 - 1).collect()
            )
        );
        for source in &sources[1..] {
            assert!(source.lazy_reader.index_reader.lock().await.is_none());
        }
        assert!(
            remote_reads < 20,
            "remote source required {remote_reads} reads"
        );
    }

    /// A lookup file whose rows are not in key order -- how LabelList wrote them
    /// before spill-based builds -- cannot be streamed, so the merge reads that
    /// source one key at a time and still produces the same result.
    #[tokio::test]
    async fn test_bitmap_merge_and_remap_read_unsorted_source_by_key() {
        let (_unsorted_dir, unsorted_store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(unsorted_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        for (key, row) in [("c", 2u64), ("a", 0), ("b", 1)] {
            writer
                .emit(
                    ScalarValue::Utf8(Some(key.to_string())),
                    &RowAddrTreeMap::from_iter([row]),
                )
                .await
                .unwrap();
        }
        writer.finish().await.unwrap();
        let unsorted = BitmapIndex::load(unsorted_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(!unsorted.rows_follow_key_order());

        let mapping = RowAddrRemap::direct(HashMap::from([(1, Some(11))]));
        let (_remap_dir, remap_store) = test_util::index_store();
        unsorted
            .remap(&mapping, remap_store.as_ref())
            .await
            .unwrap();
        assert_eq!(
            read_bitmap_contents(remap_store.as_ref()).await,
            vec![
                (Some("a".to_string()), vec![0]),
                (Some("b".to_string()), vec![11]),
                (Some("c".to_string()), vec![2]),
            ]
        );

        let (_sorted_dir, sorted_store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            utf8_value_stream([Some("a"), Some("b"), Some("d")], [10u64, 11, 12]),
            sorted_store.as_ref(),
        )
        .await
        .unwrap();
        let sorted = BitmapIndex::load(sorted_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(sorted.rows_follow_key_order());

        let (_dest_dir, dest_store) = test_util::index_store();
        BitmapIndex::merge_segments(
            &[unsorted, sorted],
            utf8_value_stream(std::iter::empty::<Option<&str>>(), std::iter::empty()),
            dest_store.as_ref(),
            &[None, None],
        )
        .await
        .unwrap();

        assert_eq!(
            read_bitmap_contents(dest_store.as_ref()).await,
            vec![
                (Some("a".to_string()), vec![0, 10]),
                (Some("b".to_string()), vec![1, 11]),
                (Some("c".to_string()), vec![2]),
                (Some("d".to_string()), vec![12]),
            ]
        );
    }

    /// The keys column counts toward the flush threshold, not just the bitmaps.
    /// A column with a very large number of tiny bitmaps used to buffer without
    /// limit: the old threshold charged the bitmap column only, so the keys could
    /// grow until the writer held gigabytes and their Arrow i32 offsets overflowed.
    #[tokio::test]
    async fn test_batch_writer_charges_keys_against_flush_threshold() {
        // Small enough to cross with a handful of keys; the production threshold
        // is MAX_BUFFERED_BYTES, which no test wants to write out.
        const THRESHOLD: usize = 4 * 1024;
        const NUM_KEYS: u64 = 64;

        let (_tmpdir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap()
                .with_max_buffered_bytes(THRESHOLD);

        // Every bitmap holds one row, so all the bitmaps together stay under the
        // threshold; only the keys can push the writer past it.
        for i in 0..NUM_KEYS {
            let key = format!("{i:08}{}", "k".repeat(512));
            writer
                .emit(
                    ScalarValue::Utf8(Some(key)),
                    &RowAddrTreeMap::from_iter([i]),
                )
                .await
                .unwrap();
        }
        assert!(
            writer.batches_written() > 1,
            "keys must be charged against the flush threshold, but the writer \
             buffered all {NUM_KEYS} keys in {} batch(es)",
            writer.batches_written()
        );
        writer.finish().await.unwrap();

        // Flushing part-way through must not disturb the file's contents.
        let contents = read_bitmap_contents(store.as_ref()).await;
        assert_eq!(contents.len() as u64, NUM_KEYS);
        for (idx, (key, addrs)) in contents.iter().enumerate() {
            let key = key.as_deref().expect("keys are non-null");
            assert_eq!(&key[..8], format!("{idx:08}"), "keys must stay ascending");
            assert_eq!(addrs, &vec![idx as u64]);
        }
    }

    /// `build_index_map` writes into a caller-owned writer, so a caller that needs
    /// its own global buffer in the same file can reuse the algorithm rather than
    /// reimplementing it. LabelList's `list_nulls` buffer is the reason this split
    /// exists.
    #[tokio::test]
    async fn test_build_index_map_writes_into_a_caller_owned_file() {
        let (_tmpdir, store) = test_util::index_store();
        let stream = utf8_value_stream([None, Some("a"), Some("b")], [0u64, 1, 2]);

        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        build_index_map(stream, Vec::new(), &mut writer, ROW_ADDR)
            .await
            .unwrap();
        writer
            .add_global_buffer("test:buffer".to_string(), Bytes::from_static(b"payload"))
            .await
            .unwrap();
        writer.finish().await.unwrap();

        assert_eq!(
            read_bitmap_contents(store.as_ref()).await,
            vec![
                (None, vec![0]),
                (Some("a".to_string()), vec![1]),
                (Some("b".to_string()), vec![2]),
            ]
        );

        // The buffer is attached after the data pages, so this also pins that a
        // buffer added last is still discoverable from the file metadata.
        let reader = store.open_index_file(BITMAP_LOOKUP_NAME).await.unwrap();
        let idx: u32 = reader
            .schema()
            .metadata
            .get("test:buffer")
            .expect("buffer index must be recorded in metadata")
            .parse()
            .unwrap();
        assert_eq!(
            &reader.read_global_buffer(idx).await.unwrap()[..],
            b"payload"
        );
    }

    /// Every branch of the merge-join against an existing index, in one fixture,
    /// so their interaction is covered and not just each in isolation.
    ///
    /// Old index: null -> 50, "a" -> 100, "b" -> {10, 11}, "f" -> 99.
    /// New data: "b" -> 20, "d" -> 30, and no nulls at all.
    ///
    /// That drives, in order: the before-key drain ("a" precedes the first new
    /// key), the equal-key merge ("b" is in both, so its row sets must union
    /// rather than replace), the non-empty tail drain ("f" outlives the last new
    /// key), and the trailing-null branch (`emitted_null` stays false, so the old
    /// null posting is emitted from the tail). Deleting any one of the four
    /// changes the expectation below.
    ///
    /// Read in file order, which also pins the one shape where the null key lands
    /// last rather than first -- see `read_key_bitmaps`.
    #[tokio::test]
    async fn test_build_index_map_merges_an_existing_index() {
        let (_old_dir, old_store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            utf8_value_stream(
                [None, Some("a"), Some("b"), Some("b"), Some("f")],
                [50u64, 100, 10, 11, 99],
            ),
            old_store.as_ref(),
        )
        .await
        .unwrap();
        let old_index = BitmapIndex::load(old_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(
            !old_index.null_map.is_empty(),
            "fixture must give the old index a null posting"
        );

        let (_dest_dir, dest_store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(dest_store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap();
        build_index_map(
            utf8_value_stream([Some("b"), Some("d")], [20u64, 30]),
            vec![OldSegment {
                index: old_index.as_ref(),
                filter: None,
            }],
            &mut writer,
            ROW_ADDR,
        )
        .await
        .unwrap();
        writer.finish().await.unwrap();

        let contents: Vec<(Option<String>, Vec<u64>)> =
            test_util::read_key_bitmaps(dest_store.as_ref(), BITMAP_LOOKUP_NAME)
                .await
                .into_iter()
                .map(|(key, bitmap)| (key, test_util::row_addrs(&bitmap)))
                .collect();
        assert_eq!(
            contents,
            vec![
                (Some("a".to_string()), vec![100]),
                (Some("b".to_string()), vec![10, 11, 20]),
                (Some("d".to_string()), vec![30]),
                (Some("f".to_string()), vec![99]),
                (None, vec![50]),
            ]
        );
    }

    /// A single-batch `(value, row_addr)` stream over nullable Utf8 keys -- the
    /// input shape `train_bitmap_index` and `build_index_map` both consume.
    ///
    /// Sorts, because both consumers require value-sorted input; a helper that
    /// did not would just be a footgun with fewer lines.
    fn utf8_value_stream<S: AsRef<str>>(
        values: impl IntoIterator<Item = Option<S>>,
        addrs: impl IntoIterator<Item = u64>,
    ) -> SendableRecordBatchStream {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter(values)),
                Arc::new(UInt64Array::from_iter_values(addrs)),
            ],
        )
        .unwrap();
        let batch = sort_batch_by_value(&batch);
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move { Ok(batch) }),
        ))
    }

    /// Key to sorted row addresses, read from the file and sorted so the
    /// comparison does not depend on the order keys happen to be written in.
    async fn read_bitmap_contents(store: &dyn IndexStore) -> Vec<(Option<String>, Vec<u64>)> {
        let mut out: Vec<(Option<String>, Vec<u64>)> =
            test_util::read_key_bitmaps(store, BITMAP_LOOKUP_NAME)
                .await
                .into_iter()
                .map(|(key, bitmap)| (key, test_util::row_addrs(&bitmap)))
                .collect();
        out.sort();
        out
    }

    #[tokio::test]
    async fn test_load_with_remapping_rejects_corrupt_null_bitmap() {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        // A single null key whose serialized bitmap is garbage.
        let schema = Arc::new(Schema::new(vec![
            Field::new("keys", DataType::Int32, true),
            Field::new("bitmaps", DataType::Binary, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![None::<i32>])),
                Arc::new(BinaryArray::from_vec(vec![b"not a bitmap"])),
            ],
        )
        .unwrap();
        let mut writer = store
            .new_index_file(BITMAP_LOOKUP_NAME, schema)
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        writer.finish().await.unwrap();

        let error = BitmapIndex::load_with_remapping(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("Failed to deserialize bitmap"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_batch_writer_contiguous_key_types_and_accurate_charging() {
        // 1. Round-trip + multi-flush across contiguous builder types & generic types.
        let cases: Vec<(DataType, Vec<ScalarValue>)> = vec![
            (
                DataType::Utf8,
                vec![
                    ScalarValue::Utf8(None),
                    ScalarValue::Utf8(Some("a".repeat(256))),
                    ScalarValue::Utf8(Some("b".repeat(256))),
                    ScalarValue::Utf8(Some("c".repeat(256))),
                ],
            ),
            (
                DataType::LargeUtf8,
                vec![
                    ScalarValue::LargeUtf8(None),
                    ScalarValue::LargeUtf8(Some("la".repeat(128))),
                    ScalarValue::LargeUtf8(Some("lb".repeat(128))),
                ],
            ),
            (
                DataType::Utf8View,
                vec![
                    ScalarValue::Utf8View(None),
                    ScalarValue::Utf8View(Some("short".to_string())),
                    ScalarValue::Utf8View(Some("v".repeat(256))),
                    ScalarValue::Utf8View(Some("w".repeat(256))),
                ],
            ),
            (
                DataType::Binary,
                vec![
                    ScalarValue::Binary(None),
                    ScalarValue::Binary(Some(vec![1u8; 256])),
                    ScalarValue::Binary(Some(vec![2u8; 256])),
                ],
            ),
            (
                DataType::LargeBinary,
                vec![
                    ScalarValue::LargeBinary(None),
                    ScalarValue::LargeBinary(Some(vec![3u8; 256])),
                    ScalarValue::LargeBinary(Some(vec![4u8; 256])),
                ],
            ),
            (
                DataType::BinaryView,
                vec![
                    ScalarValue::BinaryView(None),
                    ScalarValue::BinaryView(Some(b"tiny".to_vec())),
                    ScalarValue::BinaryView(Some(vec![5u8; 256])),
                ],
            ),
            (
                DataType::Int64,
                (0..24).map(|i| ScalarValue::Int64(Some(i))).collect(),
            ),
            (
                DataType::FixedSizeBinary(16),
                (0..16)
                    .map(|i| ScalarValue::FixedSizeBinary(16, Some(vec![i as u8; 16])))
                    .collect(),
            ),
            (
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                vec![
                    ScalarValue::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(ScalarValue::Utf8(None)),
                    ),
                    ScalarValue::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(ScalarValue::Utf8(Some("da".repeat(64)))),
                    ),
                    ScalarValue::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(ScalarValue::Utf8(Some("db".repeat(64)))),
                    ),
                ],
            ),
        ];

        for (dt, keys) in cases {
            let (_tmpdir, base_store) = test_util::index_store();
            let store = if matches!(dt, DataType::Utf8View | DataType::BinaryView) {
                Arc::new(LanceIndexStore::with_format_version(
                    Arc::new(Storage::memory()),
                    Path::from("v22_bitmap_test"),
                    Arc::new(LanceCache::no_cache()),
                    lance_file::version::ConcreteFileVersion::V2_2,
                ))
            } else {
                base_store
            };
            let mut writer = new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &dt)
                .await
                .unwrap()
                .with_max_buffered_bytes(384);
            let mut expected_rows = Vec::new();
            for (idx, key) in keys.iter().enumerate() {
                let bm = RowAddrTreeMap::from_iter([idx as u64, (idx as u64) + 1000]);
                writer.emit(key.clone(), &bm).await.unwrap();
                expected_rows.push((key.clone(), bm));
            }
            assert!(
                writer.batches_written() >= 1,
                "small threshold should trigger multi-batch flush for {dt:?}"
            );
            writer.finish().await.unwrap();

            let loaded = BitmapIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
                .await
                .unwrap();
            for (key, expected_bm) in expected_rows {
                let actual = loaded
                    .load_bitmap(&OrderableScalarValue(key.clone()), None)
                    .await
                    .unwrap();
                assert_eq!(*actual, expected_bm, "mismatch for {dt:?} key {key:?}");
            }
        }

        // 2. Oversized single entry larger than max_buffered_bytes flushes prior entries
        //    and flushes itself immediately so it does not linger in builder memory.
        let (_tmpdir, store) = test_util::index_store();
        let mut writer =
            new_bitmap_batch_writer(store.as_ref(), BITMAP_LOOKUP_NAME, &DataType::Utf8)
                .await
                .unwrap()
                .with_max_buffered_bytes(128);
        let bm0 = RowAddrTreeMap::from_iter([1u64]);
        let bm1 = RowAddrTreeMap::from_iter([2u64]);
        writer
            .emit(ScalarValue::Utf8(Some("a".to_string())), &bm0)
            .await
            .unwrap();
        writer
            .emit(ScalarValue::Utf8(Some("b".repeat(1024))), &bm1)
            .await
            .unwrap();
        assert_eq!(writer.batches_written(), 2);
        writer.finish().await.unwrap();
        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(
            *loaded
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Utf8(Some("b".repeat(1024)))),
                    None
                )
                .await
                .unwrap(),
            bm1
        );

        // 3. Dictionary key buffer uses full ScalarValue::size() (not 4-byte key width).
        let dict_buf = BitmapKeyBuffer::new(&DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(DataType::Utf8),
        ));
        let dict_key = ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some("k".repeat(200)))),
        );
        assert_eq!(dict_buf.entry_bytes(&dict_key).unwrap(), dict_key.size());
    }

    #[tokio::test]
    async fn test_emit_sorted_runs_multibatch_and_dictionary_null_forms() {
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, Int32Array, StringArray};

        // Dictionary values include a NULL entry at index 0 alongside "alpha" (1) and "beta" (2).
        // Input spans 3 batches with runs crossing batch boundaries and BOTH null forms:
        // - row 0: null dictionary key (None)
        // - row 1: valid key 0 pointing to NULL dictionary value (Some(0))
        // - rows 2,3,4 (across batches 0 & 1): "alpha" (Some(1))
        // - rows 5,6 (across batches 1 & 2): "beta" (Some(2))
        let dict_values = Arc::new(StringArray::from(vec![None, Some("alpha"), Some("beta")]));
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                VALUE_COLUMN_NAME,
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let make_dict_batch = |keys: Vec<Option<i32>>, addrs: Vec<u64>| {
            let dict =
                DictionaryArray::<Int32Type>::try_new(Int32Array::from(keys), dict_values.clone())
                    .unwrap();
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(dict), Arc::new(UInt64Array::from(addrs))],
            )
            .unwrap()
        };

        let batches = vec![
            Ok(make_dict_batch(
                vec![None, Some(0), Some(1)],
                vec![10, 20, 30],
            )),
            Ok(make_dict_batch(
                vec![Some(1), Some(1), Some(2)],
                vec![40, 50, 60],
            )),
            Ok(make_dict_batch(vec![Some(2)], vec![70])),
        ];
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)));
        let (_tmpdir, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(
            *loaded.null_map,
            RowAddrTreeMap::from_iter([10u64, 20]),
            "both null dict key and valid key -> null dict value must land in null_map"
        );
        let alpha_key = OrderableScalarValue(ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some("alpha".to_string()))),
        ));
        let beta_key = OrderableScalarValue(ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some("beta".to_string()))),
        ));
        assert_eq!(
            *loaded.load_bitmap(&alpha_key, None).await.unwrap(),
            RowAddrTreeMap::from_iter([30u64, 40, 50])
        );
        assert_eq!(
            *loaded.load_bitmap(&beta_key, None).await.unwrap(),
            RowAddrTreeMap::from_iter([60u64, 70])
        );
    }

    #[tokio::test]
    async fn test_tight_pool_sort_and_train_dictionary_and_byte_view_shared_backing() {
        use arrow_array::types::Int32Type;
        use arrow_array::{DictionaryArray, Int32Array, StringArray, StringViewArray};
        use arrow_schema::SortOptions;
        use datafusion_physical_expr::PhysicalSortExpr;
        use datafusion_physical_expr::expressions::Column;
        use datafusion_physical_plan::sorts::sort::SortExec;
        use lance_datafusion_exec::exec::{
            HardCapBatchSizeExec, LanceExecutionOptions, OneShotExec, execute_plan,
        };

        // 1. Dictionary with 1536 × 4 KiB entries (~6 MiB shared backing > 4 MiB pool) where
        //    rows cycle across 64 distinct entries (plus null keys and valid keys pointing to
        //    a NULL dict value). Without HardCapBatchSizeExec dictionary compaction, the 6 MiB
        //    backing exceeds the 4 MiB pool on batch 1; with incremental compaction it succeeds
        //    and produces exact postings.
        let mut dict_vals: Vec<Option<String>> = (0..1536)
            .map(|i| Some(format!("dk_{i:04}_{}", "d".repeat(4 * 1024))))
            .collect();
        dict_vals.push(None); // index 1536: NULL value
        let mut keys = Vec::with_capacity(1028);
        let mut addrs = Vec::with_capacity(1028);
        let mut expected_map: HashMap<Option<String>, Vec<u64>> = HashMap::new();
        for r in 0..1024usize {
            let k = ((r * 37) % 64) * 23; // spread across dictionary, unsorted cycling order
            keys.push(Some(k as i32));
            addrs.push(r as u64);
            expected_map
                .entry(dict_vals[k].clone())
                .or_default()
                .push(r as u64);
        }
        // Add null dict key & valid key -> null dict value
        keys.push(None);
        addrs.push(10_000);
        expected_map.entry(None).or_default().push(10_000);
        keys.push(Some(1536));
        addrs.push(10_001);
        expected_map.entry(None).or_default().push(10_001);

        let dict = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(keys),
            Arc::new(StringArray::from(
                dict_vals.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
            )),
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, dict.data_type().clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(dict), Arc::new(UInt64Array::from(addrs))],
        )
        .unwrap();
        const POOL_BYTES: u64 = 4 * 1024 * 1024;
        assert!(
            batch.get_array_memory_size() > POOL_BYTES as usize,
            "shared dictionary backing must exceed the 4 MiB sort pool"
        );
        let input_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        let capped: Arc<dyn datafusion_physical_plan::ExecutionPlan> = Arc::new(
            HardCapBatchSizeExec::new(Arc::new(OneShotExec::new(input_stream)), 128 * 1024),
        );
        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new(VALUE_COLUMN_NAME, 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let sort_plan = Arc::new(SortExec::new([sort_expr].into(), capped));
        let sorted = execute_plan(
            sort_plan,
            LanceExecutionOptions {
                use_spilling: true,
                mem_pool_size: Some(POOL_BYTES),
                batch_size: Some(16),
                ..Default::default()
            },
        )
        .unwrap();

        let (_tmpdir, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(sorted, store.as_ref())
            .await
            .unwrap();
        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(
            *loaded.null_map,
            RowAddrTreeMap::from_iter(expected_map.remove(&None).unwrap())
        );
        for (k, expected_addrs) in expected_map {
            let scalar = OrderableScalarValue(ScalarValue::Dictionary(
                Box::new(DataType::Int32),
                Box::new(ScalarValue::Utf8(k)),
            ));
            let actual = loaded.load_bitmap(&scalar, None).await.unwrap();
            assert_eq!(*actual, RowAddrTreeMap::from_iter(expected_addrs));
        }

        // 2. Utf8View with 1536 × 4 KiB strings (~6 MiB backing) sorted under a 4 MiB pool.
        let view_vals: Vec<Option<String>> = (0..1536)
            .map(|i| Some(format!("vk_{:04}_{}", (i * 29) % 256, "v".repeat(4 * 1024))))
            .collect();
        let view_addrs: Vec<u64> = (0..1536).collect();
        let mut expected_view: HashMap<String, Vec<u64>> = HashMap::new();
        for (r, v) in view_vals.iter().enumerate() {
            expected_view
                .entry(v.clone().unwrap())
                .or_default()
                .push(r as u64);
        }
        let v_arr =
            StringViewArray::from(view_vals.iter().map(|v| v.as_deref()).collect::<Vec<_>>());
        let v_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8View, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let v_batch = RecordBatch::try_new(
            v_schema.clone(),
            vec![Arc::new(v_arr), Arc::new(UInt64Array::from(view_addrs))],
        )
        .unwrap();
        assert!(v_batch.get_array_memory_size() > POOL_BYTES as usize);
        let v_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            v_schema,
            stream::iter(vec![Ok(v_batch)]),
        ));
        let v_capped: Arc<dyn datafusion_physical_plan::ExecutionPlan> =
            Arc::new(HardCapBatchSizeExec::new(
                Arc::new(OneShotExec::new(v_stream)),
                (POOL_BYTES as usize) / 6,
            ));
        let v_sort = Arc::new(SortExec::new(
            [PhysicalSortExpr {
                expr: Arc::new(Column::new(VALUE_COLUMN_NAME, 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            }]
            .into(),
            v_capped,
        ));
        let v_sorted = execute_plan(
            v_sort,
            LanceExecutionOptions {
                use_spilling: true,
                mem_pool_size: Some(POOL_BYTES),
                batch_size: Some(16),
                ..Default::default()
            },
        )
        .unwrap();
        let store2 = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::memory()),
            Path::from("v22_view_sort_test"),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        BitmapIndexPlugin::train_bitmap_index(v_sorted, store2.as_ref())
            .await
            .unwrap();
        let loaded2 = BitmapIndex::load(store2, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        for (k, expected_addrs) in expected_view {
            let scalar = OrderableScalarValue(ScalarValue::Utf8View(Some(k)));
            let actual = loaded2.load_bitmap(&scalar, None).await.unwrap();
            assert_eq!(*actual, RowAddrTreeMap::from_iter(expected_addrs));
        }
    }

    #[tokio::test]
    async fn test_train_bitmap_index_spilled_unsorted_and_duplicate_runs() {
        use arrow_array::Int64Array;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;
        use rand::seq::SliceRandom;

        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int64, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));

        // Key None: 2,000 shuffled rows with duplicates across 2 fragments (unspilled).
        // Key 1: 70,000 rows (> DEFAULT_CHUNK_CAPACITY = 65,536 -> exercises spill path!)
        //        shuffled with duplicates across 3 fragments and hitting >4096 bitmap containers.
        // Key 2: 70,000 strictly ascending rows (> DEFAULT_CHUNK_CAPACITY -> sorted spill path).
        // Key 3: 1 single row (tiny unspilled reuse after spilled keys).
        let mut rng = SmallRng::seed_from_u64(12345);
        let mut null_addrs: Vec<u64> = (0..1_000u64)
            .map(|i| i * 7)
            .chain((0..1_000u64).map(|i| (1u64 << 32) | (i * 11)))
            .collect();
        null_addrs.extend_from_within(..200); // duplicates
        null_addrs.shuffle(&mut rng);

        let mut key1_addrs: Vec<u64> = (0..25_000u64)
            .map(|i| i * 3) // dense -> hits >4096 bitmap containers
            .chain((0..25_000u64).map(|i| (2u64 << 32) | (i * 5)))
            .chain((0..20_000u64).map(|i| (5u64 << 32) | (i * 13)))
            .collect();
        key1_addrs.extend_from_within(..1_000); // duplicates across spill boundary
        key1_addrs.shuffle(&mut rng);

        let key2_addrs: Vec<u64> = (0..70_000u64).map(|i| (1u64 << 32) | i).collect();
        let key3_addrs: Vec<u64> = vec![(9u64 << 32) | 42];

        let mut all_vals: Vec<Option<i64>> = Vec::new();
        let mut all_addrs: Vec<u64> = Vec::new();
        for (val, addrs) in [
            (None, &null_addrs),
            (Some(1), &key1_addrs),
            (Some(2), &key2_addrs),
            (Some(3), &key3_addrs),
        ] {
            all_vals.extend(std::iter::repeat_n(val, addrs.len()));
            all_addrs.extend_from_slice(addrs);
        }

        // Split into 8192-row batches so runs cross batch boundaries.
        let batches: Vec<_> = all_vals
            .chunks(8192)
            .zip(all_addrs.chunks(8192))
            .map(|(v, a)| {
                Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(v.to_vec())),
                        Arc::new(UInt64Array::from(a.to_vec())),
                    ],
                )
                .unwrap())
            })
            .collect();
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)));
        let (_tmpdir, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();

        let loaded = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(*loaded.null_map, RowAddrTreeMap::from_iter(null_addrs));
        for (k, expected) in [(1i64, key1_addrs), (2, key2_addrs), (3, key3_addrs)] {
            let key = OrderableScalarValue(ScalarValue::Int64(Some(k)));
            let actual = loaded.load_bitmap(&key, None).await.unwrap();
            assert_eq!(*actual, RowAddrTreeMap::from_iter(expected));
        }
    }

    #[tokio::test]
    async fn test_update_bitmap_index_merges_spilled_and_unspilled_postings() {
        use arrow_array::Int64Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int64, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let make_stream = |pairs: Vec<(Option<i64>, u64)>| -> SendableRecordBatchStream {
            let vals: Vec<Option<i64>> = pairs.iter().map(|(v, _)| *v).collect();
            let addrs: Vec<u64> = pairs.iter().map(|(_, a)| *a).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vals)),
                    Arc::new(UInt64Array::from(addrs)),
                ],
            )
            .unwrap();
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::iter(vec![Ok(batch)]),
            ))
        };

        // Old index: null -> {1, 2}, key 10 -> {100, 101}, key 20 -> {200}, key 30 -> {300}.
        let old_pairs = vec![
            (None, 1),
            (None, 2),
            (Some(10), 100),
            (Some(10), 101),
            (Some(20), 200),
            (Some(30), 300),
        ];
        let (_tmp1, old_store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(make_stream(old_pairs), old_store.as_ref())
            .await
            .unwrap();
        let old_index = BitmapIndex::load(old_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Update with:
        // - null: 3 new rows (merges with old null_map via into_tree_map)
        // - key 10: 70,000 rows (spilled! merges with old key 10 via into_tree_map)
        // - key 25: 100 rows (new-only key emitted directly via emit_builder)
        // - key 30: 2 rows (unspilled! merges with old key 30 via into_tree_map)
        // - key 20 stays old-only
        let mut new_pairs = Vec::with_capacity(70_105);
        new_pairs.extend([(None, 3), (None, 2), (None, (1u64 << 32) | 9)]);
        for i in (0..70_000u64).rev() {
            new_pairs.push((Some(10), (1u64 << 32) | i));
        }
        for i in 0..100u64 {
            new_pairs.push((Some(25), (2u64 << 32) | i));
        }
        new_pairs.extend([(Some(30), (3u64 << 32) | 7), (Some(30), 301)]);

        let (_tmp2, new_store) = test_util::index_store();
        old_index
            .update(make_stream(new_pairs), new_store.as_ref(), None)
            .await
            .unwrap();
        let merged = BitmapIndex::load(new_store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        assert_eq!(
            *merged.null_map,
            RowAddrTreeMap::from_iter([1u64, 2, 3, (1u64 << 32) | 9])
        );
        let mut expected_10 = RowAddrTreeMap::from_iter([100u64, 101]);
        expected_10.extend((0..70_000u64).map(|i| (1u64 << 32) | i));
        assert_eq!(
            *merged
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int64(Some(10))), None)
                .await
                .unwrap(),
            expected_10
        );
        assert_eq!(
            *merged
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int64(Some(20))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([200u64])
        );
        assert_eq!(
            *merged
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int64(Some(25))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter((0..100u64).map(|i| (2u64 << 32) | i))
        );
        assert_eq!(
            *merged
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int64(Some(30))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([300u64, 301, (3u64 << 32) | 7])
        );
    }

    #[tokio::test]
    async fn test_train_boolean_bitmap_spilled_with_and_without_nulls() {
        use arrow_array::BooleanArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Boolean, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));

        // 1. Nullable boolean stream exceeding BOOLEAN_CHUNK_CAPACITY (16,384) per slot,
        //    with unsorted addresses across 2 fragments plus post-spill duplicates per slot.
        let total = 60_000usize;
        let mut expected_null = Vec::new();
        let mut expected_false = Vec::new();
        let mut expected_true = Vec::new();
        let mut vals = Vec::with_capacity(total + 3);
        let mut addrs = Vec::with_capacity(total + 3);
        for i in 0..total {
            let frag = (i % 2) as u64;
            let off = ((total - 1 - i) / 2) as u64;
            let addr = (frag << 32) | off;
            let v = match i % 3 {
                0 => {
                    expected_null.push(addr);
                    None
                }
                1 => {
                    expected_false.push(addr);
                    Some(false)
                }
                _ => {
                    expected_true.push(addr);
                    Some(true)
                }
            };
            vals.push(v);
            addrs.push(addr);
        }
        // Replay an early address in each slot after all three slots have spilled.
        for (v, dup_addr) in [
            (None, expected_null[0]),
            (Some(false), expected_false[0]),
            (Some(true), expected_true[0]),
        ] {
            vals.push(v);
            addrs.push(dup_addr);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(BooleanArray::from(vals)),
                Arc::new(UInt64Array::from(addrs)),
            ],
        )
        .unwrap();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema.clone(),
            stream::iter(vec![Ok(batch)]),
        ));
        let (_tmp1, store1) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(stream, store1.as_ref())
            .await
            .unwrap();
        let loaded1 = BitmapIndex::load(store1, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(*loaded1.null_map, RowAddrTreeMap::from_iter(expected_null));
        assert_eq!(
            *loaded1
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Boolean(Some(false))),
                    None
                )
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter(expected_false)
        );
        assert_eq!(
            *loaded1
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Boolean(Some(true))),
                    None
                )
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter(expected_true)
        );

        // 2. Non-null boolean stream (null_count == 0 fast path) exceeding spill threshold.
        let non_null_vals: Vec<bool> = (0..40_000).map(|i| i % 2 == 0).collect();
        let non_null_addrs: Vec<u64> = (0..40_000u64).collect();
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(BooleanArray::from(non_null_vals)),
                Arc::new(UInt64Array::from(non_null_addrs)),
            ],
        )
        .unwrap();
        assert_eq!(batch2.column(0).null_count(), 0);
        let stream2: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch2)]),
        ));
        let (_tmp2, store2) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(stream2, store2.as_ref())
            .await
            .unwrap();
        let loaded2 = BitmapIndex::load(store2, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(loaded2.null_map.is_empty());
        assert_eq!(
            *loaded2
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Boolean(Some(true))),
                    None
                )
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter((0..40_000u64).step_by(2))
        );
        assert_eq!(
            *loaded2
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Boolean(Some(false))),
                    None
                )
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter((1..40_000u64).step_by(2))
        );
    }

    #[tokio::test]
    async fn test_emit_sorted_runs_primitive_and_fallback_types_nulls_and_order_check() {
        use arrow_array::{Date32Array, Float64Array, Int8Array};

        // 1. Primitive integer with leading nulls and multi-row runs (Int8 fast path).
        let int8_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Int8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let int8_batches = vec![
            Ok(RecordBatch::try_new(
                int8_schema.clone(),
                vec![
                    Arc::new(Int8Array::from(vec![None, None, Some(-5), Some(-5)])),
                    Arc::new(UInt64Array::from(vec![10, 11, 20, 21])),
                ],
            )
            .unwrap()),
            Ok(RecordBatch::try_new(
                int8_schema.clone(),
                vec![
                    Arc::new(Int8Array::from(vec![Some(-5), Some(7), Some(7)])),
                    Arc::new(UInt64Array::from(vec![22, 30, 31])),
                ],
            )
            .unwrap()),
        ];
        let (_tmp1, store1) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                int8_schema.clone(),
                stream::iter(int8_batches),
            )),
            store1.as_ref(),
        )
        .await
        .unwrap();
        let loaded1 = BitmapIndex::load(store1, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(*loaded1.null_map, RowAddrTreeMap::from_iter([10u64, 11]));
        assert_eq!(
            *loaded1
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int8(Some(-5))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([20u64, 21, 22])
        );
        assert_eq!(
            *loaded1
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int8(Some(7))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([30u64, 31])
        );

        // 2. Date32 fast path with all-null batch + non-null batch.
        let date_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Date32, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let date_batches = vec![
            Ok(RecordBatch::try_new(
                date_schema.clone(),
                vec![
                    Arc::new(Date32Array::from(vec![None, None, None])),
                    Arc::new(UInt64Array::from(vec![0, 1, 2])),
                ],
            )
            .unwrap()),
            Ok(RecordBatch::try_new(
                date_schema.clone(),
                vec![
                    Arc::new(Date32Array::from(vec![Some(100), Some(100), Some(200)])),
                    Arc::new(UInt64Array::from(vec![3, 4, 5])),
                ],
            )
            .unwrap()),
        ];
        let (_tmp2, store2) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                date_schema,
                stream::iter(date_batches),
            )),
            store2.as_ref(),
        )
        .await
        .unwrap();
        let loaded2 = BitmapIndex::load(store2, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(*loaded2.null_map, RowAddrTreeMap::from_iter([0u64, 1, 2]));
        assert_eq!(
            *loaded2
                .load_bitmap(&OrderableScalarValue(ScalarValue::Date32(Some(100))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([3u64, 4])
        );

        // 3. Float64 fallback path preserves ordering and grouping.
        let f64_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Float64, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let f64_batch = RecordBatch::try_new(
            f64_schema.clone(),
            vec![
                Arc::new(Float64Array::from(vec![
                    None,
                    Some(-1.5),
                    Some(-1.5),
                    Some(2.25),
                ])),
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
            ],
        )
        .unwrap();
        let (_tmp3, store3) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                f64_schema,
                stream::iter(vec![Ok(f64_batch)]),
            )),
            store3.as_ref(),
        )
        .await
        .unwrap();
        let loaded3 = BitmapIndex::load(store3, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(*loaded3.null_map, RowAddrTreeMap::from_iter([0u64]));
        assert_eq!(
            *loaded3
                .load_bitmap(
                    &OrderableScalarValue(ScalarValue::Float64(Some(-1.5))),
                    None
                )
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([1u64, 2])
        );

        // 4. Trailing null run immediately after `Some(0)` (underlying null slot is 0, so
        //    `primitive_run_end` must check `arr.is_valid(end)` rather than comparing values alone).
        let trailing_null_batch = RecordBatch::try_new(
            int8_schema.clone(),
            vec![
                Arc::new(Int8Array::from(vec![Some(0), Some(0), None, None])),
                Arc::new(UInt64Array::from(vec![100, 101, 102, 103])),
            ],
        )
        .unwrap();
        let (_tmp_tn, store_tn) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                int8_schema.clone(),
                stream::iter(vec![Ok(trailing_null_batch)]),
            )),
            store_tn.as_ref(),
        )
        .await
        .unwrap();
        let loaded_tn = BitmapIndex::load(store_tn, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_eq!(
            *loaded_tn
                .load_bitmap(&OrderableScalarValue(ScalarValue::Int8(Some(0))), None)
                .await
                .unwrap(),
            RowAddrTreeMap::from_iter([100u64, 101])
        );
        assert_eq!(
            *loaded_tn.null_map,
            RowAddrTreeMap::from_iter([102u64, 103])
        );

        // 5. Out-of-order primitive input is still rejected by check_run_order.
        let unsorted_batch = RecordBatch::try_new(
            int8_schema.clone(),
            vec![
                Arc::new(Int8Array::from(vec![Some(5), Some(5), Some(2)])),
                Arc::new(UInt64Array::from(vec![0, 1, 2])),
            ],
        )
        .unwrap();
        let (_tmp4, store4) = test_util::index_store();
        let err = BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                int8_schema,
                stream::iter(vec![Ok(unsorted_batch)]),
            )),
            store4.as_ref(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("must be sorted by value"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_bitmap_like_prefix_and_contains_with_nulls() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    None,
                    Some("Doubao-Seed-1.8"),
                    Some("bge-large-zh-v1.5"),
                    Some("qwen3.5-flash"),
                    Some("qwen3.5-plus"),
                    Some("中文AI模型"),
                    Some("鱼类识别\n多行"),
                ])),
                Arc::new(UInt64Array::from(vec![10, 11, 12, 13, 14, 15, 16])),
            ],
        )
        .unwrap();
        let (_tmp, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        async fn run(
            index: &BitmapIndex,
            query: &dyn AnyQuery,
            track_nulls: bool,
        ) -> NullableRowAddrSet {
            let SearchResult::Exact(set) = index
                .search_with_options(
                    query,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact bitmap search result");
            };
            set
        }

        // 1. LikePrefix (including empty prefix and NULL pattern)
        let q_pre = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("qwen".to_string())));
        let res = run(&index, &q_pre, true).await;
        assert_eq!(res.true_rows(), RowAddrTreeMap::from_iter([13u64, 14]));
        assert_eq!(*res.null_rows(), RowAddrTreeMap::from_iter([10u64]));

        let q_empty = SargableQuery::LikePrefix(ScalarValue::Utf8(Some(String::new())));
        let res = run(&index, &q_empty, true).await;
        assert_eq!(
            res.true_rows(),
            RowAddrTreeMap::from_iter([11u64, 12, 13, 14, 15, 16])
        );
        assert_eq!(*res.null_rows(), RowAddrTreeMap::from_iter([10u64]));

        let q_null = SargableQuery::LikePrefix(ScalarValue::Utf8(None));
        let res = run(&index, &q_null, true).await;
        assert!(res.true_rows().is_empty());
        assert_eq!(
            *res.null_rows(),
            RowAddrTreeMap::from_iter([10u64, 11, 12, 13, 14, 15, 16])
        );

        // 2. StringContains (including 1-char CJK and 2-char ASCII)
        let q_1char = TextQuery::StringContains("鱼".to_string());
        let res = run(&index, &q_1char, true).await;
        assert_eq!(res.true_rows(), RowAddrTreeMap::from_iter([16u64]));
        assert_eq!(*res.null_rows(), RowAddrTreeMap::from_iter([10u64]));

        let q_2char = TextQuery::StringContains("AI".to_string());
        let res = run(&index, &q_2char, false).await;
        assert_eq!(res.true_rows(), RowAddrTreeMap::from_iter([15u64]));
        assert!(res.null_rows().is_empty());

        let q_miss = TextQuery::StringContains("nonexistent".to_string());
        let res = run(&index, &q_miss, false).await;
        assert!(res.true_rows().is_empty());

        // 3. Regex queries remain unsupported on BitmapIndex
        let q_re = TextQuery::Regex(".*qwen.*".to_string());
        assert!(
            index
                .search_with_options(&q_re, SearchOptions::default(), &NoOpMetricsCollector)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn test_bitmap_like_prefix_and_contains_dictionary() {
        use arrow_array::{DictionaryArray, types::Int16Type};

        let values: DictionaryArray<Int16Type> = vec![
            Some("alpha"),
            None,
            Some("alphabet"),
            Some("beta-alpha"),
            Some("gamma"),
        ]
        .into_iter()
        .collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, values.data_type().clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(values),
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3, 4])),
            ],
        )
        .unwrap();
        let (_tmp, store) = test_util::index_store();
        BitmapIndexPlugin::train_bitmap_index(
            Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter(vec![Ok(batch)]),
            )),
            store.as_ref(),
        )
        .await
        .unwrap();
        let index = BitmapIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        let SearchResult::Exact(pre) = index
            .search_with_options(
                &SargableQuery::LikePrefix(ScalarValue::Utf8(Some("alph".to_string()))),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact bitmap search result");
        };
        assert_eq!(pre.true_rows(), RowAddrTreeMap::from_iter([0u64, 2]));
        assert_eq!(*pre.null_rows(), RowAddrTreeMap::from_iter([1u64]));

        let SearchResult::Exact(sub) = index
            .search_with_options(
                &TextQuery::StringContains("alpha".to_string()),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact bitmap search result");
        };
        assert_eq!(sub.true_rows(), RowAddrTreeMap::from_iter([0u64, 2, 3]));
        assert_eq!(*sub.null_rows(), RowAddrTreeMap::from_iter([1u64]));
    }

    #[tokio::test]
    async fn test_bitmap_sparse_contains_avoids_skewed_overread() {
        let keys =
            Arc::new(StringArray::from_iter_values((0..36).map(|i| {
                format!("{i:02}-{}", if i % 5 == 0 { "hit" } else { "miss" })
            })));
        let postings: Vec<_> = (0..36u64)
            .map(|key| {
                if key == 1 {
                    RowAddrTreeMap::from_iter((1..=64u64).flat_map(|fragment| {
                        (0..4000u64).map(move |row| (fragment << 32) + 36 * row + key)
                    }))
                } else {
                    RowAddrTreeMap::from_iter([key])
                }
            })
            .collect();
        let (_dir, store) = test_util::full_zip_posting_pages(keys, &postings, 1).await;
        let index = BitmapIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        index.lazy_reader.get().await.unwrap();

        let before = store.scheduler_stats();
        for key in (0..36).step_by(5) {
            index
                .load_bitmap_at(key, Some(&NoOpMetricsCollector), true)
                .await
                .unwrap();
        }
        let after_points = store.scheduler_stats();

        let SearchResult::Exact(found) = index
            .search(
                &TextQuery::StringContains("hit".into()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact bitmap search result");
        };
        assert_eq!(
            found.true_rows(),
            RowAddrTreeMap::from_iter((0..36).step_by(5).map(|i| i as u64))
        );
        let after_batch = store.scheduler_stats();

        let point_bytes = after_points.bytes_read - before.bytes_read;
        let batch_bytes = after_batch.bytes_read - after_points.bytes_read;
        let point_iops = after_points.iops - before.iops;
        let batch_iops = after_batch.iops - after_points.iops;
        assert!(
            batch_bytes < point_bytes * 10,
            "selective contains read {batch_bytes} bytes ({batch_iops} iops) vs {point_bytes} bytes ({point_iops} iops) for point reads"
        );
        assert!(
            batch_iops <= point_iops,
            "selective contains used {batch_iops} iops vs {point_iops} point iops"
        );
    }
}
