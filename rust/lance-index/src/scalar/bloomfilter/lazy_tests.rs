// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Unit tests for the zero-format-change lazy `BloomFilter` v0 backing
//! (`IS NULL` lazy reads, streaming Path 1, cached transposed Path 2, QuickCache
//! admission/resize/ABA safety, heterogeneous fallbacks, validation order, and
//! deferred corrupt-payload handling).

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, Date32Array, Date64Array, FixedSizeBinaryArray,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray,
    LargeStringArray, RecordBatch, StringArray, Time32MillisecondArray, Time32SecondArray,
    Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion_common::ScalarValue;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream;
use lance_core::cache::{LanceCache, QuickCacheBackend};
use lance_core::utils::bloomfilter::sbbf::Sbbf;
use lance_core::utils::tempfile::TempObjDir;
use lance_core::{Error, ROW_ADDR};
use lance_io::storage::Storage;
use lance_io::stream::RecordBatchStream;
use lance_select::{RowAddrTreeMap, RowSetOps};
use roaring::RoaringBitmap;

use super::{
    BLOOMFILTER_FILENAME, BLOOMFILTER_ITEM_META_KEY, BLOOMFILTER_PROBABILITY_META_KEY,
    BloomFilterIndex, BloomFilterIndexBuilder, BloomFilterIndexBuilderParams,
    BloomFilterIndexPlugin, MAX_BLOOMFILTER_ARRAY_LENGTH, NULL_BITMAP_META_KEY,
    merge_bloomfilter_indices, merge_bloomfilter_indices_with_new_data,
};
use crate::Index;
use crate::metrics::NoOpMetricsCollector;
use crate::progress::NoopIndexBuildProgress;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::{
    BloomFilterQuery, IndexFile, IndexReader, IndexStore, IndexWriter, OldIndexDataFilter,
    ScalarIndex, SearchResult,
};

const VALUE_COL: &str = "value";

fn shared_quick_cache(capacity: usize) -> LanceCache {
    LanceCache::with_backend(Arc::new(QuickCacheBackend::with_shared_capacity(capacity)))
}

fn fixed_quick_cache(capacity: usize) -> LanceCache {
    LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(capacity)))
}

fn make_local_store(
    storage: Arc<Storage>,
    dir: &TempObjDir,
    metadata_cache: Arc<LanceCache>,
) -> Arc<LanceIndexStore> {
    Arc::new(LanceIndexStore::new(
        storage,
        (*dir).clone(),
        metadata_cache,
    ))
}

fn make_stream(values: ArrayRef, fragment_id: u64, row_offset: u64) -> SendableRecordBatchStream {
    let n = values.len();
    let row_addrs = UInt64Array::from_iter_values(
        (0..n as u64).map(|i| (fragment_id << 32) | (row_offset + i)),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COL, values.data_type().clone(), true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values, Arc::new(row_addrs)]).unwrap();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::once(std::future::ready(Ok(batch))),
    ))
}

fn make_multi_frag_i64_stream(fragments: &[(u64, Vec<Option<i64>>)]) -> SendableRecordBatchStream {
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COL, DataType::Int64, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batches: Vec<_> = fragments
        .iter()
        .map(|(frag_id, vals)| {
            let row_addrs =
                UInt64Array::from_iter_values((0..vals.len() as u64).map(|i| (*frag_id << 32) | i));
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vals.clone())) as ArrayRef,
                    Arc::new(row_addrs) as ArrayRef,
                ],
            )
            .unwrap())
        })
        .collect();
    Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)))
}

type RawBloomFilterRow = (u64, u64, u64, bool, Option<Vec<u8>>);

async fn write_raw_bloomfilter_file(
    store: &dyn IndexStore,
    params: &BloomFilterIndexBuilderParams,
    rows: Vec<RawBloomFilterRow>,
    null_rows: Option<RowAddrTreeMap>,
) {
    let has_null_binary = rows.iter().any(|r| r.4.is_none());
    let schema = if has_null_binary {
        Arc::new(Schema::new(vec![
            Field::new("fragment_id", DataType::UInt64, false),
            Field::new("zone_start", DataType::UInt64, false),
            Field::new("zone_length", DataType::UInt64, false),
            Field::new("has_null", DataType::Boolean, false),
            Field::new("bloom_filter_data", DataType::Binary, true),
        ]))
    } else {
        super::BLOOMFILTER_SCHEMA.clone()
    };
    let mut writer = store
        .new_index_file(BLOOMFILTER_FILENAME, schema.clone())
        .await
        .unwrap();
    let mut metadata = std::collections::HashMap::new();
    metadata.insert(
        BLOOMFILTER_ITEM_META_KEY.to_string(),
        params.number_of_items.to_string(),
    );
    metadata.insert(
        BLOOMFILTER_PROBABILITY_META_KEY.to_string(),
        params.probability.to_string(),
    );
    if let Some(null_rows) = null_rows {
        let mut buf = Vec::new();
        null_rows.serialize_into(&mut buf).unwrap();
        let idx = writer.add_global_buffer(buf.into()).await.unwrap();
        metadata.insert(NULL_BITMAP_META_KEY.to_string(), idx.to_string());
    }
    let frag_ids: Vec<u64> = rows.iter().map(|r| r.0).collect();
    let starts: Vec<u64> = rows.iter().map(|r| r.1).collect();
    let lengths: Vec<u64> = rows.iter().map(|r| r.2).collect();
    let has_nulls: Vec<bool> = rows.iter().map(|r| r.3).collect();
    let data: BinaryArray = rows.iter().map(|r| r.4.as_deref()).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(frag_ids)),
            Arc::new(UInt64Array::from(starts)),
            Arc::new(UInt64Array::from(lengths)),
            Arc::new(BooleanArray::from(has_nulls)),
            Arc::new(data),
        ],
    )
    .unwrap();
    writer.write_record_batch(batch).await.unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();
}

/// Wrapping `IndexStore` that counts explicit `bloom_filter_data` column projections
/// vs metadata-only projections vs global-buffer reads.
#[derive(Debug)]
struct ProjectionCountingStore {
    inner: Arc<dyn IndexStore>,
    bloom_col_reads: Arc<AtomicUsize>,
    meta_only_reads: Arc<AtomicUsize>,
    global_buf_reads: Arc<AtomicUsize>,
}

struct ProjectionCountingReader {
    inner: Arc<dyn IndexReader>,
    bloom_col_reads: Arc<AtomicUsize>,
    meta_only_reads: Arc<AtomicUsize>,
    global_buf_reads: Arc<AtomicUsize>,
}

impl lance_core::deepsize::DeepSizeOf for ProjectionCountingStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[lance_derive::async_trait]
impl IndexReader for ProjectionCountingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> lance_core::Result<RecordBatch> {
        self.bloom_col_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> lance_core::Result<RecordBatch> {
        let touches_bloom = projection
            .map(|cols| cols.contains(&"bloom_filter_data"))
            .unwrap_or(true);
        if touches_bloom {
            self.bloom_col_reads.fetch_add(1, Ordering::Relaxed);
        } else {
            self.meta_only_reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.read_range(range, projection).await
    }

    async fn read_range_stream(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
        batch_size: u64,
        batch_readahead: u32,
    ) -> lance_core::Result<Pin<Box<dyn RecordBatchStream>>> {
        let touches_bloom = projection
            .map(|cols| cols.contains(&"bloom_filter_data"))
            .unwrap_or(true);
        if touches_bloom {
            self.bloom_col_reads.fetch_add(1, Ordering::Relaxed);
        } else {
            self.meta_only_reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner
            .read_range_stream(range, projection, batch_size, batch_readahead)
            .await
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

    async fn read_global_buffer(&self, index: u32) -> lance_core::Result<bytes::Bytes> {
        self.global_buf_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.read_global_buffer(index).await
    }
}

#[lance_derive::async_trait]
impl IndexStore for ProjectionCountingStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone_arc(),
            bloom_col_reads: self.bloom_col_reads.clone(),
            meta_only_reads: self.meta_only_reads.clone(),
            global_buf_reads: self.global_buf_reads.clone(),
        })
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> lance_core::Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> lance_core::Result<Arc<dyn IndexReader>> {
        let inner = self.inner.open_index_file(name).await?;
        Ok(Arc::new(ProjectionCountingReader {
            inner,
            bloom_col_reads: self.bloom_col_reads.clone(),
            meta_only_reads: self.meta_only_reads.clone(),
            global_buf_reads: self.global_buf_reads.clone(),
        }))
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            bloom_col_reads: self.bloom_col_reads.clone(),
            meta_only_reads: self.meta_only_reads.clone(),
            global_buf_reads: self.global_buf_reads.clone(),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            bloom_col_reads: self.bloom_col_reads.clone(),
            meta_only_reads: self.meta_only_reads.clone(),
            global_buf_reads: self.global_buf_reads.clone(),
        })
    }

    async fn copy_index_file(
        &self,
        name: &str,
        dest_store: &dyn IndexStore,
    ) -> lance_core::Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> lance_core::Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> lance_core::Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> lance_core::Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

/// Build an eager Stock reference `BloomFilterIndex` (`lazy: None`) from the same store
/// for bit-exact parity comparison against both lazy Path 1 and lazy Path 2.
async fn load_eager_reference(store: Arc<dyn IndexStore>) -> BloomFilterIndex {
    let mut index = BloomFilterIndex::load_with_max_array_length(
        store,
        None,
        &LanceCache::no_cache(),
        MAX_BLOOMFILTER_ARRAY_LENGTH,
    )
    .await
    .unwrap();
    index.convert_to_eager_for_test().await;
    index
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity across all supported Arrow types (Eager vs Path 1 vs Path 2)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_lazy_all_supported_arrow_types_bit_exact_parity() {
    let cases: Vec<(&str, ArrayRef, ScalarValue, ScalarValue, ArrayRef)> = vec![
        (
            "Int8",
            Arc::new(Int8Array::from(vec![Some(1), None, Some(42), Some(-7)])),
            ScalarValue::Int8(Some(42)),
            ScalarValue::Int8(Some(99)),
            Arc::new(Int8Array::from(vec![Some(1), Some(99), None])),
        ),
        (
            "Int16",
            Arc::new(Int16Array::from(vec![Some(10), Some(200), None, Some(-30)])),
            ScalarValue::Int16(Some(200)),
            ScalarValue::Int16(Some(999)),
            Arc::new(Int16Array::from(vec![Some(10), Some(999)])),
        ),
        (
            "Int32",
            Arc::new(Int32Array::from(vec![
                Some(100),
                None,
                Some(300),
                Some(400),
            ])),
            ScalarValue::Int32(Some(300)),
            ScalarValue::Int32(Some(777)),
            Arc::new(Int32Array::from(vec![Some(100), Some(777), Some(400)])),
        ),
        (
            "Int64",
            Arc::new(Int64Array::from(vec![Some(1), Some(2), None, Some(4)])),
            ScalarValue::Int64(Some(4)),
            ScalarValue::Int64(Some(888)),
            Arc::new(Int64Array::from(vec![Some(2), Some(888)])),
        ),
        (
            "UInt8",
            Arc::new(UInt8Array::from(vec![Some(5), Some(6), None, Some(250)])),
            ScalarValue::UInt8(Some(250)),
            ScalarValue::UInt8(Some(123)),
            Arc::new(UInt8Array::from(vec![Some(5), Some(123)])),
        ),
        (
            "UInt16",
            Arc::new(UInt16Array::from(vec![
                Some(50),
                None,
                Some(600),
                Some(700),
            ])),
            ScalarValue::UInt16(Some(600)),
            ScalarValue::UInt16(Some(999)),
            Arc::new(UInt16Array::from(vec![Some(50), Some(999)])),
        ),
        (
            "UInt32",
            Arc::new(UInt32Array::from(vec![Some(11), Some(22), Some(33), None])),
            ScalarValue::UInt32(Some(22)),
            ScalarValue::UInt32(Some(44)),
            Arc::new(UInt32Array::from(vec![Some(11), Some(44)])),
        ),
        (
            "UInt64",
            Arc::new(UInt64Array::from(vec![
                Some(1000),
                None,
                Some(2000),
                Some(3000),
            ])),
            ScalarValue::UInt64(Some(2000)),
            ScalarValue::UInt64(Some(9999)),
            Arc::new(UInt64Array::from(vec![Some(1000), Some(9999)])),
        ),
        (
            "Float32",
            Arc::new(Float32Array::from(vec![
                Some(1.5),
                Some(f32::NAN),
                None,
                Some(-0.0),
            ])),
            ScalarValue::Float32(Some(f32::NAN)),
            ScalarValue::Float32(Some(99.25)),
            Arc::new(Float32Array::from(vec![Some(1.5), Some(0.0)])),
        ),
        (
            "Float64",
            Arc::new(Float64Array::from(vec![
                Some(2.5),
                None,
                Some(f64::INFINITY),
                Some(-0.0),
            ])),
            ScalarValue::Float64(Some(f64::INFINITY)),
            ScalarValue::Float64(Some(1234.5)),
            Arc::new(Float64Array::from(vec![Some(2.5), Some(0.0)])),
        ),
        (
            "Utf8",
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                None,
                Some("beta"),
                Some("gamma"),
            ])),
            ScalarValue::Utf8(Some("beta".into())),
            ScalarValue::Utf8(Some("omega".into())),
            Arc::new(StringArray::from(vec![Some("alpha"), Some("omega")])),
        ),
        (
            "LargeUtf8",
            Arc::new(LargeStringArray::from(vec![
                Some("l_alpha"),
                Some("l_beta"),
                None,
                Some("l_gamma"),
            ])),
            ScalarValue::LargeUtf8(Some("l_gamma".into())),
            ScalarValue::LargeUtf8(Some("l_missing".into())),
            Arc::new(LargeStringArray::from(vec![
                Some("l_alpha"),
                Some("l_missing"),
            ])),
        ),
        (
            "Binary",
            Arc::new(BinaryArray::from_opt_vec(vec![
                Some(b"b1"),
                None,
                Some(b"b2"),
                Some(b"b3"),
            ])),
            ScalarValue::Binary(Some(b"b2".to_vec())),
            ScalarValue::Binary(Some(b"nope".to_vec())),
            Arc::new(BinaryArray::from_opt_vec(vec![Some(b"b1"), Some(b"nope")])),
        ),
        (
            "LargeBinary",
            Arc::new(LargeBinaryArray::from_opt_vec(vec![
                Some(b"lb1"),
                Some(b"lb2"),
                None,
                Some(b"lb3"),
            ])),
            ScalarValue::LargeBinary(Some(b"lb3".to_vec())),
            ScalarValue::LargeBinary(Some(b"lb_none".to_vec())),
            Arc::new(LargeBinaryArray::from_opt_vec(vec![
                Some(b"lb1"),
                Some(b"lb_none"),
            ])),
        ),
        (
            "Date32",
            Arc::new(Date32Array::from(vec![Some(10), None, Some(20), Some(30)])),
            ScalarValue::Date32(Some(20)),
            ScalarValue::Date32(Some(99)),
            Arc::new(Date32Array::from(vec![Some(10), Some(99)])),
        ),
        (
            "Date64",
            Arc::new(Date64Array::from(vec![
                Some(1000),
                Some(2000),
                None,
                Some(3000),
            ])),
            ScalarValue::Date64(Some(3000)),
            ScalarValue::Date64(Some(9999)),
            Arc::new(Date64Array::from(vec![Some(1000), Some(9999)])),
        ),
        (
            "Time32Second",
            Arc::new(Time32SecondArray::from(vec![
                Some(1),
                None,
                Some(2),
                Some(3),
            ])),
            ScalarValue::Time32Second(Some(2)),
            ScalarValue::Time32Second(Some(9)),
            Arc::new(Time32SecondArray::from(vec![Some(1), Some(9)])),
        ),
        (
            "Time32Millisecond",
            Arc::new(Time32MillisecondArray::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
            ])),
            ScalarValue::Time32Millisecond(Some(30)),
            ScalarValue::Time32Millisecond(Some(99)),
            Arc::new(Time32MillisecondArray::from(vec![Some(10), Some(99)])),
        ),
        (
            "Time64Microsecond",
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(100),
                None,
                Some(200),
                Some(300),
            ])),
            ScalarValue::Time64Microsecond(Some(200)),
            ScalarValue::Time64Microsecond(Some(999)),
            Arc::new(Time64MicrosecondArray::from(vec![Some(100), Some(999)])),
        ),
        (
            "Time64Nanosecond",
            Arc::new(Time64NanosecondArray::from(vec![
                Some(1000),
                Some(2000),
                None,
                Some(3000),
            ])),
            ScalarValue::Time64Nanosecond(Some(3000)),
            ScalarValue::Time64Nanosecond(Some(9999)),
            Arc::new(Time64NanosecondArray::from(vec![Some(1000), Some(9999)])),
        ),
        (
            "TimestampSecond",
            Arc::new(TimestampSecondArray::from(vec![
                Some(1),
                None,
                Some(2),
                Some(3),
            ])),
            ScalarValue::TimestampSecond(Some(2), None),
            ScalarValue::TimestampSecond(Some(9), None),
            Arc::new(TimestampSecondArray::from(vec![Some(1), Some(9)])),
        ),
        (
            "TimestampMillisecond",
            Arc::new(TimestampMillisecondArray::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
            ])),
            ScalarValue::TimestampMillisecond(Some(30), None),
            ScalarValue::TimestampMillisecond(Some(99), None),
            Arc::new(TimestampMillisecondArray::from(vec![Some(10), Some(99)])),
        ),
        (
            "TimestampMicrosecond",
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(100),
                None,
                Some(200),
                Some(300),
            ])),
            ScalarValue::TimestampMicrosecond(Some(200), None),
            ScalarValue::TimestampMicrosecond(Some(999), None),
            Arc::new(TimestampMicrosecondArray::from(vec![Some(100), Some(999)])),
        ),
        (
            "TimestampNanosecond",
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(1000),
                Some(2000),
                None,
                Some(3000),
            ])),
            ScalarValue::TimestampNanosecond(Some(3000), None),
            ScalarValue::TimestampNanosecond(Some(9999), None),
            Arc::new(TimestampNanosecondArray::from(vec![Some(1000), Some(9999)])),
        ),
    ];

    let params = BloomFilterIndexBuilderParams::new(2, 0.01);
    let metrics = &NoOpMetricsCollector;
    for (name, arr, hit, miss, in_arr) in cases {
        let dir = TempObjDir::default();
        let os = Arc::new(Storage::local());
        let store = make_local_store(os, &dir, Arc::new(LanceCache::no_cache()));
        let stream = make_stream(arr, 0, 0);
        BloomFilterIndexPlugin::train_bloomfilter_index(
            stream,
            store.as_ref(),
            Some(params.clone()),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();

        let eager = load_eager_reference(store.clone()).await;
        let path1 = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let qcache = shared_quick_cache(16 * 1024 * 1024);
        let path2 = BloomFilterIndex::load(store.clone(), None, &qcache)
            .await
            .unwrap();

        let queries = [
            BloomFilterQuery::Equals(hit),
            BloomFilterQuery::Equals(miss),
            BloomFilterQuery::Equals(ScalarValue::Int64(None)),
            BloomFilterQuery::IsIn(in_arr),
            BloomFilterQuery::IsNull(),
        ];

        for q in &queries {
            let expected = eager.search(q, metrics).await.unwrap();
            let got1 = path1.search(q, metrics).await.unwrap();
            let got2 = path2.search(q, metrics).await.unwrap();
            assert_eq!(got1, expected, "Path 1 search mismatch for {name} {q:?}");
            assert_eq!(got2, expected, "Path 2 search mismatch for {name} {q:?}");

            let exp_frags = eager.candidate_fragment_ids(q, metrics).await.unwrap();
            let got1_frags = path1.candidate_fragment_ids(q, metrics).await.unwrap();
            let got2_frags = path2.candidate_fragment_ids(q, metrics).await.unwrap();
            assert_eq!(
                got1_frags, exp_frags,
                "Path 1 candidate_fragment_ids mismatch for {name} {q:?}"
            );
            assert_eq!(
                got2_frags, exp_frags,
                "Path 2 candidate_fragment_ids mismatch for {name} {q:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Real QuickCache regimes: admission, near-capacity, resize, reopen,
//    concurrent cold misses, shared cache isolation, ABA store turnover, breaker
// ---------------------------------------------------------------------------

async fn build_sized_fixture(
    os: Arc<Storage>,
    dir: &TempObjDir,
    num_zones: usize,
    zone_items: u64,
    prob: f64,
) -> Arc<LanceIndexStore> {
    let store = make_local_store(os, dir, Arc::new(LanceCache::no_cache()));
    let vals: Vec<Option<i64>> = (0..(num_zones as i64 * zone_items as i64))
        .map(|i| if i % 17 == 0 { None } else { Some(i) })
        .collect();
    let stream = make_multi_frag_i64_stream(&[(0, vals)]);
    BloomFilterIndexPlugin::train_bloomfilter_index(
        stream,
        store.as_ref(),
        Some(BloomFilterIndexBuilderParams::new(zone_items, prob)),
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();
    store
}

#[tokio::test]
async fn test_quickcache_prewarm_reopen_and_zero_payload_gets() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    // 64 zones * 2048 B = 128 KiB payload.
    let store = build_sized_fixture(os.clone(), &dir, 64, 1000, 0.01).await;
    let cache = shared_quick_cache(8 * 1024 * 1024);

    let index = BloomFilterIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    index.prewarm().await.unwrap();

    // Drain IO stats after prewarm; all subsequent queries must hit cache with 0 GETs.
    let _ = os.io_stats_incremental();
    let metrics = &NoOpMetricsCollector;
    for q in [
        BloomFilterQuery::Equals(ScalarValue::Int64(Some(500))),
        BloomFilterQuery::Equals(ScalarValue::Int64(Some(999_999))),
        BloomFilterQuery::IsIn(Arc::new(Int64Array::from(vec![Some(10), Some(50_000)]))),
        BloomFilterQuery::IsNull(),
    ] {
        let _ = index.search(&q, metrics).await.unwrap();
        let _ = index.candidate_fragment_ids(&q, metrics).await.unwrap();
    }
    let _ = index.calculate_included_frags().await.unwrap();
    let io_warm = os.io_stats_incremental();
    assert_eq!(
        io_warm.read_iops, 0,
        "warm queries + included_frags after prewarm must do 0 GETs, got {io_warm:?}"
    );

    // Drop handle and reopen against the same store & cache -> 0 payload GETs on search!
    drop(index);
    let reopened = BloomFilterIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    let _ = os.io_stats_incremental();
    let _ = reopened
        .search(
            &BloomFilterQuery::Equals(ScalarValue::Int64(Some(500))),
            metrics,
        )
        .await
        .unwrap();
    let _ = reopened
        .search(&BloomFilterQuery::IsNull(), metrics)
        .await
        .unwrap();
    let io_reopen = os.io_stats_incremental();
    assert_eq!(
        io_reopen.read_iops, 0,
        "reopened handle on same store + cache must reuse cached slab & null bitmap with 0 GETs, got {io_reopen:?}"
    );
}

#[tokio::test]
async fn test_quickcache_near_capacity_coexistence_zero_gets() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    // 64 zones * 32 KiB (Sbbf::with_ndv_fpp(8192, 0.00057)) = 2 MiB slab payload.
    let store = build_sized_fixture(os.clone(), &dir, 64, 8192, 0.00057).await;
    // Set shared QuickCache to 2.5 MiB (~25% over slab, matching 256 MiB for a 203 MiB 50M slab).
    let cache = shared_quick_cache(2560 * 1024);

    let index = BloomFilterIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    index.prewarm().await.unwrap();

    let _ = os.io_stats_incremental();
    let metrics = &NoOpMetricsCollector;
    for key in [1_i64, 100_000, 500_000, 999_999_999] {
        let _ = index
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(key))),
                metrics,
            )
            .await
            .unwrap();
    }
    let _ = index
        .search(&BloomFilterQuery::IsNull(), metrics)
        .await
        .unwrap();
    let io = os.io_stats_incremental();
    assert_eq!(
        io.read_iops, 0,
        "near-capacity shared QuickCache (2.5 MiB for 2 MiB slab) must retain slab + null bitmap with 0 GETs, got {io:?}"
    );
}

#[tokio::test]
async fn test_quickcache_runtime_set_capacity_resize_recovery_before_and_after_prewarm() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    // 64 zones * 16 KiB = 1 MiB slab payload.
    let store = build_sized_fixture(os.clone(), &dir, 64, 8192, 0.00057).await;
    // Start undersized (256 KiB): slab (1 MiB) cannot fit -> Path 1 streaming.
    let cache = shared_quick_cache(256 * 1024);
    let index = BloomFilterIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    let metrics = &NoOpMetricsCollector;
    let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(12_345)));

    let r1 = index.search(&q, metrics).await.unwrap();
    let io_undersized = os.io_stats_incremental();
    assert!(
        io_undersized.read_iops > 0,
        "undersized cache must stream from storage"
    );

    // Grow the SAME cache at runtime (256 KiB -> 4 MiB) while reusing the SAME handle!
    cache.set_capacity(4 * 1024 * 1024).unwrap();

    // Gate 1 r4 note: verify direct `search()` recovery BEFORE calling `prewarm()`,
    // proving the handle observes live capacity changes without needing `prewarm()`.
    let r2 = index.search(&q, metrics).await.unwrap();
    assert_eq!(r1, r2);
    let _ = os.io_stats_incremental();
    let r3 = index.search(&q, metrics).await.unwrap();
    assert_eq!(r1, r3);
    let io_after_direct_search = os.io_stats_incremental();
    assert_eq!(
        io_after_direct_search.read_iops, 0,
        "direct search() after set_capacity growth must admit slab without prewarm(), got {io_after_direct_search:?}"
    );

    // Also test growth -> prewarm() -> 0 GETs on a fresh undersized-then-grown handle.
    let cache2 = shared_quick_cache(256 * 1024);
    let index2 = BloomFilterIndex::load(store.clone(), None, &cache2)
        .await
        .unwrap();
    let _ = index2.search(&q, metrics).await.unwrap();
    cache2.set_capacity(4 * 1024 * 1024).unwrap();
    index2.prewarm().await.unwrap();
    let _ = os.io_stats_incremental();
    let r4 = index2.search(&q, metrics).await.unwrap();
    assert_eq!(r1, r4);
    let io_after_prewarm = os.io_stats_incremental();
    assert_eq!(
        io_after_prewarm.read_iops, 0,
        "prewarm() after set_capacity growth must produce 0 payload GETs on repeated queries, got {io_after_prewarm:?}"
    );
}

#[tokio::test]
async fn test_quickcache_concurrent_cold_misses_coalesce() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    let store = build_sized_fixture(os.clone(), &dir, 32, 1000, 0.01).await;
    let counting = Arc::new(ProjectionCountingStore {
        inner: store,
        bloom_col_reads: Arc::new(AtomicUsize::new(0)),
        meta_only_reads: Arc::new(AtomicUsize::new(0)),
        global_buf_reads: Arc::new(AtomicUsize::new(0)),
    });
    let cache = shared_quick_cache(16 * 1024 * 1024);
    let index = BloomFilterIndex::load(counting.clone(), None, &cache)
        .await
        .unwrap();

    // Launch 16 concurrent cold misses against the same handle.
    let barrier = Arc::new(tokio::sync::Barrier::new(16));
    let mut handles = Vec::new();
    for i in 0..16_i64 {
        let idx = index.clone();
        let b = barrier.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            idx.search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(i * 100 + 3))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    assert_eq!(
        counting.bloom_col_reads.load(Ordering::Relaxed),
        1,
        "16 concurrent cold misses must coalesce into a single bloom_filter_data download"
    );
}

#[tokio::test]
async fn test_two_stores_sharing_unprefixed_cache_and_sequential_aba_turnover() {
    let shared_cache = shared_quick_cache(16 * 1024 * 1024);
    let metrics = &NoOpMetricsCollector;

    // Part A: two distinct live storage bindings sharing one unprefixed cache.
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let os_a = Arc::new(Storage::local());
    let os_b = Arc::new(Storage::local());
    let store_a = make_local_store(os_a, &dir_a, Arc::new(LanceCache::no_cache()));
    let store_b = make_local_store(os_b, &dir_b, Arc::new(LanceCache::no_cache()));
    let params = BloomFilterIndexBuilderParams::new(4, 0.01);

    BloomFilterIndexPlugin::train_bloomfilter_index(
        make_multi_frag_i64_stream(&[(0, vec![Some(111), None, Some(222), Some(333)])]),
        store_a.as_ref(),
        Some(params.clone()),
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();
    BloomFilterIndexPlugin::train_bloomfilter_index(
        make_multi_frag_i64_stream(&[(0, vec![Some(444), Some(555), None, Some(666)])]),
        store_b.as_ref(),
        Some(params.clone()),
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();

    let idx_a = BloomFilterIndex::load(store_a, None, &shared_cache)
        .await
        .unwrap();
    let idx_b = BloomFilterIndex::load(store_b, None, &shared_cache)
        .await
        .unwrap();
    idx_a.prewarm().await.unwrap();
    idx_b.prewarm().await.unwrap();

    let res_a_null = idx_a
        .search(&BloomFilterQuery::IsNull(), metrics)
        .await
        .unwrap();
    let res_b_null = idx_b
        .search(&BloomFilterQuery::IsNull(), metrics)
        .await
        .unwrap();
    assert_eq!(
        res_a_null,
        SearchResult::exact(RowAddrTreeMap::from_iter([1]))
    );
    assert_eq!(
        res_b_null,
        SearchResult::exact(RowAddrTreeMap::from_iter([2]))
    );
    assert!(
        !idx_a
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(111))),
                metrics
            )
            .await
            .unwrap()
            .row_addrs()
            .selected_rows()
            .is_empty()
    );
    assert!(
        idx_b
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(111))),
                metrics
            )
            .await
            .unwrap()
            .row_addrs()
            .selected_rows()
            .is_empty()
    );

    // Part B: sequential store turnover on the SAME directory path while payload stays
    // resident in `shared_cache` — verifies StoreGuard Weak<Storage> prevents ABA!
    let shared_dir = TempObjDir::default();
    {
        let os1 = Arc::new(Storage::local());
        let store1 = make_local_store(os1, &shared_dir, Arc::new(LanceCache::no_cache()));
        BloomFilterIndexPlugin::train_bloomfilter_index(
            make_multi_frag_i64_stream(&[(0, vec![Some(777), None, Some(778), Some(779)])]),
            store1.as_ref(),
            Some(params.clone()),
            &NoopIndexBuildProgress,
        )
        .await
        .unwrap();
        let idx1 = BloomFilterIndex::load(store1, None, &shared_cache)
            .await
            .unwrap();
        idx1.prewarm().await.unwrap();
        assert_eq!(
            idx1.search(&BloomFilterQuery::IsNull(), metrics)
                .await
                .unwrap(),
            SearchResult::exact(RowAddrTreeMap::from_iter([1]))
        );
        // Drop idx1, store1, and os1 — slab & null bitmap stay resident in `shared_cache`,
        // holding `Weak<Storage>` (non-owning allocation guard).
    }

    // Overwrite the exact same directory path via a brand-new `Storage` allocation.
    let os2 = Arc::new(Storage::local());
    let store2 = make_local_store(os2, &shared_dir, Arc::new(LanceCache::no_cache()));
    BloomFilterIndexPlugin::train_bloomfilter_index(
        make_multi_frag_i64_stream(&[(0, vec![Some(901), Some(902), Some(903), None])]),
        store2.as_ref(),
        Some(params),
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();
    let idx2 = BloomFilterIndex::load(store2, None, &shared_cache)
        .await
        .unwrap();

    // Must observe Store 2's null row (3) and value (901), NEVER Store 1's cached entries!
    assert_eq!(
        idx2.search(&BloomFilterQuery::IsNull(), metrics)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::from_iter([3]))
    );
    assert!(
        !idx2
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(901))),
                metrics
            )
            .await
            .unwrap()
            .row_addrs()
            .selected_rows()
            .is_empty()
    );
    assert!(
        idx2.search(
            &BloomFilterQuery::Equals(ScalarValue::Int64(Some(777))),
            metrics
        )
        .await
        .unwrap()
        .row_addrs()
        .selected_rows()
        .is_empty()
    );
}

#[tokio::test]
async fn test_fixed_shard_quickcache_admission_margin_and_breaker_fallback() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    // 64 zones * 2048 B = 128 KiB payload.
    let store = build_sized_fixture(os.clone(), &dir, 64, 1000, 0.01).await;
    // Fixed-shard QuickCache where total capacity fits the slab, but each shard is smaller
    // (or falls in the ~3% per-shard admission margin). Regardless of shard rejection,
    // repeated searches must succeed cleanly without errors and match eager parity.
    let eager = load_eager_reference(store.clone()).await;
    let fixed_small = fixed_quick_cache(256 * 1024);
    let idx = BloomFilterIndex::load(store.clone(), None, &fixed_small)
        .await
        .unwrap();
    let metrics = &NoOpMetricsCollector;
    for key in [1_i64, 2_000, 10_000, 999_999] {
        let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(key)));
        let got = idx.search(&q, metrics).await.unwrap();
        let exp = eager.search(&q, metrics).await.unwrap();
        assert_eq!(got, exp);
    }
    // Calling prewarm on an undersized fixed-shard cache must NOT fail.
    idx.prewarm().await.unwrap();
}

// ---------------------------------------------------------------------------
// 3. Uniform metadata-mismatch & cross-batch heterogeneous fallback
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_uniform_metadata_mismatch_and_cross_batch_heterogeneous_fallback() {
    let metrics = &NoOpMetricsCollector;

    // Case A: Uniform metadata mismatch (metadata claims 1000 items / 0.01 -> 2048 B,
    // while every actual SBBF row is 32 bytes, matching the legacy test fixture).
    {
        let dir = TempObjDir::default();
        let store = make_local_store(
            Arc::new(Storage::local()),
            &dir,
            Arc::new(LanceCache::no_cache()),
        );
        let mut f0 = Sbbf::with_ndv_fpp(1, 0.25).unwrap();
        f0.insert(&10_i64);
        let mut f1 = Sbbf::with_ndv_fpp(1, 0.25).unwrap();
        f1.insert(&20_i64);
        assert_eq!(f0.size_bytes(), 32);

        let declared = BloomFilterIndexBuilderParams::new(1000, 0.01);
        write_raw_bloomfilter_file(
            store.as_ref(),
            &declared,
            vec![
                (0, 0, 5, false, Some(f0.to_bytes())),
                (0, 5, 5, true, Some(f1.to_bytes())),
            ],
            None,
        )
        .await;

        let eager = load_eager_reference(store.clone()).await;
        let path1 = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let cache = shared_quick_cache(8 * 1024 * 1024);
        let path2 = BloomFilterIndex::load(store.clone(), None, &cache)
            .await
            .unwrap();

        for q in [
            BloomFilterQuery::Equals(ScalarValue::Int64(Some(10))),
            BloomFilterQuery::Equals(ScalarValue::Int64(Some(20))),
            BloomFilterQuery::Equals(ScalarValue::Int64(Some(999))),
            BloomFilterQuery::IsNull(),
        ] {
            let exp = eager.search(&q, metrics).await.unwrap();
            assert_eq!(path1.search(&q, metrics).await.unwrap(), exp);
            assert_eq!(path2.search(&q, metrics).await.unwrap(), exp);
        }
    }

    // Case B: Cross-batch heterogeneous file where early rows (batch 0) are 64 B SBBFs
    // and later rows (batch 1+) are 128 B SBBFs. Must preserve ALL previously transposed
    // rows from batch 0 when batch 1 triggers fallback to row-major!
    {
        let dir = TempObjDir::default();
        let store = make_local_store(
            Arc::new(Storage::local()),
            &dir,
            Arc::new(LanceCache::no_cache()),
        );
        let mut rows = Vec::new();
        // 300 rows so with MAX_STREAM_BATCH_ROWS = 256, row 260 lands in batch 1!
        for i in 0..300_u64 {
            let mut sbbf = if i < 260 {
                Sbbf::with_ndv_fpp(20, 0.05).unwrap()
            } else {
                Sbbf::with_ndv_fpp(200, 0.01).unwrap()
            };
            sbbf.insert(&(i as i64 * 10));
            rows.push((0, i * 2, 2, i == 5 || i == 270, Some(sbbf.to_bytes())));
        }
        assert_ne!(
            rows[0].4.as_ref().unwrap().len(),
            rows[260].4.as_ref().unwrap().len(),
            "test precondition: batch 0 and batch 1 filter lengths must differ"
        );

        let params = BloomFilterIndexBuilderParams::new(20, 0.05);
        write_raw_bloomfilter_file(store.as_ref(), &params, rows, None).await;

        let eager = load_eager_reference(store.clone()).await;
        let path1 = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let cache = shared_quick_cache(16 * 1024 * 1024);
        let path2 = BloomFilterIndex::load(store.clone(), None, &cache)
            .await
            .unwrap();

        // Check queries matching batch 0 (row 0, row 50, row 259) and batch 1 (row 260, row 299)
        for key in [0_i64, 500, 2590, 2600, 2990, 999_999] {
            let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(key)));
            let exp = eager.search(&q, metrics).await.unwrap();
            assert_eq!(path1.search(&q, metrics).await.unwrap(), exp);
            assert_eq!(path2.search(&q, metrics).await.unwrap(), exp);
            assert_eq!(
                path2.candidate_fragment_ids(&q, metrics).await.unwrap(),
                eager.candidate_fragment_ids(&q, metrics).await.unwrap()
            );
        }
        // Maintenance on heterogeneous cached index must preserve all 300 zones cleanly.
        let (mat_zones, mat_nulls) = path2.materialize_for_test().await;
        assert_eq!(mat_zones.len(), 300);
        assert!(mat_nulls.is_none());
    }
}

// ---------------------------------------------------------------------------
// 4. IsIn validation order, unsupported types (Boolean + FixedSizeBinary),
//    >256 elements, empty index, and Invalid zone fragment ID on Path 1 & Path 2
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_lazy_isin_validation_order_and_fragment_short_circuit_both_paths() {
    let dir = TempObjDir::default();
    let store = make_local_store(
        Arc::new(Storage::local()),
        &dir,
        Arc::new(LanceCache::no_cache()),
    );
    let mut f0 = Sbbf::with_ndv_fpp(10, 0.01).unwrap();
    f0.insert(&10_i64);
    let mut f1 = Sbbf::with_ndv_fpp(10, 0.01).unwrap();
    f1.insert(&20_i64);
    let params = BloomFilterIndexBuilderParams::new(10, 0.01);

    // Zone 0 has null, Zone 1 has no null (both in fragment 0).
    write_raw_bloomfilter_file(
        store.as_ref(),
        &params,
        vec![
            (0, 0, 2, true, Some(f0.to_bytes())),
            (0, 2, 2, false, Some(f1.to_bytes())),
        ],
        Some(RowAddrTreeMap::from_iter([1])),
    )
    .await;

    let path1 = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
        .await
        .unwrap();
    let cache = shared_quick_cache(8 * 1024 * 1024);
    let path2 = BloomFilterIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    let metrics = &NoOpMetricsCollector;

    let bool_null_first =
        BloomFilterQuery::IsIn(Arc::new(BooleanArray::from(vec![None, Some(true)])));
    let bool_val_first =
        BloomFilterQuery::IsIn(Arc::new(BooleanArray::from(vec![Some(true), None])));
    let fsb_null_first = BloomFilterQuery::IsIn(Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            vec![None, Some([1_u8, 2, 3, 4])].into_iter(),
            4,
        )
        .unwrap(),
    ));
    let fsb_val_first = BloomFilterQuery::IsIn(Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            vec![Some([1_u8, 2, 3, 4]), None].into_iter(),
            4,
        )
        .unwrap(),
    ));

    for (label, idx) in [("Path 1", path1.as_ref()), ("Path 2", path2.as_ref())] {
        // [NULL, true]: zone 0 matches on NULL -> fragment 0 short-circuits -> candidate_fragment_ids succeeds!
        // search() visits zone 1 (has_null=false) -> encounters Boolean/FixedSizeBinary -> InvalidInput error!
        assert_eq!(
            idx.candidate_fragment_ids(&bool_null_first, metrics)
                .await
                .unwrap(),
            Some(RoaringBitmap::from_iter([0])),
            "{label}: [NULL, true] candidate_fragment_ids must short-circuit fragment 0"
        );
        let err = idx.search(&bool_null_first, metrics).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{label}: {err}");

        // [true, NULL]: encounters unsupported value BEFORE NULL even on zone 0 (has_null=true)!
        let err = idx.search(&bool_val_first, metrics).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{label}: {err}");
        let err = idx
            .candidate_fragment_ids(&bool_val_first, metrics)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{label}: {err}");

        // FixedSizeBinary behaves identically.
        assert_eq!(
            idx.candidate_fragment_ids(&fsb_null_first, metrics)
                .await
                .unwrap(),
            Some(RoaringBitmap::from_iter([0])),
            "{label}: FixedSizeBinary [NULL, val] must short-circuit fragment 0"
        );
        let err = idx.search(&fsb_null_first, metrics).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{label}: {err}");
        let err = idx.search(&fsb_val_first, metrics).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{label}: {err}");

        // Large IsIn (> 256 elements) matches without blowing scratch cap.
        let large_in = BloomFilterQuery::IsIn(Arc::new(Int64Array::from_iter_values(
            (1000..1300_i64).chain(std::iter::once(20)),
        )));
        let res = idx.search(&large_in, metrics).await.unwrap();
        assert_eq!(
            res.row_addrs().selected_rows(),
            &RowAddrTreeMap::from_iter([2, 3]),
            "{label}: IsIn(>256) must match zone 1"
        );
    }

    // Invalid zone fragment ID (> u32::MAX) after a zero-length zone 0 must fail on both paths.
    let dir_bad = TempObjDir::default();
    let store_bad = make_local_store(
        Arc::new(Storage::local()),
        &dir_bad,
        Arc::new(LanceCache::no_cache()),
    );
    write_raw_bloomfilter_file(
        store_bad.as_ref(),
        &params,
        vec![
            (0, 0, 0, true, Some(f0.to_bytes())),
            (u64::from(u32::MAX) + 1, 2, 2, false, Some(f1.to_bytes())),
        ],
        None,
    )
    .await;
    for (label, cache) in [
        ("Path 1", LanceCache::no_cache()),
        ("Path 2", shared_quick_cache(8 * 1024 * 1024)),
    ] {
        let idx = BloomFilterIndex::load(store_bad.clone(), None, &cache)
            .await
            .unwrap();
        let err = idx
            .candidate_fragment_ids(&bool_null_first, metrics)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("Invalid zone fragment ID"),
            "{label}: expected Invalid zone fragment ID error, got {err}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Three-state IS NULL wire I/O, column projection, and legacy maintenance parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_three_state_is_null_zero_bloom_column_reads_and_wire_bytes() {
    let metrics = &NoOpMetricsCollector;
    let params = BloomFilterIndexBuilderParams::new(8192, 0.00057);

    // Build a multi-zone file (~512 KiB of bloom_filter_data) so the file reader tail read
    // cannot accidentally overlap the entire bloom payload.
    let make_rows = |has_any_null: bool| {
        let filter_bytes = Sbbf::with_ndv_fpp(8192, 0.00057).unwrap().to_bytes();
        (0..32_u64)
            .map(|i| {
                (
                    i / 4,
                    (i % 4) * 8192,
                    8192,
                    has_any_null && i % 8 == 0,
                    Some(filter_bytes.clone()),
                )
            })
            .collect::<Vec<_>>()
    };

    // State 1: Some(non_empty) -> Exact, 0 bloom_filter_data reads, tiny wire bytes.
    // State 2: Some(empty) -> Exact(empty), 0 bloom_filter_data reads, tiny wire bytes.
    // State 3: Legacy None -> AtMost(zones with has_null), 0 bloom_filter_data reads, tiny wire bytes.
    let configs = [
        (
            "known_non_empty",
            make_rows(true),
            Some(RowAddrTreeMap::from_iter([0, 2 << 32, 4 << 32])),
            true,
        ),
        (
            "known_empty",
            make_rows(false),
            Some(RowAddrTreeMap::new()),
            true,
        ),
        ("legacy_none", make_rows(true), None, false),
    ];

    for (label, rows, null_bitmap, expect_exact) in configs {
        let dir = TempObjDir::default();
        let os = Arc::new(Storage::local());
        let raw_store = make_local_store(os.clone(), &dir, Arc::new(LanceCache::no_cache()));
        write_raw_bloomfilter_file(raw_store.as_ref(), &params, rows, null_bitmap).await;
        let payload_total_bytes = 32 * 32 * 1024_u64; // 1 MiB (32 KiB per SBBF)

        let counting = Arc::new(ProjectionCountingStore {
            inner: raw_store.clone(),
            bloom_col_reads: Arc::new(AtomicUsize::new(0)),
            meta_only_reads: Arc::new(AtomicUsize::new(0)),
            global_buf_reads: Arc::new(AtomicUsize::new(0)),
        });
        let eager = load_eager_reference(raw_store.clone()).await;

        let _ = os.io_stats_incremental();
        let cache = shared_quick_cache(16 * 1024 * 1024);
        let idx = BloomFilterIndex::load(counting.clone(), None, &cache)
            .await
            .unwrap();
        let res = idx
            .search(&BloomFilterQuery::IsNull(), metrics)
            .await
            .unwrap();
        let frags = idx
            .candidate_fragment_ids(&BloomFilterQuery::IsNull(), metrics)
            .await
            .unwrap();
        let io = os.io_stats_incremental();

        assert_eq!(res.is_exact(), expect_exact, "{label}: exactness mismatch");
        assert_eq!(
            res,
            eager
                .search(&BloomFilterQuery::IsNull(), metrics)
                .await
                .unwrap(),
            "{label}: IS NULL search parity mismatch"
        );
        assert_eq!(
            frags,
            eager
                .candidate_fragment_ids(&BloomFilterQuery::IsNull(), metrics)
                .await
                .unwrap(),
            "{label}: IS NULL candidate_fragment_ids parity mismatch"
        );
        assert_eq!(
            counting.bloom_col_reads.load(Ordering::Relaxed),
            0,
            "{label}: IS NULL must perform 0 explicit bloom_filter_data column reads"
        );
        assert!(
            io.read_bytes < payload_total_bytes / 4,
            "{label}: IS NULL wire read ({} B) must be far below bloom payload ({} B)",
            io.read_bytes,
            payload_total_bytes
        );

        // Verify calculate_included_frags also performs 0 bloom_filter_data reads.
        let got_frags = idx.calculate_included_frags().await.unwrap();
        assert_eq!(
            got_frags,
            eager.calculate_included_frags().await.unwrap(),
            "{label}: calculate_included_frags parity mismatch"
        );
        assert_eq!(
            counting.bloom_col_reads.load(Ordering::Relaxed),
            0,
            "{label}: calculate_included_frags must perform 0 bloom_filter_data reads"
        );
    }
}

#[tokio::test]
async fn test_legacy_none_update_and_merge_parity_with_warm_cache() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let store_a = make_local_store(
        Arc::new(Storage::local()),
        &dir_a,
        Arc::new(LanceCache::no_cache()),
    );
    let store_b = make_local_store(
        Arc::new(Storage::local()),
        &dir_b,
        Arc::new(LanceCache::no_cache()),
    );
    let params = BloomFilterIndexBuilderParams::new(4, 0.01);

    let mut f0 = Sbbf::with_ndv_fpp(4, 0.01).unwrap();
    f0.insert(&10_i64);
    write_raw_bloomfilter_file(
        store_a.as_ref(),
        &params,
        vec![(0, 0, 3, true, Some(f0.to_bytes()))],
        None,
    )
    .await;
    BloomFilterIndexPlugin::train_bloomfilter_index(
        make_multi_frag_i64_stream(&[(1, vec![Some(20), None, Some(30)])]),
        store_b.as_ref(),
        Some(params.clone()),
        &NoopIndexBuildProgress,
    )
    .await
    .unwrap();

    // Load both with warm QuickCache AND prewarm so slab hits during maintenance!
    let cache = shared_quick_cache(16 * 1024 * 1024);
    let idx_a = BloomFilterIndex::load(store_a.clone(), None, &cache)
        .await
        .unwrap();
    let idx_b = BloomFilterIndex::load(store_b.clone(), None, &cache)
        .await
        .unwrap();
    idx_a.prewarm().await.unwrap();
    idx_b.prewarm().await.unwrap();

    // Merge legacy (None) + modern (Some) -> merged must stay legacy (None / AtMost).
    let dir_merged = TempObjDir::default();
    let store_merged = make_local_store(
        Arc::new(Storage::local()),
        &dir_merged,
        Arc::new(LanceCache::no_cache()),
    );
    merge_bloomfilter_indices(
        &[
            (idx_a.as_ref(), &RoaringBitmap::from_iter([0])),
            (idx_b.as_ref(), &RoaringBitmap::from_iter([1])),
        ],
        store_merged.as_ref(),
    )
    .await
    .unwrap();
    let merged = BloomFilterIndex::load(store_merged.clone(), None, &cache)
        .await
        .unwrap();
    let eager_merged = load_eager_reference(store_merged).await;
    let metrics = &NoOpMetricsCollector;
    let is_null_res = merged
        .search(&BloomFilterQuery::IsNull(), metrics)
        .await
        .unwrap();
    assert!(
        !is_null_res.is_exact(),
        "merged legacy+modern must stay AtMost"
    );
    assert_eq!(
        is_null_res,
        eager_merged
            .search(&BloomFilterQuery::IsNull(), metrics)
            .await
            .unwrap()
    );

    // Update modern prewarmed index with new data -> must still materialize independent null bitmap
    // even though the slab was already cached!
    let dir_upd = TempObjDir::default();
    let store_upd = make_local_store(
        Arc::new(Storage::local()),
        &dir_upd,
        Arc::new(LanceCache::no_cache()),
    );
    idx_b
        .update(
            make_multi_frag_i64_stream(&[(2, vec![None, Some(40)])]),
            store_upd.as_ref(),
            Some(OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::from_iter([1]),
                to_remove: RoaringBitmap::new(),
            }),
        )
        .await
        .unwrap();
    let upd = BloomFilterIndex::load(store_upd, None, &cache)
        .await
        .unwrap();
    assert_eq!(
        upd.search(&BloomFilterQuery::IsNull(), metrics)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::from_iter([(1u64 << 32) + 1, 2u64 << 32]))
    );
}

// ---------------------------------------------------------------------------
// 6. Deferred corrupt-payload errors fail closed at first consumption
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_corrupt_payload_fails_closed_across_search_prewarm_and_maintenance() {
    let params = BloomFilterIndexBuilderParams::new(4, 0.01);
    let corrupt_cases: [(&str, Option<Vec<u8>>); 3] = [
        ("empty_bytes", Some(Vec::new())),
        ("non_multiple_of_32", Some(vec![0xAA; 17])),
        ("null_binary_row", None),
    ];

    for (label, bad_bytes) in corrupt_cases {
        let dir = TempObjDir::default();
        let store = make_local_store(
            Arc::new(Storage::local()),
            &dir,
            Arc::new(LanceCache::no_cache()),
        );
        write_raw_bloomfilter_file(
            store.as_ref(),
            &params,
            vec![(0, 0, 4, false, bad_bytes)],
            Some(RowAddrTreeMap::new()),
        )
        .await;

        let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(1)));
        let metrics = &NoOpMetricsCollector;

        // Path 1 search fails closed.
        let p1 = BloomFilterIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap();
        let err = p1.search(&q, metrics).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label} Path 1 search: {err}"
        );

        // Path 2 search fails closed.
        let cache = shared_quick_cache(8 * 1024 * 1024);
        let p2 = BloomFilterIndex::load(store.clone(), None, &cache)
            .await
            .unwrap();
        let err = p2.search(&q, metrics).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label} Path 2 search: {err}"
        );

        // Enabled prewarm fails closed.
        let err = p2.prewarm().await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label} prewarm: {err}"
        );

        // Maintenance (update & merge) fails closed.
        let out_dir = TempObjDir::default();
        let out_store = make_local_store(
            Arc::new(Storage::local()),
            &out_dir,
            Arc::new(LanceCache::no_cache()),
        );
        let Err(err) = p2
            .update(
                make_multi_frag_i64_stream(&[(1, vec![Some(5)])]),
                out_store.as_ref(),
                None,
            )
            .await
        else {
            panic!("{label} update unexpectedly succeeded");
        };
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label} update: {err}"
        );

        let Err(err) = merge_bloomfilter_indices_with_new_data(
            &[(p2.as_ref(), &RoaringBitmap::from_iter([0]))],
            make_multi_frag_i64_stream(&[(1, vec![Some(5)])]),
            out_store.as_ref(),
        )
        .await
        else {
            panic!("{label} merge unexpectedly succeeded");
        };
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "{label} merge: {err}"
        );
    }

    // Also verify empty index (`num_zones == 0`) works cleanly across both paths.
    let empty_dir = TempObjDir::default();
    let empty_store = make_local_store(
        Arc::new(Storage::local()),
        &empty_dir,
        Arc::new(LanceCache::no_cache()),
    );
    let mut builder = BloomFilterIndexBuilder::try_new(params).unwrap();
    builder.blocks = Vec::new();
    builder.null_rows = Some(RowAddrTreeMap::new());
    builder.write_index(empty_store.as_ref()).await.unwrap();
    let cache = shared_quick_cache(8 * 1024 * 1024);
    let empty_idx = BloomFilterIndex::load(empty_store, None, &cache)
        .await
        .unwrap();
    empty_idx.prewarm().await.unwrap();
    assert_eq!(
        empty_idx
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(1))),
                &NoOpMetricsCollector
            )
            .await
            .unwrap(),
        SearchResult::at_most(RowAddrTreeMap::new())
    );
    assert_eq!(
        empty_idx
            .search(&BloomFilterQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::new())
    );
}

// ---------------------------------------------------------------------------
// 7. Deterministic nonresident-backend breaker activation, oversized
//    heterogeneous cumulative-payload fallback, and plugin cache store rebind
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct NonRetainingCacheBackend {
    capacity: usize,
    get_or_insert_calls: Arc<AtomicUsize>,
}

#[lance_derive::async_trait]
impl lance_core::cache::CacheBackend for NonRetainingCacheBackend {
    async fn get(
        &self,
        _key: &lance_core::cache::InternalCacheKey,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) -> Option<lance_core::cache::CacheEntry> {
        None
    }

    async fn insert(
        &self,
        _key: &lance_core::cache::InternalCacheKey,
        _entry: lance_core::cache::CacheEntry,
        _size_bytes: usize,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) {
        // Deliberately drop every inserted entry to simulate non-retaining admission.
    }

    async fn get_or_insert<'a>(
        &self,
        _key: &lance_core::cache::InternalCacheKey,
        loader: lance_core::cache::CacheLoader<'a>,
        _codec: Option<lance_core::cache::CacheCodec>,
    ) -> lance_core::Result<(lance_core::cache::CacheEntry, bool)> {
        self.get_or_insert_calls.fetch_add(1, Ordering::Relaxed);
        let (entry, _size) = loader.await?;
        Ok((entry, false))
    }

    async fn clear(&self) {}

    async fn num_entries(&self) -> usize {
        0
    }

    async fn size_bytes(&self) -> usize {
        0
    }

    fn capacity_bytes(&self) -> Option<usize> {
        Some(self.capacity)
    }
}

#[tokio::test]
async fn test_deterministic_nonresident_backend_trips_circuit_breaker() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    let store = build_sized_fixture(os, &dir, 16, 1000, 0.01).await;
    let eager = load_eager_reference(store.clone()).await;

    let loader_calls = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(NonRetainingCacheBackend {
        capacity: 64 * 1024 * 1024,
        get_or_insert_calls: loader_calls.clone(),
    });
    let cache = LanceCache::with_backend(backend);

    let idx = BloomFilterIndex::load(store, None, &cache).await.unwrap();
    let metrics = &NoOpMetricsCollector;
    let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(500)));
    let expected = eager.search(&q, metrics).await.unwrap();

    assert!(
        !idx.lazy.as_ref().unwrap().is_breaker_tripped(),
        "breaker must start closed"
    );

    // Miss 1 -> slab inserted, post-insert residency check sees None (count = 1).
    assert_eq!(idx.search(&q, metrics).await.unwrap(), expected);
    assert_eq!(loader_calls.load(Ordering::Relaxed), 1);
    assert!(!idx.lazy.as_ref().unwrap().is_breaker_tripped());

    // Miss 2 -> post-insert residency check sees None again (count = 2 >= threshold) -> trips!
    assert_eq!(idx.search(&q, metrics).await.unwrap(), expected);
    assert_eq!(loader_calls.load(Ordering::Relaxed), 2);
    assert!(
        idx.lazy.as_ref().unwrap().is_breaker_tripped(),
        "breaker must trip after 2 consecutive nonresident misses"
    );

    // Search 3 must bypass cache slab loader completely and stream via Path 1.
    assert_eq!(idx.search(&q, metrics).await.unwrap(), expected);
    assert_eq!(
        loader_calls.load(Ordering::Relaxed),
        2,
        "after breaker trips, search must stream via Path 1 without invoking cache loader"
    );
}

#[tokio::test]
async fn test_heterogeneous_cross_batch_cumulative_payload_exceeding_cache_falls_back_to_streaming()
{
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    let store = make_local_store(os, &dir, Arc::new(LanceCache::no_cache()));

    // Batch 0 (rows 0..256): tiny 32 B SBBFs -> first-row estimate = 320 * 32 B = 10 KiB
    // (easily fits in a 512 KiB cache!).
    // Batch 1 (rows 256..320): 64 rows of 16 KiB SBBFs = 1 MiB cumulative actual payload
    // (> 512 KiB cache!). Must abort heterogeneous cache materialization and stream via Path 1!
    let mut rows: Vec<RawBloomFilterRow> = Vec::with_capacity(320);
    for i in 0..320_u64 {
        let mut sbbf = if i < 256 {
            Sbbf::with_ndv_fpp(1, 0.25).unwrap() // 32 B
        } else {
            Sbbf::with_ndv_fpp(8192, 0.00057).unwrap() // 32 KiB
        };
        sbbf.insert(&(i as i64 * 100));
        rows.push((0, i * 2, 2, i == 270, Some(sbbf.to_bytes())));
    }
    assert_eq!(rows[0].4.as_ref().unwrap().len(), 32);
    assert_eq!(rows[260].4.as_ref().unwrap().len(), 32 * 1024);

    let params = BloomFilterIndexBuilderParams::new(1, 0.25);
    write_raw_bloomfilter_file(store.as_ref(), &params, rows, None).await;

    let eager = load_eager_reference(store.clone()).await;
    // 512 KiB cache: easily admits `320 * 32 B = 10 KiB`, CANNOT admit `64 * 32 KiB = 2 MiB`!
    let cache = shared_quick_cache(512 * 1024);
    let idx = BloomFilterIndex::load(store, None, &cache).await.unwrap();
    let metrics = &NoOpMetricsCollector;

    for key in [0_i64, 100 * 100, 260 * 100, 319 * 100, 999_999] {
        let q = BloomFilterQuery::Equals(ScalarValue::Int64(Some(key)));
        let got = idx.search(&q, metrics).await.unwrap();
        let exp = eager.search(&q, metrics).await.unwrap();
        assert_eq!(got, exp, "streaming fallback parity mismatch for key={key}");
    }
    // prewarm() must also succeed gracefully without admitting an oversized heterogeneous entry
    // (only tiny zone metadata for legacy IS NULL may be cached, never the 2 MiB payload slab).
    idx.prewarm().await.unwrap();
    assert!(
        !idx.lazy.as_ref().unwrap().is_slab_resident_for_test().await,
        "oversized heterogeneous file must not retain a slab in the 512 KiB cache"
    );
    assert!(
        cache.size_bytes().await < 32 * 1024,
        "cache must hold at most lightweight zone metadata, got {} bytes",
        cache.size_bytes().await
    );
}

#[tokio::test]
async fn test_plugin_get_from_cache_rebinds_deferred_reads_to_current_request_store() {
    use std::sync::Weak;

    use lance_core::cache::CacheBackend;

    use crate::scalar::registry::ScalarIndexPlugin;

    let dir = TempObjDir::default();
    let shared_os = Arc::new(Storage::local());
    let _ = build_sized_fixture(shared_os.clone(), &dir, 16, 1000, 0.01).await;

    // Share the SAME Storage across s1 and s2 so `is_same_storage_binding` is true
    // while each store carries its own scheduler (matching statistics -> pruning sequence).
    // Share ONE CacheBackend between index cache and metadata cache to verify `put_in_cache`
    // stores a detached snapshot with no Arc retention cycle.
    let weak_backend: Weak<dyn CacheBackend>;
    {
        let shared_backend: Arc<dyn CacheBackend> =
            Arc::new(QuickCacheBackend::with_capacity(16 * 1024 * 1024));
        weak_backend = Arc::downgrade(&shared_backend);
        let cache = LanceCache::with_backend(shared_backend.clone());
        let metadata_cache = Arc::new(LanceCache::with_backend(shared_backend));
        let plugin = BloomFilterIndexPlugin;
        let details =
            prost_types::Any::from_msg(&crate::pb::BloomFilterIndexDetails::default()).unwrap();

        let s1 = make_local_store(shared_os.clone(), &dir, metadata_cache.clone());
        let s2 = make_local_store(shared_os, &dir, metadata_cache);

        let idx1 = plugin
            .load_index(s1.clone(), &details, 0, None, &cache)
            .await
            .unwrap();
        plugin.put_in_cache(s1.clone(), &cache, idx1).await.unwrap();

        // Subsequent request opens from cache with `s2` -> must hit cache AND rebind lazy store to `s2`.
        let idx2 = plugin
            .get_from_cache(s2.clone(), None, &cache)
            .await
            .unwrap()
            .expect("must hit ScalarIndexCacheKey for same storage binding");
        let bf2 = idx2.as_any().downcast_ref::<BloomFilterIndex>().unwrap();
        let s2_dyn: Arc<dyn IndexStore> = s2;
        assert!(
            Arc::ptr_eq(&bf2.lazy.as_ref().unwrap().store_for_test(), &s2_dyn),
            "get_from_cache must rebind lazy deferred I/O to the current request's IndexStore"
        );
        let result = idx2
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(1))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(result.row_addrs().selected_rows().len().unwrap() > 0);
        assert!(cache.stats().await.num_entries > 0);
    }

    assert!(
        weak_backend.upgrade().is_none(),
        "put_in_cache must store a detached Bloom snapshot so shared cache backends reclaim cleanly"
    );
}

#[test]
fn coalesced_cold_open_rebinds_bloom_payload_to_waiter_runtime() {
    use std::time::Duration;

    use futures::FutureExt;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use tokio::runtime::Builder;
    use tokio::sync::oneshot;

    use crate::scalar::registry::{
        ScalarIndexPlugin, single_flight_store_bound_open_with_snapshot,
    };

    let first = Builder::new_current_thread().enable_all().build().unwrap();
    let second = Builder::new_current_thread().enable_all().build().unwrap();
    let dir = TempObjDir::default();
    let storage = Arc::new(Storage::local());
    let make_store = || {
        let scheduler = ScanScheduler::new(
            storage.clone(),
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        assert!(!scheduler.uses_lite_scheduler());
        Arc::new(
            LanceIndexStore::new(
                storage.clone(),
                (*dir).clone(),
                Arc::new(LanceCache::no_cache()),
            )
            .with_scheduler(scheduler),
        ) as Arc<dyn IndexStore>
    };
    let first_store = first.block_on(async { make_store() });
    let second_store = second.block_on(async { make_store() });
    assert!(first_store.is_same_storage_binding(second_store.as_ref()));
    first
        .block_on(BloomFilterIndexPlugin::train_bloomfilter_index(
            make_stream(Arc::new(Int64Array::from(vec![42])), 0, 0),
            first_store.as_ref(),
            None,
            &NoopIndexBuildProgress,
        ))
        .unwrap();

    let cache = LanceCache::with_capacity(1024 * 1024);
    let first_cache = cache.clone();
    let (entered, loading) = oneshot::channel();
    let (release, resume) = oneshot::channel();
    let leader = first.spawn(async move {
        BloomFilterIndexPlugin
            .get_or_insert_in_cache(
                first_store.clone(),
                None,
                &first_cache,
                async {
                    entered.send(()).unwrap();
                    resume.await.unwrap();
                    Ok(
                        BloomFilterIndex::load(first_store, None, &first_cache).await?
                            as Arc<dyn ScalarIndex>,
                    )
                }
                .boxed(),
            )
            .await
            .unwrap()
    });
    first.block_on(loading).unwrap();

    // Enter the shared opener after a cold miss, while the leader still
    // owns the load. The waiter must never execute its own loader.
    let mut waiter = Box::pin(single_flight_store_bound_open_with_snapshot(
        second_store.clone(),
        &cache,
        async { panic!("the cold waiter must coalesce with the leader") }.boxed(),
        |_| async {
            BloomFilterIndexPlugin
                .get_from_cache(second_store.clone(), None, &cache)
                .await
        },
        |index| BloomFilterIndexPlugin.cache_snapshot(index),
    ));
    second.block_on(async {
        assert!(futures::poll!(&mut waiter).is_pending());
    });
    release.send(()).unwrap();
    let leader_view = first.block_on(leader).unwrap();
    let waiter_view = second.block_on(waiter).unwrap();
    drop(first);

    let bloom = waiter_view
        .as_any()
        .downcast_ref::<BloomFilterIndex>()
        .unwrap();
    let lazy = bloom.lazy.as_ref().unwrap();
    assert!(
        Arc::ptr_eq(&lazy.store_for_test(), &second_store),
        "the coalesced Bloom handle must use the waiter's request store"
    );
    assert!(!Arc::ptr_eq(&leader_view, &waiter_view));
    second.block_on(async {
        assert!(!lazy.is_slab_resident_for_test().await);
        storage.io_stats_incremental();
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            waiter_view.search(
                &BloomFilterQuery::Equals(ScalarValue::Int64(Some(42))),
                &NoOpMetricsCollector,
            ),
        )
        .await
        .expect("cold Bloom payload should be read on the surviving runtime")
        .unwrap();
        assert_eq!(result.row_addrs().selected_rows().len(), Some(1));
        assert!(storage.io_stats_incremental().read_iops > 0);
    });
}

#[test]
fn json_bloom_generic_cache_rebinds_after_opening_runtime_shuts_down() {
    use std::time::Duration;

    use futures::FutureExt;
    use lance_index_core::remapping::BatchRowIdRemapper;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use tokio::runtime::Builder;

    use crate::scalar::json::{JsonIndex, JsonQuery};
    use crate::scalar::registry::single_flight_store_bound_open_with_snapshot;

    #[derive(Debug)]
    struct IdentityBatchRemapper;

    #[lance_derive::async_trait]
    impl BatchRowIdRemapper for IdentityBatchRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> lance_core::Result<Vec<Option<u64>>> {
            Ok(row_ids.iter().copied().map(Some).collect())
        }
    }

    let first = Builder::new_current_thread().enable_all().build().unwrap();
    let second = Builder::new_current_thread().enable_all().build().unwrap();
    let dir = TempObjDir::default();
    let storage = Arc::new(Storage::memory());
    let make_store = || {
        let scheduler = ScanScheduler::new(
            storage.clone(),
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        assert!(!scheduler.uses_lite_scheduler());
        Arc::new(
            LanceIndexStore::new(
                storage.clone(),
                (*dir).clone(),
                Arc::new(LanceCache::no_cache()),
            )
            .with_scheduler(scheduler),
        ) as Arc<dyn IndexStore>
    };
    let first_store = first.block_on(async { make_store() });
    let second_store = second.block_on(async { make_store() });
    assert!(first_store.is_same_storage_binding(second_store.as_ref()));
    first
        .block_on(BloomFilterIndexPlugin::train_bloomfilter_index(
            make_stream(Arc::new(Int64Array::from(vec![42])), 0, 0),
            first_store.as_ref(),
            None,
            &NoopIndexBuildProgress,
        ))
        .unwrap();

    let details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
        path: "v".into(),
        target_details: Some(
            prost_types::Any::from_msg(&crate::pb::BloomFilterIndexDetails::default()).unwrap(),
        ),
        target_data_type: crate::pb::JsonTargetDataType::Int64 as i32,
        target_index_version: Some(0),
    })
    .unwrap();
    let registry = crate::registry::IndexPluginRegistry::with_default_plugins();
    let plugin = registry.get_plugin_by_name("json").unwrap();
    let cache = LanceCache::with_capacity(1024 * 1024);
    let remapping: Arc<dyn BatchRowIdRemapper> = Arc::new(IdentityBatchRemapper);

    let first_view = first
        .block_on(single_flight_store_bound_open_with_snapshot(
            first_store.clone(),
            &cache,
            plugin.load_index_with_remapping(
                first_store.clone(),
                &details,
                0,
                Some(remapping.clone()),
                &cache,
            ),
            |index| {
                std::future::ready(plugin.rebind_with_remapping_and_cache(
                    index.as_ref(),
                    first_store.clone(),
                    Some(remapping.clone()),
                    &cache,
                ))
            },
            |index| plugin.cache_snapshot(index),
        ))
        .unwrap();
    let second_view = second
        .block_on(single_flight_store_bound_open_with_snapshot(
            second_store.clone(),
            &cache,
            async { panic!("the warm JSON(Bloom) open must not reload") }.boxed(),
            |index| {
                std::future::ready(plugin.rebind_with_remapping_and_cache(
                    index.as_ref(),
                    second_store.clone(),
                    Some(remapping.clone()),
                    &cache,
                ))
            },
            |index| plugin.cache_snapshot(index),
        ))
        .unwrap();

    assert!(
        !Arc::ptr_eq(&first_view, &second_view),
        "warm JSON(Bloom) open must rebind per request instead of reusing the live handle"
    );
    let json = second_view.as_any().downcast_ref::<JsonIndex>().unwrap();
    let bloom = json
        .target_index()
        .as_any()
        .downcast_ref::<BloomFilterIndex>()
        .unwrap();
    let lazy = bloom.lazy.as_ref().unwrap();
    assert!(Arc::ptr_eq(&lazy.store_for_test(), &second_store));
    assert!(!Arc::ptr_eq(&lazy.store_for_test(), &first_store));
    second.block_on(async {
        assert!(!lazy.is_slab_resident_for_test().await);
    });
    drop(first);

    second.block_on(async {
        let query = JsonQuery::new(
            Arc::new(BloomFilterQuery::Equals(ScalarValue::Int64(Some(42)))),
            "v".into(),
        );
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            second_view.search(&query, &NoOpMetricsCollector),
        )
        .await
        .expect("a warm JSON(Bloom) handle must read on the surviving runtime")
        .unwrap();
        assert_eq!(result.row_addrs().selected_rows().len(), Some(1));
    });
}

#[tokio::test]
async fn test_heterogeneous_reconstruction_exact_capacity_stays_resident_in_512k_cache() {
    let dir = TempObjDir::default();
    let os = Arc::new(Storage::local());
    let store = make_local_store(os.clone(), &dir, Arc::new(LanceCache::no_cache()));

    // Exact Step 2A r2 boundary case: 4096 rows of 32 B SBBFs + 256 rows of 64 B SBBFs
    // (total_rows = 4352). Pre-allocating exact `total_rows` capacity keeps the row-major
    // entry (~382 KiB + 64 KiB reserve) strictly within a 512 KiB shared QuickCache,
    // whereas `Vec::reserve` doubling 4096 -> 8192 would bloat DeepSizeOf to ~592 KiB
    // and fail retention!
    let mut rows: Vec<RawBloomFilterRow> = Vec::with_capacity(4352);
    let mut base_32 = Sbbf::with_ndv_fpp(1, 0.25).unwrap();
    base_32.insert(&10_i64);
    let bytes_32 = base_32.to_bytes();
    assert_eq!(bytes_32.len(), 32);

    let mut base_64 = Sbbf::new(&[0_u8; 64]).unwrap();
    base_64.insert(&20_i64);
    let bytes_64 = base_64.to_bytes();
    assert_eq!(bytes_64.len(), 64);

    for i in 0..4352_u64 {
        let payload = if i < 4096 {
            bytes_32.clone()
        } else {
            bytes_64.clone()
        };
        rows.push((0, i * 2, 2, false, Some(payload)));
    }

    let params = BloomFilterIndexBuilderParams::new(1, 0.25);
    write_raw_bloomfilter_file(store.as_ref(), &params, rows, Some(RowAddrTreeMap::new())).await;

    let eager = load_eager_reference(store.clone()).await;
    let cache = shared_quick_cache(512 * 1024);
    let idx = BloomFilterIndex::load(store, None, &cache).await.unwrap();
    let metrics = &NoOpMetricsCollector;

    let q1 = BloomFilterQuery::Equals(ScalarValue::Int64(Some(10)));
    let q2 = BloomFilterQuery::Equals(ScalarValue::Int64(Some(20)));
    assert_eq!(
        idx.search(&q1, metrics).await.unwrap(),
        eager.search(&q1, metrics).await.unwrap()
    );
    assert!(
        idx.lazy.as_ref().unwrap().is_slab_resident_for_test().await,
        "exact-capacity reconstructed heterogeneous entry (~382 KiB) must stay resident in 512 KiB shared QuickCache"
    );

    // Subsequent search must hit cache with 0 storage GETs.
    let _ = os.io_stats_incremental();
    assert_eq!(
        idx.search(&q2, metrics).await.unwrap(),
        eager.search(&q2, metrics).await.unwrap()
    );
    let io = os.io_stats_incremental();
    assert_eq!(
        io.read_iops, 0,
        "warm search on resident exact-capacity heterogeneous entry must issue 0 GETs, got {io:?}"
    );
}
