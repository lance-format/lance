// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::HashMap;
use std::ops::{Bound, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_array::{ArrayRef, Int32Array, NullArray, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion_common::ScalarValue;
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream;
use lance_core::cache::LanceCache;
use lance_core::deepsize::{Context as DeepSizeContext, DeepSizeOf};
use lance_core::utils::tempfile::TempObjDir;
use lance_core::{Error, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_index_core::remapping::BatchRowIdRemapper;
use lance_io::object_store::ObjectStore;
use lance_select::{RowAddrTreeMap, RowSetOps};
use roaring::{RoaringBitmap, RoaringTreemap};
use tokio::sync::Notify;

use super::{
    HarvestedZoneSeed, NULL_BITMAP_META_KEY, ReusedZones, ScannedZones, SeedOutcome,
    ZONEMAP_FILENAME, ZoneMapIndex, ZoneMapIndexBuilderParams, ZoneMapIndexPlugin,
    ZoneMapIndexVersion, ZoneMapSeedWriter, ZoneMapSegmentBase, build_zonemap_segment,
    collect_zonemap_sources, make_zone_map_index_details, merge_zonemap_indices_with_filters,
    train_zonemap_scan,
};
use crate::metrics::{MetricsCollector, NoOpMetricsCollector};
use crate::progress::NoopIndexBuildProgress;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::registry::{BasicTrainer, ScalarIndexPlugin};
use crate::scalar::seed::{FragmentSeed, IndexSeedWriter};
use crate::scalar::{
    IndexFile, IndexReader, IndexStore, IndexWriter, RowIdRemapper, SargableQuery, ScalarIndex,
    SearchResult,
};

const VALUE_COL: &str = "value";

#[derive(Default)]
struct CountingMetrics {
    cache_hits: AtomicUsize,
    cache_misses: AtomicUsize,
}

impl MetricsCollector for CountingMetrics {
    fn record_comparisons(&self, _comparisons: usize) {}
    fn record_parts_loaded(&self, _num_parts: usize) {}
    fn record_index_loads(&self, _num_indexes: usize) {}
    fn record_index_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::SeqCst);
    }
    fn record_index_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct StoreCounters {
    open_calls: AtomicUsize,
    active_readers: AtomicUsize,
    global_buffer_reads: AtomicUsize,
    fail_next_global_buffer: AtomicBool,
    gate_entered: Notify,
    gate_release: Notify,
    gate_enabled: AtomicBool,
}

struct TrackingReader {
    inner: Arc<dyn IndexReader>,
    counters: Arc<StoreCounters>,
}

impl Drop for TrackingReader {
    fn drop(&mut self) {
        self.counters.active_readers.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl IndexReader for TrackingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        self.counters
            .global_buffer_reads
            .fetch_add(1, Ordering::SeqCst);
        if self.counters.gate_enabled.load(Ordering::SeqCst) {
            self.counters.gate_entered.notify_waiters();
            self.counters.gate_release.notified().await;
        }
        if self
            .counters
            .fail_next_global_buffer
            .swap(false, Ordering::SeqCst)
        {
            return Err(Error::io("injected transient null_bitmap read failure"));
        }
        self.inner.read_global_buffer(index).await
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.inner.read_range(range, projection).await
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

#[derive(Clone)]
struct TrackingStore {
    inner: Arc<dyn IndexStore>,
    counters: Arc<StoreCounters>,
    pin_local_files: bool,
}

impl std::fmt::Debug for TrackingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackingStore")
            .field("pin_local_files", &self.pin_local_files)
            .finish()
    }
}

impl DeepSizeOf for TrackingStore {
    fn deep_size_of_children(&self, context: &mut DeepSizeContext) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for TrackingStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn readers_may_pin_local_files(&self) -> bool {
        self.pin_local_files
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        self.counters.open_calls.fetch_add(1, Ordering::SeqCst);
        let reader = self.inner.open_index_file(name).await?;
        self.counters.active_readers.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(TrackingReader {
            inner: reader,
            counters: self.counters.clone(),
        }))
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            counters: self.counters.clone(),
            pin_local_files: self.pin_local_files,
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            counters: self.counters.clone(),
            pin_local_files: self.pin_local_files,
        })
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

fn new_local_store(dir: &TempObjDir) -> Arc<LanceIndexStore> {
    Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dir.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ))
}

fn make_int_stream(fragments: Vec<(u64, Vec<Option<i32>>)>) -> SendableRecordBatchStream {
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COL, DataType::Int32, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batches: Vec<datafusion_common::Result<RecordBatch>> = fragments
        .into_iter()
        .map(|(frag_id, values)| {
            let addrs: Vec<u64> = (0..values.len() as u64)
                .map(|off| (frag_id << 32) | off)
                .collect();
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(values)) as ArrayRef,
                    Arc::new(UInt64Array::from(addrs)) as ArrayRef,
                ],
            )?)
        })
        .collect();
    Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)))
}

async fn train_int_zonemap(
    store: &dyn IndexStore,
    params: ZoneMapIndexBuilderParams,
    fragments: Vec<(u64, Vec<Option<i32>>)>,
) {
    let plugin = ZoneMapIndexPlugin;
    let field = Field::new(VALUE_COL, DataType::Int32, true);
    let request = plugin
        .new_training_request(&serde_json::to_string(&params).unwrap(), &field)
        .unwrap();
    plugin
        .train_index(
            make_int_stream(fragments),
            store,
            request,
            None,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();
}

#[derive(Debug)]
struct MapRemapper(HashMap<u64, u64>);

impl RowIdRemapper for MapRemapper {
    fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        self.0.get(&row_id).copied()
    }

    fn remap_row_ids_roaring_tree_map(&self, row_ids: &RoaringTreemap) -> RoaringTreemap {
        row_ids
            .iter()
            .filter_map(|id| self.0.get(&id).copied())
            .collect()
    }

    fn remap_row_addrs_tree_map(&self, row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap {
        let mut out = RowAddrTreeMap::new();
        if let Some(iter) = row_addrs.row_addrs() {
            for addr in iter {
                if let Some(mapped) = self.0.get(&u64::from(addr)) {
                    out.insert(*mapped);
                }
            }
        }
        out
    }

    fn remap_row_ids_record_batch(
        &self,
        batch: RecordBatch,
        _col_idx: usize,
    ) -> Result<RecordBatch> {
        Ok(batch)
    }
}

#[derive(Debug)]
struct AsyncMapRemapper(HashMap<u64, u64>);

#[async_trait]
impl BatchRowIdRemapper for AsyncMapRemapper {
    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        Ok(row_ids
            .iter()
            .map(|addr| self.0.get(addr).copied())
            .collect())
    }
}

#[tokio::test]
async fn test_lazy_null_bitmap_skips_global_buffer_on_non_is_null_and_releases_reader() {
    // Case 1: small file (<= 4 KiB local block_size -> SmallReader path).
    // Case 2: large file (> 8 KiB -> local persistent-FD reader path).
    for (pin_local_files, large_file) in [(false, false), (true, true)] {
        let dir = TempObjDir::default();
        let inner = new_local_store(&dir);
        let (rows_per_zone, fragments, expected_nulls, expected_frags) = if large_file {
            // 160 fragments x 4 rows (rows_per_zone = 1) produces > 8 KiB zonemap.lance
            // so ObjectStore::local() takes the persistent-FD reader path (> 4 KiB block_size).
            let mut frags = Vec::with_capacity(160);
            let mut nulls = RowAddrTreeMap::new();
            let mut frag_ids = RoaringBitmap::new();
            for f in 0..160u64 {
                frags.push((
                    f,
                    vec![
                        None,
                        Some((f as i32) * 10 + 1),
                        Some((f as i32) * 10 + 2),
                        Some((f as i32) * 10 + 3),
                    ],
                ));
                nulls.insert(f << 32);
                frag_ids.insert(f as u32);
            }
            (1u64, frags, nulls, frag_ids)
        } else {
            (
                4u64,
                vec![
                    (0, vec![None, Some(10), Some(20), Some(30)]),
                    (1, vec![Some(40), None, Some(60), Some(70)]),
                ],
                RowAddrTreeMap::from_iter([0u64, (1u64 << 32) | 1]),
                RoaringBitmap::from_iter([0, 1]),
            )
        };
        train_int_zonemap(
            inner.as_ref(),
            ZoneMapIndexBuilderParams::new(rows_per_zone),
            fragments,
        )
        .await;
        let files = inner.list_files_with_sizes().await.unwrap();
        let zm_size = files
            .iter()
            .find(|f| f.path == ZONEMAP_FILENAME)
            .expect("zonemap.lance must exist")
            .size_bytes;
        if large_file {
            assert!(
                zm_size > 8 * 1024,
                "large local-FD fixture must exceed 4 KiB local block_size, got {zm_size} bytes"
            );
        } else {
            assert!(
                zm_size <= 4 * 1024,
                "small-reader fixture should stay <= 4 KiB, got {zm_size} bytes"
            );
        }

        let counters = Arc::new(StoreCounters::default());
        let tracking = Arc::new(TrackingStore {
            inner: inner.clone(),
            counters: counters.clone(),
            pin_local_files,
        });
        let cache = LanceCache::with_capacity(4 * 1024 * 1024);

        let index = ZoneMapIndex::load(
            tracking.clone(),
            None,
            &cache,
            false,
            ZoneMapIndexVersion::V1,
        )
        .await
        .unwrap();

        assert!(index.has_null_bitmap());
        assert_eq!(
            counters.global_buffer_reads.load(Ordering::SeqCst),
            0,
            "load() must not eagerly read null_bitmap"
        );
        assert_eq!(
            counters.active_readers.load(Ordering::SeqCst),
            0,
            "load() must drop its IndexReader before returning (pin_local={pin_local_files}, large={large_file})"
        );

        // Non-IS NULL queries must issue zero read_global_buffer calls.
        let eq_val = if large_file { 21 } else { 20 };
        let eq = index
            .search(
                &SargableQuery::Equals(ScalarValue::Int32(Some(eq_val))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(!eq.row_addrs().selected_rows().is_empty());

        let range = index
            .search(
                &SargableQuery::Range(
                    Bound::Included(ScalarValue::Int32(Some(50))),
                    Bound::Included(ScalarValue::Int32(Some(65))),
                ),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(!range.row_addrs().selected_rows().is_empty());

        let is_in = index
            .search(
                &SargableQuery::IsIn(Arc::new(Int32Array::from(vec![
                    Some(10),
                    Some(11),
                    Some(70),
                    Some(71),
                ]))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(!is_in.row_addrs().selected_rows().is_empty());

        let frags = index
            .candidate_fragment_ids(
                &SargableQuery::Equals(ScalarValue::Int32(Some(61))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(frags.is_some());

        assert_eq!(
            counters.global_buffer_reads.load(Ordering::SeqCst),
            0,
            "non-IS NULL queries must never read null_bitmap"
        );
        assert_eq!(counters.active_readers.load(Ordering::SeqCst), 0);

        // First IS NULL lazily loads the bitmap once, caches it, and releases the reader.
        let metrics = CountingMetrics::default();
        let is_null = index
            .search(&SargableQuery::IsNull(), &metrics)
            .await
            .unwrap();
        assert_eq!(is_null, SearchResult::exact(expected_nulls));
        assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.cache_misses.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.cache_hits.load(Ordering::SeqCst), 0);
        assert_eq!(
            counters.active_readers.load(Ordering::SeqCst),
            0,
            "lazy IS NULL must release its IndexReader while index handle stays alive (large={large_file})"
        );

        // Second IS NULL + candidate_fragment_ids(IsNull) hit index_cache with zero extra reads.
        let is_null_2 = index
            .search(&SargableQuery::IsNull(), &metrics)
            .await
            .unwrap();
        assert_eq!(is_null_2, is_null);
        let null_frags = index
            .candidate_fragment_ids(&SargableQuery::IsNull(), &metrics)
            .await
            .unwrap();
        assert_eq!(null_frags, Some(expected_frags));
        assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.cache_hits.load(Ordering::SeqCst), 2);
        assert_eq!(counters.active_readers.load(Ordering::SeqCst), 0);

        // Keep index alive through all assertions above.
        drop(index);
    }

    // Also verify LikePrefix on a non-null Utf8 column issues 0 global buffer reads.
    let str_dir = TempObjDir::default();
    let str_inner = new_local_store(&str_dir);
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COL, DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma", "delta"])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter([Ok(batch)]),
    ));
    let plugin = ZoneMapIndexPlugin;
    let request = plugin
        .new_training_request(
            &serde_json::to_string(&ZoneMapIndexBuilderParams::new(2)).unwrap(),
            &Field::new(VALUE_COL, DataType::Utf8, true),
        )
        .unwrap();
    plugin
        .train_index(
            stream,
            str_inner.as_ref(),
            request,
            None,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();

    let str_counters = Arc::new(StoreCounters::default());
    let str_store = Arc::new(TrackingStore {
        inner: str_inner,
        counters: str_counters.clone(),
        pin_local_files: false,
    });
    let str_index = ZoneMapIndex::load(
        str_store,
        None,
        &LanceCache::no_cache(),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    let prefix_res = str_index
        .search(
            &SargableQuery::LikePrefix(ScalarValue::Utf8(Some("ga".to_string()))),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    assert!(prefix_res.row_addrs().selected_rows().contains(2));
    assert_eq!(str_counters.global_buffer_reads.load(Ordering::SeqCst), 0);
    assert_eq!(str_counters.active_readers.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_shared_unprefixed_cache_isolates_distinct_zonemap_segments() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let store_a = new_local_store(&dir_a);
    let store_b = new_local_store(&dir_b);

    train_int_zonemap(
        store_a.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(0, vec![None, Some(1), None, Some(3)])],
    )
    .await;
    train_int_zonemap(
        store_b.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(5, vec![Some(10), None, Some(12), None])],
    )
    .await;

    let plugin = ZoneMapIndexPlugin;
    let details = make_zone_map_index_details(4, false, true);
    // Intentionally pass the SAME unprefixed LanceCache to both segments via the public plugin API.
    let shared_cache = LanceCache::with_capacity(4 * 1024 * 1024);

    let idx_a = plugin
        .load_index(store_a, &details, 1, None, &shared_cache)
        .await
        .unwrap();
    let idx_b = plugin
        .load_index(store_b, &details, 1, None, &shared_cache)
        .await
        .unwrap();

    let res_a = idx_a
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    let frags_a = idx_a
        .candidate_fragment_ids(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        res_a,
        SearchResult::exact(RowAddrTreeMap::from_iter([0u64, 2]))
    );
    assert_eq!(frags_a, Some(RoaringBitmap::from_iter([0])));

    let res_b = idx_b
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    let frags_b = idx_b
        .candidate_fragment_ids(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        res_b,
        SearchResult::exact(RowAddrTreeMap::from_iter([
            (5u64 << 32) | 1,
            (5u64 << 32) | 3
        ]))
    );
    assert_eq!(frags_b, Some(RoaringBitmap::from_iter([5])));
}

#[tokio::test]
async fn test_seed_built_zero_null_segment_preserves_fragment_entry_and_bytes() {
    let rows_per_zone = 4u64;
    let values: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(10),
        Some(20),
        Some(30),
        Some(40),
    ]));
    let mut seed_writer = ZoneMapSeedWriter::new(VALUE_COL, rows_per_zone, DataType::Int32)
        .unwrap()
        .with_null_positions(true);
    seed_writer.observe_batch(&values).unwrap();
    let seed_bytes = seed_writer.finish().unwrap().unwrap();

    let mut reused = ReusedZones::new(true);
    let outcome = reused
        .reuse(
            &HarvestedZoneSeed {
                seed: FragmentSeed {
                    fragment_id: 7,
                    physical_rows: 4,
                    bytes: seed_bytes,
                    metadata_value: format!("0:{rows_per_zone}"),
                },
                physical_rows: 4,
            },
            rows_per_zone,
            &DataType::Int32,
            false,
        )
        .unwrap();
    assert_eq!(outcome, SeedOutcome::Complete);

    let src_dir = TempObjDir::default();
    let src_inner = new_local_store(&src_dir);
    build_zonemap_segment(
        ZoneMapSegmentBase::New(ZoneMapIndexBuilderParams::new(rows_per_zone)),
        &DataType::Int32,
        reused,
        None,
        &HashMap::new(),
        &[7],
        src_inner.as_ref(),
    )
    .await
    .unwrap();

    // Read the exact persisted null_bitmap bytes directly from the file.
    let raw_file = src_inner.open_index_file(ZONEMAP_FILENAME).await.unwrap();
    let idx: u32 = raw_file
        .schema()
        .metadata
        .get(NULL_BITMAP_META_KEY)
        .unwrap()
        .parse()
        .unwrap();
    let orig_bitmap_bytes = raw_file.read_global_buffer(idx).await.unwrap();
    let expected_map = RowAddrTreeMap::deserialize_from(orig_bitmap_bytes.as_ref()).unwrap();
    let expected_frags: RoaringBitmap = expected_map.iter().map(|(&id, _)| id).collect();
    // Seed-built zero-null segments preserve the empty fragment entry in the map
    // (0 selected rows, non-empty fragment key table).
    assert!(expected_frags.contains(7));
    assert_eq!(expected_map.len(), Some(0));

    let counters = Arc::new(StoreCounters::default());
    let tracking = Arc::new(TrackingStore {
        inner: src_inner.clone(),
        counters: counters.clone(),
        pin_local_files: true,
    });
    let reopened = ZoneMapIndex::load(
        tracking,
        None,
        &LanceCache::with_capacity(1024 * 1024),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();

    // Non-IS NULL skips the bitmap completely.
    let _ = reopened
        .search(
            &SargableQuery::Equals(ScalarValue::Int32(Some(20))),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 0);

    // IS NULL and candidate_fragment_ids(IsNull) match Stock exact representation.
    let is_null = reopened
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(is_null, SearchResult::exact(expected_map));
    let frags = reopened
        .candidate_fragment_ids(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(frags, Some(expected_frags));

    // Maintenance round-trip preserves the exact serialized null_bitmap bytes.
    let dest_dir = TempObjDir::default();
    let dest_store = new_local_store(&dest_dir);
    let reopened_fresh = ZoneMapIndex::load(
        src_inner,
        None,
        &LanceCache::no_cache(),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    merge_zonemap_indices_with_filters(
        &[(reopened_fresh.as_ref(), &RoaringBitmap::from_iter([7]))],
        dest_store.as_ref(),
    )
    .await
    .unwrap();

    let dest_file = dest_store.open_index_file(ZONEMAP_FILENAME).await.unwrap();
    let dest_idx: u32 = dest_file
        .schema()
        .metadata
        .get(NULL_BITMAP_META_KEY)
        .unwrap()
        .parse()
        .unwrap();
    let roundtrip_bytes = dest_file.read_global_buffer(dest_idx).await.unwrap();
    assert_eq!(roundtrip_bytes, orig_bitmap_bytes);
}

#[tokio::test]
async fn test_concurrent_cold_is_null_single_flight_and_cache_hit() {
    let dir = TempObjDir::default();
    let inner = new_local_store(&dir);
    train_int_zonemap(
        inner.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(0, vec![None, Some(1), None, Some(3)])],
    )
    .await;

    let counters = Arc::new(StoreCounters::default());
    counters.gate_enabled.store(true, Ordering::SeqCst);
    let tracking = Arc::new(TrackingStore {
        inner,
        counters: counters.clone(),
        pin_local_files: false,
    });
    let cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let index = ZoneMapIndex::load(tracking, None, &cache, false, ZoneMapIndexVersion::V1)
        .await
        .unwrap();

    let entered = counters.gate_entered.notified();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let idx = index.clone();
        handles.push(tokio::spawn(async move {
            idx.search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
                .await
                .unwrap()
        }));
    }

    // Wait until the single coalesced loader enters read_global_buffer, yield to let peers queue,
    // then release the gate.
    entered.await;
    tokio::task::yield_now().await;
    counters.gate_enabled.store(false, Ordering::SeqCst);
    counters.gate_release.notify_waiters();

    let expected = SearchResult::exact(RowAddrTreeMap::from_iter([0u64, 2]));
    for h in handles {
        assert_eq!(h.await.unwrap(), expected);
    }
    assert_eq!(
        counters.global_buffer_reads.load(Ordering::SeqCst),
        1,
        "concurrent cold IS NULL queries must coalesce to a single global buffer read"
    );
    assert_eq!(counters.active_readers.load(Ordering::SeqCst), 0);

    // Subsequent IS NULL hits the cache with 0 additional reads.
    let metrics = CountingMetrics::default();
    assert_eq!(
        index
            .search(&SargableQuery::IsNull(), &metrics)
            .await
            .unwrap(),
        expected
    );
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 1);
    assert_eq!(metrics.cache_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_lazy_null_bitmap_error_retries_on_same_handle() {
    let dir = TempObjDir::default();
    let inner = new_local_store(&dir);
    train_int_zonemap(
        inner.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(2, vec![Some(1), None, Some(3), None])],
    )
    .await;

    let counters = Arc::new(StoreCounters::default());
    counters
        .fail_next_global_buffer
        .store(true, Ordering::SeqCst);
    let tracking = Arc::new(TrackingStore {
        inner,
        counters: counters.clone(),
        pin_local_files: true,
    });
    let cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let index = ZoneMapIndex::load(tracking, None, &cache, false, ZoneMapIndexVersion::V1)
        .await
        .unwrap();

    // First lazy read fails; error must not be cached.
    let err = index
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("injected transient"));
    assert_eq!(counters.active_readers.load(Ordering::SeqCst), 0);

    // Retry on the exact same handle succeeds with exact null rows.
    let ok = index
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        ok,
        SearchResult::exact(RowAddrTreeMap::from_iter([
            (2u64 << 32) | 1,
            (2u64 << 32) | 3
        ]))
    );
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 2);
    assert_eq!(counters.active_readers.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_reopen_before_maintenance_preserves_old_and_clears_refreshed_nulls() {
    // 1. Train initial nullable index covering fragments 0 and 1.
    let orig_dir = TempObjDir::default();
    let orig_inner = new_local_store(&orig_dir);
    train_int_zonemap(
        orig_inner.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![
            (0, vec![None, Some(1), None, Some(3)]), // nulls: (0,0), (0,2)
            (1, vec![Some(10), None, Some(12), Some(13)]), // nulls: (1,1)
        ],
    )
    .await;

    // Helper: reopen fresh without ever querying IS NULL.
    let reopen_fresh = || {
        let store = orig_inner.clone();
        async move {
            let counters = Arc::new(StoreCounters::default());
            let tracking = Arc::new(TrackingStore {
                inner: store,
                counters: counters.clone(),
                pin_local_files: true,
            });
            let idx = ZoneMapIndex::load(
                tracking,
                None,
                &LanceCache::no_cache(),
                true,
                ZoneMapIndexVersion::V1,
            )
            .await
            .unwrap();
            assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 0);
            (idx, counters)
        }
    };

    // (a) Direct update() without prior IS NULL
    let (fresh, counters) = reopen_fresh().await;
    let upd_dir = TempObjDir::default();
    let upd_store = new_local_store(&upd_dir);
    fresh
        .update(
            make_int_stream(vec![(2, vec![Some(20), Some(21), None, Some(23)])]),
            upd_store.as_ref(),
            None,
        )
        .await
        .unwrap();
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 1);
    let updated = ZoneMapIndex::load(
        upd_store,
        None,
        &LanceCache::no_cache(),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    assert_eq!(
        updated
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::from_iter([
            0u64,
            2,
            (1u64 << 32) | 1,
            (2u64 << 32) | 2,
        ]))
    );

    // (b) ZoneMapSegmentBase::Update -> sync into_builder -> write_with_new_zones
    // refreshing fragment 0: must drop superseded (0,0)/(0,2), keep (1,1), add new (0,3).
    let (fresh, _) = reopen_fresh().await;
    let builder = ZoneMapSegmentBase::Update(&fresh)
        .into_builder(&DataType::Int32, &[0])
        .unwrap();
    assert!(builder.keeps_null_positions());
    let scanned = train_zonemap_scan(
        &DataType::Int32,
        4,
        true,
        HashMap::from([(0, 4)]),
        make_int_stream(vec![(0, vec![Some(100), Some(101), Some(102), None])]),
    )
    .await
    .unwrap();
    let ref_dir = TempObjDir::default();
    let ref_store = new_local_store(&ref_dir);
    builder
        .write_with_new_zones(ReusedZones::new(true), scanned, ref_store.as_ref())
        .await
        .unwrap();
    let refreshed = ZoneMapIndex::load(
        ref_store,
        None,
        &LanceCache::no_cache(),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    assert_eq!(
        refreshed
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::from_iter([3u64, (1u64 << 32) | 1]))
    );

    // (c) Sync collect_zonemap_sources + write_with_new_zones across two lazy segments.
    let (fresh_a, _) = reopen_fresh().await;
    let seg_b_dir = TempObjDir::default();
    let seg_b_store = new_local_store(&seg_b_dir);
    train_int_zonemap(
        seg_b_store.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(3, vec![None, Some(31), Some(32), Some(33)])],
    )
    .await;
    let fresh_b = ZoneMapIndex::load(
        seg_b_store,
        None,
        &LanceCache::no_cache(),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    let merged_builder = collect_zonemap_sources(&[
        (fresh_a.as_ref(), &RoaringBitmap::from_iter([1])),
        (fresh_b.as_ref(), &RoaringBitmap::from_iter([3])),
    ])
    .unwrap();
    assert!(merged_builder.keeps_null_positions());
    let merge_dir = TempObjDir::default();
    let merge_store = new_local_store(&merge_dir);
    merged_builder
        .write_with_new_zones(
            ReusedZones::new(true),
            ScannedZones::default(),
            merge_store.as_ref(),
        )
        .await
        .unwrap();
    let merged = ZoneMapIndex::load(
        merge_store,
        None,
        &LanceCache::no_cache(),
        true,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    assert_eq!(
        merged
            .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
            .await
            .unwrap(),
        SearchResult::exact(RowAddrTreeMap::from_iter([(1u64 << 32) | 1, 3u64 << 32]))
    );

    // (d) FRI split-zone merge with eager FRI null bitmap loading:
    // fragment 0 has [None, Some(1), None, Some(3)]; remap only non-null rows (0,1)->(9,0), (0,3)->(9,1).
    let remapper: Arc<dyn RowIdRemapper> = Arc::new(MapRemapper(HashMap::from([
        (1u64, 9u64 << 32),
        (3u64, (9u64 << 32) | 1),
    ])));
    let fri_source = ZoneMapIndex::load(
        orig_inner,
        Some(remapper),
        &LanceCache::no_cache(),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    let fri_dir = TempObjDir::default();
    let fri_store = new_local_store(&fri_dir);
    merge_zonemap_indices_with_filters(
        &[(fri_source.as_ref(), &RoaringBitmap::from_iter([9]))],
        fri_store.as_ref(),
    )
    .await
    .unwrap();
    let fri_merged = ZoneMapIndex::load(
        fri_store,
        None,
        &LanceCache::no_cache(),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    let fri_zones = fri_merged.zones();
    assert_eq!(fri_zones.len(), 1);
    assert_eq!(fri_zones[0].bound.length, 2);
    assert_eq!(fri_zones[0].null_count, 0);
}

#[tokio::test]
async fn test_batch_remapper_data_type_null_and_disabled_null_bitmap() {
    // 1. Batch remapper: candidate_fragment_ids(IsNull) returns Ok(None) with 0 bitmap reads;
    // search(IsNull) loads raw bitmap and translates addresses asynchronously.
    let dir = TempObjDir::default();
    let inner = new_local_store(&dir);
    train_int_zonemap(
        inner.as_ref(),
        ZoneMapIndexBuilderParams::new(4),
        vec![(0, vec![None, Some(1), None, Some(3)])],
    )
    .await;

    let counters = Arc::new(StoreCounters::default());
    let tracking = Arc::new(TrackingStore {
        inner,
        counters: counters.clone(),
        pin_local_files: false,
    });
    let remapper: Arc<dyn BatchRowIdRemapper> = Arc::new(AsyncMapRemapper(HashMap::from([
        (0u64, (4u64 << 32) | 10),
        (2u64, (4u64 << 32) | 20),
    ])));
    let idx = ZoneMapIndex::load_with_remapping(
        tracking,
        Some(remapper),
        &LanceCache::with_capacity(1024 * 1024),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 0);

    let cands = idx
        .candidate_fragment_ids(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(cands, None);
    assert_eq!(
        counters.global_buffer_reads.load(Ordering::SeqCst),
        0,
        "batch_remapper candidate_fragment_ids must return None before loading null_bitmap"
    );

    let res = idx
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        res,
        SearchResult::exact(RowAddrTreeMap::from_iter([
            (4u64 << 32) | 10,
            (4u64 << 32) | 20,
        ]))
    );
    assert_eq!(counters.global_buffer_reads.load(Ordering::SeqCst), 1);

    // 2. DataType::Null keeps zone-span exact semantics with 0 global_buffer reads.
    let null_dir = TempObjDir::default();
    let null_inner = new_local_store(&null_dir);
    let null_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COL, DataType::Null, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let null_batch = RecordBatch::try_new(
        null_schema.clone(),
        vec![
            Arc::new(NullArray::new(4)) as ArrayRef,
            Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    let null_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        null_schema,
        stream::iter([Ok(null_batch)]),
    ));
    let plugin = ZoneMapIndexPlugin;
    let req = plugin
        .new_training_request(
            &serde_json::to_string(&ZoneMapIndexBuilderParams::new(4)).unwrap(),
            &Field::new(VALUE_COL, DataType::Null, true),
        )
        .unwrap();
    plugin
        .train_index(
            null_stream,
            null_inner.as_ref(),
            req,
            None,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();

    let null_counters = Arc::new(StoreCounters::default());
    let null_store = Arc::new(TrackingStore {
        inner: null_inner,
        counters: null_counters.clone(),
        pin_local_files: false,
    });
    let null_idx = ZoneMapIndex::load(
        null_store,
        None,
        &LanceCache::no_cache(),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    let null_res = null_idx
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        null_res,
        SearchResult::exact(RowAddrTreeMap::from_iter(0u64..4))
    );
    assert_eq!(null_counters.global_buffer_reads.load(Ordering::SeqCst), 0);

    // 3. store_null_bitmap = false keeps has_null_bitmap() == false and AtMost fallback.
    let no_bm_dir = TempObjDir::default();
    let no_bm_inner = new_local_store(&no_bm_dir);
    train_int_zonemap(
        no_bm_inner.as_ref(),
        ZoneMapIndexBuilderParams::new(4).with_null_bitmap(false),
        vec![(0, vec![None, Some(1), Some(2), Some(3)])],
    )
    .await;
    let no_bm_counters = Arc::new(StoreCounters::default());
    let no_bm_store = Arc::new(TrackingStore {
        inner: no_bm_inner,
        counters: no_bm_counters.clone(),
        pin_local_files: false,
    });
    let no_bm_idx = ZoneMapIndex::load(
        no_bm_store,
        None,
        &LanceCache::no_cache(),
        false,
        ZoneMapIndexVersion::V1,
    )
    .await
    .unwrap();
    assert!(!no_bm_idx.has_null_bitmap());
    let no_bm_res = no_bm_idx
        .search(&SargableQuery::IsNull(), &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!no_bm_res.is_exact());
    assert_eq!(no_bm_counters.global_buffer_reads.load(Ordering::SeqCst), 0);
}

#[derive(Debug)]
struct IdentityBatchRemapper;

#[async_trait]
impl BatchRowIdRemapper for IdentityBatchRemapper {
    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        Ok(row_ids.iter().copied().map(Some).collect())
    }

    fn returns_fragment_unchanged(&self, _fragment_id: u32) -> bool {
        true
    }
}

#[derive(Default)]
struct PreloadConcurrencyCounters {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    global_buffer_reads: AtomicUsize,
}

struct PreloadTrackingReader {
    inner: Arc<dyn IndexReader>,
    counters: Arc<PreloadConcurrencyCounters>,
    delay_ms: u64,
    error_message: Option<String>,
}

#[async_trait]
impl IndexReader for PreloadTrackingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<Bytes> {
        self.counters
            .global_buffer_reads
            .fetch_add(1, Ordering::SeqCst);
        let current = self.counters.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.counters
            .peak_in_flight
            .fetch_max(current, Ordering::SeqCst);
        if self.delay_ms > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
        }
        let result = if let Some(msg) = &self.error_message {
            Err(Error::io(msg.clone()))
        } else {
            self.inner.read_global_buffer(index).await
        };
        self.counters.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.inner.read_range(range, projection).await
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

#[derive(Clone)]
struct PreloadTrackingStore {
    inner: Arc<dyn IndexStore>,
    counters: Arc<PreloadConcurrencyCounters>,
    io_parallelism: usize,
    delay_ms: u64,
    error_message: Option<String>,
}

impl std::fmt::Debug for PreloadTrackingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreloadTrackingStore")
            .field("io_parallelism", &self.io_parallelism)
            .field("delay_ms", &self.delay_ms)
            .finish()
    }
}

impl DeepSizeOf for PreloadTrackingStore {
    fn deep_size_of_children(&self, context: &mut DeepSizeContext) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for PreloadTrackingStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        let reader = self.inner.open_index_file(name).await?;
        Ok(Arc::new(PreloadTrackingReader {
            inner: reader,
            counters: self.counters.clone(),
            delay_ms: self.delay_ms,
            error_message: self.error_message.clone(),
        }))
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            counters: self.counters.clone(),
            io_parallelism: self.io_parallelism,
            delay_ms: self.delay_ms,
            error_message: self.error_message.clone(),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            counters: self.counters.clone(),
            io_parallelism: self.io_parallelism,
            delay_ms: self.delay_ms,
            error_message: self.error_message.clone(),
        })
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

#[tokio::test]
async fn test_merge_zonemap_preloads_null_bitmaps_concurrently_respects_min_cap() {
    for (src_parallelisms, dest_parallelism, expected_cap) in [
        (vec![8usize, 2, 16, 8, 8], 4usize, 2usize),
        (vec![16usize, 16, 16, 16, 16], 3usize, 3usize),
    ] {
        let counters = Arc::new(PreloadConcurrencyCounters::default());
        let mut _dirs = Vec::new();
        let mut indices = Vec::new();
        let mut filters = Vec::new();
        let mut expected_nulls = RowAddrTreeMap::new();
        let remapper: Arc<dyn BatchRowIdRemapper> = Arc::new(IdentityBatchRemapper);

        for (frag_id, &src_par) in src_parallelisms.iter().enumerate() {
            let frag = frag_id as u32;
            let dir = TempObjDir::default();
            let inner = new_local_store(&dir);
            train_int_zonemap(
                inner.as_ref(),
                ZoneMapIndexBuilderParams::new(4),
                vec![(
                    u64::from(frag),
                    vec![
                        None,
                        Some(frag_id as i32 * 10 + 1),
                        None,
                        Some(frag_id as i32 * 10 + 3),
                    ],
                )],
            )
            .await;
            expected_nulls.insert((u64::from(frag) << 32) | 0);
            expected_nulls.insert((u64::from(frag) << 32) | 2);

            let wrapped = Arc::new(PreloadTrackingStore {
                inner,
                counters: counters.clone(),
                io_parallelism: src_par,
                delay_ms: 30,
                error_message: None,
            });
            let idx = ZoneMapIndex::load_with_remapping(
                wrapped,
                Some(remapper.clone()),
                &LanceCache::no_cache(),
                false,
                ZoneMapIndexVersion::V1,
            )
            .await
            .unwrap();
            indices.push(idx);
            filters.push(RoaringBitmap::from_iter([frag]));
            _dirs.push(dir);
        }

        let dest_dir = TempObjDir::default();
        let dest_inner = new_local_store(&dest_dir);
        let dest_store = PreloadTrackingStore {
            inner: dest_inner.clone(),
            counters: Arc::new(PreloadConcurrencyCounters::default()),
            io_parallelism: dest_parallelism,
            delay_ms: 0,
            error_message: None,
        };

        let sources: Vec<(&ZoneMapIndex, &RoaringBitmap)> = indices
            .iter()
            .zip(filters.iter())
            .map(|(idx, filter)| (idx.as_ref(), filter))
            .collect();
        merge_zonemap_indices_with_filters(&sources, &dest_store)
            .await
            .unwrap();

        let peak = counters.peak_in_flight.load(Ordering::SeqCst);
        assert!(
            (2..=expected_cap).contains(&peak),
            "expected peak in-flight preload in 2..={expected_cap}, got {peak}"
        );
        assert_eq!(counters.in_flight.load(Ordering::SeqCst), 0);
        assert_eq!(
            counters.global_buffer_reads.load(Ordering::SeqCst),
            src_parallelisms.len()
        );

        let merged = ZoneMapIndex::load(
            dest_inner,
            None,
            &LanceCache::no_cache(),
            false,
            ZoneMapIndexVersion::V1,
        )
        .await
        .unwrap();
        let actual_nulls = merged.persisted_null_rows().await.unwrap().unwrap();
        assert_eq!(actual_nulls.as_ref(), &expected_nulls);
    }
}

#[tokio::test]
async fn test_merge_zonemap_preload_preserves_first_error_order() {
    let counters = Arc::new(PreloadConcurrencyCounters::default());
    let remapper: Arc<dyn BatchRowIdRemapper> = Arc::new(IdentityBatchRemapper);
    let mut _dirs = Vec::new();
    let mut indices = Vec::new();
    let mut filters = Vec::new();

    for (frag_id, delay_ms, err_msg) in [
        (0u32, 60u64, "source 0 preload failed"),
        (1u32, 0u64, "source 1 preload failed"),
    ] {
        let dir = TempObjDir::default();
        let inner = new_local_store(&dir);
        train_int_zonemap(
            inner.as_ref(),
            ZoneMapIndexBuilderParams::new(4),
            vec![(u64::from(frag_id), vec![None, Some(1), Some(2), Some(3)])],
        )
        .await;
        let wrapped = Arc::new(PreloadTrackingStore {
            inner,
            counters: counters.clone(),
            io_parallelism: 4,
            delay_ms,
            error_message: Some(err_msg.to_string()),
        });
        let idx = ZoneMapIndex::load_with_remapping(
            wrapped,
            Some(remapper.clone()),
            &LanceCache::no_cache(),
            false,
            ZoneMapIndexVersion::V1,
        )
        .await
        .unwrap();
        indices.push(idx);
        filters.push(RoaringBitmap::from_iter([frag_id]));
        _dirs.push(dir);
    }

    let dest_dir = TempObjDir::default();
    let dest_store = PreloadTrackingStore {
        inner: new_local_store(&dest_dir),
        counters: Arc::new(PreloadConcurrencyCounters::default()),
        io_parallelism: 4,
        delay_ms: 0,
        error_message: None,
    };

    let sources: Vec<(&ZoneMapIndex, &RoaringBitmap)> = indices
        .iter()
        .zip(filters.iter())
        .map(|(idx, filter)| (idx.as_ref(), filter))
        .collect();
    let err = match merge_zonemap_indices_with_filters(&sources, &dest_store).await {
        Ok(_) => panic!("expected preload error"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("source 0 preload failed"),
        "expected earliest qualifying source error, got: {err}"
    );
    assert_eq!(counters.in_flight.load(Ordering::SeqCst), 0);
}
