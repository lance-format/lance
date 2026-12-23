// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion::execution::TaskContext;
use datafusion::prelude::SessionConfig;
use datafusion::scalar::ScalarValue;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use lance::Dataset;
use lance::dataset::CommitBuilder;
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::transaction::{Operation, Transaction};
use lance::index::DatasetIndexExt;
use lance::session::Session;
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::scalar::zonemap::ZONEMAP_INDEX_FILENAME;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_io::object_store::ObjectStoreParams;
use lance_io::read_budget::QueryId;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StoreResult, StorageBackend,
};
use serde_json::json;

struct CountingAllocator {
    live: AtomicIsize,
    peak: AtomicIsize,
}

impl CountingAllocator {
    const fn new() -> Self {
        Self {
            live: AtomicIsize::new(0),
            peak: AtomicIsize::new(0),
        }
    }

    fn reset_peak(&self) -> isize {
        let cur = self.live.load(Ordering::SeqCst);
        self.peak.store(cur, Ordering::SeqCst);
        cur
    }

    fn peak_delta_since(&self, baseline: isize) -> usize {
        (self.peak.load(Ordering::SeqCst) - baseline).max(0) as usize
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = self
                .live
                .fetch_add(layout.size() as isize, Ordering::Relaxed)
                + layout.size() as isize;
            self.peak.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.live
            .fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let delta = new_size as isize - layout.size() as isize;
            let live = self.live.fetch_add(delta, Ordering::Relaxed) + delta;
            if delta > 0 {
                self.peak.fetch_max(live, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

/// Serializes tests in this integration binary when run under parallel
/// `cargo test` (e.g. `linux-arm`), where sibling tests share `ALLOC`.
static ALLOC_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug, Default)]
struct OpenProbe {
    in_flight: AtomicUsize,
    peak_gets: AtomicUsize,
    total_gets: AtomicUsize,
    other_completed: AtomicUsize,
    slow_saw_other_completed: AtomicUsize,
    hold_until: usize,
    hold_ms: u64,
    slow_uuid: std::sync::Mutex<Option<String>>,
    slow_ms: u64,
    slow_on_head: bool,
}

impl OpenProbe {
    fn new(hold_until: usize, hold_ms: u64) -> Self {
        Self {
            hold_until,
            hold_ms,
            ..Default::default()
        }
    }

    fn reset(&self) {
        self.in_flight.store(0, Ordering::SeqCst);
        self.peak_gets.store(0, Ordering::SeqCst);
        self.total_gets.store(0, Ordering::SeqCst);
        self.other_completed.store(0, Ordering::SeqCst);
        self.slow_saw_other_completed.store(0, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ProbeWrapper(Arc<OpenProbe>);

impl BackendWrapper for ProbeWrapper {
    fn wrap(&self, _store_prefix: &str, store: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ProbedStore {
            store,
            probe: Arc::clone(&self.0),
        })
    }
}

#[derive(Debug)]
struct ProbedStore {
    store: Arc<dyn StorageBackend>,
    probe: Arc<OpenProbe>,
}

impl fmt::Display for ProbedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ProbedStore({})", self.store)
    }
}

#[async_trait]
impl StorageBackend for ProbedStore {
    async fn get_opts(&self, path: &Path, options: GetOptions) -> StoreResult<GetResult> {
        let is_zonemap_path = path.filename() == Some(ZONEMAP_INDEX_FILENAME);
        let is_zonemap = is_zonemap_path && !options.head;
        let is_slow_seg = is_zonemap_path
            && self
                .probe
                .slow_uuid
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|uuid| path.as_ref().contains(uuid));
        if is_slow_seg && (!options.head || self.probe.slow_on_head) && self.probe.slow_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.probe.slow_ms)).await;
            self.probe.slow_saw_other_completed.fetch_max(
                self.probe.other_completed.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
        }
        if !is_zonemap {
            let res = self.store.get_opts(path, options).await;
            if is_zonemap_path && !is_slow_seg {
                self.probe.other_completed.fetch_add(1, Ordering::SeqCst);
            }
            return res;
        }
        self.probe.total_gets.fetch_add(1, Ordering::SeqCst);
        let cur = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.probe.peak_gets.fetch_max(cur, Ordering::SeqCst);
        if self.probe.hold_until > 1 {
            let _ = tokio::time::timeout(Duration::from_millis(self.probe.hold_ms), async {
                while self.probe.peak_gets.load(Ordering::SeqCst) < self.probe.hold_until {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        } else if self.probe.hold_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.probe.hold_ms)).await;
        }
        let res = self.store.get_opts(path, options).await;
        self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
        if !is_slow_seg {
            self.probe.other_completed.fetch_add(1, Ordering::SeqCst);
        }
        res
    }

    async fn get_ranges(&self, path: &Path, ranges: &[Range<u64>]) -> StoreResult<Vec<Bytes>> {
        let is_zonemap = path.filename() == Some(ZONEMAP_INDEX_FILENAME);
        if !is_zonemap {
            return self.store.get_ranges(path, ranges).await;
        }
        let is_slow_seg = self
            .probe
            .slow_uuid
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|uuid| path.as_ref().contains(uuid));
        if is_slow_seg && self.probe.slow_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.probe.slow_ms)).await;
            self.probe.slow_saw_other_completed.fetch_max(
                self.probe.other_completed.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
        }
        self.probe.total_gets.fetch_add(1, Ordering::SeqCst);
        let cur = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.probe.peak_gets.fetch_max(cur, Ordering::SeqCst);
        if self.probe.hold_until > 1 {
            let _ = tokio::time::timeout(Duration::from_millis(self.probe.hold_ms), async {
                while self.probe.peak_gets.load(Ordering::SeqCst) < self.probe.hold_until {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        } else if self.probe.hold_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.probe.hold_ms)).await;
        }
        let res = self.store.get_ranges(path, ranges).await;
        self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
        if !is_slow_seg {
            self.probe.other_completed.fetch_add(1, Ordering::SeqCst);
        }
        res
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.store.put_opts(path, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.store.put_multipart_opts(path, opts).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.store.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.store.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.store.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StoreResult<PaginatedListResult> {
        self.store.list_paginated(prefix, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> StoreResult<()> {
        self.store.rename_opts(from, to, options).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.store.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.store.copy_opts(from, to, options).await
    }
}

async fn write_utf8_zonemap_dataset(
    uri: &str,
    num_segments: usize,
    zones_per_segment: usize,
    str_len: usize,
    repeated_char: bool,
    strip_files_metadata: bool,
) -> (Dataset, String, String) {
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
    let mut batches = Vec::with_capacity(num_segments);
    let mut expected_min = String::new();
    let mut expected_max = String::new();

    for seg in 0..num_segments {
        let mut vals = Vec::with_capacity(zones_per_segment);
        for z in 0..zones_per_segment {
            let prefix = format!("s{seg:04}_z{z:05}_");
            let pad_len = str_len.saturating_sub(prefix.len());
            let pad: String = if repeated_char {
                "a".repeat(pad_len)
            } else {
                (0..pad_len)
                    .map(|k| (b'a' + ((seg * 31 + z * 17 + k * 7) % 26) as u8) as char)
                    .collect()
            };
            let v = format!("{prefix}{pad}");
            if seg == 0 && z == 0 {
                expected_min = v.clone();
            }
            if seg + 1 == num_segments && z + 1 == zones_per_segment {
                expected_max = v.clone();
            }
            vals.push(v);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from(vals)) as ArrayRef],
        )
        .unwrap();
        batches.push(batch);
    }

    let mut ds = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: zones_per_segment,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), num_segments);

    let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&json!({"rows_per_zone": 1}));
    let mut segs = Vec::with_capacity(num_segments);
    for frag in 0..num_segments {
        let meta = ds
            .create_index_builder(&["s"], IndexType::Scalar, &index_params)
            .name("s_zonemap".to_string())
            .fragments(vec![frag as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        segs.push(meta);
    }
    ds.commit_existing_index_segments("s_zonemap", "s", segs)
        .await
        .unwrap();
    if strip_files_metadata {
        let existing = ds.load_indices_by_name("s_zonemap").await.unwrap();
        let stripped: Vec<_> = existing
            .iter()
            .cloned()
            .map(|mut m| {
                // Passing `Some(vec![])` skips commit-time file-size migration
                // while serializing an empty protobuf repeated field that
                // reloads as `files: None` (matching legacy manifests).
                m.files = Some(Vec::new());
                m
            })
            .collect();
        let tx = Transaction::new(
            ds.version().version,
            Operation::CreateIndex {
                new_indices: stripped,
                removed_indices: existing,
            },
            None,
        );
        ds = CommitBuilder::new(Arc::new(ds)).execute(tx).await.unwrap();
    }
    (ds, expected_min, expected_max)
}

async fn write_int64_zonemap_dataset(uri: &str, num_segments: usize) -> Dataset {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let rows_per_seg = 32usize;
    let total = (num_segments * rows_per_seg) as i64;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..total)) as ArrayRef],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_seg,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&json!({"rows_per_zone": 8}));
    let mut segs = Vec::with_capacity(num_segments);
    for frag in 0..num_segments {
        segs.push(
            ds.create_index_builder(&["x"], IndexType::Scalar, &params)
                .name("x_zonemap".to_string())
                .fragments(vec![frag as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    ds.commit_existing_index_segments("x_zonemap", "x", segs)
        .await
        .unwrap();
    ds
}

/// Verify `column_value_range` bounds peak heap growth across 4 / 16 / 32
/// segments under zero and bounded `LanceCache` (instead of retaining all N
/// opened handles simultaneously).
#[tokio::test]
async fn test_column_value_range_bounded_heap_across_segment_counts() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let mut peaks_zero_cache = Vec::new();
    for num_segments in [4usize, 16, 32] {
        let dir = TempStrDir::default();
        let (ds, expected_min, expected_max) =
            write_utf8_zonemap_dataset(dir.as_str(), num_segments, 256, 256, false, false).await;
        let version = ds.version_id();
        drop(ds);

        // Zero cache + tight session read budget (2 MiB) forces streaming drop.
        let session = Arc::new(
            Session::new(0, 0, Default::default()).with_read_memory_limit(2 * 1024 * 1024),
        );
        let cold = DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session.clone())
            .with_store_params(ObjectStoreParams {
                io_parallelism: Some(16),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let baseline = ALLOC.reset_peak();
        let range = cold.statistics().column_value_range("s").await.unwrap();
        let peak_delta = ALLOC.peak_delta_since(baseline);
        assert_eq!(
            range,
            Some((
                ScalarValue::Utf8(Some(expected_min.clone())),
                ScalarValue::Utf8(Some(expected_max.clone())),
            ))
        );
        assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
        peaks_zero_cache.push(peak_delta);

        // Bounded 8 MiB and 128 MiB cache sessions must also return exact results.
        for cache_bytes in [8 * 1024 * 1024, 128 * 1024 * 1024] {
            let bounded_sess = Arc::new(
                Session::new(cache_bytes, 0, Default::default())
                    .with_read_memory_limit(4 * 1024 * 1024),
            );
            let bounded = DatasetBuilder::from_uri(dir.as_str())
                .with_version(version)
                .with_session(bounded_sess.clone())
                .load()
                .await
                .unwrap();
            let r = bounded.statistics().column_value_range("s").await.unwrap();
            assert_eq!(
                r,
                Some((
                    ScalarValue::Utf8(Some(expected_min.clone())),
                    ScalarValue::Utf8(Some(expected_max.clone())),
                ))
            );
            assert_eq!(bounded_sess.read_budget().unwrap().reserved_bytes(), 0);
        }
    }

    // 32 segments is 8x larger than 4 segments; bounded streaming must not
    // scale peak heap linearly by 8x.
    assert!(
        peaks_zero_cache[2] < peaks_zero_cache[0].saturating_mul(4) + 2 * 1024 * 1024,
        "peak heap grew too much from 4 to 32 segments: {:?}",
        peaks_zero_cache
    );
}

/// Paused scan holding the session's `ReadMemoryBudget` overdraft must NEVER
/// deadlock multi-segment `column_value_range` or `zone_statistics` on the same
/// `Dataset`/`Session`. Explicitly verifies `ReadOverdraft::is_held()` remains
/// true before, between, and after both statistics calls under `limit = 1`, and
/// also exercises `limit = 64 MiB` (reads-that-fit).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_paused_scan_overdraft_does_not_block_zonemap_statistics() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let dir = TempStrDir::default();
    let base = write_int64_zonemap_dataset(dir.as_str(), 4).await;
    let version = base.version_id();
    let expected_range = base.statistics().column_value_range("x").await.unwrap();
    let expected_zones = base
        .statistics()
        .zone_statistics("x_zonemap")
        .await
        .unwrap();
    drop(base);

    // Case A: limit = 1 -> paused scan explicitly acquires and holds the overdraft.
    {
        let session = Arc::new(Session::new(0, 0, Default::default()).with_read_memory_limit(1));
        let budget = session.read_budget().unwrap().clone();
        let ds = DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session)
            .load()
            .await
            .unwrap();

        let qid = QueryId::unique();
        let wait_budget = budget.clone();
        let wait_qid = qid.clone();
        let overdraft_task =
            tokio::spawn(async move { wait_budget.wait_for_overdraft(&wait_qid).await });

        let plan = ds.scan().batch_size(8).create_plan().await.unwrap();
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_extension(Arc::new(qid))),
        );
        let mut stream = plan.execute(0, ctx).unwrap();
        let first_batch = tokio::time::timeout(Duration::from_secs(15), stream.try_next())
            .await
            .expect("scan first batch timed out")
            .unwrap()
            .expect("scan returned no rows");
        assert!(first_batch.num_rows() > 0);

        let hold = tokio::time::timeout(Duration::from_secs(15), overdraft_task)
            .await
            .expect("overdraft wait timed out")
            .unwrap();
        assert!(
            hold.is_held(),
            "paused scan must hold overdraft before stats"
        );
        assert!(budget.stats().overdrawn_bytes > 0);

        // Both multi-segment statistics APIs must complete while the scan stays paused.
        let actual_range = tokio::time::timeout(
            Duration::from_secs(15),
            ds.statistics().column_value_range("x"),
        )
        .await
        .expect("column_value_range deadlocked behind paused scan overdraft")
        .unwrap();
        assert_eq!(actual_range, expected_range);
        assert!(
            hold.is_held(),
            "paused scan overdraft must remain held between column_value_range and zone_statistics"
        );

        let actual_zones = tokio::time::timeout(
            Duration::from_secs(15),
            ds.statistics().zone_statistics("x_zonemap"),
        )
        .await
        .expect("zone_statistics deadlocked behind paused scan overdraft")
        .unwrap();
        assert_eq!(actual_zones, expected_zones);
        assert!(
            hold.is_held(),
            "paused scan overdraft must remain held after zone_statistics"
        );

        // Drain the scan and verify complete release.
        let mut rows = first_batch.num_rows();
        while let Some(batch) = stream.try_next().await.unwrap() {
            rows += batch.num_rows();
        }
        assert_eq!(rows, 4 * 32);
        drop(stream);
        tokio::time::timeout(Duration::from_secs(15), hold.released())
            .await
            .expect("overdraft release timed out");
        assert!(!hold.is_held());
        assert_eq!(budget.reserved_bytes(), 0);
    }

    // Case B: limit = 64 MiB (reads-that-fit alongside a paused scan).
    {
        let session = Arc::new(
            Session::new(0, 0, Default::default()).with_read_memory_limit(64 * 1024 * 1024),
        );
        let budget = session.read_budget().unwrap().clone();
        let ds = DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session)
            .load()
            .await
            .unwrap();
        let mut paused = ds.scan().batch_size(8).try_into_stream().await.unwrap();
        let first = paused.try_next().await.unwrap().unwrap();
        assert!(first.num_rows() > 0);

        assert_eq!(
            ds.statistics().column_value_range("x").await.unwrap(),
            expected_range
        );
        assert_eq!(
            ds.statistics().zone_statistics("x_zonemap").await.unwrap(),
            expected_zones
        );

        while paused.try_next().await.unwrap().is_some() {}
        drop(paused);
        assert_eq!(budget.reserved_bytes(), 0);
        assert!(budget.stats().peak_reserved_bytes > 0);
    }
}

/// Synchronized two-call test on a `files: None` heterogeneous dataset under a
/// constrained session budget: combined concurrent cold opens must stay == 1.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_unknown_size_files_none_serialized_across_concurrent_calls() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let dir = TempStrDir::default();
    let (ds, expected_min, expected_max) =
        write_utf8_zonemap_dataset(dir.as_str(), 4, 64, 128, false, true).await;
    let version = ds.version_id();
    drop(ds);

    let probe = Arc::new(OpenProbe::new(1, 30));
    let session =
        Arc::new(Session::new(0, 0, Default::default()).with_read_memory_limit(4 * 1024 * 1024));
    let cold = DatasetBuilder::from_uri(dir.as_str())
        .with_version(version)
        .with_session(session.clone())
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(8),
            backend_wrappers: vec![Arc::new(ProbeWrapper(Arc::clone(&probe)))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let loaded_segs = cold.load_indices_by_name("s_zonemap").await.unwrap();
    assert_eq!(loaded_segs.len(), 4);
    assert!(
        loaded_segs.iter().all(|m| m.files.is_none()),
        "test fixture must persist files: None in manifest"
    );

    probe.reset();
    let stats1 = cold.statistics();
    let stats2 = cold.statistics();
    let (r1, r2) = tokio::join!(
        stats1.column_value_range("s"),
        stats2.column_value_range("s"),
    );
    let expected = Some((
        ScalarValue::Utf8(Some(expected_min)),
        ScalarValue::Utf8(Some(expected_max)),
    ));
    assert_eq!(r1.unwrap(), expected);
    assert_eq!(r2.unwrap(), expected);
    assert_eq!(
        probe.peak_gets.load(Ordering::SeqCst),
        1,
        "unknown-size files:None segments under constrained budget must serialize across concurrent calls"
    );
    assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
    assert!(session.read_budget().unwrap().stats().peak_reserved_bytes > 0);
}

/// Concurrent known-size calls sharing one constrained `Session::with_read_memory_limit`
/// must respect the shared `Semaphore(4)` ceiling (even at `io_parallelism = 16`),
/// record positive historical peak bytes on the session budget, and release all
/// reservations back to `0` on completion. Also exercises repeated-string (>30x)
/// compressible Utf8 segments.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_calls_and_high_compression_respect_shared_constrained_limiter() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let dir = TempStrDir::default();
    let (ds, expected_min, expected_max) =
        write_utf8_zonemap_dataset(dir.as_str(), 8, 256, 512, true, false).await;
    let version = ds.version_id();
    drop(ds);

    let probe = Arc::new(OpenProbe::new(4, 50));
    let session =
        Arc::new(Session::new(0, 0, Default::default()).with_read_memory_limit(8 * 1024 * 1024));
    let cold = DatasetBuilder::from_uri(dir.as_str())
        .with_version(version)
        .with_session(session.clone())
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(16),
            backend_wrappers: vec![Arc::new(ProbeWrapper(Arc::clone(&probe)))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    probe.reset();
    let stats1 = cold.statistics();
    let stats2 = cold.statistics();
    let (r1, r2) = tokio::join!(
        stats1.column_value_range("s"),
        stats2.column_value_range("s"),
    );
    let expected = Some((
        ScalarValue::Utf8(Some(expected_min)),
        ScalarValue::Utf8(Some(expected_max)),
    ));
    assert_eq!(r1.unwrap(), expected);
    assert_eq!(r2.unwrap(), expected);
    let peak_gets = probe.peak_gets.load(Ordering::SeqCst);
    assert!(
        (1..=4).contains(&peak_gets),
        "expected constrained concurrent peak GETs in 1..=4, got {peak_gets}"
    );
    assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
    assert!(session.read_budget().unwrap().stats().peak_reserved_bytes > 0);
}

/// An explicit large session budget (`1 GiB`) on an ample host must NOT enable
/// the constrained `Semaphore(4)` ceiling — cold opens must reach full
/// `io_parallelism = 8`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_explicit_large_session_budget_keeps_ample_concurrency() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let dir = TempStrDir::default();
    let ds = write_int64_zonemap_dataset(dir.as_str(), 12).await;
    let version = ds.version_id();
    drop(ds);

    let probe = Arc::new(OpenProbe::new(8, 300));
    let session =
        Arc::new(Session::new(0, 0, Default::default()).with_read_memory_limit(1024 * 1024 * 1024));
    let cold = DatasetBuilder::from_uri(dir.as_str())
        .with_version(version)
        .with_session(session.clone())
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(8),
            backend_wrappers: vec![Arc::new(ProbeWrapper(Arc::clone(&probe)))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    probe.reset();
    let range = cold.statistics().column_value_range("x").await.unwrap();
    assert_eq!(
        range,
        Some((
            ScalarValue::Int64(Some(0)),
            ScalarValue::Int64(Some(12 * 32 - 1))
        ))
    );
    let peak_gets = probe.peak_gets.load(Ordering::SeqCst);
    const MIN_CGROUP_BUDGET_BYTES: u64 = 1024 * 1024;
    const AMPLE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
    const SESSION_LIMIT_BYTES: u64 = 1024 * 1024 * 1024;
    let cgroup_budget = match lance_core::memory::constrained_cgroup_limit_bytes(
        lance_core::memory::cgroup_memory_limit_bytes(),
    ) {
        Some(c) => (c / 6).clamp(MIN_CGROUP_BUDGET_BYTES, AMPLE_BUDGET_BYTES),
        None => AMPLE_BUDGET_BYTES,
    };
    let effective_budget = SESSION_LIMIT_BYTES.min(cgroup_budget).max(1);
    let expect_constrained = effective_budget < AMPLE_BUDGET_BYTES;
    if expect_constrained {
        assert!(
            (1..=4).contains(&peak_gets),
            "effective budget {effective_budget} < 256 MiB must cap concurrency to <= 4; got peak {peak_gets}"
        );
    } else {
        assert!(
            peak_gets > 4 && peak_gets <= 8,
            "explicit 1 GiB session budget with effective budget {effective_budget} >= 256 MiB must not throttle to 4; got peak {peak_gets}"
        );
    }
    assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
    assert!(session.read_budget().unwrap().stats().peak_reserved_bytes > 0);
}

/// Regression test for head-of-line buffering of large range extrema behind a
/// slow earlier segment: reducing extrema inside the admitted future must keep
/// peak heap bounded instead of retaining O(concurrency) owned string pairs in
/// `.buffered(concurrency)`, while still preserving manifest-ordered open-error
/// precedence when an earlier slow segment fails after later segments finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_column_value_range_slow_segment_bounds_buffered_extrema_and_error_order() {
    let _alloc_guard = ALLOC_TEST_LOCK.lock().await;
    let dir = TempStrDir::default();
    let (built, lo, hi) =
        write_utf8_zonemap_dataset(dir.as_str(), 64, 4, 768 * 1024, true, false).await;
    let segments = built.load_indices_by_name("s_zonemap").await.unwrap();
    let version = built.version_id();
    drop(built);

    let mut peaks = Vec::new();
    for parallelism in [1usize, 64] {
        let mut probe = OpenProbe::new(0, 0);
        probe.slow_ms = 2_000;
        *probe.slow_uuid.lock().unwrap() = Some(segments[0].uuid.to_string());
        let probe = Arc::new(probe);
        let session = Arc::new(
            Session::new(0, 0, Default::default()).with_read_memory_limit(16 * 1024 * 1024),
        );
        let cold = DatasetBuilder::from_uri(dir.as_str())
            .with_version(version)
            .with_session(session.clone())
            .with_store_params(ObjectStoreParams {
                io_parallelism: Some(parallelism),
                backend_wrappers: vec![Arc::new(ProbeWrapper(Arc::clone(&probe)))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let baseline = ALLOC.reset_peak();
        let result = cold.statistics().column_value_range("s").await.unwrap();
        peaks.push(ALLOC.peak_delta_since(baseline));
        assert_eq!(
            result,
            Some((
                ScalarValue::Utf8(Some(lo.clone())),
                ScalarValue::Utf8(Some(hi.clone())),
            ))
        );
        if parallelism > 1 {
            assert!(
                probe.slow_saw_other_completed.load(Ordering::SeqCst) > 0,
                "expected later segment reads to complete while segment 0 was delayed"
            );
        }
        assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
    }
    assert!(
        peaks[1] <= peaks[0] * 3 + 4 * 1024 * 1024,
        "head-of-line buffered extrema exceeded bound: serial={}, concurrent={}",
        peaks[0],
        peaks[1]
    );

    // Delete both segment 0 and segment 1 files while keeping segment 0 slower
    // than segment 1 (and all later valid segments): segment 0's manifest-order
    // NotFound error must still win even though later segments finish first.
    let ds = DatasetBuilder::from_uri(dir.as_str())
        .with_version(version)
        .load()
        .await
        .unwrap();
    let seg0_uuid = segments[0].uuid.to_string();
    let seg1_uuid = segments[1].uuid.to_string();
    let seg0_path = ds
        .indices_dir()
        .join(seg0_uuid.as_str())
        .join(ZONEMAP_INDEX_FILENAME);
    let seg1_path = ds
        .indices_dir()
        .join(seg1_uuid.as_str())
        .join(ZONEMAP_INDEX_FILENAME);
    let store = ds.object_store(None).await.unwrap();
    store.delete(&seg0_path).await.unwrap();
    store.delete(&seg1_path).await.unwrap();
    drop(ds);

    let mut err_probe = OpenProbe::new(0, 0);
    err_probe.slow_ms = 500;
    err_probe.slow_on_head = true;
    *err_probe.slow_uuid.lock().unwrap() = Some(seg0_uuid.clone());
    let err_probe = Arc::new(err_probe);
    let err_session =
        Arc::new(Session::new(0, 0, Default::default()).with_read_memory_limit(16 * 1024 * 1024));
    let cold_err = DatasetBuilder::from_uri(dir.as_str())
        .with_version(version)
        .with_session(err_session.clone())
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(64),
            backend_wrappers: vec![Arc::new(ProbeWrapper(Arc::clone(&err_probe)))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let err = cold_err
        .statistics()
        .column_value_range("s")
        .await
        .unwrap_err();
    assert!(
        err_probe.slow_saw_other_completed.load(Ordering::SeqCst) > 0,
        "expected later segment opens to complete while missing segment 0 was delayed"
    );
    assert!(err.is_not_found(), "expected NotFound, got {err}");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains(&seg0_uuid),
        "expected manifest-first segment 0 UUID ({seg0_uuid}) in error, got {err}"
    );
    assert!(
        !err_msg.contains(&seg1_uuid),
        "unexpected later segment 1 UUID ({seg1_uuid}) in error: {err}"
    );
    assert_eq!(err_session.read_budget().unwrap().reserved_bytes(), 0);
}
