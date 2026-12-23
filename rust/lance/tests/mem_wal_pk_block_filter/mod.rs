// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Public-API integration tests for bounded concurrent MemWAL PK block-list
//! SSTable opens and on-disk BTree probes.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream::BoxStream;
use lance::dataset::mem_wal::index::IndexStore;
use lance::dataset::mem_wal::memtable::batch_store::BatchStore;
use lance::dataset::mem_wal::scanner::{
    InMemoryMemTableRef, InMemoryMemTables, LsmScanner, ShardSnapshot, SsTable, write_pk_sidecar,
};
use lance::dataset::mem_wal::util::{pk_index_path, sstable_uri};
use lance::dataset::{Dataset, WriteParams};
use lance::session::Session;
use lance_core::cache::LanceCache;
use lance_derive::async_trait;
use lance_index::scalar::btree::train_btree_index;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend,
};
use uuid::Uuid;

#[derive(Clone, Copy)]
enum ReadKind {
    Open,
    Page,
}

#[derive(Clone)]
struct FailRule {
    needle: String,
    delay: Duration,
    message: String,
}

#[derive(Default)]
struct PerSstableCounters {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

#[derive(Default)]
struct ProbeState {
    open_in_flight: Arc<AtomicUsize>,
    open_peak: Arc<AtomicUsize>,
    open_reads: Arc<AtomicUsize>,
    hold_open_until: AtomicUsize,
    page_in_flight: Arc<AtomicUsize>,
    page_peak: Arc<AtomicUsize>,
    page_reads: Arc<AtomicUsize>,
    hold_page_until: AtomicUsize,
    hold_per_sstable_page_until: AtomicUsize,
    per_sstable_page: Mutex<HashMap<String, Arc<PerSstableCounters>>>,
    fail_rules: Mutex<Vec<FailRule>>,
}

struct InFlightGuard {
    aggregate: Arc<AtomicUsize>,
    per_sstable: Option<Arc<PerSstableCounters>>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.aggregate.fetch_sub(1, Ordering::SeqCst);
        if let Some(counters) = &self.per_sstable {
            counters.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Intercepts `_pk_index` reads to record concurrent open (`page_lookup.lance`)
/// and probe (`page_data.lance`) overlap and inject deterministic read errors.
#[derive(Debug)]
struct PkSidecarReadProbe {
    state: Arc<ProbeState>,
}

impl fmt::Debug for ProbeState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProbeState")
            .field("open_peak", &self.open_peak.load(Ordering::SeqCst))
            .field("open_reads", &self.open_reads.load(Ordering::SeqCst))
            .field("page_peak", &self.page_peak.load(Ordering::SeqCst))
            .field("page_reads", &self.page_reads.load(Ordering::SeqCst))
            .finish()
    }
}

impl PkSidecarReadProbe {
    fn new(hold_open_until: usize, hold_page_until: usize) -> Self {
        let state = ProbeState::default();
        state
            .hold_open_until
            .store(hold_open_until, Ordering::SeqCst);
        state
            .hold_page_until
            .store(hold_page_until, Ordering::SeqCst);
        Self {
            state: Arc::new(state),
        }
    }

    fn reset_page_metrics(&self) {
        self.state.page_in_flight.store(0, Ordering::SeqCst);
        self.state.page_peak.store(0, Ordering::SeqCst);
        self.state.page_reads.store(0, Ordering::SeqCst);
        self.state.per_sstable_page.lock().unwrap().clear();
    }

    fn set_hold_page_until(&self, hold_until: usize) {
        self.state
            .hold_page_until
            .store(hold_until, Ordering::SeqCst);
    }

    fn set_hold_per_sstable_page_until(&self, hold_until: usize) {
        self.state
            .hold_per_sstable_page_until
            .store(hold_until, Ordering::SeqCst);
    }

    fn add_page_failure(
        &self,
        needle: impl Into<String>,
        delay: Duration,
        message: impl Into<String>,
    ) {
        self.state.fail_rules.lock().unwrap().push(FailRule {
            needle: needle.into(),
            delay,
            message: message.into(),
        });
    }

    fn open_peak(&self) -> usize {
        self.state.open_peak.load(Ordering::SeqCst)
    }

    fn page_peak(&self) -> usize {
        self.state.page_peak.load(Ordering::SeqCst)
    }

    fn max_per_sstable_page_peak(&self) -> usize {
        self.state
            .per_sstable_page
            .lock()
            .unwrap()
            .values()
            .map(|c| c.peak.load(Ordering::SeqCst))
            .max()
            .unwrap_or(0)
    }

    fn page_reads(&self) -> usize {
        self.state.page_reads.load(Ordering::SeqCst)
    }

    fn distinct_page_sstables(&self) -> usize {
        self.state.per_sstable_page.lock().unwrap().len()
    }
}

impl BackendWrapper for PkSidecarReadProbe {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(PkSidecarReadProbeStore {
            inner: original,
            state: self.state.clone(),
        })
    }
}

#[derive(Debug)]
struct PkSidecarReadProbeStore {
    inner: Arc<dyn StorageBackend>,
    state: Arc<ProbeState>,
}

impl PkSidecarReadProbeStore {
    fn classify(location: &Path) -> Option<ReadKind> {
        let s = location.as_ref();
        if !s.contains("_pk_index") {
            return None;
        }
        if s.contains("page_data.lance") {
            Some(ReadKind::Page)
        } else if s.contains("page_lookup.lance") {
            Some(ReadKind::Open)
        } else {
            None
        }
    }

    fn matching_page_failure(&self, path: &str) -> Option<(Duration, String)> {
        let guard = self.state.fail_rules.lock().unwrap();
        guard
            .iter()
            .find(|rule| path.contains(&rule.needle))
            .map(|rule| (rule.delay, rule.message.clone()))
    }

    fn per_sstable_counters(&self, path: &str) -> Arc<PerSstableCounters> {
        let mut map = self.state.per_sstable_page.lock().unwrap();
        if let Some(counters) = map.get(path) {
            return counters.clone();
        }
        let counters = Arc::new(PerSstableCounters::default());
        map.insert(path.to_owned(), counters.clone());
        counters
    }

    async fn enter_read(&self, location: &Path) -> OSResult<Option<InFlightGuard>> {
        let Some(kind) = Self::classify(location) else {
            return Ok(None);
        };
        let path_str = location.as_ref();
        if matches!(kind, ReadKind::Page)
            && let Some((delay, message)) = self.matching_page_failure(path_str)
        {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return Err(StorageError::Generic {
                store: "PkSidecarReadProbeStore",
                source: std::io::Error::other(message).into(),
            });
        }

        let (in_flight, peak, reads, hold_until, per_sstable) = match kind {
            ReadKind::Open => (
                &self.state.open_in_flight,
                &self.state.open_peak,
                &self.state.open_reads,
                self.state.hold_open_until.load(Ordering::SeqCst),
                None,
            ),
            ReadKind::Page => (
                &self.state.page_in_flight,
                &self.state.page_peak,
                &self.state.page_reads,
                self.state.hold_page_until.load(Ordering::SeqCst),
                Some(self.per_sstable_counters(path_str)),
            ),
        };
        reads.fetch_add(1, Ordering::SeqCst);
        let current = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(current, Ordering::SeqCst);
        if let Some(counters) = &per_sstable {
            let sstable_current = counters.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            counters.peak.fetch_max(sstable_current, Ordering::SeqCst);
        }
        let guard = InFlightGuard {
            aggregate: in_flight.clone(),
            per_sstable,
        };
        let hold_per_sstable_until = self
            .state
            .hold_per_sstable_page_until
            .load(Ordering::SeqCst);
        let wait_spec = if hold_until > 1 {
            Some((peak.as_ref(), hold_until, Duration::from_millis(300)))
        } else if let Some(counters) = &guard.per_sstable
            && hold_per_sstable_until > 1
        {
            Some((
                &counters.peak,
                hold_per_sstable_until,
                Duration::from_millis(50),
            ))
        } else {
            None
        };
        if let Some((target_peak, target, timeout)) = wait_spec {
            let _ = tokio::time::timeout(timeout, async {
                while target_peak.load(Ordering::SeqCst) < target {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        }
        Ok(Some(guard))
    }
}

impl fmt::Display for PkSidecarReadProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PkSidecarReadProbeStore")
    }
}

#[async_trait]
impl StorageBackend for PkSidecarReadProbeStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        if options.head {
            return self.inner.get_opts(location, options).await;
        }
        let _guard = self.enter_read(location).await?;
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        let _guard = self.enter_read(location).await?;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

fn id_batch(ids: Vec<i32>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids))]).unwrap()
}

fn sorted_ids(batch: &RecordBatch) -> Vec<i32> {
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

fn fresh_session() -> Arc<Session> {
    Arc::new(Session::new(
        16 * 1024 * 1024,
        16 * 1024 * 1024,
        Arc::new(ObjectStoreRegistry::default()),
    ))
}

fn wrapped_store_params(
    probe: Arc<PkSidecarReadProbe>,
    io_parallelism: usize,
) -> ObjectStoreParams {
    ObjectStoreParams {
        io_parallelism: Some(io_parallelism),
        backend_wrappers: vec![probe],
        ..Default::default()
    }
}

async fn write_base_dataset(base_uri: &str, ids: Vec<i32>) -> Arc<Dataset> {
    let batch = id_batch(ids);
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let ds = Dataset::write(reader, base_uri, Some(WriteParams::default()))
        .await
        .unwrap();
    Arc::new(ds)
}

async fn stage_sstable(base_uri: &str, shard_id: Uuid, generation: u64, ids: Vec<i32>) -> SsTable {
    let folder = format!("test_gen_{generation}");
    let uri = sstable_uri(base_uri, "", &shard_id, &folder);
    let batch = id_batch(ids);
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], schema);
    Dataset::write(reader, &uri, Some(WriteParams::default()))
        .await
        .unwrap();
    write_pk_sidecar(&uri, &[batch], &["id"]).await.unwrap();
    SsTable {
        generation,
        path: folder,
    }
}

async fn stage_multipage_sstable(
    base_uri: &str,
    shard_id: Uuid,
    generation: u64,
    ids: Vec<i32>,
    page_rows: u64,
) -> SsTable {
    let folder = format!("mp_gen_{generation}");
    let uri = sstable_uri(base_uri, "", &shard_id, &folder);
    let batch = id_batch(ids);
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], schema);
    Dataset::write(reader, &uri, Some(WriteParams::default()))
        .await
        .unwrap();

    let mut index = IndexStore::new();
    index.enable_pk_index(&[("id".to_string(), 0)]);
    index.insert(&batch, 0).unwrap();
    let training = index.pk_training_batches(page_rows as usize).unwrap();
    let (object_store, base_path) = ObjectStore::from_uri(&uri).await.unwrap();
    let pk_dir = pk_index_path(&base_path);
    let store = LanceIndexStore::new(
        object_store.clone(),
        pk_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    );
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        training[0].schema(),
        futures::stream::iter(training.into_iter().map(Ok)),
    ));
    train_btree_index(stream, &store, page_rows, None, None)
        .await
        .unwrap();
    let page_data_bytes = object_store
        .size(&pk_dir.join("page_data.lance"))
        .await
        .unwrap();
    assert!(
        page_data_bytes > 4 * 1024,
        "expected page_data.lance > 4 KiB SmallReader cutoff, got {page_data_bytes} bytes"
    );

    SsTable {
        generation,
        path: folder,
    }
}

fn in_memory_memtable(generation: u64, ids: Vec<i32>) -> InMemoryMemTables {
    let batch = id_batch(ids);
    let schema = batch.schema();
    let store = BatchStore::with_capacity(16);
    let mut index = IndexStore::new();
    index.enable_pk_index(&[("id".to_string(), 0)]);
    let (bp, off, _) = store.append(batch.clone()).unwrap();
    index
        .insert_with_batch_position(&batch, off, Some(bp))
        .unwrap();
    let active = InMemoryMemTableRef {
        batch_store: Arc::new(store),
        index_store: Arc::new(index),
        schema,
        generation,
    };
    InMemoryMemTables {
        active,
        frozen: Vec::new(),
    }
}

#[tokio::test]
async fn pk_block_filter_and_contains_pks_probe_sstables_concurrently() {
    let tmp = tempfile::tempdir().unwrap();
    let base_uri = tmp.path().to_str().unwrap();
    let base_ids: Vec<i32> = (0..64).collect();
    let base = write_base_dataset(base_uri, base_ids.clone()).await;

    let shard_id = Uuid::new_v4();
    let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(9);
    // Store keys bracketing 0..64 so every base key falls inside each BTree
    // page's [min, max] range and forces a real page read while leaving all 64
    // base rows live across all 8 SSTables.
    for generation in (1..=8u64).rev() {
        let g = generation as i32;
        let sstable = stage_sstable(base_uri, shard_id, generation, vec![-100 - g, 1000 + g]).await;
        snapshot.sstables.push(sstable);
    }

    let probe_batch = id_batch(base_ids);
    let serial_probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    let serial_scanner = LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".into()])
        .filter("id >= 0 AND id < 64")
        .unwrap()
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(serial_probe, 1));
    let serial_mask = serial_scanner.contains_pks(&probe_batch).await.unwrap();
    let serial_rows = sorted_ids(&serial_scanner.try_into_batch().await.unwrap());

    // Measure `contains_pks` probe concurrency after warming the opened index handles.
    let probe = Arc::new(PkSidecarReadProbe::new(2, 0));
    let scanner = LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".into()])
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(probe.clone(), 4));
    let _ = scanner
        .contains_pks(&id_batch(vec![999_999]))
        .await
        .unwrap();
    assert!(
        probe.open_peak() >= 2 && probe.open_peak() <= 4,
        "expected SSTable open concurrency in 2..=4, got {}",
        probe.open_peak()
    );

    probe.reset_page_metrics();
    probe.set_hold_page_until(2);
    let parallel_mask = scanner.contains_pks(&probe_batch).await.unwrap();
    assert_eq!(parallel_mask, serial_mask);
    assert!(probe.page_reads() > 0, "expected on-disk BTree page reads");
    assert!(
        probe.page_peak() >= 2 && probe.page_peak() <= 4,
        "expected contains_pks page concurrency in 2..=4, got {}",
        probe.page_peak()
    );

    // Measure `PkBlockFilterExec::filter_batch` through `try_into_batch`.
    // Restrict the scan to base keys so SSTable arms emit 0 rows and only the
    // base arm probes the full SSTable block list without cross-arm overlap.
    let scan_probe = Arc::new(PkSidecarReadProbe::new(0, 2));
    let scan_scanner = LsmScanner::new(base, vec![snapshot], vec!["id".into()])
        .filter("id >= 0 AND id < 64")
        .unwrap()
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(scan_probe.clone(), 4));
    let parallel_rows = sorted_ids(&scan_scanner.try_into_batch().await.unwrap());
    assert_eq!(parallel_rows, serial_rows);
    assert!(
        scan_probe.page_reads() > 0,
        "expected on-disk BTree page reads during scan"
    );
    assert!(
        scan_probe.page_peak() >= 2 && scan_probe.page_peak() <= 4,
        "expected scan filter page concurrency in 2..=4, got {}",
        scan_probe.page_peak()
    );
}

#[tokio::test]
async fn pk_block_filter_bounds_nested_multipage_fanout_to_store_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let base_uri = tmp.path().to_str().unwrap();
    // Bijection on 0..2^30 shifted left by 1 yields 4096 distinct, non-negative,
    // even i32 keys spanning 4 pages of 1024 rows. Sorting by these keys shuffles
    // `_rowid`, keeping `page_data.lance` well above the 4 KiB SmallReader cutoff.
    let page_rows = 1024usize;
    let num_pages = 4usize;
    let total_rows = page_rows * num_pages;
    let sstable_keys: Vec<i32> = (0..total_rows as u32)
        .map(|i| ((i.wrapping_mul(0x1f35_1295) & 0x3fff_ffff) << 1) as i32)
        .collect();
    let mut sorted_sstable_keys = sstable_keys.clone();
    sorted_sstable_keys.sort_unstable();
    // Pick one odd midpoint key per BTree page so every query key misses all
    // even SSTable keys while forcing page reads across all 4 pages.
    let base_ids: Vec<i32> = (0..num_pages)
        .map(|page| sorted_sstable_keys[page * page_rows + page_rows / 2] + 1)
        .collect();
    let base = write_base_dataset(base_uri, base_ids.clone()).await;

    let shard_id = Uuid::new_v4();
    let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(7);
    for generation in (1..=6u64).rev() {
        let sstable = stage_multipage_sstable(
            base_uri,
            shard_id,
            generation,
            sstable_keys.clone(),
            page_rows as u64,
        )
        .await;
        snapshot.sstables.push(sstable);
    }

    // Hold per-SSTable reads until 3 overlap (50 ms bound) so uncapped inner
    // page fan-out trips per-SSTable peak >= 3 while bounded single-page reads
    // allow at most 2 concurrent column GETs (values + ids) per SSTable.
    let probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    probe.set_hold_per_sstable_page_until(3);
    let scanner = LsmScanner::new(base, vec![snapshot], vec!["id".into()])
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(probe.clone(), 4));
    let mask = scanner.contains_pks(&id_batch(base_ids)).await.unwrap();
    assert!(mask.iter().all(|&hit| !hit));
    assert!(
        probe.page_reads() >= 6 * num_pages * 2,
        "expected per-page 2-column BTree reads across all {num_pages} pages of 6 SSTables, got {}",
        probe.page_reads()
    );
    assert!(
        probe.max_per_sstable_page_peak() <= 2,
        "expected peak concurrent page reads per SSTable capped at 2, got {}",
        probe.max_per_sstable_page_peak()
    );
    assert!(
        probe.page_peak() <= 8,
        "expected aggregate peak concurrent page reads capped at 8, got {}",
        probe.page_peak()
    );
}

#[tokio::test]
async fn pk_block_filter_in_memory_fast_path_skips_on_disk_io() {
    let tmp = tempfile::tempdir().unwrap();
    let base_uri = tmp.path().to_str().unwrap();
    let base_ids: Vec<i32> = (0..32).collect();
    let base = write_base_dataset(base_uri, base_ids.clone()).await;

    let shard_id = Uuid::new_v4();
    let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(6);
    for generation in (1..=4u64).rev() {
        let g = generation as i32;
        // Stage SSTable keys inside 0..32 so in-memory gen 5 shadows every row
        // across both the base table and all 4 SSTables.
        snapshot
            .sstables
            .push(stage_sstable(base_uri, shard_id, generation, vec![g - 1, 32 - g]).await);
    }

    let probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    let session = fresh_session();
    let params = wrapped_store_params(probe.clone(), 4);
    let warmup = LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".into()])
        .with_session(session.clone())
        .with_store_params(params.clone());
    let _ = warmup.contains_pks(&id_batch(vec![999_999])).await.unwrap();

    probe.reset_page_metrics();
    let scanner = LsmScanner::new(base, vec![snapshot], vec!["id".into()])
        .with_session(session)
        .with_store_params(params)
        .with_in_memory_memtables(shard_id, in_memory_memtable(5, base_ids.clone()));
    let mask = scanner
        .contains_pks(&id_batch(base_ids.clone()))
        .await
        .unwrap();
    assert!(mask.iter().all(|&hit| hit));
    let rows = sorted_ids(&scanner.try_into_batch().await.unwrap());
    assert_eq!(rows, base_ids);
    assert_eq!(
        probe.page_reads(),
        0,
        "in-memory fast path must skip on-disk BTree page reads"
    );
}

#[tokio::test]
async fn pk_block_filter_preserves_deterministic_error_order_and_bounded_opens() {
    let tmp = tempfile::tempdir().unwrap();
    let base_uri = tmp.path().to_str().unwrap();
    let base_ids: Vec<i32> = (0..32).collect();
    let base = write_base_dataset(base_uri, base_ids.clone()).await;

    // Part A: 12 SSTables opened with `io_parallelism = 3` stay bounded to <= 3.
    let open_shard = Uuid::new_v4();
    let mut open_snapshot = ShardSnapshot::new(open_shard).with_current_generation(13);
    for generation in (1..=12u64).rev() {
        let g = generation as i32;
        open_snapshot
            .sstables
            .push(stage_sstable(base_uri, open_shard, generation, vec![-100 - g, 1000 + g]).await);
    }
    let open_probe = Arc::new(PkSidecarReadProbe::new(3, 0));
    let open_scanner = LsmScanner::new(base.clone(), vec![open_snapshot], vec!["id".into()])
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(open_probe.clone(), 3));
    let _ = open_scanner
        .contains_pks(&id_batch(vec![999_999]))
        .await
        .unwrap();
    assert!(
        open_probe.open_peak() >= 2 && open_probe.open_peak() <= 3,
        "expected bounded SSTable opens in 2..=3, got {}",
        open_probe.open_peak()
    );

    // Part B: newest generation (gen 8, delayed) wins deterministically over oldest (gen 1, immediate).
    let err_shard = Uuid::new_v4();
    let mut err_snapshot = ShardSnapshot::new(err_shard).with_current_generation(9);
    for generation in (1..=8u64).rev() {
        let g = generation as i32;
        err_snapshot
            .sstables
            .push(stage_sstable(base_uri, err_shard, generation, vec![-100 - g, 1000 + g]).await);
    }
    let err_probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    err_probe.add_page_failure("test_gen_8", Duration::from_millis(40), "sstable-gen8-boom");
    err_probe.add_page_failure("test_gen_1", Duration::ZERO, "sstable-gen1-boom");

    // Filter scan to base keys so SSTable arms yield 0 rows and only the base
    // arm's PkBlockFilterExec probes gen 8..=1 concurrently for error ordering.
    let err_scanner = LsmScanner::new(base, vec![err_snapshot], vec!["id".into()])
        .filter("id >= 0 AND id < 32")
        .unwrap()
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(err_probe, 8));
    let contains_err = err_scanner
        .contains_pks(&id_batch(base_ids))
        .await
        .expect_err("expected gen 8 probe failure");
    assert!(
        contains_err.to_string().contains("sstable-gen8-boom"),
        "expected gen 8 error first in contains_pks, got: {contains_err}"
    );
    let scan_err = err_scanner
        .try_into_batch()
        .await
        .expect_err("expected gen 8 probe failure during scan");
    assert!(
        scan_err.to_string().contains("sstable-gen8-boom"),
        "expected gen 8 error first in try_into_batch, got: {scan_err}"
    );
}

#[rstest::rstest]
#[case(1)]
#[case(4)]
#[tokio::test]
async fn pk_block_filter_prunes_found_keys_between_waves(#[case] cap: usize) {
    let tmp = tempfile::tempdir().unwrap();
    let base_uri = tmp.path().to_str().unwrap();
    let base = write_base_dataset(base_uri, vec![0, 1000]).await;
    let shard = Uuid::new_v4();
    let mut snapshot = ShardSnapshot::new(shard).with_current_generation(17);
    for generation in (1..=16).rev() {
        snapshot
            .sstables
            .push(stage_sstable(base_uri, shard, generation, vec![0]).await);
    }

    let probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    let scanner = LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".into()])
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(probe.clone(), cap));
    assert_eq!(
        scanner
            .contains_pks(&id_batch(vec![0, 1000]))
            .await
            .unwrap(),
        vec![true, false]
    );
    assert!(
        probe.page_reads() <= cap,
        "cap={cap}: read {} page files in contains_pks; expected at most one wave",
        probe.page_reads(),
    );

    let scan_probe = Arc::new(PkSidecarReadProbe::new(0, 0));
    let scan_scanner = LsmScanner::new(base, vec![snapshot], vec!["id".into()])
        .with_session(fresh_session())
        .with_store_params(wrapped_store_params(scan_probe.clone(), cap));
    let batch = scan_scanner.try_into_batch().await.unwrap();
    assert_eq!(sorted_ids(&batch), vec![0, 1000]);
    assert!(
        scan_probe.distinct_page_sstables() <= cap,
        "cap={cap}: read pages from {} distinct SSTables during scan; expected at most one wave",
        scan_probe.distinct_page_sstables(),
    );
}

#[test]
fn pk_block_filter_futures_are_send() {
    fn assert_send<F: std::future::Future + Send>(_: F)
    where
        F::Output: Send,
    {
    }
    fn check(scanner: LsmScanner, batch: &RecordBatch) {
        assert_send(scanner.contains_pks(batch));
        assert_send(scanner.try_into_batch());
    }
    let _ = check;
}
