// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmark for dataset cleanup.
//!
//! Two scenarios:
//!
//! - `orphans`: a dataset with `N` recent, unreferenced data files. Cleanup
//!   with `delete_unverified` removes them.
//! - `versions`: a dataset with `V` versions, each with one data file.
//!   Cleanup removes every version but the latest.
//! - `cleanup_listing_latency`: the `versions` shape against a store that
//!   charges a fixed delay per listing. Local filesystems have no listing
//!   latency, so this is the only scenario that can show whether cleanup
//!   lists its managed subtrees concurrently.
//! - `cleanup_index_decode`: many manifests whose index sections carry many
//!   entries, explained with `delete_unverified = false` so every manifest is
//!   read. Measures how much of cleanup is spent turning the index section
//!   into `IndexMetadata`.
//! - `cleanup_expired_manifests`: the `versions` shape explained with
//!   `delete_unverified = false`, once with an unverified minimum age that
//!   forces every expired manifest to be read (`read`) and once with a zero
//!   age so every manifest is older than the threshold and skipped (`skip`).
//!   Both must report the same removals; the object reads each makes are
//!   printed once per size.
//! - `cleanup_commit_path_latency`: like `cleanup_listing_latency`, but times
//!   `Dataset::write` (with automatic cleanup enabled, against a baseline
//!   with `skip_auto_cleanup: true`) instead of `Dataset::cleanup(..).execute()`
//!   directly. This is what a caller of the commit path in
//!   `io::commit::hooks` actually pays, for both the case where nothing is
//!   eligible and the case where the previous version always is.
//! - `retention_expire_history`: `expire_versions` on a long history with a
//!   version-only cutoff, reporting manifest reads and asserting the run does
//!   not read a manifest per version or read any object twice.
//! - `retention_branch_cleanup`: cleanup that cascades into `B` child branches,
//!   one owner each, reporting the IO per owner and asserting the per-owner
//!   history does not multiply the manifest reads.
//! - `retention_staging_cleanup`: cleanup on a table that carries stale staging
//!   manifests (`_versions/<version>.manifest-<id>`), asserting they are all
//!   removed and reporting the read cost.
//!
//! The benchmark also counts calls made through the wrapped object store. This
//! lets a one-request-per-file implementation be compared with a bulk-delete
//! implementation without changing the benchmark: `delete_paths` is the number
//! of files cleanup deletes, while `delete_requests` is the number of
//! `delete_stream` calls the wrapper observes. On a one-request-per-file
//! implementation the two are equal; on a bulk-delete implementation
//! `delete_requests` is much smaller. These are not physical cloud HTTP
//! requests: provider retries, request splitting, and network latency are not
//! represented. The counts are printed once per scenario.
//!
//! ## Configuration
//!
//! - `CLEANUP_BENCH_ORPHANS`: number of orphan files (default: 2000, minimum: 1).
//! - `CLEANUP_BENCH_VERSIONS`: number of dataset versions (default: 200, minimum: 2).
//! - `CLEANUP_BENCH_SAMPLE_SIZE`: criterion sample size (default: 10, minimum: 10).
//! - `CLEANUP_BENCH_SKIP_ORPHANS`: set to 1/true/yes to skip the orphan scenario.
//! - `CLEANUP_BENCH_SKIP_VERSIONS`: set to 1/true/yes to skip the version scenario.
//! - `CLEANUP_BENCH_LIST_DELAY_MS`: injected listing latency for the
//!   `cleanup_listing_latency` scenario, in milliseconds. Accepts one value;
//!   when unset the scenario runs 10, 50 and 100 ms.
//! - `CLEANUP_BENCH_LATENCY_VERSIONS`: dataset versions for that scenario
//!   (default: 20, minimum: 2).
//! - `CLEANUP_BENCH_SKIP_INDEX_DECODE`: set to 1/true/yes to skip the index
//!   decode scenario.
//! - `CLEANUP_BENCH_INDEX_VERSIONS`: metadata-only versions committed after the
//!   indexes are built (default: 64, minimum: 1).
//! - `CLEANUP_BENCH_INDEX_COUNT`: scalar indexes built on the table, one per
//!   column (default: 64, minimum: 1).
//! - `CLEANUP_BENCH_SKIP_EXPIRED_MANIFESTS`: set to 1/true/yes to skip the
//!   expired manifest scenario.
//! - `CLEANUP_BENCH_EXPIRED_VERSIONS`: dataset versions for that scenario.
//!   Accepts one value (minimum: 2); when unset the scenario runs 64 and 256.
//! - `CLEANUP_BENCH_SKIP_RETENTION`: set to 1/true/yes to skip the three
//!   `retention_*` scenarios.
//! - `CLEANUP_BENCH_RETENTION_VERSIONS`: versions per owner for expiry
//!   (default: 128) and per branch for branch cleanup (default: 32).
//! - `CLEANUP_BENCH_RETENTION_BRANCHES`: child branches for
//!   `retention_branch_cleanup` (default: 4, minimum: 1).
//! - `CLEANUP_BENCH_STAGING_COPIES`: stale staging manifests for
//!   `retention_staging_cleanup` (default: 256, minimum: 1).
//!
//! Malformed or out-of-range values are rejected instead of silently falling
//! back to a default or resizing the requested workload. Skip flags also accept
//! 0/false/no to run the scenario; other values are rejected.
//!
//! Run with:
//!
//! ```bash
//! cargo bench --bench cleanup
//! ```

#![allow(clippy::print_stderr)]

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{Int32Array, Int64Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{ArrowError, DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use chrono::TimeDelta;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use lance::dataset::cleanup::{CleanupPolicy, RemovalStats};
use lance::dataset::expire::{ExpireVersionsPolicy, expire_versions};
use lance::dataset::transaction::{Operation, TransactionBuilder, UpdateMap, UpdateMapEntry};
use lance::dataset::{AutoCleanupParams, CommitBuilder, Dataset, WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as OSResult, StorageBackend,
};
use tempfile::TempDir;
use tokio::runtime::Runtime;

/// Work observed at the wrapped object-store layer.
#[derive(Debug, Default)]
struct StoreCounters {
    delete_requests: AtomicU64,
    delete_paths: AtomicU64,
    head_requests: AtomicU64,
    /// Reads (GET, range GET or HEAD) per object, to detect an object read
    /// more than once in one run.
    reads_by_path: Mutex<HashMap<String, u64>>,
}

impl StoreCounters {
    fn reset(&self) {
        self.delete_requests.store(0, Ordering::Relaxed);
        self.delete_paths.store(0, Ordering::Relaxed);
        self.head_requests.store(0, Ordering::Relaxed);
        self.reads_by_path.lock().unwrap().clear();
    }

    fn record_read(&self, path: &Path) {
        *self
            .reads_by_path
            .lock()
            .unwrap()
            .entry(path.to_string())
            .or_default() += 1;
    }

    fn snapshot(&self) -> StoreCountSnapshot {
        StoreCountSnapshot {
            delete_requests: self.delete_requests.load(Ordering::Relaxed),
            delete_paths: self.delete_paths.load(Ordering::Relaxed),
            head_requests: self.head_requests.load(Ordering::Relaxed),
            reads_by_path: self.reads_by_path.lock().unwrap().clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct StoreCountSnapshot {
    delete_requests: u64,
    delete_paths: u64,
    head_requests: u64,
    reads_by_path: HashMap<String, u64>,
}

impl StoreCountSnapshot {
    fn read_objects(&self) -> u64 {
        self.reads_by_path.len() as u64
    }

    /// Most reads any single object saw in the run. A value above 1 means the
    /// run read that object again instead of reusing the first result.
    fn max_reads_per_object(&self) -> u64 {
        self.reads_by_path.values().copied().max().unwrap_or(0)
    }

    fn repeated_reads(&self) -> Vec<(String, u64)> {
        let mut repeated: Vec<_> = self
            .reads_by_path
            .iter()
            .filter(|(_, reads)| **reads > 1)
            .map(|(path, reads)| (path.clone(), *reads))
            .collect();
        repeated.sort();
        repeated
    }
}

/// A pass-through object store that counts how cleanup deletes files.
///
/// Every delete eventually goes through `delete_stream` at this layer, so the
/// counter sees one call per single-file delete and one call per bulk
/// delete. The wrapper does not change which paths are deleted, so the same
/// benchmark works for both implementations.
#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn StorageBackend>,
    counters: Arc<StoreCounters>,
}

impl std::fmt::Display for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingStore({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        // A HEAD is a metadata-only GET in this API, so count it separately.
        if options.head {
            self.counters.head_requests.fetch_add(1, Ordering::Relaxed);
        }
        self.counters.record_read(location);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.counters.record_read(location);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.counters
            .delete_requests
            .fetch_add(1, Ordering::Relaxed);
        let counters = Arc::clone(&self.counters);
        let counted = locations
            .inspect(move |location| {
                if location.is_ok() {
                    counters.delete_paths.fetch_add(1, Ordering::Relaxed);
                }
            })
            .boxed();
        self.inner.delete_stream(counted)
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

#[derive(Debug, Clone)]
struct CountingStoreWrapper {
    counters: Arc<StoreCounters>,
}

impl BackendWrapper for CountingStoreWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(CountingStore {
            inner: original,
            counters: Arc::clone(&self.counters),
        })
    }
}

/// Pass-through store that sleeps on every listing to stand in for a round trip.
///
/// A local filesystem has no listing latency, so serial and concurrent listing
/// cost about the same and the difference is invisible. The delay is paid once
/// per listing stream, before the first item, which models one request rather
/// than per-object cost.
#[derive(Debug)]
struct SlowListStore {
    inner: Arc<dyn StorageBackend>,
    delay: std::time::Duration,
}

impl std::fmt::Display for SlowListStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowListStore({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for SlowListStore {
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        let inner = Arc::clone(&self.inner);
        let delay = self.delay;
        let prefix = prefix.cloned();
        futures::stream::once(async move {
            tokio::time::sleep(delay).await;
            inner.list(prefix.as_ref())
        })
        .flatten()
        .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        let inner = Arc::clone(&self.inner);
        let delay = self.delay;
        let prefix = prefix.cloned();
        let offset = offset.clone();
        futures::stream::once(async move {
            tokio::time::sleep(delay).await;
            inner.list_with_offset(prefix.as_ref(), &offset)
        })
        .flatten()
        .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        tokio::time::sleep(self.delay).await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        tokio::time::sleep(self.delay).await;
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug, Clone)]
struct SlowListWrapper {
    delay: std::time::Duration,
}

impl BackendWrapper for SlowListWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(SlowListStore {
            inner: original,
            delay: self.delay,
        })
    }
}

fn one_row_batch() -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let values = Int64Array::from(vec![0]);
    RecordBatch::try_new(schema, vec![Arc::new(values)]).unwrap()
}

fn batch_reader() -> RecordBatchIterator<Vec<Result<RecordBatch, ArrowError>>> {
    let batch = one_row_batch();
    let schema = batch.schema();
    RecordBatchIterator::new(vec![Ok(batch)], schema)
}

/// Builds a `file-object-store` URI without letting a Windows drive letter
/// become the URL authority.
///
/// This follows the local URI construction used by the cleanup tests: normalize
/// separators and ensure the path starts with `/` after the scheme.
fn file_object_store_uri(path: &std::path::Path) -> String {
    let path = path.display().to_string().replace('\\', "/");
    let path_prefix = if path.starts_with('/') { "" } else { "/" };
    format!("file-object-store://{path_prefix}{path}")
}

/// Creates a dataset with `versions` versions through the wrapped store.
///
/// Each version overwrites the table so that every version has its own data
/// file. Appending would keep every earlier data file referenced by the latest
/// manifest, leaving cleanup nothing to delete besides manifests. The
/// `file-object-store://` scheme keeps writes on the object-store path so that
/// the delete counter observes cleanup's requests.
async fn write_dataset(dir: &TempDir, counters: Arc<StoreCounters>, versions: usize) -> Dataset {
    let uri = file_object_store_uri(&dir.path().join("db"));
    let write_params = || WriteParams {
        mode: WriteMode::Overwrite,
        store_params: Some(StorageParams {
            backend_wrappers: vec![Arc::new(CountingStoreWrapper {
                counters: Arc::clone(&counters),
            })],
            ..Default::default()
        }),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(batch_reader(), &uri, Some(write_params()))
        .await
        .unwrap();

    for _ in 1..versions {
        dataset = Dataset::write(batch_reader(), &uri, Some(write_params()))
            .await
            .unwrap();
    }
    dataset
}

async fn setup_versions(versions: usize) -> (TempDir, Dataset, Arc<StoreCounters>) {
    let dir = TempDir::new().unwrap();
    let counters = Arc::new(StoreCounters::default());
    let dataset = write_dataset(&dir, Arc::clone(&counters), versions).await;
    (dir, dataset, counters)
}

async fn setup_orphans(orphans: usize) -> (TempDir, Dataset, Arc<StoreCounters>) {
    let dir = TempDir::new().unwrap();
    let counters = Arc::new(StoreCounters::default());
    let dataset = write_dataset(&dir, Arc::clone(&counters), 1).await;
    let data_dir = dataset.data_dir();
    let store = dataset.storage(None).await.unwrap();

    let writes = futures::stream::iter(0..orphans).map(move |i| {
        let store = Arc::clone(&store);
        let path = data_dir.clone().join(format!("orphan-{i:08}.lance"));
        async move {
            store.put(&path, &[0u8; 64]).await.unwrap();
        }
    });
    writes.buffer_unordered(64).collect::<Vec<_>>().await;

    (dir, dataset, counters)
}

/// Creates a one-row table with `indexes` integer columns, builds one scalar
/// index per column, then commits `versions - 1` metadata-only versions so many
/// manifests carry the same index section.
async fn setup_index_decode(versions: usize, indexes: usize) -> (TempDir, Dataset) {
    let dir = TempDir::new().unwrap();
    let uri = file_object_store_uri(&dir.path().join("db"));
    let schema = Arc::new(ArrowSchema::new(
        (0..indexes)
            .map(|i| Field::new(format!("c{i}"), DataType::Int32, false))
            .collect::<Vec<_>>(),
    ));
    let arrays = (0..indexes)
        .map(|_| Arc::new(Int32Array::from(vec![0])) as Arc<dyn arrow_array::Array>)
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(schema, arrays).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = ScalarIndexParams::default();
    for i in 0..indexes {
        let column = format!("c{i}");
        dataset
            .create_index(
                &[column.as_str()],
                IndexType::Scalar,
                Some(format!("idx-{i}")),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    for version in 1..versions {
        let value = format!("{version}");
        dataset
            .update_config([("bench_index_version", value.as_str())])
            .await
            .unwrap();
    }
    (dir, dataset)
}

fn index_decode_policy(dataset: &Dataset) -> CleanupPolicy {
    CleanupPolicy {
        before_version: Some(dataset.version().version),
        // Read every expired manifest: `delete_unverified` would skip them and
        // bypass the index-section decode this scenario measures.
        delete_unverified: false,
        error_if_tagged_old_versions: false,
        ..Default::default()
    }
}

fn versions_policy(dataset: &Dataset) -> CleanupPolicy {
    CleanupPolicy {
        before_version: Some(dataset.version().version),
        // The benchmark has no concurrent writers, so recent data files from
        // expired versions can be removed along with their manifests.
        delete_unverified: true,
        error_if_tagged_old_versions: false,
        ..Default::default()
    }
}

fn orphans_policy() -> CleanupPolicy {
    CleanupPolicy {
        delete_unverified: true,
        ..Default::default()
    }
}

fn env_usize(name: &str, default: usize, minimum: usize) -> usize {
    let value = match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be an integer, got {value:?}")),
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => panic!("failed to read {name}: {error}"),
    };
    assert!(
        value >= minimum,
        "{name} must be at least {minimum}, got {value}"
    );
    value
}

fn env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(value) => match value.as_str() {
            "1" | "true" | "TRUE" | "yes" | "YES" => true,
            "0" | "false" | "FALSE" | "no" | "NO" => false,
            _ => panic!("{name} must be one of 1, true, yes, 0, false, no; got {value:?}"),
        },
        Err(std::env::VarError::NotPresent) => false,
        Err(error) => panic!("failed to read {name}: {error}"),
    }
}

fn report_once(
    reported: &AtomicBool,
    scenario: &str,
    size: usize,
    stats: &RemovalStats,
    counts: &StoreCountSnapshot,
) {
    if !reported.swap(true, Ordering::Relaxed) {
        assert_eq!(
            stats.failed_deletes, 0,
            "{scenario} cleanup reported failed deletes"
        );
        assert_eq!(
            counts.delete_paths,
            stats.old_versions
                + stats.data_files_removed
                + stats.transaction_files_removed
                + stats.index_files_removed
                + stats.deletion_files_removed,
            "wrapped-store delete paths must match the reported removals"
        );
        match scenario {
            "orphans" => assert_eq!(
                stats.data_files_removed, size as u64,
                "orphans cleanup must remove every orphan data file"
            ),
            "versions" => {
                assert_eq!(
                    stats.old_versions,
                    size as u64 - 1,
                    "versions cleanup must remove every version but the latest"
                );
                assert_eq!(
                    stats.data_files_removed,
                    size as u64 - 1,
                    "versions cleanup must remove one data file per expired version"
                );
            }
            _ => {}
        }
        eprintln!(
            "cleanup {scenario} (n={size}): delete_requests={} \
             delete_paths={} | old_versions={} data_files_removed={} \
             transaction_files_removed={} index_files_removed={} \
             failed_deletes={}",
            counts.delete_requests,
            counts.delete_paths,
            stats.old_versions,
            stats.data_files_removed,
            stats.transaction_files_removed,
            stats.index_files_removed,
            stats.failed_deletes,
        );
    }
}

fn bench_cleanup(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    let sample_size = env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10);
    let mut group = c.benchmark_group("cleanup");
    group.sample_size(sample_size);

    if !env_flag("CLEANUP_BENCH_SKIP_ORPHANS") {
        let orphans = env_usize("CLEANUP_BENCH_ORPHANS", 2000, 1);
        let reported = AtomicBool::new(false);
        group.bench_function(BenchmarkId::new("orphans", orphans), |b| {
            b.iter_batched(
                || runtime.block_on(setup_orphans(orphans)),
                |(dir, dataset, counters)| {
                    counters.reset();
                    let stats = runtime
                        .block_on(dataset.cleanup(orphans_policy()).execute())
                        .unwrap();
                    let counts = counters.snapshot();
                    report_once(&reported, "orphans", orphans, &stats, &counts);
                    // Return the fixture so Criterion drops it after the timed
                    // region; otherwise recursive temp-dir removal is charged
                    // to cleanup.
                    (dir, dataset, stats, counts)
                },
                BatchSize::PerIteration,
            );
        });
    }

    if !env_flag("CLEANUP_BENCH_SKIP_VERSIONS") {
        let versions = env_usize("CLEANUP_BENCH_VERSIONS", 200, 2);
        let reported = AtomicBool::new(false);
        group.bench_function(BenchmarkId::new("versions", versions), |b| {
            b.iter_batched(
                || runtime.block_on(setup_versions(versions)),
                |(dir, dataset, counters)| {
                    counters.reset();
                    let stats = runtime
                        .block_on(dataset.cleanup(versions_policy(&dataset)).execute())
                        .unwrap();
                    let counts = counters.snapshot();
                    report_once(&reported, "versions", versions, &stats, &counts);
                    (dir, dataset, stats, counts)
                },
                BatchSize::PerIteration,
            );
        });
    }

    group.finish();
}

/// Explain a table with many index entries across many manifests.
///
/// `delete_unverified = false` forces every expired manifest to be read, so its
/// index section is decoded. `explain()` runs the same inspection as
/// `execute()` without deleting, letting the fixture be replayed.
fn bench_index_decode(c: &mut Criterion) {
    if env_flag("CLEANUP_BENCH_SKIP_INDEX_DECODE") {
        return;
    }
    let runtime = Runtime::new().unwrap();
    let versions = env_usize("CLEANUP_BENCH_INDEX_VERSIONS", 64, 1);
    let indexes = env_usize("CLEANUP_BENCH_INDEX_COUNT", 64, 1);
    let (dir, dataset) = runtime.block_on(setup_index_decode(versions, indexes));
    let policy = index_decode_policy(&dataset);

    let explanation = runtime
        .block_on(dataset.cleanup(policy.clone()).explain())
        .unwrap();
    let expected_old = dataset.version().version - 1;
    assert_eq!(
        explanation.stats.old_versions, expected_old,
        "index decode fixture must expire every version but the latest"
    );
    let live_indexes = runtime.block_on(dataset.load_indices()).unwrap();
    assert_eq!(
        live_indexes.len(),
        indexes,
        "index decode fixture must keep every built index in the latest manifest"
    );

    let mut group = c.benchmark_group("cleanup_index_decode");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    group.bench_function(BenchmarkId::new("manifests", indexes), |b| {
        b.iter(|| {
            runtime
                .block_on(dataset.cleanup(policy.clone()).explain())
                .unwrap()
        });
    });
    group.finish();
    drop(dir);
}

/// Explain a table whose expired manifests may all be skipped.
///
/// A benchmark cannot wait for manifests to age past the default seven days, so
/// a zero unverified minimum age stands in for them: every manifest is then
/// older than the threshold. A year-long minimum age is the control, where no
/// manifest is old enough and each one is read for proof. `explain()` leaves the
/// fixture intact, so both modes replay the same table.
fn bench_expired_manifests(c: &mut Criterion) {
    if env_flag("CLEANUP_BENCH_SKIP_EXPIRED_MANIFESTS") {
        return;
    }
    const NAME: &str = "CLEANUP_BENCH_EXPIRED_VERSIONS";
    let sizes = if std::env::var_os(NAME).is_some() {
        vec![env_usize(NAME, 0, 2)]
    } else {
        vec![64, 256]
    };
    let runtime = Runtime::new().unwrap();
    let mut group = c.benchmark_group("cleanup_expired_manifests");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    for versions in sizes {
        let (dir, dataset, _) = runtime.block_on(setup_versions(versions));
        let store = runtime.block_on(dataset.storage(None)).unwrap();
        let policy = CleanupPolicy {
            before_version: Some(dataset.version().version),
            error_if_tagged_old_versions: false,
            ..Default::default()
        };
        let dataset = &dataset;
        let explain = |min_age| {
            let policy = policy.clone();
            async move {
                dataset
                    .cleanup(policy)
                    .with_unverified_min_age(min_age)
                    .explain()
                    .await
                    .unwrap()
            }
        };
        let mut read_iops = Vec::new();
        for (mode, min_age) in [
            ("read", std::time::Duration::from_secs(365 * 86_400)),
            ("skip", std::time::Duration::ZERO),
        ] {
            store.io_stats_incremental();
            let explanation = runtime.block_on(explain(min_age));
            let io = store.io_stats_incremental();
            assert_eq!(
                explanation.stats.old_versions,
                versions as u64 - 1,
                "{mode} must expire every version but the latest"
            );
            assert_eq!(
                explanation.stats.data_files_removed,
                versions as u64 - 1,
                "{mode} must remove one data file per expired version"
            );
            eprintln!(
                "cleanup expired manifests {mode} (versions={versions}): read_iops={} \
                 read_bytes={}",
                io.read_iops, io.read_bytes
            );
            read_iops.push(io.read_iops);
            group.bench_function(BenchmarkId::new(mode, versions), |b| {
                b.iter(|| runtime.block_on(explain(min_age)));
            });
        }
        assert!(
            read_iops[1] < read_iops[0],
            "skipping expired manifests must read less: {read_iops:?}"
        );
        drop(dir);
    }
    group.finish();
}

/// Cleanup against a store that charges a round trip per listing.
///
/// Cleanup lists seven managed subtrees. On a local filesystem those listings
/// have no latency, so a serial and a concurrent pipeline finish in the same
/// time and the difference never shows up. This scenario injects a fixed delay
/// into every `list` call through [`SlowListWrapper`], which makes the number of
/// listings cleanup serializes visible in the total.
///
/// With `N` subtrees listed serially the extra cost grows by roughly `N` times
/// the delay; listed concurrently it stays near one delay. Comparing this case
/// across a change to the listing pipeline is the point, not the absolute
/// number.
fn bench_listing_latency(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    let versions = env_usize("CLEANUP_BENCH_LATENCY_VERSIONS", 20, 2);
    let delays = std::env::var("CLEANUP_BENCH_LIST_DELAY_MS")
        .map(|value| {
            let delay = value
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("CLEANUP_BENCH_LIST_DELAY_MS must be an integer"));
            vec![delay]
        })
        .unwrap_or_else(|_| vec![10, 50, 100]);

    let mut group = c.benchmark_group("cleanup_listing_latency");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    for delay_ms in delays {
        let delay = std::time::Duration::from_millis(delay_ms);
        let reported = AtomicBool::new(false);
        group.bench_function(BenchmarkId::new("versions", delay_ms), |b| {
            b.iter_batched(
                || runtime.block_on(setup_with_list_delay(versions, delay)),
                |(dir, dataset)| {
                    let stats = runtime
                        .block_on(dataset.cleanup(versions_policy(&dataset)).execute())
                        .unwrap();
                    if !reported.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "cleanup listing latency (delay={delay_ms}ms, versions={versions}): \
                             old_versions={} data_files_removed={} transaction_files_removed={}",
                            stats.old_versions,
                            stats.data_files_removed,
                            stats.transaction_files_removed,
                        );
                    }
                    (dir, stats)
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

/// Builds `versions` overwrite versions with every listing delayed by `delay`.
async fn setup_with_list_delay(versions: usize, delay: std::time::Duration) -> (TempDir, Dataset) {
    let dir = TempDir::new().unwrap();
    let uri = file_object_store_uri(&dir.path().join("db"));
    let params = || WriteParams {
        mode: WriteMode::Overwrite,
        store_params: Some(StorageParams {
            backend_wrappers: vec![Arc::new(SlowListWrapper { delay })],
            ..Default::default()
        }),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(batch_reader(), &uri, Some(params()))
        .await
        .unwrap();
    for _ in 1..versions {
        dataset = Dataset::write(batch_reader(), &uri, Some(params()))
            .await
            .unwrap();
    }
    (dir, dataset)
}

/// Builds `versions` overwrite versions configured with `auto_cleanup`,
/// every listing delayed by `delay`. Every setup write skips automatic
/// cleanup; only the write timed by the benchmark iteration does not.
async fn setup_for_commit_path_bench(
    versions: usize,
    delay: std::time::Duration,
    auto_cleanup: AutoCleanupParams,
) -> (TempDir, String) {
    let dir = TempDir::new().unwrap();
    let uri = file_object_store_uri(&dir.path().join("db"));
    let params = || WriteParams {
        mode: WriteMode::Overwrite,
        store_params: Some(StorageParams {
            backend_wrappers: vec![Arc::new(SlowListWrapper { delay })],
            ..Default::default()
        }),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    Dataset::write(
        batch_reader(),
        &uri,
        Some(WriteParams {
            auto_cleanup: Some(auto_cleanup),
            ..params()
        }),
    )
    .await
    .unwrap();
    for _ in 1..versions {
        Dataset::write(batch_reader(), &uri, Some(params()))
            .await
            .unwrap();
    }
    (dir, uri)
}

/// Commit-path latency with automatic cleanup enabled versus skipped,
/// against a store that charges a fixed delay per listing (see
/// [`SlowListWrapper`]).
///
/// `cleanup_listing_latency` times `Dataset::cleanup(..).execute()` directly;
/// this times what a caller of `Dataset::write` actually pays through the
/// commit hook in `io::commit::hooks`, with automatic cleanup enabled versus
/// an identical write with `skip_auto_cleanup: true` as a baseline, for two
/// cases:
///
/// - `noop`: nothing is ever eligible (`older_than` far in the future).
///   Automatic cleanup pays only its own listing, capped at
///   `AUTO_CLEANUP_INLINE_BUDGET`.
/// - `eligible`: the previous version is eligible on every commit
///   (`older_than` zero). Automatic cleanup lists once to `explain` what is
///   eligible, then re-lists again for `execute`, which always re-evaluates
///   against the dataset's current state rather than trusting `explain`'s
///   answer -- this is the case where the latency this scenario reports can
///   regress relative to the pre-change synchronous hook.
///
/// Shares `CLEANUP_BENCH_LIST_DELAY_MS` and `CLEANUP_BENCH_LATENCY_VERSIONS`
/// with `cleanup_listing_latency`.
fn bench_commit_path_latency(c: &mut Criterion) {
    let runtime = Runtime::new().unwrap();
    let versions = env_usize("CLEANUP_BENCH_LATENCY_VERSIONS", 20, 2);
    let delays = std::env::var("CLEANUP_BENCH_LIST_DELAY_MS")
        .map(|value| {
            let delay = value
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("CLEANUP_BENCH_LIST_DELAY_MS must be an integer"));
            vec![delay]
        })
        .unwrap_or_else(|_| vec![25, 100]);

    let cases = [
        (
            "noop",
            AutoCleanupParams {
                interval: 1,
                older_than: TimeDelta::try_days(36500).unwrap(),
            },
        ),
        (
            "eligible",
            AutoCleanupParams {
                interval: 1,
                older_than: TimeDelta::zero(),
            },
        ),
    ];

    let mut group = c.benchmark_group("cleanup_commit_path_latency");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    for delay_ms in delays {
        let delay = std::time::Duration::from_millis(delay_ms);
        for (case, auto_cleanup) in &cases {
            for skip_auto_cleanup in [true, false] {
                let id = format!(
                    "{case}_{}",
                    if skip_auto_cleanup { "skip" } else { "enabled" }
                );
                group.bench_function(BenchmarkId::new(id, format!("{delay_ms}ms")), |b| {
                    b.iter_batched(
                        || {
                            runtime.block_on(setup_for_commit_path_bench(
                                versions,
                                delay,
                                auto_cleanup.clone(),
                            ))
                        },
                        |(dir, uri)| {
                            let dataset = runtime
                                .block_on(Dataset::write(
                                    batch_reader(),
                                    &uri,
                                    Some(WriteParams {
                                        mode: WriteMode::Overwrite,
                                        store_params: Some(StorageParams {
                                            backend_wrappers: vec![Arc::new(SlowListWrapper {
                                                delay,
                                            })],
                                            ..Default::default()
                                        }),
                                        skip_auto_cleanup,
                                        ..Default::default()
                                    }),
                                ))
                                .unwrap();
                            (dir, dataset)
                        },
                        BatchSize::PerIteration,
                    );
                });
            }
        }
    }
    group.finish();
}

/// Expiry of a long history, and the IO it spends on manifests.
///
/// `ExpireVersionsPolicy::before_version` decides from version numbers alone, so
/// no manifest body is needed to choose what to delete. Retention still proves
/// the held read-version snapshot (see #13687), which reads its anchor manifest
/// once. This scenario pins three properties:
///
/// - the run reads about two objects regardless of history length, so adding
///   versions does not add a manifest read per version;
/// - no object is read more than once, so the anchor is not fetched again after
///   the snapshot check;
/// - the anchor is resolved from the listing, so expiry sends no HEAD. A store
///   whose listing does not identify the object would need one; the local
///   `file-object-store` listing does, which is what this bench measures.
fn bench_retention_expire(c: &mut Criterion) {
    if env_flag("CLEANUP_BENCH_SKIP_RETENTION") {
        return;
    }
    let runtime = Runtime::new().unwrap();
    let versions = env_usize("CLEANUP_BENCH_RETENTION_VERSIONS", 128, 2);
    let policy = || ExpireVersionsPolicy {
        before_version: Some(versions as u64),
        error_if_tagged_old_versions: false,
        ..Default::default()
    };

    // Each run removes the manifests the next one needs, so the reported IO
    // comes from one fresh fixture and the timed loop rebuilds per iteration.
    let (dir, dataset, counters) = runtime.block_on(setup_versions(versions));
    counters.reset();
    let stats = runtime
        .block_on(expire_versions(&dataset, policy()))
        .unwrap();
    let counts = counters.snapshot();
    assert_eq!(
        stats.versions_removed,
        versions as u64 - 1,
        "expiry must remove every version before the cutoff"
    );
    assert_eq!(
        stats.failed_deletes, 0,
        "retention expiry reported failed deletes"
    );
    assert!(
        counts.read_objects() < versions as u64,
        "expiry read {} objects for {versions} versions, so it reads manifests per version",
        counts.read_objects(),
    );
    assert_eq!(
        counts.max_reads_per_object(),
        1,
        "expiry read one object more than once: {:?}",
        counts.repeated_reads()
    );
    assert_eq!(
        counts.head_requests, 0,
        "expiry sent a HEAD even though the listing identified the anchor"
    );
    drop((dir, dataset));

    let mut group = c.benchmark_group("retention_expire_history");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    group.bench_function(BenchmarkId::new("versions", versions), |b| {
        b.iter_batched(
            || runtime.block_on(setup_versions(versions)),
            |(dir, dataset, counters)| {
                counters.reset();
                let stats = runtime
                    .block_on(expire_versions(&dataset, policy()))
                    .unwrap();
                (dir, stats)
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

/// Commits a config update on a child branch without running automatic cleanup.
///
/// The child policy that makes the parent cascade also makes every fixture
/// commit eligible, which would prune the history before the benchmark starts.
async fn commit_config_without_cleanup(
    dataset: Dataset,
    updates: impl IntoIterator<Item = (String, String)>,
) -> Dataset {
    let operation = Operation::UpdateConfig {
        config_updates: Some(UpdateMap {
            update_entries: updates.into_iter().map(UpdateMapEntry::from).collect(),
            replace: false,
        }),
        table_metadata_updates: None,
        schema_metadata_updates: None,
        field_metadata_updates: HashMap::new(),
    };
    let transaction = TransactionBuilder::new(dataset.manifest().version, operation).build();
    CommitBuilder::new(Arc::new(dataset))
        .with_skip_auto_cleanup(true)
        .execute(transaction)
        .await
        .unwrap()
}

/// Builds a table whose child branches each carry `versions + 1` versions.
///
/// One version comes from the commit that enables the child's automatic
/// cleanup, the rest from metadata-only commits. The cost under test is the
/// per-child snapshot verification and manifest deletes, not data decoding.
async fn setup_branch_history(
    versions: usize,
    branches: usize,
) -> (TempDir, Dataset, Arc<StoreCounters>) {
    let (dir, mut dataset, counters) = setup_versions(versions).await;
    for branch in 0..branches {
        let name = format!("bench-branch-{branch:02}");
        let branch_dataset = dataset.create_branch(&name, 1_u64, None).await.unwrap();
        // The parent only cascades into a child whose own manifest enables
        // automatic cleanup. Commit with cleanup skipped so the fixture keeps
        // the history these versions are meant to represent.
        let mut branch_dataset = commit_config_without_cleanup(
            branch_dataset,
            [
                ("lance.auto_cleanup.interval".to_string(), "1".to_string()),
                (
                    "lance.auto_cleanup.older_than".to_string(),
                    "0ms".to_string(),
                ),
            ],
        )
        .await;
        for version in 1..versions {
            branch_dataset = commit_config_without_cleanup(
                branch_dataset,
                [("bench_branch_version".to_string(), version.to_string())],
            )
            .await;
        }
    }
    (dir, dataset, counters)
}

/// Cleanup that cascades into child branches, one owner per branch.
///
/// A version-only policy needs no manifest body to pick the versions it
/// expires on the main table. Retention still proves each owner's held snapshot
/// (#13687), and a child only runs when its own manifest enables automatic
/// cleanup, so each child is given `interval = 1` and `older_than = 0ms`. The
/// scenario therefore measures per-child snapshot verification and manifest
/// deletes, not just lineage inspection.
///
/// A branch rooted at version 1 protects that version from expiry, so the main
/// table keeps its root and its latest version and expires `versions - 2`. Each
/// child expires its own history down to its latest version.
///
/// Today each `_refs/branches/<name>.json` is read 13 times per run and the main
/// anchor manifest four times, independently of the history length; a child's
/// manifests are read up to five times. Those reads are reported in the PR, not
/// asserted, so a scenario that changes them does not fail on the count alone.
fn bench_retention_branches(c: &mut Criterion) {
    if env_flag("CLEANUP_BENCH_SKIP_RETENTION") {
        return;
    }
    let runtime = Runtime::new().unwrap();
    let versions = env_usize("CLEANUP_BENCH_RETENTION_VERSIONS", 32, 2);
    let branches = env_usize("CLEANUP_BENCH_RETENTION_BRANCHES", 4, 1);
    let policy = || CleanupPolicy {
        before_version: Some(versions as u64),
        delete_unverified: true,
        clean_referenced_branches: true,
        error_if_tagged_old_versions: false,
        ..Default::default()
    };

    let (dir, dataset, counters) = runtime.block_on(setup_branch_history(versions, branches));
    let mut history_before = Vec::with_capacity(branches);
    for branch in 0..branches {
        let name = format!("bench-branch-{branch:02}");
        let child = runtime.block_on(dataset.checkout_branch(&name)).unwrap();
        history_before.push(runtime.block_on(child.versions()).unwrap().len());
    }
    assert!(
        history_before.iter().all(|&count| count == versions + 1),
        "fixture must build {} versions per child before cleanup, got {history_before:?}",
        versions + 1,
    );

    counters.reset();
    let stats = runtime
        .block_on(dataset.cleanup(policy()).execute())
        .unwrap();
    let counts = counters.snapshot();
    let main_versions = runtime.block_on(dataset.versions()).unwrap().len();
    let mut history_after = Vec::with_capacity(branches);
    for branch in 0..branches {
        let name = format!("bench-branch-{branch:02}");
        let child = runtime.block_on(dataset.checkout_branch(&name)).unwrap();
        history_after.push(runtime.block_on(child.versions()).unwrap().len());
    }
    assert_eq!(
        stats.failed_deletes, 0,
        "branch cleanup reported failed deletes"
    );
    assert!(
        stats.old_versions >= versions as u64 - 2,
        "the main table expires every version but its branch root and latest, so cleanup must \
         report at least {} removed versions, got {}",
        versions as u64 - 2,
        stats.old_versions,
    );
    assert_eq!(
        stats.data_files_removed,
        versions as u64 - 2,
        "cleanup must remove one data file per expired main version"
    );
    assert_eq!(
        main_versions, 2,
        "the main table must keep the branch root and the latest version"
    );
    assert!(
        history_after.iter().all(|&count| count == 1),
        "each child must expire its own history down to its latest version, got {history_after:?}"
    );
    assert!(
        counts
            .reads_by_path
            .keys()
            .any(|path| path.contains("/tree/")),
        "cascaded cleanup must visit each child branch, not just the main table"
    );
    drop((dir, dataset));

    let mut group = c.benchmark_group("retention_branch_cleanup");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    group.bench_function(
        BenchmarkId::new("branches", format!("{branches}x{versions}")),
        |b| {
            b.iter_batched(
                || runtime.block_on(setup_branch_history(versions, branches)),
                |(dir, dataset, counters)| {
                    counters.reset();
                    let stats = runtime
                        .block_on(dataset.cleanup(policy()).execute())
                        .unwrap();
                    (dir, stats)
                },
                BatchSize::PerIteration,
            );
        },
    );
    group.finish();
}

/// Builds a table plus `copies` staging manifests that no version references.
///
/// A detached commit leaves its manifest under `_versions/<version>.manifest-<id>`.
/// These files stand in for those copies. Cleanup must collect them without
/// letting the count change what it does to a normal table.
async fn setup_staging_copies(copies: usize) -> (TempDir, Dataset, Arc<StoreCounters>) {
    let (dir, dataset, counters) = setup_versions(1).await;
    let versions_dir = dataset.versions_dir();
    let store = dataset.storage(None).await.unwrap();
    let detached = lance_table::format::DETACHED_VERSION_MASK;
    let writes = futures::stream::iter(0..copies).map(|_| {
        let store = Arc::clone(&store);
        let path = versions_dir
            .clone()
            .join(format!("d{detached}.manifest-{}", uuid::Uuid::new_v4()));
        async move {
            store.put(&path, &[0_u8; 32]).await.unwrap();
        }
    });
    writes.buffer_unordered(64).collect::<Vec<_>>().await;
    (dir, dataset, counters)
}

fn staging_policy() -> CleanupPolicy {
    CleanupPolicy {
        delete_unverified: true,
        error_if_tagged_old_versions: false,
        ..Default::default()
    }
}

/// Cleanup on a table that carries many stale staging manifests.
///
/// Every copy is classified from the listing and then removed, so the bytes
/// removed account for all of them. Resolving whether a detached version record
/// exists costs one HEAD of the canonical `_versions/<version>.manifest` per
/// copy today; capping that read at one per copy pins the cost and lets a later
/// change that caches it show up as time rather than as extra requests.
fn bench_retention_staging(c: &mut Criterion) {
    if env_flag("CLEANUP_BENCH_SKIP_RETENTION") {
        return;
    }
    let runtime = Runtime::new().unwrap();
    let copies = env_usize("CLEANUP_BENCH_STAGING_COPIES", 256, 1);

    let (dir, dataset, counters) = runtime.block_on(setup_staging_copies(copies));
    counters.reset();
    let stats = runtime
        .block_on(dataset.cleanup(staging_policy()).execute())
        .unwrap();
    let counts = counters.snapshot();
    let store = runtime.block_on(dataset.storage(None)).unwrap();
    let versions_dir = dataset.versions_dir();
    let remaining = runtime.block_on(async {
        let mut stream = store.list(Some(&versions_dir));
        let mut remaining = 0_u64;
        while let Some(meta) = stream.try_next().await.unwrap() {
            if meta.location.to_string().contains(".manifest-") {
                remaining += 1;
            }
        }
        remaining
    });
    assert_eq!(
        stats.failed_deletes, 0,
        "staging cleanup reported failed deletes"
    );
    assert_eq!(
        stats.bytes_removed,
        copies as u64 * 32,
        "staging cleanup must account for every copy"
    );
    assert_eq!(
        remaining, 0,
        "cleanup left {remaining} of {copies} staging manifests behind"
    );
    assert!(
        counts.max_reads_per_object() <= copies as u64,
        "cleanup read one object {} times, more than one request per staging copy",
        counts.max_reads_per_object(),
    );
    drop((dir, dataset));

    let mut group = c.benchmark_group("retention_staging_cleanup");
    group.sample_size(env_usize("CLEANUP_BENCH_SAMPLE_SIZE", 10, 10));
    group.bench_function(BenchmarkId::new("copies", copies), |b| {
        b.iter_batched(
            || runtime.block_on(setup_staging_copies(copies)),
            |(dir, dataset, counters)| {
                counters.reset();
                let stats = runtime
                    .block_on(dataset.cleanup(staging_policy()).execute())
                    .unwrap();
                (dir, stats)
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default();
    targets = bench_cleanup, bench_listing_latency, bench_index_decode, bench_expired_manifests, bench_commit_path_latency, bench_retention_expire, bench_retention_branches, bench_retention_staging
}
criterion_main!(benches);
