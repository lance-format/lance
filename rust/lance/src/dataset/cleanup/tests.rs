// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared cleanup fixtures and scenario modules.

use std::{
    collections::{BTreeSet, HashMap},
    env,
    fmt::Debug,
    future,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use super::deletion::{BULK_DELETE_BATCH_FILES, BULK_DELETE_MIN_FILES, expired_manifest_size};
use super::locations::{may_be_same_location, remove_prefix};
use super::retention::MIN_THINNING_AGE;
use super::*;
use crate::blob::{BlobArrayBuilder, BlobDescriptor, BlobDescriptorArrayBuilder, blob_field};
use crate::dataset::TRANSACTIONS_DIR;
use crate::dataset::blob::test_util::managed_blob_schema;
use crate::dataset::optimize::{
    CompactionGroup, CompactionOptions, DefaultCompactionPlanner, compact_files,
    execute_compaction_plan_with_output_bases,
};
use crate::index::DatasetIndexExt;
use crate::io::commit::{
    AUTO_CLEANUP_INLINE_BUDGET, AUTO_CLEANUP_TIMEOUT_COOLDOWN, CLEANUP_IN_FLIGHT,
    CLEANUP_TIMED_OUT_AT,
};
use crate::utils::test::ThrottledStoreWrapper;
use crate::{
    dataset::transaction::{Operation, Transaction},
    dataset::{
        AutoCleanupParams, CommitBuilder, DeleteBuilder, InsertBuilder, ReadParams, WriteMode,
        WriteParams, builder::DatasetBuilder,
    },
    index::vector::VectorIndexParams,
    session::Session,
};
use all_asserts::assert_gt;
use arrow::compute;
use arrow_array::{
    Int32Array, RecordBatch, RecordBatchIterator, RecordBatchReader, UInt64Array, types::Int32Type,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::common::assert_contains;
use detached::commit_detached_delete;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, stream};
use humantime::parse_duration;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
#[cfg(any(feature = "aws", feature = "azure"))]
use lance_io::storage::storage_options::StorageOptionsAccessor;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, PutMultipartOptions,
    PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult, StorageBackend,
};
use lance_io::storage::{Storage, StorageParams, StorageRegistry};
use lance_io::utils::testing::{DelayConfig, DelayedBackend};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};
use lance_linalg::distance::MetricType;
use lance_table::format::{BasePath, Fragment};
use lance_table::io::commit::{
    RenameCommitHandler, read_version_hint, uses_version_hint, write_version_hint,
};
use lance_table::io::deletion::deletion_file_path;
use lance_testing::datagen::{BatchGenerator, IncrementingInt32, RandomVector, some_batch};
use mock_instant::thread_local::MockClock;
use rstest::rstest;
use uuid::Uuid;

mod auto_cleanup;

mod base_paths;

mod branch_lineage;

mod branch_source;

mod cache_reclamation;

mod concurrency;

mod deletion;

mod detached;
mod distributed;

mod frag_reuse_map_gc;

mod handler_contract;

mod indices;
mod inventory;

mod managed_blobs;
mod mem_wal_blobs;

tokio::task_local! {
    pub(super) static FAIL_CHILD_SPILL: Arc<tokio::sync::Notify>;
    pub(super) static FULL_BLOB_CACHES: ();
    pub(super) static FAIL_CHILD_PLAN: Arc<tokio::sync::Notify>;
}

mod manifests;

mod retention;

#[cfg(unix)]
mod rooted_base_paths;

#[derive(Debug)]
struct MockStorage {
    delete_latency: Duration,
    policy: Arc<Mutex<ProxyBackendPolicy>>,
    last_modified_times: Arc<Mutex<HashMap<Path, DateTime<Utc>>>>,
}

impl BackendWrapper for MockStorage {
    fn wrap(
        &self,
        _storage_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        let original: Arc<dyn StorageBackend> = if self.delete_latency.is_zero() {
            original
        } else {
            Arc::new(DelayedBackend::new(
                original,
                DelayConfig {
                    wait_delete_per_call: self.delete_latency,
                    ..Default::default()
                },
            ))
        };
        Arc::new(ProxyBackend::new(original, self.policy.clone()))
    }
}

impl MockStorage {
    pub(crate) fn new() -> Self {
        let instance = Self {
            delete_latency: Duration::ZERO,
            policy: Arc::new(Mutex::new(ProxyBackendPolicy::new())),
            last_modified_times: Arc::new(Mutex::new(HashMap::new())),
        };
        instance.add_timestamp_policy();
        instance
    }

    fn add_timestamp_policy(&self) {
        let mut policy = self.policy.lock().unwrap();
        let times_map = self.last_modified_times.clone();
        policy.set_before_policy(
            "record_file_time",
            Arc::new(move |_, path| {
                let mut times_map = times_map.lock().unwrap();
                times_map.insert(path.clone(), utc_now());
                Ok(())
            }),
        );
        let times_map = self.last_modified_times.clone();
        policy.set_obj_meta_policy(
            "add_recorded_file_time",
            Arc::new(move |_, meta| {
                let mut meta = meta;
                if let Some(recorded) = times_map.lock().unwrap().get(&meta.location) {
                    meta.last_modified = *recorded;
                }
                Ok(meta)
            }),
        );
    }
}

/// Suffixes that select an outcome class in [`BulkDeleteStore`].
const BULK_ALREADY_GONE: &str = "-gone-";
const BULK_REJECTED: &str = "-rejected-";
const BULK_OMITTED: &str = "-omitted-";

type DeleteGate = tokio::sync::mpsc::UnboundedSender<(Vec<Path>, tokio::sync::oneshot::Sender<()>)>;

#[derive(Debug)]
struct BulkDeleteObservations {
    /// Paths carried by each delete request, in the order the requests are issued.
    /// A single-object delete arrives as one request with one path.
    batches: Mutex<Vec<usize>>,
    /// Reject whole requests with one pathless error, as a provider outage does.
    fail_whole_request: AtomicBool,
    gate: Mutex<Option<DeleteGate>>,
    request_store: Option<Arc<dyn StorageBackend>>,
    /// Inject the per-path rejection and omission classes, so a retry can finish.
    inject_outcomes: AtomicBool,
}

impl BulkDeleteObservations {
    fn new() -> Self {
        Self {
            batches: Mutex::new(Vec::new()),
            fail_whole_request: AtomicBool::new(false),
            gate: Mutex::new(None),
            request_store: None,
            inject_outcomes: AtomicBool::new(true),
        }
    }

    fn batch_sizes(&self) -> Vec<usize> {
        self.batches.lock().unwrap().clone()
    }
}

/// A store whose bulk delete handles a whole batch as one request, like a
/// provider's `DeleteObjects`, including the outcome shapes cleanup must tolerate:
/// a key another writer removed, a rejected key, and a key the response omits even
/// though the request removed it.
#[derive(Debug)]
struct BulkDeleteStore {
    inner: Arc<dyn StorageBackend>,
    observations: Arc<BulkDeleteObservations>,
    /// Cost of one delete operation: one path, or one whole batch.
    latency: Duration,
}

#[lance_derive::async_trait]
impl StorageBackend for BulkDeleteStore {
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        self.inner.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    // `StorageBackend::delete` routes a single delete through `delete_stream` with
    // one path, so this override covers both shapes: one operation per call.

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        let inner = Arc::clone(&self.inner);
        let observations = Arc::clone(&self.observations);
        let latency = self.latency;
        stream::once(async move {
            let mut paths = Vec::new();
            let mut outcomes = Vec::new();
            let mut locations = locations;
            while let Some(location) = locations.next().await {
                match location {
                    Ok(path) => paths.push(path),
                    // Keep an input error as that path's outcome rather than
                    // dropping the rest of the batch.
                    Err(error) => outcomes.push(Err(error)),
                }
            }
            observations.batches.lock().unwrap().push(paths.len());
            if let Some(request_store) = &observations.request_store {
                // Mirror only confirmed deletions into the in-memory dataset.
                return request_store
                    .delete_stream(stream::iter(paths.into_iter().map(Ok)).boxed())
                    .and_then(move |path| {
                        let inner = Arc::clone(&inner);
                        async move {
                            inner.delete(&path).await?;
                            Ok(path)
                        }
                    })
                    .boxed();
            }
            let gate = observations.gate.lock().unwrap().clone();
            if let Some(gate) = gate {
                let (tx, rx) = tokio::sync::oneshot::channel();
                gate.send((paths.clone(), tx)).unwrap();
                rx.await.unwrap();
            }
            tokio::time::sleep(latency).await;
            if observations.fail_whole_request.load(Ordering::SeqCst) {
                return stream::once(async move {
                    Err(StorageError::Generic {
                        store: "BulkDeleteStore",
                        source: "bulk delete request rejected".into(),
                    })
                })
                .boxed();
            }
            let inject = observations.inject_outcomes.load(Ordering::SeqCst);
            for path in paths {
                if inject && path.as_ref().contains(BULK_OMITTED) {
                    // A provider may remove a key and still leave it out of the
                    // response, so the caller sees no outcome for it.
                    let _ = inner.delete(&path).await;
                    continue;
                }
                if inject && path.as_ref().contains("-denied-") {
                    outcomes.push(Err(StorageError::PermissionDenied {
                        path: path.to_string(),
                        source: std::io::Error::from(std::io::ErrorKind::PermissionDenied).into(),
                    }));
                    continue;
                }
                if inject && path.as_ref().contains(BULK_REJECTED) {
                    outcomes.push(Err(StorageError::Generic {
                        store: "BulkDeleteStore",
                        source: format!("bulk delete rejected {path}").into(),
                    }));
                    continue;
                }
                if inject && path.as_ref().contains(BULK_ALREADY_GONE) {
                    // Another cleanup removed the key after the listing: the
                    // removal is real and the report is not-found.
                    let _ = inner.delete(&path).await;
                    outcomes.push(Err(StorageError::NotFound {
                        path: path.to_string(),
                        source: "removed after the listing".into(),
                    }));
                    continue;
                }
                outcomes.push(match inner.delete(&path).await {
                    Ok(()) => Ok(path),
                    Err(error) => Err(error),
                });
            }
            stream::iter(outcomes).boxed()
        })
        .flatten()
        .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

impl std::fmt::Display for BulkDeleteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BulkDeleteStore({})", self.inner)
    }
}

#[derive(Debug)]
struct BulkDeleteStoreWrapper {
    observations: Arc<BulkDeleteObservations>,
    latency: Duration,
}

impl BackendWrapper for BulkDeleteStoreWrapper {
    fn wrap(
        &self,
        _storage_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(BulkDeleteStore {
            inner: original,
            observations: Arc::clone(&self.observations),
            latency: self.latency,
        })
    }
}

#[derive(Debug, PartialEq, Clone, Copy)]
struct FileCounts {
    num_data_files: usize,
    num_manifest_files: usize,
    num_index_files: usize,
    num_delete_files: usize,
    num_tx_files: usize,
    num_bytes: u64,
}

struct MockDatasetFixture {
    // This is a temporary directory that will be deleted when the fixture
    // is dropped
    tmpdir: TempStrDir,
    dataset_path: String,
    mock_store: Arc<MockStorage>,
}

impl MockDatasetFixture {
    fn assert_no_data_lists(&self, dataset: &Dataset) {
        let stats = dataset.table_state.storage.io_stats_snapshot();
        for prefix in [
            dataset.data_dir(),
            dataset.table_state.base.clone().join("_blobs"),
        ] {
            assert_eq!(
                stats
                    .requests
                    .iter()
                    .filter(|r| r.method.starts_with("list") && r.path.prefix_matches(&prefix))
                    .count(),
                0,
                "{stats:?}"
            );
        }
        assert!(
            stats.requests.iter().any(|r| r.method.starts_with("list")),
            "{stats:?}"
        );
    }

    fn try_new_in_memory() -> Result<Self> {
        let mut fixture = Self::try_new()?;
        fixture.dataset_path = format!("shared-memory://{}/my_db", Uuid::new_v4());
        Ok(fixture)
    }

    fn try_new() -> Result<Self> {
        let tmpdir = TempStrDir::default();
        let tmpdir_path = tmpdir.as_str();
        // Use file-object-store:// scheme so that writes go through the Storage
        // wrapper chain (MockStorage) instead of the optimized local writer path.
        // The path must always start with "/" (three slashes after the scheme) so that
        // on Windows, a drive letter like "C:" isn't parsed as the URL authority.
        let path_prefix = if tmpdir_path.starts_with('/') {
            ""
        } else {
            "/"
        };
        let dataset_path = format!("file-object-store://{path_prefix}{tmpdir_path}/my_db");
        Ok(Self {
            tmpdir,
            dataset_path,
            mock_store: Arc::new(MockStorage::new()),
        })
    }

    fn local_index_dir(&self, uuid: Uuid) -> std::path::PathBuf {
        std::path::Path::new(self.tmpdir.as_str())
            .join("my_db")
            .join(crate::dataset::INDICES_DIR)
            .join(uuid.to_string())
    }

    fn os_params(&self) -> StorageParams {
        StorageParams {
            backend_wrappers: vec![self.mock_store.clone()],
            ..Default::default()
        }
    }

    async fn write_data_impl(
        &self,
        data: impl RecordBatchReader + Send + 'static,
        mode: WriteMode,
    ) -> Result<()> {
        Dataset::write(
            data,
            &self.dataset_path,
            Some(WriteParams {
                store_params: Some(self.os_params()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode,
                ..Default::default()
            }),
        )
        .await?;
        Ok(())
    }

    async fn write_some_data_impl(&self, mode: WriteMode) -> Result<()> {
        self.write_data_impl(some_batch(), mode).await?;
        Ok(())
    }

    async fn create_some_data(&self) -> Result<()> {
        self.write_some_data_impl(WriteMode::Create).await
    }

    // Auto-cleanup is disabled by default; this helper creates a dataset
    // with auto-cleanup enabled using the default interval/older_than.
    async fn create_some_data_with_auto_cleanup(&self) -> Result<()> {
        self.create_some_data_with_auto_cleanup_params(AutoCleanupParams::default())
            .await
    }

    async fn create_some_data_with_auto_cleanup_params(
        &self,
        auto_cleanup: AutoCleanupParams,
    ) -> Result<()> {
        Dataset::write(
            some_batch(),
            &self.dataset_path,
            Some(WriteParams {
                store_params: Some(self.os_params()),
                commit_handler: Some(Arc::new(RenameCommitHandler)),
                mode: WriteMode::Create,
                auto_cleanup: Some(auto_cleanup),
                ..Default::default()
            }),
        )
        .await?;
        Ok(())
    }

    async fn overwrite_some_data(&self) -> Result<()> {
        self.write_some_data_impl(WriteMode::Overwrite).await
    }

    async fn append_some_data(&self) -> Result<()> {
        self.write_some_data_impl(WriteMode::Append).await
    }

    async fn create_with_data(&self, data: impl RecordBatchReader + Send + 'static) -> Result<()> {
        self.write_data_impl(data, WriteMode::Create).await
    }

    async fn append_data(&self, data: impl RecordBatchReader + Send + 'static) -> Result<()> {
        self.write_data_impl(data, WriteMode::Append).await
    }

    async fn overwrite_data(&self, data: impl RecordBatchReader + Send + 'static) -> Result<()> {
        self.write_data_impl(data, WriteMode::Overwrite).await
    }

    async fn delete_data(&self, predicate: &str) -> Result<()> {
        let mut db = self.open().await?;
        db.delete(predicate).await?;
        Ok(())
    }

    async fn create_some_index(&self) -> Result<()> {
        let mut db = self.open().await?;
        let index_params = Box::new(VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 5));
        db.create_index(
            &["indexable"],
            IndexType::Vector,
            Some("some_index".to_owned()),
            &*index_params,
            false,
        )
        .await?;
        Ok(())
    }

    fn block_commits(&mut self) {
        let mut policy = self.mock_store.policy.lock().unwrap();
        policy.set_before_policy(
            "block_commit",
            Arc::new(|op, _| -> Result<()> {
                if op.contains("copy") || op.contains("rename") {
                    return Err(Error::internal("Commit blocked".to_string()));
                }
                Ok(())
            }),
        );
    }

    fn block_delete_manifest(&mut self) {
        let mut policy = self.mock_store.policy.lock().unwrap();
        policy.set_before_policy(
            "block_delete_manifest",
            Arc::new(|op, path| -> Result<()> {
                if op.contains("delete") && path.extension() == Some("manifest") {
                    Err(Error::internal("Delete manifest blocked".to_string()))
                } else {
                    Ok(())
                }
            }),
        );
    }

    fn unblock_delete_manifest(&mut self) {
        let mut policy = self.mock_store.policy.lock().unwrap();
        policy.clear_before_policy("block_delete_manifest");
    }

    async fn run_cleanup(&self, before: DateTime<Utc>) -> Result<RemovalStats> {
        let db = self.open().await?;
        cleanup_old_versions(
            &db,
            CleanupPolicyBuilder::default()
                .before_timestamp(before)
                .build(),
        )
        .await
    }

    async fn run_cleanup_with_policy(&self, policy: CleanupPolicy) -> Result<RemovalStats> {
        let db = self.open().await?;
        cleanup_old_versions(&db, policy).await
    }

    async fn run_cleanup_with_override(
        &self,
        before: DateTime<Utc>,
        delete_unverified: Option<bool>,
        error_if_tagged_old_versions: Option<bool>,
    ) -> Result<RemovalStats> {
        let db = self.open().await?;
        cleanup_old_versions(
            &db,
            CleanupPolicyBuilder::default()
                .before_timestamp(before)
                .delete_unverified(delete_unverified.unwrap_or(false))
                .error_if_tagged_old_versions(error_if_tagged_old_versions.unwrap_or(true))
                .build(),
        )
        .await
    }

    async fn open(&self) -> Result<Box<Dataset>> {
        let ds = DatasetBuilder::from_uri(&self.dataset_path)
            .with_read_params(ReadParams {
                store_params: Some(self.os_params()),
                ..Default::default()
            })
            .load()
            .await?;
        Ok(Box::new(ds))
    }

    // Load the fixture's dataset.
    async fn load(&self) -> Result<Dataset> {
        self.load_dataset(&self.dataset_path).await
    }

    // Helper to load a dataset with the mock store configured.
    async fn load_dataset(&self, uri: &str) -> Result<Dataset> {
        DatasetBuilder::from_uri(uri)
            .with_read_params(ReadParams {
                store_params: Some(self.os_params()),
                ..Default::default()
            })
            .load()
            .await
    }

    // Helper to create a branch and load it as a Dataset.
    async fn create_branch_and_load<V: Into<crate::dataset::refs::Ref>>(
        &self,
        from_dataset: &mut Dataset,
        branch_name: &str,
        source_ref: V,
    ) -> Result<Dataset> {
        let branch_ds = from_dataset
            .create_branch(branch_name, source_ref, Some(self.os_params()))
            .await?;
        self.load_dataset(&branch_ds.table_state.uri).await
    }

    async fn count_files(&self) -> Result<FileCounts> {
        let registry = Arc::new(StorageRegistry::default());
        let (os, path) =
            Storage::from_uri_and_params(registry, &self.dataset_path, &self.os_params()).await?;
        let mut file_stream = os.list(Some(&path));
        let mut file_count = FileCounts {
            num_data_files: 0,
            num_delete_files: 0,
            num_index_files: 0,
            num_manifest_files: 0,
            num_tx_files: 0,
            num_bytes: 0,
        };
        while let Some(path) = file_stream.try_next().await? {
            file_count.num_bytes += path.size;
            match path.location.extension() {
                Some("lance") => file_count.num_data_files += 1,
                Some("manifest") => file_count.num_manifest_files += 1,
                Some("arrow") | Some("bin") => file_count.num_delete_files += 1,
                Some("idx") => file_count.num_index_files += 1,
                Some("txn") => file_count.num_tx_files += 1,
                _ => (),
            }
        }
        Ok(file_count)
    }

    async fn count_blob_files(&self) -> Result<usize> {
        let registry = Arc::new(StorageRegistry::default());
        let (os, path) =
            Storage::from_uri_and_params(registry, &self.dataset_path, &self.os_params()).await?;
        let mut file_stream = os.list(Some(&path));
        let mut blob_count = 0usize;
        while let Some(path) = file_stream.try_next().await? {
            if path.location.extension() == Some("blob") {
                blob_count += 1;
            }
        }
        Ok(blob_count)
    }

    async fn count_rows(&self) -> Result<usize> {
        let db = self.open().await?;
        let count = db.count_rows(None).await?;
        Ok(count)
    }
}

// Global buffers can precede or follow pages. Locate the actual page bytes
// before simulating legacy data or checking overlap with cleanup GETs.
async fn page_ranges(store: &Arc<Storage>, path: &Path) -> Vec<std::ops::Range<u64>> {
    let scheduler = lance_io::scheduler::ScanScheduler::new(
        store.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(store),
    );
    let file = scheduler
        .open_file(path, &lance_io::utils::CachedFileSize::unknown())
        .await
        .unwrap();
    let metadata = lance_file::reader::FileReader::read_all_metadata(&file)
        .await
        .unwrap();
    let ranges = metadata
        .column_infos
        .iter()
        .flat_map(|column| column.page_infos.iter())
        .flat_map(|page| page.buffer_offsets_and_sizes.iter())
        .filter(|(_, size)| *size != 0)
        .map(|&(offset, size)| offset..offset + size)
        .collect::<Vec<_>>();
    assert!(!ranges.is_empty());
    ranges
}

// Fixtures that edit descriptor bytes to simulate a legacy writer must
// invalidate the current writer's summary of the unmodified descriptors.
fn invalidate_summary(bytes: &mut [u8]) {
    if let Some(start) = bytes.windows(4).position(|w| w == b"LBRS") {
        bytes[start + 8] ^= 1;
    }
}

/// Expiry for a task without retention rules, which needs no thinning anchor.
fn legacy_expiry(task: &CleanupTask<'_>) -> VersionExpiry {
    VersionExpiry::new(&task.policy, None, utc_now(), None, task.read_version).unwrap()
}

// Tiny dedicated objects make individual row retention observable without
// large payloads or partially live packed objects masking a missing reference.
fn managed_blob_batch() -> RecordBatch {
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(b"first").unwrap();
    blobs.push_bytes(b"second").unwrap();
    let field = blob_field("blob", false).with_metadata(HashMap::from([
        ("ARROW:extension:name".into(), "lance.blob.v2".into()),
        (
            "lance-encoding:blob-inline-size-threshold".into(),
            "0".into(),
        ),
        (
            "lance-encoding:blob-dedicated-size-threshold".into(),
            "1".into(),
        ),
    ]));
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![Field::new("id", DataType::Int32, false), field],
        HashMap::from([(
            lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
            "true".to_string(),
        )]),
    ));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap()
}

fn local_file_uri(scheme: &str, path: &str) -> String {
    let path = path.replace('\\', "/");
    let path_prefix = if path.starts_with('/') { "" } else { "/" };
    format!("{scheme}://{path_prefix}{path}")
}

/// Unit tests mock the clock at the Unix epoch, so every object a test writes
/// looks newer than cleanup's run start and the upload deadline keeps it.
/// Moving the clock a day past real time lets cleanup collect them.
fn clock_past_blob_upload_deadline() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(now + Duration::from_secs(86_400));
}

/// Freezes the write times a [`MockDatasetFixture`] records and moves the clock
/// a day on, past the `_blobs/` upload deadline of every object written so far.
fn age_past_blob_upload_deadline(fixture: &MockDatasetFixture) {
    fixture
        .mock_store
        .policy
        .lock()
        .unwrap()
        .clear_before_policy("record_file_time");
    MockClock::advance_system_time(Duration::from_secs(86_400));
}

fn expire_below(version: u64, delete_unverified: bool) -> CleanupPolicy {
    CleanupPolicy {
        before_version: Some(version),
        delete_unverified,
        error_if_tagged_old_versions: false,
        ..Default::default()
    }
}

use lance_table::io::commit::external_manifest::ExternalManifestStore;
use lance_table::io::commit::{
    ManifestLocation, ManifestNamingScheme, VersionTagResolver, VersionTags,
};

/// `(path, size, identity)` per version.
#[derive(Debug, Default)]
struct IdentifiedStore {
    /// When set, other branches use object storage for their history.
    branch_base: Option<Path>,
    catalog_root: Option<Path>,
    rows: Mutex<HashMap<u64, (String, u64, String)>>,
    next_identity: std::sync::atomic::AtomicU64,
    updates: AtomicUsize,
    /// Whether `list_versions` reports that the store cannot list its records,
    /// so the manifests are listed from the object store.
    is_unlisted: bool,
    /// Model an external store whose staging records are repaired on checkout.
    without_identity: bool,
    /// A version whose first lookup moves its record off the recorded copy, as
    /// finalizing the commit does: the copy is copied to the given canonical
    /// path, the record is repointed and the copy is deleted.
    finalize_on_lookup: Mutex<Option<(u64, Arc<Storage>, Path)>>,
    /// Whether that lookup answers with the record as it was before the move,
    /// as when the version is finalized between the lookup and the read.
    answers_before_finalizing: bool,
}

#[lance_derive::async_trait]
impl VersionTagResolver for IdentifiedStore {
    fn table_identity(&self) -> (String, &[String], &Path) {
        ("test".into(), &[], self.catalog_root.as_ref().unwrap())
    }

    async fn resolve_version_tags(
        &self,
        _: &str,
        _: &Storage,
        _: &StorageRegistry,
        _: Option<&StorageParams>,
        _: &mut VersionTags,
    ) -> Result<Vec<(String, ManifestLocation)>> {
        Ok(vec![])
    }
}

#[lance_derive::async_trait]
impl ExternalManifestStore for IdentifiedStore {
    fn version_tag_resolver(&self) -> Option<&dyn VersionTagResolver> {
        self.catalog_root.as_ref()?;
        Some(self)
    }

    async fn get(&self, _base_uri: &str, version: u64) -> Result<String> {
        self.rows
            .lock()
            .unwrap()
            .get(&version)
            .map(|row| row.0.clone())
            .ok_or_else(|| Error::not_found(format!("@{version}")))
    }

    async fn get_manifest_location(
        &self,
        base_uri: &str,
        version: u64,
    ) -> Result<ManifestLocation> {
        if self
            .branch_base
            .as_ref()
            .is_some_and(|base| base.as_ref() != base_uri)
        {
            return Err(Error::not_found(base_uri.to_string()));
        }
        let finalize = {
            let mut finalize = self.finalize_on_lookup.lock().unwrap();
            finalize
                .as_ref()
                .is_some_and(|(pending, _, _)| *pending == version)
                .then(|| finalize.take())
                .flatten()
        };
        let row = || {
            self.rows
                .lock()
                .unwrap()
                .get(&version)
                .cloned()
                .ok_or_else(|| Error::not_found(format!("@{version}")))
        };
        let before = row()?;
        if let Some((_, storage, canonical)) = finalize {
            let staging = Path::parse(&before.0).unwrap();
            storage.copy(&staging, &canonical).await?;
            self.rows.lock().unwrap().get_mut(&version).unwrap().0 = canonical.to_string();
            storage.delete(&staging).await?;
        }
        let row = if self.answers_before_finalizing {
            before
        } else {
            row()?
        };
        Ok(ManifestLocation {
            version,
            path: Path::parse(&row.0).unwrap(),
            size: Some(row.1),
            naming_scheme: ManifestNamingScheme::V2,
            e_tag: None,
            identity: (!self.without_identity).then_some(row.2),
            last_modified: None,
        })
    }

    async fn get_latest_version(&self, _base_uri: &str) -> Result<Option<(u64, String)>> {
        Ok(self
            .rows
            .lock()
            .unwrap()
            .iter()
            .filter(|(version, _)| !is_detached_version(**version))
            .max_by_key(|(version, _)| **version)
            .map(|(version, row)| (*version, row.0.clone())))
    }

    async fn get_latest_manifest_location(
        &self,
        base_uri: &str,
    ) -> Result<Option<ManifestLocation>> {
        match self.get_latest_version(base_uri).await? {
            Some((version, _)) => self
                .get_manifest_location(base_uri, version)
                .await
                .map(Some),
            None => Ok(None),
        }
    }

    async fn put_if_not_exists(
        &self,
        _base_uri: &str,
        version: u64,
        path: &str,
        size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        let identity = format!(
            "identity-{}",
            self.next_identity
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        );
        let mut rows = self.rows.lock().unwrap();
        if rows.contains_key(&version) {
            return Err(Error::commit_conflict_source(version, "exists".into()));
        }
        rows.insert(version, (path.to_string(), size, identity));
        Ok(())
    }

    async fn put_if_exists(
        &self,
        _base_uri: &str,
        version: u64,
        path: &str,
        size: u64,
        _e_tag: Option<String>,
    ) -> Result<()> {
        let mut rows = self.rows.lock().unwrap();
        let row = rows
            .get_mut(&version)
            .ok_or_else(|| Error::not_found(format!("@{version}")))?;
        self.updates.fetch_add(1, Ordering::Relaxed);
        row.0 = path.to_string();
        row.1 = size;
        Ok(())
    }

    fn supports_predecessor_condition(&self) -> bool {
        !self.without_identity
    }

    async fn get_identity(&self, _base_uri: &str, version: u64) -> Result<Option<String>> {
        if self.without_identity {
            return Ok(None);
        }
        Ok(self
            .rows
            .lock()
            .unwrap()
            .get(&version)
            .map(|row| row.2.clone()))
    }

    async fn list_versions(
        &self,
        base_uri: &str,
        since: Option<u64>,
    ) -> Result<Option<Vec<ManifestLocation>>> {
        if self.is_unlisted
            || self
                .branch_base
                .as_ref()
                .is_some_and(|base| base.as_ref() != base_uri)
        {
            return Ok(None);
        }
        let versions: Vec<u64> = self.rows.lock().unwrap().keys().copied().collect();
        let mut locations = Vec::new();
        for version in versions {
            if since.is_none_or(|since| version > since) {
                locations.push(self.get_manifest_location(base_uri, version).await?);
            }
        }
        Ok(Some(locations))
    }

    async fn forget_version(&self, _base_uri: &str, version: u64, identity: &str) -> Result<()> {
        let mut rows = self.rows.lock().unwrap();
        if rows.get(&version).is_some_and(|row| row.2 == identity) {
            rows.remove(&version);
        }
        Ok(())
    }
}

#[cfg(feature = "metrics")]
pub(super) fn cleanup_counters(
    recorder: &metrics_util::debugging::DebuggingRecorder,
) -> impl Fn(&str, &str) -> u64 {
    let snapshot = recorder.snapshotter().snapshot().into_vec();
    move |name, outcome| {
        snapshot
            .iter()
            .filter_map(|(key, _, _, value)| {
                let key = key.key();
                let label = key
                    .labels()
                    .find(|l| l.key() == "outcome")
                    .map_or("", |l| l.value());
                match value {
                    metrics_util::debugging::DebugValue::Counter(n)
                        if key.name() == name && label == outcome =>
                    {
                        Some(*n)
                    }
                    _ => None,
                }
            })
            .sum()
    }
}

#[cfg(feature = "metrics")]
#[rstest]
#[case::single_node(false, [5, 4])]
#[case::distributed(true, [3, 2])]
#[tokio::test]
async fn cleanup_counts_branch_checkout_only_on_cache_miss(
    #[case] distributed: bool,
    #[case] counts: [u64; 2],
) -> Result<()> {
    let fixture = MockDatasetFixture::try_new()?;
    fixture.create_some_data().await?;
    let mut parent = fixture.open().await?;
    fixture
        .create_branch_and_load(&mut parent, "child", (None, None))
        .await?;
    fixture.overwrite_some_data().await?;
    let dataset = fixture.open().await?;
    let cleanup = dataset.cleanup(CleanupPolicy {
        clean_referenced_branches: true,
        ..expire_below(2, false)
    });
    // Planning inspects the source and child. Only single-node explain opens
    // the two main manifests here. The second checkout hits the cache.
    for expected in counts {
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let _guard = metrics::set_default_local_recorder(&recorder);
        if distributed {
            cleanup
                .plan_distributed(std::num::NonZeroU32::MIN, None)
                .await?;
        } else {
            cleanup.explain().await?;
        }
        assert_eq!(
            cleanup_counters(&recorder)(telemetry::METRIC_MANIFEST_OPENS, ""),
            expected
        );
    }
    Ok(())
}

/// A cleanup run publishes one sample per phase and the counts each phase
/// produced.
#[cfg(feature = "metrics")]
#[test]
fn cleanup_records_phase_metrics() {
    use super::telemetry;
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            MockClock::set_system_time(Duration::ZERO);
            let fixture = MockDatasetFixture::try_new().unwrap();
            fixture.create_some_data().await.unwrap();
            for _ in 0..2 {
                fixture.overwrite_some_data().await.unwrap();
            }
            fixture
                .run_cleanup_with_policy(CleanupPolicy {
                    before_version: Some(3),
                    delete_unverified: true,
                    error_if_tagged_old_versions: false,
                    ..Default::default()
                })
                .await
                .unwrap();
        });
    });

    let recorded: Vec<_> = snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .map(|(composite, _, _, value)| (composite.key().clone(), value))
        .collect();
    let counter = |name: &str| -> u64 {
        recorded
            .iter()
            .filter(|(key, _)| key.name() == name)
            .map(|(_, value)| match value {
                DebugValue::Counter(count) => *count,
                other => panic!("{name} recorded a non-counter value: {other:?}"),
            })
            .sum()
    };

    let phases: Vec<String> = recorded
        .iter()
        .filter(|(key, _)| key.name() == telemetry::METRIC_PHASE_DURATION)
        .filter_map(|(key, value)| match value {
            DebugValue::Histogram(samples) if !samples.is_empty() => key
                .labels()
                .find(|label| label.key() == "phase")
                .map(|label| label.value().to_string()),
            _ => None,
        })
        .collect();
    for phase in [
        "total",
        "branch_discovery",
        "branch_sources",
        "manifest_sweep",
        "delete",
        "step1_payloads",
        "step2_descriptors_and_aux",
        "step3_manifests",
    ] {
        assert!(
            phases.iter().any(|recorded| recorded == phase),
            "missing {phase} phase, recorded {phases:?}"
        );
    }

    assert!(
        counter(telemetry::METRIC_MANIFESTS) > 0,
        "no manifest counts"
    );
    assert!(
        counter(telemetry::METRIC_LISTED_OBJECTS) > 0,
        "no listed objects"
    );
    assert!(counter(telemetry::METRIC_CANDIDATES) > 0, "no candidates");
    assert!(
        counter(telemetry::METRIC_DELETE_REQUESTS) > 0,
        "no delete requests"
    );
    assert!(counter(telemetry::METRIC_DELETE_PATHS) >= counter(telemetry::METRIC_DELETE_REQUESTS));
}
