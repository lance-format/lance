// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arrow_array::{RecordBatch, record_batch};
use bytes::Bytes;
use futures::stream::{self, BoxStream};
use lance_core::Error;
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult,
    StorageBackend,
};
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_table::format::{IndexMetadata, Manifest, Transaction as InlineTransaction, pb};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter, RenameCommitHandler, write_manifest_file_to_path,
};
use lance_table::transaction::{Operation, Transaction};
use lance_table_runtime::{
    CommitBuilder, InsertBuilder, TableBuilder, TableSession, WriteMode, WriteParams,
};
#[cfg(feature = "metrics")]
use metrics_util::debugging::{DebugValue, DebuggingRecorder};
use rstest::rstest;

fn row_batch(val: i32) -> RecordBatch {
    record_batch!(("value", Int32, [val])).unwrap()
}

fn row_stream(val: i32) -> SendableRecordBatchStream {
    let batch = row_batch(val);
    Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter([Ok(batch)]),
    ))
}

#[derive(Debug)]
struct DelayStore {
    inner: Arc<dyn StorageBackend>,
    put_delay: Duration,
    list_delay: Duration,
    copy_delay: Duration,
}

impl Display for DelayStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "DelayStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl StorageBackend for DelayStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        if !self.put_delay.is_zero() {
            tokio::time::sleep(self.put_delay).await;
        }
        self.inner.put_opts(location, payload, opts).await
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
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let delay = self.list_delay;
        let inner = self.inner.clone();
        let prefix = prefix.cloned();
        Box::pin(
            futures::stream::once(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                inner.list(prefix.as_ref())
            })
            .flat_map(|s| s),
        )
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let delay = self.list_delay;
        let inner = self.inner.clone();
        let prefix = prefix.cloned();
        let offset = offset.clone();
        Box::pin(
            futures::stream::once(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                inner.list_with_offset(prefix.as_ref(), &offset)
            })
            .flat_map(|s| s),
        )
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        if !self.list_delay.is_zero() {
            tokio::time::sleep(self.list_delay).await;
        }
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        if !self.list_delay.is_zero() {
            tokio::time::sleep(self.list_delay).await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
        if !self.copy_delay.is_zero() {
            tokio::time::sleep(self.copy_delay).await;
        }
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> StorageResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct DelayWrapper {
    put_delay: Duration,
    list_delay: Duration,
    copy_delay: Duration,
}

impl BackendWrapper for DelayWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(DelayStore {
            inner: original,
            put_delay: self.put_delay,
            list_delay: self.list_delay,
            copy_delay: self.copy_delay,
        })
    }
}

use futures::StreamExt;

#[rstest]
#[tokio::test]
async fn overlap_commit_with_barrier_never_publishes_on_data_failure(
    #[values(false, true)] use_rename: bool,
) {
    let uri = format!(
        "memory://overlap_barrier_fail_{}",
        uuid::Uuid::new_v4().simple()
    );
    let handler: Arc<dyn CommitHandler> = if use_rename {
        Arc::new(RenameCommitHandler)
    } else {
        Arc::new(ConditionalPutCommitHandler)
    };
    let session = Arc::new(TableSession::default());
    let (store, base) =
        ObjectStore::from_uri_and_params(session.store_registry(), &uri, &Default::default())
            .await
            .unwrap();

    let params = WriteParams {
        mode: WriteMode::Create,
        commit_handler: Some(handler.clone()),
        session: Some(session.clone()),
        disable_transaction_file: true,
        ..Default::default()
    };
    let table = InsertBuilder::new(uri.as_str())
        .with_params(&params)
        .execute(vec![row_batch(0)])
        .await
        .unwrap();
    assert_eq!(table.version_id(), 1);

    let mut next_manifest = (*table.manifest()).clone();
    next_manifest.version = 2;
    let naming = table.manifest_location().naming_scheme;

    let err = handler
        .commit_with_barrier(
            &mut next_manifest,
            None,
            &base,
            &store,
            write_manifest_file_to_path,
            naming,
            None,
            "txn-fail-test",
            1,
            Box::pin(async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                Err(Error::io("injected data PUT failure"))
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, CommitError::OtherError(_)));

    let v2_path = naming.manifest_path(&base, 2);
    assert!(
        !store.exists(&v2_path).await.unwrap(),
        "manifest v2 must never be published when durability barrier fails"
    );

    // No stray .tmp manifest files should remain under _versions/.
    let versions_prefix = base.clone().join("_versions");
    let entries: Vec<_> = store.list(Some(versions_prefix)).collect::<Vec<_>>().await;
    for entry in entries {
        let meta = entry.unwrap();
        assert!(
            !meta.location.as_ref().contains(".tmp"),
            "stray staging manifest found: {}",
            meta.location
        );
    }

    // Reopening table must still see intact v1.
    let reopened = TableBuilder::from_uri(&uri)
        .with_commit_handler(handler)
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), 1);
    assert_eq!(reopened.manifest().fragments.len(), 1);
}

#[rstest]
#[tokio::test]
async fn overlap_append_after_pruned_next_version(#[values(false, true)] use_rename: bool) {
    let uri = format!(
        "memory://overlap_pruned_slot_{}",
        uuid::Uuid::new_v4().simple()
    );
    let handler: Arc<dyn CommitHandler> = if use_rename {
        Arc::new(RenameCommitHandler)
    } else {
        Arc::new(ConditionalPutCommitHandler)
    };

    let create_params = WriteParams {
        mode: WriteMode::Create,
        commit_handler: Some(handler.clone()),
        disable_transaction_file: true,
        ..Default::default()
    };
    let v1 = InsertBuilder::new(uri.as_str())
        .with_params(&create_params)
        .execute(vec![row_batch(1)])
        .await
        .unwrap();
    let stale = Arc::new(v1.clone());

    let append_params = WriteParams {
        mode: WriteMode::Append,
        commit_handler: Some(handler.clone()),
        disable_transaction_file: true,
        overlap_data_manifest_write: true,
        ..Default::default()
    };
    let v2 = InsertBuilder::new(Arc::new(v1))
        .with_params(&append_params)
        .execute(vec![row_batch(2)])
        .await
        .unwrap();
    let v2_path = v2.manifest_location().path.clone();
    let v3 = InsertBuilder::new(Arc::new(v2))
        .with_params(&append_params)
        .execute(vec![row_batch(3)])
        .await
        .unwrap();
    assert_eq!(v3.version_id(), 3);

    // Simulate cleanup pruning v2 while keeping v1 and latest v3.
    v3.object_store(None)
        .await
        .unwrap()
        .delete(&v2_path)
        .await
        .unwrap();

    // Stale v1 handle with overlap enabled must still catch up to v3 and commit v4.
    let committed = InsertBuilder::new(stale)
        .with_params(&append_params)
        .execute(vec![row_batch(4)])
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 4);

    let mut latest = committed.clone();
    latest.checkout_latest().await.unwrap();
    assert_eq!(latest.version_id(), 4);
    assert_eq!(latest.manifest().fragments.len(), 4);
}

#[rstest]
#[tokio::test]
async fn overlap_data_manifest_happy_path_and_concurrent_conflicts(
    #[values(false, true)] use_rename: bool,
) {
    let uri = format!(
        "memory://overlap_concurrent_{}",
        uuid::Uuid::new_v4().simple()
    );
    let handler: Arc<dyn CommitHandler> = if use_rename {
        Arc::new(RenameCommitHandler)
    } else {
        Arc::new(ConditionalPutCommitHandler)
    };

    let session = Arc::new(TableSession::default());
    let create_params = WriteParams {
        mode: WriteMode::Create,
        commit_handler: Some(handler.clone()),
        session: Some(session.clone()),
        disable_transaction_file: true,
        ..Default::default()
    };
    let mut table = InsertBuilder::new(uri.as_str())
        .with_params(&create_params)
        .execute_stream(row_stream(0))
        .await
        .unwrap();

    let append_params = WriteParams {
        mode: WriteMode::Append,
        commit_handler: Some(handler.clone()),
        session: Some(session.clone()),
        disable_transaction_file: true,
        overlap_data_manifest_write: true,
        ..Default::default()
    };
    for v in 1..=10 {
        table = InsertBuilder::new(Arc::new(table))
            .with_params(&append_params)
            .execute_stream(row_stream(v))
            .await
            .unwrap();
    }
    assert_eq!(table.version_id(), 11);

    // Verify exact file_size_bytes matches stored object size for every fragment.
    for frag in table.manifest().fragments.iter() {
        for df in &frag.files {
            let p = table
                .refs
                .base()
                .clone()
                .join("data")
                .join(df.path.as_str());
            let meta = table
                .object_store(None)
                .await
                .unwrap()
                .stat(&p)
                .await
                .unwrap();
            assert_eq!(df.file_size_bytes.get().map(u64::from), Some(meta.size));
        }
    }

    // 8 concurrent writers x 4 rows each = 32 concurrent overlapped appends.
    let mut join_set = tokio::task::JoinSet::new();
    for worker in 0..8_i32 {
        let uri = uri.clone();
        let handler = handler.clone();
        let session = session.clone();
        join_set.spawn(async move {
            let mut local = TableBuilder::from_uri(&uri)
                .with_commit_handler(handler.clone())
                .with_session(session.clone())
                .load()
                .await
                .unwrap();
            let params = WriteParams {
                mode: WriteMode::Append,
                commit_handler: Some(handler),
                session: Some(session),
                disable_transaction_file: true,
                overlap_data_manifest_write: true,
                ..Default::default()
            };
            for step in 0..4_i32 {
                let row_val = 100 + worker * 10 + step;
                local = InsertBuilder::new(Arc::new(local))
                    .with_params(&params)
                    .execute_stream(row_stream(row_val))
                    .await
                    .unwrap();
            }
        });
    }
    while let Some(res) = join_set.join_next().await {
        res.unwrap();
    }

    let reopened = TableBuilder::from_uri(&uri)
        .with_commit_handler(handler)
        .with_session(session)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), 43);
    assert_eq!(reopened.manifest().fragments.len(), 43);
    let total_rows: usize = reopened
        .manifest()
        .fragments
        .iter()
        .map(|f| f.physical_rows.unwrap())
        .sum();
    assert_eq!(total_rows, 43);

    // Confirm every committed data file is durable and matches recorded file_size_bytes.
    let store = reopened.object_store(None).await.unwrap();
    for frag in reopened.manifest().fragments.iter() {
        for df in &frag.files {
            let p = reopened
                .refs
                .base()
                .clone()
                .join("data")
                .join(df.path.as_str());
            let bytes = store.read_one_all(&p).await.unwrap();
            assert_eq!(
                df.file_size_bytes.get().map(u64::from),
                Some(bytes.len() as u64)
            );
        }
    }
}

#[rstest]
#[tokio::test]
async fn overlap_reduces_latency_under_simulated_remote_io(
    #[values(false, true)] use_rename: bool,
) {
    let delay_wrapper = Arc::new(DelayWrapper {
        put_delay: Duration::from_millis(25),
        list_delay: Duration::from_millis(25),
        copy_delay: Duration::from_millis(5),
    });
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![delay_wrapper],
        ..Default::default()
    };
    let handler: Arc<dyn CommitHandler> = if use_rename {
        Arc::new(RenameCommitHandler)
    } else {
        Arc::new(ConditionalPutCommitHandler)
    };

    let mut serial_ms = 0.0;
    let mut overlap_ms = 0.0;
    let iters = 6usize;

    for overlap in [false, true] {
        let uri = format!(
            "memory://overlap_lat_{}_{}",
            overlap,
            uuid::Uuid::new_v4().simple()
        );
        let create_params = WriteParams {
            mode: WriteMode::Create,
            commit_handler: Some(handler.clone()),
            store_params: Some(store_params.clone()),
            disable_transaction_file: true,
            ..Default::default()
        };
        let mut table = InsertBuilder::new(uri.as_str())
            .with_params(&create_params)
            .execute_stream(row_stream(0))
            .await
            .unwrap();

        let append_params = WriteParams {
            mode: WriteMode::Append,
            commit_handler: Some(handler.clone()),
            store_params: Some(store_params.clone()),
            disable_transaction_file: true,
            overlap_data_manifest_write: overlap,
            ..Default::default()
        };
        let t0 = Instant::now();
        for i in 1..=iters {
            table = InsertBuilder::new(Arc::new(table))
                .with_params(&append_params)
                .execute_stream(row_stream(i as i32))
                .await
                .unwrap();
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        if overlap {
            overlap_ms = avg_ms;
        } else {
            serial_ms = avg_ms;
        }
    }

    // With 25ms PUT + 25ms LIST + 5ms rename/copy:
    // - ConditionalPutCommitHandler: serial ~75ms (PUT data + LIST + PUT manifest) -> overlap ~50ms (max(PUT, LIST) + PUT manifest).
    // - RenameCommitHandler: serial ~80ms (PUT data + LIST + PUT tmp + rename) -> overlap ~55ms (max(PUT data, LIST + PUT tmp) + rename).
    assert!(
        overlap_ms < serial_ms * 0.85,
        "expected overlap ({overlap_ms:.2}ms) to be significantly faster than serial ({serial_ms:.2}ms) for use_rename={use_rename}"
    );
}

#[derive(Debug)]
struct ControlledDataPutStore {
    inner: Arc<dyn StorageBackend>,
    data_put_delay: Duration,
    fail_data_put: Arc<AtomicBool>,
}

impl Display for ControlledDataPutStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "ControlledDataPutStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl StorageBackend for ControlledDataPutStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        if location.as_ref().contains("/data/") {
            if !self.data_put_delay.is_zero() {
                tokio::time::sleep(self.data_put_delay).await;
            }
            if self.fail_data_put.load(Ordering::Acquire) {
                return Err(StorageError::Generic {
                    store: "controlled_test",
                    source: "injected deferred data PUT failure".into(),
                });
            }
        }
        self.inner.put_opts(location, payload, opts).await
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
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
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

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> StorageResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct ControlledDataPutWrapper {
    data_put_delay: Duration,
    fail_data_put: Arc<AtomicBool>,
}

impl BackendWrapper for ControlledDataPutWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(ControlledDataPutStore {
            inner: original,
            data_put_delay: self.data_put_delay,
            fail_data_put: self.fail_data_put.clone(),
        })
    }
}

/// Custom CommitHandler whose first `commit_with_barrier` call simulates an
/// occupied target version by writing a competing manifest and returning
/// `CommitConflict` WITHOUT polling `durability_barrier`.
#[derive(Debug)]
struct ConflictOnceWithoutPollingBarrierHandler {
    inner: ConditionalPutCommitHandler,
    attempts: AtomicUsize,
    competing_manifest: Mutex<Option<Manifest>>,
}

#[async_trait::async_trait]
impl CommitHandler for ConflictOnceWithoutPollingBarrierHandler {
    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        object_store: &ObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<InlineTransaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.inner
            .commit(
                manifest,
                indices,
                base_path,
                object_store,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_with_barrier(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        object_store: &ObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<InlineTransaction>,
        transaction_uuid: &str,
        read_version: u64,
        durability_barrier: futures::future::BoxFuture<'static, lance_core::Result<()>>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if self.attempts.fetch_add(1, Ordering::AcqRel) == 0 {
            // Drop the barrier without polling it, publish a competing commit
            // at the target version so verification sees another writer won,
            // and return CommitConflict.
            drop(durability_barrier);
            let competing = self.competing_manifest.lock().unwrap().take();
            if let Some(mut competing) = competing {
                let competing_txn =
                    Transaction::new(read_version, Operation::Append { fragments: vec![] }, None);
                let pb_txn = pb::Transaction::try_from(&competing_txn).unwrap();
                let _ = self
                    .inner
                    .commit(
                        &mut competing,
                        None,
                        base_path,
                        object_store,
                        manifest_writer,
                        naming_scheme,
                        Some(pb_txn.into()),
                    )
                    .await?;
            }
            return Err(CommitError::CommitConflict);
        }

        self.inner
            .commit_with_barrier(
                manifest,
                indices,
                base_path,
                object_store,
                manifest_writer,
                naming_scheme,
                transaction,
                transaction_uuid,
                read_version,
                durability_barrier,
            )
            .await
    }
}

#[rstest]
#[tokio::test]
async fn overlap_retry_preserves_durability_barrier_when_first_attempt_conflicts_without_polling(
    #[values(true, false)] fail_data_put: bool,
) {
    let uri = format!(
        "memory://overlap_retry_barrier_{fail_data_put}_{}",
        uuid::Uuid::new_v4().simple()
    );
    let session = Arc::new(TableSession::default());
    let fail_flag = Arc::new(AtomicBool::new(false));
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![Arc::new(ControlledDataPutWrapper {
            data_put_delay: Duration::from_millis(30),
            fail_data_put: fail_flag.clone(),
        })],
        ..Default::default()
    };

    let create_params = WriteParams {
        mode: WriteMode::Create,
        commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
        session: Some(session.clone()),
        store_params: Some(store_params.clone()),
        disable_transaction_file: true,
        ..Default::default()
    };
    let v1 = InsertBuilder::new(uri.as_str())
        .with_params(&create_params)
        .execute(vec![row_batch(1)])
        .await
        .unwrap();
    assert_eq!(v1.version_id(), 1);

    let mut competing_v2 = (*v1.manifest()).clone();
    competing_v2.version = 2;
    let handler = Arc::new(ConflictOnceWithoutPollingBarrierHandler {
        inner: ConditionalPutCommitHandler,
        attempts: AtomicUsize::new(0),
        competing_manifest: Mutex::new(Some(competing_v2)),
    });

    // Enable injected failure (or delayed success) for the overlapped append's data PUT.
    fail_flag.store(fail_data_put, Ordering::Release);
    let append_params = WriteParams {
        mode: WriteMode::Append,
        commit_handler: Some(handler.clone()),
        session: Some(session.clone()),
        store_params: Some(store_params.clone()),
        disable_transaction_file: true,
        overlap_data_manifest_write: true,
        ..Default::default()
    };

    let v1_check = v1.clone();
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let res = InsertBuilder::new(Arc::new(v1))
        .with_params(&append_params)
        .execute_stream(row_stream(2))
        .await;

    assert_eq!(
        handler.attempts.load(Ordering::Acquire),
        2,
        "expected first attempt conflict without polling followed by retry attempt"
    );

    #[cfg(feature = "metrics")]
    {
        let samples: Vec<_> = recorder
            .snapshotter()
            .snapshot()
            .into_vec()
            .into_iter()
            .filter(|(key, _, _, _)| key.key().name() == "lance_manifest_commit_retries")
            .collect();
        let [(key, _, _, DebugValue::Histogram(values))] = samples.as_slice() else {
            panic!("expected one manifest retry histogram, got {samples:?}");
        };
        let (outcome, retries) = if fail_data_put {
            ("error", 0.0)
        } else {
            ("success", 1.0)
        };
        assert_eq!(
            *key.key(),
            metrics::Key::from_parts("lance_manifest_commit_retries", &[("outcome", outcome)])
        );
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].into_inner(), retries);
    }
    if fail_data_put {
        assert!(
            res.is_err(),
            "retry attempt must still enforce the failed durability barrier and reject commit"
        );
        let mut latest = v1_check;
        latest.checkout_latest().await.unwrap();
        assert_eq!(
            latest.version_id(),
            2,
            "v3 must never be published when deferred data PUT failed"
        );
    } else {
        let committed = res.expect("retry attempt must succeed once delayed data PUT completes");
        assert_eq!(committed.version_id(), 3);
        let store = committed.object_store(None).await.unwrap();
        for frag in committed.manifest().fragments.iter() {
            for df in &frag.files {
                let p = committed
                    .refs
                    .base()
                    .clone()
                    .join("data")
                    .join(df.path.as_str());
                let meta = store.stat(&p).await.unwrap();
                assert_eq!(df.file_size_bytes.get().map(u64::from), Some(meta.size));
            }
        }
    }
}

#[tokio::test]
async fn overlap_input_stream_unrelated_write_is_not_captured() {
    let session = Arc::new(TableSession::default());
    let uri_a = format!("memory://overlap_outer_a_{}", uuid::Uuid::new_v4().simple());
    let uri_b = format!("memory://overlap_inner_b_{}", uuid::Uuid::new_v4().simple());
    let handler: Arc<dyn CommitHandler> = Arc::new(ConditionalPutCommitHandler);

    // Give table_b a noticeable PUT delay so any accidental deferral into
    // table_a's collector would leave table_b's data file absent right after
    // execute_uncommitted returns.
    let delay_b = ObjectStoreParams {
        backend_wrappers: vec![Arc::new(DelayWrapper {
            put_delay: Duration::from_millis(60),
            list_delay: Duration::ZERO,
            copy_delay: Duration::ZERO,
        })],
        ..Default::default()
    };

    let table_a = InsertBuilder::new(uri_a.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Create,
            commit_handler: Some(handler.clone()),
            session: Some(session.clone()),
            disable_transaction_file: true,
            ..Default::default()
        })
        .execute(vec![row_batch(1)])
        .await
        .unwrap();

    let table_b = InsertBuilder::new(uri_b.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Create,
            commit_handler: Some(handler.clone()),
            session: Some(session.clone()),
            store_params: Some(delay_b.clone()),
            disable_transaction_file: true,
            ..Default::default()
        })
        .execute(vec![row_batch(10)])
        .await
        .unwrap();

    let table_b_arc = Arc::new(table_b);
    let table_b_for_stream = table_b_arc.clone();
    let handler_for_stream = handler.clone();
    let session_for_stream = session.clone();
    let delay_b_for_stream = delay_b.clone();

    let outer_batch = row_batch(2);
    let outer_schema = outer_batch.schema();
    let custom_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        outer_schema,
        stream::once(async move {
            // Perform an unrelated non-overlapped write on table_b from within
            // table_a's input stream on the same Tokio task.
            let inner_txn = InsertBuilder::new(table_b_for_stream.clone())
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    commit_handler: Some(handler_for_stream),
                    session: Some(session_for_stream),
                    store_params: Some(delay_b_for_stream),
                    disable_transaction_file: true,
                    overlap_data_manifest_write: false,
                    ..Default::default()
                })
                .execute_uncommitted(vec![row_batch(20)])
                .await
                .unwrap();

            // Every data file written by table_b MUST already be durable before
            // execute_uncommitted returns, and committing it on a separate task
            // must observe durable objects immediately.
            let Operation::Append { fragments } = &inner_txn.operation else {
                panic!("expected Append operation");
            };
            let store_b = table_b_for_stream.object_store(None).await.unwrap();
            for frag in fragments {
                for df in &frag.files {
                    let p = table_b_for_stream
                        .refs
                        .base()
                        .clone()
                        .join("data")
                        .join(df.path.as_str());
                    let meta = store_b
                        .stat(&p)
                        .await
                        .expect("unrelated table_b data file must already be durable");
                    assert_eq!(df.file_size_bytes.get().map(u64::from), Some(meta.size));
                }
            }

            let committed_b = tokio::spawn(async move {
                CommitBuilder::new(table_b_for_stream)
                    .execute(inner_txn)
                    .await
                    .unwrap()
            })
            .await
            .unwrap();
            assert_eq!(committed_b.version_id(), 2);

            Ok(outer_batch)
        }),
    ));

    let committed_a = InsertBuilder::new(Arc::new(table_a))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            commit_handler: Some(handler),
            session: Some(session),
            disable_transaction_file: true,
            overlap_data_manifest_write: true,
            ..Default::default()
        })
        .execute_stream(custom_stream)
        .await
        .unwrap();
    assert_eq!(committed_a.version_id(), 2);
}

#[derive(Debug)]
struct FailDataPutStore {
    inner: Arc<dyn StorageBackend>,
}

impl Display for FailDataPutStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailDataPutStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl StorageBackend for FailDataPutStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        if location.as_ref().contains("/data/") && location.as_ref().ends_with(".lance") {
            tokio::time::sleep(Duration::from_millis(15)).await;
            return Err(StorageError::Generic {
                store: "FailDataPutStore",
                source: "injected detached/create data upload failure".into(),
            });
        }
        self.inner.put_opts(location, payload, opts).await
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
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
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

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> StorageResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct FailDataPutWrapper;

impl BackendWrapper for FailDataPutWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(FailDataPutStore { inner: original })
    }
}

#[tokio::test]
async fn overlap_commit_builder_detached_and_create_enforce_pending_uploads() {
    use futures::TryStreamExt;
    use lance_io::object_writer::{ObjectWriter, PendingSinglePutCollector};
    use tokio::io::AsyncWriteExt;

    let session = Arc::new(TableSession::default());
    let fail_store_params = ObjectStoreParams {
        backend_wrappers: vec![Arc::new(FailDataPutWrapper)],
        ..Default::default()
    };

    // 1. New-dataset commit path (`CommitDestination::Uri`) must await pending uploads before publishing.
    let create_uri = format!(
        "memory://overlap_create_barrier_{}",
        uuid::Uuid::new_v4().simple()
    );
    let (fail_store, create_base) =
        ObjectStore::from_uri_and_params(session.store_registry(), &create_uri, &fail_store_params)
            .await
            .unwrap();
    let collector = PendingSinglePutCollector::new();
    let mut writer = ObjectWriter::new(
        &fail_store,
        &create_base.clone().join("data").join("test.lance"),
    )
    .await
    .unwrap()
    .with_pending_single_put_collector(collector.clone());
    writer.write_all(b"payload").await.unwrap();
    writer.shutdown().await.unwrap();

    let batch = row_batch(1);
    let schema = lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap();
    let create_txn = Transaction::new(
        0,
        Operation::Overwrite {
            fragments: Vec::new(),
            schema,
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );
    let err = CommitBuilder::new(create_uri.as_str())
        .with_store_params(fail_store_params.clone())
        .with_session(session.clone())
        .with_pending_data_uploads(Some(collector))
        .execute(create_txn)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("injected detached/create data upload failure"),
        "unexpected error: {err}"
    );
    let versions_prefix = create_base.clone().join("_versions");
    let entries: Vec<ObjectMeta> = fail_store
        .list(Some(versions_prefix))
        .try_collect()
        .await
        .unwrap();
    assert!(
        entries.is_empty(),
        "new-dataset commit leaked manifests despite failed pending upload: {entries:?}"
    );

    // 2. Detached V2 commit path must also await pending uploads before publishing.
    let detached_uri = format!(
        "memory://overlap_detached_barrier_{}",
        uuid::Uuid::new_v4().simple()
    );
    let table = InsertBuilder::new(detached_uri.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Create,
            enable_v2_manifest_paths: true,
            session: Some(session.clone()),
            ..Default::default()
        })
        .execute(vec![row_batch(0)])
        .await
        .unwrap();
    let table_store = table.object_store(None).await.unwrap();
    let detached_versions = table.refs.base().clone().join("_versions");
    let mut pre_entries: Vec<Path> = table_store
        .list(Some(detached_versions.clone()))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    pre_entries.sort();

    let (detached_fail_store, detached_base) = ObjectStore::from_uri_and_params(
        session.store_registry(),
        &detached_uri,
        &fail_store_params,
    )
    .await
    .unwrap();
    let collector = PendingSinglePutCollector::new();
    let mut writer = ObjectWriter::new(
        &detached_fail_store,
        &detached_base.clone().join("data").join("detached.lance"),
    )
    .await
    .unwrap()
    .with_pending_single_put_collector(collector.clone());
    writer.write_all(b"payload").await.unwrap();
    writer.shutdown().await.unwrap();

    let detached_txn = Transaction::new(
        table.version_id(),
        Operation::Append {
            fragments: Vec::new(),
        },
        None,
    );
    let err = CommitBuilder::new(Arc::new(table))
        .with_detached(true)
        .with_pending_data_uploads(Some(collector))
        .execute(detached_txn)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("injected detached/create data upload failure"),
        "unexpected error: {err}"
    );
    let mut post_entries: Vec<Path> = table_store
        .list(Some(detached_versions))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    post_entries.sort();
    assert_eq!(
        post_entries, pre_entries,
        "detached commit published or leaked manifests despite failed pending upload"
    );
}

#[derive(Debug)]
struct FailingCompleteProgress;

#[async_trait::async_trait]
impl lance_table_runtime::write::progress::WriteFragmentProgress for FailingCompleteProgress {
    async fn begin(&self, _fragment: &lance_table::format::Fragment) -> lance_core::Result<()> {
        Ok(())
    }

    async fn complete(&self, _fragment: &lance_table::format::Fragment) -> lance_core::Result<()> {
        Err(Error::internal("injected progress complete failure"))
    }
}

#[tokio::test]
async fn overlap_write_fragments_drains_pending_put_before_cleanup_on_progress_error() {
    use futures::TryStreamExt;

    let session = Arc::new(TableSession::default());
    let wrapper = Arc::new(DelayWrapper {
        put_delay: Duration::from_millis(50),
        list_delay: Duration::ZERO,
        copy_delay: Duration::ZERO,
    });
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![wrapper],
        ..Default::default()
    };
    let uri = format!(
        "memory://overlap_progress_cleanup_{}",
        uuid::Uuid::new_v4().simple()
    );
    let table = InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Create,
            store_params: Some(store_params),
            session: Some(session),
            ..Default::default()
        })
        .execute(vec![row_batch(1)])
        .await
        .unwrap();

    let store = table.object_store(None).await.unwrap();
    let data_prefix = table.refs.base().clone().join("data");
    let mut pre_data_files: Vec<Path> = store
        .list(Some(data_prefix.clone()))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    pre_data_files.sort();
    assert_eq!(pre_data_files.len(), 1);

    let err = InsertBuilder::new(Arc::new(table))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            overlap_data_manifest_write: true,
            progress: Arc::new(FailingCompleteProgress),
            ..Default::default()
        })
        .execute(vec![row_batch(2)])
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("injected progress complete failure"),
        "unexpected error: {err}"
    );

    // Wait longer than `put_delay` to ensure no deferred upload lands after cleanup.
    tokio::time::sleep(Duration::from_millis(80)).await;
    let mut post_data_files: Vec<Path> = store
        .list(Some(data_prefix))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    post_data_files.sort();
    assert_eq!(
        post_data_files, pre_data_files,
        "deferred single-PUT upload left an orphaned data file after progress.complete failure"
    );
}
