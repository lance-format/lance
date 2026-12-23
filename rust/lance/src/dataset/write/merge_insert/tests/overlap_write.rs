// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arrow_array::{Int32Array, RecordBatch, StringArray, record_batch};
use bytes::Bytes;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use lance_io::object_store::ObjectStoreParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult,
    StorageBackend,
};
use lance_table::io::commit::{CommitHandler, ConditionalPutCommitHandler, RenameCommitHandler};
use rstest::rstest;

use super::*;

fn kv_batch(rows: &[(i32, &str)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(k, _)| *k).collect();
    let vals: Vec<&str> = rows.iter().map(|(_, v)| *v).collect();
    record_batch!(("id", Int32, ids), ("val", Utf8, vals)).unwrap()
}

fn make_commit_handler(use_rename: bool) -> Arc<dyn CommitHandler> {
    if use_rename {
        Arc::new(RenameCommitHandler)
    } else {
        Arc::new(ConditionalPutCommitHandler)
    }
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        if !self.list_delay.is_zero() {
            tokio::time::sleep(self.list_delay).await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        if !self.list_delay.is_zero() {
            tokio::time::sleep(self.list_delay).await;
        }
        self.inner.list_paginated(prefix, options).await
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

#[derive(Debug)]
struct FailDataPutStore {
    inner: Arc<dyn StorageBackend>,
    fail_data_puts: Arc<AtomicBool>,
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
        if self.fail_data_puts.load(Ordering::Acquire)
            && location.as_ref().contains("/data/")
            && location.as_ref().ends_with(".lance")
        {
            // Sleep slightly so manifest staging can overlap before the barrier fails.
            tokio::time::sleep(Duration::from_millis(15)).await;
            return Err(StorageError::Generic {
                store: "FailDataPutStore",
                source: "injected data-file upload failure".into(),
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
struct FailDataPutWrapper {
    fail_data_puts: Arc<AtomicBool>,
}

impl BackendWrapper for FailDataPutWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(FailDataPutStore {
            inner: original,
            fail_data_puts: self.fail_data_puts.clone(),
        })
    }
}

async fn read_all_kv(dataset: &Dataset) -> Vec<(i32, String)> {
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let vals = batch
            .column_by_name("val")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((ids.value(i), vals.value(i).to_string()));
        }
    }
    rows.sort_by_key(|(k, _)| *k);
    rows
}

async fn verify_all_data_files_present(dataset: &Dataset) {
    let store = &dataset.table_state.object_store;
    for frag in dataset.get_fragments() {
        for file in &frag.metadata().files {
            let path = dataset
                .table_state
                .base
                .clone()
                .join("data")
                .join(file.path.as_str());
            let meta = store.stat(&path).await.unwrap();
            if let Some(expected_size) = file.file_size_bytes.get() {
                assert_eq!(meta.size, expected_size.get());
            }
        }
    }
}

#[rstest]
#[case::conditional_put(false)]
#[case::rename(true)]
#[tokio::test]
async fn overlap_merge_insert_only_happy_path_and_concurrent_conflicts(#[case] use_rename: bool) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let handler = make_commit_handler(use_rename);

    let initial_params = WriteParams {
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };
    let mut dataset = Arc::new(
        InsertBuilder::new(uri)
            .with_params(&initial_params)
            .execute(vec![kv_batch(&[(0, "seed")])])
            .await
            .unwrap(),
    );

    let merge_write_params = WriteParams {
        overlap_data_manifest_write: true,
        ..Default::default()
    };

    // Sequential insert-only merges (mixing existing key 0 and new keys 1..=5).
    for i in 1..=5_i32 {
        let val = format!("seq-{i}");
        let (ds, stats) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::InsertAll)
            .with_params(&merge_write_params)
            .try_build()
            .unwrap()
            .execute_batches(vec![kv_batch(&[(0, "skip-seed"), (i, &val)])])
            .await
            .unwrap();
        assert_eq!(stats.num_inserted_rows, 1);
        assert_eq!(stats.num_updated_rows, 0);
        dataset = ds;
    }

    // Concurrent insert-only merges competing on the same dataset.
    let mut handles = Vec::new();
    for w in 0..6_i32 {
        let base_ds = dataset.clone();
        let wp = merge_write_params.clone();
        handles.push(tokio::spawn(async move {
            let mut ds = base_ds;
            for j in 0..3_i32 {
                let id = 100 + w * 10 + j;
                let val = format!("conc-{w}-{j}");
                let (next_ds, stats) = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
                    .unwrap()
                    .when_matched(WhenMatched::DoNothing)
                    .when_not_matched(WhenNotMatched::InsertAll)
                    .conflict_retries(20)
                    .with_params(&wp)
                    .try_build()
                    .unwrap()
                    .execute_batches(vec![kv_batch(&[(0, "skip-seed"), (id, &val)])])
                    .await
                    .unwrap();
                assert_eq!(stats.num_inserted_rows, 1);
                ds = next_ds;
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let latest = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler)
        .load()
        .await
        .unwrap();
    let rows = read_all_kv(&latest).await;
    assert_eq!(rows.len(), 1 + 5 + 18);
    assert_eq!(rows[0], (0, "seed".to_string()));
    verify_all_data_files_present(&latest).await;
}

#[rstest]
#[case::conditional_put(false)]
#[case::rename(true)]
#[tokio::test]
async fn overlap_merge_upsert_happy_path_and_concurrent_conflicts(#[case] use_rename: bool) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let handler = make_commit_handler(use_rename);

    let initial_params = WriteParams {
        commit_handler: Some(handler.clone()),
        ..Default::default()
    };
    let mut dataset = Arc::new(
        InsertBuilder::new(uri)
            .with_params(&initial_params)
            .execute(vec![kv_batch(&[(1, "v0"), (2, "v0")])])
            .await
            .unwrap(),
    );

    let merge_write_params = WriteParams {
        overlap_data_manifest_write: true,
        ..Default::default()
    };

    // Sequential upserts updating key 1 and inserting keys 3..=6.
    for i in 3..=6_i32 {
        let updated = format!("upd-{i}");
        let inserted = format!("ins-{i}");
        let (ds, stats) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .with_params(&merge_write_params)
            .try_build()
            .unwrap()
            .execute_batches(vec![kv_batch(&[(1, &updated), (i, &inserted)])])
            .await
            .unwrap();
        assert_eq!(stats.num_updated_rows, 1);
        assert_eq!(stats.num_inserted_rows, 1);
        dataset = ds;
    }

    // Concurrent upserts writing disjoint new keys while updating distinct existing keys.
    let mut handles = Vec::new();
    for w in 0..4_i32 {
        let base_ds = dataset.clone();
        let wp = merge_write_params.clone();
        handles.push(tokio::spawn(async move {
            let new_id = 50 + w;
            let val = format!("upsert-conc-{w}");
            let (_, stats) = MergeInsertBuilder::try_new(base_ds, vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .conflict_retries(20)
                .with_params(&wp)
                .try_build()
                .unwrap()
                .execute_batches(vec![kv_batch(&[(new_id, &val)])])
                .await
                .unwrap();
            assert_eq!(stats.num_inserted_rows, 1);
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let latest = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler)
        .load()
        .await
        .unwrap();
    let rows = read_all_kv(&latest).await;
    assert_eq!(rows.len(), 2 + 4 + 4);
    assert_eq!(rows[0], (1, "upd-6".to_string()));
    assert_eq!(rows[1], (2, "v0".to_string()));
    verify_all_data_files_present(&latest).await;
}

#[rstest]
#[case::conditional_put(false)]
#[case::rename(true)]
#[tokio::test]
async fn overlap_merge_never_publishes_on_data_upload_failure(#[case] use_rename: bool) {
    let fail_flag = Arc::new(AtomicBool::new(false));
    let wrapper = Arc::new(FailDataPutWrapper {
        fail_data_puts: fail_flag.clone(),
    });
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![wrapper],
        ..Default::default()
    };
    let handler = make_commit_handler(use_rename);
    let uri = format!(
        "memory://overlap_merge_fail_{}",
        if use_rename { "rename" } else { "condput" }
    );

    let session = Arc::new(crate::session::Session::default());
    let initial_params = WriteParams {
        store_params: Some(store_params.clone()),
        commit_handler: Some(handler.clone()),
        session: Some(session.clone()),
        ..Default::default()
    };
    let dataset = Arc::new(
        InsertBuilder::new(uri.as_str())
            .with_params(&initial_params)
            .execute(vec![kv_batch(&[(1, "seed")])])
            .await
            .unwrap(),
    );
    assert_eq!(dataset.manifest.version, 1);

    let versions_prefix = dataset.table_state.base.clone().join("_versions");
    let mut pre_entries: Vec<Path> = dataset
        .table_state
        .object_store
        .list(Some(versions_prefix.clone()))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    pre_entries.sort();

    // Inject failure into data-file single PUTs and run overlapped merge_insert.
    fail_flag.store(true, Ordering::Release);
    let merge_write_params = WriteParams {
        overlap_data_manifest_write: true,
        ..Default::default()
    };
    let err = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .conflict_retries(0)
        .with_params(&merge_write_params)
        .try_build()
        .unwrap()
        .execute_batches(vec![kv_batch(&[(2, "should-fail")])])
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("injected data-file upload failure"),
        "unexpected error: {err}"
    );

    // Version 2 must never have been published, and no staging manifest may leak
    // (including RenameCommitHandler's `<target>-<uuid>` staging files).
    let reloaded = DatasetBuilder::from_uri(uri.as_str())
        .with_store_params(store_params.clone())
        .with_commit_handler(handler.clone())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(reloaded.manifest.version, 1);
    assert_eq!(read_all_kv(&reloaded).await, vec![(1, "seed".to_string())]);

    let mut post_entries: Vec<Path> = reloaded
        .table_state
        .object_store
        .list(Some(versions_prefix))
        .try_collect::<Vec<ObjectMeta>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .collect();
    post_entries.sort();
    assert_eq!(
        post_entries, pre_entries,
        "found leaked staging or manifest entry under _versions"
    );

    // Clearing the failure allows subsequent overlapped merge_insert to succeed.
    fail_flag.store(false, Ordering::Release);
    let (committed, stats) =
        MergeInsertBuilder::try_new(Arc::new(reloaded), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::DoNothing)
            .when_not_matched(WhenNotMatched::InsertAll)
            .with_params(&merge_write_params)
            .try_build()
            .unwrap()
            .execute_batches(vec![kv_batch(&[(2, "recovered")])])
            .await
            .unwrap();
    assert_eq!(committed.manifest.version, 2);
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(
        read_all_kv(&committed).await,
        vec![(1, "seed".to_string()), (2, "recovered".to_string())]
    );
}

#[rstest]
#[case::conditional_put_insert_only(false, false)]
#[case::rename_insert_only(true, false)]
#[case::conditional_put_upsert(false, true)]
#[case::rename_upsert(true, true)]
#[tokio::test]
async fn overlap_merge_reduces_latency_under_simulated_remote_io(
    #[case] use_rename: bool,
    #[case] is_upsert: bool,
) {
    let wrapper = Arc::new(DelayWrapper {
        put_delay: Duration::from_millis(25),
        list_delay: Duration::from_millis(25),
        copy_delay: Duration::from_millis(5),
    });
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![wrapper],
        ..Default::default()
    };
    let handler = make_commit_handler(use_rename);
    let rounds = 6_i32;

    let run_mode = |overlap: bool| {
        let store_params = store_params.clone();
        let handler = handler.clone();
        async move {
            let uri = format!(
                "memory://overlap_merge_bench_{}_{}_{}",
                if use_rename { "rename" } else { "condput" },
                if is_upsert { "upsert" } else { "insonly" },
                if overlap { "on" } else { "off" }
            );
            let initial_params = WriteParams {
                store_params: Some(store_params),
                commit_handler: Some(handler),
                ..Default::default()
            };
            let mut ds = Arc::new(
                InsertBuilder::new(uri.as_str())
                    .with_params(&initial_params)
                    .execute(vec![kv_batch(&[(0, "seed")])])
                    .await
                    .unwrap(),
            );
            let wp = WriteParams {
                overlap_data_manifest_write: overlap,
                ..Default::default()
            };
            let start = Instant::now();
            for i in 1..=rounds {
                let mut builder = MergeInsertBuilder::try_new(ds, vec!["id".to_string()]).unwrap();
                builder
                    .when_matched(if is_upsert {
                        WhenMatched::UpdateAll
                    } else {
                        WhenMatched::DoNothing
                    })
                    .when_not_matched(WhenNotMatched::InsertAll)
                    .with_params(&wp);
                let batch = if is_upsert {
                    kv_batch(&[(0, &format!("upd-{i}")), (i, &format!("ins-{i}"))])
                } else {
                    kv_batch(&[(i, &format!("ins-{i}"))])
                };
                let (next_ds, stats) = builder
                    .try_build()
                    .unwrap()
                    .execute_batches(vec![batch])
                    .await
                    .unwrap();
                assert_eq!(stats.num_inserted_rows, 1);
                if is_upsert {
                    assert_eq!(stats.num_updated_rows, 1);
                }
                ds = next_ds;
            }
            start.elapsed()
        }
    };

    let serial = run_mode(false).await;
    let overlapped = run_mode(true).await;
    let serial_ms = serial.as_secs_f64() * 1000.0 / f64::from(rounds);
    let overlap_ms = overlapped.as_secs_f64() * 1000.0 / f64::from(rounds);
    assert!(
        overlapped < serial,
        "expected overlapped ({overlap_ms:.2}ms) < serial ({serial_ms:.2}ms)"
    );
}

#[tokio::test]
async fn overlap_merge_execute_uncommitted_stays_synchronous() {
    let wrapper = Arc::new(DelayWrapper {
        put_delay: Duration::from_millis(30),
        list_delay: Duration::ZERO,
        copy_delay: Duration::ZERO,
    });
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![wrapper],
        ..Default::default()
    };
    let session = Arc::new(crate::session::Session::default());
    let uri = "memory://overlap_merge_uncommitted_sync";

    let initial_params = WriteParams {
        store_params: Some(store_params),
        session: Some(session),
        ..Default::default()
    };
    let dataset = Arc::new(
        InsertBuilder::new(uri)
            .with_params(&initial_params)
            .execute(vec![kv_batch(&[(1, "seed")])])
            .await
            .unwrap(),
    );

    let merge_write_params = WriteParams {
        overlap_data_manifest_write: true,
        ..Default::default()
    };
    let uncommitted = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .with_params(&merge_write_params)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![kv_batch(&[(2, "uncommitted")])])
        .await
        .unwrap();
    assert_eq!(uncommitted.stats.num_inserted_rows, 1);

    // Every new data file referenced by the returned Transaction must already be durable
    // on object storage before execute_uncommitted_batches returns.
    let new_fragments = match &uncommitted.transaction.operation {
        lance_table::transaction::Operation::Update { new_fragments, .. } => new_fragments,
        lance_table::transaction::Operation::Append { fragments } => fragments,
        other => panic!("unexpected operation from execute_uncommitted_batches: {other:?}"),
    };
    assert!(!new_fragments.is_empty());
    for frag in new_fragments {
        for file in &frag.files {
            let path = dataset
                .table_state
                .base
                .clone()
                .join("data")
                .join(file.path.as_str());
            let meta = dataset.table_state.object_store.stat(&path).await.unwrap();
            if let Some(expected_size) = file.file_size_bytes.get() {
                assert_eq!(meta.size, expected_size.get());
            }
        }
    }
}
