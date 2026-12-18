// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::{RecordBatch, record_batch};
use bytes::Bytes;
use futures::stream::{self, BoxStream};
use lance_core::Error;
use lance_io::object_store::{ObjectStore, ObjectStoreParams, WrappingObjectStore};
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, RenameCommitHandler,
    write_manifest_file_to_path,
};
use lance_table_runtime::{InsertBuilder, TableBuilder, TableSession, WriteMode, WriteParams};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStoreExt,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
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
    inner: Arc<dyn object_store::ObjectStore>,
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
impl object_store::ObjectStore for DelayStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if !self.put_delay.is_zero() {
            tokio::time::sleep(self.put_delay).await;
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        if !self.list_delay.is_zero() {
            tokio::time::sleep(self.list_delay).await;
        }
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        if !self.copy_delay.is_zero() {
            tokio::time::sleep(self.copy_delay).await;
        }
        self.inner.copy_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct DelayWrapper {
    put_delay: Duration,
    list_delay: Duration,
    copy_delay: Duration,
}

impl WrappingObjectStore for DelayWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        Arc::new(DelayStore {
            inner: original,
            put_delay: self.put_delay,
            list_delay: self.list_delay,
            copy_delay: self.copy_delay,
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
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
    let entries: Vec<_> = store
        .inner
        .list(Some(&versions_prefix))
        .collect::<Vec<_>>()
        .await;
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
                .inner
                .head(&p)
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
            let bytes = store.inner.get(&p).await.unwrap().bytes().await.unwrap();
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
        object_store_wrapper: Some(delay_wrapper),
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
