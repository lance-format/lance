// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{
    ArrayRef, BinaryArray, Float64Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
    cast::AsArray, types::Int64Type,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_io::object_store::{ObjectStoreParams, uri_to_url};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as OSError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as ObjPath,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend, UploadPart,
};
use lance_table::feature_flags::Feature;
use lance_table::format::{BasePath, Fragment, ROW_ID_FIELD_ID};
use lance_table::io::deletion::write_deletion_file;
use rstest::rstest;
use tokio::sync::Notify;

use super::binary_copy::preflight::prepare_binary_copy_with_policy;
use super::binary_copy::rewrite_files_binary_copy;
use super::budget::ConstrainedCompactionPolicy;
use super::execution::{
    CompactionMetrics, RewriteResult, rechunk_row_lineage, rechunk_row_lineage_with_policy,
    rewrite_files_with_policy,
};
use super::io_pool::CompactionIoPool;
use super::{CompactionHooks, CompactionMode, CompactionOptions, TaskData, commit_compaction};
use crate::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, RowVersionKind,
    SPILL_ROW_LINEAGE_CONFIG_KEY, load_row_id_sequence, load_row_version_sequence,
    place_row_lineage,
};
use crate::session::TableSession;
use crate::{InsertBuilder, Table, TableBuilder, WriteMode, WriteParams};

#[derive(Debug, Default)]
struct ProbeCounters {
    in_flight_gets: AtomicUsize,
    peak_in_flight_gets: AtomicUsize,
    total_gets: AtomicUsize,
    in_flight_puts: AtomicUsize,
    peak_in_flight_puts: AtomicUsize,
    put_calls: AtomicUsize,
    puts_completed: AtomicUsize,
    puts_completed_notify: Notify,
    barrier_gets_target: AtomicUsize,
    barrier_gets_entered: AtomicUsize,
    barrier_gets_notify: Notify,
    barrier_puts_target: AtomicUsize,
    barrier_puts_entered: AtomicUsize,
    barrier_puts_notify: Notify,
    fail_put_on_call: AtomicUsize,
    fail_put_after_completed: AtomicUsize,
}

impl ProbeCounters {
    fn reset_counts(&self) {
        self.in_flight_gets.store(0, Ordering::SeqCst);
        self.peak_in_flight_gets.store(0, Ordering::SeqCst);
        self.total_gets.store(0, Ordering::SeqCst);
        self.in_flight_puts.store(0, Ordering::SeqCst);
        self.peak_in_flight_puts.store(0, Ordering::SeqCst);
        self.put_calls.store(0, Ordering::SeqCst);
        self.puts_completed.store(0, Ordering::SeqCst);
        self.barrier_gets_entered.store(0, Ordering::SeqCst);
        self.barrier_puts_entered.store(0, Ordering::SeqCst);
        self.fail_put_on_call.store(0, Ordering::SeqCst);
        self.fail_put_after_completed.store(0, Ordering::SeqCst);
    }

    fn arm_get_barrier(&self, target: usize) {
        self.barrier_gets_entered.store(0, Ordering::SeqCst);
        self.barrier_gets_target.store(target, Ordering::SeqCst);
    }

    fn arm_put_barrier(&self, target: usize) {
        self.barrier_puts_entered.store(0, Ordering::SeqCst);
        self.barrier_puts_target.store(target, Ordering::SeqCst);
    }

    fn arm_fail_put(&self, call_num_1_based: usize, wait_for_completed: usize) {
        self.fail_put_after_completed
            .store(wait_for_completed, Ordering::SeqCst);
        self.fail_put_on_call
            .store(call_num_1_based, Ordering::SeqCst);
    }

    fn record_put_completed(&self) {
        self.puts_completed.fetch_add(1, Ordering::SeqCst);
        self.puts_completed_notify.notify_waiters();
    }

    async fn wait_for_completed_puts(&self, target: usize) {
        while self.puts_completed.load(Ordering::SeqCst) < target {
            let notified = self.puts_completed_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.puts_completed.load(Ordering::SeqCst) >= target {
                return;
            }
            if tokio::time::timeout(Duration::from_secs(2), notified)
                .await
                .is_err()
            {
                return;
            }
        }
    }

    fn record_max(slot: &AtomicUsize, value: usize) {
        slot.fetch_max(value, Ordering::SeqCst);
    }

    async fn wait_get_barrier(&self) {
        let target = self.barrier_gets_target.load(Ordering::SeqCst);
        if target == 0 {
            return;
        }
        let entered = self.barrier_gets_entered.fetch_add(1, Ordering::SeqCst) + 1;
        if entered >= target {
            self.barrier_gets_notify.notify_waiters();
            return;
        }
        let notified = self.barrier_gets_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.barrier_gets_entered.load(Ordering::SeqCst) >= target {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_secs(2), notified).await;
    }

    async fn wait_put_barrier(&self) {
        let target = self.barrier_puts_target.load(Ordering::SeqCst);
        if target == 0 {
            return;
        }
        let entered = self.barrier_puts_entered.fetch_add(1, Ordering::SeqCst) + 1;
        if entered >= target {
            self.barrier_puts_notify.notify_waiters();
            return;
        }
        let notified = self.barrier_puts_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.barrier_puts_entered.load(Ordering::SeqCst) >= target {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_secs(2), notified).await;
    }
}

struct InFlightGuard<'a>(&'a AtomicUsize);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct OwnedInFlightGuard(Arc<ProbeCounters>, bool);

impl Drop for OwnedInFlightGuard {
    fn drop(&mut self) {
        if self.1 {
            self.0.in_flight_puts.fetch_sub(1, Ordering::SeqCst);
        } else {
            self.0.in_flight_gets.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[derive(Debug)]
struct TrackedUpload {
    inner: Box<dyn MultipartUpload>,
    counters: Arc<ProbeCounters>,
    _guard: Option<OwnedInFlightGuard>,
}

#[lance_derive::async_trait]
impl MultipartUpload for TrackedUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.inner.put_part(data)
    }

    async fn complete(&mut self) -> OSResult<PutResult> {
        let res = self.inner.complete().await;
        if res.is_ok() {
            self.counters.record_put_completed();
        }
        self._guard.take();
        res
    }

    async fn abort(&mut self) -> OSResult<()> {
        let res = self.inner.abort().await;
        self._guard.take();
        res
    }
}

#[derive(Debug)]
struct ProbeStore {
    inner: Arc<dyn StorageBackend>,
    counters: Arc<ProbeCounters>,
}

impl fmt::Display for ProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ProbeStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for ProbeStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        let call_num = self.counters.put_calls.fetch_add(1, Ordering::SeqCst) + 1;
        let cur = self.counters.in_flight_puts.fetch_add(1, Ordering::SeqCst) + 1;
        ProbeCounters::record_max(&self.counters.peak_in_flight_puts, cur);
        let _guard = InFlightGuard(&self.counters.in_flight_puts);
        self.counters.wait_put_barrier().await;
        let fail_on = self.counters.fail_put_on_call.load(Ordering::SeqCst);
        if fail_on > 0 && call_num == fail_on {
            let wait_completed = self
                .counters
                .fail_put_after_completed
                .load(Ordering::SeqCst);
            if wait_completed > 0 {
                self.counters.wait_for_completed_puts(wait_completed).await;
            }
            return Err(OSError::Generic {
                store: "ProbeStore",
                source: Box::new(std::io::Error::other("injected put failure")),
            });
        }
        let res = self.inner.put_opts(location, payload, opts).await;
        if res.is_ok() {
            self.counters.record_put_completed();
        }
        res
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        let call_num = self.counters.put_calls.fetch_add(1, Ordering::SeqCst) + 1;
        let cur = self.counters.in_flight_puts.fetch_add(1, Ordering::SeqCst) + 1;
        ProbeCounters::record_max(&self.counters.peak_in_flight_puts, cur);
        let guard = OwnedInFlightGuard(self.counters.clone(), true);
        self.counters.wait_put_barrier().await;
        let fail_on = self.counters.fail_put_on_call.load(Ordering::SeqCst);
        if fail_on > 0 && call_num == fail_on {
            let wait_completed = self
                .counters
                .fail_put_after_completed
                .load(Ordering::SeqCst);
            if wait_completed > 0 {
                self.counters.wait_for_completed_puts(wait_completed).await;
            }
            return Err(OSError::Generic {
                store: "ProbeStore",
                source: Box::new(std::io::Error::other("injected put failure")),
            });
        }
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(TrackedUpload {
            inner,
            counters: self.counters.clone(),
            _guard: Some(guard),
        }))
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        if !options.head {
            self.counters.total_gets.fetch_add(1, Ordering::SeqCst);
            let cur = self.counters.in_flight_gets.fetch_add(1, Ordering::SeqCst) + 1;
            ProbeCounters::record_max(&self.counters.peak_in_flight_gets, cur);
            let _guard = InFlightGuard(&self.counters.in_flight_gets);
            self.counters.wait_get_barrier().await;
            return self.inner.get_opts(location, options).await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &ObjPath, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.counters.total_gets.fetch_add(1, Ordering::SeqCst);
        let cur = self.counters.in_flight_gets.fetch_add(1, Ordering::SeqCst) + 1;
        ProbeCounters::record_max(&self.counters.peak_in_flight_gets, cur);
        let _guard = InFlightGuard(&self.counters.in_flight_gets);
        self.counters.wait_get_barrier().await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, opts: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &ObjPath, to: &ObjPath, opts: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct ProbeWrapper(Arc<ProbeCounters>);

impl BackendWrapper for ProbeWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(ProbeStore {
            inner: original,
            counters: self.0.clone(),
        })
    }
}

fn file_object_store_uri(dir: &str) -> String {
    uri_to_url(dir)
        .unwrap()
        .as_str()
        .replacen("file:", "file-object-store:", 1)
}

fn make_four_col_batch(start_id: i64, rows: usize, payload_bytes: usize) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("score", DataType::Float64, false),
        ArrowField::new("tag", DataType::Utf8, false),
        ArrowField::new("payload", DataType::Binary, false),
    ]));
    let ids: Vec<i64> = (start_id..start_id + rows as i64).collect();
    let scores: Vec<f64> = ids.iter().map(|&id| id as f64 * 0.5).collect();
    let tags: Vec<String> = ids.iter().map(|&id| format!("row-{id}")).collect();
    let payloads: Vec<Vec<u8>> = ids
        .iter()
        .map(|&id| {
            let mut buf = vec![0u8; payload_bytes];
            for (idx, byte) in buf.iter_mut().enumerate() {
                *byte = ((id as usize).wrapping_mul(17).wrapping_add(idx)) as u8;
            }
            buf
        })
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids)) as ArrayRef,
            Arc::new(Float64Array::from(scores)),
            Arc::new(StringArray::from(tags)),
            Arc::new(BinaryArray::from(refs)),
        ],
    )
    .unwrap()
}

async fn write_fragments(
    uri: &str,
    num_fragments: usize,
    rows_per_fragment: usize,
    payload_bytes: usize,
    version: LanceFileVersion,
    enable_stable_row_ids: bool,
) -> Table {
    let mut table = None;
    for idx in 0..num_fragments {
        let batch = make_four_col_batch(
            (idx * rows_per_fragment) as i64,
            rows_per_fragment,
            payload_bytes,
        );
        let params = WriteParams {
            mode: if idx == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            data_storage_version: Some(version),
            enable_stable_row_ids,
            ..Default::default()
        };
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        table = Some(
            InsertBuilder::new(uri)
                .with_params(&params)
                .execute_stream(reader)
                .await
                .unwrap(),
        );
    }
    table.unwrap()
}

async fn read_ids_and_payloads(table: &Table) -> Vec<(i64, Vec<u8>)> {
    let mut rows = Vec::new();
    for fragment in table.get_fragments() {
        let reader = fragment
            .open(table.schema(), Default::default())
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = reader
            .read_all(1024)
            .await
            .unwrap()
            .buffered(1)
            .try_collect()
            .await
            .unwrap();
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int64Type>();
            let payloads = batch["payload"].as_binary::<i32>();
            for i in 0..batch.num_rows() {
                rows.push((ids.value(i), payloads.value(i).to_vec()));
            }
        }
    }
    rows
}

async fn open_with_probe(uri: &str, io_parallelism: usize, counters: Arc<ProbeCounters>) -> Table {
    let store_params = ObjectStoreParams {
        block_size: Some(64),
        io_parallelism: Some(io_parallelism),
        backend_wrappers: vec![Arc::new(ProbeWrapper(counters))],
        ..Default::default()
    };
    TableBuilder::from_uri(uri)
        .with_session(Arc::new(TableSession::default()))
        .with_store_params(store_params)
        .load()
        .await
        .unwrap()
}

fn constrained_policy(io_buffer_bytes: u64) -> ConstrainedCompactionPolicy {
    ConstrainedCompactionPolicy {
        max_concurrent_tasks: 1,
        io_buffer_bytes,
        batch_size_bytes: 2 * 1024 * 1024,
        writer_data_cache_bytes: 4 * 1024 * 1024,
        fragment_readahead: 1,
        decode_concurrency: 1,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_binary_copy_preflight_overlaps_and_cancels_early() {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(dir.as_str());
    let base_table = write_fragments(&uri, 12, 16, 128, LanceFileVersion::V2_2, false).await;

    // Subcase A: all eligible ranged files overlap during preflight.
    let counters = Arc::new(ProbeCounters::default());
    let table = open_with_probe(&uri, 4, counters.clone()).await;
    counters.reset_counts();
    counters.arm_get_barrier(2);
    let options = CompactionOptions {
        compaction_mode: Some(CompactionMode::TryBinaryCopy),
        ..Default::default()
    };
    let prepared = prepare_binary_copy_with_policy(
        &table,
        &options,
        table.fragments().as_slice(),
        usize::MAX,
        None,
    )
    .await;
    assert!(prepared.is_some());
    let peak = counters.peak_in_flight_gets.load(Ordering::SeqCst);
    assert!(
        (2..=4).contains(&peak),
        "expected preflight peak in 2..=4, got {peak}"
    );

    // Subcase B: metadata fail-fast issues zero data-file GETs when the last
    // fragment carries a deletion file under TryBinaryCopy.
    let mut fragments_with_del = table.fragments().as_ref().clone();
    let last = fragments_with_del.last_mut().unwrap();
    let store = table.object_store(None).await.unwrap();
    last.deletion_file = write_deletion_file(
        &table.state.base,
        last.id,
        table.manifest.version,
        &DeletionVector::from_iter([0u32]),
        &store,
        0,
    )
    .await
    .unwrap();
    counters.reset_counts();
    counters.arm_get_barrier(0);
    let prepared =
        prepare_binary_copy_with_policy(&table, &options, &fragments_with_del, usize::MAX, None)
            .await;
    assert!(prepared.is_none());
    assert_eq!(counters.total_gets.load(Ordering::SeqCst), 0);

    // Subcase C: registered base cap + counter_id() deduplication across
    // primary URI alias (BaseBinding::Primary) and two unwrapped aliased
    // base_ids cached via store_registry.
    let base_dir = TempStrDir::default();
    let base_uri = file_object_store_uri(base_dir.as_str());
    let primary_counters = Arc::new(ProbeCounters::default());
    let base_counters = Arc::new(ProbeCounters::default());
    let primary_params = ObjectStoreParams {
        block_size: Some(64),
        io_parallelism: Some(2),
        backend_wrappers: vec![Arc::new(ProbeWrapper(primary_counters.clone()))],
        ..Default::default()
    };
    let base_params = ObjectStoreParams {
        block_size: Some(64),
        io_parallelism: Some(2),
        backend_wrappers: vec![Arc::new(ProbeWrapper(base_counters.clone()))],
        ..Default::default()
    };
    let mut mixed_table = TableBuilder::from_uri(&uri)
        .with_session(Arc::new(TableSession::default()))
        .with_store_params(primary_params)
        .with_base_store_params(&base_uri, base_params)
        .load()
        .await
        .unwrap();
    let mut manifest = (*mixed_table.manifest).clone();
    manifest.base_paths.insert(
        1,
        BasePath::new(1, base_uri.clone(), Some("b1".to_string()), true),
    );
    manifest.base_paths.insert(
        3,
        BasePath::new(3, uri.clone(), Some("primary-alias".to_string()), true),
    );
    mixed_table.manifest = Arc::new(manifest);
    let primary_store = base_table.object_store(None).await.unwrap();
    let reg_store = mixed_table.object_store(Some(1)).await.unwrap();
    let mut manifest = (*mixed_table.manifest).clone();
    let mut mixed_frags = (*manifest.fragments).clone();
    for (idx, frag) in mixed_frags.iter_mut().enumerate() {
        if idx < 4 {
            let df = &mut frag.files[0];
            let src_path = base_table.data_dir().join(df.path.as_str());
            let dst_path = mixed_table
                .view()
                .data_file_dir_for_base(Some(1))
                .unwrap()
                .join(df.path.as_str());
            let bytes = primary_store
                .read_object(&src_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            reg_store.put(&dst_path, &bytes).await.unwrap();
            df.base_id = Some(1);
        } else if idx < 8 {
            frag.files[0].base_id = Some(3);
        }
    }
    manifest.fragments = Arc::new(mixed_frags);
    mixed_table.manifest = Arc::new(manifest);

    // Direct StoreSlot deduplication check for primary URI alias.
    let primary_pool = CompactionIoPool::new(None);
    let primary_slot = primary_pool
        .slot_for_base(&mixed_table, None)
        .await
        .unwrap();
    let alias_slot = primary_pool
        .slot_for_base(&mixed_table, Some(3))
        .await
        .unwrap();
    assert!(
        Arc::ptr_eq(&primary_slot, &alias_slot),
        "expected primary URI alias base_id to share primary StoreSlot"
    );

    // Direct StoreSlot deduplication check for two unwrapped base_ids cached
    // through store_registry without backend wrappers.
    let mut unwrapped_table = TableBuilder::from_uri(&uri)
        .with_session(Arc::new(TableSession::default()))
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                block_size: Some(64),
                io_parallelism: Some(2),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let mut unwrapped_manifest = (*unwrapped_table.manifest).clone();
    unwrapped_manifest.base_paths.insert(
        1,
        BasePath::new(1, base_uri.clone(), Some("b1".to_string()), true),
    );
    unwrapped_manifest
        .base_paths
        .insert(2, BasePath::new(2, base_uri, Some("b2".to_string()), true));
    unwrapped_table.manifest = Arc::new(unwrapped_manifest);
    let unwrapped_pool = CompactionIoPool::new(None);
    let slot_b1 = unwrapped_pool
        .slot_for_base(&unwrapped_table, Some(1))
        .await
        .unwrap();
    let slot_b2 = unwrapped_pool
        .slot_for_base(&unwrapped_table, Some(2))
        .await
        .unwrap();
    assert!(
        Arc::ptr_eq(&slot_b1, &slot_b2),
        "expected unwrapped aliased base_ids to share StoreSlot"
    );

    primary_counters.reset_counts();
    base_counters.reset_counts();
    primary_counters.arm_get_barrier(2);
    base_counters.arm_get_barrier(2);
    let prepared = prepare_binary_copy_with_policy(
        &mixed_table,
        &options,
        mixed_table.fragments().as_slice(),
        usize::MAX,
        None,
    )
    .await;
    assert!(prepared.is_some());
    let base_peak = base_counters.peak_in_flight_gets.load(Ordering::SeqCst);
    let primary_peak = primary_counters.peak_in_flight_gets.load(Ordering::SeqCst);
    assert_eq!(
        base_peak, 2,
        "registered base should overlap up to cap 2, got {base_peak}"
    );
    assert_eq!(
        primary_peak, 2,
        "primary store and alias should share cap 2, got {primary_peak}"
    );
}

#[rstest]
#[case(LanceFileVersion::V2_0)]
#[case(LanceFileVersion::V2_1)]
#[case(LanceFileVersion::V2_2)]
#[case(LanceFileVersion::V2_3)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_binary_copy_pipeline_overlaps_reads_within_byte_budget(
    #[case] version: LanceFileVersion,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(dir.as_str());
    let base_table = write_fragments(&uri, 8, 32, 256, version, false).await;
    let expected = read_ids_and_payloads(&base_table).await;

    let counters = Arc::new(ProbeCounters::default());
    let mut table = open_with_probe(&uri, 2, counters.clone()).await;
    let original_fragments = table.fragments().as_ref().clone();
    // Force >= 2 output files so V2_0 structural header-column reset is exercised.
    let options = CompactionOptions {
        target_rows_per_fragment: 128,
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        ..Default::default()
    };

    // Run preflight first, then reset counters and re-arm the barrier so
    // copy-phase overlap is verified independently of preflight.
    let inputs =
        prepare_binary_copy_with_policy(&table, &options, &original_fragments, usize::MAX, None)
            .await
            .expect("expected binary copy preflight to succeed");
    counters.reset_counts();
    counters.arm_get_barrier(2);
    let params = WriteParams {
        max_rows_per_file: options.target_rows_per_fragment,
        ..Default::default()
    };
    let new_fragments = rewrite_files_binary_copy(
        options.write_version(&table),
        &table,
        inputs,
        &params,
        options.binary_copy_read_batch_bytes,
        None,
        None,
        None,
    )
    .await
    .unwrap();
    let peak = counters.peak_in_flight_gets.load(Ordering::SeqCst);
    assert!(
        peak == 2,
        "expected copy peak of 2 for {version:?}, got {peak}"
    );
    assert!(new_fragments.len() >= 2);
    let result = RewriteResult {
        metrics: CompactionMetrics::default(),
        new_fragments,
        read_version: table.manifest.version,
        original_fragments,
        row_addrs: None,
        repacked_files: None,
    };
    commit_compaction(&mut table, vec![result], &options)
        .await
        .unwrap();
    assert_eq!(read_ids_and_payloads(&table).await, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_binary_copy_pipeline_respects_constrained_policy_and_oversized_page() {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(dir.as_str());
    let mut base_table = None;
    for idx in 0..4 {
        // Mix an oversized payload file (> 128 KiB prefetch budget) with small files.
        let payload_bytes = if idx == 1 { 4096 } else { 128 };
        let rows = if idx == 1 { 64 } else { 16 };
        let batch = make_four_col_batch((idx * 100) as i64, rows, payload_bytes);
        let params = WriteParams {
            mode: if idx == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        base_table = Some(
            InsertBuilder::new(&uri)
                .with_params(&params)
                .execute_stream(reader)
                .await
                .unwrap(),
        );
    }
    let expected = read_ids_and_payloads(&base_table.unwrap()).await;

    // Subcase A: Constrained policy forces peak concurrent GETs == 1.
    let counters = Arc::new(ProbeCounters::default());
    let table = open_with_probe(&uri, 4, counters.clone()).await;
    let task = TaskData::rewrite_fragments(table.fragments().as_ref().clone());
    let opts = CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        target_rows_per_fragment: 1000,
        ..Default::default()
    };
    counters.reset_counts();
    let constrained_res = rewrite_files_with_policy(
        &table,
        &task,
        &opts,
        &CompactionHooks::default(),
        None,
        None,
        Some(constrained_policy(2 * 1024 * 1024)),
    )
    .await
    .unwrap();
    assert_eq!(counters.peak_in_flight_gets.load(Ordering::SeqCst), 1);
    drop(constrained_res);

    // Subcase B: Tiny batch size (64 KiB -> 128 KiB prefetch budget) with an
    // oversized 256 KiB page completes without deadlock and preserves exact data.
    let mut table_b = open_with_probe(&uri, 4, counters.clone()).await;
    let opts_b = CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        binary_copy_read_batch_bytes: Some(64 * 1024),
        target_rows_per_fragment: 1000,
        ..Default::default()
    };
    let result_b = rewrite_files_with_policy(
        &table_b,
        &task,
        &opts_b,
        &CompactionHooks::default(),
        None,
        None,
        None,
    )
    .await
    .unwrap();
    commit_compaction(&mut table_b, vec![result_b], &opts_b)
        .await
        .unwrap();
    assert_eq!(read_ids_and_payloads(&table_b).await, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_lineage_carry_over_overlaps_versions_deletions_and_spills_within_caps() {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(dir.as_str());
    let base_dir = TempStrDir::default();
    let base_uri = file_object_store_uri(base_dir.as_str());
    let mut table = write_fragments(&uri, 8, 64, 64, LanceFileVersion::V2_2, true).await;

    // Enable spilled lineage at inline_max_bytes = 0 before spilling each
    // input fragment's row ids and versions so reads hit `read_spilled_column`.
    let mut manifest = (*table.manifest).clone();
    manifest.enable_features(&[Feature::SpilledRowLineage]);
    manifest
        .config
        .insert(SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string());
    manifest.config.insert(
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
        "0".to_string(),
    );
    manifest.base_paths.insert(
        1,
        BasePath::new(1, base_uri.clone(), Some("b1".to_string()), true),
    );
    let mut old_frags = (*manifest.fragments).clone();
    table.manifest = Arc::new(manifest.clone());

    // Capture expected values and spill every fragment's lineage.
    let live_count = old_frags.len() * 62;
    let mut expected_row_ids = Vec::with_capacity(live_count);
    let mut expected_created = Vec::with_capacity(live_count);
    let mut expected_updated = Vec::with_capacity(live_count);
    let primary_store = table.object_store(None).await.unwrap();
    let reg_base = manifest.base_paths[&1]
        .extract_path(table.session().store_registry())
        .unwrap();
    let reg_data_dir = table.view().data_file_dir_for_base(Some(1)).unwrap();
    let mut reg_setup_table = TableBuilder::from_uri(&uri)
        .with_session(Arc::new(TableSession::default()))
        .load()
        .await
        .unwrap();
    let mut reg_setup_manifest = (*reg_setup_table.manifest).clone();
    reg_setup_manifest.base_paths = manifest.base_paths.clone();
    reg_setup_table.manifest = Arc::new(reg_setup_manifest);
    let reg_store = reg_setup_table.object_store(Some(1)).await.unwrap();

    for (idx, frag) in old_frags.iter_mut().enumerate() {
        let mut ids = (*load_row_id_sequence(&table, frag).await.unwrap()).clone();
        let mut created = load_row_version_sequence(&table, frag, RowVersionKind::CreatedAt)
            .await
            .unwrap()
            .map(|s| (*s).clone())
            .unwrap_or_else(|| {
                lance_table::format::RowDatasetVersionSequence::from_uniform_row_count(64, 1)
            });
        let mut updated = load_row_version_sequence(&table, frag, RowVersionKind::LastUpdatedAt)
            .await
            .unwrap()
            .map(|s| (*s).clone())
            .unwrap_or_else(|| created.clone());
        let placed = place_row_lineage(
            &table,
            &RowLineage {
                row_ids: ids.clone(),
                created_at: created.clone(),
                last_updated_at: updated.clone(),
            },
        )
        .await
        .unwrap();
        assert!(
            placed.file.is_some(),
            "expected spilled lineage file for fragment {}",
            frag.id
        );
        placed.apply(frag);
        if idx < 2 {
            // Move the spilled lineage file and deletion file to base_id = 1
            // to exercise registered-base lineage cap enforcement.
            let lineage_file = frag
                .files
                .iter_mut()
                .find(|file| file.fields.contains(&ROW_ID_FIELD_ID))
                .expect("expected lineage file on fragment");
            let src_path = table.data_dir().join(lineage_file.path.as_str());
            let dst_path = reg_data_dir.clone().join(lineage_file.path.as_str());
            let bytes = primary_store
                .read_object(&src_path)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            reg_store.put(&dst_path, &bytes).await.unwrap();
            lineage_file.base_id = Some(1);
            let mut del = write_deletion_file(
                &reg_base,
                frag.id,
                table.manifest.version,
                &DeletionVector::from_iter([0u32, 1u32]),
                &reg_store,
                0,
            )
            .await
            .unwrap()
            .unwrap();
            del.base_id = Some(1);
            frag.deletion_file = Some(del);
        } else {
            frag.deletion_file = write_deletion_file(
                &table.state.base,
                frag.id,
                table.manifest.version,
                &DeletionVector::from_iter([0u32, 1u32]),
                &primary_store,
                0,
            )
            .await
            .unwrap();
        }
        ids.mask([0u32, 1u32]).unwrap();
        created.mask([0u32, 1u32]).unwrap();
        updated.mask([0u32, 1u32]).unwrap();
        expected_row_ids.extend(ids.iter());
        expected_created.extend(created.versions());
        expected_updated.extend(updated.versions());
    }
    manifest.fragments = Arc::new(old_frags.clone());
    table.manifest = Arc::new(manifest);

    // Uncapped concurrent run on a fresh TableSession (cold metadata cache):
    // 4 output fragments should overlap reads and spill puts while keeping
    // the registered base at <= 2.
    let counters = Arc::new(ProbeCounters::default());
    let base_counters = Arc::new(ProbeCounters::default());
    let mut probed = TableBuilder::from_uri(&uri)
        .with_session(Arc::new(TableSession::default()))
        .with_store_params(ObjectStoreParams {
            block_size: Some(64),
            io_parallelism: Some(4),
            backend_wrappers: vec![Arc::new(ProbeWrapper(counters.clone()))],
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                block_size: Some(64),
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(ProbeWrapper(base_counters.clone()))],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    probed.manifest = table.manifest.clone();
    let mut new_frags = (0..4)
        .map(|i| {
            let mut f = Fragment::new(100 + i);
            f.physical_rows = Some(live_count / 4);
            f
        })
        .collect::<Vec<_>>();
    // A single scheduled read can fan out to the full store limit. The
    // deletion GET bypasses that scheduler and must wait for it to drain.
    {
        let pool = CompactionIoPool::new(None);
        let (permit, _scheduler) = pool.acquire_store_permit(&probed, None).await.unwrap();
        let frag = old_frags
            .iter()
            .find(|f| {
                f.deletion_file
                    .as_ref()
                    .is_some_and(|d| d.base_id.is_none() && d.inline.is_none())
            })
            .unwrap();
        counters.reset_counts();
        let read = super::row_lineage::load_fragment_deletions(&probed, frag, &pool);
        tokio::pin!(read);
        assert!(futures::poll!(&mut read).is_pending());
        assert_eq!(counters.total_gets.load(Ordering::SeqCst), 0);
        drop(permit);
        assert!(read.await.unwrap().is_some());
        assert!(counters.total_gets.load(Ordering::SeqCst) > 0);
    }
    counters.reset_counts();
    base_counters.reset_counts();
    counters.arm_get_barrier(2);
    counters.arm_put_barrier(2);
    rechunk_row_lineage(&probed, &mut new_frags, &old_frags)
        .await
        .unwrap();
    let read_peak = counters.peak_in_flight_gets.load(Ordering::SeqCst);
    let put_peak = counters.peak_in_flight_puts.load(Ordering::SeqCst);
    let base_read_peak = base_counters.peak_in_flight_gets.load(Ordering::SeqCst);
    assert!(
        (2..=4).contains(&read_peak),
        "expected lineage read peak in 2..=4, got {read_peak}"
    );
    assert!(
        (2..=4).contains(&put_peak),
        "expected lineage spill put peak in 2..=4, got {put_peak}"
    );
    assert!(
        base_counters.total_gets.load(Ordering::SeqCst) > 0,
        "expected registered-base spilled lineage/deletion GETs"
    );
    assert!(
        base_read_peak <= 2,
        "registered base lineage reads exceeded cap 2: got {base_read_peak}"
    );
    let mut actual_row_ids = Vec::with_capacity(live_count);
    let mut actual_created = Vec::with_capacity(live_count);
    let mut actual_updated = Vec::with_capacity(live_count);
    for frag in &new_frags {
        actual_row_ids.extend(load_row_id_sequence(&probed, frag).await.unwrap().iter());
        actual_created.extend(
            load_row_version_sequence(&probed, frag, RowVersionKind::CreatedAt)
                .await
                .unwrap()
                .unwrap()
                .versions(),
        );
        actual_updated.extend(
            load_row_version_sequence(&probed, frag, RowVersionKind::LastUpdatedAt)
                .await
                .unwrap()
                .unwrap()
                .versions(),
        );
    }
    assert_eq!(actual_row_ids, expected_row_ids);
    assert_eq!(actual_created, expected_created);
    assert_eq!(actual_updated, expected_updated);

    // Constrained subcase: fresh TableSession ensures cold spilled lineage
    // reads, deletion reads, and spill writes stay strictly at concurrency == 1.
    let mut probed_constrained = TableBuilder::from_uri(&uri)
        .with_session(Arc::new(TableSession::default()))
        .with_store_params(ObjectStoreParams {
            block_size: Some(64),
            io_parallelism: Some(4),
            backend_wrappers: vec![Arc::new(ProbeWrapper(counters.clone()))],
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                block_size: Some(64),
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(ProbeWrapper(base_counters.clone()))],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    probed_constrained.manifest = table.manifest.clone();
    let mut constrained_frags = (0..4)
        .map(|i| {
            let mut f = Fragment::new(200 + i);
            f.physical_rows = Some(live_count / 4);
            f
        })
        .collect::<Vec<_>>();
    counters.reset_counts();
    base_counters.reset_counts();
    counters.arm_get_barrier(0);
    counters.arm_put_barrier(0);
    base_counters.arm_get_barrier(0);
    rechunk_row_lineage_with_policy(
        &probed_constrained,
        &mut constrained_frags,
        &old_frags,
        Some(constrained_policy(2 * 1024 * 1024)),
    )
    .await
    .unwrap();
    assert_eq!(counters.peak_in_flight_gets.load(Ordering::SeqCst), 1);
    assert_eq!(base_counters.peak_in_flight_gets.load(Ordering::SeqCst), 1);
    assert_eq!(counters.peak_in_flight_puts.load(Ordering::SeqCst), 1);
}

#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_place_row_lineage_partial_failure_cleans_up_orphaned_files(
    #[values(1, 4)] parallelism: usize,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(dir.as_str());
    let base_table = write_fragments(&uri, 6, 64, 64, LanceFileVersion::V2_2, true).await;
    let store = base_table.object_store(None).await.unwrap();
    let before_files: HashSet<String> = store
        .read_dir(base_table.data_dir())
        .await
        .unwrap()
        .into_iter()
        .collect();

    let counters = Arc::new(ProbeCounters::default());
    let mut table = open_with_probe(&uri, parallelism, counters.clone()).await;
    let mut manifest = (*table.manifest).clone();
    manifest.enable_features(&[Feature::SpilledRowLineage]);
    manifest
        .config
        .insert(SPILL_ROW_LINEAGE_CONFIG_KEY.to_string(), "true".to_string());
    manifest.config.insert(
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
        "0".to_string(),
    );
    table.manifest = Arc::new(manifest);

    let old_frags = table.fragments().as_ref().clone();
    let mut new_frags = (0..6)
        .map(|i| {
            let mut f = Fragment::new(300 + i);
            f.physical_rows = Some(64);
            f
        })
        .collect::<Vec<_>>();

    counters.reset_counts();
    counters.arm_put_barrier(0);
    counters.arm_fail_put(3, 1);
    let err = rechunk_row_lineage(&table, &mut new_frags, &old_frags)
        .await
        .expect_err("expected injected put failure");
    assert!(
        err.to_string().contains("injected put failure"),
        "unexpected error: {err}"
    );
    assert!(
        counters.put_calls.load(Ordering::SeqCst) >= 3,
        "expected failing put call to fire"
    );
    assert!(
        counters.puts_completed.load(Ordering::SeqCst) >= 1,
        "expected at least one sibling upload to complete before failure"
    );

    let after_files: HashSet<String> = store
        .read_dir(table.data_dir())
        .await
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(
        after_files, before_files,
        "orphaned spilled lineage files remained in data/"
    );
}
