// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{self, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{BooleanArray, FixedSizeBinaryArray, RecordBatch, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_plan::{PhysicalExpr, metrics::MetricValue};
use futures::stream::BoxStream;
use lance_io::storage::backend::{BackendWrapper, MultipartUpload, StorageBackend};
use lance_io::storage::{
    CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StorageResult, uri_to_url,
};
use lance_io::utils::tracking_store::IOTracker;
use tokio::sync::Notify;

use super::*;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::scanner::MaterializationStyle;
use crate::io::exec::budget_wait_time;
use crate::session::Session;

fn file_object_store_uri(dir: &TempStrDir) -> String {
    uri_to_url(dir.as_str())
        .unwrap()
        .as_str()
        .replacen("file:", "file-object-store:", 1)
}

/// Direct `BackendWrapper` that intercepts ALL read paths (`get_opts`,
/// `get_ranges`, and listings), counts blocked fragment admissions directly,
/// and fails them with a distinct sentinel error.
#[derive(Debug)]
struct PathGuardedBackendWrapper {
    blocked_suffixes: Vec<String>,
    blocked_hits: Arc<AtomicUsize>,
}

impl PathGuardedBackendWrapper {
    fn new(blocked_suffixes: Vec<String>) -> Arc<Self> {
        Arc::new(Self {
            blocked_suffixes,
            blocked_hits: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn blocked_hits(&self) -> usize {
        self.blocked_hits.load(Ordering::SeqCst)
    }

    fn reset_hits(&self) {
        self.blocked_hits.store(0, Ordering::SeqCst);
    }

    fn check_blocked(&self, location: &Path) -> StorageResult<()> {
        let loc = location.as_ref();
        if self.blocked_suffixes.iter().any(|s| loc.ends_with(s)) {
            self.blocked_hits.fetch_add(1, Ordering::SeqCst);
            return Err(StorageError::Generic {
                store: "test_guard",
                source: "Fragment 1 must never open".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
struct PathGuardedBackend {
    inner: Arc<dyn StorageBackend>,
    guard: Arc<PathGuardedBackendWrapper>,
}

impl Display for PathGuardedBackend {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "PathGuardedBackend({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for PathGuardedBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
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
        self.guard.check_blocked(location)?;
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.guard.check_blocked(location)?;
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

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

impl BackendWrapper for PathGuardedBackendWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(PathGuardedBackend {
            inner: original,
            guard: Arc::new(Self {
                blocked_suffixes: self.blocked_suffixes.clone(),
                blocked_hits: self.blocked_hits.clone(),
            }),
        })
    }
}

/// Positively verifies that `guard` actually intercepts a forced read of
/// `frag_idx` via `get_opts`/`get_ranges` and then resets the hit counter to 0.
async fn verify_guard_blocks_fragment(
    guarded_ds: &Arc<Dataset>,
    guard: &PathGuardedBackendWrapper,
    frag_idx: usize,
) {
    guard.reset_hits();
    let frag = guarded_ds.fragments()[frag_idx].clone();
    let opts =
        FilteredReadOptions::basic_full_read(guarded_ds).with_fragments(Arc::new(vec![frag]));
    let exec = FilteredReadExec::try_new(guarded_ds.clone(), opts, None).unwrap();
    let stream = exec.execute(0, Arc::new(TaskContext::default())).unwrap();
    let err = stream
        .try_collect::<Vec<_>>()
        .await
        .expect_err("positive control: forced Fragment 1 read must fail through guard");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("Fragment 1 must never open"),
        "expected guard sentinel error, got: {msg}"
    );
    assert!(
        guard.blocked_hits() > 0,
        "positive control: guard must count blocked Fragment 1 reads"
    );
    guard.reset_hits();
}

async fn write_multi_fragment_dataset(
    uri: &str,
    num_fragments: usize,
    rows_per_fragment: usize,
    with_payload: bool,
) -> Arc<Dataset> {
    let mut fields = vec![Field::new("id", DataType::UInt32, false)];
    if with_payload {
        fields.push(Field::new("payload", DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(fields));
    let mut batches = Vec::with_capacity(num_fragments);
    for frag in 0..num_fragments {
        let start = (frag * rows_per_fragment) as u32;
        let end = start + rows_per_fragment as u32;
        let ids: ArrayRef = Arc::new(UInt32Array::from_iter_values(start..end));
        let cols = if with_payload {
            let payload_str = "x".repeat(64);
            let payloads: ArrayRef = Arc::new(StringArray::from_iter_values(
                (0..rows_per_fragment).map(|_| payload_str.as_str()),
            ));
            vec![ids, payloads]
        } else {
            vec![ids]
        };
        batches.push(Ok(RecordBatch::try_new(schema.clone(), cols).unwrap()));
    }
    let reader = RecordBatchIterator::new(batches.into_iter(), schema);
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), num_fragments);
    Arc::new(dataset)
}

async fn write_fixed_width_dataset(
    uri: &str,
    num_fragments: usize,
    rows_per_fragment: usize,
    payload_width: i32,
) -> Arc<Dataset> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("payload", DataType::FixedSizeBinary(payload_width), false),
    ]));
    let mut batches = Vec::with_capacity(num_fragments);
    let fixed_bytes = vec![b'x'; payload_width as usize];
    for frag in 0..num_fragments {
        let start = (frag * rows_per_fragment) as u32;
        let end = start + rows_per_fragment as u32;
        let ids: ArrayRef = Arc::new(UInt32Array::from_iter_values(start..end));
        let payloads: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_iter(
                (0..rows_per_fragment).map(|_| fixed_bytes.as_slice()),
            )
            .unwrap(),
        );
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![ids, payloads],
        )
        .unwrap()));
    }
    let reader = RecordBatchIterator::new(batches.into_iter(), schema);
    let dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), num_fragments);
    Arc::new(dataset)
}

async fn open_with_budget(uri: &str, budget_bytes: Option<u64>) -> Arc<Dataset> {
    let mut session = Session::default();
    if let Some(bytes) = budget_bytes {
        session = Session::new(0, 0, Default::default()).with_read_memory_limit(bytes);
    }
    Arc::new(
        DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(session))
            .load()
            .await
            .unwrap(),
    )
}

fn metric_count(metrics: &MetricsSet, name: &str) -> usize {
    metrics
        .iter()
        .filter(|m| m.value().name() == name)
        .map(|m| match m.value() {
            MetricValue::Count { count, .. } => count.value(),
            _ => 0,
        })
        .sum()
}

async fn execute_plan_ids(plan: &FilteredReadExec) -> Vec<u32> {
    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
    let schema = stream.schema();
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    if batches.is_empty() {
        return Vec::new();
    }
    let batch = concat_batches(&schema, &batches).unwrap();
    batch["id"].as_primitive::<UInt32Type>().values().to_vec()
}

async fn filter_plan_for(dataset: &Dataset, sql: &str) -> FilterPlan {
    let arrow_schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
    let planner = Planner::new(arrow_schema);
    let expr = planner.parse_filter(sql).unwrap();
    let optimized = planner.optimize_expr(expr).unwrap();
    let index_info = dataset.scalar_index_info().await.unwrap();
    create_filter_plan(optimized, &index_info, false).unwrap()
}

#[rstest]
#[case::non_budgeted(None)]
#[case::budgeted(Some(4 * 1024 * 1024))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_broad_limit_reads_only_first_fragment_and_probe_window(
    #[case] budget_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let mut ds = Arc::try_unwrap(write_multi_fragment_dataset(&uri, 24, 4096, false).await)
        .unwrap_or_else(|arc| (*arc).clone());
    // Delete 5% of rows (every 20th row) to exercise deletion-vector accounting.
    ds.delete("id % 20 = 0").await.unwrap();

    let base_ds = open_with_budget(&uri, budget_bytes).await;
    let blocked_paths: Vec<String> = base_ds
        .fragments()
        .iter()
        .skip(1)
        .map(|f| f.files[0].path.clone())
        .collect();
    let guard = PathGuardedBackendWrapper::new(blocked_paths);
    let tracker = Arc::new(IOTracker::default());
    let guarded_ds = Arc::new(base_ds.with_backend_wrappers([
        guard.clone() as Arc<dyn BackendWrapper>,
        tracker.clone() as Arc<dyn BackendWrapper>,
    ]));

    // Positive control: prove the guard blocks & counts Fragment 1 reads on `get_opts`.
    verify_guard_blocks_fragment(&guarded_ds, &guard, 1).await;

    let fp = filter_plan_for(&guarded_ds, "id % 2 = 0").await;
    let options = FilteredReadOptions::basic_full_read(&guarded_ds)
        .with_filter_plan(fp.clone())
        .with_batch_size(1024)
        .with_scan_range_after_filter(0..101)
        .unwrap();
    let plan = FilteredReadExec::try_new(guarded_ds.clone(), options, None).unwrap();
    let adaptive_ids = execute_plan_ids(&plan).await;

    // Compare against explicit static readahead baseline on unguarded dataset.
    let baseline_options = FilteredReadOptions::basic_full_read(&base_ds)
        .with_filter_plan(fp)
        .with_batch_size(1024)
        .with_fragment_readahead(24)
        .with_scan_range_after_filter(0..101)
        .unwrap();
    let baseline_plan = FilteredReadExec::try_new(base_ds.clone(), baseline_options, None).unwrap();
    let baseline_ids = execute_plan_ids(&baseline_plan).await;

    assert_eq!(adaptive_ids.len(), 101);
    assert_eq!(adaptive_ids, baseline_ids);
    assert_eq!(
        guard.blocked_hits(),
        0,
        "Fragments 1..23 must never be admitted on a broad LIMIT 101 scan"
    );

    let metrics = plan.metrics().unwrap();
    assert_eq!(metric_count(&metrics, FRAGMENTS_SCANNED_METRIC), 1);
    assert!(
        metric_count(&metrics, ROWS_SCANNED_METRIC) <= 1024,
        "expected only W_0 probe window (<=1024 rows), got {}",
        metric_count(&metrics, ROWS_SCANNED_METRIC)
    );
    let stats = tracker.incremental_stats();
    assert!(stats.read_iops > 0);
}

/// Regression for short Fragment 0 (`tail.is_empty()` when fragment rows == batch_size):
/// With `num_threads = 2`, `TryBuffered` polls for a second item immediately after
/// receiving Fragment 0's sole batch future (`w0_stream` returns EOF while `b0` is
/// still in flight). The probe-release barrier must hold `current` open until
/// Fragment 0's probe resolves so Fragment 1 is NEVER admitted while `b0` is
/// paused — both when Fragment 0 satisfies the limit and when Fragment 0 fails.
/// Shared parameterized harness for adaptive probe-barrier tests that wrap the
/// first batch future asynchronously while validating both budgeted and
/// unbudgeted execution paths.
#[allow(clippy::too_many_arguments)]
fn build_adaptive_test_stream(
    dataset: Arc<Dataset>,
    custom_filter: Arc<dyn PhysicalExpr>,
    batch_size: u32,
    batch_size_bytes: Option<u64>,
    fragment_readahead: usize,
    limit_end: u64,
    wrap_first_batch: impl Fn(MaterializedReadBatchesFut) -> MaterializedReadBatchesFut
    + Send
    + Sync
    + 'static,
) -> (
    FilteredReadStream,
    ExecutionPlanMetricsSet,
    Arc<AdaptiveReadaheadState>,
) {
    let metrics_set = ExecutionPlanMetricsSet::new();
    let global_metrics = Arc::new(FilteredReadGlobalMetrics::new(&metrics_set));
    let projection = Arc::new(
        dataset
            .empty_projection()
            .union_columns(["id", "payload"], OnMissing::Error)
            .unwrap(),
    );
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_projection((*projection).clone())
        .with_batch_size(batch_size)
        .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(2))
        .with_scan_range_after_filter(0..limit_end)
        .unwrap();
    if batch_size_bytes.is_some() {
        options.file_reader_options = Some(FileReaderOptions {
            batch_size_bytes,
            ..Default::default()
        });
    }
    let scan_scheduler = FilteredReadStream::make_scan_scheduler(&dataset, &options);
    let base_schedulers = FilteredReadStream::make_base_schedulers(&dataset, &options);
    let output_schema = scan_output_schema(&projection, false);
    let schemas = Arc::new(FragmentReadSchemas::new(
        &dataset,
        &projection,
        output_schema,
        false,
    ));
    let scoped_fragments: Vec<ScopedFragmentRead> = dataset
        .fragments()
        .iter()
        .enumerate()
        .map(|(idx, frag)| ScopedFragmentRead {
            fragment: Arc::new(FileFragment::new(dataset.clone(), frag.clone())),
            ranges: vec![0..frag.physical_rows.unwrap() as u64],
            all_live_rows: false,
            physical_selection: None,
            with_deleted_rows: false,
            ignore_deletions: true,
            selected_offsets: None,
            batch_size,
            read_projection: projection.clone(),
            schemas: schemas.clone(),
            physical_filter: Some(custom_filter.clone()),
            scan_scheduler: scan_scheduler.clone(),
            base_schedulers: base_schedulers.clone(),
            file_reader_options: options.file_reader_options.clone(),
            priority: idx as u32,
            fragment_id_column: None,
        })
        .collect();
    let num_fragments = scoped_fragments.len();

    let adaptive = AdaptiveReadaheadState::try_new(
        &options,
        None,
        false,
        Some(&(0..limit_end)),
        &scoped_fragments,
        fragment_readahead,
    )
    .expect("adaptive state must activate");
    assert!(adaptive.should_probe_boundary());

    let opener = FragmentOpener {
        dataset: dataset.clone(),
        global_metrics: global_metrics.clone(),
        soft_limit: Some(limit_end),
        materialization_context: BlobMaterializationContext::new(None, None),
        dynamic_pruner: None,
        pushed_dynamic_filter: None,
        adaptive: Some(adaptive.clone()),
    };
    let task_ctx = Arc::new(TaskContext::default());
    let scan_budget = query_read_budget(&dataset.session, &task_ctx).map(|reader| {
        ScanBudget::new(
            reader,
            budget_wait_time(metrics_set.new_time(READ_BUDGET_WAIT_TIME_METRIC, 0)),
        )
    });
    let (task_stream, budgeted_tasks) = match scan_budget {
        Some(scan_budget) => FilteredReadStream::budgeted_streams(
            opener,
            scoped_fragments,
            fragment_readahead,
            false,
            FilteredReadThreadingMode::OnePartitionMultipleThreads(2),
            scan_budget,
            None,
            &dataset.table_state.storage,
            None,
            Some(adaptive.clone()),
        ),
        None => {
            let state = adaptive.clone();
            let stream = AdaptiveFlattenBuffered::new(
                futures::stream::iter(scoped_fragments.into_iter().enumerate()),
                move |(idx, scoped_fragment)| {
                    SpawnedTask::spawn(capture_compute_concurrency(
                        opener
                            .clone()
                            .read_adaptive(scoped_fragment, idx == 0)
                            .in_current_span(),
                    ))
                    .map(|r| r.unwrap())
                },
                state,
            )
            .boxed();
            (stream, None)
        }
    };

    let wrapped_task_stream = task_stream
        .enumerate()
        .map(move |(idx, item)| {
            if idx == 0 {
                item.map(&wrap_first_batch)
            } else {
                item
            }
        })
        .boxed();

    let frs = FilteredReadStream::from_test_parts(
        schemas.output_schema.clone(),
        wrapped_task_stream,
        budgeted_tasks,
        scan_scheduler,
        global_metrics,
        FilteredReadThreadingMode::OnePartitionMultipleThreads(2),
        Some(0..limit_end),
        Some(adaptive.clone()),
        num_fragments,
        16384,
        dataset.table_state.storage.clone(),
    );
    (frs, metrics_set, adaptive)
}

#[rstest]
#[case::non_budgeted_ok(None, false)]
#[case::non_budgeted_err(None, true)]
#[case::budgeted_ok(Some(8 * 1024 * 1024), false)]
#[case::budgeted_err(Some(8 * 1024 * 1024), true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_short_fragment_zero_never_admits_fragment_one_before_probe_resolves(
    #[case] budget_bytes: Option<u64>,
    #[case] fail_frag0: bool,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let _written = write_fixed_width_dataset(&uri, 2, 1024, 64).await;
    let base_ds = open_with_budget(&uri, budget_bytes).await;

    let frag1_path = base_ds.fragments()[1].files[0].path.clone();
    let guard = PathGuardedBackendWrapper::new(vec![frag1_path]);
    let dataset =
        Arc::new(base_ds.with_backend_wrappers([guard.clone() as Arc<dyn BackendWrapper>]));

    // Positive control: prove our guard fires on a direct Fragment 1 read.
    verify_guard_blocks_fragment(&dataset, &guard, 1).await;

    let b0_entered = Arc::new(Notify::new());
    let b0_release = Arc::new(Notify::new());
    let b0_seen = Arc::new(AtomicBool::new(false));
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let custom_filter: Arc<dyn PhysicalExpr> = Arc::new(ShortFrag0FilterExpr {
        eval_calls: eval_calls.clone(),
        b0_seen: b0_seen.clone(),
        fail_b0: fail_frag0,
        limit_rows_to_match: 200,
    });

    // Pause Fragment 0's sole batch future asynchronously AFTER `w0_stream` has
    // yielded it to `TryBuffered(2)` so `TryBuffered(2)` immediately polls for
    // a second item while the short-Fragment-0 probe is still unresolved.
    let (frs, metrics_set, _adaptive) =
        build_adaptive_test_stream(dataset, custom_filter, 1024, None, 2, 101, {
            let b0_entered = b0_entered.clone();
            let b0_release = b0_release.clone();
            move |b0_fut| {
                let b0_entered = b0_entered.clone();
                let b0_release = b0_release.clone();
                async move {
                    b0_entered.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), b0_release.notified())
                        .await
                        .expect("short Fragment 0 async release must fire");
                    b0_fut.await
                }
                .boxed()
            }
        });

    let scan_task = tokio::spawn(async move {
        let stream = frs.get_stream(&metrics_set, 0);
        let schema = stream.schema();
        let batches: datafusion::common::Result<Vec<RecordBatch>> = stream.try_collect().await;
        drop(frs);
        batches.map(|bs| {
            let batch = concat_batches(&schema, &bs).unwrap();
            batch["id"].as_primitive::<UInt32Type>().values().to_vec()
        })
    });

    tokio::time::timeout(Duration::from_secs(5), b0_entered.notified())
        .await
        .expect("short Fragment 0 batch future must enter async gate");
    // Give `TryBuffered(2)` / `AdaptiveFlattenBuffered` time to attempt admitting
    // Fragment 1 if the `tail.is_empty()` barrier were missing.
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        guard.blocked_hits(),
        0,
        "Fragment 1 must never be admitted while short Fragment 0 probe is unresolved"
    );

    b0_release.notify_one();
    let result = tokio::time::timeout(Duration::from_secs(5), scan_task)
        .await
        .expect("scan must complete promptly")
        .expect("scan task must not panic");

    assert!(b0_seen.load(Ordering::SeqCst));
    assert_eq!(
        guard.blocked_hits(),
        0,
        "Fragment 1 must remain completely unadmitted after short Fragment 0 resolves"
    );
    if fail_frag0 {
        let err = result.expect_err("injected Fragment 0 error must propagate");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("injected b0 failure"),
            "expected Fragment 0 error, got: {msg}"
        );
        assert!(
            !msg.contains("Fragment 1 must never open"),
            "Fragment 1 error must not mask Fragment 0 error: {msg}"
        );
    } else {
        let ids = result.expect("short Fragment 0 probe must satisfy LIMIT 101");
        let expected: Vec<u32> = (0..101).collect();
        assert_eq!(ids, expected);
    }
}

#[derive(Debug)]
struct ShortFrag0FilterExpr {
    eval_calls: Arc<AtomicUsize>,
    b0_seen: Arc<AtomicBool>,
    fail_b0: bool,
    limit_rows_to_match: usize,
}

impl Display for ShortFrag0FilterExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "ShortFrag0FilterExpr(fail_b0={})", self.fail_b0)
    }
}

impl PartialEq for ShortFrag0FilterExpr {
    fn eq(&self, other: &Self) -> bool {
        self.fail_b0 == other.fail_b0 && self.limit_rows_to_match == other.limit_rows_to_match
    }
}

impl Eq for ShortFrag0FilterExpr {}

impl Hash for ShortFrag0FilterExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.fail_b0.hash(state);
        self.limit_rows_to_match.hash(state);
    }
}

impl PhysicalExpr for ShortFrag0FilterExpr {
    fn data_type(&self, _input_schema: &Schema) -> datafusion::common::Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> datafusion::common::Result<bool> {
        Ok(false)
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }

    fn evaluate(&self, batch: &RecordBatch) -> datafusion::common::Result<ColumnarValue> {
        self.eval_calls.fetch_add(1, Ordering::SeqCst);
        let ids = batch["id"].as_primitive::<UInt32Type>();
        self.b0_seen.store(true, Ordering::SeqCst);
        if self.fail_b0 {
            return Err(datafusion::common::DataFusionError::Execution(
                "injected b0 failure".to_string(),
            ));
        }
        let mut flags = vec![false; ids.len()];
        for flag in flags.iter_mut().take(self.limit_rows_to_match) {
            *flag = true;
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(flags))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> datafusion::common::Result<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }
}

/// Pure non-blocking CPU `PhysicalExpr` (NEVER waits, locks, or parks inside
/// `spawn_cpu`):
/// - For `b0` (`id == 0`): records `b0_seen` and returns either 0 matches or
///   an injected error when `fail_b0 == true`.
/// - For `b1` (any later batch): matches `limit_rows_to_match` rows and wakes
///   the async `b1_done` notifier so the external async task releases `b0`'s
///   asynchronously delayed `MaterializedReadBatchesFut` after `apply_soft_limit`
///   truncates `b2`.
#[derive(Debug)]
struct NonBlockingSignalFilterExpr {
    b1_done: Arc<Notify>,
    eval_calls: Arc<AtomicUsize>,
    b0_seen: Arc<AtomicBool>,
    b1_first_id: Arc<AtomicUsize>,
    fail_b0: bool,
    limit_rows_to_match: usize,
}

impl Display for NonBlockingSignalFilterExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NonBlockingSignalFilterExpr(fail_b0={}, limit={})",
            self.fail_b0, self.limit_rows_to_match
        )
    }
}

impl PartialEq for NonBlockingSignalFilterExpr {
    fn eq(&self, other: &Self) -> bool {
        self.fail_b0 == other.fail_b0 && self.limit_rows_to_match == other.limit_rows_to_match
    }
}

impl Eq for NonBlockingSignalFilterExpr {}

impl Hash for NonBlockingSignalFilterExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.fail_b0.hash(state);
        self.limit_rows_to_match.hash(state);
    }
}

impl PhysicalExpr for NonBlockingSignalFilterExpr {
    fn data_type(&self, _input_schema: &Schema) -> datafusion::common::Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> datafusion::common::Result<bool> {
        Ok(false)
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }

    fn evaluate(&self, batch: &RecordBatch) -> datafusion::common::Result<ColumnarValue> {
        self.eval_calls.fetch_add(1, Ordering::SeqCst);
        let ids = batch["id"].as_primitive::<UInt32Type>();
        let is_b0 = !ids.is_empty() && ids.value(0) == 0;
        if is_b0 {
            self.b0_seen.store(true, Ordering::SeqCst);
            if self.fail_b0 {
                return Err(datafusion::common::DataFusionError::Execution(
                    "injected b0 failure".to_string(),
                ));
            }
            let mask = BooleanArray::from(vec![false; ids.len()]);
            return Ok(ColumnarValue::Array(Arc::new(mask)));
        }

        let _ = self.b1_first_id.compare_exchange(
            usize::MAX,
            ids.value(0) as usize,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        let mut flags = vec![false; ids.len()];
        for flag in flags.iter_mut().take(self.limit_rows_to_match) {
            *flag = true;
        }
        self.b1_done.notify_one();
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(flags))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> datafusion::common::Result<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }
}

/// Mandatory Gate-2 regression: asynchronously delayed `b0` (zero `spawn_cpu`
/// blocking!) + fast `b1` (`>= limit_end` matches) + soft-limit-truncated `b2`,
/// with a positively verified `get_opts`-intercepting Fragment 1 guard, across
/// non-budgeted, roomy `ScanBudget`, and tight `ScanBudget` (both ok and error).
#[rstest]
#[case::non_budgeted_ok(None, false, true)]
#[case::non_budgeted_b0_err(None, true, false)]
#[case::budgeted_roomy_ok(Some(8 * 1024 * 1024), false, true)]
#[case::budgeted_tight_ok(Some(2 * 1024 * 1024), false, false)]
#[case::budgeted_roomy_b0_err(Some(8 * 1024 * 1024), true, false)]
#[case::budgeted_tight_b0_err(Some(2 * 1024 * 1024), true, false)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_delayed_b0_partial_probe_soft_limit_truncation_both_paths(
    #[case] budget_bytes: Option<u64>,
    #[case] fail_b0: bool,
    #[case] require_probe_satisfied: bool,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    // 32,768 rows/fragment with `FixedSizeBinary(64)` + `batch_size = 15_000`
    // and `batch_size_bytes = 340 KiB` yields 3 physical batches (~5,000 rows
    // each) inside `W_0`.
    let _written = write_fixed_width_dataset(&uri, 4, 32_768, 64).await;
    let base_ds = open_with_budget(&uri, budget_bytes).await;

    let frag1_path = base_ds.fragments()[1].files[0].path.clone();
    let guard = PathGuardedBackendWrapper::new(vec![frag1_path]);
    let dataset =
        Arc::new(base_ds.with_backend_wrappers([guard.clone() as Arc<dyn BackendWrapper>]));

    // Positive control: prove our guard fires on a direct Fragment 1 read.
    verify_guard_blocks_fragment(&dataset, &guard, 1).await;

    let b0_delayed = Arc::new(AtomicBool::new(false));
    let b0_release = Arc::new(Notify::new());
    let b1_done = Arc::new(Notify::new());
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let b0_seen = Arc::new(AtomicBool::new(false));
    let b1_first_id = Arc::new(AtomicUsize::new(usize::MAX));
    let custom_filter: Arc<dyn PhysicalExpr> = Arc::new(NonBlockingSignalFilterExpr {
        b1_done: b1_done.clone(),
        eval_calls: eval_calls.clone(),
        b0_seen: b0_seen.clone(),
        b1_first_id: b1_first_id.clone(),
        fail_b0,
        limit_rows_to_match: 120,
    });

    // Release `b0`'s async batch future ONLY AFTER `b1` has evaluated and had
    // time to trip `apply_soft_limit` (truncating `b2`).
    let releaser = tokio::spawn({
        let b1_done = b1_done.clone();
        let b0_release = b0_release.clone();
        async move {
            tokio::time::timeout(Duration::from_secs(5), b1_done.notified())
                .await
                .expect("b1 must evaluate concurrently while b0 is delayed asynchronously");
            tokio::time::sleep(Duration::from_millis(40)).await;
            b0_release.notify_one();
        }
    });

    // Delay `b0`'s batch future asynchronously (outside `spawn_cpu`) while `b1`
    // runs concurrently inside `TryBuffered(2)`.
    let (frs, metrics_set, adaptive) =
        build_adaptive_test_stream(dataset, custom_filter, 15_000, Some(340 * 1024), 4, 101, {
            let b0_delayed = b0_delayed.clone();
            let b0_release = b0_release.clone();
            move |b0_fut| {
                let b0_delayed = b0_delayed.clone();
                let b0_release = b0_release.clone();
                async move {
                    b0_delayed.store(true, Ordering::SeqCst);
                    tokio::time::timeout(Duration::from_secs(5), b0_release.notified())
                        .await
                        .expect("b0 async release must fire without stalling");
                    b0_fut.await
                }
                .boxed()
            }
        });

    let stream = frs.get_stream(&metrics_set, 0);
    let schema = stream.schema();
    let collected: datafusion::common::Result<Vec<RecordBatch>> = stream.try_collect().await;
    drop(frs);
    releaser.await.expect("releaser task must complete cleanly");

    // Wait for any aborted tight-budget `SpawnedTask` to finish dropping its
    // `ProbeGuard` so `finalize_probe()` completes deterministically.
    tokio::time::timeout(Duration::from_secs(2), adaptive.wait_probe_released())
        .await
        .expect("probe must finalize after stream drop");

    assert!(
        b0_delayed.load(Ordering::SeqCst),
        "b0 async delay gate must have fired"
    );
    assert_eq!(
        guard.blocked_hits(),
        0,
        "Fragment 1 must never be admitted on either ok or error partial-probe path"
    );
    assert!(
        b0_seen.load(Ordering::SeqCst),
        "b0 must have been evaluated"
    );

    if fail_b0 {
        let err = collected.expect_err("injected b0 error must propagate in order");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("injected b0 failure"),
            "expected injected b0 error, got: {msg}"
        );
        assert!(
            !msg.contains("Fragment 1 must never open"),
            "Fragment 1 must never open on b0 error: {msg}"
        );
        assert!(!adaptive.is_probe_satisfied());
    } else {
        let batches = collected.expect("scan must succeed without opening Fragment 1");
        let batch = concat_batches(&schema, &batches).unwrap();
        assert_eq!(batch.num_rows(), 101);
        let ids = batch["id"].as_primitive::<UInt32Type>().values();
        let expected_start = b1_first_id.load(Ordering::SeqCst) as u32;
        assert!(
            expected_start > 0 && expected_start != u32::MAX,
            "expected b1 start id > 0, got {expected_start}"
        );
        let expected_ids: Vec<u32> = (expected_start..expected_start + 101).collect();
        assert_eq!(
            ids.as_ref(),
            expected_ids.as_slice(),
            "output IDs must match exact expected ordered range from b1"
        );
        assert!(
            adaptive.is_admission_closed(),
            "admission must be closed on all ok paths (satisfied={}, limit_reached={})",
            adaptive.is_probe_satisfied(),
            adaptive.is_limit_reached(),
        );
        if require_probe_satisfied {
            assert!(
                adaptive.is_probe_satisfied(),
                "expected probe_satisfied=true (released={}, limit_reached={}, eval_calls={}, rows_scanned={})",
                adaptive.is_probe_released(),
                adaptive.is_limit_reached(),
                eval_calls.load(Ordering::SeqCst),
                metric_count(&metrics_set.clone_inner(), ROWS_SCANNED_METRIC),
            );
        }
        assert_eq!(
            metric_count(&metrics_set.clone_inner(), FRAGMENTS_SCANNED_METRIC),
            1,
            "only Fragment 0 may be scanned"
        );
        assert!(
            metric_count(&metrics_set.clone_inner(), ROWS_SCANNED_METRIC) < 15_000,
            "soft_limit must truncate b2 before scanning all 15000 probe rows (scanned={}, eval_calls={})",
            metric_count(&metrics_set.clone_inner(), ROWS_SCANNED_METRIC),
            eval_calls.load(Ordering::SeqCst),
        );
    }
}

#[rstest]
#[case::non_budgeted(None)]
#[case::budgeted(Some(2 * 1024 * 1024))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_max_readahead_one_advances_across_fragments_both_paths(
    #[case] budget_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let _written = write_multi_fragment_dataset(&uri, 6, 1024, false).await;
    let ds = open_with_budget(&uri, budget_bytes).await;

    // 16 MiB io_buffer_size resolves to max_readahead = 1 via read_defaults.rs.
    let fp = filter_plan_for(&ds, "id >= 3000").await;
    let options = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp)
        .with_batch_size(256)
        .with_io_buffer_size(16 * 1024 * 1024)
        .with_scan_range_after_filter(0..50)
        .unwrap();
    let plan = FilteredReadExec::try_new(ds.clone(), options, None).unwrap();

    let ids = tokio::time::timeout(Duration::from_secs(10), execute_plan_ids(&plan))
        .await
        .expect("max_readahead = 1 must never stall");
    let expected: Vec<u32> = (3000..3050).collect();
    assert_eq!(ids, expected);
}

#[rstest]
#[case::tail_skewed_unrestricted(None, "id >= 21504", 0..101)]
#[case::tail_skewed_budgeted(Some(2 * 1024 * 1024), "id >= 21504", 0..101)]
#[case::cluster_40_drought(None, "id < 40 OR id >= 23552", 0..101)]
#[case::cluster_100_drought(None, "id < 100 OR id >= 23552", 0..101)]
#[case::cluster_100_drought_budgeted(Some(2 * 1024 * 1024), "id < 100 OR id >= 23552", 0..101)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_selective_tail_skewed_and_drought_recovery(
    #[case] budget_bytes: Option<u64>,
    #[case] filter_sql: &str,
    #[case] range: Range<u64>,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let _written = write_multi_fragment_dataset(&uri, 24, 1024, false).await;
    let ds = open_with_budget(&uri, budget_bytes).await;

    let fp = filter_plan_for(&ds, filter_sql).await;
    let adaptive_opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp.clone())
        .with_batch_size(256)
        .with_scan_range_after_filter(range.clone())
        .unwrap();
    let static_opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp)
        .with_batch_size(256)
        .with_fragment_readahead(24)
        .with_scan_range_after_filter(range)
        .unwrap();

    let adaptive_plan = FilteredReadExec::try_new(ds.clone(), adaptive_opts, None).unwrap();
    let static_plan = FilteredReadExec::try_new(ds.clone(), static_opts, None).unwrap();

    let adaptive_ids =
        tokio::time::timeout(Duration::from_secs(10), execute_plan_ids(&adaptive_plan))
            .await
            .expect("adaptive scan must complete promptly");
    let static_ids = execute_plan_ids(&static_plan).await;
    assert_eq!(adaptive_ids, static_ids);
    assert_eq!(adaptive_ids.len(), 101);
}

#[rstest]
#[case::non_budgeted(None)]
#[case::budgeted(Some(2 * 1024 * 1024))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_with_plan_physical_windows_and_edge_cases(#[case] budget_bytes: Option<u64>) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let _written = write_multi_fragment_dataset(&uri, 6, 1024, true).await;
    let ds = open_with_budget(&uri, budget_bytes).await;

    // 1. Multi-window `PhysicalReadWindows` with deletions (> 64k rows/fragment)
    // so `fragment_scope.rs` retains `physical_selection = Some(...)` instead
    // of collapsing to an ordinary range.
    let pw_dir = TempStrDir::default();
    let pw_uri = file_object_store_uri(&pw_dir);
    let mut pw_ds = Arc::try_unwrap(write_multi_fragment_dataset(&pw_uri, 2, 70_000, false).await)
        .unwrap_or_else(|arc| (*arc).clone());
    pw_ds.delete("id % 20 = 0").await.unwrap();
    let pw_ds = open_with_budget(&pw_uri, budget_bytes).await;
    assert!(pw_ds.fragments()[0].deletion_file.is_some());

    let mut pw_rows = RowAddrTreeMap::new();
    pw_rows.insert_fragment(0);
    pw_rows.insert_fragment(1);
    let pw_planner = Planner::new(Arc::new(arrow_schema::Schema::from(pw_ds.schema())));
    // Selective match spanning across physical windows (> 65,536) and Fragment 1.
    let pw_expr = Arc::new(
        pw_planner
            .optimize_expr(
                pw_planner
                    .parse_filter("id >= 68000 AND id % 2 = 0")
                    .unwrap(),
            )
            .unwrap(),
    );
    let mut pw_filters = HashMap::new();
    pw_filters.insert(0u32, pw_expr.clone());
    pw_filters.insert(1u32, pw_expr);
    let pw_opts = FilteredReadOptions::basic_full_read(&pw_ds).with_batch_size(2048);
    let pw_exec = FilteredReadExec::try_new(pw_ds.clone(), pw_opts, None)
        .unwrap()
        .with_plan(FilteredReadPlan {
            rows: pw_rows,
            filters: pw_filters,
            scan_range_after_filter: Some(10..1200),
        })
        .await
        .unwrap();
    let pw_ids = execute_plan_ids(&pw_exec).await;
    let pw_expected: Vec<u32> = (68_000..140_000)
        .filter(|i| i % 20 != 0 && i % 2 == 0)
        .skip(10)
        .take(1190)
        .collect();
    assert_eq!(pw_ids, pw_expected);

    // 2. `with_plan` under MultiplePartitions(2) -> adaptive disabled, all partitions drain
    let mut rows = RowAddrTreeMap::new();
    for frag_id in 0..6u32 {
        rows.insert_fragment(frag_id);
    }
    let planner = Planner::new(Arc::new(arrow_schema::Schema::from(ds.schema())));
    let broad_expr = Arc::new(
        planner
            .optimize_expr(planner.parse_filter("id % 2 = 0").unwrap())
            .unwrap(),
    );
    let mut filters = HashMap::new();
    for frag_id in 0..6u32 {
        filters.insert(frag_id, broad_expr.clone());
    }
    let mp_opts = FilteredReadOptions::basic_full_read(&ds)
        .with_batch_size(256)
        .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(2));
    let mp_exec = FilteredReadExec::try_new(ds.clone(), mp_opts, None)
        .unwrap()
        .with_plan(FilteredReadPlan {
            rows,
            filters,
            scan_range_after_filter: None,
        })
        .await
        .unwrap();
    let mut all_mp_ids = Vec::new();
    for p in 0..2 {
        let stream = mp_exec
            .execute(p, Arc::new(TaskContext::default()))
            .unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        for b in batches {
            all_mp_ids.extend_from_slice(b["id"].as_primitive::<UInt32Type>().values());
        }
    }
    all_mp_ids.sort_unstable();
    let expected_all: Vec<u32> = (0..6144).filter(|i| i % 2 == 0).collect();
    assert_eq!(all_mp_ids, expected_all);

    // 3. Deep offset (F_min > 1)
    let fp = filter_plan_for(&ds, "id % 2 = 0").await;
    let deep_opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp.clone())
        .with_batch_size(256)
        .with_scan_range_after_filter(2000..2050)
        .unwrap();
    let deep_plan = FilteredReadExec::try_new(ds.clone(), deep_opts, None).unwrap();
    let deep_ids = execute_plan_ids(&deep_plan).await;
    let expected_deep: Vec<u32> = (0..6144)
        .filter(|i| i % 2 == 0)
        .skip(2000)
        .take(50)
        .collect();
    assert_eq!(deep_ids, expected_deep);

    // 4. Empty range 0..0
    let zero_opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp.clone())
        .with_batch_size(256)
        .with_scan_range_after_filter(0..0)
        .unwrap();
    let zero_plan = FilteredReadExec::try_new(ds.clone(), zero_opts, None).unwrap();
    assert!(execute_plan_ids(&zero_plan).await.is_empty());

    // 5. Mid-probe cancellation after first physical batch under adaptive scheduling.
    // Pin to 1 decode thread so `try_buffered(1)` cannot decode ahead and resolve
    // the probe before we inspect `rows_scanned`. With 1,024 rows in Fragment 0
    // and `batch_size = 512` (`1024 <= 2 * 512`), `W_0`'s probe target is 1,024
    // rows while `batch_size_bytes = 8 KiB` splits `W_0` into multiple physical
    // batches. Guard Fragments 1..6 to positively verify adaptive scheduling
    // activates, assert `rows_scanned < 1024` before dropping the stream, and
    // verify Fragments 1..6 stay unadmitted and all read-budget reservations drain.
    let blocked_paths: Vec<String> = ds
        .fragments()
        .iter()
        .skip(1)
        .map(|f| f.files[0].path.clone())
        .collect();
    let cancel_guard = PathGuardedBackendWrapper::new(blocked_paths);
    let cancel_ds =
        Arc::new(ds.with_backend_wrappers([cancel_guard.clone() as Arc<dyn BackendWrapper>]));
    verify_guard_blocks_fragment(&cancel_ds, &cancel_guard, 1).await;

    let mut cancel_opts = FilteredReadOptions::basic_full_read(&cancel_ds)
        .with_filter_plan(fp)
        .with_batch_size(512)
        .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(1))
        .with_scan_range_after_filter(0..200)
        .unwrap();
    cancel_opts.file_reader_options = Some(FileReaderOptions {
        batch_size_bytes: Some(8 * 1024),
        ..Default::default()
    });
    let cancel_plan = FilteredReadExec::try_new(cancel_ds.clone(), cancel_opts, None).unwrap();
    let mut stream = cancel_plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap();
    let first = stream
        .try_next()
        .await
        .unwrap()
        .expect("adaptive cancellation test must yield first physical batch");
    assert!(
        first.num_rows() > 0 && first.num_rows() < 200,
        "expected first physical batch inside W_0 to be partial (< 200 rows), got {}",
        first.num_rows()
    );
    let scanned_before_cancel = metric_count(&cancel_plan.metrics().unwrap(), ROWS_SCANNED_METRIC);
    assert!(
        scanned_before_cancel > 0 && scanned_before_cancel < 1024,
        "expected mid-probe cancellation before scanning full W_0 probe target (1024 rows), got {scanned_before_cancel}"
    );
    drop(stream);
    drop(cancel_plan);

    if let Some(budget) = cancel_ds.session.read_budget() {
        tokio::time::timeout(Duration::from_secs(5), async {
            while budget.reserved_bytes() > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("all read-budget reservations must release after mid-probe cancellation");
        assert_eq!(budget.reserved_bytes(), 0);
    } else {
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert_eq!(
        cancel_guard.blocked_hits(),
        0,
        "adaptive scheduling must activate and never admit Fragments 1..5 before or after mid-probe cancellation"
    );
}

#[rstest]
#[case::single_thread(1)]
#[case::eight_threads(8)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_budgeted_unit_splitter_unknown_width_threads(#[case] num_threads: usize) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let _written = write_multi_fragment_dataset(&uri, 8, 2048, true).await;
    let ds = open_with_budget(&uri, Some(256 * 1024)).await;

    let fp = filter_plan_for(&ds, "id % 10 = 0").await;
    let opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp)
        .with_batch_size(1024)
        .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(
            num_threads,
        ))
        .with_scan_range_after_filter(0..150)
        .unwrap();
    let plan = FilteredReadExec::try_new(ds.clone(), opts, None).unwrap();
    let ids = tokio::time::timeout(Duration::from_secs(10), execute_plan_ids(&plan))
        .await
        .expect("budgeted UnitSplitter unknown-width probe must complete");
    let expected: Vec<u32> = (0..16384).filter(|i| i % 10 == 0).take(150).collect();
    assert_eq!(ids, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_leading_all_deleted_fragments_and_with_deleted_rows() {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let mut ds = Arc::try_unwrap(write_multi_fragment_dataset(&uri, 6, 512, false).await)
        .unwrap_or_else(|arc| (*arc).clone());
    // Delete all rows in Fragments 0, 1, 2 (ids 0..1536).
    ds.delete("id < 1536").await.unwrap();
    let ds = Arc::new(ds);

    let fp = filter_plan_for(&ds, "id % 2 = 0").await;
    let opts = FilteredReadOptions::basic_full_read(&ds)
        .with_filter_plan(fp)
        .with_batch_size(256)
        .with_scan_range_after_filter(0..50)
        .unwrap();
    let plan = FilteredReadExec::try_new(ds.clone(), opts, None).unwrap();
    let ids = tokio::time::timeout(Duration::from_secs(10), execute_plan_ids(&plan))
        .await
        .expect("leading deleted fragments must not stall");
    let expected: Vec<u32> = (1536..3072).filter(|i| i % 2 == 0).take(50).collect();
    assert_eq!(ids, expected);

    // Also test with_deleted_rows via with_plan + scan_range_after_filter.
    let dir2 = TempStrDir::default();
    let uri2 = file_object_store_uri(&dir2);
    let mut ds2 = Arc::try_unwrap(write_multi_fragment_dataset(&uri2, 4, 512, false).await)
        .unwrap_or_else(|arc| (*arc).clone());
    ds2.delete("id < 50").await.unwrap();
    let ds2 = Arc::new(ds2);
    let mut rows2 = RowAddrTreeMap::new();
    for frag_id in 0..4u32 {
        rows2.insert_fragment(frag_id);
    }
    let planner2 = Planner::new(Arc::new(arrow_schema::Schema::from(ds2.schema())));
    let expr2 = Arc::new(
        planner2
            .optimize_expr(planner2.parse_filter("id % 2 = 0").unwrap())
            .unwrap(),
    );
    let mut filters2 = HashMap::new();
    for frag_id in 0..4u32 {
        filters2.insert(frag_id, expr2.clone());
    }
    let opts2 = FilteredReadOptions::basic_full_read(&ds2)
        .with_batch_size(256)
        .with_deleted_rows()
        .unwrap();
    let plan2 = FilteredReadExec::try_new(ds2.clone(), opts2, None)
        .unwrap()
        .with_plan(FilteredReadPlan {
            rows: rows2,
            filters: filters2,
            scan_range_after_filter: Some(0..40),
        })
        .await
        .unwrap();
    let ids2 = execute_plan_ids(&plan2).await;
    let expected2: Vec<u32> = (0..2048).filter(|i| i % 2 == 0).take(40).collect();
    assert_eq!(ids2, expected2);
}

/// Variable-width early UTF-8 regression: exercises actual early `Utf8`
/// decoding (`MaterializationStyle::AllEarly` + `char_length(payload) > 1000`)
/// under a 128-row byte-capped physical batch boundary (`batch_size_bytes =
/// 512 KiB` on ~4 KiB strings), with deletions (`id % 7 = 0`), nonzero offset
/// (`limit(Some(45), Some(30))`), live `PathGuardedBackendWrapper` Fragment 1
/// guard, and exact ordered ID + UTF-8 payload verification across both
/// unrestricted and `ScanBudget`-bounded execution.
#[rstest]
#[case::unrestricted(None)]
#[case::budgeted(Some(8 * 1024 * 1024))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_variable_width_utf8_early_probe_deletions_and_nonzero_offset(
    #[case] budget_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let uri = file_object_store_uri(&dir);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("flag", DataType::UInt32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let num_frags = 4u32;
    let rows_per_frag = 4_096u32;
    let pad = "x".repeat(4_000);
    let mut batches = Vec::with_capacity(num_frags as usize);
    for f in 0..num_frags {
        let base = f * rows_per_frag;
        let ids: Vec<u32> = (base..base + rows_per_frag).collect();
        // Assign `flag` by *surviving live ordinal* (excluding rows deleted by
        // `id % 7 = 0` below) so the first 160 surviving live rows of every
        // fragment have `flag = 0`. Under `batch_size_bytes = 512 KiB` on
        // ~4 KiB `Utf8` rows, the initial decoded batch (~128 live rows) is
        // guaranteed to contain literally 0 matches!
        let mut live_ordinal = 0u32;
        let flags: Vec<u32> = ids
            .iter()
            .map(|&id| {
                if id % 7 == 0 {
                    0
                } else {
                    let matched = u32::from(live_ordinal >= 160 && id % 2 == 0);
                    live_ordinal += 1;
                    matched
                }
            })
            .collect();
        let payloads: Vec<String> = ids.iter().map(|&id| format!("row-{id:06}-{pad}")).collect();
        batches.push(
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(ids)),
                    Arc::new(UInt32Array::from(flags)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap(),
        );
    }
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut ds = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_frag as usize,
            max_rows_per_group: rows_per_frag as usize,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Delete ~14% of rows across all fragments including the first 128 rows and
    // the nonzero offset window.
    ds.delete("id % 7 = 0").await.unwrap();

    let base_ds = open_with_budget(&uri, budget_bytes).await;
    let frag1_path = base_ds.fragments()[1].files[0].path.clone();
    let guard = PathGuardedBackendWrapper::new(vec![frag1_path]);
    let guarded_ds =
        Arc::new(base_ds.with_backend_wrappers([guard.clone() as Arc<dyn BackendWrapper>]));

    // Positive control: prove our guard fires on a direct Fragment 1 read.
    verify_guard_blocks_fragment(&guarded_ds, &guard, 1).await;

    // Compute exact live-ordinal oracle (matching `flag == 1` above after `id % 7 = 0` deletions).
    let total_rows = num_frags * rows_per_frag;
    let mut matching_live_ids = Vec::new();
    for f in 0..num_frags {
        let base = f * rows_per_frag;
        let mut live_ord = 0u32;
        for id in base..base + rows_per_frag {
            if id % 7 != 0 {
                if live_ord >= 160 && id % 2 == 0 {
                    matching_live_ids.push(id);
                }
                live_ord += 1;
            }
        }
    }

    // Pass 0 (direct decoded-batch assertion): open Fragment 0 with the exact
    // same `AllEarly` columns (`id`, `flag`, `payload`) and `batch_size = 4096`,
    // `batch_size_bytes = 512 KiB`, and assert directly on the initial decoded
    // batch that it is byte-capped (`<= 160` rows) AND has literally 0 matches!
    {
        let mut probe_scan = guarded_ds.scan();
        probe_scan.materialization_style(MaterializationStyle::AllEarly);
        probe_scan.project(&["id", "flag", "payload"]).unwrap();
        probe_scan.batch_size(4_096);
        probe_scan.batch_size_bytes(512 * 1024);
        probe_scan.with_fragments(vec![guarded_ds.fragments()[0].clone()]);
        let mut probe_stream = probe_scan.try_into_stream().await.unwrap();
        let first_batch = probe_stream
            .next()
            .await
            .expect("Fragment 0 must yield an initial decoded batch")
            .unwrap();
        assert!(
            first_batch.num_rows() > 0 && first_batch.num_rows() <= 160,
            "initial decoded UTF-8 batch must be byte-capped to <= 160 rows, got {}",
            first_batch.num_rows()
        );
        let first_flags = first_batch["flag"].as_primitive::<UInt32Type>();
        let first_matches = (0..first_flags.len())
            .filter(|&i| first_flags.value(i) == 1)
            .count();
        assert_eq!(
            first_matches,
            0,
            "initial decoded UTF-8 batch ({} rows) must contain 0 matches",
            first_batch.num_rows()
        );
    }

    // Pass 1: Satisfied within Fragment 0's logical `W_0` despite byte-capped
    // <=160-row early UTF-8 physical batches, 0-match initial decoded batch,
    // deletions, and nonzero offset (`30..75`). Fragment 1 must NEVER be admitted.
    let mut scan = guarded_ds.scan();
    scan.materialization_style(MaterializationStyle::AllEarly);
    scan.project(&["id", "payload"]).unwrap();
    scan.filter("flag = 1 AND char_length(payload) > 1000")
        .unwrap();
    scan.batch_size(4_096);
    scan.batch_size_bytes(512 * 1024);
    scan.limit(Some(45), Some(30)).unwrap();
    let plan = scan.create_plan().await.unwrap();
    let batches: Vec<RecordBatch> = plan
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        guard.blocked_hits(),
        0,
        "Fragment 1 must never open when byte-capped early UTF-8 W_0 satisfies offset+limit"
    );

    let expected_ids: Vec<u32> = matching_live_ids
        .iter()
        .copied()
        .skip(30)
        .take(45)
        .collect();
    let mut actual_ids = Vec::new();
    for b in &batches {
        let ids = b["id"].as_primitive::<UInt32Type>();
        let payloads = b["payload"].as_string::<i32>();
        for i in 0..b.num_rows() {
            let id = ids.value(i);
            actual_ids.push(id);
            assert!(
                payloads.value(i).starts_with(&format!("row-{id:06}-")),
                "payload mismatch for id={id}"
            );
        }
    }
    assert_eq!(actual_ids, expected_ids);

    // Pass 2: Multi-fragment crossing with early UTF-8 decoding, deletions, and
    // nonzero offset (`id >= 3900` leaves < 100 live matches in Fragment 0 so
    // `offset=30, limit=120` must span Fragment 0 -> Fragment 1 cleanly).
    let unguarded_ds = open_with_budget(&uri, budget_bytes).await;
    let mut scan2 = unguarded_ds.scan();
    scan2.materialization_style(MaterializationStyle::AllEarly);
    scan2.project(&["id", "payload"]).unwrap();
    scan2
        .filter("id >= 3900 AND flag = 1 AND char_length(payload) > 1000")
        .unwrap();
    scan2.batch_size(4_096);
    scan2.batch_size_bytes(512 * 1024);
    scan2.limit(Some(120), Some(30)).unwrap();
    let plan2 = scan2.create_plan().await.unwrap();
    let batches2: Vec<RecordBatch> = plan2
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let _ = total_rows;
    let expected_ids2: Vec<u32> = matching_live_ids
        .iter()
        .copied()
        .filter(|&id| id >= 3_900)
        .skip(30)
        .take(120)
        .collect();
    let mut actual_ids2 = Vec::new();
    for b in &batches2 {
        let ids = b["id"].as_primitive::<UInt32Type>();
        let payloads = b["payload"].as_string::<i32>();
        for i in 0..b.num_rows() {
            let id = ids.value(i);
            actual_ids2.push(id);
            assert!(
                payloads.value(i).starts_with(&format!("row-{id:06}-")),
                "multi-fragment payload mismatch for id={id}"
            );
        }
    }
    assert_eq!(actual_ids2, expected_ids2);
}

#[tokio::test]
async fn test_adaptive_readahead_bypasses_single_fragment_and_unwinnable_w0_both_paths() {
    for budget_bytes in [None, Some(4 * 1024 * 1024u64)] {
        // 1) Single-fragment scan must bypass adaptive readahead completely.
        let tmp_single = tempfile::tempdir().unwrap();
        let uri_single = tmp_single.path().to_str().unwrap().to_string();
        write_multi_fragment_dataset(&uri_single, 1, 6_000, false).await;
        let ds_single = open_with_budget(&uri_single, budget_bytes).await;
        let mut scan = ds_single.scan();
        scan.project(&["id"]).unwrap();
        scan.filter("id >= 5500").unwrap();
        scan.batch_size(1_024);
        scan.limit(Some(101), None).unwrap();
        let plan = scan.create_plan().await.unwrap();
        let batches: Vec<RecordBatch> = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids: Vec<u32> = batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<UInt32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let expected: Vec<u32> = (5500..5601).collect();
        assert_eq!(ids, expected);

        // 2) Multi-fragment scan where `limit_end > batch_size` (`W_0` cannot
        // mathematically satisfy `limit_end`) must bypass adaptive readahead and
        // still return exact ordered results on both budgeted and unbudgeted paths.
        let tmp_multi = tempfile::tempdir().unwrap();
        let uri_multi = tmp_multi.path().to_str().unwrap().to_string();
        write_multi_fragment_dataset(&uri_multi, 3, 6_000, false).await;
        let ds_multi = open_with_budget(&uri_multi, budget_bytes).await;
        let mut scan2 = ds_multi.scan();
        scan2.project(&["id"]).unwrap();
        scan2.filter("id % 2 = 0").unwrap();
        scan2.batch_size(1_024);
        scan2.limit(Some(2_500), None).unwrap();
        let plan2 = scan2.create_plan().await.unwrap();
        let batches2: Vec<RecordBatch> = plan2
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids2: Vec<u32> = batches2
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<UInt32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let expected2: Vec<u32> = (0..18_000u32).filter(|x| x % 2 == 0).take(2_500).collect();
        assert_eq!(ids2, expected2);
    }
}

#[tokio::test]
async fn test_runtime_unwinnable_w0_releases_probe_immediately_both_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap().to_string();
    write_multi_fragment_dataset(&uri, 2, 6_000, false).await;

    for budget_bytes in [None, Some(4 * 1024 * 1024u64)] {
        let dataset = open_with_budget(&uri, budget_bytes).await;
        let metrics_set = ExecutionPlanMetricsSet::new();
        let global_metrics = Arc::new(FilteredReadGlobalMetrics::new(&metrics_set));

        // Sparse `selected_offsets`: only 20 live rows in `0..1024` (`W_0`),
        // with 300 live rows later in Fragment 0 (`2000..2300`).
        // `limit_end = 101` cannot possibly be satisfied by `W_0` (20 < 101).
        let mut selected = roaring::RoaringBitmap::new();
        for i in 0..20u32 {
            selected.insert(i);
        }
        for i in 2_000..2_300u32 {
            selected.insert(i);
        }
        let selected = Arc::new(selected);

        let projection = Arc::new(
            dataset
                .empty_projection()
                .union_columns(["id"], OnMissing::Error)
                .unwrap(),
        );
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_projection((*projection).clone())
            .with_batch_size(1_024)
            .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(2))
            .with_scan_range_after_filter(0..101)
            .unwrap();
        let scan_scheduler = FilteredReadStream::make_scan_scheduler(&dataset, &options);
        let base_schedulers = FilteredReadStream::make_base_schedulers(&dataset, &options);
        let output_schema = scan_output_schema(&projection, false);
        let schemas = Arc::new(FragmentReadSchemas::new(
            &dataset,
            &projection,
            output_schema,
            false,
        ));
        let frag0 = dataset.fragments()[0].clone();
        let scoped_frag0 = ScopedFragmentRead {
            fragment: Arc::new(FileFragment::new(dataset.clone(), frag0)),
            ranges: vec![0..6_000],
            all_live_rows: false,
            physical_selection: None,
            with_deleted_rows: false,
            ignore_deletions: true,
            selected_offsets: Some(selected),
            batch_size: 1_024,
            read_projection: projection.clone(),
            schemas: schemas.clone(),
            physical_filter: None,
            scan_scheduler,
            base_schedulers,
            file_reader_options: options.file_reader_options.clone(),
            priority: 0,
            fragment_id_column: None,
        };
        let state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(320), 1_024, 2, 4)
                .expect(
                    "construction activates because live 320 >= 101 and batch_size 1024 >= 101",
                );

        let opener = FragmentOpener {
            dataset: dataset.clone(),
            global_metrics: global_metrics.clone(),
            soft_limit: Some(101),
            materialization_context: BlobMaterializationContext::new(None, None),
            dynamic_pruner: None,
            pushed_dynamic_filter: None,
            adaptive: Some(state.clone()),
        };

        let task_ctx = Arc::new(TaskContext::default());
        let scan_budget = query_read_budget(&dataset.session, &task_ctx).map(|reader| {
            ScanBudget::new(
                reader,
                budget_wait_time(metrics_set.new_time(READ_BUDGET_WAIT_TIME_METRIC, 0)),
            )
        });

        let opened = opener
            .open(scoped_frag0)
            .await
            .unwrap()
            .expect("fragment 0 must not be pruned");
        let guard = state.create_probe_guard();
        if let Some(budget) = scan_budget {
            let units = opened
                .adaptive_probe_and_tail_units(budget, Some(guard))
                .await
                .unwrap();
            let unit_count = units.try_collect::<Vec<_>>().await.unwrap().len();
            assert!(unit_count > 0);
        } else {
            let stream = opened.read_all_adaptive(Some(guard)).await.unwrap();
            let futs = stream.try_collect::<Vec<_>>().await.unwrap();
            assert!(!futs.is_empty());
        }

        // Because `W_0` had only 20 live rows (< 101), opening Fragment 0 must
        // release the probe and expand `target_readahead` immediately without
        // waiting for any batch decode!
        assert!(
            state.is_probe_released(),
            "runtime unwinnable W_0 must release probe immediately"
        );
        assert!(
            !state.is_probe_satisfied(),
            "runtime unwinnable W_0 must not close admission"
        );
        assert_eq!(
            state.target_readahead(),
            2,
            "runtime unwinnable W_0 must expand target_readahead to max_bound (min(max_readahead, num_fragments)) immediately"
        );
    }
}
