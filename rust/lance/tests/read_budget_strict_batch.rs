// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

use arrow_array::{
    ArrayRef, Int32Array, Int64Array, RecordBatch,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult},
    execution::{
        TaskContext,
        memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation},
        runtime_env::RuntimeEnvBuilder,
    },
    physical_plan::ExecutionPlan,
};
use futures::TryStreamExt;
use lance::{
    Dataset,
    dataset::{WriteParams, builder::DatasetBuilder},
    io::exec::{LanceScanConfig, LanceScanExec},
    session::Session,
};
use lance_core::utils::{memory::MemoryReserver, tempfile::TempStrDir};
use lance_datafusion::{exec::StrictBatchSizeExec, resources::DataFusionMemoryReserver};
use lance_file::version::LanceFileVersion;
use lance_io::read_budget::ReadMemoryBudget;
use rstest::rstest;

const ROWS: usize = 32 * 1024;

#[derive(Debug, Clone)]
struct Admission {
    stage: String,
    requested: usize,
    before: usize,
    accepted: bool,
}

#[derive(Debug, Default)]
struct Activity {
    admissions: Vec<Admission>,
    peak: usize,
}

#[derive(Debug)]
struct RecordingPool {
    inner: GreedyMemoryPool,
    activity: Mutex<Activity>,
}

impl RecordingPool {
    fn new(cap: usize) -> Self {
        Self {
            inner: GreedyMemoryPool::new(cap),
            activity: Mutex::default(),
        }
    }

    fn record(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
        action: impl FnOnce() -> DataFusionResult<()>,
    ) -> DataFusionResult<()> {
        let mut activity = self.activity.lock().unwrap();
        let before = self.inner.reserved();
        let result = action();
        activity.admissions.push(Admission {
            stage: reservation.consumer().name().to_owned(),
            requested: additional,
            before,
            accepted: result.is_ok(),
        });
        activity.peak = activity.peak.max(self.inner.reserved());
        result
    }
}

impl fmt::Display for RecordingPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("recorded scan pool")
    }
}

impl MemoryPool for RecordingPool {
    fn name(&self) -> &str {
        "recorded scan pool"
    }
    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.record(reservation, additional, || {
            self.inner.grow(reservation, additional);
            Ok(())
        })
        .unwrap();
    }
    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        let _activity = self.activity.lock().unwrap();
        self.inner.shrink(reservation, shrink);
    }
    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DataFusionResult<()> {
        self.record(reservation, additional, || {
            self.inner.try_grow(reservation, additional)
        })
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
}

fn value(row: usize) -> Option<i32> {
    (!row.is_multiple_of(257)).then_some(row as i32)
}

fn wide_value(row: usize) -> Option<i64> {
    value(row).map(|value| i64::from(value) << 33)
}

async fn fixture(
    directory: &TempStrDir,
    fragment_rows: usize,
    with_wide_column: bool,
) -> (Dataset, Arc<Session>) {
    let batches = (0..2)
        .map(|fragment| {
            let rows = fragment * fragment_rows..(fragment + 1) * fragment_rows;
            let column = Int32Array::from_iter(rows.clone().map(value));
            let mut columns = vec![("id", Arc::new(column) as ArrayRef)];
            if with_wide_column {
                let wide = Int64Array::from_iter(rows.map(wide_value));
                columns.push(("wide", Arc::new(wide)));
            }
            Ok(RecordBatch::try_from_iter(columns).unwrap())
        })
        .collect::<Vec<_>>();
    let schema = batches[0].as_ref().unwrap().schema();
    Dataset::write(
        arrow_array::RecordBatchIterator::new(batches, schema),
        directory.as_str(),
        Some(WriteParams {
            max_rows_per_file: fragment_rows,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let session = Arc::new(Session::default().with_read_memory_budget(ReadMemoryBudget::new(1)));
    let dataset = DatasetBuilder::from_uri(directory.as_str())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    (dataset, session)
}

fn context(pool: Arc<dyn MemoryPool>) -> Arc<TaskContext> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .build_arc()
        .unwrap();
    Arc::new(
        DataFusionMemoryReserver::configure(TaskContext::default().with_runtime(runtime)).unwrap(),
    )
}

async fn plan(dataset: &Dataset, rows: usize, fragment: Option<usize>) -> Arc<dyn ExecutionPlan> {
    let mut scanner = dataset.scan();
    scanner
        .batch_size(rows)
        .batch_readahead(1)
        .fragment_readahead(1)
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true);
    if let Some(fragment) = fragment {
        scanner.with_fragments(vec![dataset.fragments()[fragment].clone()]);
    }
    let plan = scanner.create_plan().await.unwrap();
    assert!(
        plan.downcast_ref::<StrictBatchSizeExec>().is_some(),
        "{plan:?}"
    );
    plan
}

fn verify(batch: &RecordBatch, start: usize, rows: usize) {
    assert_eq!(batch.num_rows(), rows);
    assert!(
        batch["id"]
            .as_primitive::<Int32Type>()
            .iter()
            .eq((start..start + rows).map(value))
    );
}

#[tokio::test]
async fn strict_batch_read_overdraft_obeys_hard_pool_and_retries_after_release() {
    const CAP: usize = 256 * 1024;
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, ROWS, false).await;
    let policy = session.read_budget().unwrap();
    let pool = Arc::new(RecordingPool::new(CAP));
    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let direct = MemoryConsumer::new("direct DataFusion consumer").register(context.memory_pool());
    direct.try_grow(64).unwrap();
    let baseline = pool.reserved();

    let pipeline = plan(&dataset, ROWS + 1, None).await;
    let mut output = pipeline.execute(0, context.clone()).unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), output.try_next())
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        error.to_string().contains("strict scan decoded backing"),
        "{error}"
    );
    let (refused, peak) = {
        let activity = pool.activity.lock().unwrap();
        let refused = activity
            .admissions
            .iter()
            .position(|event| !event.accepted)
            .unwrap();
        assert!(
            activity.admissions[..refused]
                .iter()
                .any(|event| event.stage == "strict batch input directory" && event.accepted)
        );
        assert!(
            activity
                .admissions
                .iter()
                .any(|event| event.stage == "direct DataFusion consumer")
        );
        (activity.admissions[refused].clone(), activity.peak)
    };
    assert!(refused.before >= baseline + ROWS * 4);
    assert!(refused.before + refused.requested > CAP);
    assert!(peak <= CAP);
    assert!(policy.stats().peak_reserved_bytes > policy.limit());

    drop((output, pipeline));
    tasks.wait().await;
    assert_eq!(policy.reserved_bytes(), 0);
    assert_eq!(pool.reserved(), baseline);
    let retry_start = pool.activity.lock().unwrap().admissions.len();
    let retry = plan(&dataset, ROWS + 1, Some(1)).await;
    let mut output = retry.execute(0, context.clone()).unwrap();
    let batch = output.try_next().await.unwrap().unwrap();
    verify(&batch, ROWS, ROWS);
    assert!(output.try_next().await.unwrap().is_none());
    assert!(
        pool.activity.lock().unwrap().admissions[retry_start..]
            .iter()
            .any(|event| event.stage == refused.stage
                && event.requested == refused.requested
                && event.accepted)
    );
    drop((batch, output, retry, direct, context));
    tasks.wait().await;
    assert_eq!(policy.reserved_bytes(), 0);
    assert_eq!(pool.reserved(), 0);
}

#[rstest]
#[case::zero_copy(false)]
#[case::concat(true)]
#[tokio::test]
async fn strict_batch_last_slice_retains_one_backing(#[case] concat: bool) {
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, ROWS, false).await;
    let pool = Arc::new(RecordingPool::new(4 * 1024 * 1024));
    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let rows = if concat { ROWS + ROWS / 2 } else { ROWS };
    let plan = plan(&dataset, rows, (!concat).then_some(0)).await;
    let mut output = plan.execute(0, context.clone()).unwrap();
    let batch = output.try_next().await.unwrap().unwrap();
    verify(&batch, 0, rows);
    let first_slice = batch.slice(0, 1);
    let last_slice = batch.slice(rows - 1, 1);
    drop(batch);

    if concat {
        let suffix = output.try_next().await.unwrap().unwrap();
        verify(&suffix, rows, 2 * ROWS - rows);
        drop(suffix);
    }
    assert!(output.try_next().await.unwrap().is_none());
    drop((output, plan, context, dataset, session));
    tasks.wait().await;

    // The values and validity buffers are already aligned for these row counts.
    // Each live buffer also retains one 512-byte wrapper charge.
    let expected = rows * size_of::<i32>() + rows.div_ceil(8) + 2 * 512;
    assert_eq!(pool.reserved(), expected);
    assert!(first_slice["id"].is_null(0));
    drop(first_slice);
    assert_eq!(pool.reserved(), expected);
    verify(&last_slice, rows - 1, 1);
    drop(last_slice);
    assert_eq!(pool.reserved(), 0);
}

#[rstest]
#[case::forwarded(ROWS, ROWS, Some(0))]
#[case::inline_concat(4096, 6144, None)]
#[case::dispatched_concat(ROWS, ROWS + ROWS / 2, None)]
#[tokio::test]
async fn strict_batch_freed_sibling_capacity_can_be_reused(
    #[case] fragment_rows: usize,
    #[case] rows: usize,
    #[case] fragment: Option<usize>,
) {
    const CAP: usize = 4 * 1024 * 1024;
    const WRAPPER: usize = 512;
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, fragment_rows, true).await;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(CAP));
    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let pipeline = plan(&dataset, rows, fragment).await;
    let mut output = pipeline.execute(0, context.clone()).unwrap();
    let batch = output.try_next().await.unwrap().unwrap();
    assert_eq!(batch.num_rows(), rows);
    let narrow = batch["id"].slice(255, 4);
    let wide = batch["wide"].slice(255, 4);
    assert!(
        narrow
            .as_primitive::<Int32Type>()
            .iter()
            .eq((255..259).map(value))
    );
    assert!(
        wide.as_primitive::<Int64Type>()
            .iter()
            .eq((255..259).map(wide_value))
    );
    drop(batch);
    if fragment.is_none() {
        let suffix = output.try_next().await.unwrap().unwrap();
        verify(&suffix, rows, 2 * fragment_rows - rows);
    }
    assert!(output.try_next().await.unwrap().is_none());
    drop((output, pipeline, context, dataset, session));
    tasks.wait().await;

    // All these row counts align both fixture buffers to 64 bytes. Each
    // nullable column contributes one values wrapper and one bitmap wrapper.
    let bitmap = rows.div_ceil(8);
    let narrow_bytes = rows * size_of::<i32>() + bitmap + 2 * WRAPPER;
    let wide_payload = rows * size_of::<i64>() + bitmap;
    let wide_bytes = wide_payload + 2 * WRAPPER;
    let both = pool.reserved();
    let blocker = MemoryConsumer::new("fill remaining scan pool").register(&pool);
    blocker.try_grow(CAP - both).unwrap();
    let reuse = MemoryConsumer::new("reuse freed column capacity").register(&pool);
    let refusal = reuse.try_grow(wide_payload).unwrap_err();
    assert!(matches!(refusal, DataFusionError::ResourcesExhausted(_)));
    assert!(refusal.to_string().contains("reuse freed column capacity"));

    drop(wide);
    reuse.try_grow(wide_payload).unwrap_or_else(|error| {
        panic!("freed sibling capacity should be available with the narrow slice alive: {error}")
    });
    assert_eq!(both, narrow_bytes + wide_bytes);
    drop((reuse, blocker));
    assert_eq!(pool.reserved(), narrow_bytes);
    assert!(narrow.is_null(2));
    drop(narrow);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn scan_config_accepts_an_exhaustive_downstream_literal() {
    let directory = TempStrDir::default();
    let (dataset, _) = fixture(&directory, 16, false).await;
    let dataset = Arc::new(dataset);
    let config = LanceScanConfig {
        batch_size: 16,
        batch_readahead: 1,
        fragment_readahead: Some(1),
        io_buffer_size: 1024 * 1024,
        materialization_readahead_bytes: None,
        with_row_id: false,
        with_row_address: false,
        with_row_last_updated_at_version: false,
        with_row_created_at_version: false,
        with_make_deletions_null: false,
        ordered_output: true,
        file_reader_options: None,
        parallelism_cap: None,
    };
    let plan = LanceScanExec::new(
        dataset.clone(),
        dataset.fragments().clone(),
        None,
        Arc::new(dataset.schema().clone()),
        config,
    );
    assert_eq!(plan.config().batch_size, 16);
}

#[tokio::test]
async fn strict_batch_scanner_creates_accounted_context() {
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, ROWS, false).await;
    let mut scanner = dataset.scan();
    scanner
        .batch_size(ROWS + 1)
        .batch_readahead(1)
        .fragment_readahead(1)
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true);
    let mut output = scanner.try_into_stream().await.unwrap();
    verify(&output.try_next().await.unwrap().unwrap(), 0, ROWS + 1);
    verify(
        &output.try_next().await.unwrap().unwrap(),
        ROWS + 1,
        ROWS - 1,
    );
    assert!(output.try_next().await.unwrap().is_none());
    assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
}
