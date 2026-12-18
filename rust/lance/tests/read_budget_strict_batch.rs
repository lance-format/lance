// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    fmt,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    time::Duration,
};

use arrow_array::{
    ArrayRef, Int32Array, Int64Array, RecordBatch,
    cast::AsArray,
    types::{Int32Type, Int64Type},
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult},
    execution::{
        TaskContext,
        memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation},
        runtime_env::RuntimeEnvBuilder,
    },
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions, empty::EmptyExec,
    },
};
use futures::TryStreamExt;
use lance::{
    Dataset,
    dataset::{
        ReadParams, WriteParams,
        builder::DatasetBuilder,
        scanner::{DecodedColumnWidths, MetadataRequest, PageRequest},
    },
    io::exec::{LanceScanConfig, LanceScanExec},
    session::Session,
};
use lance_core::{
    cache::LanceCache,
    utils::{memory::MemoryReserver, tempfile::TempStrDir},
};
use lance_datafusion::{exec::StrictBatchSizeExec, resources::DataFusionMemoryReserver};
use lance_encoding::{
    constants::{
        COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
        STRUCTURAL_ENCODING_MINIBLOCK,
    },
    decoder::PageEncoding,
    format::metadata::{compressive_encoding::Compression, page_layout::Layout},
};
use lance_file::{
    reader::{FileReader, FileReaderOptions},
    version::{ConcreteFileVersion, LanceFileVersion},
};
use lance_io::read_budget::ReadMemoryBudget;
use lance_io::{
    object_store::ObjectStore,
    scheduler::{ScanScheduler, SchedulerConfig},
};
use rstest::rstest;

const ROWS: usize = 32 * 1024;
const LOCAL_READ_STAGE: &str = "local read buffer and task";
const REASSEMBLY_STAGE: &str = "scheduler read reassembly";
const ENCODING_REASSEMBLY_STAGE: &str = "encoding I/O reassembly";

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
    io_backing_bytes: usize,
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
        if result.is_ok()
            && matches!(
                reservation.consumer().name(),
                LOCAL_READ_STAGE | REASSEMBLY_STAGE | ENCODING_REASSEMBLY_STAGE
            )
        {
            activity.io_backing_bytes += additional;
        }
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
        let mut activity = self.activity.lock().unwrap();
        self.inner.shrink(reservation, shrink);
        if matches!(
            reservation.consumer().name(),
            LOCAL_READ_STAGE | REASSEMBLY_STAGE | ENCODING_REASSEMBLY_STAGE
        ) {
            activity.io_backing_bytes -= shrink;
        }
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
    fixture_with_fragments(directory, [fragment_rows; 2], with_wide_column, 1).await
}

async fn fixture_with_fragments(
    directory: &TempStrDir,
    fragment_rows: [usize; 2],
    with_wide_column: bool,
    budget_bytes: u64,
) -> (Dataset, Arc<Session>) {
    let batches = fragment_rows
        .into_iter()
        .scan(0, |start, count| {
            let rows = *start..*start + count;
            *start = rows.end;
            Some(rows)
        })
        .map(|rows| {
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
            max_rows_per_file: fragment_rows.into_iter().max().unwrap(),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let session =
        Arc::new(Session::default().with_read_memory_budget(ReadMemoryBudget::new(budget_bytes)));
    let dataset = DatasetBuilder::from_uri(directory.as_str())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    (dataset, session)
}

fn plain_context(pool: Arc<dyn MemoryPool>) -> TaskContext {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .build_arc()
        .unwrap();
    TaskContext::default().with_runtime(runtime)
}

fn context(pool: Arc<dyn MemoryPool>) -> Arc<TaskContext> {
    Arc::new(DataFusionMemoryReserver::configure(plain_context(pool)).unwrap())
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
async fn accounted_scan_splits_large_fragments_into_batch_sized_units() {
    const BATCH_SIZE: usize = 1024;
    const ROW_COUNTS: [usize; 2] = [4 * BATCH_SIZE, 259];
    const CAP: usize = 4 * 1024 * 1024;
    let directory = TempStrDir::default();
    let (dataset, session) =
        fixture_with_fragments(&directory, ROW_COUNTS, false, CAP as u64).await;
    assert_eq!(
        dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.physical_rows.unwrap())
            .collect::<Vec<_>>(),
        ROW_COUNTS,
    );
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(CAP));
    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let plan = plan(&dataset, BATCH_SIZE, None).await;
    let mut output = plan.execute(0, context.clone()).unwrap();
    for (batch_index, rows) in [
        BATCH_SIZE,
        BATCH_SIZE,
        BATCH_SIZE,
        BATCH_SIZE,
        ROW_COUNTS[1],
    ]
    .into_iter()
    .enumerate()
    {
        let batch = output.try_next().await.unwrap().unwrap();
        verify(&batch, batch_index * BATCH_SIZE, rows);
    }
    assert!(output.try_next().await.unwrap().is_none());
    drop((output, plan, context));
    tasks.wait().await;
    assert_eq!(session.read_budget().unwrap().reserved_bytes(), 0);
    assert_eq!(pool.reserved(), 0);
    MemoryConsumer::new("reuse scan capacity")
        .register(&pool)
        .try_grow(CAP)
        .unwrap();
}

#[rstest]
#[case::ordinary_context(false, false)]
#[case::accounted_context(true, false)]
#[case::strict_row_batching(true, true)]
#[tokio::test]
async fn ordinary_budgeted_scan_ignores_a_full_execution_pool(
    #[case] has_adapter: bool,
    #[case] is_strict: bool,
) {
    const CAP: usize = 1024 * 1024;
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, ROWS, false).await;
    let policy = session.read_budget().unwrap();
    let pool = Arc::new(RecordingPool::new(CAP));
    let context = if has_adapter {
        context(pool.clone())
    } else {
        Arc::new(plain_context(pool.clone()))
    };
    let adapter = DataFusionMemoryReserver::from_context(&context).unwrap();
    assert_eq!(adapter.is_some(), has_adapter);
    let baseline = pool.reserved();
    let first_admission = pool.activity.lock().unwrap().admissions.len();
    let competing =
        MemoryConsumer::new("downstream materialization").register(context.memory_pool());
    competing.try_grow(CAP - baseline).unwrap();

    let batch_size = if is_strict { ROWS + ROWS / 2 } else { ROWS };
    let mut scanner = dataset.scan();
    scanner
        .batch_size(batch_size)
        .strict_batch_size(is_strict)
        .batch_readahead(1)
        .fragment_readahead(1);
    let ordinary_plan = scanner.create_plan().await.unwrap();
    let mut stream = ordinary_plan.execute(0, context.clone()).unwrap();
    let mut rows = 0;
    while let Some(batch) = tokio::time::timeout(Duration::from_secs(5), stream.try_next())
        .await
        .unwrap()
        .unwrap()
    {
        let expected_rows = if is_strict {
            batch_size.min(2 * ROWS - rows)
        } else {
            batch.num_rows()
        };
        verify(&batch, rows, expected_rows);
        rows += batch.num_rows();
    }
    assert_eq!(rows, 2 * ROWS);
    drop((stream, ordinary_plan));
    assert!(policy.stats().overdrawn_bytes > 0);
    assert_eq!(policy.reserved_bytes(), 0);
    assert_eq!(pool.reserved(), CAP);
    {
        let activity = pool.activity.lock().unwrap();
        let admissions = &activity.admissions[first_admission..];
        assert_eq!(admissions.len(), 1);
        assert_eq!(admissions[0].stage, "downstream materialization");
    }

    if let Some(adapter) = adapter {
        let marked = plan(&dataset, ROWS, Some(0)).await;
        let error = match marked.execute(0, context.clone()) {
            Ok(mut output) => tokio::time::timeout(Duration::from_secs(5), output.try_next())
                .await
                .unwrap()
                .unwrap_err(),
            Err(error) => error,
        };
        assert!(error.to_string().contains("strict batch"), "{error}");
        assert_eq!(pool.reserved(), CAP);
        drop(competing);

        let mut output = marked.execute(0, context.clone()).unwrap();
        let batch = output.try_next().await.unwrap().unwrap();
        verify(&batch, 0, ROWS);
        assert!(output.try_next().await.unwrap().is_none());
        drop((batch, output, marked));
        adapter.task_group().unwrap().wait().await;
    } else {
        drop(competing);
    }
    assert_eq!(policy.reserved_bytes(), 0);
    assert_eq!(pool.reserved(), baseline);
    drop(context);
    assert_eq!(pool.reserved(), 0);
}

#[rstest]
#[case::filter("filter", "plain native local Lance 2.2 scan")]
#[case::computed_column("expression", "column projection over a local scan")]
#[case::row_address("row_address", "Int32 or Int64")]
#[tokio::test]
async fn accounted_scan_rejects_unsupported_shapes(#[case] shape: &str, #[case] reason: &str) {
    let directory = TempStrDir::default();
    let (dataset, _) = fixture(&directory, 16, false).await;
    let mut scanner = dataset.scan();
    scanner
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true);
    match shape {
        "filter" => {
            scanner.filter("id >= 4").unwrap();
        }
        "expression" => {
            scanner
                .project_with_transform(&[("next", "id + 1")])
                .unwrap();
        }
        "row_address" => {
            scanner.with_row_address();
        }
        _ => unreachable!(),
    }
    let error = scanner.create_plan().await.unwrap_err();
    assert!(
        matches!(error, lance::Error::NotSupported { .. }),
        "{error}"
    );
    assert!(error.to_string().contains(reason), "{error}");
}

#[rstest]
#[case::scanner_setter("scanner")]
#[case::scanner_reader_options("reader")]
#[case::inherited_reader_options("dataset")]
#[tokio::test]
async fn accounted_scan_rejects_byte_batch_size(#[case] source: &str) {
    let directory = TempStrDir::default();
    let (dataset, session) = fixture(&directory, 16, false).await;
    let options = FileReaderOptions {
        batch_size_bytes: Some(16),
        ..Default::default()
    };
    let dataset = if source == "dataset" {
        DatasetBuilder::from_uri(directory.as_str())
            .with_read_params(ReadParams {
                file_reader_options: Some(options.clone()),
                session: Some(session),
                ..Default::default()
            })
            .load()
            .await
            .unwrap()
    } else {
        dataset
    };
    let mut scanner = dataset.scan();
    scanner
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true);
    match source {
        "scanner" => {
            scanner.batch_size_bytes(16);
        }
        "reader" => {
            scanner.with_file_reader_options(options);
        }
        "dataset" => {}
        _ => unreachable!(),
    }
    let error = scanner.create_plan().await.unwrap_err();
    assert!(
        matches!(error, lance::Error::InvalidInput { .. }),
        "{error}"
    );
    let message = error.to_string();
    assert!(message.contains("strict_batch_size"), "{message}");
    assert!(message.contains("batch_size_bytes=16"), "{message}");
}

#[tokio::test]
async fn pagination_rejects_strict_scan_accounting() {
    let directory = TempStrDir::default();
    let (dataset, _) = fixture(&directory, 16, false).await;
    let error = dataset
        .scan()
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true)
        .paginate(PageRequest::new(NonZeroUsize::new(16).unwrap()))
        .try_into_stream_with_metadata(MetadataRequest::new())
        .await
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("cursor pagination does not support strict batch memory accounting"),
        "{error}"
    );
}

#[tokio::test]
async fn reconstructed_strict_scan_requires_an_accounted_producer_and_pool() {
    let directory = TempStrDir::default();
    let (dataset, _) = fixture(&directory, 16, false).await;
    let mut widths = DecodedColumnWidths::default();
    widths
        .insert(dataset.schema().field("id").unwrap(), 4.0)
        .unwrap();
    let mut scanner = dataset.scan();
    scanner
        .batch_size(32)
        .strict_batch_size(true)
        .with_strict_batch_memory_accounting(true)
        .with_decoded_column_widths(widths);
    let marked = scanner.create_plan().await.unwrap();
    let child = marked.children()[0].clone();
    let same_input = marked
        .clone()
        .replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let error = same_input
        .execute(0, Arc::new(plain_context(pool.clone())))
        .err()
        .unwrap();
    let error = lance::Error::from(error);
    assert!(
        matches!(error, lance::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("requires an accounted scan TaskContext")
    );

    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let unsupported = Arc::new(EmptyExec::new(marked.children()[0].schema()));
    let replaced = marked
        .replace_children(
            vec![unsupported],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
    let error = lance::Error::from(replaced.execute(0, context.clone()).err().unwrap());
    assert!(
        matches!(error, lance::Error::NotSupported { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("input cannot supply accounted scan batches")
    );

    let mut output = same_input.execute(0, context.clone()).unwrap();
    verify(&output.try_next().await.unwrap().unwrap(), 0, 32);
    assert!(output.try_next().await.unwrap().is_none());
    drop((output, context));
    tasks.wait().await;
    assert_eq!(pool.reserved(), 0);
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
    let mut source: &(dyn std::error::Error + 'static) = &error;
    loop {
        if matches!(
            source.downcast_ref::<DataFusionError>(),
            Some(DataFusionError::ResourcesExhausted(_))
        ) {
            break;
        }
        // Lance's transparent external wrapper skips the immediate inner error
        // in source(). Inspect its payload to keep the capacity type visible.
        source = source
            .downcast_ref::<lance_core::Error>()
            .and_then(lance_core::Error::external_source)
            .map(|inner| inner.as_ref() as &(dyn std::error::Error + 'static))
            .or_else(|| source.source())
            .unwrap_or_else(|| panic!("expected ResourcesExhausted, got {error:?}"));
    }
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
    assert_eq!(pool.activity.lock().unwrap().io_backing_bytes, 0);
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

#[rstest]
#[case::full_zip_without_levels(STRUCTURAL_ENCODING_FULLZIP, false, None)]
#[case::full_zip_with_validity(STRUCTURAL_ENCODING_FULLZIP, true, None)]
#[case::full_zip_with_split_io(STRUCTURAL_ENCODING_FULLZIP, false, Some(256))]
#[case::miniblock(STRUCTURAL_ENCODING_MINIBLOCK, false, None)]
#[case::miniblock_with_validity(STRUCTURAL_ENCODING_MINIBLOCK, true, None)]
#[tokio::test]
async fn flat_integer_pages_release_io_backing_before_the_output_slice(
    #[case] layout: &str,
    #[case] has_nulls: bool,
    #[case] read_chunk_size: Option<u64>,
) {
    const PAGE_ROWS: usize = 512;
    let directory = TempStrDir::default();
    let field = |name, data_type, nullable| {
        Field::new(name, data_type, nullable).with_metadata(
            [
                (STRUCTURAL_ENCODING_META_KEY.to_owned(), layout.to_owned()),
                (COMPRESSION_META_KEY.to_owned(), "none".to_owned()),
            ]
            .into(),
        )
    };
    let schema = Arc::new(Schema::new(vec![
        field("id", DataType::Int32, has_nulls),
        field("wide", DataType::Int64, false),
    ]));
    let expected_id = |row: usize| {
        if has_nulls {
            value(row)
        } else {
            Some(row as i32)
        }
    };
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter((0..PAGE_ROWS).map(expected_id))),
            Arc::new(Int64Array::from(
                (0..PAGE_ROWS)
                    .map(|row| row as i64 * 101)
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    Dataset::write(
        arrow_array::RecordBatchIterator::new([Ok(batch)], schema),
        directory.as_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let policy = Arc::new(ReadMemoryBudget::new(1));
    let dataset = DatasetBuilder::from_uri(directory.as_str())
        .with_read_params(ReadParams {
            session: Some(Arc::new(
                Session::default().with_read_memory_budget(policy.clone()),
            )),
            file_reader_options: read_chunk_size.map(|read_chunk_size| FileReaderOptions {
                read_chunk_size,
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();

    let fragments = dataset.fragments();
    let [fragment] = fragments.as_slice() else {
        panic!("expected one fragment")
    };
    let [file] = fragment.files.as_slice() else {
        panic!("expected one data file")
    };
    let scheduler = ScanScheduler::new(
        Arc::new(ObjectStore::local()),
        SchedulerConfig::new(64 * 1024),
    );
    let file = scheduler
        .open_file_for_ranges(&dataset.data_dir().join(file.path.as_str()))
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file,
        None,
        Arc::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(reader.version(), ConcreteFileVersion::V2_2);
    let columns = &reader.metadata().column_infos;
    assert_eq!(columns.len(), 2);
    for (column, width) in columns.iter().zip([32, 64]) {
        let [page] = column.page_infos.as_ref() else {
            panic!("expected one page per column")
        };
        assert_eq!(page.num_rows, PAGE_ROWS as u64);
        let PageEncoding::Structural(physical) = &page.encoding else {
            panic!("expected a structural page")
        };
        let compression = match physical.layout.as_ref().unwrap() {
            Layout::FullZipLayout(page) if layout == STRUCTURAL_ENCODING_FULLZIP => {
                assert_eq!(page.bits_rep, 0);
                assert_eq!(page.bits_def > 0, has_nulls && width == 32);
                &page.value_compression
            }
            Layout::MiniBlockLayout(page) if layout == STRUCTURAL_ENCODING_MINIBLOCK => {
                assert!(page.dictionary.is_none());
                &page.value_compression
            }
            actual => panic!("unexpected page layout {actual:?}"),
        };
        assert!(
            matches!(
                compression.as_ref().unwrap().compression.as_ref(),
                Some(Compression::Flat(flat)) if flat.bits_per_value == width
            ),
            "{compression:?}"
        );
    }
    drop((reader, scheduler));

    let cap = 1024 * 1024;
    let pool = Arc::new(RecordingPool::new(cap));
    let context = context(pool.clone());
    let tasks = DataFusionMemoryReserver::from_context(&context)
        .unwrap()
        .unwrap()
        .task_group()
        .unwrap();
    let plan = plan(&dataset, PAGE_ROWS, Some(0)).await;
    let mut output = plan.execute(0, context.clone()).unwrap();
    let batch = output.try_next().await.unwrap().unwrap();
    assert_eq!(batch.num_rows(), PAGE_ROWS);
    assert!(
        batch["id"]
            .as_primitive::<Int32Type>()
            .iter()
            .eq((0..PAGE_ROWS).map(expected_id))
    );
    let slice = batch.slice(PAGE_ROWS - 2, 1);
    assert!(output.try_next().await.unwrap().is_none());
    drop((output, plan, batch, context, dataset));
    tasks.wait().await;
    assert_eq!(policy.reserved_bytes(), 0);
    {
        let activity = pool.activity.lock().unwrap();
        assert!(
            activity
                .admissions
                .iter()
                .any(|entry| entry.stage == LOCAL_READ_STAGE && entry.accepted)
        );
        assert_eq!(
            activity
                .admissions
                .iter()
                .any(|entry| entry.stage == ENCODING_REASSEMBLY_STAGE && entry.accepted),
            read_chunk_size.is_some()
        );
        // A surviving I/O-backed values or validity view would retain an
        // I/O reservation even after draining the reader and task group.
        assert_eq!(activity.io_backing_bytes, 0);
    }
    let expected = PAGE_ROWS * (size_of::<i32>() + size_of::<i64>())
        + 2 * 512
        + usize::from(has_nulls) * (PAGE_ROWS.div_ceil(8) + 512);
    assert_eq!(pool.reserved(), expected);
    assert_eq!(
        slice["wide"].as_primitive::<Int64Type>().value(0),
        (PAGE_ROWS as i64 - 2) * 101
    );
    drop(slice);
    assert_eq!(pool.reserved(), 0);
    let pool: Arc<dyn MemoryPool> = pool;
    let reused = MemoryConsumer::new("reuse after slice").register(&pool);
    reused.try_grow(cap).unwrap();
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
