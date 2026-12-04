// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reads under a session read memory limit return what unlimited reads return,
//! for every file version, column shape, page size, limit and batch size, alone
//! and concurrently, and release everything they reserve, including when they
//! are cancelled or fail.

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{
    ArrayRef, BinaryArray, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ID;
use lance_core::datatypes::{BlobHandling, OnMissing};
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{ArrayGenerator, ArrayGeneratorExt, ByteCount, array, gen_batch};
use lance_file::version::LanceFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::object_store::ObjectStoreParams;
use lance_io::read_budget::{QueryId, ReadMemoryBudget};
use lance_io::utils::tracking_store::IoStats;
use rand::{RngCore, SeedableRng};
use rstest::rstest;

use super::dataset_scanner_read::v2_blob_array;
use crate::Dataset;
use crate::blob::blob_field;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::fragment::FragReadConfig;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{ProjectionRequest, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode, io_buffer_size,
};
use crate::io::exec::{LanceScanConfig, LanceScanExec, TakeExec};
use crate::session::Session;
use crate::utils::test::{DatagenExt, FailingProxyStore, FragmentCount, FragmentRowCount};

/// The shapes of column the read budget is checked against.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Int,
    Utf8,
    VarBinary,
    FixedBinary,
    ListOfBinary,
    Vector,
    Struct,
    LargeBinary,
    /// Few distinct strings, dictionary encoded.
    LowCardinality,
    AllNull,
}

impl Shape {
    /// The column's generator and the rows of a table of a few MB.
    fn generator(self) -> (Box<dyn ArrayGenerator>, u64) {
        match self {
            Self::Int => (array::step::<Int32Type>(), 64 * 1024),
            Self::Utf8 => (array::rand_utf8(ByteCount::from(100), false), 16 * 1024),
            Self::VarBinary => (
                array::rand_varbin(ByteCount::from(1), ByteCount::from(8192)),
                2048,
            ),
            Self::FixedBinary => (array::rand_fixedbin(ByteCount::from(2048), true), 4096),
            Self::ListOfBinary => (
                array::rand_list_any(array::rand_fixedbin(ByteCount::from(4096), true), false),
                1024,
            ),
            Self::Vector => (array::rand_vec::<Float32Type>(128.into()), 8192),
            Self::Struct => (
                array::rand_struct(Fields::from(vec![
                    Field::new("a", DataType::Int32, true),
                    Field::new("b", DataType::Utf8, true),
                ])),
                16 * 1024,
            ),
            Self::LowCardinality => (
                array::cycle_utf8_literals(&["red", "green", "blue", "yellow"]),
                64 * 1024,
            ),
            Self::AllNull => (
                array::rand_utf8(ByteCount::from(100), false).with_random_nulls(1.0),
                16 * 1024,
            ),
            // Rows larger than the tighter limits below.
            Self::LargeBinary => (
                array::rand_varbin(ByteCount::from(256 * 1024), ByteCount::from(1024 * 1024)),
                64,
            ),
        }
    }
}

/// Writes `id` and a `value` column of `shape` in `fragments` fragments.
async fn write(
    dir: &str,
    version: LanceFileVersion,
    shape: Shape,
    fragments: u32,
    max_page_bytes: Option<u64>,
) -> u64 {
    let (generator, rows) = shape.generator();
    let rows_per_fragment = (rows / fragments as u64).max(1) as u32;
    let params = WriteParams {
        max_rows_per_file: rows_per_fragment as usize,
        data_storage_version: Some(version),
        file_writer_options: max_page_bytes.map(|max_page_bytes| FileWriterOptions {
            max_page_bytes: Some(max_page_bytes),
            data_cache_bytes: Some(max_page_bytes),
            ..Default::default()
        }),
        ..Default::default()
    };
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", generator)
        .into_dataset_with_params(
            dir,
            FragmentCount::from(fragments),
            FragmentRowCount::from(rows_per_fragment),
            Some(params),
        )
        .await
        .unwrap();
    rows_per_fragment as u64 * fragments as u64
}

pub(super) async fn open(dir: &str, limit: Option<u64>) -> Arc<Dataset> {
    let mut session = Session::default();
    if let Some(limit) = limit {
        session = session.with_read_memory_limit(limit);
    }
    // Through the object store, as remote storage is read, rather than the
    // local file reader.
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap();
    Arc::new(dataset)
}

/// The rows of `batches` in `id` order, so reads that return rows in any
/// order or batching compare equal.
fn by_id(batches: Vec<RecordBatch>) -> Option<RecordBatch> {
    let schema = batches.first()?.schema();
    let batch = concat_batches(&schema, &batches).unwrap();
    let order = sort_to_indices(&batch["id"], None, None).unwrap();
    Some(take_record_batch(&batch, &order).unwrap())
}

fn context() -> Arc<TaskContext> {
    Arc::new(TaskContext::default())
}

/// A whole-fragment scan of `columns` (all when `None`) through `LanceScanExec`.
fn fragment_scan(
    dataset: &Arc<Dataset>,
    columns: Option<&[&str]>,
    config: LanceScanConfig,
) -> LanceScanExec {
    let schema = match columns {
        Some(columns) => dataset.schema().project(columns).unwrap(),
        None => dataset.schema().clone(),
    };
    LanceScanExec::new(
        dataset.clone(),
        dataset.fragments().clone(),
        None,
        Arc::new(schema),
        config,
    )
}

async fn collect(plan: &dyn ExecutionPlan) -> Vec<RecordBatch> {
    plan.execute(0, context())
        .unwrap()
        .try_collect()
        .await
        .unwrap()
}

/// What `read` returns, and the storage requests it makes on `dataset`.
pub(super) async fn with_io_stats<T>(
    dataset: &Dataset,
    read: impl std::future::Future<Output = T>,
) -> (T, IoStats) {
    dataset.table_state.object_store.io_stats_incremental();
    let result = read.await;
    (
        result,
        dataset.table_state.object_store.io_stats_incremental(),
    )
}

/// Fails the test if `read` does not finish in `secs` seconds.
pub(super) async fn within<T>(secs: u64, read: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(secs), read)
        .await
        .expect("a budgeted read hung")
}

/// The read paths a budget governs.
#[derive(Clone, Copy, Debug)]
enum Read {
    /// A full scan.
    Scan,
    /// A filtered scan that loads `value` only for matching rows.
    FilteredScan,
    /// A scan with a limit and an offset.
    LimitedScan,
    /// `Dataset::take` of scattered rows, with duplicates and out of order.
    Take,
    /// A whole-fragment scan through `LanceScanExec`.
    FragmentScan,
    /// Row addresses from a scan, then `value` through `TakeExec`.
    TakeExec,
    /// A filtered read split into partitions read at once.
    Partitions,
}

const READS: [Read; 7] = [
    Read::Scan,
    Read::FilteredScan,
    Read::LimitedScan,
    Read::Take,
    Read::FragmentScan,
    Read::TakeExec,
    Read::Partitions,
];

async fn read(dataset: &Arc<Dataset>, read: Read, batch_size: usize, rows: u64) -> RecordBatch {
    let batches: Vec<RecordBatch> = match read {
        Read::Scan | Read::FilteredScan | Read::LimitedScan => {
            let mut scanner = dataset.scan();
            scanner
                .batch_size(batch_size)
                .project(&["id", "value"])
                .unwrap();
            match read {
                Read::FilteredScan => {
                    scanner.filter("id % 7 = 3").unwrap();
                }
                Read::LimitedScan => {
                    scanner.limit(Some(10), Some(5)).unwrap();
                }
                _ => {}
            }
            vec![scanner.try_into_batch().await.unwrap()]
        }
        Read::Take => {
            // Rows that exist after any deletions.
            let rows = rows.min(dataset.count_rows(None).await.unwrap() as u64);
            let mut rows: Vec<u64> = (0..rows).step_by(13).collect();
            rows.reverse();
            rows.extend_from_slice(&[0, 0, rows[0]]);
            let projection = ProjectionRequest::from_columns(["id", "value"], dataset.schema());
            // In request order: compared as is, not sorted.
            return dataset.take(&rows, projection).await.unwrap();
        }
        Read::FragmentScan => {
            let config = LanceScanConfig {
                batch_size,
                ..Default::default()
            };
            collect(&fragment_scan(dataset, Some(&["id", "value"]), config)).await
        }
        Read::TakeExec => collect(&take_exec(dataset, dataset, batch_size))
            .await
            .into_iter()
            .map(|batch| {
                let schema = batch.schema();
                let columns = [
                    schema.index_of("id").unwrap(),
                    schema.index_of("value").unwrap(),
                ];
                batch.project(&columns).unwrap()
            })
            .collect(),
        Read::Partitions => {
            let mut options = FilteredReadOptions::basic_full_read(dataset)
                .with_batch_size(batch_size as u32)
                .with_projection(
                    dataset
                        .empty_projection()
                        .union_columns(["id", "value"], lance_core::datatypes::OnMissing::Error)
                        .unwrap(),
                );
            options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(3);
            let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
            let context = context();
            let partitions = futures::future::try_join_all((0..3).map(|partition| {
                plan.execute(partition, context.clone())
                    .unwrap()
                    .try_collect::<Vec<_>>()
            }))
            .await
            .unwrap();
            partitions.into_iter().flatten().collect()
        }
    };
    by_id(batches).unwrap_or_else(|| RecordBatch::new_empty(Arc::new(dataset.schema().into())))
}

/// `TakeExec` of `value` on `dataset`, for the row addresses of a scan of
/// `input`.
fn take_exec(input: &Arc<Dataset>, dataset: &Arc<Dataset>, batch_size: usize) -> TakeExec {
    let config = LanceScanConfig {
        batch_size,
        with_row_address: true,
        ..Default::default()
    };
    let scan = fragment_scan(input, Some(&["id"]), config);
    let value = dataset
        .empty_projection()
        .union_column("value", OnMissing::Error)
        .unwrap();
    TakeExec::try_new(dataset.clone(), Arc::new(scan), value)
        .unwrap()
        .unwrap()
}

pub(super) async fn read_all(
    dataset: &Arc<Dataset>,
    batch_size: usize,
    rows: u64,
) -> Vec<RecordBatch> {
    let mut results = Vec::new();
    for kind in READS {
        results.push(read(dataset, kind, batch_size, rows).await);
    }
    results
}

pub(super) fn assert_released(dataset: &Dataset) {
    let budget = dataset.session.read_budget().unwrap();
    assert_eq!(budget.reserved_bytes(), 0, "a read kept a reservation");
    assert_eq!(
        budget.waiting_readers(),
        0,
        "a read left an admission waiting"
    );
}

/// Waits until at least `count` admissions wait for memory.
async fn wait_for_waiters(budget: &ReadMemoryBudget, count: usize) {
    within(30, async {
        while budget.waiting_readers() < count {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}

/// Waits for spawned reads of dropped streams to wind down and release.
pub(super) async fn assert_released_eventually(dataset: &Dataset) {
    let budget = dataset.session.read_budget().unwrap();
    for _ in 0..1000 {
        if budget.reserved_bytes() == 0 && budget.waiting_readers() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!(
        "{} bytes stayed reserved and {} admissions waiting",
        budget.reserved_bytes(),
        budget.waiting_readers()
    );
}

/// Every read path, run at once, returns exactly what it returns without a
/// limit, for every file version and column shape, when every unit overdraws.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_match_unbudgeted(
    #[values(
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2,
        LanceFileVersion::V2_3
    )]
    version: LanceFileVersion,
    #[values(
        Shape::Int,
        Shape::Utf8,
        Shape::VarBinary,
        Shape::FixedBinary,
        Shape::ListOfBinary,
        Shape::Vector,
        Shape::Struct,
        Shape::LargeBinary,
        Shape::LowCardinality,
        Shape::AllNull
    )]
    shape: Shape,
) {
    let dir = TempStrDir::default();
    let rows = write(&dir, version, shape, 4, None).await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open(&dir, Some(1)).await;
    within(300, async {
        let concurrent = futures::future::join_all(READS.iter().map(|kind| {
            let dataset = dataset.clone();
            async move { read(&dataset, *kind, 1024, rows).await }
        }))
        .await;
        assert_eq!(concurrent, expected);
    })
    .await;
    assert_released(&dataset);
}

/// Each read path reserves memory under a read memory limit. `TakeExec` takes its row
/// addresses from an unlimited scan, so only the take can reserve.
#[rstest]
#[case::scan(Read::Scan)]
#[case::filtered_scan(Read::FilteredScan)]
#[case::limited_scan(Read::LimitedScan)]
#[case::take(Read::Take)]
#[case::fragment_scan(Read::FragmentScan)]
#[case::take_exec(Read::TakeExec)]
#[case::partitions(Read::Partitions)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_every_read_path_is_budgeted(#[case] kind: Read) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 4, None).await;
    let dataset = open(&dir, Some(1)).await;
    if let Read::TakeExec = kind {
        let take = take_exec(&open(&dir, None).await, &dataset, 1024);
        within(300, collect(&take)).await;
    } else {
        within(300, read(&dataset, kind, 1024, rows)).await;
    }
    let stats = dataset.session.read_budget().unwrap().stats();
    assert!(stats.peak_reserved_bytes > 0, "{kind:?} reserved nothing");
    assert_released(&dataset);
}

/// Compaction under a read memory limit admits each fragment it rewrites, whether every
/// fragment overdraws or they fit, and writes the same rows.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_compaction(#[values(1, 4 * 1024 * 1024)] limit: u64) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 8, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;
    let dataset = open(&dir, Some(limit)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    let mut dataset = (*dataset).clone();
    within(
        300,
        compact_files(&mut dataset, CompactionOptions::default(), None),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    assert!(
        budget.stats().peak_reserved_bytes > 0,
        "compaction read without admission"
    );
    let dataset = Arc::new(dataset);
    assert_eq!(read(&dataset, Read::Scan, 1024, rows).await, expected);
    assert_released(&dataset);
}

/// Writes `rows` rows of an id and a `payload`-byte binary value of random,
/// so incompressible, bytes.
async fn write_payloads(dir: &TempStrDir, rows: u32, payload: usize) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let source = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef,
        ),
        (
            "value",
            Arc::new(BinaryArray::from_iter_values((0..rows).map(|_| {
                let mut value = vec![0u8; payload];
                rng.fill_bytes(&mut value);
                value
            }))) as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = source.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(source)], schema),
        dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// A row-stream read of `dataset` for the row ids in `row_ids`, as one input
/// batch.
async fn read_row_ids(dataset: &Arc<Dataset>, row_ids: Vec<u64>) -> Vec<RecordBatch> {
    let input =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(row_ids)) as ArrayRef)])
            .unwrap();
    let rows =
        MemorySourceConfig::try_new_exec(&[vec![input.clone()]], input.schema(), None).unwrap();
    let options = FilteredReadOptions::basic_full_read(dataset);
    let read = FilteredReadExec::try_new(dataset.clone(), options, Some(rows)).unwrap();
    within(300, collect(&read)).await
}

/// A row-stream read copies a fetched value once per repeat of its key, and
/// the expanded output is charged until it is emitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_charges_repeated_keys() {
    const PAYLOAD: usize = 64 * 1024;
    const REPEATS: usize = 64;
    let dir = TempStrDir::default();
    write_payloads(&dir, 4, PAYLOAD).await;
    let dataset = open(&dir, Some(1 << 30)).await;
    // Row address 0 of fragment 0, repeated.
    let batches = read_row_ids(&dataset, vec![0; REPEATS]).await;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        REPEATS
    );
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak >= (REPEATS * PAYLOAD) as u64,
        "{peak} bytes reserved for {REPEATS} copies of a {PAYLOAD}-byte value"
    );
    assert_released(&dataset);
}

/// Under a limit, a row-stream read splits a large input batch, so it holds
/// about one unit at a time rather than every row of the batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_row_stream_splits_large_input_batches() {
    const PAYLOAD: usize = 64 * 1024;
    const ROWS: u32 = 256;
    const LIMIT: u64 = 4 << 20;
    let dir = TempStrDir::default();
    write_payloads(&dir, ROWS, PAYLOAD).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let batches = read_row_ids(&dataset, (0..ROWS as u64).collect()).await;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        ROWS as usize
    );
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak <= LIMIT,
        "{peak} bytes reserved under a limit of {LIMIT}"
    );
    assert_released(&dataset);
}

/// Partitions of a budgeted read keep reading every unit after the plan that
/// started them is dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_outlive_their_plan() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 40, None).await;
    let dataset = open(&dir, Some(1)).await;
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_fragment_readahead(1)
        .with_projection(
            dataset
                .empty_projection()
                .union_columns(["id"], OnMissing::Error)
                .unwrap(),
        );
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(3);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let context = context();
    let partitions: Vec<_> = (0..3)
        .map(|partition| plan.execute(partition, context.clone()).unwrap())
        .collect();
    drop(plan);
    let read = within(
        300,
        futures::future::try_join_all(
            partitions
                .into_iter()
                .map(|partition| partition.try_collect::<Vec<_>>()),
        ),
    )
    .await
    .unwrap();
    let read_rows: usize = read.iter().flatten().map(RecordBatch::num_rows).sum();
    assert_eq!(read_rows as u64, rows);
    assert_released_eventually(&dataset).await;
}

/// Compaction cancelled while its reads wait for memory leaves no admission
/// waiting.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_cancelled_compaction_stops_waiting() {
    const LIMIT: u64 = 4 * 1024 * 1024;
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 8, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    // Another query holds the overdraft and the whole limit.
    let held = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(LIMIT + 1)
        .await;
    let mut compacted = (*dataset).clone();
    let compaction = tokio::spawn(async move {
        compact_files(&mut compacted, CompactionOptions::default(), None).await
    });
    wait_for_waiters(&budget, 1).await;
    assert!(!compaction.is_finished(), "compaction read without room");
    compaction.abort();
    let _ = compaction.await;
    // The overdraft is still held, so a waiting read could only have left
    // by being dropped.
    within(30, async {
        while budget.waiting_readers() > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    drop(held);
    assert_released(&dataset);
}

/// Under a read memory limit, a filtered read has no I/O buffer of its own unless one is
/// set on it: the limit's admissions already count its bytes in flight.
#[tokio::test]
async fn test_limit_replaces_the_default_io_buffer() {
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::Int, 1, None).await;
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let options = FilteredReadOptions::basic_full_read(&dataset);
    assert_eq!(io_buffer_size(&dataset, &options), Some(0));
    let options = options.with_io_buffer_size(4096);
    assert_eq!(io_buffer_size(&dataset, &options), Some(4096));
}

/// A limit that never binds makes exactly the storage requests an unlimited
/// read makes.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_unbinding_limit_adds_no_requests(
    #[values(
        Shape::Int,
        Shape::Utf8,
        Shape::VarBinary,
        Shape::FixedBinary,
        Shape::ListOfBinary,
        Shape::Vector,
        Shape::Struct,
        Shape::LargeBinary,
        Shape::LowCardinality,
        Shape::AllNull
    )]
    shape: Shape,
) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, shape, 4, None).await;
    let unbudgeted = open(&dir, None).await;
    let (expected, unbudgeted_io) =
        with_io_stats(&unbudgeted, read_all(&unbudgeted, 1024, rows)).await;
    let dataset = open(&dir, Some(u64::MAX)).await;
    let (actual, io) = with_io_stats(&dataset, within(300, read_all(&dataset, 1024, rows))).await;
    assert_eq!(actual, expected);
    assert_eq!(
        io.read_iops, unbudgeted_io.read_iops,
        "a limit that never binds added requests"
    );
    assert_released(&dataset);
}

/// A fragment whose first rows are all deleted is read in a few requests:
/// the unit cut down to measure decodes no rows, and the units after it are
/// not cut down too.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_deleted_rows_do_not_shrink_every_unit() {
    const ROWS: u32 = 20_000;
    let dir = TempStrDir::default();
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_utf8(ByteCount::from(100), false))
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(1),
            FragmentRowCount::from(ROWS),
            Some(WriteParams {
                max_rows_per_file: ROWS as usize,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .delete("id < 16000")
        .await
        .unwrap();
    let scan = |dataset: Arc<Dataset>| async move {
        let plan = fragment_scan(&dataset, None, LanceScanConfig::default());
        with_io_stats(&dataset, within(300, collect(&plan))).await
    };
    let (expected, unbudgeted_io) = scan(open(&dir, None).await).await;
    // A fragment many units of this limit would not be measured whole.
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let (actual, io) = scan(dataset.clone()).await;
    assert_eq!(by_id(actual), by_id(expected));
    assert!(
        io.read_iops <= unbudgeted_io.read_iops + 16,
        "{} requests under a limit, {} without",
        io.read_iops,
        unbudgeted_io.read_iops
    );
    assert_released(&dataset);
}

/// Sessions given the same budget share one limit.
#[test]
fn test_sessions_share_a_budget() {
    let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
    let first = Session::default().with_read_memory_budget(budget.clone());
    let second = Session::default().with_read_memory_budget(budget.clone());
    assert!(Arc::ptr_eq(first.read_budget().unwrap(), &budget));
    assert!(Arc::ptr_eq(second.read_budget().unwrap(), &budget));
}

/// Every read path returns what it returns without a limit for any batch size,
/// whether every unit overdraws or units wait for each other.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_any_batch_size(#[values(3, 1024, 65536)] batch_size: usize) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 4, None).await;
    let expected = read_all(&open(&dir, None).await, batch_size, rows).await;
    for limit in [1, 4 * 1024 * 1024] {
        let dataset = open(&dir, Some(limit)).await;
        let actual = within(300, read_all(&dataset, batch_size, rows)).await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// Many queries at once, each a different read path, under a read memory limit far below
/// what they want together.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_many_concurrent_budgeted_reads() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::LargeBinary, 8, None).await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open(&dir, Some(4 * 1024 * 1024)).await;
    let reads = (0..4 * READS.len()).map(|query| {
        let (dataset, kind) = (dataset.clone(), READS[query % READS.len()]);
        async move { (query % READS.len(), read(&dataset, kind, 1024, rows).await) }
    });
    let results = within(300, futures::future::join_all(reads)).await;
    for (kind, result) in results {
        assert_eq!(result, expected[kind], "{:?}", READS[kind]);
    }
    assert_released(&dataset);
}

/// Tiny pages, pages larger than the limit, and hundreds of tiny fragments.
#[rstest]
#[case::tiny_pages(Shape::Utf8, 4, Some(4096))]
#[case::huge_pages(Shape::FixedBinary, 4, Some(1 << 30))]
#[case::many_fragments(Shape::FixedBinary, 200, None)]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_extreme_layouts(
    #[case] shape: Shape,
    #[case] fragments: u32,
    #[case] max_page_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let rows = write(
        &dir,
        LanceFileVersion::V2_2,
        shape,
        fragments,
        max_page_bytes,
    )
    .await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open(&dir, Some(4 * 1024 * 1024)).await;
    assert_eq!(within(300, read_all(&dataset, 1024, rows)).await, expected);
    assert_released(&dataset);
}

/// Index-driven reads: a scalar-index filter loads scattered rows, and a
/// vector search refines its candidates with a take.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_index_reads() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Vector, 4, None).await;
    let mut dataset = (*open(&dir, None).await).clone();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(4, lance_linalg::distance::MetricType::L2),
            true,
        )
        .await
        .unwrap();
    let query = arrow_array::Float32Array::from(vec![0.5; 128]);
    let search = |dataset: Arc<Dataset>| {
        let query = query.clone();
        async move {
            let mut filtered = dataset.scan();
            filtered
                .filter("id < 50 OR id = 4000 OR id > 8100")
                .unwrap()
                .project(&["id", "value"])
                .unwrap();
            let filtered = by_id(vec![filtered.try_into_batch().await.unwrap()]);
            let mut knn = dataset.scan();
            knn.nearest("value", &query, 10)
                .unwrap()
                .refine(4)
                .project(&["id"])
                .unwrap();
            let knn = by_id(vec![knn.try_into_batch().await.unwrap()]);
            (filtered, knn)
        }
    };
    let expected = search(open(&dir, None).await).await;
    assert_eq!(
        expected.0.as_ref().map(RecordBatch::num_rows),
        Some(50 + 1 + (rows as usize - 8101))
    );
    for limit in [1, 4 * 1024 * 1024] {
        let dataset = open(&dir, Some(limit)).await;
        let actual = within(300, search(dataset.clone())).await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// A read dropped after its first batch releases everything it reserved,
/// including what its spawned unit reads held, even while its plan is kept.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_cancelled_budgeted_reads_release(
    #[values(Shape::FixedBinary, Shape::LargeBinary)] shape: Shape,
) {
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, shape, 4, None).await;
    let dataset = open(&dir, Some(4 * 1024 * 1024)).await;
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    let mut stream = scanner.try_into_stream().await.unwrap();
    stream.try_next().await.unwrap().unwrap();
    drop(stream);
    let config = LanceScanConfig {
        batch_size: 16,
        ..Default::default()
    };
    let mut stream = fragment_scan(&dataset, None, config)
        .execute(0, context())
        .unwrap();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(16);
    options.threading_mode = FilteredReadThreadingMode::OnePartitionMultipleThreads(4);
    let kept = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let mut stream = kept.execute(0, context()).unwrap();
    stream.try_next().await.unwrap().unwrap();
    drop(stream);
    assert_released_eventually(&dataset).await;
    drop(kept);
}

/// A read whose data reads fail releases everything it reserved.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_failed_budgeted_reads_release() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::FixedBinary, 4, None).await;
    // Opens succeed; data reads fail once the read is under way.
    let store = Arc::new(FailingProxyStore::new());
    for method in ["get_opts", "get_ranges"] {
        store.fail_after_n(method, "/data/", 8, "injected read failure");
    }
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(store),
            ..Default::default()
        })
        .with_session(Arc::new(
            Session::default().with_read_memory_limit(4 * 1024 * 1024),
        ))
        .load()
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    assert!(
        scanner.try_into_batch().await.is_err(),
        "the injected failure must reach the reader"
    );
    let take = dataset
        .take(
            &(0..rows).step_by(7).collect::<Vec<_>>(),
            ProjectionRequest::from_columns(["value"], dataset.schema()),
        )
        .await;
    assert!(take.is_err());
    assert_released_eventually(&dataset).await;
}

/// A scan its consumer has paused does not stop another query whose reads
/// fit, nor a `Dataset::take` while the paused scan holds the overdraft, since
/// a take never waits.
#[rstest]
#[case::reads_that_fit(64 * 1024 * 1024, &READS)]
#[case::take_beside_the_overdraft(1, &[Read::Take])]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_paused_scan_does_not_block_other_reads(#[case] limit: u64, #[case] reads: &[Read]) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::FixedBinary, 4, None).await;
    let unbudgeted = open(&dir, None).await;
    let dataset = open(&dir, Some(limit)).await;
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    let mut paused = scanner.try_into_stream().await.unwrap();
    let mut scanned = paused.try_next().await.unwrap().unwrap().num_rows();
    for &kind in reads {
        let actual = within(120, read(&dataset, kind, 1024, rows)).await;
        assert_eq!(
            actual,
            read(&unbudgeted, kind, 1024, rows).await,
            "{kind:?}"
        );
    }
    while let Some(batch) = paused.try_next().await.unwrap() {
        scanned += batch.num_rows();
    }
    assert_eq!(scanned as u64, rows);
    assert_released(&dataset);
}

/// Partitions admit their units independently: a partition holding a unit
/// it has not emitted never blocks another partition, even while another
/// query fills the budget.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_never_wait_for_each_other() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 8, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;
    let limit = 16 * 1024;
    let dataset = open(&dir, Some(limit)).await;
    let other_query = dataset
        .session
        .read_budget()
        .unwrap()
        .reader(QueryId::unique())
        .charge(limit);
    // Units of many batches each.
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let context = context();
    let mut stalled = plan.execute(0, context.clone()).unwrap();
    let mut batches = vec![stalled.try_next().await.unwrap().unwrap()];
    let drained = within(
        30,
        plan.execute(1, context).unwrap().try_collect::<Vec<_>>(),
    )
    .await
    .unwrap();
    batches.extend(drained);
    batches.extend(stalled.try_collect::<Vec<_>>().await.unwrap());
    assert_eq!(by_id(batches).unwrap(), expected);
    drop(other_query);
    assert_released(&dataset);
}

/// Deleted rows, a column added in a second data file per fragment, stable row
/// ids and system columns, with one fragment read ahead at a time.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_evolved_datasets() {
    let dir = TempStrDir::default();
    let (generator, rows) = Shape::FixedBinary.generator();
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", generator)
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(4),
            FragmentRowCount::from((rows / 4) as u32),
            Some(WriteParams {
                max_rows_per_file: (rows / 4) as usize,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset.delete("id % 5 = 0").await.unwrap();
    dataset
        .add_columns(
            crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                "extra".to_string(),
                "id * 2".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();
    let scan = |dataset: Arc<Dataset>| async move {
        let mut scanner = dataset.scan();
        scanner
            .project(&["id", "value", "extra"])
            .unwrap()
            .with_row_id()
            .with_row_address()
            .fragment_readahead(1)
            .filter("id % 3 = 0")
            .unwrap();
        by_id(vec![scanner.try_into_batch().await.unwrap()])
    };
    // A whole-fragment scan that keeps deleted rows, with a null row id.
    let deletions_null = |dataset: Arc<Dataset>| async move {
        let config = LanceScanConfig {
            with_row_id: true,
            with_make_deletions_null: true,
            ..Default::default()
        };
        by_id(collect(&fragment_scan(&dataset, None, config)).await)
    };
    let unbudgeted = open(&dir, None).await;
    let expected = (
        scan(unbudgeted.clone()).await,
        deletions_null(unbudgeted.clone()).await,
        read_all(&unbudgeted, 1024, rows).await,
    );
    for limit in [1, 4 * 1024 * 1024] {
        let dataset = open(&dir, Some(limit)).await;
        let actual = within(300, async {
            (
                scan(dataset.clone()).await,
                deletions_null(dataset.clone()).await,
                read_all(&dataset, 1024, rows).await,
            )
        })
        .await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// The estimate a budgeted read reserves covers what the read loads, for every
/// file version, column shape and page size, whole fragments and parts of them.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_estimate_covers_bytes_read(
    #[values(
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2,
        LanceFileVersion::V2_3
    )]
    version: LanceFileVersion,
    #[values(
        Shape::Int,
        Shape::Utf8,
        Shape::VarBinary,
        Shape::FixedBinary,
        Shape::ListOfBinary,
        Shape::Vector,
        Shape::Struct,
        Shape::LargeBinary,
        Shape::LowCardinality,
        Shape::AllNull
    )]
    shape: Shape,
    #[values(None, Some(64 * 1024))] max_page_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let rows = write(&dir, version, shape, 1, max_page_bytes).await;
    let schema = open(&dir, None).await.schema().project(&["value"]).unwrap();
    let unit = rows / 16;
    let cases: Vec<(&str, Vec<Range<u64>>)> = vec![
        ("whole", vec![0..rows]),
        ("first unit", vec![0..unit]),
        ("middle unit", vec![rows / 2..rows / 2 + unit]),
        (
            "scattered",
            (0..rows - 2)
                .step_by((rows / 40).max(3) as usize)
                .map(|row| row..row + 2)
                .collect(),
        ),
    ];
    for (name, ranges) in cases {
        // A fresh session and reader per case, so no case finds metadata or
        // pages another loaded already cached.
        let dataset = open(&dir, None).await;
        let fragment = dataset.get_fragments().remove(0);
        let reader = fragment
            .open(&schema, FragReadConfig::default())
            .await
            .unwrap();
        let (estimate, io) =
            with_io_stats(&dataset, reader.estimate_read(ranges.clone().into())).await;
        let estimate = estimate.unwrap().bytes as f64;
        // Estimates come from metadata the reader already holds.
        assert_eq!(io.read_iops, 0, "{name}: estimating issued reads");
        let (_, io) = with_io_stats(&dataset, async {
            let _: Vec<RecordBatch> = reader
                .read_ranges(ranges.into(), 1024)
                .await
                .unwrap()
                .buffered(4)
                .try_collect()
                .await
                .unwrap();
        })
        .await;
        let read = io.read_bytes as f64;
        assert!(
            read <= 1.5 * estimate,
            "{name}: reads {read} bytes but estimates {estimate}"
        );
        // Stable formats are estimated closely enough not to hold back reads.
        if matches!(version, LanceFileVersion::V2_1 | LanceFileVersion::V2_2) {
            assert!(
                estimate <= 1.5 * read + 4096.0,
                "{name}: estimates {estimate} bytes but reads {read}"
            );
        }
    }
}

/// Writes 800 rows of `id` and 8 KiB blob v2 payloads, 200 rows per fragment.
async fn write_blob_v2_dataset(dir: &str) {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blobs", true),
    ]));
    let batches: Vec<RecordBatch> = (0..4)
        .map(|b| {
            let base = b * 200;
            let ids = Arc::new(Int32Array::from_iter_values(base as i32..base as i32 + 200));
            RecordBatch::try_new(schema.clone(), vec![ids, v2_blob_array(200, base)]).unwrap()
        })
        .collect();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        dir,
        Some(WriteParams {
            max_rows_per_file: 200,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// Blob payloads are loaded after their unit is admitted; a read memory budget
/// must still return every payload, whether units fit, wait or overdraw.
#[rstest]
#[case::every_unit_overdraws(1)]
#[case::units_wait(4 * 1024 * 1024)]
#[case::units_fit(64 * 1024 * 1024)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_blob_v2_payloads(#[case] limit: u64) {
    let dir = TempStrDir::default();
    write_blob_v2_dataset(&dir).await;
    /// `(id, payload length, first payload byte)` of every returned row.
    async fn read_payloads(dataset: &Dataset, filter: Option<&str>) -> Vec<(i32, usize, u8)> {
        let mut scan = dataset.scan();
        scan.project(&["id", "blobs"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .batch_size(32);
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
        }
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let blobs = batch["blobs"].as_binary::<i64>();
        let mut rows: Vec<_> = ids
            .values()
            .iter()
            .zip(blobs.iter())
            .map(|(id, blob)| (*id, blob.unwrap().len(), blob.unwrap()[0]))
            .collect();
        rows.sort_unstable();
        rows
    }

    let unbudgeted = open(&dir, None).await;
    let budgeted = open(&dir, Some(limit)).await;
    let budget = budgeted.session.read_budget().unwrap();
    for filter in [None, Some("id % 5 = 0")] {
        let expected = read_payloads(&unbudgeted, filter).await;
        assert!(expected.iter().all(|(_, len, _)| *len == 8 * 1024));
        budget.reset_peak();
        assert_eq!(read_payloads(&budgeted, filter).await, expected);
        // Payloads are reserved, not just their descriptors: a batch of 32.
        let peak = budget.stats().peak_reserved_bytes;
        assert!(peak >= 32 * 8 * 1024, "{filter:?}: peak {peak}");
        let concurrent =
            futures::future::join_all((0..8).map(|_| read_payloads(&budgeted, filter))).await;
        assert!(concurrent.iter().all(|rows| *rows == expected));
    }
    assert_released(&budgeted);
}

/// A take's blob payloads wait for room before they are read, and a take
/// cancelled while it waits releases what it holds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_take_blob_payloads_wait() {
    const LIMIT: u64 = 1024 * 1024;
    let dir = TempStrDir::default();
    write_blob_v2_dataset(&dir).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    // Row addresses in batches of 32, then their payloads through `TakeExec`.
    let take = |dataset: Arc<Dataset>| async move {
        let ids = fragment_scan(
            &dataset,
            Some(&["id"]),
            LanceScanConfig {
                batch_size: 32,
                with_row_address: true,
                ..Default::default()
            },
        );
        let blobs = dataset
            .empty_projection()
            .with_blob_handling(BlobHandling::AllBinary)
            .union_column("blobs", OnMissing::Error)
            .unwrap();
        TakeExec::try_new(dataset.clone(), Arc::new(ids), blobs)
            .unwrap()
            .unwrap()
            .execute(0, context())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
    };
    // Another query holds the overdraft and leaves room for the row addresses
    // and descriptors, but not for a batch's payloads (32 × 8 KiB).
    let budget = dataset.session.read_budget().unwrap();
    let other = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(LIMIT + 1)
        .await;
    other.resize(LIMIT - 128 * 1024);
    let waiting = tokio::spawn(take(dataset.clone()));
    wait_for_waiters(budget, 1).await;
    assert!(!waiting.is_finished(), "payloads were read without room");
    waiting.abort();
    let _ = waiting.await;
    drop(other);
    assert_released_eventually(&dataset).await;

    let rows: usize = take(dataset.clone())
        .await
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(rows, 800);
    assert_released(&dataset);
}
