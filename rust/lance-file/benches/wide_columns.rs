// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmarks batch writes whose bytes are unevenly spread across columns (#2561).
//!
//! The shape is one wide text column plus a narrow id and category, like MS
//! MARCO where the text column is ~100x the others. Every batch is encoded by
//! the file writer's page pipeline, and each planned page becomes one encoding
//! task, so this measures how many tasks the wide column gets:
//!
//! - `wide_utf8`: 16 KiB rows of 1 KiB values, 16 MiB of text per batch. That is
//!   above the 8 MiB dictionary budget, so the column is encoded with FullZip,
//!   and today the whole column is a single page and a single task.
//! - `wide_fixed`: the same bytes in a fixed-size list column. Wide-value page
//!   splits only cover flat variable-width values, so it stays one task.
//! - `narrow_spread`: the same bytes in 64 narrow columns, which the pipeline
//!   already encodes in parallel. It is the "parallelism is possible" control.
//!
//! Criterion reports wall time per iteration; after each configuration the
//! process CPU time divided by wall time is printed. A ratio near 1 means the
//! write was bound by a single encoding task. Comparing the same case before and
//! after a change is the point: if `wide_utf8` starts to look like
//! `narrow_spread`, the wide column is being split into several tasks.
//!
//! The sink discards bytes, so the numbers are the encode path, not the disk.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use arrow_array::builder::{FixedSizeListBuilder, StringBuilder};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, UInt8Array};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use futures::{FutureExt, StreamExt};
use lance_core::Result;
use lance_core::utils::tempfile::TempDir;
use lance_derive::async_trait;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::testing::test_cache;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_file::writer::FileWriterOptions;
use lance_io::ReadBatchParams;
use lance_io::object_writer::WriteResult;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_io::traits::Writer;
use lance_io::utils::CachedFileSize;
use std::hint::black_box;
use tokio::io::AsyncWrite;
use tokio::runtime::Runtime;

/// Bytes of the wide column in each row.
const WIDE_BYTES: usize = 1024;
/// Bytes of the narrow `category` column in each row.
const CATEGORY_BYTES: usize = 16;
/// Narrow columns in the `narrow_spread` control, each `CATEGORY_BYTES` wide.
const SPREAD_COLUMNS: usize = 64;
/// Rows per batch: 16 MiB of text, above the 8 MiB dictionary budget.
const ROWS_PER_BATCH: usize = 16_384;
/// Batches written per iteration, so every case moves about the same bytes.
const NUM_BATCHES: usize = 8;

/// A writer that discards bytes, so the benchmark measures encoding only.
struct NullWriter {
    written: usize,
}

impl AsyncWrite for NullWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.written += buf.len();
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[async_trait]
impl Writer for NullWriter {
    async fn tell(&mut self) -> Result<usize> {
        Ok(self.written)
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        Ok(WriteResult {
            size: self.written,
            e_tag: None,
        })
    }
}

/// A value that does not repeat, so dictionary and constant detection cannot
/// collapse it and every row has to be encoded.
fn wide_text_bytes(row: usize, width: usize) -> Vec<u8> {
    let mut state = (row as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678_9ABC_DEF0)
        | 1;
    let mut bytes = vec![0_u8; width];
    for byte in &mut bytes {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = b'a' + (state % 26) as u8;
    }
    bytes
}

fn wide_text(row: usize) -> String {
    String::from_utf8(wide_text_bytes(row, WIDE_BYTES)).expect("wide_text only emits ASCII")
}

fn category(row: usize) -> String {
    format!("cat-{:0>width$}", row % 10_000, width = CATEGORY_BYTES - 4)
}

fn wide_utf8_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        // Force FullZip so the benchmark measures the wide-value encode path
        // instead of dictionary attempts that fit small batches but not MS MARCO.
        Field::new("text", DataType::Utf8, false).with_metadata(std::collections::HashMap::from([
            (
                "lance-encoding:structural-encoding".to_string(),
                "fullzip".to_string(),
            ),
        ])),
    ]));

    let mut text = StringBuilder::with_capacity(rows, rows * WIDE_BYTES);
    let mut categories = StringBuilder::with_capacity(rows, rows * CATEGORY_BYTES);
    for row in 0..rows {
        text.append_value(wide_text(row));
        categories.append_value(category(row));
    }

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
            Arc::new(categories.finish()) as ArrayRef,
            Arc::new(text.finish()) as ArrayRef,
        ],
    )
    .unwrap()
}

fn wide_fixed_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                WIDE_BYTES as i32,
            ),
            false,
        ),
    ]));

    let mut embedding = FixedSizeListBuilder::with_capacity(
        UInt8Array::builder(rows * WIDE_BYTES),
        WIDE_BYTES as i32,
        rows,
    );
    let mut categories = StringBuilder::with_capacity(rows, rows * CATEGORY_BYTES);
    for row in 0..rows {
        for byte in wide_text_bytes(row, WIDE_BYTES) {
            embedding.values().append_value(byte);
        }
        embedding.append(true);
        categories.append_value(category(row));
    }

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
            Arc::new(categories.finish()) as ArrayRef,
            Arc::new(embedding.finish()) as ArrayRef,
        ],
    )
    .unwrap()
}

fn narrow_spread_batch(rows: usize) -> RecordBatch {
    let mut fields = vec![
        Arc::new(Field::new("id", DataType::Int64, false)),
        Arc::new(Field::new("category", DataType::Utf8, false)),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(0..rows as i64)),
        Arc::new(arrow_array::StringArray::from_iter_values(
            (0..rows).map(category),
        )),
    ];
    for column in 0..SPREAD_COLUMNS {
        fields.push(Arc::new(Field::new(
            format!("part_{column:02}"),
            DataType::Utf8,
            false,
        )));
        let values = arrow_array::StringArray::from_iter_values((0..rows).map(|row| {
            format!(
                "{:0>width$}",
                (row + column) % 10_000,
                width = CATEGORY_BYTES
            )
        }));
        arrays.push(Arc::new(values));
    }
    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays).unwrap()
}

async fn write_batches(batch: &RecordBatch, num_batches: usize) {
    let schema = batch.schema().as_ref().try_into().unwrap();
    let writer = NullWriter { written: 0 };
    let mut writer = file_versions::create_writer(
        ConcreteFileVersion::V2_2,
        Box::new(writer),
        schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    for _ in 0..num_batches {
        writer.write_batch(batch).await.unwrap();
    }
    let summary = writer.finish().await.unwrap();
    assert_eq!(summary.num_rows, (num_batches * batch.num_rows()) as u64);
}

/// Writes the case once to a real file and reports the layout and a full read,
/// so an encode change is also judged by file size and read cost.
#[allow(clippy::print_stderr)]
fn report_layout(rt: &Runtime, case: &Case) {
    let tmp = TempDir::default();
    let (storage, base_path) = rt.block_on(Storage::from_uri(&tmp.path_str())).unwrap();
    let path = base_path.join("wide.lance");
    let batch = case.batch();
    let mut writer = file_versions::create_writer(
        ConcreteFileVersion::V2_2,
        rt.block_on(storage.create(&path)).unwrap(),
        batch.schema().as_ref().try_into().unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    for _ in 0..NUM_BATCHES {
        rt.block_on(writer.write_batch(&batch)).unwrap();
    }
    let summary = rt.block_on(writer.finish()).unwrap();

    let pages = rt.block_on(async {
        let store_scheduler =
            ScanScheduler::new(storage.clone(), SchedulerConfig::default_for_testing());
        let scheduler = store_scheduler
            .open_file(&path, &CachedFileSize::new(summary.size_bytes))
            .await
            .unwrap();
        let reader = FileReader::try_open(
            scheduler,
            None,
            Arc::<DecoderPlugins>::default(),
            &test_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let pages = reader
            .metadata()
            .column_metadatas
            .iter()
            .map(|column| column.pages.len())
            .collect::<Vec<_>>();
        let start = Instant::now();
        let tasks = reader
            .read_tasks(
                ReadBatchParams::RangeFull,
                16 * 1024,
                None,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let mut rows = 0_u64;
        let mut tasks = tasks
            .map(|task| {
                async move {
                    let batch = task.task.await.unwrap();
                    batch.num_rows() as u64
                }
                .boxed()
            })
            .buffer_unordered(16);
        while let Some(read) = tasks.next().await {
            rows += read;
        }
        let elapsed = start.elapsed();
        eprintln!(
            "[layout] {} file_bytes={} pages={:?} read_rows={rows} read={:?}",
            case.name(),
            summary.size_bytes,
            pages,
            elapsed
        );
        pages
    });
    black_box(pages);
}

/// Process CPU time (user + sys) so far.
#[cfg(unix)]
fn process_cpu_time() -> Duration {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` fully initializes the struct on success.
    let usage = unsafe {
        libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
        usage.assume_init()
    };
    let to_duration = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1_000);
    to_duration(usage.ru_utime) + to_duration(usage.ru_stime)
}

/// `getrusage` is Unix-only, so CPU time is not measured elsewhere.
#[cfg(not(unix))]
fn process_cpu_time() -> Duration {
    Duration::ZERO
}

enum Case {
    WideUtf8,
    WideFixed,
    NarrowSpread,
}

impl Case {
    fn name(&self) -> &'static str {
        match self {
            Self::WideUtf8 => "wide_utf8",
            Self::WideFixed => "wide_fixed",
            Self::NarrowSpread => "narrow_spread",
        }
    }

    fn batch(&self) -> RecordBatch {
        match self {
            Self::WideUtf8 => wide_utf8_batch(ROWS_PER_BATCH),
            Self::WideFixed => wide_fixed_batch(ROWS_PER_BATCH),
            Self::NarrowSpread => narrow_spread_batch(ROWS_PER_BATCH),
        }
    }

    fn row_bytes(&self) -> usize {
        match self {
            Self::NarrowSpread => 8 + CATEGORY_BYTES + SPREAD_COLUMNS * CATEGORY_BYTES,
            Self::WideUtf8 | Self::WideFixed => 8 + CATEGORY_BYTES + WIDE_BYTES,
        }
    }
}

#[allow(clippy::print_stderr)]
fn bench_wide_columns(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();

    for case in [Case::WideUtf8, Case::WideFixed, Case::NarrowSpread] {
        report_layout(&rt, &case);
        let batch = case.batch();
        let mut group = c.benchmark_group("wide_column_write");
        group.sample_size(10);
        group.throughput(Throughput::Bytes(
            (ROWS_PER_BATCH * NUM_BATCHES * case.row_bytes()) as u64,
        ));
        let mut cpu = Duration::ZERO;
        let mut wall = Duration::ZERO;
        group.bench_function(
            BenchmarkId::new(case.name(), format!("rows_{ROWS_PER_BATCH}")),
            |b| {
                b.iter_custom(|iters| {
                    let cpu_start = process_cpu_time();
                    let start = Instant::now();
                    for _ in 0..iters {
                        rt.block_on(write_batches(&batch, NUM_BATCHES));
                    }
                    let elapsed = start.elapsed();
                    cpu += process_cpu_time() - cpu_start;
                    wall += elapsed;
                    elapsed
                });
            },
        );
        if !wall.is_zero() {
            eprintln!(
                "  cpu/wall = {:.2} cores busy ({} rows={ROWS_PER_BATCH})",
                cpu.as_secs_f64() / wall.as_secs_f64(),
                case.name(),
            );
        }
        group.finish();
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default();
    targets = bench_wide_columns);
criterion_main!(benches);
