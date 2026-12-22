// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmarks sequential batch writes, with and without deferred page writes.
//!
//! The batches are shaped like an IVF_PQ storage partition (a row id and a
//! 256-byte code per row), which is what `merge_partitions` writes one batch
//! at a time. `pending=0` is `write_batch`; larger values use
//! `write_batch_deferred` with that many pending batches.
//!
//! Sinks:
//! - `disk`: a local file in the system temp directory.
//! - `tmpfs`: a file under `/dev/shm` (skipped if it does not exist).
//! - `latency`: discards the data but delays every write call, as a stand-in
//!   for an object store (`WRITE_LATENCY`).
//!
//! `load` is the number of queued CPU-pool tasks per pool thread kept running in the
//! background (0 = idle pool), emulating partition builds sharing the pool.
//!
//! Besides the wall time criterion reports, the process CPU time (user + sys)
//! per iteration is printed after each configuration.

use std::{
    future::Future,
    io,
    pin::Pin,
    sync::Arc,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use arrow_array::{ArrayRef, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{
    Result,
    utils::{
        tempfile::TempDir,
        tokio::{get_num_compute_intensive_cpus, spawn_cpu},
    },
};
use lance_derive::async_trait;
use lance_file::{
    version::ConcreteFileVersion, versions as file_versions, writer::FileWriterOptions,
};
use lance_io::{object_store::ObjectStore, object_writer::WriteResult, traits::Writer};
use object_store::path::Path;
use tokio::{io::AsyncWrite, runtime::Runtime, time::Sleep};

const CODE_WIDTH: i32 = 256;
/// Bytes per row: a u64 row id plus the codes.
const ROW_BYTES: usize = 8 + CODE_WIDTH as usize;
/// Data written per iteration, so every configuration moves a comparable amount.
const BYTES_PER_ITER: usize = 64 * 1024 * 1024;
/// Delay per write call of the `latency` sink, a stand-in for an object store.
const WRITE_LATENCY: Duration = Duration::from_micros(200);

fn partition_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("_rowid", DataType::UInt64, false),
        Field::new(
            "pq_code",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                CODE_WIDTH,
            ),
            true,
        ),
    ]));
    let ids = UInt64Array::from_iter_values(0..rows as u64);
    let bytes = UInt8Array::from_iter_values(
        (0..rows * CODE_WIDTH as usize).map(|b| (b as u64).wrapping_mul(2_654_435_761) as u8),
    );
    let codes = FixedSizeListArray::try_new_from_values(bytes, CODE_WIDTH).unwrap();
    RecordBatch::try_new(
        schema,
        vec![Arc::new(ids) as ArrayRef, Arc::new(codes) as ArrayRef],
    )
    .unwrap()
}

/// Discards written bytes, delaying each write call by `latency`.
struct LatencyWriter {
    latency: Duration,
    sleep: Option<Pin<Box<Sleep>>>,
    written: usize,
}

impl LatencyWriter {
    fn new(latency: Duration) -> Self {
        Self {
            latency,
            sleep: None,
            written: 0,
        }
    }
}

impl AsyncWrite for LatencyWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let latency = self.latency;
        let sleep = self
            .sleep
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(latency)));
        match sleep.as_mut().poll(cx) {
            Poll::Ready(()) => {
                self.sleep = None;
                self.written += buf.len();
                Poll::Ready(Ok(buf.len()))
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[async_trait]
impl Writer for LatencyWriter {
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

/// Keeps the shared CPU pool busy with `factor` x pool-size queued 1 ms tasks, as the
/// partition builds do during `merge_partitions`. Returns a flag that stops the load.
fn start_cpu_load(rt: &Runtime, factor: usize) -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    for _ in 0..factor * get_num_compute_intensive_cpus() {
        let stop = stop.clone();
        rt.spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let _ = spawn_cpu(|| -> std::result::Result<(), io::Error> {
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_millis(1) {
                        std::hint::spin_loop();
                    }
                    Ok(())
                })
                .await;
            }
        });
    }
    stop
}

enum Sink {
    /// A file under the given directory.
    File(String),
    Latency(Duration),
}

impl Sink {
    async fn create_writer(&self, iteration: u64) -> Box<dyn Writer> {
        match self {
            Self::File(dir) => {
                let (store, base) = ObjectStore::from_uri(dir).await.unwrap();
                let path: Path = base.join(format!("bench_{iteration}.lance"));
                store.create(&path).await.unwrap()
            }
            Self::Latency(latency) => Box::new(LatencyWriter::new(*latency)),
        }
    }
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

async fn write_all(
    sink: &Sink,
    iteration: u64,
    version: ConcreteFileVersion,
    batch: &RecordBatch,
    num_batches: usize,
    max_pending: usize,
) {
    let schema = batch.schema().as_ref().try_into().unwrap();
    let mut writer = file_versions::create_writer(
        version,
        sink.create_writer(iteration).await,
        schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    for _ in 0..num_batches {
        if max_pending == 0 {
            writer.write_batch(batch).await.unwrap();
        } else {
            writer
                .write_batch_deferred(batch, max_pending)
                .await
                .unwrap();
        }
    }
    writer.finish().await.unwrap();
}

#[allow(clippy::print_stderr)]
fn bench_writer(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let latency = WRITE_LATENCY;
    // Files go to the system temp directory (set TMPDIR to pick the disk).
    let disk = TempDir::default();
    let shm = std::path::PathBuf::from(format!("/dev/shm/lance_bench_{}", std::process::id()));
    let has_tmpfs = std::fs::create_dir_all(&shm).is_ok();

    let mut sinks = vec![("disk", Sink::File(disk.path_str()))];
    if has_tmpfs {
        sinks.push(("tmpfs", Sink::File(shm.to_string_lossy().into_owned())));
    }
    sinks.push(("latency", Sink::Latency(latency)));

    for version in [
        ConcreteFileVersion::V2_0,
        ConcreteFileVersion::V2_1,
        ConcreteFileVersion::V2_2,
        ConcreteFileVersion::V2_3,
    ] {
        for (sink_name, sink) in &sinks {
            for load in [0_usize, 1, 2] {
                let stop_load = start_cpu_load(&rt, load);
                for rows in [1_024_usize, 4_096, 30_000] {
                    let batch = partition_batch(rows);
                    let num_batches = (BYTES_PER_ITER / (rows * ROW_BYTES)).max(4);
                    let mut group = c
                        .benchmark_group(format!("write_batches_{version}_{sink_name}_load{load}"));
                    group.sample_size(10);
                    group.throughput(Throughput::Bytes((num_batches * rows * ROW_BYTES) as u64));
                    for max_pending in [0_usize, 1, 4, 8, 16] {
                        let id = BenchmarkId::new(
                            format!("rows_{rows}"),
                            format!("pending_{max_pending}"),
                        );
                        let mut iteration = 0_u64;
                        let mut cpu = Duration::ZERO;
                        let mut wall = Duration::ZERO;
                        group.bench_function(id, |b| {
                            b.iter_custom(|iters| {
                                let cpu_start = process_cpu_time();
                                let start = Instant::now();
                                for _ in 0..iters {
                                    iteration += 1;
                                    rt.block_on(write_all(
                                        sink,
                                        iteration,
                                        version,
                                        &batch,
                                        num_batches,
                                        max_pending,
                                    ));
                                }
                                let elapsed = start.elapsed();
                                cpu += process_cpu_time() - cpu_start;
                                wall += elapsed;
                                elapsed
                            });
                        });
                        if !wall.is_zero() {
                            eprintln!(
                                "  cpu/wall = {:.2} cores busy ({} {} load={} rows={} pending={})",
                                cpu.as_secs_f64() / wall.as_secs_f64(),
                                version,
                                sink_name,
                                load,
                                rows,
                                max_pending,
                            );
                        }
                    }
                    group.finish();
                }
                stop_load.store(true, Ordering::Relaxed);
            }
        }
    }
    if has_tmpfs {
        let _ = std::fs::remove_dir_all(&shm);
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default();
    targets = bench_writer);
criterion_main!(benches);
