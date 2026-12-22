// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
#![allow(clippy::print_stdout)]

use bytes::Bytes;
use lance_core::Result;
use lance_io::{
    object_store::ObjectStore,
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use object_store::path::Path;
use rand::{RngCore, seq::SliceRandom};
use std::{fmt::Display, num::NonZeroU32, process::Command, sync::Arc};
use tokio::{runtime::Runtime, sync::mpsc, task::JoinHandle};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
#[cfg(target_os = "linux")]
use lance_testing::pprof::{Output, PProfProfiler};

/// The scheduler a case reads through and its limit on requests in flight.
#[derive(Clone, Copy, Debug)]
enum SchedulerKind {
    /// The standard scheduler at the store's default parallelism, which is
    /// what callers get unless they configure one.
    StoreDefault,
    /// The standard scheduler with an explicit limit on requests in flight. A
    /// limit above the number of requests a case submits measures no limit.
    Capped(u32),
    /// The lite scheduler. It has no limit on requests in flight but advances a
    /// request only while its caller polls it, so it is not the standard
    /// scheduler without a limit.
    Lite,
}

const SCHEDULER_KINDS: [SchedulerKind; 4] = [
    SchedulerKind::StoreDefault,
    SchedulerKind::Capped(64),
    SchedulerKind::Capped(1024),
    SchedulerKind::Lite,
];

impl SchedulerKind {
    fn create(self, obj_store: Arc<ObjectStore>) -> Arc<ScanScheduler> {
        // Pin the queue type so `LANCE_USE_LITE_SCHEDULER` cannot change a case.
        let config = SchedulerConfig {
            use_lite_scheduler: Some(matches!(self, Self::Lite)),
            ..SchedulerConfig::default_for_testing()
        };
        match self {
            Self::StoreDefault | Self::Lite => ScanScheduler::new(obj_store, config),
            Self::Capped(io_parallelism) => ScanScheduler::new_with_io_parallelism(
                obj_store,
                config,
                NonZeroU32::new(io_parallelism).expect("benchmark cap must be nonzero"),
            ),
        }
    }
}

impl Display for SchedulerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StoreDefault => write!(f, "scheduler=standard,parallel=default"),
            Self::Capped(io_parallelism) => {
                write!(f, "scheduler=standard,parallel={io_parallelism}")
            }
            Self::Lite => write!(f, "scheduler=lite"),
        }
    }
}

/// Evict `path` from the page cache so local reads hit the disk. GNU `dd` is
/// required, so on other platforms local reads are served from the page cache
/// and measure scheduler overhead rather than disk latency.
fn drop_page_cache(obj_store: &ObjectStore, path: &Path) {
    if !cfg!(target_os = "linux") || !obj_store.is_local() {
        return;
    }
    let output = Command::new("dd")
        .arg(format!("of=/{path}"))
        .arg("oflag=nocache")
        .arg("conv=notrunc,fdatasync")
        .arg("count=0")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "failed to drop the page cache for /{path}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[derive(Clone, Copy, Debug)]
struct FullReadParams {
    page_size: u64,
    scheduler: SchedulerKind,
}

impl Display for FullReadParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "full_read,read_size={},{}",
            self.page_size, self.scheduler
        )
    }
}

async fn create_data(num_bytes: u64) -> (Arc<ObjectStore>, Path) {
    let store_uri = std::env::var("STORE_URI").unwrap_or("/tmp/lance_bench".to_string());
    println!(
        "Reading from {}, use the environment variable STORE_URI to change this",
        store_uri
    );
    let (obj_store, path) = ObjectStore::from_uri(&store_uri).await.unwrap();
    let tmp_file = path.clone().join("foo.file");

    let mut some_data = vec![0; num_bytes as usize];
    rand::rng().fill_bytes(&mut some_data);
    obj_store.put(&tmp_file, &some_data).await.unwrap();

    (obj_store, tmp_file)
}

const DATA_SIZE: u64 = 128 * 1024 * 1024;

async fn drain_task<F: std::future::Future<Output = Result<Vec<Bytes>>>>(
    mut rx: tokio::sync::mpsc::Receiver<F>,
) -> u64 {
    let mut bytes_received = 0;
    while let Some(fut) = rx.recv().await {
        let loaded = fut.await.unwrap();
        bytes_received += loaded.iter().map(|bytes| bytes.len() as u64).sum::<u64>();
    }
    bytes_received
}

/// This benchmark creates a file with DATA_SIZE bytes and then reads from it sequentially
/// with the given parallelism and read size
fn bench_full_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("from_elem");

    group.throughput(criterion::Throughput::Bytes(DATA_SIZE));

    let runtime = Runtime::new().unwrap();
    let (obj_store, tmp_file) = runtime.block_on(create_data(DATA_SIZE));

    for scheduler in SCHEDULER_KINDS {
        for page_size in [4096, 1024 * 1024] {
            let params = FullReadParams {
                page_size,
                scheduler,
            };
            group.bench_with_input(BenchmarkId::from_parameter(params), &params, |b, params| {
                b.iter(|| {
                    drop_page_cache(&obj_store, &tmp_file);
                    runtime.block_on(async {
                        let scheduler = params.scheduler.create(obj_store.clone());
                        let file_scheduler = scheduler
                            .open_file(&tmp_file, &CachedFileSize::unknown())
                            .await
                            .unwrap();

                        let (tx, rx) = mpsc::channel(1024);
                        let drainer = tokio::spawn(drain_task(rx));
                        let mut offset = 0;
                        while offset < DATA_SIZE {
                            #[allow(clippy::single_range_in_vec_init)]
                            let req = vec![offset..(offset + params.page_size)];
                            let req = file_scheduler.submit_request(req, 0);
                            tx.send(req).await.unwrap();
                            offset += params.page_size;
                        }
                        drop(tx);
                        let bytes_received = drainer.await.unwrap();
                        assert_eq!(bytes_received, DATA_SIZE);
                    });
                });
            });
        }
    }
}

const INDICES_PER_ITER: usize = 1000;
const INDICES_PER_BATCH: u32 = 10;

#[derive(Clone, Debug)]
struct RandomReadParams {
    item_size: u32,
    indices: Arc<Vec<u32>>,
    scheduler: SchedulerKind,
    noisy_runtime: bool,
}

impl Display for RandomReadParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "random_read,item_size={},{},noisy={}",
            self.item_size, self.scheduler, self.noisy_runtime
        )
    }
}

/// Performs approximately 1ms of CPU busy-work
async fn cpu_busy_work() {
    loop {
        let start = std::time::Instant::now();
        let mut sum = 0u64;
        // Busy loop for approximately 1ms
        while start.elapsed().as_micros() < 1000 {
            for i in 0..1000 {
                sum = sum.wrapping_add(i);
                sum = sum.wrapping_mul(31);
            }
        }
        // Use sum to prevent optimization
        std::hint::black_box(sum);
        tokio::task::yield_now().await;
    }
}

/// This benchmark creates a file with DATA_SIZE bytes which is then treated as
/// a contiguous array of items with width `item_size`.  We read a random selection
/// of INDICES_PER_ITER items from the array.  The selection is chosen randomly but
/// sorted before reading (to mimic actual use and make coalescing easier)
fn bench_random_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("from_elem");

    // Each iteration performs 100 takes
    group.throughput(criterion::Throughput::Elements(
        (100 * INDICES_PER_ITER) as u64,
    ));

    for noisy_runtime in [false, true] {
        for scheduler in SCHEDULER_KINDS {
            for item_size in [4096, 32 * 1024] {
                let runtime = Runtime::new().unwrap();
                let (obj_store, tmp_file) = runtime.block_on(create_data(DATA_SIZE));

                let num_indices = DATA_SIZE as u32 / item_size;
                let mut rng = rand::rng();
                let mut indices = (0..num_indices).collect::<Vec<_>>();
                let (shuffled, _) = indices.partial_shuffle(&mut rng, INDICES_PER_ITER);
                let mut indices = shuffled.to_vec();
                indices.sort_unstable();

                let params = RandomReadParams {
                    item_size,
                    indices: Arc::new(indices),
                    scheduler,
                    noisy_runtime,
                };
                group.bench_with_input(
                    BenchmarkId::from_parameter(&params),
                    &params,
                    |b, params| {
                        b.iter(|| {
                            drop_page_cache(&obj_store, &tmp_file);
                            runtime.block_on(async {
                                // Spawn background CPU tasks if noisy_runtime is enabled
                                let mut noise_tasks: Vec<JoinHandle<()>> = Vec::new();

                                if params.noisy_runtime {
                                    for _ in 0..12 {
                                        let task = tokio::spawn(cpu_busy_work());
                                        noise_tasks.push(task);
                                    }
                                }

                                let scheduler = params.scheduler.create(obj_store.clone());
                                let file_scheduler = scheduler
                                    .open_file(&tmp_file, &CachedFileSize::unknown())
                                    .await
                                    .unwrap();

                                // Perform 100 takes
                                for _ in 0..100 {
                                    let (tx, rx) = mpsc::channel(1024);
                                    let drainer = tokio::spawn(drain_task(rx));
                                    let mut idx = 0;
                                    while idx < params.indices.len() {
                                        let iops = (idx..(idx + INDICES_PER_BATCH as usize))
                                            .map(|idx| {
                                                let start = idx as u64 * params.item_size as u64;
                                                let end = start + params.item_size as u64;
                                                start..end
                                            })
                                            .collect::<Vec<_>>();
                                        idx += INDICES_PER_BATCH as usize;
                                        let req = file_scheduler.submit_request(iops, 0);
                                        tx.send(req).await.unwrap();
                                    }
                                    drop(tx);
                                    let bytes_received = drainer.await.unwrap();
                                    assert_eq!(
                                        bytes_received,
                                        INDICES_PER_ITER as u64 * item_size as u64
                                    );
                                }

                                // Stop background tasks
                                if params.noisy_runtime {
                                    for task in noise_tasks {
                                        task.abort();
                                    }
                                }
                            });
                        });
                    },
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10)
        .with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets =bench_full_read, bench_random_read);

#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_full_read, bench_random_read);

criterion_main!(benches);
