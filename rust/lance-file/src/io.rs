// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::{FutureExt, future::BoxFuture};
use lance_core::utils::request_planner::RequestPlanner;
use lance_core::utils::tokio::spawn;
use lance_encoding::EncodingsIo;
use lance_io::scheduler::FileScheduler;

use super::reader::DEFAULT_READ_CHUNK_SIZE;

/// Bytes each task copies when a range read in chunks is put back together:
/// small enough that a task holds its runtime thread for well under a
/// millisecond.
const REASSEMBLY_COPY_BYTES: usize = 1024 * 1024;

/// Copies a range's chunks into one buffer, in pieces on the current runtime.
///
/// The copy runs when the decoder awaits the read, and the decoder awaits its
/// pages one by one, so on a single core it bounded scans of wide rows (2 GB/s
/// for 1,024-dim f32 vectors in memory, mostly faulting in the new buffer).
/// It stays in the awaited future rather than in a task of its own because
/// the read's backpressure reservation is refunded when its chunks are taken:
/// copying ahead of the decoder would let scans read without bound. The
/// pieces skip the CPU pool, where they would queue behind the batches an
/// index build is computing on while that computation waits for this data.
async fn concat_chunks(chunks: Vec<Bytes>) -> lance_core::Result<Bytes> {
    let total_size = chunks.iter().map(Bytes::len).sum();
    if tokio::runtime::Handle::try_current().is_err() {
        let mut combined = Vec::with_capacity(total_size);
        for chunk in &chunks {
            combined.extend_from_slice(chunk);
        }
        return Ok(Bytes::from(combined));
    }
    let mut unfilled = BytesMut::with_capacity(total_size);
    let mut copies = Vec::with_capacity(total_size.div_ceil(REASSEMBLY_COPY_BYTES) + chunks.len());
    for chunk in &chunks {
        for start in (0..chunk.len()).step_by(REASSEMBLY_COPY_BYTES) {
            let src = chunk.slice(start..chunk.len().min(start + REASSEMBLY_COPY_BYTES));
            // Each piece owns its own stretch of the buffer's capacity, so the
            // pieces fill in parallel and rejoin without copying.
            let rest = unfilled.split_off(src.len());
            let mut piece = std::mem::replace(&mut unfilled, rest);
            copies.push(spawn(async move {
                piece.extend_from_slice(&src);
                piece
            }));
        }
    }
    let mut combined = BytesMut::new();
    for piece in futures::future::try_join_all(copies).await? {
        combined.unsplit(piece);
    }
    Ok(combined.freeze())
}

#[derive(Debug)]
pub struct LanceEncodingsIo {
    scheduler: FileScheduler,
    /// Size of chunks when reading large pages
    read_chunk_size: u64,
}

impl LanceEncodingsIo {
    pub fn new(scheduler: FileScheduler) -> Self {
        Self {
            scheduler,
            read_chunk_size: DEFAULT_READ_CHUNK_SIZE,
        }
    }

    pub fn with_read_chunk_size(mut self, read_chunk_size: u64) -> Self {
        self.read_chunk_size = read_chunk_size;
        self
    }
}

impl EncodingsIo for LanceEncodingsIo {
    fn io_buffer_size(&self) -> Option<u64> {
        Some(self.scheduler.io_buffer_size())
    }

    fn coalesce_gap(&self) -> u64 {
        self.scheduler.block_size()
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_bypass_backpressure(),
            read_chunk_size: self.read_chunk_size,
        }))
    }

    fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_io_stats(stats),
            read_chunk_size: self.read_chunk_size,
        }))
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_block_size(gap),
            read_chunk_size: self.read_chunk_size,
        }))
    }

    fn with_request_planner(&self, planner: Arc<RequestPlanner>) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_request_planner(planner),
            read_chunk_size: self.read_chunk_size,
        }))
    }

    fn submit_request(
        &self,
        ranges: Vec<std::ops::Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, lance_core::Result<Vec<bytes::Bytes>>> {
        if let Some(invalid) = ranges.iter().find(|range| range.start > range.end) {
            return futures::future::ready(Err(lance_core::Error::invalid_input(format!(
                "Invalid read range {}..{}: start is after end",
                invalid.start, invalid.end
            ))))
            .boxed();
        }
        let mut split_ranges = Vec::new();
        let mut split_indices = Vec::new(); // Track which original range each split came from
        // Large ranges (above read_chunk_size) will be split into
        // multiple reads.  Empty ranges will skip the I/O layer
        // entirely.  If we have either of these we will need to
        // reassemble our results, inserting empties and merging parts
        let mut needs_reassembly = false;

        // A direct-I/O read is returned as one zero-copy buffer, so splitting it
        // below the store's IOP size gains nothing and costs a copy to reassemble
        // the chunks below.
        let read_chunk_size = if self.scheduler.is_direct_io() {
            self.read_chunk_size.max(self.scheduler.max_iop_size())
        } else {
            self.read_chunk_size
        };

        // Split large ranges into smaller chunks
        //
        // TODO: consider read_chunk_size before submitting requests.
        for (idx, range) in ranges.iter().enumerate() {
            if range.start == range.end {
                // EncodingsIo requires one result per input range. Zero-length
                // ranges schedule no I/O, so their empty results are restored
                // after the non-empty requests complete.
                needs_reassembly = true;
                continue;
            }
            let range_size = range.end - range.start;

            if range_size > read_chunk_size {
                needs_reassembly = true;
                let num_chunks = range_size.div_ceil(read_chunk_size);
                let chunk_size = range_size / num_chunks;

                for i in 0..num_chunks {
                    let start = range.start + i * chunk_size;
                    let end = if i == num_chunks - 1 {
                        range.end // Last chunk gets any remaining bytes
                    } else {
                        start + chunk_size
                    };
                    split_ranges.push(start..end);
                    split_indices.push(idx);
                }
            } else {
                split_ranges.push(range.clone());
                split_indices.push(idx);
            }
        }

        let fut = self.scheduler.submit_request(split_ranges, priority);

        async move {
            let split_results = fut.await?;

            if split_results.len() != split_indices.len() {
                return Err(lance_core::Error::internal(format!(
                    "Encoding I/O returned {} results for {} requested range chunks",
                    split_results.len(),
                    split_indices.len()
                )));
            }
            if !needs_reassembly {
                return Ok(split_results);
            }

            let mut results = vec![Vec::new(); ranges.len()];

            for (split_result, orig_idx) in split_results.into_iter().zip(split_indices) {
                results[orig_idx].push(split_result);
            }

            let mut reassembled = Vec::with_capacity(ranges.len());
            for (range, chunks) in ranges.iter().zip(results) {
                if chunks.is_empty() {
                    if range.start == range.end {
                        reassembled.push(bytes::Bytes::new());
                        continue;
                    }
                    return Err(lance_core::Error::internal(format!(
                        "Encoding I/O returned no data for non-empty range {}..{}",
                        range.start, range.end
                    )));
                }
                if chunks.len() == 1 {
                    reassembled.push(chunks[0].clone());
                    continue;
                }

                reassembled.push(concat_chunks(chunks).await?);
            }
            Ok(reassembled)
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use lance_io::utils::CachedFileSize;

    use super::*;
    use crate::testing::FsFixture;
    use rstest::rstest;

    /// A registry with the opt-in `file+direct` scheme registered (Linux only).
    /// `file+direct` is deliberately absent from the default registry.
    fn direct_registry() -> Arc<lance_io::object_store::ObjectStoreRegistry> {
        let registry = Arc::new(lance_io::object_store::ObjectStoreRegistry::default());
        #[cfg(target_os = "linux")]
        registry.insert(
            "file+direct",
            Arc::new(lance_io::object_store::providers::local::FileStoreProvider),
        );
        registry
    }

    #[tokio::test]
    async fn test_split_range_reassembles() {
        // Neither the range nor its chunks are whole multiples of the chunk or
        // copy piece size, so every split boundary is exercised.
        let data: Vec<u8> = (0..13 * 1024 * 1024 + 7).map(|i| (i % 251) as u8).collect();
        let fs = FsFixture::default();
        fs.object_store.put(&fs.tmp_path, &data).await.unwrap();
        let scheduler = fs
            .scheduler
            .open_file(&fs.tmp_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let io = LanceEncodingsIo::new(scheduler).with_read_chunk_size(5 * 1024 * 1024);

        let ranges = vec![0..10, 10..10, 10..data.len() as u64 - 3];
        let results = io.submit_request(ranges.clone(), 0).await.unwrap();

        assert_eq!(results.len(), ranges.len());
        for (range, bytes) in ranges.iter().zip(&results) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize],
                "range {range:?}"
            );
        }
    }

    // A 32 MiB read (a Lance 2.0 page) is split into 8 MiB chunks, then 16 MiB
    // IOPs, on a buffered store, and read as one IOP on a direct-I/O store.
    #[rstest]
    #[case::buffered("file", 2)]
    #[cfg_attr(target_os = "linux", case::direct_io("file+direct", 1))]
    #[tokio::test]
    async fn test_large_read_iops(#[case] scheme: &str, #[case] expected_iops: u64) {
        const PAGE: usize = 32 * 1024 * 1024;
        let dir = lance_core::utils::tempfile::TempStdDir::default();
        let file_path = dir.join("data.bin");
        let data: Vec<u8> = (0..PAGE + 4096).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file_path, &data).unwrap();

        let uri = format!("{scheme}://{}", file_path.display());
        let (store, path) = lance_io::object_store::ObjectStore::from_uri_and_params(
            direct_registry(),
            &uri,
            &Default::default(),
        )
        .await
        .unwrap();
        let scheduler = lance_io::scheduler::ScanScheduler::new(
            store,
            lance_io::scheduler::SchedulerConfig::default_for_testing(),
        );
        let file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let io = LanceEncodingsIo::new(file_scheduler);

        let range = 100..(100 + PAGE as u64);
        let bytes = io.submit_request(vec![range.clone()], 0).await.unwrap();
        assert_eq!(bytes.len(), 1);
        assert_eq!(
            bytes[0].as_ref(),
            &data[range.start as usize..range.end as usize]
        );
        assert_eq!(scheduler.stats().iops, expected_iops);
    }

    #[cfg(target_os = "linux")]
    fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    #[cfg(target_os = "linux")]
    fn cpu_seconds() -> f64 {
        // SAFETY: `usage` is a plain-old-data out-parameter that getrusage fills.
        let usage = unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_SELF, &mut usage);
            usage
        };
        let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
        secs(usage.ru_utime) + secs(usage.ru_stime)
    }

    // Scan benchmark: reads `LANCE_BENCH_FILE` in `LANCE_BENCH_PAGE`-byte
    // pages through `LanceEncodingsIo`, as a decoder does (many requests in
    // flight, results consumed in order), and prints throughput, IOPs and CPU
    // seconds per GB. Run one configuration per process, for example:
    //
    //   LANCE_BENCH_FILE=/data/big.bin LANCE_BENCH_SCHEME=file+direct \
    //     cargo test --release -p lance-file bench_scan_pages -- --ignored --nocapture
    //
    // Other knobs: LANCE_BENCH_PAGE (bytes, default 32 MiB), LANCE_BENCH_IO
    // (scheduler I/O parallelism, default 32), LANCE_BENCH_WINDOW (requests in
    // flight, default 4 * IO), LANCE_BENCH_BUFFER (scheduler byte budget,
    // default 1 GiB), LANCE_BENCH_CHUNK (read_chunk_size override, bytes). The
    // file's cached pages are dropped first with posix_fadvise(DONTNEED) so
    // every run starts cold.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "benchmark; needs LANCE_BENCH_FILE"]
    #[allow(clippy::print_stdout)]
    async fn bench_scan_pages() {
        use futures::stream::{FuturesOrdered, StreamExt};
        use std::os::unix::io::AsRawFd;

        let file_path = std::env::var("LANCE_BENCH_FILE").expect("set LANCE_BENCH_FILE");
        let scheme: String = env_or("LANCE_BENCH_SCHEME", "file".to_string());
        let page: u64 = env_or("LANCE_BENCH_PAGE", 32 * 1024 * 1024);
        let io: u32 = env_or("LANCE_BENCH_IO", 32);
        let window: usize = env_or("LANCE_BENCH_WINDOW", 4 * io as usize);
        let buffer: u64 = env_or("LANCE_BENCH_BUFFER", 1024 * 1024 * 1024);
        let chunk: Option<u64> = std::env::var("LANCE_BENCH_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok());

        let file = std::fs::File::open(&file_path).unwrap();
        let size = file.metadata().unwrap().len();
        // SAFETY: plain syscall on an open descriptor.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        drop(file);

        let uri = format!("{scheme}://{file_path}");
        let (store, path) = lance_io::object_store::ObjectStore::from_uri_and_params(
            direct_registry(),
            &uri,
            &Default::default(),
        )
        .await
        .unwrap();
        let scheduler = lance_io::scheduler::ScanScheduler::new_with_io_parallelism(
            store,
            lance_io::scheduler::SchedulerConfig {
                io_buffer_size_bytes: buffer,
                use_lite_scheduler: Some(false),
            },
            std::num::NonZeroU32::new(io).unwrap(),
        );
        let file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let mut enc = LanceEncodingsIo::new(file_scheduler);
        if let Some(chunk) = chunk {
            enc = enc.with_read_chunk_size(chunk);
        }
        let enc = Arc::new(enc);

        let pages = size.div_ceil(page);
        let cpu_start = cpu_seconds();
        let start = std::time::Instant::now();
        let mut inflight = FuturesOrdered::new();
        let mut next = 0;
        let mut total = 0u64;
        let mut checksum = 0u8;
        while next < pages || !inflight.is_empty() {
            while next < pages && inflight.len() < window {
                let range = next * page..((next + 1) * page).min(size);
                inflight.push_back(enc.submit_request(vec![range], next));
                next += 1;
            }
            let bytes = inflight.next().await.unwrap().unwrap();
            total += bytes[0].len() as u64;
            checksum ^= bytes[0][0];
        }
        let wall = start.elapsed().as_secs_f64();
        let cpu = cpu_seconds() - cpu_start;
        assert_eq!(total, size);
        let gb = total as f64 / 1e9;
        println!(
            "BENCH scheme={scheme} page={page} io={io} window={window} gb={gb:.1} wall={wall:.2}s \
             gbps={:.2} reqs={} iops={} cpu={cpu:.2}s cpu_per_gb={:.3}s chk={checksum}",
            gb / wall,
            scheduler.stats().requests,
            scheduler.stats().iops,
            cpu / gb,
        );
    }
}
