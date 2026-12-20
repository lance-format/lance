// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded parallel chunked range reader for multi-MiB file tails and global
//! buffers (zero disk format change, zero new public API).

use std::ops::Range;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_encoding::EncodingsIo;
use lance_io::scheduler::FileScheduler;

/// Threshold above which a single tail or global-buffer read is split into
/// independent concurrent range requests so cloud object stores saturate
/// multi-connection bandwidth.
const PARALLEL_CHUNK_MIN_BYTES: u64 = 2 * 1024 * 1024;

/// Target chunk size per independent logical submission.
const PARALLEL_CHUNK_SIZE_BYTES: u64 = 1024 * 1024;

/// Maximum number of concurrent logical `1 MiB` chunk submissions in flight
/// per tail or global-buffer read. (Note: a smaller `max_iop_size` inside
/// `ScanScheduler` may split one logical submission into multiple physical reads.)
const PARALLEL_CHUNK_MAX_CONCURRENCY: usize = 16;

pub(super) fn parallel_tail_read_enabled() -> bool {
    match std::env::var("LANCE_PARALLEL_TAIL_READ") {
        Ok(value) => !matches!(
            value.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        Err(_) => true,
    }
}

fn split_chunks(range: &Range<u64>) -> Vec<Range<u64>> {
    let mut chunks = Vec::new();
    let mut pos = range.start;
    while pos < range.end {
        let next = pos.saturating_add(PARALLEL_CHUNK_SIZE_BYTES).min(range.end);
        chunks.push(pos..next);
        pos = next;
    }
    chunks
}

fn validate_range_len(range: &Range<u64>) -> Result<usize> {
    if range.start > range.end {
        return Err(Error::invalid_input(format!(
            "Invalid byte range {range:?}: start is after end"
        )));
    }
    let total = range.end - range.start;
    if total > isize::MAX as u64 {
        return Err(Error::invalid_input(format!(
            "Byte range {range:?} exceeds maximum buffer allocation size ({})",
            isize::MAX
        )));
    }
    Ok(total as usize)
}

fn verify_chunk_len(chunk: &Range<u64>, bytes: &Bytes) -> Result<()> {
    let expected = validate_range_len(chunk)?;
    if bytes.len() != expected {
        return Err(Error::io(format!(
            "Short or mismatched chunk read for range {}..{}: expected {} bytes, got {}",
            chunk.start,
            chunk.end,
            expected,
            bytes.len()
        )));
    }
    Ok(())
}

/// Reads `range` from `scheduler`, splitting ranges `>= 2 MiB` into independent
/// bounded `1 MiB` logical submissions (`submit_single`) when enabled.
///
/// On the first error or short read, `try_collect` drops remaining sibling
/// futures and propagates the original error (already-submitted scheduler
/// requests may still complete in the background, bounded by
/// `PARALLEL_CHUNK_MAX_CONCURRENCY`).
pub async fn read_range_chunked_scheduler(
    scheduler: &FileScheduler,
    range: Range<u64>,
    priority: u64,
) -> Result<Bytes> {
    let total_usize = validate_range_len(&range)?;
    let total = range.end - range.start;
    if total == 0 {
        return Ok(Bytes::new());
    }
    if scheduler.has_payload_read_budget()
        || total < PARALLEL_CHUNK_MIN_BYTES
        || !parallel_tail_read_enabled()
    {
        let bytes = scheduler.submit_single(range.clone(), priority).await?;
        verify_chunk_len(&range, &bytes)?;
        return Ok(bytes);
    }

    let chunks = split_chunks(&range);
    let parts: Vec<Bytes> = stream::iter(chunks.into_iter().map(|chunk| async move {
        let bytes = scheduler.submit_single(chunk.clone(), priority).await?;
        verify_chunk_len(&chunk, &bytes)?;
        Ok::<Bytes, Error>(bytes)
    }))
    .buffered(PARALLEL_CHUNK_MAX_CONCURRENCY)
    .try_collect()
    .await?;

    let mut combined = BytesMut::with_capacity(total_usize);
    for part in parts {
        combined.extend_from_slice(&part);
    }
    Ok(combined.freeze())
}

/// Reads `range` from an `EncodingsIo`, splitting ranges `>= 2 MiB` into
/// independent bounded `1 MiB` logical submissions when enabled.
pub(super) async fn read_range_chunked_io(
    io: &Arc<dyn EncodingsIo>,
    range: Range<u64>,
    priority: u64,
) -> Result<Bytes> {
    let total_usize = validate_range_len(&range)?;
    let total = range.end - range.start;
    if total == 0 {
        return Ok(Bytes::new());
    }
    if io.has_payload_read_budget()
        || total < PARALLEL_CHUNK_MIN_BYTES
        || !parallel_tail_read_enabled()
    {
        let mut out = io.submit_request(vec![range.clone()], priority).await?;
        let bytes = out
            .pop()
            .ok_or_else(|| Error::internal("Range read returned no bytes".to_string()))?;
        verify_chunk_len(&range, &bytes)?;
        return Ok(bytes);
    }

    let chunks = split_chunks(&range);
    let parts: Vec<Bytes> = stream::iter(chunks.into_iter().map(|chunk| {
        let io = io.clone();
        async move {
            let mut out = io.submit_request(vec![chunk.clone()], priority).await?;
            let bytes = out.pop().ok_or_else(|| {
                Error::internal("Chunked range read returned no bytes".to_string())
            })?;
            verify_chunk_len(&chunk, &bytes)?;
            Ok::<Bytes, Error>(bytes)
        }
    }))
    .buffered(PARALLEL_CHUNK_MAX_CONCURRENCY)
    .try_collect()
    .await?;

    let mut combined = BytesMut::with_capacity(total_usize);
    for part in parts {
        combined.extend_from_slice(&part);
    }
    Ok(combined.freeze())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use futures::FutureExt;
    use futures::future::BoxFuture;
    use lance_core::utils::tempfile::TempStdDir;
    use lance_io::object_store::ObjectStore;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use object_store::path::Path as ObjPath;

    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[derive(Debug)]
    struct MockChunkIo {
        data: Bytes,
        delay: Duration,
        inflight: Arc<AtomicUsize>,
        peak_inflight: Arc<AtomicUsize>,
        submissions: Arc<AtomicUsize>,
        fail_at_offset: Option<u64>,
        short_read_at_offset: Option<u64>,
    }

    impl MockChunkIo {
        fn new(size: usize) -> Self {
            // Non-periodic across 1 MiB chunk boundaries so reordering any chunks fails equality.
            let buf: Vec<u8> = (0..size)
                .map(|i| (((i >> 20) ^ (i >> 12) ^ (i * 31 + 7)) & 0xff) as u8)
                .collect();
            Self {
                data: Bytes::from(buf),
                delay: Duration::from_millis(5),
                inflight: Arc::new(AtomicUsize::new(0)),
                peak_inflight: Arc::new(AtomicUsize::new(0)),
                submissions: Arc::new(AtomicUsize::new(0)),
                fail_at_offset: None,
                short_read_at_offset: None,
            }
        }
    }

    impl EncodingsIo for MockChunkIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            let data = self.data.clone();
            let delay = self.delay;
            let inflight = self.inflight.clone();
            let peak = self.peak_inflight.clone();
            let submissions = self.submissions.clone();
            let fail_at = self.fail_at_offset;
            let short_at = self.short_read_at_offset;

            submissions.fetch_add(1, Ordering::SeqCst);
            async move {
                let cur = inflight.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(delay).await;
                inflight.fetch_sub(1, Ordering::SeqCst);

                let mut out = Vec::with_capacity(ranges.len());
                for r in ranges {
                    if fail_at == Some(r.start) {
                        return Err(Error::io(format!("injected failure at offset {}", r.start)));
                    }
                    let mut slice = data.slice(r.start as usize..r.end as usize);
                    if short_at == Some(r.start) {
                        slice = slice.slice(0..slice.len().saturating_sub(17));
                    }
                    out.push(slice);
                }
                Ok(out)
            }
            .boxed()
        }
    }

    #[tokio::test]
    async fn test_chunked_io_small_range_and_kill_switch() {
        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }
        let mock = Arc::new(MockChunkIo::new(3 * 1024 * 1024));
        let io: Arc<dyn EncodingsIo> = mock.clone();

        // < 2 MiB stays a single submission.
        let small = read_range_chunked_io(&io, 0..(1536 * 1024), 0)
            .await
            .unwrap();
        assert_eq!(small, mock.data.slice(0..(1536 * 1024)));
        assert_eq!(mock.submissions.load(Ordering::SeqCst), 1);

        // Kill-switch forces single submission even for >= 2 MiB.
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_PARALLEL_TAIL_READ", "0");
        }
        let full = read_range_chunked_io(&io, 0..(3 * 1024 * 1024), 0)
            .await
            .unwrap();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }
        assert_eq!(full, mock.data);
        assert_eq!(mock.submissions.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_chunked_io_bounds_logical_concurrency_at_16() {
        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }
        // 20 MiB + 123 B => 21 logical chunks; peak concurrent submissions must be <= 16 and > 1.
        let size = 20 * 1024 * 1024 + 123;
        let mock = Arc::new(MockChunkIo::new(size));
        let io: Arc<dyn EncodingsIo> = mock.clone();

        let got = read_range_chunked_io(&io, 0..(size as u64), 0)
            .await
            .unwrap();
        assert_eq!(got, mock.data);
        assert_eq!(mock.submissions.load(Ordering::SeqCst), 21);
        let peak = mock.peak_inflight.load(Ordering::SeqCst);
        assert!(
            peak > 1 && peak <= PARALLEL_CHUNK_MAX_CONCURRENCY,
            "expected 1 < peak_inflight <= {}, got {}",
            PARALLEL_CHUNK_MAX_CONCURRENCY,
            peak
        );
    }

    #[tokio::test]
    async fn test_chunked_io_propagates_error_and_rejects_short_read() {
        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }
        let mut mock = MockChunkIo::new(4 * 1024 * 1024);
        mock.fail_at_offset = Some(2 * 1024 * 1024);
        let io: Arc<dyn EncodingsIo> = Arc::new(mock);
        let err = read_range_chunked_io(&io, 0..(4 * 1024 * 1024), 0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected failure at offset"),
            "unexpected error: {err}"
        );

        let mut short_mock = MockChunkIo::new(4 * 1024 * 1024);
        short_mock.short_read_at_offset = Some(1024 * 1024);
        let short_io: Arc<dyn EncodingsIo> = Arc::new(short_mock);
        let err = read_range_chunked_io(&short_io, 0..(4 * 1024 * 1024), 0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Short or mismatched chunk read"),
            "unexpected short-read error: {err}"
        );
    }

    /// Gate 1 r3 item #4: exercise `read_range_chunked_scheduler` against a real
    /// `ScanScheduler` configured with `max_iop_size < 1 MiB` (`256 KiB`),
    /// verifying physical splitting underneath logical `1 MiB` submissions
    /// returns byte-exact data.
    #[tokio::test]
    async fn test_chunked_scheduler_with_small_max_iop_size_physical_split() {
        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }
        let dir = TempStdDir::default();
        let file_path = dir.join("chunked_3mib.bin");
        let size = 3 * 1024 * 1024 + 513;
        // Non-periodic across 1 MiB chunk boundaries so reordering any chunks fails equality.
        let payload: Vec<u8> = (0..size)
            .map(|i| (((i >> 20) ^ (i >> 12) ^ (i * 19 + 3)) & 0xff) as u8)
            .collect();
        std::fs::write(&file_path, &payload).unwrap();

        let store = Arc::new(ObjectStore::local().with_max_iop_size_for_test(256 * 1024));
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let file_sched = scheduler
            .open_file(&obj_path, &CachedFileSize::new(size as u64))
            .await
            .unwrap();

        let stats_before = store.io_stats_incremental();
        let got = read_range_chunked_scheduler(&file_sched, 0..(size as u64), 0)
            .await
            .unwrap();
        let stats_after = store.io_stats_incremental();
        assert_eq!(got.as_ref(), payload.as_slice());
        // 3 MiB + 513 B => 4 logical 1 MiB submissions, split into 13 physical 256 KiB reads.
        assert!(
            stats_after.read_iops >= 13,
            "expected physical splitting into >=13 IOPs under max_iop_size=256 KiB, got {} (before={})",
            stats_after.read_iops,
            stats_before.read_iops
        );
    }

    #[tokio::test]
    async fn test_chunked_rejects_invalid_and_oversized_ranges_before_io() {
        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_PARALLEL_TAIL_READ");
        }

        let oversized = Range {
            start: 0u64,
            end: (isize::MAX as u64) + 1,
        };
        let reversed = Range {
            start: 42u64,
            end: 41u64,
        };

        // 1. EncodingsIo path must fail before any submission.
        let mock = Arc::new(MockChunkIo::new(64));
        let io: Arc<dyn EncodingsIo> = mock.clone();
        for range in [reversed.clone(), oversized.clone()] {
            let err = read_range_chunked_io(&io, range.clone(), 0)
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected InvalidInput for {range:?}, got {err:?}"
            );
        }
        assert_eq!(
            mock.submissions.load(Ordering::SeqCst),
            0,
            "invalid/oversized ranges must be rejected before submitting any I/O"
        );

        // 2. FileScheduler path must fail before scheduling any IOP.
        let store = Arc::new(ObjectStore::memory());
        let path = ObjPath::from("oversized_range_guard");
        store.put(&path, b"payload").await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
        let file_sched = scheduler
            .open_file(&path, &CachedFileSize::new(7))
            .await
            .unwrap();
        let _ = store.io_stats_incremental();
        for range in [reversed, oversized] {
            let err = read_range_chunked_scheduler(&file_sched, range.clone(), 0)
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected InvalidInput for {range:?}, got {err:?}"
            );
        }
        assert_eq!(scheduler.stats().iops, 0);
        assert_eq!(store.io_stats_incremental().read_iops, 0);
    }
}
