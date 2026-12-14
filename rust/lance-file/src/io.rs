// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use bytes::{Bytes, BytesMut};
use futures::{FutureExt, future::BoxFuture};
use lance_core::{
    Error,
    utils::{memory::MemoryReserver, request_planner::RequestPlanner, tokio::spawn},
};
use lance_encoding::EncodingsIo;
use lance_io::scheduler::FileScheduler;

use super::reader::DEFAULT_READ_CHUNK_SIZE;

/// Bytes each task copies when a range read in chunks is put back together:
/// small enough that a task holds its runtime thread for well under a
/// millisecond.
const REASSEMBLY_COPY_BYTES: usize = 1024 * 1024;
const ENCODING_REASSEMBLY: &str = "encoding I/O reassembly";
/// Headroom for the buffer owner, pool registration, and copy future bookkeeping.
const REASSEMBLY_CONTROL_BYTES: usize = 1024;

struct ReassembledBuffer {
    // Drop the buffer before returning its allowance.
    bytes: Vec<u8>,
    _reservation: Box<dyn Send + Sync>,
}

impl AsRef<[u8]> for ReassembledBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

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
async fn concat_chunks(
    chunks: Vec<Bytes>,
    range: Range<u64>,
    memory_reserver: Option<&dyn MemoryReserver>,
) -> lance_core::Result<Bytes> {
    let total_size = chunks
        .iter()
        .try_fold(0usize, |total, chunk| total.checked_add(chunk.len()))
        .ok_or_else(|| {
            Error::invalid_input(format!("encoding I/O chunk lengths overflow for {range:?}"))
        })?;
    if Some(total_size as u64) != range.end.checked_sub(range.start) {
        return Err(Error::internal(format!(
            "Encoding I/O returned {total_size} bytes for range {range:?}"
        )));
    }
    if total_size > isize::MAX as usize {
        return Err(Error::invalid_input(format!(
            "encoding I/O range {range:?} exceeds the contiguous allocation limit: requested_bytes={total_size}"
        )));
    }

    let on_tokio = tokio::runtime::Handle::try_current().is_ok();
    if let Some(pool) = memory_reserver {
        let reservation_bytes = total_size
            .checked_add(size_of::<ReassembledBuffer>() + REASSEMBLY_CONTROL_BYTES)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "encoding I/O reassembly reservation overflow: requested_bytes={total_size}"
                ))
            })?;
        // The source backings are still charged while admitting the copy.
        let reservation = pool.reserve(ENCODING_REASSEMBLY, reservation_bytes)?;
        let mut combined = ReassembledBuffer {
            bytes: Vec::with_capacity(total_size),
            _reservation: reservation,
        };
        let mut until_yield = REASSEMBLY_COPY_BYTES;
        // The awaiting future owns the partial copy, so cancellation frees it.
        for chunk in chunks {
            let mut remaining = chunk.as_ref();
            while !remaining.is_empty() {
                let (piece, rest) = remaining.split_at(until_yield.min(remaining.len()));
                combined.bytes.extend_from_slice(piece);
                remaining = rest;
                until_yield -= piece.len();
                if until_yield == 0 {
                    if on_tokio && combined.bytes.len() < total_size {
                        tokio::task::yield_now().await;
                    }
                    until_yield = REASSEMBLY_COPY_BYTES;
                }
            }
        }
        return Ok(Bytes::from_owner(combined));
    }
    if !on_tokio {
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

#[derive(Clone)]
pub struct LanceEncodingsIo {
    scheduler: FileScheduler,
    /// Optional explicit chunk-size override for splitting large ranges.
    /// When `None`, defaults to `DEFAULT_READ_CHUNK_SIZE.max(scheduler.max_iop_size())`
    /// so buffered stores do not split ranges that `FileScheduler` immediately
    /// re-coalesces and `concat_chunks` then copies.
    read_chunk_size: Option<u64>,
    decode_reservation: Option<Arc<dyn Send + Sync>>,
    _metadata_reservation: Option<Arc<dyn Send + Sync>>,
}

impl std::fmt::Debug for LanceEncodingsIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceEncodingsIo")
            .field("scheduler", &self.scheduler)
            .field("read_chunk_size", &self.read_chunk_size)
            .field("has_decode_reservation", &self.decode_reservation.is_some())
            .finish()
    }
}

impl LanceEncodingsIo {
    pub fn new(scheduler: FileScheduler) -> Self {
        Self {
            scheduler,
            read_chunk_size: None,
            decode_reservation: None,
            _metadata_reservation: None,
        }
    }

    pub fn with_read_chunk_size(mut self, read_chunk_size: u64) -> Self {
        self.read_chunk_size = Some(read_chunk_size);
        self
    }

    pub(crate) fn with_metadata_reservation(
        mut self,
        reservation: Option<Arc<dyn Send + Sync>>,
    ) -> Self {
        self._metadata_reservation = reservation;
        self
    }

    fn effective_read_chunk_size(&self) -> u64 {
        match self.read_chunk_size {
            Some(size) if self.scheduler.is_direct_io() => size.max(self.scheduler.max_iop_size()),
            Some(size) => size,
            None => DEFAULT_READ_CHUNK_SIZE.max(self.scheduler.max_iop_size()),
        }
    }
}

impl EncodingsIo for LanceEncodingsIo {
    fn has_payload_read_budget(&self) -> bool {
        self.scheduler.has_payload_read_budget()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.decode_reservation.clone()
    }

    fn with_decode_budget(&self, bytes: u64) -> lance_core::Result<Option<Arc<dyn EncodingsIo>>> {
        let reservation = self.scheduler.reserve_payload_workspace(bytes)?;
        Ok(reservation.map(|reservation| {
            // A detached decoder may still hold page metadata after the reader
            // is gone. Keep the file's metadata charge with the decode lease.
            let reservation = Arc::new((reservation, self._metadata_reservation.clone()));
            Arc::new(Self {
                decode_reservation: Some(reservation),
                ..self.clone()
            }) as Arc<dyn EncodingsIo>
        }))
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        self.scheduler.scoped_io_stats()
    }

    fn io_buffer_size(&self) -> Option<u64> {
        Some(self.scheduler.io_buffer_size())
    }

    fn coalesce_gap(&self) -> u64 {
        self.scheduler.block_size()
    }

    fn max_single_prefetch_size(&self) -> Option<u64> {
        self.scheduler
            .max_single_prefetch_size()
            .map(|size| size.min(self.effective_read_chunk_size()))
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_bypass_backpressure(),
            ..self.clone()
        }))
    }

    fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_io_stats(stats),
            ..self.clone()
        }))
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_block_size(gap),
            ..self.clone()
        }))
    }

    fn with_request_planner(&self, planner: Arc<RequestPlanner>) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.with_request_planner(planner),
            ..self.clone()
        }))
    }

    fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            scheduler: self.scheduler.clone().with_cloud_burst_coalescing(),
            ..self.clone()
        }))
    }

    fn submit_request_or_sync(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> lance_encoding::SubmittedIoRequest {
        let read_chunk_size = self.effective_read_chunk_size();
        for range in &ranges {
            if range.start > range.end {
                return lance_encoding::SubmittedIoRequest::Ready(
                    Err(lance_core::Error::invalid_input(format!(
                        "Invalid read range {}..{}: start is after end",
                        range.start, range.end
                    ))),
                    None,
                );
            }
            // Empty ranges skip the I/O layer in submit_request (avoiding
            // coalescing across out-of-bounds empty ranges like [99..100, 101..101]),
            // and oversized ranges require chunk splitting + reassembly.
            if range.is_empty() || range.end - range.start > read_chunk_size {
                return lance_encoding::SubmittedIoRequest::Pending(
                    self.submit_request(ranges, priority),
                );
            }
        }
        match self.scheduler.submit_request_or_sync(ranges, priority) {
            lance_io::scheduler::SubmittedRequest::Ready(res, reservation) => {
                let guard: Option<Arc<dyn Send + Sync>> = Some(Arc::new(reservation));
                lance_encoding::SubmittedIoRequest::Ready(res, guard)
            }
            lance_io::scheduler::SubmittedRequest::Pending(fut) => {
                lance_encoding::SubmittedIoRequest::Pending(fut)
            }
        }
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, lance_core::Result<Vec<bytes::Bytes>>> {
        if self.scheduler.has_payload_read_budget() {
            // Let the scheduler split and reassemble large requests within its
            // reservation. A second reassembly here would copy the leased bytes
            // into an uncharged allocation.
            return self.scheduler.submit_request(ranges, priority).boxed();
        }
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

        let read_chunk_size = self.effective_read_chunk_size();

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

        let memory_reserver = if needs_reassembly {
            self.scheduler.memory_reserver()
        } else {
            None
        };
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
            for (range, chunks) in ranges.into_iter().zip(results) {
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

                reassembled.push(concat_chunks(chunks, range, memory_reserver.as_deref()).await?);
            }
            Ok(reassembled)
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    use lance_core::{Error, utils::memory::MemoryReserver};
    use lance_encoding::SubmittedIoRequest;
    use lance_io::{
        object_store::ObjectStore,
        scheduler::{ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };

    use super::*;
    use crate::testing::FsFixture;
    use rstest::rstest;

    const POOL_CAPACITY: usize = 64 * 1024;
    const TEST_DATA: [u8; 64] =
        *b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/";

    #[derive(Debug)]
    struct CopyAdmission {
        before: usize,
        requested: usize,
        accepted: bool,
    }

    #[derive(Debug)]
    struct RecordingReserver {
        capacity: usize,
        used: Arc<AtomicUsize>,
        copies: Mutex<Vec<CopyAdmission>>,
        scheduler_copies: AtomicUsize,
    }

    impl RecordingReserver {
        fn new(capacity: usize) -> Self {
            Self {
                capacity,
                used: Arc::default(),
                copies: Mutex::default(),
                scheduler_copies: AtomicUsize::default(),
            }
        }
    }

    struct Charge {
        used: Arc<AtomicUsize>,
        bytes: usize,
    }

    impl Drop for Charge {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }

    impl MemoryReserver for RecordingReserver {
        fn reserve(&self, stage: &str, bytes: usize) -> lance_core::Result<Box<dyn Send + Sync>> {
            let result = self
                .used
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    used.checked_add(bytes)
                        .filter(|next| *next <= self.capacity)
                });
            if stage == ENCODING_REASSEMBLY {
                self.copies.lock().unwrap().push(CopyAdmission {
                    before: match result {
                        Ok(before) | Err(before) => before,
                    },
                    requested: bytes,
                    accepted: result.is_ok(),
                });
            }
            if stage == "scheduler read reassembly" {
                self.scheduler_copies.fetch_add(1, Ordering::Relaxed);
            }
            result.map_err(|used| {
                Error::execution(format!(
                    "{stage}: requested_bytes={bytes}, used_bytes={used}, limit={}",
                    self.capacity
                ))
            })?;
            Ok(Box::new(Charge {
                used: self.used.clone(),
                bytes,
            }))
        }
    }

    async fn accounted_reader(
        pool: &Arc<RecordingReserver>,
        lite: bool,
        data: &[u8],
        read_chunk_size: u64,
    ) -> (
        lance_core::utils::tempfile::TempObjFile,
        Arc<ScanScheduler>,
        LanceEncodingsIo,
    ) {
        let path = lance_core::utils::tempfile::TempObjFile::default();
        let store =
            Arc::new(ObjectStore::local().with_max_iop_size_for_test(2 * data.len() as u64));
        store.put(&path, data).await.unwrap();
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(lite),
                ..SchedulerConfig::new(64 * 1024)
            },
        )
        .with_memory_reserver(pool.clone())
        .unwrap();
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let io = LanceEncodingsIo::new(file).with_read_chunk_size(read_chunk_size);
        (path, scheduler, io)
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn charged_encoding_reassembly_retains_slices(#[case] lite: bool) {
        let pool = Arc::new(RecordingReserver::new(POOL_CAPACITY));
        let (_file, scheduler, io) = accounted_reader(&pool, lite, &TEST_DATA, 16).await;
        let baseline = pool.used.load(Ordering::Acquire);
        let SubmittedIoRequest::Pending(read) =
            io.submit_request_or_sync(vec![3..54, 54..54, 54..61], 0)
        else {
            panic!("a split range must use asynchronous I/O");
        };
        let output = read.await.unwrap();
        assert_eq!(output, [&TEST_DATA[3..54], &[][..], &TEST_DATA[54..61]]);
        assert_eq!(pool.scheduler_copies.load(Ordering::Relaxed), 0);

        let copy = output[0].clone();
        let slice = copy.slice(5..8);
        let single = output[2].clone();
        drop((output, io, scheduler));
        let both = pool.used.load(Ordering::Acquire);
        assert_eq!(single.as_ref(), &TEST_DATA[54..61]);
        drop(single);
        assert_eq!(slice.as_ref(), &TEST_DATA[8..11]);
        let retained = pool.used.load(Ordering::Acquire);
        assert!(retained >= 51, "retained destination charge was {retained}");
        assert!(both >= retained + 7);
        let copies = pool.copies.lock().unwrap();
        let [admission] = copies.as_slice() else {
            panic!("expected one encoding copy, got {copies:?}");
        };
        assert!(admission.accepted);
        assert!(admission.before >= baseline + 51);
        assert_eq!(retained, admission.requested);
        drop(copy);
        assert_eq!(pool.used.load(Ordering::Acquire), retained);
        drop(slice);
        assert_eq!(pool.used.load(Ordering::Acquire), 0);
        drop(
            pool.reserve("reuse pool after slice", POOL_CAPACITY)
                .unwrap(),
        );
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn encoding_reassembly_refuses_copy_and_retries_after_release(#[case] lite: bool) {
        // A destination of this size leaves room for local I/O task control
        // when the competing consumer makes the copy too large for the pool.
        let data = vec![3; 16 * 1024];
        let pool = Arc::new(RecordingReserver::new(POOL_CAPACITY));
        let (_file, scheduler, io) = accounted_reader(&pool, lite, &data, 4096).await;
        let baseline = pool.used.load(Ordering::Acquire);
        let range = 3..data.len() as u64 - 2;
        let submit = || io.submit_request(vec![range.clone()], 0);
        drop(submit().await.unwrap());
        assert_eq!(pool.used.load(Ordering::Acquire), baseline);
        let (before, requested) = {
            let copies = pool.copies.lock().unwrap();
            let [admission] = copies.as_slice() else {
                panic!("expected one encoding copy, got {copies:?}");
            };
            assert!(admission.accepted);
            (admission.before, admission.requested)
        };
        let competing_bytes = POOL_CAPACITY - (before + requested) + 1;
        let competing = pool.reserve("competing scan", competing_bytes).unwrap();
        let error = submit().await.unwrap_err();
        assert!(matches!(error, Error::Execution { .. }), "{error}");
        assert!(error.to_string().contains(ENCODING_REASSEMBLY), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("requested_bytes={requested}")),
            "{error}"
        );
        {
            let copies = pool.copies.lock().unwrap();
            let refused = &copies[1];
            assert!(!refused.accepted);
            assert_eq!(refused.before, before + competing_bytes);
            assert_eq!(refused.requested, requested);
        }
        assert_eq!(
            pool.used.load(Ordering::Acquire),
            baseline + competing_bytes
        );

        drop(competing);
        let output = submit().await.unwrap();
        assert_eq!(output, [&data[3..data.len() - 2]]);
        assert_eq!(pool.used.load(Ordering::Acquire), baseline + requested);
        assert_eq!(pool.scheduler_copies.load(Ordering::Relaxed), 0);
        drop((io, scheduler, output));
        assert_eq!(pool.used.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn cancelled_encoding_reassembly_releases_sources_and_partial_copy() {
        let pool = RecordingReserver::new(4 * REASSEMBLY_COPY_BYTES);
        let source = |size| {
            let reservation = pool.reserve("encoding test source backing", size).unwrap();
            Bytes::from_owner(ReassembledBuffer {
                bytes: vec![1; size],
                _reservation: reservation,
            })
        };
        let chunks = vec![source(REASSEMBLY_COPY_BYTES + 1), source(19)];
        let length = REASSEMBLY_COPY_BYTES + 20;
        let mut copy = Box::pin(concat_chunks(chunks, 0..length as u64, Some(&pool)));
        assert!(futures::poll!(copy.as_mut()).is_pending());
        {
            let copies = pool.copies.lock().unwrap();
            let [admission] = copies.as_slice() else {
                panic!("expected one encoding copy, got {copies:?}");
            };
            assert!(admission.accepted);
            assert_eq!(admission.before, length);
            assert_eq!(
                pool.used.load(Ordering::Acquire),
                length + admission.requested
            );
        }
        drop(copy);
        assert_eq!(pool.used.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn encoding_reassembly_checks_length_before_admission() {
        let pool = RecordingReserver::new(POOL_CAPACITY);
        let error = concat_chunks(
            vec![Bytes::from_static(b"one"), Bytes::from_static(b"two")],
            3..10,
            Some(&pool),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error}");
        assert!(
            error.to_string().contains("6 bytes for range 3..10"),
            "{error}"
        );
        assert!(pool.copies.lock().unwrap().is_empty());
    }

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

    #[tokio::test]
    async fn test_submit_request_or_sync_mixed_empty_range_at_eof() {
        use bytes::Bytes;
        use lance_io::object_store::ObjectStore;
        use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
        use lance_io::utils::CachedFileSize;
        use object_store::path::Path;

        let store = Arc::new(ObjectStore::memory());
        let path = Path::from("hundred_bytes");
        let payload: Vec<u8> = (0u8..100).collect();
        store.put(&path, &payload).await.unwrap();

        let scheduler = ScanScheduler::new(store, SchedulerConfig::new(64 * 1024));
        let file = scheduler
            .open_file(&path, &CachedFileSize::new(100))
            .await
            .unwrap()
            .with_block_size(16);
        let io = LanceEncodingsIo::new(file);

        // [99..100, 101..101] on a 100-byte file with coalesce gap >= 1 must
        // skip the empty range rather than coalescing into 99..101 past EOF.
        let res = match io.submit_request_or_sync(vec![99..100, 101..101], 0) {
            lance_encoding::SubmittedIoRequest::Ready(res, _guard) => res.unwrap(),
            lance_encoding::SubmittedIoRequest::Pending(fut) => fut.await.unwrap(),
        };
        assert_eq!(res.len(), 2);
        assert_eq!(res[0], Bytes::from_static(&[99]));
        assert!(res[1].is_empty());
    }

    // The sync fast path falls back to async if the I/O loop holds the queue lock.
    // Use one runtime thread so these assertions depend only on the byte budget.
    #[tokio::test(flavor = "current_thread")]
    async fn test_submit_request_or_sync_enforces_backpressure_when_consumer_paused() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::Duration;

        use bytes::Bytes;
        use futures::future::BoxFuture;
        use lance_io::object_store::ObjectStore;
        use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
        use lance_io::traits::Reader;
        use object_store::path::Path;

        #[derive(Debug)]
        struct AlwaysHitSyncReader {
            data: Bytes,
            path: Path,
            async_reads: Arc<AtomicU64>,
        }

        impl lance_core::deepsize::DeepSizeOf for AlwaysHitSyncReader {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                self.data.len()
            }
        }

        impl Reader for AlwaysHitSyncReader {
            fn path(&self) -> &Path {
                &self.path
            }
            fn block_size(&self) -> usize {
                1
            }
            fn io_parallelism(&self) -> usize {
                4
            }
            fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
                let len = self.data.len();
                Box::pin(async move { Ok(len) })
            }
            fn try_get_range_sync(
                &self,
                range: std::ops::Range<u64>,
            ) -> Option<object_store::Result<Bytes>> {
                Some(Ok(self
                    .data
                    .slice(range.start as usize..range.end as usize)))
            }
            fn get_range(
                &self,
                range: std::ops::Range<usize>,
            ) -> BoxFuture<'static, object_store::Result<Bytes>> {
                self.async_reads.fetch_add(1, Ordering::AcqRel);
                let bytes = self.data.slice(range);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>> {
                let data = self.data.clone();
                Box::pin(async move { Ok(data) })
            }
        }

        let async_reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(AlwaysHitSyncReader {
            data: Bytes::from(vec![7u8; 4096]),
            path: Path::from("bp_enc_io"),
            async_reads: async_reads.clone(),
        });
        let store = Arc::new(ObjectStore::memory());
        let scheduler = ScanScheduler::new(store, SchedulerConfig::new(1024));
        let file = scheduler.open_reader(reader).with_block_size(1);
        let io = LanceEncodingsIo::new(file);

        // Two 512-byte sync cache hits saturate the 1024-byte scan I/O budget.
        let g1 = match io.submit_request_or_sync(vec![0..512], 0) {
            lance_encoding::SubmittedIoRequest::Ready(Ok(bufs), guard) => {
                assert_eq!(bufs[0].len(), 512);
                guard
            }
            _ => panic!("expected first sync hit"),
        };
        let g2 = match io.submit_request_or_sync(vec![512..1024], 1) {
            lance_encoding::SubmittedIoRequest::Ready(Ok(bufs), guard) => {
                assert_eq!(bufs[0].len(), 512);
                guard
            }
            _ => panic!("expected second sync hit"),
        };
        // While the consumer is paused (guards held), a third lower-priority
        // request must fall back to the async queue and pause rather than
        // buffering beyond io_buffer_size.
        let fut3 = match io.submit_request_or_sync(vec![1024..1536], 2) {
            lance_encoding::SubmittedIoRequest::Pending(fut) => fut,
            lance_encoding::SubmittedIoRequest::Ready(_, _) => {
                panic!("sync hit bypassed scan io_buffer_size backpressure")
            }
        };
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(async_reads.load(Ordering::Acquire), 0);

        // Consuming/dropping the first guard refunds budget and unblocks fut3.
        drop(g1);
        let bufs3 = tokio::time::timeout(Duration::from_secs(2), fut3)
            .await
            .expect("third read must resume after backpressure refund")
            .unwrap();
        assert_eq!(bufs3[0].len(), 512);
        assert_eq!(async_reads.load(Ordering::Acquire), 1);

        // Dropping the remaining guard refunds the full 1024-byte budget so a
        // full-budget sync read succeeds immediately.
        drop(g2);
        match io.submit_request_or_sync(vec![0..1024], 3) {
            lance_encoding::SubmittedIoRequest::Ready(Ok(bufs), _guard) => {
                assert_eq!(bufs[0].len(), 1024);
            }
            _ => panic!("expected full-budget sync hit after releasing all guards"),
        }
    }

    #[tokio::test]
    async fn test_lance_encodings_io_enables_cloud_burst_coalescing() {
        use lance_io::object_store::{ObjectStore, uri_to_url};
        use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
        use object_store::path::Path;
        use std::ops::Range;

        let num_ranges = 24usize;
        let range_len = 32 * 1024u64;
        let gap = 96 * 1024u64;
        let stride = range_len + gap;
        let file_len = (num_ranges as u64) * stride;
        let payload: Vec<u8> = (0..file_len).map(|i| (i % 251) as u8).collect();
        let ranges: Vec<Range<u64>> = (0..num_ranges as u64)
            .map(|i| i * stride..i * stride + range_len)
            .collect();
        let path = Path::from("encodings_burst_test.bin");

        let mem = Arc::new(object_store::memory::InMemory::new());
        let cloud_store = Arc::new(
            ObjectStore::new(
                mem,
                uri_to_url("s3://test-bucket/").unwrap(),
                None,
                None,
                false,
                true,
                4,
                1,
                None,
            )
            .with_io_parallelism(4)
            .unwrap(),
        );
        cloud_store.put(&path, &payload).await.unwrap();

        let scheduler = ScanScheduler::new(
            cloud_store,
            SchedulerConfig {
                io_buffer_size_bytes: 256 << 20,
                use_lite_scheduler: Some(false),
            },
        );
        let file = scheduler
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap();
        let io = LanceEncodingsIo::new(file);

        // Plain LanceEncodingsIo (used for page metadata initialization and
        // PreparedBinaryValue::read_slices) keeps baseline coalescing so cached
        // or caller-retained Bytes::slice buffers never pin bridged gap bytes.
        let baseline_bytes = (num_ranges as u64) * range_len;
        let baseline_out = io.submit_request(ranges.clone(), 0).await.unwrap();
        assert_eq!(baseline_out.len(), ranges.len());
        assert_eq!(scheduler.stats().iops, num_ranges as u64);
        assert_eq!(scheduler.stats().bytes_read, baseline_bytes);

        // Opting in via EncodingsIo::with_cloud_burst_coalescing (used by
        // structural data scheduling) enables guarded burst coalescing.
        let burst_io = io.with_cloud_burst_coalescing().unwrap();
        let iops_before = scheduler.stats().iops;
        let out = burst_io.submit_request(ranges.clone(), 0).await.unwrap();
        assert_eq!(out.len(), ranges.len());
        for (r, b) in ranges.iter().zip(&out) {
            assert_eq!(b.as_ref(), &payload[r.start as usize..r.end as usize]);
        }
        assert_eq!(scheduler.stats().iops - iops_before, 16);
    }
}
