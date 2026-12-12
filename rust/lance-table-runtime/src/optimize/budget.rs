// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction memory budgeting and constrained-cgroup concurrency controls.
//!
//! Two complementary mechanisms live here:
//! 1. [`ActiveBatchReservation`]: tracks the `ReadMemoryBudget` reservation of
//!    the currently yielded decoded batch across compaction stream stages
//!    (including Blob V2 payload expansion and row-lineage column appends) until
//!    the compaction writer finishes consuming the batch.
//! 2. [`ConstrainedCompactionPolicy`] & [`CompactionConcurrencyGate`]: when the
//!    process runs inside a constrained cgroup (`< 2 GiB`, classified by
//!    [`lance_core::memory::constrained_cgroup_limit_bytes`]), bounds
//!    process-wide concurrent compaction tasks and scales per-task I/O,
//!    decode-batch, and writer-cache footprints. On `>= 2 GiB` or uncapped
//!    hosts, [`ConstrainedCompactionPolicy::current`] returns `None` (no-op).

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use arrow_schema::DataType;
use futures::Stream;
use lance_core::Result;
use lance_core::datatypes::Schema;
use lance_core::memory::{cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes};
use lance_encoding::decoder::estimate_bytes_per_row;
use lance_io::read_budget::Reservation;
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_table::format::Fragment;
use tokio::sync::Notify;

const MIB: u64 = 1024 * 1024;
const CGROUP_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

const CONSTRAINED_TASK_MEMORY_SHARE_BYTES: u64 = 192 * MIB;
const MAX_CONSTRAINED_CONCURRENT_TASKS: usize = 4;

const MIN_CONSTRAINED_IO_BUFFER_BYTES: u64 = 2 * MIB;
const MAX_CONSTRAINED_IO_BUFFER_BYTES: u64 = 16 * MIB;

const MIN_CONSTRAINED_BATCH_SIZE_BYTES: u64 = MIB;
const MAX_CONSTRAINED_BATCH_SIZE_BYTES: u64 = 16 * MIB;

const MIN_CONSTRAINED_WRITER_DATA_CACHE_BYTES: u64 = 4 * MIB;
const MAX_CONSTRAINED_WRITER_DATA_CACHE_BYTES: u64 = 32 * MIB;

/// Reservation for one decoded compaction batch (or one split piece).
///
/// Exclusive buffers owned only by this batch live in `exclusive`, while
/// buffers shared across multiple split pieces (such as a `DictionaryArray`'s
/// values buffer) are accounted once in `shared` and released when the last
/// piece holding them drops.
pub struct BatchReservation {
    exclusive: Reservation,
    shared: Option<Arc<Reservation>>,
}

impl BatchReservation {
    pub fn from_reservation(exclusive: Reservation) -> Self {
        Self {
            exclusive,
            shared: None,
        }
    }

    pub fn new(exclusive: Reservation, shared: Option<Arc<Reservation>>) -> Self {
        Self { exclusive, shared }
    }

    fn grow_by(&self, extra_bytes: u64) {
        self.exclusive
            .resize(self.exclusive.bytes().saturating_add(extra_bytes));
    }

    fn update_bytes(&self, total_bytes: u64) {
        let shared_bytes = self.shared.as_ref().map_or(0, |r| r.bytes());
        self.exclusive
            .resize(total_bytes.saturating_sub(shared_bytes));
    }
}

/// Shared slot holding the `ReadMemoryBudget` reservation of the batch
/// currently being transformed and written by one compaction task.
///
/// `HeldReservationStream` installs each yielded batch's reservation here and
/// clears it at the start of the next `poll_next` (and on `Drop`) so upstream
/// admission sees the batch's bytes until the writer finishes consuming it,
/// without risking self-deadlock on the next pull.
#[derive(Clone, Default)]
pub struct ActiveBatchReservation(Arc<Mutex<Option<BatchReservation>>>);

impl ActiveBatchReservation {
    pub fn set(&self, reservation: Option<BatchReservation>) {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = reservation;
    }

    pub fn take(&self) -> Option<BatchReservation> {
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        guard.take()
    }

    pub fn clear(&self) {
        self.set(None);
    }

    /// Grow the active batch reservation by `extra_bytes` before materializing
    /// additional payload bytes (such as Blob V2 inline/data payloads).
    pub fn grow_by(&self, extra_bytes: u64) {
        if extra_bytes == 0 {
            return;
        }
        let guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reservation) = guard.as_ref() {
            reservation.grow_by(extra_bytes);
        }
    }

    /// Reconcile the active batch reservation to the exact decoded byte size of
    /// a transformed batch (for example after Blob V2 expansion or appending
    /// hidden row-lineage columns).
    pub fn update_bytes(&self, bytes: u64) {
        let guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reservation) = guard.as_ref() {
            reservation.update_bytes(bytes);
        }
    }
}

type ChunkedBatchStream = Pin<Box<dyn Stream<Item = Result<Vec<RecordBatch>>> + Send>>;

/// Retains original decoded `ReadMemoryBudget` batch reservations (including
/// any active query overdraft) across the V1 row-group chunker.
///
/// The V1 writer wraps its input stream in `chunk_stream` /
/// `chunk_stream_with_sizes`, which buffers multiple `RecordBatch`es in a
/// `VecDeque` until `max_rows_per_group` rows are available. Moving each
/// batch's original `BatchReservation` out of `ActiveBatchReservation` into a
/// FIFO queue matched against yielded row groups keeps every buffered and
/// currently-writing batch — and any overdraft it holds — accounted until the
/// V1 writer finishes consuming that batch's last row. Paired with per-fragment
/// sibling `ScanBudget` readers in `prepare_reader`, the same query can still
/// admit subsequent fragments under `limit = 1` while concurrent queries wait
/// for the overdraft to release.
pub struct V1ChunkedBufferAccounting {
    active_reservation: ActiveBatchReservation,
}

impl V1ChunkedBufferAccounting {
    pub fn new(active_reservation: ActiveBatchReservation) -> Self {
        Self { active_reservation }
    }

    pub fn wrap_chunked_stream<F>(
        self,
        data: SendableRecordBatchStream,
        chunker: F,
    ) -> ChunkedBatchStream
    where
        F: FnOnce(SendableRecordBatchStream) -> ChunkedBatchStream,
    {
        let schema = data.schema();
        let state = Arc::new(Mutex::new(V1ChunkedBufferState::default()));
        let input = V1AccountedInputStream {
            inner: data,
            state: state.clone(),
            active_reservation: self.active_reservation,
        };
        let chunked = chunker(Box::pin(RecordBatchStreamAdapter::new(schema, input)));
        Box::pin(V1AccountedOutputStream {
            inner: Some(chunked),
            state,
        })
    }
}

#[derive(Default)]
struct V1ChunkedBufferState {
    /// FIFO queue of batches buffered inside `BatchReaderChunker`:
    /// `(remaining_rows_in_chunker, original_batch_reservation)`.
    buffered_batches: VecDeque<(usize, Option<BatchReservation>)>,
    /// Original batch reservations belonging to batches fully drained into the
    /// row group most recently yielded to the V1 writer.
    active_group_reservations: Vec<BatchReservation>,
}

impl V1ChunkedBufferState {
    fn on_input_batch(&mut self, batch: &RecordBatch, active_reservation: &ActiveBatchReservation) {
        let reservation = active_reservation.take();
        if batch.num_rows() == 0 {
            drop(reservation);
            return;
        }
        self.buffered_batches
            .push_back((batch.num_rows(), reservation));
    }

    fn release_active_group(&mut self) {
        self.active_group_reservations.clear();
    }

    fn on_output_group(&mut self, batches: &[RecordBatch]) {
        let mut rows_left: usize = batches.iter().map(RecordBatch::num_rows).sum();
        while rows_left > 0 {
            let Some((front_rows, _)) = self.buffered_batches.front_mut() else {
                break;
            };
            if rows_left < *front_rows {
                // Partially sliced batch still resides in the chunker's `VecDeque`,
                // so keep its original reservation (and any overdraft) alive until
                // its tail drains into a later row group.
                *front_rows -= rows_left;
                rows_left = 0;
            } else {
                let (rem_rows, reservation) = self.buffered_batches.pop_front().unwrap();
                rows_left -= rem_rows;
                if let Some(reservation) = reservation {
                    self.active_group_reservations.push(reservation);
                }
            }
        }
    }

    fn clear_all(&mut self) {
        self.active_group_reservations.clear();
        self.buffered_batches.clear();
    }
}

struct V1AccountedInputStream {
    inner: SendableRecordBatchStream,
    state: Arc<Mutex<V1ChunkedBufferState>>,
    active_reservation: ActiveBatchReservation,
}

impl Stream for V1AccountedInputStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(batch))) => {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.on_input_batch(&batch, &self.active_reservation);
                Poll::Ready(Some(Ok(batch)))
            }
            other => other,
        }
    }
}

struct V1AccountedOutputStream {
    inner: Option<ChunkedBatchStream>,
    state: Arc<Mutex<V1ChunkedBufferState>>,
}

impl Drop for V1AccountedOutputStream {
    fn drop(&mut self) {
        // Drop the inner chunker stream (and any buffered `RecordBatch`es)
        // before releasing their `ReadMemoryBudget` reservations.
        self.inner = None;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.clear_all();
    }
}

impl Stream for V1AccountedOutputStream {
    type Item = Result<Vec<RecordBatch>>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.release_active_group();
        }
        let Some(inner) = self.inner.as_mut() else {
            return Poll::Ready(None);
        };
        match inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(batches))) => {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.on_output_group(&batches);
                Poll::Ready(Some(Ok(batches)))
            }
            Poll::Ready(Some(Err(err))) => {
                // Drop `self.inner` BEFORE releasing reservations so buffered
                // `RecordBatch`es inside `BatchReaderChunker` cannot outlive
                // their accounting while async writer cleanup runs.
                self.inner = None;
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.clear_all();
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                self.inner = None;
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.clear_all();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Process-wide compaction resource bounds applied only inside constrained
/// cgroups (`< 2 GiB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstrainedCompactionPolicy {
    pub max_concurrent_tasks: usize,
    pub io_buffer_bytes: u64,
    pub batch_size_bytes: u64,
    pub writer_data_cache_bytes: u64,
    pub fragment_readahead: usize,
    pub decode_concurrency: usize,
}

impl ConstrainedCompactionPolicy {
    /// Returns the constrained policy for the current process's cgroup memory
    /// limit (cached for 1 second), or `None` when uncapped or `>= 2 GiB`.
    pub fn current() -> Option<Self> {
        Self::from_cgroup_limit(cached_cgroup_memory_limit_bytes())
    }

    /// Computes constrained compaction bounds for `memory_limit`, or `None`
    /// when `memory_limit` is `None` or at/above 2 GiB.
    pub fn from_cgroup_limit(memory_limit: Option<u64>) -> Option<Self> {
        let limit = constrained_cgroup_limit_bytes(memory_limit)?;
        let max_concurrent_tasks = usize::try_from(limit / CONSTRAINED_TASK_MEMORY_SHARE_BYTES)
            .unwrap_or(MAX_CONSTRAINED_CONCURRENT_TASKS)
            .clamp(1, MAX_CONSTRAINED_CONCURRENT_TASKS);
        let io_buffer_bytes = (limit / 64).clamp(
            MIN_CONSTRAINED_IO_BUFFER_BYTES,
            MAX_CONSTRAINED_IO_BUFFER_BYTES,
        );
        let batch_size_bytes = (limit / 96).clamp(
            MIN_CONSTRAINED_BATCH_SIZE_BYTES,
            MAX_CONSTRAINED_BATCH_SIZE_BYTES,
        );
        let writer_data_cache_bytes = (limit / 32).clamp(
            MIN_CONSTRAINED_WRITER_DATA_CACHE_BYTES,
            MAX_CONSTRAINED_WRITER_DATA_CACHE_BYTES,
        );
        Some(Self {
            max_concurrent_tasks,
            io_buffer_bytes,
            batch_size_bytes,
            writer_data_cache_bytes,
            fragment_readahead: 1,
            decode_concurrency: 1,
        })
    }
}

fn cached_cgroup_memory_limit_bytes() -> Option<u64> {
    static CACHE: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);
    let now = Instant::now();
    let mut guard = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((sampled_at, limit)) = *guard
        && now.duration_since(sampled_at) < CGROUP_SAMPLE_INTERVAL
    {
        return limit;
    }
    let limit = cgroup_memory_limit_bytes();
    *guard = Some((now, limit));
    limit
}

/// Best-effort row batch size targeting `target_bytes` using fragment file-size
/// metadata and schema-derived width estimates.
///
/// Used under constrained cgroups for V1 and V2.0 readers (whose decoders ignore
/// `FileReaderOptions::batch_size_bytes`), V1 writer row-group caps, and repack
/// readers. Compressed or heavily skewed inputs may still decode larger batches
/// than the metadata average predicts.
pub fn estimate_metadata_batch_size(
    fragments: &[Fragment],
    schema: &Schema,
    default_batch_size: usize,
    target_bytes: u64,
) -> usize {
    let default_batch_size = default_batch_size.max(1);
    let mut total_file_bytes: u64 = 0;
    let mut total_rows: u64 = 0;
    for fragment in fragments {
        let Some(rows) = fragment.physical_rows.filter(|&rows| rows > 0) else {
            continue;
        };
        let mut frag_bytes: u64 = 0;
        let mut has_known_size = false;
        for file in &fragment.files {
            if let Some(size) = file.file_size_bytes.get() {
                frag_bytes = frag_bytes.saturating_add(size.get());
                has_known_size = true;
            }
        }
        if has_known_size && frag_bytes > 0 {
            total_file_bytes = total_file_bytes.saturating_add(frag_bytes);
            total_rows = total_rows.saturating_add(rows as u64);
        }
    }
    let metadata_avg = if total_rows > 0 {
        total_file_bytes.div_ceil(total_rows)
    } else {
        0
    };
    let arrow_schema = arrow_schema::Schema::from(schema);
    let schema_avg = estimate_bytes_per_row(&DataType::Struct(arrow_schema.fields().clone()))
        .ceil()
        .max(1.0) as u64;
    let avg_bytes_per_row = metadata_avg.max(schema_avg).max(1);
    let rows = (target_bytes / avg_bytes_per_row).clamp(1, default_batch_size as u64);
    usize::try_from(rows).unwrap_or(default_batch_size)
}

/// Process-wide concurrency gate limiting active compaction tasks inside
/// constrained cgroups.
pub struct CompactionConcurrencyGate {
    active: Mutex<usize>,
    notify: Notify,
}

impl CompactionConcurrencyGate {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(0),
            notify: Notify::new(),
        }
    }

    /// Acquire a permit once fewer than `allowed.max(1)` compaction tasks are
    /// active in this gate.
    ///
    /// Registers with [`Notify`] via `notified().enable()` **before** inspecting
    /// `active` under lock so a concurrent release cannot race between unlock
    /// and await and leave an idle slot with a sleeping waiter.
    pub async fn acquire(&self, allowed: usize) -> CompactionPermit<'_> {
        let allowed = allowed.max(1);
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
                if *active < allowed {
                    *active += 1;
                    return CompactionPermit {
                        gate: self,
                        trim_on_drop: false,
                    };
                }
            }
            notified.await;
        }
    }

    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        *self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// RAII permit released when a compaction task completes, errors, or is
/// cancelled/dropped.
pub struct CompactionPermit<'a> {
    gate: &'a CompactionConcurrencyGate,
    trim_on_drop: bool,
}

impl CompactionPermit<'_> {
    /// Request a best-effort `malloc_trim(0)` right before releasing the slot.
    pub fn with_trim_on_drop(mut self) -> Self {
        self.trim_on_drop = true;
        self
    }
}

impl Drop for CompactionPermit<'_> {
    fn drop(&mut self) {
        if self.trim_on_drop {
            lance_core::memory::trim_glibc_heap();
        }
        {
            let mut active = self
                .gate
                .active
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *active = active.saturating_sub(1);
        }
        self.gate.notify.notify_waiters();
    }
}

static PROCESS_COMPACTION_GATE: LazyLock<CompactionConcurrencyGate> =
    LazyLock::new(CompactionConcurrencyGate::new);

/// Acquire a process-wide compaction task permit under a constrained cgroup.
pub async fn acquire_compaction_permit(allowed: usize) -> CompactionPermit<'static> {
    PROCESS_COMPACTION_GATE
        .acquire(allowed)
        .await
        .with_trim_on_drop()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use lance_file::version::ConcreteFileVersion;
    use lance_table::format::DataFile;
    use rstest::rstest;

    use super::*;
    use lance_core::datatypes::FieldId;

    #[rstest]
    #[case::uncapped(None, None)]
    #[case::at_threshold(Some(2 * 1024 * MIB), None)]
    #[case::above_threshold(Some(4 * 1024 * MIB), None)]
    #[case::zero_limit(
        Some(0),
        Some(ConstrainedCompactionPolicy {
            max_concurrent_tasks: 1,
            io_buffer_bytes: 2 * MIB,
            batch_size_bytes: MIB,
            writer_data_cache_bytes: 4 * MIB,
            fragment_readahead: 1,
            decode_concurrency: 1,
        })
    )]
    #[case::limit_256m(
        Some(256 * MIB),
        Some(ConstrainedCompactionPolicy {
            max_concurrent_tasks: 1,
            io_buffer_bytes: 4 * MIB,
            batch_size_bytes: (256 * MIB) / 96,
            writer_data_cache_bytes: 8 * MIB,
            fragment_readahead: 1,
            decode_concurrency: 1,
        })
    )]
    #[case::limit_384m(
        Some(384 * MIB),
        Some(ConstrainedCompactionPolicy {
            max_concurrent_tasks: 2,
            io_buffer_bytes: 6 * MIB,
            batch_size_bytes: 4 * MIB,
            writer_data_cache_bytes: 12 * MIB,
            fragment_readahead: 1,
            decode_concurrency: 1,
        })
    )]
    #[case::limit_1g(
        Some(1024 * MIB),
        Some(ConstrainedCompactionPolicy {
            max_concurrent_tasks: 4,
            io_buffer_bytes: 16 * MIB,
            batch_size_bytes: (1024 * MIB) / 96,
            writer_data_cache_bytes: 32 * MIB,
            fragment_readahead: 1,
            decode_concurrency: 1,
        })
    )]
    fn test_constrained_compaction_policy_sizing(
        #[case] limit: Option<u64>,
        #[case] expected: Option<ConstrainedCompactionPolicy>,
    ) {
        assert_eq!(
            ConstrainedCompactionPolicy::from_cgroup_limit(limit),
            expected
        );
    }

    #[test]
    fn test_estimate_metadata_batch_size_wide_and_narrow() {
        let wide_arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("payload", DataType::Binary, false),
        ]);
        let wide_schema = Schema::try_from(&wide_arrow).unwrap();

        // 512 rows, 16 MiB on disk => exact 32 KiB/row -> 4 MiB target => 128 rows.
        let mut frag = Fragment::new(0);
        frag.physical_rows = Some(512);
        frag.files.push(DataFile::new(
            "f0.lance",
            vec![FieldId::from(0), FieldId::from(1)],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            NonZeroU64::new(16 * MIB),
            None,
        ));
        assert_eq!(
            estimate_metadata_batch_size(&[frag], &wide_schema, 8192, 4 * MIB),
            128
        );

        // Missing file sizes fall back to schema estimate and stay capped by default_batch_size.
        let narrow_arrow = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int64, false)]);
        let narrow_schema = Schema::try_from(&narrow_arrow).unwrap();
        let mut unknown = Fragment::new(1);
        unknown.physical_rows = Some(500);
        assert_eq!(
            estimate_metadata_batch_size(&[unknown], &narrow_schema, 1024, 4 * MIB),
            1024
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_compaction_gate_bounds_concurrency_and_handles_cancellation() {
        let gate = Arc::new(CompactionConcurrencyGate::new());
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));

        // Stress concurrent tasks with allowed=2 and verify peak never exceeds 2.
        let mut handles = Vec::new();
        for _ in 0..16 {
            let gate = gate.clone();
            let in_flight = in_flight.clone();
            let max_seen = max_seen.clone();
            handles.push(tokio::spawn(async move {
                let _permit = gate.acquire(2).await;
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_seen.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                in_flight.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }
        assert!(max_seen.load(Ordering::SeqCst) <= 2);
        assert_eq!(gate.active_count(), 0);

        // Cancel a waiter while slot is occupied, then release holder -> next waiter wakes immediately.
        let holder = gate.acquire(1).await;
        let waiter_cancelled = tokio::spawn({
            let gate = gate.clone();
            async move {
                let _p = gate.acquire(1).await;
            }
        });
        let waiter_kept = tokio::spawn({
            let gate = gate.clone();
            async move {
                let _p = gate.acquire(1).await;
            }
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        waiter_cancelled.abort();
        let _ = waiter_cancelled.await;
        drop(holder);
        tokio::time::timeout(Duration::from_secs(5), waiter_kept)
            .await
            .expect("waiter must wake after holder drops and sibling waiter cancels")
            .unwrap();
        assert_eq!(gate.active_count(), 0);

        // Cancel an active holder task -> permit drops and wakes waiting task.
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let holder_task = tokio::spawn({
            let gate = gate.clone();
            async move {
                let _p = gate.acquire(1).await;
                let _ = entered_tx.send(());
                futures::future::pending::<()>().await;
            }
        });
        entered_rx.await.unwrap();
        let next_waiter = tokio::spawn({
            let gate = gate.clone();
            async move {
                let _p = gate.acquire(1).await;
            }
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        holder_task.abort();
        let _ = holder_task.await;
        tokio::time::timeout(Duration::from_secs(5), next_waiter)
            .await
            .expect("waiter must wake when active holder is cancelled")
            .unwrap();
        assert_eq!(gate.active_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_compaction_gate_no_lost_wakeup_under_rapid_handoff() {
        let gate = Arc::new(CompactionConcurrencyGate::new());
        // Hammer acquire/drop interleavings with allowed=1 to catch any lost wakeup
        // between active-check unlock and notified().await.
        for _ in 0..200 {
            let permit = gate.acquire(1).await;
            let waiter = tokio::spawn({
                let gate = gate.clone();
                async move {
                    let _p = gate.acquire(1).await;
                }
            });
            tokio::task::yield_now().await;
            drop(permit);
            tokio::time::timeout(Duration::from_secs(5), waiter)
                .await
                .expect("lost wakeup during rapid permit handoff")
                .unwrap();
        }
        assert_eq!(gate.active_count(), 0);
    }
}
