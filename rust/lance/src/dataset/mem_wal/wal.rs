// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Write-Ahead Log (WAL) flusher for durability.
//!
//! Batches are written as Arrow IPC streams with writer epoch metadata for fencing.
//! WAL files use bit-reversed naming to distribute files evenly across S3 keyspace.

use std::io::Cursor;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::MutexGuard as StdMutexGuard;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use std::time::Duration;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::Schema as ArrowSchema;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt};
use lance_core::{Error, FenceReason, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use tokio::sync::{Mutex, mpsc, watch};

use tracing::instrument;
use uuid::Uuid;

use super::manifest::ShardManifestStore;
use super::util::{
    WatchableOnceCell, parse_bit_reversed_filename, shard_wal_path, wal_entry_filename,
};

use super::index::IndexStore;
use super::memtable::batch_store::{BatchStore, StoredBatch};
use super::write::{BudgetLease, RecoveryBudgetController, schema_heap_bytes};

mod prefetch;
use prefetch::{IpcFrame, read_ipc_message_at};
pub(super) use prefetch::{VerifiedReplayPrefetch, WalReplayReader};

pub(super) mod pipeline;

#[cfg(test)]
mod lost_ack_tests;

#[cfg(test)]
mod pipeline_tests;

/// Key for storing writer epoch in Arrow IPC file schema metadata.
pub const WRITER_EPOCH_KEY: &str = "writer_epoch";
/// The memtable generation an entry's batches belong to. Absent in WAL-only
/// mode.
pub const GENERATION_KEY: &str = "generation";
/// Writer wall-clock time, in UTC millis, taken before any Blob v2 payload
/// referenced by the entry was uploaded. Base-table cleanup and replay use it
/// as a lower bound on the entry's `_blobs/` payloads.
pub const OLDEST_WRITE_MILLIS_KEY: &str = "oldest_write_millis";

/// Metadata keys a WAL entry carries about itself rather than about its batches.
const RESERVED_ENTRY_KEYS: &[&str] = &[
    WRITER_EPOCH_KEY,
    GENERATION_KEY,
    FENCE_SENTINEL_KEY,
    OLDEST_WRITE_MILLIS_KEY,
];

/// Marks a WAL entry as a data-less fence sentinel (observability only;
/// replay skips sentinels via their empty batch list).
pub const FENCE_SENTINEL_KEY: &str = "fence_sentinel";

/// True if `error` is a peer fence (a successor claimed a higher epoch).
#[cfg(test)]
fn is_fence_error(error: &Error) -> bool {
    error.fence_reason() == Some(FenceReason::PeerClaimedEpoch)
}

/// True if `error` is terminal for the writer (either fence kind): the WAL will
/// never advance, so durability waiters must be woken and later writes rejected.
pub(super) fn is_terminal_failure(error: &Error) -> bool {
    error.fence_reason().is_some()
}

/// Cloneable carrier that ferries a flush error across the async completion
/// channels (`WalFlusher::terminal_error` and the per-flush `done` cell), since
/// `lance_core::Error` is not `Clone`. Preserves the [`FenceReason`] so the typed
/// [`Error::Fenced`] can be rebuilt rather than flattened to a string.
#[derive(Clone, Debug)]
pub struct WalFlushFailure {
    /// The fence reason if terminal; `None` for an ordinary flush error.
    pub fence_reason: Option<FenceReason>,
    /// The error message carrying details about the flush failure.
    pub message: String,
}

impl WalFlushFailure {
    pub(crate) fn from_error(error: &Error) -> Self {
        Self {
            fence_reason: error.fence_reason(),
            message: error.to_string(),
        }
    }

    /// Rebuild a typed `Error`, restoring the fence reason when present.
    pub(crate) fn into_error(self) -> Error {
        // Strip the `"Writer fenced (...): "` prefix that `Error::Fenced::Display`
        // already included in `self.message` so rebuilding `Error::Fenced` does
        // not double-nest the prefix.
        match self.fence_reason {
            Some(FenceReason::PeerClaimedEpoch) => {
                let msg = self
                    .message
                    .strip_prefix("Writer fenced (peer claimed epoch): ")
                    .unwrap_or(&self.message);
                Error::fenced_by_peer(msg)
            }
            Some(FenceReason::PersistenceFailure) => {
                let msg = self
                    .message
                    .strip_prefix("Writer fenced (persistence failure): ")
                    .unwrap_or(&self.message);
                Error::writer_poisoned(msg)
            }
            None => Error::io(self.message),
        }
    }
}

#[derive(Debug)]
enum WriterLifecycle {
    Open,
    Stopped,
}

/// The writer's cursors, shared by the WAL-append task, the index-apply task,
/// every memtable's `IndexStore`, and every `put` waiting to become visible.
///
/// Two cursors are stored, one view is derived:
///
/// - `durable` — writer-global count of WAL-durable batches, advanced by the
///   WAL-append task. Exclusive; 0 means none.
/// - `indexed` — per-memtable count of indexed batches, advanced by the
///   index-apply task. It lives on the memtable's own `IndexStore`, not here,
///   because each memtable has its own indexes.
/// - `visible` — **derived, never stored**: a batch is visible once it is
///   indexed and, under `durable_write`, also durable.
///
/// Deriving `visible` rather than caching it is deliberate. A cached
/// `min(indexed, durable)` recomputed by two independent tasks is the classic
/// store-buffer race: with `Release`/`Acquire` each task can read the other's
/// *pre-store* value, so both compute a minimum below the true one, and a
/// max-clamped publish then leaves the cached value permanently short. A `put`
/// blocked on it would hang until some unrelated write happened to move a cursor
/// again. Every waiter recomputes visibility from the cursors when woken.
#[derive(Debug)]
pub struct WriterCursors {
    durable: AtomicUsize,
    /// Wakes waiters when cursors advance, the writer poisons, or the writer
    /// stops. The value records whether the writer is still alive.
    notify_tx: watch::Sender<WriterLifecycle>,
    notify_rx: watch::Receiver<WriterLifecycle>,
    /// First terminal failure. Shared so a poisoned writer wakes every waiter
    /// with the typed error, instead of leaving it blocked on a cursor that can
    /// never advance again.
    terminal_error: Arc<StdMutex<Option<WalFlushFailure>>>,
    /// Whether durability is part of visibility. Per-writer, not per-write:
    /// `visible` is a writer-wide definition, so a mix would need two visibility
    /// views over one memtable.
    durable_write: bool,
}

impl WriterCursors {
    pub fn new(durable_write: bool) -> Self {
        let (notify_tx, notify_rx) = watch::channel(WriterLifecycle::Open);
        Self {
            durable: AtomicUsize::new(0),
            notify_tx,
            notify_rx,
            terminal_error: Arc::new(StdMutex::new(None)),
            durable_write,
        }
    }

    /// Writer-global count of WAL-durable batches.
    pub fn durable(&self) -> usize {
        self.durable.load(Ordering::Acquire)
    }

    pub fn durable_write(&self) -> bool {
        self.durable_write
    }

    /// Advance the durability cursor. Monotonic, so an out-of-order completion
    /// can never walk it backwards.
    pub(crate) fn advance_durable(&self, global_count: usize) {
        self.durable.fetch_max(global_count, Ordering::AcqRel);
        self.wake();
    }

    /// Wake every waiter so it recomputes. Called after any cursor advances, and
    /// after the writer poisons.
    pub(crate) fn wake(&self) {
        self.notify_tx.send_modify(|_| {});
    }

    pub(super) fn stop(&self) {
        self.notify_tx.send_replace(WriterLifecycle::Stopped);
    }

    /// The visible prefix of one memtable, given its indexed prefix and its
    /// writer-global coordinate.
    pub fn visible_count(&self, indexed_count: usize, global_offset: usize) -> usize {
        if !self.durable_write {
            return indexed_count;
        }
        indexed_count.min(self.durable().saturating_sub(global_offset))
    }

    /// Lock `terminal_error`, ignoring mutex poisoning.
    ///
    /// A panic under this lock cannot tear the `Option` it guards: the sole
    /// writer builds the value first and assigns it whole, so a panic mid-section
    /// leaves the slot exactly as it was. Surfacing poison as an error instead
    /// would mask the latched `FenceReason` behind an unrelated "mutex poisoned"
    /// precisely when a caller needs the real reason — and would strand
    /// `mark_terminal_failure`, which has no error to return.
    fn lock_terminal_error(&self) -> StdMutexGuard<'_, Option<WalFlushFailure>> {
        self.terminal_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn check_poisoned(&self) -> Result<()> {
        if let Some(failure) = self.lock_terminal_error().clone() {
            return Err(failure.into_error());
        }
        Ok(())
    }

    /// Interrupt admission waits, including those inside custom backpressure
    /// controllers, when the writer can no longer make progress.
    pub(crate) async fn wait_for_failure(&self) -> Error {
        let mut receiver = self.notify_rx.clone();
        loop {
            receiver.borrow_and_update();
            if let Err(error) = self.check_poisoned() {
                return error;
            }
            if receiver.changed().await.is_err() {
                return Error::io("Writer cursor channel closed");
            }
        }
    }

    pub(crate) fn mark_terminal_failure(&self, error: &Error) {
        {
            let mut slot = self.lock_terminal_error();
            if slot.is_none() {
                *slot = Some(WalFlushFailure::from_error(error));
            }
        }
        // Wake waiters without advancing anything: each re-checks `terminal_error`
        // and returns the error rather than blocking on a cursor that can no
        // longer move.
        self.wake();
    }
}

/// Blocks a `put` until its batches are visible: indexed, and — in durable mode
/// — WAL-durable too.
///
/// Recomputes the condition on every wake instead of comparing against a cached
/// watermark. The notification also carries the lifetime of the writer.
pub struct BatchDurableWatcher {
    cursors: Arc<WriterCursors>,
    rx: watch::Receiver<WriterLifecycle>,
    /// The memtable the batches landed in; its `indexed_count` is the apply
    /// cursor being waited on. `None` in WAL-only mode, which has no indexes.
    indexes: Option<Arc<IndexStore>>,
    /// Local exclusive count this write needs indexed.
    target_indexed: usize,
    /// Writer-global exclusive count this write needs durable. Batch positions
    /// restart at 0 in every memtable while the durability cursor spans the
    /// writer's whole life, so the caller must globalize this.
    target_durable: usize,
}

impl BatchDurableWatcher {
    pub fn new(
        cursors: Arc<WriterCursors>,
        indexes: Option<Arc<IndexStore>>,
        target_indexed: usize,
        target_durable: usize,
    ) -> Self {
        let rx = cursors.notify_rx.clone();
        Self {
            cursors,
            rx,
            indexes,
            target_indexed,
            target_durable,
        }
    }

    /// Whether the write's batches are indexed — the weaker half of
    /// [`Self::is_visible`], with the append possibly still outstanding.
    fn is_indexed(&self) -> bool {
        // WAL-only mode has no indexes, so there is nothing to index-wait on.
        let indexed = match &self.indexes {
            Some(indexes) => indexes.indexed_count(),
            None => self.target_indexed,
        };
        indexed >= self.target_indexed
    }

    /// Whether the write is readable yet.
    fn is_visible(&self) -> bool {
        self.is_indexed()
            && (!self.cursors.durable_write() || self.cursors.durable() >= self.target_durable)
    }

    /// Wait until the write is visible. Returns the terminal failure of a
    /// poisoned writer or an error if the writer stops before the target is met.
    pub async fn wait(&mut self) -> Result<()> {
        self.wait_until(Self::is_visible).await
    }

    /// Wait until the write is indexed, leaving durability outstanding. Pairs
    /// with [`MemTableVisibility::Indexed`](crate::dataset::mem_wal::MemTableVisibility::Indexed)
    /// on the read side.
    ///
    /// Not an acknowledgement: a caller promising durability must still await
    /// [`Self::wait`].
    pub async fn wait_indexed(&mut self) -> Result<()> {
        self.wait_until(Self::is_indexed).await
    }

    async fn wait_until(&mut self, reached: fn(&Self) -> bool) -> Result<()> {
        loop {
            // Mark the current version seen *before* testing, so a wake-up landing
            // between the test and `changed()` below is not lost.
            let stopped = matches!(*self.rx.borrow_and_update(), WriterLifecycle::Stopped);
            self.cursors.check_poisoned()?;
            if reached(self) {
                return Ok(());
            }
            if stopped {
                return Err(Error::io("ShardWriter stopped before the write completed"));
            }
            self.rx
                .changed()
                .await
                .map_err(|_| Error::io("Writer cursor channel closed"))?;
        }
    }

    /// Non-blocking check.
    pub fn is_durable(&self) -> bool {
        self.is_visible()
    }
}

impl std::fmt::Debug for BatchDurableWatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchDurableWatcher")
            .field("target_indexed", &self.target_indexed)
            .field("target_durable", &self.target_durable)
            .finish()
    }
}

/// A single WAL entry representing a batch of batches.
#[derive(Debug, Clone)]
pub struct WalEntry {
    /// WAL entry position (1-based, sequential — see `FIRST_WAL_ENTRY_POSITION`).
    pub position: u64,
    /// Writer epoch at the time of write.
    pub writer_epoch: u64,
    /// Number of batches in this WAL entry.
    pub num_batches: usize,
}

/// Result of a WAL flush. Append-only: index application runs on its own task
/// (see `apply_index_range`), which records its own stats, so this no longer
/// carries index-update timing or row counts.
#[derive(Debug, Clone)]
pub struct WalFlushResult {
    /// WAL entry that was written (if any).
    pub entry: Option<WalEntry>,
    /// Duration of WAL I/O operation.
    pub wal_io_duration: std::time::Duration,
    /// Size of WAL data written in bytes.
    pub wal_bytes: usize,
}

/// Source for a WAL flush — either a `BatchStore` range (MemTable mode) or
/// a drainable in-memory pending queue (WAL-only mode).
pub enum WalFlushSource {
    /// MemTable mode: append the `[durable, end_batch_position)` range of a
    /// `BatchStore` to the WAL. Append-only — the index apply runs on its own
    /// task, so a failed append can no longer publish rows through it.
    BatchStore { batch_store: Arc<BatchStore> },
    /// Timer-driven: append whichever store still owes the WAL an append,
    /// resolved when the message is *handled*, not when it is enqueued.
    ///
    /// Carries no store on purpose. `MessageFactory` is synchronous and cannot
    /// take the async state lock, and capturing an `Arc<BatchStore>` once at
    /// handler construction would pin the first memtable forever.
    ///
    /// Resolution walks the live stores **oldest first** and takes the first with
    /// `global_end() > durable`. It must not simply take "the active memtable":
    /// a tick enqueued before a freeze is handled *after* it, would resolve to
    /// the new memtable, and would append its batches ahead of the outgoing
    /// memtable's tail. WAL entry positions are assigned in append-call order,
    /// replay walks them ascending, row positions follow, and primary-key recency
    /// is "newest visible row position wins" — so an out-of-order append silently
    /// inverts dedup after a crash: the stale row wins. A full scan looks fine.
    NextPending,
    /// WAL-only mode: drain all pending batches from the shared
    /// `WalOnlyState`. There are no in-memory indexes to update.
    WalOnly { state: Arc<WalOnlyState> },
}

impl WalFlushSource {
    fn kind(&self) -> &'static str {
        match self {
            Self::BatchStore { .. } => "BatchStore",
            Self::WalOnly { .. } => "WalOnly",
            Self::NextPending => "NextPending",
        }
    }
}

/// Message to trigger an index apply.
///
/// Carries the store the batches actually landed in, captured on the put path
/// *before* any freeze can rotate the memtable — pairing a new store with an old
/// store's end position would index the wrong range.
#[derive(Clone)]
pub struct TriggerIndexApply {
    pub batch_store: Arc<BatchStore>,
    pub indexes: Arc<IndexStore>,
    /// Local exclusive end of the range to cover.
    pub end_batch_position: usize,
}

impl std::fmt::Debug for TriggerIndexApply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TriggerIndexApply")
            .field("end_batch_position", &self.end_batch_position)
            .finish()
    }
}

/// What an `apply_index_range` call actually indexed. `rows_indexed == 0`
/// marks a routine coalesced no-op (the range was already covered) that must
/// not be recorded as an index update.
#[derive(Debug, Default, Clone, Copy)]
pub struct IndexApplyStats {
    pub rows_indexed: usize,
    /// Wall-clock time spent applying the range, including the thread-scheduling
    /// overhead of the blocking hand-off.
    pub duration: std::time::Duration,
}

/// Apply a contiguous range of batches to a memtable's in-memory indexes.
///
/// Runs on its own task, as the single sequential consumer of its own channel.
/// Being a single consumer is what makes it safe: it guarantees in-order,
/// contiguous ranges, which is exactly what `HnswGraph::insert_batch` requires —
/// it hard-rejects any range whose start is not `indexed_len`. Ordering comes
/// from the task, not from the flush interval, so triggering per-put is exactly
/// as safe as triggering on a timer.
///
/// It has its own channel rather than sharing the WAL flusher's, because
/// `TaskDispatcher::run` awaits `handle()` inline: a shared channel would put a
/// ~100ms S3 PUT in front of every latency-sensitive index apply.
pub async fn apply_index_range(
    cursors: &Arc<WriterCursors>,
    message: TriggerIndexApply,
) -> Result<IndexApplyStats> {
    let TriggerIndexApply {
        batch_store,
        indexes,
        end_batch_position,
    } = message;

    // Self-batching: a message handled while more puts queue behind it covers
    // everything committed so far, so the ones behind it find their range already
    // applied. Redundant messages are therefore *routine*, not exceptional, and
    // must be a clean no-op — never a call into `insert_batches`, whose HNSW arm
    // hard-rejects a non-contiguous start, and which is now terminal for the
    // writer.
    let start = indexes.indexed_count();
    if end_batch_position <= start {
        return Ok(IndexApplyStats::default());
    }

    // Every position in the range must exist. `get` returns `None` only for a
    // position past `committed_len`, so a hole means the caller asked to index a
    // batch the store never committed. Silently skipping it would let
    // `insert_batches` advance `indexed_count` past a never-indexed batch —
    // rows counted visible but absent from every index. Fail loudly; the handler
    // poisons and reopen rebuilds the indexes from the WAL.
    let stored: Vec<StoredBatch> = (start..end_batch_position)
        .map(|position| {
            batch_store.get(position).cloned().ok_or_else(|| {
                Error::internal(format!(
                    "index apply range [{start}, {end_batch_position}) is missing batch \
                     position {position}; batch_store committed_len is {}",
                    batch_store.len()
                ))
            })
        })
        .collect::<Result<_>>()?;

    // `insert_batches` advances `indexed_count` itself, once every index has
    // taken the batch. Time the whole hand-off so the recorded latency reflects
    // the blocking-pool scheduling too, matching the old inline-flush measurement.
    let rows_indexed: usize = stored.iter().map(|b| b.num_rows).sum();
    let apply_start = Instant::now();
    tokio::task::spawn_blocking(move || indexes.insert_batches(&stored))
        .await
        .map_err(|e| Error::internal(format!("Index apply task panicked: {e}")))??;
    let duration = apply_start.elapsed();

    // Wake anything waiting to become visible.
    cursors.wake();
    Ok(IndexApplyStats {
        rows_indexed,
        duration,
    })
}

/// Message to trigger a WAL flush.
///
/// Carries a `source` describing where to read batches from (BatchStore range
/// or pending queue) and an optional `done` cell for completion notification.
pub struct TriggerWalFlush {
    pub source: WalFlushSource,
    /// End batch position (exclusive). For `BatchStore`, flush batches after
    /// the writer-global durable cursor up to this. For `WalOnly`, indicates the
    /// position the durability watermark must reach for callers waiting on
    /// this flush. Use `usize::MAX` to flush all pending batches.
    pub end_batch_position: usize,
    /// Optional cell to write completion result.
    /// Uses `WalFlushFailure` (not `Error`) since `Error` doesn't implement
    /// `Clone`; the carrier preserves the fence reason so callers waiting on
    /// this cell still get a typed error.
    pub done: Option<WatchableOnceCell<std::result::Result<WalFlushResult, WalFlushFailure>>>,
}

impl std::fmt::Debug for TriggerWalFlush {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TriggerWalFlush")
            .field("source", &self.source.kind())
            .field("end_batch_position", &self.end_batch_position)
            .finish()
    }
}

/// Drainable pending-batch queue used by `ShardWriter` in WAL-only mode.
///
/// Lives in `wal.rs` (not `write.rs`) so the WAL flush plumbing can name it
/// without a circular dependency.
#[derive(Debug, Default)]
pub struct WalOnlyState {
    pub pending: StdMutex<PendingWalBatches>,
}

#[derive(Debug, Default)]
pub struct PendingWalBatches {
    /// Batches accumulated since the last successful flush. Each entry pairs
    /// the `RecordBatch` with its memory footprint and whether it terminates
    /// an atomic `push` write group (`end_of_write`) so WAL slicing never tears
    /// a multi-batch write across two WAL entries.
    batches: Vec<(RecordBatch, usize, bool)>,
    /// Sum of memory footprints of batches currently in `batches`. Drives
    /// backpressure accounting (`queue_bytes`).
    estimated_bytes: usize,
    /// Monotonic cumulative bytes pushed since the writer was opened. Drives
    /// size-based flush triggers without drain/push aliasing.
    total_pushed_bytes: usize,
    /// Cumulative count of batches pushed since the writer was opened.
    /// Drives the monotonic batch positions returned in `WriteResult`.
    next_batch_position: usize,
}

/// Snapshot of the pending queue used by the flush handler to attempt a
/// WAL append without removing the batches first. On success the handler
/// calls `WalOnlyState::commit_flushed(snapshot.count)` to remove the front
/// of the queue; on failure the batches stay in the queue so a later flush
/// can retry them, instead of being silently lost.
#[derive(Debug)]
pub struct WalOnlySnapshot {
    pub batches: Vec<RecordBatch>,
    pub count: usize,
}

/// A contiguous write-group-aligned slice snapshotted from [`WalOnlyState`]
/// starting at an arbitrary writer-global batch position (allowing Stage 1
/// encode-ahead / Stage 2 pipelining ahead of `commit_flushed`).
#[derive(Debug)]
pub(super) struct WalOnlySlice {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) global_end: usize,
}

impl WalOnlyState {
    /// Push batches and return the assigned `[start, end)` position range.
    /// Holds the lock for the entire push so position assignment is atomic.
    pub fn push(&self, batches: Vec<RecordBatch>) -> std::ops::Range<usize> {
        let mut pending = self
            .pending
            .lock()
            .expect("WalOnlyState pending mutex poisoned");
        let start = pending.next_batch_position;
        let count = batches.len();
        for (i, batch) in batches.into_iter().enumerate() {
            let bytes = batch.get_array_memory_size();
            let end_of_write = i + 1 == count;
            pending.estimated_bytes += bytes;
            pending.total_pushed_bytes = pending.total_pushed_bytes.saturating_add(bytes);
            pending.batches.push((batch, bytes, end_of_write));
        }
        pending.next_batch_position += count;
        start..pending.next_batch_position
    }

    /// Snapshot the pending queue for an attempted WAL append. Clones the
    /// `RecordBatch` handles (cheap; `RecordBatch` is `Arc`-backed) without
    /// removing them. The caller must call `commit_flushed(snapshot.count)`
    /// on success; on failure, the batches remain in the queue for the next
    /// flush attempt.
    pub fn snapshot_pending(&self) -> WalOnlySnapshot {
        let pending = self
            .pending
            .lock()
            .expect("WalOnlyState pending mutex poisoned");
        let batches: Vec<RecordBatch> = pending.batches.iter().map(|(b, _, _)| b.clone()).collect();
        let count = batches.len();
        WalOnlySnapshot { batches, count }
    }

    /// Snapshot a contiguous, write-group-aligned slice starting at writer-global
    /// position `from_global` up to `target_global_end` (exclusive) and soft byte
    /// cap `max_bytes`. Always includes at least one complete write group when
    /// any batch in `[from_global, target_global_end)` is present.
    pub(super) fn snapshot_from(
        &self,
        from_global: usize,
        target_global_end: usize,
        max_bytes: usize,
    ) -> Option<WalOnlySlice> {
        let pending = self
            .pending
            .lock()
            .expect("WalOnlyState pending mutex poisoned");
        let head = pending
            .next_batch_position
            .saturating_sub(pending.batches.len());
        let start_global = from_global.max(head);
        let end_global_limit = target_global_end.min(pending.next_batch_position);
        if start_global >= end_global_limit {
            return None;
        }
        let start_idx = start_global - head;
        let end_idx_limit = end_global_limit - head;

        let first_schema = pending.batches[start_idx].0.schema();
        let mut batches = Vec::new();
        let mut estimated_bytes = 0usize;
        let mut idx = start_idx;
        let mut groups_taken = 0usize;
        while idx < end_idx_limit {
            // Arrow IPC emits one Schema message per WAL entry, so stop before
            // a write group whose Arrow schema/metadata differs from the first
            // group in this slice (preserving every caller's custom metadata).
            if groups_taken > 0 {
                let group_schema = pending.batches[idx].0.schema_ref();
                if !Arc::ptr_eq(&first_schema, group_schema)
                    && first_schema.as_ref() != group_schema.as_ref()
                {
                    break;
                }
            }
            // Find the end of the complete write group starting at `idx`.
            let mut group_end = idx;
            let mut group_bytes = 0usize;
            while group_end < pending.batches.len() {
                let (_, bytes, end_of_write) = &pending.batches[group_end];
                group_bytes = group_bytes.saturating_add(*bytes);
                group_end += 1;
                if *end_of_write {
                    break;
                }
            }
            if groups_taken > 0
                && max_bytes > 0
                && estimated_bytes.saturating_add(group_bytes) > max_bytes
            {
                break;
            }
            for (batch, _, _) in &pending.batches[idx..group_end] {
                batches.push(batch.clone());
            }
            estimated_bytes = estimated_bytes.saturating_add(group_bytes);
            idx = group_end;
            groups_taken += 1;
            if max_bytes > 0 && estimated_bytes >= max_bytes {
                break;
            }
        }
        if batches.is_empty() {
            return None;
        }
        Some(WalOnlySlice {
            batches,
            global_end: head + idx,
        })
    }

    /// Remove the first `count` batches from the pending queue and decrement
    /// `estimated_bytes` accordingly. Called by the flush handler after the
    /// WAL append for those batches succeeded.
    pub fn commit_flushed(&self, count: usize) {
        if count == 0 {
            return;
        }
        let mut pending = self
            .pending
            .lock()
            .expect("WalOnlyState pending mutex poisoned");
        let take = count.min(pending.batches.len());
        let bytes_removed: usize = pending
            .batches
            .drain(0..take)
            .map(|(_, bytes, _)| bytes)
            .sum();
        pending.estimated_bytes = pending.estimated_bytes.saturating_sub(bytes_removed);
    }

    /// Pending batch count (for stats / triggers).
    pub fn batch_count(&self) -> usize {
        self.pending
            .lock()
            .ok()
            .map(|p| p.batches.len())
            .unwrap_or(0)
    }

    /// Pending bytes (for backpressure).
    pub fn queue_bytes(&self) -> usize {
        self.pending
            .lock()
            .ok()
            .map(|p| p.estimated_bytes)
            .unwrap_or(0)
    }

    /// Monotonic cumulative bytes pushed since writer open (for size-based flush triggers).
    pub(crate) fn total_pushed_bytes(&self) -> usize {
        self.pending
            .lock()
            .ok()
            .map(|p| p.total_pushed_bytes)
            .unwrap_or(0)
    }

    /// Position the next pushed batch will get. Equivalent to "total pushed
    /// since open."
    pub fn next_batch_position(&self) -> usize {
        self.pending
            .lock()
            .ok()
            .map(|p| p.next_batch_position)
            .unwrap_or(0)
    }
}

/// Background WAL flush coordinator for `ShardWriter`.
///
/// `WalFlusher` owns the durability watermark watch channel, the trigger
/// channel for the background flush handler, and the wal-flush completion
/// cell used by backpressure waiters. It does **not** own the object store,
/// the writer epoch, or the next-position counter — those live on the
/// shared `WalAppender`. The flusher delegates the actual WAL write to the
/// appender, optionally running a parallel index update in MemTable mode.
pub struct WalFlusher {
    /// The writer's cursors. Shared with the index-apply task and every
    /// memtable's `IndexStore`, so all three agree on what is visible.
    cursors: Arc<WriterCursors>,
    /// Underlying WAL append primitive — owns object store, epoch, and
    /// position discovery.
    wal_appender: Arc<WalAppender>,
    /// Shard ID cached for tracing.
    shard_id: Uuid,
    /// Channel to send flush messages.
    flush_tx: Option<mpsc::UnboundedSender<TriggerWalFlush>>,
    /// Cell for WAL flush completion notification.
    /// Created at construction and recreated after each flush.
    /// Used by backpressure to wait for WAL flushes.
    wal_flush_cell: std::sync::Mutex<Option<WatchableOnceCell<super::write::DurabilityResult>>>,
    /// Highest durable WAL entry position committed by this writer (`0` if none).
    /// Updated via `fetch_max(..., Release)` before `advance_durable` so
    /// `rotate_memtable` reads it lock-free without contending on `WriterState`.
    last_flushed_wal_entry_position: AtomicU64,
}

impl WalFlusher {
    /// Create a new WAL flusher backed by an existing `WalAppender`.
    ///
    /// The appender owns object store, epoch, and position state. The
    /// flusher adds the trigger channel and completion cell on top, and shares
    /// the writer's cursors.
    pub fn new(wal_appender: Arc<WalAppender>) -> Self {
        // Defaults to durable visibility; the writer replaces this with cursors
        // built from its own config.
        Self::with_cursors(wal_appender, Arc::new(WriterCursors::new(true)))
    }

    pub fn with_cursors(wal_appender: Arc<WalAppender>, cursors: Arc<WriterCursors>) -> Self {
        let shard_id = wal_appender.shard_id();
        let wal_flush_cell = WatchableOnceCell::new();
        Self {
            cursors,
            wal_appender,
            shard_id,
            flush_tx: None,
            wal_flush_cell: std::sync::Mutex::new(Some(wal_flush_cell)),
            last_flushed_wal_entry_position: AtomicU64::new(0),
        }
    }

    /// The writer's cursors, for the index-apply task and the memtables.
    pub fn cursors(&self) -> &Arc<WriterCursors> {
        &self.cursors
    }

    /// Set the flush channel for background flush handler.
    pub fn set_flush_channel(&mut self, tx: mpsc::UnboundedSender<TriggerWalFlush>) {
        self.flush_tx = Some(tx);
    }

    /// Underlying WAL appender (for tests and debug accessors).
    pub fn wal_appender(&self) -> &Arc<WalAppender> {
        &self.wal_appender
    }

    /// Track a batch for WAL durability.
    ///
    /// Returns a `BatchDurableWatcher` that can be awaited for durability.
    /// The actual batch data is stored in the BatchStore.
    /// Watch a write until it becomes visible.
    ///
    /// `target_indexed` is a **memtable-local** exclusive count; `target_durable`
    /// is a **writer-global** one. They are different coordinate spaces on
    /// purpose: batch positions restart at 0 in every memtable, while the
    /// durability cursor spans the writer's whole life. A local durable target
    /// would already be satisfied by a *previous* memtable's appends, and would
    /// ack a write that never reached the WAL. Callers globalize via
    /// `BatchStore::global_offset`.
    pub fn track_batch(
        &self,
        indexes: Option<Arc<IndexStore>>,
        target_indexed: usize,
        target_durable: usize,
    ) -> BatchDurableWatcher {
        BatchDurableWatcher::new(
            Arc::clone(&self.cursors),
            indexes,
            target_indexed,
            target_durable,
        )
    }

    /// The writer-global WAL durability cursor: how many batches of this
    /// writer's batch sequence are durable. Exclusive count; 0 means none.
    pub fn durable(&self) -> usize {
        self.cursors.durable()
    }

    /// Advance the durability cursor and wake waiters.
    pub(crate) fn advance_durable(&self, global_count: usize) {
        self.cursors.advance_durable(global_count);
    }

    /// Seed the highest committed WAL entry position on writer open (post-replay).
    pub(crate) fn seed_last_flushed_wal_entry_position(&self, position: u64) {
        self.last_flushed_wal_entry_position
            .fetch_max(position, Ordering::Release);
    }

    /// Record a durable WAL entry position. Monotonic (`fetch_max` with Release).
    pub(crate) fn record_flushed_wal_entry_position(&self, position: u64) {
        self.last_flushed_wal_entry_position
            .fetch_max(position, Ordering::Release);
    }

    /// Highest durable WAL entry position recorded by this flusher.
    pub(crate) fn last_flushed_wal_entry_position(&self) -> u64 {
        self.last_flushed_wal_entry_position.load(Ordering::Acquire)
    }

    /// Latch a terminal flush failure and wake every waiter (no cursor will
    /// advance again, so they must observe the error rather than block).
    /// Idempotent: only the first failure is retained.
    pub(crate) fn mark_terminal_failure(&self, error: &Error) {
        self.cursors.mark_terminal_failure(error);
    }

    /// Latch a terminal failure from outside the flush path (the index-apply
    /// task). Same effect: reads and writes fail fast, waiters wake with the
    /// typed error, and recovery is reopen -> replay.
    pub(crate) fn poison(&self, error: &Error) {
        self.cursors.mark_terminal_failure(error);
    }

    /// Fail fast with the typed error if this writer has been fenced (by a peer
    /// or its own persistence failure). Both the read and write paths call this
    /// so a poisoned writer can neither diverge further nor serve a snapshot
    /// that replay will not reproduce. Recovery is to reopen and replay.
    pub fn check_poisoned(&self) -> Result<()> {
        self.cursors.check_poisoned()
    }

    /// Signal that a WAL flush has completed and create a new cell for the next flush.
    ///
    /// Called after each successful WAL flush to notify backpressure waiters.
    pub(crate) fn signal_wal_flush_complete(&self) {
        let mut guard = self.wal_flush_cell.lock().unwrap();
        // Signal the current cell
        if let Some(cell) = guard.take() {
            cell.write(super::write::DurabilityResult::ok());
        }
        // Create a new cell for the next flush
        *guard = Some(WatchableOnceCell::new());
    }

    /// Trigger an immediate WAL flush.
    ///
    /// # Arguments
    ///
    /// * `source` - Where the flush should pull batches from (BatchStore range or pending queue).
    /// * `end_batch_position` - End batch position (exclusive); for `BatchStore`, the
    ///   range to flush; for `WalOnly`, the watermark callers are waiting for.
    /// * `done` - Optional cell to write completion result.
    pub fn trigger_flush(
        &self,
        source: WalFlushSource,
        end_batch_position: usize,
        done: Option<WatchableOnceCell<std::result::Result<WalFlushResult, WalFlushFailure>>>,
    ) -> Result<()> {
        if let Some(tx) = &self.flush_tx {
            tx.send(TriggerWalFlush {
                source,
                end_batch_position,
                done,
            })
            .map_err(|_| Error::io("WAL flush channel closed"))?;
        }
        Ok(())
    }

    /// Flush from the given source up to `end_batch_position`, optionally
    /// updating in-memory indexes in parallel with the WAL append.
    ///
    /// Delegates the actual WAL write to the underlying `WalAppender`
    /// (atomic put-if-not-exists, conflict retry, fence-on-write).
    ///
    /// Returns an empty `WalFlushResult` if there is nothing to flush.
    #[instrument(name = "wal_flush", level = "info", skip_all, fields(shard_id = %self.shard_id, end_batch_position))]
    pub async fn flush(
        &self,
        source: &WalFlushSource,
        end_batch_position: usize,
    ) -> Result<WalFlushResult> {
        let result = match source {
            WalFlushSource::BatchStore { batch_store } => {
                self.flush_from_batch_store(batch_store, end_batch_position)
                    .await
            }
            WalFlushSource::WalOnly { state } => self.flush_from_wal_only(state).await,
            // The handler resolves a tick to a concrete store before it gets
            // here, because only it can take the async state lock.
            WalFlushSource::NextPending => Err(Error::internal(
                "WalFlushSource::NextPending must be resolved by the flush handler",
            )),
        };
        // A terminal failure means the watermark can never advance; latch the
        // poison so waiters wake with the typed error and later writes fail fast.
        if let Err(e) = &result
            && is_terminal_failure(e)
        {
            self.mark_terminal_failure(e);
        }
        result
    }

    /// Append this store's un-appended suffix to the WAL. **Append-only.**
    ///
    /// The index apply used to run here, concurrently, under a `tokio::join!`.
    /// That was the source of the dirty read: `join!` runs both arms to
    /// completion and does not cancel the index arm when the append fails, so a
    /// failed append still advanced the cursor readers keyed off. The two
    /// operations have nothing in common — one is an in-memory microsecond write,
    /// the other a ~100ms S3 PUT billed per call — so they now run on separate
    /// tasks with separate cursors, and this one only ever touches the WAL.
    async fn flush_from_batch_store(
        &self,
        batch_store: &BatchStore,
        end_batch_position: usize,
    ) -> Result<WalFlushResult> {
        // Where this store's un-appended suffix begins, derived from the
        // writer-global durability cursor. `local_end` clamps a cursor that
        // predates this memtable to 0 and one past its end to `committed_len`.
        let start_batch_position = batch_store.local_end(self.durable());

        // Already appended past this end: nothing to do. Redundant triggers are
        // routine (a put and the freeze can both target the same range), so this
        // is the common case, not an error.
        if start_batch_position >= end_batch_position {
            return Ok(empty_flush_result());
        }

        // Blob descriptors are inserted before their shared packed sidecar is
        // finalized so several puts can use one object. Finish that object before
        // any of those descriptors enter the WAL: after the append succeeds,
        // replay is allowed to expose every descriptor in this range.
        batch_store.finish_blob_pack().await.map_err(|error| {
            Error::writer_poisoned(format!(
                "failed to finalize Blob v2 pack before WAL append: {error}"
            ))
        })?;

        // Every position in the range must exist. `get` returns `None` only for a
        // position past `committed_len`, so a hole means we were asked to append a
        // batch the store never committed. Silently skipping it while still
        // advancing durability to `end_batch_position` (below) would mark an
        // un-appended batch durable and lose it on replay — a divergence that
        // survives the crash and hides from a full scan. Return a terminal error
        // so `flush` poisons the writer; reopen replays the WAL.
        let stored_batches: Vec<StoredBatch> = (start_batch_position..end_batch_position)
            .map(|batch_position| {
                batch_store.get(batch_position).cloned().ok_or_else(|| {
                    Error::writer_poisoned(format!(
                        "WAL flush range [{start_batch_position}, {end_batch_position}) is \
                         missing batch position {batch_position}; batch_store committed_len is {}",
                        batch_store.len()
                    ))
                })
            })
            .collect::<Result<_>>()?;

        let record_batches: Vec<RecordBatch> =
            stored_batches.iter().map(|s| s.data.clone()).collect();

        let start = Instant::now();
        let append_result = self
            .wal_appender
            .append_for_generation(
                record_batches,
                Some(batch_store.generation()),
                // Every committed batch was covered before it committed.
                batch_store.oldest_write_millis().unwrap_or(0),
            )
            .await?;
        let wal_io_duration = start.elapsed();

        // Advance the writer-global durability cursor and wake waiters. The range
        // just appended is `[start, end)` *local to this store*, so it must be
        // lifted into the writer's coordinate space before it is published —
        // otherwise a fresh memtable's small local end would be compared against a
        // cursor carrying a previous memtable's larger one.
        //
        // Direct `WalFlusher::flush` intentionally leaves writer-state WAL entry
        // position bookkeeping to the flush pipeline (`WalFlushLoop`), matching
        // `append_active_without_state_update` in replay tests.
        self.advance_durable(batch_store.global_offset() + end_batch_position);
        self.signal_wal_flush_complete();

        Ok(WalFlushResult {
            entry: Some(WalEntry {
                position: append_result.entry_position,
                writer_epoch: self.wal_appender.writer_epoch(),
                num_batches: append_result.num_batches,
            }),
            wal_io_duration,
            wal_bytes: append_result.wal_bytes,
        })
    }

    async fn flush_from_wal_only(&self, state: &Arc<WalOnlyState>) -> Result<WalFlushResult> {
        // Snapshot the pending queue (clone-only; cheap because RecordBatch
        // is Arc-backed). If the append fails the batches stay in the queue
        // for the next flush attempt. If it succeeds we truncate the front.
        let snapshot = state.snapshot_pending();
        if snapshot.count == 0 {
            return Ok(empty_flush_result());
        }

        let start = Instant::now();
        let append_result = self.wal_appender.append(snapshot.batches).await?;
        let wal_io_duration = start.elapsed();

        // Append succeeded — record durable position, remove flushed batches
        // from the front of the queue, then advance the durability cursor.
        self.record_flushed_wal_entry_position(append_result.entry_position);
        state.commit_flushed(snapshot.count);
        self.advance_durable(self.durable() + snapshot.count);

        Ok(WalFlushResult {
            entry: Some(WalEntry {
                position: append_result.entry_position,
                writer_epoch: self.wal_appender.writer_epoch(),
                num_batches: append_result.num_batches,
            }),
            wal_io_duration,
            wal_bytes: append_result.wal_bytes,
        })
    }

    /// Stats accessor: best-effort next-position hint, mirrored from the
    /// underlying appender.
    pub fn next_wal_entry_position(&self) -> u64 {
        self.wal_appender.next_entry_position_hint()
    }

    /// Get the current durable watermark.
    pub fn durable_watermark(&self) -> usize {
        self.cursors.durable()
    }

    /// Get a watcher for WAL flush completion.
    ///
    /// Returns a watcher that resolves when the next WAL flush completes.
    /// Used by backpressure to wait for WAL flushes when the buffer is full.
    pub fn wal_flush_watcher(
        &self,
    ) -> Option<super::util::WatchableOnceCellReader<super::write::DurabilityResult>> {
        self.wal_flush_cell
            .lock()
            .unwrap()
            .as_ref()
            .map(|cell| cell.reader())
    }

    /// Get the shard ID.
    pub fn shard_id(&self) -> Uuid {
        self.shard_id
    }

    /// Get the writer epoch (delegated to the underlying appender).
    pub fn writer_epoch(&self) -> u64 {
        self.wal_appender.writer_epoch()
    }

    /// Get the path for a WAL entry.
    pub fn wal_entry_path(&self, wal_entry_position: u64) -> Path {
        self.wal_appender.wal_entry_path(wal_entry_position)
    }
}

/// Sentinel "nothing to flush" result, shared by `WalFlusher` and the
/// `WalFlushHandler` early-out path in `write.rs`.
pub fn empty_flush_result() -> WalFlushResult {
    WalFlushResult {
        entry: None,
        wal_io_duration: std::time::Duration::ZERO,
        wal_bytes: 0,
    }
}

/// A WAL entry read from storage for replay.
#[derive(Debug)]
pub struct WalEntryData {
    /// Writer epoch from the WAL entry.
    pub writer_epoch: u64,
    /// Record batches from the WAL entry.
    pub batches: Vec<RecordBatch>,
}

impl WalEntryData {
    /// Read a WAL entry from storage.
    ///
    /// # Arguments
    ///
    /// * `storage` - Object store to read from
    /// * `path` - Path to the WAL entry (Arrow IPC file)
    ///
    /// # Returns
    ///
    /// The parsed WAL entry data, or an error if reading/parsing fails.
    #[instrument(name = "wal_entry_read", level = "debug", skip_all, fields(path = %path))]
    pub async fn read(storage: &Storage, path: &Path) -> Result<Self> {
        // Read the file
        let data = storage
            .read_object(path)
            .await
            .map_err(|e| Error::io(format!("Failed to read WAL file: {}", e)))?
            .bytes()
            .await
            .map_err(|e| Error::io(format!("Failed to get WAL file bytes: {}", e)))?;

        // Parse as Arrow IPC stream
        let cursor = Cursor::new(data);
        let reader = StreamReader::try_new(cursor, None)
            .map_err(|e| Error::io(format!("Failed to open Arrow IPC stream reader: {}", e)))?;

        // Extract writer epoch from schema metadata (at start of stream)
        let schema = reader.schema();
        let writer_epoch = schema
            .metadata()
            .get(WRITER_EPOCH_KEY)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        // Read all batches
        let mut batches = Vec::new();
        for batch_result in reader {
            let batch = batch_result.map_err(|e| {
                Error::io(format!("Failed to read batch from Arrow IPC stream: {}", e))
            })?;
            batches.push(batch);
        }

        Ok(Self {
            writer_epoch,
            batches,
        })
    }
}

// ============================================================================
// Generic WAL Appender and Tailer
// ============================================================================

/// First valid WAL entry position. Positions are 1-based so that a
/// `ShardManifest::replay_after_wal_entry_position` of 0 unambiguously means
/// "no flush has ever stamped the cursor" — replay then starts at position 1
/// without needing to consult `sstables`, which an external
/// compactor may legitimately drain back to empty.
/// First valid WAL entry position (1-based).
pub(super) const FIRST_WAL_ENTRY_POSITION: u64 = 1;

/// Protocol ceiling for bounded concurrent in-flight conditional WAL PUTs per
/// shard (`ENT-5633`).
///
/// Any future increase to this ceiling requires widening Zone-1 serial warm-up
/// and post-gap orphan window inspection before raising writer concurrency.
pub(super) const MAX_IN_FLIGHT_WAL_PUTS: usize = 4;

/// Result of writing a writer's startup fence sentinel(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FenceSentinelResult {
    /// Position of the primary fence sentinel placed at the first gap. Replay
    /// stops here so unacknowledged post-gap orphans are never replayed.
    pub(super) fence_position: u64,
    /// Highest sentinel position written during startup fencing. Equals
    /// `fence_position` on the normal path (zero extra PUTs); strictly greater
    /// than `fence_position` only when pre-existing post-gap orphans existed in
    /// `(fence_position, fence_position + MAX_IN_FLIGHT_WAL_PUTS)` and were
    /// bridged + sealed with a closing sentinel.
    pub(super) tail_position: u64,
}

/// Epoch anchor discovered when the exact `replay_after_wal_entry_position`
/// entry is missing (e.g., pruned by external GC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundaryEpochAnchor {
    Found(u64),
    EmptyPostGc,
    MissingAnchorWithHigherEntries,
}
const MAX_APPEND_CREATE_CONFLICTS: usize = 1024;
const APPEND_CONFLICT_REFRESH_INTERVAL: usize = 16;
const MAX_CURSOR_PROBE: u64 = 4096;
// Apart from the hint itself, try at most three point probes on startup.
const MAX_STARTUP_CURSOR_PROBE: u64 = 3;
// Abandon startup directory listing once total listed keys exceed this cap
// (roughly two S3 ListObjectsV2 pages), so routine takeover never scans a
// shard's lifetime retained WAL history.
const MAX_STARTUP_LIST_ENTRIES: usize = 2000;
// Bounded concurrent HEAD batch width when resuming point probes past
// `MAX_STARTUP_CURSOR_PROBE` after hitting `MAX_STARTUP_LIST_ENTRIES`.
const STARTUP_RESUME_PROBE_CONCURRENCY: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscoveryMode {
    Standard,
    StartupCappedList { max_list_entries: usize },
    StartupProbingOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    FoundGap(u64),
    HintMissing,
    Exhausted { last_existing: u64 },
}

/// Retry policy for transient WAL persistence failures before the writer
/// self-fences. On a non-conflict object-store error the appender retries the
/// *same* WAL position up to `max_retries` times with exponential backoff from
/// `base_delay`; exhausting the budget poisons the writer
/// ([`Error::writer_poisoned`]).
#[derive(Debug, Clone, Copy)]
pub struct WalRetryConfig {
    /// Maximum number of retries for a transient WAL write failure before the
    /// writer self-fences.
    pub max_retries: usize,
    /// Base duration for exponential backoff between retry attempts.
    pub base_delay: Duration,
}

impl Default for WalRetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay: Duration::from_millis(50),
        }
    }
}

impl WalRetryConfig {
    /// Backoff before retry `attempt` (1-based), capped so a wedged store can't
    /// block the flush task indefinitely.
    fn backoff(&self, attempt: usize) -> Duration {
        const MAX_BACKOFF: Duration = Duration::from_secs(5);
        let shift = attempt.saturating_sub(1).min(16) as u32;
        self.base_delay
            .checked_mul(1u32 << shift)
            .unwrap_or(MAX_BACKOFF)
            .min(MAX_BACKOFF)
    }
}

/// Result of appending a WAL entry.
#[derive(Debug, Clone)]
pub struct WalAppendResult {
    pub shard_id: Uuid,
    pub entry_position: u64,
    pub num_batches: usize,
    pub num_rows: usize,
    pub wal_bytes: usize,
}

/// A WAL entry read from storage.
#[derive(Debug, Clone)]
pub struct WalReadEntry {
    pub shard_id: Uuid,
    pub entry_position: u64,
    /// Writer epoch recorded in the WAL entry's IPC schema metadata.
    /// Replay logic uses this to fence-check against the current epoch.
    pub writer_epoch: u64,
    /// True if this entry was written by a pipelined (`max_in_flight_puts > 1`)
    /// writer and may therefore appear as an unacknowledged lower-epoch
    /// post-gap orphan after a predecessor crash.
    pub(crate) pipelined: bool,
    /// Generation the batches belong to, when the entry records one.
    pub(crate) generation: Option<u64>,
    /// The entry's [`OLDEST_WRITE_MILLIS_KEY`], absent on older entries.
    pub(crate) oldest_write_millis: Option<i64>,
    pub batches: Vec<RecordBatch>,
}

#[derive(Debug, Clone, Copy)]
enum WalAppendPosition {
    Undiscovered,
    Next(u64),
    /// Set before issuing a PUT so dropping the future cannot let another
    /// append mistake that PUT for its own, even with identical bytes.
    Unconfirmed(u64),
}

/// WAL appender for a single MemWAL shard with epoch fencing.
///
/// Writes Arrow IPC entries atomically using put-if-not-exists. A failed PUT
/// is retried at the same position. A first-attempt conflict tries the next
/// position after checking for a fence.
#[derive(Debug)]
pub struct WalAppender {
    storage: Arc<Storage>,
    wal_dir: Path,
    manifest_store: Arc<ShardManifestStore>,
    shard_id: Uuid,
    writer_epoch: u64,
    next_entry_position: Mutex<WalAppendPosition>,
    /// Mirrors `next_entry_position` for cheap sync observability (stats).
    /// Seeded at construction from `manifest.wal_entry_position_last_seen + 1`
    /// so reopened shards report the post-recovery cursor immediately;
    /// updated after each successful append.
    next_entry_position_hint: AtomicU64,
    /// Retry budget for transient persistence failures before self-fencing.
    retry: WalRetryConfig,
}

impl WalAppender {
    /// Open a WAL appender and claim a new writer epoch.
    pub async fn open(
        storage: Arc<Storage>,
        base_path: Path,
        dir_id: &str,
        shard_id: Uuid,
        shard_spec_id: u32,
    ) -> Result<Self> {
        let manifest_store = Arc::new(ShardManifestStore::new(
            storage.clone(),
            &base_path,
            dir_id,
            shard_id,
            2,
        ));
        let (writer_epoch, manifest) = manifest_store.claim_epoch(shard_spec_id).await?;
        let position_hint = manifest
            .wal_entry_position_last_seen
            .max(manifest.replay_after_wal_entry_position)
            .saturating_add(1);
        Ok(Self::with_claimed_epoch(
            storage,
            base_path,
            dir_id,
            shard_id,
            manifest_store,
            writer_epoch,
            position_hint,
            WalRetryConfig::default(),
        ))
    }

    /// Create a WAL appender for a shard whose epoch was already claimed by
    /// the caller (e.g. `ShardWriter::open` claims once then injects the
    /// resulting epoch into both the shard writer and its appender).
    ///
    /// `next_entry_position_hint_seed` should be
    /// `manifest.wal_entry_position_last_seen + 1` so the sync observability
    /// accessor (`next_entry_position_hint` / `WalFlusher::next_wal_entry_position`)
    /// reflects the post-recovery cursor immediately after open instead of
    /// reading 0 until the first append has discovered the true tip. The
    /// authoritative position counter is still discovered lazily on the
    /// first append.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_claimed_epoch(
        storage: Arc<Storage>,
        base_path: Path,
        dir_id: &str,
        shard_id: Uuid,
        manifest_store: Arc<ShardManifestStore>,
        writer_epoch: u64,
        next_entry_position_hint_seed: u64,
        retry: WalRetryConfig,
    ) -> Self {
        Self {
            storage,
            wal_dir: shard_wal_path(&base_path, dir_id, &shard_id),
            manifest_store,
            shard_id,
            writer_epoch,
            next_entry_position: Mutex::new(WalAppendPosition::Undiscovered),
            next_entry_position_hint: AtomicU64::new(next_entry_position_hint_seed),
            retry,
        }
    }

    /// Shard id.
    pub fn shard_id(&self) -> Uuid {
        self.shard_id
    }

    /// Writer epoch recorded in the shard manifest.
    pub fn writer_epoch(&self) -> u64 {
        self.writer_epoch
    }

    /// Resolved path for a WAL entry at `position`.
    pub(crate) fn wal_entry_path(&self, position: u64) -> Path {
        self.wal_dir.clone().join(wal_entry_filename(position))
    }

    /// Cheap sync accessor for the next entry position the appender will
    /// assign on its next `append`. Seeded from the shard manifest at
    /// construction (so reopened shards report the post-recovery cursor
    /// immediately) and updated after each successful append. Used for
    /// stats observability; not authoritative — the actual next position
    /// is discovered lazily by `append`.
    pub(crate) fn next_entry_position_hint(&self) -> u64 {
        self.next_entry_position_hint.load(Ordering::SeqCst)
    }

    /// Monotonically advance the best-effort next-entry-position hint. Called
    /// by the pipelined WAL flusher only when contiguous committed entries
    /// advance `next_commit_pos`.
    pub(crate) fn update_next_entry_position_hint(&self, next_position: u64) {
        self.next_entry_position_hint
            .fetch_max(next_position, Ordering::SeqCst);
    }

    /// Seed the appender's next-position counter from a known value
    /// (e.g. one past the highest WAL entry observed during MemTable
    /// replay on `ShardWriter::open`). Skips the first-append lazy
    /// discovery probe.
    pub(crate) async fn seed_next_position(&self, position: u64) {
        let mut guard = self.next_entry_position.lock().await;
        *guard = WalAppendPosition::Next(position);
        self.next_entry_position_hint
            .store(position, Ordering::SeqCst);
    }

    /// Append batches as one durable WAL entry.
    ///
    /// If an in-flight PUT remains unconfirmed, including when the append is
    /// cancelled, reopen the appender before attempting another append.
    pub async fn append(&self, batches: Vec<RecordBatch>) -> Result<WalAppendResult> {
        // WAL-only entries reference no Blob v2 uploads, so now is a valid bound.
        let now = crate::utils::temporal::utc_now().timestamp_millis();
        self.append_for_generation(batches, None, now).await
    }

    pub(crate) async fn append_for_generation(
        &self,
        batches: Vec<RecordBatch>,
        generation: Option<u64>,
        oldest_write_millis: i64,
    ) -> Result<WalAppendResult> {
        validate_appender_batches(&batches)?;
        let wal_data = Bytes::from(serialize_appender_batches(
            &batches,
            self.writer_epoch,
            generation,
            Some(oldest_write_millis),
        )?);
        let num_batches = batches.len();
        let num_rows = batches.iter().map(RecordBatch::num_rows).sum();
        self.append_encoded(wal_data, num_batches, num_rows).await
    }

    /// Persist a pre-serialized Arrow IPC WAL payload at an explicit
    /// pre-allocated WAL position without holding `next_entry_position` across
    /// the network round-trip (enabling bounded concurrent in-flight PUTs).
    ///
    /// - When `allow_conflict_advance == true` (Zone-1 serial warm-up, single
    ///   in-flight slot), a first-touch `AlreadyExists` after `check_fenced()`
    ///   passes advances past a predecessor's late orphan slot and returns the
    ///   actual landed `entry_position`.
    /// - When `allow_conflict_advance == false` (Zone-2 pipelined slots), any
    ///   first-touch `AlreadyExists` checks fencing and self-poisons the writer
    ///   so no out-of-order slot can silently skip or collide.
    /// - Lost-ack recovery (`AlreadyExists` after a retryable `Other` error)
    ///   verifies exact byte equality + `verify_writer_epoch` before succeeding.
    /// - The entry must be durable by `deadline_millis` (wall clock): each
    ///   attempt times out then, and none starts after it. The writer poisons
    ///   instead, since base-table cleanup may delete the entry's Blob v2
    ///   payloads after it. A PUT the store commits after its timeout is not
    ///   covered.
    pub(crate) async fn put_encoded_at_position(
        &self,
        mut pos: u64,
        wal_data: Bytes,
        num_batches: usize,
        num_rows: usize,
        allow_conflict_advance: bool,
        deadline_millis: Option<i64>,
    ) -> Result<WalAppendResult> {
        let wal_bytes = wal_data.len();
        let position_overflow =
            || Error::io(format!("WAL position overflow for shard {}", self.shard_id));

        let mut conflicts = 0;
        let mut io_attempts = 0;
        let missed_deadline = |pos: u64, io_attempts: usize| {
            Error::writer_poisoned(format!(
                "WAL entry for shard {} at position {pos} missed its Blob v2 upload deadline \
                 after {io_attempts} retries; its payloads may be collected, reopen to replay",
                self.shard_id
            ))
        };
        loop {
            let time_left = match deadline_millis {
                Some(deadline) => {
                    let left = deadline
                        .saturating_sub(crate::utils::temporal::utc_now().timestamp_millis());
                    if left <= 0 {
                        return Err(missed_deadline(pos, io_attempts));
                    }
                    Some(Duration::from_millis(left.unsigned_abs()))
                }
                None => None,
            };
            let path = self.wal_entry_path(pos);
            let put = atomic_put(self.storage.as_ref(), &path, wal_data.clone());
            let outcome = match time_left {
                Some(left) => tokio::time::timeout(left, put)
                    .await
                    .map_err(|_| missed_deadline(pos, io_attempts))?,
                None => put.await,
            };
            match outcome {
                Ok(()) => break,
                Err(AtomicPutError::AlreadyExists) if io_attempts > 0 => {
                    let matches = self.wal_entry_matches(&path, &wal_data).await;
                    self.manifest_store
                        .verify_writer_epoch(self.writer_epoch)
                        .await?;
                    let detail = match matches {
                        Ok(true) => break,
                        Ok(false) => "stored WAL entry differs from the attempted append".into(),
                        Err(error) => format!("could not read the stored WAL entry: {error}"),
                    };
                    return Err(Error::writer_poisoned(format!(
                        "could not verify WAL position {pos} for shard {} after a failed PUT: \
                         {detail}; reopen to replay",
                        self.shard_id
                    )));
                }
                Err(AtomicPutError::AlreadyExists) => {
                    self.check_fenced().await?;
                    if !allow_conflict_advance {
                        return Err(Error::writer_poisoned(format!(
                            "unexpected WAL slot conflict at pipelined position {pos} for shard {}; \
                             reopen to replay",
                            self.shard_id
                        )));
                    }
                    conflicts += 1;
                    if conflicts >= MAX_APPEND_CREATE_CONFLICTS {
                        return Err(Error::writer_poisoned(format!(
                            "WAL append for shard {} failed after {} Zone-1 conflicts; reopen to replay",
                            self.shard_id, conflicts
                        )));
                    }
                    pos = pos.checked_add(1).ok_or_else(position_overflow)?;
                }
                Err(AtomicPutError::Other(error)) => {
                    // Transient manifest read failure after an unconfirmed PUT
                    // must not exit with a non-terminal error (which would drop
                    // `io_attempts` and let a fresh retry misclassify our own
                    // landed entry as a first-touch conflict). Stay in-loop and
                    // either retry with the same bytes or poison on exhaustion.
                    if let Err(fence_err) = self.check_fenced().await
                        && is_terminal_failure(&fence_err)
                    {
                        return Err(fence_err);
                    }
                    if io_attempts >= self.retry.max_retries {
                        return Err(Error::writer_poisoned(format!(
                            "WAL persistence failed for shard {} at position {} after {} retries; \
                             in-memory state may diverge from the durable WAL, reopen to replay: {}",
                            self.shard_id, pos, self.retry.max_retries, error
                        )));
                    }
                    io_attempts += 1;
                    tokio::time::sleep(self.retry.backoff(io_attempts)).await;
                }
            }
        }

        Ok(WalAppendResult {
            shard_id: self.shard_id,
            entry_position: pos,
            num_batches,
            num_rows,
            wal_bytes,
        })
    }

    /// Persist a pre-serialized Arrow IPC WAL payload at the next available
    /// WAL position (with conflict resolution, retry, and lost-ack recovery).
    pub(crate) async fn append_encoded(
        &self,
        wal_data: Bytes,
        num_batches: usize,
        num_rows: usize,
    ) -> Result<WalAppendResult> {
        let wal_bytes = wal_data.len();

        let mut position = self.next_entry_position.lock().await;
        let mut pos = self.resolve_append_position(*position).await?;
        let position_overflow =
            || Error::io(format!("WAL position overflow for shard {}", self.shard_id));

        // `conflicts` counts position races across the append; `io_attempts` is
        // the per-position retry budget for transient PUT failures. The latter
        // only grows while we sit on one position — the sole advancing branch is
        // `io_attempts == 0`, so it never carries across positions.
        let mut conflicts = 0;
        let mut io_attempts = 0;
        loop {
            let path = self.wal_entry_path(pos);
            *position = WalAppendPosition::Unconfirmed(pos);
            match atomic_put(self.storage.as_ref(), &path, wal_data.clone()).await {
                Ok(()) => break,
                Err(AtomicPutError::AlreadyExists) if io_attempts > 0 => {
                    // The key supplies the sequence. The exact IPC bytes include
                    // the epoch, batches, and any generation or target metadata.
                    let matches = self.wal_entry_matches(&path, &wal_data).await;
                    // A successor can claim the epoch while the object is read.
                    self.manifest_store
                        .verify_writer_epoch(self.writer_epoch)
                        .await?;
                    let detail = match matches {
                        Ok(true) => break,
                        Ok(false) => "stored WAL entry differs from the attempted append".into(),
                        Err(error) => format!("could not read the stored WAL entry: {error}"),
                    };
                    return Err(Error::writer_poisoned(format!(
                        "could not verify WAL position {pos} for shard {} after a failed PUT: \
                         {detail}; reopen to replay",
                        self.shard_id
                    )));
                }
                Err(AtomicPutError::AlreadyExists) => {
                    // First touch of this slot: an ordinary position conflict
                    // (stale cursor, our own earlier entries, or contention). Keep
                    // the slot retryable if the fence check cannot complete.
                    *position = WalAppendPosition::Next(pos);
                    self.check_fenced().await?;
                    conflicts += 1;
                    if conflicts >= MAX_APPEND_CREATE_CONFLICTS {
                        return Err(Error::io(format!(
                            "WAL append for shard {} failed after {} conflicts",
                            self.shard_id, conflicts
                        )));
                    }
                    pos = pos.checked_add(1).ok_or_else(position_overflow)?;
                    *position = WalAppendPosition::Next(pos);
                    if conflicts % APPEND_CONFLICT_REFRESH_INTERVAL == 0 {
                        // Discovery can start from a lagging hint. Do not revisit
                        // a position that might hold an earlier append's bytes.
                        pos = pos.max(self.discover_next_position().await?);
                    }
                }
                Err(AtomicPutError::Other(error)) => {
                    // A successor fence is terminal — don't waste the retry budget.
                    self.check_fenced().await?;
                    if io_attempts >= self.retry.max_retries {
                        return Err(Error::writer_poisoned(format!(
                            "WAL persistence failed for shard {} at position {} after {} retries; \
                             in-memory state may diverge from the durable WAL, reopen to replay: {}",
                            self.shard_id, pos, self.retry.max_retries, error
                        )));
                    }
                    io_attempts += 1;
                    tokio::time::sleep(self.retry.backoff(io_attempts)).await;
                    // Retry the same position with the same bytes.
                }
            }
        }
        let next = pos.checked_add(1).ok_or_else(position_overflow)?;
        *position = WalAppendPosition::Next(next);
        self.next_entry_position_hint.store(next, Ordering::SeqCst);
        Ok(WalAppendResult {
            shard_id: self.shard_id,
            entry_position: pos,
            num_batches,
            num_rows,
            wal_bytes,
        })
    }

    async fn resolve_append_position(&self, position: WalAppendPosition) -> Result<u64> {
        match position {
            WalAppendPosition::Undiscovered => self.discover_next_position().await,
            WalAppendPosition::Next(pos) => Ok(pos),
            WalAppendPosition::Unconfirmed(pos) => {
                self.manifest_store
                    .verify_writer_epoch(self.writer_epoch)
                    .await?;
                Err(Error::writer_poisoned(format!(
                    "previous WAL PUT at position {pos} for shard {} was not confirmed; reopen to replay",
                    self.shard_id
                )))
            }
        }
    }

    async fn wal_entry_matches(
        &self,
        path: &Path,
        mut expected: &[u8],
    ) -> lance_io::storage::Result<bool> {
        let data = self.storage.read_object(path).await?;
        if data.meta.size != expected.len() as u64 {
            return Ok(false);
        }
        let mut chunks = data.into_stream();
        while let Some(chunk) = chunks.try_next().await? {
            let Some(remaining) = expected.strip_prefix(chunk.as_ref()) else {
                return Ok(false);
            };
            expected = remaining;
        }
        Ok(expected.is_empty())
    }

    /// Check that this writer's epoch has not been fenced.
    pub async fn check_fenced(&self) -> Result<()> {
        self.manifest_store.check_fenced(self.writer_epoch).await
    }

    /// Drop a data-less sentinel at the first empty WAL gap so the
    /// predecessor's next `append` collides on PUT-IF-NOT-EXISTS and learns it
    /// is fenced. Returns only the primary fence sentinel position (see
    /// [`Self::write_fence_sentinel_with_tail`] for post-gap orphan bridging).
    pub(crate) async fn write_fence_sentinel(&self) -> Result<u64> {
        Ok(self.write_fence_sentinel_with_tail().await?.fence_position)
    }

    pub(super) async fn write_startup_fence_sentinel(&self) -> Result<FenceSentinelResult> {
        // Use the cheap hint for shallow tails. For a deep native S3 tail,
        // try a capped directory listing before resuming bounded point probes
        // so takeover stays fast on deep tails without scanning large retained
        // pre-watermark WAL history.
        let mode = if self
            .storage
            .try_list_with_first_page_limit(self.wal_dir.clone(), NonZeroUsize::MIN)
            .is_some()
        {
            DiscoveryMode::StartupCappedList {
                max_list_entries: MAX_STARTUP_LIST_ENTRIES,
            }
        } else {
            DiscoveryMode::Standard
        };
        self.write_fence_sentinel_with_mode(mode).await
    }

    /// Drop a data-less primary sentinel at the first empty WAL gap `p_fence`
    /// (verifying fencing via uncached manifest refresh before every PUT), and
    /// if any pre-existing post-gap orphans already sit in
    /// `(p_fence, p_fence + MAX_IN_FLIGHT_WAL_PUTS)`, bridge every empty slot
    /// in `(p_fence + 1 ..= p_tail)` and seal with a closing sentinel `p_tail`
    /// past the highest existing entry. On the normal path with no post-gap
    /// orphans, performs zero extra PUTs (`tail_position == fence_position`).
    pub(super) async fn write_fence_sentinel_with_tail(&self) -> Result<FenceSentinelResult> {
        self.write_fence_sentinel_with_mode(DiscoveryMode::Standard)
            .await
    }

    async fn write_fence_sentinel_with_mode(
        &self,
        mut mode: DiscoveryMode,
    ) -> Result<FenceSentinelResult> {
        let sentinel = Bytes::from(serialize_fence_sentinel(self.writer_epoch)?);
        let mut next_pos = self.next_entry_position.lock().await;
        let position_overflow =
            || Error::io(format!("WAL position overflow for shard {}", self.shard_id));

        let (mut pos, mut existing_positions) = match *next_pos {
            WalAppendPosition::Undiscovered => {
                let (discovered, listed, list_capped) = self.discover_fence_position(mode).await?;
                if list_capped && matches!(mode, DiscoveryMode::StartupCappedList { .. }) {
                    mode = DiscoveryMode::StartupProbingOnly;
                }
                (discovered, listed)
            }
            WalAppendPosition::Next(p) => (p, None),
            WalAppendPosition::Unconfirmed(p) => {
                self.manifest_store
                    .verify_writer_epoch(self.writer_epoch)
                    .await?;
                return Err(Error::writer_poisoned(format!(
                    "previous WAL PUT at position {p} for shard {} was not confirmed; reopen to replay",
                    self.shard_id
                )));
            }
        };

        let mut conflicts = 0;
        let p_fence = loop {
            // Linearizable post-discovery fence check right before PUT: any
            // successor whose WAL entries were visible during discovery already
            // committed its higher epoch in the manifest.
            self.check_fenced().await?;
            let path = self.wal_entry_path(pos);
            match atomic_put(self.storage.as_ref(), &path, sentinel.clone()).await {
                Ok(()) => break pos,
                Err(AtomicPutError::AlreadyExists) => {
                    self.check_fenced().await?;
                    conflicts += 1;
                    if conflicts >= MAX_APPEND_CREATE_CONFLICTS {
                        return Err(Error::io(format!(
                            "fence sentinel write for shard {} failed after {} conflicts",
                            self.shard_id, conflicts
                        )));
                    }
                    let (discovered, listed, list_capped) =
                        self.discover_fence_position(mode).await?;
                    if list_capped && matches!(mode, DiscoveryMode::StartupCappedList { .. }) {
                        mode = DiscoveryMode::StartupProbingOnly;
                    }
                    pos = discovered;
                    existing_positions = listed;
                }
                Err(AtomicPutError::Other(error)) => return Err(error),
            }
        };

        // Check for any pre-existing post-gap orphans left by a crashed
        // pipelined predecessor. When we already have the directory listing
        // from `scan_first_gap_from`, check the full set past `p_fence`; when
        // probing from a manifest hint, inspect the bounded `K - 1` window
        // `(p_fence + 1 .. p_fence + MAX_IN_FLIGHT_WAL_PUTS)`.
        let highest_existing = self
            .find_highest_post_gap_entry(p_fence, existing_positions.as_ref())
            .await?;

        // Normal path: zero post-gap orphans -> zero extra PUTs.
        let Some(highest) = highest_existing else {
            let next = p_fence.checked_add(1).ok_or_else(position_overflow)?;
            *next_pos = WalAppendPosition::Next(next);
            self.next_entry_position_hint.store(next, Ordering::SeqCst);
            return Ok(FenceSentinelResult {
                fence_position: p_fence,
                tail_position: p_fence,
            });
        };

        // Post-gap orphan recovery: walk sequentially from `p_fence + 1`,
        // bridging every intermediate empty slot and landing a closing sentinel
        // at `p_tail > highest` so replay has no remaining holes and
        // `replay_after` advances past every orphaned slot on close/flush.
        let p_tail = self
            .bridge_post_gap_sentinels(
                p_fence.checked_add(1).ok_or_else(position_overflow)?,
                highest,
                &sentinel,
            )
            .await?;

        let next = p_tail.checked_add(1).ok_or_else(position_overflow)?;
        *next_pos = WalAppendPosition::Next(next);
        self.next_entry_position_hint.store(next, Ordering::SeqCst);
        Ok(FenceSentinelResult {
            fence_position: p_fence,
            tail_position: p_tail,
        })
    }

    async fn find_highest_post_gap_entry(
        &self,
        gap_pos: u64,
        existing_positions: Option<&std::collections::HashSet<u64>>,
    ) -> Result<Option<u64>> {
        if let Some(existing) = existing_positions {
            return Ok(existing.iter().copied().filter(|&p| p > gap_pos).max());
        }
        let window_end = gap_pos.saturating_add(MAX_IN_FLIGHT_WAL_PUTS as u64);
        let mut highest_existing: Option<u64> = None;
        for p in (gap_pos + 1)..window_end {
            let path = self.wal_entry_path(p);
            match self.storage.stat(&path).await {
                Ok(_) => highest_existing = Some(p),
                Err(lance_io::storage::Error::NotFound { .. }) => {}
                Err(e) => {
                    return Err(Error::io(format!(
                        "failed to inspect post-gap WAL slot {p} for shard {}: {e}",
                        self.shard_id
                    )));
                }
            }
        }
        Ok(highest_existing)
    }

    async fn bridge_post_gap_sentinels(
        &self,
        start_pos: u64,
        mut highest: u64,
        sentinel: &Bytes,
    ) -> Result<u64> {
        let position_overflow =
            || Error::io(format!("WAL position overflow for shard {}", self.shard_id));
        let mut p = start_pos;
        let mut bridge_conflicts = 0usize;
        loop {
            self.check_fenced().await?;
            let path = self.wal_entry_path(p);
            match atomic_put(self.storage.as_ref(), &path, sentinel.clone()).await {
                Ok(()) => {
                    if p > highest {
                        return Ok(p);
                    }
                    p = p.checked_add(1).ok_or_else(position_overflow)?;
                }
                Err(AtomicPutError::AlreadyExists) => {
                    self.check_fenced().await?;
                    highest = highest.max(p);
                    bridge_conflicts += 1;
                    if bridge_conflicts >= MAX_APPEND_CREATE_CONFLICTS {
                        return Err(Error::io(format!(
                            "post-gap closing sentinel write for shard {} failed after {} conflicts",
                            self.shard_id, bridge_conflicts
                        )));
                    }
                    p = p.checked_add(1).ok_or_else(position_overflow)?;
                }
                Err(AtomicPutError::Other(error)) => return Err(error),
            }
        }
    }

    /// Discover the first empty WAL slot `>= replay_after + 1` for startup
    /// fence sentinel placement, refreshing the manifest from storage and
    /// aborting immediately if a higher epoch already claimed the shard.
    async fn discover_fence_position(
        &self,
        mode: DiscoveryMode,
    ) -> Result<(u64, Option<std::collections::HashSet<u64>>, bool)> {
        let manifest = self.manifest_store.refresh_latest().await?;
        let (hint, start_position) = if let Some(m) = manifest.as_ref() {
            if m.writer_epoch > self.writer_epoch {
                return Err(Error::fenced_by_peer(format!(
                    "WAL fence discovery aborted: manifest writer_epoch {} > our epoch {} for shard {}",
                    m.writer_epoch, self.writer_epoch, self.shard_id
                )));
            }
            let hint = m
                .wal_entry_position_last_seen
                .max(m.replay_after_wal_entry_position);
            let start_position = m
                .replay_after_wal_entry_position
                .saturating_add(1)
                .max(FIRST_WAL_ENTRY_POSITION);
            (hint, start_position)
        } else {
            (0, FIRST_WAL_ENTRY_POSITION)
        };

        discover_gap_from_hint(
            self.storage.as_ref(),
            &self.wal_dir,
            self.shard_id,
            hint,
            start_position,
            mode,
        )
        .await
    }

    /// Find the next free WAL position: refresh manifest from storage, verify
    /// epoch ownership, and find the first gap from the manifest's boundary.
    ///
    /// If a crashed pipelined writer left a gap with higher-position orphan(s)
    /// beyond it, bridge every empty slot through `p_tail > highest` with our
    /// epoch sentinel before returning `p_tail + 1` so standalone `WalAppender`
    /// appends never leave an unbridged hole below an acknowledged entry (which
    /// a subsequent `ShardWriter` takeover would otherwise truncate at the hole).
    /// On a normal gap-free WAL, performs zero extra PUTs.
    async fn discover_next_position(&self) -> Result<u64> {
        let (first_gap, existing, _) = self
            .discover_fence_position(DiscoveryMode::Standard)
            .await?;
        let Some(highest) = self
            .find_highest_post_gap_entry(first_gap, existing.as_ref())
            .await?
        else {
            // Linearizable post-discovery fence check: if a successor claimed a
            // higher epoch and wrote a sentinel/entry that caused discovery to
            // advance `first_gap` past it, our uncached manifest refresh is
            // guaranteed to see the higher epoch and abort before we write an
            // acknowledged lower-epoch entry beyond it (which epoch-monotonic
            // replay would drop).
            self.check_fenced().await?;
            return Ok(first_gap);
        };
        let sentinel = Bytes::from(serialize_fence_sentinel(self.writer_epoch)?);
        let p_tail = self
            .bridge_post_gap_sentinels(first_gap, highest, &sentinel)
            .await?;
        p_tail
            .checked_add(1)
            .ok_or_else(|| Error::io(format!("WAL position overflow for shard {}", self.shard_id)))
    }
}

/// Fence the writer holding `shard_id` below `writer_epoch` without opening a
/// writer: writes a sentinel at the WAL tip (past it if a live append wins), so
/// that writer's next PUT-IF-NOT-EXISTS fails. Returns the sentinel's position.
///
/// The caller must already have raised the manifest epoch to `writer_epoch`.
pub async fn fence_shard(
    storage: Arc<Storage>,
    base_path: &Path,
    dir_id: &str,
    shard_id: Uuid,
    writer_epoch: u64,
) -> Result<u64> {
    let manifest_store = Arc::new(ShardManifestStore::new(
        storage.clone(),
        base_path,
        dir_id,
        shard_id,
        2,
    ));
    WalAppender::with_claimed_epoch(
        storage,
        base_path.clone(),
        dir_id,
        shard_id,
        manifest_store,
        writer_epoch,
        0,
        WalRetryConfig::default(),
    )
    .write_fence_sentinel()
    .await
}

/// Ordered reader for MemWAL entries from a single shard.
///
/// Uses `wal_entry_position_last_seen` from the shard manifest as a cursor
/// hint for `next_position()`, probing forward from the hint to find the true
/// tip before falling back to a full directory listing.
///
/// The highest position read is tracked in memory, so `next_position()` costs
/// nothing after the first entry. Publishing that cursor for other processes is
/// the epoch holder's job — a tailer holds no claim and writes no manifests.
#[derive(Debug, Clone)]
pub struct WalTailer {
    storage: Arc<Storage>,
    wal_dir: Path,
    manifest_store: Arc<ShardManifestStore>,
    shard_id: Uuid,
    /// Highest entry position this tailer has read; 0 until it reads one.
    /// Shared across clones so they pool what they have seen.
    highest_read: Arc<AtomicU64>,
}

impl WalTailer {
    /// Create a WAL tailer for a shard.
    pub fn new(storage: Arc<Storage>, base_path: Path, dir_id: &str, shard_id: Uuid) -> Self {
        let manifest_store = Arc::new(ShardManifestStore::new(
            storage.clone(),
            &base_path,
            dir_id,
            shard_id,
            2,
        ));
        Self {
            storage,
            wal_dir: shard_wal_path(&base_path, dir_id, &shard_id),
            manifest_store,
            shard_id,
            highest_read: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Read a WAL entry at the given position. Returns `None` if no entry exists.
    /// On success, records the position as this tailer's cursor.
    pub async fn read_entry(&self, entry_position: u64) -> Result<Option<WalReadEntry>> {
        Ok(self
            .read_entry_with_size(entry_position, None)
            .await?
            .map(|(entry, _)| entry))
    }

    async fn read_entry_with_size(
        &self,
        entry_position: u64,
        frontier_bytes: Option<usize>,
    ) -> Result<Option<(WalReadEntry, u64)>> {
        let Some(bytes) = self.read_entry_bytes(entry_position).await? else {
            return Ok(None);
        };
        let len = bytes.len() as u64;
        if let Some(frontier_bytes) = frontier_bytes {
            prefetch::check_ipc(
                self.shard_id,
                entry_position,
                Cursor::new(&bytes),
                bytes.len(),
                frontier_bytes,
            )?;
        }
        self.decode_entry(entry_position, Cursor::new(bytes))
            .map(|entry| Some((entry, len)))
    }

    /// Budgeted WAL entry read for external [`RecoveryMemoryBudget`] callers:
    /// 1. `stat()` to obtain object size (`NotFound` -> `Ok(None)`, 0 bytes reserved),
    /// 2. pre-reserve `2 * meta.size + 16 KiB` before `GET`,
    /// 3. decode incrementally via [`deserialize_appender_batches_budgeted`].
    ///
    /// On `Ok(Some(_))`, `lease` holds `retained_decoded_bytes + retained_schema_bytes`
    /// (or `0` when the entry has no batches). On `Ok(None)` or `Err`, `lease`
    /// is left at `0` (or released by the caller dropping it).
    pub(super) async fn read_entry_budgeted(
        &self,
        entry_position: u64,
        lease: &mut BudgetLease,
    ) -> Result<Option<WalReadEntry>> {
        let path = self
            .wal_dir
            .clone()
            .join(wal_entry_filename(entry_position));
        let meta = match self.storage.stat(&path).await {
            Ok(meta) => meta,
            Err(lance_io::storage::Error::NotFound { .. }) => return Ok(None),
            Err(e) => {
                return Err(Error::io(format!(
                    "failed to stat WAL entry {} for shard {}: {}",
                    entry_position, self.shard_id, e
                )));
            }
        };
        self.read_entry_budgeted_with_known_size(entry_position, meta.size, lease)
            .await
    }

    async fn read_entry_budgeted_with_known_size(
        &self,
        entry_position: u64,
        known_size: u64,
        lease: &mut BudgetLease,
    ) -> Result<Option<WalReadEntry>> {
        let path = self
            .wal_dir
            .clone()
            .join(wal_entry_filename(entry_position));
        let meta_size = usize::try_from(known_size).map_err(|_| {
            Error::io(format!(
                "WAL entry {} size {} overflows usize for shard {}",
                entry_position, known_size, self.shard_id
            ))
        })?;
        let raw_estimate = meta_size
            .checked_mul(2)
            .and_then(|n| n.checked_add(16 * 1024))
            .ok_or_else(|| {
                Error::io(format!(
                    "WAL entry {} pre-download size estimate overflow for shard {}",
                    entry_position, self.shard_id
                ))
            })?;
        lease.try_reserve(
            raw_estimate,
            self.shard_id,
            "pre-downloading WAL entry bytes",
        )?;

        let data = match self.storage.read_object(&path).await {
            Ok(data) => data,
            Err(lance_io::storage::Error::NotFound { .. }) => {
                lease.sync_to(0, self.shard_id, "releasing missing WAL entry lease")?;
                return Ok(None);
            }
            Err(e) => {
                return Err(Error::io(format!(
                    "failed to read WAL entry {} for shard {}: {}",
                    entry_position, self.shard_id, e
                )));
            }
        };
        let bytes = data.bytes().await.map_err(|e| {
            Error::io(format!(
                "failed to read WAL entry bytes at {} for shard {}: {}",
                path, self.shard_id, e
            ))
        })?;
        if bytes.len() > meta_size {
            let extra = bytes
                .len()
                .saturating_sub(meta_size)
                .checked_mul(2)
                .ok_or_else(|| {
                    Error::io(format!(
                        "WAL entry {} actual size estimate overflow for shard {}",
                        entry_position, self.shard_id
                    ))
                })?;
            lease.try_reserve(extra, self.shard_id, "growing WAL entry download lease")?;
        }

        let DecodedEntry {
            writer_epoch,
            pipelined,
            generation,
            oldest_write_millis,
            batches,
        } = deserialize_appender_batches_budgeted(bytes, self.shard_id, entry_position, lease)?;

        self.highest_read
            .fetch_max(entry_position, Ordering::Relaxed);

        Ok(Some(WalReadEntry {
            shard_id: self.shard_id,
            entry_position,
            writer_epoch,
            pipelined,
            generation,
            oldest_write_millis,
            batches,
        }))
    }

    pub(super) async fn find_highest_epoch_at_or_below_budgeted(
        &self,
        replay_after: u64,
        fence_position: Option<u64>,
        controller: &Arc<RecoveryBudgetController>,
    ) -> Result<BoundaryEpochAnchor> {
        let mut at_or_below: Vec<(u64, u64)> = Vec::new();
        let mut has_higher_excluding_fence = false;
        let mut stream = self.storage.list(Some(&self.wal_dir));
        while let Some(item) = stream.next().await {
            let meta = item.map_err(|e| {
                Error::io(format!(
                    "failed to list WAL directory for boundary epoch anchor on shard {}: {}",
                    self.shard_id, e
                ))
            })?;
            if let Some(filename) = meta.location.filename()
                && let Some(pos) = parse_bit_reversed_filename(filename)
            {
                if pos <= replay_after {
                    at_or_below.push((pos, meta.size));
                } else if fence_position != Some(pos) {
                    has_higher_excluding_fence = true;
                }
            }
        }

        at_or_below.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut max_epoch: Option<u64> = None;
        for (pos, known_size) in at_or_below {
            let mut transient_lease = BudgetLease::new(Arc::clone(controller));
            let entry = self
                .read_entry_budgeted_with_known_size(pos, known_size, &mut transient_lease)
                .await?;
            if let Some(entry) = entry {
                max_epoch =
                    Some(max_epoch.map_or(entry.writer_epoch, |m| m.max(entry.writer_epoch)));
            }
            drop(transient_lease);
        }
        if let Some(epoch) = max_epoch {
            return Ok(BoundaryEpochAnchor::Found(epoch));
        }

        if has_higher_excluding_fence {
            Ok(BoundaryEpochAnchor::MissingAnchorWithHigherEntries)
        } else {
            Ok(BoundaryEpochAnchor::EmptyPostGc)
        }
    }

    async fn read_entry_bytes(&self, entry_position: u64) -> Result<Option<Bytes>> {
        let path = self
            .wal_dir
            .clone()
            .join(wal_entry_filename(entry_position));
        let data = match self.storage.read_object(&path).await {
            Ok(data) => data,
            Err(lance_io::storage::Error::NotFound { .. }) => return Ok(None),
            Err(e) => {
                return Err(Error::io(format!(
                    "failed to read WAL entry {} for shard {}: {}",
                    entry_position, self.shard_id, e
                )));
            }
        };
        let bytes = data.bytes().await.map_err(|e| {
            Error::io(format!(
                "failed to read WAL entry bytes at {} for shard {}: {}",
                path, self.shard_id, e
            ))
        })?;
        Ok(Some(bytes))
    }

    fn decode_entry(
        &self,
        entry_position: u64,
        reader: impl std::io::Read,
    ) -> Result<WalReadEntry> {
        let DecodedEntry {
            writer_epoch,
            pipelined,
            generation,
            oldest_write_millis,
            batches,
        } = deserialize_appender_batches(reader)?;

        self.highest_read
            .fetch_max(entry_position, Ordering::Relaxed);

        Ok(WalReadEntry {
            shard_id: self.shard_id,
            entry_position,
            writer_epoch,
            pipelined,
            generation,
            oldest_write_millis,
            batches,
        })
    }

    /// Find the next append position (one past the latest entry).
    pub async fn next_position(&self) -> Result<u64> {
        if let Some(hint) = self.cursor_hint().await
            && let Some(tip) = self.probe_forward(hint).await?
        {
            return Ok(tip);
        }
        scan_next_position(self.storage.as_ref(), &self.wal_dir, self.shard_id).await
    }

    /// Find the earliest listed WAL position.
    pub async fn first_position(&self) -> Result<u64> {
        scan_first_position(self.storage.as_ref(), &self.wal_dir, self.shard_id).await
    }

    /// Where to start probing for the WAL tip: what this tailer has already
    /// read, or the cursor a previous process published.
    async fn cursor_hint(&self) -> Option<u64> {
        match self.highest_read.load(Ordering::Relaxed) {
            0 => {
                let manifest = self.manifest_store.latest().await.ok()??;
                Some(manifest.wal_entry_position_last_seen)
            }
            read => Some(read),
        }
    }

    /// Fallback boundary-epoch lookup used when the exact entry at
    /// `replay_after` is missing (e.g., pruned by custom/external GC). Scans
    /// all surviving entries `<= replay_after` and returns the **maximum**
    /// surviving `writer_epoch` (not merely the highest surviving position,
    /// which could be a lower-epoch orphan sitting above an earlier higher-epoch
    /// fence sentinel).
    pub(super) async fn find_highest_epoch_at_or_below(
        &self,
        replay_after: u64,
        fence_position: Option<u64>,
        frontier_bytes: Option<usize>,
    ) -> Result<BoundaryEpochAnchor> {
        let mut at_or_below = Vec::new();
        let mut has_higher_excluding_fence = false;
        let mut stream = self.storage.list(Some(&self.wal_dir));
        while let Some(item) = stream.next().await {
            let meta = item.map_err(|e| {
                Error::io(format!(
                    "failed to list WAL directory for boundary epoch anchor on shard {}: {}",
                    self.shard_id, e
                ))
            })?;
            if let Some(filename) = meta.location.filename()
                && let Some(pos) = parse_bit_reversed_filename(filename)
            {
                if pos <= replay_after {
                    at_or_below.push(pos);
                } else if fence_position != Some(pos) {
                    has_higher_excluding_fence = true;
                }
            }
        }

        at_or_below.sort_unstable_by(|a, b| b.cmp(a));
        let mut max_epoch: Option<u64> = None;
        for pos in at_or_below {
            if let Some((entry, _)) = self.read_entry_with_size(pos, frontier_bytes).await? {
                max_epoch =
                    Some(max_epoch.map_or(entry.writer_epoch, |m| m.max(entry.writer_epoch)));
            }
        }
        if let Some(epoch) = max_epoch {
            return Ok(BoundaryEpochAnchor::Found(epoch));
        }

        if has_higher_excluding_fence {
            Ok(BoundaryEpochAnchor::MissingAnchorWithHigherEntries)
        } else {
            Ok(BoundaryEpochAnchor::EmptyPostGc)
        }
    }

    async fn probe_forward(&self, hint: u64) -> Result<Option<u64>> {
        probe_forward_from(
            self.storage.as_ref(),
            &self.wal_dir,
            self.shard_id,
            hint,
            MAX_CURSOR_PROBE,
        )
        .await
    }
}

// --- helpers ---

pub(super) fn validate_appender_batches(batches: &[RecordBatch]) -> Result<()> {
    if batches.is_empty() {
        return Err(Error::invalid_input(
            "cannot append an empty batch list to WAL",
        ));
    }
    let schema = batches[0].schema();
    for (idx, batch) in batches.iter().enumerate() {
        if batch.num_rows() == 0 {
            return Err(Error::invalid_input(format!(
                "cannot append empty batch at index {} to WAL",
                idx
            )));
        }
        if batch.schema_ref().fields() != schema.fields() {
            return Err(Error::invalid_input(format!(
                "batch at index {} has a different schema from the first batch",
                idx
            )));
        }
    }
    Ok(())
}

/// Count recursive Arrow IPC `FieldNode`s, body buffers, and dictionary
/// columns (each of which may emit a `DictionaryBatch` message on replacement)
/// for one array node.
fn count_ipc_nodes_and_buffers(data: &arrow::array::ArrayData) -> (usize, usize, usize) {
    let mut nodes = 1usize;
    let mut buffers = data
        .buffers()
        .len()
        .saturating_add(usize::from(data.nulls().is_some()));
    let mut dict_messages = usize::from(matches!(
        data.data_type(),
        arrow_schema::DataType::Dictionary(_, _)
    ));
    for child in data.child_data() {
        let (child_nodes, child_buffers, child_dicts) = count_ipc_nodes_and_buffers(child);
        nodes = nodes.saturating_add(child_nodes);
        buffers = buffers.saturating_add(child_buffers);
        dict_messages = dict_messages.saturating_add(child_dicts);
    }
    (nodes, buffers, dict_messages)
}

/// Upper bound on upfront `Vec::with_capacity` pre-allocation for IPC encoding
/// so an oversized write never causes an unnecessary upfront allocation spike.
pub(super) const MAX_IPC_PREALLOC_BYTES: usize = 64 * 1024 * 1024;

fn estimate_kv_metadata_bytes(meta: &std::collections::HashMap<String, String>) -> usize {
    meta.iter().fold(0usize, |acc, (k, v)| {
        acc.saturating_add(k.len())
            .saturating_add(v.len())
            .saturating_add(64)
    })
}

fn estimate_field_ipc_bytes(field: &arrow_schema::Field) -> usize {
    const IPC_SCHEMA_PER_FIELD_BYTES: usize = 256;
    let mut bytes = IPC_SCHEMA_PER_FIELD_BYTES
        .saturating_add(field.name().len())
        .saturating_add(estimate_kv_metadata_bytes(field.metadata()));
    match field.data_type() {
        arrow_schema::DataType::List(child)
        | arrow_schema::DataType::LargeList(child)
        | arrow_schema::DataType::ListView(child)
        | arrow_schema::DataType::LargeListView(child)
        | arrow_schema::DataType::FixedSizeList(child, _)
        | arrow_schema::DataType::Map(child, _) => {
            bytes = bytes.saturating_add(estimate_field_ipc_bytes(child));
        }
        arrow_schema::DataType::Struct(fields) => {
            for child in fields {
                bytes = bytes.saturating_add(estimate_field_ipc_bytes(child));
            }
        }
        arrow_schema::DataType::Union(fields, _) => {
            for (_, child) in fields.iter() {
                bytes = bytes.saturating_add(estimate_field_ipc_bytes(child));
            }
        }
        arrow_schema::DataType::RunEndEncoded(run_ends, values) => {
            bytes = bytes
                .saturating_add(estimate_field_ipc_bytes(run_ends))
                .saturating_add(estimate_field_ipc_bytes(values));
        }
        _ => {}
    }
    bytes
}

fn estimate_schema_ipc_bytes(schema: &arrow_schema::Schema) -> usize {
    const IPC_SCHEMA_BASE_OVERHEAD_BYTES: usize = 16 * 1024;
    let mut bytes = IPC_SCHEMA_BASE_OVERHEAD_BYTES
        .saturating_add(estimate_kv_metadata_bytes(schema.metadata()));
    for field in schema.fields() {
        bytes = bytes.saturating_add(estimate_field_ipc_bytes(field));
    }
    bytes
}

/// Conservative wire-size estimate for uncompressed Arrow IPC serialization.
///
/// Combines:
/// 1. Schema FlatBuffers header including table-level schema metadata and
///    recursive field names/metadata.
/// 2. Slice-aware payload bytes via [`StoredBatch::estimate_batch_size`] (so
///    zero-copy slices sharing a large parent buffer do not double-count it).
/// 3. Worst-case 64-byte Arrow IPC buffer alignment padding per buffer
///    (`arrow_ipc::writer` pads every emitted body buffer to 64 bytes).
/// 4. Per-batch FlatBuffers `RecordBatch` and `DictionaryBatch` metadata
///    (`FieldNode` + `Buffer` descriptors, including empty validity descriptors
///    per field node).
pub(super) fn estimate_ipc_bytes(batches: &[RecordBatch]) -> usize {
    const IPC_ALIGNMENT_BYTES: usize = 64;
    const IPC_BATCH_MSG_OVERHEAD_BYTES: usize = 256;
    // FlatBuffers metadata per FieldNode (16 B FieldNode + up to 16 B validity
    // Buffer descriptor + vtable/alignment headroom) and per emitted Buffer (16 B
    // Buffer descriptor + headroom).
    const IPC_METADATA_PER_NODE_BYTES: usize = 40;
    const IPC_METADATA_PER_BUFFER_BYTES: usize = 24;

    let mut total = batches.first().map_or(16 * 1024, |b| {
        estimate_schema_ipc_bytes(b.schema_ref().as_ref())
    });

    for batch in batches {
        let payload = StoredBatch::estimate_batch_size(batch);
        let mut nodes = 0usize;
        let mut buffers = 0usize;
        let mut dict_messages = 0usize;
        for col in batch.columns() {
            let (col_nodes, col_buffers, col_dicts) = count_ipc_nodes_and_buffers(&col.to_data());
            nodes = nodes.saturating_add(col_nodes);
            buffers = buffers.saturating_add(col_buffers);
            dict_messages = dict_messages.saturating_add(col_dicts);
        }
        let alignment_padding = buffers.saturating_mul(IPC_ALIGNMENT_BYTES);
        let metadata_bytes = IPC_BATCH_MSG_OVERHEAD_BYTES
            .saturating_mul(1usize.saturating_add(dict_messages))
            .saturating_add(nodes.saturating_mul(IPC_METADATA_PER_NODE_BYTES))
            .saturating_add(buffers.saturating_mul(IPC_METADATA_PER_BUFFER_BYTES));
        total = total
            .saturating_add(payload)
            .saturating_add(alignment_padding)
            .saturating_add(metadata_bytes);
    }

    total
}

pub(super) fn serialize_appender_batches(
    batches: &[RecordBatch],
    writer_epoch: u64,
    generation: Option<u64>,
    oldest_write_millis: Option<i64>,
) -> Result<Vec<u8>> {
    let mut buffer = Vec::with_capacity(estimate_ipc_bytes(batches).min(MAX_IPC_PREALLOC_BYTES));
    serialize_appender_batches_into(
        &mut buffer,
        batches,
        writer_epoch,
        generation,
        oldest_write_millis,
        false,
    )?;
    Ok(buffer)
}

#[cfg(test)]
pub(super) fn serialize_pipelined_appender_batches(
    batches: &[RecordBatch],
    writer_epoch: u64,
    generation: Option<u64>,
    oldest_write_millis: Option<i64>,
) -> Result<Vec<u8>> {
    let mut buffer = Vec::with_capacity(estimate_ipc_bytes(batches).min(MAX_IPC_PREALLOC_BYTES));
    serialize_appender_batches_into(
        &mut buffer,
        batches,
        writer_epoch,
        generation,
        oldest_write_millis,
        true,
    )?;
    Ok(buffer)
}

pub(super) fn serialize_appender_batches_into(
    buffer: &mut Vec<u8>,
    batches: &[RecordBatch],
    writer_epoch: u64,
    generation: Option<u64>,
    oldest_write_millis: Option<i64>,
    pipelined: bool,
) -> Result<()> {
    let schema = batches[0].schema();
    let mut metadata = schema.metadata().clone();
    // Only the writer sets these keys. Drop any the caller's schema carries.
    for reserved in RESERVED_ENTRY_KEYS {
        metadata.remove(*reserved);
    }
    // Encode pipelined (`max_in_flight_puts > 1`) provenance directly into the
    // writer-owned `WRITER_EPOCH_KEY` as a leading-zero decimal (`"0{epoch}"`).
    // Every legacy writer unconditionally overwrites `WRITER_EPOCH_KEY` with
    // canonical `u64::to_string()` (never a leading `'0'` with length > 1), so
    // no pre-upgrade caller metadata can ever forge or collide with this
    // marker, while all readers parse `"0{epoch}"` cleanly as `u64`.
    let encoded_epoch = if pipelined {
        format!("0{writer_epoch}")
    } else {
        writer_epoch.to_string()
    };
    metadata.insert(WRITER_EPOCH_KEY.to_string(), encoded_epoch);
    if let Some(generation) = generation {
        metadata.insert(GENERATION_KEY.to_string(), generation.to_string());
    }
    if let Some(millis) = oldest_write_millis {
        metadata.insert(OLDEST_WRITE_MILLIS_KEY.to_string(), millis.to_string());
    }
    let ipc_schema = Arc::new(ArrowSchema::new_with_metadata(
        schema.fields().to_vec(),
        metadata,
    ));
    buffer.clear();
    let target_cap = estimate_ipc_bytes(batches).min(MAX_IPC_PREALLOC_BYTES);
    if buffer.capacity() < target_cap {
        // Use `reserve_exact` rather than amortized `reserve` so growing a
        // slightly smaller buffer never doubles capacity past per-shard caps.
        buffer.reserve_exact(target_cap - buffer.len());
    }
    {
        let mut writer = StreamWriter::try_new(&mut *buffer, &ipc_schema)
            .map_err(|e| Error::io(format!("failed to create Arrow IPC stream writer: {}", e)))?;
        for batch in batches {
            writer.write(batch).map_err(|e| {
                Error::io(format!("failed to write batch to WAL IPC stream: {}", e))
            })?;
        }
        writer
            .finish()
            .map_err(|e| Error::io(format!("failed to finish WAL IPC stream: {}", e)))?;
    }
    Ok(())
}

/// Data-less sentinel: an empty-schema Arrow IPC stream with the writer epoch
/// and a marker flag, no batches. Reads back as `(epoch, [])` so replay skips
/// it. See [`WalAppender::write_fence_sentinel`].
fn serialize_fence_sentinel(writer_epoch: u64) -> Result<Vec<u8>> {
    let mut metadata = std::collections::HashMap::new();
    metadata.insert(WRITER_EPOCH_KEY.to_string(), writer_epoch.to_string());
    metadata.insert(FENCE_SENTINEL_KEY.to_string(), "true".to_string());
    let ipc_schema = Arc::new(ArrowSchema::new_with_metadata(
        arrow_schema::Fields::empty(),
        metadata,
    ));
    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &ipc_schema)
            .map_err(|e| Error::io(format!("failed to create fence sentinel IPC writer: {}", e)))?;
        writer
            .finish()
            .map_err(|e| Error::io(format!("failed to finish fence sentinel IPC stream: {}", e)))?;
    }
    Ok(buffer)
}

struct DecodedEntry {
    writer_epoch: u64,
    pipelined: bool,
    generation: Option<u64>,
    oldest_write_millis: Option<i64>,
    batches: Vec<RecordBatch>,
}

fn deserialize_appender_batches(reader: impl std::io::Read) -> Result<DecodedEntry> {
    let reader = StreamReader::try_new(reader, None)
        .map_err(|e| Error::io(format!("failed to open WAL IPC stream reader: {}", e)))?;
    let schema = reader.schema();
    let raw_writer_epoch = schema
        .metadata()
        .get(WRITER_EPOCH_KEY)
        .ok_or_else(|| Error::io(format!("WAL entry missing {} metadata", WRITER_EPOCH_KEY)))?;
    let writer_epoch = raw_writer_epoch.parse::<u64>().map_err(|e| {
        Error::io(format!(
            "WAL entry has malformed {} metadata: {}",
            WRITER_EPOCH_KEY, e
        ))
    })?;
    let pipelined = raw_writer_epoch.starts_with('0') && raw_writer_epoch.len() > 1;
    let generation = schema
        .metadata()
        .get(GENERATION_KEY)
        .map(|value| {
            value.parse::<u64>().map_err(|e| {
                Error::io(format!(
                    "WAL entry has malformed {} metadata: {}",
                    GENERATION_KEY, e
                ))
            })
        })
        .transpose()?;
    let oldest_write_millis = entry_oldest_write_millis(schema.metadata())?;
    let mut clean_metadata = schema.metadata().clone();
    for reserved in RESERVED_ENTRY_KEYS {
        clean_metadata.remove(*reserved);
    }
    let logical_schema = Arc::new(ArrowSchema::new_with_metadata(
        schema.fields().to_vec(),
        clean_metadata,
    ));
    let mut batches = Vec::new();
    for batch in reader {
        let batch =
            batch.map_err(|e| Error::io(format!("failed to read WAL IPC stream batch: {}", e)))?;
        let row_count = batch.num_rows();
        let (_schema, columns, _) = batch.into_parts();
        let clean = RecordBatch::try_new_with_options(
            logical_schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )
        .map_err(|e| Error::io(format!("failed to strip WAL metadata: {}", e)))?;
        batches.push(clean);
    }
    Ok(DecodedEntry {
        writer_epoch,
        pipelined,
        generation,
        oldest_write_millis,
        batches,
    })
}

#[inline]
fn align_64(n: usize) -> usize {
    (n.saturating_add(63)) & !63
}

/// Inspect LZ4 frame header(s) starting at `payload` (the bytes immediately
/// after Arrow IPC's 8-byte little-endian uncompressed length prefix) and
/// return the exact `lz4_flex 0.14.0` `FrameDecoder` scratch footprint
/// (`src_cap + dst_cap`).
///
/// Walks skippable frames (`0x184D2A50..=0x184D2A5F`) and concatenated standard
/// frames (`0x184D2204`) by block length, returning conservative fallbacks for
/// legacy frames (`0x184C2102` -> `3 * 8 MiB + 64 KiB`) or truncated/unknown
/// headers (`3 * 4 MiB + 64 KiB`).
fn lz4_frame_scratch_bytes(payload: &[u8]) -> usize {
    const LZ4_STANDARD_MAGIC: u32 = 0x184D_2204;
    const LZ4_LEGACY_MAGIC: u32 = 0x184C_2102;
    const LZ4_SKIPPABLE_MAGIC_MIN: u32 = 0x184D_2A50;
    const LZ4_SKIPPABLE_MAGIC_MAX: u32 = 0x184D_2A5F;
    const LEGACY_FALLBACK_SCRATCH: usize = 3 * 8 * 1024 * 1024 + 64 * 1024;
    const UNKNOWN_FALLBACK_SCRATCH: usize = 3 * 4 * 1024 * 1024 + 64 * 1024;

    if payload.is_empty() {
        return 0;
    }

    let mut offset = 0usize;
    let mut max_scratch = 0usize;
    while offset < payload.len() {
        let Some(magic_bytes) = payload.get(offset..offset.saturating_add(4)) else {
            return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
        };
        let magic = u32::from_le_bytes(magic_bytes.try_into().unwrap());
        if (LZ4_SKIPPABLE_MAGIC_MIN..=LZ4_SKIPPABLE_MAGIC_MAX).contains(&magic) {
            let Some(len_bytes) = payload.get(offset + 4..offset + 8) else {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            };
            let skip_len = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
            let Some(next) = offset.checked_add(8).and_then(|n| n.checked_add(skip_len)) else {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            };
            if next > payload.len() {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            }
            offset = next;
            continue;
        }
        if magic == LZ4_LEGACY_MAGIC {
            return max_scratch.max(LEGACY_FALLBACK_SCRATCH);
        }
        if magic != LZ4_STANDARD_MAGIC {
            return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
        }

        // Standard LZ4 frame: magic (4) + FLG (1) + BD (1) + optional fields + HC (1).
        let Some(hdr) = payload.get(offset..offset + 6) else {
            return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
        };
        let flg = hdr[4];
        let bd = hdr[5];
        let independent = (flg & 0x20) != 0;
        let has_block_checksum = (flg & 0x10) != 0;
        let has_content_size = (flg & 0x08) != 0;
        let has_content_checksum = (flg & 0x04) != 0;
        let has_dict_id = (flg & 0x01) != 0;

        let block_size: usize = match (bd & 0x70) >> 4 {
            4 => 64 * 1024,
            5 => 256 * 1024,
            6 => 1024 * 1024,
            7 => 4 * 1024 * 1024,
            _ => return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH),
        };
        // Matches `lz4_flex 0.14.0` `src/frame/decompress.rs`:
        // `src = Vec::with_capacity(max_block_size)`,
        // `dst = Vec::with_capacity(if independent { max_block_size } else { 2 * max_block_size + 64 KiB })`.
        let frame_scratch = if independent {
            block_size.saturating_mul(2)
        } else {
            block_size.saturating_mul(3).saturating_add(64 * 1024)
        };
        max_scratch = max_scratch.max(frame_scratch);

        let extra_hdr =
            (if has_content_size { 8 } else { 0 }) + (if has_dict_id { 4 } else { 0 }) + 1; // header checksum byte
        let Some(mut pos) = offset.checked_add(6 + extra_hdr) else {
            return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
        };
        if pos > payload.len() {
            return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
        }

        // Walk blocks until EndMark (0u32) so concatenated frames are inspected too.
        loop {
            let Some(blk_bytes) = payload.get(pos..pos + 4) else {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            };
            pos += 4;
            let blk_hdr = u32::from_le_bytes(blk_bytes.try_into().unwrap());
            if blk_hdr == 0 {
                if has_content_checksum {
                    let Some(after_ck) = pos.checked_add(4) else {
                        return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
                    };
                    if after_ck > payload.len() {
                        return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
                    }
                    pos = after_ck;
                }
                offset = pos;
                break;
            }
            let blk_len = (blk_hdr & 0x7FFF_FFFF) as usize;
            let step = blk_len.saturating_add(if has_block_checksum { 4 } else { 0 });
            let Some(next_pos) = pos.checked_add(step) else {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            };
            if next_pos > payload.len() {
                return max_scratch.max(UNKNOWN_FALLBACK_SCRATCH);
            }
            pos = next_pos;
        }
    }
    max_scratch
}

struct InspectedIpcBatch {
    body_len: usize,
    compressed: bool,
    decoded_buffer_bytes: usize,
    lz4_frame_scratch: usize,
    zstd_scratch: usize,
    node_overhead_bytes: usize,
}

fn inspect_ipc_batch_message(
    batch: arrow_ipc::RecordBatch<'_>,
    body: &[u8],
    shard_id: Uuid,
    entry_position: u64,
) -> Result<InspectedIpcBatch> {
    const PER_FIELD_NODE_OVERHEAD_BYTES: usize = 160;
    const BUFFER_OWNER_BYTES: usize = 64;
    const ZSTD_TRANSIENT_SCRATCH_BYTES: usize = 256 * 1024;

    let framing_err = || {
        Error::io(format!(
            "WAL entry at position {entry_position} for shard {shard_id} has invalid IPC framing"
        ))
    };

    let compression = batch.compression();
    let mut decoded_buffer_bytes = 0usize;
    let mut lz4_frame_scratch = 0usize;
    let mut zstd_scratch = 0usize;

    if let Some(buffers) = batch.buffers() {
        for buffer in buffers {
            let start = usize::try_from(buffer.offset()).map_err(|_| framing_err())?;
            let len = usize::try_from(buffer.length()).map_err(|_| framing_err())?;
            let end = start.checked_add(len).ok_or_else(framing_err)?;
            if end > body.len() {
                return Err(framing_err());
            }
            if len == 0 {
                continue;
            }
            match compression {
                None => {
                    let b = align_64(len)
                        .checked_add(BUFFER_OWNER_BYTES)
                        .ok_or_else(framing_err)?;
                    decoded_buffer_bytes = decoded_buffer_bytes
                        .checked_add(b)
                        .ok_or_else(framing_err)?;
                }
                Some(comp) => {
                    if len < 8 {
                        return Err(framing_err());
                    }
                    let uncompressed_len =
                        i64::from_le_bytes(body[start..start + 8].try_into().unwrap());
                    let decompressed = if uncompressed_len == -1 {
                        len - 8
                    } else if uncompressed_len == 0 {
                        0
                    } else if uncompressed_len > 0 {
                        let u = usize::try_from(uncompressed_len).map_err(|_| framing_err())?;
                        if comp.codec() == arrow_ipc::CompressionType::LZ4_FRAME {
                            let scratch = lz4_frame_scratch_bytes(&body[start + 8..end]);
                            lz4_frame_scratch = lz4_frame_scratch.max(scratch);
                        } else if comp.codec() == arrow_ipc::CompressionType::ZSTD {
                            zstd_scratch = zstd_scratch.max(ZSTD_TRANSIENT_SCRATCH_BYTES);
                        }
                        u
                    } else {
                        return Err(framing_err());
                    };
                    if decompressed > 0 {
                        let b = align_64(decompressed)
                            .checked_add(BUFFER_OWNER_BYTES)
                            .ok_or_else(framing_err)?;
                        decoded_buffer_bytes = decoded_buffer_bytes
                            .checked_add(b)
                            .ok_or_else(framing_err)?;
                    }
                }
            }
        }
    }

    let node_count = batch.nodes().map_or(0, |n| n.len());
    let node_overhead_bytes = node_count
        .checked_mul(PER_FIELD_NODE_OVERHEAD_BYTES)
        .ok_or_else(framing_err)?;

    Ok(InspectedIpcBatch {
        body_len: body.len(),
        compressed: compression.is_some(),
        decoded_buffer_bytes,
        lz4_frame_scratch,
        zstd_scratch,
        node_overhead_bytes,
    })
}

/// Incrementally decode an Arrow IPC WAL entry one `RecordBatch` step at a
/// time, pre-admitting Message 0 (`Schema`), per-step `DictionaryBatch`
/// replacement/delta `concat` peaks, codec scratch (exact LZ4 frame header
/// scratch and `256 KiB` ZSTD transient scratch), and live deduplicated
/// historical dictionary retention on `lease` BEFORE `StreamReader` allocates.
///
/// On EOS, drops `StreamReader` and `bytes` immediately. When `batches` is
/// non-empty, keeps `retained_decoded_bytes + schema_heap_bytes(&logical_schema)`
/// charged on `lease` until conformation rebinds every batch to `storage_schema`
/// and drops `logical_schema`.
fn deserialize_appender_batches_budgeted(
    bytes: Bytes,
    shard_id: Uuid,
    entry_position: u64,
    lease: &mut BudgetLease,
) -> Result<DecodedEntry> {
    let framing_err = || {
        Error::io(format!(
            "WAL entry at position {entry_position} for shard {shard_id} has invalid IPC framing"
        ))
    };
    let overflow_err = || {
        Error::io(format!(
            "WAL entry at position {entry_position} for shard {shard_id} decode size estimate overflowed"
        ))
    };

    let raw_len = bytes.len();

    // 1. Peek Message 0 (Schema) before `StreamReader::try_new` allocates.
    let (schema_msg_len, mut peek_offset, schema_dict_ids) = match read_ipc_message_at(&bytes, 0) {
        Some(IpcFrame::Message {
            metadata_len,
            message,
            body,
            next_offset,
        }) if message.header_as_schema().is_some() && body.is_empty() => {
            let mut dict_ids = rustc_hash::FxHashSet::default();
            fn collect_fb_field_dict_ids(
                field: arrow_ipc::Field<'_>,
                out: &mut rustc_hash::FxHashSet<i64>,
            ) {
                if let Some(dict) = field.dictionary() {
                    out.insert(dict.id());
                }
                if let Some(children) = field.children() {
                    for child in children {
                        collect_fb_field_dict_ids(child, out);
                    }
                }
            }
            if let Some(fb_schema) = message.header_as_schema()
                && let Some(fields) = fb_schema.fields()
            {
                for f in fields {
                    collect_fb_field_dict_ids(f, &mut dict_ids);
                }
            }
            (metadata_len, next_offset, dict_ids)
        }
        _ => return Err(framing_err()),
    };

    let mut schema_overhead = schema_msg_len
        .checked_mul(4)
        .and_then(|n| n.checked_add(16 * 1024))
        .ok_or_else(overflow_err)?;
    let initial_target = raw_len
        .checked_add(schema_overhead)
        .ok_or_else(overflow_err)?;
    lease.sync_to(
        initial_target.max(lease.held()),
        shard_id,
        "decoding WAL IPC schema header",
    )?;

    let mut reader = StreamReader::try_new(Cursor::new(bytes.as_ref()), None)
        .map_err(|e| Error::io(format!("failed to open WAL IPC stream reader: {}", e)))?;
    let schema = reader.schema();
    let raw_writer_epoch = schema
        .metadata()
        .get(WRITER_EPOCH_KEY)
        .ok_or_else(|| Error::io(format!("WAL entry missing {} metadata", WRITER_EPOCH_KEY)))?;
    let writer_epoch = raw_writer_epoch.parse::<u64>().map_err(|e| {
        Error::io(format!(
            "WAL entry has malformed {} metadata: {}",
            WRITER_EPOCH_KEY, e
        ))
    })?;
    let pipelined = raw_writer_epoch.starts_with('0') && raw_writer_epoch.len() > 1;
    let generation = schema
        .metadata()
        .get(GENERATION_KEY)
        .map(|value| {
            value.parse::<u64>().map_err(|e| {
                Error::io(format!(
                    "WAL entry has malformed {} metadata: {}",
                    GENERATION_KEY, e
                ))
            })
        })
        .transpose()?;
    let oldest_write_millis = entry_oldest_write_millis(schema.metadata())?;
    let mut clean_metadata = schema.metadata().clone();
    for reserved in RESERVED_ENTRY_KEYS {
        clean_metadata.remove(*reserved);
    }
    let logical_schema = Arc::new(ArrowSchema::new_with_metadata(
        schema.fields().to_vec(),
        clean_metadata,
    ));
    let retained_schema_bytes = schema_heap_bytes(&logical_schema);
    schema_overhead = schema_overhead.max(retained_schema_bytes.saturating_mul(2));
    let col_vec_bytes = logical_schema
        .fields()
        .len()
        .saturating_mul(std::mem::size_of::<arrow_array::ArrayRef>());
    let post_schema_target = raw_len
        .checked_add(schema_overhead)
        .ok_or_else(overflow_err)?;
    lease.sync_to(
        post_schema_target,
        shard_id,
        "reconciling decoded WAL IPC schema",
    )?;

    // 2. Incremental per-batch decode loop.
    let mut batches = Vec::new();
    let mut seen_buffers = rustc_hash::FxHashSet::default();
    let mut retained_decoded_bytes = 0usize;
    // dict_id -> (current active dictionary decoded bytes, whether already pinned in `seen_buffers`)
    let mut active_dicts: std::collections::HashMap<i64, (usize, bool)> =
        std::collections::HashMap::new();
    let mut unpinned_active_dict_bytes = 0usize;

    while peek_offset < bytes.len() {
        let mut step_peak_delta = 0usize;
        let mut step_running_unpinned_delta = 0usize;
        let mut step_dict_updates: Vec<(i64, usize)> = Vec::new();
        let mut step_dict_preview = active_dicts.clone();
        let mut saw_record_batch = false;
        let mut saw_any_message = false;

        loop {
            if peek_offset >= bytes.len() {
                break;
            }
            match read_ipc_message_at(&bytes, peek_offset) {
                Some(IpcFrame::EndOfStream { next_offset }) => {
                    peek_offset = next_offset;
                    break;
                }
                Some(IpcFrame::Message {
                    metadata_len,
                    message,
                    body,
                    next_offset,
                }) => {
                    peek_offset = next_offset;
                    saw_any_message = true;
                    if let Some(dict) = message.header_as_dictionary_batch() {
                        let Some(dict_data) = dict.data() else {
                            return Err(framing_err());
                        };
                        let inspected =
                            inspect_ipc_batch_message(dict_data, body, shard_id, entry_position)?;
                        let dict_id = dict.id();
                        let delta_payload = if inspected.compressed {
                            inspected.decoded_buffer_bytes
                        } else {
                            align_64(inspected.body_len).saturating_add(64)
                        };
                        let body_alloc = align_64(inspected.body_len)
                            .saturating_add(64)
                            .checked_add(metadata_len)
                            .ok_or_else(overflow_err)?;
                        let decode_transient = if inspected.compressed {
                            body_alloc
                                .checked_add(inspected.decoded_buffer_bytes)
                                .and_then(|n| n.checked_add(inspected.lz4_frame_scratch))
                                .and_then(|n| n.checked_add(inspected.zstd_scratch))
                                .and_then(|n| n.checked_add(inspected.node_overhead_bytes))
                                .ok_or_else(overflow_err)?
                        } else {
                            body_alloc
                                .checked_add(inspected.node_overhead_bytes)
                                .ok_or_else(overflow_err)?
                        };

                        let (prev_bytes, _prev_pinned) = step_dict_preview
                            .get(&dict_id)
                            .copied()
                            .unwrap_or((0, false));
                        let (msg_peak, new_active_bytes) = if dict.isDelta() && prev_bytes > 0 {
                            let concat_out = prev_bytes
                                .checked_add(delta_payload)
                                .ok_or_else(overflow_err)?;
                            let peak = decode_transient
                                .checked_add(concat_out)
                                .ok_or_else(overflow_err)?;
                            (peak, concat_out)
                        } else {
                            (decode_transient, delta_payload)
                        };

                        let candidate_peak = step_running_unpinned_delta
                            .checked_add(msg_peak)
                            .ok_or_else(overflow_err)?;
                        step_peak_delta = step_peak_delta.max(candidate_peak);

                        step_running_unpinned_delta = step_running_unpinned_delta
                            .checked_add(new_active_bytes)
                            .ok_or_else(overflow_err)?;
                        step_dict_preview.insert(dict_id, (new_active_bytes, false));
                        step_dict_updates.push((dict_id, new_active_bytes));
                    } else if let Some(rb) = message.header_as_record_batch() {
                        let inspected =
                            inspect_ipc_batch_message(rb, body, shard_id, entry_position)?;
                        let body_alloc = align_64(inspected.body_len)
                            .saturating_add(64)
                            .checked_add(metadata_len)
                            .ok_or_else(overflow_err)?;
                        let rb_peak = if inspected.compressed {
                            body_alloc
                                .checked_add(inspected.decoded_buffer_bytes)
                                .and_then(|n| n.checked_add(inspected.lz4_frame_scratch))
                                .and_then(|n| n.checked_add(inspected.zstd_scratch))
                                .and_then(|n| n.checked_add(inspected.node_overhead_bytes))
                                .and_then(|n| n.checked_add(col_vec_bytes))
                                .ok_or_else(overflow_err)?
                        } else {
                            body_alloc
                                .checked_add(inspected.node_overhead_bytes)
                                .and_then(|n| n.checked_add(col_vec_bytes))
                                .ok_or_else(overflow_err)?
                        };
                        let candidate_peak = step_running_unpinned_delta
                            .checked_add(rb_peak)
                            .ok_or_else(overflow_err)?;
                        step_peak_delta = step_peak_delta.max(candidate_peak);
                        saw_record_batch = true;
                        break;
                    } else {
                        return Err(framing_err());
                    }
                }
                None => return Err(framing_err()),
            }
        }

        if !saw_any_message {
            break;
        }

        let base_live = raw_len
            .checked_add(schema_overhead)
            .and_then(|n| n.checked_add(retained_decoded_bytes))
            .and_then(|n| n.checked_add(unpinned_active_dict_bytes))
            .ok_or_else(overflow_err)?;
        let step_target = base_live
            .checked_add(step_peak_delta)
            .ok_or_else(overflow_err)?;
        lease.sync_to(
            step_target,
            shard_id,
            "pre-admitting WAL IPC RecordBatch decode step",
        )?;

        if !saw_record_batch {
            // Trailing DictionaryBatch(es) before EOS with no RecordBatch:
            // let reader drain them cleanly to EOS, then exit.
            if let Some(res) = reader.next() {
                res.map_err(|e| Error::io(format!("failed to read WAL IPC stream batch: {}", e)))?;
            }
            break;
        }

        let Some(next_res) = reader.next() else {
            return Err(framing_err());
        };
        let batch = next_res
            .map_err(|e| Error::io(format!("failed to read WAL IPC stream batch: {}", e)))?;
        let row_count = batch.num_rows();
        let (_schema, columns, _) = batch.into_parts();
        let clean = RecordBatch::try_new_with_options(
            logical_schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )
        .map_err(|e| Error::io(format!("failed to strip WAL metadata: {}", e)))?;

        let (newly_retained, overhead, _new_bufs) =
            BatchStore::collect_batch_retained_and_overhead(&clean, &mut seen_buffers);
        retained_decoded_bytes = retained_decoded_bytes
            .saturating_add(newly_retained)
            .saturating_add(overhead);
        batches.push(clean);

        // Update active dictionary tracking: any dictionary updated in this
        // step that is referenced by the schema is now pinned by `clean` in
        // `seen_buffers` (counted directly inside `retained_decoded_bytes`).
        // Dictionaries for unreferenced IDs stay in `unpinned_active_dict_bytes`
        // until `reader` drops at EOS.
        for (dict_id, new_bytes) in step_dict_updates {
            let pinned = schema_dict_ids.contains(&dict_id);
            active_dicts.insert(dict_id, (new_bytes, pinned));
        }
        unpinned_active_dict_bytes = active_dicts
            .values()
            .filter_map(|&(sz, pinned)| (!pinned).then_some(sz))
            .fold(0usize, usize::saturating_add);

        let post_step_live = raw_len
            .saturating_add(schema_overhead)
            .saturating_add(retained_decoded_bytes)
            .saturating_add(unpinned_active_dict_bytes);
        lease.sync_to(
            post_step_live,
            shard_id,
            "reconciling decoded WAL IPC RecordBatch",
        )?;
    }

    // 3. EOS reconciliation: drop `reader` and raw `bytes` immediately,
    // preserving `retained_schema_bytes` on `lease` whenever `batches` holds
    // live references to `logical_schema`.
    drop(reader);
    drop(bytes);

    if batches.is_empty() {
        drop(logical_schema);
        lease.sync_to(0, shard_id, "releasing empty WAL entry decode lease")?;
    } else {
        lease.sync_to(
            retained_decoded_bytes.saturating_add(retained_schema_bytes),
            shard_id,
            "reconciling decoded WAL entry retained bytes",
        )?;
    }

    Ok(DecodedEntry {
        writer_epoch,
        pipelined,
        generation,
        oldest_write_millis,
        batches,
    })
}

/// Parse [`OLDEST_WRITE_MILLIS_KEY`] from a WAL entry's schema metadata.
fn entry_oldest_write_millis(
    metadata: &std::collections::HashMap<String, String>,
) -> Result<Option<i64>> {
    metadata
        .get(OLDEST_WRITE_MILLIS_KEY)
        .map(|value| {
            value.parse::<i64>().map_err(|e| {
                Error::io(format!(
                    "WAL entry has malformed {OLDEST_WRITE_MILLIS_KEY} metadata: {e}"
                ))
            })
        })
        .transpose()
}

/// What a WAL entry's schema header says about the payloads it references.
#[derive(Debug, PartialEq, Eq)]
pub enum EntryStamp {
    /// A fence sentinel: no batches, so no payloads and no stamp.
    Sentinel,
    /// A data entry and its [`OLDEST_WRITE_MILLIS_KEY`], if it has one.
    Data(Option<i64>),
}

/// Read only the schema header of a serialized WAL entry.
pub fn read_entry_stamp(bytes: Bytes) -> Result<EntryStamp> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| Error::io(format!("failed to open WAL IPC stream reader: {}", e)))?;
    let schema = reader.schema();
    if schema.metadata().contains_key(FENCE_SENTINEL_KEY) {
        return Ok(EntryStamp::Sentinel);
    }
    entry_oldest_write_millis(schema.metadata()).map(EntryStamp::Data)
}

enum AtomicPutError {
    AlreadyExists,
    Other(Error),
}

async fn atomic_put(
    storage: &Storage,
    path: &Path,
    bytes: Bytes,
) -> std::result::Result<(), AtomicPutError> {
    storage
        .put_if_absent(path, bytes.into())
        .await
        .map_err(|error| match error {
            lance_io::storage::Error::AlreadyExists { .. }
            | lance_io::storage::Error::Precondition { .. } => AtomicPutError::AlreadyExists,
            _ => AtomicPutError::Other(Error::io(format!(
                "failed to create {} atomically: {}",
                path, error
            ))),
        })
}

/// Probe forward from a hint position to find the next unwritten position.
/// Returns `None` if the hint is stale or no gap was found within the probe limit.
async fn probe_forward_from(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    hint: u64,
    max_probe_distance: u64,
) -> Result<Option<u64>> {
    match probe_forward_from_outcome(storage, wal_dir, shard_id, hint, max_probe_distance).await? {
        ProbeOutcome::FoundGap(pos) => Ok(Some(pos)),
        ProbeOutcome::HintMissing | ProbeOutcome::Exhausted { .. } => Ok(None),
    }
}

async fn probe_forward_from_outcome(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    hint: u64,
    max_probe_distance: u64,
) -> Result<ProbeOutcome> {
    let path = wal_dir.clone().join(wal_entry_filename(hint));
    match storage.stat(&path).await {
        Ok(_) => {}
        Err(lance_io::storage::Error::NotFound { .. }) => return Ok(ProbeOutcome::HintMissing),
        Err(e) => {
            return Err(Error::io(format!(
                "failed to check WAL entry {} for shard {}: {}",
                hint, shard_id, e
            )));
        }
    }
    let mut last_existing = hint;
    for offset in 1..=max_probe_distance {
        let pos = hint
            .checked_add(offset)
            .ok_or_else(|| Error::io(format!("WAL position overflow for shard {shard_id}")))?;
        let p = wal_dir.clone().join(wal_entry_filename(pos));
        match storage.stat(&p).await {
            Ok(_) => last_existing = pos,
            Err(lance_io::storage::Error::NotFound { .. }) => {
                return Ok(ProbeOutcome::FoundGap(pos));
            }
            Err(e) => {
                return Err(Error::io(format!(
                    "failed to check WAL entry {} for shard {}: {}",
                    pos, shard_id, e
                )));
            }
        }
    }
    Ok(ProbeOutcome::Exhausted { last_existing })
}

/// Probe `after_pos + 1 ..= after_pos + max_probe_distance` in bounded concurrent
/// batches while preserving exact lowest-missing-position and error ordering.
async fn probe_forward_batched(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    after_pos: u64,
    max_probe_distance: u64,
    concurrency: usize,
) -> Result<Option<u64>> {
    let width = concurrency.max(1) as u64;
    let mut cursor = after_pos;
    let mut remaining = max_probe_distance;
    while remaining > 0 {
        let first = cursor
            .checked_add(1)
            .ok_or_else(|| Error::io(format!("WAL position overflow for shard {shard_id}")))?;
        let max_in_batch = remaining.min(width);
        let mut positions = Vec::with_capacity(max_in_batch as usize);
        positions.push(first);
        for step in 1..max_in_batch {
            let Some(pos) = first.checked_add(step) else {
                break;
            };
            positions.push(pos);
        }
        let batch_len = positions.len() as u64;
        let results = futures::future::join_all(positions.into_iter().map(|pos| async move {
            let p = wal_dir.clone().join(wal_entry_filename(pos));
            (pos, storage.stat(&p).await)
        }))
        .await;
        for (pos, res) in results {
            match res {
                Ok(_) => cursor = pos,
                Err(lance_io::storage::Error::NotFound { .. }) => return Ok(Some(pos)),
                Err(e) => {
                    return Err(Error::io(format!(
                        "failed to check WAL entry {} for shard {}: {}",
                        pos, shard_id, e
                    )));
                }
            }
        }
        remaining -= batch_len;
    }
    Ok(None)
}

/// Discover the first missing WAL position from a manifest hint and replay floor.
///
/// Only a completed directory listing is ever returned as `Some(existing)`.
/// When `mode == DiscoveryMode::StartupCappedList` and total listed objects exceed
/// `max_startup_list_entries`, listing is aborted immediately and forward probing
/// resumes in bounded concurrent batches so takeover cost follows the live tail
/// rather than lifetime retained WAL history.
async fn discover_gap_from_hint(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    hint: u64,
    start_position: u64,
    mode: DiscoveryMode,
) -> Result<(u64, Option<std::collections::HashSet<u64>>, bool)> {
    let mut list_capped = false;
    if hint > 0 {
        let initial_limit = match mode {
            DiscoveryMode::Standard => MAX_CURSOR_PROBE,
            DiscoveryMode::StartupCappedList { .. } | DiscoveryMode::StartupProbingOnly => {
                MAX_STARTUP_CURSOR_PROBE
            }
        };
        match probe_forward_from_outcome(storage, wal_dir, shard_id, hint, initial_limit).await? {
            ProbeOutcome::FoundGap(first_gap) => return Ok((first_gap, None, false)),
            ProbeOutcome::HintMissing => {}
            ProbeOutcome::Exhausted { last_existing } => {
                if let DiscoveryMode::StartupCappedList { max_list_entries } = mode {
                    if let Some((first_gap, existing)) = scan_first_gap_from_capped(
                        storage,
                        wal_dir,
                        shard_id,
                        start_position,
                        Some(max_list_entries),
                    )
                    .await?
                    {
                        return Ok((first_gap, Some(existing), false));
                    }
                    list_capped = true;
                }
                if mode != DiscoveryMode::Standard {
                    let remaining = MAX_CURSOR_PROBE.saturating_sub(initial_limit);
                    if remaining > 0
                        && let Some(first_gap) = probe_forward_batched(
                            storage,
                            wal_dir,
                            shard_id,
                            last_existing,
                            remaining,
                            STARTUP_RESUME_PROBE_CONCURRENCY,
                        )
                        .await?
                    {
                        return Ok((first_gap, None, list_capped));
                    }
                }
            }
        }
    }

    let (first_gap, existing) =
        scan_first_gap_from(storage, wal_dir, shard_id, start_position).await?;
    Ok((first_gap, Some(existing), list_capped))
}

/// Scan `wal_dir` and return the smallest missing WAL position `>= start_position`
/// together with the observed positions at or above the replay floor.
async fn scan_first_gap_from(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    start_position: u64,
) -> Result<(u64, std::collections::HashSet<u64>)> {
    scan_first_gap_from_capped(storage, wal_dir, shard_id, start_position, None)
        .await?
        .ok_or_else(|| {
            Error::io(format!(
                "unbounded WAL directory scan ended without result for shard {shard_id}"
            ))
        })
}

async fn scan_first_gap_from_capped(
    storage: &Storage,
    wal_dir: &Path,
    shard_id: Uuid,
    start_position: u64,
    max_entries: Option<usize>,
) -> Result<Option<(u64, std::collections::HashSet<u64>)>> {
    let floor = start_position.max(FIRST_WAL_ENTRY_POSITION);
    let mut existing = std::collections::HashSet::new();
    let mut seen = 0usize;
    let mut stream = storage.list(Some(wal_dir));
    while let Some(item) = stream.next().await {
        let meta = item.map_err(|e| {
            Error::io(format!(
                "failed to list WAL directory for shard {}: {}",
                shard_id, e
            ))
        })?;
        seen += 1;
        if let Some(limit) = max_entries
            && seen > limit
        {
            return Ok(None);
        }
        if let Some(filename) = meta.location.filename()
            && let Some(position) = parse_bit_reversed_filename(filename)
            && position >= floor
        {
            existing.insert(position);
        }
    }

    let mut pos = floor;
    while existing.contains(&pos) {
        pos = pos
            .checked_add(1)
            .ok_or_else(|| Error::io(format!("WAL position overflow for shard {}", shard_id)))?;
    }
    Ok(Some((pos, existing)))
}

async fn scan_next_position(storage: &Storage, wal_dir: &Path, shard_id: Uuid) -> Result<u64> {
    let mut max_position = None::<u64>;
    let mut stream = storage.list(Some(wal_dir));
    while let Some(item) = stream.next().await {
        let meta = item.map_err(|e| {
            Error::io(format!(
                "failed to list WAL directory for shard {}: {}",
                shard_id, e
            ))
        })?;
        if let Some(filename) = meta.location.filename()
            && let Some(position) = parse_bit_reversed_filename(filename)
        {
            max_position = Some(max_position.map_or(position, |max| max.max(position)));
        }
    }
    match max_position {
        Some(pos) => pos
            .checked_add(1)
            .ok_or_else(|| Error::io(format!("WAL position overflow for shard {}", shard_id))),
        None => Ok(FIRST_WAL_ENTRY_POSITION),
    }
}

async fn scan_first_position(storage: &Storage, wal_dir: &Path, shard_id: Uuid) -> Result<u64> {
    let mut min_position = None::<u64>;
    let mut stream = storage.list(Some(wal_dir));
    while let Some(item) = stream.next().await {
        let meta = item.map_err(|e| {
            Error::io(format!(
                "failed to list WAL directory for shard {}: {}",
                shard_id, e
            ))
        })?;
        if let Some(filename) = meta.location.filename()
            && let Some(position) = parse_bit_reversed_filename(filename)
        {
            min_position = Some(min_position.map_or(position, |min| min.min(position)));
        }
    }
    Ok(min_position.unwrap_or(FIRST_WAL_ENTRY_POSITION))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::mem_wal::index::MemTableVisibility;
    use crate::dataset::mem_wal::test_util::failing_memory_store;
    use arrow_array::{Int32Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;
    use tempfile::TempDir;

    async fn create_local_store() -> (Arc<Storage>, Path, TempDir) {
        let temp_dir = tempfile::tempdir().unwrap();
        let uri = format!("file://{}", temp_dir.path().display());
        let (store, path) = Storage::from_uri(&uri).await.unwrap();
        (store, path, temp_dir)
    }

    #[tokio::test]
    async fn startup_probe_limit_preserves_gap_and_post_gap_positions() {
        let store = Storage::memory();
        let dir = Path::from("wal");
        for position in [1, 2, 8, 9, 10, 11, 13, 16] {
            store
                .put_payload(
                    &dir.clone().join(wal_entry_filename(position)),
                    Bytes::new().into(),
                )
                .await
                .unwrap();
        }
        let shard = Uuid::nil();
        assert_eq!(
            probe_forward_from(&store, &dir, shard, 8, MAX_STARTUP_CURSOR_PROBE)
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            probe_forward_from(&store, &dir, shard, 9, MAX_STARTUP_CURSOR_PROBE)
                .await
                .unwrap(),
            Some(12)
        );
        let (gap, positions) = scan_first_gap_from(&store, &dir, shard, 8).await.unwrap();
        assert_eq!(gap, 12);
        assert_eq!(
            positions,
            std::collections::HashSet::from([8, 9, 10, 11, 13, 16])
        );
    }

    #[tokio::test]
    async fn startup_capped_list_discards_partial_listing_and_preserves_first_gap() {
        let store = Storage::memory();
        let dir = Path::from("wal");
        // Retained pre-watermark history 1..=50, live tail 51..=55, gap at 56, orphan at 57.
        for position in (1..=55).chain(std::iter::once(57)) {
            store
                .put_payload(
                    &dir.clone().join(wal_entry_filename(position)),
                    Bytes::new().into(),
                )
                .await
                .unwrap();
        }
        let shard = Uuid::nil();

        // Cap below total entries (10 < 56): listing aborts, discards partial set,
        // and resumed batched probing returns the exact first gap (56), not 58.
        let (gap, listed, list_capped) = discover_gap_from_hint(
            &store,
            &dir,
            shard,
            50,
            51,
            DiscoveryMode::StartupCappedList {
                max_list_entries: 10,
            },
        )
        .await
        .unwrap();
        assert_eq!(gap, 56);
        assert!(listed.is_none());
        assert!(list_capped);

        // Cap above total entries (100 >= 56): completed listing returns filtered positions.
        let (gap, listed, list_capped) = discover_gap_from_hint(
            &store,
            &dir,
            shard,
            50,
            51,
            DiscoveryMode::StartupCappedList {
                max_list_entries: 100,
            },
        )
        .await
        .unwrap();
        assert_eq!(gap, 56);
        assert_eq!(
            listed.unwrap(),
            std::collections::HashSet::from([51, 52, 53, 54, 55, 57])
        );
        assert!(!list_capped);

        // Missing hint still falls back to a completed full listing from the replay floor.
        let (gap, listed, list_capped) = discover_gap_from_hint(
            &store,
            &dir,
            shard,
            999,
            51,
            DiscoveryMode::StartupCappedList {
                max_list_entries: 10,
            },
        )
        .await
        .unwrap();
        assert_eq!(gap, 56);
        assert_eq!(
            listed.unwrap(),
            std::collections::HashSet::from([51, 52, 53, 54, 55, 57])
        );
        assert!(!list_capped);
    }

    fn create_test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &Schema, num_rows: usize) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
                Arc::new(StringArray::from_iter_values(
                    (0..num_rows).map(|i| format!("name_{}", i)),
                )),
            ],
        )
        .unwrap()
    }

    fn build_test_flusher(
        store: Arc<Storage>,
        base_path: &Path,
        shard_id: Uuid,
        writer_epoch: u64,
    ) -> WalFlusher {
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            base_path,
            "",
            shard_id,
            2,
        ));
        let appender = Arc::new(WalAppender::with_claimed_epoch(
            store,
            base_path.clone(),
            "",
            shard_id,
            manifest_store,
            writer_epoch,
            // Tests start with no entries, so seed the hint at 0.
            0,
            WalRetryConfig::default(),
        ));
        WalFlusher::new(appender)
    }

    fn batch_store_source(batch_store: &Arc<BatchStore>) -> WalFlushSource {
        WalFlushSource::BatchStore {
            batch_store: batch_store.clone(),
        }
    }

    /// Run the index-apply task's body, as the writer's index task would.
    async fn apply_all(batch_store: &Arc<BatchStore>, indexes: &Arc<IndexStore>) -> Result<()> {
        let cursors = Arc::new(WriterCursors::new(true));
        apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: batch_store.len(),
            },
        )
        .await
        .map(|_| ())
    }

    #[tokio::test]
    async fn test_wal_flusher_track_batch() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let buffer = build_test_flusher(store, &base_path, shard_id, 1);

        // Track a batch
        let watcher = buffer.track_batch(None, 0, 1);

        // Watcher should not be durable yet
        assert!(!watcher.is_durable());
    }

    // Regression test: track_batch must return a watcher wired to the real
    // WAL watermark, NOT a pre-resolved watcher. A pre-resolved watcher would
    // cause durable writes to return before the WAL is actually flushed.
    #[tokio::test]
    async fn test_track_batch_watcher_blocks_until_flush() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let flusher = build_test_flusher(store, &base_path, shard_id, 1);

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 10)).unwrap();

        let mut watcher = flusher.track_batch(None, 0, 1);

        // wait() must NOT resolve before the flush happens
        let result =
            tokio::time::timeout(std::time::Duration::from_millis(100), watcher.wait()).await;
        assert!(
            result.is_err(),
            "watcher resolved before WAL flush — durability guarantee broken"
        );

        // Flush, then the watcher should resolve
        let source = batch_store_source(&batch_store);
        flusher.flush(&source, batch_store.len()).await.unwrap();
        watcher.wait().await.unwrap();
        assert!(watcher.is_durable());
    }

    #[tokio::test]
    async fn test_wal_flusher_flush_to_with_index_update() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let buffer = build_test_flusher(store, &base_path, shard_id, 1);

        // Create a BatchStore with some data
        let schema = create_test_schema();
        let batch1 = create_test_batch(&schema, 10);
        let batch2 = create_test_batch(&schema, 5);

        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(batch1).unwrap();
        batch_store.append(batch2).unwrap();

        // Track batch IDs in WAL flusher
        let mut watcher1 = buffer.track_batch(None, 0, 1);
        let mut watcher2 = buffer.track_batch(None, 0, 2);

        // Verify initial state
        assert!(!watcher1.is_durable());
        assert!(!watcher2.is_durable());
        assert_eq!(buffer.durable(), 0);

        // Flush all pending batches
        let source = batch_store_source(&batch_store);
        let result = buffer.flush(&source, batch_store.len()).await.unwrap();
        let entry = result.entry.unwrap();
        // First entry from a freshly-discovered position lands at
        // FIRST_WAL_ENTRY_POSITION (atomic-create path discovers the tip
        // via list).
        assert_eq!(entry.position, FIRST_WAL_ENTRY_POSITION);
        assert_eq!(entry.writer_epoch, 1);
        assert_eq!(entry.num_batches, 2);
        // Two batches appended => the writer-global durable count is 2 (exclusive).
        assert_eq!(buffer.durable(), 2);

        // Watchers should be notified
        watcher1.wait().await.unwrap();
        watcher2.wait().await.unwrap();
        assert!(watcher1.is_durable());
        assert!(watcher2.is_durable());
    }

    // Regression test for the visibility-cursor bug: with an empty IndexStore
    // (the common case for WAL-managed tables that mirror an index-less base
    /// The index apply and the WAL append are separate tasks with separate
    /// cursors. Appending makes a range durable; it does not index it. Indexing
    /// makes it indexed; it does not make it durable. Only both together make it
    /// visible.
    ///
    /// This also covers the empty-registry case (a memtable with no configured
    /// indexes), which used to be skipped entirely by the flush's index arm and
    /// so left the cursor stuck at 0 for the memtable's whole life.
    #[rstest::rstest]
    #[case::no_indexes(false)]
    #[case::btree_index(true)]
    #[tokio::test]
    async fn test_append_and_index_advance_separate_cursors(#[case] with_btree: bool) {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let flusher = build_test_flusher(store, &base_path, shard_id, 1);

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        for _ in 0..3 {
            batch_store.append(create_test_batch(&schema, 5)).unwrap();
        }

        let mut idx = IndexStore::new();
        if with_btree {
            idx.add_btree("id_idx".to_string(), 0, "id".to_string());
        }
        let indexes = Arc::new(idx);

        // The append alone makes the range durable and indexes nothing.
        flusher
            .flush(&batch_store_source(&batch_store), batch_store.len())
            .await
            .unwrap();
        assert_eq!(flusher.durable(), 3);
        assert_eq!(indexes.indexed_count(), 0);

        // The index apply alone advances the index cursor.
        apply_all(&batch_store, &indexes).await.unwrap();
        assert_eq!(indexes.indexed_count(), 3);
    }

    /// A WAL flush asked to cover a range past the store's committed length must
    /// fail terminally, not silently short-append. The store is append-only, so
    /// `get` returns `None` only past `committed_len`; skipping that position
    /// while still advancing durability to `end_batch_position` would mark an
    /// un-appended batch durable and lose it on replay. The flush must poison
    /// instead, and durability must not move.
    #[tokio::test]
    async fn test_flush_rejects_range_past_committed_len() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let flusher = build_test_flusher(store, &base_path, shard_id, 1);

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 5)).unwrap();
        batch_store.append(create_test_batch(&schema, 5)).unwrap();

        // Two batches committed (positions 0, 1); ask to flush through position 2.
        let err = flusher
            .flush(&batch_store_source(&batch_store), batch_store.len() + 1)
            .await
            .unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PersistenceFailure));
        assert!(
            err.to_string().contains("missing batch position 2"),
            "unexpected error: {err}"
        );

        // Terminal: the flusher is poisoned and durability never advanced past
        // what was actually appended.
        assert!(flusher.check_poisoned().is_err());
        assert_eq!(flusher.durable(), 0);
    }

    /// The index-apply path has the same invariant: a range past the committed
    /// length must error rather than silently under-index and advance the cursor
    /// past a batch that was never inserted.
    #[tokio::test]
    async fn test_index_apply_rejects_range_past_committed_len() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 5)).unwrap();

        let indexes = Arc::new(IndexStore::new());
        let cursors = Arc::new(WriterCursors::new(true));

        // One batch committed (position 0); ask to index through position 1.
        let err = apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: batch_store.len() + 1,
            },
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("missing batch position 1"),
            "unexpected error: {err}"
        );
        // The cursor did not advance past the hole.
        assert_eq!(indexes.indexed_count(), 0);
    }

    #[tokio::test]
    async fn test_writer_cursors_advance_and_visibility() {
        // The durable cursor starts at zero and advances to the value passed.
        let cursors = WriterCursors::new(true);
        assert_eq!(cursors.durable(), 0);
        cursors.advance_durable(5);
        assert_eq!(cursors.durable(), 5);

        // fetch_max: a lower value never walks the cursor backwards.
        cursors.advance_durable(3);
        assert_eq!(cursors.durable(), 5);

        // durable_write = true: visibility is clamped by the writer-global durable
        // cursor, offset by this memtable's global coordinate.
        assert!(cursors.durable_write());
        // global_offset 0: min(indexed = 10, durable = 5) = 5.
        assert_eq!(cursors.visible_count(10, 0), 5);
        // global_offset 2: min(indexed = 10, durable 5 - 2 = 3) = 3.
        assert_eq!(cursors.visible_count(10, 2), 3);
        // A memtable that starts past the durable cursor sees nothing.
        assert_eq!(cursors.visible_count(10, 8), 0);
        // Indexing, not durability, is the tighter bound here.
        assert_eq!(cursors.visible_count(2, 0), 2);

        // durable_write = false: durability is not part of visibility, so the
        // indexed count passes through unchanged regardless of the cursor.
        let non_durable = WriterCursors::new(false);
        assert!(!non_durable.durable_write());
        assert_eq!(non_durable.visible_count(7, 0), 7);
        non_durable.advance_durable(1);
        assert_eq!(non_durable.visible_count(7, 0), 7);
    }

    #[tokio::test]
    async fn test_writer_cursors_advance_is_monotonic() {
        let cursors = Arc::new(WriterCursors::new(true));
        let mut handles = Vec::new();
        for target in [4usize, 1, 9, 3, 7, 2] {
            let cursors = cursors.clone();
            handles.push(tokio::spawn(async move {
                let before = cursors.durable();
                cursors.advance_durable(target);
                // An advance can only move the cursor forward, never back — even
                // when a smaller target races a larger one.
                assert!(cursors.durable() >= before);
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }
        // Whatever order the concurrent advances landed in, the cursor ends at the
        // largest target.
        assert_eq!(cursors.durable(), 9);
    }

    /// The happy path of the index-apply task: a valid range advances the index
    /// cursor to its end and reports exactly the rows it covered.
    #[tokio::test]
    async fn test_index_apply_advances_cursor_and_counts_rows() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        for _ in 0..3 {
            batch_store.append(create_test_batch(&schema, 5)).unwrap();
        }

        let mut idx = IndexStore::new();
        idx.add_btree("id_idx".to_string(), 0, "id".to_string());
        let indexes = Arc::new(idx);
        let cursors = Arc::new(WriterCursors::new(true));

        let stats = apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: batch_store.len(),
            },
        )
        .await
        .unwrap();

        // Three batches of five rows each were indexed, and the cursor advanced to
        // cover them.
        assert_eq!(indexes.indexed_count(), 3);
        assert_eq!(stats.rows_indexed, 15);

        // Re-applying the same range is a coalesced no-op: the cursor holds and no
        // rows are recounted.
        let repeat = apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: batch_store.len(),
            },
        )
        .await
        .unwrap();
        assert_eq!(indexes.indexed_count(), 3);
        assert_eq!(repeat.rows_indexed, 0);
    }

    #[tokio::test]
    async fn test_wal_entry_read() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let buffer = build_test_flusher(store.clone(), &base_path, shard_id, 42);

        // Create a BatchStore with some data
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 10)).unwrap();
        batch_store.append(create_test_batch(&schema, 5)).unwrap();

        // Track batch IDs and flush all pending batches
        let _watcher1 = buffer.track_batch(None, 0, 1);
        let _watcher2 = buffer.track_batch(None, 0, 2);
        let source = batch_store_source(&batch_store);
        let result = buffer.flush(&source, batch_store.len()).await.unwrap();
        let entry = result.entry.unwrap();

        // Read back the WAL entry
        let wal_path = buffer.wal_entry_path(entry.position);
        let wal_data = WalEntryData::read(&store, &wal_path).await.unwrap();

        // Verify the read data
        assert_eq!(wal_data.writer_epoch, 42);
        assert_eq!(wal_data.batches.len(), 2);
        assert_eq!(wal_data.batches[0].num_rows(), 10);
        assert_eq!(wal_data.batches[1].num_rows(), 5);
    }

    #[tokio::test]
    async fn test_wal_appender_and_tailer_round_trip() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();

        let appender = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        assert_eq!(appender.shard_id(), shard_id);
        assert_eq!(appender.writer_epoch(), 1);

        let schema = create_test_schema();
        let batch_a = create_test_batch(&schema, 4);
        let batch_b = create_test_batch(&schema, 2);

        let first = appender.append(vec![batch_a.clone()]).await.unwrap();
        assert_eq!(first.entry_position, FIRST_WAL_ENTRY_POSITION);
        assert_eq!(first.num_rows, 4);
        assert_eq!(first.num_batches, 1);
        assert!(first.wal_bytes > 0);

        let second = appender.append(vec![batch_b.clone()]).await.unwrap();
        assert_eq!(second.entry_position, FIRST_WAL_ENTRY_POSITION + 1);

        let tailer = WalTailer::new(store, base_path, "", shard_id);
        assert_eq!(tailer.first_position().await.unwrap(), first.entry_position);
        assert_eq!(
            tailer.next_position().await.unwrap(),
            second.entry_position + 1
        );

        let read = tailer
            .read_entry(first.entry_position)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(read.shard_id, shard_id);
        assert_eq!(read.writer_epoch, appender.writer_epoch());
        assert_eq!(read.batches.len(), 1);
        assert_eq!(read.batches[0].num_rows(), 4);
        // Writer-epoch IPC metadata must be stripped from logical batches.
        assert!(
            !read.batches[0]
                .schema()
                .metadata()
                .contains_key(WRITER_EPOCH_KEY)
        );

        assert!(tailer.read_entry(999).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_wal_appender_fenced_by_newer_writer() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();

        let first = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        assert_eq!(first.writer_epoch(), 1);

        let schema = create_test_schema();
        let batch = create_test_batch(&schema, 1);
        first.append(vec![batch.clone()]).await.unwrap();

        let second = WalAppender::open(store, base_path, "", shard_id, 0)
            .await
            .unwrap();
        assert_eq!(second.writer_epoch(), 2);
        // Newer writer races first to position 2.
        second.append(vec![batch.clone()]).await.unwrap();

        let err = first.check_fenced().await.unwrap_err();
        // A peer takeover is a typed peer fence, distinct from a self-poison.
        assert_eq!(err.fence_reason(), Some(FenceReason::PeerClaimedEpoch));

        // Fenced writer's cached next_pos still points at 2; the conflict path
        // must surface the fence error rather than silently advance.
        let err = first.append(vec![batch]).await.unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    }

    #[tokio::test]
    async fn test_fence_sentinel_fences_predecessor_without_successor_write() {
        // The race the sentinel closes: a successor claims a higher epoch but
        // has NOT yet written any data batch. Without the sentinel, the
        // predecessor's next append lands in the empty next slot, succeeds,
        // and false-acks. With the sentinel, the predecessor collides.
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();

        let first = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        let schema = create_test_schema();
        let batch = create_test_batch(&schema, 1);
        first.append(vec![batch.clone()]).await.unwrap(); // position 1

        // Successor claims epoch 2 and drops a sentinel at the tip (position 2)
        // — but writes no data of its own.
        let second = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        assert_eq!(second.writer_epoch(), 2);
        let sentinel_pos = second.write_fence_sentinel().await.unwrap();
        assert_eq!(sentinel_pos, 2, "sentinel should land at the tip");

        // Predecessor's next append collides with the sentinel and is fenced.
        let err = first.append(vec![batch.clone()]).await.unwrap_err();
        assert!(
            err.to_string().contains("Writer fenced"),
            "expected fence error from append, got: {err}"
        );

        // The sentinel is data-less: a tailer reads it back as zero batches so
        // replay skips it.
        let tailer = WalTailer::new(store.clone(), base_path.clone(), "", shard_id);
        let entry = tailer.read_entry(sentinel_pos).await.unwrap().unwrap();
        assert_eq!(entry.writer_epoch, 2);
        assert!(entry.batches.is_empty(), "sentinel must carry no batches");

        // Successor's own writes land after the sentinel (position 3).
        let res = second.append(vec![batch]).await.unwrap();
        assert_eq!(res.entry_position, 3);
    }

    #[tokio::test]
    async fn test_fence_shard_fences_a_live_writer_without_opening_one() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let live = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        let batch = create_test_batch(&create_test_schema(), 1);
        live.append(vec![batch.clone()]).await.unwrap();
        live.append(vec![batch.clone()]).await.unwrap();

        // A seal raises the epoch; fence_shard then drops the sentinel.
        let sealer = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
        let (epoch, _) = sealer.claim_epoch(0).await.unwrap();
        let position = fence_shard(store, &base_path, "", shard_id, epoch)
            .await
            .unwrap();
        assert_eq!(position, 3, "the sentinel lands at the tip");

        let err = live.append(vec![batch]).await.unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    }

    /// `last_seen` lags `replay_after` and a partly failed GC pass left a hole
    /// below `replay_after`. Probing from `last_seen` would stop in the hole and
    /// put the sentinel where it fences no one.
    #[tokio::test]
    async fn test_fence_shard_probes_from_replay_after_past_a_gc_hole() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let live = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        let batch = create_test_batch(&create_test_schema(), 1);
        for _ in 0..4 {
            live.append(vec![batch.clone()]).await.unwrap();
        }
        let wal_dir = shard_wal_path(&base_path, "", &shard_id);
        store
            .delete(&wal_dir.clone().join(wal_entry_filename(2)))
            .await
            .unwrap();

        let sealer = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
        let (epoch, _) = sealer.claim_epoch(0).await.unwrap();
        sealer
            .commit_update(epoch, |current| lance_index::mem_wal::ShardManifest {
                version: current.next_version(),
                wal_entry_position_last_seen: 1,
                replay_after_wal_entry_position: 3,
                ..current.clone()
            })
            .await
            .unwrap();

        let position = fence_shard(store, &base_path, "", shard_id, epoch)
            .await
            .unwrap();
        assert_eq!(
            position, 5,
            "the sentinel lands past the live writer's last append"
        );
        let err = live.append(vec![batch]).await.unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    }

    /// A live append that takes the tip first pushes the sentinel one past it,
    /// and the writer is fenced on its next append.
    #[tokio::test]
    async fn test_fence_shard_retries_past_a_live_append_that_wins_the_tip() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let live = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        let batch = create_test_batch(&create_test_schema(), 1);
        live.append(vec![batch.clone()]).await.unwrap();

        let sealer = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
        let (epoch, _) = sealer.claim_epoch(0).await.unwrap();
        let fencer = WalAppender::with_claimed_epoch(
            store.clone(),
            base_path.clone(),
            "",
            shard_id,
            Arc::new(sealer),
            epoch,
            0,
            WalRetryConfig::default(),
        );
        // The fencer has found the tip at 2; the live writer's in-flight append
        // lands there before the sentinel's PUT.
        *fencer.next_entry_position.lock().await = WalAppendPosition::Next(2);
        live.append(vec![batch.clone()]).await.unwrap();

        assert_eq!(fencer.write_fence_sentinel().await.unwrap(), 3);
        let err = live.append(vec![batch]).await.unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PeerClaimedEpoch));
    }

    // Regression: a fenced WAL flush never advances the durability watermark.
    // A `durable_write` put waits on a `BatchDurableWatcher`, so without
    // terminal-failure propagation the watcher blocks forever (the predecessor
    // pod's HTTP write hangs until the client times out). The flusher must
    // surface the fence through the watcher so the caller fails fast with 410.
    #[tokio::test]
    async fn test_durable_watcher_aborts_on_fence_instead_of_hanging() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let schema = create_test_schema();

        // Predecessor claims epoch 1 and writes one entry (position 1), seeding
        // its cached next position at 2. The flusher shares this appender.
        let first = Arc::new(
            WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
                .await
                .unwrap(),
        );
        assert_eq!(first.writer_epoch(), 1);
        first
            .append(vec![create_test_batch(&schema, 1)])
            .await
            .unwrap();
        let flusher = WalFlusher::new(Arc::clone(&first));

        // Successor claims epoch 2 and drops a sentinel at the predecessor's
        // next slot (position 2) — a rolling-restart pod replacement.
        let second = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();
        assert_eq!(second.writer_epoch(), 2);
        assert_eq!(second.write_fence_sentinel().await.unwrap(), 2);

        // A durable put on the predecessor: stage a batch and track it.
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 1)).unwrap();
        let mut watcher = flusher.track_batch(None, 0, 1);

        // Flushing collides with the sentinel and fences. Both the flush result
        // and the watcher must report the fence — and the watcher must resolve
        // promptly, not block on a watermark that can never advance.
        let source = batch_store_source(&batch_store);
        let flush_err = flusher.flush(&source, batch_store.len()).await.unwrap_err();
        assert!(
            is_fence_error(&flush_err),
            "expected fence error from flush, got: {flush_err}"
        );

        let waited = tokio::time::timeout(std::time::Duration::from_secs(5), watcher.wait()).await;
        let err = waited
            .expect("watcher.wait() hung after a fenced flush")
            .expect_err("watcher must surface the fence, not report success");
        assert!(
            is_fence_error(&err),
            "watcher must report the fence so the HTTP layer maps 410, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_wal_appender_rejects_invalid_input() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let appender = WalAppender::open(store, base_path, "", shard_id, 0)
            .await
            .unwrap();
        let err = appender.append(vec![]).await.unwrap_err();
        assert!(err.to_string().contains("empty batch list"));

        let schema = create_test_schema();
        let zero = RecordBatch::new_empty(schema);
        let err = appender.append(vec![zero]).await.unwrap_err();
        assert!(err.to_string().contains("empty batch"));
    }

    #[tokio::test]
    async fn test_wal_tailer_hints_from_memory_without_writing() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let appender = WalAppender::open(store.clone(), base_path.clone(), "", shard_id, 0)
            .await
            .unwrap();

        let schema = create_test_schema();
        for _ in 0..3 {
            appender
                .append(vec![create_test_batch(&schema, 1)])
                .await
                .unwrap();
        }

        let manifest_store = ShardManifestStore::new(store.clone(), &base_path, "", shard_id, 2);
        let before = manifest_store
            .refresh_latest()
            .await
            .unwrap()
            .unwrap()
            .version;

        let tailer = WalTailer::new(store, base_path, "", shard_id);
        let entry = tailer.read_entry(1).await.unwrap().unwrap();
        assert_eq!(entry.entry_position, 1);

        // A tailer holds no claim, so it must not touch the manifest. Publishing
        // the cursor is the epoch holder's job, on the replay path.
        assert_eq!(
            manifest_store
                .refresh_latest()
                .await
                .unwrap()
                .unwrap()
                .version,
            before,
            "a tailer must not write manifests"
        );

        // The hint now comes from what this tailer has read. Three entries from
        // a fresh shard land at 1, 2, 3, so next is 4.
        assert_eq!(tailer.next_position().await.unwrap(), 4);
    }

    // A transient PUT failure is retried at the same position and then succeeds.
    #[tokio::test]
    async fn test_append_retries_transient_failure_then_succeeds() {
        let (store, base, controls) = failing_memory_store().await;
        let shard_id = Uuid::new_v4();
        controls.fail_wal_puts(2); // 2 failures, under the default budget of 3
        let appender = WalAppender::open(store, base, "", shard_id, 0)
            .await
            .unwrap();

        let schema = create_test_schema();
        let res = appender
            .append(vec![create_test_batch(&schema, 1)])
            .await
            .unwrap();
        assert_eq!(res.entry_position, FIRST_WAL_ENTRY_POSITION);
        assert_eq!(controls.attempts(), 3); // 2 failed + 1 succeeded
    }

    // Exhausting the retry budget poisons the writer with a typed persistence
    // failure (distinct from a peer fence).
    #[tokio::test]
    async fn test_append_poisons_after_exhausting_retries() {
        let (store, base, controls) = failing_memory_store().await;
        let shard_id = Uuid::new_v4();
        controls.fail_wal_puts(usize::MAX);
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base,
            "",
            shard_id,
            2,
        ));
        let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
        let appender = WalAppender::with_claimed_epoch(
            store,
            base,
            "",
            shard_id,
            manifest_store,
            epoch,
            0,
            WalRetryConfig {
                max_retries: 2,
                base_delay: Duration::from_millis(1),
            },
        );

        let schema = create_test_schema();
        let err = appender
            .append(vec![create_test_batch(&schema, 1)])
            .await
            .unwrap_err();
        assert_eq!(err.fence_reason(), Some(FenceReason::PersistenceFailure));
        assert_eq!(controls.attempts(), 3); // io_attempts 0,1,2 then poison
    }

    /// A failed WAL append must not make rows visible, even when the index apply
    /// has already taken them.
    ///
    /// The two now run on separate tasks, so an index apply that lands while the
    /// append is failing advances `indexed_count` — which is fine, and
    /// unavoidable: indexes are derived state and replay rebuilds them. What must
    /// not happen is for that to make the rows *readable*, because they are not in
    /// the WAL and replay will not reproduce them.
    ///
    /// Visibility is derived, not published, so this holds by construction: with
    /// `durable_write`, `visible = min(indexed, durable)`, and a failed append
    /// leaves `durable` at 0.
    #[tokio::test]
    async fn test_failed_append_indexes_but_stays_invisible() {
        let (store, base, controls) = failing_memory_store().await;
        let shard_id = Uuid::new_v4();
        controls.fail_wal_puts(usize::MAX);
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base,
            "",
            shard_id,
            2,
        ));
        let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
        let appender = Arc::new(WalAppender::with_claimed_epoch(
            store,
            base,
            "",
            shard_id,
            manifest_store,
            epoch,
            0,
            WalRetryConfig {
                max_retries: 1,
                base_delay: Duration::from_millis(1),
            },
        ));
        let cursors = Arc::new(WriterCursors::new(true));
        let flusher = WalFlusher::with_cursors(appender, Arc::clone(&cursors));

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 1)).unwrap();

        let mut idx = IndexStore::new();
        idx.add_btree("id_idx".to_string(), 0, "id".to_string());
        idx.set_durability(Arc::clone(&cursors), 0);
        let indexes = Arc::new(idx);

        // The index apply succeeds.
        apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: 1,
            },
        )
        .await
        .unwrap();
        assert_eq!(indexes.indexed_count(), 1);

        // The append does not.
        let err = flusher
            .flush(&batch_store_source(&batch_store), batch_store.len())
            .await
            .expect_err("the WAL PUT is failing, so the append must fail");
        assert_eq!(err.fence_reason(), Some(FenceReason::PersistenceFailure));

        // Indexed, but not durable — so not visible.
        assert_eq!(flusher.durable(), 0);
        assert_eq!(
            indexes.visible_count(),
            0,
            "a row whose WAL append failed must never become readable"
        );
    }

    /// `wait_indexed` clears on the index apply alone; `wait` still needs the
    /// append.
    #[tokio::test]
    async fn test_wait_indexed_clears_before_durable() {
        let cursors = Arc::new(WriterCursors::new(true));

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 1)).unwrap();

        let mut idx = IndexStore::new();
        idx.add_btree("id_idx".to_string(), 0, "id".to_string());
        idx.set_durability(Arc::clone(&cursors), 0);
        let indexes = Arc::new(idx);

        apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: 1,
            },
        )
        .await
        .unwrap();

        // Indexed but not durable: the two bounds diverge.
        assert_eq!(indexes.indexed_count(), 1);
        assert_eq!(indexes.visible_count(), 0);
        assert_eq!(indexes.prefix_count(MemTableVisibility::Published), 0);
        assert_eq!(indexes.prefix_count(MemTableVisibility::Indexed), 1);

        let mut watcher =
            BatchDurableWatcher::new(Arc::clone(&cursors), Some(indexes.clone()), 1, 1);
        watcher
            .wait_indexed()
            .await
            .expect("the index apply has landed");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), watcher.wait())
                .await
                .is_err(),
            "durability is still outstanding, so `wait` must not return"
        );

        // The append lands: now both clear.
        cursors.advance_durable(1);
        watcher.wait().await.expect("the append has landed");
        assert_eq!(indexes.visible_count(), 1);
    }

    /// A poisoned writer wakes an index waiter with the typed error: its rows
    /// may be indexed, but they are never going to exist.
    #[tokio::test]
    async fn test_wait_indexed_surfaces_a_poisoned_writer() {
        let cursors = Arc::new(WriterCursors::new(true));
        let mut watcher = BatchDurableWatcher::new(Arc::clone(&cursors), None, 1, 1);

        cursors.mark_terminal_failure(&Error::io("the WAL PUT failed"));

        watcher
            .wait_indexed()
            .await
            .expect_err("a poisoned writer must not hand back a clean index wait");
    }

    /// An index-apply failure poisons the writer.
    ///
    /// A partial apply cannot be rolled back — `insert_batches` joins every index
    /// thread unconditionally, so a failure leaves the others fully applied, and
    /// none of HNSW, FTS or BTree has a delete. Continuing would re-cover the
    /// range on the next attempt and corrupt the indexes that *did* succeed. So
    /// the failure is terminal: reads and writes fail fast, and recovery is
    /// reopen -> replay, which rebuilds the indexes from the WAL.
    #[tokio::test]
    async fn test_index_failure_poisons_the_writer() {
        let (store, base_path, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let flusher = build_test_flusher(store, &base_path, shard_id, 1);
        let cursors = Arc::clone(flusher.cursors());

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 1)).unwrap();

        // An HNSW index on `id`, which is an Int32 and not a vector, so every
        // insert of this batch fails deterministically. `validate_index_specs`
        // rejects this at shard open — that is what makes poison-and-replay
        // terminating — so the store has to be built by hand to reach it at all.
        let mut idx = IndexStore::new();
        idx.add_hnsw(
            "bad_hnsw".to_string(),
            0,
            "id".to_string(),
            lance_linalg::distance::DistanceType::L2,
            128,
            8,
        );
        let indexes = Arc::new(idx);

        let err = apply_index_range(
            &cursors,
            TriggerIndexApply {
                batch_store: batch_store.clone(),
                indexes: indexes.clone(),
                end_batch_position: 1,
            },
        )
        .await
        .expect_err("indexing an Int32 column as a vector must fail");

        // The index task latches it, exactly as `IndexApplyHandler` does.
        flusher.poison(&err);
        assert!(
            flusher.check_poisoned().is_err(),
            "the writer must be poisoned rather than limp on with a corrupt index"
        );
        assert_eq!(indexes.visible_count(), 0);
    }

    // A persistence failure during flush latches the poison: the flush result,
    // `check_poisoned`, and the durability watcher all report the typed error
    // (rather than the watcher hanging on a watermark that never advances).
    #[tokio::test]
    async fn test_flush_persistence_failure_poisons_and_wakes_waiter() {
        let (store, base, controls) = failing_memory_store().await;
        let shard_id = Uuid::new_v4();
        controls.fail_wal_puts(usize::MAX);
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base,
            "",
            shard_id,
            2,
        ));
        let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
        let appender = Arc::new(WalAppender::with_claimed_epoch(
            store,
            base,
            "",
            shard_id,
            manifest_store,
            epoch,
            0,
            WalRetryConfig {
                max_retries: 1,
                base_delay: Duration::from_millis(1),
            },
        ));
        let flusher = WalFlusher::new(appender);

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 1)).unwrap();
        let mut watcher = flusher.track_batch(None, 0, 1);

        let source = batch_store_source(&batch_store);
        let flush_err = flusher.flush(&source, batch_store.len()).await.unwrap_err();
        assert_eq!(
            flush_err.fence_reason(),
            Some(FenceReason::PersistenceFailure)
        );

        assert_eq!(
            flusher.check_poisoned().unwrap_err().fence_reason(),
            Some(FenceReason::PersistenceFailure)
        );

        let waited = tokio::time::timeout(Duration::from_secs(5), watcher.wait())
            .await
            .expect("watcher hung after a poisoning flush")
            .expect_err("watcher must surface the poison");
        assert_eq!(waited.fence_reason(), Some(FenceReason::PersistenceFailure));
    }

    // A panic under the `terminal_error` lock must not cost the writer its
    // latched failure. Recovery is reopen -> replay, which is driven by the real
    // `FenceReason`; reporting the mutex poisoning instead would bury it.
    #[tokio::test]
    async fn test_poisoned_terminal_error_mutex_still_reports_typed_failure() {
        let cursors = Arc::new(WriterCursors::new(true));
        cursors.mark_terminal_failure(&Error::writer_poisoned("injected persistence failure"));

        let terminal_error = Arc::clone(&cursors.terminal_error);
        let panicked = std::thread::spawn(move || {
            let _guard = terminal_error.lock().unwrap();
            panic!("poison the terminal error mutex");
        })
        .join();
        assert!(panicked.is_err());
        assert!(cursors.terminal_error.is_poisoned());

        let error = cursors.check_poisoned().unwrap_err();
        assert_eq!(error.fence_reason(), Some(FenceReason::PersistenceFailure));
        assert!(error.to_string().contains("injected persistence failure"));

        // The latch still takes writes, and still keeps the first failure.
        cursors.mark_terminal_failure(&Error::fenced_by_peer("later peer fence"));
        assert_eq!(
            cursors.check_poisoned().unwrap_err().fence_reason(),
            Some(FenceReason::PersistenceFailure)
        );
    }

    /// Reserved keys in the caller's schema metadata are ignored; only the
    /// writer sets them.
    #[test]
    fn an_entry_takes_its_generation_from_the_writer_not_the_batch() {
        // Built from the list so newly reserved keys are covered too.
        let mut forged: std::collections::HashMap<String, String> = RESERVED_ENTRY_KEYS
            .iter()
            .map(|key| (key.to_string(), "0".to_string()))
            .collect();
        forged.insert(WRITER_EPOCH_KEY.to_string(), "07".to_string());
        let schema = Arc::new(Schema::new_with_metadata(
            create_test_schema().fields().to_vec(),
            forged,
        ));
        let batch = create_test_batch(&schema, 1);

        let bytes =
            serialize_appender_batches(std::slice::from_ref(&batch), 7, None, None).unwrap();
        let decoded = deserialize_appender_batches(Cursor::new(bytes)).unwrap();
        assert_eq!(decoded.generation, None, "the batch cannot supply one");
        assert_eq!(decoded.writer_epoch, 7, "nor speak for the writer's epoch");
        assert!(!decoded.pipelined, "nor forge the pipelined marker");
        assert_eq!(
            decoded.batches.len(),
            1,
            "nor pass itself off as a fence sentinel, which carries no batches"
        );

        assert_eq!(decoded.oldest_write_millis, None);

        let bytes = serialize_appender_batches(&[batch], 7, Some(4), Some(1_234)).unwrap();
        let decoded = deserialize_appender_batches(Cursor::new(bytes.clone())).unwrap();
        assert_eq!(decoded.generation, Some(4));
        assert_eq!(decoded.oldest_write_millis, Some(1_234));
        assert_eq!(
            read_entry_stamp(bytes.into()).unwrap(),
            EntryStamp::Data(Some(1_234))
        );
        let sentinel = serialize_fence_sentinel(7).unwrap();
        assert_eq!(
            read_entry_stamp(sentinel.into()).unwrap(),
            EntryStamp::Sentinel
        );
    }
}
