// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded, ordered WAL reads during a shard writer's startup.

use std::collections::VecDeque;
use std::future::Future;
use std::io::{Cursor, Read};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use futures::stream::StreamExt;
use lance_core::{Error, Result};
use lance_io::storage::strong_etag;
use lance_io::storage::{BackendIdentity, GetOptions, Path, Storage};
use lance_io::traits::ByteStream;
use tokio::sync::{Semaphore, SemaphorePermit};
use uuid::Uuid;

use super::{BoundaryEpochAnchor, WalReadEntry, WalTailer, wal_entry_filename};
use crate::dataset::mem_wal::write::BudgetLease;

const PREFETCH_WIDTH: usize = 4;
const MAX_ENTRY_BYTES: u64 = 16 * 1024 * 1024;
const MIN_BUDGETED_PREFIX_BYTES: u64 = 1024 * 1024;

// Across all opens, admit one window. Each slot retains at most one prefix
// (16 MiB). Bounded oversized entries (<= 64 MiB) fetch their ETag-pinned tail
// while driving the remaining <= 3 prefix slots; giant entries (> 64 MiB) drop
// queued prefixes first and keep admission until the active read completes.
static PREFETCH_SLOTS: Semaphore = Semaphore::const_new(PREFETCH_WIDTH);

pub(in crate::dataset::mem_wal) struct VerifiedReplayPrefetch {
    backend: BackendIdentity,
    max_bytes: usize,
}

impl VerifiedReplayPrefetch {
    pub(in crate::dataset::mem_wal) fn new(storage: &Storage, max_bytes: usize) -> Self {
        Self {
            backend: storage.backend_identity(),
            max_bytes,
        }
    }

    fn prefix_bytes(&self) -> u64 {
        // Reserve two prefix lengths per slot for the response and collector.
        // Keep the other half for the frontier's tail and decode workspace.
        (self.max_bytes / (4 * PREFETCH_WIDTH)) as u64
    }
}

enum PrefetchedEntry {
    Complete(Bytes),
    Oversized {
        prefix: Bytes,
        total_size: u64,
        etag: String,
    },
    Error(Error),
    Defer,
}

enum TailOutcome {
    Read(Result<Bytes>),
    Defer,
}

enum Slot<'a> {
    Pending(BoxFuture<'a, PrefetchedEntry>),
    Ready(PrefetchedEntry),
}

struct PrefetchWindow<'a> {
    tailer: &'a WalTailer,
    next_to_start: u64,
    next_to_yield: u64,
    end: u64,
    max_entry_bytes: u64,
    used_prefetch: &'a AtomicBool,
    slots: VecDeque<Slot<'a>>,
    admission: SemaphorePermit<'static>,
}

impl<'a> PrefetchWindow<'a> {
    fn open(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        max_entry_bytes: u64,
        used_prefetch: &'a AtomicBool,
        verified: Option<&VerifiedReplayPrefetch>,
    ) -> Option<Self> {
        let end = fence_position
            .filter(|&end| end.saturating_sub(start) >= PREFETCH_WIDTH as u64)
            .filter(|_| can_prefetch(tailer, verified))?;
        let slots = PREFETCH_SLOTS
            .try_acquire_many(PREFETCH_WIDTH as u32)
            .ok()?;
        Some(Self {
            tailer,
            next_to_start: start,
            next_to_yield: start,
            end,
            max_entry_bytes,
            used_prefetch,
            slots: VecDeque::with_capacity(PREFETCH_WIDTH),
            admission: slots,
        })
    }

    fn fill(&mut self, limit: usize) {
        while self.slots.len() < limit && self.next_to_start < self.end {
            let position = self.next_to_start;
            self.next_to_start += 1;
            let future = prefetch_entry(
                self.tailer,
                position,
                self.max_entry_bytes,
                self.used_prefetch,
            )
            .boxed();
            self.slots.push_back(Slot::Pending(future));
        }
    }

    fn discard_followers(&mut self) {
        self.slots.clear();
        self.next_to_start = self.next_to_yield;
    }

    fn into_frontier_admission(mut self) -> SemaphorePermit<'static> {
        self.discard_followers();
        self.admission
    }

    fn poll_pending(&mut self, cx: &mut Context<'_>) {
        for slot in &mut self.slots {
            if let Slot::Pending(future) = slot
                && let Poll::Ready(entry) = future.as_mut().poll(cx)
            {
                *slot = Slot::Ready(entry);
            }
        }
    }

    async fn next(&mut self) -> Option<PrefetchedEntry> {
        self.fill(PREFETCH_WIDTH);
        if self.slots.is_empty() {
            return None;
        }
        let entry = std::future::poll_fn(|cx| {
            self.poll_pending(cx);
            if matches!(self.slots.front(), Some(Slot::Ready(_))) {
                let Some(Slot::Ready(entry)) = self.slots.pop_front() else {
                    unreachable!();
                };
                Poll::Ready(entry)
            } else {
                Poll::Pending
            }
        })
        .await;
        self.next_to_yield += 1;
        Some(entry)
    }
}

#[derive(Default)]
struct GiantCooldown {
    active: bool,
    non_giant_streak: u64,
    target_streak: u64,
}

impl GiantCooldown {
    fn record_giant_drop(&mut self) {
        self.active = true;
        self.non_giant_streak = 0;
        self.target_streak = if self.target_streak == 0 {
            1
        } else {
            self.target_streak.saturating_mul(2)
        };
    }

    fn ready_to_reopen(&self) -> bool {
        self.active && self.non_giant_streak >= self.target_streak
    }

    fn record_serial_size(&mut self, size: u64, max_retained_entry_bytes: u64) {
        if size > max_retained_entry_bytes {
            self.non_giant_streak = 0;
        } else {
            self.non_giant_streak = self.non_giant_streak.saturating_add(1);
        }
    }

    fn disable(&mut self) {
        self.active = false;
    }
}

pub(in crate::dataset::mem_wal) struct WalReplayReader<'a> {
    tailer: &'a WalTailer,
    fence_position: Option<u64>,
    max_entry_bytes: u64,
    used_prefetch: &'a AtomicBool,
    window: Option<PrefetchWindow<'a>>,
    frontier_admission: Option<SemaphorePermit<'static>>,
    giant_cooldown: GiantCooldown,
    verified: Option<VerifiedReplayPrefetch>,
}

impl<'a> WalReplayReader<'a> {
    pub(in crate::dataset::mem_wal) fn new(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
    ) -> Self {
        Self::with_verified_prefetch(tailer, start, fence_position, used_prefetch, None)
    }

    pub(in crate::dataset::mem_wal) fn with_verified_prefetch(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
        verified: Option<VerifiedReplayPrefetch>,
    ) -> Self {
        let prefix_bytes = verified.as_ref().map_or(MAX_ENTRY_BYTES, |config| {
            config.prefix_bytes().min(MAX_ENTRY_BYTES)
        });
        Self::open(
            tailer,
            start,
            fence_position,
            used_prefetch,
            prefix_bytes,
            verified,
        )
    }

    #[cfg(test)]
    fn with_max_entry_bytes(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
        max_entry_bytes: u64,
    ) -> Self {
        Self::open(
            tailer,
            start,
            fence_position,
            used_prefetch,
            max_entry_bytes,
            None,
        )
    }

    fn open(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
        max_entry_bytes: u64,
        verified: Option<VerifiedReplayPrefetch>,
    ) -> Self {
        let window = PrefetchWindow::open(
            tailer,
            start,
            fence_position,
            max_entry_bytes,
            used_prefetch,
            verified.as_ref(),
        );
        Self {
            tailer,
            fence_position,
            max_entry_bytes,
            used_prefetch,
            window,
            frontier_admission: None,
            giant_cooldown: GiantCooldown::default(),
            verified,
        }
    }

    fn max_retained_window_entry_bytes(&self) -> u64 {
        self.max_entry_bytes.saturating_mul(PREFETCH_WIDTH as u64)
    }

    fn disable_prefetch(&mut self) {
        self.window = None;
        self.giant_cooldown.disable();
    }

    pub(in crate::dataset::mem_wal) fn shed_followers_for_frontier(&mut self) {
        if self.verified.is_some()
            && let Some(window) = self.window.as_mut()
        {
            window.discard_followers();
        }
    }

    fn keep_frontier_admission(
        &mut self,
        result: Result<Option<WalReadEntry>>,
        admission: Option<SemaphorePermit<'static>>,
    ) -> Result<Option<WalReadEntry>> {
        if matches!(&result, Ok(Some(entry)) if !entry.batches.is_empty()) {
            self.frontier_admission = admission;
        }
        result
    }

    fn frontier_bytes(&self) -> Option<usize> {
        self.verified.as_ref().map(|config| config.max_bytes / 2)
    }

    /// Read a point for the ordered frontier or its lookahead. This must not
    /// release admission for an entry the replay loop still owns.
    pub(in crate::dataset::mem_wal) async fn read_point_entry(
        &mut self,
        position: u64,
    ) -> Result<Option<(WalReadEntry, u64)>> {
        self.tailer
            .read_entry_with_size(position, self.frontier_bytes())
            .await
    }

    /// Budgeted point read (stat -> pre-download reserve -> incremental IPC
    /// decode) used exclusively when an external `RecoveryMemoryBudget` is
    /// configured. Leaves `lease` holding the decoded entry's retained bytes
    /// (plus `logical_schema` bytes when non-empty) on `Ok(Some(_))`, or `0`
    /// on `Ok(None)`.
    pub(in crate::dataset::mem_wal) async fn read_entry_budgeted(
        &mut self,
        position: u64,
        lease: &mut BudgetLease,
    ) -> Result<Option<WalReadEntry>> {
        self.frontier_admission = None;
        self.tailer.read_entry_budgeted(position, lease).await
    }

    /// Budgeted boundary-epoch fallback scan reusing `list()` sizes without an
    /// extra `stat()` per file and releasing each entry's transient lease
    /// immediately after reading `writer_epoch`.
    pub(in crate::dataset::mem_wal) async fn find_highest_epoch_at_or_below_budgeted(
        &mut self,
        replay_after: u64,
        fence_position: Option<u64>,
        controller: &Arc<crate::dataset::mem_wal::write::RecoveryBudgetController>,
    ) -> Result<BoundaryEpochAnchor> {
        self.tailer
            .find_highest_epoch_at_or_below_budgeted(replay_after, fence_position, controller)
            .await
    }

    pub(in crate::dataset::mem_wal) async fn find_highest_epoch_at_or_below(
        &mut self,
        replay_after: u64,
        fence_position: Option<u64>,
    ) -> Result<BoundaryEpochAnchor> {
        self.tailer
            .find_highest_epoch_at_or_below(replay_after, fence_position, self.frontier_bytes())
            .await
    }

    async fn read_serial_after_prefetch(
        &mut self,
        position: u64,
        admission: Option<SemaphorePermit<'static>>,
    ) -> Result<Option<WalReadEntry>> {
        let admission = admission.or_else(|| {
            self.window
                .take()
                .map(PrefetchWindow::into_frontier_admission)
        });
        self.giant_cooldown.disable();
        tracing::debug!(position, shard = %self.tailer.shard_id, "WAL prefetch fell back to a point read");
        let result = self
            .read_point_entry(position)
            .await
            .map(|entry| entry.map(|(entry, _)| entry));
        self.keep_frontier_admission(result, admission)
    }

    fn decode_prefetched_entry(
        &mut self,
        position: u64,
        prefix: Bytes,
        tail: Option<Bytes>,
    ) -> Result<Option<WalReadEntry>> {
        let tail = tail.unwrap_or_default();
        let read = || Cursor::new(prefix.as_ref()).chain(Cursor::new(tail.as_ref()));
        if let Some(frontier_bytes) = self.frontier_bytes()
            && check_ipc(
                self.tailer.shard_id,
                position,
                read(),
                prefix.len() + tail.len(),
                frontier_bytes,
            )? == IpcMemory::Compatibility
        {
            self.shed_followers_for_frontier();
            tracing::debug!(position, shard = %self.tailer.shard_id, "WAL replay decoded an entry without speculative followers");
        }
        self.tailer.decode_entry(position, read()).map(Some)
    }

    pub(in crate::dataset::mem_wal) async fn read_entry(
        &mut self,
        position: u64,
    ) -> Result<Option<WalReadEntry>> {
        // The ordered replay loop has consumed or dropped the previous entry
        // before asking for this one, including any flushes it awaited.
        self.frontier_admission = None;
        if self.window.is_none() && self.giant_cooldown.active {
            if self.giant_cooldown.ready_to_reopen() {
                if let Some(window) = PrefetchWindow::open(
                    self.tailer,
                    position,
                    self.fence_position,
                    self.max_entry_bytes,
                    self.used_prefetch,
                    self.verified.as_ref(),
                ) {
                    self.window = Some(window);
                    self.giant_cooldown.active = false;
                } else if self
                    .fence_position
                    .is_none_or(|end| end.saturating_sub(position) < PREFETCH_WIDTH as u64)
                {
                    self.giant_cooldown.disable();
                }
            }
            if self.window.is_none() && self.giant_cooldown.active {
                return match self.read_point_entry(position).await? {
                    Some((entry, size)) => {
                        self.giant_cooldown
                            .record_serial_size(size, self.max_retained_window_entry_bytes());
                        Ok(Some(entry))
                    }
                    None => {
                        self.giant_cooldown.disable();
                        Ok(None)
                    }
                };
            }
        }

        if let Some(window) = &mut self.window {
            if window.next_to_yield != position {
                return self.read_serial_after_prefetch(position, None).await;
            }
            let Some(prefetched) = window.next().await else {
                return self.read_serial_after_prefetch(position, None).await;
            };
            match prefetched {
                PrefetchedEntry::Complete(bytes) => {
                    return self
                        .decode_prefetched_entry(position, bytes, None)
                        .inspect_err(|_| self.disable_prefetch());
                }
                PrefetchedEntry::Oversized {
                    prefix,
                    total_size,
                    etag,
                } => {
                    let is_giant = total_size > self.max_retained_window_entry_bytes();
                    let admission = if is_giant {
                        self.giant_cooldown.record_giant_drop();
                        self.window
                            .take()
                            .map(PrefetchWindow::into_frontier_admission)
                    } else {
                        None
                    };
                    if self.verified.is_some() {
                        if is_giant {
                            drop(prefix);
                            tracing::debug!(position, shard = %self.tailer.shard_id, "WAL replay entered serial giant-entry cooldown");
                            let result = self
                                .read_point_entry(position)
                                .await
                                .map(|entry| entry.map(|(entry, _)| entry));
                            return self.keep_frontier_admission(result, admission);
                        }
                        // A bounded tail and decode get the frontier's workspace.
                        if let Some(window) = self.window.as_mut() {
                            window.discard_followers();
                        }
                    }
                    let tail_fut = read_oversized_tail(
                        self.tailer,
                        position,
                        self.max_entry_bytes,
                        total_size,
                        &etag,
                    );
                    let outcome = if let Some(window) = self.window.as_mut() {
                        drive_with_window(window, tail_fut).await
                    } else {
                        tail_fut.await
                    };
                    match outcome {
                        TailOutcome::Read(Ok(tail)) => {
                            let result = self
                                .decode_prefetched_entry(position, prefix, Some(tail))
                                .inspect_err(|_| self.disable_prefetch());
                            return self.keep_frontier_admission(result, admission);
                        }
                        TailOutcome::Read(Err(error)) => {
                            self.disable_prefetch();
                            return Err(error);
                        }
                        TailOutcome::Defer => {
                            drop(prefix);
                            return self.read_serial_after_prefetch(position, admission).await;
                        }
                    }
                }
                PrefetchedEntry::Error(error) => {
                    self.disable_prefetch();
                    return Err(error);
                }
                PrefetchedEntry::Defer => {
                    // Metadata/range misses and non-206 responses only guide speculation.
                    // The point read below decides whether the ordered WAL has ended.
                    return self.read_serial_after_prefetch(position, None).await;
                }
            }
        }

        self.read_point_entry(position)
            .await
            .map(|entry| entry.map(|(entry, _)| entry))
    }
}

async fn drive_with_window<F, T>(window: &mut PrefetchWindow<'_>, future: F) -> T
where
    F: Future<Output = T>,
{
    let mut future = std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        window.poll_pending(cx);
        future.as_mut().poll(cx)
    })
    .await
}

fn can_prefetch(tailer: &WalTailer, verified: Option<&VerifiedReplayPrefetch>) -> bool {
    let store = &tailer.storage;
    // The lazy listing is only available for a current native S3 Standard
    // backend. Check that capability without polling the stream. A wrapper
    // can preserve native pagination while implementing its own HEAD/GET.
    let eligible = match verified {
        Some(config) => {
            config.prefix_bytes() >= MIN_BUDGETED_PREFIX_BYTES
                && config.backend.ptr_eq(&store.backend_identity())
        }
        None => Arc::ptr_eq(store, &store.for_external_blobs()),
    };
    eligible
        && store
            .try_list_with_first_page_limit(tailer.wal_dir.clone(), NonZeroUsize::MIN)
            .is_some()
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum IpcMemory {
    Bounded,
    Compatibility,
}

/// One parsed Arrow IPC stream frame in a contiguous byte slice.
pub(super) enum IpcFrame<'a> {
    EndOfStream {
        next_offset: usize,
    },
    Message {
        metadata_len: usize,
        message: arrow_ipc::Message<'a>,
        body: &'a [u8],
        next_offset: usize,
    },
}

/// Parse a single Arrow IPC stream message starting at `offset` in `bytes`
/// without copying metadata or body bytes. Returns `None` on truncated or
/// malformed FlatBuffers framing.
pub(super) fn read_ipc_message_at<'a>(bytes: &'a [u8], offset: usize) -> Option<IpcFrame<'a>> {
    let mut pos = offset;
    let word: [u8; 4] = bytes.get(pos..pos.checked_add(4)?)?.try_into().ok()?;
    pos += 4;
    let mut metadata_len = u32::from_le_bytes(word) as usize;
    if metadata_len == u32::MAX as usize {
        let word: [u8; 4] = bytes.get(pos..pos.checked_add(4)?)?.try_into().ok()?;
        pos += 4;
        metadata_len = u32::from_le_bytes(word) as usize;
    }
    if metadata_len == 0 {
        return Some(IpcFrame::EndOfStream { next_offset: pos });
    }
    let meta_end = pos.checked_add(metadata_len)?;
    let metadata = bytes.get(pos..meta_end)?;
    let message = arrow_ipc::root_as_message(metadata).ok()?;
    let body_len = usize::try_from(message.bodyLength()).ok()?;
    let body_end = meta_end.checked_add(body_len)?;
    let body = bytes.get(meta_end..body_end)?;
    Some(IpcFrame::Message {
        metadata_len,
        message,
        body,
        next_offset: body_end,
    })
}

pub(super) fn check_ipc(
    shard_id: Uuid,
    position: u64,
    reader: impl Read,
    len: usize,
    frontier_bytes: usize,
) -> Result<IpcMemory> {
    classify_ipc(reader, len, frontier_bytes).ok_or_else(|| {
        Error::io(format!(
            "WAL entry at position {position} for shard {shard_id} has invalid IPC framing"
        ))
    })
}

// Check the entire framing before handing the bytes to Arrow. Compressed and
// dictionary batches use the compatibility path because decoding or appending a
// dictionary delta can allocate beyond the encoded length.
fn classify_ipc(
    mut reader: impl Read,
    mut remaining: usize,
    frontier_bytes: usize,
) -> Option<IpcMemory> {
    fn read_length(reader: &mut impl Read, remaining: &mut usize) -> Option<usize> {
        let mut word = [0; 4];
        *remaining = remaining.checked_sub(word.len())?;
        reader.read_exact(&mut word).ok()?;
        Some(u32::from_le_bytes(word) as usize)
    }

    let mut metadata = Vec::new();
    let mut logical_bytes = remaining;
    let mut memory = IpcMemory::Bounded;
    let mut saw_schema = false;
    while remaining > 0 {
        let mut metadata_len = read_length(&mut reader, &mut remaining)?;
        if metadata_len == u32::MAX as usize {
            metadata_len = read_length(&mut reader, &mut remaining)?;
        }
        if metadata_len == 0 {
            return (saw_schema && remaining == 0).then_some(memory);
        }
        let after_metadata = remaining.checked_sub(metadata_len)?;
        metadata.resize(metadata_len, 0);
        reader.read_exact(&mut metadata).ok()?;
        let message = arrow_ipc::root_as_message(&metadata).ok()?;
        let body_len = usize::try_from(message.bodyLength()).ok()?;
        let after_body = after_metadata.checked_sub(body_len)?;
        let batch = if let Some(dictionary) = message.header_as_dictionary_batch() {
            memory = IpcMemory::Compatibility;
            Some(dictionary.data()?)
        } else {
            message.header_as_record_batch()
        };
        if let Some(batch) = batch {
            if !saw_schema
                || batch.buffers().is_some_and(|buffers| {
                    buffers.iter().any(|buffer| {
                        let (Ok(start), Ok(len)) = (
                            usize::try_from(buffer.offset()),
                            usize::try_from(buffer.length()),
                        ) else {
                            return true;
                        };
                        start.checked_add(len).is_none_or(|end| end > body_len)
                    })
                })
            {
                return None;
            }
            if batch.compression().is_some() {
                memory = IpcMemory::Compatibility;
            }
            // Limit logical expansion as well as raw buffer lengths. Compact
            // null, dictionary and run-end encodings can have many more
            // logical values than their encoded body length suggests.
            if let Some(nodes) = batch.nodes() {
                for node in nodes {
                    let len = usize::try_from(node.length()).ok()?;
                    logical_bytes = logical_bytes
                        .saturating_add(len.saturating_mul(std::mem::size_of::<u64>()));
                }
            }
            if logical_bytes > frontier_bytes {
                memory = IpcMemory::Compatibility;
            }
        } else if !saw_schema && message.header_as_schema().is_some() && body_len == 0 {
            saw_schema = true;
        } else {
            return None;
        }
        if !matches!(
            std::io::copy(&mut (&mut reader).take(body_len as u64), &mut std::io::sink()),
            Ok(n) if n == body_len as u64
        ) {
            return None;
        }
        remaining = after_body;
    }
    saw_schema.then_some(memory)
}

async fn prefetch_entry(
    tailer: &WalTailer,
    position: u64,
    max_entry_bytes: u64,
    used_prefetch: &AtomicBool,
) -> PrefetchedEntry {
    let store = &tailer.storage;
    let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
    let options = GetOptions {
        range: Some(0..max_entry_bytes),
        ..Default::default()
    };
    used_prefetch.store(true, Ordering::Relaxed);
    let Ok((metadata, range, body)) = store.read_snapshot_stream(&path, options).await else {
        return PrefetchedEntry::Defer;
    };
    let size = metadata.size;
    let Some(etag) = metadata
        .e_tag
        .filter(|etag| strong_etag(etag) && !etag.contains(','))
    else {
        return PrefetchedEntry::Defer;
    };
    let expected_end = size.min(max_entry_bytes);
    let Ok(expected_len) = usize::try_from(expected_end) else {
        return PrefetchedEntry::Defer;
    };
    if metadata.location != path || size == 0 || range != (0..expected_end) {
        return PrefetchedEntry::Defer;
    }

    let result = collect_entry(body, expected_len, &path, tailer.shard_id).await;
    if result.is_ok() {
        tracing::trace!(position, bytes = expected_len, shard = %tailer.shard_id, "WAL replay prefix received");
    }
    match result {
        Ok(bytes) if size <= max_entry_bytes => PrefetchedEntry::Complete(bytes),
        Ok(prefix) => PrefetchedEntry::Oversized {
            prefix,
            total_size: size,
            etag,
        },
        Err(error) => PrefetchedEntry::Error(error),
    }
}

async fn read_oversized_tail(
    tailer: &WalTailer,
    position: u64,
    prefix_end: u64,
    total_size: u64,
    etag: &str,
) -> TailOutcome {
    let tail_len = total_size.saturating_sub(prefix_end);
    let Ok(tail_len_usize) = usize::try_from(tail_len) else {
        return TailOutcome::Defer;
    };
    if tail_len_usize == 0 {
        return TailOutcome::Defer;
    }

    let store = &tailer.storage;
    let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
    let options = GetOptions {
        if_match: Some(etag.to_string()),
        range: Some(prefix_end..total_size),
        ..Default::default()
    };
    let Ok((metadata, range, body)) = store.read_snapshot_stream(&path, options).await else {
        return TailOutcome::Defer;
    };
    if metadata.location != path
        || metadata.e_tag.as_deref() != Some(etag)
        || metadata.size != total_size
        || range != (prefix_end..total_size)
    {
        return TailOutcome::Defer;
    }

    TailOutcome::Read(collect_entry(body, tail_len_usize, &path, tailer.shard_id).await)
}

async fn collect_entry(
    mut body: ByteStream,
    len: usize,
    path: &Path,
    shard_id: Uuid,
) -> Result<Bytes> {
    let mut bytes = Vec::with_capacity(len);
    while let Some(chunk) = body.next().await {
        match chunk {
            Ok(chunk) if chunk.len() <= len - bytes.len() => bytes.extend_from_slice(&chunk),
            Ok(_) => {
                return Err(Error::io(format!(
                    "WAL entry at {path} exceeded its declared size of {len} bytes"
                )));
            }
            Err(error) => {
                return Err(Error::io(format!(
                    "failed to read WAL entry bytes at {path} for shard {shard_id}: {error}"
                )));
            }
        }
    }
    if bytes.len() != len {
        return Err(Error::io(format!(
            "WAL entry at {path} ended after {} of {len} bytes",
            bytes.len()
        )));
    }
    Ok(Bytes::from(bytes))
}

#[cfg(test)]
mod tests;
