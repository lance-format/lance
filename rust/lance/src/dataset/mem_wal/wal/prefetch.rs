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
use lance_io::object_store::strong_etag;
use lance_io::traits::ByteStream;
use object_store::GetOptions;
use object_store::path::Path;
use tokio::sync::{Semaphore, SemaphorePermit};
use uuid::Uuid;

use super::{WalReadEntry, WalTailer, wal_entry_filename};

const PREFETCH_WIDTH: usize = 4;
const MAX_ENTRY_BYTES: u64 = 16 * 1024 * 1024;

// Across all opens, admit one window. Each slot retains at most one prefix
// (16 MiB). Bounded oversized entries (<= 64 MiB) fetch their ETag-pinned tail
// while driving the remaining <= 3 prefix slots; giant entries (> 64 MiB) drop
// the window first to bound peak memory and enter exponential cooldown.
static PREFETCH_SLOTS: Semaphore = Semaphore::const_new(PREFETCH_WIDTH);

enum PrefetchedEntry {
    Complete {
        bytes: Bytes,
        last_modified_millis: i64,
    },
    Oversized {
        prefix: Bytes,
        total_size: u64,
        etag: String,
        last_modified_millis: i64,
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
    _slots: SemaphorePermit<'static>,
}

impl<'a> PrefetchWindow<'a> {
    fn open(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        max_entry_bytes: u64,
        used_prefetch: &'a AtomicBool,
    ) -> Option<Self> {
        let end = fence_position
            .filter(|&end| end.saturating_sub(start) >= PREFETCH_WIDTH as u64)
            .filter(|_| can_prefetch(tailer))?;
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
            _slots: slots,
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
    giant_cooldown: GiantCooldown,
}

impl<'a> WalReplayReader<'a> {
    pub(in crate::dataset::mem_wal) fn new(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
    ) -> Self {
        Self::with_max_entry_bytes(
            tailer,
            start,
            fence_position,
            used_prefetch,
            MAX_ENTRY_BYTES,
        )
    }

    fn with_max_entry_bytes(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
        max_entry_bytes: u64,
    ) -> Self {
        let window = PrefetchWindow::open(
            tailer,
            start,
            fence_position,
            max_entry_bytes,
            used_prefetch,
        );
        Self {
            tailer,
            fence_position,
            max_entry_bytes,
            used_prefetch,
            window,
            giant_cooldown: GiantCooldown::default(),
        }
    }

    fn max_retained_window_entry_bytes(&self) -> u64 {
        self.max_entry_bytes.saturating_mul(PREFETCH_WIDTH as u64)
    }

    fn disable_prefetch(&mut self) {
        self.window = None;
        self.giant_cooldown.disable();
    }

    pub(in crate::dataset::mem_wal) async fn read_entry(
        &mut self,
        position: u64,
    ) -> Result<Option<WalReadEntry>> {
        if self.window.is_none() && self.giant_cooldown.active {
            if self.giant_cooldown.ready_to_reopen() {
                if let Some(window) = PrefetchWindow::open(
                    self.tailer,
                    position,
                    self.fence_position,
                    self.max_entry_bytes,
                    self.used_prefetch,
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
                return match self.tailer.read_entry_with_size(position).await? {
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
                self.disable_prefetch();
                return self.tailer.read_entry(position).await;
            }
            let Some(prefetched) = window.next().await else {
                self.disable_prefetch();
                return self.tailer.read_entry(position).await;
            };
            match prefetched {
                PrefetchedEntry::Complete {
                    bytes,
                    last_modified_millis,
                } => {
                    return self
                        .tailer
                        .decode_entry(position, last_modified_millis, Cursor::new(bytes))
                        .map(Some)
                        .inspect_err(|_| self.disable_prefetch());
                }
                PrefetchedEntry::Oversized {
                    prefix,
                    total_size,
                    etag,
                    last_modified_millis,
                } => {
                    let is_giant = total_size > self.max_retained_window_entry_bytes();
                    if is_giant {
                        // Drop queued speculative prefixes before allocating a giant tail,
                        // then require a streak of non-giant entries before reopening.
                        self.window = None;
                        self.giant_cooldown.record_giant_drop();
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
                            return self
                                .tailer
                                .decode_entry(
                                    position,
                                    last_modified_millis,
                                    Cursor::new(prefix).chain(Cursor::new(tail)),
                                )
                                .map(Some)
                                .inspect_err(|_| self.disable_prefetch());
                        }
                        TailOutcome::Read(Err(error)) => {
                            self.disable_prefetch();
                            return Err(error);
                        }
                        TailOutcome::Defer => {
                            drop(prefix);
                            self.disable_prefetch();
                            return self.tailer.read_entry(position).await;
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
                    self.disable_prefetch();
                    return self.tailer.read_entry(position).await;
                }
            }
        }

        self.tailer.read_entry(position).await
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

fn can_prefetch(tailer: &WalTailer) -> bool {
    let store = &tailer.object_store;
    // Require native S3 Standard even when other backends support a bounded
    // first page. Check that capability without polling the stream. A wrapper
    // can preserve native pagination while implementing its own HEAD/GET.
    store.scheme() == "s3"
        && Arc::ptr_eq(store, &store.for_external_blobs())
        && store
            .try_read_dir_all_with_first_page_limit(tailer.wal_dir.clone(), NonZeroUsize::MIN)
            .is_some()
}

async fn prefetch_entry(
    tailer: &WalTailer,
    position: u64,
    max_entry_bytes: u64,
    used_prefetch: &AtomicBool,
) -> PrefetchedEntry {
    let store = &tailer.object_store;
    let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
    let options = GetOptions::new().with_range(Some(0..max_entry_bytes));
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

    let last_modified_millis = metadata.last_modified.timestamp_millis();
    match collect_entry(body, expected_len, &path, tailer.shard_id).await {
        Ok(bytes) if size <= max_entry_bytes => PrefetchedEntry::Complete {
            bytes,
            last_modified_millis,
        },
        Ok(prefix) => PrefetchedEntry::Oversized {
            prefix,
            total_size: size,
            etag,
            last_modified_millis,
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

    let store = &tailer.object_store;
    let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
    let options = GetOptions::new()
        .with_if_match(Some(etag.to_string()))
        .with_range(Some(prefix_end..total_size));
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
