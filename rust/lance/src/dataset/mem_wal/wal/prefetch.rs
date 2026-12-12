// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded, ordered WAL reads during a shard writer's startup.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::Bytes;
use futures::stream::{self, BoxStream, StreamExt};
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

// Across all opens, admit one window. Each slot can retain a complete entry
// (16 MiB) and receive one chunk (at most another 16 MiB). Decoding and
// oversized reads stay serial, and neither is part of the prefetch budget.
static PREFETCH_SLOTS: Semaphore = Semaphore::const_new(PREFETCH_WIDTH);

enum PrefetchedEntry {
    Read(Result<Bytes>),
    Defer,
}

struct PrefetchWindow<'a> {
    reads: BoxStream<'a, PrefetchedEntry>,
    _slots: SemaphorePermit<'static>,
}

pub(in crate::dataset::mem_wal) struct WalReplayReader<'a> {
    tailer: &'a WalTailer,
    window: Option<PrefetchWindow<'a>>,
}

impl<'a> WalReplayReader<'a> {
    pub(in crate::dataset::mem_wal) fn new(
        tailer: &'a WalTailer,
        start: u64,
        fence_position: Option<u64>,
        used_prefetch: &'a AtomicBool,
    ) -> Self {
        let window = fence_position
            .filter(|&end| end.saturating_sub(start) >= PREFETCH_WIDTH as u64)
            .filter(|_| can_prefetch(tailer))
            .and_then(|end| {
                let slots = PREFETCH_SLOTS
                    .try_acquire_many(PREFETCH_WIDTH as u32)
                    .ok()?;
                let reads = stream::iter(start..end)
                    .map(move |position| prefetch_entry(tailer, position, used_prefetch))
                    .buffered(PREFETCH_WIDTH)
                    .boxed();
                Some(PrefetchWindow {
                    reads,
                    _slots: slots,
                })
            });
        Self { tailer, window }
    }

    pub(in crate::dataset::mem_wal) async fn read_entry(
        &mut self,
        position: u64,
    ) -> Result<Option<WalReadEntry>> {
        if let Some(window) = &mut self.window
            && let Some(PrefetchedEntry::Read(bytes)) = window.reads.next().await
        {
            return self.tailer.decode_entry(position, bytes?).map(Some);
        }

        // Metadata misses and failed admission only guide speculation. The
        // point read below decides whether the ordered WAL has ended. Drop any
        // queued or in-flight reads before making an unbounded-size point read.
        self.window = None;
        self.tailer.read_entry(position).await
    }
}

fn can_prefetch(tailer: &WalTailer) -> bool {
    let store = &tailer.object_store;
    // The lazy listing is only available for a current native S3 Standard
    // backend. Check that capability without polling the stream. A wrapper
    // can preserve native pagination while implementing its own HEAD/GET.
    Arc::ptr_eq(store, &store.for_external_blobs())
        && store
            .try_read_dir_all_with_first_page_limit(tailer.wal_dir.clone(), NonZeroUsize::MIN)
            .is_some()
}

async fn prefetch_entry(
    tailer: &WalTailer,
    position: u64,
    used_prefetch: &AtomicBool,
) -> PrefetchedEntry {
    let store = &tailer.object_store;
    let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
    let Ok(metadata) = store.stat(&path).await else {
        return PrefetchedEntry::Defer;
    };
    let size = metadata.size;
    let Some(etag) = metadata
        .e_tag
        .filter(|etag| strong_etag(etag) && !etag.contains(','))
    else {
        return PrefetchedEntry::Defer;
    };
    if metadata.location != path || size == 0 || size > MAX_ENTRY_BYTES {
        return PrefetchedEntry::Defer;
    }

    let options = GetOptions::new()
        .with_if_match(Some(etag.clone()))
        .with_range(Some(0..size));
    used_prefetch.store(true, Ordering::Relaxed);
    let Ok((metadata, range, body)) = store.read_snapshot_stream(&path, options).await else {
        return PrefetchedEntry::Defer;
    };
    if metadata.location != path
        || metadata.e_tag.as_ref() != Some(&etag)
        || metadata.size != size
        || range != (0..size)
    {
        return PrefetchedEntry::Defer;
    }

    PrefetchedEntry::Read(collect_entry(body, size as usize, &path, tailer.shard_id).await)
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
