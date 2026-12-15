// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-private byte-budget admission and bounded decompression for legacy V2.0 decoding.
//!
//! Legacy V2.0 files do not use structural mini-block / full-zip page decoders, so
//! `BatchDecodeStream` previously ignored `batch_size_bytes` and eagerly scheduled full
//! pages of binary/list/wide-fixed payloads across every column.
//!
//! When `batch_size_bytes` is configured on a V2.0 read, [`V20AdmissionController`]
//! coordinates a three-phase loop with `BatchDecodeStream::next_batch_task`:
//! 1. **Offsets-only phase**: ensure the active page of every column has loaded only its
//!    row offsets / validity / physical range metadata (zero payload I/O).
//! 2. **Aggregate admission phase**: sum exact decoded bytes across all columns for
//!    candidate row counts within the contiguous loaded-page prefix and binary-search
//!    the largest `safe_rows >= 1` within `batch_budget`.
//! 3. **Bounded payload phase**: fetch and (for Zstd) stream-decompress only the exact
//!    physical byte/item sub-ranges for `[rows_drained .. rows_drained + safe_rows)`.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use arrow_schema::DataType;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::{Error, Result};

use crate::EncodingsIo;
#[cfg(feature = "lz4")]
use crate::encodings::physical::block::{
    CompressionConfig, CompressionScheme, GeneralBufferCompressor,
};

/// Minimum and maximum compressed-chunk read size for streaming Zstd decompression.
const MIN_ZSTD_CHUNK_READ_BYTES: u64 = 64 * 1024;
const MAX_ZSTD_CHUNK_READ_BYTES: u64 = 1024 * 1024;
#[cfg(feature = "zstd")]
const ZSTD_SCRATCH_BYTES: usize = 256 * 1024;

/// Crate-private budget configuration propagated to V2.0 schedulers when
/// `batch_size_bytes` is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V20BudgetConfig {
    /// Target decoded bytes across all projected columns for one emitted batch.
    pub batch_budget: u64,
    /// Hard upper bound for transient decompression buffers (Zstd window + chunk +
    /// requested output, or LZ4 compressed + uncompressed page buffer + copied output).
    ///
    /// Set to `u64::MAX` for plain scans when no explicit operation memory-pool limit was
    /// provided, preserving full compatibility with large valid V2.0 compressed pages while
    /// still streaming bounded `batch_budget` outputs.
    pub pool_budget: u64,
    /// Maximum compressed input chunk read per `EncodingsIo::submit_request` call
    /// during streaming Zstd decompression (always `<= 1 MiB`).
    pub max_chunk_read_bytes: u64,
}

impl V20BudgetConfig {
    #[cfg(test)]
    pub(crate) fn from_batch_size_bytes(batch_size_bytes: u64) -> Self {
        Self::from_batch_and_pool(batch_size_bytes, None)
    }

    pub(crate) fn from_batch_and_pool(
        batch_size_bytes: u64,
        codec_pool_budget: Option<u64>,
    ) -> Self {
        let batch_budget = batch_size_bytes.max(1);
        let pool_budget = codec_pool_budget.map(|p| p.max(1)).unwrap_or(u64::MAX);
        let max_chunk_read_bytes =
            (pool_budget / 16).clamp(MIN_ZSTD_CHUNK_READ_BYTES, MAX_ZSTD_CHUNK_READ_BYTES);
        Self {
            batch_budget,
            pool_budget,
            max_chunk_read_bytes,
        }
    }
}

/// RAII guard tracking live deferred payload bytes in [`V20AdmissionController`].
///
/// Retains the shared atomic counter and codec waiter notifier directly (never a strong
/// reference to [`V20AdmissionController`]), so deferred page decoders never form an `Arc`
/// cycle AND always release their live byte charge even if the parent/child controller has
/// already been evicted or dropped before the decode task runs.
#[derive(Debug)]
pub struct LivePayloadGuard {
    live_payload_bytes: Option<Arc<AtomicU64>>,
    codec_notify: Option<Arc<tokio::sync::Notify>>,
    bytes: u64,
}

impl LivePayloadGuard {
    pub(crate) fn new(controller: &Weak<V20AdmissionController>, bytes: u64) -> Self {
        if bytes == 0 {
            return Self {
                live_payload_bytes: None,
                codec_notify: None,
                bytes: 0,
            };
        }
        if let Some(ctrl) = controller.upgrade() {
            ctrl.add_live_payload_bytes(bytes);
            Self {
                live_payload_bytes: Some(ctrl.live_payload_counter()),
                codec_notify: Some(ctrl.codec_pool().notify_handle()),
                bytes,
            }
        } else {
            Self {
                live_payload_bytes: None,
                codec_notify: None,
                bytes: 0,
            }
        }
    }
}

impl Drop for LivePayloadGuard {
    fn drop(&mut self) {
        if self.bytes > 0
            && let Some(counter) = &self.live_payload_bytes
        {
            counter.fetch_sub(self.bytes, Ordering::AcqRel);
            if let Some(notify) = &self.codec_notify {
                notify.notify_waiters();
            }
        }
    }
}

/// Weak handle to a page's optional [`Lz4DecodedCache`] slot so completed/evicted pages
/// immediately release their cached decompressed buffer without disturbing sibling pages.
pub type Lz4CacheHandle = Weak<tokio::sync::Mutex<Option<Lz4DecodedCache>>>;

/// Weak handle to a page's optional [`ZstdStreamCursor`] slot so completed/evicted pages
/// immediately release their retained Zstd decoder window & input chunk.
pub type ZstdCursorHandle = Weak<tokio::sync::Mutex<Option<ZstdStreamCursor>>>;

/// Clears every reachable [`Lz4DecodedCache`] in `handles` without blocking.
pub fn clear_lz4_caches(handles: &[Lz4CacheHandle]) {
    for weak in handles {
        if let Some(arc) = weak.upgrade()
            && let Ok(mut guard) = arc.try_lock()
        {
            *guard = None;
        }
    }
}

/// Clears every reachable [`ZstdStreamCursor`] in `handles` without blocking.
pub fn clear_zstd_cursors(handles: &[ZstdCursorHandle]) {
    for weak in handles {
        if let Some(arc) = weak.upgrade()
            && let Ok(mut guard) = arc.try_lock()
        {
            *guard = None;
        }
    }
}

/// Collection of weak handles to per-page decompression caches (LZ4 buffers & Zstd cursors).
#[derive(Clone, Default, Debug)]
pub struct V20PageCacheHandles {
    pub lz4: Vec<Lz4CacheHandle>,
    pub zstd: Vec<ZstdCursorHandle>,
}

impl V20PageCacheHandles {
    pub fn is_empty(&self) -> bool {
        self.lz4.is_empty() && self.zstd.is_empty()
    }

    pub fn extend(&mut self, other: &Self) {
        self.lz4.extend(other.lz4.iter().cloned());
        self.zstd.extend(other.zstd.iter().cloned());
    }

    pub fn clear_all(&self) {
        clear_lz4_caches(&self.lz4);
        clear_zstd_cursors(&self.zstd);
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        self.lz4
            .iter()
            .any(|w| other.lz4.iter().any(|k| Weak::ptr_eq(w, k)))
            || self
                .zstd
                .iter()
                .any(|w| other.zstd.iter().any(|k| Weak::ptr_eq(w, k)))
    }

    pub fn clear_except(&self, keep: &Self) {
        for weak in &self.lz4 {
            if !keep.lz4.iter().any(|k| Weak::ptr_eq(k, weak))
                && let Some(arc) = weak.upgrade()
                && let Ok(mut guard) = arc.try_lock()
            {
                *guard = None;
            }
        }
        for weak in &self.zstd {
            if !keep.zstd.iter().any(|k| Weak::ptr_eq(k, weak))
                && let Some(arc) = weak.upgrade()
                && let Ok(mut guard) = arc.try_lock()
            {
                *guard = None;
            }
        }
    }
}

/// RAII guard owning a page controller's [`V20PageCacheHandles`].
///
/// Releases all caches on drop/cancellation unless [`Self::release_except`] transferred
/// ownership of a shared physical page's cache to a successor sliding child window.
#[derive(Default, Debug)]
pub struct V20PageCacheGuard {
    handles: V20PageCacheHandles,
    suppress_drop: std::sync::atomic::AtomicBool,
}

impl V20PageCacheGuard {
    pub fn new(handles: V20PageCacheHandles) -> Self {
        Self {
            handles,
            suppress_drop: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    pub fn handles(&self) -> V20PageCacheHandles {
        self.handles.clone()
    }

    pub fn release_all(&self) {
        self.handles.clear_all();
    }

    pub fn release_except(&self, keep: &V20PageCacheHandles) {
        self.handles.clear_except(keep);
        if self.handles.overlaps(keep) {
            self.suppress_drop.store(true, Ordering::Release);
        }
    }
}

impl Drop for V20PageCacheGuard {
    fn drop(&mut self) {
        if !self.suppress_drop.load(Ordering::Acquire) {
            self.handles.clear_all();
        }
    }
}

/// Maximum number of overlapping child pages whose payloads are fetched/decompressed
/// simultaneously in `V20AdmissionController::load_payload_for_range` under an explicit
/// memory pool.
const MAX_CONCURRENT_V20_PAGE_LOADS: usize = 4;

/// Bounded sliding-window concurrency for uncapped plain scans (`pool_budget == u64::MAX`)
/// so multi-page remote scans overlap object-store RTTs while releasing each finished
/// page's decompression cache immediately on completion.
const MAX_CONCURRENT_V20_PLAIN_SCAN_PAGE_LOADS: usize = 24;

/// Bounded concurrency for Phase-1 child offset metadata reads across sparse pages.
const MAX_CONCURRENT_V20_OFFSET_LOADS: usize = 64;

/// Bounded decoded output prefetch budget for plain scans with tiny `batch_size_bytes`
/// (e.g. `4 KiB` on remote object storage) so sparse multi-page scans overlap S3 RTTs
/// across multiple rows while still emitting exact `batch_size_bytes`-bounded output batches.
const PLAIN_SCAN_PREFETCH_BYTES: u64 = 8 * 1024 * 1024;

/// Hard upper bound on speculative rows prefetched beyond `safe_rows` on uncapped plain scans,
/// independent of the caller's requested `batch_size`, so early stream cancellation never
/// triggers unbounded speculative page reads.
const PLAIN_SCAN_MAX_PREFETCH_ROWS: u64 = 256;

/// Cached decompressed LZ4 page buffer retained for multi-batch reuse when memory permits.
///
/// For plain scans (`pool_budget == u64::MAX`), the buffer is retained while its page is
/// actively being drained and released immediately upon reaching page EOF, page eviction,
/// or controller drop. Under an explicit operation pool, retention is gated by
/// `try_downgrade_to_retained` and registered for eviction under contention.
#[derive(Debug)]
pub struct Lz4DecodedCache {
    #[cfg(feature = "lz4")]
    uncompressed: Bytes,
    #[cfg(feature = "lz4")]
    bytes: u64,
    #[cfg(feature = "lz4")]
    retained_counter: Option<Arc<AtomicU64>>,
    #[cfg(feature = "lz4")]
    _retained_guard: Option<CodecMemoryGuard>,
}

#[cfg(feature = "lz4")]
impl Drop for Lz4DecodedCache {
    fn drop(&mut self) {
        if self.bytes > 0
            && let Some(counter) = &self.retained_counter
        {
            counter.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

/// Shared decompression memory pool enforcing a single aggregate `pool_budget` across all
/// concurrently decoding Zstd/LZ4 V2.0 columns (and any retained Zstd stream cursors or
/// cached LZ4 page buffers).
#[derive(Debug)]
pub struct V20CodecMemoryPool {
    pool_budget: u64,
    live_payload_bytes: Arc<AtomicU64>,
    used_codec_bytes: AtomicU64,
    peak_total_bytes: AtomicU64,
    retained_lz4_bytes: Arc<AtomicU64>,
    peak_retained_lz4_bytes: AtomicU64,
    notify: Arc<tokio::sync::Notify>,
    retained_cursors: Mutex<Vec<Weak<tokio::sync::Mutex<Option<ZstdStreamCursor>>>>>,
    retained_lz4_caches: Mutex<VecDeque<Lz4CacheHandle>>,
}

/// RAII reservation against [`V20CodecMemoryPool`].
#[derive(Debug)]
pub struct CodecMemoryGuard {
    pool: Arc<V20CodecMemoryPool>,
    bytes: u64,
}

impl Drop for CodecMemoryGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.pool
                .used_codec_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
            self.pool.notify.notify_waiters();
        }
    }
}

impl V20CodecMemoryPool {
    pub(crate) fn new(pool_budget: u64, live_payload_bytes: Arc<AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            pool_budget,
            live_payload_bytes,
            used_codec_bytes: AtomicU64::new(0),
            peak_total_bytes: AtomicU64::new(0),
            retained_lz4_bytes: Arc::new(AtomicU64::new(0)),
            peak_retained_lz4_bytes: AtomicU64::new(0),
            notify: Arc::new(tokio::sync::Notify::new()),
            retained_cursors: Mutex::new(Vec::new()),
            retained_lz4_caches: Mutex::new(VecDeque::new()),
        })
    }

    pub(crate) fn pool_budget(&self) -> u64 {
        self.pool_budget
    }

    pub(crate) fn notify_handle(&self) -> Arc<tokio::sync::Notify> {
        self.notify.clone()
    }

    fn record_peak_total(&self, total: u64) {
        let mut peak = self.peak_total_bytes.load(Ordering::Relaxed);
        while total > peak {
            match self.peak_total_bytes.compare_exchange_weak(
                peak,
                total,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn used_codec_bytes(&self) -> u64 {
        self.used_codec_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn peak_total_bytes(&self) -> u64 {
        self.peak_total_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn retained_lz4_bytes(&self) -> u64 {
        self.retained_lz4_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn peak_retained_lz4_bytes(&self) -> u64 {
        self.peak_retained_lz4_bytes.load(Ordering::Acquire)
    }

    #[cfg(feature = "lz4")]
    pub(crate) fn record_retained_lz4_bytes(&self, bytes: u64) -> Arc<AtomicU64> {
        let now = self.retained_lz4_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        let mut peak = self.peak_retained_lz4_bytes.load(Ordering::Relaxed);
        while now > peak {
            match self.peak_retained_lz4_bytes.compare_exchange_weak(
                peak,
                now,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
        self.retained_lz4_bytes.clone()
    }

    pub(crate) fn register_retained_cursor(
        &self,
        cursor: Weak<tokio::sync::Mutex<Option<ZstdStreamCursor>>>,
    ) {
        let mut list = self.retained_cursors.lock().unwrap();
        list.retain(|w| w.strong_count() > 0);
        if !list.iter().any(|w| Weak::ptr_eq(w, &cursor)) {
            list.push(cursor);
        }
    }

    #[cfg(feature = "lz4")]
    pub(crate) fn register_retained_lz4_cache(&self, cache: Lz4CacheHandle) {
        // Register for explicit-pool contention eviction (`evict_idle_cursors`).
        // Plain scans rely on exact per-page lifecycle release (`end_row >= self.num_rows`
        // in `load_payload_prefix`, `evict_drained_pages`, `clear`, and `Drop`) so every
        // active projected column keeps its current page cached without thrashing while
        // completed and sparse 1-row pages release immediately.
        let mut list = self.retained_lz4_caches.lock().unwrap();
        list.retain(|w| w.strong_count() > 0);
        if !list.iter().any(|w| Weak::ptr_eq(w, &cache)) {
            list.push_back(cache);
        }
    }

    fn try_reserve_with_cap(
        self: &Arc<Self>,
        bytes: u64,
        max_total: u64,
    ) -> Option<CodecMemoryGuard> {
        if bytes == 0 {
            return Some(CodecMemoryGuard {
                pool: self.clone(),
                bytes: 0,
            });
        }
        let mut cur = self.used_codec_bytes.load(Ordering::Acquire);
        loop {
            let live = self.live_payload_bytes.load(Ordering::Acquire);
            let total = live.saturating_add(cur).saturating_add(bytes);
            if total > max_total {
                return None;
            }
            match self.used_codec_bytes.compare_exchange_weak(
                cur,
                cur + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.record_peak_total(total);
                    return Some(CodecMemoryGuard {
                        pool: self.clone(),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Atomically resizes an existing reservation in place without any release gap.
    ///
    /// Returns `Err(guard)` if growing `guard` to `new_bytes` would exceed `pool_budget`
    /// even after evicting idle retained cursors; callers must then free their live codec
    /// state and drop `guard` before awaiting [`Self::reserve`].
    pub(crate) fn try_upgrade_reservation(
        self: &Arc<Self>,
        mut guard: CodecMemoryGuard,
        new_bytes: u64,
    ) -> std::result::Result<CodecMemoryGuard, CodecMemoryGuard> {
        if new_bytes <= guard.bytes {
            let release = guard.bytes - new_bytes;
            if release > 0 {
                self.used_codec_bytes.fetch_sub(release, Ordering::AcqRel);
                guard.bytes = new_bytes;
                self.notify.notify_waiters();
            }
            return Ok(guard);
        }
        let delta = new_bytes - guard.bytes;
        for attempt in 0..2 {
            let mut cur = self.used_codec_bytes.load(Ordering::Acquire);
            loop {
                let live = self.live_payload_bytes.load(Ordering::Acquire);
                let total = live.saturating_add(cur).saturating_add(delta);
                if total > self.pool_budget {
                    break;
                }
                match self.used_codec_bytes.compare_exchange_weak(
                    cur,
                    cur + delta,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        self.record_peak_total(total);
                        guard.bytes = new_bytes;
                        return Ok(guard);
                    }
                    Err(actual) => cur = actual,
                }
            }
            if attempt == 0 && self.evict_idle_cursors() > 0 {
                continue;
            }
            break;
        }
        Err(guard)
    }

    /// Atomically downgrades an active reservation to a retained-cursor reservation
    /// (capped at `pool_budget / 2`) without any unaccounted gap.
    ///
    /// Returns `Err(guard)` if retained headroom is unavailable; callers should drop the
    /// cursor BEFORE dropping `guard`.
    pub(crate) fn try_downgrade_to_retained(
        self: &Arc<Self>,
        mut guard: CodecMemoryGuard,
        retained_bytes: u64,
    ) -> std::result::Result<CodecMemoryGuard, CodecMemoryGuard> {
        let cap = (self.pool_budget / 2).max(1);
        let mut cur = self.used_codec_bytes.load(Ordering::Acquire);
        loop {
            let live = self.live_payload_bytes.load(Ordering::Acquire);
            let next_used = cur
                .saturating_sub(guard.bytes)
                .saturating_add(retained_bytes);
            if live.saturating_add(next_used) > cap {
                return Err(guard);
            }
            match self.used_codec_bytes.compare_exchange_weak(
                cur,
                next_used,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.record_peak_total(live.saturating_add(next_used));
                    let decreased = next_used < cur;
                    guard.bytes = retained_bytes;
                    if decreased {
                        self.notify.notify_waiters();
                    }
                    return Ok(guard);
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn evict_idle_cursors(&self) -> usize {
        let candidates: Vec<Arc<tokio::sync::Mutex<Option<ZstdStreamCursor>>>> = {
            let mut list = self.retained_cursors.lock().unwrap();
            let mut alive = Vec::new();
            list.retain(|w| {
                if let Some(arc) = w.upgrade() {
                    alive.push(arc);
                    true
                } else {
                    false
                }
            });
            alive
        };
        let mut evicted = 0usize;
        for arc in candidates {
            if let Ok(mut guard) = arc.try_lock()
                && guard.is_some()
            {
                *guard = None;
                evicted += 1;
            }
        }
        let lz4_candidates: Vec<Arc<tokio::sync::Mutex<Option<Lz4DecodedCache>>>> = {
            let mut list = self.retained_lz4_caches.lock().unwrap();
            let mut alive = Vec::new();
            list.retain(|w| {
                if let Some(arc) = w.upgrade() {
                    alive.push(arc);
                    true
                } else {
                    false
                }
            });
            alive
        };
        for arc in lz4_candidates {
            if let Ok(mut guard) = arc.try_lock()
                && guard.is_some()
            {
                *guard = None;
                evicted += 1;
            }
        }
        evicted
    }

    /// Reserves `bytes` from the shared decompression pool, evicting idle Zstd cursors and
    /// waiting for sibling concurrent column decodes to finish before proceeding.
    ///
    /// Callers MUST NOT hold another `CodecMemoryGuard` while awaiting this method, ensuring
    /// the wait graph is strictly acyclic (deadlock-free).
    pub(crate) async fn reserve(self: &Arc<Self>, bytes: u64) -> Result<CodecMemoryGuard> {
        if bytes > self.pool_budget {
            return Err(Error::not_supported(format!(
                "V2.0 compressed page requires {bytes} bytes which exceeds shared memory budget {} bytes",
                self.pool_budget
            )));
        }
        loop {
            let notified = self.notify.notified();
            if let Some(guard) = self.try_reserve_with_cap(bytes, self.pool_budget) {
                return Ok(guard);
            }
            if self.evict_idle_cursors() > 0
                && let Some(guard) = self.try_reserve_with_cap(bytes, self.pool_budget)
            {
                return Ok(guard);
            }
            let used = self.used_codec_bytes.load(Ordering::Acquire);
            let live = self.live_payload_bytes.load(Ordering::Acquire);
            if used == 0 && live.saturating_add(bytes) > self.pool_budget {
                return Err(Error::not_supported(format!(
                    "V2.0 compressed page requires {bytes} bytes with {live} live payload bytes, \
                     exceeding shared memory budget {} bytes",
                    self.pool_budget
                )));
            }
            notified.await;
        }
    }

    fn try_reserve_live_payload(self: &Arc<Self>, bytes: u64) -> Option<LivePayloadGuard> {
        if bytes == 0 {
            return Some(LivePayloadGuard {
                live_payload_bytes: None,
                codec_notify: None,
                bytes: 0,
            });
        }
        let mut cur = self.live_payload_bytes.load(Ordering::Acquire);
        loop {
            let used = self.used_codec_bytes.load(Ordering::Acquire);
            let total = used.saturating_add(cur).saturating_add(bytes);
            if total > self.pool_budget {
                return None;
            }
            match self.live_payload_bytes.compare_exchange_weak(
                cur,
                cur + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.record_peak_total(total);
                    return Some(LivePayloadGuard {
                        live_payload_bytes: Some(self.live_payload_bytes.clone()),
                        codec_notify: Some(self.notify.clone()),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Reserves `bytes` directly in `live_payload_bytes` against the shared pool BEFORE
    /// scheduling an eagerly-retained page payload (such as a V2.0 dictionary page).
    ///
    /// Unlike [`Self::reserve`], this guard does not occupy `used_codec_bytes`, so any
    /// nested compressed-buffer decompression inside `schedule_ranges` remains strictly
    /// acyclic (deadlock-free) while still accounting for the retained payload.
    pub(crate) async fn reserve_live_payload(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<LivePayloadGuard> {
        if bytes == 0 {
            return Ok(LivePayloadGuard {
                live_payload_bytes: None,
                codec_notify: None,
                bytes: 0,
            });
        }
        if bytes > self.pool_budget {
            return Err(Error::not_supported(format!(
                "V2.0 page requires {bytes} retained bytes which exceeds shared memory budget {} bytes",
                self.pool_budget
            )));
        }
        loop {
            let notified = self.notify.notified();
            if let Some(guard) = self.try_reserve_live_payload(bytes) {
                return Ok(guard);
            }
            if self.evict_idle_cursors() > 0
                && let Some(guard) = self.try_reserve_live_payload(bytes)
            {
                return Ok(guard);
            }
            let used = self.used_codec_bytes.load(Ordering::Acquire);
            let live = self.live_payload_bytes.load(Ordering::Acquire);
            if used == 0 && live.saturating_add(bytes) > self.pool_budget {
                return Err(Error::not_supported(format!(
                    "V2.0 page requires {bytes} retained bytes with {live} live payload bytes, \
                     exceeding shared memory budget {} bytes",
                    self.pool_budget
                )));
            }
            notified.await;
        }
    }
}

/// Per-page controller registered with [`V20AdmissionController`] for one leaf column page.
pub trait V20PageController: Send + Sync + std::fmt::Debug {
    /// Total logical rows covered by this scheduled page.
    fn num_rows(&self) -> u64;

    /// Static lower bound on retained bytes that Phase 1 must eagerly materialize for
    /// this page (non-zero for indivisible encodings such as V2.0 `Dictionary` pages).
    fn eager_retained_bytes(&self) -> u64 {
        0
    }

    /// Resolves the decoded retained byte requirement for eagerly-retained pages whose
    /// buffers are compressed (peeking only 4-byte LZ4 / 8..26-byte Zstd headers).
    /// Defaults to [`Self::eager_retained_bytes`] with zero I/O.
    fn resolve_eager_retained_bytes(&self) -> BoxFuture<'_, Result<u64>> {
        std::future::ready(Ok(self.eager_retained_bytes())).boxed()
    }

    /// Phase 1: load only offsets / metadata needed to size rows starting at `rows_to_skip`
    /// covering at least `min_rows` rows (zero payload I/O). Controllers use `rows_to_skip`
    /// to slide bounded metadata windows instead of loading whole-page offsets up front.
    fn ensure_offsets_loaded(&self, rows_to_skip: u64, min_rows: u64) -> BoxFuture<'_, Result<()>>;

    /// If a payload chunk is already loaded covering `rows_to_skip`, returns the
    /// number of remaining rows in that chunk so the caller drains it cleanly before
    /// scheduling a new chunk.
    fn loaded_chunk_rows_from(&self, _rows_to_skip: u64) -> Option<u64> {
        None
    }

    /// Returns `true` when this page currently holds a loaded payload chunk covering
    /// `rows_to_skip` (distinct from metadata-only lookahead).
    fn has_loaded_chunk_at(&self, _rows_to_skip: u64) -> bool {
        false
    }

    /// Number of contiguous rows starting at `rows_to_skip` whose offset/size metadata
    /// is currently loaded and safe to query via [`Self::prefix_decoded_bytes`].
    /// Returns `0` when metadata for `rows_to_skip` has not been loaded yet.
    fn loaded_metadata_rows_from(&self, rows_to_skip: u64) -> u64 {
        self.num_rows().saturating_sub(rows_to_skip)
    }

    /// Phase 2: exact (or safe upper-bound) decoded bytes for rows
    /// `[rows_to_skip .. rows_to_skip + num_rows)`.
    fn prefix_decoded_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<u64>;

    /// Phase 3: load only the physical payload ranges needed for
    /// `[rows_to_skip .. rows_to_skip + num_rows)`.
    fn load_payload_prefix(&self, rows_to_skip: u64, num_rows: u64) -> BoxFuture<'_, Result<()>>;

    /// Returns weak handles to any per-page decompression caches (LZ4 buffers & Zstd cursors).
    fn page_cache_handles(&self) -> V20PageCacheHandles {
        V20PageCacheHandles::default()
    }

    /// Releases any per-page transient decompression caches (LZ4 page buffers & Zstd cursors)
    /// once this page has been fully drained or evicted.
    fn release_page_caches(&self) {
        self.page_cache_handles().clear_all();
    }

    /// Releases per-page decompression caches EXCEPT those still referenced by `keep`
    /// (used when a sliding `List` child window continues on the same physical page).
    fn release_page_caches_except(&self, keep: &V20PageCacheHandles) {
        self.page_cache_handles().clear_except(keep);
    }
}

#[derive(Debug)]
struct PageEntry {
    start_row: u64,
    end_row: u64,
    controller: Arc<dyn V20PageController>,
}

#[derive(Debug, Default)]
struct ColumnQueue {
    next_row: u64,
    pages: VecDeque<PageEntry>,
}

/// Coordinates cross-column offset-only admission and lazy payload loading for one
/// V2.0 `BatchDecodeStream`.
#[derive(Debug)]
pub struct V20AdmissionController {
    config: V20BudgetConfig,
    is_child_window: bool,
    columns: Mutex<BTreeMap<Vec<u32>, ColumnQueue>>,
    live_payload_bytes: Arc<AtomicU64>,
    peak_live_payload_bytes: AtomicU64,
    codec_pool: Arc<V20CodecMemoryPool>,
}

impl V20AdmissionController {
    pub(crate) fn new(config: V20BudgetConfig) -> Arc<Self> {
        let live_payload_bytes = Arc::new(AtomicU64::new(0));
        let codec_pool = V20CodecMemoryPool::new(config.pool_budget, live_payload_bytes.clone());
        Arc::new(Self {
            config,
            is_child_window: false,
            columns: Mutex::new(BTreeMap::new()),
            live_payload_bytes,
            peak_live_payload_bytes: AtomicU64::new(0),
            codec_pool,
        })
    }

    pub(crate) fn new_with_shared_pool(
        config: V20BudgetConfig,
        live_payload_bytes: Arc<AtomicU64>,
        codec_pool: Arc<V20CodecMemoryPool>,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            is_child_window: true,
            columns: Mutex::new(BTreeMap::new()),
            live_payload_bytes,
            peak_live_payload_bytes: AtomicU64::new(0),
            codec_pool,
        })
    }

    pub(crate) fn is_child_window(&self) -> bool {
        self.is_child_window
    }

    pub(crate) fn config(&self) -> V20BudgetConfig {
        self.config
    }

    pub(crate) fn live_payload_counter(&self) -> Arc<AtomicU64> {
        self.live_payload_bytes.clone()
    }

    pub(crate) fn codec_pool(&self) -> Arc<V20CodecMemoryPool> {
        self.codec_pool.clone()
    }

    /// Number of projected columns currently holding at least one un-evicted page.
    pub(crate) fn active_column_count(&self) -> usize {
        self.columns
            .lock()
            .unwrap()
            .values()
            .filter(|q| !q.pages.is_empty())
            .count()
            .max(1)
    }

    /// Removes all queued pages whose `end_row <= rows_drained` and releases their
    /// per-page decompression caches immediately.
    ///
    /// For sliding `List` child windows (`self.is_child_window`), the single trailing page
    /// (`front.end_row == queue.next_row`) is preserved so `clear_except` can hand off its
    /// warm LZ4/Zstd state if the next sliding window continues on the same physical page.
    pub(crate) fn evict_drained_pages(&self, rows_drained: u64) {
        let mut evicted = Vec::new();
        {
            let mut columns = self.columns.lock().unwrap();
            for queue in columns.values_mut() {
                while let Some(front) = queue.pages.front() {
                    if front.end_row <= rows_drained
                        && (!self.is_child_window || front.end_row < queue.next_row)
                    {
                        if let Some(page) = queue.pages.pop_front() {
                            evicted.push(page.controller);
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        for controller in evicted {
            controller.release_page_caches();
        }
    }

    /// Collects all per-page decompression cache handles across all queued pages.
    pub(crate) fn collect_all_cache_handles(&self) -> V20PageCacheHandles {
        let mut out = V20PageCacheHandles::default();
        let columns = self.columns.lock().unwrap();
        for queue in columns.values() {
            for page in &queue.pages {
                out.extend(&page.controller.page_cache_handles());
            }
        }
        out
    }

    /// Drops all queued page controllers and releases their per-page decompression caches
    /// immediately (called on EOF and stream drop).
    pub(crate) fn clear(&self) {
        let evicted: Vec<Arc<dyn V20PageController>> = {
            let mut columns = self.columns.lock().unwrap();
            let mut out = Vec::new();
            for (_, mut queue) in std::mem::take(&mut *columns) {
                for page in queue.pages.drain(..) {
                    out.push(page.controller);
                }
            }
            out
        };
        for controller in evicted {
            controller.release_page_caches();
        }
    }

    /// Drops all queued page controllers and releases every per-page decompression cache
    /// NOT still referenced by `keep` (preserving warm LZ4/Zstd state when a sliding
    /// `List` child window continues on the same physical page).
    pub(crate) fn clear_except(&self, keep: &V20PageCacheHandles) {
        let evicted: Vec<Arc<dyn V20PageController>> = {
            let mut columns = self.columns.lock().unwrap();
            let mut out = Vec::new();
            for (_, mut queue) in std::mem::take(&mut *columns) {
                for page in queue.pages.drain(..) {
                    out.push(page.controller);
                }
            }
            out
        };
        for controller in evicted {
            controller.release_page_caches_except(keep);
        }
    }

    /// Phase 1 helper for nested child controllers (e.g. `List<LargeBinary>`): loads
    /// offsets/metadata for pages overlapping `[start_row .. start_row + num_rows)` without
    /// loading payloads.
    pub(crate) async fn ensure_offsets_loaded_for_range(
        &self,
        start_row: u64,
        num_rows: u64,
    ) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let end_row = start_row + num_rows;
        let entries: Vec<(u64, u64, Arc<dyn V20PageController>)> = {
            let columns = self.columns.lock().unwrap();
            let mut out = Vec::new();
            for queue in columns.values() {
                for page in &queue.pages {
                    if page.end_row <= start_row || page.start_row >= end_row {
                        continue;
                    }
                    let ov_start = start_row.max(page.start_row);
                    let ov_end = end_row.min(page.end_row);
                    out.push((
                        ov_start - page.start_row,
                        ov_end - ov_start,
                        page.controller.clone(),
                    ));
                }
            }
            out
        };
        if self.config.pool_budget < u64::MAX {
            let retained_futs: Vec<BoxFuture<'_, Result<u64>>> = entries
                .iter()
                .map(|(_, _, c)| c.resolve_eager_retained_bytes())
                .collect();
            let retained_values = futures::future::try_join_all(retained_futs).await?;
            let retained_sum = retained_values
                .into_iter()
                .fold(0u64, |acc, b| acc.saturating_add(b));
            if retained_sum > self.config.pool_budget {
                return Err(Error::not_supported(format!(
                    "V2.0 child pages require {retained_sum} retained bytes, which exceeds memory pool budget {} bytes",
                    self.config.pool_budget
                )));
            }
        }
        let futs: Vec<BoxFuture<'static, Result<()>>> = entries
            .into_iter()
            .map(|(skip, len, controller)| {
                Box::pin(async move { controller.ensure_offsets_loaded(skip, len).await })
                    as BoxFuture<'static, Result<()>>
            })
            .collect();
        futures::stream::iter(futs)
            .buffer_unordered(MAX_CONCURRENT_V20_OFFSET_LOADS)
            .try_collect::<Vec<()>>()
            .await?;
        Ok(())
    }

    /// Sums exact decoded bytes across all registered columns for logical row range
    /// `[start_row .. start_row + num_rows)`, spanning multiple pages if needed.
    pub(crate) fn prefix_decoded_bytes_for_range(
        &self,
        start_row: u64,
        num_rows: u64,
    ) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        let end_row = start_row + num_rows;
        let entries: Vec<(u64, u64, Arc<dyn V20PageController>)> = {
            let columns = self.columns.lock().unwrap();
            let mut out = Vec::new();
            for queue in columns.values() {
                for page in &queue.pages {
                    if page.end_row <= start_row || page.start_row >= end_row {
                        continue;
                    }
                    let ov_start = start_row.max(page.start_row);
                    let ov_end = end_row.min(page.end_row);
                    out.push((
                        ov_start - page.start_row,
                        ov_end - ov_start,
                        page.controller.clone(),
                    ));
                }
            }
            out
        };
        let mut sum = 0u64;
        for (skip, len, controller) in entries {
            sum = sum.saturating_add(controller.prefix_decoded_bytes(skip, len)?);
        }
        Ok(sum)
    }

    /// Returns the number of contiguous logical rows starting at `start_row` whose
    /// offset/size metadata is currently loaded across every registered column, stopping
    /// at the first unloaded page or sliding-window boundary.
    pub(crate) fn loaded_metadata_rows_from(&self, start_row: u64) -> u64 {
        let columns = self.columns.lock().unwrap();
        if columns.is_empty() {
            return 0;
        }
        let mut min_loaded = u64::MAX;
        for queue in columns.values() {
            let mut cur = start_row;
            for page in &queue.pages {
                if page.end_row <= cur {
                    continue;
                }
                if page.start_row > cur {
                    break;
                }
                let rem = page
                    .controller
                    .loaded_metadata_rows_from(cur - page.start_row);
                if rem == 0 {
                    break;
                }
                let advance = rem.min(page.end_row - cur);
                cur = cur.saturating_add(advance);
                if cur < page.end_row {
                    break;
                }
            }
            min_loaded = min_loaded.min(cur.saturating_sub(start_row));
        }
        if min_loaded == u64::MAX {
            0
        } else {
            min_loaded
        }
    }

    /// Loads only the exact payload ranges overlapping `[start_row .. start_row + num_rows)`
    /// across all registered columns with bounded per-batch page concurrency.
    pub(crate) async fn load_payload_for_range(&self, start_row: u64, num_rows: u64) -> Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        // Release any earlier pages whose rows precede `start_row` immediately.
        self.evict_drained_pages(start_row);
        let end_row = start_row + num_rows;
        let entries: Vec<(u64, u64, bool, Arc<dyn V20PageController>)> = {
            let columns = self.columns.lock().unwrap();
            let mut out = Vec::new();
            for queue in columns.values() {
                for page in &queue.pages {
                    if page.end_row <= start_row || page.start_row >= end_row {
                        continue;
                    }
                    let ov_start = start_row.max(page.start_row);
                    let ov_end = end_row.min(page.end_row);
                    // Release immediately once a page's last selected row is fetched, EXCEPT
                    // for the single trailing page of a sliding `List` child window
                    // (`page.end_row == queue.next_row`), which may be continued by the next
                    // child window and is handled by `clear_except` on window slide.
                    let release_after = ov_end == page.end_row
                        && (!self.is_child_window || page.end_row < queue.next_row);
                    out.push((
                        ov_start - page.start_row,
                        ov_end - ov_start,
                        release_after,
                        page.controller.clone(),
                    ));
                }
            }
            out
        };
        let concurrency = if self.config.pool_budget == u64::MAX {
            MAX_CONCURRENT_V20_PLAIN_SCAN_PAGE_LOADS
        } else {
            MAX_CONCURRENT_V20_PAGE_LOADS
        };
        let futs: Vec<BoxFuture<'static, Result<()>>> = entries
            .into_iter()
            .map(|(skip, len, release_after, controller)| {
                Box::pin(async move {
                    controller.load_payload_prefix(skip, len).await?;
                    if release_after {
                        controller.release_page_caches();
                    }
                    Ok(())
                }) as BoxFuture<'static, Result<()>>
            })
            .collect();
        futures::stream::iter(futs)
            .buffer_unordered(concurrency)
            .try_collect::<Vec<()>>()
            .await?;
        Ok(())
    }

    pub(crate) fn register_page(&self, path: Vec<u32>, controller: Arc<dyn V20PageController>) {
        let num_rows = controller.num_rows();
        if num_rows == 0 {
            return;
        }
        let mut columns = self.columns.lock().unwrap();
        let queue = columns.entry(path).or_default();
        let start_row = queue.next_row;
        let end_row = start_row + num_rows;
        queue.next_row = end_row;
        queue.pages.push_back(PageEntry {
            start_row,
            end_row,
            controller,
        });
    }

    pub(crate) fn add_live_payload_bytes(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let now = self.live_payload_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.record_peak_live_payload(now);
    }

    fn record_peak_live_payload(&self, now: u64) {
        let mut peak = self.peak_live_payload_bytes.load(Ordering::Relaxed);
        while now > peak {
            match self.peak_live_payload_bytes.compare_exchange_weak(
                peak,
                now,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }

    pub(crate) async fn reserve_live_payload(&self, bytes: u64) -> Result<LivePayloadGuard> {
        let guard = self.codec_pool.reserve_live_payload(bytes).await?;
        let now = self.live_payload_bytes.load(Ordering::Acquire);
        self.record_peak_live_payload(now);
        Ok(guard)
    }

    #[cfg(test)]
    pub(crate) fn live_payload_bytes(&self) -> u64 {
        self.live_payload_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn peak_live_payload_bytes(&self) -> u64 {
        self.peak_live_payload_bytes.load(Ordering::Acquire)
    }

    /// Collects the active page covering `rows_drained` for every registered column
    /// and discards fully drained pages (releasing their per-page caches).
    fn active_pages(&self, rows_drained: u64) -> Vec<(u64, u64, Arc<dyn V20PageController>)> {
        let mut active = Vec::new();
        let mut evicted = Vec::new();
        {
            let mut columns = self.columns.lock().unwrap();
            active.reserve(columns.len());
            for queue in columns.values_mut() {
                while let Some(front) = queue.pages.front() {
                    if front.end_row <= rows_drained {
                        if let Some(page) = queue.pages.pop_front() {
                            evicted.push(page.controller);
                        }
                    } else {
                        break;
                    }
                }
                if let Some(front) = queue.pages.front()
                    && front.start_row <= rows_drained
                    && rows_drained < front.end_row
                {
                    active.push((front.start_row, front.end_row, front.controller.clone()));
                }
            }
        }
        for controller in evicted {
            controller.release_page_caches();
        }
        active
    }

    /// Runs Phase 1 (offsets-only), Phase 2 (aggregate binary search), and Phase 3
    /// (bounded payload loading) for the batch starting at `rows_drained`, returning
    /// the admitted row count `1..=max_rows`.
    pub(crate) async fn admit_and_load_batch(
        &self,
        rows_drained: u64,
        max_rows: u64,
    ) -> Result<u64> {
        if max_rows == 0 {
            return Ok(0);
        }

        let active = self.active_pages(rows_drained);
        if active.is_empty() {
            return Ok(max_rows);
        }

        // Pre-check aggregate eagerly-retained bytes across all active pages (e.g. multiple
        // projected V2.0 dictionary columns, including compressed dictionary buffers via
        // tiny header peeks) BEFORE submitting any Phase-1 payload I/O.
        let active_retained_sum = if self.config.pool_budget < u64::MAX {
            let retained_futs: Vec<BoxFuture<'_, Result<u64>>> = active
                .iter()
                .map(|(_, _, c)| c.resolve_eager_retained_bytes())
                .collect();
            let retained_values = futures::future::try_join_all(retained_futs).await?;
            let sum = retained_values
                .into_iter()
                .fold(0u64, |acc, b| acc.saturating_add(b));
            if sum > self.config.pool_budget {
                return Err(Error::not_supported(format!(
                    "V2.0 active pages at offset {rows_drained} require {sum} retained \
                     bytes across projected columns, which exceeds memory pool budget {} bytes",
                    self.config.pool_budget
                )));
            }
            sum
        } else {
            0
        };

        // Phase 1: load offsets/metadata only for active column pages not already loaded.
        let mut offset_futs = Vec::new();
        for (start_row, _, controller) in &active {
            let skip = rows_drained - *start_row;
            if controller.loaded_metadata_rows_from(skip) == 0 {
                offset_futs.push(controller.ensure_offsets_loaded(skip, 1));
            }
        }
        if !offset_futs.is_empty() {
            futures::future::try_join_all(offset_futs).await?;
        }

        // Phase 2: compute contiguous available rows within currently loaded front pages
        // (stopping at the earliest page boundary or partially-consumed chunk boundary).
        let mut available_rows = max_rows;
        for (start_row, end_row, controller) in &active {
            let skip = rows_drained - *start_row;
            let page_remaining = *end_row - rows_drained;
            available_rows = available_rows.min(page_remaining);
            if let Some(chunk_rows) = controller.loaded_chunk_rows_from(skip) {
                available_rows = available_rows.min(chunk_rows.max(1));
            }
        }
        if available_rows == 0 {
            return Ok(0);
        }

        let total_bytes_for = |num_rows: u64| -> Result<u64> {
            let mut sum = 0u64;
            for (start_row, _, controller) in &active {
                let skip = rows_drained - *start_row;
                let col_bytes = controller.prefix_decoded_bytes(skip, num_rows)?;
                sum = sum.saturating_add(col_bytes);
            }
            Ok(sum)
        };

        // Deduct eagerly-retained page payloads (e.g. active V2.0 dictionaries) from the
        // explicit pool budget before sizing variable/binary/fixed payload batches so mixed
        // dictionary + binary/fixed projections never exceed `pool_budget`.
        let remaining_pool_budget = if self.config.pool_budget < u64::MAX {
            self.config.pool_budget.saturating_sub(active_retained_sum)
        } else {
            u64::MAX
        };
        let budget = self.config.batch_budget.min(remaining_pool_budget);
        let avail_bytes = total_bytes_for(available_rows)?;
        let safe_rows = if avail_bytes <= budget {
            available_rows
        } else {
            let one_row_bytes = if available_rows == 1 {
                avail_bytes
            } else {
                total_bytes_for(1)?
            };
            if one_row_bytes > budget {
                // When an explicit operation pool limit is active and even a single
                // indivisible row plus active retained payloads exceeds that pool, fail
                // cleanly BEFORE scheduling any payload I/O. Otherwise preserve 1-row
                // forward progress.
                if self.config.pool_budget < u64::MAX
                    && one_row_bytes.saturating_add(active_retained_sum) > self.config.pool_budget
                {
                    return Err(Error::not_supported(format!(
                        "V2.0 single row at offset {rows_drained} requires ~{one_row_bytes} bytes \
                         plus {active_retained_sum} retained bytes, which exceeds memory pool \
                         budget {} bytes",
                        self.config.pool_budget
                    )));
                }
                1
            } else if available_rows == 1 {
                1
            } else {
                let mut lo = 1u64;
                let mut hi = available_rows;
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if total_bytes_for(mid)? <= budget {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            }
        };

        // Phase 3: lazily load the bounded payload prefix across all active pages.
        // For uncapped plain scans with tiny `batch_size_bytes` (`< PLAIN_SCAN_PREFETCH_BYTES`)
        // when at least one active column needs a payload load, prefetch a bounded multi-row
        // I/O chunk (`<= PLAIN_SCAN_PREFETCH_BYTES`, `<= PLAIN_SCAN_MAX_PREFETCH_ROWS` within
        // already-loaded metadata and any resident column chunk) so sparse multi-page remote
        // scans overlap object-store RTTs while still emitting exact `safe_rows` batches.
        let any_needs_load = active
            .iter()
            .any(|(start_row, _, c)| !c.has_loaded_chunk_at(rows_drained - *start_row));
        let mut load_rows = safe_rows;
        if self.config.pool_budget == u64::MAX
            && safe_rows < max_rows
            && budget < PLAIN_SCAN_PREFETCH_BYTES
            && any_needs_load
        {
            let mut max_prefetch = safe_rows.max(PLAIN_SCAN_MAX_PREFETCH_ROWS);
            for (start_row, end_row, controller) in &active {
                let skip = rows_drained - *start_row;
                let page_rem = *end_row - rows_drained;
                let meta_rem = controller.loaded_metadata_rows_from(skip);
                max_prefetch = max_prefetch.min(page_rem).min(meta_rem);
                if controller.has_loaded_chunk_at(skip)
                    && let Some(chunk_rem) = controller.loaded_chunk_rows_from(skip)
                {
                    max_prefetch = max_prefetch.min(chunk_rem.max(safe_rows));
                }
            }
            if max_prefetch > safe_rows {
                let prefetched = if total_bytes_for(max_prefetch)? <= PLAIN_SCAN_PREFETCH_BYTES {
                    max_prefetch
                } else {
                    let mut lo = safe_rows;
                    let mut hi = max_prefetch;
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if total_bytes_for(mid)? <= PLAIN_SCAN_PREFETCH_BYTES {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                load_rows = (prefetched / safe_rows) * safe_rows;
            }
        }

        let mut load_futs = Vec::new();
        for (start_row, _, controller) in &active {
            let skip = rows_drained - *start_row;
            if !controller.has_loaded_chunk_at(skip) {
                load_futs.push(controller.load_payload_prefix(skip, load_rows));
            }
        }
        if !load_futs.is_empty() {
            futures::future::try_join_all(load_futs).await?;
        }

        Ok(safe_rows)
    }
}

/// Eager fixed-width page controller that contributes its exact decoded byte cost
/// to Phase 2 without deferring small-page I/O.
#[derive(Debug)]
pub struct EagerFixedPageController {
    num_rows: u64,
    bytes_per_row: u64,
    page_caches: V20PageCacheGuard,
}

impl EagerFixedPageController {
    pub(crate) fn new(num_rows: u64, bytes_per_row: u64, page_caches: V20PageCacheHandles) -> Self {
        Self {
            num_rows,
            bytes_per_row,
            page_caches: V20PageCacheGuard::new(page_caches),
        }
    }
}

impl V20PageController for EagerFixedPageController {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn ensure_offsets_loaded(
        &self,
        _rows_to_skip: u64,
        _min_rows: u64,
    ) -> BoxFuture<'_, Result<()>> {
        Box::pin(std::future::ready(Ok(())))
    }

    fn prefix_decoded_bytes(&self, _rows_to_skip: u64, num_rows: u64) -> Result<u64> {
        Ok(num_rows
            .saturating_mul(self.bytes_per_row)
            .saturating_add(num_rows.div_ceil(8)))
    }

    fn load_payload_prefix(&self, _rows_to_skip: u64, _num_rows: u64) -> BoxFuture<'_, Result<()>> {
        Box::pin(std::future::ready(Ok(())))
    }

    fn page_cache_handles(&self) -> V20PageCacheHandles {
        self.page_caches.handles()
    }

    fn release_page_caches(&self) {
        self.page_caches.release_all();
    }

    fn release_page_caches_except(&self, keep: &V20PageCacheHandles) {
        self.page_caches.release_except(keep);
    }
}

/// Returns the fixed decoded byte width per row for types whose per-row size is
/// known strictly from the Arrow `DataType`, or `None` for variable-width types.
pub fn fixed_width_bytes_per_row(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Null => Some(0),
        DataType::Boolean => Some(1),
        DataType::Int8 | DataType::UInt8 => Some(1),
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => Some(2),
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(arrow_schema::IntervalUnit::YearMonth) => Some(4),
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(arrow_schema::IntervalUnit::DayTime) => Some(8),
        DataType::Decimal32(_, _) => Some(4),
        DataType::Decimal64(_, _) => Some(8),
        DataType::Decimal128(_, _)
        | DataType::Interval(arrow_schema::IntervalUnit::MonthDayNano) => Some(16),
        DataType::Decimal256(_, _) => Some(32),
        DataType::FixedSizeBinary(width) => u64::try_from(*width).ok(),
        DataType::FixedSizeList(field, len) => {
            let child = fixed_width_bytes_per_row(field.data_type())?;
            let count = u64::try_from(*len).ok()?;
            Some(
                child
                    .saturating_mul(count)
                    .saturating_add(count.div_ceil(8)),
            )
        }
        DataType::Struct(fields) => {
            let mut sum = 0u64;
            for f in fields {
                sum = sum.saturating_add(fixed_width_bytes_per_row(f.data_type())?);
            }
            Some(sum)
        }
        _ => None,
    }
}

/// Coalesce a slice of per-row physical `(start, end)` intervals into minimal sorted
/// non-empty `Range<u64>` requests while preserving exact physical coordinates.
pub fn coalesce_physical_ranges(per_row: &[(u64, u64)]) -> Vec<Range<u64>> {
    let mut coalesced: Vec<Range<u64>> = Vec::new();
    for &(start, end) in per_row {
        if start == end {
            continue;
        }
        if let Some(last) = coalesced.last_mut()
            && last.end == start
        {
            last.end = end;
        } else {
            coalesced.push(start..end);
        }
    }
    coalesced
}

/// Slice a sequence of logical row ranges (`ranges_in_page`) to extract the exact
/// sub-ranges corresponding to logical rows `[rows_to_skip .. rows_to_skip + num_rows)`.
pub fn slice_row_ranges(
    ranges: &[Range<u64>],
    mut rows_to_skip: u64,
    mut num_rows: u64,
) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    for r in ranges {
        if num_rows == 0 {
            break;
        }
        let len = r.end - r.start;
        if rows_to_skip >= len {
            rows_to_skip -= len;
            continue;
        }
        let take = (len - rows_to_skip).min(num_rows);
        let start = r.start + rows_to_skip;
        out.push(start..start + take);
        rows_to_skip = 0;
        num_rows -= take;
    }
    out
}

/// Peeks only the tiny compression header (4 bytes for LZ4, up to 26 bytes for Zstd)
/// to determine a lower bound on the uncompressed retained byte size of a compressed
/// V2.0 buffer without reading its payload.
pub async fn peek_compressed_uncompressed_bytes(
    io: &Arc<dyn EncodingsIo>,
    scheme: crate::encodings::physical::block::CompressionScheme,
    buffer_offset: u64,
    buffer_size: u64,
    top_level_row: u64,
) -> Result<u64> {
    use crate::encodings::physical::block::CompressionScheme;
    match scheme {
        CompressionScheme::Lz4 => {
            if buffer_size < 4 {
                return Ok(buffer_size);
            }
            let resp = io
                .submit_request(vec![buffer_offset..buffer_offset + 4], top_level_row)
                .await?;
            let Some(hdr) = resp.into_iter().next() else {
                return Ok(buffer_size);
            };
            if hdr.len() < 4 {
                return Ok(buffer_size);
            }
            let uncompressed = u64::from(u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
            Ok(uncompressed.max(buffer_size))
        }
        CompressionScheme::Zstd => {
            if buffer_size < 4 {
                return Ok(buffer_size);
            }
            let peek_len = buffer_size.min(26);
            let resp = io
                .submit_request(vec![buffer_offset..buffer_offset + peek_len], top_level_row)
                .await?;
            let Some(hdr) = resp.into_iter().next() else {
                return Ok(buffer_size);
            };
            if hdr.len() < 4 {
                return Ok(buffer_size);
            }
            let raw_magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            if raw_magic != 0xFD2F_B528 && hdr.len() >= 8 {
                let declared = u64::from_le_bytes(hdr[..8].try_into().unwrap());
                return Ok(declared.max(buffer_size));
            }
            #[cfg(feature = "zstd")]
            if raw_magic == 0xFD2F_B528
                && let Ok(window) = parse_zstd_frame_window_size(&hdr)
            {
                return Ok(window.max(buffer_size));
            }
            Ok(buffer_size)
        }
        _ => Ok(buffer_size),
    }
}

/// Matches `ZstdBufferCompressor::is_raw_stream_format` in `encodings/physical/block.rs`.
#[cfg(feature = "zstd")]
fn is_raw_zstd_stream_format(input_buf: &[u8]) -> bool {
    const ZSTD_MAGIC_NUMBER: u32 = 0xFD2F_B528;
    const FHD_UNUSED_BIT_MASK: u8 = 0b0001_0000;
    if input_buf.len() < 8 {
        return true;
    }
    let magic = u32::from_le_bytes([input_buf[0], input_buf[1], input_buf[2], input_buf[3]]);
    if magic == ZSTD_MAGIC_NUMBER {
        (input_buf[4] & FHD_UNUSED_BIT_MASK) == 0
    } else {
        false
    }
}

/// Parses the RFC 8878 §3.1.1.1 Zstandard frame header to determine the decoder's
/// required window size in bytes without decompressing the frame.
#[cfg(feature = "zstd")]
pub fn parse_zstd_frame_window_size(frame: &[u8]) -> Result<u64> {
    const ZSTD_MAGIC_NUMBER: u32 = 0xFD2F_B528;
    if frame.len() < 5 {
        return Err(Error::invalid_input(
            "Zstd frame header is truncated (fewer than 5 bytes)",
        ));
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic != ZSTD_MAGIC_NUMBER {
        return Err(Error::invalid_input(format!(
            "Unexpected Zstd frame magic: 0x{magic:08x}"
        )));
    }
    let fhd = frame[4];
    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0b0010_0000) != 0;
    let dict_id_len: usize = match fhd & 0b0000_0011 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => unreachable!(),
    };

    if !single_segment {
        if frame.len() < 6 {
            return Err(Error::invalid_input(
                "Zstd frame header missing Window_Descriptor byte",
            ));
        }
        let wd = frame[5];
        let exponent = u32::from(wd >> 3);
        let mantissa = u64::from(wd & 0b0000_0111);
        let window_log = 10 + exponent;
        if window_log > 41 {
            return Err(Error::invalid_input(format!(
                "Zstd frame windowLog {window_log} exceeds RFC 8878 maximum"
            )));
        }
        let window_base = 1u64 << window_log;
        let window_add = (window_base / 8).saturating_mul(mantissa);
        Ok(window_base.saturating_add(window_add))
    } else {
        let fcs_offset = 5 + dict_id_len;
        let fcs = match fcs_flag {
            0 => {
                if frame.len() < fcs_offset + 1 {
                    return Err(Error::invalid_input(
                        "Zstd single-segment frame header truncated before 1-byte FCS",
                    ));
                }
                u64::from(frame[fcs_offset])
            }
            1 => {
                if frame.len() < fcs_offset + 2 {
                    return Err(Error::invalid_input(
                        "Zstd single-segment frame header truncated before 2-byte FCS",
                    ));
                }
                u64::from(u16::from_le_bytes([
                    frame[fcs_offset],
                    frame[fcs_offset + 1],
                ])) + 256
            }
            2 => {
                if frame.len() < fcs_offset + 4 {
                    return Err(Error::invalid_input(
                        "Zstd single-segment frame header truncated before 4-byte FCS",
                    ));
                }
                u64::from(u32::from_le_bytes([
                    frame[fcs_offset],
                    frame[fcs_offset + 1],
                    frame[fcs_offset + 2],
                    frame[fcs_offset + 3],
                ]))
            }
            3 => {
                if frame.len() < fcs_offset + 8 {
                    return Err(Error::invalid_input(
                        "Zstd single-segment frame header truncated before 8-byte FCS",
                    ));
                }
                u64::from_le_bytes([
                    frame[fcs_offset],
                    frame[fcs_offset + 1],
                    frame[fcs_offset + 2],
                    frame[fcs_offset + 3],
                    frame[fcs_offset + 4],
                    frame[fcs_offset + 5],
                    frame[fcs_offset + 6],
                    frame[fcs_offset + 7],
                ])
            }
            _ => unreachable!(),
        };
        Ok(fcs)
    }
}

#[cfg(feature = "zstd")]
fn ceil_window_log(bytes: u64) -> u32 {
    if bytes <= 1024 {
        10
    } else {
        (64u32 - (bytes - 1).leading_zeros()).clamp(10, 31)
    }
}

/// Reusable forward-only Zstd streaming cursor for sequential V2.0 page batches.
///
/// Retains the validated `RawZstdDecoder` (whose window + chunk + batch output was already
/// checked against `pool_budget`), the current compressed input chunk (`<= 1 MiB`), and at
/// most one `64 KiB` unread scratch tail so sequential batches decode a compressed page in
/// `O(N)` single pass rather than re-decompressing from byte 0 on every batch.
#[cfg(feature = "zstd")]
pub struct ZstdStreamCursor {
    raw_decoder: zstd::stream::raw::Decoder<'static>,
    window_size: u64,
    declared_size: Option<u64>,
    chunk_size: u64,
    file_cursor: u64,
    file_end: u64,
    pending_in: Bytes,
    pending_in_pos: usize,
    uncompressed_pos: usize,
    pending_out: Vec<u8>,
    pending_out_pos: usize,
    needs_reinit: bool,
    retained_guard: Option<CodecMemoryGuard>,
}

#[cfg(not(feature = "zstd"))]
pub struct ZstdStreamCursor;

/// Streams compressed Zstd chunks (`<= budget.max_chunk_read_bytes`, always `<= 1 MiB`)
/// from `io`, verifies RFC 8878 frame window + chunk + requested output fits in
/// `budget.pool_budget`, and extracts only `range_offsets`, stopping as soon as
/// `max_range_end` is reached.
#[cfg(all(test, feature = "zstd"))]
pub async fn decompress_zstd_ranges_chunked(
    buffer_offset: u64,
    buffer_size: u64,
    range_offsets: &[Range<usize>],
    io: &Arc<dyn EncodingsIo>,
    top_level_row: u64,
    budget: V20BudgetConfig,
) -> Result<Vec<Bytes>> {
    let mut cursor = None;
    decompress_zstd_ranges_with_cursor(
        &mut cursor,
        buffer_offset,
        buffer_size,
        range_offsets,
        io,
        top_level_row,
        budget,
        None,
        None,
    )
    .await
}

/// Same as [`decompress_zstd_ranges_chunked`], reusing `cursor` across monotonically
/// advancing range requests so sequential V2.0 batches decode each Zstd page in `O(N)`
/// single pass (while transparently resetting on backward seeks), and charging all
/// active/retained codec memory against the shared `codec_pool` when provided.
#[cfg(feature = "zstd")]
#[allow(clippy::too_many_arguments)]
pub async fn decompress_zstd_ranges_with_cursor(
    cursor_slot: &mut Option<ZstdStreamCursor>,
    buffer_offset: u64,
    buffer_size: u64,
    range_offsets: &[Range<usize>],
    io: &Arc<dyn EncodingsIo>,
    top_level_row: u64,
    budget: V20BudgetConfig,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    cursor_weak: Option<Weak<tokio::sync::Mutex<Option<ZstdStreamCursor>>>>,
) -> Result<Vec<Bytes>> {
    use zstd::stream::raw::{Decoder as RawZstdDecoder, InBuffer, Operation, OutBuffer};

    if range_offsets.is_empty() {
        return Ok(Vec::new());
    }

    let min_range_start = range_offsets
        .iter()
        .filter(|r| r.end > r.start)
        .map(|r| r.start)
        .min()
        .unwrap_or(0);
    let max_range_end = range_offsets.iter().map(|r| r.end).max().unwrap_or(0);
    if max_range_end == 0 {
        return Ok(vec![Bytes::new(); range_offsets.len()]);
    }
    if buffer_size == 0 {
        return Err(Error::invalid_input(format!(
            "Zstd compressed page is empty, expected at least {max_range_end} uncompressed bytes"
        )));
    }

    let requested_output_bytes: u64 = range_offsets
        .iter()
        .map(|r| (r.end.saturating_sub(r.start)) as u64)
        .fold(0u64, u64::saturating_add);

    let effective_pool_budget = codec_pool
        .map(|p| p.pool_budget().min(budget.pool_budget))
        .unwrap_or(budget.pool_budget);
    // Clamp the input chunk size to `buffer_size` so small compressed pages are never
    // charged for an unused 64 KiB read buffer.
    let chunk_size = budget
        .max_chunk_read_bytes
        .clamp(MIN_ZSTD_CHUNK_READ_BYTES, MAX_ZSTD_CHUNK_READ_BYTES)
        .min(buffer_size);
    let file_end = buffer_offset + buffer_size;

    loop {
        // Reuse the open cursor only when this call advances monotonically from `uncompressed_pos`.
        let can_reuse = cursor_slot
            .as_ref()
            .is_some_and(|c| c.file_end == file_end && min_range_start >= c.uncompressed_pos);
        if !can_reuse {
            *cursor_slot = None;
        }

        let mut active_guard: Option<CodecMemoryGuard> = None;

        // If reusing a retained cursor, upgrade its existing reservation in place with zero
        // unaccounted gap; if the shared pool is contended, drop the cursor (freeing the
        // libzstd decoder and its window) BEFORE awaiting a fresh reservation.
        if let Some(c) = cursor_slot.as_mut() {
            let required_memory = c
                .window_size
                .saturating_add(c.chunk_size)
                .saturating_add(requested_output_bytes);
            if required_memory > effective_pool_budget {
                *cursor_slot = None;
                return Err(Error::not_supported(format!(
                    "V2.0 Zstd page requires {required_memory} bytes which exceeds \
                     memory budget {effective_pool_budget} bytes"
                )));
            }
            if let Some(pool) = codec_pool {
                match c
                    .retained_guard
                    .take()
                    .map(|held| pool.try_upgrade_reservation(held, required_memory))
                {
                    Some(Ok(upgraded)) => {
                        active_guard = Some(upgraded);
                    }
                    Some(Err(held)) => {
                        // Free the retained decoder + window before dropping `held` and
                        // falling through to the deadlock-free cold-open `pool.reserve`.
                        *cursor_slot = None;
                        drop(held);
                    }
                    None => {
                        *cursor_slot = None;
                    }
                }
            }
        }

        if cursor_slot.is_none() {
            // Chunk 0: bounded read <= max_chunk_read_bytes (<= 1 MiB, clamped to `buffer_size`).
            let first_end = (buffer_offset + chunk_size).min(file_end);
            let first_resp = io
                .submit_request(vec![buffer_offset..first_end], top_level_row)
                .await?;
            let chunk0 = first_resp.into_iter().next().ok_or_else(|| {
                Error::internal("Zstd chunked read returned empty response vector".to_string())
            })?;

            let (frame_start, declared_size) = if is_raw_zstd_stream_format(&chunk0) {
                (0usize, None)
            } else {
                if chunk0.len() < 8 {
                    return Err(Error::invalid_input(
                        "Zstd buffer is shorter than its 8-byte length prefix",
                    ));
                }
                let declared = u64::from_le_bytes(chunk0[..8].try_into().unwrap());
                (8usize, Some(declared))
            };

            let window_size = parse_zstd_frame_window_size(&chunk0[frame_start..])?;
            let required_memory = window_size
                .saturating_add(chunk_size)
                .saturating_add(requested_output_bytes);
            if required_memory > effective_pool_budget {
                return Err(Error::not_supported(format!(
                    "V2.0 Zstd page requires {required_memory} bytes (window={window_size}, \
                     chunk={chunk_size}, requested_output={requested_output_bytes}) which exceeds \
                     memory budget {effective_pool_budget} bytes"
                )));
            }
            if let Some(pool) = codec_pool {
                active_guard = Some(pool.reserve(required_memory).await?);
            }

            // Use ceil(log2(max_allowed_window)) so libzstd never rejects a valid non-power-of-two
            // frame window that fits within `effective_pool_budget`, while exact per-frame bounds
            // are enforced via `parse_zstd_frame_window_size` at every frame boundary.
            let mut raw_decoder = RawZstdDecoder::new().map_err(|err| {
                Error::internal(format!("Failed to initialize Zstd stream decoder: {err}"))
            })?;
            if effective_pool_budget < u64::MAX {
                let max_allowed_window = effective_pool_budget
                    .saturating_sub(chunk_size)
                    .saturating_sub(requested_output_bytes)
                    .max(window_size)
                    .max(1024);
                let _ = raw_decoder.set_parameter(zstd::zstd_safe::DParameter::WindowLogMax(
                    ceil_window_log(max_allowed_window),
                ));
            }

            *cursor_slot = Some(ZstdStreamCursor {
                raw_decoder,
                window_size,
                declared_size,
                chunk_size,
                file_cursor: first_end,
                file_end,
                pending_in: chunk0,
                pending_in_pos: frame_start,
                uncompressed_pos: 0,
                pending_out: Vec::new(),
                pending_out_pos: 0,
                needs_reinit: false,
                retained_guard: None,
            });
        }

        let cursor = cursor_slot.as_mut().unwrap();
        if let Some(declared) = cursor.declared_size
            && (max_range_end as u64) > declared
        {
            *cursor_slot = None;
            return Err(Error::invalid_input(format!(
                "Requested Zstd uncompressed offset {max_range_end} exceeds declared size {declared}"
            )));
        }

        // Pre-allocate exact output buffers for the requested ranges.
        let mut outputs: Vec<Vec<u8>> = range_offsets
            .iter()
            .map(|r| {
                let len = r.end.saturating_sub(r.start);
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|err| {
                    Error::not_supported(format!(
                        "Failed to reserve {len} output bytes for V2.0 Zstd range: {err}"
                    ))
                })?;
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;

        let copy_overlap = |chunk_start: usize, produced: &[u8], outputs: &mut [Vec<u8>]| {
            let chunk_end = chunk_start + produced.len();
            for (range, out) in range_offsets.iter().zip(outputs.iter_mut()) {
                if range.end <= chunk_start || range.start >= chunk_end {
                    continue;
                }
                let copy_start = range.start.max(chunk_start);
                let copy_end = range.end.min(chunk_end);
                out.extend_from_slice(&produced[copy_start - chunk_start..copy_end - chunk_start]);
            }
        };

        // First consume any buffered scratch tail from the previous batch call.
        if cursor.pending_out_pos < cursor.pending_out.len() {
            let avail = cursor.pending_out.len() - cursor.pending_out_pos;
            let need = max_range_end.saturating_sub(cursor.uncompressed_pos);
            let take = avail.min(need);
            if take > 0 {
                let slice =
                    &cursor.pending_out[cursor.pending_out_pos..cursor.pending_out_pos + take];
                copy_overlap(cursor.uncompressed_pos, slice, &mut outputs);
                cursor.uncompressed_pos += take;
                cursor.pending_out_pos += take;
            }
            if cursor.pending_out_pos >= cursor.pending_out.len() {
                cursor.pending_out.clear();
                cursor.pending_out_pos = 0;
            }
        }

        let mut scratch = vec![0u8; ZSTD_SCRATCH_BYTES];
        let mut retry_from_scratch = false;

        while cursor.uncompressed_pos < max_range_end {
            if cursor.pending_in_pos >= cursor.pending_in.len() {
                if cursor.file_cursor >= cursor.file_end {
                    break;
                }
                let next_end = (cursor.file_cursor + cursor.chunk_size).min(cursor.file_end);
                let resp = io
                    .submit_request(vec![cursor.file_cursor..next_end], top_level_row)
                    .await?;
                let chunk = resp.into_iter().next().ok_or_else(|| {
                    Error::internal("Zstd chunked read returned empty response vector".to_string())
                })?;
                cursor.file_cursor = next_end;
                cursor.pending_in = chunk;
                cursor.pending_in_pos = 0;
            }

            if cursor.needs_reinit {
                // Ensure at least 18 bytes of the next concatenated frame header are contiguous
                // so we parse and enforce its exact RFC 8878 window size before decoding.
                const MAX_ZSTD_FRAME_HEADER_BYTES: usize = 18;
                while cursor
                    .pending_in
                    .len()
                    .saturating_sub(cursor.pending_in_pos)
                    < MAX_ZSTD_FRAME_HEADER_BYTES
                    && cursor.file_cursor < cursor.file_end
                {
                    let next_end = (cursor.file_cursor + cursor.chunk_size).min(cursor.file_end);
                    let resp = io
                        .submit_request(vec![cursor.file_cursor..next_end], top_level_row)
                        .await?;
                    let chunk = resp.into_iter().next().ok_or_else(|| {
                        Error::internal(
                            "Zstd chunked read returned empty response vector".to_string(),
                        )
                    })?;
                    cursor.file_cursor = next_end;
                    let tail = &cursor.pending_in[cursor.pending_in_pos..];
                    let mut combined = Vec::with_capacity(tail.len() + chunk.len());
                    combined.extend_from_slice(tail);
                    combined.extend_from_slice(&chunk);
                    cursor.pending_in = Bytes::from(combined);
                    cursor.pending_in_pos = 0;
                }
                let next_window =
                    parse_zstd_frame_window_size(&cursor.pending_in[cursor.pending_in_pos..])?;
                let next_required = next_window
                    .saturating_add(cursor.chunk_size)
                    .saturating_add(requested_output_bytes);
                if next_required > effective_pool_budget {
                    *cursor_slot = None;
                    return Err(Error::not_supported(format!(
                        "V2.0 concatenated Zstd frame requires {next_required} bytes \
                         (window={next_window}, chunk={}, requested_output={requested_output_bytes}) \
                         which exceeds memory budget {effective_pool_budget} bytes",
                        chunk_size
                    )));
                }
                if next_window != cursor.window_size {
                    if let Some(pool) = codec_pool
                        && let Some(held) = active_guard.take()
                    {
                        match pool.try_upgrade_reservation(held, next_required) {
                            Ok(upgraded) => {
                                active_guard = Some(upgraded);
                                cursor.window_size = next_window;
                            }
                            Err(held) => {
                                // Contended while growing a concatenated-frame window: put
                                // `held` back and exit the `while` loop so the cursor,
                                // outputs, and reservation are freed in order before retrying.
                                active_guard = Some(held);
                                retry_from_scratch = true;
                                break;
                            }
                        }
                    } else {
                        cursor.window_size = next_window;
                    }
                }
                cursor
                    .raw_decoder
                    .reinit()
                    .map_err(|err| Error::internal(format!("Zstd decoder reinit error: {err}")))?;
                if effective_pool_budget < u64::MAX {
                    let max_allowed_window = effective_pool_budget
                        .saturating_sub(cursor.chunk_size)
                        .saturating_sub(requested_output_bytes)
                        .max(next_window)
                        .max(1024);
                    let _ = cursor.raw_decoder.set_parameter(
                        zstd::zstd_safe::DParameter::WindowLogMax(ceil_window_log(
                            max_allowed_window,
                        )),
                    );
                }
                cursor.needs_reinit = false;
            }

            let mut in_buf = InBuffer::around(&cursor.pending_in[cursor.pending_in_pos..]);
            let mut out_buf = OutBuffer::around(&mut scratch);
            let hint = cursor
                .raw_decoder
                .run(&mut in_buf, &mut out_buf)
                .map_err(|err| Error::internal(format!("Zstd streaming decode error: {err}")))?;
            let consumed = in_buf.pos();
            cursor.pending_in_pos += consumed;
            let written = out_buf.pos();
            if written > 0 {
                let produced = &scratch[..written];
                let need = max_range_end.saturating_sub(cursor.uncompressed_pos);
                if written <= need {
                    copy_overlap(cursor.uncompressed_pos, produced, &mut outputs);
                    cursor.uncompressed_pos += written;
                } else {
                    copy_overlap(cursor.uncompressed_pos, &produced[..need], &mut outputs);
                    cursor.uncompressed_pos += need;
                    cursor.pending_out.clear();
                    cursor.pending_out.extend_from_slice(&produced[need..]);
                    cursor.pending_out_pos = 0;
                }
            }
            if hint == 0 {
                cursor.needs_reinit = true;
                if cursor.pending_in_pos >= cursor.pending_in.len()
                    && cursor.file_cursor >= cursor.file_end
                {
                    break;
                }
            } else if consumed == 0
                && written == 0
                && cursor.pending_in_pos < cursor.pending_in.len()
            {
                break;
            }
        }

        if retry_from_scratch {
            *cursor_slot = None;
            drop(outputs);
            drop(active_guard);
            tokio::task::yield_now().await;
            continue;
        }

        if cursor.uncompressed_pos < max_range_end {
            let got = cursor.uncompressed_pos;
            *cursor_slot = None;
            return Err(Error::invalid_input(format!(
                "Zstd stream ended at {got} uncompressed bytes, needed {max_range_end}"
            )));
        }

        let at_eof = cursor
            .declared_size
            .is_some_and(|declared| cursor.uncompressed_pos as u64 >= declared)
            || (cursor.needs_reinit
                && cursor.pending_out.is_empty()
                && cursor.pending_in_pos >= cursor.pending_in.len()
                && cursor.file_cursor >= cursor.file_end);

        // Downgrade the active reservation atomically to a retained-cursor reservation, or
        // free the cursor BEFORE releasing `active_guard` so the libzstd window is never live
        // without an active pool charge.
        if at_eof {
            *cursor_slot = None;
            drop(active_guard);
        } else if let Some(pool) = codec_pool {
            let retained_bytes = cursor.window_size.saturating_add(cursor.chunk_size);
            match active_guard
                .take()
                .map(|held| pool.try_downgrade_to_retained(held, retained_bytes))
            {
                Some(Ok(retained)) => {
                    cursor.retained_guard = Some(retained);
                    if let Some(weak) = cursor_weak {
                        pool.register_retained_cursor(weak);
                    }
                }
                Some(Err(held)) => {
                    *cursor_slot = None;
                    drop(held);
                }
                None => {
                    *cursor_slot = None;
                }
            }
        } else {
            drop(active_guard);
        }

        return Ok(outputs.into_iter().map(Bytes::from).collect());
    }
}

#[cfg(all(test, not(feature = "zstd")))]
pub async fn decompress_zstd_ranges_chunked(
    _buffer_offset: u64,
    _buffer_size: u64,
    _range_offsets: &[Range<usize>],
    _io: &Arc<dyn EncodingsIo>,
    _top_level_row: u64,
    _budget: V20BudgetConfig,
) -> Result<Vec<Bytes>> {
    Err(Error::not_supported(
        "Zstd compression is not enabled in this build".to_string(),
    ))
}

#[cfg(not(feature = "zstd"))]
#[allow(clippy::too_many_arguments)]
pub async fn decompress_zstd_ranges_with_cursor(
    _cursor_slot: &mut Option<ZstdStreamCursor>,
    _buffer_offset: u64,
    _buffer_size: u64,
    _range_offsets: &[Range<usize>],
    _io: &Arc<dyn EncodingsIo>,
    _top_level_row: u64,
    _budget: V20BudgetConfig,
    _codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    _cursor_weak: Option<Weak<tokio::sync::Mutex<Option<ZstdStreamCursor>>>>,
) -> Result<Vec<Bytes>> {
    Err(Error::not_supported(
        "Zstd compression is not enabled in this build".to_string(),
    ))
}

/// Extracts `range_offsets` from a cached decompressed LZ4 page buffer.
///
/// Copies into independent compact `Bytes` buffers whenever the requested ranges cover
/// less than half of a non-trivial page (`> 32 KiB`), preventing sparse multi-page reads
/// (e.g. selecting one 4 KiB value from each of 80 × 8 MiB pages) or emitted Arrow
/// batches from pinning the underlying full-page allocation after cache eviction.
#[cfg(feature = "lz4")]
fn extract_lz4_ranges(uncompressed: &Bytes, range_offsets: &[Range<usize>]) -> Result<Vec<Bytes>> {
    let mut requested_bytes = 0usize;
    for range in range_offsets {
        if range.end > uncompressed.len() || range.start > range.end {
            return Err(Error::invalid_input(format!(
                "Requested LZ4 range {:?} out of bounds for {} uncompressed bytes",
                range,
                uncompressed.len()
            )));
        }
        requested_bytes = requested_bytes.saturating_add(range.end - range.start);
    }
    let compact_copy =
        uncompressed.len() > 32 * 1024 && requested_bytes.saturating_mul(2) < uncompressed.len();
    let mut out = Vec::with_capacity(range_offsets.len());
    for range in range_offsets {
        if compact_copy {
            out.push(Bytes::copy_from_slice(
                &uncompressed[range.start..range.end],
            ));
        } else {
            out.push(uncompressed.slice(range.start..range.end));
        }
    }
    Ok(out)
}

/// Checks LZ4's 4-byte uncompressed size header before reading/allocating the full
/// page buffer; rejects cleanly with `NotSupported` if `buffer_size + uncompressed_size`
/// exceeds `budget.pool_budget` and reserves transient memory from the shared `codec_pool`.
///
/// When `cache_slot` is provided and memory permits (plain scans with `pool_budget == u64::MAX`,
/// or when `uncompressed_size <= pool_budget / 4` and retained headroom is available under
/// an explicit pool), retains the decompressed page buffer so multi-batch scans decompress
/// the LZ4 block only once while keeping sparse output buffers compact and detached.
#[cfg(feature = "lz4")]
#[allow(clippy::too_many_arguments)]
pub async fn decompress_lz4_ranges_with_cache(
    mut cache_slot: Option<&mut Option<Lz4DecodedCache>>,
    cache_weak: Option<Weak<tokio::sync::Mutex<Option<Lz4DecodedCache>>>>,
    buffer_offset: u64,
    buffer_size: u64,
    range_offsets: &[Range<usize>],
    io: &Arc<dyn EncodingsIo>,
    top_level_row: u64,
    budget: V20BudgetConfig,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
) -> Result<Vec<Bytes>> {
    if range_offsets.is_empty() {
        return Ok(Vec::new());
    }
    let max_range_end = range_offsets.iter().map(|r| r.end).max().unwrap_or(0);
    if max_range_end == 0 {
        return Ok(vec![Bytes::new(); range_offsets.len()]);
    }

    // Fast path: reuse an already-decompressed LZ4 page buffer with zero I/O.
    // Release the cached page immediately once a sequential scan reaches the page's end.
    if let Some(slot) = cache_slot.as_deref_mut()
        && let Some(cached) = slot.as_ref()
    {
        let out = extract_lz4_ranges(&cached.uncompressed, range_offsets)?;
        if max_range_end >= cached.uncompressed.len() {
            *slot = None;
        }
        return Ok(out);
    }

    if buffer_size < 4 {
        return Err(Error::invalid_input(
            "LZ4 buffer is missing its 4-byte uncompressed size header",
        ));
    }
    let effective_pool_budget = codec_pool
        .map(|p| p.pool_budget().min(budget.pool_budget))
        .unwrap_or(budget.pool_budget);
    if buffer_size > effective_pool_budget {
        return Err(Error::not_supported(format!(
            "V2.0 LZ4 page compressed size ({buffer_size} bytes) exceeds memory budget {effective_pool_budget} bytes"
        )));
    }

    let requested_output_bytes: u64 = range_offsets
        .iter()
        .map(|r| (r.end.saturating_sub(r.start)) as u64)
        .fold(0u64, u64::saturating_add);
    let (compressed, uncompressed_size, mut codec_guard) = if effective_pool_budget == u64::MAX {
        // Plain scan with no explicit pool limit: read the full compressed buffer in ONE
        // request (avoiding an extra remote round-trip for the 4-byte header).
        let full_resp = io
            .submit_request(
                vec![buffer_offset..buffer_offset + buffer_size],
                top_level_row,
            )
            .await?;
        let compressed = full_resp.into_iter().next().ok_or_else(|| {
            Error::internal("LZ4 page read returned empty response vector".to_string())
        })?;
        if compressed.len() < 4 {
            return Err(Error::invalid_input(
                "LZ4 buffer read returned fewer than 4 bytes",
            ));
        }
        let uncompressed_size = u64::from(u32::from_le_bytes([
            compressed[0],
            compressed[1],
            compressed[2],
            compressed[3],
        ]));
        let required = buffer_size
            .saturating_add(uncompressed_size)
            .saturating_add(requested_output_bytes);
        let guard = if let Some(pool) = codec_pool {
            Some(pool.reserve(required).await?)
        } else {
            None
        };
        (compressed, uncompressed_size, guard)
    } else {
        // Explicit memory pool active: read only the 4-byte header first so oversized pages
        // are rejected before reading or allocating the full compressed/uncompressed buffers.
        let header_resp = io
            .submit_request(vec![buffer_offset..buffer_offset + 4], top_level_row)
            .await?;
        let header = header_resp.into_iter().next().ok_or_else(|| {
            Error::internal("LZ4 header read returned empty response vector".to_string())
        })?;
        if header.len() < 4 {
            return Err(Error::invalid_input(
                "LZ4 buffer header read returned fewer than 4 bytes",
            ));
        }
        let uncompressed_size = u64::from(u32::from_le_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        // Cover compressed input + decompressed page + copied output slices (in case the
        // decompressed page cannot be retained under pool contention).
        let required = buffer_size
            .saturating_add(uncompressed_size)
            .saturating_add(requested_output_bytes);
        if required > effective_pool_budget {
            return Err(Error::not_supported(format!(
                "V2.0 LZ4 page requires {required} bytes (compressed={buffer_size}, \
                 uncompressed={uncompressed_size}, requested_output={requested_output_bytes}) \
                 which exceeds memory budget {effective_pool_budget} bytes"
            )));
        }
        let guard = if let Some(pool) = codec_pool {
            Some(pool.reserve(required).await?)
        } else {
            None
        };
        let full_resp = io
            .submit_request(
                vec![buffer_offset..buffer_offset + buffer_size],
                top_level_row,
            )
            .await?;
        let compressed = full_resp.into_iter().next().ok_or_else(|| {
            Error::internal("LZ4 page read returned empty response vector".to_string())
        })?;
        (compressed, uncompressed_size, guard)
    };
    let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
        CompressionScheme::Lz4,
        None,
    ))?;
    let mut uncompressed = Vec::new();
    compressor.decompress(&compressed, &mut uncompressed)?;
    drop(compressed);

    for range in range_offsets {
        if range.end > uncompressed.len() || range.start > range.end {
            return Err(Error::invalid_input(format!(
                "Requested LZ4 range {:?} out of bounds for {} uncompressed bytes",
                range,
                uncompressed.len()
            )));
        }
    }

    let may_cache = cache_slot.is_some()
        && max_range_end < uncompressed.len()
        && (effective_pool_budget == u64::MAX || uncompressed_size <= effective_pool_budget / 4);
    if may_cache {
        let retained_guard = if effective_pool_budget == u64::MAX {
            drop(codec_guard.take());
            if let Some(pool) = codec_pool
                && let Some(weak) = cache_weak
            {
                pool.register_retained_lz4_cache(weak);
            }
            Some(None)
        } else if let (Some(pool), Some(held)) = (codec_pool, codec_guard.take()) {
            match pool.try_downgrade_to_retained(held, uncompressed_size) {
                Ok(retained) => {
                    if let Some(weak) = cache_weak {
                        pool.register_retained_lz4_cache(weak);
                    }
                    Some(Some(retained))
                }
                Err(held) => {
                    codec_guard = Some(held);
                    None
                }
            }
        } else {
            None
        };

        if let Some(guard_opt) = retained_guard
            && let Some(slot) = cache_slot.take()
        {
            let cache_bytes = uncompressed.len() as u64;
            let retained_counter =
                codec_pool.map(|pool| pool.record_retained_lz4_bytes(cache_bytes));
            let shared = Bytes::from(uncompressed);
            let out = extract_lz4_ranges(&shared, range_offsets)?;
            *slot = Some(Lz4DecodedCache {
                uncompressed: shared,
                bytes: cache_bytes,
                retained_counter,
                _retained_guard: guard_opt,
            });
            return Ok(out);
        }
    }

    let mut out = Vec::with_capacity(range_offsets.len());
    for range in range_offsets {
        out.push(Bytes::copy_from_slice(
            &uncompressed[range.start..range.end],
        ));
    }
    drop(uncompressed);
    drop(codec_guard);
    Ok(out)
}

#[cfg(feature = "lz4")]
#[cfg_attr(not(test), allow(dead_code))]
pub async fn decompress_lz4_ranges_bounded(
    buffer_offset: u64,
    buffer_size: u64,
    range_offsets: &[Range<usize>],
    io: &Arc<dyn EncodingsIo>,
    top_level_row: u64,
    budget: V20BudgetConfig,
    codec_pool: Option<&Arc<V20CodecMemoryPool>>,
) -> Result<Vec<Bytes>> {
    decompress_lz4_ranges_with_cache(
        None,
        None,
        buffer_offset,
        buffer_size,
        range_offsets,
        io,
        top_level_row,
        budget,
        codec_pool,
    )
    .await
}

#[cfg(not(feature = "lz4"))]
#[allow(clippy::too_many_arguments)]
pub async fn decompress_lz4_ranges_with_cache(
    _cache_slot: Option<&mut Option<Lz4DecodedCache>>,
    _cache_weak: Option<Weak<tokio::sync::Mutex<Option<Lz4DecodedCache>>>>,
    _buffer_offset: u64,
    _buffer_size: u64,
    _range_offsets: &[Range<usize>],
    _io: &Arc<dyn EncodingsIo>,
    _top_level_row: u64,
    _budget: V20BudgetConfig,
    _codec_pool: Option<&Arc<V20CodecMemoryPool>>,
) -> Result<Vec<Bytes>> {
    Err(Error::not_supported(
        "LZ4 compression is not enabled in this build".to_string(),
    ))
}

#[cfg(not(feature = "lz4"))]
#[cfg_attr(not(test), allow(dead_code))]
pub async fn decompress_lz4_ranges_bounded(
    _buffer_offset: u64,
    _buffer_size: u64,
    _range_offsets: &[Range<usize>],
    _io: &Arc<dyn EncodingsIo>,
    _top_level_row: u64,
    _budget: V20BudgetConfig,
    _codec_pool: Option<&Arc<V20CodecMemoryPool>>,
) -> Result<Vec<Bytes>> {
    Err(Error::not_supported(
        "LZ4 compression is not enabled in this build".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    use arrow_array::{Array, LargeBinaryArray, RecordBatch, cast::AsArray};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use futures::{FutureExt, StreamExt, TryStreamExt};
    use lance_core::cache::LanceCache;
    use lance_core::datatypes::Schema as LanceSchema;
    use rand::{RngCore, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use crate::decoder::{
        ColumnInfo, DecoderConfig, DecoderPlugins, FilterExpression, PageEncoding, PageInfo,
        RequestedRows, SchedulerDecoderConfig, schedule_and_decode,
    };
    use crate::encodings::physical::block::{
        CompressionConfig, CompressionScheme, GeneralBufferCompressor,
    };
    use crate::format::{ProtobufUtils, pb};

    /// In-memory `EncodingsIo` that records every submitted read size so tests can
    /// assert strict `<= 1 MiB` chunk bounds and zero oversized payload reads.
    #[derive(Debug)]
    struct TrackingMemIo {
        data: Bytes,
        max_single_read: AtomicU64,
        total_reads: AtomicU64,
        total_bytes_read: AtomicU64,
        read_sizes: Mutex<Vec<u64>>,
    }

    impl TrackingMemIo {
        fn new(data: Vec<u8>) -> Arc<Self> {
            Arc::new(Self {
                data: Bytes::from(data),
                max_single_read: AtomicU64::new(0),
                total_reads: AtomicU64::new(0),
                total_bytes_read: AtomicU64::new(0),
                read_sizes: Mutex::new(Vec::new()),
            })
        }

        fn max_single_read(&self) -> u64 {
            self.max_single_read.load(Ordering::Acquire)
        }

        fn total_bytes_read(&self) -> u64 {
            self.total_bytes_read.load(Ordering::Acquire)
        }

        fn read_count(&self) -> u64 {
            self.total_reads.load(Ordering::Acquire)
        }

        fn read_sizes(&self) -> Vec<u64> {
            self.read_sizes.lock().unwrap().clone()
        }
    }

    impl EncodingsIo for TrackingMemIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            _priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            let mut out = Vec::with_capacity(ranges.len());
            let mut req_bytes = 0u64;
            for r in ranges {
                let len = r.end.saturating_sub(r.start);
                req_bytes = req_bytes.saturating_add(len);
                out.push(self.data.slice(r.start as usize..r.end as usize));
            }
            self.total_reads.fetch_add(1, Ordering::AcqRel);
            self.total_bytes_read.fetch_add(req_bytes, Ordering::AcqRel);
            self.max_single_read.fetch_max(req_bytes, Ordering::AcqRel);
            self.read_sizes.lock().unwrap().push(req_bytes);
            std::future::ready(Ok(out)).boxed()
        }
    }

    /// Build a raw V2.0 `Binary` column (`pb::ArrayEncoding::Binary` with `Flat` indices
    /// and `Flat` bytes, optionally compressed with `compression`) into `file_buf`.
    fn append_v20_binary_page(
        file_buf: &mut Vec<u8>,
        rows: &[Option<&[u8]>],
        compression: CompressionConfig,
    ) -> PageInfo {
        let mut raw_bytes = Vec::new();
        let mut raw_offsets: Vec<u64> = Vec::with_capacity(rows.len());
        for row in rows {
            if let Some(val) = row {
                raw_bytes.extend_from_slice(val);
            }
            raw_offsets.push(raw_bytes.len() as u64);
        }
        let null_adjustment = raw_bytes.len() as u64 + 1;
        for (i, row) in rows.iter().enumerate() {
            if row.is_none() {
                raw_offsets[i] += null_adjustment;
            }
        }

        let idx_pos = file_buf.len() as u64;
        for off in &raw_offsets {
            file_buf.extend_from_slice(&off.to_le_bytes());
        }
        let idx_size = file_buf.len() as u64 - idx_pos;

        let bytes_pos = file_buf.len() as u64;
        let flat_compression = match compression.scheme {
            CompressionScheme::None => {
                file_buf.extend_from_slice(&raw_bytes);
                None
            }
            _ => {
                let compressor = GeneralBufferCompressor::get_compressor(compression).unwrap();
                let mut compressed = Vec::new();
                compressor.compress(&raw_bytes, &mut compressed).unwrap();
                file_buf.extend_from_slice(&compressed);
                Some(compression)
            }
        };
        let bytes_size = file_buf.len() as u64 - bytes_pos;

        let indices_enc = ProtobufUtils::flat_encoding(64, 0, None);
        let bytes_enc = ProtobufUtils::flat_encoding(8, 1, flat_compression);
        let binary_enc = ProtobufUtils::binary(indices_enc, bytes_enc, null_adjustment);
        PageInfo {
            num_rows: rows.len() as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(binary_enc),
            buffer_offsets_and_sizes: Arc::from([(idx_pos, idx_size), (bytes_pos, bytes_size)]),
        }
    }

    fn make_v20_column(index: u32, pages: Vec<PageInfo>) -> Arc<ColumnInfo> {
        Arc::new(ColumnInfo::new(
            index,
            Arc::from(pages),
            Vec::new(),
            pb::ColumnEncoding {
                column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
            },
        ))
    }

    async fn decode_v20(
        schema: &ArrowSchema,
        columns: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        requested_rows: RequestedRows,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
    ) -> Result<Vec<RecordBatch>> {
        decode_v20_with_pool(
            schema,
            columns,
            io,
            requested_rows,
            batch_size,
            batch_size_bytes,
            None,
        )
        .await
    }

    async fn decode_v20_with_pool(
        schema: &ArrowSchema,
        columns: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        requested_rows: RequestedRows,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
        codec_pool_budget: Option<u64>,
    ) -> Result<Vec<RecordBatch>> {
        let lance_schema = Arc::new(LanceSchema::try_from(schema).unwrap());
        let col_indices: Vec<u32> = (0..columns.len() as u32).collect();
        let config = SchedulerDecoderConfig {
            decoder_plugins: Arc::new(DecoderPlugins::default()),
            batch_size,
            batch_size_bytes,
            io,
            cache: Arc::new(LanceCache::no_cache()),
            decoder_config: DecoderConfig::default(),
        };
        let stream = if let Some(pool) = codec_pool_budget {
            crate::decoder::schedule_and_decode_with_v20_pool_budget(
                columns,
                requested_rows,
                FilterExpression::no_filter(),
                col_indices,
                lance_schema,
                config,
                Some(pool),
            )
            .await?
        } else {
            schedule_and_decode(
                columns,
                requested_rows,
                FilterExpression::no_filter(),
                col_indices,
                lance_schema,
                config,
            )
            .await?
        };
        stream
            .map(|task| task.task)
            .buffered(1)
            .try_collect::<Vec<_>>()
            .await
    }

    fn append_v20_list_offsets_page(file_buf: &mut Vec<u8>, lengths: &[Option<u64>]) -> PageInfo {
        let mut raw_offsets = Vec::with_capacity(lengths.len());
        let mut total_items = 0u64;
        for len in lengths {
            if let Some(l) = len {
                total_items += *l;
            }
            raw_offsets.push(total_items);
        }
        let null_offset_adjustment = total_items + 1;
        for (i, len) in lengths.iter().enumerate() {
            if len.is_none() {
                raw_offsets[i] += null_offset_adjustment;
            }
        }
        let pos = file_buf.len() as u64;
        for off in &raw_offsets {
            file_buf.extend_from_slice(&off.to_le_bytes());
        }
        let size = file_buf.len() as u64 - pos;
        let list_enc = pb::ArrayEncoding {
            array_encoding: Some(pb::array_encoding::ArrayEncoding::List(Box::new(
                pb::List {
                    offsets: Some(Box::new(ProtobufUtils::flat_encoding(64, 0, None))),
                    null_offset_adjustment,
                    num_items: total_items,
                },
            ))),
        };
        PageInfo {
            num_rows: lengths.len() as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(list_enc),
            buffer_offsets_and_sizes: Arc::from([(pos, size)]),
        }
    }

    fn append_v20_u8_page(file_buf: &mut Vec<u8>, bytes: &[u8]) -> PageInfo {
        let pos = file_buf.len() as u64;
        file_buf.extend_from_slice(bytes);
        let size = file_buf.len() as u64 - pos;
        PageInfo {
            num_rows: bytes.len() as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(ProtobufUtils::flat_encoding(8, 0, None)),
            buffer_offsets_and_sizes: Arc::from([(pos, size)]),
        }
    }

    #[tokio::test]
    async fn test_v20_sparse_nonzero_start_and_disjoint_binary() {
        let mut file_buf = Vec::new();
        let rows: Vec<Option<&[u8]>> =
            vec![Some(b"a"), Some(b"bb"), Some(b"ccc"), None, Some(b"eeeee")];
        let page = append_v20_binary_page(
            &mut file_buf,
            &rows,
            CompressionConfig::new(CompressionScheme::None, None),
        );
        let io = TrackingMemIo::new(file_buf);
        let schema = ArrowSchema::new(vec![ArrowField::new("b", DataType::LargeBinary, true)]);
        let col = make_v20_column(0, vec![page]);

        // Case 1: nonzero start `2..3` -> must return ["ccc"] (physical range 3..6, NOT 0..3).
        let batches = decode_v20(
            &schema,
            vec![col.clone()],
            io.clone(),
            RequestedRows::Ranges(vec![2..3]),
            16,
            Some(4),
        )
        .await
        .unwrap();
        let vals: Vec<Option<&[u8]>> = batches
            .iter()
            .flat_map(|b| b.column(0).as_binary::<i64>().iter())
            .collect();
        assert_eq!(vals, vec![Some(b"ccc".as_slice())]);

        // Case 2: disjoint sparse selection `[0..1, 2..3, 3..5]` split across tiny byte batches.
        let batches = decode_v20(
            &schema,
            vec![col],
            io,
            RequestedRows::Ranges(vec![0..1, 2..3, 3..5]),
            16,
            Some(4),
        )
        .await
        .unwrap();
        let vals: Vec<Option<&[u8]>> = batches
            .iter()
            .flat_map(|b| b.column(0).as_binary::<i64>().iter())
            .collect();
        assert_eq!(
            vals,
            vec![
                Some(b"a".as_slice()),
                Some(b"ccc".as_slice()),
                None,
                Some(b"eeeee".as_slice()),
            ]
        );
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_zstd_low_compressibility_chunked_read_bounded() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let row_len = 2 * 1024 * 1024;
        let expected: Vec<Vec<u8>> = (0..4)
            .map(|_| {
                let mut v = vec![0u8; row_len];
                rng.fill_bytes(&mut v);
                v
            })
            .collect();
        let row_refs: Vec<Option<&[u8]>> = expected.iter().map(|v| Some(v.as_slice())).collect();

        let mut file_buf = Vec::new();
        let page = append_v20_binary_page(
            &mut file_buf,
            &row_refs,
            CompressionConfig::new(CompressionScheme::Zstd, Some(1)),
        );
        // Confirm the compressed bytes buffer itself is > 4 MiB (incompressible).
        assert!(page.buffer_offsets_and_sizes[1].1 > 4 * 1024 * 1024);

        let io = TrackingMemIo::new(file_buf);
        let schema = ArrowSchema::new(vec![ArrowField::new("b", DataType::LargeBinary, false)]);
        let col = make_v20_column(0, vec![page]);

        // 4 MiB batch budget -> max_chunk_read_bytes = 1 MiB, pool_budget = 16 MiB.
        let batches = decode_v20(
            &schema,
            vec![col],
            io.clone(),
            RequestedRows::Ranges(vec![0..4]),
            16,
            Some(4 * 1024 * 1024),
        )
        .await
        .unwrap();

        assert!(
            io.max_single_read() <= 1024 * 1024,
            "expected every compressed Zstd read <= 1 MiB, got {} bytes",
            io.max_single_read()
        );
        let decoded: Vec<Vec<u8>> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_binary::<i64>()
                    .iter()
                    .map(|v| v.unwrap().to_vec())
            })
            .collect();
        assert_eq!(decoded, expected);
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_zstd_oversized_window_rejected_before_decode() {
        // Synthetic valid RFC 8878 Zstd frame header with windowLog = 26 (64 MiB window):
        // magic = 0xFD2FB528, FHD = 0x00 (single_segment=0), WD = (16 << 3) = 0x80 -> windowLog = 10 + 16 = 26 (64 MiB).
        let mut raw_frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x80];
        raw_frame.resize(128, 0);
        assert_eq!(
            parse_zstd_frame_window_size(&raw_frame).unwrap(),
            64 * 1024 * 1024
        );

        let io = TrackingMemIo::new(raw_frame.clone());
        let budget = V20BudgetConfig::from_batch_and_pool(4 * 1024 * 1024, Some(16 * 1024 * 1024));
        let err = decompress_zstd_ranges_chunked(
            0,
            raw_frame.len() as u64,
            &[0..16],
            &(io as Arc<dyn EncodingsIo>),
            0,
            budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for oversized Zstd window, got {err:?}"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_lz4_oversized_uncompressed_rejected_after_4b_header() {
        // Synthetic LZ4 page declaring 64 MiB uncompressed size in its first 4 bytes.
        let mut fake_lz4 = Vec::with_capacity(2 * 1024 * 1024);
        fake_lz4.extend_from_slice(&(64u32 * 1024 * 1024).to_le_bytes());
        fake_lz4.resize(2 * 1024 * 1024, 0xAA);

        let io = TrackingMemIo::new(fake_lz4.clone());
        let budget = V20BudgetConfig::from_batch_and_pool(4 * 1024 * 1024, Some(16 * 1024 * 1024));
        let err = decompress_lz4_ranges_bounded(
            0,
            fake_lz4.len() as u64,
            &[0..16],
            &(io.clone() as Arc<dyn EncodingsIo>),
            0,
            budget,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for oversized LZ4 page, got {err:?}"
        );
        assert_eq!(
            io.total_bytes_read(),
            4,
            "LZ4 guard must reject after reading only the 4-byte header"
        );
    }

    #[tokio::test]
    async fn test_v20_multi_column_aggregate_admission_and_peak_live_bytes() {
        // 8 binary columns × 512 KiB/row = 4 MiB/row across 16 rows (64 MiB total).
        // With batch_size_bytes = 8 MiB, aggregate admission MUST choose 2 rows/batch
        // (and peak live payload bytes <= 8 MiB, NOT 64 MiB!).
        let num_cols = 8usize;
        let num_rows = 16usize;
        let cell_bytes = 512 * 1024usize;
        let mut file_buf = Vec::new();
        let mut fields = Vec::with_capacity(num_cols);
        let mut columns = Vec::with_capacity(num_cols);
        let mut expected_bytes = Vec::with_capacity(num_cols);

        for c in 0..num_cols {
            let col_vals: Vec<Vec<u8>> = (0..num_rows)
                .map(|r| vec![((c * 17 + r) & 0xFF) as u8; cell_bytes])
                .collect();
            let refs: Vec<Option<&[u8]>> = col_vals.iter().map(|v| Some(v.as_slice())).collect();
            let page = append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::None, None),
            );
            fields.push(ArrowField::new(
                format!("c{c}"),
                DataType::LargeBinary,
                false,
            ));
            columns.push(make_v20_column(c as u32, vec![page]));
            expected_bytes.push(col_vals);
        }

        let schema = ArrowSchema::new(fields);
        let lance_schema = Arc::new(LanceSchema::try_from(&schema).unwrap());
        let io: Arc<dyn EncodingsIo> = TrackingMemIo::new(file_buf);
        let batch_budget = 8 * 1024 * 1024u64;
        let admission =
            V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(batch_budget));
        let col_indices: Vec<u32> = (0..num_cols as u32).collect();
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                Some(&[0..num_rows as u64]),
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            16,
            false,
            false,
            false,
            rx,
            Some(batch_budget),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_ranges(
            &[0..num_rows as u64],
            &FilterExpression::no_filter(),
            tx,
            io,
        );

        let batches: Vec<RecordBatch> = stream
            .map(|t| t.task)
            .buffered(1)
            .try_collect()
            .await
            .unwrap();

        assert!(
            batches.len() >= 8,
            "expected <= 2 rows per batch (at least 8 batches), got {}",
            batches.len()
        );
        for b in &batches {
            assert!(
                b.num_rows() <= 2,
                "each batch must stay within 8 MiB aggregate budget (<= 2 rows), got {}",
                b.num_rows()
            );
        }
        assert!(
            admission.peak_live_payload_bytes() <= batch_budget,
            "peak live payload bytes {} exceeded batch budget {}",
            admission.peak_live_payload_bytes(),
            batch_budget
        );

        // Exact value parity across all 8 columns and 16 rows.
        let mut row_cursor = 0usize;
        for b in &batches {
            for r in 0..b.num_rows() {
                for (c, col_expected) in expected_bytes.iter().enumerate().take(num_cols) {
                    let arr: &LargeBinaryArray = b.column(c).as_binary::<i64>();
                    assert_eq!(arr.value(r), col_expected[row_cursor].as_slice());
                }
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);
    }

    #[tokio::test]
    async fn test_v20_single_row_indivisible_boundary_and_page_crossing() {
        // Page 0: 3 rows of 1 MiB; Page 1: 3 rows of 1 MiB.
        // Test A: batch_size_bytes = 512 KiB (< 1 row!) -> still emits 1 row/batch (6 batches).
        // Test B: batch_size_bytes = 64 MiB, batch_size = 5 -> stops cleanly at page 0 (3 rows)
        // then drains page 1 (3 rows) with zero errors.
        let mut file_buf = Vec::new();
        let row_bytes = 1024 * 1024;
        let p0_vals: Vec<Vec<u8>> = (0..3).map(|i| vec![i as u8; row_bytes]).collect();
        let p1_vals: Vec<Vec<u8>> = (3..6).map(|i| vec![i as u8; row_bytes]).collect();
        let p0_refs: Vec<Option<&[u8]>> = p0_vals.iter().map(|v| Some(v.as_slice())).collect();
        let p1_refs: Vec<Option<&[u8]>> = p1_vals.iter().map(|v| Some(v.as_slice())).collect();
        let page0 = append_v20_binary_page(
            &mut file_buf,
            &p0_refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );
        let page1 = append_v20_binary_page(
            &mut file_buf,
            &p1_refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );
        let schema = ArrowSchema::new(vec![ArrowField::new("b", DataType::LargeBinary, false)]);
        let col = make_v20_column(0, vec![page0, page1]);
        let io: Arc<dyn EncodingsIo> = TrackingMemIo::new(file_buf);

        // Test A: indivisible single row > batch_budget
        let batches_a = decode_v20(
            &schema,
            vec![col.clone()],
            io.clone(),
            RequestedRows::Ranges(vec![0..6]),
            16,
            Some(512 * 1024),
        )
        .await
        .unwrap();
        assert_eq!(batches_a.len(), 6);
        assert!(batches_a.iter().all(|b| b.num_rows() == 1));

        // Test B: page-boundary crossing (batch_size = 5 across 3-row pages)
        let batches_b = decode_v20(
            &schema,
            vec![col],
            io,
            RequestedRows::Ranges(vec![0..6]),
            5,
            Some(64 * 1024 * 1024),
        )
        .await
        .unwrap();
        let row_counts: Vec<usize> = batches_b.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(row_counts, vec![3, 3]);
        let decoded_first_bytes: Vec<u8> = batches_b
            .iter()
            .flat_map(|b| b.column(0).as_binary::<i64>().iter().map(|v| v.unwrap()[0]))
            .collect();
        assert_eq!(decoded_first_bytes, vec![0, 1, 2, 3, 4, 5]);
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_zstd_cursor_reuses_stream_for_monotonic_batches_and_resets_on_backward_seek()
    {
        // Compress 1 MiB of non-64KiB-aligned chunks into one small Zstd frame, then read
        // 32 consecutive monotonic ranges (crossing 64 KiB scratch boundaries) via a shared
        // cursor: must issue ONLY 1 IO read, produce bit-exact outputs, free the cursor at
        // EOF, and cleanly support a backward seek.
        let total = 1024 * 1024usize;
        let mut raw = vec![0u8; total];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 7 + (i >> 8)) % 251) as u8;
        }
        let mut compressed = Vec::new();
        let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(1),
        ))
        .unwrap();
        compressor.compress(&raw, &mut compressed).unwrap();
        let comp_len = compressed.len() as u64;

        let io = TrackingMemIo::new(compressed);
        let io_dyn: Arc<dyn EncodingsIo> = io.clone();
        let budget = V20BudgetConfig::from_batch_size_bytes(4 * 1024 * 1024);

        let mut cursor = None;
        // Odd step size (33_000 B) intentionally splits across the 64 KiB Zstd scratch buffer.
        let step = 33_000usize;
        let mut pos = 0usize;
        while pos < total {
            let end = (pos + step).min(total);
            let out = decompress_zstd_ranges_with_cursor(
                &mut cursor,
                0,
                comp_len,
                &[pos..end],
                &io_dyn,
                0,
                budget,
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(out[0].as_ref(), &raw[pos..end]);
            pos = end;
        }
        // Entire compressed page fit in chunk 0 -> cursor reused across all 32 calls with 1 read!
        assert_eq!(
            io.read_count(),
            1,
            "monotonic Zstd batches must reuse the open cursor without re-reading"
        );
        assert!(
            cursor.is_none(),
            "cursor must be released once the Zstd page is fully drained"
        );

        // Backward seek from mid-stream cleanly resets and returns exact bytes.
        let mid = decompress_zstd_ranges_with_cursor(
            &mut cursor,
            0,
            comp_len,
            &[100_000..150_000],
            &io_dyn,
            0,
            budget,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(mid[0].as_ref(), &raw[100_000..150_000]);
        assert!(cursor.is_some());
        let earlier = decompress_zstd_ranges_with_cursor(
            &mut cursor,
            0,
            comp_len,
            &[10_000..20_000],
            &io_dyn,
            0,
            budget,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(earlier[0].as_ref(), &raw[10_000..20_000]);
    }

    #[test]
    fn test_core_field_decoder_strategy_struct_literal_compat() {
        // Downstream crates construct `CoreFieldDecoderStrategy` via struct literal.
        let strategy = crate::decoder::CoreFieldDecoderStrategy {
            validate_data: true,
            ..Default::default()
        };
        assert!(strategy.validate_data);
    }

    #[tokio::test]
    async fn test_v20_admission_no_arc_cycle_on_eof_or_cancellation() {
        let mut file_buf = Vec::new();
        let vals: Vec<Vec<u8>> = (0..4).map(|i| vec![i as u8; 256 * 1024]).collect();
        let val_refs: Vec<Option<&[u8]>> = vals.iter().map(|v| Some(v.as_slice())).collect();
        let page = append_v20_binary_page(
            &mut file_buf,
            &val_refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );
        let schema = ArrowSchema::new(vec![ArrowField::new("b", DataType::LargeBinary, false)]);
        let col = make_v20_column(0, vec![page]);
        let io: Arc<dyn EncodingsIo> = TrackingMemIo::new(file_buf);

        // Check both full EOF drain and early stream drop (cancellation).
        for drain_all in [true, false] {
            let admission =
                V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(512 * 1024));
            let weak_ctrl = Arc::downgrade(&admission);

            let lance_schema = LanceSchema::try_from(&schema).unwrap();
            let empty_bufs = vec![];
            let mut scheduler =
                crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                    &lance_schema,
                    &[0],
                    std::slice::from_ref(&col),
                    &empty_bufs,
                    4,
                    Arc::new(DecoderPlugins::default()),
                    io.clone(),
                    Arc::new(LanceCache::no_cache()),
                    Some(&[0..4]),
                    &FilterExpression::no_filter(),
                    &DecoderConfig::default(),
                    Some(admission.clone()),
                )
                .await
                .unwrap();
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let mut stream = crate::decoder::create_decode_stream_with_options(
                &lance_schema,
                4,
                2,
                false,
                false,
                false,
                rx,
                Some(512 * 1024),
                true,
                false,
                Some(admission),
            )
            .unwrap();
            scheduler.schedule_ranges(&[0..4], &FilterExpression::no_filter(), tx, io.clone());
            drop(scheduler);

            if drain_all {
                while let Some(task) = stream.next().await {
                    let _ = task.task.await.unwrap();
                }
            } else {
                let first = stream.next().await.unwrap();
                let _ = first.task.await.unwrap();
            }
            drop(stream);

            assert!(
                weak_ctrl.upgrade().is_none(),
                "V20AdmissionController leaked via Arc cycle (drain_all={drain_all})"
            );
        }
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_zstd_5mib_single_segment_fits_8mib_pool_and_concat_frame_enforced() {
        // 1. Valid 5 MiB single-segment frame must succeed with an 8 MiB pool,
        //    512 KiB chunk, and 2 MiB output (5 + 0.5 + 2 = 7.5 MiB <= 8 MiB).
        let payload_len = 5 * 1024 * 1024usize;
        let mut raw = vec![0u8; payload_len];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 13) % 251) as u8;
        }
        let mut frame_5m = Vec::new();
        {
            let mut enc = zstd::stream::write::Encoder::new(&mut frame_5m, 1).unwrap();
            enc.window_log(23).unwrap();
            enc.set_pledged_src_size(Some(payload_len as u64)).unwrap();
            std::io::Write::write_all(&mut enc, &raw).unwrap();
            enc.finish().unwrap();
        }

        assert_eq!(
            parse_zstd_frame_window_size(&frame_5m).unwrap(),
            payload_len as u64
        );

        let budget = V20BudgetConfig {
            batch_budget: 2 * 1024 * 1024,
            pool_budget: 8 * 1024 * 1024,
            max_chunk_read_bytes: 512 * 1024,
        };
        let io = TrackingMemIo::new(frame_5m.clone());
        let io_dyn: Arc<dyn EncodingsIo> = io.clone();
        let mut cursor = None;
        let out = decompress_zstd_ranges_with_cursor(
            &mut cursor,
            0,
            frame_5m.len() as u64,
            &[0..2 * 1024 * 1024],
            &io_dyn,
            0,
            budget,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(out[0].as_ref(), &raw[0..2 * 1024 * 1024]);

        // 2. Concatenated Zstd stream: Frame 0 has tiny 64 KiB window; Frame 1 has
        //    a 16 MiB window (> 8 MiB pool). Decoding into Frame 1 must reject cleanly
        //    with NotSupported at the frame boundary.
        let mut f0 = Vec::new();
        {
            let mut e = zstd::stream::write::Encoder::new(&mut f0, 1).unwrap();
            e.set_pledged_src_size(Some(4096)).unwrap();
            std::io::Write::write_all(&mut e, &[0x11u8; 4096]).unwrap();
            e.finish().unwrap();
        }
        let mut f1 = Vec::new();
        {
            let mut e = zstd::stream::write::Encoder::new(&mut f1, 1).unwrap();
            e.window_log(24).unwrap(); // 16 MiB window!
            std::io::Write::write_all(&mut e, &[0x22u8; 4096]).unwrap();
            e.finish().unwrap();
        }
        let mut concat = Vec::with_capacity(f0.len() + f1.len());
        concat.extend_from_slice(&f0);
        concat.extend_from_slice(&f1);

        let io_concat = TrackingMemIo::new(concat.clone());
        let io_concat_dyn: Arc<dyn EncodingsIo> = io_concat;
        let mut c2 = None;
        let ok_f0 = decompress_zstd_ranges_with_cursor(
            &mut c2,
            0,
            concat.len() as u64,
            &[0..4096],
            &io_concat_dyn,
            0,
            budget,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(ok_f0[0].as_ref(), &[0x11u8; 4096]);

        let err_f1 = decompress_zstd_ranges_with_cursor(
            &mut c2,
            0,
            concat.len() as u64,
            &[4096..8192],
            &io_concat_dyn,
            0,
            budget,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_f1, Error::NotSupported { .. }),
            "expected NotSupported for oversized concatenated Frame 1, got {err_f1:?}"
        );
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_shared_codec_pool_bounds_concurrent_multi_column_zstd() {
        // 4 concurrent Zstd columns, each with a 1 MiB window + 64 KiB chunk + 512 KiB output
        // (~1.56 MiB each; 4 * 1.56 MiB = 6.25 MiB > 3 MiB shared pool_budget).
        // Shared V20CodecMemoryPool must serialize/evict cursors so all 4 succeed without
        // ever exceeding pool_budget, and release all codec bytes afterwards.
        let payload_len = 1024 * 1024usize;
        let raw: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
        let mut comp = Vec::new();
        {
            let mut e = zstd::stream::write::Encoder::new(&mut comp, 1).unwrap();
            e.set_pledged_src_size(Some(payload_len as u64)).unwrap();
            std::io::Write::write_all(&mut e, &raw).unwrap();
            e.finish().unwrap();
        }
        let budget = V20BudgetConfig {
            batch_budget: 512 * 1024,
            pool_budget: 3 * 1024 * 1024,
            max_chunk_read_bytes: 64 * 1024,
        };
        let live = Arc::new(AtomicU64::new(0));
        let pool = V20CodecMemoryPool::new(budget.pool_budget, live);
        let io_dyn: Arc<dyn EncodingsIo> = TrackingMemIo::new(comp.clone());
        let comp_len = comp.len() as u64;

        let mut futs = Vec::new();
        for _ in 0..4 {
            let io_c = io_dyn.clone();
            let pool_c = pool.clone();
            let expected = raw[0..512 * 1024].to_vec();
            futs.push(async move {
                let cursor = Arc::new(tokio::sync::Mutex::new(None));
                let weak = Arc::downgrade(&cursor);
                let mut g = cursor.lock().await;
                let out = decompress_zstd_ranges_with_cursor(
                    &mut g,
                    0,
                    comp_len,
                    &[0..512 * 1024],
                    &io_c,
                    0,
                    budget,
                    Some(&pool_c),
                    Some(weak),
                )
                .await?;
                assert_eq!(out[0].as_ref(), expected.as_slice());
                drop(g);
                Result::Ok(())
            });
        }
        futures::future::try_join_all(futs).await.unwrap();
        assert_eq!(pool.used_codec_bytes(), 0);
        assert!(
            pool.peak_total_bytes() <= budget.pool_budget,
            "peak codec+live bytes {} exceeded shared pool {}",
            pool.peak_total_bytes(),
            budget.pool_budget
        );
    }

    #[tokio::test]
    async fn test_v20_live_payload_guard_releases_counter_after_controller_drop() {
        // Simulates a nested List<LargeBinary> child controller sharing the parent's
        // live_payload_bytes counter where the parent page is evicted (dropping the child
        // controller) BEFORE the drained decode task drops its LivePayloadGuard.
        let parent =
            V20AdmissionController::new(V20BudgetConfig::from_batch_and_pool(4096, Some(65_536)));
        let child = V20AdmissionController::new_with_shared_pool(
            parent.config(),
            parent.live_payload_counter(),
            parent.codec_pool(),
        );
        let weak_child = Arc::downgrade(&child);
        let guard = LivePayloadGuard::new(&weak_child, 32_768);
        assert_eq!(parent.live_payload_bytes(), 32_768);

        // Drop the child controller BEFORE the guard drops (as happens when a drained
        // parent list page is evicted before executing the returned decode task).
        drop(child);
        assert!(weak_child.upgrade().is_none());
        assert_eq!(parent.live_payload_bytes(), 32_768);

        // Dropping the guard MUST still decrement the shared counter back to zero.
        drop(guard);
        assert_eq!(parent.live_payload_bytes(), 0);
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_small_batch_size_bytes_plain_scan_zstd_and_clamped_chunk() {
        // Plain scan with `batch_size_bytes(4096)` leaves `pool_budget` unbounded (`u64::MAX`)
        // so valid large V2.0 Zstd/LZ4 pages remain readable (matching baseline plain scans),
        // while still capping emitted batches at `batch_budget = 4096`.
        let plain_cfg = V20BudgetConfig::from_batch_size_bytes(4096);
        assert_eq!(plain_cfg.batch_budget, 4096);
        assert_eq!(plain_cfg.pool_budget, u64::MAX);

        // Even under a tiny explicit pool budget, `chunk_size` is clamped to `buffer_size`
        // so a small compressed Zstd page is never charged an unused 64 KiB read chunk.
        let raw = vec![0x42u8; 4096];
        let mut comp = Vec::new();
        {
            let mut e = zstd::stream::write::Encoder::new(&mut comp, 1).unwrap();
            e.set_pledged_src_size(Some(raw.len() as u64)).unwrap();
            std::io::Write::write_all(&mut e, &raw).unwrap();
            e.finish().unwrap();
        }
        assert!(comp.len() < 1024);
        let tiny_budget = V20BudgetConfig::from_batch_and_pool(4096, Some(16 * 1024));
        let io_dyn: Arc<dyn EncodingsIo> = TrackingMemIo::new(comp.clone());
        let mut cursor = None;
        let out = decompress_zstd_ranges_with_cursor(
            &mut cursor,
            0,
            comp.len() as u64,
            &[0..4096],
            &io_dyn,
            0,
            tiny_budget,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(out[0].as_ref(), raw.as_slice());
    }

    #[cfg(all(feature = "zstd", feature = "lz4"))]
    #[tokio::test]
    async fn test_v20_codec_pool_lz4_output_copy_and_zstd_retained_cursor_reuse_peak() {
        // 1. LZ4 must cover compressed + uncompressed + requested_output simultaneously.
        let lz4_raw: Vec<u8> = (0..64 * 1024).map(|i| (i % 251) as u8).collect();
        let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
            CompressionScheme::Lz4,
            None,
        ))
        .unwrap();
        let mut lz4_comp = Vec::new();
        compressor.compress(&lz4_raw, &mut lz4_comp).unwrap();
        let comp_len = lz4_comp.len() as u64;
        let uncomp_len = lz4_raw.len() as u64;
        // Budget fits compressed + uncompressed, but NOT + full 64 KiB output copy.
        let too_tight_budget = V20BudgetConfig {
            batch_budget: uncomp_len,
            pool_budget: comp_len + uncomp_len + uncomp_len / 2,
            max_chunk_read_bytes: 64 * 1024,
        };
        let io_lz4: Arc<dyn EncodingsIo> = TrackingMemIo::new(lz4_comp.clone());
        let err = decompress_lz4_ranges_bounded(
            0,
            comp_len,
            &[0..lz4_raw.len()],
            &io_lz4,
            0,
            too_tight_budget,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));

        // With enough pool budget for compressed + uncompressed + output, it succeeds and
        // never exceeds pool_budget.
        let ok_budget = V20BudgetConfig {
            batch_budget: uncomp_len,
            pool_budget: comp_len + uncomp_len + uncomp_len,
            max_chunk_read_bytes: 64 * 1024,
        };
        let lz4_pool = V20CodecMemoryPool::new(ok_budget.pool_budget, Arc::new(AtomicU64::new(0)));
        let out = decompress_lz4_ranges_bounded(
            0,
            comp_len,
            &[0..lz4_raw.len()],
            &io_lz4,
            0,
            ok_budget,
            Some(&lz4_pool),
        )
        .await
        .unwrap();
        assert_eq!(out[0].as_ref(), lz4_raw.as_slice());
        assert!(lz4_pool.peak_total_bytes() <= ok_budget.pool_budget);
        assert_eq!(lz4_pool.used_codec_bytes(), 0);

        // 2. Zstd retained-cursor second read across concurrent columns must preserve
        //    pool accounting continuously (never dropping below live window bytes) and
        //    keep peak simultaneous bytes <= pool_budget.
        let payload_len = 1024 * 1024usize;
        let raw: Vec<u8> = (0..payload_len).map(|i| ((i * 7) % 251) as u8).collect();
        let mut comp = Vec::new();
        {
            let mut e = zstd::stream::write::Encoder::new(&mut comp, 1).unwrap();
            e.set_pledged_src_size(Some(payload_len as u64)).unwrap();
            std::io::Write::write_all(&mut e, &raw).unwrap();
            e.finish().unwrap();
        }
        let zstd_budget = V20BudgetConfig {
            batch_budget: 256 * 1024,
            pool_budget: 3 * 1024 * 1024,
            max_chunk_read_bytes: 64 * 1024,
        };
        let zstd_pool =
            V20CodecMemoryPool::new(zstd_budget.pool_budget, Arc::new(AtomicU64::new(0)));
        let io_zstd: Arc<dyn EncodingsIo> = TrackingMemIo::new(comp.clone());
        let zstd_len = comp.len() as u64;

        let cursors: Vec<_> = (0..4)
            .map(|_| Arc::new(tokio::sync::Mutex::new(None::<ZstdStreamCursor>)))
            .collect();

        // First read (256 KiB) populates and retains cursors; second read (next 256 KiB)
        // exercises in-place reservation upgrade / contended eviction across all 4 columns.
        for batch_idx in 0..2 {
            let start = batch_idx * 256 * 1024;
            let end = start + 256 * 1024;
            let mut futs = Vec::new();
            for cur in &cursors {
                let cur_c = cur.clone();
                let io_c = io_zstd.clone();
                let pool_c = zstd_pool.clone();
                let expected = raw[start..end].to_vec();
                futs.push(async move {
                    let weak = Arc::downgrade(&cur_c);
                    let mut g = cur_c.lock().await;
                    let out = decompress_zstd_ranges_with_cursor(
                        &mut g,
                        0,
                        zstd_len,
                        &[start..end],
                        &io_c,
                        0,
                        zstd_budget,
                        Some(&pool_c),
                        Some(weak),
                    )
                    .await?;
                    assert_eq!(out[0].as_ref(), expected.as_slice());
                    Result::Ok(())
                });
            }
            futures::future::try_join_all(futs).await.unwrap();
            assert!(
                zstd_pool.peak_total_bytes() <= zstd_budget.pool_budget,
                "batch {batch_idx}: peak {} exceeded pool {}",
                zstd_pool.peak_total_bytes(),
                zstd_budget.pool_budget
            );
        }
        drop(cursors);
        assert_eq!(zstd_pool.used_codec_bytes(), 0);
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_lz4_plain_scan_small_batch_size_bytes_allows_large_page() {
        // Plain scan with `batch_size_bytes(4096)` has `pool_budget = u64::MAX`, so a
        // valid LZ4 page whose compressed + uncompressed + output exceeds 4*4096 bytes
        // remains readable (preserving baseline plain-scan compatibility), whereas an
        // explicit operation pool cap rejects it after reading only the 4-byte header.
        let raw: Vec<u8> = (0..512 * 1024).map(|i| ((i * 31) % 251) as u8).collect();
        let compressor = GeneralBufferCompressor::get_compressor(CompressionConfig::new(
            CompressionScheme::Lz4,
            None,
        ))
        .unwrap();
        let mut comp = Vec::new();
        compressor.compress(&raw, &mut comp).unwrap();
        let comp_len = comp.len() as u64;

        let plain_budget = V20BudgetConfig::from_batch_size_bytes(4096);
        assert_eq!(plain_budget.batch_budget, 4096);
        assert_eq!(plain_budget.pool_budget, u64::MAX);
        let io_plain: Arc<dyn EncodingsIo> = TrackingMemIo::new(comp.clone());
        let out = decompress_lz4_ranges_bounded(
            0,
            comp_len,
            &[0..4096],
            &io_plain,
            0,
            plain_budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(out[0].as_ref(), &raw[0..4096]);

        let io_capped = TrackingMemIo::new(comp);
        let capped_budget = V20BudgetConfig::from_batch_and_pool(4096, Some(256 * 1024));
        let err = decompress_lz4_ranges_bounded(
            0,
            comp_len,
            &[0..4096],
            &(io_capped.clone() as Arc<dyn EncodingsIo>),
            0,
            capped_budget,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert_eq!(io_capped.total_bytes_read(), 4);
    }

    #[tokio::test]
    async fn test_v20_binary_offset_window_bounds_many_short_columns() {
        // 24 short LargeBinary columns x 4,096 rows = 98,304 cells.
        // With `batch_size_bytes = 256 KiB`, `max_window_rows = (256 KiB / (32 * 24)) = 341`,
        // so offset metadata is windowed across all 24 columns instead of loading all 4,096
        // rows up front, and every batch decodes with exact bit-for-bit parity.
        let num_cols = 24usize;
        let num_rows = 4096usize;
        let mut file_buf = Vec::new();
        let mut fields = Vec::with_capacity(num_cols);
        let mut columns = Vec::with_capacity(num_cols);

        for c in 0..num_cols {
            let col_vals: Vec<Vec<u8>> = (0..num_rows)
                .map(|r| vec![(c as u8), (r & 0xFF) as u8, ((r >> 8) & 0xFF) as u8, 0x5Au8])
                .collect();
            let refs: Vec<Option<&[u8]>> = col_vals.iter().map(|v| Some(v.as_slice())).collect();
            let page = append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::None, None),
            );
            fields.push(ArrowField::new(
                format!("c{c}"),
                DataType::LargeBinary,
                false,
            ));
            columns.push(make_v20_column(c as u32, vec![page]));
        }

        let schema = ArrowSchema::new(fields);
        let io: Arc<dyn EncodingsIo> = TrackingMemIo::new(file_buf);
        let batch_budget = 256 * 1024u64;
        let batches = decode_v20(
            &schema,
            columns,
            io,
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            num_rows as u32,
            Some(batch_budget),
        )
        .await
        .unwrap();
        // Must split into multiple windows (> 1 batch) and match every single cell.
        assert!(
            batches.len() > 1,
            "expected windowed multi-batch decode for 24 columns x {num_rows} rows"
        );
        let mut row_cursor = 0usize;
        for b in &batches {
            for r in 0..b.num_rows() {
                let global_r = row_cursor + r;
                for c in 0..num_cols {
                    let arr = b.column(c).as_binary::<i64>();
                    assert_eq!(
                        arr.value(r),
                        &[
                            c as u8,
                            (global_r & 0xFF) as u8,
                            ((global_r >> 8) & 0xFF) as u8,
                            0x5Au8
                        ]
                    );
                }
            }
            row_cursor += b.num_rows();
        }
        assert_eq!(row_cursor, num_rows);
    }

    #[tokio::test]
    async fn test_v20_list_offset_window_bounds_many_short_columns() {
        // 24 short List<UInt8> columns x 2,048 rows (across 2 offsets pages of 1,024 rows each).
        // With `batch_size_bytes = 256 KiB`, `default_window_rows = (256 KiB / (32 * 24)) = 341`,
        // so parent list offsets are loaded in bounded sliding windows (`<= 342 * 8 B = 2,736 B`)
        // instead of draining whole 1,024-row (`8,192 B`) offsets pages across all 24 columns.
        let num_cols = 24usize;
        let page_rows = 1024usize;
        let num_rows = page_rows * 2;
        let mut file_buf = Vec::new();
        let mut fields = Vec::with_capacity(num_cols);
        let mut columns = Vec::with_capacity(num_cols * 2);
        let item_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));

        for c in 0..num_cols {
            let mut offset_pages = Vec::new();
            let mut item_pages = Vec::new();
            for p in 0..2usize {
                let start_r = p * page_rows;
                let lengths: Vec<Option<u64>> = (0..page_rows)
                    .map(|i| {
                        let r = start_r + i;
                        if r.is_multiple_of(11) { None } else { Some(4) }
                    })
                    .collect();
                let mut item_bytes = Vec::new();
                for i in 0..page_rows {
                    let r = start_r + i;
                    if !r.is_multiple_of(11) {
                        item_bytes.extend_from_slice(&[
                            c as u8,
                            (r & 0xFF) as u8,
                            ((r >> 8) & 0xFF) as u8,
                            0x3Cu8,
                        ]);
                    }
                }
                offset_pages.push(append_v20_list_offsets_page(&mut file_buf, &lengths));
                item_pages.push(append_v20_u8_page(&mut file_buf, &item_bytes));
            }
            fields.push(ArrowField::new(
                format!("l{c}"),
                DataType::List(item_field.clone()),
                true,
            ));
            let base_col = (c * 2) as u32;
            columns.push(make_v20_column(base_col, offset_pages));
            columns.push(make_v20_column(base_col + 1, item_pages));
        }

        let schema = ArrowSchema::new(fields);
        let io = TrackingMemIo::new(file_buf);
        let batch_budget = 256 * 1024u64;
        // Exercise non-zero-start & disjoint ranges crossing the 1,024-row offsets page boundary.
        let ranges = vec![5..18, 900..1950];
        let expected_rows: Vec<usize> = ranges
            .iter()
            .flat_map(|r| r.start as usize..r.end as usize)
            .collect();
        let batches = decode_v20(
            &schema,
            columns,
            io.clone(),
            RequestedRows::Ranges(ranges),
            num_rows as u32,
            Some(batch_budget),
        )
        .await
        .unwrap();

        assert!(
            batches.len() > 2,
            "expected windowed multi-batch decode across 24 List<UInt8> columns"
        );
        // No single read may pull an entire 1,024-row offsets page (8,192 B).
        assert!(
            io.max_single_read() < (page_rows as u64) * 8,
            "max single read {} B exceeded bounded parent offset window",
            io.max_single_read()
        );

        let mut cursor = 0usize;
        for b in &batches {
            for r in 0..b.num_rows() {
                let global_r = expected_rows[cursor];
                for c in 0..num_cols {
                    let list = b.column(c).as_list::<i32>();
                    if global_r.is_multiple_of(11) {
                        assert!(list.is_null(r));
                    } else {
                        assert!(list.is_valid(r));
                        let vals = list.value(r);
                        let u8s = vals.as_primitive::<arrow_array::types::UInt8Type>();
                        assert_eq!(
                            u8s.values().as_ref(),
                            &[
                                c as u8,
                                (global_r & 0xFF) as u8,
                                ((global_r >> 8) & 0xFF) as u8,
                                0x3Cu8,
                            ]
                        );
                    }
                }
                cursor += 1;
            }
        }
        assert_eq!(cursor, expected_rows.len());
    }

    #[tokio::test]
    async fn test_v20_single_oversized_list_binary_row_rejected_before_payload_io() {
        // One List<LargeBinary> row containing two 64 KiB values (128 KiB total payload).
        // The list minimum-item-Arrow-size guard sees only 2 * 8 = 16 B, so admission
        // MUST reject the indivisible row against the explicit pool_budget BEFORE Phase 3
        // schedules any 128 KiB payload read, while still allowing 1-row forward progress
        // when the row fits `pool_budget` (even if larger than `batch_budget`).
        let mut file_buf = Vec::new();
        let val0 = vec![0xAAu8; 64 * 1024];
        let val1 = vec![0xBBu8; 64 * 1024];
        let offset_page = append_v20_list_offsets_page(&mut file_buf, &[Some(2)]);
        let bin_page = append_v20_binary_page(
            &mut file_buf,
            &[Some(val0.as_slice()), Some(val1.as_slice())],
            CompressionConfig::new(CompressionScheme::None, None),
        );
        let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let schema = ArrowSchema::new(vec![ArrowField::new(
            "blobs",
            DataType::List(item_field),
            true,
        )]);
        let columns = vec![
            make_v20_column(0, vec![offset_page]),
            make_v20_column(1, vec![bin_page]),
        ];

        // Case A: explicit pool_budget = 64 KiB < 128 KiB single row -> Err(NotSupported)
        // with ZERO payload bytes read (only tiny offsets metadata).
        let io_reject = TrackingMemIo::new(file_buf.clone());
        let err = decode_v20_with_pool(
            &schema,
            columns.clone(),
            io_reject.clone(),
            RequestedRows::Ranges(vec![0..1]),
            16,
            Some(32 * 1024),
            Some(64 * 1024),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for single row > explicit pool_budget, got {err:?}"
        );
        assert!(
            io_reject.max_single_read() <= 1024,
            "oversized single row must be rejected before payload I/O; max_single_read={}",
            io_reject.max_single_read()
        );

        // Case B: explicit pool_budget = 256 KiB >= 128 KiB > batch_budget (32 KiB) ->
        // preserves 1-row forward progress and returns exact values!
        let io_allow = TrackingMemIo::new(file_buf);
        let batches = decode_v20_with_pool(
            &schema,
            columns,
            io_allow,
            RequestedRows::Ranges(vec![0..1]),
            16,
            Some(32 * 1024),
            Some(256 * 1024),
        )
        .await
        .unwrap();
        assert_eq!(batches.len(), 1);
        let list = batches[0].column(0).as_list::<i32>();
        assert_eq!(list.len(), 1);
        let child = list.value(0);
        let bins = child.as_binary::<i64>();
        assert_eq!(bins.len(), 2);
        assert_eq!(bins.value(0), val0.as_slice());
        assert_eq!(bins.value(1), val1.as_slice());
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_lz4_plain_scan_small_batch_reuses_decoded_page() {
        // 4 MiB LZ4-compressed LargeBinary page of 4,096 x 1 KiB values scanned with
        // `batch_size_bytes = 4096` (plain scan, pool_budget = u64::MAX).
        // Must emit ~1,000+ batches while reading & decompressing the full LZ4 block ONLY ONCE!
        let num_rows = 4096usize;
        let cell_len = 1024usize;
        let values: Vec<Vec<u8>> = (0..num_rows)
            .map(|r| {
                let mut v = vec![((r % 251) as u8).wrapping_add(1); cell_len];
                v[0..8].copy_from_slice(&(r as u64).to_le_bytes());
                v
            })
            .collect();
        let refs: Vec<Option<&[u8]>> = values.iter().map(|v| Some(v.as_slice())).collect();
        let mut file_buf = Vec::new();
        let page = append_v20_binary_page(
            &mut file_buf,
            &refs,
            CompressionConfig::new(CompressionScheme::Lz4, None),
        );
        let lz4_buf_size = page.buffer_offsets_and_sizes[1].1;
        let schema = ArrowSchema::new(vec![ArrowField::new(
            "payload",
            DataType::LargeBinary,
            false,
        )]);
        let io = TrackingMemIo::new(file_buf);
        let batches = decode_v20(
            &schema,
            vec![make_v20_column(0, vec![page])],
            io.clone(),
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            num_rows as u32,
            Some(4096),
        )
        .await
        .unwrap();

        assert!(
            batches.len() >= 1000,
            "expected >= 1,000 small batches, got {}",
            batches.len()
        );
        let full_lz4_reads = io
            .read_sizes()
            .into_iter()
            .filter(|&sz| sz == lz4_buf_size)
            .count();
        assert_eq!(
            full_lz4_reads, 1,
            "plain small-batch LZ4 scan must read & decompress the full LZ4 block only once, got {full_lz4_reads}"
        );

        let mut row_cursor = 0usize;
        for b in &batches {
            let arr = b.column(0).as_binary::<i64>();
            for r in 0..b.num_rows() {
                assert_eq!(arr.value(r), values[row_cursor].as_slice());
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);
    }

    #[tokio::test]
    async fn test_v20_nested_list_of_list_large_binary_enforces_exact_leaf_pool_budget() {
        // Reproduces Gate 2 Step 2A Round-5 Finding 1:
        // 1 outer `List<List<LargeBinary>>` row containing 2 inner lists of 800 x 8 KiB
        // uncompressed LargeBinary values (1,600 x 8 KiB = 12.5 MiB total leaf payload).
        // With `batch_size_bytes = 64 KiB`, `max_window_items = 1,024 < 1,600`.
        // Inner `DeferredListPageState` MUST respect `min_rows = 2` so admission sums
        // exact leaf lengths across BOTH inner lists BEFORE any payload I/O:
        //  - Under an 8 MiB explicit pool: returns `Err(NotSupported)` with ZERO payload I/O.
        //  - Under a 16 MiB explicit pool: succeeds with 1-row progress and bit-exact values.
        let inner_lists = 2usize;
        let items_per_inner = 800usize;
        let total_leaf_items = inner_lists * items_per_inner;
        let cell_len = 8 * 1024usize;

        let mut file_buf = Vec::new();
        let outer_offset_page =
            append_v20_list_offsets_page(&mut file_buf, &[Some(inner_lists as u64)]);
        let inner_offset_page = append_v20_list_offsets_page(
            &mut file_buf,
            &[Some(items_per_inner as u64), Some(items_per_inner as u64)],
        );
        let leaf_vals: Vec<Vec<u8>> = (0..total_leaf_items)
            .map(|i| {
                let mut v = vec![((i % 251) as u8).wrapping_add(1); cell_len];
                v[0..8].copy_from_slice(&(i as u64).to_le_bytes());
                v
            })
            .collect();
        let leaf_refs: Vec<Option<&[u8]>> = leaf_vals.iter().map(|v| Some(v.as_slice())).collect();
        let leaf_page = append_v20_binary_page(
            &mut file_buf,
            &leaf_refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );

        let leaf_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let inner_list_field = Arc::new(ArrowField::new("item", DataType::List(leaf_field), true));
        let schema = ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::List(inner_list_field),
            true,
        )]);
        let columns = vec![
            make_v20_column(0, vec![outer_offset_page]),
            make_v20_column(1, vec![inner_offset_page]),
            make_v20_column(2, vec![leaf_page]),
        ];

        // Case A: 8 MiB explicit pool < 12.5 MiB single nested row -> rejected BEFORE payload I/O.
        let io_reject = TrackingMemIo::new(file_buf.clone());
        let err = decode_v20_with_pool(
            &schema,
            columns.clone(),
            io_reject.clone(),
            RequestedRows::Ranges(vec![0..1]),
            16,
            Some(64 * 1024),
            Some(8 * 1024 * 1024),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for 12.5 MiB nested List<List<LargeBinary>> row under 8 MiB pool, got {err:?}"
        );
        assert!(
            io_reject.max_single_read() <= 16 * 1024,
            "nested oversized row must reject on offsets only (zero payload I/O); max_single_read={}",
            io_reject.max_single_read()
        );

        // Case B: 16 MiB explicit pool >= 12.5 MiB single nested row -> succeeds with exact values.
        let io_allow = TrackingMemIo::new(file_buf);
        let batches = decode_v20_with_pool(
            &schema,
            columns,
            io_allow,
            RequestedRows::Ranges(vec![0..1]),
            16,
            Some(64 * 1024),
            Some(16 * 1024 * 1024),
        )
        .await
        .unwrap();
        assert_eq!(batches.len(), 1);
        let outer = batches[0].column(0).as_list::<i32>();
        assert_eq!(outer.len(), 1);
        let inner_arr = outer.value(0);
        let inner = inner_arr.as_list::<i32>();
        assert_eq!(inner.len(), inner_lists);
        for l in 0..inner_lists {
            let leaf_arr = inner.value(l);
            let bins = leaf_arr.as_binary::<i64>();
            assert_eq!(bins.len(), items_per_inner);
            for j in 0..items_per_inner {
                let idx = l * items_per_inner + j;
                assert_eq!(bins.value(j), leaf_vals[idx].as_slice());
            }
        }
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_multi_page_list_lz4_plain_scan_releases_completed_pages() {
        // Reproduces Gate 2 Step 2A Round-5 Finding 2:
        // A `List<LargeBinary>` column backed by 8 LZ4-compressed child pages of 256 KiB each
        // (256 x 1 KiB values per page; 2 MiB total) scanned with `batch_size_bytes = 4096`
        // and NO explicit pool (`pool_budget == u64::MAX`).
        // Verifies BOTH:
        //  (1) Full sequential scan: every LZ4 page is read/decompressed ONCE (reuse preserved),
        //      exact values returned, peak retained LZ4 cache <= 1 page (256 KiB), and final
        //      retained LZ4 cache == 0.
        //  (2) Sparse partial-page scan (reading only rows 0..2 from each 256-row child page so
        //      no page ever reaches EOF): completed pages are STILL evicted immediately on page
        //      drain, keeping peak retained LZ4 cache <= 1 page and final retained == 0!
        let num_pages = 8usize;
        let items_per_page = 256usize;
        let cell_len = 1024usize;
        let single_page_uncompressed = (items_per_page * cell_len) as u64;

        let mut file_buf = Vec::new();
        let mut child_pages = Vec::with_capacity(num_pages);
        let mut lz4_sizes = Vec::with_capacity(num_pages);
        let mut all_vals: Vec<Vec<u8>> = Vec::with_capacity(num_pages * items_per_page);

        for p in 0..num_pages {
            let mut page_vals = Vec::with_capacity(items_per_page);
            for j in 0..items_per_page {
                let global_i = p * items_per_page + j;
                let mut v = vec![((global_i % 251) as u8).wrapping_add(1); cell_len];
                v[0..8].copy_from_slice(&(global_i as u64).to_le_bytes());
                page_vals.push(v);
            }
            let refs: Vec<Option<&[u8]>> = page_vals.iter().map(|v| Some(v.as_slice())).collect();
            let page = append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::Lz4, None),
            );
            lz4_sizes.push(page.buffer_offsets_and_sizes[1].1);
            child_pages.push(page);
            all_vals.extend(page_vals);
        }

        // One parent list row per child item (2,048 single-item lists across 8 child LZ4 pages).
        let total_lists = num_pages * items_per_page;
        let list_offsets_page =
            append_v20_list_offsets_page(&mut file_buf, &vec![Some(1); total_lists]);
        let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, false));
        let schema = ArrowSchema::new(vec![ArrowField::new(
            "blobs",
            DataType::List(item_field),
            false,
        )]);
        let lance_schema = Arc::new(LanceSchema::try_from(&schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![list_offsets_page]),
            make_v20_column(1, child_pages),
        ];

        // Part 1: Full sequential multi-page plain scan (batch_size_bytes = 4096, pool = None).
        {
            let io = TrackingMemIo::new(file_buf.clone());
            let admission =
                V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
            let col_indices = vec![0u32, 1u32];
            let mut scheduler =
                crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                    lance_schema.as_ref(),
                    &col_indices,
                    &columns,
                    &vec![],
                    total_lists as u64,
                    Arc::new(DecoderPlugins::default()),
                    io.clone(),
                    Arc::new(LanceCache::no_cache()),
                    Some(&[0..total_lists as u64]),
                    &FilterExpression::no_filter(),
                    &DecoderConfig::default(),
                    Some(admission.clone()),
                )
                .await
                .unwrap();
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let stream = crate::decoder::create_decode_stream_with_options(
                &lance_schema,
                total_lists as u64,
                total_lists as u32,
                false,
                false,
                false,
                rx,
                Some(4096),
                true,
                false,
                Some(admission.clone()),
            )
            .unwrap();
            scheduler.schedule_range(
                0..total_lists as u64,
                &FilterExpression::no_filter(),
                tx,
                io.clone(),
            );
            let mut stream = stream.map(|t| t.task).buffered(1);
            let mut row_cursor = 0usize;
            let mut batch_count = 0usize;
            while let Some(b) = stream.try_next().await.unwrap() {
                batch_count += 1;
                let lists = b.column(0).as_list::<i32>();
                for r in 0..b.num_rows() {
                    let child = lists.value(r);
                    let bins = child.as_binary::<i64>();
                    assert_eq!(bins.len(), 1);
                    assert_eq!(bins.value(0), all_vals[row_cursor].as_slice());
                    row_cursor += 1;
                }
            }
            assert_eq!(row_cursor, total_lists);
            assert!(
                batch_count >= 500,
                "expected >= 500 small batches, got {batch_count}"
            );

            // Every LZ4 page must be read & decompressed only once.
            let read_sizes = io.read_sizes();
            let full_page_reads = read_sizes
                .iter()
                .filter(|&&sz| lz4_sizes.contains(&sz))
                .count();
            assert_eq!(
                full_page_reads, num_pages,
                "expected 1 full LZ4 read per page ({num_pages} total), got {full_page_reads}"
            );
            // Completed pages MUST have been released while scanning: peak <= 1 page, final == 0.
            assert!(
                admission.codec_pool().peak_retained_lz4_bytes() <= single_page_uncompressed,
                "peak retained LZ4 cache {} exceeded single page {}",
                admission.codec_pool().peak_retained_lz4_bytes(),
                single_page_uncompressed
            );
            assert_eq!(
                admission.codec_pool().retained_lz4_bytes(),
                0,
                "retained LZ4 cache leaked after multi-page plain scan"
            );
        }

        // Part 2: Sparse partial-page multi-page plain scan (only 6 rows per 256-row page,
        // so NO page ever reads its final byte — eviction MUST still release every page!).
        {
            let sparse_ranges: Vec<Range<u64>> = (0..num_pages)
                .map(|p| {
                    let base = (p * items_per_page) as u64;
                    base..base + 6
                })
                .collect();
            let expected_rows: Vec<usize> = sparse_ranges
                .iter()
                .flat_map(|r| r.start as usize..r.end as usize)
                .collect();
            let total_sparse = expected_rows.len() as u64;

            let io = TrackingMemIo::new(file_buf);
            let admission =
                V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(2048));
            let col_indices = vec![0u32, 1u32];
            let mut scheduler =
                crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                    lance_schema.as_ref(),
                    &col_indices,
                    &columns,
                    &vec![],
                    total_lists as u64,
                    Arc::new(DecoderPlugins::default()),
                    io.clone(),
                    Arc::new(LanceCache::no_cache()),
                    Some(&sparse_ranges),
                    &FilterExpression::no_filter(),
                    &DecoderConfig::default(),
                    Some(admission.clone()),
                )
                .await
                .unwrap();
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let stream = crate::decoder::create_decode_stream_with_options(
                &lance_schema,
                total_sparse,
                total_sparse as u32,
                false,
                false,
                false,
                rx,
                Some(2048),
                true,
                false,
                Some(admission.clone()),
            )
            .unwrap();
            scheduler.schedule_ranges(
                &sparse_ranges,
                &FilterExpression::no_filter(),
                tx,
                io.clone(),
            );
            let mut stream = stream.map(|t| t.task).buffered(1);
            let mut cursor = 0usize;
            while let Some(b) = stream.try_next().await.unwrap() {
                let lists = b.column(0).as_list::<i32>();
                for r in 0..b.num_rows() {
                    let child = lists.value(r);
                    let bins = child.as_binary::<i64>();
                    assert_eq!(bins.value(0), all_vals[expected_rows[cursor]].as_slice());
                    cursor += 1;
                }
            }
            assert_eq!(cursor, expected_rows.len());
            assert!(
                admission.codec_pool().peak_retained_lz4_bytes() <= single_page_uncompressed,
                "sparse multi-page scan retained {} B (> 1 page {} B)",
                admission.codec_pool().peak_retained_lz4_bytes(),
                single_page_uncompressed
            );
            assert_eq!(
                admission.codec_pool().retained_lz4_bytes(),
                0,
                "sparse multi-page scan leaked retained LZ4 cache"
            );
        }
    }

    #[tokio::test]
    async fn test_v20_nested_list_affordable_rows_not_rejected_by_lookahead() {
        // Exact Gate 2 Step 2A Round-6 Finding 1 regression:
        // 16 outer `List<List<LargeBinary>>` rows, each containing 1 inner list of
        // 16,384 1-byte `LargeBinary` values (262,144 leaf items across the 16 rows ->
        // ~6 MiB combined metadata > half of an 8 MiB pool, while each individual row
        // needs only 384 KiB of metadata and ~272 KiB of Arrow data).
        // Optional outer lookahead MUST NOT be forwarded as mandatory `min_rows` to the
        // inner list controller and cause a false `NotSupported` rejection.
        let num_outer = 16usize;
        let items_per_inner = 16_384usize;
        let total_leaves = num_outer * items_per_inner;

        let mut file_buf = Vec::new();
        let outer_lens = vec![Some(1u64); num_outer];
        let outer_offset_page = append_v20_list_offsets_page(&mut file_buf, &outer_lens);
        let inner_lens = vec![Some(items_per_inner as u64); num_outer];
        let inner_offset_page = append_v20_list_offsets_page(&mut file_buf, &inner_lens);
        let leaf_vals: Vec<[u8; 1]> = (0..total_leaves)
            .map(|idx| {
                let r = idx / items_per_inner;
                let j = idx % items_per_inner;
                [((r * 31 + j) % 251) as u8]
            })
            .collect();
        let leaf_refs: Vec<Option<&[u8]>> = leaf_vals.iter().map(|v| Some(v.as_slice())).collect();
        let leaf_page = append_v20_binary_page(
            &mut file_buf,
            &leaf_refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );

        let leaf_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let inner_list_field = Arc::new(ArrowField::new("item", DataType::List(leaf_field), true));
        let schema = ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::List(inner_list_field),
            true,
        )]);
        let columns = vec![
            make_v20_column(0, vec![outer_offset_page]),
            make_v20_column(1, vec![inner_offset_page]),
            make_v20_column(2, vec![leaf_page]),
        ];

        // Test with both 64 KiB and 2 MiB batch targets under an 8 MiB explicit pool.
        for batch_budget in [64 * 1024u64, 2 * 1024 * 1024u64] {
            let io = TrackingMemIo::new(file_buf.clone());
            let batches = decode_v20_with_pool(
                &schema,
                columns.clone(),
                io,
                RequestedRows::Ranges(vec![0..num_outer as u64]),
                num_outer as u32,
                Some(batch_budget),
                Some(8 * 1024 * 1024),
            )
            .await
            .expect("individually affordable nested list rows must not be rejected by lookahead");
            let mut row_cursor = 0usize;
            for b in &batches {
                let outer = b.column(0).as_list::<i32>();
                for r in 0..b.num_rows() {
                    let inner_val = outer.value(r);
                    let inner = inner_val.as_list::<i32>();
                    assert_eq!(inner.len(), 1);
                    let leaves_val = inner.value(0);
                    let leaves = leaves_val.as_binary::<i64>();
                    assert_eq!(leaves.len(), items_per_inner);
                    assert_eq!(leaves.value(0), &[((row_cursor * 31) % 251) as u8]);
                    assert_eq!(
                        leaves.value(items_per_inner - 1),
                        &[((row_cursor * 31 + items_per_inner - 1) % 251) as u8]
                    );
                    row_cursor += 1;
                }
            }
            assert_eq!(row_cursor, num_outer);
        }
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_sparse_lz4_single_batch_bounds_memory_and_detaches_slices() {
        // Exact Gate 2 Step 2A Round-6 Finding 2 regression:
        // 1) Verify `extract_lz4_ranges` detaches sparse slices from an 8 MiB page so
        //    dropping the cache immediately releases the 8 MiB allocation.
        let backing = vec![0xABu8; 8 * 1024 * 1024];
        let shared = Bytes::from(backing);
        let shared_start = shared.as_ptr() as usize;
        let shared_end = shared_start + shared.len();
        let extracted = extract_lz4_ranges(&shared, &[4096..8192]).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].len(), 4096);
        let slice_ptr = extracted[0].as_ptr() as usize;
        assert!(
            slice_ptr < shared_start || slice_ptr >= shared_end,
            "sparse 4 KiB LZ4 output still pins the 8 MiB decompressed page allocation!"
        );
        assert!(
            shared.is_unique(),
            "8 MiB LZ4 cache buffer still has extra references from sparse output slice!"
        );

        // 2) End-to-end multi-page sparse LZ4 list read within ONE single batch:
        // 48 distinct 1 MiB uncompressed LZ4 child pages (48 MiB total > 32 MiB plain-scan
        // LZ4 cache cap). Select one 4 KiB value from every page inside one 512 KiB batch
        // (192 KiB payload total). Peak retained LZ4 cache must stay bounded (never 48 MiB)
        // and drop to 0 on completion, with exact output values across all 48 pages.
        let num_pages = 48usize;
        let items_per_page = 256usize;
        let val_len = 4096usize;
        let total_items = num_pages * items_per_page;

        let mut file_buf = Vec::<u8>::new();
        let mut child_pages = Vec::with_capacity(num_pages);
        let mut expected_vals = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let page_vals: Vec<Vec<u8>> = (0..items_per_page)
                .map(|i| {
                    let mut v = vec![((p * 7 + i) % 251) as u8; val_len];
                    v[0..8].copy_from_slice(&(p as u64).to_le_bytes());
                    v[8..16].copy_from_slice(&(i as u64).to_le_bytes());
                    v
                })
                .collect();
            expected_vals.push(page_vals[0].clone());
            let refs: Vec<Option<&[u8]>> = page_vals.iter().map(|v| Some(v.as_slice())).collect();
            child_pages.push(append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::Lz4, None),
            ));
        }

        let parent_lens = vec![Some(1u64); total_items];
        let parent_page = append_v20_list_offsets_page(&mut file_buf, &parent_lens);

        let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "blobs",
            DataType::List(item_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let child_col = make_v20_column(1, child_pages);
        let columns = vec![make_v20_column(0, vec![parent_page]), child_col.clone()];

        let sparse_ranges: Vec<Range<u64>> = (0..num_pages)
            .map(|p| {
                let idx = (p * items_per_page) as u64;
                idx..idx + 1
            })
            .collect();

        // Part 2A: Force ALL 48 distinct 1 MiB LZ4 child pages to load inside ONE single
        // `load_payload_for_range(0, 48)` call (simulating worst-case multi-page fan-out
        // within a single batch): bounded concurrency + compact detached slices + plain-scan
        // LZ4 byte cap MUST keep `peak_retained_lz4_bytes` strictly below 48 MiB and release
        // everything to 0 on `clear()`.
        {
            let io_fanout = TrackingMemIo::new(file_buf.clone());
            let child_admission =
                V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(512 * 1024));
            let leaf_schema =
                ArrowSchema::new(vec![ArrowField::new("item", DataType::LargeBinary, true)]);
            let leaf_lance =
                Arc::new(lance_core::datatypes::Schema::try_from(&leaf_schema).unwrap());
            let leaf_cols = vec![Arc::new(crate::decoder::ColumnInfo::new(
                0,
                child_col.page_infos.clone(),
                vec![],
                child_col.encoding.clone(),
            ))];
            let mut leaf_sched =
                crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                    leaf_lance.as_ref(),
                    &[0u32],
                    &leaf_cols,
                    &vec![],
                    total_items as u64,
                    Arc::new(DecoderPlugins::default()),
                    io_fanout.clone(),
                    Arc::new(LanceCache::no_cache()),
                    Some(&sparse_ranges),
                    &FilterExpression::no_filter(),
                    &DecoderConfig::default(),
                    Some(child_admission.clone()),
                )
                .await
                .unwrap();
            let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
            leaf_sched.schedule_ranges(
                &sparse_ranges,
                &FilterExpression::no_filter(),
                tx,
                io_fanout.clone(),
            );
            child_admission
                .ensure_offsets_loaded_for_range(0, num_pages as u64)
                .await
                .unwrap();
            child_admission
                .load_payload_for_range(0, num_pages as u64)
                .await
                .unwrap();
            // Each sparse page hits `end_row == self.num_rows` inside `load_payload_prefix`,
            // releasing its LZ4 cache immediately after extracting its compact detached 4 KiB
            // slice. Peak retained bytes stay <= 1 chunk (`MAX_CONCURRENT_V20_PAGE_LOADS` * 1 MiB)
            // and drop to 0 even before `clear()`.
            let bound = (MAX_CONCURRENT_V20_PAGE_LOADS as u64) * 1024 * 1024;
            assert!(
                child_admission.codec_pool().peak_retained_lz4_bytes() <= bound,
                "single-batch 48-page LZ4 fan-out retained {} B > bound {} B (total = {} B)",
                child_admission.codec_pool().peak_retained_lz4_bytes(),
                bound,
                num_pages * items_per_page * val_len
            );
            assert_eq!(
                child_admission.codec_pool().retained_lz4_bytes(),
                0,
                "sparse completed pages must release their LZ4 caches immediately on final row"
            );
            child_admission.clear();
        }

        // Part 2B: End-to-end sparse `List<LargeBinary>` scan across all 48 distinct 1 MiB
        // LZ4 pages verifies exact values, bounded page fan-out (`peak_retained_lz4_bytes <= 1 MiB`),
        // and zero retained LZ4 cache on completion.
        let io = TrackingMemIo::new(file_buf);
        let admission =
            V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(512 * 1024));
        let col_indices = vec![0u32, 1u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                total_items as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                Some(&sparse_ranges),
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_pages as u64,
            num_pages as u32,
            false,
            false,
            false,
            rx,
            Some(512 * 1024),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_ranges(
            &sparse_ranges,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut seen = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            let lists = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let child = lists.value(r);
                let bins = child.as_binary::<i64>();
                assert_eq!(bins.len(), 1);
                assert_eq!(bins.value(0), expected_vals[seen].as_slice());
                seen += 1;
            }
        }
        assert_eq!(seen, num_pages);
        assert!(
            admission.codec_pool().peak_retained_lz4_bytes() <= (items_per_page * val_len) as u64,
            "end-to-end sparse list scan retained {} B (> 1 page {} B)",
            admission.codec_pool().peak_retained_lz4_bytes(),
            items_per_page * val_len
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "sparse multi-page LZ4 scan leaked retained LZ4 cache"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_multi_column_lz4_plain_scan_preserves_active_page_reuse() {
        // Exact Gate 2 Step 2A Round-7 regression:
        // 8 `LargeBinary` columns, each containing one 8 MiB uncompressed LZ4 page
        // (1,024 x 8 KiB values -> 64 MiB active across 8 columns), plain scan with
        // `batch_size = 8` and `batch_size_bytes = 1 MiB` (128 batches).
        // Every active column MUST retain its page across all 128 batches (`full_lz4_reads == 8`,
        // matching baseline, NOT 516!) and release all caches (`retained_lz4_bytes == 0`) at EOF.
        let num_cols = 8usize;
        let num_rows = 1024usize;
        let val_len = 8 * 1024usize;

        let mut file_buf = Vec::<u8>::new();
        let mut columns = Vec::with_capacity(num_cols);
        let mut fields = Vec::with_capacity(num_cols);
        let mut lz4_buf_sizes = Vec::with_capacity(num_cols);

        for c in 0..num_cols {
            let col_vals: Vec<Vec<u8>> = (0..num_rows)
                .map(|r| {
                    let mut v = vec![((c * 29 + r) % 251) as u8; val_len];
                    v[0..8].copy_from_slice(&(c as u64).to_le_bytes());
                    v[8..16].copy_from_slice(&(r as u64).to_le_bytes());
                    v
                })
                .collect();
            let refs: Vec<Option<&[u8]>> = col_vals.iter().map(|v| Some(v.as_slice())).collect();
            let page = append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::Lz4, None),
            );
            lz4_buf_sizes.push(page.buffer_offsets_and_sizes[1].1);
            columns.push(make_v20_column(c as u32, vec![page]));
            fields.push(ArrowField::new(
                format!("c{c}"),
                DataType::LargeBinary,
                false,
            ));
        }

        let arrow_schema = ArrowSchema::new(fields);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let io = TrackingMemIo::new(file_buf);
        let admission =
            V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(1024 * 1024));
        let col_indices: Vec<u32> = (0..num_cols as u32).collect();
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            8,
            false,
            false,
            false,
            rx,
            Some(1024 * 1024),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut row_cursor = 0usize;
        let mut batch_count = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            batch_count += 1;
            for r in 0..b.num_rows() {
                for c in 0..num_cols {
                    let val = b.column(c).as_binary::<i64>().value(r);
                    assert_eq!(val.len(), val_len);
                    assert_eq!(&val[0..8], &(c as u64).to_le_bytes());
                    assert_eq!(&val[8..16], &(row_cursor as u64).to_le_bytes());
                }
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);
        assert_eq!(batch_count, 128);

        let full_lz4_reads = io
            .read_sizes()
            .into_iter()
            .filter(|sz| lz4_buf_sizes.contains(sz))
            .count();
        assert_eq!(
            full_lz4_reads, num_cols,
            "8-column 8 MiB LZ4 plain scan must read each page exactly once ({num_cols}), got {full_lz4_reads}"
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "multi-column LZ4 plain scan must release all cached pages at EOF"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_list_sliding_window_preserves_same_physical_lz4_page_reuse() {
        // Exact Gate 2 Step 2A Round-8 Finding 1 regression:
        // `List<LargeBinary>` containing 65,536 single-item rows of 128 B inside ONE single
        // 8 MiB uncompressed LZ4 child page, scanned with `batch_size_bytes = 4096`.
        // Parent list offset windows hold 32,768 rows -> 2 sliding child windows across the
        // SAME physical LZ4 page. `clear_except` MUST keep that physical page's LZ4 cache
        // warm across all windows (`full_lz4_reads == 1`, NOT 2!), and release it at EOF.
        let num_rows = 65_536usize;
        let val_len = 128usize;
        let vals: Vec<Vec<u8>> = (0..num_rows)
            .map(|r| {
                let mut v = vec![((r % 251) as u8).wrapping_add(1); val_len];
                v[0..8].copy_from_slice(&(r as u64).to_le_bytes());
                v
            })
            .collect();
        let refs: Vec<Option<&[u8]>> = vals.iter().map(|v| Some(v.as_slice())).collect();

        let mut file_buf = Vec::<u8>::new();
        let parent_lens = vec![Some(1u64); num_rows];
        let parent_page = append_v20_list_offsets_page(&mut file_buf, &parent_lens);
        let child_page = append_v20_binary_page(
            &mut file_buf,
            &refs,
            CompressionConfig::new(CompressionScheme::Lz4, None),
        );
        let lz4_buf_size = child_page.buffer_offsets_and_sizes[1].1;

        let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "blobs",
            DataType::List(item_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![parent_page]),
            make_v20_column(1, vec![child_page]),
        ];

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
        let col_indices = vec![0u32, 1u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            num_rows as u32,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut row_cursor = 0usize;
        let mut batch_count = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            batch_count += 1;
            let lists = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let child = lists.value(r);
                let bins = child.as_binary::<i64>();
                assert_eq!(bins.len(), 1);
                assert_eq!(bins.value(0), vals[row_cursor].as_slice());
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);
        assert!(
            batch_count >= 2000,
            "expected >= 2,000 small batches across 32 sliding windows, got {batch_count}"
        );

        let full_lz4_reads = io
            .read_sizes()
            .into_iter()
            .filter(|&sz| sz == lz4_buf_size)
            .count();
        assert_eq!(
            full_lz4_reads, 1,
            "8,192-row list scan across 32 sliding windows of one 8 MiB LZ4 page must read the page ONCE, got {full_lz4_reads}"
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "LZ4 cache leaked at EOF after sliding-window list scan"
        );
    }

    #[cfg(feature = "zstd")]
    #[tokio::test]
    async fn test_v20_sparse_zstd_list_across_many_pages_releases_cursors() {
        // Exact Gate 2 Step 2A Round-8 Finding 2 regression:
        // Sparse plain `List<LargeBinary>` scan selecting ONLY the first 4 KiB value from
        // each of 64 distinct incompressible Zstd child pages (each 256 KiB uncompressed,
        // so NO page ever reaches Zstd EOF). Retained Zstd cursors MUST be released as each
        // sparse page finishes (not accumulated across all 64 pages in `items_scheduler`).
        let num_pages = 64usize;
        let items_per_page = 64usize;
        let val_len = 4096usize;
        let total_items = num_pages * items_per_page;

        let mut file_buf = Vec::<u8>::new();
        let mut child_pages = Vec::with_capacity(num_pages);
        let mut expected_vals = Vec::with_capacity(num_pages);

        for p in 0..num_pages {
            let page_vals: Vec<Vec<u8>> = (0..items_per_page)
                .map(|i| {
                    let mut v = vec![0u8; val_len];
                    let mut x = ((p as u64) << 16)
                        .wrapping_add(i as u64)
                        .wrapping_add(0x9E37_79B9_7F4A_7C15);
                    for chunk in v.as_chunks_mut::<8>().0 {
                        x ^= x >> 12;
                        x ^= x << 25;
                        x ^= x >> 27;
                        *chunk = x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
                    }
                    v[0..8].copy_from_slice(&(p as u64).to_le_bytes());
                    v
                })
                .collect();
            expected_vals.push(page_vals[0].clone());
            let refs: Vec<Option<&[u8]>> = page_vals.iter().map(|v| Some(v.as_slice())).collect();
            child_pages.push(append_v20_binary_page(
                &mut file_buf,
                &refs,
                CompressionConfig::new(CompressionScheme::Zstd, Some(1)),
            ));
        }

        let parent_lens = vec![Some(1u64); total_items];
        let parent_page = append_v20_list_offsets_page(&mut file_buf, &parent_lens);

        let item_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "blobs",
            DataType::List(item_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![parent_page]),
            make_v20_column(1, child_pages),
        ];

        let sparse_ranges: Vec<Range<u64>> = (0..num_pages)
            .map(|p| {
                let idx = (p * items_per_page) as u64;
                idx..idx + 1
            })
            .collect();
        let io = TrackingMemIo::new(file_buf);
        let admission =
            V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(64 * 1024));
        let col_indices = vec![0u32, 1u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                total_items as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                Some(&sparse_ranges),
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_pages as u64,
            num_pages as u32,
            false,
            false,
            false,
            rx,
            Some(64 * 1024),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_ranges(
            &sparse_ranges,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut seen = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            let lists = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let child = lists.value(r);
                let bins = child.as_binary::<i64>();
                assert_eq!(bins.len(), 1);
                assert_eq!(bins.value(0), expected_vals[seen].as_slice());
                seen += 1;
            }
        }
        assert_eq!(seen, num_pages);

        // If all 64 Zstd cursors were retained (each >= 256 KiB window + 64 KiB chunk = 320 KiB),
        // `peak_total_bytes` would exceed 20 MiB. Releasing each finished sparse page immediately
        // keeps peak codec+payload bytes strictly bounded (<= 4 MiB) and final used_codec_bytes == 0.
        assert!(
            admission.codec_pool().peak_total_bytes() <= 4 * 1024 * 1024,
            "sparse multi-page Zstd list scan accumulated {} B (> 4 MiB) in retained cursors",
            admission.codec_pool().peak_total_bytes()
        );
        assert_eq!(
            admission.codec_pool().used_codec_bytes(),
            0,
            "sparse multi-page Zstd list scan leaked retained Zstd cursors at EOF"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_nested_list_sliding_window_preserves_same_physical_lz4_page_reuse() {
        // Exact Gate 2 Step 2A Round-9 Finding 1 regression:
        // `List<List<LargeBinary>>` containing 8,192 single-item rows of 1 KiB sharing ONE
        // single 8 MiB uncompressed LZ4 leaf page, scanned with `batch_size_bytes = 4096`.
        // Outer nested-list child windows hold <= 682 items -> 12+ sliding outer windows
        // crossing the SAME physical leaf LZ4 page. Recursive cache handoff MUST read the
        // leaf LZ4 page ONCE (`full_lz4_reads == 1`) and release it to 0 at EOF.
        let num_rows = 8_192usize;
        let val_len = 1024usize;
        let vals: Vec<Vec<u8>> = (0..num_rows)
            .map(|r| {
                let mut v = vec![((r % 251) as u8).wrapping_add(1); val_len];
                v[0..8].copy_from_slice(&(r as u64).to_le_bytes());
                v
            })
            .collect();
        let refs: Vec<Option<&[u8]>> = vals.iter().map(|v| Some(v.as_slice())).collect();

        let mut file_buf = Vec::<u8>::new();
        let outer_lens = vec![Some(1u64); num_rows];
        let inner_lens = vec![Some(1u64); num_rows];
        let outer_page = append_v20_list_offsets_page(&mut file_buf, &outer_lens);
        let inner_page = append_v20_list_offsets_page(&mut file_buf, &inner_lens);
        let leaf_page = append_v20_binary_page(
            &mut file_buf,
            &refs,
            CompressionConfig::new(CompressionScheme::Lz4, None),
        );
        let lz4_buf_size = leaf_page.buffer_offsets_and_sizes[1].1;

        let leaf_field = Arc::new(ArrowField::new("item", DataType::LargeBinary, true));
        let inner_field = Arc::new(ArrowField::new("item", DataType::List(leaf_field), true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::List(inner_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![outer_page]),
            make_v20_column(1, vec![inner_page]),
            make_v20_column(2, vec![leaf_page]),
        ];

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
        let col_indices = vec![0u32, 1u32, 2u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            num_rows as u32,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut row_cursor = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            let outer = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let inner_arr = outer.value(r);
                let inner = inner_arr.as_list::<i32>();
                assert_eq!(inner.len(), 1);
                let leaf_arr = inner.value(0);
                let bins = leaf_arr.as_binary::<i64>();
                assert_eq!(bins.len(), 1);
                assert_eq!(bins.value(0), vals[row_cursor].as_slice());
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);

        let full_lz4_reads = io
            .read_sizes()
            .into_iter()
            .filter(|&sz| sz == lz4_buf_size)
            .count();
        assert_eq!(
            full_lz4_reads, 1,
            "nested List<List<LargeBinary>> across multiple outer windows of one 8 MiB LZ4 page must read the leaf page ONCE, got {full_lz4_reads}"
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "nested list scan leaked retained LZ4 cache at EOF"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_sparse_compressed_fixed_width_list_bounds_lz4_cache() {
        // Exact Gate 2 Step 2A Round-9 Finding 2 regression:
        // Sparse `List<UInt8>` selecting 1 byte from each of 64 distinct 256 KiB LZ4 child
        // pages (16 MiB total uncompressed). Routing compressed fixed-width child pages
        // through `DeferredFixedWidthPageState` bounds concurrent/retained LZ4 caches and
        // releases every completed page immediately (`peak_retained_lz4_bytes <= 1 MiB`,
        // final `retained_lz4_bytes == 0`).
        let num_pages = 64usize;
        let items_per_page = 256 * 1024usize;
        let lz4_cfg = CompressionConfig::new(CompressionScheme::Lz4, None);
        let compressor = GeneralBufferCompressor::get_compressor(lz4_cfg).unwrap();

        let mut file_buf = Vec::<u8>::new();
        let mut child_pages = Vec::with_capacity(num_pages);
        let mut expected = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            let mut raw = vec![((p * 7 + 3) & 0xFF) as u8; items_per_page];
            let first = ((p * 13 + 17) & 0xFF) as u8;
            raw[0] = first;
            expected.push(first);
            let mut comp = Vec::new();
            compressor.compress(&raw, &mut comp).unwrap();
            let pos = file_buf.len() as u64;
            file_buf.extend_from_slice(&comp);
            let size = file_buf.len() as u64 - pos;
            child_pages.push(PageInfo {
                num_rows: items_per_page as u64,
                priority: 0,
                encoding: PageEncoding::Legacy(ProtobufUtils::flat_encoding(8, 0, Some(lz4_cfg))),
                buffer_offsets_and_sizes: Arc::from([(pos, size)]),
            });
        }
        // Build 2 parent rows per child page: row `2*p` selects byte 0 (len = 1),
        // row `2*p + 1` covers the remaining `items_per_page - 1` bytes. Selecting only
        // even parent rows reads 1 byte from each of the 64 distinct 256 KiB LZ4 pages.
        let mut parent_lens = Vec::with_capacity(num_pages * 2);
        for _ in 0..num_pages {
            parent_lens.push(Some(1u64));
            parent_lens.push(Some((items_per_page - 1) as u64));
        }
        let parent_page = append_v20_list_offsets_page(&mut file_buf, &parent_lens);

        let item_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "bytes",
            DataType::List(item_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![parent_page]),
            make_v20_column(1, child_pages),
        ];
        let sparse_ranges: Vec<Range<u64>> = (0..num_pages)
            .map(|p| {
                let idx = (p * 2) as u64;
                idx..idx + 1
            })
            .collect();

        let io = TrackingMemIo::new(file_buf);
        let admission =
            V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(64 * 1024));
        let col_indices = vec![0u32, 1u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                (num_pages * 2) as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                Some(&sparse_ranges),
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_pages as u64,
            num_pages as u32,
            false,
            false,
            false,
            rx,
            Some(64 * 1024),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_ranges(
            &sparse_ranges,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut seen = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            let lists = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let child = lists.value(r);
                let vals = child.as_primitive::<arrow_array::types::UInt8Type>();
                assert_eq!(vals.len(), 1);
                assert_eq!(vals.value(0), expected[seen]);
                seen += 1;
            }
        }
        assert_eq!(seen, num_pages);

        assert!(
            admission.codec_pool().peak_retained_lz4_bytes() <= (items_per_page as u64) * 4,
            "sparse compressed List<UInt8> retained {} B (> 4 pages = {} B out of 16 MiB)",
            admission.codec_pool().peak_retained_lz4_bytes(),
            items_per_page * 4
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "sparse compressed List<UInt8> leaked retained LZ4 cache at EOF"
        );
    }

    #[tokio::test]
    async fn test_v20_budgeted_blob_descriptions_loads_metadata_before_sizing() {
        // Exact Gate 2 Step 2A Round-10 Finding 1 regression:
        // A nonempty V2.0 blob column read with `batch_size_bytes` MUST report
        // `loaded_metadata_rows_from == 0` until `DeferredBlobDescriptions::ensure_offsets_loaded`
        // finishes, so Phase 1 initializes descriptions before Phase 2 calls `prefix_decoded_bytes`.
        let num_rows = 4usize;
        let blob_len = 4096usize;
        let blobs: Vec<Vec<u8>> = (0..num_rows)
            .map(|r| {
                let mut v = vec![((r * 29 + 7) & 0xFF) as u8; blob_len];
                v[0..8].copy_from_slice(&(r as u64).to_le_bytes());
                v
            })
            .collect();

        let mut file_buf = Vec::<u8>::new();
        let mut packed_desc = Vec::<u8>::with_capacity(num_rows * 16);
        for b in &blobs {
            let pos = file_buf.len() as u64;
            file_buf.extend_from_slice(b);
            packed_desc.extend_from_slice(&pos.to_le_bytes());
            packed_desc.extend_from_slice(&(b.len() as u64).to_le_bytes());
        }
        let desc_pos = file_buf.len() as u64;
        file_buf.extend_from_slice(&packed_desc);
        let desc_size = packed_desc.len() as u64;

        let inner_u64 = ProtobufUtils::flat_encoding(64, 0, None);
        let packed_enc = crate::format::pb::ArrayEncoding {
            array_encoding: Some(
                crate::format::pb::array_encoding::ArrayEncoding::PackedStruct(
                    crate::format::pb::PackedStruct {
                        inner: vec![inner_u64.clone(), inner_u64],
                        buffer: Some(crate::format::pb::Buffer {
                            buffer_index: 0,
                            buffer_type: crate::format::pb::buffer::BufferType::Page as i32,
                        }),
                    },
                ),
            ),
        };
        let desc_page = PageInfo {
            num_rows: num_rows as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(packed_enc),
            buffer_offsets_and_sizes: Arc::from([(desc_pos, desc_size)]),
        };
        let blob_col_enc = crate::format::pb::ColumnEncoding {
            column_encoding: Some(crate::format::pb::column_encoding::ColumnEncoding::Blob(
                Box::new(crate::format::pb::Blob {
                    inner: Some(Box::new(crate::format::pb::ColumnEncoding {
                        column_encoding: Some(
                            crate::format::pb::column_encoding::ColumnEncoding::Values(()),
                        ),
                    })),
                }),
            )),
        };
        let col = Arc::new(crate::decoder::ColumnInfo::new(
            0,
            Arc::from([desc_page]),
            vec![],
            blob_col_enc,
        ));

        let mut meta = std::collections::HashMap::new();
        meta.insert("lance-encoding:blob".to_string(), "true".to_string());
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(meta),
        ]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &[0u32],
                &[col],
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            num_rows as u32,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut seen = 0usize;
        let mut batches = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            batches += 1;
            let arr = b.column(0).as_binary::<i64>();
            for r in 0..b.num_rows() {
                assert_eq!(arr.value(r), blobs[seen].as_slice());
                seen += 1;
            }
        }
        assert_eq!(seen, num_rows);
        assert!(
            batches >= num_rows,
            "expected 4 KiB budgeted blob scan to split 4 x 4 KiB blobs into >= 4 batches, got {batches}"
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn test_v20_nested_fixed_width_list_sliding_window_preserves_lz4_reuse() {
        // Exact Gate 2 Step 2A Round-10 Finding 2 regression:
        // `List<List<UInt8>>` with 8,192 rows x 1 inner list x 1 KiB sharing ONE 8 MiB
        // LZ4 leaf page (`batch_size_bytes = 4096`). Outer windows cross 13+ slides; inner
        // list MUST discover and hand off the shared leaf LZ4 cache (`full_lz4_reads == 1`,
        // final `retained_lz4_bytes == 0`).
        let num_rows = 8_192usize;
        let inner_len = 1024usize;
        let total_bytes = num_rows * inner_len;
        let mut raw = vec![0u8; total_bytes];
        for r in 0..num_rows {
            let start = r * inner_len;
            raw[start..start + inner_len].fill(((r % 251) as u8).wrapping_add(1));
            raw[start..start + 8].copy_from_slice(&(r as u64).to_le_bytes());
        }
        let lz4_cfg = CompressionConfig::new(CompressionScheme::Lz4, None);
        let compressor = GeneralBufferCompressor::get_compressor(lz4_cfg).unwrap();
        let mut comp = Vec::new();
        compressor.compress(&raw, &mut comp).unwrap();

        let mut file_buf = Vec::<u8>::new();
        let outer_lens = vec![Some(1u64); num_rows];
        let inner_lens = vec![Some(inner_len as u64); num_rows];
        let outer_page = append_v20_list_offsets_page(&mut file_buf, &outer_lens);
        let inner_page = append_v20_list_offsets_page(&mut file_buf, &inner_lens);
        let leaf_pos = file_buf.len() as u64;
        file_buf.extend_from_slice(&comp);
        let lz4_buf_size = comp.len() as u64;
        let leaf_page = PageInfo {
            num_rows: total_bytes as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(ProtobufUtils::flat_encoding(8, 0, Some(lz4_cfg))),
            buffer_offsets_and_sizes: Arc::from([(leaf_pos, lz4_buf_size)]),
        };

        let leaf_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));
        let inner_field = Arc::new(ArrowField::new("item", DataType::List(leaf_field), true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "nested_u8",
            DataType::List(inner_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![outer_page]),
            make_v20_column(1, vec![inner_page]),
            make_v20_column(2, vec![leaf_page]),
        ];

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
        let col_indices = vec![0u32, 1u32, 2u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            num_rows as u32,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut row_cursor = 0usize;
        while let Some(b) = stream.try_next().await.unwrap() {
            let outer = b.column(0).as_list::<i32>();
            for r in 0..b.num_rows() {
                let inner_arr = outer.value(r);
                let inner = inner_arr.as_list::<i32>();
                assert_eq!(inner.len(), 1);
                let leaf_arr = inner.value(0);
                let vals = leaf_arr
                    .as_primitive::<arrow_array::types::UInt8Type>()
                    .values();
                let start = row_cursor * inner_len;
                assert_eq!(vals.as_ref(), &raw[start..start + inner_len]);
                row_cursor += 1;
            }
        }
        assert_eq!(row_cursor, num_rows);

        let full_lz4_reads = io
            .read_sizes()
            .into_iter()
            .filter(|&sz| sz == lz4_buf_size)
            .count();
        assert_eq!(
            full_lz4_reads, 1,
            "nested List<List<UInt8>> across 13+ outer windows of one 8 MiB LZ4 leaf page must read the leaf page ONCE, got {full_lz4_reads}"
        );
        assert_eq!(
            admission.codec_pool().retained_lz4_bytes(),
            0,
            "nested fixed-width list scan leaked retained LZ4 cache at EOF"
        );
    }

    #[tokio::test]
    async fn test_v20_plain_scan_prefetch_bounded_to_256_rows_regardless_of_batch_size() {
        // Exact Gate 2 Step 2A Round-10 Finding 3 regression:
        // With 1,024 rows of 1 KiB `List<UInt8>`, `batch_size = 1024`, and
        // `batch_size_bytes = 4096`, pulling ONLY the first batch (3 rows) and cancelling
        // MUST NOT prefetch 1,023 rows (<= 256 rows = 256 KiB of payload read).
        let num_rows = 1024usize;
        let row_len = 1024usize;
        let mut raw = vec![0u8; num_rows * row_len];
        for r in 0..num_rows {
            let start = r * row_len;
            raw[start..start + row_len].fill((r & 0xFF) as u8);
            raw[start..start + 8].copy_from_slice(&(r as u64).to_le_bytes());
        }
        let mut file_buf = Vec::<u8>::new();
        let parent_lens = vec![Some(row_len as u64); num_rows];
        let parent_page = append_v20_list_offsets_page(&mut file_buf, &parent_lens);
        let child_page = append_v20_u8_page(&mut file_buf, &raw);

        let item_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "bytes",
            DataType::List(item_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![parent_page]),
            make_v20_column(1, vec![child_page]),
        ];

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(4096));
        let col_indices = vec![0u32, 1u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            num_rows as u32,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let first = stream.try_next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 3);
        drop(stream);

        // Parent offsets are 1,024 * 8 B = 8 KiB; speculative payload prefetch MUST stay
        // <= 256 rows (256 KiB), never reading the full 1,024 KiB payload on batch 1.
        let total_read_bytes: u64 = io.read_sizes().into_iter().sum();
        assert!(
            total_read_bytes <= 256 * 1024 + 16 * 1024,
            "first-batch speculative prefetch read {total_read_bytes} B (> 256 rows + 16 KiB offsets)"
        );
    }

    #[tokio::test]
    async fn test_v20_nested_uncompressed_fixed_list_boundary_crossing_releases_chunks() {
        // Regression: inside a `List<List<UInt8>>` child window, an uncompressed `UInt8`
        // leaf page (> 64 KiB) MUST NOT read ahead across parent-list boundaries or retain
        // partially overlapped chunks in `DeferredFixedWidthPageState::chunks`.
        let num_rows = 256usize;
        let item_len = 1000usize; // 256,000 bytes total; crosses 64 KiB mid-list at row 65
        let mut raw = vec![0u8; num_rows * item_len];
        for r in 0..num_rows {
            let start = r * item_len;
            raw[start..start + item_len].fill((r & 0xFF) as u8);
            raw[start..start + 8].copy_from_slice(&(r as u64).to_le_bytes());
        }
        let mut file_buf = Vec::<u8>::new();
        let outer_lens = vec![Some(1u64); num_rows];
        let inner_lens = vec![Some(item_len as u64); num_rows];
        let outer_page = append_v20_list_offsets_page(&mut file_buf, &outer_lens);
        let inner_page = append_v20_list_offsets_page(&mut file_buf, &inner_lens);
        let leaf_page = append_v20_u8_page(&mut file_buf, &raw);

        let leaf_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));
        let inner_field = Arc::new(ArrowField::new("item", DataType::List(leaf_field), true));
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "nested",
            DataType::List(inner_field),
            true,
        )]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![
            make_v20_column(0, vec![outer_page]),
            make_v20_column(1, vec![inner_page]),
            make_v20_column(2, vec![leaf_page]),
        ];

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_and_pool(
            4096,
            Some(256 * 1024),
        ));
        let col_indices = vec![0u32, 1u32, 2u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                num_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            num_rows as u64,
            16,
            false,
            false,
            false,
            rx,
            Some(4096),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_range(
            0..num_rows as u64,
            &FilterExpression::no_filter(),
            tx,
            io.clone(),
        );
        let mut stream = stream.map(|t| t.task).buffered(1);
        let mut decoded_rows = 0usize;
        while let Some(batch) = stream.try_next().await.unwrap() {
            let outer = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::ListArray>()
                .unwrap();
            for i in 0..outer.len() {
                let inner_arr = outer.value(i);
                let inner = inner_arr
                    .as_any()
                    .downcast_ref::<arrow_array::ListArray>()
                    .unwrap();
                let leaf_arr = inner.value(0);
                let bytes = leaf_arr
                    .as_any()
                    .downcast_ref::<arrow_array::UInt8Array>()
                    .unwrap();
                assert_eq!(bytes.len(), item_len);
                let tag = u64::from_le_bytes(bytes.values()[0..8].try_into().unwrap());
                assert_eq!(tag, decoded_rows as u64);
                decoded_rows += 1;
            }
        }
        assert_eq!(decoded_rows, num_rows);
        assert_eq!(admission.live_payload_bytes(), 0);
        // Peak live payload MUST stay tightly bounded (never accumulating leaked 64 KiB chunks).
        assert!(
            admission.peak_live_payload_bytes() <= 16 * 1024,
            "nested uncompressed List<List<UInt8>> peak live payload {} B exceeded 16 KiB",
            admission.peak_live_payload_bytes()
        );
    }

    #[tokio::test]
    async fn test_v20_sparse_uncompressed_fixed_width_bounds_first_batch_reads() {
        // Regression: a sparse selection of disjoint 1-byte `UInt8` rows MUST NOT trigger
        // eager full-page scheduling or 64 KiB (65,536-row) read-ahead before batch 1.
        let page_rows = 2048usize * 64;
        let raw: Vec<u8> = (0..page_rows).map(|i| (i & 0xFF) as u8).collect();
        let mut file_buf = Vec::<u8>::new();
        let page = append_v20_u8_page(&mut file_buf, &raw);

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("b", DataType::UInt8, false)]);
        let lance_schema =
            Arc::new(lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap());
        let columns = vec![make_v20_column(0, vec![page])];

        // 2,048 disjoint single-byte ranges spaced 64 bytes apart (total 2 KiB <= 64 KiB).
        let ranges: Vec<Range<u64>> = (0..2048u64).map(|i| (i * 64)..(i * 64 + 1)).collect();
        let total_selected = ranges.len() as u64;

        let io = TrackingMemIo::new(file_buf);
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_size_bytes(16));
        let col_indices = vec![0u32];
        let mut scheduler =
            crate::decoder::DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
                lance_schema.as_ref(),
                &col_indices,
                &columns,
                &vec![],
                page_rows as u64,
                Arc::new(DecoderPlugins::default()),
                io.clone(),
                Arc::new(LanceCache::no_cache()),
                None,
                &FilterExpression::no_filter(),
                &DecoderConfig::default(),
                Some(admission.clone()),
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = crate::decoder::create_decode_stream_with_options(
            &lance_schema,
            total_selected,
            1024,
            false,
            false,
            false,
            rx,
            Some(16),
            true,
            false,
            Some(admission.clone()),
        )
        .unwrap();
        scheduler.schedule_ranges(&ranges, &FilterExpression::no_filter(), tx, io.clone());
        let mut stream = stream.map(|t| t.task).buffered(1);
        let first = stream.try_next().await.unwrap().unwrap();
        assert!(first.num_rows() > 0 && first.num_rows() <= 16);
        drop(stream);

        let read_count = io.read_sizes().len();
        assert!(
            read_count <= PLAIN_SCAN_MAX_PREFETCH_ROWS as usize,
            "sparse uncompressed fixed-width first batch issued {read_count} reads (> 256)"
        );
    }

    #[tokio::test]
    async fn test_v20_fixed_width_tasks_support_out_of_order_completion() {
        use crate::encoder::{ArrayFieldEncodingStrategy, EncodingOptions, encode_batch};
        use arrow_array::FixedSizeBinaryArray;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "value",
            DataType::FixedSizeBinary(512),
            false,
        )]));
        let array =
            FixedSizeBinaryArray::try_from_iter((0..1000).map(|i| vec![(i % 251) as u8; 512]))
                .unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();
        let lance_schema = Arc::new(LanceSchema::try_from(schema.as_ref()).unwrap());
        let encoded = encode_batch(
            &batch,
            lance_schema.clone(),
            &ArrayFieldEncodingStrategy::new(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();

        // 1) Deterministic out-of-order completion: second task before first task.
        let config = SchedulerDecoderConfig {
            decoder_plugins: Arc::new(DecoderPlugins::default()),
            batch_size: 128,
            batch_size_bytes: Some(64 * 1024),
            io: TrackingMemIo::new(encoded.data.to_vec()),
            cache: Arc::new(LanceCache::no_cache()),
            decoder_config: DecoderConfig::default(),
        };
        let mut stream = crate::decoder::schedule_and_decode_with_v20_pool_budget(
            encoded.page_table.clone(),
            RequestedRows::Ranges(vec![0..1000]),
            FilterExpression::no_filter(),
            vec![0],
            lance_schema.clone(),
            config,
            Some(8 * 1024 * 1024),
        )
        .await
        .unwrap();
        let first = stream.next().await.unwrap();
        let second = stream.next().await.unwrap();
        let b2 = second.task.await.unwrap();
        let b1 = first.task.await.unwrap();
        assert_eq!(b2.num_rows(), 127);
        assert_eq!(b1.num_rows(), 127);
        assert_eq!(
            b1.column(0)
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .value(0),
            &[0u8; 512]
        );
        assert_eq!(
            b2.column(0)
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .value(0),
            &[127u8; 512]
        );
        drop(stream);

        // 2) Ordinary concurrent `.buffered(16)` file-reader style execution across full range.
        let config2 = SchedulerDecoderConfig {
            decoder_plugins: Arc::new(DecoderPlugins::default()),
            batch_size: 128,
            batch_size_bytes: Some(64 * 1024),
            io: TrackingMemIo::new(encoded.data.to_vec()),
            cache: Arc::new(LanceCache::no_cache()),
            decoder_config: DecoderConfig::default(),
        };
        let stream2 = crate::decoder::schedule_and_decode_with_v20_pool_budget(
            encoded.page_table,
            RequestedRows::Ranges(vec![0..1000]),
            FilterExpression::no_filter(),
            vec![0],
            lance_schema,
            config2,
            Some(8 * 1024 * 1024),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = stream2
            .map(|t| t.task)
            .buffered(16)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&schema, &batches).unwrap(),
            batch
        );
    }

    #[tokio::test]
    async fn test_v20_default_dictionary_respects_explicit_pool_before_payload() {
        use crate::encoder::{ArrayFieldEncodingStrategy, EncodingOptions, encode_batch};
        use arrow_array::builder::StringBuilder;

        let num_rows = 100;
        let value_bytes = 256 * 1024;
        let values = (0..64)
            .map(|i| {
                let mut bytes = vec![b'a'; value_bytes];
                bytes[0] = b'A' + (i % 26) as u8;
                bytes[1] = b'a' + (i / 26) as u8;
                String::from_utf8(bytes).unwrap()
            })
            .collect::<Vec<_>>();
        let mut builder = StringBuilder::with_capacity(num_rows, num_rows * value_bytes);
        for row in 0..num_rows {
            builder.append_value(&values[row % values.len()]);
        }
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "value",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(builder.finish())]).unwrap();
        let lance_schema = Arc::new(LanceSchema::try_from(schema.as_ref()).unwrap());
        let encoded = encode_batch(
            &batch,
            lance_schema,
            &ArrayFieldEncodingStrategy::new(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(encoded.page_table[0].page_infos.len(), 1);
        assert!(matches!(
            encoded.page_table[0].page_infos[0]
                .encoding
                .as_legacy()
                .array_encoding,
            Some(pb::array_encoding::ArrayEncoding::Dictionary(_))
        ));
        let io = TrackingMemIo::new(encoded.data.to_vec());
        let result = decode_v20_with_pool(
            schema.as_ref(),
            encoded.page_table,
            io.clone(),
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            128,
            Some(64 * 1024),
            Some(1024 * 1024),
        )
        .await;
        assert!(
            matches!(result, Err(Error::NotSupported { .. })),
            "expected NotSupported refusal for 16 MiB dictionary against 1 MiB pool, got {:?}",
            result.as_ref().map(|b| b.len())
        );
        assert!(
            io.max_single_read() <= 1024 * 1024,
            "read {} bytes against a 1 MiB pool",
            io.max_single_read()
        );
        assert_eq!(
            io.max_single_read(),
            0,
            "oversized dictionary must be rejected BEFORE any payload I/O"
        );
    }

    #[tokio::test]
    async fn test_v20_multi_column_dictionaries_respect_shared_pool_and_complete_when_affordable() {
        use crate::encoder::{ArrayFieldEncodingStrategy, EncodingOptions, encode_batch};
        use arrow_array::{ArrayRef, builder::StringBuilder};

        // 4 projected dictionary columns, each with 16 distinct 24 KiB strings (~384 KiB dict).
        // Combined retained dictionary footprint is ~1.5 MiB:
        // - Under a 1 MiB explicit pool -> rejected BEFORE any I/O across all 4 columns.
        // - Under an 8 MiB explicit pool -> succeeds with out-of-order/concurrent tasks and
        //   exact output parity.
        let num_rows = 100usize;
        let value_bytes = 24 * 1024;
        let make_col = |col_idx: usize| -> ArrayRef {
            let values: Vec<String> = (0..16)
                .map(|i| {
                    let mut bytes = vec![b'a' + (col_idx as u8); value_bytes];
                    bytes[0] = b'A' + (i as u8);
                    String::from_utf8(bytes).unwrap()
                })
                .collect();
            let mut b = StringBuilder::with_capacity(num_rows, num_rows * value_bytes);
            for r in 0..num_rows {
                b.append_value(&values[r % values.len()]);
            }
            Arc::new(b.finish())
        };
        let schema = Arc::new(ArrowSchema::new(
            (0..4)
                .map(|i| ArrowField::new(format!("c{i}"), DataType::Utf8, false))
                .collect::<Vec<_>>(),
        ));
        let batch =
            RecordBatch::try_new(schema.clone(), (0..4).map(make_col).collect::<Vec<_>>()).unwrap();
        let lance_schema = Arc::new(LanceSchema::try_from(schema.as_ref()).unwrap());
        let encoded = encode_batch(
            &batch,
            lance_schema.clone(),
            &ArrayFieldEncodingStrategy::new(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        for col in &encoded.page_table {
            assert!(matches!(
                col.page_infos[0].encoding.as_legacy().array_encoding,
                Some(pb::array_encoding::ArrayEncoding::Dictionary(_))
            ));
        }

        // Case 1: 1 MiB pool rejects the 1.5 MiB combined dictionaries before ANY I/O.
        let io_reject = TrackingMemIo::new(encoded.data.to_vec());
        let err = decode_v20_with_pool(
            schema.as_ref(),
            encoded.page_table.clone(),
            io_reject.clone(),
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            128,
            Some(128 * 1024),
            Some(1024 * 1024),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "got {err:?}");
        assert_eq!(io_reject.max_single_read(), 0);

        // Case 2: 8 MiB pool completes cleanly with concurrent `.buffered(8)` execution.
        let io_ok = TrackingMemIo::new(encoded.data.to_vec());
        let stream = crate::decoder::schedule_and_decode_with_v20_pool_budget(
            encoded.page_table,
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            FilterExpression::no_filter(),
            vec![0, 1, 2, 3],
            lance_schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::new(DecoderPlugins::default()),
                batch_size: 16,
                batch_size_bytes: Some(256 * 1024),
                io: io_ok,
                cache: Arc::new(LanceCache::no_cache()),
                decoder_config: DecoderConfig::default(),
            },
            Some(8 * 1024 * 1024),
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = stream
            .map(|t| t.task)
            .buffered(8)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&schema, &batches).unwrap(),
            batch
        );
    }

    #[cfg(feature = "lz4")]
    #[tokio::test]
    async fn gate_compressed_dictionaries_reserve_decoded_retained_bytes() {
        let mut file = Vec::new();
        let mut columns = Vec::new();
        for col in 0..3 {
            let values = (0..16)
                .map(|i| {
                    let mut value = vec![b'a'; 128 * 1024];
                    value[0] = b'A' + i;
                    value
                })
                .collect::<Vec<_>>();
            let refs = values
                .iter()
                .map(|v| Some(v.as_slice()))
                .collect::<Vec<_>>();
            let mut page = append_v20_binary_page(
                &mut file,
                &refs,
                CompressionConfig::new(CompressionScheme::Lz4, None),
            );
            let item_encoding = page.encoding.as_legacy().clone();
            let pos = file.len() as u64;
            file.extend((0..100).map(|r| (r % 16 + 1) as u8));
            let mut buffers = page.buffer_offsets_and_sizes.to_vec();
            buffers.push((pos, 100));
            page.buffer_offsets_and_sizes = buffers.into();
            page.num_rows = 100;
            page.encoding = PageEncoding::Legacy(ProtobufUtils::dict_encoding(
                ProtobufUtils::flat_encoding(8, 2, None),
                item_encoding,
                16,
            ));
            columns.push(make_v20_column(col, vec![page]));
        }
        let schema = ArrowSchema::new(
            (0..3)
                .map(|i| ArrowField::new(format!("c{i}"), DataType::Utf8, false))
                .collect::<Vec<_>>(),
        );
        let io = TrackingMemIo::new(file);
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            decode_v20_with_pool(
                &schema,
                columns,
                io.clone(),
                RequestedRows::Ranges(vec![0..100]),
                16,
                Some(512 * 1024),
                Some(5 * 1024 * 1024),
            ),
        )
        .await
        .expect("decoder must complete or refuse");
        assert!(
            matches!(result, Err(Error::NotSupported { .. })),
            "three dictionaries retain 6 MiB against a 5 MiB pool; got {:?}",
            result.as_ref().map(|batches| batches.len())
        );
        // Header-only pre-check refuses before reading compressed dictionary payloads.
        assert!(
            io.max_single_read() <= 26,
            "expected header-only peek before refusal, saw max read {} bytes",
            io.max_single_read()
        );
    }

    #[tokio::test]
    async fn test_v20_live_payload_guard_held_by_every_concurrent_in_flight_slice() {
        // Verifies `Arc<LivePayloadGuard>` keeps the memory charge alive until EVERY
        // concurrent slice referencing a decoder has finished executing, even when a
        // later slice decrements `remaining_rows` to 0 and finishes first.
        let admission = V20AdmissionController::new(V20BudgetConfig::from_batch_and_pool(
            64 * 1024,
            Some(4 * 1024 * 1024),
        ));
        let guard = Arc::new(LivePayloadGuard::new(
            &Arc::downgrade(&admission),
            512 * 1024,
        ));
        assert_eq!(admission.live_payload_bytes(), 512 * 1024);
        let slice1_guard = guard.clone();
        let slice2_guard = guard.clone();
        // Simulate map entry removal when slice 2 decrements `remaining_rows` to 0 and
        // completes while slice 1 is still executing `decoder.decode(...)`.
        drop(guard);
        drop(slice2_guard);
        assert_eq!(
            admission.live_payload_bytes(),
            512 * 1024,
            "charge must remain active while slice 1 still holds its decoder clone"
        );
        drop(slice1_guard);
        assert_eq!(admission.live_payload_bytes(), 0);
    }

    #[tokio::test]
    async fn test_v20_mixed_dictionary_and_binary_respects_remaining_pool_before_payload() {
        use crate::encoder::{ArrayFieldEncodingStrategy, EncodingOptions, encode_batch};
        use arrow_array::{
            ArrayRef,
            builder::{LargeBinaryBuilder, StringBuilder},
        };

        // Two Utf8 dictionary columns (~384 KiB each => ~768 KiB retained) + one
        // uncompressed LargeBinary column with 512 KiB rows (total ~1.25 MiB live for 1 row):
        // - Under a 1 MiB explicit pool: MUST refuse cleanly BEFORE reading the 512 KiB
        //   binary payload (`io.max_single_read() < 512 KiB`).
        // - Under a 2 MiB explicit pool: MUST complete with exact output parity.
        let num_rows = 100usize;
        let dict_val_bytes = 24 * 1024;
        let make_dict_col = |col_idx: usize| -> ArrayRef {
            let values: Vec<String> = (0..16)
                .map(|i| {
                    let mut bytes = vec![b'a' + (col_idx as u8); dict_val_bytes];
                    bytes[0] = b'A' + (i as u8);
                    String::from_utf8(bytes).unwrap()
                })
                .collect();
            let mut b = StringBuilder::with_capacity(num_rows, num_rows * dict_val_bytes);
            for r in 0..num_rows {
                b.append_value(&values[r % values.len()]);
            }
            Arc::new(b.finish())
        };
        let bin_val_bytes = 512 * 1024;
        let mut bin_builder = LargeBinaryBuilder::with_capacity(num_rows, num_rows * bin_val_bytes);
        for r in 0..num_rows {
            let mut payload = vec![(r % 251) as u8; bin_val_bytes];
            payload[..8].copy_from_slice(&(r as u64).to_le_bytes());
            bin_builder.append_value(&payload);
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("d0", DataType::Utf8, false),
            ArrowField::new("d1", DataType::Utf8, false),
            ArrowField::new("blob", DataType::LargeBinary, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                make_dict_col(0),
                make_dict_col(1),
                Arc::new(bin_builder.finish()) as ArrayRef,
            ],
        )
        .unwrap();
        let lance_schema = Arc::new(LanceSchema::try_from(schema.as_ref()).unwrap());
        let encoded = encode_batch(
            &batch,
            lance_schema,
            &ArrayFieldEncodingStrategy::new(),
            &EncodingOptions::default(),
        )
        .await
        .unwrap();
        assert!(matches!(
            encoded.page_table[0].page_infos[0]
                .encoding
                .as_legacy()
                .array_encoding,
            Some(pb::array_encoding::ArrayEncoding::Dictionary(_))
        ));
        assert!(matches!(
            encoded.page_table[1].page_infos[0]
                .encoding
                .as_legacy()
                .array_encoding,
            Some(pb::array_encoding::ArrayEncoding::Dictionary(_))
        ));

        // 1) 1 MiB pool refuses before fetching the 512 KiB binary payload.
        let io_reject = TrackingMemIo::new(encoded.data.to_vec());
        let err = decode_v20_with_pool(
            schema.as_ref(),
            encoded.page_table.clone(),
            io_reject.clone(),
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            16,
            Some(512 * 1024),
            Some(1024 * 1024),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "got {err:?}");
        assert!(
            io_reject.max_single_read() < bin_val_bytes as u64,
            "fetched {} bytes (>= 512 KiB binary payload) despite 768 KiB retained dictionaries in 1 MiB pool",
            io_reject.max_single_read()
        );

        // 2) 2 MiB pool succeeds with exact output parity.
        let io_ok = TrackingMemIo::new(encoded.data.to_vec());
        let batches = decode_v20_with_pool(
            schema.as_ref(),
            encoded.page_table,
            io_ok,
            RequestedRows::Ranges(vec![0..num_rows as u64]),
            16,
            Some(512 * 1024),
            Some(2 * 1024 * 1024),
        )
        .await
        .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&schema, &batches).unwrap(),
            batch
        );
    }

    #[tokio::test]
    async fn test_v20_explicit_pool_fixed_width_does_not_overread_past_admitted_rows() {
        // Under a 1 MiB explicit pool, a row with a 1,016 KiB LargeBinary value plus an
        // 8-byte UInt64 on a long contiguous UInt64 page (~160 KiB, deferred) fits within
        // 1 MiB. Speculative fixed-width readahead MUST NOT expand the UInt64 read past
        // the admitted rows and trigger a spurious NotSupported reservation failure.
        let total_rows = 20_000usize;
        let wide_len = 1016 * 1024usize;
        let mut file_buf = Vec::<u8>::new();

        // Column 0: long contiguous UInt64 page (20,000 * 8 = 160 KiB > defer threshold).
        let u64_pos = file_buf.len() as u64;
        for i in 0..total_rows as u64 {
            file_buf.extend_from_slice(&i.to_le_bytes());
        }
        let u64_size = file_buf.len() as u64 - u64_pos;
        let u64_page = PageInfo {
            num_rows: total_rows as u64,
            priority: 0,
            encoding: PageEncoding::Legacy(ProtobufUtils::flat_encoding(64, 0, None)),
            buffer_offsets_and_sizes: Arc::from([(u64_pos, u64_size)]),
        };

        // Column 1: uncompressed LargeBinary page where row 0 is 1,016 KiB and rows 1.. are 16 B.
        let mut wide_payload = vec![0xABu8; wide_len];
        wide_payload[..8].copy_from_slice(&0x1122_3344_5566_7788_u64.to_le_bytes());
        let narrow_payload = [0xCDu8; 16];
        let mut refs: Vec<Option<&[u8]>> = Vec::with_capacity(total_rows);
        refs.push(Some(wide_payload.as_slice()));
        for _ in 1..total_rows {
            refs.push(Some(&narrow_payload));
        }
        let bin_page = append_v20_binary_page(
            &mut file_buf,
            &refs,
            CompressionConfig::new(CompressionScheme::None, None),
        );

        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt64, false),
            ArrowField::new("blob", DataType::LargeBinary, false),
        ]);
        let columns = vec![
            make_v20_column(0, vec![u64_page]),
            make_v20_column(1, vec![bin_page]),
        ];
        let io = TrackingMemIo::new(file_buf);
        // Request all 20,000 rows (160 KiB > 16 KiB defer threshold) so the UInt64
        // column is scheduled through `DeferredFixedWidthPageState` rather than the
        // eager small-selection fast path, then verify row 0 (1,016 KiB binary + 8 B u64)
        // succeeds under the 1 MiB explicit pool without readahead pushing past 1 MiB.
        let batches = decode_v20_with_pool(
            &schema,
            columns,
            io,
            RequestedRows::Ranges(vec![0..total_rows as u64]),
            16,
            Some(512 * 1024),
            Some(1024 * 1024),
        )
        .await
        .expect("1,016 KiB binary + 8 B UInt64 row must succeed under 1 MiB explicit pool");
        let mut expected_row = 0usize;
        assert_eq!(batches[0].num_rows(), 1);
        for batch in &batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::UInt64Array>()
                .unwrap();
            let blobs = batch
                .column(1)
                .as_any()
                .downcast_ref::<arrow_array::LargeBinaryArray>()
                .unwrap();
            for row_idx in 0..batch.num_rows() {
                assert_eq!(ids.value(row_idx), expected_row as u64);
                if expected_row == 0 {
                    assert_eq!(blobs.value(row_idx), wide_payload.as_slice());
                } else {
                    assert_eq!(blobs.value(row_idx), &narrow_payload);
                }
                expected_row += 1;
            }
        }
        assert_eq!(expected_row, total_rows);
    }
}
