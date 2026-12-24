// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded double-buffered WAL flush pipeline.
//!
//! Overlaps Arrow IPC serialization (and Blob v2 pack finalization) for the next
//! WAL entry with the in-flight object-store PUT of the current entry, under
//! explicit per-shard and process-wide speculative memory budgets.

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};
use lance_core::{Error, Result};
use log::{debug, error};
#[cfg(test)]
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::{RwLock, Semaphore, SemaphorePermit, mpsc};
use tokio::time::{Interval, MissedTickBehavior, Sleep, interval_at};
use tokio_util::sync::CancellationToken;

use super::{
    FIRST_WAL_ENTRY_POSITION, MAX_IN_FLIGHT_WAL_PUTS, MAX_IPC_PREALLOC_BYTES, TriggerWalFlush,
    WalAppendResult, WalEntry, WalFlushFailure, WalFlushResult, WalFlushSource, WalFlusher,
    WalOnlyState, empty_flush_result, estimate_ipc_bytes, is_terminal_failure,
    serialize_appender_batches_into, validate_appender_batches,
};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::observer::WalObserver;
use crate::dataset::mem_wal::util::WatchableOnceCell;
use crate::dataset::mem_wal::write::handlers::next_pending_store;
use crate::dataset::mem_wal::write::stats::SharedWriteStats;
use crate::dataset::mem_wal::write::writer::WriterState;

/// Granularity of permits in the process-wide speculative WAL pipeline memory
/// semaphore (`64 KiB` per permit).
const SPECULATIVE_PERMIT_UNIT_BYTES: usize = 64 * 1024;

/// Process-wide speculative byte cap across all shards (`256 MiB`, matching
/// Sophon WAL pods' unbudgeted headroom). Both active speculative overlap slots
/// and idle reusable serialization buffers in `GLOBAL_WAL_ENCODE_BUFFER_POOL`
/// draw from this single shared semaphore; every shard's primary slot
/// (`in_flight == 0`) always makes forward progress.
const GLOBAL_SPECULATIVE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const GLOBAL_SPECULATIVE_PERMITS: usize =
    GLOBAL_SPECULATIVE_BUDGET_BYTES / SPECULATIVE_PERMIT_UNIT_BYTES;

pub(super) static GLOBAL_WAL_PIPELINE_BUDGET: Semaphore =
    Semaphore::const_new(GLOBAL_SPECULATIVE_PERMITS);

/// Process-wide cap on idle reusable IPC serialization buffers across all
/// shards combined (`48 MiB`, at most 8 buffers, each `<= 32 MiB`). Every
/// retained buffer holds its exact capacity permits from
/// `GLOBAL_WAL_PIPELINE_BUDGET` and is evicted automatically under permit
/// pressure or after `GLOBAL_ENCODE_POOL_IDLE_TTL`.
pub(super) const GLOBAL_ENCODE_POOL_MAX_BUFFERS: usize = 8;
const GLOBAL_ENCODE_POOL_MAX_SINGLE_BYTES: usize = 32 * 1024 * 1024;
pub(super) const GLOBAL_ENCODE_POOL_MAX_BYTES: usize = 48 * 1024 * 1024;
const GLOBAL_ENCODE_POOL_IDLE_TTL: Duration = Duration::from_secs(5);

pub(super) static GLOBAL_WAL_ENCODE_BUFFER_POOL: LazyLock<Arc<WalEncodeBufferPool>> =
    LazyLock::new(|| {
        WalEncodeBufferPool::new(
            SpeculativePool::Global,
            GLOBAL_ENCODE_POOL_MAX_BUFFERS,
            GLOBAL_ENCODE_POOL_MAX_SINGLE_BYTES,
            GLOBAL_ENCODE_POOL_MAX_BYTES,
        )
    });

/// Minimum and maximum per-shard in-flight serialized byte caps for the
/// double-buffered / pipelined WAL writer (`16 MiB`..=`64 MiB`).
const MIN_PER_SHARD_BUDGET_BYTES: usize = 16 * 1024 * 1024;
const MIN_PIPELINED_SHARD_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const MAX_PER_SHARD_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum concurrent in-flight conditional WAL PUTs per shard
/// (`ENT-5633`). Bounded by [`MAX_IN_FLIGHT_WAL_PUTS`].
///
/// Kept at `1` for Phase 1 rollout so all WAL nodes run the epoch-monotonic
/// replay and multi-gap sentinel bridging binary before flipping the default to
/// [`MAX_IN_FLIGHT_WAL_PUTS`] (`4`) in a follow-up PR (zero mixed-version or
/// rolling-upgrade/rollback hazard).
pub const DEFAULT_MAX_IN_FLIGHT_WAL_PUTS: usize = 1;

/// Default single-entry coalescing cap (`32 MiB`) when `K = 1` PUT is in flight.
/// Preserves S3 PUT RTT amortization (avoiding chopping a 32 MiB group-commit
/// backlog into 4× sequential 8 MiB PUTs) while keeping each entry bounded.
const DEFAULT_SINGLE_PUT_COALESCE_CAP_BYTES: usize = 32 * 1024 * 1024;

/// Minimum lead time before an estimated PUT completion to trigger just-in-time
/// speculative encoding for an accumulating active store.
const MIN_JIT_ENCODE_LEAD_TIME: Duration = Duration::from_millis(5);

/// How permits from the process-wide speculative pool are referenced.
#[derive(Clone)]
pub(super) enum SpeculativePool {
    Global,
    #[cfg(test)]
    Custom(Arc<Semaphore>),
}

impl SpeculativePool {
    fn try_acquire(&self, permits: u32) -> Option<SpeculativePermit> {
        match self {
            Self::Global => GLOBAL_WAL_PIPELINE_BUDGET
                .try_acquire_many(permits)
                .ok()
                .map(SpeculativePermit::Global),
            #[cfg(test)]
            Self::Custom(sem) => sem
                .clone()
                .try_acquire_many_owned(permits)
                .ok()
                .map(SpeculativePermit::Custom),
        }
    }
}

/// Active permit held by a speculative WAL buffer or idle pooled buffer.
/// Automatically releases permits back to the shared semaphore on drop.
enum SpeculativePermit {
    Global(SemaphorePermit<'static>),
    #[cfg(test)]
    Custom(OwnedSemaphorePermit),
}

impl SpeculativePermit {
    fn num_permits(&self) -> usize {
        match self {
            Self::Global(p) => p.num_permits(),
            #[cfg(test)]
            Self::Custom(p) => p.num_permits(),
        }
    }

    fn merge(&mut self, other: Self) {
        match (self, other) {
            (Self::Global(a), Self::Global(b)) => a.merge(b),
            #[cfg(test)]
            (Self::Custom(a), Self::Custom(b)) => a.merge(b),
            #[cfg(test)]
            _ => unreachable!("mismatched speculative permit variants"),
        }
    }

    fn split_and_drop(&mut self, count: usize) {
        match self {
            Self::Global(p) => {
                drop(p.split(count));
            }
            #[cfg(test)]
            Self::Custom(p) => {
                drop(p.split(count));
            }
        }
    }
}

fn permits_for_bytes(bytes: usize) -> Option<u32> {
    let units = bytes.div_ceil(SPECULATIVE_PERMIT_UNIT_BYTES).max(1);
    u32::try_from(units).ok()
}

/// Bounded memory controller governing transient serialized WAL buffers.
///
/// Enforces two independent limits on speculative overlap slots:
/// 1. Per-shard byte budget (`per_shard_budget_bytes`), derived from
///    `max_wal_buffer_size` and `max_unflushed_memtable_bytes`.
/// 2. Process-wide speculative pool (`GLOBAL_WAL_PIPELINE_BUDGET` = 256 MiB),
///    shared across both active speculative buffers and idle reusable buffers
///    in `GLOBAL_WAL_ENCODE_BUFFER_POOL`, preventing 50–100+ shards on one WAL
///    pod from stacking uncoordinated per-shard buffers into an OOM.
///
/// Primary slots (`is_primary == true`, when a shard has zero in-flight PUTs
/// and zero staged buffers) always proceed unconditionally so no shard can
/// deadlock on an oversized write group or starve under pod-wide burst.
#[derive(Clone)]
pub struct WalPipelineMemoryBudget {
    per_shard_budget_bytes: usize,
    shard_in_flight_bytes: Arc<AtomicUsize>,
    pool: SpeculativePool,
    encode_pool: Arc<WalEncodeBufferPool>,
}

impl WalPipelineMemoryBudget {
    /// Derive the default pipeline budget for `max_in_flight_puts` (`K = 1..=4`).
    pub fn for_pipeline(
        max_in_flight_puts: usize,
        max_wal_buffer_size: usize,
        max_unflushed_memtable_bytes: usize,
    ) -> Self {
        if max_in_flight_puts <= 1 {
            return Self::for_double_buffer(max_wal_buffer_size, max_unflushed_memtable_bytes);
        }
        let k = max_in_flight_puts.min(MAX_IN_FLIGHT_WAL_PUTS);
        let per_shard_budget_bytes = max_wal_buffer_size
            .saturating_mul(k)
            .clamp(MIN_PIPELINED_SHARD_BUDGET_BYTES, MAX_PER_SHARD_BUDGET_BYTES)
            .min(max_unflushed_memtable_bytes / 4);
        Self {
            per_shard_budget_bytes,
            shard_in_flight_bytes: Arc::new(AtomicUsize::new(0)),
            pool: SpeculativePool::Global,
            encode_pool: Arc::clone(&GLOBAL_WAL_ENCODE_BUFFER_POOL),
        }
    }

    /// Derive the default double-buffer (`K_buf = 2`) budget from shard config.
    pub fn for_double_buffer(
        max_wal_buffer_size: usize,
        max_unflushed_memtable_bytes: usize,
    ) -> Self {
        // Apply `.min(max_unflushed / 4)` strictly *after* `.clamp(...)` so
        // small test configs never panic with `min > max`. Allow up to 6x
        // `max_wal_buffer_size` (capped at 64 MiB and 25% of unflushed budget)
        // so two coalesced ~30 MiB entries can overlap cleanly on one shard
        // while `GLOBAL_WAL_PIPELINE_BUDGET` (256 MiB) bounds pod-wide bursts.
        let per_shard_budget_bytes = max_wal_buffer_size
            .saturating_mul(6)
            .clamp(MIN_PER_SHARD_BUDGET_BYTES, MAX_PER_SHARD_BUDGET_BYTES)
            .min(max_unflushed_memtable_bytes / 4);
        Self {
            per_shard_budget_bytes,
            shard_in_flight_bytes: Arc::new(AtomicUsize::new(0)),
            pool: SpeculativePool::Global,
            encode_pool: Arc::clone(&GLOBAL_WAL_ENCODE_BUFFER_POOL),
        }
    }

    pub(super) fn per_shard_budget_bytes(&self) -> usize {
        self.per_shard_budget_bytes
    }

    pub(super) fn encode_buffer_pool(&self) -> Arc<WalEncodeBufferPool> {
        Arc::clone(&self.encode_pool)
    }

    #[cfg(test)]
    pub fn with_custom_limits(per_shard_budget_bytes: usize, global_pool_bytes: usize) -> Self {
        let permits = global_pool_bytes / SPECULATIVE_PERMIT_UNIT_BYTES;
        let pool = SpeculativePool::Custom(Arc::new(Semaphore::new(permits)));
        let encode_pool = WalEncodeBufferPool::new(
            pool.clone(),
            GLOBAL_ENCODE_POOL_MAX_BUFFERS,
            GLOBAL_ENCODE_POOL_MAX_SINGLE_BYTES.min(global_pool_bytes),
            GLOBAL_ENCODE_POOL_MAX_BYTES.min(global_pool_bytes),
        );
        Self {
            per_shard_budget_bytes,
            shard_in_flight_bytes: Arc::new(AtomicUsize::new(0)),
            pool,
            encode_pool,
        }
    }

    #[cfg(test)]
    pub fn shard_in_flight_bytes(&self) -> usize {
        self.shard_in_flight_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn try_reserve_speculative_for_test(&self, bytes: usize) -> bool {
        self.try_reserve_speculative(bytes).is_some()
    }

    #[cfg(test)]
    pub(super) fn try_reserve_speculative_raw(&self, bytes: usize) -> Option<PipelineReservation> {
        self.try_reserve_speculative(bytes)
    }

    #[cfg(test)]
    pub(super) fn reserve_primary_raw(&self, bytes: usize) -> PipelineReservation {
        self.reserve_primary(bytes)
    }

    #[cfg(test)]
    pub(super) fn custom_semaphore_for_test(&self) -> Option<Arc<Semaphore>> {
        match &self.pool {
            SpeculativePool::Custom(sem) => Some(Arc::clone(sem)),
            SpeculativePool::Global => None,
        }
    }

    /// Unconditionally reserve bytes for a shard's primary slot (forward-progress floor).
    fn reserve_primary(&self, bytes: usize) -> PipelineReservation {
        self.shard_in_flight_bytes
            .fetch_add(bytes, Ordering::AcqRel);
        PipelineReservation {
            shard_in_flight_bytes: Arc::clone(&self.shard_in_flight_bytes),
            per_shard_budget_bytes: self.per_shard_budget_bytes,
            reserved_bytes: bytes,
            pool: self.pool.clone(),
            encode_pool: Arc::clone(&self.encode_pool),
            global_permit: None,
        }
    }

    /// Non-blocking reservation for a speculative overlap slot (double-buffer
    /// encode-ahead). Evicts idle pooled serialization buffers if needed before
    /// failing admission. Returns `None` if either the per-shard cap or the
    /// process-wide speculative pool lacks room.
    fn try_reserve_speculative(&self, bytes: usize) -> Option<PipelineReservation> {
        let permits_u32 = permits_for_bytes(bytes)?;

        // Check & charge per-shard budget atomically first.
        let mut current = self.shard_in_flight_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes)?;
            if next > self.per_shard_budget_bytes {
                return None;
            }
            match self.shard_in_flight_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }

        let global_permit = self.pool.try_acquire(permits_u32).or_else(|| {
            // Reclaim idle reusable buffers charged to the same global pool
            // before denying active speculative work.
            self.encode_pool.evict_bytes(bytes);
            self.pool.try_acquire(permits_u32)
        });

        match global_permit {
            Some(permit) => Some(PipelineReservation {
                shard_in_flight_bytes: Arc::clone(&self.shard_in_flight_bytes),
                per_shard_budget_bytes: self.per_shard_budget_bytes,
                reserved_bytes: bytes,
                pool: self.pool.clone(),
                encode_pool: Arc::clone(&self.encode_pool),
                global_permit: Some(permit),
            }),
            None => {
                // Roll back per-shard charge.
                self.shard_in_flight_bytes
                    .fetch_sub(bytes, Ordering::AcqRel);
                None
            }
        }
    }
}

/// RAII memory reservation tied to one in-flight/encoded WAL slice.
/// Automatically releases per-shard bytes and global speculative permits when
/// dropped (immediately after PUT completion drops `Bytes`).
pub(super) struct PipelineReservation {
    shard_in_flight_bytes: Arc<AtomicUsize>,
    per_shard_budget_bytes: usize,
    reserved_bytes: usize,
    pool: SpeculativePool,
    encode_pool: Arc<WalEncodeBufferPool>,
    global_permit: Option<SpeculativePermit>,
}

impl PipelineReservation {
    /// Atomically adopt a pooled buffer's capacity and its already-held global
    /// semaphore permit into this reservation.
    ///
    /// For speculative reservations (`global_permit.is_some()`), rejects any
    /// pooled buffer whose extra headroom would push `shard_in_flight_bytes`
    /// past `per_shard_budget_bytes`, and installs `pooled_permit` *before*
    /// dropping the previous permit so concurrent threads can never observe a
    /// permit shortfall between checkout and reconciliation.
    fn try_absorb_pooled_buffer(
        &mut self,
        cap: usize,
        pooled_permit: SpeculativePermit,
    ) -> std::result::Result<(), SpeculativePermit> {
        if self.global_permit.is_some() {
            if cap > self.reserved_bytes {
                let extra = cap - self.reserved_bytes;
                let mut current = self.shard_in_flight_bytes.load(Ordering::Acquire);
                loop {
                    let Some(next) = current.checked_add(extra) else {
                        return Err(pooled_permit);
                    };
                    if next > self.per_shard_budget_bytes {
                        return Err(pooled_permit);
                    }
                    match self.shard_in_flight_bytes.compare_exchange_weak(
                        current,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(observed) => current = observed,
                    }
                }
                self.reserved_bytes = cap;
            } else if cap < self.reserved_bytes {
                let excess = self.reserved_bytes - cap;
                self.shard_in_flight_bytes
                    .fetch_sub(excess, Ordering::AcqRel);
                self.reserved_bytes = cap;
            }
            // Swap the pooled permit (already covering `cap`) into the active
            // reservation before releasing the previous permit so there is zero
            // gap in global semaphore coverage under contention.
            let old_permit = self.global_permit.replace(pooled_permit);
            drop(old_permit);
        } else {
            let _ = self.try_reconcile_actual_bytes(cap);
            drop(pooled_permit);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn global_permit_units(&self) -> usize {
        self.global_permit
            .as_ref()
            .map_or(0, SpeculativePermit::num_permits)
    }

    /// Adjust shard byte accounting and global speculative permits to match the
    /// actual allocated IPC buffer capacity immediately after encoding finishes.
    ///
    /// For speculative slices (`global_permit.is_some()`), hard-enforces both
    /// `per_shard_budget_bytes` (via CAS) and exact global semaphore coverage.
    /// Returns `false` (leaving shard & permit accounting unchanged) if growing
    /// the speculative reservation would breach the per-shard cap or if extra
    /// global permits cannot be acquired — the caller then drops the speculative
    /// buffer immediately instead of retaining an under-permitted allocation.
    /// Primary slices (`global_permit.is_none()`) always return `true` to
    /// guarantee single-slice forward progress.
    pub(super) fn try_reconcile_actual_bytes(&mut self, actual_bytes: usize) -> bool {
        if let Some(permit) = self.global_permit.as_mut() {
            let Some(target_units) = permits_for_bytes(actual_bytes) else {
                return false;
            };
            let target = target_units as usize;
            let current_permits = permit.num_permits();

            let added_shard_bytes = if actual_bytes > self.reserved_bytes {
                let extra = actual_bytes - self.reserved_bytes;
                let mut current = self.shard_in_flight_bytes.load(Ordering::Acquire);
                loop {
                    let Some(next) = current.checked_add(extra) else {
                        return false;
                    };
                    if next > self.per_shard_budget_bytes {
                        return false;
                    }
                    match self.shard_in_flight_bytes.compare_exchange_weak(
                        current,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break extra,
                        Err(observed) => current = observed,
                    }
                }
            } else {
                0
            };

            if target > current_permits {
                let delta = (target - current_permits) as u32;
                let extra_bytes =
                    (target - current_permits).saturating_mul(SPECULATIVE_PERMIT_UNIT_BYTES);
                if let Some(extra) = self.pool.try_acquire(delta).or_else(|| {
                    self.encode_pool.evict_bytes(extra_bytes);
                    self.pool.try_acquire(delta)
                }) {
                    permit.merge(extra);
                } else {
                    if added_shard_bytes > 0 {
                        self.shard_in_flight_bytes
                            .fetch_sub(added_shard_bytes, Ordering::AcqRel);
                    }
                    return false;
                }
            } else if target < current_permits {
                permit.split_and_drop(current_permits - target);
            }

            if actual_bytes < self.reserved_bytes {
                let excess = self.reserved_bytes - actual_bytes;
                self.shard_in_flight_bytes
                    .fetch_sub(excess, Ordering::AcqRel);
            }
            self.reserved_bytes = actual_bytes;
            true
        } else {
            if actual_bytes > self.reserved_bytes {
                let extra = actual_bytes - self.reserved_bytes;
                self.shard_in_flight_bytes
                    .fetch_add(extra, Ordering::AcqRel);
                self.reserved_bytes = actual_bytes;
            } else if actual_bytes < self.reserved_bytes {
                let excess = self.reserved_bytes - actual_bytes;
                self.shard_in_flight_bytes
                    .fetch_sub(excess, Ordering::AcqRel);
                self.reserved_bytes = actual_bytes;
            }
            true
        }
    }
}

impl Drop for PipelineReservation {
    fn drop(&mut self) {
        self.shard_in_flight_bytes
            .fetch_sub(self.reserved_bytes, Ordering::AcqRel);
    }
}

/// Source identity carried alongside an encoded/in-flight slice.
#[derive(Clone)]
enum SliceSource {
    BatchStore(Arc<BatchStore>),
    WalOnly(Arc<WalOnlyState>),
}

struct PooledBufferEntry {
    buf: Vec<u8>,
    /// Permits charged against the shared speculative semaphore for `buf.capacity()`.
    permit: SpeculativePermit,
    returned_at: Instant,
}

/// Process-wide bounded pool of reusable `Vec<u8>` serialization buffers
/// charged directly against the shared speculative memory semaphore.
///
/// Reusing buffers across flushes avoids repeated multi-MiB cross-thread
/// `malloc`/`free` churn (which triggers glibc per-thread malloc arena
/// retention on multi-core Linux hosts) and eliminates per-flush kernel
/// page-fault overhead during Arrow IPC encoding. Every retained buffer holds
/// its exact capacity permits from the shared semaphore, enforces a process-wide
/// hard byte cap across all shards combined, is evicted immediately under permit
/// pressure, and expires after `GLOBAL_ENCODE_POOL_IDLE_TTL`.
pub(super) struct WalEncodeBufferPool {
    pool: SpeculativePool,
    entries: std::sync::Mutex<Vec<PooledBufferEntry>>,
    max_buffers: usize,
    max_single_buffer_cap: usize,
    max_total_pooled_bytes: usize,
}

impl WalEncodeBufferPool {
    pub(super) fn new(
        pool: SpeculativePool,
        max_buffers: usize,
        max_single_buffer_cap: usize,
        max_total_pooled_bytes: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            pool,
            entries: std::sync::Mutex::new(Vec::with_capacity(max_buffers)),
            max_buffers,
            max_single_buffer_cap,
            max_total_pooled_bytes,
        })
    }

    /// Best-fit checkout bound to `reservation`: only reuses a pooled buffer
    /// whose capacity is **at least** `target_cap` (preventing undersized reuse
    /// from triggering amortized `Vec` doubling) and at most
    /// `max(256 KiB, 1.25 * target_cap)`, while enforcing per-shard budget
    /// headroom and transferring the pooled buffer's global permit directly into
    /// `reservation` with zero permit-accounting gap.
    pub(super) fn checkout_for_reservation(
        &self,
        target_cap: usize,
        reservation: &mut PipelineReservation,
    ) -> Vec<u8> {
        let max_cap = target_cap.saturating_add(target_cap / 4).max(256 * 1024);
        if let Ok(mut guard) = self.entries.lock() {
            let best_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    let cap = e.buf.capacity();
                    cap >= target_cap && cap <= max_cap
                })
                .min_by_key(|(_, e)| e.buf.capacity())
                .map(|(i, _)| i);
            if let Some(idx) = best_idx {
                let mut entry = guard.swap_remove(idx);
                let cap = entry.buf.capacity();
                match reservation.try_absorb_pooled_buffer(cap, entry.permit) {
                    Ok(()) => {
                        entry.buf.clear();
                        return entry.buf;
                    }
                    Err(returned_permit) => {
                        // Extra buffer headroom would breach this shard's cap;
                        // return the entry untouched and let the caller allocate
                        // an exact-sized buffer.
                        guard.push(PooledBufferEntry {
                            buf: entry.buf,
                            permit: returned_permit,
                            returned_at: entry.returned_at,
                        });
                    }
                }
            }
        }
        Vec::new()
    }

    #[cfg(test)]
    pub(super) fn checkout(&self, target_cap: usize) -> Vec<u8> {
        let max_cap = target_cap.saturating_add(target_cap / 4).max(256 * 1024);
        if let Ok(mut guard) = self.entries.lock() {
            let best_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    let cap = e.buf.capacity();
                    cap >= target_cap && cap <= max_cap
                })
                .min_by_key(|(_, e)| e.buf.capacity())
                .map(|(i, _)| i);
            if let Some(idx) = best_idx {
                let mut entry = guard.swap_remove(idx);
                entry.buf.clear();
                return entry.buf;
            }
        }
        Vec::new()
    }

    pub(super) fn checkin(&self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0 || cap > self.max_single_buffer_cap || self.max_total_pooled_bytes == 0 {
            return;
        }
        let Some(permits_u32) = permits_for_bytes(cap) else {
            return;
        };
        // Every byte retained in the pool must pass shared global admission.
        let Some(permit) = self.pool.try_acquire(permits_u32) else {
            return;
        };
        buf.clear();
        let now = Instant::now();
        if let Ok(mut guard) = self.entries.lock() {
            guard.retain(|e| now.duration_since(e.returned_at) < GLOBAL_ENCODE_POOL_IDLE_TTL);
            if guard.len() >= self.max_buffers {
                return;
            }
            let current_bytes: usize = guard.iter().map(|e| e.buf.capacity()).sum();
            if current_bytes.saturating_add(cap) <= self.max_total_pooled_bytes {
                guard.push(PooledBufferEntry {
                    buf,
                    permit,
                    returned_at: now,
                });
            }
        }
    }

    /// Evict oldest idle buffers until at least `target_bytes` of pooled
    /// capacity (and their corresponding global permits) have been freed.
    pub(super) fn evict_bytes(&self, target_bytes: usize) {
        if target_bytes == 0 {
            return;
        }
        let mut freed = 0usize;
        if let Ok(mut guard) = self.entries.lock() {
            while freed < target_bytes && !guard.is_empty() {
                let oldest_idx = guard
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.returned_at)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let removed = guard.swap_remove(oldest_idx);
                freed = freed.saturating_add(removed.buf.capacity());
            }
        }
    }

    /// Evict buffers that have sat idle for at least `ttl`.
    pub(super) fn evict_stale(&self, ttl: Duration) {
        let now = Instant::now();
        if let Ok(mut guard) = self.entries.lock() {
            guard.retain(|e| now.duration_since(e.returned_at) < ttl);
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&self) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.clear();
        }
    }

    #[cfg(test)]
    pub(super) fn pooled_len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    #[cfg(test)]
    pub(super) fn pooled_capacity_bytes(&self) -> usize {
        self.entries
            .lock()
            .map(|g| g.iter().map(|e| e.buf.capacity()).sum())
            .unwrap_or(0)
    }
}

pub(super) struct PooledWalBytes {
    buf: Option<Vec<u8>>,
    pool: std::sync::Weak<WalEncodeBufferPool>,
}

impl PooledWalBytes {
    pub(super) fn into_bytes(buf: Vec<u8>, pool: &Arc<WalEncodeBufferPool>) -> Bytes {
        Bytes::from_owner(Self {
            buf: Some(buf),
            pool: Arc::downgrade(pool),
        })
    }
}

impl AsRef<[u8]> for PooledWalBytes {
    fn as_ref(&self) -> &[u8] {
        self.buf.as_deref().unwrap_or(&[])
    }
}

impl Drop for PooledWalBytes {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && let Some(pool) = self.pool.upgrade()
        {
            pool.checkin(buf);
        }
    }
}

/// Snapshot of a contiguous write-group-aligned batch slice ready for Stage 1.
struct PendingSlice {
    source: SliceSource,
    batches: Vec<RecordBatch>,
    generation: Option<u64>,
    oldest_write_millis: i64,
    /// Earliest start of a put in the slice that uploaded Blob v2 payloads.
    blob_write_millis: Option<i64>,
    global_end: usize,
    estimated_bytes: usize,
    started_at: Instant,
    reservation: PipelineReservation,
}

/// Serialized WAL entry ready for Stage 2 (`atomic_put`).
struct EncodedWalSlice {
    source: SliceSource,
    wal_data: Bytes,
    blob_write_millis: Option<i64>,
    num_batches: usize,
    num_rows: usize,
    global_end: usize,
    encode_duration: Duration,
    started_at: Instant,
    reservation: PipelineReservation,
}

/// Outcome of Stage 2 network PUT (`wal_data` and `reservation` are dropped
/// before returning this struct so transient memory frees immediately).
struct PutOutcome {
    result: Result<WalAppendResult>,
    assigned_pos: u64,
    allow_conflict_advance: bool,
    source: SliceSource,
    global_end: usize,
    num_batches: usize,
    wal_io_duration: Duration,
    started_at: Instant,
}

/// Completed Stage-2 PUT buffered out-of-order until every strictly lower WAL
/// position has committed contiguously.
struct CompletedSlot {
    append_result: WalAppendResult,
    source: SliceSource,
    global_end: usize,
    num_batches: usize,
    wal_io_duration: Duration,
    started_at: Instant,
}

struct DoneWaiter {
    target_global_end: usize,
    cell: WatchableOnceCell<std::result::Result<WalFlushResult, WalFlushFailure>>,
}

/// Configuration for [`WalFlushLoop`].
pub struct WalPipelineConfig {
    pub flush_interval: Option<Duration>,
    pub max_wal_buffer_size: usize,
    pub max_in_flight_puts: usize,
    /// See [`ShardWriterConfig::blob_upload_deadline`](crate::dataset::mem_wal::ShardWriterConfig::blob_upload_deadline).
    pub blob_upload_deadline: Duration,
    pub fence_position: Option<u64>,
    pub initial_next_wal_position: u64,
    pub memory_budget: WalPipelineMemoryBudget,
}

/// Dedicated event-driven background WAL flush coordinator.
///
/// Runs a bounded two-stage pipeline:
/// - **Stage 0** (sequential): selects the oldest unsubmitted store, snapshots
///   complete write groups (`end_of_write == true`) up to `max_wal_buffer_size`,
///   and checks the per-shard + global memory budget.
/// - **Stage 1** (persistent async task): finalizes any Blob v2 shared pack
///   before IPC encoding, then serializes uncompressed Arrow IPC into a
///   pre-sized buffer directly on the Tokio worker pool (avoiding
///   `spawn_blocking` thread-pool malloc arena retention for multi-MiB IPC
///   buffers). Never dropped/preempted by `flush_rx`, ticker ticks, or PUT
///   completions.
/// - **Stage 2** (async network PUT): uploads the encoded `Bytes` via
///   `WalAppender::append_encoded` while Stage 1 encodes the next slice into
///   the second buffer (`ready_encoded`).
pub struct WalFlushLoop {
    wal_flusher: Arc<WalFlusher>,
    memtable_state: Option<Arc<RwLock<WriterState>>>,
    wal_only_state: Option<Arc<WalOnlyState>>,
    config: WalPipelineConfig,
    /// Bounded reusable IPC buffer pool (cleared when idle or shut down).
    buffer_pool: Arc<WalEncodeBufferPool>,
    stats: SharedWriteStats,
    observer: Option<Arc<dyn WalObserver>>,
    flush_rx: mpsc::UnboundedReceiver<TriggerWalFlush>,
    /// Writer-global exclusive batch position already handed to Stage 1.
    submitted_global: usize,
    /// Writer-global exclusive batch position requested by triggers/tickers/barriers.
    triggered_target_global_end: usize,
    /// Independently spawned Stage-1 task (Blob pack finalize + IPC encode).
    /// Running as its own Tokio task keeps `finish_blob_pack().await` making
    /// forward progress even while `WalFlushLoop` awaits `WriterState.read()`,
    /// preventing any lock-inversion deadlock with concurrent durable Blob puts.
    stage1: Option<tokio::task::JoinHandle<(Result<Option<EncodedWalSlice>>, usize)>>,
    /// Cancelled/superseded Stage-1 handles retained so shutdown (`abort()` /
    /// `close()`) always aborts and joins every spawned Stage-1 task before
    /// returning, ensuring no Blob v2 upload can outlive `ShardWriter::abort`.
    retired_stage1: Vec<tokio::task::JoinHandle<(Result<Option<EncodedWalSlice>>, usize)>>,
    /// Second buffer holding an encoded slice ready for immediate PUT handoff.
    ready_encoded: Option<EncodedWalSlice>,
    /// Active network PUT futures (up to `config.max_in_flight_puts`, bounded
    /// by `MAX_IN_FLIGHT_WAL_PUTS`).
    in_flight_puts: FuturesUnordered<BoxFuture<'static, PutOutcome>>,
    /// Out-of-order completed PUTs buffered until `next_commit_pos` catches up
    /// contiguously (guarantees strict prefix durability & PK LWW ordering).
    completed_puts: BTreeMap<u64, CompletedSlot>,
    /// Next WAL entry position to allocate to a Stage-2 PUT.
    next_pos: u64,
    /// Next contiguous WAL entry position required to advance `durable`.
    next_commit_pos: u64,
    /// `assigned_pos -> global_end` for every slot currently in `in_flight_puts`
    /// (combined with `completed_puts` for exact rollback).
    uncommitted_global_ends: BTreeMap<u64, usize>,
    /// Start timestamp of the most recently launched PUT (used for `K = 1` JIT
    /// double-buffering).
    in_flight_put_started_at: Option<Instant>,
    /// Smoothed Stage-1 encode duration (used for just-in-time speculative
    /// double-buffering so active stores keep full group-commit coalescing).
    ewma_encode_duration: Duration,
    /// Smoothed Stage-2 network PUT duration.
    ewma_io_duration: Duration,
    /// Optional just-in-time wakeup timer to start speculative Stage-1 encode
    /// right before the active PUT completes without breaking group commit.
    jit_wakeup: Option<Pin<Box<Sleep>>>,
    /// Explicit completion cells waiting for `cursors.durable() >= target_global_end`.
    pending_done_waiters: VecDeque<DoneWaiter>,
    /// Latched once a terminal failure occurs; stops admitting new slices.
    poisoned: bool,
    /// Set when a speculative Stage-1 encode exceeded per-shard or global
    /// permits upon reconciliation; suppresses speculative retries until the
    /// active PUT finishes so we never spin or retain an under-permitted buffer.
    speculative_deferred_until_put_completes: bool,
    /// Test hook: counts how many times Stage 1 completed while a PUT was
    /// concurrently in flight (verifying true double-buffered overlap).
    #[cfg(test)]
    overlapped_encodes: Option<Arc<AtomicUsize>>,
    /// Test hook: records the peak concurrent in-flight PUT count observed.
    #[cfg(test)]
    max_observed_in_flight_puts: Option<Arc<AtomicUsize>>,
}

impl Drop for WalFlushLoop {
    fn drop(&mut self) {
        // Graceful shutdown drains Stage 1. If the coordinator is cancelled
        // first, the active task can still be waiting on a Blob pack upload.
        if let Some(handle) = &self.stage1 {
            handle.abort();
        }
    }
}

impl WalFlushLoop {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wal_flusher: Arc<WalFlusher>,
        memtable_state: Option<Arc<RwLock<WriterState>>>,
        wal_only_state: Option<Arc<WalOnlyState>>,
        config: WalPipelineConfig,
        stats: SharedWriteStats,
        observer: Option<Arc<dyn WalObserver>>,
        flush_rx: mpsc::UnboundedReceiver<TriggerWalFlush>,
    ) -> Self {
        let initial_durable = wal_flusher.durable();
        let initial_wal_pos = config
            .initial_next_wal_position
            .max(FIRST_WAL_ENTRY_POSITION);
        let buffer_pool = config.memory_budget.encode_buffer_pool();
        Self {
            wal_flusher,
            memtable_state,
            wal_only_state,
            config,
            buffer_pool,
            stats,
            observer,
            flush_rx,
            submitted_global: initial_durable,
            triggered_target_global_end: initial_durable,
            stage1: None,
            retired_stage1: Vec::new(),
            ready_encoded: None,
            in_flight_puts: FuturesUnordered::new(),
            completed_puts: BTreeMap::new(),
            next_pos: initial_wal_pos,
            next_commit_pos: initial_wal_pos,
            uncommitted_global_ends: BTreeMap::new(),
            in_flight_put_started_at: None,
            ewma_encode_duration: Duration::ZERO,
            ewma_io_duration: Duration::ZERO,
            jit_wakeup: None,
            pending_done_waiters: VecDeque::new(),
            poisoned: false,
            speculative_deferred_until_put_completes: false,
            #[cfg(test)]
            overlapped_encodes: None,
            #[cfg(test)]
            max_observed_in_flight_puts: None,
        }
    }

    #[cfg(test)]
    pub fn with_overlap_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.overlapped_encodes = Some(counter);
        self
    }

    #[cfg(test)]
    pub fn with_max_in_flight_tracker(mut self, tracker: Arc<AtomicUsize>) -> Self {
        self.max_observed_in_flight_puts = Some(tracker);
        self
    }

    pub async fn run(mut self, cancel: CancellationToken) -> Result<()> {
        let mut ticker: Option<Interval> =
            self.config
                .flush_interval
                .filter(|d| !d.is_zero())
                .map(|d| {
                    let mut interval = interval_at(tokio::time::Instant::now() + d, d);
                    interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
                    interval
                });

        let cursors = Arc::clone(self.wal_flusher.cursors());
        loop {
            // Promote ready encoded buffer -> Stage 2 PUT if idle.
            self.maybe_start_put();
            // Fill Stage 1 encode-ahead if capacity and triggers permit.
            self.maybe_start_stage1().await;

            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    debug!("WAL flush pipeline received cancellation");
                    break;
                }
                err = cursors.wait_for_failure(), if !self.poisoned => {
                    self.poison_and_drain_waiters(&err);
                }
                Some(put_outcome) = self.in_flight_puts.next(), if !self.in_flight_puts.is_empty() => {
                    if self.in_flight_puts.is_empty() {
                        self.in_flight_put_started_at = None;
                        self.jit_wakeup = None;
                    }
                    self.handle_put_outcome(put_outcome);
                }
                stage1_join = async {
                    self.stage1
                        .as_mut()
                        .expect("guarded by is_some")
                        .await
                }, if self.stage1.is_some() => {
                    self.stage1 = None;
                    match stage1_join {
                        Ok((stage1_result, _slice_global_end)) => {
                            self.handle_stage1_result(stage1_result);
                        }
                        Err(join_err) => {
                            let err = Error::writer_poisoned(format!(
                                "WAL Stage-1 encode task panicked: {join_err}"
                            ));
                            error!("{err}");
                            self.handle_failure(err);
                        }
                    }
                }
                msg = self.flush_rx.recv() => {
                    match msg {
                        Some(first) => {
                            self.handle_trigger(first).await;
                            // Drain all already-queued triggers in one pass so
                            // coalesced NextPending / explicit done waiters are
                            // visible before Stage-0 admission.
                            while let Ok(next) = self.flush_rx.try_recv() {
                                self.handle_trigger(next).await;
                            }
                        }
                        None => {
                            debug!("WAL flush channel closed");
                            break;
                        }
                    }
                }
                _ = async {
                    self.jit_wakeup
                        .as_mut()
                        .expect("guarded by is_some")
                        .as_mut()
                        .await
                }, if self.jit_wakeup.is_some() => {
                    self.jit_wakeup = None;
                }
                _ = async {
                    ticker
                        .as_mut()
                        .expect("guarded by is_some")
                        .tick()
                        .await
                }, if ticker.is_some() => {
                    self.advance_trigger_to_latest().await;
                    if self.stage1.is_none()
                        && self.ready_encoded.is_none()
                        && self.in_flight_puts.is_empty()
                        && self.completed_puts.is_empty()
                        && self.triggered_target_global_end <= self.submitted_global
                    {
                        self.buffer_pool.evict_stale(GLOBAL_ENCODE_POOL_IDLE_TTL);
                    }
                }
            }
        }

        // Abort and join all spawned Stage-1 tasks before returning so no
        // in-flight Blob v2 pack upload can outlive `ShardWriter::abort()`.
        self.ready_encoded = None;
        self.in_flight_puts.clear();
        self.completed_puts.clear();
        self.uncommitted_global_ends.clear();
        self.in_flight_put_started_at = None;
        self.jit_wakeup = None;
        self.speculative_deferred_until_put_completes = false;
        self.drain_stage1_tasks().await;
        self.buffer_pool.evict_stale(GLOBAL_ENCODE_POOL_IDLE_TTL);
        Ok(())
    }

    fn cancel_stage1(&mut self) {
        self.retired_stage1.retain(|h| !h.is_finished());
        if let Some(handle) = self.stage1.take() {
            handle.abort();
            self.retired_stage1.push(handle);
        }
    }

    async fn drain_stage1_tasks(&mut self) {
        if let Some(handle) = self.stage1.take() {
            handle.abort();
            let _ = handle.await;
        }
        for handle in self.retired_stage1.drain(..) {
            handle.abort();
            let _ = handle.await;
        }
    }

    async fn advance_trigger_to_latest(&mut self) {
        if let Some(state_lock) = &self.memtable_state {
            let state = state_lock.read().await;
            // Advance to the *active* memtable's global_end (always >= every
            // frozen store's global_end) so active-memtable triggers arriving
            // while a frozen memtable is flushing are never dropped under
            // `max_wal_flush_interval = None`.
            let active_end = state.memtable.batch_store().global_end();
            self.triggered_target_global_end = self.triggered_target_global_end.max(active_end);
        } else if let Some(wal_only) = &self.wal_only_state {
            let next_pos = wal_only.next_batch_position();
            self.triggered_target_global_end = self.triggered_target_global_end.max(next_pos);
        }
    }

    async fn handle_trigger(&mut self, msg: TriggerWalFlush) {
        let TriggerWalFlush {
            source,
            end_batch_position,
            done,
        } = msg;

        // If already poisoned (including externally by IndexApplyHandler or
        // MemTableFlushHandler), drain all queued waiters plus this cell.
        if let Err(err) = self.wal_flusher.check_poisoned() {
            self.poison_and_drain_waiters(&err);
            if let Some(cell) = done {
                cell.write(Err(WalFlushFailure::from_error(&err)));
            }
            return;
        }

        match source {
            WalFlushSource::NextPending => {
                self.advance_trigger_to_latest().await;
                if let Some(cell) = done {
                    let target = self.triggered_target_global_end;
                    if target <= self.wal_flusher.durable() {
                        cell.write(Ok(empty_flush_result()));
                    } else {
                        self.pending_done_waiters.push_back(DoneWaiter {
                            target_global_end: target,
                            cell,
                        });
                    }
                }
            }
            WalFlushSource::BatchStore { batch_store } => {
                let local_target = end_batch_position.min(batch_store.len());
                let target_global_end = batch_store.global_offset().saturating_add(local_target);
                self.triggered_target_global_end =
                    self.triggered_target_global_end.max(target_global_end);

                if let Some(cell) = done {
                    if target_global_end <= self.wal_flusher.durable() {
                        // Already durable (e.g., close() after zero-write replay or
                        // in-flight PUT finished before freeze message was popped).
                        let pos = batch_store.last_wal_entry_position();
                        let result = if pos > 0 {
                            WalFlushResult {
                                entry: Some(WalEntry {
                                    position: pos,
                                    writer_epoch: self.wal_flusher.writer_epoch(),
                                    num_batches: 0,
                                }),
                                wal_io_duration: Duration::ZERO,
                                wal_bytes: 0,
                            }
                        } else {
                            empty_flush_result()
                        };
                        cell.write(Ok(result));
                    } else {
                        self.pending_done_waiters.push_back(DoneWaiter {
                            target_global_end,
                            cell,
                        });
                    }
                }
            }
            WalFlushSource::WalOnly { state } => {
                let target_global_end = end_batch_position.min(state.next_batch_position());
                self.triggered_target_global_end =
                    self.triggered_target_global_end.max(target_global_end);

                if let Some(cell) = done {
                    if target_global_end <= self.wal_flusher.durable() {
                        let pos = self.wal_flusher.last_flushed_wal_entry_position();
                        let result = if pos > 0 {
                            WalFlushResult {
                                entry: Some(WalEntry {
                                    position: pos,
                                    writer_epoch: self.wal_flusher.writer_epoch(),
                                    num_batches: 0,
                                }),
                                wal_io_duration: Duration::ZERO,
                                wal_bytes: 0,
                            }
                        } else {
                            empty_flush_result()
                        };
                        cell.write(Ok(result));
                    } else {
                        self.pending_done_waiters.push_back(DoneWaiter {
                            target_global_end,
                            cell,
                        });
                    }
                }
            }
        }
    }

    /// Whether this writer is still in Zone-1 serial warm-up after writing a
    /// startup fence sentinel (`[p_fence + 1, p_fence + MAX_IN_FLIGHT_WAL_PUTS)`).
    ///
    /// Keeping concurrency at 1 until `next_commit_pos >= p_fence + K` ensures
    /// any late predecessor orphan landing inside Zone 1 can be safely skipped
    /// serially without colliding with a concurrently allocated Zone-2 slot.
    fn in_zone1(&self) -> bool {
        self.config.fence_position.is_some_and(|p_fence| {
            let zone2_start = p_fence.saturating_add(MAX_IN_FLIGHT_WAL_PUTS as u64);
            self.next_commit_pos < zone2_start || self.next_pos < zone2_start
        })
    }

    /// Current active concurrency cap (`1` in Stage A / Zone 1; up to
    /// `config.max_in_flight_puts <= MAX_IN_FLIGHT_WAL_PUTS` in Zone 2).
    fn effective_max_in_flight(&self) -> usize {
        let configured = self
            .config
            .max_in_flight_puts
            .clamp(1, MAX_IN_FLIGHT_WAL_PUTS);
        if configured <= 1 || self.in_zone1() {
            1
        } else {
            configured
        }
    }

    /// Number of uncommitted WAL positions spanning `[next_commit_pos, next_pos)`.
    fn uncommitted_position_span(&self) -> u64 {
        self.next_pos.saturating_sub(self.next_commit_pos)
    }

    /// Per-slice byte ceiling:
    /// - When `effective_max_in_flight == 1`: coalesce up to
    ///   `min(32 MiB, per_shard_budget / 2).max(max_wal_buffer_size)` so
    ///   high-concurrency bursts do not fragment into extra sequential S3 PUTs.
    /// - When `effective_max_in_flight > 1` (pipelined `K > 1`): slice at
    ///   `max_wal_buffer_size` so bursts fill all `K` concurrent PUT pipes.
    fn active_slice_byte_cap(&self) -> usize {
        if self.effective_max_in_flight() > 1 {
            return self.config.max_wal_buffer_size;
        }
        let half_budget = self.config.memory_budget.per_shard_budget_bytes() / 2;
        if half_budget == 0 {
            return self.config.max_wal_buffer_size;
        }
        DEFAULT_SINGLE_PUT_COALESCE_CAP_BYTES
            .min(half_budget)
            .max(self.config.max_wal_buffer_size)
    }

    async fn maybe_start_stage1(&mut self) {
        if self.poisoned || self.stage1.is_some() || self.ready_encoded.is_some() {
            self.jit_wakeup = None;
            return;
        }
        // Keep `submitted_global` >= `durable` (e.g., if a direct test flush
        // advanced `durable`).
        let durable = self.wal_flusher.durable();
        if self.submitted_global < durable {
            self.submitted_global = durable;
        }
        if self.submitted_global >= self.triggered_target_global_end {
            self.jit_wakeup = None;
            return;
        }

        let is_primary = self.in_flight_puts.is_empty() && self.completed_puts.is_empty();
        if !is_primary && self.speculative_deferred_until_put_completes {
            return;
        }
        let has_open_put_slot =
            self.uncommitted_position_span() < self.effective_max_in_flight() as u64;
        // When `K > 1` and a PUT slot is open right now, encode immediately so
        // concurrent PUT pipes stay saturated. When `K == 1` and a PUT is
        // already in flight, apply group-commit-preserving JIT scheduling.
        if !is_primary && !has_open_put_slot && !self.should_start_speculative_encode().await {
            return;
        }
        self.jit_wakeup = None;

        let Some(slice) = self.snapshot_next_slice(is_primary).await else {
            return;
        };

        let slice_global_end = slice.global_end;
        self.submitted_global = slice_global_end;
        let writer_epoch = self.wal_flusher.writer_epoch();

        // Spawn Stage 1 independently on the Tokio runtime so Blob v2
        // `finish_blob_pack().await` and IPC encoding keep progressing even
        // while `WalFlushLoop` awaits `WriterState.read()`.
        let pool = Arc::clone(&self.buffer_pool);
        let pipelined = self.config.max_in_flight_puts > 1;
        self.stage1 = Some(tokio::spawn(encode_slice_future(
            slice,
            writer_epoch,
            pipelined,
            pool,
        )));
    }

    /// Decide whether to start speculative Stage-1 encoding while a single
    /// PUT (`K = 1`) is already in flight.
    ///
    /// Starting speculative encoding immediately for an immutable frozen store,
    /// an explicit `done` barrier (`freeze`/`close`), a full coalesced slice
    /// (`>= coalesce_cap`), or an encode-bound workload (`2 * encode >= io`)
    /// gives 100% overlap with zero group-commit loss. For S3-RTT-bound active
    /// stores below the coalesce cap, deferring until just-in-time before the
    /// active PUT finishes preserves full group-commit coalescing while still
    /// hiding the IPC encode latency behind the tail of the PUT.
    async fn should_start_speculative_encode(&mut self) -> bool {
        if self.speculative_deferred_until_put_completes {
            return false;
        }
        // Explicit `done` barrier (`freeze`/`close`) or first unmeasured PUT:
        // encode immediately.
        if self
            .pending_done_waiters
            .iter()
            .any(|w| w.target_global_end > self.submitted_global)
        {
            return true;
        }

        let coalesce_cap = self.active_slice_byte_cap();

        // Check if the oldest pending store is frozen (immutable) or already
        // reached `coalesce_cap`.
        if let Some(state_lock) = &self.memtable_state {
            let (is_frozen, pending_bytes) = {
                let state = state_lock.read().await;
                let active = state.memtable.batch_store();
                let Some(store) = next_pending_store(
                    state
                        .frozen_memtables
                        .iter()
                        .map(|f| f.memtable.batch_store()),
                    Arc::clone(&active),
                    self.submitted_global,
                ) else {
                    return false;
                };
                let is_frozen = !Arc::ptr_eq(&store, &active);
                let local_start = store.local_end(self.submitted_global);
                let local_limit = store.local_end(self.triggered_target_global_end);
                let mut bytes = 0usize;
                for idx in local_start..local_limit {
                    if let Some(b) = store.get(idx) {
                        bytes = bytes.saturating_add(b.estimated_size);
                        if bytes >= coalesce_cap {
                            break;
                        }
                    }
                }
                (is_frozen, bytes)
            };
            if is_frozen || (coalesce_cap > 0 && pending_bytes >= coalesce_cap) {
                return true;
            }
        } else if let Some(wal_only) = &self.wal_only_state {
            // In WAL-only mode, check unsubmitted queued bytes against
            // `coalesce_cap`.
            if coalesce_cap > 0 && wal_only.queue_bytes() >= coalesce_cap {
                return true;
            }
        }

        // Just-in-time overlap check using observed PUT vs encode durations.
        let Some(put_started) = self.in_flight_put_started_at else {
            return true;
        };
        if self.ewma_io_duration.is_zero() {
            return true;
        }
        let lead_time = self
            .ewma_encode_duration
            .saturating_mul(2)
            .max(MIN_JIT_ENCODE_LEAD_TIME);
        let target_delay = self.ewma_io_duration.saturating_sub(lead_time);
        let elapsed = put_started.elapsed();
        if elapsed >= target_delay {
            return true;
        }
        if self.jit_wakeup.is_none() {
            let remaining = target_delay.saturating_sub(elapsed);
            self.jit_wakeup = Some(Box::pin(tokio::time::sleep(remaining)));
        }
        false
    }

    async fn snapshot_next_slice(&mut self, is_primary: bool) -> Option<PendingSlice> {
        let max_bytes = self.active_slice_byte_cap();

        if let Some(state_lock) = &self.memtable_state {
            let store = {
                let state = state_lock.read().await;
                next_pending_store(
                    state
                        .frozen_memtables
                        .iter()
                        .map(|f| f.memtable.batch_store()),
                    state.memtable.batch_store(),
                    self.submitted_global,
                )?
            };

            let local_start = store.local_end(self.submitted_global);
            let local_limit = store.local_end(self.triggered_target_global_end);
            if local_start >= local_limit {
                return None;
            }

            // Accumulate complete write groups (`end_of_write == true`) up to
            // `max_wal_buffer_size`, always taking >= 1 complete write group.
            let committed_len = store.len();
            let mut batches = Vec::new();
            let mut estimated_bytes = 0usize;
            let mut idx = local_start;
            let mut groups_taken = 0usize;
            while idx < local_limit {
                let mut group_end = idx;
                let mut group_bytes = 0usize;
                while group_end < committed_len {
                    let Some(stored) = store.get(group_end) else {
                        break;
                    };
                    let is_end = store.is_end_of_write(group_end);
                    group_bytes = group_bytes.saturating_add(stored.estimated_size);
                    group_end += 1;
                    if is_end {
                        break;
                    }
                }
                if groups_taken > 0
                    && max_bytes > 0
                    && max_bytes != usize::MAX
                    && estimated_bytes.saturating_add(group_bytes) > max_bytes
                {
                    break;
                }
                for pos in idx..group_end {
                    let stored = store.get(pos)?;
                    batches.push(stored.data.clone());
                }
                estimated_bytes = estimated_bytes.saturating_add(group_bytes);
                idx = group_end;
                groups_taken += 1;
                if max_bytes > 0 && max_bytes != usize::MAX && estimated_bytes >= max_bytes {
                    break;
                }
            }
            if batches.is_empty() {
                return None;
            }

            let ipc_estimate = estimate_ipc_bytes(&batches);
            let reservation = if is_primary {
                self.config.memory_budget.reserve_primary(ipc_estimate)
            } else {
                self.config
                    .memory_budget
                    .try_reserve_speculative(ipc_estimate)?
            };

            let generation = Some(store.generation());
            // Every snapshotted batch was covered before it committed.
            let oldest_write_millis = store.oldest_write_millis().unwrap_or(0);
            let blob_write_millis = store.oldest_blob_write_millis(local_start..idx);
            let global_end = store.global_offset() + idx;
            return Some(PendingSlice {
                source: SliceSource::BatchStore(store),
                batches,
                generation,
                oldest_write_millis,
                blob_write_millis,
                global_end,
                estimated_bytes: ipc_estimate,
                started_at: Instant::now(),
                reservation,
            });
        }

        let wal_only = self.wal_only_state.as_ref()?;
        let cap = if max_bytes == usize::MAX {
            0
        } else {
            max_bytes
        };
        let slice =
            wal_only.snapshot_from(self.submitted_global, self.triggered_target_global_end, cap)?;
        let ipc_estimate = estimate_ipc_bytes(&slice.batches);
        let reservation = if is_primary {
            self.config.memory_budget.reserve_primary(ipc_estimate)
        } else {
            self.config
                .memory_budget
                .try_reserve_speculative(ipc_estimate)?
        };
        Some(PendingSlice {
            source: SliceSource::WalOnly(Arc::clone(wal_only)),
            batches: slice.batches,
            generation: None,
            // WAL-only entries reference no Blob v2 uploads, so now is a valid bound.
            oldest_write_millis: crate::utils::temporal::utc_now().timestamp_millis(),
            blob_write_millis: None,
            global_end: slice.global_end,
            estimated_bytes: ipc_estimate,
            started_at: Instant::now(),
            reservation,
        })
    }

    fn handle_stage1_result(&mut self, result: Result<Option<EncodedWalSlice>>) {
        match result {
            Ok(Some(encoded)) => {
                self.ewma_encode_duration =
                    update_ewma(self.ewma_encode_duration, encoded.encode_duration);
                #[cfg(test)]
                if !self.in_flight_puts.is_empty()
                    && let Some(counter) = &self.overlapped_encodes
                {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
                debug_assert!(self.ready_encoded.is_none());
                self.ready_encoded = Some(encoded);
            }
            Ok(None) => {
                // Speculative encode grew beyond per-shard cap or available
                // global permits and dropped its buffer immediately. Roll back
                // `submitted_global` and wait for the active PUT to finish
                // before encoding this slice as primary.
                self.submitted_global = self
                    .uncommitted_global_ends
                    .values()
                    .copied()
                    .chain(self.completed_puts.values().map(|slot| slot.global_end))
                    .max()
                    .unwrap_or_else(|| self.wal_flusher.durable());
                self.speculative_deferred_until_put_completes = true;
            }
            Err(err) => {
                error!("WAL Stage-1 encode/pack failed: {err}");
                self.handle_failure(err);
            }
        }
    }

    fn maybe_start_put(&mut self) {
        if self.poisoned {
            return;
        }
        let limit = self.effective_max_in_flight() as u64;
        if self.uncommitted_position_span() >= limit {
            return;
        }
        let Some(encoded) = self.ready_encoded.take() else {
            return;
        };

        let assigned_pos = self.next_pos;
        let Some(next) = assigned_pos.checked_add(1) else {
            let err = Error::writer_poisoned("WAL position overflow during pipelined allocation");
            self.wal_flusher.mark_terminal_failure(&err);
            self.poison_and_drain_waiters(&err);
            return;
        };
        self.next_pos = next;
        let allow_conflict_advance = self.in_zone1() || limit <= 1;

        let appender = Arc::clone(self.wal_flusher.wal_appender());
        // Cleanup keeps a payload only while it is younger than the deadline
        // or a durable WAL entry covers it, so the entry must land within it.
        let deadline_millis = encoded.blob_write_millis.map(|ts| {
            let deadline =
                i64::try_from(self.config.blob_upload_deadline.as_millis()).unwrap_or(i64::MAX);
            ts.saturating_add(deadline)
        });
        self.uncommitted_global_ends
            .insert(assigned_pos, encoded.global_end);
        self.in_flight_put_started_at = Some(Instant::now());
        self.in_flight_puts.push(
            async move {
                let EncodedWalSlice {
                    source,
                    wal_data,
                    blob_write_millis: _,
                    num_batches,
                    num_rows,
                    global_end,
                    encode_duration: _,
                    started_at,
                    reservation,
                } = encoded;

                let io_start = Instant::now();
                let result = appender
                    .put_encoded_at_position(
                        assigned_pos,
                        wal_data,
                        num_batches,
                        num_rows,
                        allow_conflict_advance,
                        deadline_millis,
                    )
                    .await;
                let wal_io_duration = io_start.elapsed();
                // Drop reservation immediately upon PUT completion (`wal_data`
                // was already consumed and dropped inside `put_encoded_at_position`).
                drop(reservation);

                PutOutcome {
                    result,
                    assigned_pos,
                    allow_conflict_advance,
                    source,
                    global_end,
                    num_batches,
                    wal_io_duration,
                    started_at,
                }
            }
            .boxed(),
        );

        #[cfg(test)]
        if let Some(tracker) = &self.max_observed_in_flight_puts {
            tracker.fetch_max(self.in_flight_puts.len(), Ordering::Relaxed);
        }
    }

    fn handle_put_outcome(&mut self, outcome: PutOutcome) {
        self.speculative_deferred_until_put_completes = false;
        let PutOutcome {
            result,
            assigned_pos,
            allow_conflict_advance,
            source,
            global_end,
            num_batches,
            wal_io_duration,
            started_at,
        } = outcome;

        self.uncommitted_global_ends.remove(&assigned_pos);

        match result {
            Ok(append_result) => {
                self.ewma_io_duration = update_ewma(self.ewma_io_duration, wal_io_duration);
                let actual_pos = append_result.entry_position;
                // Zone-1 / single-slot orphan skip: when a serial slot skipped
                // past a predecessor's late orphan (`actual_pos > assigned_pos`),
                // advance both cursors past the orphan before committing.
                if allow_conflict_advance && actual_pos > assigned_pos {
                    debug_assert!(self.in_flight_puts.is_empty() && self.completed_puts.is_empty());
                    self.next_commit_pos = actual_pos;
                    self.next_pos = actual_pos.saturating_add(1);
                }

                self.completed_puts.insert(
                    actual_pos,
                    CompletedSlot {
                        append_result,
                        source,
                        global_end,
                        num_batches,
                        wal_io_duration,
                        started_at,
                    },
                );
                self.drain_committed_prefix();
            }
            Err(err) => {
                error!("WAL Stage-2 PUT at position {assigned_pos} failed: {err}");
                // When multiple positions are uncommitted (`K > 1`), any failed
                // slot can leave a hole beneath higher in-flight/completed slots.
                // Self-fence & poison immediately without ever advancing durable
                // past the gap.
                let has_pipelined_peers =
                    !self.in_flight_puts.is_empty() || !self.completed_puts.is_empty();
                let err = if has_pipelined_peers && !is_terminal_failure(&err) {
                    Error::writer_poisoned(format!(
                        "pipelined WAL PUT failed at position {assigned_pos} with concurrent slots in flight; \
                         self-fencing to prevent gap advancement: {err}"
                    ))
                } else {
                    // Roll `next_pos` back on non-terminal single-slot error so
                    // the next retry targets the same position.
                    if !is_terminal_failure(&err) && !has_pipelined_peers {
                        self.next_pos = self.next_commit_pos;
                    }
                    err
                };
                self.handle_failure(err);
            }
        }
    }

    /// Advance durability strictly across the contiguous completed prefix
    /// starting at `next_commit_pos`, preserving WAL position order, PK LWW
    /// recency, and per-generation `covered_wal_entry_position` accuracy.
    fn drain_committed_prefix(&mut self) {
        while let Some(slot) = self.completed_puts.remove(&self.next_commit_pos) {
            let CompletedSlot {
                append_result,
                source,
                global_end,
                num_batches,
                wal_io_duration,
                started_at,
            } = slot;

            self.next_commit_pos = self.next_commit_pos.saturating_add(1);

            // Record durable WAL positions BEFORE advancing `cursors.durable`
            // so any waiter waking on `durable` immediately observes the new
            // WAL entry position without acquiring `WriterState`.
            match &source {
                SliceSource::BatchStore(store) => {
                    store.record_wal_entry_position(append_result.entry_position);
                }
                SliceSource::WalOnly(state) => {
                    state.commit_flushed(num_batches);
                }
            }
            self.wal_flusher
                .record_flushed_wal_entry_position(append_result.entry_position);
            self.wal_flusher
                .wal_appender()
                .update_next_entry_position_hint(self.next_commit_pos);
            self.wal_flusher.advance_durable(global_end);
            self.wal_flusher.signal_wal_flush_complete();

            let elapsed = started_at.elapsed();
            self.stats
                .record_wal_flush(elapsed, append_result.wal_bytes);
            self.stats.record_wal_io(wal_io_duration);
            if let Some(observer) = &self.observer {
                observer.on_wal_flush(elapsed, append_result.wal_bytes);
            }

            let flush_result = WalFlushResult {
                entry: Some(WalEntry {
                    position: append_result.entry_position,
                    writer_epoch: self.wal_flusher.writer_epoch(),
                    num_batches: append_result.num_batches,
                }),
                wal_io_duration,
                wal_bytes: append_result.wal_bytes,
            };

            // Resolve completion waiters per committed slot so a frozen
            // generation's `done` cell gets its exact covered WAL entry
            // position and never leaks a later generation's position.
            let mut remaining = VecDeque::with_capacity(self.pending_done_waiters.len());
            while let Some(waiter) = self.pending_done_waiters.pop_front() {
                if waiter.target_global_end <= global_end {
                    waiter.cell.write(Ok(flush_result.clone()));
                } else {
                    remaining.push_back(waiter);
                }
            }
            self.pending_done_waiters = remaining;
        }
    }

    fn poison_and_drain_waiters(&mut self, err: &Error) {
        let failure = WalFlushFailure::from_error(err);
        self.poisoned = true;
        // Abort and retain any in-flight Stage-1 handle (so shutdown joins it
        // cleanly and any in-flight Blob v2 upload stops immediately) and drop
        // staged buffers / PUT futures; no cursor can advance after poison.
        self.cancel_stage1();
        self.ready_encoded = None;
        self.in_flight_puts.clear();
        self.completed_puts.clear();
        self.uncommitted_global_ends.clear();
        self.in_flight_put_started_at = None;
        self.jit_wakeup = None;
        self.speculative_deferred_until_put_completes = false;
        while let Some(waiter) = self.pending_done_waiters.pop_front() {
            waiter.cell.write(Err(failure.clone()));
        }
    }

    fn handle_failure(&mut self, err: Error) {
        let failure = WalFlushFailure::from_error(&err);
        if is_terminal_failure(&err) {
            self.wal_flusher.mark_terminal_failure(&err);
            self.poison_and_drain_waiters(&err);
        } else {
            // Non-terminal error: abort and retain speculative Stage-1 work,
            // drop staged buffers behind the failed slice, and reset both
            // `submitted_global` and `triggered_target_global_end` back to the
            // furthest still-in-flight or durable boundary.
            self.cancel_stage1();
            self.ready_encoded = None;
            let rollback_global = self
                .uncommitted_global_ends
                .values()
                .copied()
                .chain(self.completed_puts.values().map(|slot| slot.global_end))
                .max()
                .unwrap_or_else(|| self.wal_flusher.durable());
            self.submitted_global = rollback_global;
            self.triggered_target_global_end = rollback_global;
            let mut remaining = VecDeque::with_capacity(self.pending_done_waiters.len());
            while let Some(waiter) = self.pending_done_waiters.pop_front() {
                if waiter.target_global_end > rollback_global {
                    waiter.cell.write(Err(failure.clone()));
                } else {
                    remaining.push_back(waiter);
                }
            }
            self.pending_done_waiters = remaining;
        }
    }
}

/// Persistent Stage-1 async task: finalizes any shared Blob v2 pack before
/// serializing the snapshotted batch slice into uncompressed Arrow IPC bytes.
async fn encode_slice_future(
    slice: PendingSlice,
    writer_epoch: u64,
    pipelined: bool,
    pool: Arc<WalEncodeBufferPool>,
) -> (Result<Option<EncodedWalSlice>>, usize) {
    let PendingSlice {
        source,
        batches,
        generation,
        oldest_write_millis,
        blob_write_millis,
        global_end,
        estimated_bytes,
        started_at,
        mut reservation,
    } = slice;

    let result = async {
        // Blob descriptors must never enter the WAL before their shared pack
        // sidecar is finalized on storage.
        if let SliceSource::BatchStore(store) = &source {
            store.finish_blob_pack().await.map_err(|error| {
                Error::writer_poisoned(format!(
                    "failed to finalize Blob v2 pack before WAL append: {error}"
                ))
            })?;
        }

        validate_appender_batches(&batches)?;
        let num_batches = batches.len();
        let num_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();

        // Serialize uncompressed Arrow IPC directly inside this spawned Stage-1
        // task rather than hopping to `tokio::task::spawn_blocking`. Offloading
        // multi-MiB IPC buffers onto arbitrary blocking-pool threads causes
        // glibc malloc arena retention (+150-200 MiB RSS under 512 MiB cgroups)
        // when buffers are allocated on blocking threads and dropped on async
        // worker threads, while direct encoding matches the existing worker
        // thread pool and preserves full overlap with Stage-2 network PUTs.
        let encode_start = Instant::now();
        let target_cap = estimated_bytes.min(MAX_IPC_PREALLOC_BYTES);
        let mut wal_bytes = pool.checkout_for_reservation(target_cap, &mut reservation);
        serialize_appender_batches_into(
            &mut wal_bytes,
            &batches,
            writer_epoch,
            generation,
            Some(oldest_write_millis),
            pipelined,
        )?;
        let encode_duration = encode_start.elapsed();
        // Charge the full allocated `Vec::capacity()` (not just `.len()`) so
        // reused buffer headroom is accounted for in both per-shard bytes and
        // the shared global semaphore while the slice is in flight. If a
        // speculative buffer grew beyond either cap, drop it immediately so no
        // under-permitted buffer is ever held across a PUT.
        let actual_cap = wal_bytes.capacity().max(wal_bytes.len());
        if !reservation.try_reconcile_actual_bytes(actual_cap) {
            drop(wal_bytes);
            drop(reservation);
            return Ok(None);
        }
        let wal_data = PooledWalBytes::into_bytes(wal_bytes, &pool);

        Ok(Some(EncodedWalSlice {
            source,
            wal_data,
            blob_write_millis,
            num_batches,
            num_rows,
            global_end,
            encode_duration,
            started_at,
            reservation,
        }))
    }
    .await;

    (result, global_end)
}

fn update_ewma(prev: Duration, sample: Duration) -> Duration {
    if prev.is_zero() {
        sample
    } else {
        // 0.75 * prev + 0.25 * sample
        Duration::from_nanos(
            ((prev.as_nanos() * 3 + sample.as_nanos()) / 4).min(u64::MAX as u128) as u64,
        )
    }
}
