// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-build DataFusion `MemoryPool` broker, RAII `SegmentLease` accounting,
//! persistent cancellation-aware `DrainGuard`, and reclaimable finished-worker
//! coordination for FTS / inverted index builds.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{
    FairSpillPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use lance_core::{Error, Result};
use tokio::sync::{Notify, OwnedMutexGuard, watch};

use super::pipeline::Stop;

const MIN_CHUNK_BYTES: usize = 64 << 10;
const MAX_CHUNK_BYTES: usize = 1 << 20;
const MAX_RETAINED_CREDIT_CAP_BYTES: usize = 16 << 20;

/// Exact worst-case heap byte growth when appending `added` elements to a
/// `Vec<T>` with current `(len, cap)` via `push` or amortized `reserve`.
#[inline]
pub(in super::super) fn vec_growth_bound_bytes<T>(len: usize, cap: usize, added: usize) -> usize {
    let elem = std::mem::size_of::<T>();
    if elem == 0 || added == 0 {
        return 0;
    }
    let Some(needed) = len.checked_add(added) else {
        return usize::MAX;
    };
    if needed <= cap {
        return 0;
    }
    let min_cap = if elem == 1 {
        8
    } else if elem <= 1024 {
        4
    } else {
        1
    };
    let mut next_cap = cap.max(min_cap);
    while next_cap < needed {
        next_cap = match next_cap.checked_mul(2) {
            Some(doubled) => doubled,
            None => return usize::MAX,
        };
    }
    next_cap.saturating_sub(cap).saturating_mul(elem)
}

/// Exact worst-case heap byte growth for a single bulk `Vec::reserve` /
/// `Vec::resize_with` / `Vec::extend_from_slice` adding `added` elements to
/// `(len, cap)`. Matches Rust std `RawVec::grow_amortized`:
/// `max(cap * 2, len + added, min_cap)`.
#[inline]
pub(in super::super) fn vec_bulk_reserve_growth_bound_bytes<T>(
    len: usize,
    cap: usize,
    added: usize,
) -> usize {
    let elem = std::mem::size_of::<T>();
    if elem == 0 || added == 0 {
        return 0;
    }
    let Some(needed) = len.checked_add(added) else {
        return usize::MAX;
    };
    if needed <= cap {
        return 0;
    }
    let min_cap = if elem == 1 {
        8
    } else if elem <= 1024 {
        4
    } else {
        1
    };
    let next_cap = needed.max(cap.saturating_mul(2)).max(min_cap);
    next_cap.saturating_sub(cap).saturating_mul(elem)
}

#[derive(Debug)]
pub(super) enum AcquireError {
    /// Another worker currently holds `DrainGuard`; siblings must flush and
    /// wait for the drain barrier to clear instead of re-acquiring memory.
    DrainActive,
    /// Growing this destination `SegmentLease` would exceed its cumulative
    /// `max_bytes` cap (e.g., `pipeline.rs`'s `run_memory_limit_bytes`).
    CapExceeded,
    /// The underlying DataFusion `MemoryPool` denied `try_grow`.
    Exhausted(DataFusionError),
}

impl AcquireError {
    pub(super) fn into_lance_error(self) -> Error {
        match self {
            Self::Exhausted(err) => Error::from(err),
            Self::DrainActive => {
                Error::execution("FTS memory reservation blocked by active drain".to_owned())
            }
            Self::CapExceeded => {
                Error::invalid_input("FTS builder memory exceeds configured run cap".to_owned())
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DrainWaitOutcome {
    /// Pool now has headroom for the requested bytes.
    HeadroomAvailable,
    /// All sibling workers (active + parked finished + in-flight flushes) have
    /// dropped to 0 bytes (`others_bytes == 0`).
    Quiesced,
}

/// Lightweight build-scoped counters for observability, tests, and acceptance
/// verification.
#[derive(Debug, Default)]
pub struct FtsMemoryStats {
    pub try_grow_failures: AtomicU64,
    pub reactive_flushes: AtomicU64,
    pub drain_activations: AtomicU64,
    pub oversize_grants: AtomicU64,
    pub reclaimed_finished_tails: AtomicU64,
    pub merge_admission_denials: AtomicU64,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FtsMemoryStatsSnapshot {
    pub try_grow_failures: u64,
    pub reactive_flushes: u64,
    pub drain_activations: u64,
    pub oversize_grants: u64,
    pub reclaimed_finished_tails: u64,
    pub merge_admission_denials: u64,
}

#[cfg(test)]
impl FtsMemoryStats {
    pub fn snapshot(&self) -> FtsMemoryStatsSnapshot {
        FtsMemoryStatsSnapshot {
            try_grow_failures: self.try_grow_failures.load(Ordering::Relaxed),
            reactive_flushes: self.reactive_flushes.load(Ordering::Relaxed),
            drain_activations: self.drain_activations.load(Ordering::Relaxed),
            oversize_grants: self.oversize_grants.load(Ordering::Relaxed),
            reclaimed_finished_tails: self.reclaimed_finished_tails.load(Ordering::Relaxed),
            merge_admission_denials: self.merge_admission_denials.load(Ordering::Relaxed),
        }
    }
}

/// Pool-backed flush working-set headroom policy enforced directly inside
/// `FtsMemoryBroker`'s DataFusion `MemoryReservation`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct FlushHeadroomPolicy {
    /// Fixed flush writer/upload working-set bytes reserved while any worker
    /// holds buffered state (e.g., `write_buffer_bytes + posting_batch_bytes`
    /// under constrained Linux cgroups).
    pub(super) fixed_bytes: usize,
    /// Multiplier applied to the largest live worker's active reservation to
    /// reserve partition-proportional flush serialization headroom (`tokens.to_batch()`,
    /// posting batch encoding, and writer/upload buffers) in the `MemoryPool`.
    pub(super) max_worker_multiplier: usize,
}

impl FlushHeadroomPolicy {
    fn is_enabled(self) -> bool {
        self.fixed_bytes > 0 || self.max_worker_multiplier > 0
    }
}

struct BrokerState {
    /// Single spillable DataFusion reservation shared by all workers, queued
    /// runs, in-flight flushes, tail partitions, and reserved flush working-set
    /// headroom of this FTS build.
    ///
    /// Invariant:
    /// `reservation.size() == active_worker_bytes + tail_bytes + flush_headroom_bytes`.
    reservation: MemoryReservation,
    active_worker_bytes: usize,
    tail_bytes: usize,
    flush_headroom_bytes: usize,
    worker_bytes: Vec<usize>,
    permit_holder_id: u64,
    permit_holder_bytes: usize,
    drain_active: bool,
    drain_epoch: u64,
    active_ingesting_workers: usize,
}

impl BrokerState {
    fn others_bytes(&self) -> usize {
        self.active_worker_bytes
            .saturating_sub(self.permit_holder_bytes)
    }

    fn worker_slot(worker_id: u64) -> Option<usize> {
        usize::try_from(worker_id.checked_sub(1)?).ok()
    }

    fn worker_current_bytes(&self, worker_id: u64) -> usize {
        Self::worker_slot(worker_id)
            .and_then(|idx| self.worker_bytes.get(idx).copied())
            .unwrap_or(0)
    }

    fn add_worker_bytes(&mut self, worker_id: u64, delta: usize) {
        if let Some(idx) = Self::worker_slot(worker_id) {
            if idx >= self.worker_bytes.len() {
                self.worker_bytes.resize(idx + 1, 0);
            }
            self.worker_bytes[idx] = self.worker_bytes[idx].saturating_add(delta);
        }
    }

    fn sub_worker_bytes(&mut self, worker_id: u64, delta: usize) {
        if let Some(idx) = Self::worker_slot(worker_id)
            && let Some(slot) = self.worker_bytes.get_mut(idx)
        {
            *slot = slot.saturating_sub(delta);
        }
    }

    fn desired_flush_headroom(&self, policy: FlushHeadroomPolicy) -> usize {
        if !policy.is_enabled() || self.active_worker_bytes == 0 {
            return 0;
        }
        let max_worker = self.worker_bytes.iter().copied().max().unwrap_or(0);
        policy
            .fixed_bytes
            .saturating_add(max_worker.saturating_mul(policy.max_worker_multiplier))
    }

    fn flush_headroom_delta_for_growth(
        &self,
        worker_id: u64,
        delta: usize,
        is_tail: bool,
        policy: FlushHeadroomPolicy,
    ) -> usize {
        if is_tail || !policy.is_enabled() || delta == 0 {
            return 0;
        }
        let current_max = self.worker_bytes.iter().copied().max().unwrap_or(0);
        let candidate_worker = self.worker_current_bytes(worker_id).saturating_add(delta);
        let new_max = current_max.max(candidate_worker);
        let target = policy
            .fixed_bytes
            .saturating_add(new_max.saturating_mul(policy.max_worker_multiplier));
        target.saturating_sub(self.flush_headroom_bytes)
    }

    fn shrink_excess_flush_headroom(&mut self, policy: FlushHeadroomPolicy) -> usize {
        let target = self.desired_flush_headroom(policy);
        let release = self.flush_headroom_bytes.saturating_sub(target);
        if release > 0 {
            self.flush_headroom_bytes -= release;
        }
        release
    }

    fn debug_check_conservation(&self) {
        debug_assert_eq!(
            self.reservation.size(),
            self.active_worker_bytes + self.tail_bytes + self.flush_headroom_bytes,
            "FtsMemoryBroker conservation law violated"
        );
    }
}

pub(super) struct FtsMemoryBroker {
    state: Mutex<BrokerState>,
    /// Lock-free mirror of `(state.drain_active ? state.permit_holder_id : 0)`
    /// updated under `state` with `Ordering::Release` so the per-document hot
    /// path checks for active sibling drains with a single shared `Acquire`
    /// load instead of contending on the global mutex.
    drain_holder_id: AtomicU64,
    chunk_bytes: usize,
    max_retained_credit_bytes: usize,
    allow_soft_oversize: bool,
    max_builder_bytes: Option<usize>,
    flush_headroom: FlushHeadroomPolicy,
    drain_tx: watch::Sender<u64>,
    ingesting_tx: watch::Sender<usize>,
    freed_notify: Notify,
    barrier_notify: Notify,
    oversize_gate: Arc<tokio::sync::Mutex<()>>,
    stats: Arc<FtsMemoryStats>,
}

impl std::fmt::Debug for FtsMemoryBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FtsMemoryBroker")
            .field("chunk_bytes", &self.chunk_bytes)
            .field("max_retained_credit_bytes", &self.max_retained_credit_bytes)
            .field("allow_soft_oversize", &self.allow_soft_oversize)
            .field("max_builder_bytes", &self.max_builder_bytes)
            .field("flush_headroom", &self.flush_headroom)
            .finish()
    }
}

impl FtsMemoryBroker {
    pub(super) fn default_pool(total_pool_bytes: u64) -> Arc<dyn MemoryPool> {
        Arc::new(FairSpillPool::new(
            usize::try_from(total_pool_bytes).unwrap_or(usize::MAX),
        ))
    }

    pub(super) fn new(
        pool: Arc<dyn MemoryPool>,
        num_workers: usize,
        allow_soft_oversize: bool,
        max_builder_bytes: Option<usize>,
        stats: Arc<FtsMemoryStats>,
    ) -> Arc<Self> {
        Self::new_with_flush_headroom(
            pool,
            num_workers,
            allow_soft_oversize,
            max_builder_bytes,
            FlushHeadroomPolicy::default(),
            stats,
        )
    }

    pub(super) fn new_with_flush_headroom(
        pool: Arc<dyn MemoryPool>,
        num_workers: usize,
        allow_soft_oversize: bool,
        max_builder_bytes: Option<usize>,
        flush_headroom: FlushHeadroomPolicy,
        stats: Arc<FtsMemoryStats>,
    ) -> Arc<Self> {
        let workers = num_workers.max(1);
        let (chunk_bytes, max_retained_credit_bytes) = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => {
                if limit < MIN_CHUNK_BYTES {
                    (0, 0)
                } else {
                    let chunk = (limit / workers.saturating_mul(16).max(1))
                        .clamp(MIN_CHUNK_BYTES, MAX_CHUNK_BYTES)
                        .min(limit);
                    // Only retain extra prepaid credit above `chunk_bytes` when
                    // the pool is ample (>= 16 MiB per worker) so tight pools
                    // never hoard headroom in one worker's local credit lease.
                    let per_worker = limit / workers;
                    let retained = if per_worker >= (16 << 20) {
                        (per_worker / 8).clamp(chunk, MAX_RETAINED_CREDIT_CAP_BYTES)
                    } else {
                        chunk
                    };
                    (chunk, retained)
                }
            }
            MemoryLimit::Infinite => (MAX_CHUNK_BYTES, MAX_RETAINED_CREDIT_CAP_BYTES),
            MemoryLimit::Unknown => (0, 0),
        };

        let reservation = MemoryConsumer::new("FTSIndexBuilder")
            .with_can_spill(true)
            .register(&pool);

        let (drain_tx, _) = watch::channel(0u64);
        let (ingesting_tx, _) = watch::channel(workers);

        Arc::new(Self {
            state: Mutex::new(BrokerState {
                reservation,
                active_worker_bytes: 0,
                tail_bytes: 0,
                flush_headroom_bytes: 0,
                worker_bytes: vec![0; workers],
                permit_holder_id: 0,
                permit_holder_bytes: 0,
                drain_active: false,
                drain_epoch: 0,
                active_ingesting_workers: workers,
            }),
            drain_holder_id: AtomicU64::new(0),
            chunk_bytes,
            max_retained_credit_bytes,
            allow_soft_oversize,
            max_builder_bytes,
            flush_headroom,
            drain_tx,
            ingesting_tx,
            freed_notify: Notify::new(),
            barrier_notify: Notify::new(),
            oversize_gate: Arc::new(tokio::sync::Mutex::new(())),
            stats,
        })
    }

    pub(super) fn stats(&self) -> &Arc<FtsMemoryStats> {
        &self.stats
    }

    pub(super) fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub(super) fn max_retained_credit_bytes(&self) -> usize {
        self.max_retained_credit_bytes
    }

    pub(super) fn allow_soft_oversize(&self) -> bool {
        self.allow_soft_oversize
    }

    pub(super) fn max_builder_bytes(&self) -> Option<usize> {
        self.max_builder_bytes
    }

    pub(super) fn subscribe_drain(&self) -> watch::Receiver<u64> {
        self.drain_tx.subscribe()
    }

    pub(super) fn subscribe_ingesting(&self) -> watch::Receiver<usize> {
        self.ingesting_tx.subscribe()
    }

    pub(super) fn new_worker_lease(
        self: &Arc<Self>,
        worker_id: u64,
        max_bytes: Option<usize>,
    ) -> SegmentLease {
        SegmentLease {
            broker: self.clone(),
            worker_id,
            bytes: 0,
            max_bytes,
            is_tail: false,
        }
    }

    pub(super) fn new_tail_lease(self: &Arc<Self>) -> SegmentLease {
        SegmentLease {
            broker: self.clone(),
            worker_id: 0,
            bytes: 0,
            max_bytes: None,
            is_tail: true,
        }
    }

    pub(super) fn new_ingest_guard(self: &Arc<Self>) -> IngestWorkerGuard {
        IngestWorkerGuard {
            broker: self.clone(),
            finished: false,
        }
    }

    #[inline]
    pub(super) fn is_drain_active_for_other(&self, worker_id: u64) -> bool {
        let holder = self.drain_holder_id.load(Ordering::Acquire);
        holder != 0 && holder != worker_id
    }

    pub(super) fn try_acquire_chunk(
        &self,
        min_bytes: usize,
        preferred_bytes: usize,
        worker_id: u64,
        is_tail: bool,
    ) -> std::result::Result<usize, AcquireError> {
        self.try_acquire_chunk_inner(min_bytes, preferred_bytes, worker_id, is_tail, true)
    }

    fn try_acquire_chunk_inner(
        &self,
        min_bytes: usize,
        preferred_bytes: usize,
        worker_id: u64,
        is_tail: bool,
        record_failure: bool,
    ) -> std::result::Result<usize, AcquireError> {
        if min_bytes == 0 && preferred_bytes == 0 {
            return Ok(0);
        }
        let preferred = preferred_bytes.max(min_bytes);
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        if !is_tail && state.drain_active && state.permit_holder_id != worker_id {
            return Err(AcquireError::DrainActive);
        }
        let (granted, headroom_delta) = if preferred > min_bytes {
            let pref_headroom = state.flush_headroom_delta_for_growth(
                worker_id,
                preferred,
                is_tail,
                self.flush_headroom,
            );
            let pref_total = preferred.saturating_add(pref_headroom);
            match state.reservation.try_grow(pref_total) {
                Ok(()) => (preferred, pref_headroom),
                Err(_) => {
                    let min_headroom = state.flush_headroom_delta_for_growth(
                        worker_id,
                        min_bytes,
                        is_tail,
                        self.flush_headroom,
                    );
                    let min_total = min_bytes.saturating_add(min_headroom);
                    match state.reservation.try_grow(min_total) {
                        Ok(()) => (min_bytes, min_headroom),
                        Err(err) => {
                            if record_failure {
                                self.stats.try_grow_failures.fetch_add(1, Ordering::Relaxed);
                            }
                            return Err(AcquireError::Exhausted(err));
                        }
                    }
                }
            }
        } else {
            let min_headroom = state.flush_headroom_delta_for_growth(
                worker_id,
                min_bytes,
                is_tail,
                self.flush_headroom,
            );
            let min_total = min_bytes.saturating_add(min_headroom);
            match state.reservation.try_grow(min_total) {
                Ok(()) => (min_bytes, min_headroom),
                Err(err) => {
                    if record_failure {
                        self.stats.try_grow_failures.fetch_add(1, Ordering::Relaxed);
                    }
                    return Err(AcquireError::Exhausted(err));
                }
            }
        };

        if is_tail {
            state.tail_bytes += granted;
        } else {
            state.active_worker_bytes += granted;
            state.add_worker_bytes(worker_id, granted);
            state.flush_headroom_bytes += headroom_delta;
            if state.permit_holder_id == worker_id && worker_id != 0 {
                state.permit_holder_bytes += granted;
            }
        }
        state.debug_check_conservation();
        Ok(granted)
    }

    fn grow_oversize_internal(&self, delta: usize, worker_id: u64) {
        if delta == 0 {
            return;
        }
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        debug_assert!(self.allow_soft_oversize);
        debug_assert!(state.drain_active && state.permit_holder_id == worker_id && worker_id != 0);
        state.reservation.grow(delta);
        state.active_worker_bytes += delta;
        state.add_worker_bytes(worker_id, delta);
        state.permit_holder_bytes += delta;
        state.debug_check_conservation();
        self.stats.oversize_grants.fetch_add(1, Ordering::Relaxed);
    }

    fn release_bytes(&self, bytes: usize, worker_id: u64, is_tail: bool) {
        if bytes == 0 {
            return;
        }
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        let headroom_release = if is_tail {
            state.tail_bytes = state.tail_bytes.saturating_sub(bytes);
            0
        } else {
            state.active_worker_bytes = state.active_worker_bytes.saturating_sub(bytes);
            state.sub_worker_bytes(worker_id, bytes);
            if state.permit_holder_id == worker_id && worker_id != 0 {
                state.permit_holder_bytes = state.permit_holder_bytes.saturating_sub(bytes);
            }
            state.shrink_excess_flush_headroom(self.flush_headroom)
        };
        state.reservation.shrink(bytes + headroom_release);
        state.debug_check_conservation();
        drop(state);
        self.freed_notify.notify_waiters();
    }

    fn convert_worker_to_tail(&self, bytes: usize, worker_id: u64) {
        if bytes == 0 {
            return;
        }
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        state.active_worker_bytes = state.active_worker_bytes.saturating_sub(bytes);
        state.sub_worker_bytes(worker_id, bytes);
        if state.permit_holder_id == worker_id && worker_id != 0 {
            state.permit_holder_bytes = state.permit_holder_bytes.saturating_sub(bytes);
        }
        state.tail_bytes += bytes;
        let headroom_release = state.shrink_excess_flush_headroom(self.flush_headroom);
        if headroom_release > 0 {
            state.reservation.shrink(headroom_release);
        }
        state.debug_check_conservation();
        drop(state);
        if headroom_release > 0 {
            self.freed_notify.notify_waiters();
        }
    }

    fn reassign_worker_bytes(&self, bytes: usize, from_worker: u64, to_worker: u64) {
        if bytes == 0 || from_worker == to_worker {
            return;
        }
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        state.sub_worker_bytes(from_worker, bytes);
        state.add_worker_bytes(to_worker, bytes);
        if state.permit_holder_id == from_worker && from_worker != 0 {
            state.permit_holder_bytes = state.permit_holder_bytes.saturating_sub(bytes);
        }
        if state.permit_holder_id == to_worker && to_worker != 0 {
            state.permit_holder_bytes += bytes;
        }
        let headroom_release = state.shrink_excess_flush_headroom(self.flush_headroom);
        if headroom_release > 0 {
            state.reservation.shrink(headroom_release);
        }
        state.debug_check_conservation();
        drop(state);
        if headroom_release > 0 {
            self.freed_notify.notify_waiters();
        }
    }

    fn mark_worker_finished_ingesting(&self) {
        let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
        state.active_ingesting_workers = state.active_ingesting_workers.saturating_sub(1);
        let remaining = state.active_ingesting_workers;
        self.ingesting_tx.send_replace(remaining);
    }

    /// Wait until any active drain owned by another worker finishes, or until
    /// `stop` is cancelled.
    pub(super) async fn wait_until_drain_clears(&self, worker_id: u64, stop: &Stop) -> Result<()> {
        loop {
            let notified = self.barrier_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
                if !state.drain_active || state.permit_holder_id == worker_id {
                    return Ok(());
                }
            }
            tokio::select! {
                biased;
                _ = stop.cancelled() => {
                    return Err(Error::prerequisite_failed("FTS build cancelled while waiting on drain barrier"));
                }
                _ = notified => {}
            }
        }
    }

    /// Acquire the serialized `DrainGuard` for `worker_id`.
    ///
    /// Caller MUST hold zero bytes across all its leases before calling this
    /// method to prevent self-wait or circular deadlock.
    pub(super) async fn acquire_drain_guard(
        self: &Arc<Self>,
        worker_id: u64,
        stop: &Stop,
    ) -> Result<DrainGuard> {
        debug_assert_ne!(worker_id, 0);
        let gate_permit = tokio::select! {
            biased;
            _ = stop.cancelled() => {
                return Err(Error::prerequisite_failed("FTS build cancelled while acquiring drain guard"));
            }
            guard = self.oversize_gate.clone().lock_owned() => guard,
        };
        {
            let mut state = self.state.lock().expect("FtsMemoryBroker mutex poisoned");
            state.drain_active = true;
            state.permit_holder_id = worker_id;
            state.permit_holder_bytes = 0;
            self.drain_holder_id.store(worker_id, Ordering::Release);
            state.drain_epoch = state.drain_epoch.wrapping_add(1);
            let epoch = state.drain_epoch;
            self.drain_tx.send_replace(epoch);
        }
        self.stats.drain_activations.fetch_add(1, Ordering::Relaxed);
        Ok(DrainGuard {
            broker: self.clone(),
            worker_id,
            _gate_permit: gate_permit,
        })
    }
}

/// Persistent, cancellation-aware drain guard held while a worker waits for
/// sibling workers (both active and parked finished workers) to release memory
/// or while it completes a serialized soft-oversize document and flushes it.
pub(super) struct DrainGuard {
    broker: Arc<FtsMemoryBroker>,
    worker_id: u64,
    _gate_permit: OwnedMutexGuard<()>,
}

impl DrainGuard {
    pub(super) fn worker_id(&self) -> u64 {
        self.worker_id
    }

    /// Returns true if all sibling workers (including parked finished workers
    /// and in-flight flushes) currently hold 0 bytes.
    pub(super) fn is_quiesced(&self) -> bool {
        let state = self
            .broker
            .state
            .lock()
            .expect("FtsMemoryBroker mutex poisoned");
        state.others_bytes() == 0
    }

    /// Wait until all sibling workers (active + parked finished + in-flight
    /// flushes) have dropped to 0 bytes (`others_bytes == 0`).
    pub(super) async fn wait_for_quiescence(&self, stop: &Stop) -> Result<()> {
        let outcome = self.wait_for_capacity_or_quiescence(0, stop).await?;
        debug_assert_eq!(outcome, DrainWaitOutcome::Quiesced);
        Ok(())
    }

    /// Wait until either all siblings hold 0 bytes (`Quiesced`) or the pool
    /// can satisfy `try_grow(needed_bytes)` (`HeadroomAvailable`).
    pub(super) async fn wait_for_capacity_or_quiescence(
        &self,
        needed_bytes: usize,
        stop: &Stop,
    ) -> Result<DrainWaitOutcome> {
        loop {
            let notified = self.broker.freed_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self
                    .broker
                    .state
                    .lock()
                    .expect("FtsMemoryBroker mutex poisoned");
                if state.others_bytes() == 0 {
                    return Ok(DrainWaitOutcome::Quiesced);
                }
                if needed_bytes > 0 {
                    let headroom_delta = state.flush_headroom_delta_for_growth(
                        self.worker_id,
                        needed_bytes,
                        false,
                        self.broker.flush_headroom,
                    );
                    let probe = needed_bytes.saturating_add(headroom_delta);
                    if state.reservation.try_grow(probe).is_ok() {
                        state.reservation.shrink(probe);
                        state.debug_check_conservation();
                        return Ok(DrainWaitOutcome::HeadroomAvailable);
                    }
                }
            }
            tokio::select! {
                biased;
                _ = stop.cancelled() => {
                    return Err(Error::prerequisite_failed("FTS build cancelled while draining siblings"));
                }
                _ = notified => {}
            }
        }
    }
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        {
            let mut state = self
                .broker
                .state
                .lock()
                .expect("FtsMemoryBroker mutex poisoned");
            state.drain_active = false;
            state.permit_holder_id = 0;
            state.permit_holder_bytes = 0;
            self.broker.drain_holder_id.store(0, Ordering::Release);
        }
        self.broker.barrier_notify.notify_waiters();
    }
}

/// RAII guard tracking active ingesting workers so parked finished workers can
/// safely return in-memory `TailPartition`s once all workers finish `recv()`,
/// even if a worker exits early due to error or cancellation.
pub(super) struct IngestWorkerGuard {
    broker: Arc<FtsMemoryBroker>,
    finished: bool,
}

impl IngestWorkerGuard {
    pub(super) fn finish_ingesting(mut self) {
        if !self.finished {
            self.finished = true;
            self.broker.mark_worker_finished_ingesting();
        }
    }
}

impl Drop for IngestWorkerGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.broker.mark_worker_finished_ingesting();
        }
    }
}

/// RAII lease representing bytes currently charged to `FtsMemoryBroker`'s
/// DataFusion `MemoryReservation`.
#[derive(Debug)]
pub(super) struct SegmentLease {
    broker: Arc<FtsMemoryBroker>,
    worker_id: u64,
    bytes: usize,
    max_bytes: Option<usize>,
    is_tail: bool,
}

impl SegmentLease {
    pub(super) fn broker(&self) -> &Arc<FtsMemoryBroker> {
        &self.broker
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn max_bytes(&self) -> Option<usize> {
        self.max_bytes
    }

    pub(super) fn can_accommodate(&self, added: usize) -> bool {
        self.max_bytes
            .is_none_or(|cap| self.bytes.saturating_add(added) <= cap)
    }

    pub(super) fn try_grow(&mut self, delta: usize) -> std::result::Result<(), AcquireError> {
        if delta == 0 {
            return Ok(());
        }
        if !self.can_accommodate(delta) {
            return Err(AcquireError::CapExceeded);
        }
        let granted = self
            .broker
            .try_acquire_chunk(delta, delta, self.worker_id, self.is_tail)?;
        self.bytes += granted;
        Ok(())
    }

    /// Best-effort probe used for O(1) conservative upper-bound admission
    /// before falling back to an exact admission scan; does not record a
    /// `try_grow_failures` stat when the conservative bound exceeds free pool
    /// headroom.
    pub(super) fn try_grow_optimistic(&mut self, delta: usize) -> bool {
        if delta == 0 {
            return true;
        }
        if !self.can_accommodate(delta) {
            return false;
        }
        match self
            .broker
            .try_acquire_chunk_inner(delta, delta, self.worker_id, self.is_tail, false)
        {
            Ok(granted) => {
                self.bytes += granted;
                true
            }
            Err(_) => false,
        }
    }

    pub(super) fn try_grow_chunked(
        &mut self,
        min_delta: usize,
        preferred_delta: usize,
    ) -> std::result::Result<usize, AcquireError> {
        if min_delta == 0 && preferred_delta == 0 {
            return Ok(0);
        }
        if !self.can_accommodate(min_delta) {
            return Err(AcquireError::CapExceeded);
        }
        let capped_preferred = match self.max_bytes {
            Some(cap) => preferred_delta
                .min(cap.saturating_sub(self.bytes))
                .max(min_delta),
            None => preferred_delta.max(min_delta),
        };
        let granted = self.broker.try_acquire_chunk(
            min_delta,
            capped_preferred,
            self.worker_id,
            self.is_tail,
        )?;
        self.bytes += granted;
        Ok(granted)
    }

    /// Move `delta` prepaid bytes from `source` to `self` with zero pool
    /// churn, enforcing `self.max_bytes` BEFORE mutating either lease.
    pub(super) fn transfer_from(
        &mut self,
        source: &mut Self,
        delta: usize,
    ) -> std::result::Result<(), AcquireError> {
        if delta == 0 {
            return Ok(());
        }
        if !self.can_accommodate(delta) {
            return Err(AcquireError::CapExceeded);
        }
        debug_assert!(Arc::ptr_eq(&self.broker, &source.broker));
        debug_assert_eq!(self.is_tail, source.is_tail);
        debug_assert!(
            source.bytes >= delta,
            "credit lease underflow: have {}, need {}",
            source.bytes,
            delta
        );
        let from_source = source.bytes.min(delta);
        let shortfall = delta - from_source;
        if shortfall > 0 {
            // Defensive release-build guard: never underflow `source.bytes` or
            // violate the broker conservation law if a bound were ever tight.
            self.try_grow(shortfall)?;
        }
        if from_source > 0 {
            if self.worker_id != source.worker_id && !self.is_tail {
                self.broker
                    .reassign_worker_bytes(from_source, source.worker_id, self.worker_id);
            }
            source.bytes -= from_source;
            self.bytes += from_source;
        }
        Ok(())
    }

    /// Absorb all bytes from `other` into `self` with zero pool churn,
    /// enforcing `self.max_bytes` BEFORE consuming `other`.
    pub(super) fn absorb(&mut self, mut other: Self) -> std::result::Result<(), AcquireError> {
        if other.bytes == 0 {
            return Ok(());
        }
        if !self.can_accommodate(other.bytes) {
            return Err(AcquireError::CapExceeded);
        }
        debug_assert!(Arc::ptr_eq(&self.broker, &other.broker));
        debug_assert_eq!(self.is_tail, other.is_tail);
        let moved = other.bytes;
        if self.worker_id != other.worker_id && !self.is_tail {
            self.broker
                .reassign_worker_bytes(moved, other.worker_id, self.worker_id);
        }
        other.bytes = 0;
        self.bytes += moved;
        Ok(())
    }

    /// Infallible growth exclusively for standalone soft-flush oversized
    /// documents while holding `DrainGuard` with all siblings quiesced.
    pub(super) fn grow_oversize(&mut self, delta: usize, guard: &DrainGuard) {
        if delta == 0 {
            return;
        }
        debug_assert!(Arc::ptr_eq(&self.broker, &guard.broker));
        debug_assert_eq!(self.worker_id, guard.worker_id());
        debug_assert!(!self.is_tail);
        debug_assert!(self.broker.allow_soft_oversize());
        self.broker.grow_oversize_internal(delta, self.worker_id);
        self.bytes += delta;
    }

    pub(super) fn shrink_to(&mut self, target_bytes: usize) {
        if target_bytes < self.bytes {
            let release = self.bytes - target_bytes;
            self.bytes = target_bytes;
            self.broker
                .release_bytes(release, self.worker_id, self.is_tail);
        }
    }

    pub(super) fn sync_down_to(&mut self, actual_bytes: usize) {
        if actual_bytes < self.bytes {
            self.shrink_to(actual_bytes);
        }
    }

    pub(super) fn release_all(&mut self) {
        self.shrink_to(0);
    }

    pub(super) fn convert_to_tail(&mut self) {
        if !self.is_tail {
            self.broker
                .convert_worker_to_tail(self.bytes, self.worker_id);
            self.is_tail = true;
            self.worker_id = 0;
            self.max_bytes = None;
        }
    }
}

impl Drop for SegmentLease {
    fn drop(&mut self) {
        self.release_all();
    }
}
