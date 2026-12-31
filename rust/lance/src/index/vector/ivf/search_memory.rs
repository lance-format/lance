// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::task::{Context, Poll};

use datafusion::common::DataFusionError;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation, PeakRecordingPool,
};
use datafusion::execution::object_store::ObjectStoreRegistry;
use datafusion::execution::runtime_env::RuntimeEnv;
use futures::future::Either;
use futures::{Stream, StreamExt, stream};
use lance_index::vector::VectorIndex;
use lance_io::read_budget::Reservation;
use tokio::sync::Notify;

use super::v2::quantized_partition_inputs;
use crate::index::vector::ivf::v2::rabit_scan::RabitIndex;
use crate::session::Session;

/// Exact DataFusion consumer name registered for IVF partition search memory.
pub const IVF_CONSUMER_NAME: &str = "IVF partition search";

/// Pools smaller than 1 MiB are synthetic unit-test fixtures that retain exact
/// legacy byte-sized admission bounds (`headroom = 0`, `op_guard = 0`).
pub const MIN_HEADROOM_POOL_BYTES: usize = 1024 * 1024;
const MAX_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_OP_GUARD_BYTES: usize = 256 * 1024 * 1024;
const SHARED_POOL_HEADROOM_RAMP_START_BYTES: usize = 1024 * 1024 * 1024;
const MAX_PER_SEARCH_CAP_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of small-request admissions allowed to bypass a single
/// blocked front FIFO waiter before bypass pauses for that waiter, preventing
/// unbounded starvation even under a flood of tiny requests.
const MAX_SMALL_BYPASS_COUNT: usize = 64;
/// Minimum size ratio (`request_bytes <= front_bytes / SMALL_BYPASS_RATIO`)
/// required for a small request to use idle slack below `ivf_ceiling` while a
/// larger front waiter cannot yet fit. Keeps peer-sized requests strictly FIFO
/// while eliminating head-of-line stalls for tiny partitions (e.g. PQ behind RQ).
const SMALL_BYPASS_RATIO: usize = 8;

/// Bitmask constants tracking which cache units a reservation has already
/// accounted for (used by RAM-first eviction-miss checks).
pub const ADMITTED_PLANE_0: u8 = 0b001;
pub const ADMITTED_PLANE_1: u8 = 0b010;
pub const ADMITTED_WHOLE: u8 = 0b100;

/// Selects the exact cache keys and loader behavior a caller uses so admission
/// checks residency against the keys the loader actually reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionLoadMode {
    #[default]
    Native,
    FastSigns {
        shared_heap: bool,
    },
    QuantizedRerank,
    /// External `RabitScanStrategy` admission: reserves the full partition
    /// upfront so lazy ex-code gathers directly through storage can never
    /// reload an uncharged plane after eviction.
    Strategy,
}

/// Admission sizing result for one partition load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionLoadPlan {
    pub(crate) bytes: Option<usize>,
    pub(crate) mask: u8,
}

impl PartitionLoadPlan {
    pub(crate) const fn resident() -> Self {
        Self {
            bytes: Some(0),
            mask: 0,
        }
    }

    pub(crate) const fn cold(bytes: usize, mask: u8) -> Self {
        Self {
            bytes: Some(bytes),
            mask,
        }
    }

    pub(crate) const fn unknown() -> Self {
        Self {
            bytes: None,
            mask: 0,
        }
    }
}

pub fn headroom_for_limit(limit: usize) -> usize {
    if limit < MIN_HEADROOM_POOL_BYTES {
        0
    } else {
        // Reserve 25% on small/tight pools (<= 1.33 GiB), ramping continuously
        // to 50% (capped at 2 GiB) on multi-GiB shared interactive execution
        // pools so concurrent non-IVF operators (e.g. 400 MiB FTS bitmaps,
        // BTree/TopK) are not starved into 503 Busy under MemoryMode::Enforce.
        (limit / 4)
            .max(limit.saturating_sub(SHARED_POOL_HEADROOM_RAMP_START_BYTES))
            .min(limit / 2)
            .min(MAX_HEADROOM_BYTES)
    }
}

pub fn op_guard_for_limit(limit: usize) -> usize {
    if limit < MIN_HEADROOM_POOL_BYTES {
        0
    } else {
        let headroom = (limit / 4).min(MAX_HEADROOM_BYTES);
        (headroom / 2).min(MAX_OP_GUARD_BYTES)
    }
}

pub fn ivf_ceiling_for_limit(limit: usize) -> usize {
    limit.saturating_sub(headroom_for_limit(limit))
}

pub fn per_search_cap_for_limit(limit: usize) -> usize {
    let ceiling = ivf_ceiling_for_limit(limit);
    if limit < MIN_HEADROOM_POOL_BYTES {
        ceiling
    } else {
        (ceiling / 4).max(MAX_PER_SEARCH_CAP_BYTES.min(ceiling))
    }
}

enum ReserveOutcome {
    Admitted(Arc<PartitionReservation>),
    WaitLocal,
    WaitGlobal,
}

struct EvictionReject {
    err: DataFusionError,
    retryable_external: bool,
    queued_behind_front: bool,
}

impl EvictionReject {
    fn capacity(err: DataFusionError, retryable_external: bool) -> Self {
        Self {
            err,
            retryable_external,
            queued_behind_front: false,
        }
    }

    fn queued_behind_front(err: DataFusionError) -> Self {
        Self {
            err,
            retryable_external: true,
            queued_behind_front: true,
        }
    }
}

fn resources_exhausted(msg: impl Into<String>) -> DataFusionError {
    DataFusionError::ResourcesExhausted(msg.into())
}

#[derive(Debug)]
struct WaiterEntry {
    ticket: u64,
    search_id: u64,
    requested_bytes: Option<usize>,
    bypass_count: usize,
    bypass_bytes: usize,
    suspended: bool,
}

#[derive(Default, Debug)]
struct CoordinatorState {
    global_in_flight: usize,
    /// Total `in_flight` slots belonging to searches that currently have at
    /// least one task parked in `charge_eviction_miss_or_wait`. Ordered sibling
    /// probes (`partition_search.rs`, chunked rerank) or concurrent plane loads
    /// (`try_join_all`) of such a search may be unable to drop their
    /// `PoolAdmission` until the waiting task completes, so all of that
    /// search's `in_flight` slots are excluded from the external progress
    /// witness.
    eviction_blocked_in_flight: usize,
    oversized_active: bool,
    next_ticket: u64,
    waiters: VecDeque<WaiterEntry>,
}

impl CoordinatorState {
    fn record_in_flight_inc(&mut self, counters: &mut SearchCounters) {
        counters.in_flight += 1;
        self.global_in_flight += 1;
        if counters.eviction_waiters > 0 {
            self.eviction_blocked_in_flight += 1;
        }
    }

    fn record_in_flight_dec(&mut self, counters: &mut SearchCounters) {
        if counters.in_flight > 0 {
            counters.in_flight -= 1;
            self.global_in_flight = self.global_in_flight.saturating_sub(1);
            if counters.eviction_waiters > 0 {
                self.eviction_blocked_in_flight = self.eviction_blocked_in_flight.saturating_sub(1);
            }
        }
    }

    fn enter_eviction_wait(&mut self, counters: &mut SearchCounters) {
        if counters.eviction_waiters == 0 {
            self.eviction_blocked_in_flight = self
                .eviction_blocked_in_flight
                .saturating_add(counters.in_flight);
        }
        counters.eviction_waiters += 1;
    }

    fn leave_eviction_wait(&mut self, counters: &mut SearchCounters) {
        if counters.eviction_waiters > 0 {
            counters.eviction_waiters -= 1;
            if counters.eviction_waiters == 0 {
                self.eviction_blocked_in_flight = self
                    .eviction_blocked_in_flight
                    .saturating_sub(counters.in_flight);
            }
        }
    }

    /// Exact count of `PoolAdmission` slots held by **strictly other** searches
    /// that currently have zero tasks parked in `charge_eviction_miss_or_wait`.
    fn unblocked_other_in_flight(&self, counters: &SearchCounters) -> usize {
        let self_unblocked = if counters.eviction_waiters == 0 {
            counters.in_flight
        } else {
            0
        };
        self.global_in_flight
            .saturating_sub(self.eviction_blocked_in_flight)
            .saturating_sub(self_unblocked)
    }

    fn active_front_entry(&self) -> Option<&WaiterEntry> {
        self.waiters.iter().find(|entry| !entry.suspended)
    }

    fn active_front(&self) -> Option<u64> {
        self.active_front_entry().map(|entry| entry.ticket)
    }

    /// Returns `true` when a strictly smaller request (`request_bytes`) may use
    /// currently unusable idle slack below `ivf_ceiling` without delaying or
    /// starving the active front FIFO waiter.
    fn can_small_bypass_front(
        &self,
        request_bytes: usize,
        ivf_ceiling: usize,
        pool_reserved: usize,
    ) -> bool {
        if self.oversized_active || self.global_in_flight == 0 || request_bytes == 0 {
            return false;
        }
        let Some(front) = self.active_front_entry() else {
            return false;
        };
        let Some(front_bytes) = front.requested_bytes else {
            return false;
        };
        if front_bytes == 0 || front_bytes > ivf_ceiling {
            return false;
        }
        if request_bytes > front_bytes / SMALL_BYPASS_RATIO || request_bytes > ivf_ceiling {
            return false;
        }
        // Only bypass while the front waiter literally cannot fit below
        // `ivf_ceiling` right now, and this small request fits strictly inside
        // the remaining idle slack below `ivf_ceiling`.
        if pool_reserved.saturating_add(front_bytes) <= ivf_ceiling {
            return false;
        }
        if pool_reserved.saturating_add(request_bytes) > ivf_ceiling {
            return false;
        }
        front.bypass_count < MAX_SMALL_BYPASS_COUNT
            && front.bypass_bytes.saturating_add(request_bytes) <= front_bytes
    }

    fn record_small_bypass_front(&mut self, request_bytes: usize) {
        if let Some(front) = self.waiters.iter_mut().find(|entry| !entry.suspended) {
            front.bypass_count = front.bypass_count.saturating_add(1);
            front.bypass_bytes = front.bypass_bytes.saturating_add(request_bytes);
        }
    }

    fn enqueue(&mut self, search_id: u64, requested_bytes: Option<usize>) -> u64 {
        let ticket = self.next_ticket;
        self.next_ticket = self.next_ticket.wrapping_add(1);
        self.waiters.push_back(WaiterEntry {
            ticket,
            search_id,
            requested_bytes,
            bypass_count: 0,
            bypass_bytes: 0,
            suspended: false,
        });
        ticket
    }

    fn remove_ticket(&mut self, ticket: u64) -> bool {
        let was_front = self.active_front() == Some(ticket);
        if let Some(pos) = self.waiters.iter().position(|e| e.ticket == ticket) {
            self.waiters.remove(pos);
        }
        was_front
    }
}

/// Cross-query admission coordinator scoped to one memory budget.
#[derive(Default, Debug)]
pub struct IvfSearchCoordinator {
    state: Mutex<CoordinatorState>,
    released: Notify,
}

impl IvfSearchCoordinator {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, CoordinatorState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

type RuntimeRegistryKey = (usize, Option<usize>);
type RuntimeRegistryEntry = (Weak<dyn ObjectStoreRegistry>, Weak<IvfSearchCoordinator>);

#[derive(Default)]
struct SharedCoordinatorRegistry {
    by_pool: HashMap<usize, (Weak<dyn MemoryPool>, Weak<IvfSearchCoordinator>)>,
    /// Tracks `PeakRecordingPool`-wrapped executions back to their originating
    /// `RuntimeEnv` via `object_store_registry` + `limit`. Unlike
    /// `cache_manager` or `disk_manager`, `object_store_registry` is preserved
    /// by both `RuntimeEnv::clone` (`track_execution_memory`) and
    /// `RuntimeEnvBuilder::from_runtime_env` (e.g. `SET datafusion.runtime.*`
    /// cache or spill-directory updates that retain the same `memory_pool`),
    /// while each fresh `RuntimeEnvBuilder::new()` allocates a distinct one.
    by_runtime_registry: HashMap<RuntimeRegistryKey, RuntimeRegistryEntry>,
}

impl SharedCoordinatorRegistry {
    fn lookup_pool(
        &self,
        key: usize,
        pool: &Arc<dyn MemoryPool>,
    ) -> Option<Arc<IvfSearchCoordinator>> {
        let (weak_pool, weak_coord) = self.by_pool.get(&key)?;
        if weak_pool
            .upgrade()
            .is_some_and(|existing| Arc::ptr_eq(&existing, pool))
        {
            weak_coord.upgrade()
        } else {
            None
        }
    }

    fn lookup_runtime_registry(
        &self,
        key: (usize, Option<usize>),
        object_store_registry: &Arc<dyn ObjectStoreRegistry>,
    ) -> Option<Arc<IvfSearchCoordinator>> {
        let (weak_reg, weak_coord) = self.by_runtime_registry.get(&key)?;
        if weak_reg
            .upgrade()
            .is_some_and(|existing| Arc::ptr_eq(&existing, object_store_registry))
        {
            weak_coord.upgrade()
        } else {
            None
        }
    }

    fn prune_stale(&mut self) {
        self.by_pool
            .retain(|_, (wp, wc)| wp.strong_count() > 0 && wc.strong_count() > 0);
        self.by_runtime_registry
            .retain(|_, (wreg, wc)| wreg.strong_count() > 0 && wc.strong_count() > 0);
    }
}

fn shared_pool_coordinator(
    pool: &Arc<dyn MemoryPool>,
    runtime: Option<&RuntimeEnv>,
    limit: Option<usize>,
) -> Arc<IvfSearchCoordinator> {
    static REGISTRY: OnceLock<Mutex<SharedCoordinatorRegistry>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| Mutex::new(SharedCoordinatorRegistry::default()));
    let mut guard = registry.lock().unwrap_or_else(PoisonError::into_inner);
    let is_peak_wrapper = PeakRecordingPool::from_pool(pool.as_ref()).is_some();
    let runtime_registry_key = runtime.map(|rt| {
        (
            Arc::as_ptr(&rt.object_store_registry) as *const () as usize,
            limit,
            &rt.object_store_registry,
        )
    });

    if is_peak_wrapper {
        if let Some((reg_ptr, lim, reg)) = runtime_registry_key {
            let key = (reg_ptr, lim);
            if let Some(coord) = guard.lookup_runtime_registry(key, reg) {
                return coord;
            }
            guard.prune_stale();
            let coord = Arc::new(IvfSearchCoordinator::default());
            guard
                .by_runtime_registry
                .insert(key, (Arc::downgrade(reg), Arc::downgrade(&coord)));
            return coord;
        }
        let pool_key = Arc::as_ptr(pool) as *const () as usize;
        if let Some(coord) = guard.lookup_pool(pool_key, pool) {
            return coord;
        }
        guard.prune_stale();
        let coord = Arc::new(IvfSearchCoordinator::default());
        guard
            .by_pool
            .insert(pool_key, (Arc::downgrade(pool), Arc::downgrade(&coord)));
        return coord;
    }

    let pool_key = Arc::as_ptr(pool) as *const () as usize;
    let existing = guard.lookup_pool(pool_key, pool).or_else(|| {
        runtime_registry_key
            .and_then(|(reg_ptr, lim, reg)| guard.lookup_runtime_registry((reg_ptr, lim), reg))
    });
    if let Some(coord) = existing {
        guard.prune_stale();
        guard
            .by_pool
            .insert(pool_key, (Arc::downgrade(pool), Arc::downgrade(&coord)));
        if let Some((reg_ptr, lim, reg)) = runtime_registry_key {
            guard.by_runtime_registry.insert(
                (reg_ptr, lim),
                (Arc::downgrade(reg), Arc::downgrade(&coord)),
            );
        }
        return coord;
    }

    guard.prune_stale();
    let coord = Arc::new(IvfSearchCoordinator::default());
    guard
        .by_pool
        .insert(pool_key, (Arc::downgrade(pool), Arc::downgrade(&coord)));
    if let Some((reg_ptr, lim, reg)) = runtime_registry_key {
        guard.by_runtime_registry.insert(
            (reg_ptr, lim),
            (Arc::downgrade(reg), Arc::downgrade(&coord)),
        );
    }
    coord
}

fn session_budget_coordinator(session: &Session, limit: usize) -> Arc<IvfSearchCoordinator> {
    let mut guard = session
        .ivf_coordinators
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(coord) = guard.get(&limit).and_then(Weak::upgrade) {
        return coord;
    }
    guard.retain(|_, wc| wc.strong_count() > 0);
    let coord = Arc::new(IvfSearchCoordinator::default());
    guard.insert(limit, Arc::downgrade(&coord));
    coord
}

struct WaiterGuard {
    coordinator: Arc<IvfSearchCoordinator>,
    ticket: Option<u64>,
}

impl WaiterGuard {
    fn new(
        coordinator: Arc<IvfSearchCoordinator>,
        search_id: u64,
        requested_bytes: Option<usize>,
    ) -> Self {
        let ticket = coordinator.lock_state().enqueue(search_id, requested_bytes);
        Self {
            coordinator,
            ticket: Some(ticket),
        }
    }

    fn ticket(&self) -> u64 {
        self.ticket.expect("waiter guard ticket already consumed")
    }

    fn disarm(&mut self) {
        self.ticket = None;
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            let notify = {
                let mut coord = self.coordinator.lock_state();
                coord.remove_ticket(ticket)
            };
            if notify {
                self.coordinator.released.notify_waiters();
            }
        }
    }
}

#[derive(Default, Debug)]
struct SearchCounters {
    in_flight: usize,
    eviction_waiters: usize,
    search_reserved: usize,
    unknown_size_active: bool,
}

static NEXT_SEARCH_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a monotonically increasing unique search ID (`>= 1`) for
/// admission waiter tracking (`IvfSearchCoordinator`).
pub fn next_search_id() -> u64 {
    NEXT_SEARCH_ID.fetch_add(1, Ordering::Relaxed)
}

/// One registration and budget-coordinated admission state for an IVF search
/// across all of its segments.
pub struct PartitionSearchMemory {
    search_id: u64,
    pool: Arc<dyn MemoryPool>,
    consumer: MemoryReservation,
    coordinator: Arc<IvfSearchCoordinator>,
    /// `Some(limit)` for `MemoryLimit::Finite(limit)`; `None` for
    /// `MemoryLimit::Unknown`, which keeps admission enabled via `pool.try_grow`
    /// with the single-partition progress exception.
    limit: Option<usize>,
    ivf_ceiling: usize,
    op_guard: usize,
    per_search_cap: usize,
    is_enforce_pool: bool,
    counters: Mutex<SearchCounters>,
    search_released: Notify,
}

impl PartitionSearchMemory {
    #[cfg(test)]
    pub(crate) fn for_pool(pool: &Arc<dyn MemoryPool>) -> Option<Arc<Self>> {
        Self::for_pool_with_context(pool, None, None)
    }

    #[cfg(test)]
    pub(crate) fn for_pool_in_session(
        pool: &Arc<dyn MemoryPool>,
        session: &Session,
    ) -> Option<Arc<Self>> {
        Self::for_pool_with_context(pool, None, Some(session))
    }

    #[cfg(test)]
    pub(crate) fn for_runtime(runtime: &RuntimeEnv) -> Option<Arc<Self>> {
        Self::for_pool_with_context(&runtime.memory_pool, Some(runtime), None)
    }

    pub(crate) fn for_runtime_in_session(
        runtime: &RuntimeEnv,
        session: &Session,
    ) -> Option<Arc<Self>> {
        Self::for_pool_with_context(&runtime.memory_pool, Some(runtime), Some(session))
    }

    fn for_pool_with_context(
        pool: &Arc<dyn MemoryPool>,
        runtime: Option<&RuntimeEnv>,
        session: Option<&Session>,
    ) -> Option<Arc<Self>> {
        let limit = match pool.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit),
            MemoryLimit::Unknown => None,
            MemoryLimit::Infinite => return None,
        };
        let pool_name = pool.name();
        let is_request_pool = matches!(pool_name, "request" | "request-enforce");
        let is_enforce_pool = pool_name == "request-enforce";
        let coordinator = if is_request_pool {
            if let (Some(session), Some(limit)) = (session, limit) {
                session_budget_coordinator(session, limit)
            } else {
                shared_pool_coordinator(pool, runtime, limit)
            }
        } else {
            shared_pool_coordinator(pool, runtime, limit)
        };
        Some(Arc::new(Self {
            search_id: next_search_id(),
            pool: Arc::clone(pool),
            consumer: MemoryConsumer::new(IVF_CONSUMER_NAME).register(pool),
            coordinator,
            limit,
            ivf_ceiling: limit.map_or(usize::MAX, ivf_ceiling_for_limit),
            op_guard: limit.map_or(0, op_guard_for_limit),
            per_search_cap: limit.map_or(usize::MAX, per_search_cap_for_limit),
            is_enforce_pool,
            counters: Mutex::new(SearchCounters::default()),
            search_released: Notify::new(),
        }))
    }

    fn lock_counters(&self) -> std::sync::MutexGuard<'_, SearchCounters> {
        self.counters.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn eviction_waiters(&self) -> usize {
        self.lock_counters().eviction_waiters
    }

    /// Marks every queued waiter belonging to this search as suspended so a
    /// paused downstream consumer never head-of-line blocks other queries.
    pub(crate) fn suspend_waiters(&self) {
        let changed = {
            let mut coord = self.coordinator.lock_state();
            let mut changed = false;
            for entry in &mut coord.waiters {
                if entry.search_id == self.search_id && !entry.suspended {
                    entry.suspended = true;
                    changed = true;
                }
            }
            changed
        };
        if changed {
            self.coordinator.released.notify_waiters();
        }
    }

    /// Restores every suspended waiter belonging to this search with its
    /// original FIFO ticket preserved.
    pub(crate) fn resume_waiters(&self) {
        let changed = {
            let mut coord = self.coordinator.lock_state();
            let mut changed = false;
            for entry in &mut coord.waiters {
                if entry.search_id == self.search_id && entry.suspended {
                    entry.suspended = false;
                    changed = true;
                }
            }
            changed
        };
        if changed {
            self.coordinator.released.notify_waiters();
        }
    }

    fn try_reserve_inner(
        self: &Arc<Self>,
        plan: PartitionLoadPlan,
        ticket: Option<u64>,
    ) -> DataFusionResult<ReserveOutcome> {
        let mut coord = self.coordinator.lock_state();
        let mut counters = self.lock_counters();

        if counters.unknown_size_active {
            return Ok(ReserveOutcome::WaitLocal);
        }

        match plan.bytes {
            Some(0) => {
                let notify_next = ticket.is_some_and(|t| coord.remove_ticket(t));
                drop(counters);
                drop(coord);
                if notify_next {
                    self.coordinator.released.notify_waiters();
                }
                Ok(ReserveOutcome::Admitted(PartitionReservation::zero_for(
                    Arc::clone(self),
                    plan.mask,
                )))
            }
            Some(b) => {
                if counters.in_flight > 0
                    && counters.search_reserved.saturating_add(b) > self.per_search_cap
                {
                    return Ok(ReserveOutcome::WaitLocal);
                }
                let mut bypassed_front = false;
                if let Some(front) = coord.active_front()
                    && ticket != Some(front)
                {
                    let allow_bypass = self.limit.is_some_and(|l| l >= MIN_HEADROOM_POOL_BYTES)
                        && coord.can_small_bypass_front(b, self.ivf_ceiling, self.pool.reserved());
                    if !allow_bypass {
                        return Ok(ReserveOutcome::WaitGlobal);
                    }
                    bypassed_front = true;
                }
                if coord.oversized_active {
                    return Ok(ReserveOutcome::WaitGlobal);
                }

                // Synthetic tiny byte-sized unit-test pools and custom
                // `MemoryLimit::Unknown` pools preserve exact legacy
                // `try_grow` + single-probe progress-exception semantics.
                let Some(limit) = self.limit.filter(|&l| l >= MIN_HEADROOM_POOL_BYTES) else {
                    let reserved = self.consumer.new_empty();
                    let mut oversized = false;
                    if reserved.try_grow(b).is_err() {
                        if coord.global_in_flight != 0 {
                            return Ok(ReserveOutcome::WaitGlobal);
                        }
                        reserved.grow(b);
                        oversized = true;
                    }
                    coord.record_in_flight_inc(&mut counters);
                    counters.search_reserved = counters.search_reserved.saturating_add(b);
                    if oversized {
                        coord.oversized_active = true;
                    }
                    let notify_next = ticket.is_some_and(|t| coord.remove_ticket(t));
                    drop(counters);
                    drop(coord);
                    if notify_next {
                        self.coordinator.released.notify_waiters();
                    }
                    return Ok(ReserveOutcome::Admitted(PartitionReservation::pooled(
                        Arc::clone(self),
                        reserved,
                        b,
                        false,
                        oversized,
                        plan.mask,
                    )));
                };

                let safe_limit = limit.saturating_sub(self.op_guard);
                let reserved = self.consumer.new_empty();

                if b <= self.ivf_ceiling {
                    // Branch A: normal partition (`b <= ivf_ceiling`).
                    let admitted = if !self.is_enforce_pool {
                        // Non-Enforce (`MemoryMode::Off` / `Observe` / OSS pools):
                        // zero speculative growth past `ivf_ceiling` / `safe_limit`.
                        let cur = self.pool.reserved();
                        let mut ok_a1 = false;
                        if cur.saturating_add(b) <= self.ivf_ceiling && reserved.try_grow(b).is_ok()
                        {
                            if self.pool.reserved() <= self.ivf_ceiling {
                                ok_a1 = true;
                            } else {
                                reserved.free();
                            }
                        }
                        if ok_a1 {
                            true
                        } else if coord.global_in_flight > 0 {
                            false
                        } else {
                            // Fresh `cur` re-read before A2.
                            let cur = self.pool.reserved();
                            if cur.saturating_add(b) > safe_limit {
                                return Err(resources_exhausted(format!(
                                    "IVF partition search needs {b} bytes, but pool has {cur} / {limit} bytes reserved (safe limit {safe_limit} preserving {} bytes non-IVF operator guard)",
                                    self.op_guard
                                )));
                            }
                            reserved.try_grow(b)?;
                            if self.pool.reserved() <= safe_limit {
                                true
                            } else {
                                reserved.free();
                                return Err(resources_exhausted(format!(
                                    "IVF partition search exceeded non-IVF operator guard ({} / {limit} bytes reserved, safe limit {safe_limit})",
                                    self.pool.reserved()
                                )));
                            }
                        }
                    } else {
                        // `MemoryMode::Enforce` (`"request-enforce"`): `reserved()`
                        // already includes pre-funded `usage.held`.
                        let cur = self.pool.reserved();
                        if cur <= self.ivf_ceiling {
                            if cur.saturating_add(b) <= self.ivf_ceiling
                                || coord.global_in_flight == 0
                            {
                                match reserved.try_grow(b) {
                                    Ok(()) => {
                                        let after = self.pool.reserved();
                                        if after <= self.ivf_ceiling
                                            || (coord.global_in_flight == 0 && after <= safe_limit)
                                        {
                                            true
                                        } else {
                                            reserved.free();
                                            if coord.global_in_flight > 0 {
                                                false
                                            } else {
                                                return Err(resources_exhausted(format!(
                                                    "IVF partition search exceeded enforcing safe limit ({after} > {safe_limit})"
                                                )));
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        if coord.global_in_flight > 0 {
                                            false
                                        } else {
                                            return Err(err);
                                        }
                                    }
                                }
                            } else {
                                false
                            }
                        } else if coord.global_in_flight > 0 {
                            false
                        } else if cur > safe_limit {
                            return Err(resources_exhausted(format!(
                                "IVF partition search cannot admit {b} bytes under enforcing pool ({cur} > safe limit {safe_limit})"
                            )));
                        } else {
                            reserved.try_grow(b)?;
                            let after = self.pool.reserved();
                            if after <= safe_limit {
                                true
                            } else {
                                reserved.free();
                                return Err(resources_exhausted(format!(
                                    "IVF partition search exceeded enforcing safe limit ({after} > {safe_limit})"
                                )));
                            }
                        }
                    };

                    if !admitted {
                        return Ok(ReserveOutcome::WaitGlobal);
                    }
                    if bypassed_front {
                        coord.record_small_bypass_front(b);
                    }
                    coord.record_in_flight_inc(&mut counters);
                    counters.search_reserved = counters.search_reserved.saturating_add(b);
                    let notify_next = ticket.is_some_and(|t| coord.remove_ticket(t));
                    drop(counters);
                    drop(coord);
                    if notify_next {
                        self.coordinator.released.notify_waiters();
                    }
                    Ok(ReserveOutcome::Admitted(PartitionReservation::pooled(
                        Arc::clone(self),
                        reserved,
                        b,
                        false,
                        false,
                        plan.mask,
                    )))
                } else {
                    // Branch B: genuinely oversized single partition (`b > ivf_ceiling`).
                    if coord.global_in_flight > 0 {
                        return Ok(ReserveOutcome::WaitGlobal);
                    }
                    let cur = self.pool.reserved();
                    let avail = safe_limit.saturating_sub(cur);
                    let charge = if !self.is_enforce_pool {
                        if avail < self.ivf_ceiling {
                            return Err(resources_exhausted(format!(
                                "Oversized IVF partition ({b} bytes) requires at least {} bytes free before non-IVF operator guard, only {avail} bytes available ({cur} / {limit} reserved)",
                                self.ivf_ceiling
                            )));
                        }
                        let charge = b.min(avail);
                        reserved.try_grow(charge)?;
                        if self.pool.reserved() > safe_limit {
                            reserved.free();
                            return Err(resources_exhausted(format!(
                                "Oversized IVF partition exceeded non-IVF operator guard ({} > {safe_limit})",
                                self.pool.reserved()
                            )));
                        }
                        charge
                    } else if avail >= self.ivf_ceiling {
                        let charge = b.min(avail);
                        reserved.try_grow(charge)?;
                        if self.pool.reserved() > safe_limit {
                            reserved.free();
                            return Err(resources_exhausted(format!(
                                "Oversized IVF partition exceeded enforcing safe limit ({} > {safe_limit})",
                                self.pool.reserved()
                            )));
                        }
                        charge
                    } else if cur <= safe_limit {
                        reserved.try_grow(self.ivf_ceiling)?;
                        if self.pool.reserved() > safe_limit {
                            reserved.free();
                            return Err(resources_exhausted(format!(
                                "Oversized IVF partition exceeded enforcing safe limit ({} > {safe_limit})",
                                self.pool.reserved()
                            )));
                        }
                        self.ivf_ceiling
                    } else {
                        return Err(resources_exhausted(format!(
                            "Oversized IVF partition ({b} bytes) rejected under enforcing pool ({cur} > safe limit {safe_limit})"
                        )));
                    };

                    coord.oversized_active = true;
                    coord.record_in_flight_inc(&mut counters);
                    counters.search_reserved = counters.search_reserved.saturating_add(charge);
                    let notify_next = ticket.is_some_and(|t| coord.remove_ticket(t));
                    drop(counters);
                    drop(coord);
                    if notify_next {
                        self.coordinator.released.notify_waiters();
                    }
                    Ok(ReserveOutcome::Admitted(PartitionReservation::pooled(
                        Arc::clone(self),
                        reserved,
                        charge,
                        false,
                        true,
                        plan.mask,
                    )))
                }
            }
            None => {
                if counters.in_flight > 0 {
                    return Ok(ReserveOutcome::WaitLocal);
                }
                if let Some(front) = coord.active_front()
                    && ticket != Some(front)
                {
                    return Ok(ReserveOutcome::WaitGlobal);
                }
                if coord.oversized_active {
                    return Ok(ReserveOutcome::WaitGlobal);
                }
                counters.unknown_size_active = true;
                coord.record_in_flight_inc(&mut counters);
                let notify_next = ticket.is_some_and(|t| coord.remove_ticket(t));
                drop(counters);
                drop(coord);
                if notify_next {
                    self.coordinator.released.notify_waiters();
                }
                Ok(ReserveOutcome::Admitted(PartitionReservation::pooled(
                    Arc::clone(self),
                    self.consumer.new_empty(),
                    0,
                    true,
                    false,
                    plan.mask,
                )))
            }
        }
    }

    pub(crate) fn try_reserve_plan(
        self: &Arc<Self>,
        plan: PartitionLoadPlan,
    ) -> DataFusionResult<Option<Arc<PartitionReservation>>> {
        match self.try_reserve_inner(plan, None)? {
            ReserveOutcome::Admitted(res) => Ok(Some(res)),
            ReserveOutcome::WaitLocal | ReserveOutcome::WaitGlobal => Ok(None),
        }
    }

    pub(crate) async fn reserve_plan(
        self: &Arc<Self>,
        plan: PartitionLoadPlan,
    ) -> DataFusionResult<Arc<PartitionReservation>> {
        if plan.bytes == Some(0) {
            return Ok(PartitionReservation::zero_for(Arc::clone(self), plan.mask));
        }
        loop {
            // Fast non-queued attempt + local per-search wait loop (holds ZERO
            // global FIFO ticket while blocked by this search's own per_search_cap
            // or unknown_size_active, preventing cross-query head-of-line stalls).
            loop {
                let local_notified = self.search_released.notified();
                tokio::pin!(local_notified);
                local_notified.as_mut().enable();
                match self.try_reserve_inner(plan, None)? {
                    ReserveOutcome::Admitted(res) => return Ok(res),
                    ReserveOutcome::WaitLocal => local_notified.await,
                    ReserveOutcome::WaitGlobal => break,
                }
            }

            // Global pool FIFO wait: only entered when locally eligible.
            let mut guard =
                WaiterGuard::new(Arc::clone(&self.coordinator), self.search_id, plan.bytes);
            let ticket = guard.ticket();
            loop {
                let released = self.coordinator.released.notified();
                tokio::pin!(released);
                released.as_mut().enable();
                match self.try_reserve_inner(plan, Some(ticket))? {
                    ReserveOutcome::Admitted(res) => {
                        guard.disarm();
                        return Ok(res);
                    }
                    ReserveOutcome::WaitLocal => {
                        drop(guard);
                        break;
                    }
                    ReserveOutcome::WaitGlobal => released.await,
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn try_reserve(
        self: &Arc<Self>,
        bytes: Option<usize>,
    ) -> Option<Arc<PartitionReservation>> {
        let plan = match bytes {
            Some(0) => PartitionLoadPlan::resident(),
            Some(b) => PartitionLoadPlan::cold(b, ADMITTED_WHOLE),
            None => PartitionLoadPlan::unknown(),
        };
        self.try_reserve_plan(plan).unwrap()
    }
}

struct PoolAdmission {
    search: Arc<PartitionSearchMemory>,
    reserved: MemoryReservation,
    charged: usize,
    is_unknown_size: bool,
    oversized: bool,
}

impl Drop for PoolAdmission {
    fn drop(&mut self) {
        {
            let mut coord = self.search.coordinator.lock_state();
            let mut counters = self.search.lock_counters();
            self.reserved.free();
            if self.is_unknown_size {
                counters.unknown_size_active = false;
            }
            coord.record_in_flight_dec(&mut counters);
            counters.search_reserved = counters.search_reserved.saturating_sub(self.charged);
            if self.oversized {
                coord.oversized_active = false;
            }
        }
        self.search.search_released.notify_waiters();
        self.search.coordinator.released.notify_waiters();
    }
}

struct ReservationState {
    pool: Option<PoolAdmission>,
    admitted_planes: u8,
}

/// Type-erased cache entries for the loader of the same index and partition.
pub type ResidentInputs = Arc<dyn Any + Send + Sync>;

/// Inputs available at admission for a quantized batch search.
pub enum PartitionInputs {
    /// All required entries are pinned for the loader.
    Resident(ResidentInputs),
    /// Estimated bytes to load the partition, including any unpinned entries,
    /// together with the exact admitted unit bitmask (`ADMITTED_*`).
    Load { bytes: u64, admitted_mask: u8 },
}

/// Kept by the prepared buffers, including work already sent to the CPU pool.
pub struct PartitionReservation {
    search: Option<Arc<PartitionSearchMemory>>,
    state: Mutex<ReservationState>,
    /// Read memory budget charges for partition data no cache keeps.
    read: Mutex<Vec<Reservation>>,
    /// Pin fully resident quantized inputs so eviction after a zero-byte
    /// admission cannot force a reload.
    resident: OnceLock<ResidentInputs>,
    /// The segment search and partition that admitted this reservation.
    admitted: OnceLock<(Arc<()>, usize)>,
    /// Deferred admission error propagated across strategy boundaries that
    /// keep the `Option<RabitProbeAdmission>` stream contract.
    admission_error: Option<(Mutex<Option<DataFusionError>>, String)>,
    /// Set when an eviction-miss upgrade failed specifically while speculative
    /// sibling probes of the *same* search held reservations, signalling the
    /// governed batch loop to drop siblings and retry this probe alone.
    eviction_sibling_conflict: AtomicBool,
}

impl std::fmt::Debug for PartitionReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionReservation")
            .field("pooled", &self.search.is_some())
            .finish()
    }
}

impl PartitionReservation {
    /// The holder of a partition searched without a task-pool limit.
    pub(crate) fn unpooled() -> Arc<Self> {
        Arc::new(Self {
            search: None,
            state: Mutex::new(ReservationState {
                pool: None,
                admitted_planes: 0,
            }),
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
            admission_error: None,
            eviction_sibling_conflict: AtomicBool::new(false),
        })
    }

    /// A failed admission holder carrying the exact original admission error
    /// across strategy boundaries until the strategy attempts preparation.
    pub(crate) fn failed(error: DataFusionError) -> Arc<Self> {
        let fallback_msg = error.to_string();
        Arc::new(Self {
            search: None,
            state: Mutex::new(ReservationState {
                pool: None,
                admitted_planes: 0,
            }),
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
            admission_error: Some((Mutex::new(Some(error)), fallback_msg)),
            eviction_sibling_conflict: AtomicBool::new(false),
        })
    }

    pub(crate) fn take_admission_error(&self) -> Option<DataFusionError> {
        let (slot, fallback_msg) = self.admission_error.as_ref()?;
        let taken = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
        Some(taken.unwrap_or_else(|| resources_exhausted(fallback_msg.clone())))
    }

    fn zero_for(search: Arc<PartitionSearchMemory>, admitted_planes: u8) -> Arc<Self> {
        Arc::new(Self {
            search: Some(search),
            state: Mutex::new(ReservationState {
                pool: None,
                admitted_planes,
            }),
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
            admission_error: None,
            eviction_sibling_conflict: AtomicBool::new(false),
        })
    }

    fn pooled(
        search: Arc<PartitionSearchMemory>,
        reserved: MemoryReservation,
        charged: usize,
        is_unknown_size: bool,
        oversized: bool,
        admitted_planes: u8,
    ) -> Arc<Self> {
        Arc::new(Self {
            search: Some(Arc::clone(&search)),
            state: Mutex::new(ReservationState {
                pool: Some(PoolAdmission {
                    search,
                    reserved,
                    charged,
                    is_unknown_size,
                    oversized,
                }),
                admitted_planes,
            }),
            read: Mutex::default(),
            resident: OnceLock::new(),
            admitted: OnceLock::new(),
            admission_error: None,
            eviction_sibling_conflict: AtomicBool::new(false),
        })
    }

    /// Return the pinned inputs if their type matches the loader.
    pub(crate) fn resident<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.resident.get()?.clone().downcast().ok()
    }

    /// Consumes and returns whether an eviction upgrade on this reservation
    /// was rejected while sibling probes of the same search held capacity.
    pub(crate) fn take_eviction_sibling_conflict(&self) -> bool {
        self.eviction_sibling_conflict.swap(false, Ordering::AcqRel)
    }

    /// Propagates a sibling eviction conflict discovered on an inner pooled
    /// reservation (e.g. inside result-cache singleflight) to the enclosing
    /// batch probe reservation so `search_admitted_partitions` can retry solo.
    pub(crate) fn mark_eviction_sibling_conflict(&self) {
        self.eviction_sibling_conflict
            .store(true, Ordering::Release);
    }

    pub(crate) fn is_pooled(&self) -> bool {
        self.search.is_some()
    }

    pub(crate) fn is_charged(&self, mask: u8) -> bool {
        if mask == 0 {
            return true;
        }
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.admitted_planes & mask) == mask
    }

    /// Charges a RAM cache miss discovered after admission (including RAM-to-NVMe
    /// reloads, mid-read plane eviction, and PQ incompatible-width rebuilds).
    /// Non-blocking and fail-closed before any NVMe/S3 read.
    #[cfg(test)]
    pub(crate) fn charge_eviction_miss(
        &self,
        extra_bytes: usize,
        mask: u8,
    ) -> DataFusionResult<()> {
        let Some(search) = &self.search else {
            return Ok(());
        };
        if extra_bytes == 0
            || search
                .limit
                .is_some_and(|limit| limit < MIN_HEADROOM_POOL_BYTES)
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.admitted_planes |= mask;
            return Ok(());
        }

        let mut coord = search.coordinator.lock_state();
        let mut counters = search.lock_counters();
        self.try_charge_eviction_miss_locked(
            search,
            &mut coord,
            &mut counters,
            extra_bytes,
            mask,
            None,
        )
        .map_err(|reject| reject.err)
    }

    /// Attempts to charge an eviction miss while holding `(coord, counters)`.
    /// Enforces oversized exclusivity, `per_search_cap`, global FIFO waiter
    /// ordering, and the shared `ivf_ceiling` (using `safe_limit` only when no
    /// other IVF partition is in flight, matching `try_reserve_inner`).
    fn try_charge_eviction_miss_locked(
        &self,
        search: &Arc<PartitionSearchMemory>,
        coord: &mut CoordinatorState,
        counters: &mut SearchCounters,
        extra_bytes: usize,
        mask: u8,
        ticket: Option<u64>,
    ) -> std::result::Result<(), EvictionReject> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);

        if mask != 0 && (state.admitted_planes & mask) == mask {
            return Ok(());
        }

        let self_is_oversized = state.pool.as_ref().is_some_and(|p| p.oversized);
        // Gate 1: unconditional oversized exclusivity. If our own search holds
        // any in-flight admission while `oversized_active` is true (and this
        // reservation is not the oversized one), a sibling of this search holds
        // the oversized slot -> never wait on our own sibling.
        if coord.oversized_active && !self_is_oversized {
            return Err(EvictionReject::capacity(
                resources_exhausted(format!(
                    "IVF eviction upgrade ({extra_bytes} bytes) rejected while oversized partition is active"
                )),
                counters.in_flight == 0,
            ));
        }

        let was_pooled = state.pool.is_some();
        let other_in_flight = counters.in_flight.saturating_sub(usize::from(was_pooled));
        // Gate 2: strict per-search cap across concurrent siblings. Only our
        // own search's siblings contribute to `search_reserved`, so waiting for
        // external searches can never clear this gate.
        if other_in_flight > 0
            && counters.search_reserved.saturating_add(extra_bytes) > search.per_search_cap
        {
            return Err(EvictionReject::capacity(
                resources_exhausted(format!(
                    "IVF eviction upgrade ({extra_bytes} bytes) would exceed per-search cap {} (currently {} reserved with {} sibling probes in flight)",
                    search.per_search_cap, counters.search_reserved, other_in_flight
                )),
                false,
            ));
        }

        // Gate 3: global FIFO admission ordering. An eviction upgrade must not
        // cut ahead of another search's active FIFO waiter unless it qualifies
        // for bounded idle-slack small-request bypass below `ivf_ceiling`. An
        // already queued eviction waiter must wait until its own ticket reaches
        // the front (or qualifies for small bypass). A non-queued (`ticket.is_none()`)
        // upgrade belonging to the same search that already owns the front
        // ticket may finish its own in-flight partition subject to
        // `per_search_cap` and `ivf_ceiling`.
        let mut bypassed_front = false;
        let already_charged = state.pool.as_ref().map_or(0, |p| p.charged);
        if let Some(front) = coord.active_front_entry()
            && ticket != Some(front.ticket)
            && (front.search_id != search.search_id || ticket.is_some())
        {
            let allow_bypass = search.limit.is_some_and(|l| l >= MIN_HEADROOM_POOL_BYTES)
                && already_charged.saturating_add(extra_bytes) <= search.ivf_ceiling
                && coord.can_small_bypass_front(
                    extra_bytes,
                    search.ivf_ceiling,
                    search.pool.reserved(),
                );
            if !allow_bypass {
                return Err(EvictionReject::queued_behind_front(resources_exhausted(
                    format!(
                        "IVF eviction upgrade ({extra_bytes} bytes) must wait behind global FIFO waiter ticket {}",
                        front.ticket
                    ),
                )));
            }
            bypassed_front = true;
        }

        let Some(limit) = search.limit else {
            // `MemoryLimit::Unknown`: charge directly against the custom pool,
            // falling back to the single-probe progress exception only when no
            // other partition is in flight.
            if let Some(admission) = state.pool.as_mut() {
                if let Err(err) = admission.reserved.try_grow(extra_bytes) {
                    if coord.global_in_flight > 1 {
                        return Err(EvictionReject::capacity(err, other_in_flight == 0));
                    }
                    admission.reserved.grow(extra_bytes);
                    admission.oversized = true;
                    coord.oversized_active = true;
                }
                admission.charged = admission.charged.saturating_add(extra_bytes);
            } else {
                let reserved = search.consumer.new_empty();
                let mut oversized = false;
                if let Err(err) = reserved.try_grow(extra_bytes) {
                    if coord.global_in_flight != 0 {
                        return Err(EvictionReject::capacity(err, other_in_flight == 0));
                    }
                    reserved.grow(extra_bytes);
                    oversized = true;
                    coord.oversized_active = true;
                }
                state.pool = Some(PoolAdmission {
                    search: Arc::clone(search),
                    reserved,
                    charged: extra_bytes,
                    is_unknown_size: false,
                    oversized,
                });
                coord.record_in_flight_inc(counters);
            }
            counters.search_reserved = counters.search_reserved.saturating_add(extra_bytes);
            state.admitted_planes |= mask;
            return Ok(());
        };

        let safe_limit = limit.saturating_sub(search.op_guard);
        let cur = search.pool.reserved();
        let avail = safe_limit.saturating_sub(cur);
        let total_needed = already_charged.saturating_add(extra_bytes);
        let other_global_in_flight = coord
            .global_in_flight
            .saturating_sub(usize::from(was_pooled));

        if total_needed <= search.ivf_ceiling {
            // Preserve the shared `ivf_ceiling` (and non-IVF headroom) whenever
            // any other IVF partition is in flight or when bypassing a front
            // FIFO waiter; allow up to `safe_limit` only when this partition is
            // the sole IVF reservation, matching `try_reserve_inner` Branch A.
            let effective_limit = if other_global_in_flight > 0 || bypassed_front {
                search.ivf_ceiling
            } else {
                safe_limit
            };
            let own_limit_if_alone = if other_in_flight > 0 {
                search.ivf_ceiling
            } else {
                safe_limit
            };
            let external_can_help =
                counters.search_reserved.saturating_add(extra_bytes) <= own_limit_if_alone;
            if !search.is_enforce_pool || other_global_in_flight > 0 || bypassed_front {
                if cur.saturating_add(extra_bytes) > effective_limit {
                    return Err(EvictionReject::capacity(
                        resources_exhausted(format!(
                            "IVF eviction upgrade ({extra_bytes} bytes) rejected to preserve {} ({cur} / {limit} reserved, effective limit {effective_limit})",
                            if other_global_in_flight > 0 {
                                "IVF headroom"
                            } else {
                                "non-IVF operator guard"
                            }
                        )),
                        external_can_help,
                    ));
                }
            } else if cur > effective_limit {
                return Err(EvictionReject::capacity(
                    resources_exhausted(format!(
                        "IVF eviction upgrade ({extra_bytes} bytes) rejected under enforcing pool ({cur} > effective limit {effective_limit})"
                    )),
                    external_can_help,
                ));
            }

            if let Some(admission) = state.pool.as_mut() {
                admission
                    .reserved
                    .try_grow(extra_bytes)
                    .map_err(|err| EvictionReject::capacity(err, external_can_help))?;
                if search.pool.reserved() > effective_limit {
                    admission.reserved.shrink(extra_bytes);
                    return Err(EvictionReject::capacity(
                        resources_exhausted(format!(
                            "IVF eviction upgrade exceeded effective limit ({} > {effective_limit})",
                            search.pool.reserved()
                        )),
                        external_can_help,
                    ));
                }
                admission.charged = admission.charged.saturating_add(extra_bytes);
            } else {
                let reserved = search.consumer.new_empty();
                reserved
                    .try_grow(extra_bytes)
                    .map_err(|err| EvictionReject::capacity(err, external_can_help))?;
                if search.pool.reserved() > effective_limit {
                    reserved.free();
                    return Err(EvictionReject::capacity(
                        resources_exhausted(format!(
                            "IVF eviction upgrade exceeded effective limit ({} > {effective_limit})",
                            search.pool.reserved()
                        )),
                        external_can_help,
                    ));
                }
                state.pool = Some(PoolAdmission {
                    search: Arc::clone(search),
                    reserved,
                    charged: extra_bytes,
                    is_unknown_size: false,
                    oversized: false,
                });
                coord.record_in_flight_inc(counters);
            }
            if bypassed_front {
                coord.record_small_bypass_front(extra_bytes);
            }
            counters.search_reserved = counters.search_reserved.saturating_add(extra_bytes);
            state.admitted_planes |= mask;
            Ok(())
        } else {
            // Oversized eviction upgrade.
            if coord.global_in_flight != usize::from(was_pooled)
                || (coord.oversized_active && !self_is_oversized)
            {
                return Err(EvictionReject::capacity(
                    resources_exhausted(format!(
                        "Oversized IVF eviction upgrade ({total_needed} bytes) requires exclusive slot (global_in_flight={})",
                        coord.global_in_flight
                    )),
                    other_in_flight == 0,
                ));
            }
            let grow_by = if !search.is_enforce_pool {
                if already_charged.saturating_add(avail) < search.ivf_ceiling {
                    return Err(EvictionReject::capacity(
                        resources_exhausted(format!(
                            "Oversized IVF eviction upgrade ({total_needed} bytes) requires at least {} bytes capacity before non-IVF operator guard, only {} available",
                            search.ivf_ceiling,
                            already_charged.saturating_add(avail)
                        )),
                        false,
                    ));
                }
                let target_total = total_needed.min(already_charged.saturating_add(avail));
                target_total.saturating_sub(already_charged)
            } else if already_charged.saturating_add(avail) >= search.ivf_ceiling {
                let target_total = total_needed.min(already_charged.saturating_add(avail));
                target_total.saturating_sub(already_charged)
            } else if cur <= safe_limit {
                search.ivf_ceiling.saturating_sub(already_charged)
            } else {
                return Err(EvictionReject::capacity(
                    resources_exhausted(format!(
                        "Oversized IVF eviction upgrade ({total_needed} bytes) rejected under enforcing pool ({cur} > safe limit {safe_limit})"
                    )),
                    false,
                ));
            };

            if let Some(admission) = state.pool.as_mut() {
                if grow_by > 0 {
                    admission
                        .reserved
                        .try_grow(grow_by)
                        .map_err(|err| EvictionReject::capacity(err, false))?;
                    if search.pool.reserved() > safe_limit {
                        admission.reserved.shrink(grow_by);
                        return Err(EvictionReject::capacity(
                            resources_exhausted(format!(
                                "Oversized IVF eviction upgrade exceeded safe limit ({} > {safe_limit})",
                                search.pool.reserved()
                            )),
                            false,
                        ));
                    }
                    admission.charged = admission.charged.saturating_add(grow_by);
                }
                admission.oversized = true;
            } else {
                let reserved = search.consumer.new_empty();
                if grow_by > 0 {
                    reserved
                        .try_grow(grow_by)
                        .map_err(|err| EvictionReject::capacity(err, false))?;
                    if search.pool.reserved() > safe_limit {
                        reserved.free();
                        return Err(EvictionReject::capacity(
                            resources_exhausted(format!(
                                "Oversized IVF eviction upgrade exceeded safe limit ({} > {safe_limit})",
                                search.pool.reserved()
                            )),
                            false,
                        ));
                    }
                }
                state.pool = Some(PoolAdmission {
                    search: Arc::clone(search),
                    reserved,
                    charged: grow_by,
                    is_unknown_size: false,
                    oversized: true,
                });
                coord.record_in_flight_inc(counters);
            }
            coord.oversized_active = true;
            counters.search_reserved = counters.search_reserved.saturating_add(grow_by);
            state.admitted_planes |= mask;
            Ok(())
        }
    }

    /// Charges a RAM cache miss discovered after admission, waiting
    /// asynchronously in global FIFO order for pool capacity while at least
    /// one strictly *other* search holds an active `PoolAdmission` and has no
    /// task blocked on an eviction miss (`unblocked_other_in_flight > 0`), or
    /// while queued behind an active front FIFO waiter and holding zero
    /// reservations (`counters.in_flight == 0`, so this search cannot be part
    /// of any deadlock cycle with the front waiter).
    ///
    /// Both the charge attempt and progress-witness check run atomically under
    /// `(coord, counters)`, preventing stale exhaustion errors, same-search
    /// ordered-probe deadlocks (`partition_search.rs`, chunked rerank), and
    /// concurrent-plane `try_join_all` self-deadlocks (`v2.rs`).
    pub(crate) async fn charge_eviction_miss_or_wait(
        &self,
        extra_bytes: usize,
        mask: u8,
    ) -> DataFusionResult<()> {
        let Some(search) = &self.search else {
            return Ok(());
        };
        if extra_bytes == 0
            || search
                .limit
                .is_some_and(|limit| limit < MIN_HEADROOM_POOL_BYTES)
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.admitted_planes |= mask;
            return Ok(());
        }

        struct EvictionWaiterGuard {
            search: Arc<PartitionSearchMemory>,
            ticket: u64,
            active: bool,
        }
        impl EvictionWaiterGuard {
            fn new(search: Arc<PartitionSearchMemory>, ticket: u64) -> Self {
                Self {
                    search,
                    ticket,
                    active: true,
                }
            }
            fn disarm(&mut self) {
                self.active = false;
            }
        }
        impl Drop for EvictionWaiterGuard {
            fn drop(&mut self) {
                if self.active {
                    let notify_next = {
                        let mut coord = self.search.coordinator.lock_state();
                        let mut counters = self.search.lock_counters();
                        let notify_next = coord.remove_ticket(self.ticket);
                        coord.leave_eviction_wait(&mut counters);
                        notify_next
                    };
                    if notify_next {
                        self.search.coordinator.released.notify_waiters();
                    }
                }
            }
        }

        let mut waiter_guard: Option<EvictionWaiterGuard> = None;
        loop {
            // Enable notification BEFORE acquiring locks so any subsequent
            // `PoolAdmission::drop` or front-ticket release is guaranteed to
            // wake us without a lost-wakeup window.
            let released = search.coordinator.released.notified();
            tokio::pin!(released);
            released.as_mut().enable();

            {
                let mut coord = search.coordinator.lock_state();
                let mut counters = search.lock_counters();
                let ticket = waiter_guard.as_ref().map(|guard| guard.ticket);
                match self.try_charge_eviction_miss_locked(
                    search,
                    &mut coord,
                    &mut counters,
                    extra_bytes,
                    mask,
                    ticket,
                ) {
                    Ok(()) => {
                        let notify_next = if let Some(mut guard) = waiter_guard.take() {
                            let notify_next = coord.remove_ticket(guard.ticket);
                            coord.leave_eviction_wait(&mut counters);
                            guard.disarm();
                            notify_next
                        } else {
                            false
                        };
                        drop(counters);
                        drop(coord);
                        if notify_next {
                            search.coordinator.released.notify_waiters();
                        }
                        return Ok(());
                    }
                    Err(reject) => {
                        let can_wait = reject.retryable_external
                            && (coord.unblocked_other_in_flight(&counters) > 0
                                || (reject.queued_behind_front && counters.in_flight == 0));
                        if !can_wait {
                            let was_pooled = self
                                .state
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .pool
                                .is_some();
                            let other_in_flight =
                                counters.in_flight.saturating_sub(usize::from(was_pooled));
                            if other_in_flight > 0 {
                                self.eviction_sibling_conflict
                                    .store(true, Ordering::Release);
                            }
                            let notify_next = if let Some(mut guard) = waiter_guard.take() {
                                let notify_next = coord.remove_ticket(guard.ticket);
                                coord.leave_eviction_wait(&mut counters);
                                guard.disarm();
                                notify_next
                            } else {
                                false
                            };
                            drop(counters);
                            drop(coord);
                            if notify_next {
                                search.coordinator.released.notify_waiters();
                            }
                            return Err(reject.err);
                        }
                        if waiter_guard.is_none() {
                            // Eviction-upgrade waiters belong to an already in-flight
                            // partition whose cumulative charge can grow across
                            // concurrent plane upgrades (`v2.rs`), potentially
                            // escalating to an exclusive oversized slot. Queue with
                            // `None` so small requests never bypass an eviction waiter.
                            let ticket = coord.enqueue(search.search_id, None);
                            coord.enter_eviction_wait(&mut counters);
                            waiter_guard =
                                Some(EvictionWaiterGuard::new(Arc::clone(search), ticket));
                        }
                    }
                }
            }

            released.await;
        }
    }

    /// A positive task reservation replaces the read charge. Unpooled searches
    /// and zero-byte admissions keep the read charge through scoring.
    pub(crate) fn hold_read(&self, reservation: Reservation) {
        let charged = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pool
            .as_ref()
            .map_or(0, |pool| pool.charged);
        if charged == 0 {
            self.read
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(reservation);
        }
    }
}

/// The loader determines which cache entries count toward admission.
/// For example, RaBitQ reranking bypasses the plane cache.
#[derive(Clone, Copy)]
enum PartitionLoad {
    Search,
    QuantizedBatch { is_reranking: bool },
}

/// A segment's size metadata paired with the common search reservation.
#[derive(Clone)]
pub struct SegmentSearchMemory {
    search: Arc<PartitionSearchMemory>,
    /// Shared by the clones of one segment's search to identify its admissions.
    segment: Arc<()>,
    partition_bytes: Option<Arc<[u64]>>,
    index: Option<(Arc<dyn VectorIndex>, PartitionLoad)>,
    mode: PartitionLoadMode,
}

impl SegmentSearchMemory {
    pub(crate) fn new(search: Arc<PartitionSearchMemory>, index: &Arc<dyn VectorIndex>) -> Self {
        Self::with_load(search, index, PartitionLoad::Search)
    }

    pub(crate) fn for_quantized_batch(
        search: Arc<PartitionSearchMemory>,
        index: &Arc<dyn VectorIndex>,
        is_reranking: bool,
    ) -> Self {
        Self::with_load(
            search,
            index,
            PartitionLoad::QuantizedBatch { is_reranking },
        )
    }

    fn with_load(
        search: Arc<PartitionSearchMemory>,
        index: &Arc<dyn VectorIndex>,
        load: PartitionLoad,
    ) -> Self {
        let partition_bytes = match index.ivf_partition_payload_bytes() {
            Ok(bytes) => bytes.map(Arc::from),
            Err(error) => {
                // Size metadata is advisory for search. Reading the partition
                // still performs the ordinary format and partition validation.
                tracing::debug!(%error, "IVF partition payload sizes are unavailable");
                None
            }
        };
        Self {
            search,
            segment: Arc::default(),
            partition_bytes,
            index: Some((index.clone(), load)),
            mode: PartitionLoadMode::Native,
        }
    }

    pub(crate) fn with_mode(&self, mode: PartitionLoadMode) -> Self {
        Self {
            search: Arc::clone(&self.search),
            segment: Arc::clone(&self.segment),
            partition_bytes: self.partition_bytes.clone(),
            index: self.index.clone(),
            mode,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_partition_bytes(search: Arc<PartitionSearchMemory>, bytes: &[u64]) -> Self {
        Self {
            search,
            segment: Arc::default(),
            partition_bytes: Some(Arc::from(bytes)),
            index: None,
            mode: PartitionLoadMode::Native,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        search: Arc<PartitionSearchMemory>,
        partition_bytes: Option<Arc<[u64]>>,
    ) -> Self {
        Self {
            search,
            segment: Arc::default(),
            partition_bytes,
            index: None,
            mode: PartitionLoadMode::Native,
        }
    }

    /// Computes the exact bytes, admitted-unit bitmask, and any pinned
    /// resident inputs for `partition`.
    async fn load_plan_and_resident(
        &self,
        partition: usize,
    ) -> (PartitionLoadPlan, Option<ResidentInputs>) {
        match &self.index {
            Some((index, PartitionLoad::QuantizedBatch { is_reranking })) => {
                match quantized_partition_inputs(index.as_ref(), partition, *is_reranking).await {
                    Ok(Some(PartitionInputs::Resident(entries))) => {
                        return (PartitionLoadPlan::resident(), Some(entries));
                    }
                    Ok(Some(PartitionInputs::Load {
                        bytes,
                        admitted_mask,
                    })) => {
                        let plan = usize::try_from(bytes)
                            .map_or(PartitionLoadPlan::unknown(), |b| {
                                PartitionLoadPlan::cold(b, admitted_mask)
                            });
                        return (plan, None);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        tracing::debug!(
                            %error,
                            partition,
                            "IVF quantized batch partition load size is unavailable"
                        );
                    }
                }
            }
            Some((index, PartitionLoad::Search)) => {
                if let Some(rabit) = index.as_any().downcast_ref::<RabitIndex>() {
                    match rabit.ivf_partition_load_plan(partition, self.mode).await {
                        Ok(Some(plan)) => return (plan, None),
                        Ok(None) => {}
                        Err(error) => {
                            tracing::debug!(
                                %error,
                                partition,
                                mode = ?self.mode,
                                "RabitIndex partition load plan unavailable"
                            );
                        }
                    }
                }
                match index.ivf_partition_load_bytes(partition).await {
                    Ok(Some(0)) => return (PartitionLoadPlan::resident(), None),
                    Ok(Some(bytes)) => {
                        if let Ok(bytes) = usize::try_from(bytes) {
                            return (PartitionLoadPlan::cold(bytes, ADMITTED_WHOLE), None);
                        }
                    }
                    Ok(None) => {}
                    Err(error) => {
                        tracing::debug!(%error, partition, "IVF partition load size is unavailable");
                    }
                }
            }
            None => {}
        }
        let plan = match self
            .partition_bytes
            .as_ref()
            .and_then(|bytes| bytes.get(partition).copied())
            .and_then(|bytes| usize::try_from(bytes).ok())
        {
            Some(0) => PartitionLoadPlan::resident(),
            Some(bytes) => PartitionLoadPlan::cold(bytes, ADMITTED_WHOLE),
            None => PartitionLoadPlan::unknown(),
        };
        (plan, None)
    }

    fn admit(
        &self,
        reservation: Arc<PartitionReservation>,
        partition: usize,
        resident: Option<ResidentInputs>,
    ) -> Arc<PartitionReservation> {
        if let Some(resident) = resident {
            let _ = reservation.resident.set(resident);
        }
        let _ = reservation.admitted.set((self.segment.clone(), partition));
        reservation
    }

    /// Whether this segment's search admitted `reservation` for `partition`.
    pub(crate) fn admitted(&self, reservation: &PartitionReservation, partition: usize) -> bool {
        reservation
            .admitted
            .get()
            .is_some_and(|(segment, id)| Arc::ptr_eq(segment, &self.segment) && *id == partition)
    }

    pub(crate) async fn try_reserve(
        &self,
        partition: usize,
    ) -> DataFusionResult<Option<Arc<PartitionReservation>>> {
        let (plan, resident) = self.load_plan_and_resident(partition).await;
        Ok(self
            .search
            .try_reserve_plan(plan)?
            .map(|reservation| self.admit(reservation, partition, resident)))
    }

    pub(crate) async fn reserve(
        &self,
        partition: usize,
    ) -> DataFusionResult<Arc<PartitionReservation>> {
        let (plan, resident) = self.load_plan_and_resident(partition).await;
        let reservation = self.search.reserve_plan(plan).await?;
        Ok(self.admit(reservation, partition, resident))
    }
}

/// Wraps a spawned Tokio task handle so that dropping the owning future aborts
/// the task (cancellation safety), while merely pausing downstream polling
/// allows the spawned task to finish I/O + scoring and release its
/// `PartitionReservation` independently.
pub struct AbortOnDropHandle<T> {
    handle: tokio::task::JoinHandle<T>,
}

impl<T> AbortOnDropHandle<T> {
    pub(crate) fn spawn<F>(fut: F) -> Self
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        Self {
            handle: tokio::spawn(fut),
        }
    }
}

impl<T> Drop for AbortOnDropHandle<T> {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl<T> Future for AbortOnDropHandle<T> {
    type Output = std::result::Result<T, tokio::task::JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.handle).poll(cx)
    }
}

/// Wraps a merged multi-segment stream (`try_flatten_unordered(None)`) so that
/// yielding an item suspends any queued FIFO waiters belonging to sibling
/// segments of the same search, preventing a paused downstream consumer from
/// head-of-line blocking other queries.
pub struct SuspendWaitersOnYieldStream<S> {
    inner: Pin<Box<S>>,
    memory: Option<Arc<PartitionSearchMemory>>,
}

impl<S> SuspendWaitersOnYieldStream<S> {
    pub(crate) fn new(inner: S, memory: Option<Arc<PartitionSearchMemory>>) -> Self {
        Self {
            inner: Box::pin(inner),
            memory,
        }
    }
}

impl<S: Stream> Stream for SuspendWaitersOnYieldStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(memory) = &self.memory {
            memory.resume_waiters();
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(item)) => {
                if let Some(memory) = &self.memory {
                    memory.suspend_waiters();
                }
                Poll::Ready(Some(item))
            }
            other => other,
        }
    }
}

// The cross-crate VectorIndex trait has no execution context. Keep the scope
// to individual calls made by the physical search plan. Native IVF captures
// the context before returning streams or handing off work to another task.
tokio::task_local! {
    static SEARCH_MEMORY: Option<SegmentSearchMemory>;
    static PARTITION_MEMORY: Option<Arc<PartitionReservation>>;
    static SEARCH_STOP_NOTIFY: Option<Arc<Notify>>;
}

pub async fn with_search_stop_notify<F: Future>(notify: Option<Arc<Notify>>, fut: F) -> F::Output {
    SEARCH_STOP_NOTIFY.scope(notify, fut).await
}

pub fn current_search_stop_notify() -> Option<Arc<Notify>> {
    SEARCH_STOP_NOTIFY.try_with(Clone::clone).ok().flatten()
}

pub async fn with_search_memory<F: Future>(
    memory: Option<SegmentSearchMemory>,
    search: F,
) -> F::Output {
    SEARCH_MEMORY.scope(memory, search).await
}

pub fn search_memory() -> Option<SegmentSearchMemory> {
    SEARCH_MEMORY.try_with(Clone::clone).ok().flatten()
}

/// Runs `search` for one partition in `reservation`'s scope, or, when no task
/// pool limits the search, in the scope of a new holder.
pub async fn with_partition_memory<F: Future>(
    reservation: Option<Arc<PartitionReservation>>,
    search: F,
) -> F::Output {
    let reservation = reservation.unwrap_or_else(PartitionReservation::unpooled);
    PARTITION_MEMORY.scope(Some(reservation), search).await
}

/// Runs `load` with a new partition holder and returns the holder too, for a
/// caller that scores what it loaded after `load` returns: dropping the holder
/// releases the read reservations it keeps.
pub async fn with_partition_holder<F: Future>(load: F) -> (F::Output, Arc<PartitionReservation>) {
    let holder = PartitionReservation::unpooled();
    let output = with_partition_memory(Some(holder.clone()), load).await;
    (output, holder)
}

pub fn partition_memory() -> Option<Arc<PartitionReservation>> {
    PARTITION_MEMORY.try_with(Clone::clone).ok().flatten()
}

pub struct AdmittedPartition<T> {
    pub(crate) probe: T,
    pub(crate) reservation: Option<Arc<PartitionReservation>>,
}

/// Admit partitions in the order they will be consumed. If a chunk cannot
/// obtain its next reservation, emit `Ok(None)` before waiting. This lets the
/// consumer score its partially prepared chunk and release its own capacity.
pub fn admit_partitions<T, St, F>(
    partitions: St,
    memory: Option<SegmentSearchMemory>,
    partition_id: F,
) -> impl Stream<Item = DataFusionResult<Option<AdmittedPartition<T>>>>
where
    St: Stream<Item = T> + Unpin,
    F: Fn(&T) -> usize + Clone,
{
    let Some(memory) = memory else {
        return Either::Left(partitions.map(|probe| {
            Ok(Some(AdmittedPartition {
                probe,
                reservation: Some(PartitionReservation::unpooled()),
            }))
        }));
    };
    Either::Right(stream::unfold(
        (partitions, None, false),
        move |(mut partitions, waiting, failed)| {
            let memory = memory.clone();
            let partition_id = partition_id.clone();
            async move {
                if failed {
                    return None;
                }
                if let Some((probe, id)) = waiting {
                    return match memory.reserve(id).await {
                        Ok(reservation) => Some((
                            Ok(Some(AdmittedPartition {
                                probe,
                                reservation: Some(reservation),
                            })),
                            (partitions, None, false),
                        )),
                        Err(err) => Some((Err(err), (partitions, None, true))),
                    };
                }
                let probe = partitions.next().await?;
                let id = partition_id(&probe);
                match memory.try_reserve(id).await {
                    Ok(Some(reservation)) => Some((
                        Ok(Some(AdmittedPartition {
                            probe,
                            reservation: Some(reservation),
                        })),
                        (partitions, None, false),
                    )),
                    Ok(None) => Some((Ok(None), (partitions, Some((probe, id)), false))),
                    Err(err) => Some((Err(err), (partitions, None, true))),
                }
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::atomic::AtomicBool;
    use std::task::Poll;

    use datafusion::execution::memory_pool::{FairSpillPool, GreedyMemoryPool, TrackConsumersPool};
    use futures::poll;
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};

    use super::*;

    const MIB: usize = 1024 * 1024;

    /// Wraps a pool with a custom `name()` to emulate Sophon's `RequestPool`
    /// (`"request"` vs `"request-enforce"`) in unit tests.
    #[derive(Debug)]
    struct NamedPool {
        name: &'static str,
        inner: Arc<dyn MemoryPool>,
    }

    impl std::fmt::Display for NamedPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "NamedPool({})", self.name)
        }
    }

    impl MemoryPool for NamedPool {
        fn name(&self) -> &str {
            self.name
        }
        fn register(&self, consumer: &MemoryConsumer) {
            self.inner.register(consumer);
        }
        fn unregister(&self, consumer: &MemoryConsumer) {
            self.inner.unregister(consumer);
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }
        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> DataFusionResult<()> {
            self.inner.try_grow(reservation, additional)
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    /// Emulates Sophon's `MemoryMode::Enforce` `RequestPool` (`"request-enforce"`):
    /// reports `held` in `reserved()`, allows local growth up to `held` without
    /// refill, and calls a configurable `growth_allowed` gate on refill.
    #[derive(Debug)]
    struct MockEnforceRequestPool {
        limit: usize,
        held: Mutex<usize>,
        used: Mutex<usize>,
        growth_allowed: AtomicBool,
    }

    impl std::fmt::Display for MockEnforceRequestPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "MockEnforceRequestPool(limit={})", self.limit)
        }
    }

    impl MockEnforceRequestPool {
        fn new(limit: usize, initial_held: usize) -> Arc<Self> {
            Arc::new(Self {
                limit,
                held: Mutex::new(initial_held),
                used: Mutex::new(0),
                growth_allowed: AtomicBool::new(true),
            })
        }
    }

    impl MemoryPool for MockEnforceRequestPool {
        fn name(&self) -> &str {
            "request-enforce"
        }
        fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
            let mut used = self.used.lock().unwrap();
            *used += additional;
            let mut held = self.held.lock().unwrap();
            if *used > *held {
                *held = *used;
            }
        }
        fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
            let mut used = self.used.lock().unwrap();
            *used = used.saturating_sub(shrink);
        }
        fn try_grow(
            &self,
            _reservation: &MemoryReservation,
            additional: usize,
        ) -> DataFusionResult<()> {
            let mut used = self.used.lock().unwrap();
            let next = *used + additional;
            let mut held = self.held.lock().unwrap();
            if next > *held {
                if !self.growth_allowed.load(Ordering::Acquire) || next > self.limit {
                    return Err(resources_exhausted("watchdog denied refill"));
                }
                *held = next;
            }
            *used = next;
            Ok(())
        }
        fn reserved(&self) -> usize {
            *self.held.lock().unwrap()
        }
        fn memory_limit(&self) -> MemoryLimit {
            MemoryLimit::Finite(self.limit)
        }
    }

    #[tokio::test]
    async fn ivf_admission_shares_one_progress_exception_and_recovers_parallelism() {
        let tracked = Arc::new(TrackConsumersPool::new(
            GreedyMemoryPool::new(10),
            NonZeroUsize::MIN,
        ));
        let pool: Arc<dyn MemoryPool> = tracked.clone();
        let other = MemoryConsumer::new("other operator").register(&pool);
        other.try_grow(10).unwrap();
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let first = SegmentSearchMemory::with_partition_bytes(search.clone(), &[4]);
        let second = first.clone();

        let active = first.reserve(0).await.unwrap();
        assert_eq!(pool.reserved(), 14);
        assert!(tracked.report_top(2).contains(IVF_CONSUMER_NAME));
        let waiting = second.reserve(0);
        tokio::pin!(waiting);
        assert!(matches!(poll!(&mut waiting), Poll::Pending));
        assert_eq!(pool.reserved(), 14);

        drop(other);
        drop(active);
        let first = waiting.await.unwrap();
        let second = search
            .try_reserve_plan(PartitionLoadPlan::cold(4, ADMITTED_WHOLE))
            .unwrap()
            .unwrap();
        assert!(
            search
                .try_reserve_plan(PartitionLoadPlan::cold(4, ADMITTED_WHOLE))
                .unwrap()
                .is_none()
        );
        assert_eq!(pool.reserved(), 8);
        drop((first, second));
        assert_eq!(pool.reserved(), 0);
    }

    #[rstest::rstest]
    #[case::charged(Some(4), 0)]
    #[case::zero_bytes(Some(0), 2)]
    #[case::unknown_size(None, 2)]
    #[tokio::test]
    async fn ivf_pool_charge_replaces_the_read_charge_only_when_nonzero(
        #[case] admitted: Option<usize>,
        #[case] read_held: u64,
    ) {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let budget = Arc::new(ReadMemoryBudget::new(8));
        let partition = search.try_reserve(admitted).unwrap();
        let read = budget
            .reader(QueryId::unique())
            .admission()
            .reserve(2)
            .await;
        partition.hold_read(read);
        assert_eq!(pool.reserved(), admitted.unwrap_or_default());
        assert_eq!(budget.reserved_bytes(), read_held);
        drop(partition);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn ivf_cancelled_preparation_releases_its_reservation() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search.clone(), &[4, 1]);
        let preparing = admit_partitions(stream::iter([0, 1]), Some(segment), |id| *id)
            .map(|probe| async move {
                let _preparing = probe.unwrap()?;
                std::future::pending::<Option<()>>().await
            })
            .buffered(2);
        let mut preparing = Box::pin(preparing);
        assert!(matches!(poll!(preparing.next()), Poll::Pending));
        assert_eq!(pool.reserved(), 4);
        drop(preparing);
        assert_eq!(pool.reserved(), 0);
        assert!(
            search
                .try_reserve_plan(PartitionLoadPlan::cold(4, ADMITTED_WHOLE))
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn ivf_admission_identifies_its_segment_and_partition() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search.clone(), &[2, 4]);
        let other = SegmentSearchMemory::with_partition_bytes(search, &[2, 4]);
        let admitted = segment.try_reserve(0).await.unwrap().unwrap();
        assert!(segment.clone().admitted(&admitted, 0));
        assert!(!segment.admitted(&admitted, 1));
        assert!(!other.admitted(&admitted, 0));
        assert!(!segment.admitted(&PartitionReservation::unpooled(), 0));
    }

    #[tokio::test]
    async fn ivf_admission_flushes_before_waiting_for_capacity() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let segment = SegmentSearchMemory::with_partition_bytes(search, &[4, 4, 1]);
        let prepared = admit_partitions(stream::iter([0, 1, 2]), Some(segment), |id| *id);
        tokio::pin!(prepared);
        let first = prepared.next().await.unwrap().unwrap().unwrap();
        let second = prepared.next().await.unwrap().unwrap().unwrap();
        assert_eq!((first.probe, second.probe), (0, 1));
        assert_eq!(pool.reserved(), 8);
        assert!(prepared.next().await.unwrap().unwrap().is_none());
        let waiting = prepared.next();
        tokio::pin!(waiting);
        assert!(matches!(poll!(&mut waiting), Poll::Pending));
        drop(first);
        let third = waiting.await.unwrap().unwrap().unwrap();
        assert_eq!(third.probe, 2);
        assert_eq!(pool.reserved(), 5);
        drop((second, third));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn off_mode_preserves_operator_headroom_and_no_speculative_growth() {
        let backing: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
            FairSpillPool::new(64 * MIB),
            NonZeroUsize::new(16).unwrap(),
        ));
        let session = Session::default();
        let pool: Arc<dyn MemoryPool> = Arc::new(NamedPool {
            name: "request",
            inner: Arc::clone(&backing),
        });
        let topk = MemoryConsumer::new("TopK[0]").register(&backing);
        topk.try_grow(48 * MIB).unwrap();

        let search = PartitionSearchMemory::for_pool_in_session(&pool, &session).unwrap();
        // L = 64 MiB -> headroom = 16 MiB, ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB.
        // Requesting 16 MiB from cur = 48 MiB would exceed safe_limit (56 MiB), so IVF must
        // fail closed WITHOUT touching backing, leaving 16 MiB free for TopK.
        let err = search
            .reserve_plan(PartitionLoadPlan::cold(16 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(backing.reserved(), 48 * MIB);
        topk.try_grow(4 * MIB).unwrap();
        assert_eq!(backing.reserved(), 52 * MIB);
        drop(topk);
        assert_eq!(backing.reserved(), 0);
    }

    #[tokio::test]
    async fn enforce_mode_prefunded_and_watchdog_refill_denial() {
        let session = Session::default();
        let mock = MockEnforceRequestPool::new(64 * MIB, 48 * MIB);
        let pool: Arc<dyn MemoryPool> = mock.clone();
        let search = PartitionSearchMemory::for_pool_in_session(&pool, &session).unwrap();

        // Pre-funded `held = 48 MiB`, `used = 0`: admitting 12 MiB succeeds with zero refill
        // and `pool.reserved()` stays 48 MiB.
        let r1 = search
            .reserve_plan(PartitionLoadPlan::cold(12 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 48 * MIB);

        // Now exhaust `held` and deny watchdog refills: next cold admission invokes refill and
        // fails closed with ResourcesExhausted.
        let other = MemoryConsumer::new("other").register(&pool);
        other.try_grow(36 * MIB).unwrap(); // used == held == 48 MiB
        mock.growth_allowed.store(false, Ordering::Release);
        drop(r1);
        let err = search
            .reserve_plan(PartitionLoadPlan::cold(16 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop(other);
    }

    #[tokio::test]
    async fn oversized_partition_fifo_anti_starvation_and_real_capacity_floor() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q3 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let topk = MemoryConsumer::new("TopK[0]").register(&pool);

        // q1 holds a small 4 MiB probe; q2 queues for a 200 MiB oversized probe;
        // q3 tries to cut ahead with a 4 MiB probe and must wait behind q2's FIFO ticket.
        let r1 = q1
            .reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let q2_wait = q2.reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE));
        tokio::pin!(q2_wait);
        assert!(matches!(poll!(&mut q2_wait), Poll::Pending));
        assert!(
            q3.try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none()
        );

        drop(r1);
        let r2 = q2_wait.await.unwrap();
        // Oversized probe caps at safe_limit = 56 MiB, leaving 8 MiB op_guard free for TopK.
        assert_eq!(pool.reserved(), 56 * MIB);
        topk.try_grow(4 * MIB).unwrap();
        topk.shrink(4 * MIB);
        // While oversized is active, even a 0-byte warm-hit eviction upgrade is blocked.
        let warm = q3
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        assert!(
            warm.charge_eviction_miss(4 * MIB, ADMITTED_PLANE_0)
                .is_err()
        );
        drop(warm);
        drop(r2);
        assert_eq!(pool.reserved(), 0);

        // Real-capacity floor: non-IVF holds 20 MiB -> avail = 36 MiB < ivf_ceiling (48 MiB) -> reject.
        topk.try_grow(20 * MIB).unwrap();
        let err = q2
            .reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(pool.reserved(), 20 * MIB);
        drop(topk);
    }

    #[tokio::test]
    async fn eviction_upgrade_enforces_per_search_cap_and_cloned_session_shares_coordinator() {
        let session = Session::default();
        let cloned = session.clone();
        let backing: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let p1: Arc<dyn MemoryPool> = Arc::new(NamedPool {
            name: "request",
            inner: Arc::clone(&backing),
        });
        let p2: Arc<dyn MemoryPool> = Arc::new(NamedPool {
            name: "request",
            inner: Arc::clone(&backing),
        });
        let s1 = PartitionSearchMemory::for_pool_in_session(&p1, &session).unwrap();
        let s2 = PartitionSearchMemory::for_pool_in_session(&p2, &cloned).unwrap();
        assert!(Arc::ptr_eq(&s1.coordinator, &s2.coordinator));

        // Two initially warm 30 MiB siblings on a 64 MiB pool (`per_search_cap = 48 MiB`):
        // first upgrades cleanly, second is rejected before NVMe/S3 lookup.
        let w1 = s1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        let w2 = s1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        w1.charge_eviction_miss(30 * MIB, ADMITTED_WHOLE).unwrap();
        assert_eq!(backing.reserved(), 30 * MIB);
        assert!(w2.charge_eviction_miss(30 * MIB, ADMITTED_WHOLE).is_err());
        assert_eq!(backing.reserved(), 30 * MIB);
        drop((w1, w2));
        assert_eq!(backing.reserved(), 0);
    }

    #[tokio::test]
    async fn suspended_waiter_does_not_block_other_queries_and_resumes_cleanly() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q0 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // q0 occupies 44 MiB of the 48 MiB global ceiling so q1's 8 MiB request
        // is globally queued (not locally capped by q1's own per_search_cap).
        let holder = q0
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let q1_seg_b = q1.reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE));
        tokio::pin!(q1_seg_b);
        assert!(matches!(poll!(&mut q1_seg_b), Poll::Pending));

        // While q1's ticket is active at front of FIFO, q2 cannot cut ahead.
        assert!(
            q2.try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none()
        );

        // Segment A yields -> SuspendWaitersOnYieldStream suspends q1's waiters -> q2 admits!
        q1.suspend_waiters();
        let r2 = q2
            .reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        drop(r2);
        drop(holder);

        // Resuming q1 completes Segment B cleanly.
        q1.resume_waiters();
        let r_b = q1_seg_b.await.unwrap();
        assert_eq!(pool.reserved(), 8 * MIB);
        drop(r_b);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn spawned_admitted_oversized_task_releases_while_merged_stream_paused() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        let (io_tx, io_rx) = tokio::sync::oneshot::channel::<()>();
        let (released_tx, released_rx) = tokio::sync::oneshot::channel::<()>();
        let r_oversized = q1
            .reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 56 * MIB);

        // Spawned admitted work owns `r_oversized` and drops it independently of polling.
        let handle = AbortOnDropHandle::spawn(async move {
            let _res = r_oversized;
            let _ = io_rx.await;
            drop(_res);
            let _ = released_tx.send(());
            42usize
        });

        // Query 1 does NOT poll `handle` (simulating a paused merged stream).
        // Complete the underlying I/O and verify Query 2 admits independently!
        io_tx.send(()).unwrap();
        released_rx.await.unwrap();
        let r2 = q2
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 8 * MIB);
        drop(r2);
        assert_eq!(handle.await.unwrap(), 42);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn per_search_cap_waiter_does_not_head_of_line_block_other_queries() {
        // 3 GiB pool: headroom = 1.5 GiB, ivf_ceiling = 1.5 GiB, per_search_cap = 384 MiB (ceiling / 4).
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(3 * 1024 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();
        assert_eq!(q1.per_search_cap, 384 * MIB);

        // Query 1 fills close to its own per_search_cap, then parks a sibling probe
        // that exceeds q1's per_search_cap even though >1.1 GiB of global ceiling is free.
        let r1 = q1
            .reserve_plan(PartitionLoadPlan::cold(300 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let q1_blocked = q1.reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE));
        tokio::pin!(q1_blocked);
        assert!(matches!(poll!(&mut q1_blocked), Poll::Pending));

        // q1's local per_search_cap waiter must NOT occupy the global FIFO queue.
        assert!(q1.coordinator.lock_state().active_front().is_none());

        // Query 2 must admit immediately without waiting for Query 1.
        let r2 = q2
            .reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 500 * MIB);

        // Releasing Query 1's first probe unblocks Query 1's local waiter cleanly.
        drop(r1);
        let r1_next = q1_blocked.await.unwrap();
        assert_eq!(pool.reserved(), 400 * MIB);
        drop((r2, r1_next));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn global_waiter_transitioning_to_local_releases_fifo_ticket() {
        // 3 GiB pool: headroom = 1.5 GiB, ivf_ceiling = 1.5 GiB (1536 MiB), per_search_cap = 384 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(3 * 1024 * MIB));
        let q0a = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q0b = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q0c = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q0d = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // Fill 1350 MiB of the 1536 MiB global ceiling (186 MiB free), with q1
        // holding 100 MiB (well below q1's 384 MiB per_search_cap).
        let h0a = q0a
            .reserve_plan(PartitionLoadPlan::cold(350 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let h0b = q0b
            .reserve_plan(PartitionLoadPlan::cold(350 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let h0c = q0c
            .reserve_plan(PartitionLoadPlan::cold(350 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let h0d = q0d
            .reserve_plan(PartitionLoadPlan::cold(200 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let r1a = q1
            .reserve_plan(PartitionLoadPlan::cold(100 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 1350 * MIB);

        // q1 requests 250 MiB: fits per_search_cap (100 + 250 <= 384 MiB), exceeds
        // free global ceiling (186 MiB) -> enters WaitGlobal with FIFO front ticket.
        let q1_wait = q1.reserve_plan(PartitionLoadPlan::cold(250 * MIB, ADMITTED_WHOLE));
        tokio::pin!(q1_wait);
        assert!(matches!(poll!(&mut q1_wait), Poll::Pending));
        assert!(q1.coordinator.lock_state().active_front().is_some());

        // While q1 holds the global FIFO front ticket, q2 cannot cut ahead.
        assert!(
            q2.try_reserve_plan(PartitionLoadPlan::cold(100 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none()
        );

        // Upgrade r1a by 100 MiB (q1 search_reserved becomes 200 MiB so 200 + 250 > 384 MiB)
        // and free h0d so q1_wait wakes and transitions WaitGlobal -> WaitLocal.
        r1a.charge_eviction_miss(100 * MIB, ADMITTED_PLANE_1)
            .unwrap();
        drop(h0d);
        assert!(matches!(poll!(&mut q1_wait), Poll::Pending));

        // Transitioning to WaitLocal must release q1's global FIFO ticket immediately
        // so q2 can admit without waiting for q1's local per_search_cap release.
        assert!(q1.coordinator.lock_state().active_front().is_none());
        let r2 = q2
            .reserve_plan(PartitionLoadPlan::cold(100 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();

        // Dropping r1a wakes q1_wait via search_released and admits cleanly.
        drop(r1a);
        let r1b = q1_wait.await.unwrap();
        drop((h0a, h0b, h0c, r2, r1b));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn warm_eviction_miss_waits_for_capacity_without_spurious_exhaustion() {
        // 64 MiB pool -> ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // q1 holds 44 MiB of the 48 MiB global ceiling (and safe_limit is 56 MiB).
        let holder = q1
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        // q2 planned a warm (0-byte) partition that was subsequently evicted before read
        // and now needs 16 MiB (44 + 16 = 60 MiB > safe_limit 56 MiB).
        let warm = q2
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();

        {
            let wait_upgrade = warm.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_0);
            tokio::pin!(wait_upgrade);
            assert!(matches!(poll!(&mut wait_upgrade), Poll::Pending));
            assert_eq!(pool.reserved(), 44 * MIB);

            // Once q1 releases, q2's eviction miss admits cleanly without ResourcesExhausted.
            drop(holder);
            wait_upgrade.await.unwrap();
        }
        assert_eq!(pool.reserved(), 16 * MIB);
        assert!(warm.is_charged(ADMITTED_PLANE_0));
        drop(warm);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn holding_eviction_miss_waits_with_progress_witness_and_never_deadlocks() {
        // 64 MiB pool -> ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // q1 holds 36 MiB, q2 holds 12 MiB (plane 0 already cold-admitted).
        let h1 = q1
            .reserve_plan(PartitionLoadPlan::cold(36 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let h2 = q2
            .reserve_plan(PartitionLoadPlan::cold(12 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();

        // q2 now suffers an eviction miss for plane 1 (16 MiB): 36 + 12 + 16 = 64 > 56 MiB.
        // Because q1 is an active non-waiting holder (global_in_flight=2 > 0+1), q2 waits.
        {
            let wait_q2 = h2.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1);
            tokio::pin!(wait_q2);
            assert!(matches!(poll!(&mut wait_q2), Poll::Pending));

            // If q1 ALSO tries to upgrade while q2 is already waiting (no other active holder left),
            // q1 fails closed immediately instead of deadlocking!
            let err = h1
                .charge_eviction_miss_or_wait(24 * MIB, ADMITTED_PLANE_1)
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));

            // When q1 finishes and drops its reservation, q2 wakes and upgrades cleanly!
            drop(h1);
            wait_q2.await.unwrap();
        }
        assert_eq!(pool.reserved(), 28 * MIB);
        assert!(h2.is_charged(ADMITTED_PLANE_0 | ADMITTED_PLANE_1));
        drop(h2);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn ordered_sibling_eviction_miss_does_not_deadlock_behind_same_search_holder() {
        // 64 MiB pool -> ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB, per_search_cap = 48 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // Case A: completed sibling of the SAME search holds 44 MiB while the
        // front warm probe hits a 16 MiB eviction miss (would deadlock if it
        // waited on the sibling). Must fail closed immediately.
        let sibling = q1
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let warm_front = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        let err = warm_front
            .charge_eviction_miss_or_wait(16 * MIB, ADMITTED_WHOLE)
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop((sibling, warm_front));

        // Case B: sibling holds 32 MiB and non-IVF holds 16 MiB. Front warm
        // probe needs 12 MiB (32 + 12 = 44 <= per_search_cap 48, so Gate 2
        // passes, but 48 + 12 = 60 > safe_limit 56). Because only same-search
        // siblings hold IVF admissions (`unblocked_other_in_flight == 0`), it
        // must fail closed immediately instead of deadlocking.
        let non_ivf = MemoryConsumer::new("TopK[0]").register(&pool);
        non_ivf.try_grow(16 * MIB).unwrap();
        let sibling = q1
            .reserve_plan(PartitionLoadPlan::cold(32 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let warm_front = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        let err = warm_front
            .charge_eviction_miss_or_wait(12 * MIB, ADMITTED_WHOLE)
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop((sibling, warm_front, non_ivf));

        // Case C: partial-plane holder (12 MiB) + sibling of the SAME search (36 MiB).
        // `global_in_flight == 2`, but `unblocked_other_in_flight == 0` -> fail closed!
        let sibling = q1
            .reserve_plan(PartitionLoadPlan::cold(36 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let partial = q1
            .reserve_plan(PartitionLoadPlan::cold(12 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        let err = partial
            .charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1)
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop((sibling, partial));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn concurrent_plane_eviction_upgrades_do_not_self_deadlock() {
        // 64 MiB pool -> ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q_other = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // Part A: Plane 0 and Plane 1 race concurrently on the SAME warm
        // PartitionReservation behind an external holder. Both wait for `q_other`,
        // then both install/grow cleanly once `q_other` releases.
        let ext = q_other
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let warm = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        {
            let both = futures::future::try_join(
                warm.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_0),
                warm.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1),
            );
            tokio::pin!(both);
            assert!(matches!(poll!(&mut both), Poll::Pending));
            assert_eq!(q1.lock_counters().eviction_waiters, 2);
            drop(ext);
            both.await.unwrap();
        }
        assert_eq!(pool.reserved(), 32 * MIB);
        assert!(warm.is_charged(ADMITTED_PLANE_0 | ADMITTED_PLANE_1));
        assert_eq!(q1.lock_counters().eviction_waiters, 0);
        assert_eq!(q1.coordinator.lock_state().eviction_blocked_in_flight, 0);
        drop(warm);

        // Part B: Two sibling reservations of the SAME search wait behind `q_other`;
        // once `q_other` drops, `r0` takes an oversized upgrade (50 MiB) and `r1`
        // must fail closed immediately instead of self-deadlocking on `r0`.
        let ext = q_other
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let r0 = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        let r1 = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        {
            let f0 = r0.charge_eviction_miss_or_wait(50 * MIB, ADMITTED_PLANE_0);
            let f1 = r1.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_0);
            tokio::pin!(f0);
            tokio::pin!(f1);
            assert!(matches!(poll!(&mut f0), Poll::Pending));
            assert!(matches!(poll!(&mut f1), Poll::Pending));
            drop(ext);
            f0.await.unwrap();
            let err = f1.await.unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        }
        assert_eq!(pool.reserved(), 50 * MIB);
        drop((r0, r1));

        // Part C: Same warm reservation racing an oversized Plane 0 (50 MiB) and
        // Plane 1 (16 MiB) via `try_join` behind `q_other`. Both park on `q_other`,
        // then succeed up to `safe_limit` (56 MiB) with `op_guard` preserved and zero deadlock.
        let ext = q_other
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let warm = q1
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        {
            let both = futures::future::try_join(
                warm.charge_eviction_miss_or_wait(50 * MIB, ADMITTED_PLANE_0),
                warm.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1),
            );
            tokio::pin!(both);
            assert!(matches!(poll!(&mut both), Poll::Pending));
            assert_eq!(q1.lock_counters().eviction_waiters, 2);
            drop(ext);
            both.await.unwrap();
        }
        assert_eq!(pool.reserved(), 56 * MIB);
        assert!(warm.is_charged(ADMITTED_PLANE_0 | ADMITTED_PLANE_1));
        drop(warm);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn eviction_miss_atomically_rechecks_and_guard_drop_causes_no_wakeup_churn() {
        use std::sync::atomic::AtomicUsize;
        use std::task::{Wake, Waker};

        struct CountingWake(AtomicUsize);
        impl Wake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 64 MiB pool -> ivf_ceiling = 48 MiB, op_guard = 8 MiB, safe_limit = 56 MiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q_ext = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q1 = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q2 = PartitionSearchMemory::for_pool(&pool).unwrap();

        // Part A: Cancelling/dropping `q2`'s waiter guard must NOT spuriously wake `q1`.
        let ext = q_ext
            .reserve_plan(PartitionLoadPlan::cold(36 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let h1 = q1
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        let h2 = q2
            .reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();

        let wakes = Arc::new(CountingWake(AtomicUsize::new(0)));
        let waker = Waker::from(Arc::clone(&wakes));
        let mut cx = Context::from_waker(&waker);
        {
            let wait_q1 = h1.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1);
            tokio::pin!(wait_q1);
            assert!(matches!(wait_q1.as_mut().poll(&mut cx), Poll::Pending));

            {
                let wait_q2 = h2.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1);
                tokio::pin!(wait_q2);
                assert!(matches!(poll!(&mut wait_q2), Poll::Pending));
                assert_eq!(q1.coordinator.lock_state().eviction_blocked_in_flight, 2);
                // Drop `wait_q2` (cancelling q2's waiter without freeing `h2`):
            }
            assert_eq!(q2.lock_counters().eviction_waiters, 0);
            assert_eq!(q1.coordinator.lock_state().eviction_blocked_in_flight, 1);
            assert_eq!(
                wakes.0.load(Ordering::SeqCst),
                0,
                "dropping an eviction waiter guard must not spuriously wake other waiters"
            );

            // Releasing `ext` wakes `wait_q1` once and allows it to upgrade cleanly.
            drop(ext);
            assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
            wait_q1.await.unwrap();
        }
        drop((h1, h2));
        assert_eq!(pool.reserved(), 0);

        // Part B: Concurrent release of the last external holder during
        // `charge_eviction_miss_or_wait` must never return a stale exhaustion error.
        for _ in 0..64 {
            let ext = q_ext
                .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
                .await
                .unwrap();
            let warm = q1
                .reserve_plan(PartitionLoadPlan::resident())
                .await
                .unwrap();
            let drop_task = tokio::spawn(async move {
                tokio::task::yield_now().await;
                drop(ext);
            });
            warm.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_WHOLE)
                .await
                .unwrap();
            drop_task.await.unwrap();
            drop(warm);
        }
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn pe_4gib_execution_pool_preserves_2gib_non_ivf_headroom() {
        // Exact 72 GiB PE execution pool size observed in MemoryMode::Enforce:
        // 4,323,825,974 bytes (~4.03 GiB). Headroom must reserve 2 GiB so
        // multiple concurrent 400 MiB FTS/BTree operators succeed even while
        // cold IVF searches saturate their ceiling.
        const PE_EXECUTION_POOL_BYTES: usize = 4_323_825_974;
        const FTS_ALLOC_BYTES: usize = 400_000_080;

        assert_eq!(headroom_for_limit(64 * MIB), 16 * MIB);
        assert_eq!(headroom_for_limit(128 * MIB), 32 * MIB);
        assert_eq!(headroom_for_limit(1024 * MIB), 256 * MIB);
        assert_eq!(headroom_for_limit(1536 * MIB), 512 * MIB);
        assert_eq!(op_guard_for_limit(1536 * MIB), 192 * MIB);
        assert_eq!(headroom_for_limit(2 * 1024 * MIB), 1024 * MIB);
        assert_eq!(op_guard_for_limit(2 * 1024 * MIB), 256 * MIB);
        assert_eq!(headroom_for_limit(3 * 1024 * MIB), 1536 * MIB);
        assert_eq!(headroom_for_limit(PE_EXECUTION_POOL_BYTES), 2 * 1024 * MIB);
        assert_eq!(headroom_for_limit(24 * 1024 * MIB), 2 * 1024 * MIB);

        let ceiling = ivf_ceiling_for_limit(PE_EXECUTION_POOL_BYTES);
        let fair: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(PE_EXECUTION_POOL_BYTES));
        let enforce = MockEnforceRequestPool::new(PE_EXECUTION_POOL_BYTES, 0);
        let enforce_pool: Arc<dyn MemoryPool> = enforce.clone();

        for pool in [&fair, &enforce_pool] {
            let mut ivf_holds = Vec::new();
            for _ in 0..8 {
                let q = PartitionSearchMemory::for_pool(pool).unwrap();
                while let Some(res) = q
                    .try_reserve_plan(PartitionLoadPlan::cold(64 * MIB, ADMITTED_WHOLE))
                    .unwrap()
                {
                    ivf_holds.push(res);
                }
            }
            assert!(
                pool.reserved() > ceiling - 64 * MIB && pool.reserved() <= ceiling,
                "pool {}: IVF reservations {} must saturate within 64 MiB of ceiling {}",
                pool.name(),
                pool.reserved(),
                ceiling
            );

            // Warm-to-cold eviction upgrades must also obey the shared
            // `ivf_ceiling` and never eat into the preserved 2 GiB FTS
            // headroom while cold IVF reservations are active.
            let mut warm_holds = Vec::new();
            for _ in 0..3 {
                let q_warm = PartitionSearchMemory::for_pool(pool).unwrap();
                let warm = q_warm
                    .reserve_plan(PartitionLoadPlan::resident())
                    .await
                    .unwrap();
                assert!(
                    warm.charge_eviction_miss(64 * MIB, ADMITTED_WHOLE).is_err(),
                    "pool {}: warm eviction upgrade must not exceed ivf_ceiling {}",
                    pool.name(),
                    ceiling
                );
                warm_holds.push(warm);
            }
            assert!(
                pool.reserved() <= ceiling,
                "pool {}: eviction upgrades must not push IVF usage {} above ceiling {}",
                pool.name(),
                pool.reserved(),
                ceiling
            );

            // Five concurrent 400 MB FTS operators must all fit inside the
            // preserved 2 GiB headroom without hitting Interactive memory
            // refused (Busy).
            let mut fts_holds = Vec::new();
            for i in 0..5 {
                let res = MemoryConsumer::new(format!("fts_mixed_{i}")).register(pool);
                res.try_grow(FTS_ALLOC_BYTES)
                    .expect("400 MB FTS allocation must fit in 2 GiB non-IVF headroom");
                fts_holds.push(res);
            }
            drop(fts_holds);
            drop(warm_holds);
            drop(ivf_holds);
        }
        assert_eq!(fair.reserved(), 0);
        assert_eq!(*enforce.used.lock().unwrap(), 0);

        // Eviction upgrades must also obey global FIFO ordering behind another
        // search's queued reservation rather than jumping ahead when capacity
        // is freed.
        let fifo_pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let q_hold = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let q_wait = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let q_evict = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let holder = q_hold
            .reserve_plan(PartitionLoadPlan::cold(40 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let queued_cold = q_wait.reserve_plan(PartitionLoadPlan::cold(16 * MIB, ADMITTED_WHOLE));
        tokio::pin!(queued_cold);
        assert!(matches!(poll!(&mut queued_cold), Poll::Pending));
        let warm = q_evict
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        // Even though 40 + 4 = 44 MiB <= 48 MiB ivf_ceiling, q_evict cannot
        // jump ahead of q_wait's front FIFO ticket.
        assert!(
            warm.charge_eviction_miss(4 * MIB, ADMITTED_PLANE_0)
                .is_err()
        );
        {
            let queued_evict = warm.charge_eviction_miss_or_wait(4 * MIB, ADMITTED_PLANE_0);
            tokio::pin!(queued_evict);
            assert!(matches!(poll!(&mut queued_evict), Poll::Pending));
            drop(holder);
            // q_wait owns the front ticket, so q_evict stays parked until q_wait runs.
            assert!(matches!(poll!(&mut queued_evict), Poll::Pending));
            let cold_admitted = queued_cold.await.unwrap();
            queued_evict.await.unwrap();
            assert_eq!(fifo_pool.reserved(), 20 * MIB);
            drop(cold_admitted);
        }
        drop(warm);
        assert_eq!(fifo_pool.reserved(), 0);

        // Reverse-wakeup FIFO regression: A holds 36 MiB, B holds 12 MiB and
        // queues a 16 MiB upgrade, then warm C (holding 0 MiB) queues a 4 MiB
        // upgrade. After A releases, polling C BEFORE B must keep C parked
        // (even though B is still eviction-blocked so `unblocked_other_in_flight == 0`
        // and `global_in_flight == 1`), so both upgrades succeed at 32 MiB.
        let q_a = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let q_b = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let q_c = PartitionSearchMemory::for_pool(&fifo_pool).unwrap();
        let hold_a = q_a
            .reserve_plan(PartitionLoadPlan::cold(36 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let hold_b = q_b
            .reserve_plan(PartitionLoadPlan::cold(12 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        let warm_c = q_c
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        {
            let up_b = hold_b.charge_eviction_miss_or_wait(16 * MIB, ADMITTED_PLANE_1);
            let up_c = warm_c.charge_eviction_miss_or_wait(4 * MIB, ADMITTED_PLANE_0);
            tokio::pin!(up_b);
            tokio::pin!(up_c);
            assert!(matches!(poll!(&mut up_b), Poll::Pending));
            assert!(matches!(poll!(&mut up_c), Poll::Pending));

            // Release A, then deterministically poll C BEFORE B.
            drop(hold_a);
            assert!(
                matches!(poll!(&mut up_c), Poll::Pending),
                "zero-holding waiter C must remain queued behind front waiter B on reverse wakeup"
            );
            up_b.await.unwrap();
            up_c.await.unwrap();
            assert_eq!(fifo_pool.reserved(), 32 * MIB);
        }
        drop((hold_b, warm_c));
        assert_eq!(fifo_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn peak_recording_wrappers_share_coordinator_over_session_pool() {
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        const MIB: usize = 1024 * 1024;
        let session_pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(64 * MIB));
        let session_rt = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&session_pool))
            .build_arc()
            .unwrap();

        // Mirror `track_execution_memory`: clone the session `RuntimeEnv` and
        // wrap each execution's pool in a distinct `PeakRecordingPool`.
        let mut exec1_rt = RuntimeEnv::clone(&session_rt);
        exec1_rt.memory_pool = Arc::new(PeakRecordingPool::new(Arc::clone(&exec1_rt.memory_pool)));

        // Mirror DataFusion `SET datafusion.runtime.metadata_cache_limit = ...`,
        // which rebuilds `RuntimeEnv` via `from_runtime_env`, creating a fresh
        // `CacheManager` while retaining the shared `memory_pool` and
        // `object_store_registry`.
        let rebuilt_rt = RuntimeEnvBuilder::from_runtime_env(&session_rt)
            .with_metadata_cache_limit(128 * MIB)
            .build_arc()
            .unwrap();
        assert!(!Arc::ptr_eq(
            &session_rt.cache_manager,
            &rebuilt_rt.cache_manager
        ));
        assert!(Arc::ptr_eq(
            &session_rt.memory_pool,
            &rebuilt_rt.memory_pool
        ));
        let mut exec2_rt = RuntimeEnv::clone(&rebuilt_rt);
        exec2_rt.memory_pool = Arc::new(PeakRecordingPool::new(Arc::clone(&exec2_rt.memory_pool)));
        assert!(!Arc::ptr_eq(&exec1_rt.memory_pool, &exec2_rt.memory_pool));

        // An independent runtime with its own pool of the same size gets an
        // independent coordinator.
        let other_rt = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(FairSpillPool::new(64 * MIB)))
            .build_arc()
            .unwrap();
        let mut other_exec_rt = RuntimeEnv::clone(&other_rt);
        other_exec_rt.memory_pool = Arc::new(PeakRecordingPool::new(Arc::clone(
            &other_exec_rt.memory_pool,
        )));

        let q1 = PartitionSearchMemory::for_runtime(&exec1_rt).unwrap();
        let q2 = PartitionSearchMemory::for_runtime(&exec2_rt).unwrap();
        let q_unwrapped = PartitionSearchMemory::for_runtime(&session_rt).unwrap();
        let q_other = PartitionSearchMemory::for_runtime(&other_exec_rt).unwrap();
        assert!(Arc::ptr_eq(&q1.coordinator, &q2.coordinator));
        assert!(Arc::ptr_eq(&q1.coordinator, &q_unwrapped.coordinator));
        assert!(!Arc::ptr_eq(&q1.coordinator, &q_other.coordinator));

        // Execution 1 holds 44 MiB on the 64 MiB session pool (safe_limit = 56 MiB).
        let r1 = q1
            .reserve_plan(PartitionLoadPlan::cold(44 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();

        // Execution 2 (after `metadata_cache_limit` runtime rebuild) requests
        // 16 MiB (44 + 16 = 60 > 56). Because both wrappers share one
        // coordinator, execution 2 must wait rather than fail with
        // ResourcesExhausted, then proceed once execution 1 releases.
        let mut waiter = tokio::spawn(async move {
            q2.reserve_plan(PartitionLoadPlan::cold(16 * MIB, ADMITTED_WHOLE))
                .await
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        assert!(
            !waiter.is_finished(),
            "second execution must wait on shared coordinator while first holds 44 MiB"
        );
        drop(r1);
        let r2 = tokio::time::timeout(std::time::Duration::from_secs(2), &mut waiter)
            .await
            .expect("second execution must wake after release")
            .unwrap()
            .expect("second execution must succeed instead of failing with ResourcesExhausted");
        assert_eq!(session_pool.reserved(), 16 * MIB);
        drop(r2);
        assert_eq!(session_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn small_request_bypasses_blocked_large_front_waiter_in_idle_slack() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(128 * MIB));
        // 128 MiB pool -> headroom = 32 MiB, ivf_ceiling = 96 MiB.
        let q_hold = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_big = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_peer = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_small = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_warm = PartitionSearchMemory::for_pool(&pool).unwrap();

        let hold = q_hold
            .reserve_plan(PartitionLoadPlan::cold(80 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();

        // 32 MiB front waiter cannot fit (80 + 32 = 112 > 96 MiB).
        let big_wait = q_big.reserve_plan(PartitionLoadPlan::cold(32 * MIB, ADMITTED_WHOLE));
        tokio::pin!(big_wait);
        assert!(matches!(poll!(&mut big_wait), Poll::Pending));

        // Peer-sized request (8 MiB > 32 MiB / 8 = 4 MiB) still obeys strict FIFO.
        assert!(
            q_peer
                .try_reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none()
        );

        // Small cold request (4 MiB <= 32 MiB / 8) fits in idle slack below ivf_ceiling.
        let small_cold = q_small
            .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
            .unwrap()
            .expect("small request must bypass blocked large front waiter into idle slack");
        assert_eq!(pool.reserved(), 84 * MIB);

        // Small eviction upgrade (2 MiB <= 4 MiB) also fits in idle slack below ivf_ceiling.
        let warm = q_warm
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        warm.charge_eviction_miss(2 * MIB, ADMITTED_PLANE_0).expect(
            "small eviction upgrade must bypass blocked large front waiter into idle slack",
        );
        assert_eq!(pool.reserved(), 86 * MIB);

        // Once hold drops, q_big CAN fit (6 + 32 = 38 <= 96 MiB), so even a
        // 1 MiB request must NOT bypass q_big's front ticket.
        drop(hold);
        assert!(
            q_small
                .try_reserve_plan(PartitionLoadPlan::cold(MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none(),
            "small bypass must disable immediately once the front waiter can fit"
        );

        let big_res = big_wait.await.unwrap();
        assert_eq!(pool.reserved(), 38 * MIB);
        drop((small_cold, warm, big_res));
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn small_bypass_enforces_byte_and_count_anti_starvation_caps() {
        // 1. Byte cap: cumulative bypassed bytes per front waiter <= front_bytes.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(128 * MIB));
        let q_hold = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_big = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_small = PartitionSearchMemory::for_pool(&pool).unwrap();

        let hold = q_hold
            .reserve_plan(PartitionLoadPlan::cold(80 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let big_wait = q_big.reserve_plan(PartitionLoadPlan::cold(32 * MIB, ADMITTED_WHOLE));
        tokio::pin!(big_wait);
        assert!(matches!(poll!(&mut big_wait), Poll::Pending));

        for i in 0..8 {
            let r = q_small
                .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .unwrap_or_else(|| panic!("small bypass {i} within front_bytes cap must admit"));
            drop(r);
        }
        assert!(
            q_small
                .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none(),
            "small bypass must pause once cumulative bypass_bytes reaches front_bytes"
        );
        drop(hold);
        drop(big_wait.await.unwrap());
        assert_eq!(pool.reserved(), 0);

        // 2. Count cap: at most MAX_SMALL_BYPASS_COUNT tiny requests per front waiter.
        let hold2 = q_hold
            .reserve_plan(PartitionLoadPlan::cold(80 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let big_wait2 = q_big.reserve_plan(PartitionLoadPlan::cold(32 * MIB, ADMITTED_WHOLE));
        tokio::pin!(big_wait2);
        assert!(matches!(poll!(&mut big_wait2), Poll::Pending));

        for i in 0..MAX_SMALL_BYPASS_COUNT {
            let r = q_small
                .try_reserve_plan(PartitionLoadPlan::cold(64 * 1024, ADMITTED_WHOLE))
                .unwrap()
                .unwrap_or_else(|| panic!("tiny bypass {i} within count cap must admit"));
            drop(r);
        }
        assert!(
            q_small
                .try_reserve_plan(PartitionLoadPlan::cold(64 * 1024, ADMITTED_WHOLE))
                .unwrap()
                .is_none(),
            "small bypass must pause once bypass_count reaches MAX_SMALL_BYPASS_COUNT"
        );
        drop(hold2);
        drop(big_wait2.await.unwrap());
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn small_bypass_respects_oversized_front_and_enforce_ceiling() {
        // 1. Branch B oversized front waiter (> ivf_ceiling) must NEVER be bypassed.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(128 * MIB));
        let q_hold = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_huge = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_small = PartitionSearchMemory::for_pool(&pool).unwrap();

        let hold = q_hold
            .reserve_plan(PartitionLoadPlan::cold(16 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let huge_wait = q_huge.reserve_plan(PartitionLoadPlan::cold(120 * MIB, ADMITTED_WHOLE));
        tokio::pin!(huge_wait);
        assert!(matches!(poll!(&mut huge_wait), Poll::Pending));
        assert!(
            q_small
                .try_reserve_plan(PartitionLoadPlan::cold(MIB, ADMITTED_WHOLE))
                .unwrap()
                .is_none(),
            "small request must never bypass a Branch B oversized front waiter"
        );
        drop(hold);
        drop(huge_wait.await.unwrap());
        assert_eq!(pool.reserved(), 0);

        // 1b. Oversized eviction waiter (already_charged + extra_bytes > ivf_ceiling
        // even when extra_bytes <= ivf_ceiling) must NEVER be bypassed, including
        // after external holders release and before the waiter wakes.
        let q_upg = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_ext = PartitionSearchMemory::for_pool(&pool).unwrap();
        let upg_hold = q_upg
            .reserve_plan(PartitionLoadPlan::cold(80 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        let ext_hold = q_ext
            .reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        {
            let upg_wait = upg_hold.charge_eviction_miss_or_wait(32 * MIB, ADMITTED_PLANE_1);
            tokio::pin!(upg_wait);
            assert!(matches!(poll!(&mut upg_wait), Poll::Pending));
            assert!(
                q_small
                    .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                    .unwrap()
                    .is_none(),
                "small request must not bypass an oversized eviction waiter while external holder is active"
            );
            drop(ext_hold);
            assert!(
                q_small
                    .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                    .unwrap()
                    .is_none(),
                "small request must not steal exclusive slot from an oversized eviction waiter after release"
            );
            upg_wait.await.unwrap();
            assert_eq!(pool.reserved(), 112 * MIB);
        }
        drop(upg_hold);
        assert_eq!(pool.reserved(), 0);

        // 1c. Concurrent dual-plane upgrades on the same warm reservation:
        // external holders hold 80 + 4 MiB; warm reservation queues 32 MiB and
        // 80 MiB upgrades. Releasing the 80 MiB holder lets the 32 MiB upgrade
        // succeed, turning the queued 80 MiB upgrade into a 112 MiB oversized
        // request. Releasing the 4 MiB holder must still block a 4 MiB small
        // bypass before the second upgrade wakes.
        let q_ext_a = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_ext_b = PartitionSearchMemory::for_pool(&pool).unwrap();
        let q_dual = PartitionSearchMemory::for_pool(&pool).unwrap();
        let ext_a = q_ext_a
            .reserve_plan(PartitionLoadPlan::cold(80 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let ext_b = q_ext_b
            .reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let warm_dual = q_dual
            .reserve_plan(PartitionLoadPlan::resident())
            .await
            .unwrap();
        {
            let upg_p0 = warm_dual.charge_eviction_miss_or_wait(32 * MIB, ADMITTED_PLANE_0);
            let upg_p1 = warm_dual.charge_eviction_miss_or_wait(80 * MIB, ADMITTED_PLANE_1);
            tokio::pin!(upg_p0);
            tokio::pin!(upg_p1);
            assert!(matches!(poll!(&mut upg_p0), Poll::Pending));
            assert!(matches!(poll!(&mut upg_p1), Poll::Pending));

            drop(ext_a);
            upg_p0.await.unwrap();
            assert_eq!(pool.reserved(), 36 * MIB);
            assert!(matches!(poll!(&mut upg_p1), Poll::Pending));

            drop(ext_b);
            assert!(
                q_small
                    .try_reserve_plan(PartitionLoadPlan::cold(4 * MIB, ADMITTED_WHOLE))
                    .unwrap()
                    .is_none(),
                "small request must not bypass a queued sibling plane upgrade escalated to oversized"
            );
            upg_p1.await.unwrap();
            assert_eq!(pool.reserved(), 112 * MIB);
        }
        drop(warm_dual);
        assert_eq!(pool.reserved(), 0);

        // 2. Under enforcing pool, small eviction bypass on the sole in-flight
        // reservation must still enforce `ivf_ceiling` (never dipping into `safe_limit`).
        let enforce = MockEnforceRequestPool::new(128 * MIB, 0);
        let enforce_pool: Arc<dyn MemoryPool> = enforce.clone();
        let q_sole = PartitionSearchMemory::for_pool(&enforce_pool).unwrap();
        let q_wait = PartitionSearchMemory::for_pool(&enforce_pool).unwrap();

        let sole = q_sole
            .reserve_plan(PartitionLoadPlan::cold(95 * MIB, ADMITTED_PLANE_0))
            .await
            .unwrap();
        let wait_big = q_wait.reserve_plan(PartitionLoadPlan::cold(32 * MIB, ADMITTED_WHOLE));
        tokio::pin!(wait_big);
        assert!(matches!(poll!(&mut wait_big), Poll::Pending));

        // 95 + 2 = 97 MiB > 96 MiB ivf_ceiling (even though 97 <= 112 MiB safe_limit).
        assert!(
            sole.charge_eviction_miss(2 * MIB, ADMITTED_PLANE_1)
                .is_err(),
            "small bypass eviction upgrade must never exceed ivf_ceiling into safe_limit"
        );
        // 95 + 1 = 96 MiB <= 96 MiB ivf_ceiling -> succeeds cleanly.
        sole.charge_eviction_miss(MIB, ADMITTED_PLANE_1)
            .expect("small bypass eviction upgrade within ivf_ceiling must succeed");
        assert_eq!(enforce_pool.reserved(), 96 * MIB);

        drop(sole);
        drop(wait_big.await.unwrap());
        assert_eq!(*enforce.used.lock().unwrap(), 0);
        assert_eq!(enforce_pool.reserved(), 96 * MIB);
    }
}
