// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Single-consumer DataFusion `MemoryPool` broker, default pool sizing,
//! pool-derived shuffler batch sizing, and leased range-chunked streaming
//! shared across vector IVF index build stages.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use arrow_schema::Schema;
use datafusion_common::DataFusionError;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use futures::stream::{self, TryStreamExt};
use futures::task::AtomicWaker;
use lance_core::{Error, Result};
use lance_encoding::decoder::FilterExpression;
use lance_file::reader::FileReader;
use lance_index_core::resources::BuildMemoryPool;
use lance_io::{
    ReadBatchParams,
    stream::{RecordBatchStream, RecordBatchStreamAdapter},
};

use super::{default_shuffle_batch_bytes_for_limit, shuffle_read_batch_rows_and_readahead};

/// Upper cap for pool-derived `TwoFileShuffler` batch accumulation (`256 MiB`).
///
/// 2× the legacy 128 MiB default cuts multi-batch shuffle read ranges in half
/// on ample-memory hosts while keeping synchronous flush durations short enough
/// to overlap with async S3 vector scanning and multi-threaded transforms.
#[doc(hidden)]
pub const MAX_POOL_SHUFFLE_BATCH_BYTES: usize = 256 * 1024 * 1024;
/// Default per-build pool size when neither cgroup nor host memory is known (`512 MiB`).
const DEFAULT_UNKNOWN_BUILD_MEMORY_POOL_BYTES: usize = 512 * 1024 * 1024;
/// Minimum default per-build pool size under constrained cgroups (`16 MiB`).
const MIN_CONSTRAINED_BUILD_MEMORY_POOL_BYTES: usize = 16 * 1024 * 1024;
/// Maximum default per-build pool size under constrained cgroups (`512 MiB`).
const MAX_CONSTRAINED_BUILD_MEMORY_POOL_BYTES: usize = 512 * 1024 * 1024;
/// Upper target for a single leased physical range-chunk read (`128 MiB` uncapped).
const MAX_UNCAPPED_BOUNDED_READ_CHUNK_BYTES: usize = 128 * 1024 * 1024;
/// Upper target for a single leased physical range-chunk read under constrained memory (`16 MiB`).
const MAX_CONSTRAINED_BOUNDED_READ_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Process-wide reactive `try_grow -> Err` spill counters for observability and
/// acceptance testing. Counters are monotonically increasing atomics.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct VectorMemoryPoolSpillMetrics {
    pub shuffler_try_grow_err_flushes: AtomicU64,
    pub offsets_try_grow_err_fallbacks: AtomicU64,
    pub window_split_events: AtomicU64,
    pub fresh_stream_fallbacks: AtomicU64,
    pub merge_stream_fallbacks: AtomicU64,
    pub static_oversized_stream_routes: AtomicU64,
    pub pq_transposer_try_grow_err_flushes: AtomicU64,
    pub pq_untransposer_try_grow_err_flushes: AtomicU64,
    pub pq_untransposer_try_grow_err_shrinks: AtomicU64,
    pub rq_writer_try_grow_err_flushes: AtomicU64,
    pub shuffle_read_ranges_issued: AtomicU64,
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorMemoryPoolSpillMetricsSnapshot {
    pub shuffler_try_grow_err_flushes: u64,
    pub offsets_try_grow_err_fallbacks: u64,
    pub window_split_events: u64,
    pub fresh_stream_fallbacks: u64,
    pub merge_stream_fallbacks: u64,
    pub static_oversized_stream_routes: u64,
    pub pq_transposer_try_grow_err_flushes: u64,
    pub pq_untransposer_try_grow_err_flushes: u64,
    pub pq_untransposer_try_grow_err_shrinks: u64,
    pub rq_writer_try_grow_err_flushes: u64,
    pub shuffle_read_ranges_issued: u64,
}

impl VectorMemoryPoolSpillMetrics {
    pub fn global() -> &'static Self {
        &VECTOR_MEMORY_POOL_SPILL_METRICS
    }

    pub fn snapshot(&self) -> VectorMemoryPoolSpillMetricsSnapshot {
        VectorMemoryPoolSpillMetricsSnapshot {
            shuffler_try_grow_err_flushes: self
                .shuffler_try_grow_err_flushes
                .load(Ordering::Relaxed),
            offsets_try_grow_err_fallbacks: self
                .offsets_try_grow_err_fallbacks
                .load(Ordering::Relaxed),
            window_split_events: self.window_split_events.load(Ordering::Relaxed),
            fresh_stream_fallbacks: self.fresh_stream_fallbacks.load(Ordering::Relaxed),
            merge_stream_fallbacks: self.merge_stream_fallbacks.load(Ordering::Relaxed),
            static_oversized_stream_routes: self
                .static_oversized_stream_routes
                .load(Ordering::Relaxed),
            pq_transposer_try_grow_err_flushes: self
                .pq_transposer_try_grow_err_flushes
                .load(Ordering::Relaxed),
            pq_untransposer_try_grow_err_flushes: self
                .pq_untransposer_try_grow_err_flushes
                .load(Ordering::Relaxed),
            pq_untransposer_try_grow_err_shrinks: self
                .pq_untransposer_try_grow_err_shrinks
                .load(Ordering::Relaxed),
            rq_writer_try_grow_err_flushes: self
                .rq_writer_try_grow_err_flushes
                .load(Ordering::Relaxed),
            shuffle_read_ranges_issued: self.shuffle_read_ranges_issued.load(Ordering::Relaxed),
        }
    }
}

static VECTOR_MEMORY_POOL_SPILL_METRICS: VectorMemoryPoolSpillMetrics =
    VectorMemoryPoolSpillMetrics {
        shuffler_try_grow_err_flushes: AtomicU64::new(0),
        offsets_try_grow_err_fallbacks: AtomicU64::new(0),
        window_split_events: AtomicU64::new(0),
        fresh_stream_fallbacks: AtomicU64::new(0),
        merge_stream_fallbacks: AtomicU64::new(0),
        static_oversized_stream_routes: AtomicU64::new(0),
        pq_transposer_try_grow_err_flushes: AtomicU64::new(0),
        pq_untransposer_try_grow_err_flushes: AtomicU64::new(0),
        pq_untransposer_try_grow_err_shrinks: AtomicU64::new(0),
        rq_writer_try_grow_err_flushes: AtomicU64::new(0),
        shuffle_read_ranges_issued: AtomicU64::new(0),
    };

#[doc(hidden)]
pub fn vector_memory_pool_spill_metrics() -> &'static VectorMemoryPoolSpillMetrics {
    &VECTOR_MEMORY_POOL_SPILL_METRICS
}

#[doc(hidden)]
pub fn parse_meminfo_total_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let mut parts = rest.split_whitespace();
            return match (parts.next(), parts.next()) {
                (Some(num), Some("kB")) => num.parse::<u64>().ok()?.checked_mul(1024),
                _ => None,
            };
        }
    }
    None
}

fn host_memory_total_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_meminfo_total_bytes(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Tightest finite memory ceiling from cgroup and host memory values.
#[doc(hidden)]
pub fn effective_memory_limit_bytes_from(
    cgroup_limit: Option<u64>,
    host_total: Option<u64>,
) -> Option<u64> {
    match (cgroup_limit, host_total) {
        (Some(cg), Some(host)) => Some(cg.min(host)),
        (Some(cg), None) => Some(cg),
        (None, Some(host)) => Some(host),
        (None, None) => None,
    }
}

/// Tightest finite memory ceiling for this process: the cgroup limit when set,
/// bounded by (or falling back to) Linux host `MemTotal` when uncapped.
#[doc(hidden)]
pub fn effective_memory_limit_bytes() -> Option<u64> {
    effective_memory_limit_bytes_from(
        lance_core::memory::cgroup_memory_limit_bytes(),
        host_memory_total_bytes(),
    )
}

/// Default per-build memory pool budget derived from the effective memory ceiling.
#[doc(hidden)]
pub fn default_vector_build_memory_pool_bytes(effective_limit: Option<u64>) -> usize {
    match effective_limit {
        Some(limit)
            if lance_core::memory::constrained_cgroup_limit_bytes(Some(limit)).is_some() =>
        {
            (limit / 4).clamp(
                MIN_CONSTRAINED_BUILD_MEMORY_POOL_BYTES as u64,
                MAX_CONSTRAINED_BUILD_MEMORY_POOL_BYTES as u64,
            ) as usize
        }
        Some(limit) => usize::try_from((limit / 4).max(1)).unwrap_or(usize::MAX),
        None => DEFAULT_UNKNOWN_BUILD_MEMORY_POOL_BYTES,
    }
}

/// Construct the default aggregate-enforcing per-build memory pool.
///
/// Uses [`BuildMemoryPool`] (serializing aggregate `used + additional <= limit`
/// checks around `FairSpillPool`) so dynamic consumers cannot exceed the pool's
/// aggregate budget. Callers that share an external pool across multiple
/// consumers should likewise use an aggregate-enforcing pool such as
/// [`BuildMemoryPool`] rather than a bare `FairSpillPool`.
#[doc(hidden)]
pub fn build_memory_pool_with_limit(limit_bytes: usize) -> Arc<dyn MemoryPool> {
    Arc::new(BuildMemoryPool::new(limit_bytes))
}

#[doc(hidden)]
pub fn default_vector_build_memory_pool(effective_limit: Option<u64>) -> Arc<dyn MemoryPool> {
    let bytes = default_vector_build_memory_pool_bytes(effective_limit);
    build_memory_pool_with_limit(bytes)
}

/// Derive `TwoFileShuffler` batch accumulation target from the active `MemoryPool`.
///
/// For finite pools, targets `(limit / 2).clamp(1, 256 MiB)` so ample-memory
/// hosts double the legacy 128 MiB batch target (halving multi-batch read
/// requests without introducing multi-second synchronous flush stalls against
/// async object-store scans) and small/constrained pools shrink linearly down
/// to `limit / 2`.
#[doc(hidden)]
pub fn pool_shuffle_batch_bytes(pool: &dyn MemoryPool, memory_limit: Option<u64>) -> usize {
    match pool.memory_limit() {
        MemoryLimit::Finite(limit) => (limit / 2).clamp(1, MAX_POOL_SHUFFLE_BATCH_BYTES),
        MemoryLimit::Infinite | MemoryLimit::Unknown => {
            default_shuffle_batch_bytes_for_limit(memory_limit)
        }
    }
}

/// Resolve soft `TwoFileShuffler` batch target honoring explicit overrides
/// (`with_batch_size_bytes` / `LANCE_SHUFFLE_BATCH_BYTES`) while falling back to
/// `pool_shuffle_batch_bytes` when absent, `0`, or invalid.
#[doc(hidden)]
pub fn resolve_shuffle_batch_bytes(
    pool: &dyn MemoryPool,
    memory_limit: Option<u64>,
    env_override: Option<&str>,
    explicit_override: Option<usize>,
) -> usize {
    let pool_target = pool_shuffle_batch_bytes(pool, memory_limit);
    if let Some(explicit) = explicit_override {
        return explicit.max(1);
    }
    match env_override.and_then(|s| s.parse::<usize>().ok()) {
        Some(0) => {
            log::warn!(
                "LANCE_SHUFFLE_BATCH_BYTES is 0, using pool-derived target of {}",
                pool_target
            );
            pool_target
        }
        Some(bytes) => bytes,
        None => pool_target,
    }
}

/// Return the tighter of two optional finite byte ceilings.
#[doc(hidden)]
pub fn min_some_u64(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Extract finite pool limit as `Option<u64>`.
#[doc(hidden)]
pub fn finite_pool_limit_u64(pool: &dyn MemoryPool) -> Option<u64> {
    match pool.memory_limit() {
        MemoryLimit::Finite(limit) => u64::try_from(limit).ok(),
        MemoryLimit::Infinite | MemoryLimit::Unknown => None,
    }
}

struct BrokerState {
    reservation: MemoryReservation,
    unbacked_bytes: usize,
}

/// Single spillable DataFusion `MemoryConsumer` shared by all concurrent work
/// inside one active IVF build stage (`"TwoFileShuffler"`, `"IvfShuffler"`, or
/// `"IvfPartitionBuild"`).
///
/// Registering a single consumer prevents `FairSpillPool` from fragmenting the
/// pool `1/N` across concurrent partitions or streaming writers, while issuing
/// RAII [`MemoryPoolLease`] guards that strictly use `try_grow` (never
/// infallible `grow`) and wake waiters upon shrink/drop.
#[doc(hidden)]
pub struct MemoryPoolBroker {
    pool: Arc<dyn MemoryPool>,
    state: Mutex<BrokerState>,
    waker: AtomicWaker,
}

impl std::fmt::Debug for MemoryPoolBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryPoolBroker")
            .field("reserved", &self.reserved_bytes())
            .field("unbacked_bytes", &self.unbacked_bytes())
            .finish()
    }
}

impl MemoryPoolBroker {
    pub fn new(pool: Arc<dyn MemoryPool>, consumer_name: impl Into<String>) -> Arc<Self> {
        let reservation = MemoryConsumer::new(consumer_name)
            .with_can_spill(true)
            .register(&pool);
        Arc::new(Self {
            pool,
            state: Mutex::new(BrokerState {
                reservation,
                unbacked_bytes: 0,
            }),
            waker: AtomicWaker::new(),
        })
    }

    pub fn pool(&self) -> &Arc<dyn MemoryPool> {
        &self.pool
    }

    pub fn register_waker(&self, waker: &std::task::Waker) {
        self.waker.register(waker);
    }

    pub fn wake(&self) {
        self.waker.wake();
    }

    pub fn reserved_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reservation
            .size()
    }

    pub fn unbacked_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unbacked_bytes
    }

    /// Best-effort hint of remaining free bytes in a finite pool.
    pub fn available_budget_hint(&self) -> Option<usize> {
        match self.pool.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit.saturating_sub(self.pool.reserved())),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        }
    }

    pub fn finite_limit(&self) -> Option<usize> {
        match self.pool.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        }
    }

    /// Create an empty (0-byte) RAII lease bound to this broker.
    pub fn empty_lease(self: &Arc<Self>) -> MemoryPoolLease {
        MemoryPoolLease {
            broker: Arc::clone(self),
            reserved_bytes: 0,
            unbacked_bytes: 0,
        }
    }

    /// Try to acquire `bytes` via `try_grow`. Never calls infallible `grow()`.
    pub fn try_acquire(self: &Arc<Self>, bytes: usize) -> Result<MemoryPoolLease> {
        let mut lease = self.empty_lease();
        if bytes > 0 {
            lease.try_grow(bytes)?;
        }
        Ok(lease)
    }

    /// Acquire `bytes` via `try_grow`, recording any unbacked shortfall into
    /// `unbacked_bytes` debt (never calling infallible `grow()`).
    pub fn acquire_or_record_debt(self: &Arc<Self>, bytes: usize) -> MemoryPoolLease {
        let mut lease = self.empty_lease();
        if bytes > 0 {
            lease.reconcile(bytes);
        }
        lease
    }

    fn try_grow_inner(&self, state: &mut BrokerState, additional: usize) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        // Defense-in-depth aggregate guard even if a caller injects a bare
        // `FairSpillPool`: refuse to exceed the finite pool ceiling.
        if let MemoryLimit::Finite(limit) = self.pool.memory_limit() {
            let used = self.pool.reserved();
            let avail = limit.saturating_sub(used);
            if additional > avail {
                return Err(resources_exhausted(format!(
                    "IVF memory broker '{}': requested_bytes={additional}, budget_bytes={limit}, available_bytes={avail}",
                    state.reservation.consumer().name()
                )));
            }
        }
        state
            .reservation
            .try_grow(additional)
            .map_err(|err| Error::External {
                source: Box::new(err),
            })
    }
}

/// RAII memory reservation slice drawn from a [`MemoryPoolBroker`].
///
/// Dropping the lease immediately releases its reserved bytes back to the
/// broker's `MemoryReservation`, pays down any recorded `unbacked_bytes` debt,
/// and wakes waiting admissions.
#[doc(hidden)]
pub struct MemoryPoolLease {
    broker: Arc<MemoryPoolBroker>,
    reserved_bytes: usize,
    unbacked_bytes: usize,
}

impl std::fmt::Debug for MemoryPoolLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryPoolLease")
            .field("reserved_bytes", &self.reserved_bytes)
            .field("unbacked_bytes", &self.unbacked_bytes)
            .finish()
    }
}

impl MemoryPoolLease {
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.reserved_bytes.saturating_add(self.unbacked_bytes)
    }

    pub fn broker(&self) -> &Arc<MemoryPoolBroker> {
        &self.broker
    }

    /// Split `bytes` of already-reserved capacity from `self` into a sibling
    /// lease on the same broker without releasing back to the pool.
    pub fn split(&mut self, bytes: usize) -> Self {
        let take = bytes.min(self.reserved_bytes);
        self.reserved_bytes -= take;
        Self {
            broker: Arc::clone(&self.broker),
            reserved_bytes: take,
            unbacked_bytes: 0,
        }
    }

    /// Grow this lease by `additional` bytes using `try_grow`. On error, the
    /// lease is unchanged.
    pub fn try_grow(&mut self, additional: usize) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        let mut state = self.broker.state.lock().unwrap_or_else(|e| e.into_inner());
        self.broker.try_grow_inner(&mut state, additional)?;
        self.reserved_bytes = self.reserved_bytes.saturating_add(additional);
        Ok(())
    }

    /// Shrink this lease by `bytes`, paying down `unbacked_bytes` debt first.
    pub fn shrink(&mut self, mut bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut should_wake = false;
        {
            let mut state = self.broker.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.unbacked_bytes > 0 {
                let pay_debt = bytes.min(self.unbacked_bytes);
                self.unbacked_bytes -= pay_debt;
                state.unbacked_bytes = state.unbacked_bytes.saturating_sub(pay_debt);
                bytes -= pay_debt;
                should_wake = true;
            }
            if bytes > 0 && self.reserved_bytes > 0 {
                let release = bytes.min(self.reserved_bytes);
                self.reserved_bytes -= release;
                state.reservation.shrink(release);
                should_wake = true;
            }
        }
        if should_wake {
            self.broker.wake();
        }
    }

    /// Release all reserved and unbacked bytes held by this lease.
    pub fn free(&mut self) {
        let total = self.total_bytes();
        self.shrink(total);
    }

    /// Reconcile this lease to `actual_bytes`.
    ///
    /// Never calls infallible `grow()`: upward reconciliation tries `try_grow`
    /// (taking any partial headroom available) and records any shortfall in
    /// broker-wide `unbacked_bytes` debt until freed.
    pub fn reconcile(&mut self, actual_bytes: usize) {
        let current = self.total_bytes();
        match actual_bytes.cmp(&current) {
            std::cmp::Ordering::Less => self.shrink(current - actual_bytes),
            std::cmp::Ordering::Greater => {
                let mut extra = actual_bytes - current;
                let mut state = self.broker.state.lock().unwrap_or_else(|e| e.into_inner());
                if self.broker.try_grow_inner(&mut state, extra).is_ok() {
                    self.reserved_bytes = self.reserved_bytes.saturating_add(extra);
                    extra = 0;
                } else if let Some(avail) = match self.broker.pool.memory_limit() {
                    MemoryLimit::Finite(limit) => {
                        Some(limit.saturating_sub(self.broker.pool.reserved()).min(extra))
                    }
                    MemoryLimit::Infinite | MemoryLimit::Unknown => None,
                } && avail > 0
                    && self.broker.try_grow_inner(&mut state, avail).is_ok()
                {
                    self.reserved_bytes = self.reserved_bytes.saturating_add(avail);
                    extra = extra.saturating_sub(avail);
                }
                if extra > 0 {
                    self.unbacked_bytes = self.unbacked_bytes.saturating_add(extra);
                    state.unbacked_bytes = state.unbacked_bytes.saturating_add(extra);
                }
            }
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Grow or shrink this lease to `target_bytes` strictly via `try_grow`/`shrink`.
    /// Fails with `ResourcesExhausted` without mutating the lease if growing fails.
    pub fn try_resize(&mut self, target_bytes: usize) -> Result<()> {
        let current = self.total_bytes();
        match target_bytes.cmp(&current) {
            std::cmp::Ordering::Less => {
                self.shrink(current - target_bytes);
                Ok(())
            }
            std::cmp::Ordering::Greater => self.try_grow(target_bytes - current),
            std::cmp::Ordering::Equal => Ok(()),
        }
    }
}

impl Drop for MemoryPoolLease {
    fn drop(&mut self) {
        self.free();
    }
}

/// Construct a DataFusion `ResourcesExhausted` error wrapped in `lance_core::Error::External`.
#[doc(hidden)]
pub fn resources_exhausted(msg: impl Into<String>) -> Error {
    Error::External {
        source: Box::new(DataFusionError::ResourcesExhausted(msg.into())),
    }
}

/// Budget policy for bounded physical range-chunked reads (`read_partition_bounded`).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum BoundedReadBudget {
    /// Exclusive streaming job without a pre-acquired admission lease:
    /// dynamically leases each range-chunk from `broker`, holds the lease while
    /// the chunk's `FileReader::read_stream` drains, and drops it before
    /// scheduling the next chunk.
    Dynamic { broker: Arc<MemoryPoolBroker> },
    /// Already-admitted job (e.g., split singleton) whose admission permit
    /// already reserved `budget_bytes` in the pool: subdivides physical range
    /// scheduling within `budget_bytes` without acquiring a second overlapping
    /// lease.
    PreReserved { budget_bytes: usize },
}

/// Pop at most `max_rows` rows from the front of `pending`, splitting a single
/// range if it exceeds `max_rows`.
#[doc(hidden)]
pub fn take_ranges_up_to_rows(
    pending: &mut VecDeque<Range<u64>>,
    max_rows: u64,
) -> (Vec<Range<u64>>, u64) {
    let cap = max_rows.max(1);
    let mut chunk = Vec::new();
    let mut taken = 0u64;
    while taken < cap {
        let Some(front) = pending.pop_front() else {
            break;
        };
        if front.start >= front.end {
            continue;
        }
        let len = front.end - front.start;
        let room = cap - taken;
        if len <= room {
            taken += len;
            chunk.push(front);
        } else {
            let split_at = front.start + room;
            chunk.push(front.start..split_at);
            pending.push_front(split_at..front.end);
            taken += room;
            break;
        }
    }
    (chunk, taken)
}

/// Try to lease a physical read chunk of up to `remaining_rows` rows from `broker`,
/// shrinking by half down to `1` row on `try_grow` failure.
///
/// Fails closed with `ResourcesExhausted` if even a single row cannot be leased.
#[doc(hidden)]
pub fn lease_read_chunk_rows(
    broker: &Arc<MemoryPoolBroker>,
    remaining_rows: u64,
    estimated_row_bytes: usize,
    max_chunk_bytes: usize,
) -> Result<(u64, MemoryPoolLease)> {
    let row_bytes = estimated_row_bytes.max(1);
    let target_bytes = match broker.available_budget_hint() {
        Some(avail) => max_chunk_bytes.min((avail / 2).max(row_bytes)),
        None => max_chunk_bytes,
    };
    let mut rows = ((target_bytes / row_bytes).max(1) as u64).min(remaining_rows.max(1));
    loop {
        let need_bytes = usize::try_from(rows)
            .ok()
            .and_then(|r| r.checked_mul(row_bytes))
            .unwrap_or(usize::MAX);
        match broker.try_acquire(need_bytes) {
            Ok(lease) => return Ok((rows, lease)),
            Err(err) => {
                if rows <= 1 {
                    return Err(err);
                }
                rows = (rows / 2).max(1);
            }
        }
    }
}

/// Stream `ranges` from `file_reader` in sequential budget-bounded range chunks
/// so `lance-encoding`'s structural decoder channel never schedules more than
/// the active leased / pre-reserved byte budget.
#[doc(hidden)]
pub fn stream_ranges_bounded(
    file_reader: FileReader,
    schema: Arc<Schema>,
    ranges: Vec<Range<u64>>,
    estimated_row_bytes: usize,
    max_batch_rows: Option<u32>,
    memory_limit: Option<u64>,
    budget: BoundedReadBudget,
) -> Result<Box<dyn RecordBatchStream + Unpin + 'static>> {
    let total_rows: u64 = ranges
        .iter()
        .filter(|r| r.start < r.end)
        .map(|r| r.end - r.start)
        .sum();
    if total_rows == 0 {
        return Ok(Box::new(RecordBatchStreamAdapter::new(
            schema,
            stream::empty(),
        )));
    }

    let row_bytes = estimated_row_bytes.max(1);
    let effective_limit = match &budget {
        BoundedReadBudget::Dynamic { broker } => {
            min_some_u64(memory_limit, finite_pool_limit_u64(broker.pool().as_ref()))
        }
        BoundedReadBudget::PreReserved { budget_bytes } => {
            min_some_u64(memory_limit, u64::try_from(*budget_bytes).ok())
        }
    };
    let max_chunk_bytes =
        if lance_core::memory::constrained_cgroup_limit_bytes(effective_limit).is_some() {
            MAX_CONSTRAINED_BOUNDED_READ_CHUNK_BYTES
        } else {
            MAX_UNCAPPED_BOUNDED_READ_CHUNK_BYTES
        };

    struct BoundedRangeState {
        file_reader: FileReader,
        pending: VecDeque<Range<u64>>,
        remaining_rows: u64,
        row_bytes: usize,
        max_batch_rows: Option<u32>,
        effective_limit: Option<u64>,
        max_chunk_bytes: usize,
        budget: BoundedReadBudget,
        current_stream: Option<std::pin::Pin<Box<dyn RecordBatchStream>>>,
        current_lease: Option<MemoryPoolLease>,
    }

    let state = BoundedRangeState {
        file_reader,
        pending: ranges.into_iter().filter(|r| r.start < r.end).collect(),
        remaining_rows: total_rows,
        row_bytes,
        max_batch_rows,
        effective_limit,
        max_chunk_bytes,
        budget,
        current_stream: None,
        current_lease: None,
    };

    let output = stream::try_unfold(state, |mut st| async move {
        loop {
            if let Some(active) = st.current_stream.as_mut() {
                if let Some(batch) = active.try_next().await? {
                    return Ok(Some((batch, st)));
                }
                // Drop the inner decoder stream BEFORE releasing the chunk lease.
                st.current_stream = None;
                st.current_lease = None;
            }
            if st.pending.is_empty() || st.remaining_rows == 0 {
                return Ok(None);
            }

            let (chunk_rows_limit, chunk_lease) = match &st.budget {
                BoundedReadBudget::Dynamic { broker } => {
                    let (rows, lease) = lease_read_chunk_rows(
                        broker,
                        st.remaining_rows,
                        st.row_bytes,
                        st.max_chunk_bytes,
                    )?;
                    (rows, Some(lease))
                }
                BoundedReadBudget::PreReserved { budget_bytes } => {
                    let target = st.max_chunk_bytes.min((*budget_bytes).max(st.row_bytes));
                    let rows = ((target / st.row_bytes).max(1) as u64).min(st.remaining_rows);
                    (rows, None)
                }
            };

            let (chunk_ranges, taken_rows) =
                take_ranges_up_to_rows(&mut st.pending, chunk_rows_limit);
            if chunk_ranges.is_empty() || taken_rows == 0 {
                return Ok(None);
            }
            st.remaining_rows = st.remaining_rows.saturating_sub(taken_rows);

            let (mut batch_rows, mut batch_readahead) =
                shuffle_read_batch_rows_and_readahead(st.row_bytes, st.effective_limit);
            if let Some(cap) = st.max_batch_rows {
                batch_rows = batch_rows.min(cap.max(1));
            }
            let taken_u32 = u32::try_from(taken_rows).unwrap_or(u32::MAX).max(1);
            batch_rows = batch_rows.min(taken_u32).max(1);
            // When the partition was split into multiple chunks or runs under a
            // finite pool, keep decoder readahead at 1 to prevent overshooting.
            if !st.pending.is_empty()
                || lance_core::memory::constrained_cgroup_limit_bytes(st.effective_limit).is_some()
            {
                batch_readahead = 1;
            }

            vector_memory_pool_spill_metrics()
                .shuffle_read_ranges_issued
                .fetch_add(chunk_ranges.len() as u64, Ordering::Relaxed);
            let inner = st
                .file_reader
                .read_stream(
                    ReadBatchParams::Ranges(chunk_ranges.into()),
                    batch_rows,
                    batch_readahead,
                    FilterExpression::no_filter(),
                )
                .await?;
            st.current_lease = chunk_lease;
            st.current_stream = Some(inner);
        }
    });

    Ok(Box::new(RecordBatchStreamAdapter::new(
        schema,
        Box::pin(output),
    )))
}

/// Strict test `MemoryPool` wrapper that panics on infallible `grow()`,
/// enforces the inner finite `BuildMemoryPool` limit, and tracks peak
/// reserved bytes. Shared across `lance-index` and `lance` tests.
#[doc(hidden)]
pub struct NoGrowMemoryPool {
    inner: Arc<dyn MemoryPool>,
    peak_reserved: std::sync::atomic::AtomicUsize,
}

impl std::fmt::Debug for NoGrowMemoryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NoGrowMemoryPool")
            .field("reserved", &self.inner.reserved())
            .field("peak_reserved", &self.peak_reserved())
            .field("inner", &self.inner)
            .finish()
    }
}

impl std::fmt::Display for NoGrowMemoryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NoGrowMemoryPool({})", self.inner)
    }
}

impl NoGrowMemoryPool {
    pub fn new(limit_bytes: usize) -> Arc<Self> {
        let inner = build_memory_pool_with_limit(limit_bytes);
        Arc::new(Self {
            inner,
            peak_reserved: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn peak_reserved(&self) -> usize {
        self.peak_reserved.load(Ordering::SeqCst)
    }

    fn record_peak(&self) {
        self.peak_reserved
            .fetch_max(self.inner.reserved(), Ordering::SeqCst);
    }
}

impl MemoryPool for NoGrowMemoryPool {
    fn register(&self, consumer: &MemoryConsumer) {
        self.inner.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.inner.unregister(consumer);
    }

    fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
        panic!("NoGrowMemoryPool::grow({additional}) must never be called");
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> datafusion_common::Result<()> {
        let res = self.inner.try_grow(reservation, additional);
        if res.is_ok() {
            self.record_peak();
        }
        res
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }

    fn name(&self) -> &str {
        "NoGrowMemoryPool"
    }
}

#[cfg(test)]
mod tests {
    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, UnboundedMemoryPool};

    use super::*;

    #[test]
    fn test_build_memory_pool_bidirectional_dynamic_contention() {
        let pool = NoGrowMemoryPool::new(100);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();

        // Direction A: external consumer holds 80 -> broker can take 20, not 21.
        let external = MemoryConsumer::new("external").register(&pool_dyn);
        external.try_grow(80).unwrap();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "broker_a");
        assert!(broker.try_acquire(21).is_err());
        let lease_a = broker.try_acquire(20).unwrap();
        assert_eq!(pool.reserved(), 100);
        assert_eq!(lease_a.reserved_bytes(), 20);
        drop(lease_a);
        drop(external);
        assert_eq!(pool.reserved(), 0);

        // Direction B: broker holds 80 -> external consumer can take 20, not 21.
        let lease_b = broker.try_acquire(80).unwrap();
        let external2 = MemoryConsumer::new("external_2").register(&pool_dyn);
        assert!(external2.try_grow(21).is_err());
        external2.try_grow(20).unwrap();
        assert_eq!(pool.reserved(), 100);
        assert_eq!(pool.peak_reserved(), 100);
        drop(external2);
        drop(lease_b);
        drop(broker);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn test_pool_shuffle_batch_bytes_and_env_override() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;

        let p64 = NoGrowMemoryPool::new(64 * MIB);
        assert_eq!(pool_shuffle_batch_bytes(p64.as_ref(), None), 32 * MIB);

        let p512 = NoGrowMemoryPool::new(512 * MIB);
        assert_eq!(pool_shuffle_batch_bytes(p512.as_ref(), None), 256 * MIB);

        let p2g = NoGrowMemoryPool::new(2 * GIB);
        assert_eq!(pool_shuffle_batch_bytes(p2g.as_ref(), None), 256 * MIB);

        let p64g = NoGrowMemoryPool::new(64 * GIB);
        assert_eq!(pool_shuffle_batch_bytes(p64g.as_ref(), None), 256 * MIB);

        let unbounded = UnboundedMemoryPool::default();
        assert_eq!(
            pool_shuffle_batch_bytes(&unbounded, Some(256 * MIB as u64)),
            default_shuffle_batch_bytes_for_limit(Some(256 * MIB as u64))
        );

        // Env override precedence: valid non-zero overrides pool; 0 or invalid
        // falls back to pool target.
        assert_eq!(
            resolve_shuffle_batch_bytes(p512.as_ref(), None, Some("123456"), None),
            123456
        );
        assert_eq!(
            resolve_shuffle_batch_bytes(p512.as_ref(), None, Some("0"), None),
            256 * MIB
        );
        assert_eq!(
            resolve_shuffle_batch_bytes(p512.as_ref(), None, Some("not-a-number"), None),
            256 * MIB
        );
        assert_eq!(
            resolve_shuffle_batch_bytes(p512.as_ref(), None, None, None),
            256 * MIB
        );
        assert_eq!(
            resolve_shuffle_batch_bytes(p512.as_ref(), None, Some("123456"), Some(65536)),
            65536
        );
    }

    #[test]
    fn test_broker_unbacked_debt_accounting_and_drop_cleanup() {
        let pool = NoGrowMemoryPool::new(100);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "debt_test");

        let mut lease = broker.try_acquire(60).unwrap();
        assert_eq!(broker.unbacked_bytes(), 0);

        // Reconciling above pool limit charges available bytes (40) and records
        // remaining 50 bytes as unbacked debt without calling `grow()`.
        lease.reconcile(150);
        assert_eq!(pool.reserved(), 100);
        assert_eq!(lease.reserved_bytes(), 100);
        assert_eq!(broker.unbacked_bytes(), 50);

        // Shrinking below reserved+unbacked pays down unbacked debt first.
        lease.reconcile(80);
        assert_eq!(broker.unbacked_bytes(), 0);
        assert_eq!(pool.reserved(), 80);

        // Dropping releases everything cleanly.
        drop(lease);
        assert_eq!(broker.unbacked_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }
}
