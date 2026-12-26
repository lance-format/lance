// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::storage::Path;
use bytes::Bytes;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Either};
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt, TryFutureExt};
use std::collections::{BinaryHeap, HashMap};
use std::fmt::Debug;
use std::future::Future;
use std::num::{NonZero, NonZeroU32};
use std::ops::Range;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

use lance_core::memory::{Component, register_component};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::parse::str_is_truthy;
use lance_core::utils::request_planner::RequestPlanner;
use lance_core::{Error, Result};
use smallvec::{SmallVec, smallvec};

use crate::storage::Storage;
use crate::traits::Reader;
use crate::utils::CachedFileSize;

mod lite;

/// Physical ranges carried by one I/O task. The inline element keeps the
/// single-range path allocation-free.
type RangeBatch = SmallVec<[Range<u64>; 1]>;
/// Results returned by one I/O task.
type ReadBatch = SmallVec<[Bytes; 1]>;

// Don't log backpressure warnings until at least this many seconds have passed
const BACKPRESSURE_MIN: u64 = 5;
// Don't log backpressure warnings more than once / minute
const BACKPRESSURE_DEBOUNCE: u64 = 60;
const SCHEDULER_STATE_EVENT_TARGET: &str = "lance_io::scheduler::state";

/// Storage option used to configure scheduler error handling.
pub(crate) const SCHEDULER_ERROR_MODE_STORAGE_OPTION: &str = "scheduler_error_mode";

// Global counter of how many IOPS we have issued
static IOPS_COUNTER: AtomicU64 = AtomicU64::new(0);
// Global counter of how many bytes were read by the scheduler
static BYTES_READ_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn iops_counter() -> u64 {
    IOPS_COUNTER.load(Ordering::Acquire)
}

pub fn bytes_read_counter() -> u64 {
    BYTES_READ_COUNTER.load(Ordering::Acquire)
}

#[derive(Debug)]
struct ReadObservation {
    stats: Arc<dyn IoStatsRecorder>,
    timestamp: Instant,
    started: bool,
}

impl ReadObservation {
    fn pending(stats: Option<&Arc<dyn IoStatsRecorder>>) -> Option<Self> {
        stats.and_then(|stats| {
            stats.records_read_lifecycle().then(|| Self {
                stats: stats.clone(),
                timestamp: Instant::now(),
                started: false,
            })
        })
    }

    fn start(&mut self) {
        debug_assert!(!self.started);
        let started_at = Instant::now();
        self.stats
            .record_read_started(started_at.duration_since(self.timestamp));
        self.timestamp = started_at;
        self.started = true;
    }
}

impl Drop for ReadObservation {
    fn drop(&mut self) {
        if self.started {
            self.stats.record_read_completed(self.timestamp.elapsed());
        }
    }
}

// We want to allow requests that have a lower priority than any
// currently in-flight request.  This helps avoid potential deadlocks
// related to backpressure.  Unfortunately, it is quite expensive to
// keep track of which priorities are in-flight.
//
// TODO: At some point it would be nice if we can optimize this away but
// in_flight should remain relatively small (generally less than 256 items)
// and has not shown itself to be a bottleneck yet.
struct PrioritiesInFlight {
    in_flight: Vec<u128>,
}

const MAX_INITIAL_IN_FLIGHT_CAPACITY: u32 = 256;

impl PrioritiesInFlight {
    fn new(capacity: u32) -> Self {
        let initial_capacity = (capacity.min(MAX_INITIAL_IN_FLIGHT_CAPACITY) as usize) * 2;
        Self {
            in_flight: Vec::with_capacity(initial_capacity),
        }
    }

    fn min_in_flight(&self) -> u128 {
        self.in_flight.first().copied().unwrap_or(u128::MAX)
    }

    fn contains(&self, prio: u128) -> bool {
        self.in_flight.binary_search(&prio).is_ok()
    }

    fn push(&mut self, prio: u128) {
        let pos = match self.in_flight.binary_search(&prio) {
            Ok(pos) => pos,
            Err(pos) => pos,
        };
        self.in_flight.insert(pos, prio);
    }

    fn remove(&mut self, prio: u128) {
        if let Ok(pos) = self.in_flight.binary_search(&prio) {
            self.in_flight.remove(pos);
        }
    }

    fn len(&self) -> usize {
        self.in_flight.len()
    }

    fn is_empty(&self) -> bool {
        self.in_flight.is_empty()
    }
}

struct IoQueueState {
    // The configured number of IOPS that can be issued concurrently.
    io_capacity: u32,
    // Number of IOPS we can issue concurrently before pausing I/O
    iops_avail: u32,
    // The configured byte budget for unread I/O.
    io_buffer_size: u64,
    // Number of bytes we are allowed to buffer in memory before pausing I/O
    //
    // This can dip below 0 due to I/O prioritization
    bytes_avail: i64,
    // Pending I/O requests
    pending_requests: BinaryHeap<IoTask>,
    // Optional per-file concurrency cap when a shared cloud scheduler scales
    // aggregate IOPs across multiple fragments above `store.io_parallelism()`.
    per_file_io_capacity: Option<u32>,
    // In-flight IOP count per file path (populated only when `per_file_io_capacity` is `Some`).
    in_flight_per_file: HashMap<Path, u32>,
    // Tasks parked because their file reached `per_file_io_capacity`, keyed by path.
    blocked_per_file: HashMap<Path, BinaryHeap<IoTask>>,
    // Priorities of in-flight requests
    priorities_in_flight: PrioritiesInFlight,
    // Set when the scheduler is finished to notify the I/O loop to shut down
    // once all outstanding requests have been completed.
    done_scheduling: bool,
    // Time when the scheduler started
    start: Instant,
    // Last time we warned about backpressure
    last_warn: AtomicU64,
    // When true, skip all byte-based backpressure checks (set when io_buffer_size == 0)
    no_backpressure: bool,
}

impl IoQueueState {
    #[cfg(test)]
    fn new(io_capacity: u32, io_buffer_size: u64) -> Self {
        Self::new_with_per_file_capacity(io_capacity, None, io_buffer_size)
    }

    fn new_with_per_file_capacity(
        io_capacity: u32,
        per_file_io_capacity: Option<u32>,
        io_buffer_size: u64,
    ) -> Self {
        Self {
            io_capacity,
            iops_avail: io_capacity,
            io_buffer_size,
            bytes_avail: io_buffer_size as i64,
            pending_requests: BinaryHeap::new(),
            per_file_io_capacity,
            in_flight_per_file: HashMap::new(),
            blocked_per_file: HashMap::new(),
            priorities_in_flight: PrioritiesInFlight::new(io_capacity),
            done_scheduling: false,
            start: Instant::now(),
            last_warn: AtomicU64::from(0),
            no_backpressure: io_buffer_size == 0,
        }
    }

    fn scheduler_state_event(&self) -> Option<SchedulerStateEvent> {
        if !tracing::enabled!(target: SCHEDULER_STATE_EVENT_TARGET, tracing::Level::TRACE) {
            return None;
        }

        let blocked_iops: usize = self.blocked_per_file.values().map(BinaryHeap::len).sum();
        let blocked_bytes: u64 = self
            .blocked_per_file
            .values()
            .flat_map(|heap| heap.iter())
            .map(IoTask::num_bytes)
            .sum();
        let pending_bytes = self
            .pending_requests
            .iter()
            .map(IoTask::num_bytes)
            .sum::<u64>()
            + blocked_bytes;
        let head_task = self.pending_requests.peek();
        let min_in_flight_priority = if self.priorities_in_flight.is_empty() {
            None
        } else {
            Some(self.priorities_in_flight.min_in_flight())
        };
        let head_task_priority_bypass = head_task.map(|task| {
            self.no_backpressure
                || task.bypass_backpressure
                || task.priority <= self.priorities_in_flight.min_in_flight()
        });
        let head_task_blocked_by_iops = head_task.map(|_| self.iops_avail == 0);
        let head_task_blocked_by_bytes = head_task.map(|task| {
            let bypasses_bytes = self.no_backpressure
                || task.bypass_backpressure
                || task.priority <= self.priorities_in_flight.min_in_flight();
            !bypasses_bytes && task.num_bytes() as i64 > self.bytes_avail
        });
        let head_task_can_deliver = head_task.map(|task| self.can_deliver_without_warning(task));
        let head_task_bytes = head_task.map(IoTask::num_bytes);
        let (head_task_priority_high, head_task_priority_low) =
            split_priority(head_task.map(|task| task.priority));
        let (min_in_flight_priority_high, min_in_flight_priority_low) =
            split_priority(min_in_flight_priority);

        Some(SchedulerStateEvent {
            queue_kind: "standard",
            io_capacity: u64::from(self.io_capacity),
            iops_available: u64::from(self.iops_avail),
            active_iops: u64::from(self.io_capacity.saturating_sub(self.iops_avail)),
            pending_iops: (self.pending_requests.len() + blocked_iops) as u64,
            pending_bytes,
            bytes_available: self.bytes_avail,
            bytes_reserved: self.io_buffer_size as i64 - self.bytes_avail,
            io_buffer_size_bytes: self.io_buffer_size,
            priorities_in_flight: self.priorities_in_flight.len() as u64,
            no_backpressure: self.no_backpressure,
            head_task_bytes,
            head_task_priority_high,
            head_task_priority_low,
            min_in_flight_priority_high,
            min_in_flight_priority_low,
            head_task_can_deliver,
            head_task_priority_bypass,
            head_task_blocked_by_iops,
            head_task_blocked_by_bytes,
        })
    }

    fn warn_if_needed(&self) {
        let seconds_elapsed = self.start.elapsed().as_secs();
        let last_warn = self.last_warn.load(Ordering::Acquire);
        let since_last_warn = seconds_elapsed - last_warn;
        if (last_warn == 0
            && seconds_elapsed > BACKPRESSURE_MIN
            && seconds_elapsed < BACKPRESSURE_DEBOUNCE)
            || since_last_warn > BACKPRESSURE_DEBOUNCE
        {
            tracing::event!(tracing::Level::DEBUG, "Backpressure throttle exceeded");
            log::debug!(
                "Backpressure throttle is full, I/O will pause until buffer is drained.  Max I/O bandwidth will not be achieved because CPU is falling behind"
            );
            self.last_warn
                .store(seconds_elapsed.max(1), Ordering::Release);
        }
    }

    fn can_deliver(&self, task: &IoTask) -> bool {
        let can_deliver = self.can_deliver_without_warning(task);
        if !can_deliver
            && self.iops_avail > 0
            && !(self.no_backpressure
                || task.bypass_backpressure
                || task.priority <= self.priorities_in_flight.min_in_flight())
            && task.num_bytes() as i64 > self.bytes_avail
        {
            self.warn_if_needed();
        }
        can_deliver
    }

    fn can_deliver_without_warning(&self, task: &IoTask) -> bool {
        if self.iops_avail == 0 {
            false
        } else if self.no_backpressure
            || task.bypass_backpressure
            || task.priority <= self.priorities_in_flight.min_in_flight()
            // Chunks from an admitted logical request must keep moving.  A
            // higher-priority request may be scheduled later and remain
            // unconsumed while the caller awaits this request.
            || self.priorities_in_flight.contains(task.priority)
        {
            true
        } else {
            task.num_bytes() as i64 <= self.bytes_avail
        }
    }

    fn promote_parked_read(&mut self, file_path: &Path) {
        let Some(file_capacity) = self.per_file_io_capacity else {
            return;
        };
        let in_flight = self.in_flight_per_file.get(file_path).copied().unwrap_or(0);
        if in_flight >= file_capacity {
            return;
        }
        let Some(heap) = self.blocked_per_file.get_mut(file_path) else {
            return;
        };
        if let Some(task) = heap.pop() {
            self.pending_requests.push(task);
        }
        if heap.is_empty() {
            self.blocked_per_file.remove(file_path);
        }
    }

    fn next_task(&mut self) -> Option<IoTask> {
        let Some(per_file_cap) = self.per_file_io_capacity else {
            let task = self.pending_requests.peek()?;
            if self.can_deliver(task) {
                let skip_bytes_accounting = self.no_backpressure || task.bypass_backpressure;
                self.priorities_in_flight.push(task.priority);
                self.iops_avail -= 1;
                if !skip_bytes_accounting {
                    self.bytes_avail -= task.num_bytes() as i64;
                    if self.bytes_avail < 0 {
                        // This can happen when we admit special priority requests
                        log::debug!(
                            "Backpressure throttle temporarily exceeded by {} bytes due to priority I/O",
                            -self.bytes_avail
                        );
                    }
                }
                return Some(self.pending_requests.pop().unwrap());
            }
            return None;
        };

        loop {
            let task = self.pending_requests.peek()?;
            if !self.can_deliver(task) {
                return None;
            }
            let in_flight = self
                .in_flight_per_file
                .get(task.reader.path())
                .copied()
                .unwrap_or(0);
            if in_flight >= per_file_cap {
                let parked = self.pending_requests.pop().unwrap();
                let path = parked.reader.path().clone();
                self.blocked_per_file.entry(path).or_default().push(parked);
                continue;
            }
            let task = self.pending_requests.pop().unwrap();
            let skip_bytes_accounting = self.no_backpressure || task.bypass_backpressure;
            self.priorities_in_flight.push(task.priority);
            self.iops_avail -= 1;
            *self
                .in_flight_per_file
                .entry(task.reader.path().clone())
                .or_insert(0) += 1;
            if !skip_bytes_accounting {
                self.bytes_avail -= task.num_bytes() as i64;
                if self.bytes_avail < 0 {
                    // This can happen when we admit special priority requests
                    log::debug!(
                        "Backpressure throttle temporarily exceeded by {} bytes due to priority I/O",
                        -self.bytes_avail
                    );
                }
            }
            return Some(task);
        }
    }
}

// This is modeled after the MPSC queue described here: https://docs.rs/tokio/latest/tokio/sync/struct.Notify.html
//
// However, it only needs to be SPSC since there is only one "scheduler thread"
// and one I/O loop.
struct IoQueue {
    // Queue state
    state: Mutex<IoQueueState>,
    // Used to signal new I/O requests have arrived that might potentially be runnable
    notify: Notify,
    stats: IoStats,
}

impl IoQueue {
    #[cfg(test)]
    fn new(io_capacity: u32, io_buffer_size: u64, stats: IoStats) -> Self {
        Self::new_with_per_file_capacity(io_capacity, None, io_buffer_size, stats)
    }

    fn new_with_per_file_capacity(
        io_capacity: u32,
        per_file_io_capacity: Option<u32>,
        io_buffer_size: u64,
        stats: IoStats,
    ) -> Self {
        Self {
            state: Mutex::new(IoQueueState::new_with_per_file_capacity(
                io_capacity,
                per_file_io_capacity,
                io_buffer_size,
            )),
            notify: Notify::new(),
            stats,
        }
    }

    fn push(&self, task: IoTask) {
        log::trace!(
            "Inserting I/O request for {} bytes with priority ({},{}) into I/O queue",
            task.num_bytes(),
            task.priority >> 64,
            task.priority & 0xFFFFFFFFFFFFFFFF
        );
        let event = {
            let mut state = self.state.lock().unwrap();
            // A fast failure can prune the queue while submission is still
            // adding ranges. Check under the same lock used for pruning.
            if task.request_cancellation.has_failed() {
                drop(state);
                task.cancel(QueuedReadCancellation::RelatedFailure.error());
                return;
            }
            state.pending_requests.push(task);
            state.scheduler_state_event()
        };
        emit_scheduler_state_event(event, &self.stats);

        self.notify.notify_one();
    }

    async fn pop(&self) -> Option<IoTask> {
        loop {
            {
                let mut state = self.state.lock().unwrap();
                if let Some(task) = state.next_task() {
                    let event = state.scheduler_state_event();
                    drop(state);
                    emit_scheduler_state_event(event, &self.stats);
                    return Some(task);
                }

                if state.done_scheduling {
                    return None;
                }
            }

            self.notify.notified().await;
        }
    }

    fn on_iop_complete(&self, file_path: &Path) {
        let (event, should_notify) = {
            let mut state = self.state.lock().unwrap();
            state.iops_avail += 1;
            if state.per_file_io_capacity.is_some() {
                if let Some(count) = state.in_flight_per_file.get_mut(file_path) {
                    *count -= 1;
                    if *count == 0 {
                        state.in_flight_per_file.remove(file_path);
                    }
                }
                state.promote_parked_read(file_path);
            }
            let should_notify = !state.pending_requests.is_empty();
            (state.scheduler_state_event(), should_notify)
        };
        emit_scheduler_state_event(event, &self.stats);

        if should_notify {
            self.notify.notify_one();
        }
    }

    /// Bytes admitted and not yet consumed, as the state event reports them.
    fn reserved_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.io_buffer_size as i64 - state.bytes_avail).max(0) as u64
    }

    fn on_bytes_consumed(&self, bytes: u64, priority: u128, num_reqs: usize) {
        let (event, should_notify) = {
            let mut state = self.state.lock().unwrap();
            state.bytes_avail += bytes as i64;
            for _ in 0..num_reqs {
                state.priorities_in_flight.remove(priority);
            }
            let should_notify = !state.pending_requests.is_empty();
            (state.scheduler_state_event(), should_notify)
        };
        emit_scheduler_state_event(event, &self.stats);

        if should_notify {
            self.notify.notify_one();
        }
    }

    fn try_reserve_sync(&self, num_bytes: u64, priority: u128) -> bool {
        let event = {
            let Ok(mut state) = self.state.try_lock() else {
                return false;
            };
            if state.no_backpressure
                || !state.pending_requests.is_empty()
                || !state.blocked_per_file.is_empty()
                || state.bytes_avail < num_bytes as i64
            {
                return false;
            }
            state.bytes_avail -= num_bytes as i64;
            state.priorities_in_flight.push(priority);
            state.scheduler_state_event()
        };
        emit_scheduler_state_event(event, &self.stats);
        true
    }

    fn release_sync_reservation(&self, bytes: u64, priority: u128) {
        self.on_bytes_consumed(bytes, priority, 1);
    }

    fn close(&self) {
        let (pending_requests, blocked_requests, event) = {
            let mut state = self.state.lock().unwrap();
            state.done_scheduling = true;
            let pending_requests = std::mem::take(&mut state.pending_requests);
            let blocked_requests = std::mem::take(&mut state.blocked_per_file);
            let event = state.scheduler_state_event();
            (pending_requests, blocked_requests, event)
        };
        emit_scheduler_state_event(event, &self.stats);
        for request in pending_requests
            .into_iter()
            .chain(blocked_requests.into_values().flatten())
        {
            request.cancel(Error::internal(
                "Scheduler closed before I/O was completed".to_string(),
            ));
        }

        self.notify.notify_one();
    }

    fn cancel_pending_for_request(
        &self,
        request_cancellation: &Arc<RequestCancellation>,
        reason: QueuedReadCancellation,
    ) {
        let (cancelled_requests, event) = {
            let mut state = self.state.lock().unwrap();
            let mut cancelled_requests = Vec::new();
            let prune = |heap: &mut BinaryHeap<IoTask>, cancelled_requests: &mut Vec<IoTask>| {
                let mut requests = std::mem::take(heap).into_vec();
                cancelled_requests.extend(
                    requests.extract_if(.., |request| request.belongs_to(request_cancellation)),
                );
                *heap = BinaryHeap::from(requests);
            };
            prune(&mut state.pending_requests, &mut cancelled_requests);
            let num_cancelled_pending = cancelled_requests.len();
            state.blocked_per_file.retain(|_, heap| {
                prune(heap, &mut cancelled_requests);
                !heap.is_empty()
            });
            // A removed task in the global queue may have been promoted to
            // fill a free file slot. Replace it after pruning parked siblings.
            for request in &cancelled_requests[..num_cancelled_pending] {
                state.promote_parked_read(request.reader.path());
            }
            let event = state.scheduler_state_event();
            (cancelled_requests, event)
        };
        emit_scheduler_state_event(event, &self.stats);

        for request in cancelled_requests {
            request.cancel(reason.error());
        }

        // Removing a blocked head request may make the new head admissible.
        self.notify.notify_one();
    }
}

#[derive(Clone, Copy)]
enum QueuedReadCancellation {
    CallerDropped,
    RelatedFailure,
}

impl QueuedReadCancellation {
    fn error(self) -> Error {
        let message = match self {
            Self::CallerDropped => "I/O task cancelled because the caller dropped the request",
            Self::RelatedFailure => "I/O task cancelled because a related task failed",
        };
        Error::io(message.to_string())
    }
}

// Owns queue pruning for an abandoned waiter. Dispatched reads keep driving
// their callbacks and release their reservations through the response.
struct CancelQueuedReadsOnDrop {
    io_queue: Arc<IoQueue>,
    // A completed request can be abandoned before the caller polls its result.
    // Avoid visiting the queues when none of its tasks are left.
    request_cancellation: Option<Weak<RequestCancellation>>,
}

impl CancelQueuedReadsOnDrop {
    fn disarm(&mut self) {
        self.request_cancellation = None;
    }
}

impl Drop for CancelQueuedReadsOnDrop {
    fn drop(&mut self) {
        if let Some(request_cancellation) =
            self.request_cancellation.as_ref().and_then(Weak::upgrade)
        {
            self.io_queue.cancel_pending_for_request(
                &request_cancellation,
                QueuedReadCancellation::CallerDropped,
            );
        }
    }
}

// Shared identity for queue pruning and the fail-fast signal for dispatched
// reads. Caller drop only uses the identity.
struct RequestCancellation {
    is_fail_fast: bool,
    has_failed: AtomicBool,
    notify: Notify,
}

impl RequestCancellation {
    fn new(error_mode: SchedulerErrorMode) -> Self {
        Self {
            is_fail_fast: error_mode == SchedulerErrorMode::FailFast,
            has_failed: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn fail(&self) -> bool {
        if self
            .has_failed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.notify.notify_waiters();
            true
        } else {
            false
        }
    }

    fn has_failed(&self) -> bool {
        self.has_failed.load(Ordering::Acquire)
    }

    async fn failed(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Register before checking the flag so cancellation cannot occur
        // between the check and registration and leave this task asleep.
        let _ = notified.as_mut().enable();
        if !self.has_failed() {
            notified.await;
        }
    }
}

// There is one instance of MutableBatch shared by all the I/O operations
// that make up a single request.  When all the I/O operations complete
// then the MutableBatch goes out of scope and the batch request is considered
// complete
struct MutableBatch<F: FnOnce(Response) + Send> {
    when_done: Option<F>,
    data_buffers: Vec<Bytes>,
    num_bytes: u64,
    priority: u128,
    num_admitted: usize,
    num_delivered: usize,
    err: Option<Error>,
    // When true, report 0 bytes consumed so the backpressure budget is unaffected
    bypass_backpressure: bool,
    // Optional sync backpressure reservation owned by this batch (used when a
    // partially-synchronous request hands its remaining suffix to the async
    // queue so the reservation lives until the suffix completes or is consumed).
    sync_reservation: Option<SyncReadReservation>,
    // Queue the batch's backpressure reservation is refunded to once its response
    // is delivered or discarded (see `Response`'s `Drop`).
    io_queue: Arc<IoQueue>,
}

impl<F: FnOnce(Response) + Send> MutableBatch<F> {
    fn new(
        when_done: F,
        num_data_buffers: u32,
        priority: u128,
        bypass_backpressure: bool,
        sync_reservation: Option<SyncReadReservation>,
        io_queue: Arc<IoQueue>,
    ) -> Self {
        Self {
            when_done: Some(when_done),
            data_buffers: vec![Bytes::default(); num_data_buffers as usize],
            num_bytes: 0,
            priority,
            num_admitted: 0,
            num_delivered: 0,
            err: None,
            bypass_backpressure,
            sync_reservation,
            io_queue,
        }
    }
}

// Rather than keep track of when all the I/O requests are finished so that we
// can deliver the batch of data we let Rust do that for us.  When all I/O's are
// done then the MutableBatch will go out of scope and we know we have all the
// data.
impl<F: FnOnce(Response) + Send> Drop for MutableBatch<F> {
    fn drop(&mut self) {
        // If we have an error, return that. Otherwise return the data, as long as the I/O requests have been processed.
        let result = if let Some(err) = self.err.take() {
            Err(err)
        } else if self.num_delivered < self.data_buffers.len() {
            // This usually happens on tokio runtime shutdown
            Err(Error::io(format!(
                "I/O request was dropped before completion ({} of {} reads delivered)",
                self.num_delivered,
                self.data_buffers.len()
            )))
        } else {
            let mut data = Vec::new();
            std::mem::swap(&mut data, &mut self.data_buffers);
            Ok(data)
        };
        // On error the detached driver can release its payload reservation as
        // soon as it receives the response, so drop any partial buffers first.
        self.data_buffers.clear();
        let response = Response {
            data: Some(result),
            io_queue: self.io_queue.clone(),
            // Report 0 bytes for bypass tasks so the backpressure budget is unaffected
            num_bytes: if self.bypass_backpressure {
                0
            } else {
                self.num_bytes
            },
            priority: self.priority,
            num_reqs: self.num_admitted,
            _sync_reservation: self.sync_reservation.take(),
        };
        (self.when_done.take().unwrap())(response);
    }
}

struct DataChunk {
    task_idx: usize,
    num_ranges: usize,
    num_bytes: u64,
    was_admitted: bool,
    data: Result<ReadBatch>,
}

trait DataSink: Send {
    fn deliver_data(&mut self, data: DataChunk);
}

impl<F: FnOnce(Response) + Send> DataSink for MutableBatch<F> {
    // Called by worker tasks to add data to the MutableBatch
    fn deliver_data(&mut self, data: DataChunk) {
        self.num_bytes += data.num_bytes;
        self.num_admitted += usize::from(data.was_admitted);
        match data.data {
            Ok(data_bytes) => {
                if data_bytes.len() != data.num_ranges
                    || data.task_idx + data_bytes.len() > self.data_buffers.len()
                {
                    self.num_delivered += data.num_ranges;
                    self.err.get_or_insert_with(|| {
                        Error::internal(format!(
                            "I/O batch delivered {} ranges for {} requested slots",
                            data_bytes.len(),
                            data.num_ranges
                        ))
                    });
                    return;
                }
                self.num_delivered += data_bytes.len();
                for (offset, bytes) in data_bytes.into_iter().enumerate() {
                    self.data_buffers[data.task_idx + offset] = bytes;
                }
            }
            Err(err) => {
                self.num_delivered += data.num_ranges;
                // This keeps the original error, if present
                self.err.get_or_insert(err);
            }
        }
    }
}

struct IoTask {
    reader: Arc<dyn Reader>,
    to_read: RangeBatch,
    when_done: Box<dyn FnOnce(Result<ReadBatch>, bool) + Send>,
    priority: u128,
    bypass_backpressure: bool,
    skip_sync_probe: bool,
    request_cancellation: Arc<RequestCancellation>,
    observation: Option<ReadObservation>,
    extra_stats: Option<Arc<dyn IoStatsRecorder>>,
}

fn validate_buffered_ranges(ranges: &[Range<u64>]) -> Result<()> {
    if let Some(range) = ranges
        .iter()
        .find(|range| range.start > range.end || range.end - range.start > isize::MAX as u64)
    {
        return Err(Error::invalid_input(format!(
            "I/O request range {range:?} cannot be read into a single buffer"
        )));
    }
    Ok(())
}

fn validate_read_length(
    file_path: &Path,
    requested_range: &Range<u64>,
    bytes: Bytes,
) -> Result<Bytes> {
    let expected_len = requested_range.end - requested_range.start;
    if bytes.len() as u64 != expected_len {
        return Err(Error::io(format!(
            "I/O request for file {file_path} and range {}..{} returned {} bytes, expected {expected_len} bytes",
            requested_range.start,
            requested_range.end,
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn validate_batch_read(
    file_path: &Path,
    requested_ranges: &[Range<u64>],
    bytes: Vec<Bytes>,
) -> Result<ReadBatch> {
    if bytes.len() != requested_ranges.len() {
        return Err(Error::io(format!(
            "I/O request for file {file_path} returned {} ranges, expected {}",
            bytes.len(),
            requested_ranges.len()
        )));
    }
    let mut out = ReadBatch::with_capacity(requested_ranges.len());
    for (range, data) in requested_ranges.iter().zip(bytes) {
        out.push(validate_read_length(file_path, range, data)?);
    }
    Ok(out)
}

fn group_ranges_for_reader(
    reader: &dyn Reader,
    ranges: Vec<Range<u64>>,
    skip_sync_probe_idx: Option<usize>,
) -> Vec<RangeBatch> {
    if ranges.is_empty() {
        return Vec::new();
    }
    if let Some(idx) = skip_sync_probe_idx {
        debug_assert!(idx < ranges.len());
    }
    let max_ranges = reader.max_batched_ranges().max(1);
    let max_bytes = reader.max_batched_read_bytes();
    if max_ranges == 1 {
        return ranges.into_iter().map(|range| smallvec![range]).collect();
    }
    let mut batches = Vec::new();
    let mut current = RangeBatch::new();
    let mut current_bytes = 0u64;
    for (idx, range) in ranges.into_iter().enumerate() {
        let len = range.end.saturating_sub(range.start);
        let starts_skip = skip_sync_probe_idx == Some(idx);
        if !current.is_empty()
            && (starts_skip
                || current.len() >= max_ranges
                || current_bytes.saturating_add(len) > max_bytes)
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        if len > max_bytes {
            batches.push(smallvec![range]);
            continue;
        }
        current.push(range);
        current_bytes = current_bytes.saturating_add(len);
        if current.len() >= max_ranges {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn start_read_batch(
    reader: Arc<dyn Reader>,
    ranges: RangeBatch,
    extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    skip_sync_probe: bool,
) -> BoxFuture<'static, Result<ReadBatch>> {
    if ranges.is_empty() {
        return futures::future::ready(Ok(ReadBatch::new())).boxed();
    }
    if ranges.iter().all(|range| range.start == range.end) {
        return futures::future::ready(Ok(ReadBatch::from_iter(
            ranges.iter().map(|_| Bytes::new()),
        )))
        .boxed();
    }
    IOPS_COUNTER.fetch_add(1, Ordering::Release);
    let total_bytes: u64 = ranges.iter().map(|r| r.end - r.start).sum();
    if ranges.len() == 1 {
        let range = ranges[0].clone();
        let bytes_fut = match extra_stats {
            Some(stats) if stats.records_cloud_reader_attempts() => {
                if skip_sync_probe {
                    reader.get_range_with_stats_after_sync_miss_u64(range.clone(), stats)
                } else {
                    reader.get_range_with_stats_u64(range.clone(), stats)
                }
            }
            _ if skip_sync_probe => reader.get_range_after_sync_miss_u64(range.clone()),
            _ => reader.get_range_u64(range.clone()),
        };
        let reader_for_validate = reader;
        return bytes_fut
            .inspect(move |_| {
                BYTES_READ_COUNTER.fetch_add(total_bytes, Ordering::Release);
            })
            .then(move |result| async move {
                let bytes = result.map_err(Error::from).and_then(|bytes| {
                    validate_read_length(reader_for_validate.path(), &range, bytes)
                })?;
                Ok(smallvec![bytes])
            })
            .boxed();
    }
    let requested_ranges: Vec<Range<u64>> = ranges.to_vec();
    let bytes_fut = match extra_stats {
        Some(stats) if stats.records_cloud_reader_attempts() => {
            if skip_sync_probe {
                reader.get_ranges_with_stats_after_sync_miss_u64(ranges.to_vec(), stats)
            } else {
                reader.get_ranges_with_stats_u64(ranges.to_vec(), stats)
            }
        }
        _ if skip_sync_probe => reader.get_ranges_after_sync_miss_u64(ranges.to_vec()),
        _ => reader.get_ranges_u64(ranges.to_vec()),
    };
    bytes_fut
        .inspect(move |_| {
            BYTES_READ_COUNTER.fetch_add(total_bytes, Ordering::Release);
        })
        .map(move |result| {
            result
                .map_err(Error::from)
                .and_then(|bytes| validate_batch_read(reader.path(), &requested_ranges, bytes))
        })
        .boxed()
}

impl Eq for IoTask {}

impl PartialEq for IoTask {
    fn eq(&self, other: &Self) -> bool {
        self.bypass_backpressure == other.bypass_backpressure && self.priority == other.priority
    }
}

impl PartialOrd for IoTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IoTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Bypass tasks are always delivered before normal tasks.
        // Within the same bypass class, this is a min-heap on priority.
        self.bypass_backpressure
            .cmp(&other.bypass_backpressure)
            .then(other.priority.cmp(&self.priority))
    }
}

impl IoTask {
    fn num_bytes(&self) -> u64 {
        self.to_read
            .iter()
            .map(|range| range.end - range.start)
            .sum()
    }
    fn belongs_to(&self, request_cancellation: &Arc<RequestCancellation>) -> bool {
        Arc::ptr_eq(&self.request_cancellation, request_cancellation)
    }

    fn cancel(self, error: Error) {
        (self.when_done)(Err(error), false);
    }

    async fn read(
        reader: Arc<dyn Reader>,
        to_read: RangeBatch,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
        skip_sync_probe: bool,
    ) -> Result<ReadBatch> {
        start_read_batch(reader, to_read, extra_stats, skip_sync_probe).await
    }

    async fn run(mut self) {
        let file_path = self.reader.path().as_ref();
        let num_bytes = self.num_bytes();
        let request_count = self.to_read.len();
        let range_start = self.to_read.first().map_or(0, |range| range.start);
        let range_end = self.to_read.last().map_or(0, |range| range.end);
        let reader = self.reader.clone();
        let to_read = self.to_read.clone();
        let extra_stats = self.extra_stats.take();
        let skip_sync_probe = self.skip_sync_probe;
        let mut observation = self.observation.take();
        let read = async move {
            if to_read.iter().any(|range| range.start != range.end)
                && let Some(observation) = observation.as_mut()
            {
                observation.start();
            }
            let bytes = Self::read(reader, to_read, extra_stats, skip_sync_probe).await;
            // Publish completion before waking the request's caller.
            drop(observation);
            bytes
        };
        let bytes = if self.request_cancellation.is_fail_fast {
            tokio::select! {
                biased;
                _ = self.request_cancellation.failed() => {
                    Err(QueuedReadCancellation::RelatedFailure.error())
                }
                bytes = read => bytes,
            }
        } else {
            read.await
        };
        // Emit per-file I/O trace event only when tracing is enabled
        tracing::trace!(
            file = file_path,
            bytes_read = num_bytes,
            requests = request_count,
            range_start,
            range_end,
            "File I/O completed"
        );
        (self.when_done)(bytes, true);
    }
}

// Every time a scheduler starts up it launches a task to run the I/O loop.  This loop
// repeats endlessly until the scheduler is destroyed.
async fn run_io_loop(tasks: Arc<IoQueue>) {
    // Pop the first finished task off the queue and submit another until
    // we are done
    loop {
        let next_task = tasks.pop().await;
        match next_task {
            Some(task) => {
                lance_core::utils::tokio::spawn(task.run());
            }
            None => {
                // The sender has been dropped, we are done
                return;
            }
        }
    }
}

#[derive(Debug)]
struct StatsCollector {
    secondary: Option<Arc<dyn IoStatsRecorder>>,
    iops: AtomicU64,
    requests: AtomicU64,
    bytes_read: AtomicU64,
}

impl StatsCollector {
    fn new() -> Self {
        Self {
            secondary: None,
            iops: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        }
    }

    fn iops(&self) -> u64 {
        self.iops.load(Ordering::Relaxed)
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    fn record_request(&self, request: &[Range<u64>]) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.iops.fetch_add(request.len() as u64, Ordering::Relaxed);
        self.bytes_read.fetch_add(
            request.iter().map(|r| r.end - r.start).sum::<u64>(),
            Ordering::Relaxed,
        );
    }

    /// Add already-aggregated counts (e.g. a snapshot captured from another
    /// scheduler) into these counters.
    fn add(&self, iops: u64, requests: u64, bytes_read: u64) {
        self.iops.fetch_add(iops, Ordering::Relaxed);
        self.requests.fetch_add(requests, Ordering::Relaxed);
        self.bytes_read.fetch_add(bytes_read, Ordering::Relaxed);
    }
}

impl IoStatsRecorder for StatsCollector {
    fn reserve_intermediate(&self, bytes: u64) -> Option<Box<dyn std::fmt::Debug + Send + Sync>> {
        self.secondary.as_ref()?.reserve_intermediate(bytes)
    }

    fn record_fragments_selected(&self, count: usize) {
        if let Some(sink) = &self.secondary {
            sink.record_fragments_selected(count);
        }
    }

    fn record_request(&self, request: &[Range<u64>]) {
        // Inherent methods take precedence in resolution, so this delegates to
        // the inherent `record_request` above rather than recursing.
        Self::record_request(self, request);
        if let Some(sink) = &self.secondary {
            sink.record_request(request);
        }
    }

    fn record_request_transform(&self, logical: &[Range<u64>], physical: &[Range<u64>]) {
        Self::record_request(self, physical);
        if let Some(sink) = &self.secondary {
            sink.record_request_transform(logical, physical);
        }
    }

    fn records_cloud_reader_attempts(&self) -> bool {
        self.secondary
            .as_ref()
            .is_some_and(|sink| sink.records_cloud_reader_attempts())
    }

    fn record_cloud_reader_attempt(&self, body_bytes: u64, failed: bool) {
        if let Some(sink) = &self.secondary {
            sink.record_cloud_reader_attempt(body_bytes, failed);
        }
    }

    fn records_read_lifecycle(&self) -> bool {
        self.secondary
            .as_ref()
            .is_some_and(|sink| sink.records_read_lifecycle())
    }

    fn record_read_started(&self, queue_time: std::time::Duration) {
        if let Some(sink) = &self.secondary {
            sink.record_read_started(queue_time);
        }
    }

    fn record_read_completed(&self, read_time: std::time::Duration) {
        if let Some(sink) = &self.secondary {
            sink.record_read_completed(read_time);
        }
    }

    fn record_aggregated_stats(&self, iops: u64, requests: u64, bytes_read: u64) {
        self.add(iops, requests, bytes_read);
        if let Some(sink) = &self.secondary {
            sink.record_aggregated_stats(iops, requests, bytes_read);
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScanStats {
    pub iops: u64,
    pub requests: u64,
    pub bytes_read: u64,
}

impl ScanStats {
    fn new(stats: &StatsCollector) -> Self {
        Self {
            iops: stats.iops(),
            requests: stats.requests(),
            bytes_read: stats.bytes_read(),
        }
    }
}

fn split_priority(priority: Option<u128>) -> (Option<u64>, Option<u64>) {
    priority
        .map(|priority| ((priority >> 64) as u64, priority as u64))
        .unzip()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SchedulerStateEvent {
    pub(super) queue_kind: &'static str,
    pub(super) io_capacity: u64,
    pub(super) iops_available: u64,
    pub(super) active_iops: u64,
    pub(super) pending_iops: u64,
    pub(super) pending_bytes: u64,
    pub(super) bytes_available: i64,
    pub(super) bytes_reserved: i64,
    pub(super) io_buffer_size_bytes: u64,
    pub(super) priorities_in_flight: u64,
    pub(super) no_backpressure: bool,
    pub(super) head_task_bytes: Option<u64>,
    pub(super) head_task_priority_high: Option<u64>,
    pub(super) head_task_priority_low: Option<u64>,
    pub(super) min_in_flight_priority_high: Option<u64>,
    pub(super) min_in_flight_priority_low: Option<u64>,
    pub(super) head_task_can_deliver: Option<bool>,
    pub(super) head_task_priority_bypass: Option<bool>,
    pub(super) head_task_blocked_by_iops: Option<bool>,
    pub(super) head_task_blocked_by_bytes: Option<bool>,
}

impl SchedulerStateEvent {
    fn trace(self, stats: ScanStats) {
        tracing::event!(
            target: SCHEDULER_STATE_EVENT_TARGET,
            tracing::Level::TRACE,
            queue_kind = self.queue_kind,
            scheduler_iops = stats.iops,
            scheduler_requests = stats.requests,
            scheduler_bytes_read = stats.bytes_read,
            io_capacity = self.io_capacity,
            iops_available = self.iops_available,
            active_iops = self.active_iops,
            pending_iops = self.pending_iops,
            pending_bytes = self.pending_bytes,
            bytes_available = self.bytes_available,
            bytes_reserved = self.bytes_reserved,
            io_buffer_size_bytes = self.io_buffer_size_bytes,
            priorities_in_flight = self.priorities_in_flight,
            no_backpressure = self.no_backpressure,
            head_task_bytes_present = self.head_task_bytes.is_some(),
            head_task_bytes = self.head_task_bytes.unwrap_or_default(),
            head_task_priority_high_present = self.head_task_priority_high.is_some(),
            head_task_priority_high = self.head_task_priority_high.unwrap_or_default(),
            head_task_priority_low_present = self.head_task_priority_low.is_some(),
            head_task_priority_low = self.head_task_priority_low.unwrap_or_default(),
            min_in_flight_priority_high_present = self.min_in_flight_priority_high.is_some(),
            min_in_flight_priority_high = self.min_in_flight_priority_high.unwrap_or_default(),
            min_in_flight_priority_low_present = self.min_in_flight_priority_low.is_some(),
            min_in_flight_priority_low = self.min_in_flight_priority_low.unwrap_or_default(),
            head_task_can_deliver_present = self.head_task_can_deliver.is_some(),
            head_task_can_deliver = self.head_task_can_deliver.unwrap_or(false),
            head_task_priority_bypass_present = self.head_task_priority_bypass.is_some(),
            head_task_priority_bypass = self.head_task_priority_bypass.unwrap_or(false),
            head_task_blocked_by_iops_present = self.head_task_blocked_by_iops.is_some(),
            head_task_blocked_by_iops = self.head_task_blocked_by_iops.unwrap_or(false),
            head_task_blocked_by_bytes_present = self.head_task_blocked_by_bytes.is_some(),
            head_task_blocked_by_bytes = self.head_task_blocked_by_bytes.unwrap_or(false),
            "Scheduler state"
        );
    }
}

pub(super) fn emit_scheduler_state_event(event: Option<SchedulerStateEvent>, stats: &IoStats) {
    if let Some(event) = event {
        event.trace(stats.snapshot());
    }
}

/// A shareable, cloneable handle to a set of cumulative I/O counters.
///
/// All clones share the same underlying counters.  This serves two purposes:
///
/// 1. It backs each [`ScanScheduler`]'s own running totals.
/// 2. It can be attached to an individual [`FileScheduler`] (via
///    [`FileScheduler::with_io_stats`]) as a *secondary* sink, so a caller can
///    measure the exact bytes/IOPS performed through that file handle for a
///    bounded scope (e.g. a single query) without disturbing the scheduler's
///    global totals.  Read the result back with [`IoStats::snapshot`].
#[derive(Debug, Clone)]
pub struct IoStats(Arc<StatsCollector>);

impl IoStats {
    pub fn new() -> Self {
        Self(Arc::new(StatsCollector::new()))
    }

    /// Create an [`IoStats`] counter that also forwards every I/O event
    /// (requests, range transforms, lifecycle callbacks, cloud attempts, and
    /// fragment selections) to a per-call `recorder`.
    ///
    /// ```
    /// use lance_io::scheduler::IoStats;
    ///
    /// let outer = IoStats::new();
    /// let per_call = IoStats::with_recorder(outer.recorder());
    /// per_call.record_request(&[0..16]);
    /// assert_eq!(per_call.snapshot().bytes_read, 16);
    /// assert_eq!(outer.snapshot().bytes_read, 16);
    /// ```
    pub fn with_recorder(recorder: Arc<dyn IoStatsRecorder>) -> Self {
        Self(Arc::new(StatsCollector {
            secondary: Some(recorder),
            ..StatsCollector::new()
        }))
    }

    /// Record a single completed request.  `request` holds the byte ranges as
    /// actually submitted to storage (post coalescing/splitting), so the counts
    /// reflect physical I/O.
    pub fn record_request(&self, request: &[Range<u64>]) {
        IoStatsRecorder::record_request(self.0.as_ref(), request);
    }

    /// Take an immutable snapshot of the current cumulative counters.
    pub fn snapshot(&self) -> ScanStats {
        ScanStats::new(self.0.as_ref())
    }

    /// Return this handle as a type-erased [`IoStatsRecorder`], suitable for
    /// attaching to a file reader (e.g. `FileReader::with_io_stats`).  The
    /// returned recorder shares the same underlying counters as `self`.
    pub fn recorder(&self) -> Arc<dyn IoStatsRecorder> {
        self.0.clone()
    }

    /// Add a snapshot of already-aggregated statistics into this sink.  Used to
    /// fold in I/O measured on a separate scheduler (e.g. the one-time reads
    /// performed while opening an index).
    pub fn add_scan_stats(&self, stats: &ScanStats) {
        IoStatsRecorder::record_aggregated_stats(
            self.0.as_ref(),
            stats.iops,
            stats.requests,
            stats.bytes_read,
        );
    }
}

impl Default for IoStats {
    fn default() -> Self {
        Self::new()
    }
}

enum IoQueueType {
    Standard(Arc<IoQueue>),
    Lite(Arc<lite::IoQueue>),
}

/// Controls how a scheduler handles an error from one physical I/O task in a
/// logical request that contains multiple tasks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SchedulerErrorMode {
    /// Preserve the existing backend behavior without proactively cancelling
    /// all tasks in the logical request as a group.
    #[default]
    BestEffort,
    /// Return the first observed error and cancel the remaining tasks belonging
    /// to the same logical request. Other requests are not cancelled.
    FailFast,
}

struct SubmitRequestOptions {
    bypass_backpressure: bool,
    error_mode: SchedulerErrorMode,
    extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    skip_sync_probe_idx: Option<usize>,
    sync_reservation: Option<SyncReadReservation>,
    batch_ranges: bool,
}

impl FromStr for SchedulerErrorMode {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "best_effort" => Ok(Self::BestEffort),
            "fail_fast" => Ok(Self::FailFast),
            _ => Err(Error::invalid_input(format!(
                "Invalid {SCHEDULER_ERROR_MODE_STORAGE_OPTION} value '{value}'. Valid values are: best_effort, fail_fast"
            ))),
        }
    }
}

/// An I/O scheduler which wraps a Storage and throttles the amount of
/// parallel I/O that can be run.
///
/// The ScanScheduler will cancel any outstanding I/O requests when it is dropped.
/// For this reason it should be kept alive until all I/O has finished.
///
/// Note: The 2.X file readers already do this so this is only a concern if you are
/// using the ScanScheduler directly.
pub struct ScanScheduler {
    tail_observer: Option<Arc<FileTailObserver>>,
    storage: Arc<Storage>,
    io_queue: IoQueueType,
    io_capacity: usize,
    stats: IoStats,
    error_mode: SchedulerErrorMode,
    io_buffer_size: u64,
}

/// Observe a footer read which the caller has already completed.
pub type FileTailObserver = dyn Fn(&Path, u64, &Bytes) + Send + Sync;

impl Debug for ScanScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanScheduler")
            .field("storage", &self.storage)
            .field("error_mode", &self.error_mode)
            .finish()
    }
}

struct Response {
    // `Option` so the caller can take the data out while the response (and its
    // backpressure refund on drop) stays intact.
    data: Option<Result<Vec<Bytes>>>,
    io_queue: Arc<IoQueue>,
    priority: u128,
    num_reqs: usize,
    num_bytes: u64,
    _sync_reservation: Option<SyncReadReservation>,
}

// Refund the batch's backpressure reservation when the response is dropped, be
// that on delivery or when a cancelled request's undelivered response is
// discarded.  This releases the budget even if the caller drops the future early.
impl Drop for Response {
    fn drop(&mut self) {
        drop(self.data.take());
        self.io_queue
            .on_bytes_consumed(self.num_bytes, self.priority, self.num_reqs);
    }
}

/// One large storage page for callers explicitly sizing per-slot buffers.
const MAX_BANDWIDTH_BYTES_PER_IO_THREAD: u64 = 32 * 1024 * 1024;

fn automatic_io_buffer_bytes(memory_limit: Option<u64>) -> u64 {
    // Leave room for concurrent reads, decode buffers, and caches. The lower
    // bound admits a large page and the upper bound preserves the cloud scan
    // window on machines with at least 64 GiB available to the process.
    let mib = 1 << 20;
    memory_limit.map_or(256 * mib, |limit| (limit / 32).clamp(32 * mib, 2048 * mib))
}

// A new scheduler reuses a recent observation. Read operations use the
// budget stored in their scheduler and never consult the sampler.
const BUDGET_SAMPLE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

#[derive(Default)]
struct AutomaticIoBudget(Mutex<Option<(Instant, u64)>>);

impl AutomaticIoBudget {
    fn get(
        &self,
        clock: impl FnOnce() -> Instant,
        read_limit: impl FnOnce() -> Option<u64>,
    ) -> u64 {
        let mut sample = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let now = clock();
        if let Some((sampled_at, bytes)) = *sample
            && now.duration_since(sampled_at) < BUDGET_SAMPLE_INTERVAL
        {
            return bytes;
        }
        let bytes = automatic_io_buffer_bytes(read_limit());
        *sample = Some((now, bytes));
        bytes
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    /// the # of bytes that can be buffered but not yet requested.
    /// This controls back pressure.  If data is not processed quickly enough then this
    /// buffer will fill up and the I/O loop will pause until the buffer is drained.
    pub io_buffer_size_bytes: u64,
    /// Whether to use the lite scheduler.
    ///
    /// - `Some(true)` forces the lite scheduler (e.g. from env var or programmatic).
    /// - `Some(false)` forces the standard scheduler.
    /// - `None` defers to the object store's preference (see [`Storage::prefers_lite_scheduler`]).
    pub use_lite_scheduler: Option<bool>,
}

impl SchedulerConfig {
    pub fn new(io_buffer_size_bytes: u64) -> Self {
        static USE_LITE_SCHEDULER: LazyLock<Option<bool>> = LazyLock::new(|| {
            std::env::var("LANCE_USE_LITE_SCHEDULER")
                .ok()
                .map(|v| str_is_truthy(v.trim()))
        });
        Self {
            io_buffer_size_bytes,
            use_lite_scheduler: *USE_LITE_SCHEDULER,
        }
    }

    /// Big enough for unit testing
    pub fn default_for_testing() -> Self {
        Self {
            io_buffer_size_bytes: 256 * 1024 * 1024,
            use_lite_scheduler: None,
        }
    }

    /// Automatic read-ahead budget for a new scheduler. Calls within one
    /// second reuse the most recent observation of the process's cgroup limit.
    pub fn default_io_buffer_bytes() -> u64 {
        static BUDGET: LazyLock<AutomaticIoBudget> = LazyLock::new(AutomaticIoBudget::default);
        BUDGET.get(Instant::now, lance_core::memory::cgroup_memory_limit_bytes)
    }

    /// Select the process default read-ahead budget.
    pub fn max_bandwidth(_store: &Storage) -> Self {
        Self::new(Self::default_io_buffer_bytes())
    }

    /// An explicit per-slot budget allowing a large storage page per request.
    /// Kept for callers that select both a slot count and its associated budget.
    pub fn max_bandwidth_bytes(io_parallelism: usize) -> u64 {
        MAX_BANDWIDTH_BYTES_PER_IO_THREAD
            .saturating_mul(io_parallelism.max(1) as u64)
            .min(i64::MAX as u64)
    }

    pub fn with_lite_scheduler(self) -> Self {
        Self {
            use_lite_scheduler: Some(true),
            ..self
        }
    }
}

impl ScanScheduler {
    /// Create a new scheduler with the given I/O capacity
    ///
    /// # Arguments
    ///
    /// * storage - the store to wrap
    /// * config - configuration settings for the scheduler
    ///
    /// The error mode is inherited from the object store's
    /// `scheduler_error_mode` storage option and defaults to `best_effort` when
    /// the option is absent. Fail-fast cancellation is scoped to the physical
    /// tasks of one logical request and does not affect other requests.
    pub fn new(storage: Arc<Storage>, config: SchedulerConfig) -> Arc<Self> {
        Self::new_inner(storage, config, None, None)
    }

    /// Create a scheduler with a caller-supplied request concurrency limit.
    ///
    /// This selects the standard scheduler because the lite scheduler does not
    /// enforce a request concurrency limit.
    pub fn new_with_io_parallelism(
        storage: Arc<Storage>,
        config: SchedulerConfig,
        io_parallelism: NonZeroU32,
    ) -> Arc<Self> {
        Self::new_inner(storage, config, Some(io_parallelism), None)
    }

    /// Observe the suffix fetched by an ordinary file-metadata read in this scan.
    /// The observer runs synchronously on the reader's task. A metadata-cache hit
    /// can skip the read, so callers must handle files for which it never runs.
    pub fn new_with_file_tail_observer(
        storage: Arc<Storage>,
        config: SchedulerConfig,
        observer: Arc<FileTailObserver>,
    ) -> Arc<Self> {
        Self::new_inner(storage, config, None, Some(observer))
    }

    fn new_inner(
        storage: Arc<Storage>,
        config: SchedulerConfig,
        io_parallelism: Option<NonZeroU32>,
        tail_observer: Option<Arc<FileTailObserver>>,
    ) -> Arc<Self> {
        let error_mode = storage.scheduler_error_mode();
        let requested_capacity = io_parallelism
            .map(|io_parallelism| io_parallelism.get() as usize)
            .unwrap_or_else(|| storage.io_parallelism());
        let store_io = storage.io_parallelism();
        let (io_capacity, per_file_io_capacity) =
            if storage.is_cloud() && requested_capacity > storage.default_io_parallelism() {
                if storage.has_explicit_io_parallelism() {
                    // Explicit store concurrency (`LANCE_IO_THREADS`,
                    // `StorageParams::io_parallelism`, or
                    // `with_io_parallelism`) must not be amplified above the
                    // configured limit, while still honoring any lower
                    // caller-supplied `io_parallelism` cap.
                    (requested_capacity.min(store_io), None)
                } else {
                    // Unmodified cloud defaults may scale aggregate IOPs
                    // across fragments while capping each individual file at
                    // `store_io` so one heavy fragment cannot monopolize all
                    // slots.
                    (requested_capacity, u32::try_from(store_io).ok())
                }
            } else {
                (requested_capacity, None)
            };
        let stats = IoStats::new();
        let use_lite = io_parallelism.is_none()
            && config
                .use_lite_scheduler
                .unwrap_or_else(|| storage.prefers_lite_scheduler());
        let io_queue = if use_lite {
            let io_queue = Arc::new(lite::IoQueue::new(
                io_capacity as u64,
                config.io_buffer_size_bytes,
                stats.clone(),
            ));
            IoQueueType::Lite(io_queue)
        } else {
            let io_queue = Arc::new(IoQueue::new_with_per_file_capacity(
                io_capacity as u32,
                per_file_io_capacity,
                config.io_buffer_size_bytes,
                stats.clone(),
            ));
            let io_queue_clone = io_queue.clone();
            // Best we can do here is fire and forget.  If the I/O loop is still running when the scheduler is
            // dropped we can't wait for it to finish or we'd block a tokio thread.  We could spawn a blocking task
            // to wait for it to finish but that doesn't seem helpful.
            lance_core::utils::tokio::spawn(async move { run_io_loop(io_queue_clone).await });
            IoQueueType::Standard(io_queue)
        };
        let scheduler = Arc::new(Self {
            tail_observer,
            storage,
            io_queue,
            io_capacity,
            stats,
            error_mode,
            io_buffer_size: config.io_buffer_size_bytes,
        });
        // The scheduler rather than its queue: a lite queue keeps the
        // reservations of the reads its closing scheduler cancelled until
        // their handles are dropped.
        register_component(Component::IoScheduler, &scheduler, Self::reserved_bytes);
        scheduler
    }

    /// Configured read-ahead budget in bytes, with zero disabling backpressure.
    pub fn io_buffer_size(&self) -> u64 {
        self.io_buffer_size
    }

    /// Bytes this scheduler admitted for reading that its callers have not
    /// received yet. Priority reads can take it past the I/O buffer size, and
    /// reads that bypass backpressure are not counted. A scheduler without an
    /// I/O buffer size applies no backpressure and reports 0: the standard
    /// queue does not account its reads then, so neither queue reports them.
    fn reserved_bytes(&self) -> u64 {
        if self.io_buffer_size == 0 {
            return 0;
        }
        match &self.io_queue {
            IoQueueType::Standard(io_queue) => io_queue.reserved_bytes(),
            IoQueueType::Lite(io_queue) => io_queue.reserved_bytes(),
        }
    }

    /// Open a file for reading
    ///
    /// # Arguments
    ///
    /// * path - the path to the file to open
    /// * base_priority - the base priority for I/O requests submitted to this file scheduler
    ///   this will determine the upper 64 bits of priority (the lower 64 bits
    ///   come from `submit_request` and `submit_single`)
    pub async fn open_file_with_priority(
        self: &Arc<Self>,
        path: &Path,
        base_priority: u64,
        file_size_bytes: &CachedFileSize,
    ) -> Result<FileScheduler> {
        let file_size_bytes = if let Some(size) = file_size_bytes.get() {
            u64::from(size)
        } else {
            let size = self.storage.size(path).await?;
            if let Some(size) = NonZero::new(size) {
                file_size_bytes.set(size);
            }
            size
        };
        let reader = self
            .storage
            .open_with_size_u64(path, file_size_bytes)
            .await?;
        let block_size = self.storage.block_size() as u64;
        let max_iop_size = self.storage.max_iop_size();
        Ok(FileScheduler {
            reader: reader.into(),
            has_store_prefix: true,
            file_size: Some(file_size_bytes),
            block_size,
            has_explicit_block_size: self.storage.has_explicit_block_size(),
            root: self.clone(),
            base_priority,
            max_iop_size,
            bypass_backpressure: false,
            extra_stats: None,
            metadata_read_size: None,
            request_planner: None,
            disable_prefetch: false,
            allow_cloud_burst_coalescing: false,
            payload_read_budget: None,
        })
    }

    /// Open a file with a default priority of 0
    ///
    /// See [`Self::open_file_with_priority`] for more information on the priority
    pub async fn open_file(
        self: &Arc<Self>,
        path: &Path,
        file_size_bytes: &CachedFileSize,
    ) -> Result<FileScheduler> {
        self.open_file_with_priority(path, 0, file_size_bytes).await
    }

    /// Open a range reader even when the object fits in one store block.
    /// Requests can merge adjacent ranges without reading the intervening bytes
    /// of disjoint ranges.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_io::scheduler::ScanScheduler;
    /// # use lance_io::storage::Path;
    /// # async fn example(scheduler: Arc<ScanScheduler>, path: Path) -> lance_core::Result<()> {
    /// let file = scheduler.open_file_for_ranges(&path).await?;
    /// let header = file.submit_single(0..8, 0).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn open_file_for_ranges(self: &Arc<Self>, path: &Path) -> Result<FileScheduler> {
        let reader = self.storage.open(path).await?;
        let mut file = self.open_reader(reader.into()).with_block_size(0);
        file.has_store_prefix = true;
        Ok(file)
    }

    /// Open a range reader whose physical payloads receive a fallible charge.
    #[doc(hidden)]
    pub async fn open_file_with_payload_read_budget(
        self: &Arc<Self>,
        path: &Path,
        base_priority: u64,
        size: &CachedFileSize,
        budget: Arc<dyn PayloadReadBudget>,
    ) -> Result<FileScheduler> {
        let file_size = size.get().map(u64::from);
        let reader = self
            .storage
            .open_admitted_range_reader(path, file_size)
            .await?;
        let mut file = self.open_reader(reader.into()).with_priority(base_priority);
        file.file_size = file_size;
        file.with_payload_read_budget(budget)
    }

    /// Open a [`FileScheduler`] over an already-open [`Reader`].
    ///
    /// Unlike [`Self::open_file`], this skips the path lookup and size probe and
    /// schedules I/O against `reader` directly. This is useful when the reader
    /// was produced outside the scheduler's object store (e.g. a spill file
    /// opened via [`crate::spill::Spill::reader`]), since a bare `Reader`
    /// cannot otherwise drive a v2 `FileReader` (which needs a scheduler).
    ///
    /// Uses a base priority of 0; chain [`FileScheduler::with_priority`] to set
    /// a different one.
    pub fn open_reader(self: &Arc<Self>, reader: Arc<dyn Reader>) -> FileScheduler {
        FileScheduler {
            reader,
            has_store_prefix: false,
            file_size: None,
            block_size: self.storage.block_size() as u64,
            has_explicit_block_size: self.storage.has_explicit_block_size(),
            root: self.clone(),
            base_priority: 0,
            max_iop_size: self.storage.max_iop_size(),
            bypass_backpressure: false,
            extra_stats: None,
            metadata_read_size: None,
            request_planner: None,
            disable_prefetch: false,
            allow_cloud_burst_coalescing: false,
            payload_read_budget: None,
        }
    }

    fn do_submit_request(
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        tx: oneshot::Sender<Response>,
        priority: u128,
        io_queue: &Arc<IoQueue>,
        options: SubmitRequestOptions,
    ) -> CancelQueuedReadsOnDrop {
        let batches = if options.batch_ranges {
            group_ranges_for_reader(reader.as_ref(), request, options.skip_sync_probe_idx)
        } else {
            request.into_iter().map(|range| smallvec![range]).collect()
        };
        let num_ranges: usize = batches.iter().map(|batch| batch.len()).sum();
        let request_cancellation = Arc::new(RequestCancellation::new(options.error_mode));

        let when_all_io_done = move |bytes_and_permits| {
            // We don't care if the receiver has given up so discard the result
            let _ = tx.send(bytes_and_permits);
        };

        let dest = Arc::new(Mutex::new(Box::new(MutableBatch::new(
            when_all_io_done,
            num_ranges as u32,
            priority,
            options.bypass_backpressure,
            options.sync_reservation,
            io_queue.clone(),
        ))));

        let reader_path = Arc::new(reader.path().clone());
        let mut task_idx = 0usize;
        for iop in batches {
            let num_task_ranges = iop.len();
            let task_start_idx = task_idx;
            task_idx += num_task_ranges;
            let dest = dest.clone();
            let io_queue_clone = io_queue.clone();
            let task_cancellation = request_cancellation.clone();
            let callback_cancellation = request_cancellation
                .is_fail_fast
                .then(|| request_cancellation.clone());
            let callback_path = reader_path.clone();
            let num_bytes = iop.iter().map(|range| range.end - range.start).sum();
            let skip_sync_probe = options.skip_sync_probe_idx == Some(task_start_idx);
            let task = IoTask {
                reader: reader.clone(),
                to_read: iop,
                priority,
                bypass_backpressure: options.bypass_backpressure,
                skip_sync_probe,
                when_done: Box::new(move |data, was_admitted| {
                    let has_error = data.is_err();
                    let is_fail_fast = callback_cancellation.is_some();
                    if was_admitted && !is_fail_fast {
                        io_queue_clone.on_iop_complete(&callback_path);
                    }
                    {
                        let mut dest = dest.lock().unwrap();
                        let chunk = DataChunk {
                            data,
                            task_idx: task_start_idx,
                            num_ranges: num_task_ranges,
                            num_bytes: if was_admitted { num_bytes } else { 0 },
                            was_admitted,
                        };
                        dest.deliver_data(chunk);
                    }

                    if let Some(request_cancellation) = &callback_cancellation
                        && has_error
                        && was_admitted
                        && request_cancellation.fail()
                    {
                        io_queue_clone.cancel_pending_for_request(
                            request_cancellation,
                            QueuedReadCancellation::RelatedFailure,
                        );
                    }

                    if was_admitted && is_fail_fast {
                        io_queue_clone.on_iop_complete(&callback_path);
                    }
                }),
                request_cancellation: task_cancellation,
                observation: ReadObservation::pending(options.extra_stats.as_ref()),
                extra_stats: options.extra_stats.clone(),
            };
            io_queue.push(task);
        }

        CancelQueuedReadsOnDrop {
            io_queue: io_queue.clone(),
            request_cancellation: Some(Arc::downgrade(&request_cancellation)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_request_standard(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        io_queue: &Arc<IoQueue>,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
        skip_sync_probe_idx: Option<usize>,
        sync_reservation: Option<SyncReadReservation>,
        batch_ranges: bool,
    ) -> (
        CancelQueuedReadsOnDrop,
        impl Future<Output = Result<Vec<Bytes>>> + Send + use<>,
    ) {
        let (tx, rx) = oneshot::channel::<Response>();
        let cancel_queued = Self::do_submit_request(
            reader,
            request,
            tx,
            priority,
            io_queue,
            SubmitRequestOptions {
                bypass_backpressure,
                error_mode: self.error_mode,
                extra_stats,
                skip_sync_probe_idx,
                sync_reservation,
                batch_ranges,
            },
        );
        let response = rx.map(|wrapped_rsp| {
            // A cancel error can't occur: the sender always sends before dropping.
            // The reservation is refunded on `Response` drop, so just take the data.
            let mut rsp = wrapped_rsp.unwrap();
            rsp.data.take().unwrap()
        });
        (cancel_queued, response)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_request_lite(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        io_queue: &Arc<lite::IoQueue>,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
        skip_sync_probe_idx: Option<usize>,
        sync_reservation: Option<SyncReadReservation>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        let error_mode = self.error_mode;
        let batches = group_ranges_for_reader(reader.as_ref(), request, skip_sync_probe_idx);
        let total_ranges: usize = batches.iter().map(|batch| batch.len()).sum();
        let mut offsets = Vec::with_capacity(batches.len());
        let mut offset = 0usize;
        for batch in &batches {
            offsets.push(offset);
            offset += batch.len();
        }
        // It's important that we submit all requests _before_ we await anything
        let maybe_tasks = batches
            .into_iter()
            .enumerate()
            .map(|(batch_idx, batch)| {
                let reader = reader.clone();
                let queue = io_queue.clone();
                let mut observation = ReadObservation::pending(extra_stats.as_ref());
                let task_stats = extra_stats.clone();
                let skip_sync_probe = skip_sync_probe_idx == Some(offsets[batch_idx]);
                let num_bytes: u64 = batch.iter().map(|range| range.end - range.start).sum();
                let run_fn = Box::new(move || {
                    let has_data = batch.iter().any(|range| range.start != range.end);
                    if has_data && let Some(observation) = observation.as_mut() {
                        observation.start();
                    }
                    // Lite is the io_uring path: constructing its reader future
                    // submits the read, so lifecycle and IOPS accounting begin at
                    // admission even if BestEffort polls the result later.
                    let bytes_fut = start_read_batch(reader, batch, task_stats, skip_sync_probe);
                    async move {
                        let _observation_guard = observation;
                        bytes_fut.await
                    }
                    .boxed()
                });
                queue.submit_batch(num_bytes, priority, run_fn, bypass_backpressure)
            })
            .collect::<Result<Vec<_>>>();
        match maybe_tasks {
            Ok(tasks) => async move {
                let _sync_reservation = sync_reservation;
                if error_mode == SchedulerErrorMode::BestEffort {
                    let mut results = Vec::with_capacity(total_ranges);
                    for task in tasks {
                        results.extend(task.await?);
                    }
                    return Ok(results);
                }

                let mut results = vec![Bytes::new(); total_ranges];
                let mut pending_tasks: FuturesUnordered<_> = tasks
                    .into_iter()
                    .enumerate()
                    .map(|(batch_idx, task)| async move { (batch_idx, task.await) })
                    .collect();
                while let Some((batch_idx, result)) = pending_tasks.next().await {
                    let batch = result?;
                    let start = offsets[batch_idx];
                    if start + batch.len() > results.len() {
                        return Err(Error::internal(format!(
                            "I/O batch returned {} ranges beyond request size {total_ranges}",
                            batch.len()
                        )));
                    }
                    results[start..start + batch.len()].clone_from_slice(&batch);
                }
                Ok(results)
            }
            .boxed(),
            Err(e) => async move { Err(e) }.boxed(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_request_with_stats(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
        skip_sync_probe_idx: Option<usize>,
        sync_reservation: Option<SyncReadReservation>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        match &self.io_queue {
            IoQueueType::Standard(io_queue) => {
                let (mut cancel_queued, response) = self.submit_request_standard(
                    reader,
                    request,
                    priority,
                    io_queue,
                    bypass_backpressure,
                    extra_stats,
                    skip_sync_probe_idx,
                    sync_reservation,
                    true,
                );
                Either::Left(async move {
                    let result = response.await;
                    cancel_queued.disarm();
                    result
                })
            }
            IoQueueType::Lite(io_queue) => {
                futures::future::Either::Right(self.submit_request_lite(
                    reader,
                    request,
                    priority,
                    io_queue,
                    bypass_backpressure,
                    extra_stats,
                    skip_sync_probe_idx,
                    sync_reservation,
                ))
            }
        }
    }

    pub fn submit_request(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        bypass_backpressure: bool,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        match validate_buffered_ranges(&request) {
            Ok(()) => Either::Right(self.submit_request_with_stats(
                reader,
                request,
                priority,
                bypass_backpressure,
                None,
                None,
                None,
            )),
            Err(error) => Either::Left(std::future::ready(Err(error))),
        }
    }

    pub fn stats(&self) -> ScanStats {
        self.stats.snapshot()
    }

    /// Whether the underlying storage supports whole-page reads without the
    /// default chunk split.
    pub fn supports_whole_page_reads(&self) -> bool {
        self.storage.supports_whole_page_reads()
    }

    /// Maximum single range read size configured for the underlying storage.
    pub fn max_iop_size(&self) -> u64 {
        self.storage.max_iop_size()
    }

    /// Whether this scheduler uses the lite queue, which cannot admit payload
    /// reads against a [`PayloadReadBudget`].
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_io::{storage::Storage, scheduler::{ScanScheduler, SchedulerConfig}};
    /// let config = SchedulerConfig::default_for_testing().with_lite_scheduler();
    /// let scheduler = ScanScheduler::new(Arc::new(Storage::memory()), config);
    /// assert!(scheduler.uses_lite_scheduler());
    /// ```
    pub fn uses_lite_scheduler(&self) -> bool {
        matches!(self.io_queue, IoQueueType::Lite(_))
    }
}

impl Drop for ScanScheduler {
    fn drop(&mut self) {
        // If the user is dropping the ScanScheduler then they _should_ be done with I/O.  This can happen
        // even when I/O is in progress if, for example, the user is dropping a scan mid-read because they found
        // the data they wanted (limit after filter or some other example).
        //
        // Closing the I/O queue will cancel any requests that have not yet been sent to the I/O loop.  However,
        // it will not terminate the I/O loop itself.  This is to help prevent deadlock and ensure that all I/O
        // requests that are submitted will terminate.
        //
        // In theory, this isn't strictly necessary, as callers should drop any task expecting I/O before they
        // drop the scheduler.  In practice, this can be difficult to do, and it is better to spend a little bit
        // of time letting the I/O loop drain so that we can avoid any potential deadlocks.
        match &self.io_queue {
            IoQueueType::Standard(io_queue) => io_queue.close(),
            IoQueueType::Lite(io_queue) => io_queue.close(),
        }
    }
}

/// Fallible admission for the payload buffers of a file read.
#[doc(hidden)]
pub trait PayloadReadBudget: Debug + Send + Sync {
    /// Charge the given byte count before submitting the read. The charge
    /// must be released when the returned owner is dropped.
    fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>>;
}

struct ReservedReadBytes {
    bytes: Bytes,
    _reservation: Arc<dyn Send + Sync>,
}

impl AsRef<[u8]> for ReservedReadBytes {
    fn as_ref(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}

/// A throttled file reader
#[derive(Clone, Debug)]
pub struct FileScheduler {
    reader: Arc<dyn Reader>,
    has_store_prefix: bool,
    /// Size of the file in bytes, when it was known at open.
    file_size: Option<u64>,
    root: Arc<ScanScheduler>,
    block_size: u64,
    has_explicit_block_size: bool,
    base_priority: u64,
    max_iop_size: u64,
    bypass_backpressure: bool,
    /// Optional secondary statistics sink.  When set, every request submitted
    /// through this handle is also recorded here, in addition to the
    /// scheduler's global totals.  Used to measure per-scope I/O.
    extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    metadata_read_size: Option<NonZero<usize>>,
    /// When set, a request's ranges become reads by this planner's plan
    /// instead of by merging ranges at most `block_size` apart.
    request_planner: Option<Arc<RequestPlanner>>,
    disable_prefetch: bool,
    /// Opt-in flag enabling guarded cloud burst coalescing for decoded tabular
    /// page-data reads that immediately consume and drop raw buffers, leaving
    /// direct `FileScheduler` callers, cached page initialization, and raw
    /// slice APIs untouched.
    allow_cloud_burst_coalescing: bool,
    payload_read_budget: Option<Arc<dyn PayloadReadBudget>>,
}

fn is_close_together(range1: &Range<u64>, range2: &Range<u64>, block_size: u64) -> bool {
    // Note that range1.end <= range2.start is possible (e.g. when decoding string arrays)
    // A gap from `FileScheduler::with_block_size` may be as large as `u64::MAX`.
    range2.start <= range1.end.saturating_add(block_size)
}

fn is_overlapping(range1: &Range<u64>, range2: &Range<u64>) -> bool {
    range1.start < range2.end && range2.start < range1.end
}

/// Maximum inter-range gap (256 KiB) bridged when a single cloud request
/// saturates the scheduler's I/O concurrency (`> CLOUD_BURST_MIN_WAVES * io_capacity`
/// ranges after baseline `block_size` coalescing).
///
/// On high-latency cloud object stores (e.g. S3 ~25 ms RTT, 64 concurrent
/// connections), once a request queues multiple waves behind `io_capacity`,
/// eliminating one GET saves ~`RTT / io_capacity` (~0.39 ms) of wall latency
/// plus per-request CPU and billing overhead. Up to 256 KiB (~0.32 ms at
/// ~800 MB/s aggregate download rate), bridging the smallest gaps first cuts
/// multi-wave latency while keeping wire amplification bounded.
const CLOUD_BURST_COALESCE_MAX_GAP: u64 = 256 * 1024;

/// Maximum span (1 MiB) of a range produced by cloud burst coalescing.
///
/// Caps per-GET download time so coalescing never creates multi-megabyte
/// tail-latency stragglers on a single connection.
const CLOUD_BURST_COALESCE_MAX_SPAN: u64 = 1024 * 1024;

/// Maximum read-amplification factor (`4x`) relative to the baseline bytes of
/// coalesce-eligible ranges (`len <= max_span`).
///
/// Caps total bridged gap bytes to at most `3x` the eligible baseline payload so
/// sparse tiny-range reads (such as `512 × 1 KiB` slices spaced `256 KiB` apart
/// via `BlobFile::read_ranges` or sparse tabular takes) cannot trigger extreme
/// wire amplification.
const CLOUD_BURST_MAX_READ_AMPLIFICATION: u64 = 4;

/// Minimum fraction of post-split physical reads (`15%`) that cloud burst
/// coalescing must eliminate to commit its merges.
///
/// Sparse bursts where fewer than 15% of gaps fall within `256 KiB` (such as
/// page-metadata initialization headers separated by multi-megabyte data pages
/// during a full scan) save at most ~1 wave while turning tiny metadata GETs
/// into larger reads. Skipping those low-yield merges preserves exact baseline
/// scan performance.
const CLOUD_BURST_MIN_REDUCTION_NUM: u64 = 3;
const CLOUD_BURST_MIN_REDUCTION_DEN: u64 = 20;

/// Minimum wave depth (`4 * io_capacity`) required before cloud burst
/// coalescing engages, and the floor below which it stops merging.
///
/// Below 4 waves (`<= 256` GETs at default `io_capacity = 64`), reads already
/// complete in a handful of round trips where a single slower coalesced GET
/// can offset the wave reduction. Above 4 waves, wall latency is dominated by
/// sequential RTT queueing behind `io_capacity`. This keeps small/medium takes,
/// multimodal blob reads, and sequential scans completely untouched while
/// ensuring coalescing never starves the store's parallel connection pool.
const CLOUD_BURST_MIN_WAVES: usize = 4;

/// Merges sorted ranges that are at most `block_size` apart into one read.
fn coalesce_requests(request: &[Range<u64>], block_size: u64) -> Vec<Range<u64>> {
    let mut merged_requests = Vec::with_capacity(request.len());
    if let Some((first, rest)) = request.split_first() {
        let mut curr_interval = first.clone();
        for req in rest {
            if is_close_together(&curr_interval, req, block_size) {
                curr_interval.end = curr_interval.end.max(req.end);
            } else {
                merged_requests.push(curr_interval);
                curr_interval = req.clone();
            }
        }
        merged_requests.push(curr_interval);
    }
    merged_requests
}

/// Secondary smallest-gap-first coalescing for cloud requests that exceed
/// `min_requests` physical reads after baseline `block_size` coalescing.
///
/// Bridges adjacent non-empty ranges whose gap is at most `max_gap` in
/// ascending gap order while enforcing five invariants:
/// - remaining non-empty request count never drops below `min_requests`;
/// - no merged range exceeds `max_span.min(max_iop)`;
/// - bridged gap bytes never exceed `(CLOUD_BURST_MAX_READ_AMPLIFICATION - 1)`
///   times the baseline bytes of coalesce-eligible (`len <= max_span`) ranges;
/// - when `byte_budget > 0`, total planned bytes never exceed `byte_budget`;
/// - merges are committed only when post-split physical reads drop by at least
///   `15%`.
fn coalesce_cloud_burst_requests(
    merged: Vec<Range<u64>>,
    max_gap: u64,
    max_span: u64,
    max_iop: u64,
    min_requests: usize,
    byte_budget: u64,
) -> Vec<Range<u64>> {
    let max_span = max_span.min(max_iop);
    if max_span == 0 {
        return merged;
    }

    let mut non_empty_count = 0usize;
    let mut total_physical_iops = 0u64;
    let mut total_bytes = 0u64;
    let mut eligible_bytes = 0u64;
    for range in &merged {
        if range.is_empty() {
            continue;
        }
        let len = range.end - range.start;
        non_empty_count += 1;
        total_physical_iops = total_physical_iops.saturating_add(len.div_ceil(max_iop));
        total_bytes = total_bytes.saturating_add(len);
        if len <= max_span {
            eligible_bytes = eligible_bytes.saturating_add(len);
        }
    }
    if non_empty_count <= min_requests {
        return merged;
    }
    if byte_budget > 0 && total_bytes >= byte_budget {
        return merged;
    }
    let max_gap_bytes = eligible_bytes.saturating_mul(CLOUD_BURST_MAX_READ_AMPLIFICATION - 1);

    let n = merged.len();
    let mut candidate_gaps = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n - 1 {
        let left = &merged[i];
        let right = &merged[i + 1];
        if left.is_empty() || right.is_empty() {
            continue;
        }
        let gap = right.start.saturating_sub(left.end);
        let combined_span = right.end.saturating_sub(left.start);
        if gap <= max_gap && combined_span <= max_span {
            candidate_gaps.push((gap, i));
        }
    }
    if candidate_gaps.is_empty() {
        return merged;
    }
    candidate_gaps.sort_unstable();

    let starts: Vec<u64> = merged.iter().map(|r| r.start).collect();
    let mut ends: Vec<u64> = merged.iter().map(|r| r.end).collect();
    let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
    let mut root_left: Vec<usize> = (0..n).collect();

    fn find_left(parent: &mut [usize], mut idx: usize) -> usize {
        while parent[idx] != idx {
            parent[idx] = parent[parent[idx]];
            idx = parent[idx];
        }
        idx
    }

    let mut added_gap_bytes = 0u64;
    let mut remaining_non_empty = non_empty_count;
    for (gap, i) in candidate_gaps {
        if remaining_non_empty <= min_requests {
            break;
        }
        if added_gap_bytes.saturating_add(gap) > max_gap_bytes {
            // Candidate gaps are sorted ascending, so no later gap can fit.
            break;
        }
        if byte_budget > 0 && total_bytes.saturating_add(gap) > byte_budget {
            // Candidate gaps are sorted ascending, so no later gap can fit.
            break;
        }
        let left = find_left(&mut root_left, i);
        let Some(right) = next[left] else {
            continue;
        };
        let combined_span = ends[right].saturating_sub(starts[left]);
        if combined_span > max_span {
            continue;
        }
        ends[left] = ends[right];
        next[left] = next[right];
        root_left[right] = left;
        added_gap_bytes = added_gap_bytes.saturating_add(gap);
        total_bytes = total_bytes.saturating_add(gap);
        remaining_non_empty -= 1;
    }

    let saved = non_empty_count - remaining_non_empty;
    if (saved as u64).saturating_mul(CLOUD_BURST_MIN_REDUCTION_DEN)
        < total_physical_iops.saturating_mul(CLOUD_BURST_MIN_REDUCTION_NUM)
    {
        return merged;
    }

    let mut result = Vec::with_capacity(n - saved);
    let mut cur = Some(0);
    while let Some(idx) = cur {
        result.push(starts[idx]..ends[idx]);
        cur = next[idx];
    }
    result
}

/// The reads `planner` plans for sorted ranges. Overlapping ranges share bytes
/// at no cost, so they are planned as their union; touching ranges stay apart
/// for the planner to decide. A request with an empty range, or one the
/// planner rejects, falls back to [`coalesce_requests`].
fn planned_requests(
    planner: &RequestPlanner,
    request: &[Range<u64>],
    block_size: u64,
) -> Vec<Range<u64>> {
    if request.len() < 2 || request.iter().any(Range::is_empty) {
        return coalesce_requests(request, block_size);
    }
    let mut intervals: Vec<Range<u64>> = Vec::with_capacity(request.len());
    for range in request {
        match intervals.last_mut() {
            Some(last) if range.start < last.end => last.end = last.end.max(range.end),
            _ => intervals.push(range.clone()),
        }
    }
    match planner.plan(&intervals) {
        Ok(plan) => plan.ranges,
        Err(err) => {
            log::warn!("request planner failed, coalescing ranges instead: {err}");
            coalesce_requests(request, block_size)
        }
    }
}

/// Maximum size of a single coalesced range served synchronously via
/// [`FileScheduler::submit_request_or_sync`] or
/// [`FileScheduler::try_submit_single_range_sync`]. Larger reads (such as
/// multi-megabyte full-scan pages) stay on the async I/O scheduler so reads
/// execute concurrently across worker threads and overlap with batch decoding.
const MAX_SYNC_IOP_BYTES: u64 = 512 * 1024;
/// Maximum total bytes across all coalesced ranges in a single synchronous
/// request batch.
const MAX_SYNC_TOTAL_BYTES: u64 = 4 * 1024 * 1024;

enum SyncReservationInner {
    Standard {
        io_queue: Arc<IoQueue>,
        num_bytes: u64,
        priority: u128,
    },
    Lite {
        io_queue: Arc<lite::IoQueue>,
        reservation: lite::BackpressureReservation,
    },
}

/// Holds a non-blocking backpressure reservation for bytes read synchronously
/// via [`FileScheduler::submit_request_or_sync`].
///
/// Dropping this reservation refunds the reserved bytes back to the scan
/// scheduler so waiting asynchronous reads can proceed.
pub struct SyncReadReservation {
    inner: Option<SyncReservationInner>,
}

impl Debug for SyncReadReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncReadReservation")
            .field("active", &self.inner.is_some())
            .finish()
    }
}

impl SyncReadReservation {
    /// Creates an empty reservation that does not track any backpressure budget.
    pub fn noop() -> Self {
        Self { inner: None }
    }
}

impl Drop for SyncReadReservation {
    fn drop(&mut self) {
        match self.inner.take() {
            Some(SyncReservationInner::Standard {
                io_queue,
                num_bytes,
                priority,
            }) => io_queue.release_sync_reservation(num_bytes, priority),
            Some(SyncReservationInner::Lite {
                io_queue,
                reservation,
            }) => io_queue.release_sync_reservation(reservation),
            None => {}
        }
    }
}

/// Outcome of [`FileScheduler::submit_request_or_sync`].
pub enum SubmittedRequest {
    /// Every coalesced physical read completed synchronously without entering
    /// the async I/O queue. Keep the [`SyncReadReservation`] alive until the
    /// bytes are consumed (or dropped on cancellation) so scan backpressure
    /// stays enforced.
    Ready(Result<Vec<Bytes>>, SyncReadReservation),
    /// At least one physical read could not be served synchronously (or
    /// backpressure prevented synchronous admission). Any prefix ranges that
    /// already completed synchronously are reused without re-reading.
    Pending(BoxFuture<'static, Result<Vec<Bytes>>>),
}

fn record_sync_read_lifecycle(
    stats: Option<&Arc<dyn IoStatsRecorder>>,
    started_at: Option<Instant>,
) {
    if let (Some(stats), Some(started_at)) = (stats, started_at) {
        stats.record_read_started(Duration::ZERO);
        stats.record_read_completed(started_at.elapsed());
    }
}

/// Minimum dead gap bytes inside a single fetched buffer before
/// [`slice_request_bytes`] compacts live slices into a tighter allocation so
/// bridged gap bytes from coalescing are not retained until downstream decoding
/// completes.
const COMPACT_MIN_WASTE_BYTES: usize = 64 * 1024;

fn flush_pending_slices(
    bytes_slot: &mut Bytes,
    pending_slices: &mut Vec<(usize, usize, usize)>,
    final_bytes: &mut [Bytes],
) {
    if pending_slices.is_empty() {
        *bytes_slot = Bytes::new();
        return;
    }
    let raw = std::mem::take(bytes_slot);
    let updated_len = raw.len();
    let live_bytes: usize = pending_slices
        .iter()
        .map(|&(_, start, end)| end - start)
        .sum();
    if updated_len.saturating_sub(live_bytes) >= COMPACT_MIN_WASTE_BYTES
        && live_bytes.saturating_mul(2) <= updated_len
    {
        let mut compacted = Vec::with_capacity(live_bytes);
        for &(_, start, end) in pending_slices.iter() {
            compacted.extend_from_slice(&raw[start..end]);
        }
        drop(raw);
        let compacted = Bytes::from(compacted);
        let mut offset = 0;
        for &(slot, start, end) in pending_slices.iter() {
            let len = end - start;
            final_bytes[slot] = compacted.slice(offset..offset + len);
            offset += len;
        }
    } else {
        for &(slot, start, end) in pending_slices.iter() {
            final_bytes[slot] = raw.slice(start..end);
        }
    }
    pending_slices.clear();
}

fn slice_request_bytes(
    request: &[Range<u64>],
    updated_requests: &[Range<u64>],
    mut bytes_vec: Vec<Bytes>,
) -> Vec<Bytes> {
    let mut updated_index = 0;
    let mut orig_index = 0;
    let mut final_bytes = vec![Bytes::new(); request.len()];
    let mut pending_slices: Vec<(usize, usize, usize)> = Vec::new();
    while (updated_index < updated_requests.len()) && (orig_index < request.len()) {
        let updated_range = &updated_requests[updated_index];
        let orig_range = &request[orig_index];

        if orig_range.is_empty() {
            final_bytes[orig_index] = Bytes::new();
            orig_index += 1;
        } else if is_overlapping(updated_range, orig_range) {
            // Undo coalescing and splitting performed before submission.
            let start = (orig_range.start - updated_range.start) as usize;
            if orig_range.end <= updated_range.end {
                let end = (orig_range.end - updated_range.start) as usize;
                pending_slices.push((orig_index, start, end));
            } else {
                let orig_size = orig_range.end - orig_range.start;
                let mut merged_bytes = Vec::with_capacity(orig_size as usize);
                merged_bytes.extend_from_slice(&bytes_vec[updated_index][start..]);
                let mut copy_offset = merged_bytes.len() as u64;
                // Later ranges may overlap this one, so keep their search
                // cursor at this range's first chunk while copying its tail.
                let mut copy_index = updated_index;
                while copy_offset < orig_size {
                    copy_index += 1;
                    let next_range = &updated_requests[copy_index];
                    let bytes_to_take =
                        (orig_size - copy_offset).min(next_range.end - next_range.start);
                    merged_bytes
                        .extend_from_slice(&bytes_vec[copy_index][0..bytes_to_take as usize]);
                    copy_offset += bytes_to_take;
                }
                final_bytes[orig_index] = Bytes::from(merged_bytes);
            }
            orig_index += 1;
        } else {
            flush_pending_slices(
                &mut bytes_vec[updated_index],
                &mut pending_slices,
                &mut final_bytes,
            );
            updated_index += 1;
        }
    }
    if updated_index < bytes_vec.len() {
        flush_pending_slices(
            &mut bytes_vec[updated_index],
            &mut pending_slices,
            &mut final_bytes,
        );
    }
    final_bytes.truncate(orig_index);
    final_bytes
}

impl FileScheduler {
    /// Forward a completed footer read to the optional scan-scoped observer.
    pub fn observe_file_tail(&self, size: u64, tail: &Bytes) {
        if let Some(observer) = &self.root.tail_observer {
            observer(self.reader.path(), size, tail);
        }
    }

    fn plan_and_split_requests(&self, request: &[Range<u64>]) -> Vec<Range<u64>> {
        let max_iop = self.max_iop_size.min(isize::MAX as u64).max(1);
        let merged_requests = match &self.request_planner {
            Some(planner) => planned_requests(planner, request, self.block_size),
            None => {
                let merged = coalesce_requests(request, self.block_size);
                if self.allow_cloud_burst_coalescing
                    && matches!(self.root.io_queue, IoQueueType::Standard(_))
                    && self.root.storage.is_cloud()
                    && self.root.storage.scheme() != "file-object-store"
                    && !self.has_explicit_block_size
                    && !self.disable_prefetch
                    && self.block_size < CLOUD_BURST_COALESCE_MAX_GAP
                {
                    let per_file_capacity = self
                        .root
                        .io_capacity
                        .min(self.root.storage.io_parallelism());
                    let min_requests = per_file_capacity.saturating_mul(CLOUD_BURST_MIN_WAVES);
                    coalesce_cloud_burst_requests(
                        merged,
                        CLOUD_BURST_COALESCE_MAX_GAP,
                        CLOUD_BURST_COALESCE_MAX_SPAN,
                        max_iop,
                        min_requests,
                        self.root.io_buffer_size,
                    )
                } else {
                    merged
                }
            }
        };

        let mut updated_requests = Vec::with_capacity(merged_requests.len());
        for req in merged_requests {
            if req.is_empty() {
                updated_requests.push(req);
            } else {
                let len = req.end - req.start;
                let num_requests = len.div_ceil(max_iop);
                let bytes_per_request = len / num_requests;
                let remainder = len % num_requests;
                let mut start = req.start;
                for i in 0..num_requests {
                    let end = start + bytes_per_request + u64::from(i < remainder);
                    updated_requests.push(start..end);
                    start = end;
                }
            }
        }
        updated_requests
    }

    fn record_planned_request(&self, request: &[Range<u64>], planned: &[Range<u64>]) {
        self.root.stats.record_request(planned);
        if let Some(extra_stats) = &self.extra_stats {
            extra_stats.record_request_transform(request, planned);
        }
    }

    fn submit_request_planned(
        &self,
        request: Vec<Range<u64>>,
        updated_requests: Vec<Range<u64>>,
        priority: u128,
        skip_sync_probe_idx: Option<usize>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        self.record_planned_request(&request, &updated_requests);

        let bytes_vec_fut = self.root.submit_request_with_stats(
            self.reader.clone(),
            updated_requests.clone(),
            priority,
            self.bypass_backpressure,
            self.extra_stats.clone(),
            skip_sync_probe_idx,
            None,
        );

        async move {
            let bytes_vec = bytes_vec_fut.await?;
            Ok(slice_request_bytes(&request, &updated_requests, bytes_vec))
        }
    }

    fn try_reserve_sync_bytes(
        &self,
        num_bytes: u64,
        priority: u128,
    ) -> Option<SyncReadReservation> {
        if self.bypass_backpressure || self.root.io_buffer_size == 0 || num_bytes == 0 {
            return Some(SyncReadReservation::noop());
        }
        match &self.root.io_queue {
            IoQueueType::Standard(io_queue) => {
                io_queue
                    .try_reserve_sync(num_bytes, priority)
                    .then(|| SyncReadReservation {
                        inner: Some(SyncReservationInner::Standard {
                            io_queue: io_queue.clone(),
                            num_bytes,
                            priority,
                        }),
                    })
            }
            IoQueueType::Lite(io_queue) => {
                io_queue
                    .try_reserve_sync(num_bytes, priority)
                    .map(|reservation| SyncReadReservation {
                        inner: Some(SyncReservationInner::Lite {
                            io_queue: io_queue.clone(),
                            reservation,
                        }),
                    })
            }
        }
    }

    /// Submit a batch of I/O requests to the reader
    ///
    /// The requests will be queued in a FIFO manner and, when all requests
    /// have been fulfilled, the returned future will be completed.
    ///
    /// Each request has a given priority.  If the I/O loop is full then requests
    /// will be buffered and requests with the *lowest* priority will be released
    /// from the buffer first.
    ///
    /// Each request has a backpressure ID which controls which backpressure throttle
    /// is applied to the request.  Requests made to the same backpressure throttle
    /// will be throttled together.
    ///
    /// Dropping the returned future removes queued reads. Reads dispatched by
    /// the standard scheduler can finish in the background.
    ///
    /// Ranges must be sorted by their start offset.
    pub fn submit_request(
        &self,
        request: Vec<Range<u64>>,
        priority: u64,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        // The final priority is a combination of the row offset and the file number
        let priority = ((self.base_priority as u128) << 64) + priority as u128;

        if let Err(error) = self.validate_ranges(&request) {
            return Either::Left(std::future::ready(Err(error)));
        }

        if let Some((range_index, ranges)) = request
            .windows(2)
            .enumerate()
            .find(|(_, ranges)| ranges[0].start > ranges[1].start)
        {
            return Either::Left(std::future::ready(Err(Error::invalid_input(format!(
                "I/O request ranges must be sorted by start offset: range at index {range_index} is {:?}, but range at index {} is {:?}",
                ranges[0],
                range_index + 1,
                ranges[1]
            )))));
        }

        if let Some(budget) = &self.payload_read_budget {
            return Either::Right(Either::Left(self.submit_admitted_request(
                request,
                priority,
                budget.clone(),
            )));
        }
        let updated_requests = self.plan_and_split_requests(&request);
        Either::Right(Either::Right(self.submit_request_planned(
            request,
            updated_requests,
            priority,
            None,
        )))
    }

    fn submit_admitted_request(
        &self,
        request: Vec<Range<u64>>,
        priority: u128,
        budget: Arc<dyn PayloadReadBudget>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        let scheduler = self.clone();
        async move {
            let nonempty: Vec<_> = request
                .iter()
                .filter(|range| !range.is_empty())
                .cloned()
                .collect();
            if nonempty.is_empty() {
                return Ok(vec![Bytes::new(); request.len()]);
            }
            let physical_requests = scheduler.plan_and_split_requests(&nonempty);
            // A transport chunk may coexist with its response buffer. A split
            // request may also copy those buffers into the logical result.
            let bytes = physical_requests
                .iter()
                .chain(&physical_requests)
                .chain(&request)
                .try_fold(0u64, |total, range| {
                    total.checked_add(range.end - range.start).ok_or_else(|| {
                        Error::invalid_input("file read payload size exceeds u64::MAX")
                    })
                })?;
            let reservation: Arc<dyn Send + Sync> = budget.reserve(bytes)?.into();
            let IoQueueType::Standard(io_queue) = &scheduler.root.io_queue else {
                return Err(Error::internal(
                    "admitted payload read has no standard I/O queue",
                ));
            };
            scheduler.record_planned_request(&nonempty, &physical_requests);
            let (mut cancel_queued, response) = scheduler.root.submit_request_standard(
                scheduler.reader.clone(),
                physical_requests.clone(),
                priority,
                io_queue,
                scheduler.bypass_backpressure,
                scheduler.extra_stats.clone(),
                None,
                None,
                false,
            );
            // The caller can prune queued reads while the detached driver
            // keeps the payload reservation until admitted reads settle.
            let result = lance_core::utils::tokio::spawn(async move {
                let _scheduler = scheduler;
                let mut buffers =
                    slice_request_bytes(&nonempty, &physical_requests, response.await?).into_iter();
                request
                    .into_iter()
                    .map(|range| {
                        if range.is_empty() {
                            Ok(Bytes::new())
                        } else {
                            let bytes = buffers.next().ok_or_else(|| {
                                Error::internal("admitted read returned too few payloads")
                            })?;
                            Ok(Bytes::from_owner(ReservedReadBytes {
                                bytes,
                                _reservation: reservation.clone(),
                            }))
                        }
                    })
                    .collect()
            })
            .await
            .map_err(|error| Error::wrapped(error.into()))?;
            cancel_queued.disarm();
            result
        }
    }

    /// Require admission for all non-empty scheduled payloads on this handle.
    ///
    /// Returned byte buffers retain the request's charge through clones and
    /// slices. Callers separately admit metadata parsing, decoding and other
    /// allocations. Uses the standard buffered scheduler, which completes a
    /// batch only after all its physical requests settle.
    fn with_payload_read_budget(mut self, budget: Arc<dyn PayloadReadBudget>) -> Result<Self> {
        if self.is_direct_io() || matches!(self.root.io_queue, IoQueueType::Lite(_)) {
            return Err(Error::not_supported(
                "admitted payload reads require the standard buffered scheduler",
            ));
        }
        self.payload_read_budget = Some(budget);
        Ok(self.without_prefetch())
    }

    /// Whether submitted payload buffers are admitted and retain their charge.
    #[doc(hidden)]
    pub fn has_payload_read_budget(&self) -> bool {
        self.payload_read_budget.is_some()
    }

    /// Reserve caller-sized workspace against the same budget as this file's payload reads.
    #[doc(hidden)]
    pub fn reserve_payload_workspace(&self, bytes: u64) -> Result<Option<Arc<dyn Send + Sync>>> {
        self.payload_read_budget
            .as_ref()
            .map(|budget| budget.reserve(bytes).map(Arc::from))
            .transpose()
    }

    /// The read-ahead budget in bytes of the scan scheduler this file reads
    /// through ([`SchedulerConfig::io_buffer_size_bytes`]). 0 means the scheduler
    /// never waits for its consumer.
    pub fn io_buffer_size(&self) -> u64 {
        self.root.io_buffer_size
    }

    /// Opt out of speculative range reads when the caller budgets memory for
    /// only the requested data. Ordinary I/O still uses the scan scheduler.
    #[doc(hidden)]
    pub fn without_prefetch(mut self) -> Self {
        self.disable_prefetch = true;
        self
    }

    /// Opt in to guarded secondary coalescing for multi-wave cloud bursts.
    ///
    /// Intended only for decoded tabular page-data reads that consume and drop
    /// returned buffers immediately rather than caching or returning long-lived
    /// `Bytes::slice` handles to callers.
    #[doc(hidden)]
    pub fn with_cloud_burst_coalescing(mut self) -> Self {
        self.allow_cloud_burst_coalescing = true;
        self
    }

    /// Maximum speculative range size that fits in one physical I/O and
    /// within the scan scheduler's read-ahead budget, if permitted.
    #[doc(hidden)]
    pub fn max_single_prefetch_size(&self) -> Option<u64> {
        if self.disable_prefetch {
            return None;
        }
        let budget = self.io_buffer_size();
        Some(if budget == 0 {
            self.max_iop_size
        } else {
            self.max_iop_size.min(budget)
        })
    }

    pub fn with_priority(&self, priority: u64) -> Self {
        Self {
            base_priority: priority,
            ..self.clone()
        }
    }

    /// Set the initial metadata read size without changing data I/O coalescing.
    ///
    /// A structural projection can read just a file footer first, so speculative
    /// tail reads do not pull in values adjacent to that footer.
    ///
    /// ```
    /// # use lance_io::scheduler::FileScheduler;
    /// # fn example(scheduler: &FileScheduler) -> lance_core::Result<()> {
    /// let reader = scheduler.with_metadata_read_size(40)?;
    /// assert_eq!(reader.metadata_read_size(), 40);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_metadata_read_size(&self, bytes: usize) -> Result<Self> {
        let bytes = NonZero::new(bytes)
            .ok_or_else(|| Error::invalid_input("metadata read size must be greater than zero"))?;
        Ok(Self {
            metadata_read_size: Some(bytes),
            ..self.clone()
        })
    }

    /// Initial metadata read size, or the underlying reader's preferred block size.
    pub fn metadata_read_size(&self) -> usize {
        self.metadata_read_size
            .map_or_else(|| self.reader.block_size(), NonZero::get)
    }

    /// The per-read recorder, if one was attached with [`Self::with_io_stats`].
    pub fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.extra_stats.clone()
    }

    /// Returns a copy of this scheduler that additionally records the I/O it
    /// performs into `stats`, on top of the scheduler's global statistics.
    ///
    /// This is the mechanism for measuring exact per-scope (e.g. per-query) I/O:
    /// attach a recorder here (e.g. via [`IoStats::recorder`]), perform the reads
    /// through the returned handle, then read the totals back with
    /// [`IoStats::snapshot`].  The returned handle is cheap to create (a few
    /// `Arc` clones) and reuses the same underlying reader, so it does not
    /// re-open the file.
    pub fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Self {
        Self {
            extra_stats: Some(stats),
            ..self.clone()
        }
    }

    /// The ranges of a request at most this many bytes apart are read as one
    /// I/O, including the bytes between them.
    pub fn block_size(&self) -> u64 {
        self.block_size
    }

    /// Returns a copy of this scheduler that merges the ranges of a request
    /// that are at most `block_size` bytes apart into one I/O, instead of
    /// using the object store's block size.
    ///
    /// Each requested range is still cut back out of the merged read, so the
    /// bytes returned are the same for every gap; only the number and size of
    /// the I/Os change. A wider gap trades extra bytes for fewer requests,
    /// which pays off where every request is a round trip to remote storage.
    pub fn with_block_size(&self, block_size: u64) -> Self {
        Self {
            block_size,
            has_explicit_block_size: true,
            ..self.clone()
        }
    }

    /// Returns a copy of this scheduler that turns the ranges of each request
    /// into the reads `planner` plans (see
    /// [`lance_core::utils::request_planner`]) instead of merging ranges at
    /// most `block_size` apart.
    ///
    /// As with [`Self::with_block_size`], every requested range still
    /// receives exactly its bytes; only the number and size of the reads
    /// change. Reads larger than the object store's maximum I/O size are still
    /// split.
    pub fn with_request_planner(&self, planner: Arc<RequestPlanner>) -> Self {
        Self {
            request_planner: Some(planner),
            ..self.clone()
        }
    }

    /// Returns a copy of this scheduler that bypasses backpressure for all requests.
    ///
    /// This should be used for indirect I/O (e.g. fetching items after decoding offsets) where
    /// blocking on backpressure could cause a deadlock or excessive latency.
    pub fn with_bypass_backpressure(&self) -> Self {
        Self {
            bypass_backpressure: true,
            ..self.clone()
        }
    }

    /// Synchronously submit a single byte-range request with zero `Vec` allocation.
    ///
    /// Returns `Some(result)` when the range can be served immediately without
    /// blocking (for example from an in-memory store or a Linux page-cache hit).
    /// Returns `None` when the request must fall back to the async path.
    ///
    /// Use this only when the returned bytes are consumed immediately (such as
    /// footer reads). For scheduled scan requests whose bytes may wait unread
    /// ahead of a consumer, use [`Self::submit_request_or_sync`] so scan
    /// backpressure remains enforced.
    pub fn try_submit_single_range_sync(&self, range: &Range<u64>) -> Option<Result<Bytes>> {
        if self.request_planner.is_some() || self.payload_read_budget.is_some() {
            return None;
        }
        if let Err(error) = self.validate_ranges(std::slice::from_ref(range)) {
            return Some(Err(error));
        }
        if range.is_empty() {
            let slice = std::slice::from_ref(range);
            self.root.stats.record_request(slice);
            if let Some(extra_stats) = &self.extra_stats {
                extra_stats.record_request_transform(slice, slice);
            }
            return Some(Ok(Bytes::new()));
        }
        let len = range.end - range.start;
        if len > MAX_SYNC_IOP_BYTES || len > self.max_iop_size.min(isize::MAX as u64) {
            return None;
        }
        let started_at = self
            .extra_stats
            .as_ref()
            .filter(|stats| stats.records_read_lifecycle())
            .map(|_| Instant::now());
        let result = self.reader.try_get_range_sync(range.clone())?;
        record_sync_read_lifecycle(self.extra_stats.as_ref(), started_at);
        let slice = std::slice::from_ref(range);
        self.root.stats.record_request(slice);
        if let Some(extra_stats) = &self.extra_stats {
            extra_stats.record_request_transform(slice, slice);
        }
        IOPS_COUNTER.fetch_add(1, Ordering::Release);
        match result
            .map_err(Error::from)
            .and_then(|bytes| validate_read_length(self.reader.path(), range, bytes))
        {
            Ok(bytes) => {
                BYTES_READ_COUNTER.fetch_add(len, Ordering::Release);
                Some(Ok(bytes))
            }
            Err(err) => Some(Err(err)),
        }
    }

    /// Attempt to fulfill a sorted byte-range request synchronously without
    /// entering the async I/O queue or allocating a future, falling back to
    /// asynchronous submission when any range misses or backpressure prevents
    /// synchronous admission.
    ///
    /// When a multi-range request hits synchronously on a prefix of physical
    /// ranges and misses on a later range, the already-read prefix is reused
    /// and only the remaining suffix is submitted asynchronously.
    pub fn submit_request_or_sync(
        &self,
        request: Vec<Range<u64>>,
        priority: u64,
    ) -> SubmittedRequest {
        if self.payload_read_budget.is_some() {
            return SubmittedRequest::Pending(self.submit_request(request, priority).boxed());
        }
        let full_priority = ((self.base_priority as u128) << 64) + priority as u128;

        // Fast path for a single unsplit range with zero intermediate Vec allocations.
        if request.len() == 1 && self.request_planner.is_none() {
            let range = &request[0];
            if let Err(error) = self.validate_ranges(std::slice::from_ref(range)) {
                return SubmittedRequest::Ready(Err(error), SyncReadReservation::noop());
            }
            if range.is_empty() {
                let slice = std::slice::from_ref(range);
                self.root.stats.record_request(slice);
                if let Some(extra_stats) = &self.extra_stats {
                    extra_stats.record_request_transform(slice, slice);
                }
                return SubmittedRequest::Ready(
                    Ok(vec![Bytes::new()]),
                    SyncReadReservation::noop(),
                );
            }
            let len = range.end - range.start;
            let max_iop = self.max_iop_size.min(isize::MAX as u64).max(1);
            if len <= max_iop {
                let mut skip_sync_probe_idx = None;
                if len <= MAX_SYNC_IOP_BYTES
                    && let Some(reservation) = self.try_reserve_sync_bytes(len, full_priority)
                {
                    match self.try_submit_single_range_sync(range) {
                        Some(Ok(bytes)) => {
                            return SubmittedRequest::Ready(Ok(vec![bytes]), reservation);
                        }
                        Some(Err(err)) => {
                            drop(reservation);
                            return SubmittedRequest::Ready(Err(err), SyncReadReservation::noop());
                        }
                        None => {
                            drop(reservation);
                            skip_sync_probe_idx = Some(0);
                        }
                    }
                }
                let updated_requests = vec![range.clone()];
                return SubmittedRequest::Pending(
                    self.submit_request_planned(
                        request,
                        updated_requests,
                        full_priority,
                        skip_sync_probe_idx,
                    )
                    .boxed(),
                );
            }
        }

        if let Err(error) = self.validate_ranges(&request) {
            return SubmittedRequest::Ready(Err(error), SyncReadReservation::noop());
        }

        if let Some((range_index, ranges)) = request
            .windows(2)
            .enumerate()
            .find(|(_, ranges)| ranges[0].start > ranges[1].start)
        {
            return SubmittedRequest::Ready(
                Err(Error::invalid_input(format!(
                    "I/O request ranges must be sorted by start offset: range at index {range_index} is {:?}, but range at index {} is {:?}",
                    ranges[0],
                    range_index + 1,
                    ranges[1]
                ))),
                SyncReadReservation::noop(),
            );
        }

        let updated_requests = self.plan_and_split_requests(&request);

        let mut planned_total_bytes = 0u64;
        let mut sync_eligible = true;
        for req in &updated_requests {
            if !req.is_empty() {
                let len = req.end - req.start;
                if len > MAX_SYNC_IOP_BYTES {
                    sync_eligible = false;
                    break;
                }
                planned_total_bytes = planned_total_bytes.saturating_add(len);
                if planned_total_bytes > MAX_SYNC_TOTAL_BYTES {
                    sync_eligible = false;
                    break;
                }
            }
        }

        if !sync_eligible {
            return SubmittedRequest::Pending(
                self.submit_request_planned(request, updated_requests, full_priority, None)
                    .boxed(),
            );
        }

        let Some(reservation) = self.try_reserve_sync_bytes(planned_total_bytes, full_priority)
        else {
            return SubmittedRequest::Pending(
                self.submit_request_planned(request, updated_requests, full_priority, None)
                    .boxed(),
            );
        };

        let record_lifecycle = self
            .extra_stats
            .as_ref()
            .is_some_and(|stats| stats.records_read_lifecycle());
        let mut bytes_vec = Vec::with_capacity(updated_requests.len());
        let mut total_iops = 0u64;
        let mut total_bytes = 0u64;
        for (idx, req) in updated_requests.iter().enumerate() {
            if req.is_empty() {
                bytes_vec.push(Bytes::new());
                continue;
            }
            let started_at = record_lifecycle.then(Instant::now);
            let Some(res) = self.reader.try_get_range_sync(req.clone()) else {
                if total_iops == 0 {
                    drop(reservation);
                    return SubmittedRequest::Pending(
                        self.submit_request_planned(
                            request,
                            updated_requests,
                            full_priority,
                            Some(idx),
                        )
                        .boxed(),
                    );
                }
                // Reuse the already-read synchronous prefix and submit only the
                // remaining physical ranges asynchronously so we never re-read
                // or under-count I/O. Because `reservation` already covers both
                // the prefix and suffix bytes, submit the suffix with
                // `bypass_backpressure = true` so it cannot deadlock behind a
                // blocked queue head while holding the full reservation until
                // the future completes or is dropped.
                self.root.stats.record_request(&updated_requests);
                if let Some(extra_stats) = &self.extra_stats {
                    extra_stats.record_request_transform(&request, &updated_requests);
                }
                IOPS_COUNTER.fetch_add(total_iops, Ordering::Release);
                BYTES_READ_COUNTER.fetch_add(total_bytes, Ordering::Release);

                let remaining_requests = updated_requests[idx..].to_vec();
                let tail_fut = self.root.submit_request_with_stats(
                    self.reader.clone(),
                    remaining_requests,
                    full_priority,
                    true,
                    self.extra_stats.clone(),
                    Some(0),
                    Some(reservation),
                );
                return SubmittedRequest::Pending(
                    async move {
                        let tail = tail_fut.await?;
                        bytes_vec.extend(tail);
                        Ok(slice_request_bytes(&request, &updated_requests, bytes_vec))
                    }
                    .boxed(),
                );
            };
            record_sync_read_lifecycle(self.extra_stats.as_ref(), started_at);
            let bytes = match res
                .map_err(Error::from)
                .and_then(|bytes| validate_read_length(self.reader.path(), req, bytes))
            {
                Ok(bytes) => bytes,
                Err(err) => {
                    // Only count physical ranges actually attempted (`0..=idx`),
                    // excluding the unsubmitted suffix.
                    let attempted = &updated_requests[..=idx];
                    self.root.stats.record_request(attempted);
                    if let Some(extra_stats) = &self.extra_stats {
                        extra_stats.record_request_transform(&request, attempted);
                    }
                    IOPS_COUNTER.fetch_add(total_iops + 1, Ordering::Release);
                    BYTES_READ_COUNTER.fetch_add(total_bytes, Ordering::Release);
                    drop(reservation);
                    return SubmittedRequest::Ready(Err(err), SyncReadReservation::noop());
                }
            };
            total_iops += 1;
            total_bytes += req.end - req.start;
            bytes_vec.push(bytes);
        }

        self.root.stats.record_request(&updated_requests);
        if let Some(extra_stats) = &self.extra_stats {
            extra_stats.record_request_transform(&request, &updated_requests);
        }
        if total_iops > 0 {
            IOPS_COUNTER.fetch_add(total_iops, Ordering::Release);
            BYTES_READ_COUNTER.fetch_add(total_bytes, Ordering::Release);
        }

        let final_bytes = slice_request_bytes(&request, &updated_requests, bytes_vec);
        SubmittedRequest::Ready(Ok(final_bytes), reservation)
    }

    /// Submit a single IOP to the reader
    ///
    /// If you have multiple IOPS to perform then [`Self::submit_request`] is going
    /// to be more efficient.
    ///
    /// See [`Self::submit_request`] for more information on the priority and backpressure.
    pub fn submit_single(
        &self,
        range: Range<u64>,
        priority: u64,
    ) -> impl Future<Output = Result<Bytes>> + Send {
        self.submit_request(vec![range], priority)
            .map_ok(|vec_bytes| vec_bytes.into_iter().next().unwrap())
    }

    /// Provides access to the underlying reader
    ///
    /// Do not use this for reading data as it will bypass any I/O scheduling!
    /// This is mainly exposed to allow metadata operations (e.g size, block_size,)
    /// which either aren't IOPS or we don't throttle
    pub fn reader(&self) -> &Arc<dyn Reader> {
        &self.reader
    }

    /// Store identity for a file opened by this scheduler. A caller-supplied
    /// reader may come from a different store, so its store identity is unknown.
    pub fn store_prefix(&self) -> Option<&str> {
        self.has_store_prefix
            .then_some(self.root.storage.store_prefix.as_str())
    }

    /// Rejects ranges that cannot be read from this file.
    ///
    /// Every submit method runs this check. Call it directly only before splitting
    /// ranges, which allocates in proportion to their size. The end-of-file check
    /// is skipped if the file size was not known at open.
    #[doc(hidden)]
    pub fn validate_ranges(&self, ranges: &[Range<u64>]) -> Result<()> {
        if let Some(file_size) = self.file_size
            && let Some(range) = ranges
                .iter()
                .find(|range| range.end > file_size && !range.is_empty())
        {
            return Err(Error::corrupt_file(
                self.reader.path().clone(),
                format!(
                    "read range {range:?} extends past the end of the file ({file_size} bytes)"
                ),
            ));
        }
        validate_buffered_ranges(ranges)
    }

    /// Largest single read this scheduler issues; larger requests are split.
    pub fn max_iop_size(&self) -> u64 {
        self.max_iop_size
    }

    /// Whether the underlying store reads with direct I/O. See
    /// [`Storage::is_direct_io`].
    pub fn is_direct_io(&self) -> bool {
        self.root.storage.is_direct_io()
    }

    /// Whether the underlying store supports whole-page reads.
    /// See [`Storage::supports_whole_page_reads`].
    pub fn supports_whole_page_reads(&self) -> bool {
        self.root.storage.supports_whole_page_reads()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    use std::{
        collections::{HashMap, VecDeque},
        io,
        time::Duration,
    };

    use futures::poll;
    use lance_core::utils::request_planner::{
        RequestPlannerConfig, RequestTimeModel, RequestTimeSegment,
    };
    use lance_core::utils::tempfile::TempObjFile;
    use rand::RngCore;
    use rstest::rstest;

    use tokio::{runtime::Handle, time::timeout};

    use crate::{
        storage::{
            BackendConfig, Error as StorageError, Result as StorageResult, StorageBackend,
            backend::object_store::from_object_store,
        },
        storage::{DEFAULT_MAX_IOP_SIZE, StorageOptionsAccessor, StorageParams, StorageRegistry},
        testing::MockStorageBackend,
    };

    use super::*;

    fn memory_backend() -> Arc<dyn StorageBackend> {
        from_object_store(Arc::new(object_store::memory::InMemory::new()))
    }

    fn test_storage(
        inner: Arc<dyn StorageBackend>,
        scheme: &str,
        block_size: Option<usize>,
        io_parallelism: usize,
        is_remote: bool,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Arc<Storage> {
        let mut config = BackendConfig::new(inner, scheme);
        config.block_size = block_size.unwrap_or(64 * 1024);
        config.io_parallelism = io_parallelism;
        config.has_explicit_block_size = block_size.is_some();
        config.is_local = false;
        config.is_remote = is_remote;
        config.list_is_lexically_ordered = true;
        let params = StorageParams {
            storage_options_accessor: storage_options
                .cloned()
                .map(|opts| Arc::new(StorageOptionsAccessor::with_static_options(opts))),
            ..Default::default()
        };
        let error_mode = params.scheduler_error_mode().unwrap();
        Arc::new(StorageRegistry::assemble(config, &params, scheme, error_mode).unwrap())
    }

    #[test]
    fn resampled_io_budget_tracks_limit_changes() {
        let origin = Instant::now();
        let sampler = AutomaticIoBudget::default();
        let mib = 1 << 20;
        let mut count = 0;
        for (ms, limit, expected, samples) in [
            (0, None, 256, 1),
            (999, Some(4096 * mib), 256, 1),
            (1000, Some(4096 * mib), 128, 2),
            (2000, Some(2048 * mib), 64, 3),
            (3000, Some(8192 * mib), 256, 4),
            (4000, None, 256, 5),
        ] {
            let bytes = sampler.get(
                || origin + Duration::from_millis(ms),
                || {
                    count += 1;
                    limit
                },
            );
            assert_eq!((bytes, count), (expected * mib, samples));
        }
    }

    #[test]
    fn resampled_io_budget_shares_one_refresh() {
        let origin = Instant::now();
        let sampler = AutomaticIoBudget::default();
        let before = SchedulerConfig::new(sampler.get(|| origin, || Some(4 << 30)));
        let start = std::sync::Barrier::new(16);
        let probes = AtomicU64::new(0);
        let poll_time = origin + BUDGET_SAMPLE_INTERVAL;
        std::thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    start.wait();
                    let bytes = sampler.get(
                        || poll_time,
                        || {
                            probes.fetch_add(1, Ordering::Relaxed);
                            Some(2 << 30)
                        },
                    );
                    assert_eq!(SchedulerConfig::new(bytes).io_buffer_size_bytes, 64 << 20);
                });
            }
        });
        assert_eq!(probes.load(Ordering::Relaxed), 1);
        assert_eq!(before.io_buffer_size_bytes, 128 << 20);
        assert_eq!(SchedulerConfig::new(0).io_buffer_size_bytes, 0);
        assert_eq!(SchedulerConfig::new(123).io_buffer_size_bytes, 123);
    }

    fn make_task(priority: u128, bypass_backpressure: bool) -> IoTask {
        IoTask {
            reader: Arc::new(TrackingReader {
                get_range_count: Arc::new(AtomicU64::new(0)),
                path: Path::parse("test").unwrap(),
            }),
            to_read: smallvec![0..1],
            when_done: Box::new(|_, _| {}),
            priority,
            bypass_backpressure,
            skip_sync_probe: false,
            request_cancellation: Arc::new(RequestCancellation::new(
                SchedulerErrorMode::BestEffort,
            )),
            observation: None,
            extra_stats: None,
        }
    }

    #[test]
    fn fail_fast_removes_all_queued_related_tasks() {
        let queue = IoQueue::new_with_per_file_capacity(2, Some(1), 1024, IoStats::new());
        let request_cancellation = Arc::new(RequestCancellation::new(SchedulerErrorMode::FailFast));
        let unrelated_cancellation =
            Arc::new(RequestCancellation::new(SchedulerErrorMode::FailFast));
        let related_cancelled = Arc::new(AtomicU64::new(0));
        let unrelated_cancelled = Arc::new(AtomicU64::new(0));

        let make_pending_task = |request_cancellation: Arc<RequestCancellation>,
                                 cancelled: Arc<AtomicU64>,
                                 priority| IoTask {
            reader: Arc::new(TrackingReader {
                get_range_count: Arc::new(AtomicU64::new(0)),
                path: Path::parse("test").unwrap(),
            }),
            to_read: smallvec![0..1],
            when_done: Box::new(move |result, was_admitted| {
                assert!(!was_admitted);
                let error = result.unwrap_err();
                assert!(matches!(&error, Error::IO { .. }));
                assert!(
                    error
                        .to_string()
                        .contains("cancelled because a related task failed")
                );
                cancelled.fetch_add(1, Ordering::Release);
            }),
            priority,
            bypass_backpressure: false,
            skip_sync_probe: false,
            request_cancellation,
            observation: None,
            extra_stats: None,
        };

        queue.push(make_task(0, false));
        queue.push(make_pending_task(
            request_cancellation.clone(),
            related_cancelled.clone(),
            1,
        ));
        // Fill the per-file slot and park the first related task.
        {
            let mut queue_state = queue.state.lock().unwrap();
            assert!(queue_state.next_task().is_some());
            assert!(queue_state.next_task().is_none());
            assert_eq!(
                queue_state
                    .blocked_per_file
                    .values()
                    .map(BinaryHeap::len)
                    .sum::<usize>(),
                1
            );
        }
        queue.push(make_pending_task(
            request_cancellation.clone(),
            related_cancelled.clone(),
            2,
        ));
        queue.push(make_pending_task(
            unrelated_cancellation.clone(),
            unrelated_cancelled.clone(),
            3,
        ));

        assert!(request_cancellation.fail());
        queue.cancel_pending_for_request(
            &request_cancellation,
            QueuedReadCancellation::RelatedFailure,
        );

        // The submitting thread can still be adding ranges after pruning.
        queue.push(make_pending_task(
            request_cancellation,
            related_cancelled.clone(),
            1,
        ));

        assert_eq!(related_cancelled.load(Ordering::Acquire), 3);
        assert_eq!(unrelated_cancelled.load(Ordering::Acquire), 0);
        let state = queue.state.lock().unwrap();
        assert!(state.blocked_per_file.is_empty());
        assert_eq!(state.pending_requests.len(), 1);
        assert!(
            state
                .pending_requests
                .peek()
                .unwrap()
                .belongs_to(&unrelated_cancellation)
        );
    }

    #[rstest]
    #[case::one_slot(1)]
    #[case::two_slots(2)]
    fn cancelling_promoted_reads_replaces_them_with_parked_reads(#[case] file_capacity: u32) {
        let queue = Arc::new(IoQueue::new_with_per_file_capacity(
            file_capacity + 1,
            Some(file_capacity),
            1024,
            IoStats::new(),
        ));
        let cancellation = Arc::new(RequestCancellation::new(SchedulerErrorMode::BestEffort));
        let caller = CancelQueuedReadsOnDrop {
            io_queue: queue.clone(),
            request_cancellation: Some(Arc::downgrade(&cancellation)),
        };
        let file_path = Path::from("test");
        let cancelled_priority = 1;
        let unrelated_priority = 2;

        for _ in 0..file_capacity {
            queue.push(make_task(0, false));
            queue.push(make_task(unrelated_priority, false));
        }
        // Keep one task from the cancelled request parked even after the
        // active reads complete and free the file slots.
        for _ in 0..=file_capacity {
            let mut task = make_task(cancelled_priority, false);
            task.request_cancellation = cancellation.clone();
            queue.push(task);
        }
        {
            let mut state = queue.state.lock().unwrap();
            for _ in 0..file_capacity {
                assert_eq!(state.next_task().unwrap().priority, 0);
            }
            assert!(state.next_task().is_none());
            assert!(state.pending_requests.is_empty());
        }

        for _ in 0..file_capacity {
            queue.on_iop_complete(&file_path);
        }
        {
            let state = queue.state.lock().unwrap();
            assert_eq!(state.pending_requests.len(), file_capacity as usize);
            assert_eq!(
                state.blocked_per_file[&file_path].len(),
                file_capacity as usize + 1
            );
        }
        drop(caller);

        let mut state = queue.state.lock().unwrap();
        for _ in 0..file_capacity {
            assert_eq!(
                state.next_task().map(|task| task.priority),
                Some(unrelated_priority)
            );
        }
        assert!(state.pending_requests.is_empty());
        assert!(state.blocked_per_file.is_empty());
    }

    #[test]
    fn test_scheduler_state_event_fields() {
        use tracing_mock::{expect, subscriber};

        let event = expect::event()
            .with_target(SCHEDULER_STATE_EVENT_TARGET)
            .at_level(tracing::Level::TRACE)
            .with_fields(
                expect::field("queue_kind")
                    .with_value(&"standard")
                    .and(expect::field("scheduler_iops").with_value(&7u64))
                    .and(expect::field("scheduler_requests").with_value(&3u64))
                    .and(expect::field("scheduler_bytes_read").with_value(&4096u64))
                    .and(expect::field("io_capacity").with_value(&4u64))
                    .and(expect::field("pending_iops").with_value(&1u64))
                    .and(expect::field("bytes_available").with_value(&128i64))
                    .and(expect::field("head_task_bytes_present").with_value(&true))
                    .and(expect::field("head_task_bytes").with_value(&1u64))
                    .and(expect::field("head_task_can_deliver_present").with_value(&true))
                    .and(expect::field("head_task_can_deliver").with_value(&true)),
            );
        let (subscriber, handle) = subscriber::mock().event(event).run_with_handle();

        let stats = IoStats::new();
        stats.add_scan_stats(&ScanStats {
            iops: 7,
            requests: 3,
            bytes_read: 4096,
        });
        let mut state = IoQueueState::new(4, 192);
        state.iops_avail = 2;
        state.bytes_avail = 128;
        state.pending_requests.push(make_task(1, false));

        tracing::subscriber::with_default(subscriber, || {
            emit_scheduler_state_event(state.scheduler_state_event(), &stats);
        });

        handle.assert_finished();
    }

    #[test]
    fn test_iotask_ordering() {
        // Bypass tasks must come out of the heap before non-bypass tasks.
        // Within each group, lower priority number (= higher priority) comes first.
        let mut heap = BinaryHeap::new();
        heap.push(make_task(10, false)); // non-bypass, low priority
        heap.push(make_task(1, false)); // non-bypass, high priority
        heap.push(make_task(20, true)); // bypass, low priority
        heap.push(make_task(5, true)); // bypass, high priority

        let order: Vec<(u128, bool)> = std::iter::from_fn(|| heap.pop())
            .map(|t| (t.priority, t.bypass_backpressure))
            .collect();

        assert_eq!(order, vec![(5, true), (20, true), (1, false), (10, false)]);
    }

    #[test]
    fn test_batch_with_undelivered_slot_is_error() {
        let response = Arc::new(Mutex::new(None));
        let response_clone = response.clone();
        let io_queue = Arc::new(IoQueue::new(1, 1024, IoStats::new()));
        let batch = MutableBatch::new(
            move |rsp| *response_clone.lock().unwrap() = Some(rsp),
            2, // num_data_buffers
            0, // priority
            false,
            None,
            io_queue,
        );
        drop(batch);

        let mut rsp = response.lock().unwrap().take().unwrap();
        let data = rsp.data.take().unwrap();
        assert!(
            data.is_err(),
            "undelivered slot must yield an error, got {data:?}",
        );
    }

    #[rstest]
    #[case::small(90..101)]
    #[case::huge(0..(1 << 62))]
    #[case::larger_than_a_buffer(0..u64::MAX)]
    #[tokio::test]
    async fn test_read_past_end_of_file_is_rejected(
        #[case] range: Range<u64>,
        #[values(false, true)] budgeted: bool,
    ) {
        let storage = Arc::new(Storage::memory());
        let path = Path::from("foo");
        storage.put(&path, &[0; 100]).await.unwrap();
        let config = SchedulerConfig {
            use_lite_scheduler: Some(false),
            ..SchedulerConfig::default_for_testing()
        };
        let scheduler = ScanScheduler::new(storage, config);
        let file = if budgeted {
            let budget = Arc::new(TestPayloadBudget {
                limit: 1024,
                used: Arc::new(AtomicU64::new(0)),
            });
            let size = CachedFileSize::new(100);
            scheduler
                .open_file_with_payload_read_budget(&path, 0, &size, budget)
                .await
        } else {
            scheduler.open_file(&path, &CachedFileSize::unknown()).await
        }
        .unwrap();

        let mut results = vec![
            file.submit_single(range.clone(), 0).await.map(|b| vec![b]),
            file.submit_request(vec![0..10, range.clone()], 0).await,
        ];
        for request in [vec![range.clone()], vec![0..10, range.clone()]] {
            results.push(match file.submit_request_or_sync(request, 0) {
                SubmittedRequest::Ready(result, _) => result,
                SubmittedRequest::Pending(fut) => fut.await,
            });
        }
        results.extend(
            file.try_submit_single_range_sync(&range)
                .map(|result| result.map(|b| vec![b])),
        );
        for result in results {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .contains("past the end of the file (100 bytes)"),
                "{error}"
            );
        }

        assert_eq!(file.submit_single(90..100, 0).await.unwrap().len(), 10);
        // An empty range reads nothing, so where it points does not matter.
        assert!(file.submit_single(101..101, 0).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_full_seq_read() {
        let tmp_file = TempObjFile::default();

        let obj_store = Arc::new(Storage::local());

        // Write 1MiB of data
        const DATA_SIZE: u64 = 1024 * 1024;
        let mut some_data = vec![0; DATA_SIZE as usize];
        rand::rng().fill_bytes(&mut some_data);
        obj_store.put(&tmp_file, &some_data).await.unwrap();

        let config = SchedulerConfig::default_for_testing();

        let scheduler = ScanScheduler::new(obj_store, config);

        let file_scheduler = scheduler
            .open_file(&tmp_file, &CachedFileSize::unknown())
            .await
            .unwrap();

        // Read it back 4KiB at a time
        const READ_SIZE: u64 = 4 * 1024;
        let mut reqs = VecDeque::new();
        let mut offset = 0;
        while offset < DATA_SIZE {
            reqs.push_back(
                #[allow(clippy::single_range_in_vec_init)]
                file_scheduler
                    .submit_request(vec![offset..offset + READ_SIZE], 0)
                    .await
                    .unwrap(),
            );
            offset += READ_SIZE;
        }

        offset = 0;
        // Note: we should get parallel I/O even though we are consuming serially
        while offset < DATA_SIZE {
            let data = reqs.pop_front().unwrap();
            let actual = &data[0];
            let expected = &some_data[offset as usize..(offset + READ_SIZE) as usize];
            assert_eq!(expected, actual);
            offset += READ_SIZE;
        }
    }

    #[tokio::test]
    async fn test_open_reader_bridge() {
        let tmp_file = TempObjFile::default();

        let obj_store = Arc::new(Storage::local());

        const DATA_SIZE: u64 = 64 * 1024;
        let mut some_data = vec![0; DATA_SIZE as usize];
        rand::rng().fill_bytes(&mut some_data);
        obj_store.put(&tmp_file, &some_data).await.unwrap();

        let config = SchedulerConfig::default_for_testing();
        let scheduler = ScanScheduler::new(obj_store.clone(), config);

        // Open a bare Reader ourselves, then bridge it into a FileScheduler.
        let reader: Arc<dyn Reader> = obj_store.open(&tmp_file).await.unwrap().into();
        let file_scheduler = scheduler.open_reader(reader);

        let bytes = file_scheduler
            .submit_request(vec![0..DATA_SIZE], 0)
            .await
            .unwrap();
        assert_eq!(bytes[0], some_data);
    }

    #[derive(Debug)]
    struct ShortReader {
        path: Path,
    }

    impl lance_core::deepsize::DeepSizeOf for ShortReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    impl Reader for ShortReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            4096
        }

        fn io_parallelism(&self) -> usize {
            1
        }

        fn size(&self) -> futures::future::BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async { Ok(0) })
        }

        fn get_range(
            &self,
            _range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::new()) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::new()) })
        }
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn test_short_read_returns_io_error(#[case] use_lite_scheduler: bool) {
        let config = SchedulerConfig {
            use_lite_scheduler: Some(use_lite_scheduler),
            ..SchedulerConfig::default_for_testing()
        };
        let scheduler = ScanScheduler::new(Arc::new(Storage::memory()), config);
        let reader = Arc::new(ShortReader {
            path: Path::parse("short-file").unwrap(),
        });
        let stats = Arc::new(ReadLifecycleStats::default());
        let file_scheduler = scheduler.open_reader(reader).with_io_stats(stats.clone());

        let error = file_scheduler
            .submit_request(vec![0..8], 0)
            .await
            .unwrap_err();

        assert!(matches!(error, Error::IO { .. }), "{error:?}");
        assert!(
            error.to_string().contains(
                "I/O request for file short-file and range 0..8 returned 0 bytes, expected 8 bytes"
            ),
            "{error}"
        );
        assert_eq!(stats.started.load(Ordering::Relaxed), 1);
        assert_eq!(stats.completed.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_split_coalesce() {
        let tmp_file = TempObjFile::default();

        let obj_store = Arc::new(Storage::local());

        // Splits depend only on the ratio of request to max IOP size, so a
        // max IOP size 64 times under the default keeps the file small.
        const MAX_IOP_SIZE: u64 = 256 * 1024;
        const DATA_SIZE: u64 = 75 * MAX_IOP_SIZE / 16;
        let mut some_data = vec![0; DATA_SIZE as usize];
        rand::rng().fill_bytes(&mut some_data);
        obj_store.put(&tmp_file, &some_data).await.unwrap();

        let config = SchedulerConfig::default_for_testing();

        let scheduler = ScanScheduler::new(obj_store, config);

        let mut file_scheduler = scheduler
            .open_file(&tmp_file, &CachedFileSize::unknown())
            .await
            .unwrap();
        assert_eq!(file_scheduler.max_iop_size(), *DEFAULT_MAX_IOP_SIZE);
        file_scheduler.max_iop_size = MAX_IOP_SIZE;

        // These 3 requests should be coalesced into a single I/O because they are within 4KiB
        // of each other
        let req =
            file_scheduler.submit_request(vec![50_000..51_000, 52_000..53_000, 54_000..55_000], 0);

        let bytes = req.await.unwrap();

        assert_eq!(bytes[0], &some_data[50_000..51_000]);
        assert_eq!(bytes[1], &some_data[52_000..53_000]);
        assert_eq!(bytes[2], &some_data[54_000..55_000]);

        assert_eq!(1, scheduler.stats().iops);

        // This should be split into 5 requests because it is so large
        let req = file_scheduler.submit_request(vec![0..DATA_SIZE], 0);
        let bytes = req.await.unwrap();
        assert!(bytes[0] == some_data, "data is not the same");

        assert_eq!(6, scheduler.stats().iops);

        // None of these requests are bigger than the max IOP size but they will be coalesced into
        // one IOP that is bigger and then split back into 2 requests that don't quite align with the original
        // ranges.
        let chunk_size = MAX_IOP_SIZE;
        let req = file_scheduler.submit_request(
            vec![
                10..chunk_size,
                chunk_size + 10..(chunk_size * 2) - 20,
                chunk_size * 2..(chunk_size * 2) + 10,
            ],
            0,
        );

        let bytes = req.await.unwrap();
        let chunk_size = chunk_size as usize;
        assert!(
            bytes[0] == some_data[10..chunk_size],
            "data is not the same"
        );
        assert!(
            bytes[1] == some_data[chunk_size + 10..(chunk_size * 2) - 20],
            "data is not the same"
        );
        assert!(
            bytes[2] == some_data[chunk_size * 2..(chunk_size * 2) + 10],
            "data is not the same"
        );
        assert_eq!(8, scheduler.stats().iops);

        // Touching reads coalesce into one range of 2.6 max IOPs, split into 3.
        const READ_SIZE: u64 = 1_000_000 * MAX_IOP_SIZE / (16 * 1024 * 1024);
        let reads = (0..44)
            .map(|i| i * READ_SIZE..(i + 1) * READ_SIZE)
            .collect::<Vec<_>>();
        let req = file_scheduler.submit_request(reads, 0);
        let bytes = req.await.unwrap();
        let read_size = READ_SIZE as usize;
        for (i, bytes) in bytes.iter().enumerate() {
            assert!(
                bytes == &some_data[i * read_size..(i + 1) * read_size],
                "data is not the same"
            );
        }
        assert_eq!(11, scheduler.stats().iops);

        // A gap set on the file scheduler replaces the store's 4KiB block
        // size: gap 0 merges only touching ranges, a wider gap merges every
        // range it reaches, and `u64::MAX` merges them all. Each range still
        // gets exactly its own bytes.
        let reads = vec![
            50_000..51_000,
            52_000..53_000,
            150_000..151_000,
            151_000..152_000,
        ];
        for (gap, expected_iops) in [(0, 3), (4 * 1024, 2), (100_000, 1), (u64::MAX, 1)] {
            let iops_before = scheduler.stats().iops;
            let bytes = file_scheduler
                .with_block_size(gap)
                .submit_request(reads.clone(), 0)
                .await
                .unwrap();
            assert_eq!(bytes.len(), reads.len(), "gap={gap}");
            for (range, bytes) in reads.iter().zip(&bytes) {
                let expected = &some_data[range.start as usize..range.end as usize];
                assert_eq!(bytes, expected, "gap={gap} range={range:?}");
            }
            assert_eq!(
                scheduler.stats().iops - iops_before,
                expected_iops,
                "gap={gap}"
            );
        }
        // The scheduler the gap was set on keeps the store's block size.
        let iops_before = scheduler.stats().iops;
        file_scheduler
            .submit_request(reads.clone(), 0)
            .await
            .unwrap();
        assert_eq!(scheduler.stats().iops - iops_before, 2);

        // A request planner replaces gap coalescing. Under the S3 surrogate a
        // read's fixed cost dwarfs 100KB of transfer, so one read wins. When
        // each byte costs a millisecond, only the serial objective (P = 1)
        // still merges the touching pair, which saves one fixed cost.
        let byte_bound = RequestTimeModel::try_new(vec![RequestTimeSegment {
            overhead_ms: 1.0,
            ms_per_byte: 1.0,
        }])
        .unwrap();
        for (config, expected_iops) in [
            (RequestPlannerConfig::default(), 1),
            (
                RequestPlannerConfig {
                    request_time: byte_bound.clone(),
                    ..Default::default()
                },
                4,
            ),
            (
                RequestPlannerConfig {
                    parallelism: 1.0,
                    request_time: byte_bound,
                    ..Default::default()
                },
                3,
            ),
        ] {
            let iops_before = scheduler.stats().iops;
            let planner = Arc::new(RequestPlanner::try_new(config.clone()).unwrap());
            let bytes = file_scheduler
                .with_request_planner(planner)
                .submit_request(reads.clone(), 0)
                .await
                .unwrap();
            for (range, bytes) in reads.iter().zip(&bytes) {
                let expected = &some_data[range.start as usize..range.end as usize];
                assert_eq!(bytes, expected, "config={config:?} range={range:?}");
            }
            assert_eq!(
                scheduler.stats().iops - iops_before,
                expected_iops,
                "config={config:?}"
            );
        }
    }

    #[rstest]
    #[case::nested(vec![0..15, 5..6, 24..25])]
    #[case::overlapping(vec![0..15, 5..20, 24..25])]
    #[case::duplicate(vec![0..15, 0..15, 24..25])]
    #[case::spanning(vec![0..31, 5..7, 20..25, 40..41])]
    #[case::disjoint(vec![0..15, 24..25])]
    #[tokio::test]
    async fn test_coalesce_overlapping_ranges(
        #[case] ranges: Vec<Range<u64>>,
        #[values(0, 4, 256 * 1024, u64::MAX)] gap: u64,
        #[values(false, true)] use_lite_scheduler: bool,
        // `Some(rate)` plans the reads with a 1 ms fixed cost and `rate` ms
        // per byte instead of coalescing by `gap`: 0 merges every range into
        // one read, 1 never reads a gap.
        #[values(None, Some(0.0), Some(1.0))] planned_ms_per_byte: Option<f64>,
    ) {
        let path = Path::parse("overlapping-ranges").unwrap();
        let source = (0_u8..64).collect::<Vec<_>>();
        let storage = Arc::new(Storage::memory());
        storage.put(&path, &source).await.unwrap();
        let scheduler = ScanScheduler::new(
            storage,
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let mut file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_block_size(gap);
        if let Some(ms_per_byte) = planned_ms_per_byte {
            let request_time = RequestTimeModel::try_new(vec![RequestTimeSegment {
                overhead_ms: 1.0,
                ms_per_byte,
            }])
            .unwrap();
            let planner = RequestPlanner::try_new(RequestPlannerConfig {
                request_time,
                ..Default::default()
            })
            .unwrap();
            file_scheduler = file_scheduler.with_request_planner(Arc::new(planner));
        }
        // Preserve the production split/reassembly boundary with a tiny fixture.
        file_scheduler.max_iop_size = 16;

        let bytes = file_scheduler
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap();

        drop(file_scheduler);
        drop(scheduler);

        assert_eq!(bytes.len(), ranges.len());
        for (bytes, range) in bytes.iter().zip(&ranges) {
            assert_eq!(
                bytes.as_ref(),
                &source[range.start as usize..range.end as usize]
            );
        }
        let last_slice = bytes[0].slice(1..);
        drop(bytes);
        let first = &ranges[0];
        assert_eq!(
            last_slice.as_ref(),
            &source[first.start as usize + 1..first.end as usize]
        );
    }

    #[cfg(unix)]
    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn scheduled_ranges_cross_4gib(#[case] use_lite_scheduler: bool) {
        let boundary = 1u64 << 32;
        let file = tempfile::NamedTempFile::new().unwrap();
        file.as_file().write_all_at(b"HEAD", 0).unwrap();
        file.as_file()
            .write_all_at(b"abcdefghijk", boundary - 3)
            .unwrap();
        let (store, path) = Storage::from_uri(file.path().to_str().unwrap())
            .await
            .unwrap();
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let stats = Arc::new(RangeTransformStats::default());
        let mut file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::new(boundary + 8))
            .await
            .unwrap()
            .with_io_stats(stats.clone());
        assert_eq!(
            file_scheduler.reader().size_u64().await.unwrap(),
            boundary + 8
        );
        // Force both splitting and slicing a coalesced request across the boundary.
        file_scheduler.max_iop_size = 4;
        let bytes = file_scheduler
            .submit_request(
                vec![
                    boundary - 3..boundary + 8,
                    boundary..boundary,
                    boundary..boundary + 2,
                    boundary + 2..boundary + 5,
                ],
                0,
            )
            .await
            .unwrap();
        assert_eq!(
            bytes,
            vec![
                Bytes::from_static(b"abcdefghijk"),
                Bytes::new(),
                Bytes::from_static(b"de"),
                Bytes::from_static(b"fgh")
            ]
        );
        let physical = stats.physical.lock().unwrap();
        assert_eq!(physical.len(), 3);
        assert!(
            physical.iter().all(|r| r.end - r.start <= 4),
            "{physical:?}"
        );
    }

    #[rstest]
    #[case::reversed(Range { start: 42, end: 41 })]
    #[case::too_large(0..isize::MAX as u64 + 1)]
    #[tokio::test]
    async fn invalid_buffered_range_is_rejected_before_scheduling(#[case] range: Range<u64>) {
        let store = Arc::new(Storage::memory());
        let path = Path::from("test");
        let reader: Arc<dyn Reader> = store.open(&path).await.unwrap().into();
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler.open_reader(reader.clone());
        for error in [
            file.submit_single(range.clone(), 0).await.unwrap_err(),
            scheduler
                .submit_request(reader, vec![range.clone()], 0, false)
                .await
                .unwrap_err(),
        ] {
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(&format!("{range:?}")), "{error}");
        }
        assert_eq!(scheduler.stats().iops, 0);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn test_unordered_ranges_are_rejected(#[case] use_lite_scheduler: bool) {
        let path = Path::parse("unordered-ranges").unwrap();
        let source = (0_u8..64).collect::<Vec<_>>();
        let storage = Arc::new(Storage::memory());
        storage.put(&path, &source).await.unwrap();

        let config = SchedulerConfig {
            use_lite_scheduler: Some(use_lite_scheduler),
            ..SchedulerConfig::default_for_testing()
        };
        let scheduler = ScanScheduler::new(storage, config);
        let file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();

        let ranges = vec![9..26, 0..49];
        let error = file_scheduler.submit_request(ranges, 0).await.unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(
                "I/O request ranges must be sorted by start offset: range at index 0 is 9..26, but range at index 1 is 0..49"
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_io_stats_sink() {
        let tmp_file = TempObjFile::default();
        let obj_store = Arc::new(Storage::local());

        const DATA_SIZE: u64 = 1024 * 1024;
        let mut some_data = vec![0; DATA_SIZE as usize];
        rand::rng().fill_bytes(&mut some_data);
        obj_store.put(&tmp_file, &some_data).await.unwrap();

        let scheduler = ScanScheduler::new(obj_store, SchedulerConfig::default_for_testing());

        // Attach a per-scope sink to one file handle.
        let sink = IoStats::new();
        let file_scheduler = scheduler
            .open_file(&tmp_file, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_io_stats(sink.recorder());

        // Three reads within 4KiB coalesce into a single physical IOP.  The sink
        // and the scheduler's global totals must agree exactly, because both are
        // recorded from the same post-coalescing request.
        file_scheduler
            .submit_request(vec![50_000..51_000, 52_000..53_000, 54_000..55_000], 0)
            .await
            .unwrap();

        let global = scheduler.stats();
        let scoped = sink.snapshot();
        assert_eq!(1, scoped.iops);
        assert_eq!(1, scoped.requests);
        // Coalesced range 50_000..55_000 => 5000 physical bytes.
        assert_eq!(5000, scoped.bytes_read);
        assert_eq!(global.iops, scoped.iops);
        assert_eq!(global.requests, scoped.requests);
        assert_eq!(global.bytes_read, scoped.bytes_read);

        // A sibling handle without the sink: the global totals advance but the
        // sink stays put, proving per-scope isolation.
        let other = scheduler
            .open_file(&tmp_file, &CachedFileSize::unknown())
            .await
            .unwrap();
        other.submit_request(vec![0..1000], 0).await.unwrap();

        let global_after = scheduler.stats();
        let scoped_after = sink.snapshot();
        assert_eq!(global.bytes_read + 1000, global_after.bytes_read);
        assert_eq!(scoped.bytes_read, scoped_after.bytes_read);
        assert_eq!(scoped.iops, scoped_after.iops);
    }

    #[derive(Debug, Default)]
    struct RangeTransformStats {
        logical: Mutex<Vec<Range<u64>>>,
        physical: Mutex<Vec<Range<u64>>>,
    }

    #[derive(Debug, Default)]
    struct TransportCapabilityStats;

    impl IoStatsRecorder for TransportCapabilityStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {}

        fn records_cloud_reader_attempts(&self) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct TransportSelectingReader {
        path: Path,
        ordinary_reads: Arc<AtomicU64>,
        observed_reads: Arc<AtomicU64>,
    }

    impl lance_core::deepsize::DeepSizeOf for TransportSelectingReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    impl Reader for TransportSelectingReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            0
        }

        fn io_parallelism(&self) -> usize {
            2
        }

        fn size(&self) -> futures::future::BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async { Ok(16) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            self.ordinary_reads.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(Bytes::from(vec![0; range.end - range.start])) })
        }

        fn get_range_with_stats(
            &self,
            range: Range<usize>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            self.observed_reads.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(Bytes::from(vec![0; range.end - range.start])) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::from_static(&[0; 16])) })
        }
    }

    impl IoStatsRecorder for RangeTransformStats {
        fn record_request(&self, ranges: &[Range<u64>]) {
            *self.physical.lock().unwrap() = ranges.to_vec();
        }

        fn record_request_transform(
            &self,
            logical_ranges: &[Range<u64>],
            physical_ranges: &[Range<u64>],
        ) {
            *self.logical.lock().unwrap() = logical_ranges.to_vec();
            *self.physical.lock().unwrap() = physical_ranges.to_vec();
        }
    }

    #[tokio::test]
    async fn scoped_stats_can_observe_logical_to_physical_range_transform() {
        let path = Path::parse("range-transform").unwrap();
        let storage = Arc::new(Storage::memory());
        storage.put(&path, &[0_u8; 16 * 1024]).await.unwrap();
        let scheduler = ScanScheduler::new(
            storage,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let stats = Arc::new(RangeTransformStats::default());
        let file_scheduler = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_io_stats(stats.clone());

        file_scheduler
            .submit_request(vec![0..100, 200..300, 8_000..8_100], 0)
            .await
            .unwrap();

        assert_eq!(
            *stats.logical.lock().unwrap(),
            vec![0..100, 200..300, 8_000..8_100]
        );
        assert_eq!(*stats.physical.lock().unwrap(), vec![0..300, 8_000..8_100]);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn transport_body_path_requires_recorder_capability(#[case] use_lite: bool) {
        let scheduler = ScanScheduler::new(
            Arc::new(Storage::memory()),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let ordinary_reads = Arc::new(AtomicU64::new(0));
        let observed_reads = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(TransportSelectingReader {
            path: Path::from("transport-selection"),
            ordinary_reads: ordinary_reads.clone(),
            observed_reads: observed_reads.clone(),
        });

        scheduler
            .open_reader(reader.clone())
            .with_io_stats(Arc::new(StatsCollector::new()))
            .submit_request(vec![0..8], 0)
            .await
            .unwrap();
        assert_eq!(ordinary_reads.load(Ordering::Relaxed), 1);
        assert_eq!(observed_reads.load(Ordering::Relaxed), 0);

        scheduler
            .open_reader(reader)
            .with_io_stats(Arc::new(TransportCapabilityStats))
            .submit_request(vec![8..16], 0)
            .await
            .unwrap();
        assert_eq!(ordinary_reads.load(Ordering::Relaxed), 1);
        assert_eq!(observed_reads.load(Ordering::Relaxed), 1);
    }

    #[derive(Debug, Default)]
    struct ReadLifecycleStats {
        iops: AtomicU64,
        requests: AtomicU64,
        started: AtomicU64,
        completed: AtomicU64,
        active: AtomicU64,
        peak_active: AtomicU64,
        max_queue_time_ns: AtomicU64,
        max_read_time_ns: AtomicU64,
    }

    impl IoStatsRecorder for ReadLifecycleStats {
        fn record_request(&self, ranges: &[Range<u64>]) {
            self.requests.fetch_add(1, Ordering::Relaxed);
            self.iops.fetch_add(ranges.len() as u64, Ordering::Relaxed);
        }

        fn records_read_lifecycle(&self) -> bool {
            true
        }

        fn record_read_started(&self, queue_time: Duration) {
            let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak_active.fetch_max(active, Ordering::Relaxed);
            self.max_queue_time_ns.fetch_max(
                queue_time.as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
            self.started.fetch_add(1, Ordering::Release);
        }

        fn record_read_completed(&self, read_time: Duration) {
            self.active.fetch_sub(1, Ordering::Relaxed);
            self.max_read_time_ns.fetch_max(
                read_time.as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
            self.completed.fetch_add(1, Ordering::Release);
        }
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn concurrent_io_stats_sinks_do_not_mix(#[case] use_lite_scheduler: bool) {
        let path = Path::parse("concurrent-stats").unwrap();
        let storage = Arc::new(Storage::memory());
        storage.put(&path, &vec![0; 16_000]).await.unwrap();
        let scheduler = ScanScheduler::new(
            storage,
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_block_size(0);
        let first = Arc::new(ReadLifecycleStats::default());
        let second = Arc::new(ReadLifecycleStats::default());

        let first_read = file
            .with_io_stats(first.clone())
            .submit_request(vec![0..1_000], 0);
        let second_read = file
            .with_io_stats(second.clone())
            .submit_request(vec![2_000..3_000, 10_000..11_000], 0);
        let (first_result, second_result) = tokio::join!(first_read, second_read);
        first_result.unwrap();
        second_result.unwrap();

        assert_eq!(first.requests.load(Ordering::Relaxed), 1);
        assert_eq!(first.iops.load(Ordering::Relaxed), 1);
        assert_eq!(first.started.load(Ordering::Relaxed), 1);
        assert_eq!(first.completed.load(Ordering::Relaxed), 1);
        assert_eq!(second.requests.load(Ordering::Relaxed), 1);
        assert_eq!(second.iops.load(Ordering::Relaxed), 2);
        assert_eq!(second.started.load(Ordering::Relaxed), 2);
        assert_eq!(second.completed.load(Ordering::Relaxed), 2);
    }

    #[derive(Debug, Default)]
    struct FullForwardingRecorder {
        fragments_selected: AtomicU64,
        requests: AtomicU64,
        iops: AtomicU64,
        bytes_read: AtomicU64,
        logical_ranges: Mutex<Vec<Range<u64>>>,
        physical_ranges: Mutex<Vec<Range<u64>>>,
        cloud_attempts: AtomicU64,
        cloud_bytes: AtomicU64,
        cloud_failures: AtomicU64,
        started: AtomicU64,
        completed: AtomicU64,
    }

    impl IoStatsRecorder for FullForwardingRecorder {
        fn record_fragments_selected(&self, count: usize) {
            self.fragments_selected
                .fetch_add(count as u64, Ordering::Relaxed);
        }

        fn record_request(&self, ranges: &[Range<u64>]) {
            self.requests.fetch_add(1, Ordering::Relaxed);
            self.iops.fetch_add(ranges.len() as u64, Ordering::Relaxed);
            self.bytes_read.fetch_add(
                ranges.iter().map(|r| r.end - r.start).sum(),
                Ordering::Relaxed,
            );
        }

        fn record_request_transform(
            &self,
            logical_ranges: &[Range<u64>],
            physical_ranges: &[Range<u64>],
        ) {
            self.logical_ranges
                .lock()
                .unwrap()
                .extend_from_slice(logical_ranges);
            self.physical_ranges
                .lock()
                .unwrap()
                .extend_from_slice(physical_ranges);
            self.record_request(physical_ranges);
        }

        fn records_cloud_reader_attempts(&self) -> bool {
            true
        }

        fn record_cloud_reader_attempt(&self, body_bytes: u64, failed: bool) {
            self.cloud_attempts.fetch_add(1, Ordering::Relaxed);
            self.cloud_bytes.fetch_add(body_bytes, Ordering::Relaxed);
            if failed {
                self.cloud_failures.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn records_read_lifecycle(&self) -> bool {
            true
        }

        fn record_read_started(&self, _queue_time: Duration) {
            self.started.fetch_add(1, Ordering::Relaxed);
        }

        fn record_read_completed(&self, _read_time: Duration) {
            self.completed.fetch_add(1, Ordering::Relaxed);
        }

        fn record_aggregated_stats(&self, iops: u64, requests: u64, bytes_read: u64) {
            self.iops.fetch_add(iops, Ordering::Relaxed);
            self.requests.fetch_add(requests, Ordering::Relaxed);
            self.bytes_read.fetch_add(bytes_read, Ordering::Relaxed);
        }
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn io_stats_with_recorder_forwards_all_events_and_isolates_concurrent_reads(
        #[case] use_lite_scheduler: bool,
    ) {
        let forwarded = Arc::new(FullForwardingRecorder::default());
        let io_stats = IoStats::with_recorder(forwarded.clone());
        let recorder = io_stats.recorder();

        assert!(recorder.records_cloud_reader_attempts());
        assert!(recorder.records_read_lifecycle());
        recorder.record_fragments_selected(3);
        recorder.record_cloud_reader_attempt(512, false);
        recorder.record_cloud_reader_attempt(128, true);
        io_stats.record_request(&[0..64]);
        recorder.record_request_transform(&[0..10, 20..30], &[0..30]);
        io_stats.add_scan_stats(&ScanStats {
            iops: 5,
            requests: 2,
            bytes_read: 400,
        });

        let snap = io_stats.snapshot();
        assert_eq!(snap.requests, 4);
        assert_eq!(snap.iops, 7);
        assert_eq!(snap.bytes_read, 494);
        assert_eq!(forwarded.fragments_selected.load(Ordering::Relaxed), 3);
        assert_eq!(forwarded.requests.load(Ordering::Relaxed), 4);
        assert_eq!(forwarded.iops.load(Ordering::Relaxed), 7);
        assert_eq!(forwarded.bytes_read.load(Ordering::Relaxed), 494);
        assert_eq!(
            *forwarded.logical_ranges.lock().unwrap(),
            vec![0..10, 20..30]
        );
        assert_eq!(*forwarded.physical_ranges.lock().unwrap(), vec![0..30]);
        assert_eq!(forwarded.cloud_attempts.load(Ordering::Relaxed), 2);
        assert_eq!(forwarded.cloud_bytes.load(Ordering::Relaxed), 640);
        assert_eq!(forwarded.cloud_failures.load(Ordering::Relaxed), 1);

        // Concurrent reads on one shared FileScheduler/ScanScheduler with distinct
        // `IoStats::with_recorder` sinks must never cross-contaminate.
        let path = Path::parse("concurrent-wrapped-stats").unwrap();
        let storage = Arc::new(Storage::memory());
        storage.put(&path, &vec![0; 16_000]).await.unwrap();
        let scheduler = ScanScheduler::new(
            storage,
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let shared_file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap()
            .with_block_size(0);

        let rec_a = Arc::new(FullForwardingRecorder::default());
        let rec_b = Arc::new(FullForwardingRecorder::default());
        let stats_a = IoStats::with_recorder(rec_a.clone());
        let stats_b = IoStats::with_recorder(rec_b.clone());

        let (res_a, res_b, res_untracked) = tokio::join!(
            shared_file
                .with_io_stats(stats_a.recorder())
                .submit_request(vec![0..500], 0),
            shared_file
                .with_io_stats(stats_b.recorder())
                .submit_request(vec![2_000..3_200, 10_000..10_300], 0),
            shared_file.submit_request(vec![5_000..5_700], 0),
        );
        res_a.unwrap();
        res_b.unwrap();
        res_untracked.unwrap();

        let snap_a = stats_a.snapshot();
        assert_eq!(snap_a.requests, 1);
        assert_eq!(snap_a.iops, 1);
        assert_eq!(snap_a.bytes_read, 500);
        assert_eq!(rec_a.requests.load(Ordering::Relaxed), 1);
        assert_eq!(rec_a.iops.load(Ordering::Relaxed), 1);
        assert_eq!(rec_a.bytes_read.load(Ordering::Relaxed), 500);
        assert_eq!(rec_a.started.load(Ordering::Relaxed), 1);
        assert_eq!(rec_a.completed.load(Ordering::Relaxed), 1);

        let snap_b = stats_b.snapshot();
        assert_eq!(snap_b.requests, 1);
        assert_eq!(snap_b.iops, 2);
        assert_eq!(snap_b.bytes_read, 1_500);
        assert_eq!(rec_b.requests.load(Ordering::Relaxed), 1);
        assert_eq!(rec_b.iops.load(Ordering::Relaxed), 2);
        assert_eq!(rec_b.bytes_read.load(Ordering::Relaxed), 1_500);
        assert_eq!(rec_b.started.load(Ordering::Relaxed), 2);
        assert_eq!(rec_b.completed.load(Ordering::Relaxed), 2);

        let total = scheduler.stats();
        assert_eq!(total.bytes_read, 500 + 1_500 + 700);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn lite_lifecycle_stays_active_until_child_read_finishes() {
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                io_buffer_size_bytes: 1,
                use_lite_scheduler: Some(true),
            },
        );
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let admitted = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(BlockingReader {
            semaphore: release.clone(),
            get_range_count: admitted.clone(),
            path: Path::parse("pending-lite-read").unwrap(),
        });
        let stats = Arc::new(ReadLifecycleStats::default());
        let request = scheduler.submit_request_with_stats(
            reader,
            vec![0..1],
            0,
            false,
            Some(stats.clone()),
            None,
            None,
        );
        let request_handle = tokio::spawn(request);

        wait_until("the lite read is admitted", || {
            admitted.load(Ordering::Acquire) == 1
        })
        .await;
        assert_eq!(stats.started.load(Ordering::Relaxed), 1);
        assert_eq!(stats.completed.load(Ordering::Relaxed), 0);
        assert_eq!(stats.active.load(Ordering::Relaxed), 1);
        assert_eq!(stats.peak_active.load(Ordering::Relaxed), 1);

        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(stats.completed.load(Ordering::Relaxed), 0);
        assert_eq!(stats.active.load(Ordering::Relaxed), 1);

        release.add_permits(1);
        timeout(Duration::from_secs(1), request_handle)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(stats.completed.load(Ordering::Relaxed), 1);
        assert_eq!(stats.active.load(Ordering::Relaxed), 0);
        assert!(
            stats.max_read_time_ns.load(Ordering::Relaxed)
                >= Duration::from_millis(20).as_nanos() as u64
        );
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn read_lifecycle_balances_when_caller_is_cancelled(#[case] use_lite_scheduler: bool) {
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let get_range_count = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(BlockingReader {
            semaphore: semaphore.clone(),
            get_range_count: get_range_count.clone(),
            path: Path::parse("cancelled-read").unwrap(),
        });
        let stats = Arc::new(ReadLifecycleStats::default());
        let file = scheduler.open_reader(reader).with_io_stats(stats.clone());

        let handle = tokio::spawn(file.submit_request(vec![0..1], 0));
        wait_until("the observed read starts", || {
            get_range_count.load(Ordering::Acquire) == 1
                && stats.started.load(Ordering::Acquire) == 1
        })
        .await;
        handle.abort();
        let error = handle.await.unwrap_err();
        assert!(error.is_cancelled());

        // Standard-scheduler reads outlive the caller-side future. Lite reads
        // are dropped with it, so only the standard path needs releasing.
        if !use_lite_scheduler {
            semaphore.add_permits(1);
        }
        wait_until("the observed read completes or is dropped", || {
            stats.completed.load(Ordering::Acquire) == 1
        })
        .await;
        assert_eq!(stats.started.load(Ordering::Relaxed), 1);
        assert_eq!(stats.completed.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_priority() {
        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let mut obj_store = MockStorageBackend::default();
        let semaphore_copy = semaphore.clone();
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let semaphore = semaphore.clone();
                let base_store = base_store.clone();
                let location = location.clone();
                async move {
                    semaphore.acquire().await.unwrap().forget();
                    base_store.get_opts(&location, options).await
                }
                .boxed()
            });
        let obj_store = test_storage(Arc::new(obj_store), "mem", Some(500), 1, false, None);

        let config = SchedulerConfig {
            io_buffer_size_bytes: 1024 * 1024,
            use_lite_scheduler: None,
        };

        let scan_scheduler = ScanScheduler::new(obj_store, config);

        let file_scheduler = scan_scheduler
            .open_file(&Path::parse("foo").unwrap(), &CachedFileSize::new(1000))
            .await
            .unwrap();

        // Issue a request, priority doesn't matter, it will be submitted
        // immediately (it will go pending)
        // Note: the timeout is to prevent a deadlock if the test fails.
        let first_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..10, 0),
        )
        .boxed();

        // Issue another low priority request (it will go in queue)
        let mut second_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..20, 100),
        )
        .boxed();

        // Issue a high priority request (it will go in queue and should bump
        // the other queued request down)
        let mut third_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..30, 0),
        )
        .boxed();

        // Finish one file, should be the in-flight first request
        semaphore_copy.add_permits(1);
        assert!(first_fut.await.unwrap().unwrap().len() == 10);
        // Other requests should not be finished
        assert!(poll!(&mut second_fut).is_pending());
        assert!(poll!(&mut third_fut).is_pending());

        // Next should be high priority request
        semaphore_copy.add_permits(1);
        assert!(third_fut.await.unwrap().unwrap().len() == 30);
        assert!(poll!(&mut second_fut).is_pending());

        // Finally, the low priority request
        semaphore_copy.add_permits(1);
        assert!(second_fut.await.unwrap().unwrap().len() == 20);
    }

    #[tokio::test]
    async fn test_standard_scheduler_state_tracks_queue_state() {
        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let mut obj_store = MockStorageBackend::default();
        let semaphore_copy = semaphore.clone();
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let semaphore = semaphore.clone();
                let base_store = base_store.clone();
                let location = location.clone();
                async move {
                    semaphore.acquire().await.unwrap().forget();
                    base_store.get_opts(&location, options).await
                }
                .boxed()
            });
        let obj_store = test_storage(Arc::new(obj_store), "mem", Some(500), 1, false, None);

        let scheduler = ScanScheduler::new(
            obj_store,
            SchedulerConfig {
                io_buffer_size_bytes: 1024 * 1024,
                use_lite_scheduler: Some(false),
            },
        );
        let file_scheduler = scheduler
            .open_file(&Path::parse("foo").unwrap(), &CachedFileSize::new(1000))
            .await
            .unwrap();

        let first_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..10, 0),
        )
        .boxed();
        let second_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..20, 100),
        )
        .boxed();
        let third_fut = timeout(
            Duration::from_secs(10),
            file_scheduler.submit_single(0..30, 0),
        )
        .boxed();

        let io_queue = match &scheduler.io_queue {
            IoQueueType::Standard(io_queue) => io_queue.clone(),
            IoQueueType::Lite(_) => unreachable!("test forces the standard scheduler"),
        };
        let (
            io_capacity,
            iops_available,
            pending_bytes,
            bytes_reserved,
            priorities_in_flight,
            head_task_bytes,
            head_task_blocked_by_iops,
            head_task_blocked_by_bytes,
        ) = timeout(Duration::from_secs(5), async {
            loop {
                let observed = {
                    let state = io_queue.state.lock().unwrap();
                    let active_iops = state.io_capacity.saturating_sub(state.iops_avail);
                    if active_iops == 1 && state.pending_requests.len() == 2 {
                        let pending_bytes = state
                            .pending_requests
                            .iter()
                            .map(IoTask::num_bytes)
                            .sum::<u64>();
                        let head_task = state.pending_requests.peek().unwrap();
                        let bypasses_bytes = state.no_backpressure
                            || head_task.bypass_backpressure
                            || head_task.priority <= state.priorities_in_flight.min_in_flight();
                        Some((
                            state.io_capacity,
                            state.iops_avail,
                            pending_bytes,
                            state.io_buffer_size as i64 - state.bytes_avail,
                            state.priorities_in_flight.len(),
                            head_task.num_bytes(),
                            state.iops_avail == 0,
                            !bypasses_bytes && head_task.num_bytes() as i64 > state.bytes_avail,
                        ))
                    } else {
                        None
                    }
                };
                if let Some(observed) = observed {
                    break observed;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        assert_eq!(io_capacity, 1);
        assert_eq!(iops_available, 0);
        assert_eq!(pending_bytes, 50);
        assert_eq!(bytes_reserved, 10);
        assert_eq!(priorities_in_flight, 1);
        assert_eq!(head_task_bytes, 30);
        assert!(head_task_blocked_by_iops);
        assert!(!head_task_blocked_by_bytes);

        semaphore_copy.add_permits(3);
        assert_eq!(first_fut.await.unwrap().unwrap().len(), 10);
        assert_eq!(third_fut.await.unwrap().unwrap().len(), 30);
        assert_eq!(second_fut.await.unwrap().unwrap().len(), 20);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_backpressure() {
        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![0; 100000].into())
            .await
            .unwrap();

        let bytes_read = Arc::new(AtomicU64::from(0));
        let mut obj_store = MockStorageBackend::default();
        let bytes_read_copy = bytes_read.clone();
        // Wraps the obj_store to keep track of how many bytes have been read
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let range = options.range.as_ref().unwrap();
                let num_bytes = range.end - range.start;
                bytes_read_copy.fetch_add(num_bytes, Ordering::Release);
                let location = location.clone();
                let base_store = base_store.clone();
                async move { base_store.get_opts(&location, options).await }.boxed()
            });
        let obj_store = test_storage(Arc::new(obj_store), "mem", Some(500), 1, false, None);

        let config = SchedulerConfig {
            io_buffer_size_bytes: 10,
            use_lite_scheduler: None,
        };

        let scan_scheduler = ScanScheduler::new(obj_store.clone(), config);

        let file_scheduler = scan_scheduler
            .open_file(&Path::parse("foo").unwrap(), &CachedFileSize::new(100000))
            .await
            .unwrap();

        let wait_for_idle = || async move {
            let handle = Handle::current();
            while handle.metrics().num_alive_tasks() != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let wait_for_bytes_read_and_idle = |target_bytes: u64| {
            // We need to move `target` but don't want to move `bytes_read`
            let bytes_read = &bytes_read;
            async move {
                let bytes_read_copy = bytes_read.clone();
                while bytes_read_copy.load(Ordering::Acquire) < target_bytes {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                wait_for_idle().await;
            }
        };

        // This read will begin immediately
        let first_fut = file_scheduler.submit_single(0..5, 0);
        // This read should also begin immediately
        let second_fut = file_scheduler.submit_single(0..5, 0);
        // This read will be throttled
        let third_fut = file_scheduler.submit_single(0..3, 0);
        // Two tasks (third_fut and unit test)
        wait_for_bytes_read_and_idle(10).await;

        assert_eq!(first_fut.await.unwrap().len(), 5);
        // One task (unit test)
        wait_for_bytes_read_and_idle(13).await;

        // 2 bytes are ready but 5 bytes requested, read will be blocked
        let fourth_fut = file_scheduler.submit_single(0..5, 0);
        wait_for_bytes_read_and_idle(13).await;

        // Out of order completion is ok, will unblock backpressure
        assert_eq!(third_fut.await.unwrap().len(), 3);
        wait_for_bytes_read_and_idle(18).await;

        assert_eq!(second_fut.await.unwrap().len(), 5);
        // At this point there are 5 bytes available in backpressure queue
        // Now we issue multi-read that can be partially fulfilled, it will read some bytes but
        // not all of them. (using large range gap to ensure request not coalesced)
        //
        // I'm actually not sure this behavior is great.  It's possible that we should just
        // block until we can fulfill the entire request.
        let fifth_fut = file_scheduler.submit_request(vec![0..3, 90000..90007], 0);
        wait_for_bytes_read_and_idle(21).await;

        // Fifth future should eventually finish due to deadlock prevention
        let fifth_bytes = tokio::time::timeout(Duration::from_secs(10), fifth_fut)
            .await
            .unwrap();
        assert_eq!(
            fifth_bytes.unwrap().iter().map(|b| b.len()).sum::<usize>(),
            10
        );

        // And now let's just make sure that we can read the rest of the data
        assert_eq!(fourth_fut.await.unwrap().len(), 5);
        wait_for_bytes_read_and_idle(28).await;

        // Ensure deadlock prevention timeout can be disabled
        let config = SchedulerConfig {
            io_buffer_size_bytes: 10,
            use_lite_scheduler: None,
        };

        let scan_scheduler = ScanScheduler::new(obj_store, config);
        let file_scheduler = scan_scheduler
            .open_file(&Path::parse("foo").unwrap(), &CachedFileSize::new(100000))
            .await
            .unwrap();

        let first_fut = file_scheduler.submit_single(0..10, 0);
        let second_fut = file_scheduler.submit_single(0..10, 0);

        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(first_fut.await.unwrap().len(), 10);
        assert_eq!(second_fut.await.unwrap().len(), 10);
    }

    #[derive(Debug)]
    struct BlockingReader {
        semaphore: Arc<tokio::sync::Semaphore>,
        get_range_count: Arc<AtomicU64>,
        path: Path,
    }

    impl lance_core::deepsize::DeepSizeOf for BlockingReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    impl Reader for BlockingReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            4096
        }

        fn io_parallelism(&self) -> usize {
            1
        }

        fn size(&self) -> futures::future::BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async { Ok(1_000_000) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            self.get_range_count.fetch_add(1, Ordering::Release);
            let semaphore = self.semaphore.clone();
            let num_bytes = range.end - range.start;
            Box::pin(async move {
                semaphore.acquire().await.unwrap().forget();
                Ok(Bytes::from(vec![0u8; num_bytes]))
            })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::from(vec![0u8; 1_000_000])) })
        }
    }

    struct PendingReadGuard {
        was_cancelled: Arc<AtomicBool>,
        is_complete: bool,
    }

    impl PendingReadGuard {
        fn new(was_cancelled: Arc<AtomicBool>) -> Self {
            Self {
                was_cancelled,
                is_complete: false,
            }
        }

        fn complete(&mut self) {
            self.is_complete = true;
        }
    }

    impl Drop for PendingReadGuard {
        fn drop(&mut self) {
            if !self.is_complete {
                self.was_cancelled.store(true, Ordering::Release);
            }
        }
    }

    #[derive(Debug)]
    struct ControlledFailureReader {
        path: Path,
        failure_range_start: usize,
        started: Arc<tokio::sync::Semaphore>,
        sibling_polled: Arc<tokio::sync::Semaphore>,
        failure_finished: Arc<tokio::sync::Semaphore>,
        failure_release: Arc<tokio::sync::Semaphore>,
        sibling_release: Arc<tokio::sync::Semaphore>,
        sibling_was_cancelled: Arc<AtomicBool>,
    }

    impl lance_core::deepsize::DeepSizeOf for ControlledFailureReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    impl Reader for ControlledFailureReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            1
        }

        fn io_parallelism(&self) -> usize {
            2
        }

        fn size(&self) -> futures::future::BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async { Ok(3) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            self.started.add_permits(1);
            let num_bytes = range.end - range.start;
            if range.start == self.failure_range_start {
                let failure_finished = self.failure_finished.clone();
                let failure_release = self.failure_release.clone();
                Box::pin(async move {
                    failure_release.acquire().await.unwrap().forget();
                    failure_finished.add_permits(1);
                    Err(StorageError::Generic {
                        store: "controlled failure reader",
                        source: Box::new(io::Error::other("injected range failure")),
                    })
                })
            } else if range.start <= 1 {
                let sibling_polled = self.sibling_polled.clone();
                let sibling_release = self.sibling_release.clone();
                let mut guard = PendingReadGuard::new(self.sibling_was_cancelled.clone());
                Box::pin(async move {
                    sibling_polled.add_permits(1);
                    sibling_release.acquire().await.unwrap().forget();
                    guard.complete();
                    Ok(Bytes::from(vec![0_u8; num_bytes]))
                })
            } else {
                Box::pin(async move { Ok(Bytes::from(vec![0_u8; num_bytes])) })
            }
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::from(vec![0_u8; 3])) })
        }
    }

    struct ControlledFailureState {
        reader: Arc<dyn Reader>,
        started: Arc<tokio::sync::Semaphore>,
        sibling_polled: Arc<tokio::sync::Semaphore>,
        failure_finished: Arc<tokio::sync::Semaphore>,
        failure_release: Arc<tokio::sync::Semaphore>,
        sibling_release: Arc<tokio::sync::Semaphore>,
        sibling_was_cancelled: Arc<AtomicBool>,
    }

    fn controlled_failure_state(failure_range_start: usize) -> ControlledFailureState {
        let started = Arc::new(tokio::sync::Semaphore::new(0));
        let sibling_polled = Arc::new(tokio::sync::Semaphore::new(0));
        let failure_finished = Arc::new(tokio::sync::Semaphore::new(0));
        let failure_release = Arc::new(tokio::sync::Semaphore::new(0));
        let sibling_release = Arc::new(tokio::sync::Semaphore::new(0));
        let sibling_was_cancelled = Arc::new(AtomicBool::new(false));
        let reader = Arc::new(ControlledFailureReader {
            path: Path::parse("controlled").unwrap(),
            failure_range_start,
            started: started.clone(),
            sibling_polled: sibling_polled.clone(),
            failure_finished: failure_finished.clone(),
            failure_release: failure_release.clone(),
            sibling_release: sibling_release.clone(),
            sibling_was_cancelled: sibling_was_cancelled.clone(),
        });

        ControlledFailureState {
            reader,
            started,
            sibling_polled,
            failure_finished,
            failure_release,
            sibling_release,
            sibling_was_cancelled,
        }
    }

    #[derive(Debug)]
    struct TestPayloadBudget {
        limit: u64,
        used: Arc<AtomicU64>,
    }

    struct TestPayloadReservation {
        used: Arc<AtomicU64>,
        bytes: u64,
    }

    impl Drop for TestPayloadReservation {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }

    impl PayloadReadBudget for TestPayloadBudget {
        fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>> {
            self.used
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    used.checked_add(bytes).filter(|total| *total <= self.limit)
                })
                .map_err(|_| Error::execution(format!("test read budget refuses {bytes} bytes")))?;
            Ok(Box::new(TestPayloadReservation {
                used: self.used.clone(),
                bytes,
            }))
        }
    }

    #[tokio::test]
    async fn budgeted_payload_reads_reserve_coalesced_bytes_and_hold_slices() {
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(BlockingReader {
            semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            get_range_count: reads.clone(),
            path: Path::from("budgeted"),
        });
        let file = scheduler.open_reader(reader).with_block_size(4);
        let used = Arc::new(AtomicU64::new(0));
        let constrain = |limit| {
            file.clone()
                .with_payload_read_budget(Arc::new(TestPayloadBudget {
                    limit,
                    used: used.clone(),
                }))
                .unwrap()
        };
        let ranges = vec![0..4, 8..12];
        // The merged range needs 12 bytes for the transport and 12 for the
        // response. Reassembly may keep another 8 while that backing is live.
        let rejected = constrain(31)
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap_err();
        assert!(rejected.to_string().contains("refuses 32 bytes"));
        assert_eq!(reads.load(Ordering::Acquire), 0);
        assert_eq!(used.load(Ordering::Acquire), 0);

        let result = constrain(32).submit_request(ranges, 0).await.unwrap();
        assert_eq!(reads.load(Ordering::Acquire), 1);
        assert_eq!(result.iter().map(Bytes::len).sum::<usize>(), 8);
        let slice = result[1].slice(1..3);
        drop(result);
        assert_eq!(used.load(Ordering::Acquire), 32);
        drop(slice);
        assert_eq!(used.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn budgeted_payload_reads_fetch_only_the_admitted_range_in_a_small_file() {
        let path = Path::from("small-index.lance");
        let base_store = memory_backend();
        base_store
            .put(&path, Bytes::from(vec![0x5a; 1024]).into())
            .await
            .unwrap();
        let mut mock = MockStorageBackend::default();
        mock.expect_get_opts()
            .once()
            .returning(move |location, opt| {
                assert_eq!(opt.range, Some(1016..1024));
                let base_store = base_store.clone();
                let location = location.clone();
                async move { base_store.get_opts(&location, opt).await }.boxed()
            });
        let store = test_storage(Arc::new(mock), "mem", Some(4096), 1, false, None);
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let budget = Arc::new(TestPayloadBudget {
            limit: 24,
            used: Arc::new(AtomicU64::new(0)),
        });
        let file = scheduler
            .open_file_with_payload_read_budget(
                &path,
                0,
                &CachedFileSize::new(1024),
                budget.clone(),
            )
            .await
            .unwrap();
        let bytes = file.submit_single(1016..1024, 0).await.unwrap();
        assert_eq!(bytes.as_ref(), &[0x5a; 8]);
        assert_eq!(budget.used.load(Ordering::Acquire), 24);
        drop(bytes);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    #[rstest]
    #[case::retained_waiter(false)]
    #[case::cancelled_waiter(true)]
    #[tokio::test]
    async fn budgeted_payload_reads_keep_charge_until_failed_batches_settle(
        #[case] cancel_waiter: bool,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            let scheduler = ScanScheduler::new(
                scheduler_test_storage(),
                SchedulerConfig {
                    use_lite_scheduler: Some(false),
                    ..SchedulerConfig::default_for_testing()
                },
            );
            let state = controlled_failure_state(2);
            let used = Arc::new(AtomicU64::new(0));
            let file = scheduler
                .open_reader(state.reader.clone())
                .with_block_size(0)
                .with_payload_read_budget(Arc::new(TestPayloadBudget {
                    limit: 6,
                    used: used.clone(),
                }))
                .unwrap();
            // Keep a gap so these ranges remain two separate physical reads.
            let request = tokio::spawn(file.submit_request(vec![0..1, 2..3], 0));
            state.started.acquire_many(2).await.unwrap().forget();
            state.sibling_polled.acquire().await.unwrap().forget();
            if cancel_waiter {
                request.abort();
            }
            state.failure_release.add_permits(1);
            state.failure_finished.acquire().await.unwrap().forget();
            let refused = file.submit_single(2..3, 0).await.unwrap_err();
            assert!(refused.to_string().contains("refuses 3 bytes"));
            assert_eq!(used.load(Ordering::Acquire), 6);

            state.sibling_release.add_permits(1);
            if cancel_waiter {
                assert!(request.await.unwrap_err().is_cancelled());
            } else {
                let error = request.await.unwrap().unwrap_err();
                assert!(error.to_string().contains("injected range failure"));
            }
            while used.load(Ordering::Acquire) != 0 {
                tokio::task::yield_now().await;
            }
            assert!(!state.sibling_was_cancelled.load(Ordering::Acquire));
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn caller_drop_prunes_admitted_ranges_and_holds_active_payload_charge() {
        let scheduler = ScanScheduler::new_with_io_parallelism(
            scheduler_test_storage(),
            SchedulerConfig {
                io_buffer_size_bytes: 8,
                use_lite_scheduler: Some(false),
            },
            NonZeroU32::new(1).unwrap(),
        );
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let reads_started = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(BlockingReader {
            semaphore: release.clone(),
            get_range_count: reads_started.clone(),
            path: Path::parse("admitted").unwrap(),
        });
        let used = Arc::new(AtomicU64::new(0));
        let file = scheduler
            .open_reader(reader)
            .with_block_size(0)
            .with_payload_read_budget(Arc::new(TestPayloadBudget {
                limit: 12,
                used: used.clone(),
            }))
            .unwrap();

        let request = tokio::spawn(file.submit_request(vec![0..1, 2..3, 4..5, 6..7], 0));
        wait_until("one admitted range starts", || {
            reads_started.load(Ordering::Acquire) == 1
        })
        .await;
        request.abort();
        assert!(request.await.unwrap_err().is_cancelled());
        assert_eq!(scheduler.reserved_bytes(), 1);
        assert_eq!(used.load(Ordering::Acquire), 12);

        release.add_permits(4);
        wait_until("the admitted payload reservation is refunded", || {
            used.load(Ordering::Acquire) == 0
        })
        .await;
        assert_eq!(reads_started.load(Ordering::Acquire), 1);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    fn scheduler_test_storage() -> Arc<Storage> {
        test_storage(memory_backend(), "mem", Some(1), 2, false, None)
    }

    async fn scheduler_test_storage_with_error_mode(error_mode: &str) -> Arc<Storage> {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    error_mode.to_string(),
                )]),
            ))),
            ..Default::default()
        };
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), "memory:///", &params)
            .await
            .unwrap()
            .0
    }

    fn scheduler_test_storage_from_assembled_config(error_mode: &str) -> Arc<Storage> {
        let storage_options = HashMap::from([(
            SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
            error_mode.to_string(),
        )]);
        test_storage(
            memory_backend(),
            "mem",
            Some(1),
            2,
            false,
            Some(&storage_options),
        )
    }

    #[tokio::test]
    async fn scheduler_inherits_storage_option_error_mode() {
        let storage = scheduler_test_storage_with_error_mode("fail_fast").await;
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(false),
        };

        let scheduler = ScanScheduler::new(storage, config);
        assert_eq!(scheduler.error_mode, SchedulerErrorMode::FailFast);
    }

    #[rstest]
    #[case::standard(false, false)]
    #[case::lite(true, false)]
    #[case::public_storage_constructor(false, true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn fail_fast_cancels_related_tasks_and_preserves_original_error(
        #[case] use_lite_scheduler: bool,
        #[case] is_public_storage_constructor: bool,
    ) {
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(use_lite_scheduler),
        };
        let storage = if is_public_storage_constructor {
            scheduler_test_storage_from_assembled_config("fail_fast")
        } else {
            scheduler_test_storage_with_error_mode("fail_fast").await
        };
        let scheduler = ScanScheduler::new(storage, config);
        let state = controlled_failure_state(1);
        let request = scheduler.submit_request(state.reader.clone(), vec![0..1, 1..2], 0, false);
        let request_handle = tokio::spawn(request);

        timeout(Duration::from_secs(1), state.started.acquire_many(2))
            .await
            .unwrap()
            .unwrap()
            .forget();
        timeout(Duration::from_secs(1), state.sibling_polled.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        state.failure_release.add_permits(1);
        timeout(Duration::from_secs(1), state.failure_finished.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();

        let error = timeout(Duration::from_secs(1), request_handle)
            .await
            .expect("fail-fast request did not return after a related task failed")
            .unwrap()
            .unwrap_err();
        assert!(matches!(&error, Error::IO { .. }));
        assert!(
            error.to_string().contains("injected range failure"),
            "the triggering error must be preserved: {error}"
        );
        assert!(
            state.sibling_was_cancelled.load(Ordering::Acquire),
            "the blocked sibling read was not cancelled"
        );

        let unrelated = scheduler
            .submit_request(state.reader, vec![2..3], 1, false)
            .await
            .unwrap();
        assert_eq!(unrelated, vec![Bytes::from_static(&[0])]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn fail_fast_refunds_only_admitted_task_reservations() {
        let storage_options = HashMap::from([(
            SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
            "fail_fast".to_string(),
        )]);
        let storage = test_storage(
            memory_backend(),
            "mem",
            Some(1),
            1,
            false,
            Some(&storage_options),
        );
        let scheduler = ScanScheduler::new(
            storage,
            SchedulerConfig {
                io_buffer_size_bytes: 1024,
                use_lite_scheduler: Some(false),
            },
        );
        let io_queue = match &scheduler.io_queue {
            IoQueueType::Standard(io_queue) => io_queue.clone(),
            IoQueueType::Lite(_) => unreachable!("test forces the standard scheduler"),
        };
        let state = controlled_failure_state(1);
        let priority = 7;

        // Keep an unrelated response unconsumed so its reservation must survive
        // the failing response's refund.
        let unrelated = scheduler.submit_request(state.reader.clone(), vec![0..1], priority, false);
        timeout(Duration::from_secs(1), state.started.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        timeout(Duration::from_secs(1), state.sibling_polled.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();

        // Only one failing task can be admitted while the unrelated response is
        // unconsumed. Its identical sibling must remain queued until cancellation.
        let failing =
            scheduler.submit_request(state.reader.clone(), vec![1..2, 1..2], priority, false);
        {
            let state = io_queue.state.lock().unwrap();
            assert_eq!(state.pending_requests.len(), 2);
            assert_eq!(state.priorities_in_flight.len(), 1);
        }

        state.sibling_release.add_permits(1);
        timeout(Duration::from_secs(1), state.started.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        {
            let state = io_queue.state.lock().unwrap();
            assert_eq!(state.pending_requests.len(), 1);
            assert_eq!(state.priorities_in_flight.len(), 2);
        }

        state.failure_release.add_permits(1);
        let error = timeout(Duration::from_secs(1), failing)
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            error.to_string().contains("injected range failure"),
            "the triggering error must be preserved: {error}"
        );

        {
            let state = io_queue.state.lock().unwrap();
            assert!(state.pending_requests.is_empty());
            assert_eq!(
                state.priorities_in_flight.len(),
                1,
                "queued cancellation refunded the unrelated in-flight reservation"
            );
        }

        assert_eq!(unrelated.await.unwrap(), vec![Bytes::from_static(&[0])]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn default_standard_scheduler_waits_for_sibling_after_error() {
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(false),
        };
        let scheduler = ScanScheduler::new(scheduler_test_storage(), config);
        let state = controlled_failure_state(1);
        let request = scheduler.submit_request(state.reader.clone(), vec![0..1, 1..2], 0, false);
        let mut request_handle = tokio::spawn(request);

        timeout(Duration::from_secs(1), state.started.acquire_many(2))
            .await
            .unwrap()
            .unwrap()
            .forget();
        timeout(Duration::from_secs(1), state.sibling_polled.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        state.failure_release.add_permits(1);

        assert!(
            timeout(Duration::from_millis(50), &mut request_handle)
                .await
                .is_err(),
            "best-effort request returned before its blocked sibling finished"
        );
        assert!(
            !state.sibling_was_cancelled.load(Ordering::Acquire),
            "best-effort mode cancelled a sibling read"
        );

        state.sibling_release.add_permits(1);
        let error = timeout(Duration::from_secs(1), request_handle)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(matches!(&error, Error::IO { .. }));
        assert!(
            error.to_string().contains("injected range failure"),
            "the original error was not returned: {error}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn default_lite_scheduler_preserves_ordered_error_handling() {
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(true),
        };
        let scheduler = ScanScheduler::new(scheduler_test_storage(), config);
        let state = controlled_failure_state(0);
        let stats = Arc::new(ReadLifecycleStats::default());
        let request = scheduler.submit_request_with_stats(
            state.reader,
            vec![0..1, 1..2],
            0,
            false,
            Some(stats.clone()),
            None,
            None,
        );
        let request_handle = tokio::spawn(request);

        timeout(Duration::from_secs(1), state.started.acquire_many(2))
            .await
            .unwrap()
            .unwrap()
            .forget();
        state.failure_release.add_permits(1);
        timeout(Duration::from_secs(1), state.failure_finished.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();

        let error = timeout(Duration::from_secs(1), request_handle)
            .await
            .expect("lite scheduler did not return the first range error")
            .unwrap()
            .unwrap_err();
        assert!(matches!(&error, Error::IO { .. }));
        assert!(
            error.to_string().contains("injected range failure"),
            "the original error was not returned: {error}"
        );
        assert!(
            state.sibling_was_cancelled.load(Ordering::Acquire),
            "dropping the remaining ordered task did not cancel it"
        );
        assert!(
            state.sibling_polled.try_acquire().is_err(),
            "the later sibling should not be polled before the first task completes"
        );
        assert_eq!(stats.started.load(Ordering::Relaxed), 2);
        assert_eq!(stats.completed.load(Ordering::Relaxed), 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_same_priority_chunks_continue_after_higher_priority_request() {
        let obj_store = test_storage(memory_backend(), "mem", Some(4096), 1, false, None);
        let scheduler = ScanScheduler::new(
            obj_store,
            SchedulerConfig {
                io_buffer_size_bytes: 10,
                use_lite_scheduler: Some(false),
            },
        );
        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let reader: Arc<dyn Reader> = Arc::new(BlockingReader {
            semaphore: semaphore.clone(),
            get_range_count: Arc::new(AtomicU64::new(0)),
            path: Path::parse("test").unwrap(),
        });

        let low_priority =
            scheduler.submit_request(reader.clone(), vec![0..6, 100..106], 10, false);
        let high_priority = scheduler.submit_request(reader, vec![200..204], 0, false);

        semaphore.add_permits(3);
        let low_priority = timeout(Duration::from_secs(5), low_priority)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            low_priority.iter().map(|bytes| bytes.len()).sum::<usize>(),
            12
        );

        let high_priority = timeout(Duration::from_secs(5), high_priority)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(high_priority[0].len(), 4);
    }

    /// A Reader that tracks how many times get_range has been called.
    #[derive(Debug)]
    struct TrackingReader {
        get_range_count: Arc<AtomicU64>,
        path: Path,
    }

    impl lance_core::deepsize::DeepSizeOf for TrackingReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    impl Reader for TrackingReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            4096
        }

        fn io_parallelism(&self) -> usize {
            1
        }

        fn size(&self) -> futures::future::BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async { Ok(1_000_000) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, StorageResult<Bytes>> {
            self.get_range_count.fetch_add(1, Ordering::Release);
            let num_bytes = range.end - range.start;
            Box::pin(async move { Ok(Bytes::from(vec![0u8; num_bytes])) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async { Ok(Bytes::from(vec![0u8; 1_000_000])) })
        }
    }

    #[tokio::test]
    async fn test_io_parallelism_overrides_store() {
        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let in_flight = Arc::new(AtomicU64::new(0));
        let max_in_flight = Arc::new(AtomicU64::new(0));
        let first_two_started = Arc::new(tokio::sync::Barrier::new(2));
        let mut obj_store = MockStorageBackend::default();
        let (in_flight_copy, max_in_flight_copy, first_two_started_copy) = (
            in_flight.clone(),
            max_in_flight.clone(),
            first_two_started.clone(),
        );
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let in_flight = in_flight_copy.clone();
                let max_in_flight = max_in_flight_copy.clone();
                let first_two_started = first_two_started_copy.clone();
                let base_store = base_store.clone();
                let location = location.clone();
                async move {
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(now, Ordering::SeqCst);
                    if now <= 2 {
                        first_two_started.wait().await;
                    }
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    base_store.get_opts(&location, options).await
                }
                .boxed()
            });
        // The store allows 8 requests at once; the scheduler is limited to 2.
        let obj_store = test_storage(Arc::new(obj_store), "mem", Some(10), 8, false, None);
        // Asking for the lite scheduler too must not lift the limit.
        let config = SchedulerConfig::default_for_testing().with_lite_scheduler();
        let scheduler =
            ScanScheduler::new_with_io_parallelism(obj_store, config, NonZeroU32::new(2).unwrap());
        let file_scheduler = scheduler
            .open_file(&some_path, &CachedFileSize::new(1000))
            .await
            .unwrap();

        let reads = (0..8).map(|i| file_scheduler.submit_single(i * 100..i * 100 + 10, 0));
        tokio::time::timeout(Duration::from_secs(5), futures::future::try_join_all(reads))
            .await
            .expect("two reads should reach the barrier")
            .unwrap();
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn automatic_io_budget_respects_container_memory() {
        let mib = 1 << 20;
        assert_eq!(automatic_io_buffer_bytes(None), 256 * mib);
        assert_eq!(automatic_io_buffer_bytes(Some(256 * mib)), 32 * mib);
        assert_eq!(automatic_io_buffer_bytes(Some(16 * 1024 * mib)), 512 * mib);
        assert_eq!(automatic_io_buffer_bytes(Some(u64::MAX)), 2 * 1024 * mib);
    }

    #[tokio::test]
    async fn test_large_io_parallelism_caps_preallocation() {
        assert_eq!(
            SchedulerConfig::max_bandwidth_bytes(u32::MAX as usize),
            MAX_BANDWIDTH_BYTES_PER_IO_THREAD * u32::MAX as u64
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            SchedulerConfig::max_bandwidth_bytes(usize::MAX),
            i64::MAX as u64
        );

        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![42u8; 64].into())
            .await
            .unwrap();

        let obj_store = test_storage(base_store, "mem", Some(10), u32::MAX as usize, false, None);

        // Standard scheduler with NonZeroU32::MAX must not over-allocate.
        let config = SchedulerConfig::new(SchedulerConfig::max_bandwidth_bytes(u32::MAX as usize));
        let scheduler =
            ScanScheduler::new_with_io_parallelism(obj_store.clone(), config, NonZeroU32::MAX);
        let file_scheduler = scheduler
            .open_file(&some_path, &CachedFileSize::new(64))
            .await
            .unwrap();
        let bytes = file_scheduler.submit_single(0..16, 0).await.unwrap();
        assert_eq!(bytes.as_ref(), [42u8; 16].as_slice());

        // Lite scheduler with a huge store io_parallelism must also avoid over-allocation.
        let lite_scheduler = ScanScheduler::new(
            obj_store,
            SchedulerConfig::default_for_testing().with_lite_scheduler(),
        );
        let lite_file_scheduler = lite_scheduler
            .open_file(&some_path, &CachedFileSize::new(64))
            .await
            .unwrap();
        let lite_bytes = lite_file_scheduler.submit_single(0..16, 0).await.unwrap();
        assert_eq!(lite_bytes.as_ref(), [42u8; 16].as_slice());
    }

    #[tokio::test]
    async fn test_lite_scheduler_submits_eagerly() {
        let obj_store = Arc::new(Storage::memory());
        let config = SchedulerConfig::default_for_testing().with_lite_scheduler();
        let scheduler = ScanScheduler::new(obj_store, config);

        let get_range_count = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(TrackingReader {
            get_range_count: get_range_count.clone(),
            path: Path::parse("test").unwrap(),
        });

        // Submit several requests. The lite scheduler should call get_range
        // eagerly during submit (before the returned future is polled).
        let fut1 = scheduler.submit_request(reader.clone(), vec![0..100], 0, false);
        let fut2 = scheduler.submit_request(reader.clone(), vec![100..200], 10, false);
        let fut3 = scheduler.submit_request(reader.clone(), vec![200..300], 20, false);

        // get_range must have been called for all 3 requests already.
        assert_eq!(get_range_count.load(Ordering::Acquire), 3);

        // The futures should still resolve with the correct data.
        assert_eq!(fut1.await.unwrap()[0].len(), 100);
        assert_eq!(fut2.await.unwrap()[0].len(), 100);
        assert_eq!(fut3.await.unwrap()[0].len(), 100);
    }

    #[tokio::test]
    async fn test_storage_selects_scheduler() {
        // Memory reads complete when issued, so memory stores use the lite
        // scheduler when config is None
        for uri in ["memory://", "shared-memory://scheduler-selection"] {
            let (memory_store, _) = Storage::from_uri(uri).await.unwrap();
            assert!(memory_store.prefers_lite_scheduler());
            let config = SchedulerConfig {
                io_buffer_size_bytes: 256 * 1024 * 1024,
                use_lite_scheduler: None,
            };
            let scheduler = ScanScheduler::new(memory_store.clone(), config);
            assert!(scheduler.uses_lite_scheduler());

            // Explicit Some(false) overrides a memory store's preference
            let config = SchedulerConfig {
                io_buffer_size_bytes: 256 * 1024 * 1024,
                use_lite_scheduler: Some(false),
            };
            let scheduler = ScanScheduler::new(memory_store, config);
            assert!(!scheduler.uses_lite_scheduler());
        }

        // A local file:// store keeps the standard scheduler
        let local_store = Arc::new(Storage::local());
        assert!(!local_store.prefers_lite_scheduler());

        // Only the built-in file provider declares io_uring, and it registers
        // its file+uring:// scheme on Linux alone.
        #[cfg(target_os = "linux")]
        {
            // A file+uring:// store should use the lite scheduler when config is None
            let (uring_store, _) = Storage::from_uri("file+uring:///tmp").await.unwrap();
            assert!(uring_store.prefers_lite_scheduler());
            let config = SchedulerConfig {
                io_buffer_size_bytes: 256 * 1024 * 1024,
                use_lite_scheduler: None,
            };
            let scheduler = ScanScheduler::new(uring_store.clone(), config);
            assert!(scheduler.uses_lite_scheduler());

            // Explicit Some(false) overrides a file+uring:// store's preference
            let config = SchedulerConfig {
                io_buffer_size_bytes: 256 * 1024 * 1024,
                use_lite_scheduler: Some(false),
            };
            let scheduler = ScanScheduler::new(uring_store, config);
            assert!(!scheduler.uses_lite_scheduler());
        }
    }

    #[test_log::test(tokio::test(flavor = "multi_thread"))]
    async fn stress_backpressure() {
        // This test ensures that the backpressure mechanism works correctly with
        // regards to priority.  In other words, as long as all requests are consumed
        // in priority order then the backpressure mechanism should not deadlock
        let some_path = Path::parse("foo").unwrap();
        let obj_store = Arc::new(Storage::memory());
        obj_store
            .put(&some_path, vec![0; 100000].as_slice())
            .await
            .unwrap();

        // Only one request will be allowed in
        let config = SchedulerConfig {
            io_buffer_size_bytes: 1,
            use_lite_scheduler: Some(false),
        };
        let scan_scheduler = ScanScheduler::new(obj_store.clone(), config);
        let file_scheduler = scan_scheduler
            .open_file(&some_path, &CachedFileSize::unknown())
            .await
            .unwrap();

        let mut futs = Vec::with_capacity(10000);
        for idx in 0..10000 {
            futs.push(file_scheduler.submit_single(idx..idx + 1, idx));
        }

        for fut in futs {
            fut.await.unwrap();
        }
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_zero_buffer_size_no_backpressure(#[case] use_lite_scheduler: bool) {
        // With io_buffer_size_bytes=0 (no_backpressure=true), reads at any priority go
        // through without blocking, even though a zero budget would normally halt all I/O.
        let obj_store = Arc::new(Storage::memory());
        let config = SchedulerConfig {
            io_buffer_size_bytes: 0,
            use_lite_scheduler: Some(use_lite_scheduler),
        };
        let scheduler = ScanScheduler::new(obj_store, config);

        let get_range_count = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(TrackingReader {
            get_range_count: get_range_count.clone(),
            path: Path::parse("test").unwrap(),
        });

        // Submit three reads at increasing priorities without awaiting any first.
        // Priority 1 and 2 would deadlock under a real 0-byte budget without no_backpressure.
        let fut1 = scheduler.submit_request(reader.clone(), vec![0..1000], 0, false);
        let fut2 = scheduler.submit_request(reader.clone(), vec![1000..2000], 1, false);
        let fut3 = scheduler.submit_request(reader.clone(), vec![2000..3000], 2, false);
        // Without a budget the memory gauges have nothing to report.
        assert_eq!(scheduler.reserved_bytes(), 0);

        let bytes1 = timeout(Duration::from_secs(5), fut1)
            .await
            .unwrap()
            .unwrap();
        let bytes2 = timeout(Duration::from_secs(5), fut2)
            .await
            .unwrap()
            .unwrap();
        let bytes3 = timeout(Duration::from_secs(5), fut3)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(bytes1[0].len(), 1000);
        assert_eq!(bytes2[0].len(), 1000);
        assert_eq!(bytes3[0].len(), 1000);
        assert_eq!(get_range_count.load(Ordering::Acquire), 3);
    }

    /// Waits up to five seconds for `condition`, failing with `what` otherwise.
    async fn wait_until(what: &str, condition: impl Fn() -> bool) {
        let waited = timeout(Duration::from_secs(5), async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
        assert!(waited.is_ok(), "timed out waiting until {what}");
    }

    /// The memory gauges count what a scheduler admitted for reading until its
    /// caller receives it, past the I/O buffer size for chunks of a request it
    /// already admitted.
    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_reserved_bytes_count_admitted_reads_until_received(
        #[case] use_lite_scheduler: bool,
    ) {
        let scheduler = ScanScheduler::new(
            Arc::new(Storage::memory()),
            SchedulerConfig {
                io_buffer_size_bytes: 100,
                use_lite_scheduler: Some(use_lite_scheduler),
            },
        );
        let get_range_count = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(TrackingReader {
            get_range_count: get_range_count.clone(),
            path: Path::parse("test").unwrap(),
        });

        let pending = scheduler.submit_request(reader, vec![0..100, 200..250], 0, false);
        // The standard queue admits reads on its I/O loop, after the submit.
        wait_until("both chunks are admitted", || {
            scheduler.reserved_bytes() == 150
        })
        .await;
        if !use_lite_scheduler {
            // The standard queue reads ahead of its caller, and a finished read
            // stays counted until the caller receives it. A lite read only runs
            // when its caller polls it.
            wait_until("both chunks are read", || {
                get_range_count.load(Ordering::Acquire) == 2
            })
            .await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert_eq!(scheduler.reserved_bytes(), 150);
        }

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let bypass_reads = Arc::new(AtomicU64::new(0));
        let blocking: Arc<dyn Reader> = Arc::new(BlockingReader {
            semaphore: semaphore.clone(),
            get_range_count: bypass_reads.clone(),
            path: Path::parse("test").unwrap(),
        });
        let bypass = tokio::spawn(scheduler.submit_request(blocking, vec![300..400], 1, true));
        wait_until("the bypass read runs", || {
            bypass_reads.load(Ordering::Acquire) == 1
        })
        .await;
        assert_eq!(scheduler.reserved_bytes(), 150);
        semaphore.add_permits(1);
        assert_eq!(bypass.await.unwrap().unwrap()[0].len(), 100);
        assert_eq!(scheduler.reserved_bytes(), 150);

        assert_eq!(pending.await.unwrap().len(), 2);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_file_scheduler_bypass_backpressure() {
        // A FileScheduler obtained via with_bypass_backpressure() submits reads that bypass
        // the byte budget, allowing them to proceed even when the budget is exhausted.
        let some_path = Path::parse("foo").unwrap();
        let base_store = memory_backend();
        base_store
            .put(&some_path, vec![0u8; 1000].into())
            .await
            .unwrap();

        let bytes_dispatched = Arc::new(AtomicU64::from(0));
        let mut obj_store = MockStorageBackend::default();
        let bytes_dispatched_copy = bytes_dispatched.clone();
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let range = options.range.as_ref().unwrap();
                let num_bytes = range.end - range.start;
                bytes_dispatched_copy.fetch_add(num_bytes, Ordering::Release);
                let location = location.clone();
                let base_store = base_store.clone();
                async move { base_store.get_opts(&location, options).await }.boxed()
            });
        let obj_store = test_storage(Arc::new(obj_store), "mem", Some(500), 1, false, None);

        // Budget = 10 bytes.
        let config = SchedulerConfig {
            io_buffer_size_bytes: 10,
            use_lite_scheduler: Some(false),
        };
        let scan_scheduler = ScanScheduler::new(obj_store, config);
        let file_scheduler = scan_scheduler
            .open_file(&Path::parse("foo").unwrap(), &CachedFileSize::new(1000))
            .await
            .unwrap();
        let bypass_scheduler = file_scheduler.with_bypass_backpressure();

        // Fill the 10-byte budget with a priority-0 read.
        let blocker_fut = file_scheduler.submit_single(0..10, 0);
        while bytes_dispatched.load(Ordering::Acquire) < 10 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        // A normal read at priority 2 is blocked: budget = 0, priority 2 > min-in-flight 0.
        // A bypass read at priority 1 (higher priority in the queue) bypasses the budget check.
        let normal_fut = file_scheduler.submit_single(0..10, 2);
        let bypass_fut = bypass_scheduler.submit_single(0..10, 1);

        // Bypass read is dispatched; normal read is still blocked.
        while bytes_dispatched.load(Ordering::Acquire) < 20 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            bytes_dispatched.load(Ordering::Acquire),
            20,
            "normal read should still be blocked while budget is exhausted"
        );

        // Consuming the blocker releases its 10-byte budget → normal read can proceed.
        timeout(Duration::from_secs(5), blocker_fut)
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), bypass_fut)
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), normal_fut)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(bytes_dispatched.load(Ordering::Acquire), 30);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn caller_drop_prunes_queued_ranges_and_refunds_reservations(
        #[case] use_lite_scheduler: bool,
    ) {
        let obj_store = test_storage(memory_backend(), "mem", Some(1), 1, false, None);
        let scheduler = ScanScheduler::new(
            obj_store,
            SchedulerConfig {
                io_buffer_size_bytes: 100,
                use_lite_scheduler: Some(use_lite_scheduler),
            },
        );

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let get_range_count = Arc::new(AtomicU64::new(0));
        let reader: Arc<dyn Reader> = Arc::new(BlockingReader {
            semaphore: semaphore.clone(),
            get_range_count: get_range_count.clone(),
            path: Path::parse("test").unwrap(),
        });
        let file = scheduler.open_reader(reader).with_block_size(1);

        let handle = tokio::spawn(file.submit_request(vec![0..50], 0));
        wait_until("the first read is in flight", || {
            get_range_count.load(Ordering::Acquire) == 1
        })
        .await;
        assert_eq!(scheduler.reserved_bytes(), 50);

        // Each range exceeds the remaining budget, which also keeps these
        // reads queued in the lite scheduler.
        let SubmittedRequest::Pending(queued) =
            file.submit_request_or_sync(vec![100..160, 170..230, 240..300], 1)
        else {
            panic!("expected the ranges to be queued");
        };
        let unrelated = file.submit_single(320..380, 2);
        assert_eq!(get_range_count.load(Ordering::Acquire), 1);
        if let IoQueueType::Standard(queue) = &scheduler.io_queue {
            assert_eq!(queue.state.lock().unwrap().pending_requests.len(), 4);
        }
        drop(queued);
        handle.abort();
        assert!(handle.await.unwrap_err().is_cancelled());
        if !use_lite_scheduler {
            assert_eq!(scheduler.reserved_bytes(), 50);
        }

        // Supply permits even for the discarded reads so a regression is
        // detected by the reader count without waiting for a timeout.
        semaphore.add_permits(5);
        let bytes = timeout(Duration::from_secs(1), unrelated)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(bytes.len(), 60);
        assert_eq!(get_range_count.load(Ordering::Acquire), 2);
        assert_eq!(scheduler.reserved_bytes(), 0);
        if let IoQueueType::Standard(queue) = &scheduler.io_queue {
            let state = queue.state.lock().unwrap();
            assert_eq!(state.bytes_avail, 100);
            assert_eq!(state.iops_avail, state.io_capacity);
            assert!(state.priorities_in_flight.is_empty());
        }
    }

    #[derive(Debug)]
    struct ScriptedSyncReader {
        data: Bytes,
        path: Path,
        hit_prefix_end: u64,
        sync_probes: Arc<AtomicU64>,
        sync_hits: Arc<AtomicU64>,
        async_reads: Arc<AtomicU64>,
    }

    impl lance_core::deepsize::DeepSizeOf for ScriptedSyncReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    impl Reader for ScriptedSyncReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            4
        }

        fn io_parallelism(&self) -> usize {
            4
        }

        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            let len = self.data.len();
            Box::pin(async move { Ok(len) })
        }

        fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
            self.sync_probes.fetch_add(1, Ordering::AcqRel);
            if range.end <= self.hit_prefix_end {
                self.sync_hits.fetch_add(1, Ordering::AcqRel);
                Some(Ok(self
                    .data
                    .slice(range.start as usize..range.end as usize)))
            } else {
                None
            }
        }

        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.async_reads.fetch_add(1, Ordering::AcqRel);
            let bytes = self.data.slice(range);
            Box::pin(async move { Ok(bytes) })
        }

        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            let data = self.data.clone();
            Box::pin(async move { Ok(data) })
        }
    }

    #[derive(Debug, Default)]
    struct LifecycleCountingStats {
        started: AtomicU64,
        completed: AtomicU64,
        transforms: AtomicU64,
    }

    impl IoStatsRecorder for LifecycleCountingStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {}

        fn record_request_transform(&self, _requested: &[Range<u64>], _actual: &[Range<u64>]) {
            self.transforms.fetch_add(1, Ordering::AcqRel);
        }

        fn records_read_lifecycle(&self) -> bool {
            true
        }

        fn record_read_started(&self, _queue_wait: Duration) {
            self.started.fetch_add(1, Ordering::AcqRel);
        }

        fn record_read_completed(&self, _service_time: Duration) {
            self.completed.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_partial_hit_reuses_prefix() {
        let data = Bytes::from((0u8..128).collect::<Vec<u8>>());
        let sync_probes = Arc::new(AtomicU64::new(0));
        let sync_hits = Arc::new(AtomicU64::new(0));
        let async_reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(ScriptedSyncReader {
            data: data.clone(),
            path: Path::from("partial_hit"),
            hit_prefix_end: 32,
            sync_probes: sync_probes.clone(),
            sync_hits: sync_hits.clone(),
            async_reads: async_reads.clone(),
        });

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::new(64 * 1024)
            },
        );
        let lifecycle = Arc::new(LifecycleCountingStats::default());
        let file = scheduler
            .open_reader(reader)
            .with_block_size(4)
            .with_io_stats(lifecycle.clone());

        // Range 0 (0..16) hits synchronously, Range 1 (64..80) misses and must
        // be read asynchronously without re-reading Range 0.
        let submitted = file.submit_request_or_sync(vec![0..16, 64..80], 0);
        let fut = match submitted {
            SubmittedRequest::Pending(fut) => fut,
            SubmittedRequest::Ready(_, _) => panic!("expected Pending on second-range miss"),
        };
        let bufs = fut.await.unwrap();
        assert_eq!(bufs.len(), 2);
        assert_eq!(bufs[0], data.slice(0..16));
        assert_eq!(bufs[1], data.slice(64..80));

        assert_eq!(sync_probes.load(Ordering::Acquire), 2);
        assert_eq!(sync_hits.load(Ordering::Acquire), 1);
        assert_eq!(async_reads.load(Ordering::Acquire), 1);
        assert_eq!(lifecycle.started.load(Ordering::Acquire), 2);
        assert_eq!(lifecycle.completed.load(Ordering::Acquire), 2);
        assert_eq!(lifecycle.transforms.load(Ordering::Acquire), 1);
        assert_eq!(scheduler.stats().iops, 2);
        assert_eq!(scheduler.stats().bytes_read, 32);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_single_range_miss_no_double_probe_or_spurious_lifecycle() {
        let data = Bytes::from(vec![7u8; 64]);
        let sync_probes = Arc::new(AtomicU64::new(0));
        let sync_hits = Arc::new(AtomicU64::new(0));
        let async_reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(ScriptedSyncReader {
            data: data.clone(),
            path: Path::from("single_miss"),
            hit_prefix_end: 0, // always miss sync
            sync_probes: sync_probes.clone(),
            sync_hits: sync_hits.clone(),
            async_reads: async_reads.clone(),
        });

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::new(64 * 1024)
            },
        );
        let lifecycle = Arc::new(LifecycleCountingStats::default());
        let file = scheduler
            .open_reader(reader)
            .with_io_stats(lifecycle.clone());

        // Direct single-range miss must not emit any lifecycle events.
        assert!(file.try_submit_single_range_sync(&(0..16)).is_none());
        assert_eq!(sync_probes.load(Ordering::Acquire), 1);
        assert_eq!(lifecycle.started.load(Ordering::Acquire), 0);
        assert_eq!(lifecycle.completed.load(Ordering::Acquire), 0);

        // submit_request_or_sync on a single unsplit range must probe once and
        // emit exactly one lifecycle pair (for the async fallback read).
        let fut = match file.submit_request_or_sync(vec![0..16], 0) {
            SubmittedRequest::Pending(fut) => fut,
            SubmittedRequest::Ready(_, _) => panic!("expected Pending on sync miss"),
        };
        let bufs = fut.await.unwrap();
        assert_eq!(bufs, vec![data.slice(0..16)]);
        assert_eq!(sync_probes.load(Ordering::Acquire), 2);
        assert_eq!(sync_hits.load(Ordering::Acquire), 0);
        assert_eq!(async_reads.load(Ordering::Acquire), 1);
        assert_eq!(lifecycle.started.load(Ordering::Acquire), 1);
        assert_eq!(lifecycle.completed.load(Ordering::Acquire), 1);
        assert_eq!(lifecycle.transforms.load(Ordering::Acquire), 1);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_byte_caps() {
        let total_size = (MAX_SYNC_TOTAL_BYTES + 1024) as usize;
        let data = Bytes::from(vec![42u8; total_size]);
        let sync_probes = Arc::new(AtomicU64::new(0));
        let sync_hits = Arc::new(AtomicU64::new(0));
        let async_reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(ScriptedSyncReader {
            data: data.clone(),
            path: Path::from("caps"),
            hit_prefix_end: total_size as u64,
            sync_probes: sync_probes.clone(),
            sync_hits: sync_hits.clone(),
            async_reads: async_reads.clone(),
        });

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::new(0)
            },
        );
        let file = scheduler.open_reader(reader).with_block_size(1);

        // Exactly MAX_SYNC_IOP_BYTES -> sync hit.
        match file.submit_request_or_sync(vec![0..MAX_SYNC_IOP_BYTES], 0) {
            SubmittedRequest::Ready(Ok(bufs), _res) => {
                assert_eq!(bufs[0].len(), MAX_SYNC_IOP_BYTES as usize);
            }
            _ => panic!("expected sync Ready at exact MAX_SYNC_IOP_BYTES"),
        }
        assert_eq!(async_reads.load(Ordering::Acquire), 0);

        // MAX_SYNC_IOP_BYTES + 1 -> falls back to async without sync probe.
        let probes_before = sync_probes.load(Ordering::Acquire);
        match file.submit_request_or_sync(vec![0..(MAX_SYNC_IOP_BYTES + 1)], 1) {
            SubmittedRequest::Pending(fut) => {
                let bufs = fut.await.unwrap();
                assert_eq!(bufs[0].len(), (MAX_SYNC_IOP_BYTES + 1) as usize);
            }
            SubmittedRequest::Ready(_, _) => panic!("expected Pending over MAX_SYNC_IOP_BYTES"),
        }
        assert_eq!(sync_probes.load(Ordering::Acquire), probes_before);
        assert_eq!(async_reads.load(Ordering::Acquire), 1);

        // Exactly MAX_SYNC_TOTAL_BYTES across 8 non-coalesced 512 KiB ranges -> sync hit.
        let stride = MAX_SYNC_IOP_BYTES + 16;
        let ranges_exact: Vec<Range<u64>> = (0..8u64)
            .map(|i| {
                let start = i * stride;
                start..(start + MAX_SYNC_IOP_BYTES)
            })
            .collect();
        let async_before = async_reads.load(Ordering::Acquire);
        match file.submit_request_or_sync(ranges_exact, 2) {
            SubmittedRequest::Ready(Ok(bufs), _res) => assert_eq!(bufs.len(), 8),
            _ => panic!("expected sync Ready at exact MAX_SYNC_TOTAL_BYTES"),
        }
        assert_eq!(async_reads.load(Ordering::Acquire), async_before);

        // MAX_SYNC_TOTAL_BYTES + 1 -> falls back to async without probing sync.
        let mut ranges_over: Vec<Range<u64>> = (0..8u64)
            .map(|i| {
                let start = i * stride;
                start..(start + MAX_SYNC_IOP_BYTES)
            })
            .collect();
        let extra_start = 8 * stride;
        ranges_over.push(extra_start..(extra_start + 1));
        let probes_before = sync_probes.load(Ordering::Acquire);
        match file.submit_request_or_sync(ranges_over, 3) {
            SubmittedRequest::Pending(fut) => {
                let bufs = fut.await.unwrap();
                assert_eq!(bufs.len(), 9);
            }
            SubmittedRequest::Ready(_, _) => panic!("expected Pending over MAX_SYNC_TOTAL_BYTES"),
        }
        assert_eq!(sync_probes.load(Ordering::Acquire), probes_before);
        assert!(async_reads.load(Ordering::Acquire) > async_before);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn test_submit_request_or_sync_respects_backpressure(#[case] use_lite: bool) {
        let data = Bytes::from(vec![9u8; 4096]);
        let sync_hits = Arc::new(AtomicU64::new(0));
        let async_reads = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(ScriptedSyncReader {
            data: data.clone(),
            path: Path::from("bp_sync"),
            hit_prefix_end: 4096,
            sync_probes: Arc::new(AtomicU64::new(0)),
            sync_hits: sync_hits.clone(),
            async_reads: async_reads.clone(),
        });

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                io_buffer_size_bytes: 1024,
                use_lite_scheduler: Some(use_lite),
            },
        );
        let file = scheduler.open_reader(reader).with_block_size(1);

        // First two 512-byte sync reads fill the 1024-byte backpressure budget.
        let res1 = match file.submit_request_or_sync(vec![0..512], 0) {
            SubmittedRequest::Ready(Ok(bufs), res) => {
                assert_eq!(bufs[0].len(), 512);
                res
            }
            _ => panic!("expected first sync read to fit in budget"),
        };
        let res2 = match file.submit_request_or_sync(vec![512..1024], 1) {
            SubmittedRequest::Ready(Ok(bufs), res) => {
                assert_eq!(bufs[0].len(), 512);
                res
            }
            _ => panic!("expected second sync read to fit in budget"),
        };
        assert_eq!(scheduler.reserved_bytes(), 1024);

        // Third 512-byte read (lower priority) must fall back to async and wait
        // until earlier reservations are released.
        let fut3 = match file.submit_request_or_sync(vec![1024..1536], 2) {
            SubmittedRequest::Pending(fut) => fut,
            SubmittedRequest::Ready(_, _) => {
                panic!("sync read bypassed full backpressure budget")
            }
        };
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(
            async_reads.load(Ordering::Acquire),
            0,
            "third read must stay paused while backpressure budget is full"
        );

        // Dropping the first reservation refunds 512 bytes and wakes the third read.
        drop(res1);
        let bufs3 = timeout(Duration::from_secs(2), fut3)
            .await
            .expect("third read should wake after reservation drop")
            .unwrap();
        assert_eq!(bufs3[0].len(), 512);
        assert_eq!(async_reads.load(Ordering::Acquire), 1);

        drop(res2);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_partial_suffix_does_not_deadlock_behind_queue_head() {
        // Reproduces the Round-2 P1 scenario:
        // Budget = 32 bytes.
        // Priority 0 holds 16 bytes, priority 1 waits at queue head needing 24 bytes,
        // and priority 2 reserves 16 bytes (sync hit on [0..8], miss on [16..24]).
        // Priority 2's async suffix must complete without waiting on priority 0 or 1.
        struct MidProbeReader {
            data: Bytes,
            path: Path,
            on_first_hit: Mutex<Option<Box<dyn FnOnce() + Send>>>,
            after_miss_calls: Arc<AtomicU64>,
        }

        impl std::fmt::Debug for MidProbeReader {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("MidProbeReader")
                    .field("path", &self.path)
                    .finish()
            }
        }

        impl lance_core::deepsize::DeepSizeOf for MidProbeReader {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                self.data.len()
            }
        }

        impl Reader for MidProbeReader {
            fn path(&self) -> &Path {
                &self.path
            }
            fn block_size(&self) -> usize {
                1
            }
            fn io_parallelism(&self) -> usize {
                4
            }
            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                Box::pin(async move { Ok(self.data.len()) })
            }
            fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
                if range.end <= 8 {
                    if let Some(cb) = self.on_first_hit.lock().unwrap().take() {
                        cb();
                    }
                    Some(Ok(self
                        .data
                        .slice(range.start as usize..range.end as usize)))
                } else {
                    None
                }
            }
            fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                let bytes = self.data.slice(range);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_range_after_sync_miss_u64(
                &self,
                range: Range<u64>,
            ) -> BoxFuture<'static, StorageResult<Bytes>> {
                self.after_miss_calls.fetch_add(1, Ordering::AcqRel);
                let bytes = self.data.slice(range.start as usize..range.end as usize);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                let data = self.data.clone();
                Box::pin(async move { Ok(data) })
            }
        }

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                io_buffer_size_bytes: 32,
                use_lite_scheduler: Some(false),
            },
        );
        let data = Bytes::from((0u8..64).collect::<Vec<_>>());
        let after_miss_calls = Arc::new(AtomicU64::new(0));

        // Priority 0 holds 16 bytes (via a sync reader), leaving 16 bytes available.
        let p0_reader = Arc::new(ScriptedSyncReader {
            data: data.clone(),
            path: Path::from("p0"),
            hit_prefix_end: 64,
            sync_probes: Arc::new(AtomicU64::new(0)),
            sync_hits: Arc::new(AtomicU64::new(0)),
            async_reads: Arc::new(AtomicU64::new(0)),
        });
        let p0_file = scheduler.open_reader(p0_reader.clone()).with_block_size(1);
        let SubmittedRequest::Ready(Ok(_), p0_res) = p0_file.submit_request_or_sync(vec![0..16], 0)
        else {
            panic!("expected p0 sync hit")
        };

        // Enqueue priority 1 (24 bytes) while priority 2 is mid-probe so priority 1
        // sits at the head of pending_requests before priority 2 misses on its suffix.
        let p1_file = scheduler.open_reader(p0_reader).with_block_size(1);
        let p1_fut_slot = Arc::new(Mutex::new(None));
        let p1_fut_slot_cb = p1_fut_slot.clone();
        let reader = Arc::new(MidProbeReader {
            data: data.clone(),
            path: Path::from("p2"),
            on_first_hit: Mutex::new(Some(Box::new(move || {
                let fut = p1_file.submit_request(vec![0..24], 1);
                *p1_fut_slot_cb.lock().unwrap() = Some(fut.boxed());
            }))),
            after_miss_calls: after_miss_calls.clone(),
        });
        let p2_file = scheduler.open_reader(reader).with_block_size(1);

        let p2_fut = match p2_file.submit_request_or_sync(vec![0..8, 16..24], 2) {
            SubmittedRequest::Pending(fut) => fut,
            SubmittedRequest::Ready(_, _) => panic!("expected Pending on suffix miss"),
        };

        // Priority 2 MUST finish even while priority 0's reservation is still held
        // and priority 1 is blocked at the queue head.
        let p2_bytes = timeout(Duration::from_secs(2), p2_fut)
            .await
            .expect("priority 2 suffix deadlocked behind blocked queue head")
            .unwrap();
        assert_eq!(p2_bytes, vec![data.slice(0..8), data.slice(16..24)]);
        assert_eq!(after_miss_calls.load(Ordering::Acquire), 1);

        // Once p0 is dropped, p1 also finishes cleanly.
        drop(p0_res);
        let p1_fut = p1_fut_slot.lock().unwrap().take().unwrap();
        let p1_bytes = timeout(Duration::from_secs(2), p1_fut)
            .await
            .expect("priority 1 should complete once p0 releases budget")
            .unwrap();
        assert_eq!(p1_bytes, vec![data.slice(0..24)]);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_error_excludes_unsubmitted_suffix_from_stats() {
        #[derive(Debug)]
        struct ErrorOnSecondRangeReader {
            data: Bytes,
            path: Path,
        }

        impl lance_core::deepsize::DeepSizeOf for ErrorOnSecondRangeReader {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                self.data.len()
            }
        }

        impl Reader for ErrorOnSecondRangeReader {
            fn path(&self) -> &Path {
                &self.path
            }
            fn block_size(&self) -> usize {
                1
            }
            fn io_parallelism(&self) -> usize {
                4
            }
            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                Box::pin(async move { Ok(self.data.len()) })
            }
            fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
                if range.start == 0 {
                    Some(Ok(self.data.slice(0..8)))
                } else if range.start == 16 {
                    Some(Err(StorageError::Generic {
                        store: "test",
                        source: "boom".into(),
                    }))
                } else {
                    panic!("third range must never be probed after second errors")
                }
            }
            fn get_range(&self, _range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                unreachable!("all attempted ranges returned Some synchronously")
            }
            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                let data = self.data.clone();
                Box::pin(async move { Ok(data) })
            }
        }

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(store, SchedulerConfig::new(4096));
        let file = scheduler
            .open_reader(Arc::new(ErrorOnSecondRangeReader {
                data: Bytes::from(vec![1u8; 64]),
                path: Path::from("err_mid"),
            }))
            .with_block_size(1);

        match file.submit_request_or_sync(vec![0..8, 16..24, 32..48], 0) {
            SubmittedRequest::Ready(Err(_), _) => {}
            _ => panic!("expected synchronous error on second range"),
        }
        let snap = scheduler.stats();
        assert_eq!(snap.iops, 2);
        assert_eq!(snap.bytes_read, 16);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[test]
    fn test_try_reserve_sync_non_blocking_under_lock_contention() {
        let std_queue = IoQueue::new(4, 1024, IoStats::new());
        {
            let _guard = std_queue.state.lock().unwrap();
            assert!(!std_queue.try_reserve_sync(64, 0));
        }
        assert!(std_queue.try_reserve_sync(64, 0));
        std_queue.release_sync_reservation(64, 0);

        let lite_queue = lite::IoQueue::new(4, 1024, IoStats::new());
        lite_queue.with_locked_state(|| {
            assert!(lite_queue.try_reserve_sync(64, 0).is_none());
        });
        let res = lite_queue
            .try_reserve_sync(64, 0)
            .expect("uncontended reserve");
        lite_queue.release_sync_reservation(res);
    }

    #[tokio::test]
    async fn test_submit_request_or_sync_partial_suffix_cancellation_retains_reservation_until_completion()
     {
        #[derive(Debug)]
        struct GatedSuffixReader {
            data: Bytes,
            path: Path,
            started: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }

        impl lance_core::deepsize::DeepSizeOf for GatedSuffixReader {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                self.data.len()
            }
        }

        impl Reader for GatedSuffixReader {
            fn path(&self) -> &Path {
                &self.path
            }
            fn block_size(&self) -> usize {
                1
            }
            fn io_parallelism(&self) -> usize {
                4
            }
            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                Box::pin(async move { Ok(self.data.len()) })
            }
            fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
                if range.end <= 8 {
                    Some(Ok(self
                        .data
                        .slice(range.start as usize..range.end as usize)))
                } else {
                    None
                }
            }
            fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                let bytes = self.data.slice(range);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_range_after_sync_miss_u64(
                &self,
                range: Range<u64>,
            ) -> BoxFuture<'static, StorageResult<Bytes>> {
                let bytes = self.data.slice(range.start as usize..range.end as usize);
                let started = self.started.clone();
                let release = self.release.clone();
                Box::pin(async move {
                    let notified = release.notified();
                    tokio::pin!(notified);
                    let _ = notified.as_mut().enable();
                    started.notify_one();
                    notified.await;
                    Ok(bytes)
                })
            }
            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                let data = self.data.clone();
                Box::pin(async move { Ok(data) })
            }
        }

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                io_buffer_size_bytes: 64,
                use_lite_scheduler: Some(false),
            },
        );
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let reader = Arc::new(GatedSuffixReader {
            data: Bytes::from(vec![7u8; 64]),
            path: Path::from("cancel_suffix"),
            started: started.clone(),
            release: release.clone(),
        });
        let file = scheduler.open_reader(reader).with_block_size(1);

        let started_wait = started.notified();
        tokio::pin!(started_wait);
        let _ = started_wait.as_mut().enable();

        let pending = match file.submit_request_or_sync(vec![0..8, 16..24], 0) {
            SubmittedRequest::Pending(fut) => fut,
            SubmittedRequest::Ready(_, _) => panic!("expected Pending on suffix miss"),
        };

        timeout(Duration::from_secs(2), started_wait)
            .await
            .expect("suffix read should start");
        assert_eq!(scheduler.reserved_bytes(), 16);

        // Drop the caller future while the suffix read is still in flight.
        // The full 16-byte reservation must remain accounted until the in-flight
        // suffix task finishes and drops its Response.
        drop(pending);
        tokio::task::yield_now().await;
        assert_eq!(scheduler.reserved_bytes(), 16);

        release.notify_one();
        let deadline = Instant::now() + Duration::from_secs(2);
        while scheduler.reserved_bytes() != 0 {
            assert!(
                Instant::now() < deadline,
                "reserved_bytes never returned to 0 after suffix finished (stuck at {})",
                scheduler.reserved_bytes()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn test_submit_request_or_sync_with_cloud_stats_uses_after_sync_miss(
        #[case] use_lite: bool,
    ) {
        #[derive(Debug)]
        struct CloudStatsRecorder;

        impl IoStatsRecorder for CloudStatsRecorder {
            fn record_request(&self, _request: &[Range<u64>]) {}

            fn records_cloud_reader_attempts(&self) -> bool {
                true
            }
        }

        #[derive(Debug)]
        struct StatsMissCountingReader {
            data: Bytes,
            path: Path,
            sync_probes: Arc<AtomicU64>,
            stats_calls: Arc<AtomicU64>,
            stats_after_miss_calls: Arc<AtomicU64>,
        }

        impl lance_core::deepsize::DeepSizeOf for StatsMissCountingReader {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                self.data.len()
            }
        }

        impl Reader for StatsMissCountingReader {
            fn path(&self) -> &Path {
                &self.path
            }
            fn block_size(&self) -> usize {
                1
            }
            fn io_parallelism(&self) -> usize {
                4
            }
            fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
                Box::pin(async move { Ok(self.data.len()) })
            }
            fn try_get_range_sync(&self, _range: Range<u64>) -> Option<StorageResult<Bytes>> {
                self.sync_probes.fetch_add(1, Ordering::AcqRel);
                None
            }
            fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
                let bytes = self.data.slice(range);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_range_with_stats_u64(
                &self,
                range: Range<u64>,
                _stats: Arc<dyn IoStatsRecorder>,
            ) -> BoxFuture<'static, StorageResult<Bytes>> {
                self.stats_calls.fetch_add(1, Ordering::AcqRel);
                let bytes = self.data.slice(range.start as usize..range.end as usize);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_range_with_stats_after_sync_miss_u64(
                &self,
                range: Range<u64>,
                _stats: Arc<dyn IoStatsRecorder>,
            ) -> BoxFuture<'static, StorageResult<Bytes>> {
                self.stats_after_miss_calls.fetch_add(1, Ordering::AcqRel);
                let bytes = self.data.slice(range.start as usize..range.end as usize);
                Box::pin(async move { Ok(bytes) })
            }
            fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
                let data = self.data.clone();
                Box::pin(async move { Ok(data) })
            }
        }

        let store = Arc::new(Storage::memory());
        let scheduler = ScanScheduler::new(
            store,
            SchedulerConfig {
                io_buffer_size_bytes: 4096,
                use_lite_scheduler: Some(use_lite),
            },
        );
        let sync_probes = Arc::new(AtomicU64::new(0));
        let stats_calls = Arc::new(AtomicU64::new(0));
        let stats_after_miss_calls = Arc::new(AtomicU64::new(0));
        let reader = Arc::new(StatsMissCountingReader {
            data: Bytes::from((0u8..32).collect::<Vec<_>>()),
            path: Path::from("cloud_stats_miss"),
            sync_probes: sync_probes.clone(),
            stats_calls: stats_calls.clone(),
            stats_after_miss_calls: stats_after_miss_calls.clone(),
        });
        let file = scheduler
            .open_reader(reader)
            .with_block_size(1)
            .with_io_stats(Arc::new(CloudStatsRecorder));

        let bufs = match file.submit_request_or_sync(vec![0..16], 0) {
            SubmittedRequest::Pending(fut) => fut.await.unwrap(),
            SubmittedRequest::Ready(_, _) => panic!("expected Pending on sync miss"),
        };
        assert_eq!(bufs, vec![Bytes::from((0u8..16).collect::<Vec<_>>())]);
        assert_eq!(sync_probes.load(Ordering::Acquire), 1);
        assert_eq!(stats_after_miss_calls.load(Ordering::Acquire), 1);
        assert_eq!(stats_calls.load(Ordering::Acquire), 0);
        assert_eq!(scheduler.reserved_bytes(), 0);
    }

    #[test]
    fn test_coalesce_cloud_burst_requests_invariants() {
        let max_iop = 16 * 1024 * 1024;

        // Below min_requests: exact no-op.
        let small = vec![0..32_000, 132_000..164_000, 264_000..296_000];
        assert_eq!(
            coalesce_cloud_burst_requests(
                small.clone(),
                256 * 1024,
                2 * 1024 * 1024,
                max_iop,
                3,
                0
            ),
            small
        );

        // Smallest-gap-first ordering and parallelism floor:
        // Gaps are [150K, 80K, 200K, 90K] between 32K ranges. With min_requests = 3,
        // only the two smallest gaps (80K and 90K) are merged.
        let ranges = vec![
            0..32_000,
            182_000..214_000,
            294_000..326_000,
            526_000..558_000,
            648_000..680_000,
        ];
        let merged =
            coalesce_cloud_burst_requests(ranges, 256 * 1024, 2 * 1024 * 1024, max_iop, 3, 0);
        assert_eq!(merged, vec![0..32_000, 182_000..326_000, 526_000..680_000]);

        // Chained multi-way merge in non-monotonic gap order:
        // Gaps are [80K, 120K, 70K, 300K] between 32K ranges. 70K merges [2,3],
        // 80K merges [0,1], then 120K merges [0..=1] with [2..=3] into [0..=3];
        // 300K > 256K stays split.
        let chained = vec![
            0..32_000,
            112_000..144_000,
            264_000..296_000,
            366_000..398_000,
            698_000..730_000,
        ];
        let merged =
            coalesce_cloud_burst_requests(chained, 256 * 1024, 2 * 1024 * 1024, max_iop, 1, 0);
        assert_eq!(merged, vec![0..398_000, 698_000..730_000]);

        // Span cap prevents creating oversized merged GETs while allowing other merges.
        let span_test = vec![
            0..600_000,
            700_000..1_300_000,   // span would be 1.3M > 1M cap
            1_400_000..1_500_000, // gap 100K, combined with [1] is 800K <= 1M
        ];
        let merged = coalesce_cloud_burst_requests(span_test, 256 * 1024, 1_000_000, max_iop, 1, 0);
        assert_eq!(merged, vec![0..600_000, 700_000..1_500_000]);

        // Byte budget stops merging before exceeding io_buffer_size.
        let budget_test = vec![
            0..40_000,
            140_000..180_000, // gap 100K
            300_000..340_000, // gap 120K
            480_000..520_000, // gap 140K
        ];
        // Initial bytes = 160K. Budget = 270K allows only the 100K gap (total 260K).
        let merged = coalesce_cloud_burst_requests(
            budget_test,
            256 * 1024,
            2 * 1024 * 1024,
            max_iop,
            1,
            270_000,
        );
        assert_eq!(merged, vec![0..180_000, 300_000..340_000, 480_000..520_000]);

        // Empty ranges are never bridged across (avoiding out-of-bounds reads past EOF).
        let with_empty = vec![
            0..40_000,
            140_000..140_000,
            140_100..180_100,
            280_100..320_100,
        ];
        let merged =
            coalesce_cloud_burst_requests(with_empty, 256 * 1024, 2 * 1024 * 1024, max_iop, 1, 0);
        assert_eq!(merged, vec![0..40_000, 140_000..140_000, 140_100..320_100]);

        // Sparse burst where fewer than 15% of reads can be eliminated (1 of 10 = 10%)
        // returns the original ranges unchanged.
        let mut sparse = vec![0..40_000, 140_000..180_000];
        for i in 2..10u64 {
            let start = i * 1_000_000;
            sparse.push(start..start + 40_000);
        }
        assert_eq!(
            coalesce_cloud_burst_requests(sparse.clone(), 256 * 1024, 1024 * 1024, max_iop, 1, 0),
            sparse
        );

        // Read amplification cap actively bounds merges (4x cap = 3x gap budget)
        // even when the 15% reduction floor is satisfied.
        // 10 ranges of 20 KiB = 200 KiB eligible => max 600 KiB gaps => exactly 4
        // of the 9 150 KiB gaps fit (4/10 = 40% >= 15%), yielding 6 ranges / 800 KiB.
        let amp_bounded: Vec<Range<u64>> = (0..10u64)
            .map(|i| {
                let start = i * 170_000;
                start..start + 20_000
            })
            .collect();
        let merged =
            coalesce_cloud_burst_requests(amp_bounded, 256 * 1024, 1024 * 1024, max_iop, 1, 0);
        assert_eq!(merged.len(), 6);
        let merged_bytes: u64 = merged.iter().map(|r| r.end - r.start).sum();
        assert_eq!(merged_bytes, 800_000);

        // Read amplification cap prevents sparse tiny-range reads (e.g. 512 x 1 KiB
        // slices spaced 256 KiB apart) from inflating wire bytes.
        let sparse_tiny: Vec<Range<u64>> = (0..512u64)
            .map(|i| {
                let start = i * (257 * 1024);
                start..start + 1024
            })
            .collect();
        assert_eq!(
            coalesce_cloud_burst_requests(
                sparse_tiny.clone(),
                256 * 1024,
                1024 * 1024,
                max_iop,
                256,
                256 * 1024 * 1024,
            ),
            sparse_tiny
        );

        // An oversized (> max_span) range cannot subsidize gap amplification for tiny ranges.
        let mut mixed_tiny = vec![0..10 * 1024 * 1024];
        for i in 0..512u64 {
            let start = 20 * 1024 * 1024 + i * (257 * 1024);
            mixed_tiny.push(start..start + 1024);
        }
        assert_eq!(
            coalesce_cloud_burst_requests(
                mixed_tiny.clone(),
                256 * 1024,
                1024 * 1024,
                max_iop,
                256,
                256 * 1024 * 1024,
            ),
            mixed_tiny
        );

        // 15% reduction check is computed against post-split physical IOPs:
        // one 160 MiB range splits into 10 IOPs + 4 small ranges = 14 total IOPs.
        // Saving 2 GETs is 50% of small ranges (40% of pre-split count) but only
        // 2/14 = 14.3% < 15% of post-split physical IOPs, so merges are skipped.
        let split_heavy = vec![
            0..160 * 1024 * 1024,
            170 * 1024 * 1024..170 * 1024 * 1024 + 40_000,
            170 * 1024 * 1024 + 140_000..170 * 1024 * 1024 + 180_000,
            170 * 1024 * 1024 + 280_000..170 * 1024 * 1024 + 320_000,
            170 * 1024 * 1024 + 420_000..170 * 1024 * 1024 + 460_000,
        ];
        assert_eq!(
            coalesce_cloud_burst_requests(
                split_heavy.clone(),
                256 * 1024,
                1024 * 1024,
                max_iop,
                3,
                0,
            ),
            split_heavy
        );
    }

    #[tokio::test]
    async fn test_cloud_burst_coalescing_triggers_only_on_default_cloud_bursts() {
        let num_ranges = 24usize;
        let range_len = 32 * 1024u64;
        let gap = 96 * 1024u64; // > 64 KiB default cloud block_size, < 256 KiB burst max gap
        let stride = range_len + gap;
        let file_len = (num_ranges as u64) * stride;
        let payload: Vec<u8> = (0..file_len).map(|i| (i % 251) as u8).collect();
        let ranges: Vec<Range<u64>> = (0..num_ranges as u64)
            .map(|i| i * stride..i * stride + range_len)
            .collect();
        let baseline_bytes = (num_ranges as u64) * range_len;
        let path = Path::from("burst_test.bin");

        // Build a cloud-scheme Storage (s3://) backed by InMemory.
        // Fix io_parallelism explicitly so LANCE_IO_THREADS cannot perturb the test.
        let mem = memory_backend();
        mem.put(&path, payload.clone().into()).await.unwrap();
        let cloud_store = test_storage(mem.clone(), "s3", None, 4, true, None);
        assert!(cloud_store.is_cloud());
        assert!(!cloud_store.has_explicit_block_size());

        let standard_config = SchedulerConfig {
            io_buffer_size_bytes: 256 << 20,
            use_lite_scheduler: Some(false),
        };

        // 0. Default FileScheduler without opt-in (e.g. BlobFile::read_ranges) never
        //    triggers burst coalescing, even on mixed 1 MiB + sparse 1 KiB pairs.
        let scheduler = ScanScheduler::new(cloud_store.clone(), standard_config);
        let raw_file = scheduler
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap();
        let raw_stats_before = scheduler.stats();
        let raw_out = raw_file.submit_request(ranges.clone(), 0).await.unwrap();
        assert_eq!(raw_out.len(), ranges.len());
        let raw_stats_after = scheduler.stats();
        assert_eq!(
            raw_stats_after.iops - raw_stats_before.iops,
            num_ranges as u64
        );
        assert_eq!(
            raw_stats_after.bytes_read - raw_stats_before.bytes_read,
            baseline_bytes
        );

        // 1. Opt-in cloud burst coalescing with burst (24 > 4*4 = 16): coalesces down
        //    to 16 IOPs and returns exact requested slices.
        let file = raw_file.with_cloud_burst_coalescing();
        let iops_before = scheduler.stats().iops;
        let out = file.submit_request(ranges.clone(), 0).await.unwrap();
        assert_eq!(out.len(), ranges.len());
        for (r, b) in ranges.iter().zip(&out) {
            assert_eq!(b.as_ref(), &payload[r.start as usize..r.end as usize]);
        }
        assert_eq!(scheduler.stats().iops - iops_before, 16);

        // 2. Cloud store below the 4-wave threshold (12 <= 16): untouched (12 IOPs).
        let iops_before = scheduler.stats().iops;
        let small_out = file.submit_request(ranges[..12].to_vec(), 0).await.unwrap();
        assert_eq!(small_out.len(), 12);
        assert_eq!(scheduler.stats().iops - iops_before, 12);

        // 3. FileScheduler::without_prefetch disables burst coalescing so budgeted
        //    reads do not fetch uncharged gap bytes.
        let stats_before = scheduler.stats();
        let no_prefetch_file = file.clone().without_prefetch();
        no_prefetch_file
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap();
        let stats_after = scheduler.stats();
        assert_eq!(stats_after.iops - stats_before.iops, num_ranges as u64);
        assert_eq!(
            stats_after.bytes_read - stats_before.bytes_read,
            baseline_bytes
        );

        // 4. Explicit FileScheduler::with_block_size disables burst coalescing (24 IOPs).
        let iops_before = scheduler.stats().iops;
        let explicit_file = file.with_block_size(64 * 1024);
        explicit_file
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap();
        assert_eq!(scheduler.stats().iops - iops_before, num_ranges as u64);

        // 5. Explicit Storage::with_block_size disables burst coalescing (24 IOPs).
        let explicit_store = Arc::new(cloud_store.with_block_size(64 * 1024));
        let explicit_sched = ScanScheduler::new(explicit_store, standard_config);
        let explicit_store_file = explicit_sched
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap()
            .with_cloud_burst_coalescing();
        explicit_store_file
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap();
        assert_eq!(explicit_sched.stats().iops, num_ranges as u64);

        // 6. Lite scheduler (no IOP concurrency cap) disables burst coalescing (24 IOPs).
        let lite_sched =
            ScanScheduler::new(cloud_store.clone(), standard_config.with_lite_scheduler());
        let lite_file = lite_sched
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap()
            .with_cloud_burst_coalescing();
        lite_file.submit_request(ranges.clone(), 0).await.unwrap();
        assert_eq!(lite_sched.stats().iops, num_ranges as u64);

        // 7. Local file-object-store:// scheme never triggers burst coalescing (24 IOPs).
        let file_obj_store = test_storage(mem.clone(), "file-object-store", None, 4, true, None);
        let file_obj_sched = ScanScheduler::new(file_obj_store, standard_config);
        let file_obj_file = file_obj_sched
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap()
            .with_cloud_burst_coalescing();
        file_obj_file
            .submit_request(ranges.clone(), 0)
            .await
            .unwrap();
        assert_eq!(file_obj_sched.stats().iops, num_ranges as u64);

        // 8. Non-cloud (memory://) store never triggers burst coalescing (24 IOPs).
        let local_store = Arc::new(Storage::memory().with_io_parallelism(4).unwrap());
        local_store.put(&path, &payload).await.unwrap();
        let local_sched = ScanScheduler::new(local_store, standard_config);
        let local_file = local_sched
            .open_file(&path, &CachedFileSize::new(file_len))
            .await
            .unwrap()
            .with_cloud_burst_coalescing();
        local_file.submit_request(ranges, 0).await.unwrap();
        assert_eq!(local_sched.stats().iops, num_ranges as u64);
    }

    #[test]
    fn test_slice_request_bytes_compacts_sparse_coalesced_buffers() {
        let updated_len = 512 * 1024usize;
        let payload: Vec<u8> = (0..updated_len).map(|i| (i % 251) as u8).collect();
        let raw = Bytes::from(payload.clone());
        let raw_start = raw.as_ptr() as usize;
        let raw_end = raw_start + raw.len();

        // Sparse slices totaling 12 KiB out of a 512 KiB coalesced read (>64 KiB waste, <=50% live).
        let req = vec![
            0..4096,
            200_000..204_096,
            202_048..206_144, // overlaps previous slice
            500_000..500_000, // empty slice
        ];
        let updated = vec![0..updated_len as u64];
        let out = slice_request_bytes(&req, &updated, vec![raw]);
        assert_eq!(out.len(), req.len());
        for (r, b) in req.iter().zip(&out) {
            assert_eq!(b.as_ref(), &payload[r.start as usize..r.end as usize]);
            if !r.is_empty() {
                let ptr = b.as_ptr() as usize;
                assert!(
                    ptr < raw_start || ptr >= raw_end,
                    "sparse slice should be compacted out of the 512 KiB coalesced buffer"
                );
            }
        }
        // All non-empty compacted slices share one contiguous 12 KiB allocation.
        assert_eq!(
            out[1].as_ptr() as usize,
            out[0].as_ptr() as usize + out[0].len()
        );
        assert_eq!(
            out[2].as_ptr() as usize,
            out[1].as_ptr() as usize + out[1].len()
        );
    }

    #[test]
    fn test_slice_request_bytes_keeps_dense_reads_zero_copy_and_handles_splits() {
        // Dense read: >50% live stays zero-copy against the original Bytes buffer.
        let dense_len = 256 * 1024usize;
        let dense_payload: Vec<u8> = (0..dense_len).map(|i| (i % 199) as u8).collect();
        let raw_dense = Bytes::from(dense_payload.clone());
        let raw_start = raw_dense.as_ptr() as usize;
        let raw_end = raw_start + raw_dense.len();
        let dense_req = vec![0..100_000, 120_000..256_000];
        let out_dense = slice_request_bytes(&dense_req, &[0..dense_len as u64], vec![raw_dense]);
        assert_eq!(out_dense.len(), 2);
        for (r, b) in dense_req.iter().zip(&out_dense) {
            assert_eq!(b.as_ref(), &dense_payload[r.start as usize..r.end as usize]);
            let ptr = b.as_ptr() as usize;
            assert!(
                ptr >= raw_start && ptr < raw_end,
                "dense slice should remain zero-copy"
            );
        }

        // Split range spanning two updated chunks, followed by a sparse slice in the first
        // chunk and another in the second chunk.
        let chunk0_payload: Vec<u8> = (0..256 * 1024).map(|i| (i % 173) as u8).collect();
        let chunk1_payload: Vec<u8> = (0..256 * 1024).map(|i| ((i + 17) % 173) as u8).collect();
        let mut combined = chunk0_payload.clone();
        combined.extend_from_slice(&chunk1_payload);
        let req = vec![
            0..1024,                // sparse in chunk 0
            250 * 1024..260 * 1024, // spans chunk 0 -> chunk 1
            255 * 1024..256 * 1024, // overlapping slice inside chunk 0
            500 * 1024..504 * 1024, // sparse in chunk 1
        ];
        let updated = vec![0..256 * 1024, 256 * 1024..512 * 1024];
        let out = slice_request_bytes(
            &req,
            &updated,
            vec![Bytes::from(chunk0_payload), Bytes::from(chunk1_payload)],
        );
        assert_eq!(out.len(), req.len());
        for (r, b) in req.iter().zip(&out) {
            assert_eq!(b.as_ref(), &combined[r.start as usize..r.end as usize]);
        }
    }

    #[derive(Debug, Default)]
    struct BatchTestCalls {
        batches: Vec<Vec<Range<u64>>>,
        after_sync_batches: Vec<Vec<Range<u64>>>,
        stats_batches: Vec<Vec<Range<u64>>>,
        stats_after_sync_batches: Vec<Vec<Range<u64>>>,
        singles: Vec<Range<u64>>,
        after_sync_singles: Vec<Range<u64>>,
        stats_singles: Vec<Range<u64>>,
        stats_after_sync_singles: Vec<Range<u64>>,
    }

    #[derive(Debug)]
    struct BatchTestReader {
        path: Path,
        data: Bytes,
        max_ranges: usize,
        max_bytes: u64,
        sync_hit_until: u64,
        fail_range_start: Option<u64>,
        calls: Mutex<BatchTestCalls>,
    }

    impl BatchTestReader {
        fn new(data: Bytes, max_ranges: usize, max_bytes: u64) -> Self {
            Self {
                path: Path::from("batch-test"),
                data,
                max_ranges,
                max_bytes,
                sync_hit_until: 0,
                fail_range_start: None,
                calls: Mutex::new(BatchTestCalls::default()),
            }
        }

        fn with_sync_hit_until(mut self, end: u64) -> Self {
            self.sync_hit_until = end;
            self
        }

        fn with_fail_range_start(mut self, start: u64) -> Self {
            self.fail_range_start = Some(start);
            self
        }

        fn slice(&self, range: &Range<u64>) -> StorageResult<Bytes> {
            if range.start > range.end || range.end > self.data.len() as u64 {
                return Err(StorageError::Generic {
                    store: "BatchTestReader",
                    source: format!("invalid range {range:?} for {} bytes", self.data.len()).into(),
                });
            }
            Ok(self.data.slice(range.start as usize..range.end as usize))
        }

        fn slice_all(&self, ranges: &[Range<u64>]) -> StorageResult<Vec<Bytes>> {
            ranges.iter().map(|range| self.slice(range)).collect()
        }

        fn batch_error(&self) -> StorageError {
            StorageError::Generic {
                store: "BatchTestReader",
                source: Box::new(std::io::Error::other("injected batch failure")),
            }
        }

        fn fail_if_requested(&self, ranges: &[Range<u64>]) -> StorageResult<()> {
            if let Some(start) = self.fail_range_start
                && ranges.iter().any(|range| range.start == start)
            {
                return Err(self.batch_error());
            }
            Ok(())
        }
    }

    impl lance_core::deepsize::DeepSizeOf for BatchTestReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    #[allow(deprecated)]
    impl Reader for BatchTestReader {
        fn path(&self) -> &Path {
            &self.path
        }

        fn block_size(&self) -> usize {
            0
        }

        fn io_parallelism(&self) -> usize {
            1
        }

        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }

        fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }

        fn max_batched_ranges(&self) -> usize {
            self.max_ranges
        }

        fn max_batched_read_bytes(&self) -> u64 {
            self.max_bytes
        }

        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.get_range_u64(range.start as u64..range.end as u64)
        }

        fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.calls.lock().unwrap().singles.push(range.clone());
            let result = self
                .fail_if_requested(std::slice::from_ref(&range))
                .and_then(|_| self.slice(&range));
            Box::pin(async move { result })
        }

        fn try_get_range_sync(&self, range: Range<u64>) -> Option<StorageResult<Bytes>> {
            (range.end <= self.sync_hit_until).then(|| self.slice(&range))
        }

        fn get_range_after_sync_miss_u64(
            &self,
            range: Range<u64>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.calls
                .lock()
                .unwrap()
                .after_sync_singles
                .push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }

        fn get_range_with_stats_u64(
            &self,
            range: Range<u64>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.calls.lock().unwrap().stats_singles.push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }

        fn get_range_with_stats_after_sync_miss_u64(
            &self,
            range: Range<u64>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.calls
                .lock()
                .unwrap()
                .stats_after_sync_singles
                .push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }

        fn get_ranges_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls.lock().unwrap().batches.push(ranges.clone());
            let result = self
                .fail_if_requested(&ranges)
                .and_then(|_| self.slice_all(&ranges));
            Box::pin(async move { result })
        }

        fn get_ranges_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .after_sync_batches
                .push(ranges.clone());
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }

        fn get_ranges_with_stats_u64(
            &self,
            ranges: Vec<Range<u64>>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_batches
                .push(ranges.clone());
            stats.record_request(&ranges);
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }

        fn get_ranges_with_stats_after_sync_miss_u64(
            &self,
            ranges: Vec<Range<u64>>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
            self.calls
                .lock()
                .unwrap()
                .stats_after_sync_batches
                .push(ranges.clone());
            stats.record_request(&ranges);
            let result = self.slice_all(&ranges);
            Box::pin(async move { result })
        }

        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    fn assert_batch_queues_balanced(scheduler: &ScanScheduler) {
        assert_eq!(scheduler.reserved_bytes(), 0);
        match &scheduler.io_queue {
            IoQueueType::Standard(queue) => {
                let state = queue.state.lock().unwrap();
                assert_eq!(state.iops_avail, state.io_capacity);
                assert_eq!(state.bytes_avail, state.io_buffer_size as i64);
                assert!(state.priorities_in_flight.is_empty());
            }
            IoQueueType::Lite(queue) => {
                let (bytes_available, max_bytes, priorities_in_flight) =
                    queue.backpressure_counts();
                assert_eq!(bytes_available, max_bytes);
                assert_eq!(priorities_in_flight, 0);
            }
        }
    }

    #[test]
    fn batch_grouping_respects_dual_thresholds_and_skip_index() {
        let data = Bytes::from(vec![0u8; 128]);
        let reader = BatchTestReader::new(data.clone(), 2, 10);
        let groups = group_ranges_for_reader(
            &reader,
            vec![0..6, 10..15, 20..22, 30..33, 40..49, 50..55],
            None,
        );
        let groups: Vec<Vec<Range<u64>>> =
            groups.into_iter().map(|batch| batch.into_vec()).collect();
        assert_eq!(
            groups,
            vec![
                vec![0..6],
                vec![10..15, 20..22],
                vec![30..33],
                vec![40..49],
                vec![50..55],
            ]
        );

        // A range wider than max_batched_read_bytes is always standalone.
        let groups = group_ranges_for_reader(&reader, vec![0..15, 20..22, 30..35], None);
        let groups: Vec<Vec<Range<u64>>> =
            groups.into_iter().map(|batch| batch.into_vec()).collect();
        assert_eq!(groups, vec![vec![0..15], vec![20..22, 30..35]]);

        // The skipped sync-probe element starts its batch and may share it
        // with following ranges, but never joins an earlier batch.
        let reader = BatchTestReader::new(data.clone(), 2, 100);
        let groups = group_ranges_for_reader(&reader, vec![0..1, 2..3, 4..5, 6..7, 8..9], Some(3));
        let groups: Vec<Vec<Range<u64>>> =
            groups.into_iter().map(|batch| batch.into_vec()).collect();
        assert_eq!(groups, vec![vec![0..1, 2..3], vec![4..5], vec![6..7, 8..9]]);

        let reader = BatchTestReader::new(data, 1, u64::MAX);
        let groups = group_ranges_for_reader(&reader, vec![0..1, 2..3], Some(1));
        let groups: Vec<Vec<Range<u64>>> =
            groups.into_iter().map(|batch| batch.into_vec()).collect();
        assert_eq!(groups, vec![vec![0..1], vec![2..3]]);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn reader_batch_limits_group_physical_io(#[case] use_lite_scheduler: bool) {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data.clone(), 3, 10));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let lifecycle = Arc::new(ReadLifecycleStats::default());
        let file = scheduler
            .open_reader(reader.clone())
            .with_block_size(0)
            .with_io_stats(lifecycle.clone());
        let request: Vec<Range<u64>> = vec![0..6, 10..16, 20..22, 30..35, 40..42];

        let out = file.submit_request(request.clone(), 0).await.unwrap();
        assert_eq!(out.len(), request.len());
        for (range, bytes) in request.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        {
            let calls = reader.calls.lock().unwrap();
            // A single-range group keeps the single-range reader method.
            assert_eq!(calls.singles, vec![0..6]);
            assert_eq!(
                calls.batches,
                vec![vec![10..16, 20..22], vec![30..35, 40..42],]
            );
            assert!(calls.after_sync_batches.is_empty());
            assert!(calls.stats_batches.is_empty());
        }
        let stats = scheduler.stats();
        assert_eq!(stats.requests, 1);
        assert_eq!(stats.iops, 5);
        assert_eq!(stats.bytes_read, 21);
        assert_eq!(lifecycle.started.load(Ordering::Relaxed), 3);
        assert_eq!(lifecycle.completed.load(Ordering::Relaxed), 3);
        assert_batch_queues_balanced(&scheduler);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn single_range_capability_keeps_per_range_tasks(#[case] use_lite_scheduler: bool) {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data.clone(), 1, u64::MAX));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let lifecycle = Arc::new(ReadLifecycleStats::default());
        let file = scheduler
            .open_reader(reader.clone())
            .with_block_size(0)
            .with_io_stats(lifecycle.clone());
        let request: Vec<Range<u64>> = vec![0..4, 10..14, 20..22];

        let out = file.submit_request(request.clone(), 0).await.unwrap();
        for (range, bytes) in request.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let mut singles = reader.calls.lock().unwrap().singles.clone();
        singles.sort_by_key(|range| range.start);
        assert_eq!(singles, request);
        let calls = reader.calls.lock().unwrap();
        assert!(calls.batches.is_empty());
        assert!(calls.after_sync_batches.is_empty());
        assert!(calls.stats_batches.is_empty());
        assert_eq!(lifecycle.started.load(Ordering::Relaxed), 3);
        assert_eq!(lifecycle.completed.load(Ordering::Relaxed), 3);
        assert_eq!(scheduler.stats().iops, 3);
        assert_batch_queues_balanced(&scheduler);
    }

    #[tokio::test]
    async fn batch_stats_reader_uses_stats_methods_for_cloud_attempt_recorders() {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data.clone(), 2, 100));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler
            .open_reader(reader.clone())
            .with_block_size(0)
            .with_io_stats(Arc::new(TransportCapabilityStats));
        let request: Vec<Range<u64>> = vec![0..4, 10..14, 20..24];

        let out = file.submit_request(request.clone(), 0).await.unwrap();
        for (range, bytes) in request.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let calls = reader.calls.lock().unwrap();
        assert_eq!(calls.stats_batches, vec![vec![0..4, 10..14]]);
        assert_eq!(calls.stats_singles, vec![20..24]);
        assert!(calls.batches.is_empty());
        assert!(calls.singles.is_empty());
        assert!(calls.after_sync_batches.is_empty());
        assert!(calls.stats_after_sync_batches.is_empty());
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn failed_batch_fails_the_whole_request(#[case] use_lite_scheduler: bool) {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data, 2, 100).with_fail_range_start(10));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler.open_reader(reader.clone()).with_block_size(0);
        let request: Vec<Range<u64>> = vec![0..8, 10..16, 20..28, 30..38];

        let error = file.submit_request(request, 0).await.unwrap_err();
        assert!(
            error.to_string().contains("injected batch failure"),
            "{error}"
        );
        let mut batches = reader.calls.lock().unwrap().batches.clone();
        batches.sort_by_key(|batch| batch[0].start);
        let mut expected: Vec<Vec<Range<u64>>> = vec![vec![0..8, 10..16], vec![20..28, 30..38]];
        expected.sort_by_key(|batch| batch[0].start);
        assert_eq!(batches, expected);
        assert_batch_queues_balanced(&scheduler);
    }

    #[tokio::test]
    async fn fail_fast_cancels_sibling_batches_after_batch_error() {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data, 2, 100).with_fail_range_start(10));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage_with_error_mode("fail_fast").await,
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler.open_reader(reader.clone()).with_block_size(0);
        let request: Vec<Range<u64>> = vec![0..8, 10..16, 20..28, 30..38];

        let error = file.submit_request(request, 0).await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error:?}");
        assert_batch_queues_balanced(&scheduler);
    }

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn sync_probe_prefix_submits_skip_range_first_in_batch(#[case] use_lite_scheduler: bool) {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data.clone(), 3, 100).with_sync_hit_until(14));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(use_lite_scheduler),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let file = scheduler.open_reader(reader.clone()).with_block_size(0);
        let request: Vec<Range<u64>> = vec![0..4, 10..14, 20..24, 30..34, 40..44];

        let out = match file.submit_request_or_sync(request.clone(), 0) {
            SubmittedRequest::Ready(..) => {
                panic!("the missed suffix must enter the async scheduler")
            }
            SubmittedRequest::Pending(fut) => fut.await.unwrap(),
        };
        assert_eq!(out.len(), request.len());
        for (range, bytes) in request.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let calls = reader.calls.lock().unwrap();
        assert_eq!(calls.after_sync_batches, vec![vec![20..24, 30..34, 40..44]]);
        assert!(calls.batches.is_empty());
        assert!(calls.after_sync_singles.is_empty());
        assert!(calls.singles.is_empty());
        assert_eq!(scheduler.stats().requests, 1);
        assert_eq!(scheduler.stats().iops, 5);
        assert_eq!(scheduler.stats().bytes_read, 20);
        assert_batch_queues_balanced(&scheduler);
    }

    #[tokio::test]
    async fn admitted_payload_reads_stay_unbatched() {
        let data: Bytes = (0u8..64).collect::<Vec<_>>().into();
        let reader = Arc::new(BatchTestReader::new(data.clone(), 4, 100));
        let scheduler = ScanScheduler::new(
            scheduler_test_storage(),
            SchedulerConfig {
                use_lite_scheduler: Some(false),
                ..SchedulerConfig::default_for_testing()
            },
        );
        let budget = Arc::new(TestPayloadBudget {
            limit: 1024,
            used: Arc::new(AtomicU64::new(0)),
        });
        let file = scheduler
            .open_reader(reader.clone())
            .with_block_size(0)
            .with_payload_read_budget(budget)
            .unwrap();
        let request: Vec<Range<u64>> = vec![0..4, 10..14];

        let out = file.submit_request(request.clone(), 0).await.unwrap();
        for (range, bytes) in request.iter().zip(&out) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let mut singles = reader.calls.lock().unwrap().singles.clone();
        singles.sort_by_key(|range| range.start);
        assert_eq!(singles, request);
        let calls = reader.calls.lock().unwrap();
        assert!(calls.batches.is_empty());
        assert!(calls.after_sync_batches.is_empty());
        assert!(calls.stats_batches.is_empty());
        assert!(calls.stats_after_sync_batches.is_empty());
        assert_eq!(scheduler.stats().requests, 1);
        assert_eq!(scheduler.stats().iops, 2);
        assert_batch_queues_balanced(&scheduler);
    }
}
