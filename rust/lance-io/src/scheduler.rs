// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use bytes::Bytes;
use futures::channel::oneshot;
use futures::future::Either;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt, TryFutureExt};
use object_store::path::Path;
use std::collections::BinaryHeap;
use std::fmt::Debug;
use std::future::Future;
use std::num::{NonZero, NonZeroU32};
use std::ops::Range;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError};
use std::time::Instant;
use tokio::sync::Notify;

use lance_core::memory::{Component, register_component};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::parse::str_is_truthy;
use lance_core::utils::request_planner::RequestPlanner;
use lance_core::{Error, Result};

use crate::object_store::ObjectStore;
use crate::traits::Reader;
use crate::utils::CachedFileSize;

mod lite;

// Don't log backpressure warnings until at least this many seconds have passed
const BACKPRESSURE_MIN: u64 = 5;
// Don't log backpressure warnings more than once / minute
const BACKPRESSURE_DEBOUNCE: u64 = 60;
// Covers Bytes::from_owner reference-count storage and allocation control,
// without depending on bytes' private owner-wrapper layout.
const REASSEMBLY_CONTROL_BYTES: usize = 1024;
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
    fn new(io_capacity: u32, io_buffer_size: u64) -> Self {
        Self {
            io_capacity,
            iops_avail: io_capacity,
            io_buffer_size,
            bytes_avail: io_buffer_size as i64,
            pending_requests: BinaryHeap::new(),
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

        let pending_bytes = self
            .pending_requests
            .iter()
            .map(IoTask::num_bytes)
            .sum::<u64>();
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
            pending_iops: self.pending_requests.len() as u64,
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

    fn next_task(&mut self) -> Option<IoTask> {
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
            Some(self.pending_requests.pop().unwrap())
        } else {
            None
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
    fn new(io_capacity: u32, io_buffer_size: u64, stats: IoStats) -> Self {
        Self {
            state: Mutex::new(IoQueueState::new(io_capacity, io_buffer_size)),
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

    fn on_iop_complete(&self) {
        let event = {
            let mut state = self.state.lock().unwrap();
            state.iops_avail += 1;
            state.scheduler_state_event()
        };
        emit_scheduler_state_event(event, &self.stats);

        self.notify.notify_one();
    }

    /// Bytes admitted and not yet consumed, as the state event reports them.
    fn reserved_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        (state.io_buffer_size as i64 - state.bytes_avail).max(0) as u64
    }

    fn on_bytes_consumed(&self, bytes: u64, priority: u128, num_reqs: usize) {
        let event = {
            let mut state = self.state.lock().unwrap();
            state.bytes_avail += bytes as i64;
            for _ in 0..num_reqs {
                state.priorities_in_flight.remove(priority);
            }
            state.scheduler_state_event()
        };
        emit_scheduler_state_event(event, &self.stats);

        self.notify.notify_one();
    }

    fn close(&self) {
        let (pending_requests, event) = {
            let mut state = self.state.lock().unwrap();
            state.done_scheduling = true;
            let pending_requests = std::mem::take(&mut state.pending_requests);
            let event = state.scheduler_state_event();
            (pending_requests, event)
        };
        emit_scheduler_state_event(event, &self.stats);
        for request in pending_requests {
            request.cancel(Error::internal(
                "Scheduler closed before I/O was completed".to_string(),
            ));
        }

        self.notify.notify_one();
    }

    fn cancel_pending_for_request(&self, request_cancellation: &Arc<RequestCancellation>) {
        let (cancelled_requests, event) = {
            let mut state = self.state.lock().unwrap();
            let pending_requests = std::mem::take(&mut state.pending_requests);
            let mut retained_requests = BinaryHeap::with_capacity(pending_requests.len());
            let mut cancelled_requests = Vec::new();

            for request in pending_requests {
                if request.belongs_to(request_cancellation) {
                    cancelled_requests.push(request);
                } else {
                    retained_requests.push(request);
                }
            }

            state.pending_requests = retained_requests;
            let event = state.scheduler_state_event();
            (cancelled_requests, event)
        };
        emit_scheduler_state_event(event, &self.stats);

        for request in cancelled_requests {
            request.cancel(Error::io(
                "I/O task cancelled because a related task failed".to_string(),
            ));
        }

        // Removing a blocked head request may make the new head admissible.
        self.notify.notify_one();
    }
}

struct RequestCancellation {
    is_cancelled: AtomicBool,
    notify: Notify,
}

impl RequestCancellation {
    fn new() -> Self {
        Self {
            is_cancelled: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn cancel(&self) -> bool {
        if self
            .is_cancelled
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.notify.notify_waiters();
            true
        } else {
            false
        }
    }

    async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Register before checking the flag so cancellation cannot occur
        // between the check and registration and leave this task asleep.
        let _ = notified.as_mut().enable();
        if self.is_cancelled.load(Ordering::Acquire) {
            return;
        }
        notified.await;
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
        // We don't really care if no one is around to receive it, just let
        // the result go out of scope and get cleaned up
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
        };
        (self.when_done.take().unwrap())(response);
    }
}

struct DataChunk {
    task_idx: usize,
    num_bytes: u64,
    was_admitted: bool,
    data: Result<Bytes>,
}

trait DataSink: Send {
    fn deliver_data(&mut self, data: DataChunk);
}

impl<F: FnOnce(Response) + Send> DataSink for MutableBatch<F> {
    // Called by worker tasks to add data to the MutableBatch
    fn deliver_data(&mut self, data: DataChunk) {
        self.num_bytes += data.num_bytes;
        self.num_delivered += 1;
        self.num_admitted += usize::from(data.was_admitted);
        match data.data {
            Ok(data_bytes) => {
                self.data_buffers[data.task_idx] = data_bytes;
            }
            Err(err) => {
                // This keeps the original error, if present
                self.err.get_or_insert(err);
            }
        }
    }
}

struct IoTask {
    reader: Arc<dyn Reader>,
    to_read: Range<u64>,
    when_done: Box<dyn FnOnce(Result<Bytes>, bool) + Send>,
    priority: u128,
    bypass_backpressure: bool,
    request_cancellation: Option<Arc<RequestCancellation>>,
    observation: Option<ReadObservation>,
    extra_stats: Option<Arc<dyn IoStatsRecorder>>,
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
        self.to_read.end - self.to_read.start
    }
    fn belongs_to(&self, request_cancellation: &Arc<RequestCancellation>) -> bool {
        self.request_cancellation
            .as_ref()
            .is_some_and(|own_cancellation| Arc::ptr_eq(own_cancellation, request_cancellation))
    }

    fn cancel(self, error: Error) {
        (self.when_done)(Err(error), false);
    }

    async fn read(
        reader: Arc<dyn Reader>,
        to_read: Range<u64>,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Bytes> {
        if to_read.start == to_read.end {
            Ok(Bytes::new())
        } else {
            let range = to_read.start as usize..to_read.end as usize;
            let bytes_fut = match extra_stats {
                Some(stats) if stats.records_cloud_reader_attempts() => {
                    reader.get_range_with_stats(range, stats)
                }
                None => reader.get_range(range),
                Some(_) => reader.get_range(range),
            };
            IOPS_COUNTER.fetch_add(1, Ordering::Release);
            let num_bytes = to_read.end - to_read.start;
            bytes_fut
                .inspect(move |_| {
                    BYTES_READ_COUNTER.fetch_add(num_bytes, Ordering::Release);
                })
                .await
                .map_err(Error::from)
                .and_then(|bytes| validate_read_length(reader.path(), &to_read, bytes))
        }
    }

    async fn run(mut self) {
        let file_path = self.reader.path().as_ref();
        let num_bytes = self.num_bytes();
        let reader = self.reader.clone();
        let to_read = self.to_read.clone();
        let extra_stats = self.extra_stats.take();
        let mut observation = self.observation.take();
        let read = async move {
            if to_read.start != to_read.end
                && let Some(observation) = observation.as_mut()
            {
                observation.start();
            }
            let bytes = Self::read(reader, to_read, extra_stats).await;
            // Publish completion before waking the request's caller.
            drop(observation);
            bytes
        };
        let bytes = if let Some(request_cancellation) = self.request_cancellation.clone() {
            tokio::select! {
                biased;
                _ = request_cancellation.cancelled() => {
                    Err(Error::io(
                        "I/O task cancelled because a related task failed".to_string(),
                    ))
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
            requests = 1,
            range_start = self.to_read.start,
            range_end = self.to_read.end,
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
    iops: AtomicU64,
    requests: AtomicU64,
    bytes_read: AtomicU64,
}

impl StatsCollector {
    fn new() -> Self {
        Self {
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
    fn record_request(&self, request: &[Range<u64>]) {
        // Inherent methods take precedence in resolution, so this delegates to
        // the inherent `record_request` above rather than recursing.
        Self::record_request(self, request)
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

    /// Record a single completed request.  `request` holds the byte ranges as
    /// actually submitted to storage (post coalescing/splitting), so the counts
    /// reflect physical I/O.
    pub fn record_request(&self, request: &[Range<u64>]) {
        self.0.record_request(request);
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
        self.0.add(stats.iops, stats.requests, stats.bytes_read);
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

/// An I/O scheduler which wraps an ObjectStore and throttles the amount of
/// parallel I/O that can be run.
///
/// The ScanScheduler will cancel any outstanding I/O requests when it is dropped.
/// For this reason it should be kept alive until all I/O has finished.
///
/// Note: The 2.X file readers already do this so this is only a concern if you are
/// using the ScanScheduler directly.
pub struct ScanScheduler {
    tail_observer: Option<Arc<FileTailObserver>>,
    // Freeze admission on first open, including an explicitly unaccounted reader.
    memory_pool: OnceLock<Option<Arc<dyn lance_core::utils::memory::MemoryReserver>>>,
    object_store: Arc<ObjectStore>,
    io_queue: IoQueueType,
    stats: IoStats,
    error_mode: SchedulerErrorMode,
    io_buffer_size: u64,
}

/// Observe a footer read which the caller has already completed.
pub type FileTailObserver = dyn Fn(&Path, u64, &Bytes) + Send + Sync;

impl Debug for ScanScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanScheduler")
            .field("object_store", &self.object_store)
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
}

// Refund the batch's backpressure reservation when the response is dropped, be
// that on delivery or when a cancelled request's undelivered response is
// discarded.  This releases the budget even if the caller drops the future early.
impl Drop for Response {
    fn drop(&mut self) {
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
    /// - `None` defers to the object store's preference (see [`ObjectStore::prefers_lite_scheduler`]).
    pub use_lite_scheduler: Option<bool>,
}

impl SchedulerConfig {
    pub fn new(io_buffer_size_bytes: u64) -> Self {
        Self {
            io_buffer_size_bytes,
            use_lite_scheduler: std::env::var("LANCE_USE_LITE_SCHEDULER")
                .ok()
                .map(|v| str_is_truthy(v.trim())),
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
    pub fn max_bandwidth(_store: &ObjectStore) -> Self {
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
    /// * object_store - the store to wrap
    /// * config - configuration settings for the scheduler
    ///
    /// The error mode is inherited from the object store's
    /// `scheduler_error_mode` storage option and defaults to `best_effort` when
    /// the option is absent. Fail-fast cancellation is scoped to the physical
    /// tasks of one logical request and does not affect other requests.
    pub fn new(object_store: Arc<ObjectStore>, config: SchedulerConfig) -> Arc<Self> {
        Self::new_inner(object_store, config, None, None)
    }

    /// Create a scheduler with a caller-supplied request concurrency limit.
    ///
    /// This selects the standard scheduler because the lite scheduler does not
    /// enforce a request concurrency limit.
    pub fn new_with_io_parallelism(
        object_store: Arc<ObjectStore>,
        config: SchedulerConfig,
        io_parallelism: NonZeroU32,
    ) -> Arc<Self> {
        Self::new_inner(object_store, config, Some(io_parallelism), None)
    }

    /// Observe the suffix fetched by an ordinary file-metadata read in this scan.
    /// The observer runs synchronously on the reader's task. A metadata-cache hit
    /// can skip the read, so callers must handle files for which it never runs.
    pub fn new_with_file_tail_observer(
        object_store: Arc<ObjectStore>,
        config: SchedulerConfig,
        observer: Arc<FileTailObserver>,
    ) -> Arc<Self> {
        Self::new_inner(object_store, config, None, Some(observer))
    }

    fn new_inner(
        object_store: Arc<ObjectStore>,
        config: SchedulerConfig,
        io_parallelism: Option<NonZeroU32>,
        tail_observer: Option<Arc<FileTailObserver>>,
    ) -> Arc<Self> {
        let error_mode = object_store.scheduler_error_mode();
        let io_capacity = io_parallelism
            .map(|io_parallelism| io_parallelism.get() as usize)
            .unwrap_or_else(|| object_store.io_parallelism());
        let stats = IoStats::new();
        let use_lite = io_parallelism.is_none()
            && config
                .use_lite_scheduler
                .unwrap_or_else(|| object_store.prefers_lite_scheduler());
        let io_queue = if use_lite {
            let io_queue = Arc::new(lite::IoQueue::new(
                io_capacity as u64,
                config.io_buffer_size_bytes,
                stats.clone(),
            ));
            IoQueueType::Lite(io_queue)
        } else {
            let io_queue = Arc::new(IoQueue::new(
                io_capacity as u32,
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
            memory_pool: OnceLock::new(),
            object_store,
            io_queue,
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

    /// Configure admission for raw read buffers before opening any files.
    /// Returned buffers retain their charges through cloning and slicing. The
    /// reader must implement [`Reader::configure_memory_reserver`]; unsupported
    /// backends return an error on open rather than issuing unaccounted reads.
    /// Configuration is allowed once, including when shared with memory observers,
    /// and must precede the first file open. This does not account for decoded
    /// arrays or scheduler request metadata.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::{Result, utils::memory::MemoryReserver};
    /// # use lance_io::{scheduler::{ScanScheduler, SchedulerConfig}, object_store::ObjectStore};
    /// fn scheduler(store: Arc<ObjectStore>, pool: Arc<dyn MemoryReserver>) -> Result<Arc<ScanScheduler>> {
    ///     ScanScheduler::new(store, SchedulerConfig::new(1024 * 1024))
    ///         .with_memory_reserver(pool)
    /// }
    /// ```
    #[doc(hidden)]
    pub fn with_memory_reserver(
        self: Arc<Self>,
        pool: Arc<dyn lance_core::utils::memory::MemoryReserver>,
    ) -> Result<Arc<Self>> {
        self.memory_pool.set(Some(pool)).map_err(|_| {
            Error::invalid_input(
                "scheduler memory reserver must be configured before opening files and can only be configured once",
            )
        })?;
        Ok(self)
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
        let reader = if let Some(pool) = self.memory_pool.get_or_init(|| None) {
            // SmallReader caches the entire object. Open the actual backend in
            // this mode, including admission and ownership for open/HEAD tasks.
            let known_size = file_size_bytes
                .get()
                .map(|size| {
                    usize::try_from(u64::from(size)).map_err(|_| {
                        Error::invalid_input(format!("cached local file size={size} exceeds usize"))
                    })
                })
                .transpose()?;
            let reader = self
                .object_store
                .open_with_memory_reserver(path, known_size, pool.clone())
                .await?;
            let size = u64::try_from(reader.size().await?)
                .map_err(|_| Error::invalid_input("local file size exceeds u64"))?;
            if let Some(size) = NonZero::new(size) {
                file_size_bytes.set(size);
            }
            reader
        } else {
            let size = if let Some(size) = file_size_bytes.get() {
                u64::from(size)
            } else {
                let size = self.object_store.size(path).await?;
                if let Some(size) = NonZero::new(size) {
                    file_size_bytes.set(size);
                }
                size
            };
            self.object_store
                .open_with_size(path, size as usize)
                .await?
        };
        let block_size = self.object_store.block_size() as u64;
        let max_iop_size = self.object_store.max_iop_size();
        Ok(FileScheduler {
            reader: reader.into(),
            block_size,
            root: self.clone(),
            base_priority,
            max_iop_size,
            bypass_backpressure: false,
            extra_stats: None,
            metadata_read_size: None,
            request_planner: None,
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
            block_size: self.object_store.block_size() as u64,
            root: self.clone(),
            base_priority: 0,
            max_iop_size: self.object_store.max_iop_size(),
            bypass_backpressure: false,
            extra_stats: None,
            metadata_read_size: None,
            request_planner: None,
        }
    }

    fn do_submit_request(
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        tx: oneshot::Sender<Response>,
        priority: u128,
        io_queue: &Arc<IoQueue>,
        options: SubmitRequestOptions,
    ) {
        let num_iops = request.len() as u32;
        let request_cancellation = (options.error_mode == SchedulerErrorMode::FailFast)
            .then(|| Arc::new(RequestCancellation::new()));

        let when_all_io_done = move |bytes_and_permits| {
            // We don't care if the receiver has given up so discard the result
            let _ = tx.send(bytes_and_permits);
        };

        let dest = Arc::new(Mutex::new(Box::new(MutableBatch::new(
            when_all_io_done,
            num_iops,
            priority,
            options.bypass_backpressure,
            io_queue.clone(),
        ))));

        for (task_idx, iop) in request.into_iter().enumerate() {
            let dest = dest.clone();
            let io_queue_clone = io_queue.clone();
            let task_cancellation = request_cancellation.clone();
            let callback_cancellation = request_cancellation.clone();
            let num_bytes = iop.end - iop.start;
            let task = IoTask {
                reader: reader.clone(),
                to_read: iop,
                priority,
                bypass_backpressure: options.bypass_backpressure,
                when_done: Box::new(move |data, was_admitted| {
                    let has_error = data.is_err();
                    let is_fail_fast = callback_cancellation.is_some();
                    if was_admitted && !is_fail_fast {
                        io_queue_clone.on_iop_complete();
                    }
                    {
                        let mut dest = dest.lock().unwrap();
                        let chunk = DataChunk {
                            data,
                            task_idx,
                            num_bytes: if was_admitted { num_bytes } else { 0 },
                            was_admitted,
                        };
                        dest.deliver_data(chunk);
                    }

                    if let Some(request_cancellation) = &callback_cancellation
                        && has_error
                        && was_admitted
                        && request_cancellation.cancel()
                    {
                        io_queue_clone.cancel_pending_for_request(request_cancellation);
                    }

                    if was_admitted && is_fail_fast {
                        io_queue_clone.on_iop_complete();
                    }
                }),
                request_cancellation: task_cancellation,
                observation: ReadObservation::pending(options.extra_stats.as_ref()),
                extra_stats: options.extra_stats.clone(),
            };
            io_queue.push(task);
        }
    }

    fn submit_request_standard(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        io_queue: &Arc<IoQueue>,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        let (tx, rx) = oneshot::channel::<Response>();
        Self::do_submit_request(
            reader,
            request,
            tx,
            priority,
            io_queue,
            SubmitRequestOptions {
                bypass_backpressure,
                error_mode: self.error_mode,
                extra_stats,
            },
        );
        rx.map(|wrapped_rsp| {
            // A cancel error can't occur: the sender always sends before dropping.
            // The reservation is refunded on `Response` drop, so just take the data.
            let mut rsp = wrapped_rsp.unwrap();
            rsp.data.take().unwrap()
        })
    }

    fn submit_request_lite(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        io_queue: &Arc<lite::IoQueue>,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        let error_mode = self.error_mode;
        // It's important that we submit all requests _before_ we await anything
        let maybe_tasks = request
            .into_iter()
            .map(|task| {
                let reader = reader.clone();
                let queue = io_queue.clone();
                let requested_range = task.clone();
                let mut observation = ReadObservation::pending(extra_stats.as_ref());
                let task_stats = extra_stats.clone();
                let run_fn = Box::new(move || {
                    if requested_range.start == requested_range.end {
                        return futures::future::ready(Ok(Bytes::new())).boxed();
                    }
                    if let Some(observation) = observation.as_mut() {
                        observation.start();
                    }
                    // Lite is the io_uring path: constructing its reader future
                    // submits the read, so lifecycle and IOPS accounting begin at
                    // admission even if BestEffort polls the result later.
                    IOPS_COUNTER.fetch_add(1, Ordering::Release);
                    let num_bytes = requested_range.end - requested_range.start;
                    let range = requested_range.start as usize..requested_range.end as usize;
                    let bytes_fut = match task_stats {
                        Some(stats) if stats.records_cloud_reader_attempts() => {
                            reader.get_range_with_stats(range, stats)
                        }
                        None => reader.get_range(range),
                        Some(_) => reader.get_range(range),
                    }
                    .inspect(move |_| {
                        BYTES_READ_COUNTER.fetch_add(num_bytes, Ordering::Release);
                    });
                    async move {
                        let _observation_guard = observation;
                        let bytes = bytes_fut.await.map_err(Error::from)?;
                        validate_read_length(reader.path(), &requested_range, bytes)
                    }
                    .boxed()
                });
                queue.submit(task, priority, run_fn, bypass_backpressure)
            })
            .collect::<Result<Vec<_>>>();
        match maybe_tasks {
            Ok(tasks) => async move {
                if error_mode == SchedulerErrorMode::BestEffort {
                    let mut results = Vec::with_capacity(tasks.len());
                    for task in tasks {
                        results.push(task.await?);
                    }
                    return Ok(results);
                }

                let mut results = vec![Bytes::new(); tasks.len()];
                let mut pending_tasks: FuturesUnordered<_> = tasks
                    .into_iter()
                    .enumerate()
                    .map(|(task_idx, task)| async move { (task_idx, task.await) })
                    .collect();
                while let Some((task_idx, result)) = pending_tasks.next().await {
                    results[task_idx] = result?;
                }
                Ok(results)
            }
            .boxed(),
            Err(e) => async move { Err(e) }.boxed(),
        }
    }

    fn submit_request_with_stats(
        &self,
        reader: Arc<dyn Reader>,
        request: Vec<Range<u64>>,
        priority: u128,
        bypass_backpressure: bool,
        extra_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        match &self.io_queue {
            IoQueueType::Standard(io_queue) => {
                futures::future::Either::Left(self.submit_request_standard(
                    reader,
                    request,
                    priority,
                    io_queue,
                    bypass_backpressure,
                    extra_stats,
                ))
            }
            IoQueueType::Lite(io_queue) => {
                futures::future::Either::Right(self.submit_request_lite(
                    reader,
                    request,
                    priority,
                    io_queue,
                    bypass_backpressure,
                    extra_stats,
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
        self.submit_request_with_stats(reader, request, priority, bypass_backpressure, None)
    }

    pub fn stats(&self) -> ScanStats {
        self.stats.snapshot()
    }

    #[cfg(test)]
    fn uses_lite_scheduler(&self) -> bool {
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

/// A throttled file reader
#[derive(Clone, Debug)]
pub struct FileScheduler {
    reader: Arc<dyn Reader>,
    root: Arc<ScanScheduler>,
    block_size: u64,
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
}

fn is_close_together(range1: &Range<u64>, range2: &Range<u64>, block_size: u64) -> bool {
    // Note that range1.end <= range2.start is possible (e.g. when decoding string arrays)
    // A gap from `FileScheduler::with_block_size` may be as large as `u64::MAX`.
    range2.start <= range1.end.saturating_add(block_size)
}

fn is_overlapping(range1: &Range<u64>, range2: &Range<u64>) -> bool {
    range1.start < range2.end && range2.start < range1.end
}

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

impl FileScheduler {
    /// Forward a completed footer read to the optional scan-scoped observer.
    pub fn observe_file_tail(&self, size: u64, tail: &Bytes) {
        if let Some(observer) = &self.root.tail_observer {
            observer(self.reader.path(), size, tail);
        }
    }

    /// Return the actual reader's raw-buffer pool. Reassembly and decoding can
    /// share it even when this scheduler was opened over a charged spill reader.
    /// This getter does not configure decoder accounting.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_io::scheduler::FileScheduler;
    /// fn reserve(reader: &FileScheduler) -> Result<()> {
    ///     if let Some(pool) = reader.memory_reserver() {
    ///         let owner = pool.reserve("read transformation", 1024)?;
    ///         drop(owner);
    ///     }
    ///     Ok(())
    /// }
    /// ```
    #[doc(hidden)]
    pub fn memory_reserver(&self) -> Option<Arc<dyn lance_core::utils::memory::MemoryReserver>> {
        self.reader.memory_reserver()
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
    /// Ranges must be sorted by their start offset.
    pub fn submit_request(
        &self,
        request: Vec<Range<u64>>,
        priority: u64,
    ) -> impl Future<Output = Result<Vec<Bytes>>> + Send + use<> {
        // The final priority is a combination of the row offset and the file number
        let priority = ((self.base_priority as u128) << 64) + priority as u128;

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

        let merged_requests = match &self.request_planner {
            Some(planner) => planned_requests(planner, &request, self.block_size),
            None => coalesce_requests(&request, self.block_size),
        };

        let mut updated_requests = Vec::with_capacity(merged_requests.len());
        for req in merged_requests {
            if req.is_empty() {
                updated_requests.push(req);
            } else {
                let num_requests = (req.end - req.start).div_ceil(self.max_iop_size);
                let bytes_per_request = (req.end - req.start) / num_requests;
                for i in 0..num_requests {
                    let start = req.start + i * bytes_per_request;
                    let end = if i == num_requests - 1 {
                        // Last request is a bit bigger due to rounding
                        req.end
                    } else {
                        start + bytes_per_request
                    };
                    updated_requests.push(start..end);
                }
            }
        }

        self.root.stats.record_request(&updated_requests);
        if let Some(extra_stats) = &self.extra_stats {
            extra_stats.record_request_transform(&request, &updated_requests);
        }

        let bytes_vec_fut = self.root.submit_request_with_stats(
            self.reader.clone(),
            updated_requests.clone(),
            priority,
            self.bypass_backpressure,
            self.extra_stats.clone(),
        );

        let memory_reserver = self.reader.memory_reserver();
        let mut updated_index = 0;
        let mut final_bytes = Vec::with_capacity(request.len());

        Either::Right(async move {
            let bytes_vec = bytes_vec_fut.await?;

            let mut orig_index = 0;
            while (updated_index < updated_requests.len()) && (orig_index < request.len()) {
                let updated_range = &updated_requests[updated_index];
                let orig_range = &request[orig_index];
                let byte_offset = updated_range.start as usize;

                if is_overlapping(updated_range, orig_range) {
                    // We need to undo the coalescing and splitting done earlier
                    let start = orig_range.start as usize - byte_offset;
                    if orig_range.end <= updated_range.end {
                        // The original range is fully contained in the updated range, can do
                        // zero-copy slice
                        let end = orig_range.end as usize - byte_offset;
                        final_bytes.push(bytes_vec[updated_index].slice(start..end));
                    } else {
                        // The original read was split into multiple requests, need to copy
                        // back into a single buffer
                        let orig_size = orig_range.end - orig_range.start;
                        let length = usize::try_from(orig_size).map_err(|_| {
                            Error::invalid_input(format!(
                                "read reassembly length exceeds usize: requested_bytes={orig_size}"
                            ))
                        })?;
                        let reservation_bytes = length.checked_add(size_of::<crate::local::resources::OwnedIoBuffer>())
                            .and_then(|bytes| bytes.checked_add(REASSEMBLY_CONTROL_BYTES))
                            .ok_or_else(|| Error::invalid_input(format!("read reassembly reservation overflow: requested_bytes={orig_size}")))?;
                        let reservation = memory_reserver
                            .as_ref()
                            .map(|pool| {
                                pool.reserve("scheduler read reassembly", reservation_bytes)
                            })
                            .transpose()?;
                        let mut merged_bytes = Vec::with_capacity(length);
                        merged_bytes.extend_from_slice(&bytes_vec[updated_index].slice(start..));
                        let mut copy_offset = merged_bytes.len() as u64;
                        // Later ranges may overlap this one, so keep their search
                        // cursor at this range's first chunk while copying its tail.
                        let mut copy_index = updated_index;
                        while copy_offset < orig_size {
                            copy_index += 1;
                            let next_range = &updated_requests[copy_index];
                            let bytes_to_take =
                                (orig_size - copy_offset).min(next_range.end - next_range.start);
                            merged_bytes.extend_from_slice(
                                &bytes_vec[copy_index].slice(0..bytes_to_take as usize),
                            );
                            copy_offset += bytes_to_take;
                        }
                        final_bytes.push(if reservation.is_some() {
                            Bytes::from_owner(crate::local::resources::OwnedIoBuffer {
                                bytes: merged_bytes,
                                _reservation: reservation,
                            })
                        } else {
                            Bytes::from(merged_bytes)
                        });
                    }
                    orig_index += 1;
                } else {
                    updated_index += 1;
                }
            }

            Ok(final_bytes)
        })
    }

    /// The read-ahead budget in bytes of the scan scheduler this file reads
    /// through ([`SchedulerConfig::io_buffer_size_bytes`]). 0 means the scheduler
    /// never waits for its consumer.
    pub fn io_buffer_size(&self) -> u64 {
        self.root.io_buffer_size
    }

    pub fn with_priority(&self, priority: u64) -> Self {
        Self {
            reader: self.reader.clone(),
            root: self.root.clone(),
            block_size: self.block_size,
            max_iop_size: self.max_iop_size,
            base_priority: priority,
            bypass_backpressure: self.bypass_backpressure,
            extra_stats: self.extra_stats.clone(),
            metadata_read_size: self.metadata_read_size,
            request_planner: self.request_planner.clone(),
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
}

#[cfg(test)]
mod tests {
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

    use object_store::{GetRange, ObjectStore as OSObjectStore, ObjectStoreExt, memory::InMemory};
    use tokio::{runtime::Handle, time::timeout};
    use url::Url;

    use crate::{
        object_store::{
            DEFAULT_DOWNLOAD_RETRY_COUNT, DEFAULT_MAX_IOP_SIZE, ObjectStoreParams,
            ObjectStoreRegistry, StorageOptionsAccessor,
        },
        testing::MockObjectStore,
    };

    use super::*;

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

    #[derive(Debug, Default)]
    struct ReassemblyPool {
        used: Arc<AtomicU64>,
        sources_at_copy: AtomicU64,
        deny_copy: bool,
    }
    struct ReassemblyCharge {
        used: Arc<AtomicU64>,
        bytes: u64,
    }
    impl Drop for ReassemblyCharge {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
    impl lance_core::utils::memory::MemoryReserver for ReassemblyPool {
        fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
            if stage == "scheduler read reassembly" {
                self.sources_at_copy
                    .store(self.used.load(Ordering::Acquire), Ordering::Release);
                if self.deny_copy {
                    return Err(Error::execution(format!(
                        "{stage}: requested_bytes={bytes} denied"
                    )));
                }
            }
            self.used.fetch_add(bytes as u64, Ordering::AcqRel);
            Ok(Box::new(ReassemblyCharge {
                used: self.used.clone(),
                bytes: bytes as u64,
            }))
        }
    }

    #[rstest]
    #[tokio::test]
    async fn resource_read_reassembly_retains_backing(
        #[values(false, true)] lite: bool,
        #[values(false, true)] deny_copy: bool,
        #[values(false, true)] overlap: bool,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let local = directory.path().join("input");
        let data: Vec<u8> = (0..64).collect();
        std::fs::write(&local, &data).unwrap();
        let pool = Arc::new(ReassemblyPool {
            deny_copy,
            ..Default::default()
        });
        let config = SchedulerConfig {
            use_lite_scheduler: Some(lite),
            ..SchedulerConfig::new(4096)
        };
        let scheduler = ScanScheduler::new(Arc::new(ObjectStore::local()), config)
            .with_memory_reserver(pool.clone())
            .unwrap();
        let mut reader = scheduler
            .open_file(
                &Path::from_filesystem_path(&local).unwrap(),
                &CachedFileSize::unknown(),
            )
            .await
            .unwrap();
        reader.max_iop_size = 8;
        let baseline = pool.used.load(Ordering::Acquire);
        let ranges = if overlap {
            vec![0..15, 5..20, 24..25]
        } else {
            vec![0..20]
        };
        let result = reader.submit_request(ranges.clone(), 0).await;
        // Source chunks and their charges must coexist with each admitted copy.
        assert!(pool.sources_at_copy.load(Ordering::Acquire) >= baseline + 20 + 3 * 1024);
        if deny_copy {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Execution { .. }));
            assert!(error.to_string().contains("scheduler read reassembly"));
            drop(reader);
            drop(scheduler);
            assert_eq!(pool.used.load(Ordering::Acquire), 0);
            return;
        }
        let mut outputs = result.unwrap();
        for (bytes, range) in outputs.iter().zip(&ranges) {
            assert_eq!(
                bytes.as_ref(),
                &data[range.start as usize..range.end as usize]
            );
        }
        let first = outputs.remove(0);
        drop(outputs);
        drop(reader);
        drop(scheduler);
        let retained = first.len()
            + size_of::<crate::local::resources::OwnedIoBuffer>()
            + REASSEMBLY_CONTROL_BYTES;
        assert_eq!(pool.used.load(Ordering::Acquire), retained as u64);
        let clone = first.clone();
        drop(first);
        assert_eq!(pool.used.load(Ordering::Acquire), retained as u64);
        let slice = clone.slice(1..3);
        drop(clone);
        assert_eq!(slice.as_ref(), &data[1..3]);
        assert_eq!(pool.used.load(Ordering::Acquire), retained as u64);
        drop(slice);
        assert_eq!(pool.used.load(Ordering::Acquire), 0);
    }

    fn make_task(priority: u128, bypass_backpressure: bool) -> IoTask {
        IoTask {
            reader: Arc::new(TrackingReader {
                get_range_count: Arc::new(AtomicU64::new(0)),
                path: Path::parse("test").unwrap(),
            }),
            to_read: 0..1,
            when_done: Box::new(|_, _| {}),
            priority,
            bypass_backpressure,
            request_cancellation: None,
            observation: None,
            extra_stats: None,
        }
    }

    #[test]
    fn fail_fast_removes_all_queued_related_tasks() {
        let queue = Arc::new(IoQueue::new(1, 1024, IoStats::new()));
        let request_cancellation = Arc::new(RequestCancellation::new());
        let unrelated_cancellation = Arc::new(RequestCancellation::new());
        let related_cancelled = Arc::new(AtomicU64::new(0));
        let unrelated_cancelled = Arc::new(AtomicU64::new(0));

        let make_pending_task = |request_cancellation: Arc<RequestCancellation>,
                                 cancelled: Arc<AtomicU64>,
                                 priority| IoTask {
            reader: Arc::new(TrackingReader {
                get_range_count: Arc::new(AtomicU64::new(0)),
                path: Path::parse("test").unwrap(),
            }),
            to_read: 0..1,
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
            request_cancellation: Some(request_cancellation),
            observation: None,
            extra_stats: None,
        };

        queue.push(make_pending_task(
            request_cancellation.clone(),
            related_cancelled.clone(),
            0,
        ));
        queue.push(make_pending_task(
            request_cancellation.clone(),
            related_cancelled.clone(),
            1,
        ));
        queue.push(make_pending_task(
            unrelated_cancellation.clone(),
            unrelated_cancelled.clone(),
            2,
        ));

        assert!(request_cancellation.cancel());
        queue.cancel_pending_for_request(&request_cancellation);

        assert_eq!(related_cancelled.load(Ordering::Acquire), 2);
        assert_eq!(unrelated_cancelled.load(Ordering::Acquire), 0);
        let state = queue.state.lock().unwrap();
        assert_eq!(state.pending_requests.len(), 1);
        assert!(
            state
                .pending_requests
                .peek()
                .unwrap()
                .belongs_to(&unrelated_cancellation)
        );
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

    #[tokio::test]
    async fn test_full_seq_read() {
        let tmp_file = TempObjFile::default();

        let obj_store = Arc::new(ObjectStore::local());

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

        let obj_store = Arc::new(ObjectStore::local());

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

        fn size(&self) -> futures::future::BoxFuture<'_, object_store::Result<usize>> {
            Box::pin(async { Ok(0) })
        }

        fn get_range(
            &self,
            _range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            Box::pin(async { Ok(Bytes::new()) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, object_store::Result<Bytes>> {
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
        let scheduler = ScanScheduler::new(Arc::new(ObjectStore::memory()), config);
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

        let obj_store = Arc::new(ObjectStore::local());

        // Write 75MiB of data
        const DATA_SIZE: u64 = 75 * 1024 * 1024;
        let mut some_data = vec![0; DATA_SIZE as usize];
        rand::rng().fill_bytes(&mut some_data);
        obj_store.put(&tmp_file, &some_data).await.unwrap();

        let config = SchedulerConfig::default_for_testing();

        let scheduler = ScanScheduler::new(obj_store, config);

        let file_scheduler = scheduler
            .open_file(&tmp_file, &CachedFileSize::unknown())
            .await
            .unwrap();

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
        let chunk_size = *DEFAULT_MAX_IOP_SIZE;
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

        let reads = (0..44)
            .map(|i| i * 1_000_000..(i + 1) * 1_000_000)
            .collect::<Vec<_>>();
        let req = file_scheduler.submit_request(reads, 0);
        let bytes = req.await.unwrap();
        for (i, bytes) in bytes.iter().enumerate() {
            assert!(
                bytes == &some_data[i * 1_000_000..(i + 1) * 1_000_000],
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
        let object_store = Arc::new(ObjectStore::memory());
        object_store.put(&path, &source).await.unwrap();
        let scheduler = ScanScheduler::new(
            object_store,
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

    #[rstest]
    #[case::standard(false)]
    #[case::lite(true)]
    #[tokio::test]
    async fn test_unordered_ranges_are_rejected(#[case] use_lite_scheduler: bool) {
        let path = Path::parse("unordered-ranges").unwrap();
        let source = (0_u8..64).collect::<Vec<_>>();
        let object_store = Arc::new(ObjectStore::memory());
        object_store.put(&path, &source).await.unwrap();

        let config = SchedulerConfig {
            use_lite_scheduler: Some(use_lite_scheduler),
            ..SchedulerConfig::default_for_testing()
        };
        let scheduler = ScanScheduler::new(object_store, config);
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
        let obj_store = Arc::new(ObjectStore::local());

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

        fn size(&self) -> futures::future::BoxFuture<'_, object_store::Result<usize>> {
            Box::pin(async { Ok(16) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            self.ordinary_reads.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(Bytes::from(vec![0; range.end - range.start])) })
        }

        fn get_range_with_stats(
            &self,
            range: Range<usize>,
            _stats: Arc<dyn IoStatsRecorder>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            self.observed_reads.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Ok(Bytes::from(vec![0; range.end - range.start])) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, object_store::Result<Bytes>> {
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
        let object_store = Arc::new(ObjectStore::memory());
        object_store.put(&path, &[0_u8; 16 * 1024]).await.unwrap();
        let scheduler = ScanScheduler::new(
            object_store,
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
            Arc::new(ObjectStore::memory()),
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
        let object_store = Arc::new(ObjectStore::memory());
        object_store.put(&path, &vec![0; 16_000]).await.unwrap();
        let scheduler = ScanScheduler::new(
            object_store,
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

    #[tokio::test(flavor = "multi_thread")]
    async fn lite_lifecycle_stays_active_until_child_read_finishes() {
        let scheduler = ScanScheduler::new(
            scheduler_test_object_store(),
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
        let request =
            scheduler.submit_request_with_stats(reader, vec![0..1], 0, false, Some(stats.clone()));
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
            scheduler_test_object_store(),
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
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let mut obj_store = MockObjectStore::default();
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
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(obj_store),
            Url::parse("mem://").unwrap(),
            Some(500),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));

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
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let semaphore = Arc::new(tokio::sync::Semaphore::new(0));
        let mut obj_store = MockObjectStore::default();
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
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(obj_store),
            Url::parse("mem://").unwrap(),
            Some(500),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));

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
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![0; 100000].into())
            .await
            .unwrap();

        let bytes_read = Arc::new(AtomicU64::from(0));
        let mut obj_store = MockObjectStore::default();
        let bytes_read_copy = bytes_read.clone();
        // Wraps the obj_store to keep track of how many bytes have been read
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let range = options.range.as_ref().unwrap();
                let num_bytes = match range {
                    GetRange::Bounded(bounded) => bounded.end - bounded.start,
                    _ => panic!(),
                };
                bytes_read_copy.fetch_add(num_bytes, Ordering::Release);
                let location = location.clone();
                let base_store = base_store.clone();
                async move { base_store.get_opts(&location, options).await }.boxed()
            });
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(obj_store),
            Url::parse("mem://").unwrap(),
            Some(500),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));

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

        fn size(&self) -> futures::future::BoxFuture<'_, object_store::Result<usize>> {
            Box::pin(async { Ok(1_000_000) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            self.get_range_count.fetch_add(1, Ordering::Release);
            let semaphore = self.semaphore.clone();
            let num_bytes = range.end - range.start;
            Box::pin(async move {
                semaphore.acquire().await.unwrap().forget();
                Ok(Bytes::from(vec![0u8; num_bytes]))
            })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, object_store::Result<Bytes>> {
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

        fn size(&self) -> futures::future::BoxFuture<'_, object_store::Result<usize>> {
            Box::pin(async { Ok(3) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            self.started.add_permits(1);
            let num_bytes = range.end - range.start;
            if range.start == self.failure_range_start {
                let failure_finished = self.failure_finished.clone();
                let failure_release = self.failure_release.clone();
                Box::pin(async move {
                    failure_release.acquire().await.unwrap().forget();
                    failure_finished.add_permits(1);
                    Err(object_store::Error::Generic {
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

        fn get_all(&self) -> futures::future::BoxFuture<'_, object_store::Result<Bytes>> {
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

    fn scheduler_test_object_store() -> Arc<ObjectStore> {
        Arc::new(ObjectStore::new(
            Arc::new(InMemory::new()),
            Url::parse("mem://").unwrap(),
            Some(1),
            None,
            false,
            false,
            2,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ))
    }

    async fn scheduler_test_object_store_with_error_mode(error_mode: &str) -> Arc<ObjectStore> {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    error_mode.to_string(),
                )]),
            ))),
            ..Default::default()
        };
        ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "memory:///",
            &params,
        )
        .await
        .unwrap()
        .0
    }

    fn scheduler_test_object_store_from_public_constructor(error_mode: &str) -> Arc<ObjectStore> {
        let storage_options = HashMap::from([(
            SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
            error_mode.to_string(),
        )]);
        Arc::new(ObjectStore::new(
            Arc::new(InMemory::new()),
            Url::parse("mem://").unwrap(),
            Some(1),
            None,
            false,
            false,
            2,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            Some(&storage_options),
        ))
    }

    #[tokio::test]
    async fn scheduler_inherits_storage_option_error_mode() {
        let object_store = scheduler_test_object_store_with_error_mode("fail_fast").await;
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(false),
        };

        let scheduler = ScanScheduler::new(object_store, config);
        assert_eq!(scheduler.error_mode, SchedulerErrorMode::FailFast);
    }

    #[rstest]
    #[case::standard(false, false)]
    #[case::lite(true, false)]
    #[case::public_object_store_constructor(false, true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn fail_fast_cancels_related_tasks_and_preserves_original_error(
        #[case] use_lite_scheduler: bool,
        #[case] is_public_object_store_constructor: bool,
    ) {
        let config = SchedulerConfig {
            io_buffer_size_bytes: 2,
            use_lite_scheduler: Some(use_lite_scheduler),
        };
        let object_store = if is_public_object_store_constructor {
            scheduler_test_object_store_from_public_constructor("fail_fast")
        } else {
            scheduler_test_object_store_with_error_mode("fail_fast").await
        };
        let scheduler = ScanScheduler::new(object_store, config);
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
        let object_store = Arc::new(ObjectStore::new(
            Arc::new(InMemory::new()),
            Url::parse("mem://").unwrap(),
            Some(1),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            Some(&storage_options),
        ));
        let scheduler = ScanScheduler::new(
            object_store,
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
        let scheduler = ScanScheduler::new(scheduler_test_object_store(), config);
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
        let scheduler = ScanScheduler::new(scheduler_test_object_store(), config);
        let state = controlled_failure_state(0);
        let stats = Arc::new(ReadLifecycleStats::default());
        let request = scheduler.submit_request_with_stats(
            state.reader,
            vec![0..1, 1..2],
            0,
            false,
            Some(stats.clone()),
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
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(InMemory::new()),
            Url::parse("mem://").unwrap(),
            Some(4096),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));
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

        fn size(&self) -> futures::future::BoxFuture<'_, object_store::Result<usize>> {
            Box::pin(async { Ok(1_000_000) })
        }

        fn get_range(
            &self,
            range: Range<usize>,
        ) -> futures::future::BoxFuture<'static, object_store::Result<Bytes>> {
            self.get_range_count.fetch_add(1, Ordering::Release);
            let num_bytes = range.end - range.start;
            Box::pin(async move { Ok(Bytes::from(vec![0u8; num_bytes])) })
        }

        fn get_all(&self) -> futures::future::BoxFuture<'_, object_store::Result<Bytes>> {
            Box::pin(async { Ok(Bytes::from(vec![0u8; 1_000_000])) })
        }
    }

    #[tokio::test]
    async fn test_io_parallelism_overrides_store() {
        let some_path = Path::parse("foo").unwrap();
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![0; 1000].into())
            .await
            .unwrap();

        let in_flight = Arc::new(AtomicU64::new(0));
        let max_in_flight = Arc::new(AtomicU64::new(0));
        let first_two_started = Arc::new(tokio::sync::Barrier::new(2));
        let mut obj_store = MockObjectStore::default();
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
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(obj_store),
            Url::parse("mem://").unwrap(),
            Some(10),
            None,
            false,
            false,
            8,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));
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
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![42u8; 64].into())
            .await
            .unwrap();

        let obj_store = Arc::new(ObjectStore::new(
            base_store,
            Url::parse("mem://").unwrap(),
            Some(10),
            None,
            false,
            false,
            u32::MAX as usize,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));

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
        let obj_store = Arc::new(ObjectStore::memory());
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
    async fn test_object_store_selects_scheduler() {
        // A memory:// store should use the standard scheduler when config is None
        let memory_store = Arc::new(ObjectStore::memory());
        assert!(!memory_store.prefers_lite_scheduler());
        let config = SchedulerConfig {
            io_buffer_size_bytes: 256 * 1024 * 1024,
            use_lite_scheduler: None,
        };
        let scheduler = ScanScheduler::new(memory_store.clone(), config);
        assert!(!scheduler.uses_lite_scheduler());

        // Explicit Some(true) overrides a memory:// store's preference
        let config = SchedulerConfig {
            io_buffer_size_bytes: 256 * 1024 * 1024,
            use_lite_scheduler: Some(true),
        };
        let scheduler = ScanScheduler::new(memory_store, config);
        assert!(scheduler.uses_lite_scheduler());

        // Only the built-in file provider declares io_uring, and it registers
        // its file+uring:// scheme on Linux alone.
        #[cfg(target_os = "linux")]
        {
            // A file+uring:// store should use the lite scheduler when config is None
            let (uring_store, _) = ObjectStore::from_uri("file+uring:///tmp").await.unwrap();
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
        let obj_store = Arc::new(ObjectStore::memory());
        obj_store
            .put(&some_path, vec![0; 100000].as_slice())
            .await
            .unwrap();

        // Only one request will be allowed in
        let config = SchedulerConfig {
            io_buffer_size_bytes: 1,
            use_lite_scheduler: None,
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
        let obj_store = Arc::new(ObjectStore::memory());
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
            Arc::new(ObjectStore::memory()),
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
        let base_store = Arc::new(InMemory::new());
        base_store
            .put(&some_path, vec![0u8; 1000].into())
            .await
            .unwrap();

        let bytes_dispatched = Arc::new(AtomicU64::from(0));
        let mut obj_store = MockObjectStore::default();
        let bytes_dispatched_copy = bytes_dispatched.clone();
        obj_store
            .expect_get_opts()
            .returning(move |location, options| {
                let range = options.range.as_ref().unwrap();
                let num_bytes = match range {
                    GetRange::Bounded(bounded) => bounded.end - bounded.start,
                    _ => panic!(),
                };
                bytes_dispatched_copy.fetch_add(num_bytes, Ordering::Release);
                let location = location.clone();
                let base_store = base_store.clone();
                async move { base_store.get_opts(&location, options).await }.boxed()
            });
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(obj_store),
            Url::parse("mem://").unwrap(),
            Some(500),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));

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

    // Against a 100-byte budget: submit fut1 (50 bytes, priority 0), drop it while
    // its read is still blocked in get_range, then submit fut2 (60 bytes, priority 1).
    // fut2's priority can't win the priority-bypass, so it needs 60 of the budget --
    // available only if fut1's dropped reservation was refunded. Returns whether fut2
    // completed within 2s (false = the reservation leaked and fut2 deadlocked).
    async fn run_caller_drop_scenario(use_lite_scheduler: bool) -> (bool, Duration) {
        let obj_store = Arc::new(ObjectStore::new(
            Arc::new(InMemory::new()),
            Url::parse("mem://").unwrap(),
            Some(4096),
            None,
            false,
            false,
            1,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            None,
        ));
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

        // Step 1: reserve 50 of the 100 budget bytes with a read we never consume.
        // Spawn it so we can cancel the caller-side future while it is still parked
        // waiting for the (blocked) read to finish.
        let fut1 = scheduler.submit_request(reader.clone(), vec![0..50], 0, false);
        let handle = tokio::spawn(async move {
            let _ = fut1.await;
        });

        // Wait until the read is genuinely in flight (blocked on the semaphore).
        // This guarantees the 50-byte reservation has been taken before we drop
        // the caller, closing the race between the I/O loop and the abort.
        while get_range_count.load(Ordering::Acquire) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(scheduler.reserved_bytes(), 50);

        // Step 2: drop the caller-side future while its `rx` is still pending.
        handle.abort();
        let _ = handle.await;

        // Step 3: let the in-flight read finish. The reservation should be refunded
        // now that the request is done, whether or not the caller is still around.
        semaphore.add_permits(1);
        // Give the read time to run to completion so the refund would already have
        // happened.
        tokio::time::sleep(Duration::from_millis(50)).await;
        wait_until("the dropped request is refunded", || {
            scheduler.reserved_bytes() == 0
        })
        .await;

        // Step 4: submit the follow-up. Add a permit up front so that, if it *is*
        // admitted, its own read can complete rather than block on the semaphore.
        semaphore.add_permits(1);
        let fut2 = scheduler.submit_request(reader, vec![100..160], 1, false);

        let start = std::time::Instant::now();
        let outcome = timeout(Duration::from_secs(2), fut2).await;
        let elapsed = start.elapsed();
        match outcome {
            Ok(res) => {
                assert_eq!(res.unwrap().iter().map(|b| b.len()).sum::<usize>(), 60);
                (true, elapsed)
            }
            Err(_) => (false, elapsed),
        }
    }

    /// Dropping a standard-scheduler request future while its read is in flight must
    /// still refund the backpressure reservation, so a later request that needs the
    /// budget does not deadlock.
    #[tokio::test(flavor = "multi_thread")]
    async fn standard_scheduler_refunds_reservation_on_caller_drop() {
        let (completed, elapsed) = run_caller_drop_scenario(false).await;
        assert!(
            completed,
            "standard scheduler deadlocked the follow-up request (elapsed {elapsed:?}); \
             the dropped request's reservation was not refunded"
        );
    }

    /// Same guarantee for the lite scheduler: dropping a request future mid-read
    /// releases its reservation via the `TaskHandle` drop path.
    #[tokio::test(flavor = "multi_thread")]
    async fn lite_scheduler_refunds_reservation_on_caller_drop() {
        let (completed, elapsed) = run_caller_drop_scenario(true).await;
        assert!(
            completed,
            "lite scheduler deadlocked the follow-up request (elapsed {elapsed:?}); \
             the dropped request's reservation was not refunded"
        );
    }
}
