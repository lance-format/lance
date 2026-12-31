// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Filtered reads under a session read memory budget: the read units a
//! scan's partitions share, and the streams that admit them before reading.

use std::collections::{BTreeSet, VecDeque};
use std::panic::AssertUnwindSafe;
use std::task::Context;

use futures::stream::FuturesUnordered;
use lance_core::utils::address::RowAddress;
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use super::opened_fragment::SharedPayloadReader;
use super::*;

pub(super) type FragmentUnit = (Arc<OpenedFragmentRead>, ReadUnit, Option<Arc<ProbeGuard>>);
pub(super) type FragmentUnitStream = BoxStream<'static, Result<FragmentUnit>>;
pub(super) type ReadyBatch = (MaterializedBlobBatch, Arc<UnitCredit>);
type ReadyTask = (Arc<UnitCredit>, MaterializedReadBatchesFut);
type UnitBatchStream = BoxStream<'static, Result<MaterializedReadBatchesFut>>;
type AdmittedUnitStream = (u64, Arc<UnitCredit>, UnitBatchStream);
type UnitReadOutput = (u64, Arc<UnitCredit>, Result<UnitBatchStream>);
type ScopedFragmentUnit = (Arc<OpenedFragmentRead>, ReadUnit, ScanBudget);
type ScopedFragmentUnitStream = BoxStream<'static, Result<ScopedFragmentUnit>>;

/// Tracks one admitted unit across setup, stream draining, active decode,
/// pending handoff, and queued ready batches until its last batch is popped
/// by a consumer or dropped on cancellation.
#[derive(Debug)]
pub(super) struct UnitCredit {
    live: Arc<AtomicUsize>,
    wakeup: Arc<Notify>,
}

impl UnitCredit {
    fn acquire(
        live: &Arc<AtomicUsize>,
        #[cfg(test)] peak_live: &Arc<AtomicUsize>,
        wakeup: &Arc<Notify>,
    ) -> Arc<Self> {
        let now = live.fetch_add(1, Ordering::AcqRel) + 1;
        #[cfg(test)]
        peak_live.fetch_max(now, Ordering::Relaxed);
        let _ = now;
        Arc::new(Self {
            live: live.clone(),
            wakeup: wakeup.clone(),
        })
    }
}

impl Drop for UnitCredit {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::AcqRel);
        self.wakeup.notify_one();
    }
}

/// The plan may keep its shared stream after all returned partitions are gone.
/// The last consumer closes and drains the queue even if the producer has
/// already finished, since queued batches own reservations and unit credits.
#[derive(Debug, Default)]
pub(super) struct MultipartConsumers {
    state: Mutex<ConsumerState>,
}

#[derive(Debug, Default)]
struct ConsumerState {
    active: usize,
    queue: Option<(
        async_channel::Receiver<Result<ReadyBatch>>,
        CancellationToken,
    )>,
}

impl MultipartConsumers {
    pub(super) fn subscribe(self: &Arc<Self>) -> MultipartConsumer {
        self.state.lock().unwrap().active += 1;
        MultipartConsumer(self.clone())
    }

    pub(super) fn attach(&self, shared: &SharedAdmittedTasks) {
        self.state.lock().unwrap().queue =
            Some((shared.ready_batches.clone(), shared.cancel.clone()));
    }
}

pub(super) struct MultipartConsumer(Arc<MultipartConsumers>);

impl Drop for MultipartConsumer {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.active -= 1;
        if state.active == 0
            && let Some((ready_batches, cancel)) = state.queue.take()
        {
            ready_batches.close();
            cancel.cancel();
            while ready_batches.try_recv().is_ok() {}
        }
    }
}

enum PoolItem {
    ReadyTask(ReadyTask),
    Stream(AdmittedUnitStream),
}

enum PendingStreamEvent {
    Batch {
        idx: usize,
        batch_fut: MaterializedReadBatchesFut,
    },
    Eof {
        idx: usize,
    },
    Error {
        idx: usize,
        err: Error,
    },
}

fn insert_pending_stream(
    pending_streams: &mut Vec<AdmittedUnitStream>,
    stream: AdmittedUnitStream,
) {
    let pos = pending_streams.partition_point(|(seq, _, _)| *seq <= stream.0);
    pending_streams.insert(pos, stream);
}

fn poll_pending_streams(
    pending_streams: &mut [AdmittedUnitStream],
    cursor: &mut usize,
    oldest_first: bool,
    cx: &mut Context<'_>,
) -> Poll<PendingStreamEvent> {
    let len = pending_streams.len();
    if len == 0 {
        return Poll::Pending;
    }
    let start = if oldest_first { 0 } else { *cursor % len };
    for offset in 0..len {
        let idx = (start + offset) % len;
        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pending_streams[idx].2.poll_next_unpin(cx)
        }));
        match res {
            Ok(Poll::Ready(Some(Ok(batch_fut)))) => {
                *cursor = (idx + 1) % len;
                return Poll::Ready(PendingStreamEvent::Batch { idx, batch_fut });
            }
            Ok(Poll::Ready(Some(Err(err)))) => {
                return Poll::Ready(PendingStreamEvent::Error { idx, err });
            }
            Ok(Poll::Ready(None)) => {
                return Poll::Ready(PendingStreamEvent::Eof { idx });
            }
            Ok(Poll::Pending) => {}
            Err(_) => {
                return Poll::Ready(PendingStreamEvent::Error {
                    idx,
                    err: Error::internal("polling budgeted unit stream panicked".to_string()),
                });
            }
        }
    }
    Poll::Pending
}

#[derive(Default)]
struct StreamPoolState {
    ready_tasks: VecDeque<ReadyTask>,
    streams: VecDeque<AdmittedUnitStream>,
    /// Number of admitted unit streams currently outside `self.streams`
    /// (held by a decode worker during its non-blocking `now_or_never` poll,
    /// queued in `pending_tx -> pending_rx`, or polled by `produce` in
    /// `pending_streams`).
    in_flight: usize,
    producer_exhausted: bool,
    closed: bool,
}

/// Concurrent pool of admitted unit batch streams and ready decode tasks
/// shared by all decode workers.
///
/// For non-Blob-v2 scans, workers pop a stream, perform a non-blocking
/// `now_or_never()` poll across cores (immediately returning the stream before
/// awaiting decode on ready batches), and hand off any `Poll::Pending` stream
/// to the producer so workers never park behind an unpolled higher-priority
/// stream when `io_buffer_size` is constrained and admitted units exceed `P`.
/// For Blob v2 materialization scans, the producer polls streams sequentially
/// in FIFO ticket order and enqueues ready tasks so paired payload and
/// materialization tickets never invert or starve behind `P` workers.
struct AdmittedStreamPool {
    state: Mutex<StreamPoolState>,
    worker_notify: Notify,
    producer_notify: Notify,
}

impl AdmittedStreamPool {
    fn new() -> Self {
        Self {
            state: Mutex::new(StreamPoolState::default()),
            worker_notify: Notify::new(),
            producer_notify: Notify::new(),
        }
    }

    fn maybe_close(state: &mut StreamPoolState) -> bool {
        if !state.closed
            && state.producer_exhausted
            && state.ready_tasks.is_empty()
            && state.streams.is_empty()
            && state.in_flight == 0
        {
            state.closed = true;
            true
        } else {
            false
        }
    }

    fn push_stream(&self, stream: AdmittedUnitStream) {
        self.state.lock().unwrap().streams.push_back(stream);
        self.worker_notify.notify_one();
    }

    fn register_external_stream(&self) {
        self.state.lock().unwrap().in_flight += 1;
    }

    fn push_ready_task(&self, task: ReadyTask) {
        self.state.lock().unwrap().ready_tasks.push_back(task);
        self.worker_notify.notify_one();
    }

    fn resolve_pending_batch(&self, task: ReadyTask, stream: AdmittedUnitStream) {
        let mut state = self.state.lock().unwrap();
        state.in_flight -= 1;
        state.ready_tasks.push_back(task);
        state.streams.push_back(stream);
        drop(state);
        self.worker_notify.notify_one();
        self.worker_notify.notify_one();
    }

    fn return_stream(&self, stream: AdmittedUnitStream) {
        let mut state = self.state.lock().unwrap();
        state.in_flight -= 1;
        state.streams.push_back(stream);
        drop(state);
        self.worker_notify.notify_one();
    }

    fn finish_stream(&self) {
        let mut state = self.state.lock().unwrap();
        state.in_flight -= 1;
        let closed = Self::maybe_close(&mut state);
        drop(state);
        if closed {
            self.worker_notify.notify_waiters();
            self.producer_notify.notify_one();
        }
    }

    fn mark_producer_exhausted(&self) {
        let mut state = self.state.lock().unwrap();
        state.producer_exhausted = true;
        let closed = Self::maybe_close(&mut state);
        drop(state);
        if closed {
            self.worker_notify.notify_waiters();
            self.producer_notify.notify_one();
        }
    }

    fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }

    fn ready_tasks_len(&self) -> usize {
        self.state.lock().unwrap().ready_tasks.len()
    }

    fn try_pop(&self, oldest_first: bool) -> Option<Option<PoolItem>> {
        let mut state = self.state.lock().unwrap();
        if let Some(task) = state.ready_tasks.pop_front() {
            let closed = Self::maybe_close(&mut state);
            drop(state);
            self.producer_notify.notify_one();
            if closed {
                self.worker_notify.notify_waiters();
            }
            return Some(Some(PoolItem::ReadyTask(task)));
        }
        if !state.streams.is_empty() {
            let item = if oldest_first {
                let min_idx = state
                    .streams
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (seq, _, _))| *seq)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                state.streams.remove(min_idx)
            } else {
                state.streams.pop_front()
            };
            if let Some(stream) = item {
                state.in_flight += 1;
                return Some(Some(PoolItem::Stream(stream)));
            }
        }
        if state.closed {
            return Some(None);
        }
        None
    }

    async fn pop(&self, oldest_first: bool) -> Option<PoolItem> {
        loop {
            if let Some(result) = self.try_pop(oldest_first) {
                return result;
            }
            let notified = self.worker_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.try_pop(oldest_first) {
                return result;
            }
            notified.await;
        }
    }
}

/// Producer-driven admitted decode and ready-batch pool shared by all
/// partitions of a budgeted multi-partition read.
///
/// Decodes run independently in spawned tasks so a paused or suspended
/// partition holds zero decode futures, zero `UnitReservation` / `Reservation`
/// bytes, zero `GateProbe`s, and zero Blob v2 payload tickets. Partitions poll
/// cloned receivers via `Stream::poll_next` (broadcast wakeups) so a suspended
/// receiver never swallows wakeups needed by active siblings.
pub(super) struct SharedAdmittedTasks {
    ready_batches: async_channel::Receiver<Result<ReadyBatch>>,
    completed_batches: Arc<AtomicUsize>,
    ramp_target: usize,
    wakeup: Arc<Notify>,
    /// Shared with every partition's stream, which may outlive the plan.
    producer: Arc<SpawnedTask<()>>,
    cancel: CancellationToken,
    #[cfg(test)]
    peak_live_units: Arc<AtomicUsize>,
}

impl SharedAdmittedTasks {
    #[allow(clippy::too_many_arguments)]
    fn new(
        units: FragmentUnitStream,
        readahead: usize,
        explicit_fragment_readahead: bool,
        partitions: usize,
        has_blob_v2: bool,
        scan_budget: ScanBudget,
        read_budget: Option<Arc<lance_io::read_budget::ReadMemoryBudget>>,
        shared_decode_metrics: Option<SharedDecodeMetrics>,
        #[cfg(test)] decode_probe: Option<Arc<row_stream::DecodeProbe>>,
    ) -> Self {
        let unit_readahead_cap = if explicit_fragment_readahead {
            readahead.max(1)
        } else {
            // Under small memory budgets, `fragment_readahead_for_budget` scales
            // by 16 MiB fragments (e.g. 2 at 64-128 MiB), whereas
            // `ReadMemoryBudget` splits reads into `limit / 16` units (~14
            // concurrent units fit inside the 7/8 read-ahead cap). Keep the
            // unit-credit cap wide enough for `ReadMemoryBudget` itself to fill
            // its admitted concurrency while respecting explicit caller overrides.
            readahead.max(partitions).max(16)
        };
        let decode_concurrency = partitions.max(1);
        let initial_units = partitions.min(unit_readahead_cap).max(1);
        let ramp_target = unit_readahead_cap.saturating_sub(initial_units);
        let ready_cap = partitions.clamp(4, 32);
        let (ready_tx, ready_rx) = async_channel::bounded(ready_cap);
        let (pending_tx, mut pending_rx) = mpsc::unbounded_channel::<AdmittedUnitStream>();
        let stream_pool = Arc::new(AdmittedStreamPool::new());
        let cancel = CancellationToken::new();
        let producer_live = Arc::new(AtomicUsize::new(0));
        let completed_batches = Arc::new(AtomicUsize::new(0));
        let wakeup = Arc::new(Notify::new());
        #[cfg(test)]
        let peak_live_units = Arc::new(AtomicUsize::new(0));

        let shared_payload_reader = SharedPayloadReader::new(scan_budget.payload_reader());
        let mut units =
            FilteredReadStream::split_multipart_units(units, scan_budget, read_budget.clone());
        let producer_completed = completed_batches.clone();
        let producer_wakeup = wakeup.clone();
        let worker_cancel = cancel.clone();
        #[cfg(test)]
        let producer_peak_live = peak_live_units.clone();

        let produce = capture_compute_concurrency(async move {
            let mut decode_workers = Vec::with_capacity(decode_concurrency);
            for _ in 0..decode_concurrency {
                let pool = stream_pool.clone();
                let tx = ready_tx.clone();
                let pending_tx = pending_tx.clone();
                let cancel = worker_cancel.clone();
                let worker_budget = read_budget.clone();
                let decode_metrics = shared_decode_metrics.clone();
                #[cfg(test)]
                let probe = decode_probe.clone();
                let worker = SpawnedTask::spawn(lance_core::cache::with_current_admission(
                    capture_compute_concurrency(
                        async move {
                            loop {
                                let oldest_first = worker_budget
                                    .as_ref()
                                    .is_some_and(|b| b.waiting_readers() > 0);
                                let Some(item) = pool.pop(oldest_first).await else {
                                    return;
                                };
                                let (credit, batch_fut) = match item {
                                    PoolItem::ReadyTask(task) => task,
                                    PoolItem::Stream((unit_seq, credit, mut stream)) => {
                                        let next_item =
                                            std::panic::catch_unwind(AssertUnwindSafe(|| {
                                                stream.next().now_or_never()
                                            }));
                                        match next_item {
                                            Ok(Some(Some(Ok(batch_fut)))) => {
                                                let credit_for_decode = credit.clone();
                                                pool.return_stream((unit_seq, credit, stream));
                                                (credit_for_decode, batch_fut)
                                            }
                                            Ok(Some(Some(Err(err)))) => {
                                                drop(stream);
                                                drop(credit);
                                                pool.finish_stream();
                                                let _ = tx.send(Err(err)).await;
                                                cancel.cancel();
                                                return;
                                            }
                                            Ok(Some(None)) => {
                                                drop(stream);
                                                drop(credit);
                                                pool.finish_stream();
                                                continue;
                                            }
                                            Ok(None) => {
                                                if pending_tx
                                                    .send((unit_seq, credit, stream))
                                                    .is_err()
                                                {
                                                    pool.finish_stream();
                                                    return;
                                                }
                                                continue;
                                            }
                                            Err(_) => {
                                                drop(stream);
                                                drop(credit);
                                                pool.finish_stream();
                                                let _ = tx
                                                    .send(Err(Error::internal(
                                                        "polling budgeted unit stream panicked"
                                                            .to_string(),
                                                    )))
                                                    .await;
                                                cancel.cancel();
                                                return;
                                            }
                                        }
                                    }
                                };
                                #[cfg(test)]
                                let batch_fut = match &probe {
                                    Some(probe) => probe.clone().observe(batch_fut),
                                    None => batch_fut,
                                };
                                let res = {
                                    let _decode_timer =
                                        decode_metrics.as_ref().map(SharedDecodeMetrics::timer);
                                    AssertUnwindSafe(batch_fut)
                                        .catch_unwind()
                                        .await
                                        .unwrap_or_else(|_| {
                                            Err(Error::internal(
                                                "decoding budgeted batch panicked".to_string(),
                                            ))
                                        })
                                };
                                match res {
                                    Ok(batches) => {
                                        for batch in batches {
                                            if batch.batch().num_rows() > 0
                                                && tx
                                                    .send(Ok((batch, credit.clone())))
                                                    .await
                                                    .is_err()
                                            {
                                                cancel.cancel();
                                                return;
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        let _ = tx.send(Err(err)).await;
                                        cancel.cancel();
                                        return;
                                    }
                                }
                            }
                        }
                        .in_current_span(),
                    ),
                ));
                decode_workers.push(worker);
            }
            drop(pending_tx);

            let mut units_exhausted = false;
            let mut marked_exhausted = false;
            let mut pending_rx_closed = has_blob_v2;
            let mut next_unit_seq = 0u64;
            let mut pending_reads: FuturesUnordered<SpawnedTask<UnitReadOutput>> =
                FuturesUnordered::new();
            let mut pending_streams: Vec<AdmittedUnitStream> = Vec::new();
            let mut pending_streams_cursor = 0usize;

            loop {
                if units_exhausted && pending_reads.is_empty() && !marked_exhausted {
                    marked_exhausted = true;
                    stream_pool.mark_producer_exhausted();
                }
                if marked_exhausted && stream_pool.is_closed() {
                    for worker in decode_workers {
                        if let Err(join_err) = worker.await {
                            let _ = ready_tx
                                .send(Err(Error::internal(format!(
                                    "decoding budgeted batch panicked: {join_err}"
                                ))))
                                .await;
                            return;
                        }
                    }
                    return;
                }

                while !pending_rx_closed {
                    match pending_rx.try_recv() {
                        Ok(stream) => insert_pending_stream(&mut pending_streams, stream),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            pending_rx_closed = true;
                        }
                    }
                }

                let current_unit_cap = || {
                    initial_units
                        .saturating_add(producer_completed.load(Ordering::Acquire))
                        .min(unit_readahead_cap)
                };
                let can_pull_unit =
                    !units_exhausted && producer_live.load(Ordering::Acquire) < current_unit_cap();
                let waiting_for_unit_slot = !units_exhausted && !can_pull_unit;

                let ready_tasks_full =
                    has_blob_v2 && stream_pool.ready_tasks_len() >= decode_concurrency;
                let can_poll_pending = !pending_streams.is_empty() && !ready_tasks_full;
                let waiting_for_task_slot = !pending_streams.is_empty() && ready_tasks_full;
                let waiting_for_pool = marked_exhausted || waiting_for_task_slot;

                let wakeup_fut = producer_wakeup.notified();
                tokio::pin!(wakeup_fut);
                if waiting_for_unit_slot {
                    wakeup_fut.as_mut().enable();
                    if producer_live.load(Ordering::Acquire) < current_unit_cap() {
                        continue;
                    }
                }

                let pool_fut = stream_pool.producer_notify.notified();
                tokio::pin!(pool_fut);
                if waiting_for_pool {
                    pool_fut.as_mut().enable();
                    if (marked_exhausted && stream_pool.is_closed())
                        || (waiting_for_task_slot
                            && stream_pool.ready_tasks_len() < decode_concurrency)
                    {
                        continue;
                    }
                }

                let oldest_first = read_budget
                    .as_ref()
                    .is_some_and(|b| b.waiting_readers() > 0);

                tokio::select! {
                    maybe_pending = pending_rx.recv(), if !pending_rx_closed => {
                        match maybe_pending {
                            Some(stream) => insert_pending_stream(&mut pending_streams, stream),
                            None => pending_rx_closed = true,
                        }
                    }
                    stream_event = futures::future::poll_fn(|cx| {
                        poll_pending_streams(
                            &mut pending_streams,
                            &mut pending_streams_cursor,
                            oldest_first,
                            cx,
                        )
                    }), if can_poll_pending => {
                        match stream_event {
                            PendingStreamEvent::Batch { idx, batch_fut } => {
                                if has_blob_v2 {
                                    let credit = pending_streams[idx].1.clone();
                                    stream_pool.push_ready_task((credit, batch_fut));
                                } else {
                                    let (unit_seq, credit, stream) = pending_streams.remove(idx);
                                    if idx < pending_streams_cursor {
                                        pending_streams_cursor -= 1;
                                    }
                                    stream_pool.resolve_pending_batch(
                                        (credit.clone(), batch_fut),
                                        (unit_seq, credit, stream),
                                    );
                                }
                            }
                            PendingStreamEvent::Eof { idx } => {
                                let (_unit_seq, credit, stream) = pending_streams.remove(idx);
                                if idx < pending_streams_cursor {
                                    pending_streams_cursor -= 1;
                                }
                                drop(stream);
                                drop(credit);
                                stream_pool.finish_stream();
                            }
                            PendingStreamEvent::Error { idx, err } => {
                                let (_unit_seq, credit, stream) = pending_streams.remove(idx);
                                drop(stream);
                                drop(credit);
                                stream_pool.finish_stream();
                                let _ = ready_tx.send(Err(err)).await;
                                worker_cancel.cancel();
                                return;
                            }
                        }
                    }
                    Some(read_res) = pending_reads.next(), if !pending_reads.is_empty() => {
                        match read_res {
                            Ok((unit_seq, credit, Ok(stream))) => {
                                if has_blob_v2 {
                                    stream_pool.register_external_stream();
                                    insert_pending_stream(
                                        &mut pending_streams,
                                        (unit_seq, credit, stream),
                                    );
                                } else {
                                    stream_pool.push_stream((unit_seq, credit, stream));
                                }
                            }
                            Ok((_unit_seq, _credit, Err(err))) => {
                                let _ = ready_tx.send(Err(err)).await;
                                worker_cancel.cancel();
                                return;
                            }
                            Err(join_err) => {
                                let _ = ready_tx
                                    .send(Err(Error::internal(format!(
                                        "reading budgeted unit panicked: {join_err}"
                                    ))))
                                    .await;
                                worker_cancel.cancel();
                                return;
                            }
                        }
                    }
                    maybe_unit = AssertUnwindSafe(units.next()).catch_unwind(), if can_pull_unit => {
                        match maybe_unit {
                            Ok(Some(Ok((fragment, unit, unit_scan)))) => {
                                let unit_seq = next_unit_seq;
                                next_unit_seq += 1;
                                let credit = UnitCredit::acquire(
                                    &producer_live,
                                    #[cfg(test)]
                                    &producer_peak_live,
                                    &producer_wakeup,
                                );
                                let admission = unit_scan.admission();
                                let read_task = FilteredReadStream::read_budgeted_unit_with_credit(
                                    admission,
                                    (fragment, unit),
                                    unit_seq,
                                    credit,
                                    shared_payload_reader.clone(),
                                );
                                pending_reads.push(read_task);
                            }
                            Ok(Some(Err(err))) => {
                                let _ = ready_tx.send(Err(err)).await;
                                worker_cancel.cancel();
                                return;
                            }
                            Ok(None) => {
                                units_exhausted = true;
                            }
                            Err(_) => {
                                let _ = ready_tx
                                    .send(Err(Error::internal(
                                        "producing read units panicked".to_string(),
                                    )))
                                    .await;
                                worker_cancel.cancel();
                                return;
                            }
                        }
                    }
                    () = &mut wakeup_fut, if waiting_for_unit_slot => {}
                    () = &mut pool_fut, if waiting_for_pool => {}
                }
            }
        });
        let producer_cancel = cancel.clone();
        let producer = SpawnedTask::spawn(lance_core::cache::with_current_admission(async move {
            tokio::select! {
                biased;
                _ = producer_cancel.cancelled() => {},
                () = produce => {},
            }
        }));
        Self {
            ready_batches: ready_rx,
            completed_batches,
            ramp_target,
            wakeup,
            producer: Arc::new(producer),
            cancel,
            #[cfg(test)]
            peak_live_units,
        }
    }

    #[cfg(test)]
    pub(super) fn peak_live_units(&self) -> usize {
        self.peak_live_units.load(Ordering::Relaxed)
    }
}

impl FilteredReadStream {
    /// The read's tasks under a read memory limit. With several partitions, the
    /// partitions pull completed batches from the returned
    /// [`SharedAdmittedTasks`] instead and the task stream is empty.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn budgeted_streams(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        explicit_fragment_readahead: bool,
        threading_mode: FilteredReadThreadingMode,
        scan_budget: ScanBudget,
        plan_metrics: Option<&ExecutionPlanMetricsSet>,
        storage: &Storage,
        #[cfg(test)] decode_probe: Option<Arc<row_stream::DecodeProbe>>,
        adaptive: Option<Arc<AdaptiveReadaheadState>>,
    ) -> (
        BoxStream<'static, Result<MaterializedReadBatchesFut>>,
        Option<SharedAdmittedTasks>,
    ) {
        if scan_budget.is_whole_read()
            && !scoped_fragments
                .iter()
                .any(|fragment| fragment.physical_selection.is_some())
        {
            let tasks =
                Self::budgeted_whole_read_stream(opener, scoped_fragments, readahead, scan_budget);
            return (tasks, None);
        }
        let has_blob_v2 = scoped_fragments
            .iter()
            .any(|fragment| fragment.schemas.materialize_blob_v2_binary);
        let read_budget = opener.dataset.session.read_budget().cloned();
        let (unordered, open_readahead) = match threading_mode {
            FilteredReadThreadingMode::MultiplePartitions(partitions) => {
                let open_window = if explicit_fragment_readahead {
                    readahead
                } else {
                    readahead.max(partitions.min(16))
                };
                (true, open_window)
            }
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => (false, readahead),
        };
        let units = Self::budgeted_unit_stream(
            opener,
            scoped_fragments,
            open_readahead,
            scan_budget.clone(),
            unordered,
            adaptive,
        );
        match threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => (
                Self::budgeted_task_stream(units, readahead, scan_budget),
                None,
            ),
            FilteredReadThreadingMode::MultiplePartitions(partitions) => {
                let shared_decode_metrics =
                    plan_metrics.map(|m| SharedDecodeMetrics::new(m, 0, storage));
                let shared = SharedAdmittedTasks::new(
                    units,
                    readahead,
                    explicit_fragment_readahead,
                    partitions,
                    has_blob_v2,
                    scan_budget,
                    read_budget,
                    shared_decode_metrics,
                    #[cfg(test)]
                    decode_probe,
                );
                (futures::stream::empty().boxed(), Some(shared))
            }
        }
    }

    /// Opens the fragments and splits each one's ranges into units of about
    /// one of `scan`'s units of memory.
    fn budgeted_unit_stream(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        scan: ScanBudget,
        unordered: bool,
        adaptive: Option<Arc<AdaptiveReadaheadState>>,
    ) -> FragmentUnitStream {
        if let Some(state) = adaptive {
            return AdaptiveFlattenBuffered::new(
                futures::stream::iter(scoped_fragments.into_iter().enumerate()),
                move |(idx, scoped_fragment)| {
                    let scan = scan.clone();
                    let opener = opener.clone();
                    SpawnedTask::spawn(lance_core::cache::with_current_admission(
                        capture_compute_concurrency(
                            async move {
                                let Some((fragment, probe_guard)) =
                                    opener.open_adaptive(scoped_fragment, idx == 0).await?
                                else {
                                    return Ok::<_, Error>(futures::stream::empty().boxed());
                                };
                                fragment
                                    .adaptive_probe_and_tail_units(scan, probe_guard)
                                    .await
                            }
                            .in_current_span(),
                        ),
                    ))
                    .map(|thread_result| {
                        thread_result.unwrap_or_else(|e| {
                            Err(Error::internal(format!("opening fragment panicked: {e}")))
                        })
                    })
                },
                state,
            )
            .boxed();
        }
        let open_tasks = futures::stream::iter(scoped_fragments).map(move |scoped_fragment| {
            let scan = scan.clone();
            let opener = opener.clone();
            SpawnedTask::spawn(lance_core::cache::with_current_admission(
                capture_compute_concurrency(
                    async move {
                        let Some(fragment) = opener.open(scoped_fragment).await? else {
                            return Ok::<_, Error>(futures::stream::empty().boxed());
                        };
                        fragment.all_units(scan).await
                    }
                    .in_current_span(),
                ),
            ))
            .map(|thread_result| {
                thread_result.unwrap_or_else(|e| {
                    Err(Error::internal(format!("opening fragment panicked: {e}")))
                })
            })
        });
        if unordered {
            open_tasks
                .buffer_unordered(readahead.max(1))
                .try_flatten()
                .boxed()
        } else {
            open_tasks.buffered(readahead.max(1)).try_flatten().boxed()
        }
    }

    /// Reads a unit once the budget admits it, in its own task so units are
    /// set up in parallel.
    fn read_budgeted_unit(
        admission: UnitAdmission,
        unit: Result<FragmentUnit>,
    ) -> impl Future<Output = Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>>> {
        let read = async move {
            let (fragment, mut unit, probe_guard) = unit?;
            if fragment.reached_soft_limit() {
                return Ok::<_, Error>(futures::stream::empty().boxed());
            }
            let unit_reservation = admission.reserve_unit(&mut unit).await;
            // The limit may have been reached while the unit waited.
            if fragment.reached_soft_limit() {
                return Ok(futures::stream::empty().boxed());
            }
            match fragment
                .read_ranges_with_probe(unit.ranges, Some(unit_reservation), probe_guard.clone())
                .await
            {
                Ok(stream) => Ok(stream),
                Err(err) => {
                    if let Some(guard) = &probe_guard {
                        guard.mark_error();
                    }
                    Err(err)
                }
            }
        };
        SpawnedTask::spawn(lance_core::cache::with_current_admission(
            capture_compute_concurrency(read.in_current_span()),
        ))
        .map(|thread_result| thread_result.unwrap())
    }

    /// Reads a unit for `SharedAdmittedTasks` with a tracked [`UnitCredit`]
    /// and a scan-wide Blob v2 payload reader.
    fn read_budgeted_unit_with_credit(
        admission: UnitAdmission,
        unit: (Arc<OpenedFragmentRead>, ReadUnit),
        unit_seq: u64,
        credit: Arc<UnitCredit>,
        payload_reader: SharedPayloadReader,
    ) -> SpawnedTask<UnitReadOutput> {
        let read = async move {
            let (fragment, mut unit) = unit;
            let res = AssertUnwindSafe(async {
                if fragment.reached_soft_limit() {
                    return Ok::<_, Error>(futures::stream::empty().boxed());
                }
                let unit_reservation = admission.reserve_unit(&mut unit).await;
                // The limit may have been reached while the unit waited.
                if fragment.reached_soft_limit() {
                    return Ok(futures::stream::empty().boxed());
                }
                fragment
                    .read_ranges_with_payload_reader(
                        unit.ranges,
                        Some(unit_reservation),
                        Some(payload_reader),
                    )
                    .await
            })
            .catch_unwind()
            .await
            .unwrap_or_else(|_| {
                Err(Error::internal(
                    "reading budgeted unit panicked".to_string(),
                ))
            });
            (unit_seq, credit, res)
        };
        SpawnedTask::spawn(lance_core::cache::with_current_admission(
            capture_compute_concurrency(read.in_current_span()),
        ))
    }

    /// Reads the units with up to `readahead` of them admitted ahead, taking
    /// admissions in the order the scan consumes the units.
    fn budgeted_task_stream(
        units: FragmentUnitStream,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        Self::split_units(units, scan_budget.clone())
            .map(move |unit| Self::read_budgeted_unit(scan_budget.admission(), unit))
            .buffered(readahead)
            .try_flatten()
            .boxed()
    }

    /// A reader's units split again in its order; see [`UnitSplitter`].
    fn split_units(units: FragmentUnitStream, scan: ScanBudget) -> FragmentUnitStream {
        units
            .map_ok(move |(fragment, unit, probe_guard)| {
                let scan = scan.clone();
                let splitter = fragment.unit_splitter(unit);
                futures::stream::try_unfold(
                    (splitter, probe_guard),
                    move |(mut splitter, probe_guard)| {
                        let fragment = fragment.clone();
                        let scan = scan.clone();
                        async move {
                            match fragment.next_unit(&mut splitter, &scan).await {
                                Ok(Some(unit)) => {
                                    let unit_guard = probe_guard.clone();
                                    Ok(Some((
                                        (fragment, unit, unit_guard),
                                        (splitter, probe_guard),
                                    )))
                                }
                                Ok(None) => Ok(None),
                                Err(err) => {
                                    if let Some(guard) = &probe_guard {
                                        guard.mark_error();
                                    }
                                    Err(err)
                                }
                            }
                        }
                    },
                )
            })
            .try_flatten()
            .boxed()
    }

    /// Splits units for [`SharedAdmittedTasks`]. Under ample memory headroom
    /// (small unknown-width units whose cumulative 16× worst-case expansion
    /// stays within half the budget and with zero waiting readers), grants
    /// sibling start gates sharing `DecodedRatio` so fragments 1..N overlap
    /// S3 range GETs immediately instead of stalling a full RTT on fragment 0's
    /// first decoded batch. Under tight memory or large unknown-width units,
    /// routes all units through the single `scan` gate (zero sibling overdraft).
    fn split_multipart_units(
        units: FragmentUnitStream,
        scan: ScanBudget,
        read_budget: Option<Arc<lance_io::read_budget::ReadMemoryBudget>>,
    ) -> ScopedFragmentUnitStream {
        const WHOLE_PROBE_HEADROOM: f64 = 16.0;
        let mut unmeasured_headroom = 0u64;
        let mut used_primary_probe = false;
        units
            .map_ok(move |(fragment, unit, _probe_guard)| {
                let unit_scan = if unit.estimate.unknown_bytes > 0
                    && !scan.is_measured()
                    && !scan.should_cut_probe(unit.estimate, unit.rows())
                {
                    let worst_case = (scan.memory(unit.estimate, unit.rows())
                        * WHOLE_PROBE_HEADROOM)
                        .ceil() as u64;
                    let max_unmeasured = scan.unit_bytes().saturating_mul(8);
                    let budget_ample = read_budget.as_ref().is_none_or(|b| {
                        b.waiting_readers() == 0
                            && b.reserved_bytes()
                                .saturating_add(unmeasured_headroom)
                                .saturating_add(worst_case)
                                <= b.limit() / 2
                    });
                    if budget_ample
                        && unmeasured_headroom.saturating_add(worst_case) <= max_unmeasured
                    {
                        unmeasured_headroom = unmeasured_headroom.saturating_add(worst_case);
                        if used_primary_probe {
                            scan.sibling()
                        } else {
                            used_primary_probe = true;
                            scan.clone()
                        }
                    } else {
                        scan.clone()
                    }
                } else {
                    scan.clone()
                };
                let splitter = fragment.unit_splitter(unit);
                futures::stream::try_unfold(splitter, move |mut splitter| {
                    let fragment = fragment.clone();
                    let unit_scan = unit_scan.clone();
                    async move {
                        let unit = fragment.next_unit(&mut splitter, &unit_scan).await?;
                        Ok(unit.map(|unit| ((fragment, unit, unit_scan), splitter)))
                    }
                })
            })
            .try_flatten()
            .boxed()
    }

    /// One partition's output stream from [`SharedAdmittedTasks`].
    ///
    /// Uses a pinned cloned `Receiver` polled via `Stream::poll_next`
    /// (broadcast wakeups) and drops each batch's reservation synchronously
    /// via `into_batch()` before yielding, so a paused or suspended partition
    /// holds zero reservations and never starves active siblings.
    pub(super) fn partition_batch_stream(
        shared: &SharedAdmittedTasks,
        partition_metrics: Arc<FilteredReadPartitionMetrics>,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        scan_scheduler: Arc<ScanScheduler>,
    ) -> BoxStream<'static, DataFusionResult<RecordBatch>> {
        let ready = Box::pin(shared.ready_batches.clone());
        let completed_batches = shared.completed_batches.clone();
        let ramp_target = shared.ramp_target;
        let wakeup = shared.wakeup.clone();
        let producer = shared.producer.clone();
        let global_metrics_final = global_metrics.clone();
        let scan_scheduler_final = scan_scheduler.clone();
        let partition_metrics_final = partition_metrics.clone();
        futures::stream::try_unfold(
            (ready, completed_batches, wakeup, producer),
            move |(mut ready, completed_batches, wakeup, producer)| {
                let partition_metrics = partition_metrics.clone();
                let global_metrics = global_metrics.clone();
                let scan_scheduler = scan_scheduler.clone();
                async move {
                    let _timer = partition_metrics.baseline_metrics.elapsed_compute().timer();
                    let maybe_batch = {
                        let _timer = partition_metrics.task_wait_timer();
                        ready.next().await
                    };
                    if let Some(batch_res) = maybe_batch {
                        let (batch, credit) = batch_res?;
                        if ramp_target > 0
                            && completed_batches.load(Ordering::Relaxed) < ramp_target
                        {
                            completed_batches.fetch_add(1, Ordering::AcqRel);
                            wakeup.notify_one();
                        }
                        let record_batch = batch.into_batch();
                        drop(credit);
                        partition_metrics
                            .baseline_metrics
                            .record_output(record_batch.num_rows());
                        global_metrics.io_metrics.record(&scan_scheduler);
                        Ok::<_, lance_core::Error>(Some((
                            record_batch,
                            (ready, completed_batches, wakeup, producer),
                        )))
                    } else {
                        global_metrics.io_metrics.record(&scan_scheduler);
                        partition_metrics.baseline_metrics.done();
                        Ok(None)
                    }
                }
                .instrument(tracing::debug_span!("filtered_read_task"))
            },
        )
        .finally(move || {
            global_metrics_final
                .io_metrics
                .record(&scan_scheduler_final);
            partition_metrics_final.baseline_metrics.done();
        })
        .map_err(|e: lance_core::Error| DataFusionError::External(e.into()))
        .boxed()
    }

    /// Reads the fragments under one reservation for the whole read, taken
    /// before any of their pages are requested.
    fn budgeted_whole_read_stream(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let admission = scan_budget.admission();
        futures::stream::once(async move {
            let fragments: Vec<Arc<OpenedFragmentRead>> = futures::stream::iter(scoped_fragments)
                .map(|scoped_fragment| opener.open(scoped_fragment))
                .buffered(readahead)
                .try_filter_map(|opened| futures::future::ready(Ok(opened)))
                .try_collect()
                .await?;
            if fragments.is_empty() {
                return Ok::<_, Error>(futures::stream::iter(Vec::new()).flatten());
            }
            let (mut rows, mut estimate) = (0, ReadEstimates::default());
            for fragment in &fragments {
                let (fragment_rows, fragment_estimate) =
                    fragment.estimate_all(&scan_budget).await?;
                rows += fragment_rows;
                estimate = estimate.try_add(fragment_estimate)?;
            }
            let unit_reservation = admission.reserve(rows, estimate).await;
            let reads = futures::future::try_join_all(
                fragments
                    .iter()
                    .map(|fragment| fragment.read_all(Some(unit_reservation.clone()))),
            )
            .await?;
            Ok::<_, Error>(futures::stream::iter(reads).flatten())
        })
        .try_flatten()
        .boxed()
    }
    /// Reads already-opened fragments under one reservation taken from
    /// `admission` (carrying an optional parent `probe`), before any of their
    /// pages are requested.
    pub(super) fn budgeted_prepared_whole_read_stream(
        fragments: Vec<Arc<OpenedFragmentRead>>,
        rows: u64,
        estimate: ReadEstimates,
        admission: UnitAdmission,
        probe: Option<GateProbe>,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        futures::stream::once(async move {
            if fragments.is_empty() {
                drop(probe);
                return Ok::<_, Error>(futures::stream::iter(Vec::new()).flatten());
            }
            let unit_reservation = admission.reserve_with_probe(rows, estimate, probe).await;
            let reads = futures::future::try_join_all(
                fragments
                    .iter()
                    .map(|fragment| fragment.read_all(Some(unit_reservation.clone()))),
            )
            .await?;
            Ok::<_, Error>(futures::stream::iter(reads).flatten())
        })
        .try_flatten()
        .boxed()
    }
}

/// An input batch whose physical read ranges, opened fragments, and memory
/// estimate have already been resolved and verified against the budget's unit
/// target before taking an admission ticket.
pub(super) struct PreparedRowBatch {
    pub(super) batch: RecordBatch,
    /// Exact (for oversized carried batches) or upper-bound count of live rows
    /// remaining in the original un-sliced input batch that owns `batch`'s
    /// backing buffers. Used to distinguish collectively retained slices of an
    /// all-live wide carried or shared-ByteView batch from truly sparse
    /// dead-parent survivors even under `batch_size = 1`.
    pub(super) source_input_rows: usize,
    pub(super) output_schema: SchemaRef,
    pub(super) fragments: Vec<Arc<OpenedFragmentRead>>,
    pub(super) rows: u64,
    pub(super) estimate: ReadEstimates,
    pub(super) max_multiplicity: u64,
    pub(super) probe: Option<GateProbe>,
    #[cfg(test)]
    pub(super) decode_probe: Option<Arc<row_stream::DecodeProbe>>,
}

struct PreparedBatchRead {
    output_schema: SchemaRef,
    fragments: Vec<Arc<OpenedFragmentRead>>,
    rows: u64,
    estimate: ReadEstimates,
    max_multiplicity: u64,
    #[cfg(test)]
    decode_probe: Option<Arc<row_stream::DecodeProbe>>,
}

/// Maximum carried-input bytes allowed in a coalesced batch (`parts.len() >= 2`)
/// or an in-place carried-column gather.
///
/// Dividing `unit_bytes` by `2 * ROW_STREAM_CONCURRENT_BATCHES` bounds both
/// Arrow `concat_batches` transient 2x copy memory (`<= unit_bytes / 4`) and
/// total coalesced carried memory across all concurrent prepared batches
/// (`<= (5/8) * unit_bytes < unit_bytes`).
pub(super) fn max_row_stream_coalesce_bytes(scan_budget: &ScanBudget) -> usize {
    (scan_budget.unit_bytes() as usize / (2 * ROW_STREAM_CONCURRENT_BATCHES)).max(1)
}

/// Whether `field` or any nested child is a legacy blob or Blob v2 descriptor.
fn field_holds_any_blob(field: &lance_core::datatypes::Field) -> bool {
    crate::io::exec::utils::holds_a_blob(field)
        || field.is_blob_v2()
        || field.children.iter().any(field_holds_any_blob)
}

/// Fixed-width non-blob projection width in Arrow bytes/row, or `None` when
/// any projected leaf is variable-width, dictionary-encoded, or blob-bearing.
pub(super) fn fixed_width_projection_bytes_per_row(
    projection: &lance_core::datatypes::Projection,
    dataset_schema: &lance_core::datatypes::Schema,
    has_materialization_output: bool,
) -> Option<f64> {
    if has_materialization_output {
        return None;
    }
    let bare_schema = projection.to_bare_schema();
    if bare_schema.fields.is_empty() {
        return Some(8.0);
    }
    if bare_schema.fields.iter().any(field_holds_any_blob) {
        return None;
    }
    let arrow_schema = ArrowSchema::from(&bare_schema);
    if !arrow_schema
        .fields()
        .iter()
        .all(|field| crate::io::exec::utils::schema_fixes_width(field.data_type()))
    {
        return None;
    }
    crate::io::exec::utils::estimated_bytes_per_row(
        &arrow_schema,
        dataset_schema,
        &super::MeasuredWidths::default(),
    )
}

#[derive(Clone, Copy)]
enum InitialEstimateState {
    /// Not yet resolved before pulling the first input batch.
    Unresolved,
    /// Zero-I/O fixed-width non-blob projection width (Arrow bytes/row).
    FixedWidth(f64),
    /// Conservative fragment estimate for variable-width / blob projections.
    Estimated(Option<(u64, ReadEstimates)>),
}

struct PendingInputBatch {
    batch: RecordBatch,
    live_upper_bound: Arc<AtomicUsize>,
    live_count_is_exact: bool,
}

struct BudgetedRowBatchState {
    row_stream: Arc<RowStreamRead>,
    input: SendableRecordBatchStream,
    input_exhausted: bool,
    pending_input: VecDeque<PendingInputBatch>,
    pending_rows: usize,
    pending_bytes: usize,
    initial_estimate: InitialEstimateState,
    batch_target_rows: usize,
    scan_budget: ScanBudget,
    next_batch_index: u32,
}

impl BudgetedRowBatchState {
    fn max_coalesce_bytes(&self) -> usize {
        max_row_stream_coalesce_bytes(&self.scan_budget)
    }

    fn sparse_limit(&self) -> usize {
        let batch_size_bytes = self
            .row_stream
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        super::row_stream::sparse_carried_check_limit(Some(&self.scan_budget), batch_size_bytes)
    }

    async fn build_pending_batch(
        &mut self,
        batch: RecordBatch,
    ) -> DataFusionResult<PendingInputBatch> {
        let rows = batch.num_rows();
        let bytes = batch.get_array_memory_size();
        let (live_count, live_count_is_exact) =
            if !self.row_stream.carried_schema.fields().is_empty()
                && rows > 1
                && bytes > self.sparse_limit()
            {
                (self.row_stream.count_live_rows(&batch).await?, true)
            } else {
                (
                    self.row_stream.count_potentially_live_rows(&batch).await?,
                    false,
                )
            };
        Ok(PendingInputBatch {
            batch,
            live_upper_bound: Arc::new(AtomicUsize::new(live_count)),
            live_count_is_exact,
        })
    }

    async fn push_back_pending(&mut self, batch: RecordBatch) -> DataFusionResult<()> {
        let entry = self.build_pending_batch(batch).await?;
        self.pending_rows += entry.batch.num_rows();
        self.pending_bytes = self
            .pending_bytes
            .saturating_add(entry.batch.get_array_memory_size());
        self.pending_input.push_back(entry);
        Ok(())
    }

    fn push_front_pending(&mut self, entry: PendingInputBatch) {
        self.pending_rows += entry.batch.num_rows();
        self.pending_bytes = self
            .pending_bytes
            .saturating_add(entry.batch.get_array_memory_size());
        self.pending_input.push_front(entry);
    }

    fn pop_front_pending(&mut self) -> Option<PendingInputBatch> {
        let entry = self.pending_input.pop_front()?;
        self.pending_rows -= entry.batch.num_rows();
        self.pending_bytes = self
            .pending_bytes
            .saturating_sub(entry.batch.get_array_memory_size());
        Some(entry)
    }

    /// Pulls non-empty input batches until `pending_rows >= target`, input ends,
    /// or at least one batch is buffered with `pending_bytes >= max_coalesce_bytes`.
    async fn fill_pending(&mut self, target: usize) -> DataFusionResult<()> {
        let max_coalesce_bytes = self.max_coalesce_bytes();
        while self.pending_rows < target && !self.input_exhausted {
            if self.pending_rows > 0 && self.pending_bytes >= max_coalesce_bytes {
                break;
            }
            match self.input.try_next().await? {
                Some(batch) if batch.num_rows() > 0 => self.push_back_pending(batch).await?,
                Some(_) => {}
                None => self.input_exhausted = true,
            }
        }
        Ok(())
    }

    /// Takes up to `rows` rows from the front of `pending_input` without ever
    /// concatenating batches whose combined retained backing buffers exceed
    /// `max_coalesce_bytes`. Oversized single batches emit individually with
    /// zero `concat_batches` copy.
    async fn take_pending(&mut self, rows: usize) -> DataFusionResult<Option<PendingInputBatch>> {
        if self.pending_rows == 0 || rows == 0 {
            return Ok(None);
        }
        let max_coalesce_bytes = self.max_coalesce_bytes();
        let mut remaining = rows.min(self.pending_rows);
        let mut parts: Vec<PendingInputBatch> = Vec::new();
        let mut acc_bytes: usize = 0;
        while remaining > 0 {
            let Some(front_bytes) = self
                .pending_input
                .front()
                .map(|entry| entry.batch.get_array_memory_size())
            else {
                break;
            };
            if !parts.is_empty() && acc_bytes.saturating_add(front_bytes) > max_coalesce_bytes {
                break;
            }
            let front = self
                .pending_input
                .pop_front()
                .expect("checked pending_input front");
            self.pending_bytes = self.pending_bytes.saturating_sub(front_bytes);
            let n = front.batch.num_rows();
            if n <= remaining {
                self.pending_rows -= n;
                remaining -= n;
                acc_bytes = acc_bytes.saturating_add(front_bytes);
                parts.push(front);
                if acc_bytes >= max_coalesce_bytes {
                    break;
                }
            } else {
                let head = front.batch.slice(0, remaining);
                let tail = front.batch.slice(remaining, n - remaining);
                self.pending_rows -= n;
                self.push_front_pending(PendingInputBatch {
                    batch: tail,
                    live_upper_bound: Arc::clone(&front.live_upper_bound),
                    live_count_is_exact: front.live_count_is_exact,
                });
                remaining = 0;
                parts.push(PendingInputBatch {
                    batch: head,
                    live_upper_bound: front.live_upper_bound,
                    live_count_is_exact: front.live_count_is_exact,
                });
            }
        }
        if parts.is_empty() {
            Ok(None)
        } else if parts.len() == 1 {
            Ok(parts.pop())
        } else {
            let batches: Vec<RecordBatch> = parts.into_iter().map(|entry| entry.batch).collect();
            let schema = batches[0].schema();
            let concatted = arrow::compute::concat_batches(&schema, &batches)?;
            Ok(Some(self.build_pending_batch(concatted).await?))
        }
    }

    fn compute_target_rows(&self, is_probe: bool) -> usize {
        let max_rows = self.batch_target_rows.max(1);
        let unit_bytes = self.scan_budget.unit_bytes() as f64;
        match self.initial_estimate {
            InitialEstimateState::FixedWidth(per_row) => {
                if self.scan_budget.is_measured() {
                    let decoded_per_row = self.scan_budget.decoded_per_row().unwrap_or(0.0);
                    let raw_per_row = self.scan_budget.requested_per_row().unwrap_or(per_row);
                    let mem_per_row = (raw_per_row + decoded_per_row).max(1.0);
                    (unit_bytes / mem_per_row).clamp(1.0, max_rows as f64) as usize
                } else {
                    (unit_bytes / (2.0 * per_row).max(1.0)).clamp(1.0, max_rows as f64) as usize
                }
            }
            InitialEstimateState::Estimated(initial_estimate) => {
                if self.scan_budget.is_measured() {
                    let decoded_per_row = self.scan_budget.decoded_per_row().unwrap_or(0.0);
                    let initial_raw_per_row = initial_estimate.map_or(0.0, |(rows, est)| {
                        est.baseline.bytes as f64 / rows.max(1) as f64
                    });
                    let raw_per_row = self
                        .scan_budget
                        .requested_per_row()
                        .unwrap_or(initial_raw_per_row);
                    let mem_per_row = (raw_per_row + decoded_per_row).max(1.0);
                    (unit_bytes / mem_per_row).clamp(1.0, max_rows as f64) as usize
                } else if let Some((phys_rows, whole_est)) = initial_estimate {
                    let mem_per_row = (self.scan_budget.memory(whole_est, phys_rows)
                        / phys_rows.max(1) as f64)
                        .max(1.0);
                    let conservative =
                        (unit_bytes / mem_per_row).clamp(1.0, max_rows as f64) as usize;
                    if is_probe && self.scan_budget.should_cut_probe(whole_est, phys_rows) {
                        (read_budget::PROBE_UNIT_ROWS as usize)
                            .min(conservative)
                            .max(1)
                    } else {
                        conservative
                    }
                } else {
                    max_rows
                }
            }
            InitialEstimateState::Unresolved => max_rows,
        }
    }
}

fn max_key_multiplicity(keys: &arrow_array::PrimitiveArray<UInt64Type>) -> u64 {
    if keys.null_count() == 0 && keys.values().windows(2).all(|w| w[0] < w[1]) {
        return 1;
    }
    let mut counts: HashMap<u64, u64> = HashMap::new();
    let mut max_multiplicity = 1u64;
    for key in keys.iter().flatten() {
        let count = counts.entry(key).or_insert(0);
        *count += 1;
        max_multiplicity = max_multiplicity.max(*count);
    }
    max_multiplicity
}

enum BatchFragmentHint {
    /// Every key in `batch` is null, or (on physical-address keys) references
    /// no existing non-empty fragment in the scan scope.
    ProvablyDead,
    /// First existing non-empty scoped fragment referenced by `batch`, if known
    /// without loading a stable row-id index.
    LiveOrUnknown(Option<u32>),
}

impl RowStreamRead {
    /// Resolves `frag_ids` against the explicit fragment scope when
    /// `read_options.fragments` is set (matching `plan_batch_from_addresses`,
    /// including readable fragments absent from the current manifest), or
    /// against the current dataset otherwise. IDs that don't resolve are left out.
    async fn load_scoped_fragments(
        &self,
        frag_ids: impl IntoIterator<Item = u32>,
    ) -> Result<HashMap<u32, Cow<'_, Fragment>>> {
        let ids: BTreeSet<u32> = frag_ids.into_iter().collect();
        if let Some(fragments) = &self.source.read_options.fragments {
            return Ok(ids
                .into_iter()
                .filter_map(|id| {
                    let &position = self.source.scoped_fragment_positions.get(&id)?;
                    Some((id, Cow::Borrowed(fragments.get(position)?)))
                })
                .collect());
        }
        let lookup: Vec<u64> = ids.iter().copied().map(u64::from).collect();
        let loaded = self.dataset.load_fragments(&lookup).await?;
        Ok(ids
            .into_iter()
            .zip(loaded)
            .filter_map(|(id, fragment)| Some((id, fragment?)))
            .collect())
    }

    /// Upper bound on potentially live rows in `batch` known without reading
    /// any deletion file (excludes null keys and, on physical-address keys, keys
    /// referencing fragments outside the scan scope or with `physical_rows == Some(0)`).
    async fn count_potentially_live_rows(&self, batch: &RecordBatch) -> DataFusionResult<usize> {
        let Ok(keys) = self.key_array(batch, "input") else {
            return Ok(batch.num_rows());
        };
        let non_null = keys.len().saturating_sub(keys.null_count());
        if non_null == 0 {
            return Ok(0);
        }
        if self.source.key_column != ROW_ADDR && self.dataset.manifest.uses_stable_row_ids() {
            return Ok(non_null);
        }
        let frag_ids = || {
            keys.iter()
                .flatten()
                .map(|key| RowAddress::from(key).fragment_id())
        };
        let fragments = self.load_scoped_fragments(frag_ids()).await?;
        Ok(frag_ids()
            .filter(|frag_id| {
                fragments
                    .get(frag_id)
                    .is_some_and(|fragment| fragment.physical_rows != Some(0))
            })
            .count())
    }

    /// Exact (or tight multiplicity-scaled) count of live rows in `batch`,
    /// excluding null, out-of-scope, missing, and deleted keys. Called only
    /// for oversized carried batches (`> sparse_carried_check_limit`) so
    /// normal/non-carried batches incur zero extra planning work.
    async fn count_live_rows(&self, batch: &RecordBatch) -> DataFusionResult<usize> {
        let keys = self.key_array(batch, "input")?;
        let non_null = keys.len().saturating_sub(keys.null_count());
        if non_null == 0 {
            return Ok(0);
        }
        let (internal_plan, _options) = self.plan_batch(keys).await?;
        let unique_live: u64 = internal_plan
            .rows
            .values()
            .flat_map(|ranges| ranges.iter())
            .map(|r| r.end.saturating_sub(r.start))
            .sum();
        if unique_live == 0 {
            return Ok(0);
        }
        let max_multiplicity = max_key_multiplicity(keys);
        if max_multiplicity <= 1 {
            return Ok((unique_live as usize).min(non_null));
        }
        if self.source.key_column == ROW_ADDR || !self.dataset.manifest.uses_stable_row_ids() {
            let mut live = 0usize;
            for key in keys.iter().flatten() {
                let addr = RowAddress::from(key);
                let frag_id = addr.fragment_id();
                let row_offset = u64::from(addr.row_offset());
                if let Some(ranges) = internal_plan.rows.get(&frag_id)
                    && ranges
                        .binary_search_by(|r| {
                            if row_offset < r.start {
                                std::cmp::Ordering::Greater
                            } else if row_offset >= r.end {
                                std::cmp::Ordering::Less
                            } else {
                                std::cmp::Ordering::Equal
                            }
                        })
                        .is_ok()
                {
                    live += 1;
                }
            }
            Ok(live)
        } else {
            let mut key_counts: HashMap<u64, usize> = HashMap::new();
            for key in keys.iter().flatten() {
                *key_counts.entry(key).or_insert(0) += 1;
            }
            let fragments = self.load_stable_row_id_fragments().await?;
            let mut live = 0usize;
            for fragment in &fragments.fragments {
                let frag_id = fragment.fragment.id() as u32;
                let Some(ranges) = internal_plan.rows.get(&frag_id) else {
                    continue;
                };
                let Some(sequence) = fragment.row_id_sequence.as_ref() else {
                    continue;
                };
                for range in ranges {
                    let start = range.start as usize;
                    let len = range.end.saturating_sub(range.start) as usize;
                    for row_id in sequence.slice(start, len).iter() {
                        if let Some(&count) = key_counts.get(&row_id) {
                            live += count;
                        }
                    }
                }
            }
            Ok(live)
        }
    }

    /// Classifies an already-pulled input batch as either provably dead (zero
    /// keys can match any live fragment) or potentially live with an optional
    /// preferred physical fragment ID (strictly when keys are physical
    /// addresses, matching `plan_batch`).
    async fn classify_batch_fragments(
        &self,
        batch: &RecordBatch,
    ) -> DataFusionResult<BatchFragmentHint> {
        let Ok(keys) = self.key_array(batch, "input") else {
            return Ok(BatchFragmentHint::LiveOrUnknown(None));
        };
        if keys.null_count() == keys.len() {
            return Ok(BatchFragmentHint::ProvablyDead);
        }
        if self.source.key_column != ROW_ADDR && self.dataset.manifest.uses_stable_row_ids() {
            return Ok(BatchFragmentHint::LiveOrUnknown(None));
        }
        let frag_ids = || {
            keys.iter()
                .flatten()
                .map(|key| RowAddress::from(key).fragment_id())
        };
        let fragments = self.load_scoped_fragments(frag_ids()).await?;
        let mut found_unknown = false;
        for frag_id in frag_ids() {
            if let Some(fragment) = fragments.get(&frag_id) {
                match fragment.physical_rows {
                    Some(0) => continue,
                    Some(_) => return Ok(BatchFragmentHint::LiveOrUnknown(Some(frag_id))),
                    None => found_unknown = true,
                }
            }
        }
        Ok(if found_unknown {
            BatchFragmentHint::LiveOrUnknown(None)
        } else {
            BatchFragmentHint::ProvablyDead
        })
    }

    /// Estimate a whole contiguous fragment for initial row-stream batch
    /// sizing without decoding sample rows.
    async fn initial_fragment_estimate(
        &self,
        scan: &ScanBudget,
        preferred_fragment_id: Option<u32>,
    ) -> Option<(u64, ReadEstimates)> {
        let non_empty = |fragment: &Fragment| {
            let rows = fragment.physical_rows.unwrap_or(0) as u64;
            (rows > 0).then(|| {
                (
                    FileFragment::new(self.dataset.clone(), fragment.clone()),
                    rows,
                )
            })
        };
        let preferred = match self.load_scoped_fragments(preferred_fragment_id).await {
            Ok(fragments) => fragments.values().find_map(|fragment| non_empty(fragment)),
            Err(err) => {
                log::debug!("Row-stream initial estimate skipped: {err}");
                return None;
            }
        };
        let scoped = || {
            let fragments = self.source.read_options.fragments.as_ref()?;
            fragments.iter().find_map(non_empty)
        };
        let (fragment, physical_rows) = match preferred.or_else(scoped) {
            Some(found) => found,
            None => match self.dataset.load_all_fragments().await {
                Ok(fragments) => fragments.iter().find_map(non_empty)?,
                Err(err) => {
                    log::debug!("Row-stream initial estimate skipped: {err}");
                    return None;
                }
            },
        };
        let schema = crate::dataset::blob::blob_v2_descriptor_schema(
            &self.source.read_options.projection.to_bare_schema(),
        );
        let reader = match fragment.open(&schema, FragReadConfig::default()).await {
            Ok(reader) => reader,
            Err(err) => {
                log::debug!("Row-stream initial estimate skipped: {err}");
                return None;
            }
        };
        let estimate = match scan
            .estimate_read(&reader, vec![0..physical_rows].into())
            .await
        {
            Ok(estimate) => estimate,
            Err(err) => {
                log::debug!("Row-stream initial estimate skipped: {err}");
                return None;
            }
        };
        Some((physical_rows, estimate))
    }

    /// Resolves `slice`'s physical ranges, opens the touched fragments, and
    /// computes the read estimates and per-key maximum multiplicity.
    async fn prepare_batch_read(
        &self,
        slice: &RecordBatch,
        batch_index: u32,
        scan: &ScanBudget,
    ) -> DataFusionResult<PreparedBatchRead> {
        let keys = self.key_array(slice, "input")?;
        let (internal_plan, options) = self.plan_batch(keys).await?;
        let fragment_count = self.source.read_options.fragments.as_ref().map_or_else(
            || self.dataset.count_fragments(),
            |fragments| fragments.len(),
        );
        let priority_offset = batch_index.saturating_mul(fragment_count as u32);
        let fragments = options.load_fragments(&self.dataset).await?;
        let output_schema =
            options.with_fragment_id_schema(scan_output_schema(&options.projection, false));
        let mut scoped_fragments = FilteredReadStream::plan_to_scoped_fragments(
            &internal_plan,
            &fragments,
            &self.dataset,
            &options,
            self.scan_scheduler.clone(),
            self.base_schedulers.clone(),
            false,
        )?;
        let io_parallelism = self.dataset.table_state.storage.io_parallelism();
        let fragment_readahead = options.fragment_window(
            *DEFAULT_FRAGMENT_READAHEAD,
            self.scan_scheduler.io_buffer_size(),
            io_parallelism,
            false,
            scoped_fragments.iter().map(|scoped| {
                let meta = scoped.fragment.metadata();
                let rows = if meta.files.len() == 1 && meta.overlays.is_empty() {
                    meta.physical_rows
                } else {
                    None
                };
                (scoped.read_projection.as_ref(), rows)
            }),
        );
        if priority_offset != 0 {
            for scoped in &mut scoped_fragments {
                scoped.priority = scoped.priority.saturating_add(priority_offset);
            }
        }
        let opener = FragmentOpener {
            dataset: self.dataset.clone(),
            global_metrics: self.global_metrics.clone(),
            soft_limit: internal_plan
                .scan_range_after_filter
                .as_ref()
                .map(|r| r.end),
            materialization_context: self.materialization_context.clone(),
            dynamic_pruner: None,
            pushed_dynamic_filter: None,
            adaptive: None,
        };
        let fragments: Vec<Arc<OpenedFragmentRead>> = futures::stream::iter(scoped_fragments)
            .map(|scoped_fragment| opener.open(scoped_fragment))
            .buffered(fragment_readahead)
            .try_filter_map(|opened| futures::future::ready(Ok(opened)))
            .try_collect()
            .await?;
        let (mut rows, mut estimate) = (0u64, ReadEstimates::default());
        for fragment in &fragments {
            let (fragment_rows, fragment_estimate) = fragment.estimate_all(scan).await?;
            rows += fragment_rows;
            estimate = estimate.try_add(fragment_estimate)?;
        }
        let max_multiplicity = max_key_multiplicity(keys);
        Ok(PreparedBatchRead {
            output_schema,
            fragments,
            rows,
            estimate,
            max_multiplicity,
            #[cfg(test)]
            decode_probe: options.decode_probe,
        })
    }

    /// Adaptively batches `input` under `scan_budget`, verifying every emitted
    /// slice's exact physical ranges and repeated-key expansion before any
    /// admission ticket is taken.
    pub(super) fn budgeted_prepared_batches(
        self: Arc<Self>,
        input: SendableRecordBatchStream,
        batch_target_rows: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, DataFusionResult<PreparedRowBatch>> {
        let state = BudgetedRowBatchState {
            row_stream: self,
            input,
            input_exhausted: false,
            pending_input: VecDeque::new(),
            pending_rows: 0,
            pending_bytes: 0,
            initial_estimate: InitialEstimateState::Unresolved,
            batch_target_rows: batch_target_rows.max(1),
            scan_budget,
            next_batch_index: 0,
        };
        futures::stream::try_unfold(state, |mut state| async move {
            while matches!(state.initial_estimate, InitialEstimateState::Unresolved) {
                state.fill_pending(1).await?;
                if state.pending_rows == 0 && state.input_exhausted {
                    return Ok::<_, DataFusionError>(None);
                }
                if let Some(per_row) = fixed_width_projection_bytes_per_row(
                    &state.row_stream.source.read_options.projection,
                    state.row_stream.dataset.schema(),
                    state
                        .row_stream
                        .source
                        .materialization_output_schema
                        .is_some(),
                ) {
                    state.initial_estimate = InitialEstimateState::FixedWidth(per_row);
                } else {
                    let hint = match state.pending_input.front() {
                        Some(entry) => {
                            state
                                .row_stream
                                .classify_batch_fragments(&entry.batch)
                                .await?
                        }
                        None => BatchFragmentHint::LiveOrUnknown(None),
                    };
                    match hint {
                        BatchFragmentHint::ProvablyDead => {
                            // Consume provably dead batches without opening any
                            // fragment or running initial_fragment_estimate.
                            let _ = state.pop_front_pending();
                            continue;
                        }
                        BatchFragmentHint::LiveOrUnknown(preferred_fragment_id) => {
                            let est = state
                                .row_stream
                                .initial_fragment_estimate(
                                    &state.scan_budget,
                                    preferred_fragment_id,
                                )
                                .await;
                            state.initial_estimate = InitialEstimateState::Estimated(est);
                        }
                    }
                }
            }
            let needs_probe = matches!(
                state.initial_estimate,
                InitialEstimateState::Estimated(Some((_, est))) if est.baseline.unknown_bytes > 0
            ) && !state.scan_budget.is_measured();
            let mut probe = if needs_probe {
                state.scan_budget.probe_or_wait().await
            } else {
                None
            };
            let target_rows = state.compute_target_rows(probe.is_some());
            state.fill_pending(target_rows).await?;
            let Some(PendingInputBatch {
                batch: mut slice,
                live_upper_bound: source_live_bound,
                live_count_is_exact,
            }) = state.take_pending(target_rows).await?
            else {
                drop(probe);
                return Ok::<_, DataFusionError>(None);
            };
            let mut cut_live_probe = false;
            loop {
                let batch_index = state.next_batch_index;
                let prepared = state
                    .row_stream
                    .prepare_batch_read(&slice, batch_index, &state.scan_budget)
                    .await?;
                if prepared.fragments.is_empty() {
                    // All keys null/stale/deleted: open StartGate immediately
                    // so the next batch can probe, and deduct any newly
                    // discovered dead rows when `source_live_bound` was only an
                    // unverified upper bound (exact counts already exclude them).
                    if !live_count_is_exact {
                        let newly_dead =
                            state.row_stream.count_potentially_live_rows(&slice).await?;
                        if newly_dead > 0 {
                            let _ = source_live_bound.fetch_update(
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                                |cur| Some(cur.saturating_sub(newly_dead)),
                            );
                        }
                    }
                    drop(probe);
                    state.next_batch_index = batch_index.wrapping_add(1);
                    let source_input_rows = source_live_bound.load(Ordering::Relaxed);
                    return Ok(Some((
                        PreparedRowBatch {
                            batch: slice,
                            source_input_rows,
                            output_schema: prepared.output_schema,
                            fragments: prepared.fragments,
                            rows: prepared.rows,
                            estimate: prepared.estimate,
                            max_multiplicity: prepared.max_multiplicity,
                            probe: None,
                            #[cfg(test)]
                            decode_probe: prepared.decode_probe,
                        },
                        state,
                    )));
                }
                if prepared.estimate.baseline.unknown_bytes == 0 {
                    // The metadata sizes this batch, so it cannot teach the
                    // scan how unknown bytes decode.
                    drop(probe.take());
                } else if !state.scan_budget.is_measured() {
                    if probe.is_none() {
                        probe = state.scan_budget.probe_or_wait().await;
                    }
                    if probe.is_some()
                        && slice.num_rows() > 1
                        && prepared.rows > read_budget::PROBE_UNIT_ROWS
                        && state
                            .scan_budget
                            .should_cut_probe(prepared.estimate, prepared.rows)
                    {
                        let head_rows = (read_budget::PROBE_UNIT_ROWS as usize)
                            .min(slice.num_rows() - 1)
                            .max(1);
                        let tail = slice.slice(head_rows, slice.num_rows() - head_rows);
                        state.push_front_pending(PendingInputBatch {
                            batch: tail,
                            live_upper_bound: Arc::clone(&source_live_bound),
                            live_count_is_exact,
                        });
                        slice = slice.slice(0, head_rows);
                        cut_live_probe = true;
                        continue;
                    }
                }
                let decoded_unique = state
                    .scan_budget
                    .decoded_expected(prepared.estimate, prepared.rows);
                let effective_mem = prepared.estimate.baseline.bytes as f64
                    + decoded_unique * (prepared.max_multiplicity.max(1) as f64);
                let unit_bytes = state.scan_budget.unit_bytes() as f64;
                let threshold = if probe.is_some() {
                    unit_bytes
                } else {
                    unit_bytes * 1.5
                };
                if slice.num_rows() > 1 && effective_mem > threshold {
                    let pieces = (effective_mem / unit_bytes)
                        .ceil()
                        .clamp(2.0, slice.num_rows() as f64)
                        as usize;
                    let head_rows = (slice.num_rows() / pieces).max(1);
                    let tail = slice.slice(head_rows, slice.num_rows() - head_rows);
                    state.push_front_pending(PendingInputBatch {
                        batch: tail,
                        live_upper_bound: Arc::clone(&source_live_bound),
                        live_count_is_exact,
                    });
                    slice = slice.slice(0, head_rows);
                    continue;
                }
                if !live_count_is_exact && prepared.max_multiplicity <= 1 {
                    let slice_potential =
                        state.row_stream.count_potentially_live_rows(&slice).await?;
                    let newly_dead = slice_potential.saturating_sub(prepared.rows as usize);
                    if newly_dead > 0 {
                        let _ = source_live_bound.fetch_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |cur| Some(cur.saturating_sub(newly_dead)),
                        );
                    }
                }
                if probe.is_some()
                    && (cut_live_probe
                        || state
                            .scan_budget
                            .should_cut_probe(prepared.estimate, prepared.rows))
                {
                    state.scan_budget.mark_probe_cut();
                }
                state.next_batch_index = batch_index.wrapping_add(1);
                let source_input_rows = source_live_bound.load(Ordering::Relaxed);
                return Ok(Some((
                    PreparedRowBatch {
                        batch: slice,
                        source_input_rows,
                        output_schema: prepared.output_schema,
                        fragments: prepared.fragments,
                        rows: prepared.rows,
                        estimate: prepared.estimate,
                        max_multiplicity: prepared.max_multiplicity,
                        probe,
                        #[cfg(test)]
                        decode_probe: prepared.decode_probe,
                    },
                    state,
                )));
            }
        })
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::task::{Context, Poll};

    use arrow_array::types::Int32Type;
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::ExecutionPlan;
    use futures::task::noop_waker;
    use futures::{FutureExt, StreamExt, TryStreamExt};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use tokio::sync::Notify;

    use super::row_stream::DecodeProbe;
    use super::{MaterializedBlobBatch, PendingStreamEvent, UnitCredit, poll_pending_streams};
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::io::exec::filtered_read::{
        FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode,
    };
    use crate::session::Session;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    #[tokio::test]
    async fn poll_pending_streams_skips_pending_and_returns_later_ready_in_same_poll() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        for oldest_first in [false, true] {
            let live = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let wakeup = Arc::new(Notify::new());
            let c0 = UnitCredit::acquire(&live, &peak, &wakeup);
            let c1 = UnitCredit::acquire(&live, &peak, &wakeup);

            let expected = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![7, 8, 9]))],
            )
            .unwrap();
            let batch_for_stream = expected.clone();
            let ready_fut = futures::future::ready(Ok(vec![MaterializedBlobBatch::unreserved(
                batch_for_stream,
            )]))
            .boxed();

            let mut pending_streams = vec![
                (0u64, c0, futures::stream::pending().boxed()),
                (
                    1u64,
                    c1,
                    futures::stream::once(futures::future::ready(Ok(ready_fut))).boxed(),
                ),
            ];
            let mut cursor = if oldest_first { 1 } else { 0 };
            let waker = noop_waker();
            let mut cx = Context::from_waker(&waker);

            let polled =
                poll_pending_streams(&mut pending_streams, &mut cursor, oldest_first, &mut cx);
            let batch_fut = match polled {
                Poll::Ready(PendingStreamEvent::Batch { idx, batch_fut }) => {
                    assert_eq!(idx, 1, "expected later Ready stream (idx=1) in same poll");
                    assert_eq!(cursor, 0, "cursor must advance past idx=1 modulo len=2");
                    batch_fut
                }
                Poll::Ready(PendingStreamEvent::Eof { idx }) => {
                    panic!("unexpected Eof on stream {idx}")
                }
                Poll::Ready(PendingStreamEvent::Error { idx, err }) => {
                    panic!("unexpected Error on stream {idx}: {err}")
                }
                Poll::Pending => panic!(
                    "poll_pending_streams(oldest_first={oldest_first}) returned Pending instead of Ready stream 1"
                ),
            };
            let batches = batch_fut.await.unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].batch(), &expected);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn budgeted_multipart_decode_probe_observes_and_bounds_decodes() {
        let dir = TempStrDir::default();
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_dataset_with_params(
                &dir,
                FragmentCount::from(8),
                FragmentRowCount::from(1024),
                Some(WriteParams {
                    max_rows_per_file: 1024,
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let dataset = Arc::new(
            DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
                .with_session(Arc::new(
                    Session::default().with_read_memory_limit(64 * 1024 * 1024),
                ))
                .load()
                .await
                .unwrap(),
        );
        let probe = Arc::new(DecodeProbe::default());
        let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256);
        options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
        options.decode_probe = Some(probe.clone());
        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let ctx = Arc::new(TaskContext::default());
        let partitions = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            futures::future::try_join_all((0..4).map(|p| {
                plan.execute(p, ctx.clone())
                    .unwrap()
                    .try_collect::<Vec<_>>()
            })),
        )
        .await
        .expect("budgeted multipart decode_probe scan timed out")
        .unwrap();
        let total_rows: usize = partitions.iter().flatten().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 8 * 1024);
        assert!(
            probe.polls() > 0,
            "Stage 3 decode_probe must observe decodes"
        );
        assert!(
            probe.peak() <= 4,
            "decode concurrency {} exceeded partition cap 4",
            probe.peak()
        );
        let budget = dataset.session.read_budget().unwrap();
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.waiting_readers(), 0);
    }

    #[test]
    fn test_row_stream_blob_and_nested_schema_classification() {
        use super::fixed_width_projection_bytes_per_row;
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
        use lance_core::datatypes::{OnMissing, Projection, Schema as LanceSchema};

        let legacy_blob = crate::blob::blob_field("legacy_blob", true);
        let blob_v2 = ArrowField::new(
            "blob_v2",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("kind", DataType::UInt8, false),
                ArrowField::new("position", DataType::UInt64, false),
                ArrowField::new("size", DataType::UInt64, false),
                ArrowField::new("blob_id", DataType::UInt32, false),
                ArrowField::new("blob_uri", DataType::Utf8, true),
            ])),
            true,
        )
        .with_metadata(std::collections::HashMap::from([(
            lance_arrow::BLOB_META_KEY.to_string(),
            "true".to_string(),
        )]));
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                ),
                false,
            ),
            ArrowField::new(
                "fixed_struct",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("b", DataType::Float64, false),
                ])),
                false,
            ),
            ArrowField::new(
                "var_struct",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("s", DataType::Utf8, true),
                ])),
                false,
            ),
            ArrowField::new(
                "dict_col",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            ArrowField::new("text", DataType::Utf8, true),
            legacy_blob.clone(),
            blob_v2,
            ArrowField::new(
                "nested_blob",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("k", DataType::Int32, false),
                    legacy_blob,
                ])),
                true,
            ),
        ]);
        let lance_schema = Arc::new(LanceSchema::try_from(&arrow_schema).unwrap());

        let proj_for = |cols: &[&str]| {
            Projection::empty(lance_schema.clone())
                .union_columns(cols.iter().copied(), OnMissing::Error)
                .unwrap()
        };

        // Fixed-width non-blob projections return `Some(bytes_per_row)` without I/O.
        let fixed_w = fixed_width_projection_bytes_per_row(
            &proj_for(&["id", "vec"]),
            lance_schema.as_ref(),
            false,
        );
        assert!(
            fixed_w.is_some_and(|w| (w - 516.0).abs() < 32.0),
            "expected ~516 B/row for Int32 + FSL<f32,128>, got {fixed_w:?}"
        );
        assert!(
            fixed_width_projection_bytes_per_row(
                &proj_for(&["fixed_struct"]),
                lance_schema.as_ref(),
                false,
            )
            .is_some(),
            "fixed-width struct must classify as fixed-width"
        );
        assert_eq!(
            fixed_width_projection_bytes_per_row(
                &Projection::empty(lance_schema.clone()),
                lance_schema.as_ref(),
                false,
            ),
            Some(8.0)
        );

        // Materialization output, variable-width, dictionary, legacy blob,
        // Blob v2 descriptor, and nested blobs must return `None`.
        assert!(
            fixed_width_projection_bytes_per_row(&proj_for(&["id"]), lance_schema.as_ref(), true)
                .is_none()
        );
        for col in [
            "text",
            "var_struct",
            "dict_col",
            "legacy_blob",
            "blob_v2",
            "nested_blob",
        ] {
            assert!(
                fixed_width_projection_bytes_per_row(
                    &proj_for(&[col]),
                    lance_schema.as_ref(),
                    false
                )
                .is_none(),
                "column `{col}` must NOT classify as fixed-width"
            );
        }
    }
}
