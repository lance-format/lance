// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Filtered reads under a session read memory budget: the read units a
//! scan's partitions share, and the streams that admit them before reading.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::task::{Context, Poll};

use futures::stream::FuturesUnordered;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use super::*;

pub(super) type FragmentUnit = (Arc<OpenedFragmentRead>, ReadUnit);
pub(super) type FragmentUnitStream = BoxStream<'static, Result<FragmentUnit>>;
pub(super) type ReadyBatch = (MaterializedBlobBatch, Arc<UnitCredit>);
type UnitBatchStream = BoxStream<'static, Result<MaterializedReadBatchesFut>>;
type AdmittedUnitStream = (u64, Arc<UnitCredit>, UnitBatchStream);
type UnitReadOutput = (u64, Arc<UnitCredit>, Result<UnitBatchStream>);
type DecodeTask = (Arc<UnitCredit>, MaterializedReadBatchesFut);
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

enum StreamBatchPoll {
    Dispatched,
    Exhausted,
    Closed,
    Error(Error),
}

/// Drains ready batch futures from admitted unit streams directly into
/// `decode_tx` until `decode_tx` is full, a stream exhausts/errors, or every
/// stream returns `Poll::Pending`.
///
/// Under memory pressure (`oldest_first = true`), polls in ascending
/// `unit_seq` order so all decode workers gang-decode the oldest unit and
/// release its [`UnitReservation`] promptly. Under ample memory
/// (`oldest_first = false`), stripes round-robin across ready units so all
/// fragments decode in parallel without piling onto one fragment's page stream
/// or `UnitReservation` lock. Skipping `Poll::Pending` streams ensures a
/// delayed fragment never head-of-line blocks ready siblings in either mode.
fn poll_ready_batch(
    streams: &mut Vec<AdmittedUnitStream>,
    rr_cursor: &mut usize,
    oldest_first: bool,
    decode_tx: &async_channel::Sender<DecodeTask>,
    cx: &mut Context<'_>,
) -> Poll<StreamBatchPoll> {
    let mut dispatched = false;
    while !streams.is_empty() && !decode_tx.is_full() {
        let len = streams.len();
        let start = if oldest_first { 0 } else { *rr_cursor % len };
        let mut made_progress = false;
        for offset in 0..len {
            let idx = (start + offset) % len;
            let poll =
                std::panic::catch_unwind(AssertUnwindSafe(|| streams[idx].2.poll_next_unpin(cx)));
            match poll {
                Ok(Poll::Ready(Some(Ok(batch_fut)))) => {
                    let credit = streams[idx].1.clone();
                    if !oldest_first {
                        *rr_cursor = (idx + 1) % len;
                    }
                    if decode_tx.try_send((credit, batch_fut)).is_err() {
                        return Poll::Ready(StreamBatchPoll::Closed);
                    }
                    dispatched = true;
                    made_progress = true;
                    break;
                }
                Ok(Poll::Ready(Some(Err(err)))) => {
                    return Poll::Ready(StreamBatchPoll::Error(err));
                }
                Ok(Poll::Ready(None)) => {
                    drop(streams.remove(idx));
                    return Poll::Ready(StreamBatchPoll::Exhausted);
                }
                Ok(Poll::Pending) => {}
                Err(_) => {
                    drop(streams.remove(idx));
                    return Poll::Ready(StreamBatchPoll::Error(Error::internal(
                        "polling budgeted unit stream panicked".to_string(),
                    )));
                }
            }
        }
        if !made_progress {
            break;
        }
    }
    if dispatched {
        Poll::Ready(StreamBatchPoll::Dispatched)
    } else {
        Poll::Pending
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
        let decode_cap = decode_concurrency.saturating_mul(2).max(4);
        let decode_low_water = decode_cap / 2;
        let initial_units = partitions.min(unit_readahead_cap).max(1);
        let ramp_target = unit_readahead_cap.saturating_sub(initial_units);
        let ready_cap = partitions.clamp(4, 32);
        let (ready_tx, ready_rx) = async_channel::bounded(ready_cap);
        let (decode_tx, decode_rx) = async_channel::bounded::<DecodeTask>(decode_cap);
        let cancel = CancellationToken::new();
        let producer_live = Arc::new(AtomicUsize::new(0));
        let completed_batches = Arc::new(AtomicUsize::new(0));
        let wakeup = Arc::new(Notify::new());
        let decode_wakeup = Arc::new(Notify::new());
        let waiting_decode = Arc::new(AtomicBool::new(false));
        #[cfg(test)]
        let peak_live_units = Arc::new(AtomicUsize::new(0));

        let shared_payload_reader = scan_budget.payload_reader();
        let mut units = FilteredReadStream::split_multipart_units(
            units,
            scan_budget.clone(),
            read_budget.clone(),
        );
        let producer_completed = completed_batches.clone();
        let producer_wakeup = wakeup.clone();
        let worker_cancel = cancel.clone();
        #[cfg(test)]
        let producer_peak_live = peak_live_units.clone();

        let produce = capture_compute_concurrency(async move {
            let mut decode_workers = Vec::with_capacity(decode_concurrency);
            for _ in 0..decode_concurrency {
                let rx = decode_rx.clone();
                let tx = ready_tx.clone();
                let cancel = worker_cancel.clone();
                let decode_wakeup = decode_wakeup.clone();
                let waiting_decode = waiting_decode.clone();
                let decode_metrics = shared_decode_metrics.clone();
                #[cfg(test)]
                let probe = decode_probe.clone();
                let worker = SpawnedTask::spawn(capture_compute_concurrency(
                    async move {
                        while let Ok((credit, batch_fut)) = rx.recv().await {
                            if rx.len() <= decode_low_water
                                && waiting_decode.swap(false, Ordering::SeqCst)
                            {
                                decode_wakeup.notify_one();
                            }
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
                                            && tx.send(Ok((batch, credit.clone()))).await.is_err()
                                        {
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
                ));
                decode_workers.push(worker);
            }
            drop(decode_rx);

            let mut units_exhausted = false;
            let mut next_unit_seq = 0u64;
            let mut rr_cursor = 0usize;
            let mut pending_reads: FuturesUnordered<SpawnedTask<UnitReadOutput>> =
                FuturesUnordered::new();
            let mut ready_streams: Vec<AdmittedUnitStream> = Vec::new();

            loop {
                if units_exhausted && pending_reads.is_empty() && ready_streams.is_empty() {
                    drop(decode_tx);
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

                let current_unit_cap = || {
                    initial_units
                        .saturating_add(producer_completed.load(Ordering::Acquire))
                        .min(unit_readahead_cap)
                };
                let can_pull_unit =
                    !units_exhausted && producer_live.load(Ordering::Acquire) < current_unit_cap();
                let can_dispatch_decode = !decode_tx.is_full() && !ready_streams.is_empty();
                let waiting_for_unit_slot = !units_exhausted && !can_pull_unit;
                let waiting_for_decode_slot = !ready_streams.is_empty() && !can_dispatch_decode;

                let wakeup_fut = producer_wakeup.notified();
                tokio::pin!(wakeup_fut);
                if waiting_for_unit_slot {
                    wakeup_fut.as_mut().enable();
                    if producer_live.load(Ordering::Acquire) < current_unit_cap() {
                        continue;
                    }
                }

                let decode_wakeup_fut = decode_wakeup.notified();
                tokio::pin!(decode_wakeup_fut);
                if waiting_for_decode_slot {
                    decode_wakeup_fut.as_mut().enable();
                    waiting_decode.store(true, Ordering::SeqCst);
                    if decode_tx.len() <= decode_low_water {
                        waiting_decode.store(false, Ordering::Relaxed);
                        continue;
                    }
                } else {
                    waiting_decode.store(false, Ordering::Relaxed);
                }

                let oldest_first = read_budget
                    .as_ref()
                    .is_some_and(|b| b.waiting_readers() > 0);

                // Intentionally non-biased so `units.next()` (S3 prefetch) is
                // never starved by steady stream dispatch.
                tokio::select! {
                    stream_poll = std::future::poll_fn(|cx| {
                        poll_ready_batch(
                            &mut ready_streams,
                            &mut rr_cursor,
                            oldest_first,
                            &decode_tx,
                            cx,
                        )
                    }), if can_dispatch_decode => {
                        match stream_poll {
                            StreamBatchPoll::Dispatched | StreamBatchPoll::Exhausted => {}
                            StreamBatchPoll::Closed => return,
                            StreamBatchPoll::Error(err) => {
                                let _ = ready_tx.send(Err(err)).await;
                                return;
                            }
                        }
                    }
                    Some(read_res) = pending_reads.next(), if !pending_reads.is_empty() => {
                        match read_res {
                            Ok((unit_seq, credit, Ok(stream))) => {
                                let idx = ready_streams
                                    .partition_point(|(seq, _, _)| *seq < unit_seq);
                                ready_streams.insert(idx, (unit_seq, credit, stream));
                            }
                            Ok((_unit_seq, _credit, Err(err))) => {
                                let _ = ready_tx.send(Err(err)).await;
                                return;
                            }
                            Err(join_err) => {
                                let _ = ready_tx
                                    .send(Err(Error::internal(format!(
                                        "reading budgeted unit panicked: {join_err}"
                                    ))))
                                    .await;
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
                                return;
                            }
                        }
                    }
                    () = &mut wakeup_fut, if waiting_for_unit_slot => {}
                    () = &mut decode_wakeup_fut, if waiting_for_decode_slot => {}
                }
            }
        });
        let producer_cancel = cancel.clone();
        let producer = SpawnedTask::spawn(async move {
            tokio::select! {
                biased;
                _ = producer_cancel.cancelled() => {},
                () = produce => {},
            }
        });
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
    ) -> FragmentUnitStream {
        let open_tasks = futures::stream::iter(scoped_fragments).map(move |scoped_fragment| {
            let scan = scan.clone();
            let opener = opener.clone();
            SpawnedTask::spawn(capture_compute_concurrency(
                async move {
                    let fragment = opener.open(scoped_fragment).await?;
                    if let Some(units) = fragment.window_units(scan.clone()).await? {
                        return Ok::<_, Error>(units);
                    }
                    let units = fragment.plan_units(&scan).await?;
                    Ok::<_, Error>(
                        futures::stream::iter(
                            units
                                .into_iter()
                                .map(move |unit| Ok((fragment.clone(), unit))),
                        )
                        .boxed(),
                    )
                }
                .in_current_span(),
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
            let (fragment, mut unit) = unit?;
            if fragment.reached_soft_limit() {
                return Ok::<_, Error>(futures::stream::empty().boxed());
            }
            let unit_reservation = admission.reserve_unit(&mut unit).await;
            // The limit may have been reached while the unit waited.
            if fragment.reached_soft_limit() {
                return Ok(futures::stream::empty().boxed());
            }
            fragment
                .read_ranges(unit.ranges, Some(unit_reservation))
                .await
        };
        SpawnedTask::spawn(capture_compute_concurrency(read.in_current_span()))
            .map(|thread_result| thread_result.unwrap())
    }

    /// Reads a unit for `SharedAdmittedTasks` with a tracked [`UnitCredit`]
    /// and a scan-wide Blob v2 payload reader.
    fn read_budgeted_unit_with_credit(
        admission: UnitAdmission,
        unit: FragmentUnit,
        unit_seq: u64,
        credit: Arc<UnitCredit>,
        payload_reader: BudgetReader,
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
        SpawnedTask::spawn(capture_compute_concurrency(read.in_current_span()))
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
            .map_ok(move |(fragment, unit)| {
                let scan = scan.clone();
                let splitter = fragment.unit_splitter(unit);
                futures::stream::try_unfold(splitter, move |mut splitter| {
                    let fragment = fragment.clone();
                    let scan = scan.clone();
                    async move {
                        let unit = fragment.next_unit(&mut splitter, &scan).await?;
                        Ok(unit.map(|unit| ((fragment, unit), splitter)))
                    }
                })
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
            .map_ok(move |(fragment, unit)| {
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
                .try_collect()
                .await?;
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

struct BudgetedRowBatchState {
    row_stream: Arc<RowStreamRead>,
    input: SendableRecordBatchStream,
    input_exhausted: bool,
    pending_input: VecDeque<RecordBatch>,
    pending_rows: usize,
    initial_estimate: Option<Option<(u64, ReadEstimates)>>,
    batch_target_rows: usize,
    scan_budget: ScanBudget,
    next_batch_index: u32,
}

impl BudgetedRowBatchState {
    /// Pulls non-empty input batches until `pending_rows >= target` or input ends.
    async fn fill_pending(&mut self, target: usize) -> DataFusionResult<()> {
        while self.pending_rows < target && !self.input_exhausted {
            match self.input.try_next().await? {
                Some(batch) if batch.num_rows() > 0 => {
                    self.pending_rows += batch.num_rows();
                    self.pending_input.push_back(batch);
                }
                Some(_) => {}
                None => self.input_exhausted = true,
            }
        }
        Ok(())
    }

    /// Takes up to `rows` rows from the front of `pending_input`.
    fn take_pending(&mut self, rows: usize) -> DataFusionResult<Option<RecordBatch>> {
        if self.pending_rows == 0 || rows == 0 {
            return Ok(None);
        }
        let mut remaining = rows.min(self.pending_rows);
        let mut parts: Vec<RecordBatch> = Vec::new();
        while remaining > 0 {
            let Some(front) = self.pending_input.pop_front() else {
                break;
            };
            let n = front.num_rows();
            if n <= remaining {
                self.pending_rows -= n;
                remaining -= n;
                parts.push(front);
            } else {
                let head = front.slice(0, remaining);
                let tail = front.slice(remaining, n - remaining);
                self.pending_rows -= remaining;
                remaining = 0;
                self.pending_input.push_front(tail);
                parts.push(head);
            }
        }
        if parts.is_empty() {
            Ok(None)
        } else if parts.len() == 1 {
            Ok(parts.pop())
        } else {
            let schema = parts[0].schema();
            Ok(Some(arrow::compute::concat_batches(&schema, &parts)?))
        }
    }

    fn compute_target_rows(
        &self,
        initial_estimate: Option<(u64, ReadEstimates)>,
        is_probe: bool,
    ) -> usize {
        let max_rows = self.batch_target_rows.max(1);
        let unit_bytes = self.scan_budget.unit_bytes() as f64;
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
            let mem_per_row =
                (self.scan_budget.memory(whole_est, phys_rows) / phys_rows.max(1) as f64).max(1.0);
            let conservative = (unit_bytes / mem_per_row).clamp(1.0, max_rows as f64) as usize;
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
}

impl RowStreamRead {
    /// Estimate a whole contiguous fragment for initial row-stream batch
    /// sizing without decoding sample rows.
    async fn initial_fragment_estimate(&self, scan: &ScanBudget) -> Option<(u64, ReadEstimates)> {
        let (fragment, physical_rows) =
            self.dataset
                .get_fragments()
                .into_iter()
                .find_map(|fragment| {
                    let rows = fragment.metadata().physical_rows.unwrap_or(0) as u64;
                    (rows > 0).then_some((fragment, rows))
                })?;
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
        let fragment_count = self
            .source
            .read_options
            .fragments
            .as_ref()
            .unwrap_or_else(|| self.dataset.fragments())
            .len();
        let priority_offset = batch_index.saturating_mul(fragment_count as u32);
        let fragment_descriptors = options
            .fragments
            .clone()
            .unwrap_or_else(|| self.dataset.fragments().clone());
        let output_schema =
            options.with_fragment_id_schema(scan_output_schema(&options.projection, false));
        let mut scoped_fragments = FilteredReadStream::plan_to_scoped_fragments(
            &internal_plan,
            &fragment_descriptors,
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
        };
        let fragments: Vec<Arc<OpenedFragmentRead>> = futures::stream::iter(scoped_fragments)
            .map(|scoped_fragment| opener.open(scoped_fragment))
            .buffered(fragment_readahead)
            .try_collect()
            .await?;
        let (mut rows, mut estimate) = (0u64, ReadEstimates::default());
        for fragment in &fragments {
            let (fragment_rows, fragment_estimate) = fragment.estimate_all(scan).await?;
            rows += fragment_rows;
            estimate = estimate.try_add(fragment_estimate)?;
        }
        let max_multiplicity =
            if keys.null_count() == 0 && keys.values().windows(2).all(|pair| pair[0] < pair[1]) {
                1
            } else {
                let mut counts: HashMap<u64, u64> = HashMap::new();
                let mut max_mult = 0u64;
                for key in keys.iter().flatten() {
                    let c = counts.entry(key).or_insert(0);
                    *c += 1;
                    if *c > max_mult {
                        max_mult = *c;
                    }
                }
                max_mult.max(1)
            };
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
            initial_estimate: None,
            batch_target_rows: batch_target_rows.max(1),
            scan_budget,
            next_batch_index: 0,
        };
        futures::stream::try_unfold(state, |mut state| async move {
            let initial_estimate = match state.initial_estimate {
                Some(est) => est,
                None => {
                    let est = state
                        .row_stream
                        .initial_fragment_estimate(&state.scan_budget)
                        .await;
                    state.initial_estimate = Some(est);
                    est
                }
            };
            let needs_probe = initial_estimate
                .is_some_and(|(_, est)| est.baseline.unknown_bytes > 0)
                && !state.scan_budget.is_measured();
            let mut probe = if needs_probe {
                state.scan_budget.probe_or_wait().await
            } else {
                None
            };
            let target_rows = state.compute_target_rows(initial_estimate, probe.is_some());
            state.fill_pending(target_rows).await?;
            let Some(mut slice) = state.take_pending(target_rows)? else {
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
                    // so the next batch can probe.
                    drop(probe);
                    state.next_batch_index = batch_index.wrapping_add(1);
                    return Ok(Some((
                        PreparedRowBatch {
                            batch: slice,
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
                        state.pending_rows += tail.num_rows();
                        state.pending_input.push_front(tail);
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
                    state.pending_rows += tail.num_rows();
                    state.pending_input.push_front(tail);
                    slice = slice.slice(0, head_rows);
                    continue;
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
                return Ok(Some((
                    PreparedRowBatch {
                        batch: slice,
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

    use arrow_array::types::Int32Type;
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::ExecutionPlan;
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{array, gen_batch};
    use lance_file::version::LanceFileVersion;

    use super::row_stream::DecodeProbe;
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::io::exec::filtered_read::{
        FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode,
    };
    use crate::session::Session;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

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
}
