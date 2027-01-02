// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Scheduling of multi-partition IVF searches.
//!
//! [`IVFIndex`](super::IVFIndex) is compiled once per sub-index × quantizer
//! pair, but the work of a multi-partition search that does not touch vectors
//! (prepare windows, chunking, channels, CPU-pool dispatch, early stop) is the
//! same for all of them. It is compiled once here, against
//! [`PartitionSearchSource`]. The per-partition scoring behind
//! [`PreparedPartition`] and [`BatchPartition`] stays monomorphized; the
//! boundary costs one virtual call per probed partition, not per vector.

use std::any::Any;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt32Array};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::future::BoxFuture;
use futures::{Stream, StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::vector::graph::OrderedNode;
use lance_index::vector::storage::{QueryScratch, QueryScratchPool, RabitRawQueryContext};
use lance_index::vector::{PartitionSearchControl, Query, VECTOR_RESULT_SCHEMA};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::rabit_scan::{self, DeclinedFastOutcome, RabitIndex, RabitScan, RabitScanContext};
use super::{
    GLOBAL_TOPK_CHUNK_BYTES, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS, GLOBAL_TOPK_INLINE_HEAP_LEN,
    SCORING_TASK_BYTES, STREAMING_SEARCH_BATCH_SIZE, balanced_byte_ranges, global_heap_to_batch,
    merge_topk_heaps,
};
use crate::index::PreFilter;
use crate::index::vector::ivf::search_memory::{
    AbortOnDropHandle, AdmittedPartition, PartitionLoadMode, PartitionReservation,
    admit_partitions, current_search_stop_notify, search_memory, with_partition_memory,
};

#[cfg(test)]
pub(super) mod test_observation;

/// A partition loaded and filtered for one query, ready to score on the CPU
/// pool. It pins the partition's storage until it is scored or dropped.
pub(super) trait PreparedPartition: Send {
    /// Bytes of partition storage this value keeps alive.
    fn size_bytes(&self) -> usize;

    #[cfg(test)]
    fn pinned_size_bytes(&self) -> usize {
        self.size_bytes()
    }

    #[cfg(test)]
    fn observation(&self) -> Option<test_observation::PreparedProbe> {
        None
    }

    /// The partition's top `k * refine_factor` rows for the query.
    fn search(
        self: Box<Self>,
        metrics: &dyn MetricsCollector,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch>;

    /// Push the partition's candidates into a heap shared across partitions.
    fn accumulate_topk(
        self: Box<Self>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()>;
}

/// A partition loaded once for a batch of queries; each probing query scores
/// it into its own heap.
pub(super) trait BatchPartition: Send + Sync {
    fn accumulate_topk(
        &self,
        query: &Arc<Query>,
        dist_q_c: f32,
        raw_query_context: Option<&Arc<RabitRawQueryContext>>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()>;
}

/// What the search schedulers need from an IVF index.
pub(super) trait PartitionSearchSource: Send + Sync + 'static {
    /// Load and filter one partition for `query`. With `wait_for_prefilter`
    /// the prefilter wait is overlapped with the partition load; without it
    /// the caller must have waited already.
    #[allow(clippy::too_many_arguments)]
    fn prepare_scored_partition(
        self: Arc<Self>,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        wait_for_prefilter: bool,
    ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>>;

    /// Load and filter one partition for a batch of queries. The prefilter
    /// must be ready.
    fn load_batch_partition(
        self: Arc<Self>,
        partition_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>>;

    fn validate_partition_ids(
        &self,
        _partitions: &UInt32Array,
        _range: Range<usize>,
    ) -> Result<()> {
        Ok(())
    }

    fn raw_query_context(&self, query: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>>;

    fn scratch_pool(&self) -> Arc<QueryScratchPool>;
}

/// The native RaBitQ scan an IVF_RQ index (flat sub-index) may delegate to.
pub(super) struct NativeRabitScan {
    pub(super) index: Arc<dyn Any + Send + Sync>,
    pub(super) strategy: Arc<dyn RabitScan>,
}

/// The arguments of [`VectorIndex::search_partitions`](crate::index::vector::VectorIndex::search_partitions).
pub(super) struct PartitionSearchRequest {
    pub(super) query: Query,
    pub(super) partitions: Arc<UInt32Array>,
    pub(super) q_c_dists: Arc<Float32Array>,
    pub(super) start_idx: usize,
    pub(super) end_idx: usize,
    pub(super) pre_filter: Arc<dyn PreFilter>,
    pub(super) control: Option<Arc<dyn PartitionSearchControl>>,
    pub(super) metrics: Arc<dyn MetricsCollector>,
    pub(super) preloaded_probes: usize,
}

struct PreparedProbe {
    partition: Box<dyn PreparedPartition>,
    reservation: Option<Arc<PartitionReservation>>,
}

impl PreparedProbe {
    fn search(
        self,
        metrics: &dyn MetricsCollector,
        scratch: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        let Self {
            partition,
            reservation: _reservation,
        } = self;
        partition.search(metrics, scratch)
    }

    fn accumulate_topk(
        self,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        scratch: &mut QueryScratch,
        metrics: &dyn MetricsCollector,
    ) -> Result<()> {
        let Self {
            partition,
            reservation: _reservation,
        } = self;
        partition.accumulate_topk(heap, scratch, metrics)
    }
}

/// Pull prepared partitions off `prepared` until their pinned storage reaches
/// `chunk_bytes` or the chunk holds [`GLOBAL_TOPK_CHUNK_MAX_PARTITIONS`],
/// always taking at least one. An admission stall ends a nonempty chunk so it
/// can be scored before the next reservation. `None` means the stream ended.
async fn next_scoring_chunk<St>(
    prepared: &mut St,
    chunk_bytes: usize,
) -> Option<Result<Vec<PreparedProbe>>>
where
    St: Stream<Item = Result<Option<PreparedProbe>>> + Unpin,
{
    let mut bytes = 0;
    next_admitted_chunk(prepared, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS, |probe| {
        bytes += probe.partition.size_bytes();
        bytes >= chunk_bytes
    })
    .await
}

/// An admission stall must flush any loaded partitions before waiting for
/// more space: scoring this chunk can be the only way to release capacity.
async fn next_admitted_chunk<T>(
    prepared: &mut (impl Stream<Item = Result<Option<T>>> + Unpin),
    max_partitions: usize,
    mut reached_limit: impl FnMut(&T) -> bool,
) -> Option<Result<Vec<T>>> {
    let mut chunk = Vec::new();
    while chunk.len() < max_partitions {
        match prepared.next().await {
            Some(Ok(Some(prepared))) => {
                let full = reached_limit(&prepared);
                chunk.push(prepared);
                if full {
                    break;
                }
            }
            Some(Ok(None)) if chunk.is_empty() => continue,
            Some(Err(err)) => return Some(Err(err)),
            Some(Ok(None)) | None => break,
        }
    }
    if chunk.is_empty() {
        None
    } else {
        Some(Ok(chunk))
    }
}

/// Score small single-task chunks inline instead of paying CPU-pool dispatch
/// overhead (~100-600us on large-core-count machines).
const INLINE_SCORING_BYTES: usize = 512 * 1024;

/// Scores `chunk` into `heap` on the CPU pool. A chunk holding enough
/// prepared bytes (see [`SCORING_TASK_BYTES`]) is split over concurrent
/// tasks with heaps of their own, merged back to the `heap_capacity` best.
async fn score_chunk(
    chunk: Vec<PreparedProbe>,
    mut heap: BinaryHeap<OrderedNode<u64>>,
    heap_capacity: usize,
    max_tasks: usize,
    scratch_pool: Arc<QueryScratchPool>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<BinaryHeap<OrderedNode<u64>>> {
    let bytes: Vec<usize> = chunk
        .iter()
        .map(|prepared| prepared.partition.size_bytes())
        .collect();
    let total_bytes: usize = bytes.iter().sum();
    let task_bytes = *SCORING_TASK_BYTES;
    #[cfg(test)]
    let task_bytes = test_observation::current()
        .and_then(|trace| trace.task_bytes)
        .unwrap_or(task_bytes);
    let ranges = balanced_byte_ranges(&bytes, task_bytes, max_tasks);
    #[cfg(test)]
    test_observation::record_chunk(chunk.iter().map(|probe| probe.partition.as_ref()), &ranges);
    if ranges.is_empty() {
        return Ok(heap);
    }
    if ranges.len() == 1 && total_bytes <= INLINE_SCORING_BYTES {
        scratch_pool.with_scratch(|scratch| -> Result<()> {
            for prepared in chunk {
                prepared.accumulate_topk(&mut heap, scratch, metrics.as_ref())?;
            }
            Ok(())
        })?;
        return Ok(heap);
    }
    #[cfg(test)]
    if ranges.len() > 1 {
        super::PARALLEL_SCORING_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut chunk = chunk.into_iter();
    let mut first_heap = Some(heap);
    let tasks: Vec<_> = ranges
        .into_iter()
        .map(|range| {
            let group: Vec<_> = chunk.by_ref().take(range.len()).collect();
            let mut heap = first_heap.take().unwrap_or_default();
            let scratch_pool = scratch_pool.clone();
            let metrics = metrics.clone();
            let queued = Instant::now();
            spawn_cpu(move || -> Result<BinaryHeap<OrderedNode<u64>>> {
                metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                scratch_pool.with_scratch(|scratch| -> Result<()> {
                    for prepared in group {
                        prepared.accumulate_topk(&mut heap, scratch, metrics.as_ref())?;
                    }
                    Ok(())
                })?;
                Ok(heap)
            })
        })
        .collect();
    let heaps = futures::future::try_join_all(tasks).await?;
    Ok(merge_topk_heaps(heaps, heap_capacity))
}

enum PreparedProbeOutcome {
    Ready(PreparedProbe),
    FallbackWhole(usize),
}

enum ProbeSlot<F> {
    Pending(Pin<Box<F>>),
    Ready(Result<PreparedProbeOutcome>),
}

/// Drives all admitted probe futures concurrently inside one task
/// without per-probe `tokio::spawn` allocations, while draining ready
/// probes in strict probe order.
struct OrderedProbeBatch<F> {
    slots: VecDeque<ProbeSlot<F>>,
}

impl<F> OrderedProbeBatch<F>
where
    F: Future<Output = Result<PreparedProbeOutcome>>,
{
    fn new(futures: impl IntoIterator<Item = F>) -> Self {
        let slots = futures
            .into_iter()
            .map(|f| ProbeSlot::Pending(Box::pin(f)))
            .collect();
        Self { slots }
    }

    fn clear(&mut self) {
        self.slots.clear();
    }

    fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Advances every `Pending` slot once per pass through its first
    /// suspension point so cold siblings behind a warm prefix submit
    /// `ScanScheduler` I/O before synchronous warm scoring starts.
    fn poll_all_pending(&mut self, cx: &mut Context<'_>) {
        for slot in &mut self.slots {
            if let ProbeSlot::Pending(fut) = slot
                && let Poll::Ready(outcome) = fut.as_mut().poll(cx)
            {
                *slot = ProbeSlot::Ready(outcome);
            }
        }
    }

    async fn drive_pending(&mut self) {
        std::future::poll_fn(|cx| {
            self.poll_all_pending(cx);
            Poll::<()>::Pending
        })
        .await;
    }

    /// Deterministic chunked drain for `shared_heap`: accumulates
    /// contiguous front `Ready` probes until `chunk_bytes` or
    /// `max_partitions` is reached, `FallbackWhole` is encountered, or
    /// the admitted batch ends. Because `PreparedPartition::size_bytes`
    /// uses immutable partition weights, chunk boundaries and
    /// `balanced_byte_ranges` splits are invariant to S3/cache
    /// readiness timing.
    async fn next_shared_chunk(
        &mut self,
        chunk_bytes: usize,
        max_partitions: usize,
    ) -> Result<Option<(Vec<PreparedProbe>, Option<usize>)>> {
        let mut accumulated = Vec::new();
        let mut accumulated_bytes = 0usize;
        std::future::poll_fn(|cx| {
            if self.slots.is_empty() {
                return if accumulated.is_empty() {
                    Poll::Ready(Ok(None))
                } else {
                    Poll::Ready(Ok(Some((std::mem::take(&mut accumulated), None))))
                };
            }
            self.poll_all_pending(cx);
            if let Some(err_idx) = self
                .slots
                .iter()
                .position(|slot| matches!(slot, ProbeSlot::Ready(Err(_))))
            {
                let Some(ProbeSlot::Ready(Err(err))) = self.slots.remove(err_idx) else {
                    unreachable!()
                };
                self.slots.clear();
                accumulated.clear();
                return Poll::Ready(Err(err));
            }
            while matches!(self.slots.front(), Some(ProbeSlot::Ready(_))) {
                let Some(ProbeSlot::Ready(Ok(outcome))) = self.slots.pop_front() else {
                    unreachable!()
                };
                match outcome {
                    PreparedProbeOutcome::Ready(prepared) => {
                        accumulated_bytes =
                            accumulated_bytes.saturating_add(prepared.partition.size_bytes());
                        accumulated.push(prepared);
                        if accumulated_bytes >= chunk_bytes || accumulated.len() >= max_partitions {
                            return Poll::Ready(Ok(Some((std::mem::take(&mut accumulated), None))));
                        }
                    }
                    PreparedProbeOutcome::FallbackWhole(probe) => {
                        self.slots.clear();
                        return Poll::Ready(Ok(Some((
                            std::mem::take(&mut accumulated),
                            Some(probe),
                        ))));
                    }
                }
            }
            if self.slots.is_empty() {
                Poll::Ready(Ok(Some((std::mem::take(&mut accumulated), None))))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    async fn next_streaming_batch(
        &mut self,
        fail_fast_on_any_error: bool,
        max_batch: usize,
    ) -> Result<Option<(Vec<PreparedProbe>, Option<usize>)>> {
        let max_batch = max_batch.max(1);
        std::future::poll_fn(|cx| {
            if self.slots.is_empty() {
                return Poll::Ready(Ok(None));
            }
            self.poll_all_pending(cx);
            if fail_fast_on_any_error
                && let Some(err_idx) = self
                    .slots
                    .iter()
                    .position(|slot| matches!(slot, ProbeSlot::Ready(Err(_))))
            {
                let Some(ProbeSlot::Ready(Err(err))) = self.slots.remove(err_idx) else {
                    unreachable!()
                };
                self.slots.clear();
                return Poll::Ready(Err(err));
            }
            if !matches!(self.slots.front(), Some(ProbeSlot::Ready(_))) {
                return Poll::Pending;
            }
            let mut ready = Vec::new();
            let mut fallback = None;
            while ready.len() < max_batch && matches!(self.slots.front(), Some(ProbeSlot::Ready(_)))
            {
                match self.slots.pop_front() {
                    Some(ProbeSlot::Ready(Ok(PreparedProbeOutcome::Ready(prepared)))) => {
                        ready.push(prepared);
                    }
                    Some(ProbeSlot::Ready(Ok(PreparedProbeOutcome::FallbackWhole(probe)))) => {
                        fallback = Some(probe);
                        self.slots.clear();
                        break;
                    }
                    Some(ProbeSlot::Ready(Err(err))) => {
                        if ready.is_empty() {
                            self.slots.clear();
                            return Poll::Ready(Err(err));
                        }
                        self.slots.push_front(ProbeSlot::Ready(Err(err)));
                        break;
                    }
                    _ => unreachable!(),
                }
            }
            Poll::Ready(Ok(Some((ready, fallback))))
        })
        .await
    }
}

struct AbortOnDropStream<S> {
    inner: S,
    producer: AbortOnDropHandle<()>,
    pull_notify: Option<Arc<tokio::sync::Notify>>,
    in_flight_request: bool,
    finished: bool,
}

impl<S: Stream<Item = DataFusionResult<RecordBatch>> + Unpin> Stream for AbortOnDropStream<S> {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.as_mut().get_mut();
        if this.finished {
            return std::task::Poll::Ready(None);
        }
        if let Some(notify) = &this.pull_notify
            && !this.in_flight_request
        {
            this.in_flight_request = true;
            notify.notify_one();
        }
        match std::pin::Pin::new(&mut this.inner).poll_next(cx) {
            std::task::Poll::Ready(Some(item)) => {
                this.in_flight_request = false;
                std::task::Poll::Ready(Some(item))
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(None) => {
                // Join the producer before returning EOF so a producer panic surfaces as
                // an execution error instead of silently truncating results.
                match std::future::Future::poll(std::pin::Pin::new(&mut this.producer), cx) {
                    std::task::Poll::Pending => std::task::Poll::Pending,
                    std::task::Poll::Ready(Ok(())) => {
                        this.finished = true;
                        std::task::Poll::Ready(None)
                    }
                    std::task::Poll::Ready(Err(join_err)) => {
                        this.finished = true;
                        std::task::Poll::Ready(Some(Err(DataFusionError::Execution(format!(
                            "partition search producer task failed: {join_err}"
                        )))))
                    }
                }
            }
        }
    }
}

async fn wait_for_stop(
    control: Option<&Arc<dyn PartitionSearchControl>>,
    stop_notify: Option<&Arc<tokio::sync::Notify>>,
) {
    let Some(control) = control else {
        return std::future::pending::<()>().await;
    };
    if control.should_stop() {
        return;
    }
    let Some(notify) = stop_notify else {
        return std::future::pending::<()>().await;
    };
    loop {
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if control.should_stop() {
            return;
        }
        notified.await;
    }
}

pub(super) async fn search_partitions(
    source: Arc<dyn PartitionSearchSource>,
    supports_global_topk_heap: bool,
    native_rabit_scan: Option<NativeRabitScan>,
    request: PartitionSearchRequest,
) -> Result<SendableRecordBatchStream> {
    let PartitionSearchRequest {
        query,
        partitions,
        q_c_dists,
        start_idx,
        end_idx,
        pre_filter,
        control,
        metrics,
        preloaded_probes,
    } = request;
    if partitions.len() != q_c_dists.len() {
        return Err(Error::invalid_input(format!(
            "partition count {} does not match centroid distance count {}",
            partitions.len(),
            q_c_dists.len()
        )));
    }
    if start_idx > end_idx || end_idx > partitions.len() {
        return Err(Error::invalid_input(format!(
            "invalid partition search range [{start_idx}, {end_idx}) for {} partitions",
            partitions.len()
        )));
    }

    let prepare_parallelism = get_num_compute_intensive_cpus().max(1);
    let memory = search_memory();
    let stop_notify = current_search_stop_notify();
    #[cfg(test)]
    let observation = test_observation::current();
    let raw_query_context = source.raw_query_context(&query.key)?;

    let shared_heap = control.is_none() && supports_global_topk_heap;
    if shared_heap {
        if native_rabit_scan.is_some() {
            let factor = query.refine_factor.unwrap_or(1);
            if factor == 0 {
                return Err(Error::invalid_input(
                    "refine_factor must be positive, got refine_factor=0",
                ));
            }
            query.k.checked_mul(factor as usize).ok_or_else(|| {
                Error::invalid_input(format!(
                    "RaBitQ candidate count overflow: k={}, refine_factor={factor}",
                    query.k
                ))
            })?;
        }
        {
            let _wait_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::PrefilterWait);
            pre_filter.wait_for_ready().await?;
        }
        if pre_filter.selects_nothing() {
            source.validate_partition_ids(&partitions, start_idx..end_idx)?;
            if preloaded_probes > 0 {
                let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    stream::once(async move { Ok(empty) }),
                )));
            }
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                VECTOR_RESULT_SCHEMA.clone(),
                stream::empty(),
            )));
        }
    }

    let mut declined_fast = None;
    // The optional strategy schedules its own prefetch. Under a task memory
    // limit it runs only if it prepares through the context's probe admission;
    // otherwise the native scorer below admits every preparation.
    if supports_global_topk_heap
        && let Some(NativeRabitScan { index, strategy }) = native_rabit_scan
        && let Ok(index) = index.downcast::<RabitIndex>()
    {
        let context = Arc::new(RabitScanContext::new(
            index,
            raw_query_context.clone(),
            query.clone(),
            partitions.clone(),
            q_c_dists.clone(),
            start_idx..end_idx,
            pre_filter.clone(),
            metrics.clone(),
            memory.clone(),
        ));
        let runs_strategy = memory.is_none() || strategy.prepares_admitted_probes();
        if let Some(control) = &control {
            if control.should_stop() {
                return Ok(Box::pin(RecordBatchStreamAdapter::new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    stream::empty(),
                )));
            }
            let factor = query.refine_factor.unwrap_or(1);
            if factor == 0 {
                return Err(Error::invalid_input(
                    "refine_factor must be positive, got 0",
                ));
            }
            let candidate_limit = query.k.checked_mul(factor as usize).ok_or_else(|| {
                Error::invalid_input(format!(
                    "RaBitQ candidate count overflow: k={}, refine_factor={factor}",
                    query.k
                ))
            })?;
            if runs_strategy
                && let Some(batches) = strategy.search_partition_stream(context.clone())?
            {
                let controlled = rabit_scan::controlled_partition_stream(
                    batches,
                    end_idx - start_idx,
                    candidate_limit,
                    control.clone(),
                )?;
                let schema = controlled.schema();
                if memory.is_some() {
                    // Run each polled strategy probe to completion on an independent
                    // task so downstream backpressure in a merged multi-segment stream
                    // cannot pin a live reservation (such as an exclusive oversized
                    // slot) across unrelated queries. Demand-driven signaling keeps at
                    // most one probe in flight, starts preparation only when polled,
                    // and aborts cleanly on stream drop.
                    let (batch_tx, batch_rx) = mpsc::channel::<DataFusionResult<RecordBatch>>(1);
                    let pull_notify = Arc::new(tokio::sync::Notify::new());
                    let producer_notify = pull_notify.clone();
                    let producer_control = control.clone();
                    let producer_stop_notify = stop_notify.clone();
                    let producer = AbortOnDropHandle::spawn(async move {
                        let mut controlled = controlled;
                        loop {
                            let pulled = tokio::select! {
                                biased;
                                _ = batch_tx.closed() => false,
                                _ = wait_for_stop(
                                    Some(&producer_control),
                                    producer_stop_notify.as_ref(),
                                ) => false,
                                _ = producer_notify.notified() => true,
                            };
                            if !pulled || producer_control.should_stop() {
                                return;
                            }
                            let next = tokio::select! {
                                biased;
                                _ = batch_tx.closed() => return,
                                item = controlled.next() => item,
                            };
                            let Some(item) = next else {
                                return;
                            };
                            let is_err = item.is_err();
                            if batch_tx.send(item).await.is_err() || is_err {
                                return;
                            }
                        }
                    });
                    return Ok(Box::pin(RecordBatchStreamAdapter::new(
                        schema,
                        AbortOnDropStream {
                            inner: ReceiverStream::new(batch_rx),
                            producer,
                            pull_notify: Some(pull_notify),
                            in_flight_request: false,
                            finished: false,
                        },
                    )));
                }
                return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, controlled)));
            }
        } else if runs_strategy && let Some(batch) = strategy.search(context.clone()).await? {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                VECTOR_RESULT_SCHEMA.clone(),
                stream::once(async move { Ok(batch) }),
            )));
        }
        if query.k > 0 && context.supports_fast_signs() {
            declined_fast = Some(context);
        }
    }
    #[cfg(test)]
    if observation.as_ref().is_some_and(|trace| trace.force_whole) {
        declined_fast = None;
    }

    let prepare_source = source.clone();
    let prepare_metrics = metrics.clone();
    let shared_query = Arc::new(query.clone());

    if let Some(base_memory) = memory {
        let load_mode = if declined_fast.is_some() {
            PartitionLoadMode::FastSigns { shared_heap }
        } else {
            PartitionLoadMode::Native
        };
        let fast_memory = base_memory.with_mode(load_mode);
        let native_memory = base_memory.with_mode(PartitionLoadMode::Native);

        #[allow(clippy::too_many_arguments)]
        async fn prepare_governed_probe(
            probe: usize,
            partition_id: usize,
            dist_q_c: f32,
            reservation: Arc<PartitionReservation>,
            source: Arc<dyn PartitionSearchSource>,
            metrics: Arc<dyn MetricsCollector>,
            query: Arc<Query>,
            pre_filter: Arc<dyn PreFilter>,
            raw_query: Option<Arc<RabitRawQueryContext>>,
            fast: Option<Arc<RabitScanContext>>,
            shared_heap: bool,
            #[cfg(test)] observation: Option<Arc<test_observation::SearchTrace>>,
        ) -> Result<PreparedProbeOutcome> {
            let outcome = with_partition_memory(Some(reservation.clone()), async {
                if let Some(context) = fast {
                    match context
                        .prepare_declined_fast(partition_id, query.clone(), dist_q_c, shared_heap)
                        .await?
                    {
                        DeclinedFastOutcome::Ready(prepared) => {
                            let partition: Box<dyn PreparedPartition> = Box::new(prepared);
                            return Ok::<_, Error>(Some(partition));
                        }
                        DeclinedFastOutcome::NeedsWholePartition => {
                            return Ok(None);
                        }
                        DeclinedFastOutcome::AlreadyNative => {}
                    }
                }
                let fut = source.prepare_scored_partition(
                    partition_id,
                    query,
                    dist_q_c,
                    pre_filter,
                    metrics,
                    raw_query,
                    !shared_heap,
                );
                #[cfg(test)]
                let fut = test_observation::observe_prepare(observation, partition_id, fut);
                Ok(Some(fut.await?))
            })
            .await;
            match outcome {
                Ok(Some(partition)) => Ok(PreparedProbeOutcome::Ready(PreparedProbe {
                    partition,
                    reservation: Some(reservation),
                })),
                Ok(None) => {
                    drop(reservation);
                    Ok(PreparedProbeOutcome::FallbackWhole(probe))
                }
                Err(err) => {
                    let retry_alone = reservation.take_eviction_sibling_conflict();
                    drop(reservation);
                    if retry_alone {
                        Ok(PreparedProbeOutcome::FallbackWhole(probe))
                    } else {
                        Err(err)
                    }
                }
            }
        }

        if shared_heap {
            let heap_capacity = query.k * query.refine_factor.unwrap_or(1) as usize;
            let max_scoring_tasks = match query.query_parallelism {
                1 => 1,
                n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
                _ => get_num_compute_intensive_cpus(),
            };
            let batch_cap = prepare_parallelism.clamp(1, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS);
            #[cfg(test)]
            let batch_cap = observation
                .as_ref()
                .and_then(|trace| trace.streaming_batch_cap)
                .unwrap_or(batch_cap)
                .max(1);
            let chunk_bytes = *GLOBAL_TOPK_CHUNK_BYTES;
            #[cfg(test)]
            let chunk_bytes = test_observation::current()
                .and_then(|trace| trace.chunk_bytes)
                .unwrap_or(chunk_bytes);
            let mut heap = BinaryHeap::new();
            let mut next_idx = start_idx;

            while next_idx < end_idx {
                let mut admitted = Vec::with_capacity(batch_cap);
                let first_part = partitions.value(next_idx) as usize;
                let first_res = fast_memory.reserve(first_part).await.map_err(Error::from)?;
                admitted.push((next_idx, first_part, q_c_dists.value(next_idx), first_res));
                next_idx += 1;

                while next_idx < end_idx && admitted.len() < batch_cap {
                    let part_id = partitions.value(next_idx) as usize;
                    match fast_memory
                        .try_reserve(part_id)
                        .await
                        .map_err(Error::from)?
                    {
                        Some(res) => {
                            admitted.push((next_idx, part_id, q_c_dists.value(next_idx), res));
                            next_idx += 1;
                        }
                        None => break,
                    }
                }
                let admitted_end = next_idx;

                // Spawn admitted prepare+score onto an independent task so live
                // reservations always finish and release even if a merged
                // multi-segment stream pauses downstream polling. Stream-consume
                // from the front so a finished probe scores and drops its pool
                // and read-budget reservations immediately without waiting on
                // slower siblings.
                let batch_source = prepare_source.clone();
                let batch_metrics = prepare_metrics.clone();
                let batch_query = shared_query.clone();
                let batch_pre_filter = pre_filter.clone();
                let batch_raw_query = raw_query_context.clone();
                let batch_fast = declined_fast.clone();
                let scratch_pool = source.scratch_pool();
                #[cfg(test)]
                let batch_observation = observation.clone();

                let batch_fut = async move {
                    let mut in_flight = OrderedProbeBatch::new(admitted.into_iter().map(
                        |(probe, part_id, dist_q_c, reservation)| {
                            let task_source = batch_source.clone();
                            let task_metrics = batch_metrics.clone();
                            let task_query = batch_query.clone();
                            let task_pre_filter = batch_pre_filter.clone();
                            let task_raw_query = batch_raw_query.clone();
                            let task_fast = batch_fast.clone();
                            #[cfg(test)]
                            let task_observation = batch_observation.clone();
                            prepare_governed_probe(
                                probe,
                                part_id,
                                dist_q_c,
                                reservation,
                                task_source,
                                task_metrics,
                                task_query,
                                task_pre_filter,
                                task_raw_query,
                                task_fast,
                                true,
                                #[cfg(test)]
                                task_observation,
                            )
                        },
                    ));

                    let mut heap = heap;
                    let mut fallback = None;
                    let mut pending_chunk = in_flight
                        .next_shared_chunk(chunk_bytes, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS)
                        .await?;
                    while let Some((chunk, fb)) = pending_chunk {
                        if fb.is_some() {
                            if !chunk.is_empty() {
                                heap = score_chunk(
                                    chunk,
                                    heap,
                                    heap_capacity,
                                    max_scoring_tasks,
                                    scratch_pool.clone(),
                                    batch_metrics.clone(),
                                )
                                .await?;
                            }
                            fallback = fb;
                            break;
                        }
                        if in_flight.is_empty() {
                            if !chunk.is_empty() {
                                heap = score_chunk(
                                    chunk,
                                    heap,
                                    heap_capacity,
                                    max_scoring_tasks,
                                    scratch_pool.clone(),
                                    batch_metrics.clone(),
                                )
                                .await?;
                            }
                            break;
                        }
                        let (scored_heap, next_chunk) = tokio::try_join!(
                            score_chunk(
                                chunk,
                                heap,
                                heap_capacity,
                                max_scoring_tasks,
                                scratch_pool.clone(),
                                batch_metrics.clone(),
                            ),
                            in_flight
                                .next_shared_chunk(chunk_bytes, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS,),
                        )?;
                        heap = scored_heap;
                        pending_chunk = next_chunk;
                    }

                    Ok::<_, Error>((heap, fallback))
                };
                #[cfg(test)]
                let batch_fut = {
                    let batch_obs_scope = observation.clone();
                    async move {
                        if let Some(obs) = batch_obs_scope {
                            return obs.scope(batch_fut).await;
                        }
                        batch_fut.await
                    }
                };
                let (updated_heap, fallback_probe) =
                    AbortOnDropHandle::spawn(batch_fut).await.map_err(|err| {
                        Error::internal(format!("partition search task failed: {err}"))
                    })??;

                heap = updated_heap;

                if let Some(fallback_idx) = fallback_probe {
                    let part_id = partitions.value(fallback_idx) as usize;
                    let dist_q_c = q_c_dists.value(fallback_idx);
                    let res = native_memory.reserve(part_id).await.map_err(Error::from)?;
                    let fb_source = prepare_source.clone();
                    let fb_metrics = prepare_metrics.clone();
                    let fb_query = shared_query.clone();
                    let fb_pre_filter = pre_filter.clone();
                    let fb_raw_query = raw_query_context.clone();
                    let scratch_pool = source.scratch_pool();
                    #[cfg(test)]
                    let fb_observation = observation.clone();

                    let fb_fut = async move {
                        let fut = fb_source.prepare_scored_partition(
                            part_id,
                            fb_query,
                            dist_q_c,
                            fb_pre_filter,
                            fb_metrics.clone(),
                            fb_raw_query,
                            false,
                        );
                        #[cfg(test)]
                        let fut = test_observation::observe_prepare(fb_observation, part_id, fut);
                        let partition = with_partition_memory(Some(res.clone()), fut).await?;
                        score_chunk(
                            vec![PreparedProbe {
                                partition,
                                reservation: Some(res),
                            }],
                            heap,
                            heap_capacity,
                            max_scoring_tasks,
                            scratch_pool,
                            fb_metrics,
                        )
                        .await
                    };
                    #[cfg(test)]
                    let fb_fut = {
                        let fb_obs_scope = observation.clone();
                        async move {
                            if let Some(obs) = fb_obs_scope {
                                return obs.scope(fb_fut).await;
                            }
                            fb_fut.await
                        }
                    };
                    heap = AbortOnDropHandle::spawn(fb_fut).await.map_err(|err| {
                        Error::internal(format!("partition fallback task failed: {err}"))
                    })??;
                    next_idx = fallback_idx + 1;
                } else {
                    next_idx = admitted_end;
                }
            }

            let batch = if heap.len() <= GLOBAL_TOPK_INLINE_HEAP_LEN {
                global_heap_to_batch(heap, metrics.as_ref())?
            } else {
                let result_metrics = metrics.clone();
                let queued = Instant::now();
                spawn_cpu(move || {
                    result_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                    global_heap_to_batch(heap, result_metrics.as_ref())
                })
                .await?
            };

            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                VECTOR_RESULT_SCHEMA.clone(),
                stream::once(async move { Ok(batch) }),
            )));
        }

        // Governed `!shared_heap` (both `control.is_some()` and `control.is_none()`):
        // pull-driven batch execution inside a spawned task tied to stream lifetime.
        // While the downstream stream is alive (even if paused in a merged stream),
        // an admitted partition read runs to completion and releases its reservation
        // before sending on `batch_tx`. Dropping the stream (cancellation) aborts
        // the producer via `AbortOnDropStream` and closes `batch_tx`, immediately
        // dropping any pending FIFO waiter without acquiring oversized reservations.
        let (batch_tx, batch_rx) = mpsc::channel::<DataFusionResult<RecordBatch>>(1);
        let scratch_pool = source.scratch_pool();
        let score_batch_cap = (*STREAMING_SEARCH_BATCH_SIZE).max(1);
        // Match the ungoverned `buffered(prepare_parallelism)` I/O pipeline
        // window (bounded strictly by `fast_memory.try_reserve` under tight
        // memory) while keeping each `spawn_cpu` dispatch bounded by
        // `STREAMING_SEARCH_BATCH_SIZE`. Capping admission at
        // `STREAMING_SEARCH_BATCH_SIZE` creates a mid-search barrier on
        // 32-probe adaptive searches where one high-offset probe stalls the
        // second half behind all concurrent queries.
        let batch_cap = prepare_parallelism.clamp(1, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS);
        #[cfg(test)]
        let batch_cap = observation
            .as_ref()
            .and_then(|trace| trace.streaming_batch_cap)
            .unwrap_or(batch_cap)
            .max(1);

        let producer = AbortOnDropHandle::spawn(async move {
            let mut next_idx = start_idx;
            let fail_fast_on_any_error = control.is_none();
            while next_idx < end_idx {
                if control.as_ref().is_some_and(|c| c.should_stop()) || batch_tx.is_closed() {
                    return;
                }
                // Wait for downstream channel capacity with zero reservations held.
                let has_room = tokio::select! {
                    biased;
                    _ = batch_tx.closed() => false,
                    _ = wait_for_stop(control.as_ref(), stop_notify.as_ref()) => false,
                    permit = batch_tx.reserve() => permit.is_ok(),
                };
                if !has_room || control.as_ref().is_some_and(|c| c.should_stop()) {
                    return;
                }

                let mut admitted = Vec::with_capacity(batch_cap);
                let first_part = partitions.value(next_idx) as usize;
                let first_res = tokio::select! {
                    biased;
                    _ = batch_tx.closed() => return,
                    _ = wait_for_stop(control.as_ref(), stop_notify.as_ref()) => return,
                    res = fast_memory.reserve(first_part) => match res {
                        Ok(res) => res,
                        Err(err) => {
                            let _ = batch_tx.send(Err(err)).await;
                            return;
                        }
                    }
                };
                admitted.push((next_idx, first_part, q_c_dists.value(next_idx), first_res));
                next_idx += 1;

                while next_idx < end_idx && admitted.len() < batch_cap {
                    if control.as_ref().is_some_and(|c| c.should_stop()) || batch_tx.is_closed() {
                        break;
                    }
                    let part_id = partitions.value(next_idx) as usize;
                    match fast_memory.try_reserve(part_id).await {
                        Ok(Some(res)) => {
                            admitted.push((next_idx, part_id, q_c_dists.value(next_idx), res));
                            next_idx += 1;
                        }
                        Ok(None) => break,
                        Err(err) => {
                            drop(admitted);
                            let _ = batch_tx.send(Err(err)).await;
                            return;
                        }
                    }
                }
                if batch_tx.is_closed() {
                    return;
                }
                let admitted_end = next_idx;

                let mut in_flight = OrderedProbeBatch::new(admitted.into_iter().map(
                    |(probe, part_id, dist_q_c, reservation)| {
                        let task_source = prepare_source.clone();
                        let task_metrics = prepare_metrics.clone();
                        let task_query = shared_query.clone();
                        let task_pre_filter = pre_filter.clone();
                        let task_raw_query = raw_query_context.clone();
                        let task_fast = declined_fast.clone();
                        #[cfg(test)]
                        let task_observation = observation.clone();
                        prepare_governed_probe(
                            probe,
                            part_id,
                            dist_q_c,
                            reservation,
                            task_source,
                            task_metrics,
                            task_query,
                            task_pre_filter,
                            task_raw_query,
                            task_fast,
                            false,
                            #[cfg(test)]
                            task_observation,
                        )
                    },
                ));

                let mut all_outputs: Vec<DataFusionResult<RecordBatch>> = Vec::new();
                let mut fallback_probe = None;
                let mut stopped = false;

                loop {
                    let next_batch = tokio::select! {
                        biased;
                        _ = batch_tx.closed() => {
                            in_flight.clear();
                            return;
                        }
                        _ = wait_for_stop(control.as_ref(), stop_notify.as_ref()) => {
                            in_flight.clear();
                            stopped = true;
                            break;
                        }
                        res = in_flight.next_streaming_batch(fail_fast_on_any_error, score_batch_cap) => {
                            match res {
                                Ok(Some(batch)) => batch,
                                Ok(None) => break,
                                Err(err) => {
                                    in_flight.clear();
                                    let _ = batch_tx.send(Err(DataFusionError::from(err))).await;
                                    return;
                                }
                            }
                        }
                    };
                    let (ready_batch, fb) = next_batch;
                    if fb.is_some() {
                        fallback_probe = fb;
                    }

                    if !ready_batch.is_empty() {
                        let scratch_pool = scratch_pool.clone();
                        let search_metrics = prepare_metrics.clone();
                        let search_control = control.clone();
                        let cancel_probe = batch_tx.clone();
                        let queued = Instant::now();
                        let cpu_fut = spawn_cpu(move || {
                            search_metrics
                                .record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                            let mut outputs: Vec<DataFusionResult<RecordBatch>> =
                                Vec::with_capacity(ready_batch.len());
                            let mut local_stopped = false;
                            scratch_pool.with_scratch(|scratch| {
                                for prepared in ready_batch {
                                    if search_control.as_ref().is_some_and(|c| c.should_stop())
                                        || cancel_probe.is_closed()
                                    {
                                        local_stopped = true;
                                        break;
                                    }
                                    match prepared
                                        .search(search_metrics.as_ref(), scratch)
                                        .map_err(DataFusionError::from)
                                    {
                                        Ok(batch) => {
                                            if let Some(c) = search_control.as_ref() {
                                                c.record_batch(&batch);
                                            }
                                            outputs.push(Ok(batch));
                                            if search_control
                                                .as_ref()
                                                .is_some_and(|c| c.should_stop())
                                                || cancel_probe.is_closed()
                                            {
                                                local_stopped = true;
                                                break;
                                            }
                                        }
                                        Err(err) => {
                                            outputs.push(Err(err));
                                            local_stopped = true;
                                            break;
                                        }
                                    }
                                }
                            });
                            Ok::<_, DataFusionError>((outputs, local_stopped))
                        });
                        let search_output = if in_flight.is_empty() {
                            cpu_fut.await
                        } else {
                            tokio::select! {
                                biased;
                                out = cpu_fut => out,
                                _ = in_flight.drive_pending() => unreachable!("drive_pending never completes"),
                            }
                        };

                        let (outputs, local_stopped) = match search_output {
                            Ok(output) => output,
                            Err(err) => {
                                in_flight.clear();
                                let _ = batch_tx.send(Err(err)).await;
                                return;
                            }
                        };
                        all_outputs.extend(outputs);
                        if local_stopped {
                            in_flight.clear();
                            stopped = true;
                            break;
                        }
                    }
                    if fallback_probe.is_some() {
                        break;
                    }
                }

                // All reservations for this chunk are now dropped before sending.
                for output in all_outputs {
                    if batch_tx.send(output).await.is_err() {
                        return;
                    }
                }
                if stopped {
                    return;
                }

                if let Some(fallback_idx) = fallback_probe {
                    if control.as_ref().is_some_and(|c| c.should_stop()) || batch_tx.is_closed() {
                        return;
                    }
                    let part_id = partitions.value(fallback_idx) as usize;
                    let dist_q_c = q_c_dists.value(fallback_idx);
                    let res = tokio::select! {
                        biased;
                        _ = batch_tx.closed() => return,
                        _ = wait_for_stop(control.as_ref(), stop_notify.as_ref()) => return,
                        res = native_memory.reserve(part_id) => match res {
                            Ok(res) => res,
                            Err(err) => {
                                let _ = batch_tx.send(Err(err)).await;
                                return;
                            }
                        }
                    };
                    let fut = prepare_source.clone().prepare_scored_partition(
                        part_id,
                        shared_query.clone(),
                        dist_q_c,
                        pre_filter.clone(),
                        prepare_metrics.clone(),
                        raw_query_context.clone(),
                        true,
                    );
                    #[cfg(test)]
                    let fut = test_observation::observe_prepare(observation.clone(), part_id, fut);
                    let prep_fut = with_partition_memory(Some(res.clone()), fut);
                    let partition = tokio::select! {
                        biased;
                        _ = batch_tx.closed() => {
                            drop(res);
                            return;
                        }
                        _ = wait_for_stop(control.as_ref(), stop_notify.as_ref()) => {
                            drop(res);
                            return;
                        }
                        res_part = prep_fut => match res_part {
                            Ok(partition) => partition,
                            Err(err) => {
                                drop(res);
                                let _ = batch_tx.send(Err(DataFusionError::from(err))).await;
                                return;
                            }
                        }
                    };
                    let prepared = PreparedProbe {
                        partition,
                        reservation: Some(res),
                    };
                    let scratch_pool = scratch_pool.clone();
                    let search_metrics = prepare_metrics.clone();
                    let search_control = control.clone();
                    let queued = Instant::now();
                    let res_batch = spawn_cpu(move || {
                        search_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                        scratch_pool.with_scratch(|scratch| {
                            prepared
                                .search(search_metrics.as_ref(), scratch)
                                .map_err(DataFusionError::from)
                        })
                    })
                    .await;
                    match res_batch {
                        Ok(batch) => {
                            if let Some(c) = search_control.as_ref() {
                                c.record_batch(&batch);
                            }
                            if batch_tx.send(Ok(batch)).await.is_err() {
                                return;
                            }
                        }
                        Err(err) => {
                            let _ = batch_tx.send(Err(err)).await;
                            return;
                        }
                    }
                    next_idx = fallback_idx + 1;
                } else {
                    next_idx = admitted_end;
                }
            }
        });

        return Ok(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            AbortOnDropStream {
                inner: ReceiverStream::new(batch_rx),
                producer,
                pull_notify: None,
                in_flight_request: false,
                finished: false,
            },
        )));
    }

    let probe_ids = partitions.clone();
    let probes = admit_partitions(stream::iter(start_idx..end_idx), None, move |idx| {
        probe_ids.value(*idx) as usize
    });
    let prepare = move |admitted: DataFusionResult<Option<AdmittedPartition<usize>>>| {
        let partitions = partitions.clone();
        let q_c_dists = q_c_dists.clone();
        let source = prepare_source.clone();
        let metrics = prepare_metrics.clone();
        let query = shared_query.clone();
        let pre_filter = pre_filter.clone();
        let raw_query = raw_query_context.clone();
        let fast = declined_fast.clone();
        #[cfg(test)]
        let observation = observation.clone();
        async move {
            let Some(AdmittedPartition { probe, reservation }) = admitted.map_err(Error::from)?
            else {
                return Ok(None);
            };
            let partition_id = partitions.value(probe) as usize;
            let dist_q_c = q_c_dists.value(probe);
            let prepared = async move {
                // A strategy can decline scheduling and still configure a plane cache.
                // Feed eligible signs into the same CPU scheduler as whole partitions.
                if let Some(context) = fast
                    && let DeclinedFastOutcome::Ready(prepared) = context
                        .prepare_declined_fast(partition_id, query.clone(), dist_q_c, shared_heap)
                        .await?
                {
                    return Ok(Box::new(prepared) as Box<dyn PreparedPartition>);
                }
                source
                    .prepare_scored_partition(
                        partition_id,
                        query,
                        dist_q_c,
                        pre_filter,
                        metrics,
                        raw_query,
                        !shared_heap,
                    )
                    .await
            };
            #[cfg(test)]
            let prepared =
                test_observation::observe_prepare(observation, partition_id, Box::pin(prepared));
            let partition = with_partition_memory(reservation.clone(), prepared).await?;
            Ok(Some(PreparedProbe {
                partition,
                reservation,
            }))
        }
    };
    let prepared = probes.map(prepare).buffered(prepare_parallelism).boxed();

    if shared_heap {
        let heap_capacity = query.k * query.refine_factor.unwrap_or(1) as usize;
        // Stream prepared partitions through scoring in chunks rather than
        // collecting all of them first. A prepared partition pins its whole
        // quantized storage, so collecting `nprobes` of them before scoring
        // makes peak memory scale with `nprobes` (a 4096-probe query over a
        // large RQ index pinned hundreds of GiB per index segment). Chunking
        // bounds resident partitions to the prepare window plus two chunks:
        // one being assembled by `next_scoring_chunk` while another is scored.
        // `buffered` preserves the probe order, so the heap accumulates
        // partitions in the same order as before (which decides which of
        // several rows tied at the k-th distance the capped heap keeps).
        let mut prepared = prepared.fuse();
        let chunk_bytes = *GLOBAL_TOPK_CHUNK_BYTES;
        #[cfg(test)]
        let chunk_bytes = test_observation::current()
            .and_then(|trace| trace.chunk_bytes)
            .unwrap_or(chunk_bytes);

        // The limit can exceed the indexed row count. Grow with actual candidates.
        let mut heap = BinaryHeap::new();
        // Score each chunk on the CPU pool while the next chunk prepares (the
        // same overlap `search_partitions_batch` uses): `spawn_cpu` starts the
        // scoring immediately and the async task, never a CPU-pool thread, does
        // the waiting (#7642). The heap is threaded through each chunk so
        // chunks are scored in order, and a scored chunk is dropped before the
        // next one is scored.
        // An explicit single worker (#6475) keeps every chunk on one task and
        // an explicit count caps the split; automatic (0) and -1 use the pool.
        let max_scoring_tasks = match query.query_parallelism {
            1 => 1,
            n if n >= 2 => (n as usize).min(get_num_compute_intensive_cpus()),
            _ => get_num_compute_intensive_cpus(),
        };
        let mut pending = next_scoring_chunk(&mut prepared, chunk_bytes).await;
        while let Some(chunk) = pending {
            let chunk = chunk?;
            let score = score_chunk(
                chunk,
                heap,
                heap_capacity,
                max_scoring_tasks,
                source.scratch_pool(),
                metrics.clone(),
            );
            let (scored, next) =
                futures::join!(score, next_scoring_chunk(&mut prepared, chunk_bytes));
            heap = scored?;
            pending = next;
        }

        // Turning the heap into the result batch is a sort of `k * refine_factor`
        // entries. Below a few thousand that is well under the ~100µs where a
        // `spawn_cpu` dispatch pays for itself, so do it inline and keep the
        // common small-k query at one dispatch (as before the chunked scoring).
        let batch = if heap.len() <= GLOBAL_TOPK_INLINE_HEAP_LEN {
            global_heap_to_batch(heap, metrics.as_ref())?
        } else {
            let result_metrics = metrics.clone();
            let queued = Instant::now();
            spawn_cpu(move || {
                result_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                global_heap_to_batch(heap, result_metrics.as_ref())
            })
            .await?
        };

        return Ok(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream::once(async move { Ok(batch) }),
        )));
    }

    // The prepared channel holds a full search batch so that partitions prepared
    // while the previous batch is being searched are ready for the next greedy
    // drain, instead of serializing producer and consumer through a single slot.
    let (prepared_tx, mut prepared_rx) =
        mpsc::channel::<Result<PreparedProbe>>(*STREAMING_SEARCH_BATCH_SIZE);
    let (batch_tx, batch_rx) = mpsc::channel::<DataFusionResult<RecordBatch>>(1);

    lance_core::utils::tokio::spawn(async move {
        let mut prepared = prepared.try_filter_map(|work| std::future::ready(Ok(work)));
        loop {
            let next = tokio::select! {
                biased;
                _ = prepared_tx.closed() => break,
                next = prepared.next() => next,
            };
            let Some(work) = next else { break };
            let has_error = work.is_err();
            if prepared_tx.send(work).await.is_err() || has_error {
                break;
            }
        }
    });

    let search_metrics = metrics.clone();
    let search_control = control.clone();
    let scratch_pool = source.scratch_pool();
    // Search prepared partitions in batches. Each batch is searched in a single
    // `spawn_cpu` dispatch (amortizing the per-dispatch overhead the single-worker
    // design in #6475 avoided), but the channel `recv`/`send` stay in async code so
    // no CPU-pool thread ever parks on a channel — parking one can deadlock the pool
    // on small hosts (#7642). `should_stop` is checked per partition, so early-stop
    // granularity is unchanged.
    //
    // Batches are formed greedily: wait for one prepared partition, then drain
    // whatever else is already prepared, up to the batch size. Waiting for a full
    // batch instead would delay the first search (and the early-stop feedback it
    // produces) behind up to a whole batch of prepare I/O, which is significant
    // when prepare parallelism is low.
    lance_core::utils::tokio::spawn(async move {
        loop {
            // Stop pulling as soon as the search is done — or the receiver of our
            // results is gone — so the producer stops preparing partitions we
            // would never search.
            if search_control
                .as_ref()
                .is_some_and(|control| control.should_stop())
                || batch_tx.is_closed()
            {
                return;
            }

            let mut prepared_batch = Vec::with_capacity(*STREAMING_SEARCH_BATCH_SIZE);
            let mut prepare_error = None;
            let mut producer_done = false;
            let next = tokio::select! {
                biased;
                _ = batch_tx.closed() => return,
                next = prepared_rx.recv() => next,
            };
            match next {
                Some(Ok(prepared)) => prepared_batch.push(prepared),
                Some(Err(err)) => prepare_error = Some(DataFusionError::from(err)),
                None => producer_done = true,
            }
            while prepare_error.is_none()
                && !producer_done
                && prepared_batch.len() < *STREAMING_SEARCH_BATCH_SIZE
            {
                match prepared_rx.try_recv() {
                    Ok(Ok(prepared)) => prepared_batch.push(prepared),
                    Ok(Err(err)) => {
                        prepare_error = Some(DataFusionError::from(err));
                    }
                    // Nothing else is prepared yet; search what we have rather
                    // than waiting for more.
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        producer_done = true;
                    }
                }
            }

            if !prepared_batch.is_empty() {
                let scratch_pool = scratch_pool.clone();
                let search_metrics = search_metrics.clone();
                let search_control = search_control.clone();
                // `is_closed` is synchronously callable, so a sender clone lets the
                // CPU loop notice a dropped receiver between partitions instead of
                // searching out the whole batch for a cancelled query. (A `select!`
                // on `closed()` would not help here: `spawn_cpu` closures are not
                // cancellable, so abandoning the await leaves the work running.)
                let cancel_probe = batch_tx.clone();
                let queued = Instant::now();
                let search_output = spawn_cpu(move || {
                    search_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                    let mut outputs: Vec<DataFusionResult<RecordBatch>> =
                        Vec::with_capacity(prepared_batch.len());
                    // `stopped` means the whole search should end (an error, an
                    // early-stop signal, or cancellation), not just this batch.
                    let mut stopped = false;
                    scratch_pool.with_scratch(|scratch| {
                        for prepared in prepared_batch {
                            if search_control
                                .as_ref()
                                .is_some_and(|control| control.should_stop())
                                || cancel_probe.is_closed()
                            {
                                stopped = true;
                                break;
                            }
                            match prepared
                                .search(search_metrics.as_ref(), scratch)
                                .map_err(DataFusionError::from)
                            {
                                Ok(batch) => {
                                    if let Some(control) = search_control.as_ref() {
                                        control.record_batch(&batch);
                                    }
                                    outputs.push(Ok(batch));
                                }
                                Err(err) => {
                                    outputs.push(Err(err));
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                    });
                    Ok::<_, DataFusionError>((outputs, stopped))
                })
                .await;

                let (outputs, stopped) = match search_output {
                    Ok(output) => output,
                    // Defensive: the closure always returns Ok (search errors are
                    // captured per partition in `outputs`), so this arm should be
                    // unreachable. Forward and stop rather than drop silently.
                    Err(err) => {
                        let _ = batch_tx.send(Err(err)).await;
                        return;
                    }
                };
                for output in outputs {
                    if batch_tx.send(output).await.is_err() {
                        return;
                    }
                }
                if stopped {
                    return;
                }
            }

            if let Some(err) = prepare_error {
                let _ = batch_tx.send(Err(err)).await;
                return;
            }
            if producer_done {
                return;
            }
        }
    });

    Ok(Box::pin(RecordBatchStreamAdapter::new(
        VECTOR_RESULT_SCHEMA.clone(),
        ReceiverStream::new(batch_rx),
    )))
}

/// One top-k heap per query of a batch.
type QueryHeaps = Vec<BinaryHeap<OrderedNode<u64>>>;

/// Fewest (query, partition) probes a batch scoring task is given when a loaded
/// chunk is split across CPU tasks. A probe costs from about a microsecond (a
/// small flat partition) to far more (a high-dimensional PQ distance table), so
/// this keeps the cheapest tasks above the cost of dispatching them.
const MIN_PROBES_PER_SCORING_TASK: usize = 8;

/// Split `0..probes_per_query.len()` into at most `max_tasks` contiguous query
/// ranges with roughly equal numbers of probes, giving each range at least
/// [`MIN_PROBES_PER_SCORING_TASK`] probes where the chunk has enough. Ranges
/// without probes are omitted.
pub(super) fn balanced_query_ranges(
    probes_per_query: &[usize],
    max_tasks: usize,
) -> Vec<Range<usize>> {
    let total: usize = probes_per_query.iter().sum();
    let task_count = (total / MIN_PROBES_PER_SCORING_TASK).clamp(1, max_tasks.max(1));
    let target = total.div_ceil(task_count);
    let mut ranges = Vec::with_capacity(task_count);
    let mut start = 0;
    let mut probes = 0;
    for (query_index, &count) in probes_per_query.iter().enumerate() {
        probes += count;
        if probes >= target && ranges.len() + 1 < task_count {
            ranges.push(start..query_index + 1);
            start = query_index + 1;
            probes = 0;
        }
    }
    if probes > 0 {
        ranges.push(start..probes_per_query.len());
    }
    ranges
}

pub(super) async fn search_partitions_batch(
    source: Arc<dyn PartitionSearchSource>,
    query: Query,
    partitions_per_query: Vec<Arc<UInt32Array>>,
    q_c_dists_per_query: Vec<Arc<Float32Array>>,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<Vec<RecordBatch>> {
    let query_count = partitions_per_query.len();
    if q_c_dists_per_query.len() != query_count {
        return Err(Error::invalid_input(format!(
            "batch partition search: {query_count} query partition lists but {} distance lists",
            q_c_dists_per_query.len()
        )));
    }
    if query_count == 0 {
        return Ok(Vec::new());
    }
    if !query.key.len().is_multiple_of(query_count) {
        return Err(Error::invalid_input(format!(
            "batch partition search: query key length {} is not divisible by query count {query_count}",
            query.key.len()
        )));
    }
    let dim = query.key.len() / query_count;

    // Per-query immutable search state: the query vector slice and the
    // optional Rabit raw-query context both depend only on the query vector,
    // so compute them once up front rather than per probed partition.
    let mut base_queries = Vec::with_capacity(query_count);
    let mut raw_query_contexts = Vec::with_capacity(query_count);
    for query_index in 0..query_count {
        if partitions_per_query[query_index].len() != q_c_dists_per_query[query_index].len() {
            return Err(Error::invalid_input(format!(
                "batch partition search: query {query_index} has {} partitions but {} distances",
                partitions_per_query[query_index].len(),
                q_c_dists_per_query[query_index].len()
            )));
        }
        let mut single_query = query.clone();
        single_query.key = query.key.slice(query_index * dim, dim);
        raw_query_contexts.push(source.raw_query_context(&single_query.key)?);
        base_queries.push(single_query);
    }
    // Shared across every chunk's scoring dispatch below, so wrap once in an
    // `Arc` instead of cloning the whole `Vec` per chunk.
    let base_queries = base_queries.into_iter().map(Arc::new).collect::<Vec<_>>();
    let base_queries = Arc::new(base_queries);
    let raw_query_contexts = Arc::new(raw_query_contexts);

    // Invert the per-query partition lists so each distinct partition is
    // loaded once and scored against every query that probes it.
    let mut assignments: HashMap<u32, Vec<(usize, f32)>> = HashMap::new();
    for (query_index, (parts, dists)) in partitions_per_query
        .iter()
        .zip(q_c_dists_per_query.iter())
        .enumerate()
    {
        for (part_id, dist_q_c) in parts.values().iter().zip(dists.values().iter()) {
            assignments
                .entry(*part_id)
                .or_default()
                .push((query_index, *dist_q_c));
        }
    }

    {
        let _wait_timer = IndexTimer::new(metrics.as_ref(), IndexTiming::PrefilterWait);
        pre_filter.wait_for_ready().await?;
    }
    if pre_filter.selects_nothing() {
        for parts in &partitions_per_query {
            source.validate_partition_ids(parts, 0..parts.len())?;
        }
        let empty = RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone());
        return Ok(vec![empty; query_count]);
    }

    // Score partitions in a deterministic order. `assignments` is a HashMap,
    // so its iteration order (and hence the order partitions accumulate into
    // each per-query heap) is otherwise arbitrary. When several rows tie at
    // the k-th distance, which one the capped heap keeps depends on insertion
    // order, so a stable partition order is what makes the selected top-k
    // deterministic across runs. (Any of the tied rows is an equally valid
    // k-th neighbor, so this does not affect recall.)
    let mut assignment_list: Vec<(u32, Vec<(usize, f32)>)> = assignments.into_iter().collect();
    assignment_list.sort_by_key(|(part_id, _)| *part_id);

    // Load each distinct partition's storage exactly once (the shared I/O
    // that batch search exists to save), but *stream* the loaded partitions
    // through scoring in chunks rather than materializing them all. A wide
    // batch probes up to `min(query_count * nprobes, num_partitions)` distinct
    // partitions, so collecting every loaded partition before scoring would
    // make peak memory scale with the batch width — up to the whole index.
    // Streaming bounds resident partition storage to the load window plus one
    // chunk. `buffered` preserves the sorted load order above, so scoring order
    // (and thus the k-th-distance tie-break) stays deterministic.
    enum BatchLoadOutcome<P> {
        Loaded(usize, P, Option<Arc<PartitionReservation>>),
        RetryAlone(usize),
    }

    let load_parallelism = get_num_compute_intensive_cpus().max(1);

    // As in scalar search, grow each heap with the candidates actually found.
    let mut heaps: QueryHeaps = vec![BinaryHeap::new(); query_count];

    // Score each chunk on the CPU pool while the next chunk loads. `spawn_cpu`
    // dispatches the scoring immediately and only touches CPU-bound state, so
    // `join!`-ing it with the next chunk pull keeps partition I/O in
    // flight during scoring: the async task, never a CPU-pool thread, does the
    // waiting (#7642), and the load stream is not paused (the pairing `spawn_cpu`'s
    // docs recommend with `buffered`). Scoring stays sequential across chunks —
    // each mutates the same per-query heaps — so a step costs about
    // max(load, score) rather than their sum, and a scored chunk's storage is
    // dropped before the next is scored, keeping peak memory bounded.
    let max_scoring_tasks = get_num_compute_intensive_cpus().max(1);
    let mut probes_per_query = vec![0; query_count];
    let chunk_size = *STREAMING_SEARCH_BATCH_SIZE;
    type BatchScoreChunk = Vec<(
        Box<dyn BatchPartition>,
        Vec<(usize, f32)>,
        Option<Arc<PartitionReservation>>,
    )>;
    let spawn_score_chunk =
        |chunk: Arc<BatchScoreChunk>, heaps: &mut QueryHeaps, probes_per_query: &mut Vec<usize>| {
            probes_per_query.fill(0);
            for (_, probing_queries, _) in chunk.iter() {
                for (query_index, _) in probing_queries {
                    probes_per_query[*query_index] += 1;
                }
            }
            let ranges = balanced_query_ranges(probes_per_query, max_scoring_tasks);
            let mut scoring = Vec::with_capacity(ranges.len());
            for range in ranges {
                let range_heaps: Vec<_> = heaps[range.clone()]
                    .iter_mut()
                    .map(std::mem::take)
                    .collect();
                let chunk = chunk.clone();
                let base_queries = base_queries.clone();
                let raw_query_contexts = raw_query_contexts.clone();
                let scratch_pool = source.scratch_pool();
                let search_metrics = metrics.clone();
                let queued = Instant::now();
                scoring.push(spawn_cpu(move || -> Result<(Range<usize>, QueryHeaps)> {
                    search_metrics.record_timing(IndexTiming::CpuQueueWait, queued.elapsed());
                    let mut range_heaps = range_heaps;
                    scratch_pool.with_scratch(|scratch| -> Result<()> {
                        for (partition, probing_queries, _) in chunk.iter() {
                            // Each partition's probing queries are in ascending order.
                            let start = probing_queries.partition_point(|(q, _)| *q < range.start);
                            let end = probing_queries.partition_point(|(q, _)| *q < range.end);
                            for (query_index, dist_q_c) in &probing_queries[start..end] {
                                partition.accumulate_topk(
                                    &base_queries[*query_index],
                                    *dist_q_c,
                                    raw_query_contexts[*query_index].as_ref(),
                                    &mut range_heaps[*query_index - range.start],
                                    scratch,
                                    search_metrics.as_ref(),
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    Ok((range, range_heaps))
                }));
            }
            scoring
        };

    // Preserve deterministic sorted partition scoring order even when a
    // partition encounters a post-admission cache eviction sibling conflict:
    // score every earlier partition in order, drop the stream (releasing all
    // in-flight sibling reservations), solo-retry and score the conflicted
    // partition in place, then resume streaming from `conflict_idx + 1`.
    let mut next_idx = 0usize;
    while next_idx < assignment_list.len() {
        let mut conflict_idx: Option<usize> = None;
        {
            let load_source = source.clone();
            let load_pre_filter = pre_filter.clone();
            let load_metrics = metrics.clone();
            let remaining: Vec<(usize, u32)> = (next_idx..assignment_list.len())
                .map(|idx| (idx, assignment_list[idx].0))
                .collect();
            // Reserve once per distinct partition, regardless of how many keys probe it.
            let admitted = admit_partitions(stream::iter(remaining), search_memory(), |(_, id)| {
                *id as usize
            });
            let loaded = admitted
                .map(move |admitted| {
                    let source = load_source.clone();
                    let pre_filter = load_pre_filter.clone();
                    let metrics = load_metrics.clone();
                    async move {
                        let Some(AdmittedPartition {
                            probe: (idx, part_id),
                            reservation,
                        }) = admitted.map_err(Error::from)?
                        else {
                            return Ok(None);
                        };
                        let load =
                            source.load_batch_partition(part_id as usize, pre_filter, metrics);
                        match with_partition_memory(reservation.clone(), load).await {
                            Ok(partition) => {
                                Ok(Some(BatchLoadOutcome::Loaded(idx, partition, reservation)))
                            }
                            Err(_)
                                if reservation.as_deref().is_some_and(
                                    PartitionReservation::take_eviction_sibling_conflict,
                                ) =>
                            {
                                drop(reservation);
                                Ok(Some(BatchLoadOutcome::RetryAlone(idx)))
                            }
                            Err(err) => Err(err),
                        }
                    }
                })
                .buffered(load_parallelism)
                .fuse();
            futures::pin_mut!(loaded);

            let mut pending = next_admitted_chunk(&mut loaded, chunk_size, |_| false).await;
            while let Some(chunk) = pending {
                let mut ready = Vec::new();
                for item in chunk? {
                    match item {
                        BatchLoadOutcome::Loaded(idx, partition, reservation) => {
                            ready.push((partition, assignment_list[idx].1.clone(), reservation));
                        }
                        BatchLoadOutcome::RetryAlone(idx) => {
                            conflict_idx = Some(idx);
                            break;
                        }
                    }
                }
                if !ready.is_empty() {
                    let chunk = Arc::new(ready);
                    let scoring = spawn_score_chunk(chunk, &mut heaps, &mut probes_per_query);
                    if conflict_idx.is_some() {
                        for (range, range_heaps) in futures::future::try_join_all(scoring).await? {
                            for (heap, scored_heap) in heaps[range].iter_mut().zip(range_heaps) {
                                *heap = scored_heap;
                            }
                        }
                        break;
                    }
                    let (scored, next) = futures::join!(
                        futures::future::try_join_all(scoring),
                        next_admitted_chunk(&mut loaded, chunk_size, |_| false)
                    );
                    for (range, range_heaps) in scored? {
                        for (heap, scored_heap) in heaps[range].iter_mut().zip(range_heaps) {
                            *heap = scored_heap;
                        }
                    }
                    pending = next;
                } else if conflict_idx.is_some() {
                    break;
                } else {
                    pending = next_admitted_chunk(&mut loaded, chunk_size, |_| false).await;
                }
            }
        }

        if let Some(idx) = conflict_idx {
            let part_id = assignment_list[idx].0;
            let probing_queries = assignment_list[idx].1.clone();
            let solo_memory = search_memory();
            let mut solo_retries = 0usize;
            let (partition, reservation) = loop {
                let reservation = match &solo_memory {
                    Some(memory) => Some(
                        memory
                            .reserve(part_id as usize)
                            .await
                            .map_err(Error::from)?,
                    ),
                    None => None,
                };
                let load = source.clone().load_batch_partition(
                    part_id as usize,
                    pre_filter.clone(),
                    metrics.clone(),
                );
                match with_partition_memory(reservation.clone(), load).await {
                    Ok(partition) => break (partition, reservation),
                    Err(_err)
                        if solo_retries < 2
                            && reservation.as_deref().is_some_and(
                                PartitionReservation::take_eviction_sibling_conflict,
                            ) =>
                    {
                        drop(reservation);
                        solo_retries += 1;
                    }
                    Err(err) => return Err(err),
                }
            };
            let chunk = Arc::new(vec![(partition, probing_queries, reservation)]);
            let scoring = spawn_score_chunk(chunk, &mut heaps, &mut probes_per_query);
            for (range, range_heaps) in futures::future::try_join_all(scoring).await? {
                for (heap, scored_heap) in heaps[range].iter_mut().zip(range_heaps) {
                    *heap = scored_heap;
                }
            }
            next_idx = idx + 1;
        } else {
            break;
        }
    }

    heaps
        .into_iter()
        .map(|heap| global_heap_to_batch(heap, metrics.as_ref()))
        .collect::<Result<Vec<_>>>()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::prefilter::NoFilter;

    use super::*;
    use crate::index::vector::ivf::search_memory::{
        ADMITTED_WHOLE, PartitionLoadPlan, PartitionSearchMemory, SegmentSearchMemory,
        with_search_memory,
    };

    const MIB: usize = 1024 * 1024;

    struct DummyPrepared;

    impl PreparedPartition for DummyPrepared {
        fn size_bytes(&self) -> usize {
            64
        }

        fn search(
            self: Box<Self>,
            _metrics: &dyn MetricsCollector,
            _scratch: &mut QueryScratch,
        ) -> Result<RecordBatch> {
            Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
        }

        fn accumulate_topk(
            self: Box<Self>,
            _heap: &mut BinaryHeap<OrderedNode<u64>>,
            _scratch: &mut QueryScratch,
            _metrics: &dyn MetricsCollector,
        ) -> Result<()> {
            Ok(())
        }
    }

    struct GatedTestSource {
        prepare_calls: Arc<AtomicUsize>,
        entered_tx: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release_rx: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
    }

    impl PartitionSearchSource for GatedTestSource {
        fn prepare_scored_partition(
            self: Arc<Self>,
            _partition_id: usize,
            _query: Arc<Query>,
            _dist_q_c: f32,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: Arc<dyn MetricsCollector>,
            _raw_query_context: Option<Arc<RabitRawQueryContext>>,
            _wait_for_prefilter: bool,
        ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
            self.prepare_calls.fetch_add(1, Ordering::SeqCst);
            let entered = self.entered_tx.lock().unwrap().take();
            let release = self.release_rx.lock().unwrap().take();
            Box::pin(async move {
                if let Some(tx) = entered {
                    let _ = tx.send(());
                }
                if let Some(rx) = release {
                    let _ = rx.await;
                }
                Ok(Box::new(DummyPrepared) as Box<dyn PreparedPartition>)
            })
        }

        fn load_batch_partition(
            self: Arc<Self>,
            _partition_id: usize,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: Arc<dyn MetricsCollector>,
        ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
            unreachable!()
        }

        fn raw_query_context(
            &self,
            _query: &ArrayRef,
        ) -> Result<Option<Arc<RabitRawQueryContext>>> {
            Ok(None)
        }

        fn scratch_pool(&self) -> Arc<QueryScratchPool> {
            Arc::new(QueryScratchPool::new(4))
        }
    }

    fn test_streaming_request() -> PartitionSearchRequest {
        PartitionSearchRequest {
            query: Query {
                column: "vector".to_string(),
                key: Arc::new(Float32Array::from(vec![0.0f32; 4])),
                k: 4,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: 1,
                maximum_nprobes: Some(1),
                ef: None,
                refine_factor: None,
                metric_type: None,
                use_index: true,
                dist_q_c: 0.0,
                approx_mode: Default::default(),
                query_parallelism: 1,
                rq_graph_scoring: Default::default(),
                search_effort: 0.0,
                segment_ef: Default::default(),
            },
            partitions: Arc::new(UInt32Array::from(vec![0u32])),
            q_c_dists: Arc::new(Float32Array::from(vec![0.0f32])),
            start_idx: 0,
            end_idx: 1,
            pre_filter: Arc::new(NoFilter),
            control: None,
            metrics: Arc::new(NoOpMetricsCollector),
            preloaded_probes: 0,
        }
    }

    #[tokio::test]
    async fn governed_streaming_drop_cancels_pending_reserve_without_acquiring_oversized() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let seg_mem =
            SegmentSearchMemory::for_test(search.clone(), Some(Arc::from([200 * MIB as u64])));

        // Query 0 holds the oversized progress slot.
        let q0_res = search
            .reserve_plan(PartitionLoadPlan::cold(
                200 * MIB,
                crate::index::vector::ivf::search_memory::ADMITTED_WHOLE,
            ))
            .await
            .unwrap();

        let prepare_calls = Arc::new(AtomicUsize::new(0));
        let source = Arc::new(GatedTestSource {
            prepare_calls: prepare_calls.clone(),
            entered_tx: std::sync::Mutex::new(None),
            release_rx: std::sync::Mutex::new(None),
        });

        // Query 1 spawns its streaming producer and parks waiting on `fast_memory.reserve(0)`.
        let stream = with_search_memory(
            Some(seg_mem),
            search_partitions(source, false, None, test_streaming_request()),
        )
        .await
        .unwrap();

        // Give the spawned producer time to enter `fast_memory.reserve(0)`.
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert_eq!(prepare_calls.load(Ordering::SeqCst), 0);

        // Cancel Query 1 by dropping its stream before Query 0 finishes.
        drop(stream);
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }

        // Release Query 0; Query 2 must acquire immediately and Query 1 must never run.
        drop(q0_res);
        let q2_res = tokio::time::timeout(
            Duration::from_secs(2),
            search.reserve_plan(PartitionLoadPlan::cold(
                200 * MIB,
                crate::index::vector::ivf::search_memory::ADMITTED_WHOLE,
            )),
        )
        .await
        .expect("Query 2 must not be blocked by cancelled Query 1")
        .unwrap();
        assert_eq!(
            prepare_calls.load(Ordering::SeqCst),
            0,
            "cancelled Query 1 producer must not acquire oversized reservation or prepare I/O"
        );
        drop(q2_res);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn governed_streaming_paused_stream_releases_admitted_oversized_reservation() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let seg_mem =
            SegmentSearchMemory::for_test(search.clone(), Some(Arc::from([200 * MIB as u64])));

        let prepare_calls = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let source = Arc::new(GatedTestSource {
            prepare_calls: prepare_calls.clone(),
            entered_tx: std::sync::Mutex::new(Some(entered_tx)),
            release_rx: std::sync::Mutex::new(Some(release_rx)),
        });

        // Query 1 admits the oversized partition and starts I/O while the caller
        // holds the stream paused (never polling it yet).
        let mut stream = with_search_memory(
            Some(seg_mem),
            search_partitions(source, false, None, test_streaming_request()),
        )
        .await
        .unwrap();

        tokio::time::timeout(Duration::from_secs(2), entered_rx)
            .await
            .expect("Query 1 producer must enter prepare_scored_partition while stream is unpolled")
            .unwrap();
        assert!(pool.reserved() > 0);

        // Let Query 1's I/O finish without polling `stream`.
        release_tx.send(()).unwrap();

        // Query 2 must be able to acquire the oversized slot while Query 1's stream remains paused!
        let q2_res = tokio::time::timeout(
            Duration::from_secs(2),
            search.reserve_plan(PartitionLoadPlan::cold(
                200 * MIB,
                crate::index::vector::ivf::search_memory::ADMITTED_WHOLE,
            )),
        )
        .await
        .expect("admitted oversized reservation must release independently of downstream stream polling")
        .unwrap();
        drop(q2_res);

        // Now polling Query 1's stream still yields its produced batch cleanly.
        let batch = stream.next().await.expect("batch").unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert!(stream.next().await.is_none());
        assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn governed_streaming_early_stop_cancels_gated_second_probe() {
        struct StopAfterFirstControl(std::sync::atomic::AtomicBool);

        impl PartitionSearchControl for StopAfterFirstControl {
            fn record_batch(&self, _batch: &RecordBatch) {
                self.0.store(true, Ordering::SeqCst);
            }

            fn should_stop(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
        }

        struct SecondProbeGatedSource {
            first_release: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
            second_entered: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            second_release: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
        }

        impl PartitionSearchSource for SecondProbeGatedSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition_id: usize,
                _query: Arc<Query>,
                _dist_q_c: f32,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
                _raw_query_context: Option<Arc<RabitRawQueryContext>>,
                _wait_for_prefilter: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                if partition_id == 0 {
                    let release = self.first_release.lock().unwrap().take();
                    return Box::pin(async move {
                        if let Some(rx) = release {
                            let _ = rx.await;
                        }
                        Ok(Box::new(DummyPrepared) as Box<dyn PreparedPartition>)
                    });
                }
                let entered = self.second_entered.lock().unwrap().take();
                let release = self.second_release.lock().unwrap().take();
                Box::pin(async move {
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release {
                        let _ = rx.await;
                    }
                    Ok(Box::new(DummyPrepared) as Box<dyn PreparedPartition>)
                })
            }

            fn load_batch_partition(
                self: Arc<Self>,
                _partition_id: usize,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }

            fn raw_query_context(
                &self,
                _query: &ArrayRef,
            ) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }

            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let seg_mem = SegmentSearchMemory::for_test(
            search,
            Some(Arc::from([8 * MIB as u64, 8 * MIB as u64])),
        );

        let (first_release_tx, first_release_rx) = tokio::sync::oneshot::channel();
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (_second_release_tx, second_release_rx) = tokio::sync::oneshot::channel();
        let source = Arc::new(SecondProbeGatedSource {
            first_release: std::sync::Mutex::new(Some(first_release_rx)),
            second_entered: std::sync::Mutex::new(Some(entered_tx)),
            second_release: std::sync::Mutex::new(Some(second_release_rx)),
        });

        let mut req = test_streaming_request();
        req.partitions = Arc::new(UInt32Array::from(vec![0u32, 1u32]));
        req.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32, 1.0f32]));
        req.end_idx = 2;
        req.control = Some(Arc::new(StopAfterFirstControl(
            std::sync::atomic::AtomicBool::new(false),
        )));

        let trace = Arc::new(test_observation::SearchTrace {
            streaming_batch_cap: Some(2),
            chunk_bytes: Some(64 * MIB),
            ..Default::default()
        });
        let mut stream = trace
            .scope(with_search_memory(
                Some(seg_mem),
                search_partitions(source, false, None, req),
            ))
            .await
            .unwrap();

        // Wait until probe 1 has actually entered prepare_scored_partition and is
        // blocked on its closed gate before releasing probe 0.
        tokio::time::timeout(Duration::from_secs(2), entered_rx)
            .await
            .expect("probe 1 must enter prepare_scored_partition concurrently")
            .unwrap();
        assert_eq!(pool.reserved(), 16 * MIB);
        first_release_tx.send(()).unwrap();

        // Probe 0 satisfies should_stop(); the stream must emit probe 0's batch,
        // cancel probe 1, and release all pool reservations while probe 1's gate
        // remains closed.
        let batch = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("early stop must emit without waiting for slow sibling probe")
            .expect("first batch")
            .unwrap();
        assert_eq!(batch.num_rows(), 0);
        let done = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("stream must terminate immediately after early stop");
        assert!(done.is_none());
        tokio::time::timeout(Duration::from_secs(2), async {
            while pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled probe 1 must release its reservation while its gate stays closed");
        drop(_second_release_tx);
    }

    #[tokio::test]
    async fn ordered_probe_batch_advances_cold_siblings_on_pass_1_with_warm_prefix() {
        use lance_index::vector::graph::{OrderedFloat, OrderedNode};
        use std::collections::BinaryHeap;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DummyPrepared;
        impl PreparedPartition for DummyPrepared {
            fn size_bytes(&self) -> usize {
                64
            }
            fn pinned_size_bytes(&self) -> usize {
                64
            }
            fn search(
                self: Box<Self>,
                _: &dyn MetricsCollector,
                _: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
            }
            fn accumulate_topk(
                self: Box<Self>,
                heap: &mut BinaryHeap<OrderedNode<u64>>,
                _: &mut QueryScratch,
                _: &dyn MetricsCollector,
            ) -> Result<()> {
                heap.push(OrderedNode::new(1, OrderedFloat(1.0)));
                Ok(())
            }
        }

        let cold_entered = Arc::new(AtomicBool::new(false));
        let cold_entered_clone = cold_entered.clone();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

        let mut batch = OrderedProbeBatch::new([
            // Slot 0: immediately ready warm probe.
            Box::pin(async {
                Ok(PreparedProbeOutcome::Ready(PreparedProbe {
                    partition: Box::new(DummyPrepared),
                    reservation: Some(PartitionReservation::unpooled()),
                }))
            }) as BoxFuture<'static, Result<PreparedProbeOutcome>>,
            // Slot 1: cold sibling that sets flag before first suspension point.
            Box::pin(async move {
                cold_entered_clone.store(true, Ordering::SeqCst);
                let _ = release_rx.await;
                Ok(PreparedProbeOutcome::Ready(PreparedProbe {
                    partition: Box::new(DummyPrepared),
                    reservation: Some(PartitionReservation::unpooled()),
                }))
            }),
        ]);

        // Even though Slot 0 is immediately ready and chunk_bytes=64 satisfies
        // chunk size with Slot 0 alone, pass 1 MUST advance Slot 1 through its
        // first suspension point before returning Slot 0!
        let (chunk, fallback) = batch.next_shared_chunk(64, 16).await.unwrap().unwrap();
        assert_eq!(chunk.len(), 1);
        assert!(fallback.is_none());
        assert!(
            cold_entered.load(Ordering::SeqCst),
            "cold sibling must advance through its first suspension point on pass 1"
        );
        release_tx.send(()).unwrap();
        let (chunk2, fallback2) = batch.next_shared_chunk(64, 16).await.unwrap().unwrap();
        assert_eq!(chunk2.len(), 1);
        assert!(fallback2.is_none());
    }

    #[tokio::test]
    async fn ordered_probe_batch_fail_fast_on_error_behind_blocked_front() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let res0 = search
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let res1 = search
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 16 * MIB);

        let mut batch = OrderedProbeBatch::new([
            // Slot 0: permanently blocked front slot holding res0.
            Box::pin(async move {
                let _hold = res0;
                futures::future::pending::<()>().await;
                Err(Error::internal("unreachable"))
            }) as BoxFuture<'static, Result<PreparedProbeOutcome>>,
            // Slot 1: errors immediately holding res1.
            Box::pin(async move {
                let _hold = res1;
                Err(Error::internal("injected sibling error"))
            }),
        ]);

        let err = tokio::time::timeout(
            Duration::from_secs(2),
            batch.next_shared_chunk(64 * MIB, 16),
        )
        .await
        .expect("error behind blocked front must fail fast without waiting on front")
        .err()
        .expect("expected injected sibling error");
        assert!(err.to_string().contains("injected sibling error"));
        assert_eq!(
            pool.reserved(),
            0,
            "slots.clear() must synchronously drop all pending sibling reservations on error"
        );
    }

    #[tokio::test]
    async fn ordered_probe_batch_three_tier_cancellation_sync_async_and_spawn_cpu() {
        use lance_index::vector::graph::OrderedNode;
        use std::collections::BinaryHeap;

        // Tier 1: internal FallbackWhole synchronously clears pending sibling slots.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        let res_fb = search
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        let res_sib = search
            .reserve_plan(PartitionLoadPlan::cold(8 * MIB, ADMITTED_WHOLE))
            .await
            .unwrap();
        assert_eq!(pool.reserved(), 16 * MIB);

        let mut batch = OrderedProbeBatch::new([
            Box::pin(async move {
                let _drop_fast_res = res_fb;
                Ok(PreparedProbeOutcome::FallbackWhole(0))
            }) as BoxFuture<'static, Result<PreparedProbeOutcome>>,
            Box::pin(async move {
                let _hold = res_sib;
                futures::future::pending::<()>().await;
                Err(Error::internal("unreachable"))
            }),
        ]);
        let (chunk, fallback) = batch
            .next_shared_chunk(64 * MIB, 16)
            .await
            .unwrap()
            .unwrap();
        assert!(chunk.is_empty());
        assert_eq!(fallback, Some(0));
        // Both fallback fast reservation and pending sibling reservation dropped synchronously.
        assert_eq!(pool.reserved(), 0);

        // Tier 2: external drop(stream) asynchronously aborts outer task and drops
        // reservations behind a permanently blocked sibling.
        struct BlockedAndCpuSource {
            cpu_entered: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            cpu_release: Arc<std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
            block_probe1: bool,
        }
        struct CpuGatedPrepared {
            cpu_entered: Option<tokio::sync::oneshot::Sender<()>>,
            cpu_release: Arc<std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
        }
        impl PreparedPartition for CpuGatedPrepared {
            fn size_bytes(&self) -> usize {
                1024 * 1024
            }
            fn pinned_size_bytes(&self) -> usize {
                1024 * 1024
            }
            fn search(
                mut self: Box<Self>,
                _: &dyn MetricsCollector,
                _: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                if let Some(tx) = self.cpu_entered.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.cpu_release.lock().unwrap().take() {
                    let _ = rx.recv();
                }
                Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
            }
            fn accumulate_topk(
                mut self: Box<Self>,
                _: &mut BinaryHeap<OrderedNode<u64>>,
                _: &mut QueryScratch,
                _: &dyn MetricsCollector,
            ) -> Result<()> {
                if let Some(tx) = self.cpu_entered.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.cpu_release.lock().unwrap().take() {
                    let _ = rx.recv();
                }
                Ok(())
            }
        }
        impl PartitionSearchSource for BlockedAndCpuSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition: usize,
                _: Arc<Query>,
                _: f32,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
                _: Option<Arc<RabitRawQueryContext>>,
                _: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                if self.block_probe1 && partition == 1 {
                    return Box::pin(futures::future::pending());
                }
                let entered = if partition == 0 {
                    self.cpu_entered.lock().unwrap().take()
                } else {
                    None
                };
                let release = self.cpu_release.clone();
                Box::pin(async move {
                    Ok(Box::new(CpuGatedPrepared {
                        cpu_entered: entered,
                        cpu_release: release,
                    }) as Box<dyn PreparedPartition>)
                })
            }
            fn load_batch_partition(
                self: Arc<Self>,
                _: usize,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }
            fn raw_query_context(&self, _: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }
            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        // Tier 2 check: dropping the search future (AbortOnDropHandle::drop) while
        // probe 1 is permanently blocked asynchronously aborts the outer task and
        // releases all reservations cleanly.
        let seg_mem = SegmentSearchMemory::for_test(
            PartitionSearchMemory::for_pool(&pool).unwrap(),
            Some(Arc::from([8 * MIB as u64, 8 * MIB as u64])),
        );
        let source_t2 = Arc::new(BlockedAndCpuSource {
            cpu_entered: std::sync::Mutex::new(None),
            cpu_release: Arc::new(std::sync::Mutex::new(None)),
            block_probe1: true,
        });
        let mut req = test_streaming_request();
        req.partitions = Arc::new(UInt32Array::from(vec![0u32, 1u32]));
        req.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32, 1.0f32]));
        req.end_idx = 2;
        let trace = Arc::new(test_observation::SearchTrace {
            streaming_batch_cap: Some(2),
            chunk_bytes: Some(64 * MIB),
            ..Default::default()
        });
        let t2_task = tokio::spawn(async move {
            trace
                .scope(with_search_memory(
                    Some(seg_mem),
                    search_partitions(source_t2, true, None, req),
                ))
                .await
        });
        // Wait until both probes are reserved and probe 1 is permanently blocked.
        tokio::time::timeout(Duration::from_secs(2), async {
            while pool.reserved() != 16 * MIB {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both probes should reserve 16 MiB before blocking");
        t2_task.abort();
        let _ = t2_task.await;
        tokio::time::timeout(Duration::from_secs(2), async {
            while pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("Tier 2: external cancellation must release reservations behind blocked sibling");

        // Tier 3 check: queued/executing spawn_cpu closure holds moved PreparedProbe
        // reservation while executing and releases deterministically when closure returns.
        let (cpu_entered_tx, cpu_entered_rx) = tokio::sync::oneshot::channel();
        let (cpu_rel_tx, cpu_rel_rx) = std::sync::mpsc::channel();
        let seg_mem_t3 = SegmentSearchMemory::for_test(
            PartitionSearchMemory::for_pool(&pool).unwrap(),
            Some(Arc::from([8 * MIB as u64])),
        );
        let source_t3 = Arc::new(BlockedAndCpuSource {
            cpu_entered: std::sync::Mutex::new(Some(cpu_entered_tx)),
            cpu_release: Arc::new(std::sync::Mutex::new(Some(cpu_rel_rx))),
            block_probe1: false,
        });
        let mut req_t3 = test_streaming_request();
        req_t3.partitions = Arc::new(UInt32Array::from(vec![0u32]));
        req_t3.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32]));
        req_t3.end_idx = 1;
        let trace_t3 = Arc::new(test_observation::SearchTrace {
            chunk_bytes: Some(512 * 1024),
            task_bytes: Some(512 * 1024),
            ..Default::default()
        });
        let poll_task = tokio::spawn(async move {
            trace_t3
                .scope(with_search_memory(
                    Some(seg_mem_t3),
                    search_partitions(source_t3, true, None, req_t3),
                ))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), cpu_entered_rx)
            .await
            .expect("spawn_cpu scoring closure must start")
            .unwrap();
        assert_eq!(pool.reserved(), 8 * MIB);
        poll_task.abort();
        let _ = poll_task.await;
        // Release the blocking closure; moved PreparedProbe reservation releases deterministically.
        cpu_rel_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("Tier 3: spawn_cpu reservation must release deterministically on closure return");
    }

    #[tokio::test]
    async fn ordered_probe_batch_tied_id_determinism_across_readiness_schedules() {
        use lance_core::ROW_ID;
        use lance_index::vector::DIST_COL;
        use lance_index::vector::graph::{OrderedFloat, OrderedNode};
        use std::collections::BinaryHeap;

        struct TiedPrepared {
            weight: usize,
            rows: &'static [(u64, f32)],
        }
        impl PreparedPartition for TiedPrepared {
            fn size_bytes(&self) -> usize {
                self.weight
            }
            fn pinned_size_bytes(&self) -> usize {
                self.weight
            }
            fn search(
                self: Box<Self>,
                _: &dyn MetricsCollector,
                _: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                unreachable!()
            }
            fn accumulate_topk(
                self: Box<Self>,
                heap: &mut BinaryHeap<OrderedNode<u64>>,
                _: &mut QueryScratch,
                _: &dyn MetricsCollector,
            ) -> Result<()> {
                for &(id, d) in self.rows {
                    let dist = OrderedFloat(d);
                    if heap.len() < 2 {
                        heap.push(OrderedNode::new(id, dist));
                    } else if heap.peek().unwrap().dist > dist {
                        heap.pop();
                        heap.push(OrderedNode::new(id, dist));
                    }
                }
                Ok(())
            }
        }

        struct ReadinessSource {
            weights: [usize; 3],
            rows: [&'static [(u64, f32)]; 3],
            delays_ms: [u64; 3],
        }
        impl PartitionSearchSource for ReadinessSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition: usize,
                _: Arc<Query>,
                _: f32,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
                _: Option<Arc<RabitRawQueryContext>>,
                _: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                let weight = self.weights[partition];
                let rows = self.rows[partition];
                let delay = self.delays_ms[partition];
                Box::pin(async move {
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                    Ok(Box::new(TiedPrepared { weight, rows }) as Box<dyn PreparedPartition>)
                })
            }
            fn load_batch_partition(
                self: Arc<Self>,
                _: usize,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }
            fn raw_query_context(&self, _: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }
            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        // Case A: weights [0, 8, 9] with A=(1,1), B=(2,1), C=(3,0)
        // Case B: weights [0, 0, 9] with A=(1,1), B=(2,1), C=(3,2)
        type StreamingCase = ([usize; 3], [&'static [(u64, f32)]; 3]);
        let cases: &[StreamingCase] = &[
            ([0, 8, 9], [&[(1, 1.0)], &[(2, 1.0)], &[(3, 0.0)]]),
            ([0, 0, 9], [&[(1, 1.0)], &[(2, 1.0)], &[(3, 2.0)]]),
        ];
        let schedules: &[[u64; 3]] = &[[0, 0, 0], [30, 0, 0], [0, 30, 0], [30, 15, 0], [0, 15, 30]];

        for &(weights, rows) in cases {
            let mut baseline_ids: Option<Vec<u64>> = None;
            let mut baseline_dists: Option<Vec<u32>> = None;
            let mut baseline_chunks: Option<Vec<test_observation::ChunkTrace>> = None;
            for &delays_ms in schedules {
                let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
                let seg_mem = SegmentSearchMemory::for_test(
                    PartitionSearchMemory::for_pool(&pool).unwrap(),
                    Some(Arc::from([MIB as u64, MIB as u64, MIB as u64])),
                );
                let mut req = test_streaming_request();
                req.query.k = 2;
                req.query.query_parallelism = 2;
                req.partitions = Arc::new(UInt32Array::from(vec![0u32, 1u32, 2u32]));
                req.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32, 0.0f32, 0.0f32]));
                req.end_idx = 3;
                let trace = Arc::new(test_observation::SearchTrace {
                    chunk_bytes: Some(8),
                    task_bytes: Some(4),
                    ..Default::default()
                });
                let stream = trace
                    .scope(with_search_memory(
                        Some(seg_mem),
                        search_partitions(
                            Arc::new(ReadinessSource {
                                weights,
                                rows,
                                delays_ms,
                            }),
                            true,
                            None,
                            req,
                        ),
                    ))
                    .await
                    .unwrap();
                let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
                assert_eq!(batches.len(), 1);
                let chunks = std::mem::take(&mut *trace.chunks.lock().unwrap());
                assert!(
                    !chunks.is_empty(),
                    "governed OrderedProbeBatch path must record chunk & range traces"
                );
                let ids: Vec<u64> = batches[0]
                    .column_by_name(ROW_ID)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::UInt64Array>()
                    .unwrap()
                    .values()
                    .to_vec();
                let dists: Vec<u32> = batches[0]
                    .column_by_name(DIST_COL)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .map(|f| f.to_bits())
                    .collect();
                if let Some(exp_ids) = &baseline_ids {
                    assert_eq!(
                        &ids, exp_ids,
                        "tied IDs must be 100% invariant across readiness schedules (weights={weights:?}, delays={delays_ms:?})"
                    );
                    assert_eq!(&dists, baseline_dists.as_ref().unwrap());
                    assert_eq!(
                        &chunks,
                        baseline_chunks.as_ref().unwrap(),
                        "chunk boundaries and balanced_byte_ranges must be invariant across readiness schedules (weights={weights:?}, delays={delays_ms:?})"
                    );
                } else {
                    baseline_ids = Some(ids);
                    baseline_dists = Some(dists);
                    baseline_chunks = Some(chunks);
                }
            }
        }
    }

    #[tokio::test]
    async fn governed_streaming_producer_panic_after_batch_surfaces_error_instead_of_eof() {
        use lance_index::vector::graph::{OrderedFloat, OrderedNode};
        use std::collections::BinaryHeap;

        struct SingleRowPrepared {
            id: u64,
            dist: f32,
        }
        impl PreparedPartition for SingleRowPrepared {
            fn search(
                self: Box<Self>,
                _: &dyn MetricsCollector,
                _: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                Ok(RecordBatch::try_new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    vec![
                        Arc::new(Float32Array::from(vec![self.dist])),
                        Arc::new(arrow_array::UInt64Array::from(vec![self.id])),
                    ],
                )?)
            }
            fn accumulate_topk(
                self: Box<Self>,
                heap: &mut BinaryHeap<OrderedNode<u64>>,
                _: &mut QueryScratch,
                _: &dyn MetricsCollector,
            ) -> Result<()> {
                heap.push(OrderedNode {
                    id: self.id,
                    dist: OrderedFloat(self.dist),
                });
                Ok(())
            }
            fn size_bytes(&self) -> usize {
                64
            }
            fn pinned_size_bytes(&self) -> usize {
                64
            }
        }

        struct PanicOnSecondProbeSource;
        impl PartitionSearchSource for PanicOnSecondProbeSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition_id: usize,
                _: Arc<Query>,
                _: f32,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
                _: Option<Arc<RabitRawQueryContext>>,
                _: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                Box::pin(async move {
                    if partition_id == 0 {
                        Ok(Box::new(SingleRowPrepared { id: 42, dist: 0.5 })
                            as Box<dyn PreparedPartition>)
                    } else {
                        panic!("injected governed streaming producer panic on probe 1");
                    }
                })
            }
            fn load_batch_partition(
                self: Arc<Self>,
                _: usize,
                _: Arc<dyn PreFilter>,
                _: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }
            fn raw_query_context(&self, _: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }
            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * MIB));
        let seg_mem = SegmentSearchMemory::for_test(
            PartitionSearchMemory::for_pool(&pool).unwrap(),
            Some(Arc::from([MIB as u64, MIB as u64])),
        );
        let mut req = test_streaming_request();
        req.partitions = Arc::new(UInt32Array::from(vec![0u32, 1u32]));
        req.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32, 1.0f32]));
        req.end_idx = 2;
        let trace = Arc::new(test_observation::SearchTrace {
            streaming_batch_cap: Some(1),
            ..Default::default()
        });

        let mut stream = trace
            .scope(with_search_memory(
                Some(seg_mem),
                search_partitions(Arc::new(PanicOnSecondProbeSource), false, None, req),
            ))
            .await
            .unwrap();

        // Batch 0 must arrive cleanly first.
        let first = stream
            .next()
            .await
            .expect("batch 0 must be yielded")
            .expect("batch 0 must succeed");
        assert_eq!(first.num_rows(), 1);

        // Probe 1 panics inside the producer task: the stream MUST surface an error
        // instead of closing with silent EOF.
        let second = stream
            .next()
            .await
            .expect("producer panic must surface as Some(Err(..)), never silent EOF");
        let err = second.expect_err("second item must be an error from producer panic");
        assert!(
            err.to_string()
                .contains("partition search producer task failed"),
            "unexpected error message: {err}"
        );

        // Stream must be fused after reporting the producer panic.
        assert!(stream.next().await.is_none());
    }

    /// Regression test for eviction-miss upgrades when a wider admission window
    /// fills the per-search cap with cold speculative siblings: admitting one
    /// resident probe (0 MiB) + 25 cold probes (10 MiB each = 250 MiB under a
    /// 256 MiB per-search cap on a 1 GiB pool) and then evicting probe 0 must
    /// release the speculative siblings and retry probe 0 alone rather than
    /// failing with `ResourcesExhausted`, while preserving probe order and the
    /// memory ceiling.
    #[tokio::test]
    async fn governed_streaming_eviction_upgrade_exceeding_per_search_cap_retries_alone() {
        run_governed_eviction_upgrade_retries_alone(false).await;
    }

    #[tokio::test]
    async fn governed_shared_heap_eviction_upgrade_exceeding_per_search_cap_retries_alone() {
        run_governed_eviction_upgrade_retries_alone(true).await;
    }

    async fn run_governed_eviction_upgrade_retries_alone(supports_global_topk_heap: bool) {
        use crate::index::vector::ivf::search_memory::{ADMITTED_WHOLE, partition_memory};
        use arrow_array::UInt64Array;
        use lance_index::vector::graph::{OrderedFloat, OrderedNode};
        use std::sync::atomic::AtomicBool;

        struct ProbeOrderPrepared {
            part_id: u64,
        }

        impl PreparedPartition for ProbeOrderPrepared {
            fn search(
                self: Box<Self>,
                _metrics: &dyn MetricsCollector,
                _scratch: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                Ok(RecordBatch::try_new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    vec![
                        Arc::new(Float32Array::from(vec![self.part_id as f32])),
                        Arc::new(UInt64Array::from(vec![self.part_id])),
                    ],
                )?)
            }

            fn accumulate_topk(
                self: Box<Self>,
                heap: &mut BinaryHeap<OrderedNode<u64>>,
                _scratch: &mut QueryScratch,
                _metrics: &dyn MetricsCollector,
            ) -> Result<()> {
                heap.push(OrderedNode::new(
                    self.part_id,
                    OrderedFloat(self.part_id as f32),
                ));
                Ok(())
            }

            fn size_bytes(&self) -> usize {
                10 * MIB
            }
        }

        struct EvictFirstOnceSource {
            evict_probe0_once: AtomicBool,
            max_reserved: Arc<AtomicUsize>,
            pool: Arc<dyn MemoryPool>,
        }

        impl PartitionSearchSource for EvictFirstOnceSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition_id: usize,
                _query: Arc<Query>,
                _dist_q_c: f32,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
                _raw_query_context: Option<Arc<RabitRawQueryContext>>,
                _wait_for_prefilter: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                Box::pin(async move {
                    if partition_id == 0 && self.evict_probe0_once.swap(false, Ordering::AcqRel) {
                        // Simulate probe 0 being evicted between admission (0 MiB
                        // resident) and actual load while 25 cold siblings hold
                        // 250 MiB of the 256 MiB per-search cap.
                        let res = partition_memory().expect("governed probe must have reservation");
                        res.charge_eviction_miss_or_wait(10 * MIB, ADMITTED_WHOLE)
                            .await
                            .map_err(Error::from)?;
                    }
                    let cur = self.pool.reserved();
                    self.max_reserved.fetch_max(cur, Ordering::AcqRel);
                    Ok(Box::new(ProbeOrderPrepared {
                        part_id: partition_id as u64,
                    }) as Box<dyn PreparedPartition>)
                })
            }

            fn load_batch_partition(
                self: Arc<Self>,
                _partition_id: usize,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }

            fn raw_query_context(
                &self,
                _query: &ArrayRef,
            ) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }

            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        // Probe 0 is resident (0 bytes); probes 1..=25 are cold 10 MiB each (250 MiB <= 256 MiB cap).
        let mut weights = vec![10 * MIB as u64; 26];
        weights[0] = 0;
        let seg_mem = SegmentSearchMemory::for_test(search, Some(Arc::from(weights)));

        let max_reserved = Arc::new(AtomicUsize::new(0));
        let source = Arc::new(EvictFirstOnceSource {
            evict_probe0_once: AtomicBool::new(true),
            max_reserved: max_reserved.clone(),
            pool: pool.clone(),
        });

        let mut req = test_streaming_request();
        req.query.k = 32;
        req.partitions = Arc::new(UInt32Array::from((0u32..26).collect::<Vec<_>>()));
        req.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32; 26]));
        req.end_idx = 26;

        let trace = Arc::new(test_observation::SearchTrace {
            streaming_batch_cap: Some(32),
            chunk_bytes: Some(64 * MIB),
            ..Default::default()
        });

        let stream = trace
            .scope(with_search_memory(
                Some(seg_mem),
                search_partitions(source, supports_global_topk_heap, None, req),
            ))
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut seen_ids = Vec::new();
        for batch in &batches {
            let ids = batch
                .column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            seen_ids.extend(ids.values().iter().copied());
        }
        if supports_global_topk_heap {
            seen_ids.sort_unstable();
        }
        assert_eq!(
            seen_ids,
            (0u64..26).collect::<Vec<_>>(),
            "all 26 probes must succeed without skipping or duplicating"
        );
        assert!(
            max_reserved.load(Ordering::Acquire) <= 256 * MIB,
            "peak reserved {} exceeded 256 MiB per-search cap",
            max_reserved.load(Ordering::Acquire)
        );
        assert_eq!(pool.reserved(), 0);
    }

    /// Two-segment gated regression test verifying that cross-segment early-stop
    /// promptly wakes pending preparation beyond `STREAMING_SEARCH_BATCH_SIZE`,
    /// drops all remaining reservations BEFORE the slow probe completes, and
    /// preserves already-scored outputs from Segment A.
    #[tokio::test]
    async fn governed_streaming_cross_segment_early_stop_releases_reservations_before_slow_probe() {
        use crate::index::vector::ivf::search_memory::with_search_stop_notify;
        use arrow_array::UInt64Array;

        fn one_row_batch(id: u64) -> Result<RecordBatch> {
            Ok(RecordBatch::try_new(
                VECTOR_RESULT_SCHEMA.clone(),
                vec![
                    Arc::new(Float32Array::from(vec![id as f32])),
                    Arc::new(UInt64Array::from(vec![id])),
                ],
            )?)
        }

        struct OneRowPrepared(u64);

        impl PreparedPartition for OneRowPrepared {
            fn search(
                self: Box<Self>,
                _metrics: &dyn MetricsCollector,
                _scratch: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                one_row_batch(self.0)
            }

            fn accumulate_topk(
                self: Box<Self>,
                _heap: &mut BinaryHeap<OrderedNode<u64>>,
                _scratch: &mut QueryScratch,
                _metrics: &dyn MetricsCollector,
            ) -> Result<()> {
                Ok(())
            }

            fn size_bytes(&self) -> usize {
                1024
            }
        }

        struct SharedBudgetControl {
            found: AtomicUsize,
            max_results: usize,
            stop_notify: Arc<tokio::sync::Notify>,
        }

        impl PartitionSearchControl for SharedBudgetControl {
            fn should_stop(&self) -> bool {
                self.found.load(Ordering::Acquire) >= self.max_results
            }

            fn record_batch(&self, batch: &RecordBatch) {
                let total = self
                    .found
                    .fetch_add(batch.num_rows(), Ordering::AcqRel)
                    .saturating_add(batch.num_rows());
                if total >= self.max_results {
                    self.stop_notify.notify_waiters();
                }
            }
        }

        struct SegmentASlow17thSource {
            slow_probe_idx: usize,
            scored_fast_count: Arc<AtomicUsize>,
            fast_scored_notify: Arc<tokio::sync::Notify>,
            slow_entered: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            slow_gate: Arc<tokio::sync::Notify>,
        }

        struct CountingPrepared {
            part_id: u64,
            scored_fast_count: Arc<AtomicUsize>,
            fast_scored_notify: Arc<tokio::sync::Notify>,
            fast_target: usize,
        }

        impl PreparedPartition for CountingPrepared {
            fn search(
                self: Box<Self>,
                _metrics: &dyn MetricsCollector,
                _scratch: &mut QueryScratch,
            ) -> Result<RecordBatch> {
                let n = self.scored_fast_count.fetch_add(1, Ordering::AcqRel) + 1;
                if n >= self.fast_target {
                    self.fast_scored_notify.notify_waiters();
                }
                one_row_batch(self.part_id)
            }

            fn accumulate_topk(
                self: Box<Self>,
                _heap: &mut BinaryHeap<OrderedNode<u64>>,
                _scratch: &mut QueryScratch,
                _metrics: &dyn MetricsCollector,
            ) -> Result<()> {
                Ok(())
            }

            fn size_bytes(&self) -> usize {
                1024
            }
        }

        impl PartitionSearchSource for SegmentASlow17thSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition_id: usize,
                _query: Arc<Query>,
                _dist_q_c: f32,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
                _raw_query_context: Option<Arc<RabitRawQueryContext>>,
                _wait_for_prefilter: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                if partition_id == self.slow_probe_idx {
                    let entered = self.slow_entered.lock().unwrap().take();
                    let gate = self.slow_gate.clone();
                    return Box::pin(async move {
                        if let Some(tx) = entered {
                            let _ = tx.send(());
                        }
                        gate.notified().await;
                        Ok(Box::new(OneRowPrepared(partition_id as u64))
                            as Box<dyn PreparedPartition>)
                    });
                }
                let scored = self.scored_fast_count.clone();
                let notify = self.fast_scored_notify.clone();
                let target = self.slow_probe_idx;
                Box::pin(async move {
                    Ok(Box::new(CountingPrepared {
                        part_id: partition_id as u64,
                        scored_fast_count: scored,
                        fast_scored_notify: notify,
                        fast_target: target,
                    }) as Box<dyn PreparedPartition>)
                })
            }

            fn load_batch_partition(
                self: Arc<Self>,
                _partition_id: usize,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }

            fn raw_query_context(
                &self,
                _query: &ArrayRef,
            ) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }

            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        struct SegmentBInstantSource;

        impl PartitionSearchSource for SegmentBInstantSource {
            fn prepare_scored_partition(
                self: Arc<Self>,
                partition_id: usize,
                _query: Arc<Query>,
                _dist_q_c: f32,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
                _raw_query_context: Option<Arc<RabitRawQueryContext>>,
                _wait_for_prefilter: bool,
            ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
                Box::pin(async move {
                    Ok(Box::new(OneRowPrepared(10_000 + partition_id as u64))
                        as Box<dyn PreparedPartition>)
                })
            }

            fn load_batch_partition(
                self: Arc<Self>,
                _partition_id: usize,
                _pre_filter: Arc<dyn PreFilter>,
                _metrics: Arc<dyn MetricsCollector>,
            ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
                unreachable!()
            }

            fn raw_query_context(
                &self,
                _query: &ArrayRef,
            ) -> Result<Option<Arc<RabitRawQueryContext>>> {
                Ok(None)
            }

            fn scratch_pool(&self) -> Arc<QueryScratchPool> {
                Arc::new(QueryScratchPool::new(4))
            }
        }

        let score_cap = (*STREAMING_SEARCH_BATCH_SIZE).max(1);
        let total_a_probes = score_cap + 4;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * MIB));
        let search = PartitionSearchMemory::for_pool(&pool).unwrap();
        // Scale per-probe reservation weight so the entire `total_a_probes`
        // window fits comfortably inside the 256 MiB per-search cap even when
        // `LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE` is set to 64 or higher.
        let probe_weight_bytes = ((128 * MIB) / total_a_probes.max(1)).max(1024) as u64;
        let seg_mem_a = SegmentSearchMemory::for_test(
            search.clone(),
            Some(Arc::from(vec![probe_weight_bytes; total_a_probes])),
        );
        let seg_mem_b =
            SegmentSearchMemory::for_test(search, Some(Arc::from(vec![probe_weight_bytes; 4])));

        let stop_notify = Arc::new(tokio::sync::Notify::new());
        let control = Arc::new(SharedBudgetControl {
            found: AtomicUsize::new(0),
            // Segment A scores `score_cap` rows; Segment B supplies the final 2 rows.
            max_results: score_cap + 2,
            stop_notify: stop_notify.clone(),
        });

        let (slow_entered_tx, slow_entered_rx) = tokio::sync::oneshot::channel();
        let slow_gate = Arc::new(tokio::sync::Notify::new());
        let scored_fast_count = Arc::new(AtomicUsize::new(0));
        let fast_scored_notify = Arc::new(tokio::sync::Notify::new());
        let source_a = Arc::new(SegmentASlow17thSource {
            slow_probe_idx: score_cap,
            scored_fast_count: scored_fast_count.clone(),
            fast_scored_notify: fast_scored_notify.clone(),
            slow_entered: std::sync::Mutex::new(Some(slow_entered_tx)),
            slow_gate: slow_gate.clone(),
        });

        let mut req_a = test_streaming_request();
        req_a.partitions = Arc::new(UInt32Array::from(
            (0..total_a_probes as u32).collect::<Vec<_>>(),
        ));
        req_a.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32; total_a_probes]));
        req_a.end_idx = total_a_probes;
        req_a.control = Some(control.clone());

        let trace_a = Arc::new(test_observation::SearchTrace {
            streaming_batch_cap: Some(total_a_probes),
            ..Default::default()
        });
        let stream_a = Box::pin(trace_a.scope(with_search_stop_notify(
            Some(stop_notify.clone()),
            with_search_memory(
                Some(seg_mem_a),
                search_partitions(source_a, false, None, req_a),
            ),
        )))
        .await
        .unwrap();

        // Wait until Segment A has finished scoring its first `score_cap` probes
        // AND is blocked waiting on slow probe `score_cap` with remaining
        // reservations still live.
        tokio::time::timeout(std::time::Duration::from_secs(5), slow_entered_rx)
            .await
            .expect("slow probe must enter preparation within timeout")
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let notified = fast_scored_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if scored_fast_count.load(Ordering::Acquire) >= score_cap {
                    break;
                }
                notified.await;
            }
        })
        .await
        .expect("Segment A must score initial batch within timeout");
        assert!(
            pool.reserved() > 0,
            "Segment A should still hold reservations for slow & trailing probes before Segment B satisfies budget"
        );

        // Segment B now runs and satisfies the shared budget while `slow_gate` remains CLOSED.
        let mut req_b = test_streaming_request();
        req_b.partitions = Arc::new(UInt32Array::from(vec![0u32, 1u32, 2u32, 3u32]));
        req_b.q_c_dists = Arc::new(Float32Array::from(vec![0.0f32; 4]));
        req_b.end_idx = 4;
        req_b.control = Some(control.clone());
        let stream_b = with_search_stop_notify(
            Some(stop_notify.clone()),
            with_search_memory(
                Some(seg_mem_b),
                search_partitions(Arc::new(SegmentBInstantSource), false, None, req_b),
            ),
        )
        .await
        .unwrap();
        let batches_b: Vec<RecordBatch> = stream_b.try_collect().await.unwrap();
        assert!(!batches_b.is_empty());
        assert!(
            control.should_stop(),
            "shared early-stop threshold must be reached after Segment B finishes"
        );

        // WITHOUT releasing `slow_gate`, Segment A MUST promptly cancel pending
        // preparation, release ALL reservations, yield all `score_cap` already-
        // scored outputs, and terminate.
        let batches_a: Vec<RecordBatch> =
            tokio::time::timeout(std::time::Duration::from_secs(5), stream_a.try_collect())
                .await
                .expect("Segment A must terminate promptly on cross-segment early-stop without waiting for slow probe")
                .unwrap();
        assert_eq!(
            batches_a.len(),
            score_cap,
            "Segment A must preserve all already-scored outputs"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "Segment A must release all remaining reservations before slow probe completes"
        );

        // Cleanup: keep gate alive until after all assertions above succeeded.
        slow_gate.notify_waiters();
    }
}
