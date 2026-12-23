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
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;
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

use super::rabit_scan::{self, RabitIndex, RabitScan, RabitScanContext};
use super::{
    GLOBAL_TOPK_CHUNK_BYTES, GLOBAL_TOPK_CHUNK_MAX_PARTITIONS, GLOBAL_TOPK_INLINE_HEAP_LEN,
    SCORING_TASK_BYTES, STREAMING_SEARCH_BATCH_SIZE, balanced_byte_ranges, global_heap_to_batch,
    merge_topk_heaps,
};
use crate::index::PreFilter;
use crate::index::vector::ivf::search_memory::{
    AdmittedPartition, PartitionReservation, admit_partitions, search_memory, with_partition_memory,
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
                return rabit_scan::controlled_partition_stream(
                    batches,
                    end_idx - start_idx,
                    candidate_limit,
                    control.clone(),
                );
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
    let probe_ids = partitions.clone();
    let probes = admit_partitions(stream::iter(start_idx..end_idx), memory, move |idx| {
        probe_ids.value(*idx) as usize
    });
    let prepare = move |admitted: Option<AdmittedPartition<usize>>| {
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
            let Some(AdmittedPartition { probe, reservation }) = admitted else {
                return Ok(None);
            };
            let partition_id = partitions.value(probe) as usize;
            let dist_q_c = q_c_dists.value(probe);
            let prepared = async move {
                // A strategy can decline scheduling and still configure a plane cache.
                // Feed eligible signs into the same CPU scheduler as whole partitions.
                if let Some(context) = fast
                    && let Some(prepared) = context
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
    let load_parallelism = get_num_compute_intensive_cpus().max(1);
    let load_source = source.clone();
    let load_metrics = metrics.clone();
    // Reserve once per distinct partition, regardless of how many keys probe it.
    let admitted = admit_partitions(stream::iter(assignment_list), search_memory(), |(id, _)| {
        *id as usize
    });
    let loaded = admitted
        .map(move |admitted| {
            let source = load_source.clone();
            let pre_filter = pre_filter.clone();
            let metrics = load_metrics.clone();
            async move {
                let Some(AdmittedPartition {
                    probe: (part_id, probing_queries),
                    reservation,
                }) = admitted
                else {
                    return Ok(None);
                };
                let load = source.load_batch_partition(part_id as usize, pre_filter, metrics);
                let partition = with_partition_memory(reservation.clone(), load).await?;
                Ok(Some((partition, probing_queries, reservation)))
            }
        })
        .buffered(load_parallelism)
        .fuse();
    futures::pin_mut!(loaded);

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
    let mut pending = next_admitted_chunk(&mut loaded, chunk_size, |_| false).await;
    while let Some(chunk) = pending {
        let chunk = Arc::new(chunk?);
        // Score disjoint query ranges on separate CPU tasks. Each task owns
        // its queries' heaps, and every query still visits the chunk's
        // partitions in sorted order, so heap insertion order (and thus the
        // tie-break above) matches scoring the chunk on a single task.
        probes_per_query.fill(0);
        for (_, probing_queries, _) in chunk.iter() {
            for (query_index, _) in probing_queries {
                probes_per_query[*query_index] += 1;
            }
        }
        let ranges = balanced_query_ranges(&probes_per_query, max_scoring_tasks);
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
        // Only the scorers may keep the reservations now. The next load can
        // be waiting for the last scorer to release this very chunk.
        drop(chunk);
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
    }

    heaps
        .into_iter()
        .map(|heap| global_heap_to_batch(heap, metrics.as_ref()))
        .collect::<Result<Vec<_>>>()
}
