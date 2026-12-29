// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Opt-in build-time merging of owned, compressed runs.
//!
//! The experiment is opt-in so its scheduling and layout can be measured against
//! the unchanged default. The producer threshold is separate from the output
//! target; queued runs and the merge input have their own reserved capacity.
//!
//! `LANCE_FTS_PIPELINED_MERGE=1` enables this path for v3 builds. The default is
//! unchanged. `LANCE_FTS_PIPELINE_MERGE_WORKERS` defaults to one; it is not
//! inferred from CPU count. Optional `RUN_MIB`, `TARGET_MIB` and `QUEUE_RUNS`
//! settings under the same `LANCE_FTS_PIPELINE_` prefix control the producer
//! flush trigger, in-memory output trigger and bounded queue count. Optional
//! `FINAL_TARGET_MIB` controls the estimated serialized output of the persisted
//! merge, independently of its working-memory reservation. By default it matches
//! the in-memory output target so full first-level partitions are retained
//! without an extra persisted rewrite, while undersized partitions are still
//! consolidated. A valid input larger than this target is retained. The memory
//! budget and the current operation's compute limit can reduce the configured
//! merge worker count while preserving the output target.
//! The working set includes a conservative allocation-growth allowance and
//! decoded positions scratch, so its reservation exceeds the output target.
//! Input Arrow batches, tokenization temporaries, allocator retention and object
//! store buffers also contribute to RSS; this is not a process memory limit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arrow_array::RecordBatch;
use async_channel::{Receiver, Sender};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use futures::TryStreamExt;
use lance_core::utils::tokio::{
    capture_compute_concurrency, limit_compute_concurrency, spawn, spawn_cpu,
};
use lance_core::{Error, Result};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tokio::task::JoinSet;

mod merge;

use super::memory_pool::{FtsMemoryBroker, SegmentLease};
use super::{
    IndexFile, IndexStore, IndexWorker, IndexWorkerConfig, InnerBuilder, InvertedIndexBuilder,
    InvertedListFormatVersion, SendableRecordBatchStream, TailPartition, TokenizerExpansionBounds,
    WorkerOutput, document_coordinate_rank, resolve_num_workers,
};

const QUEUE_UNIT_BYTES: u64 = 1024;

#[derive(Clone)]
pub(super) struct Stop(watch::Sender<bool>);

impl Default for Stop {
    fn default() -> Self {
        Self(watch::channel(false).0)
    }
}

impl Stop {
    pub(super) fn cancel(&self) {
        self.0.send_replace(true);
    }

    pub(super) async fn cancelled(&self) {
        let mut receiver = self.0.subscribe();
        let _ = receiver.wait_for(|stopped| *stopped).await;
    }

    pub(super) fn is_cancelled(&self) -> bool {
        *self.0.borrow()
    }
}

struct CancelOnDrop(Stop);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) async fn build(
    builder: &InvertedIndexBuilder,
    mut stream: SendableRecordBatchStream,
    store: &dyn IndexStore,
    config: Config,
) -> Result<WorkerOutput> {
    if builder.format_version != InvertedListFormatVersion::V3 {
        return Err(Error::not_supported("pipelined FTS merge requires v3"));
    }
    let workers = resolve_num_workers(&builder.params);
    let resolved_final_target_bytes = config
        .final_target_bytes
        .unwrap_or(config.output_target_bytes);
    log::info!(
        "FTS_PIPELINE_CONFIG workers={} requested_merge_workers={} merge_workers={} queue_runs={} run_trigger_bytes={} max_run_bytes={} output_target_bytes={} merge_working_set_bytes={} queue_bytes={} final_target_bytes={}",
        workers,
        config.requested_merge_workers,
        config.merge_workers,
        config.queue_runs,
        config.run_memory_limit_bytes,
        config.max_run_bytes,
        config.output_target_bytes,
        config.merge_memory_limit_bytes,
        config.queue_memory_bytes,
        resolved_final_target_bytes,
    );
    let tokenizer = builder.params.build()?;
    let pool: Arc<dyn MemoryPool> = builder
        .memory_pool
        .clone()
        .unwrap_or_else(|| FtsMemoryBroker::default_pool(config.total_memory_bytes));
    let merge_working_set_bytes = usize::try_from(
        config
            .merge_memory_limit_bytes
            .saturating_mul(config.merge_workers as u64),
    )
    .unwrap_or(usize::MAX);
    let merge_reservation = MemoryConsumer::new("FTSPipelineMerge").register(&pool);
    merge_reservation.try_grow(merge_working_set_bytes)?;
    let broker = FtsMemoryBroker::new(
        pool,
        workers,
        false,
        Some(usize::try_from(config.run_memory_limit_bytes).unwrap_or(usize::MAX)),
        builder.memory_stats.clone(),
    );
    let worker_config = IndexWorkerConfig {
        with_position: builder.params.with_position,
        format_version: builder.format_version,
        token_set_format: builder.token_set_format,
        single_doc_memory_limit_bytes: Some(config.run_memory_limit_bytes),
        write_options: super::PartitionWriteOptions::default(),
        block_size: builder.params.block_size,
        coordinate_rank: document_coordinate_rank(&stream.schema()),
        identity_column: builder.identity_column(),
        tokenizer_bounds: TokenizerExpansionBounds::from_params(&builder.params),
    };
    let ids = builder.partition_id_allocator();
    let tokenized = Arc::new(AtomicU64::new(0));
    let progress = builder.progress.clone();
    let store = store.clone_arc();
    let (runs, run_receiver) = RunSender::new(config);
    let stop = runs.stop.clone();
    let cancel_on_drop = CancelOnDrop(stop.clone());
    let final_merge = merge::FinalMerge::new(
        builder,
        store.clone(),
        config.total_memory_bytes,
        Some(resolved_final_target_bytes),
        stop.clone(),
    );

    // Cancellation of the public future signals this supervisor rather than
    // aborting it. It must retain and join workers that own CPU work or writes:
    // dropping a spawn_cpu future cannot stop an already running CPU closure.
    let supervisor = spawn(async move {
        let mut merge_reservation = merge_reservation;
        let (sender, receiver) = async_channel::bounded::<RecordBatch>(workers);
        let mut tasks = JoinSet::new();
        for worker_idx in 0..workers {
            let worker_id = (worker_idx + 1) as u64;
            let tokenizer = tokenizer.clone();
            let store = store.clone();
            let ids = ids.clone();
            let receiver = receiver.clone();
            let runs = runs.clone();
            let stop = stop.clone();
            let progress = progress.clone();
            let tokenized = tokenized.clone();
            let broker = broker.clone();
            let ingest_guard = broker.new_ingest_guard();
            let mut drain_rx = broker.subscribe_drain();
            let mut ingesting_rx = broker.subscribe_ingesting();
            tasks.spawn(capture_compute_concurrency(async move {
                let mut worker = IndexWorker::new_with_broker(
                    worker_id,
                    tokenizer,
                    store,
                    ids,
                    worker_config,
                    broker.clone(),
                    stop.clone(),
                )
                .await?;
                worker.run_sender = Some(runs);
                loop {
                    if broker.is_drain_active_for_other(worker_id) {
                        let _ = drain_rx.borrow_and_update();
                        worker.handle_sibling_drain().await?;
                        continue;
                    }
                    let batch = tokio::select! {
                        biased;
                        _ = stop.cancelled() => return Ok(WorkerOutput::default()),
                        changed = drain_rx.changed() => {
                            if changed.is_ok() && broker.is_drain_active_for_other(worker_id) {
                                worker.handle_sibling_drain().await?;
                            }
                            continue;
                        }
                        batch = receiver.recv() => match batch {
                            Ok(batch) => batch,
                            Err(_) => break,
                        },
                    };
                    let rows = batch.num_rows();
                    worker.process_batch(batch).await?;
                    let completed =
                        tokenized.fetch_add(rows as u64, Ordering::Relaxed) + rows as u64;
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => return Ok(WorkerOutput::default()),
                        result = progress.stage_progress("tokenize_docs", completed) => result?,
                    }
                    tokio::task::yield_now().await;
                }
                worker
                    .finish_with_coordination(ingest_guard, &mut drain_rx, &mut ingesting_rx)
                    .await
            }));
        }
        drop(receiver);
        drop(runs);
        for worker in 0..config.merge_workers {
            tasks.spawn(capture_compute_concurrency(consume_worker(
                run_receiver.clone(),
                store.clone(),
                config,
                worker,
                stop.clone(),
            )));
        }
        drop(run_receiver);
        let dispatch_stop = stop.clone();
        tasks.spawn(capture_compute_concurrency(async move {
            loop {
                let batch = tokio::select! {
                    biased;
                    _ = dispatch_stop.cancelled() => break,
                    batch = stream.try_next() => match batch? {
                        Some(batch) => batch,
                        None => break,
                    },
                };
                tokio::select! {
                    biased;
                    _ = dispatch_stop.cancelled() => break,
                    result = sender.send(batch) => if result.is_err() { break; },
                }
            }
            Result::Ok(WorkerOutput::default())
        }));

        let (output, tails) = finish_workers(tasks, &stop).await?;
        let output = finish_tails(
            output,
            tails,
            store,
            config,
            Some(&mut merge_reservation),
            &stop,
        )
        .await?;
        drop(merge_reservation);
        final_merge.finish(output).await
    });
    let output = supervisor.await?;
    drop(cancel_on_drop);
    output
}

async fn finish_workers(
    mut tasks: JoinSet<Result<WorkerOutput>>,
    stop: &Stop,
) -> Result<(WorkerOutput, Vec<InnerBuilder>)> {
    let mut result = WorkerOutput::default();
    let mut tails = Vec::new();
    let mut first_error = None;
    let mut prerequisite_error = None;
    // Ordinary failures drain gracefully: aborting async workers would
    // detach any CPU closures and posting encoders they are awaiting.
    while let Some(joined) = tasks.join_next().await {
        match joined.map_err(Error::from).and_then(|output| output) {
            Ok(output) if first_error.is_none() => {
                result.partitions.extend(output.partitions);
                result.files.extend(output.files);
                if let Some(tail) = output.tail_partition {
                    tails.push(tail.builder);
                }
            }
            Ok(_) => {}
            Err(error @ Error::PrerequisiteFailed { .. }) => {
                // Closing a receiver can wake a blocked sender before the
                // failing consumer's task result reaches this JoinSet.
                prerequisite_error.get_or_insert(error);
                stop.cancel();
            }
            Err(error) => {
                first_error.get_or_insert(error);
                stop.cancel();
            }
        }
    }
    if let Some(error) = first_error.or(prerequisite_error) {
        return Err(error);
    }
    result.partitions.sort_unstable();
    Ok((result, tails))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Config {
    pub requested_merge_workers: usize,
    pub merge_workers: usize,
    // Producer bursts can require more buffering than merge concurrency.
    pub queue_runs: usize,
    pub queue_memory_bytes: u64,
    pub run_memory_limit_bytes: u64,
    pub max_run_bytes: u64,
    pub output_target_bytes: u64,
    pub total_memory_bytes: u64,
    pub final_target_bytes: Option<u64>,
    // Includes allocation growth and positions scratch, not just the output.
    pub merge_memory_limit_bytes: u64,
}

impl Config {
    pub(super) fn from_env(total_budget: u64, workers: usize) -> Result<Option<Self>> {
        match std::env::var("LANCE_FTS_PIPELINED_MERGE") {
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Ok(value) if value == "0" => return Ok(None),
            Ok(value) if value == "1" => {}
            value => {
                return Err(Error::invalid_input(format!(
                    "LANCE_FTS_PIPELINED_MERGE must be 0 or 1, got {value:?}"
                )));
            }
        }
        let target = optional_mib("LANCE_FTS_PIPELINE_TARGET_MIB")?;
        let run = optional_mib("LANCE_FTS_PIPELINE_RUN_MIB")?;
        let merge_workers = match std::env::var("LANCE_FTS_PIPELINE_MERGE_WORKERS") {
            Err(std::env::VarError::NotPresent) => 1,
            Ok(value) => value.parse::<usize>().map_err(|error| {
                Error::invalid_input(format!("invalid merge worker count {value:?}: {error}"))
            })?,
            Err(error) => {
                return Err(Error::invalid_input(format!(
                    "invalid merge worker count: {error}"
                )));
            }
        };
        let queue_runs = match std::env::var("LANCE_FTS_PIPELINE_QUEUE_RUNS") {
            Err(std::env::VarError::NotPresent) => None,
            Ok(value) => Some(value.parse::<usize>().map_err(|error| {
                Error::invalid_input(format!(
                    "LANCE_FTS_PIPELINE_QUEUE_RUNS must be a run count, got {value:?}: {error}"
                ))
            })?),
            Err(error) => {
                return Err(Error::invalid_input(format!(
                    "invalid LANCE_FTS_PIPELINE_QUEUE_RUNS: {error}"
                )));
            }
        };
        let config = Self::new(
            total_budget,
            workers,
            merge_workers,
            target,
            run,
            queue_runs,
        )?;
        let config = match optional_mib("LANCE_FTS_PIPELINE_FINAL_TARGET_MIB")? {
            Some(target) => config.with_final_target(target)?,
            None => config,
        };
        Ok(Some(config))
    }

    pub(super) fn with_final_target(mut self, target: u64) -> Result<Self> {
        if target == 0 {
            return Err(Error::invalid_input(
                "LANCE_FTS_PIPELINE_FINAL_TARGET_MIB must be positive",
            ));
        }
        self.final_target_bytes = Some(target);
        Ok(self)
    }

    pub(super) fn new(
        total_budget: u64,
        workers: usize,
        merge_workers: usize,
        target: Option<u64>,
        run: Option<u64>,
        queue_runs: Option<usize>,
    ) -> Result<Self> {
        if workers == 0 || merge_workers == 0 || queue_runs == Some(0) {
            return Err(Error::invalid_input(format!(
                "pipeline worker and queue counts must be positive: workers={workers}, merge_workers={merge_workers}, queue_runs={queue_runs:?}"
            )));
        }
        // Match the ordinary per-worker trigger when feasible. Even a single
        // merger needs room for its working set plus producers and the queue.
        // This target never depends on requested merger concurrency.
        let output_target_bytes =
            target.unwrap_or((total_budget / workers as u64).min(total_budget / 8));
        // Before the output trigger, retained inputs cost at most target +
        // target/4. The 2x growth allowance consumes 2.5x target; the remaining
        // 0.5x covers reusable block scratch and bounded in-flight write overlap.
        // Larger scratch uses Full safely.
        let merge_memory_limit_bytes = output_target_bytes
            .checked_mul(3)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| Error::invalid_input("invalid FTS pipeline output target"))?;
        let minimum_run_bytes = match run {
            Some(0) => {
                return Err(Error::invalid_input(
                    "pipeline run trigger must be positive",
                ));
            }
            Some(bytes) => bytes
                .checked_mul(2)
                .and_then(|bytes| bytes.checked_add(QUEUE_UNIT_BYTES - 1))
                .map(|bytes| bytes / QUEUE_UNIT_BYTES * QUEUE_UNIT_BYTES)
                .ok_or_else(|| Error::invalid_input("pipeline run reservation overflow"))?,
            None => QUEUE_UNIT_BYTES,
        };
        let fixed_slots = (workers as u64)
            .checked_add(queue_runs.unwrap_or(0) as u64)
            .ok_or_else(|| Error::invalid_input("pipeline worker count overflow"))?;
        // With no explicit queue count, each admitted merger gets one queue
        // slot as well as its independent current-input reservation.
        let per_merger = minimum_run_bytes
            .checked_mul(if queue_runs.is_some() { 1 } else { 2 })
            .and_then(|bytes| bytes.checked_add(merge_memory_limit_bytes))
            .ok_or_else(|| Error::invalid_input("pipeline merge reservation overflow"))?;
        let available = fixed_slots
            .checked_mul(minimum_run_bytes)
            .and_then(|bytes| total_budget.checked_sub(bytes))
            .unwrap_or(0);
        let max_merge_workers = limit_compute_concurrency(merge_workers);
        let effective_workers = (available / per_merger).min(max_merge_workers as u64) as usize;
        if effective_workers == 0 || minimum_run_bytes > output_target_bytes / 4 {
            return Err(Error::invalid_input(format!(
                "FTS pipeline output target {output_target_bytes} and run reservation {minimum_run_bytes} exceed total budget {total_budget} with workers={workers}, requested_merge_workers={merge_workers}, queue_runs={queue_runs:?}"
            )));
        }
        let queue_runs = queue_runs.unwrap_or(effective_workers);
        // Only admitted consumers are spawned. A waiting extra consumer must
        // not depend on a slot retained by a completed consumer's tail.
        let remaining = total_budget - merge_memory_limit_bytes * effective_workers as u64;
        let slots = workers as u64 + effective_workers as u64 + queue_runs as u64;
        let max_run_bytes =
            (remaining / slots).min(output_target_bytes / 4) / QUEUE_UNIT_BYTES * QUEUE_UNIT_BYTES;
        let queue_memory_bytes = max_run_bytes
            .checked_mul(queue_runs as u64)
            .ok_or_else(|| Error::invalid_input("merge queue reservation overflow"))?;
        let run_memory_limit_bytes = run.unwrap_or(max_run_bytes / 2);
        if max_run_bytes < minimum_run_bytes
            || queue_memory_bytes / QUEUE_UNIT_BYTES > u32::MAX as u64
            || queue_memory_bytes / QUEUE_UNIT_BYTES > Semaphore::MAX_PERMITS as u64
        {
            return Err(Error::invalid_input(format!(
                "invalid FTS pipeline budgets: total={total_budget}, workers={workers}, merge_workers={effective_workers}, queue_runs={queue_runs}, output_target={output_target_bytes}, max_run={max_run_bytes}, run_trigger={run_memory_limit_bytes}"
            )));
        }
        Ok(Self {
            requested_merge_workers: merge_workers,
            merge_workers: effective_workers,
            queue_runs,
            queue_memory_bytes,
            run_memory_limit_bytes,
            max_run_bytes,
            output_target_bytes,
            total_memory_bytes: total_budget,
            final_target_bytes: None,
            merge_memory_limit_bytes,
        })
    }
}

fn optional_mib(name: &str) -> Result<Option<u64>> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) => value
            .parse::<u64>()
            .ok()
            .and_then(|mib| mib.checked_mul(1 << 20))
            .map(Some)
            .ok_or_else(|| {
                Error::invalid_input(format!("{name} must be a MiB count, got {value:?}"))
            }),
        Err(error) => Err(Error::invalid_input(format!("invalid {name}: {error}"))),
    }
}

pub(super) struct Run {
    builder: InnerBuilder,
    lease: Option<Arc<SegmentLease>>,
    permit: OwnedSemaphorePermit,
}

#[derive(Clone)]
pub(super) struct RunSender {
    sender: Sender<Run>,
    bytes: Arc<Semaphore>,
    max_run_bytes: u64,
    stop: Stop,
}

impl RunSender {
    pub(super) fn new(config: Config) -> (Self, Receiver<Run>) {
        let (sender, receiver) = async_channel::bounded(config.queue_runs);
        let bytes = Arc::new(Semaphore::new(
            (config.queue_memory_bytes / QUEUE_UNIT_BYTES) as usize,
        ));
        (
            Self {
                sender,
                bytes,
                max_run_bytes: config.max_run_bytes,
                stop: Stop::default(),
            },
            receiver,
        )
    }

    pub(super) async fn send(
        &self,
        builder: InnerBuilder,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<()> {
        let size = builder.memory_size();
        if size > self.max_run_bytes {
            return Err(Error::invalid_input(format!(
                "FTS pipeline run {size} bytes exceeds its {}-byte reservation",
                self.max_run_bytes
            )));
        }
        let units = u32::try_from(size.div_ceil(QUEUE_UNIT_BYTES)).map_err(|error| {
            Error::invalid_input(format!("FTS pipeline run size {size}: {error}"))
        })?;
        let permit = tokio::select! {
            biased;
            _ = self.stop.cancelled() => {
                return Err(Error::prerequisite_failed("FTS pipeline cancelled"));
            }
            _ = self.sender.closed() => {
                return Err(Error::prerequisite_failed("FTS pipeline merge consumer closed"));
            }
            permit = self.bytes.clone().acquire_many_owned(units) => {
                permit.map_err(|error| Error::prerequisite_failed(format!("FTS pipeline queue closed: {error}")))?
            }
        };
        tokio::select! {
            biased;
            _ = self.stop.cancelled() => Err(Error::prerequisite_failed("FTS pipeline cancelled")),
            result = self.sender.send(Run { builder, lease, permit }) => result
                .map_err(|_| Error::prerequisite_failed("FTS pipeline merge consumer closed")),
        }
    }
}

enum MergeOutcome {
    Merged(InnerBuilder),
    Full {
        previous: Box<InnerBuilder>,
        incoming: InnerBuilder,
    },
}

fn merge_runs(
    mut previous: InnerBuilder,
    incoming: InnerBuilder,
    budget: u64,
) -> Result<MergeOutcome> {
    let combined = previous
        .memory_size()
        .checked_add(incoming.memory_size())
        .ok_or_else(|| Error::invalid_input("FTS pipeline merge memory size overflow"))?;
    let documents = previous
        .docs
        .len()
        .checked_add(incoming.docs.len())
        .ok_or_else(|| Error::invalid_input("FTS pipeline document count overflow"))?;
    let scratch = incoming
        .posting_lists
        .iter()
        .try_fold(0, |maximum, posting| {
            posting
                .merge_scratch_bytes()
                .map(|bytes| maximum.max(bytes))
        })?;
    let (retained_growth, transient_scratch) =
        previous.estimate_merge_admission_bytes(&incoming)?;
    let exact_admission = combined
        .checked_add(retained_growth as u64)
        .and_then(|bytes| bytes.checked_add(transient_scratch as u64))
        .ok_or_else(|| Error::invalid_input("FTS merge admission working set overflow"))?;
    // Both compressed inputs, exact retained + transient scratch growth, and
    // block positions scratch must fit within `budget`.
    let working_set = combined
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(scratch))
        .ok_or_else(|| Error::invalid_input("FTS merge working set overflow"))?
        .max(exact_admission);
    if working_set >= budget || documents > u32::MAX as usize {
        return Ok(MergeOutcome::Full {
            previous: Box::new(previous),
            incoming,
        });
    }
    previous.merge_from(incoming)?;
    Ok(MergeOutcome::Merged(previous))
}

type PendingWriteHandle = lance_core::utils::tokio::JoinHandle<Result<(u64, Vec<IndexFile>, f64)>>;

async fn collect_pending_write(
    pending_write: &mut Option<PendingWriteHandle>,
    partitions: &mut Vec<u64>,
    files: &mut Vec<IndexFile>,
    write_seconds: &mut f64,
) -> Result<()> {
    if let Some(handle) = pending_write.take() {
        let (id, written, elapsed) = handle.await.map_err(Error::from)??;
        files.extend(written);
        partitions.push(id);
        *write_seconds += elapsed;
    }
    Ok(())
}

async fn drain_pending_write_on_exit(pending_write: &mut Option<PendingWriteHandle>) -> Result<()> {
    if let Some(handle) = pending_write.take() {
        let _ = handle.await.map_err(Error::from)??;
    }
    Ok(())
}

async fn consume_worker(
    receiver: Receiver<Run>,
    store: Arc<dyn IndexStore>,
    config: Config,
    worker: usize,
    stop: Stop,
) -> Result<WorkerOutput> {
    let started = Instant::now();
    let mut accumulated: Option<InnerBuilder> = None;
    let mut pending_write: Option<PendingWriteHandle> = None;
    let mut partitions = Vec::new();
    let mut files = Vec::new();
    let mut runs = 0usize;
    let mut merge_seconds = 0.0;
    let mut write_seconds = 0.0;
    let mut max_run_bytes = 0;
    let mut max_output_bytes = 0;
    let mut undersized_partitions = 0;

    let loop_result: Result<()> = async {
        loop {
            let Run {
                builder,
                lease,
                permit,
            } = if let Some(write_handle) = pending_write.as_mut() {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => return Ok(()),
                    joined = write_handle => {
                        pending_write = None;
                        let (id, written, elapsed) = joined.map_err(Error::from)??;
                        files.extend(written);
                        partitions.push(id);
                        write_seconds += elapsed;
                        continue;
                    }
                    run = receiver.recv() => match run {
                        Ok(run) => run,
                        Err(_) => break,
                    },
                }
            } else {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => return Ok(()),
                    run = receiver.recv() => match run {
                        Ok(run) => run,
                        Err(_) => break,
                    },
                }
            };
            // The consumer has a separate input reservation. Release queue credit
            // before CPU work or I/O so producers can continue filling the pipeline.
            drop(permit);
            runs += 1;
            max_run_bytes = max_run_bytes.max(builder.memory_size());
            accumulated = Some(match accumulated.take() {
                Some(previous) => {
                    let merging = Instant::now();
                    let outcome = spawn_cpu(move || {
                        let _run_lease = lease;
                        merge_runs(previous, builder, config.merge_memory_limit_bytes)
                    })
                    .await?;
                    merge_seconds += merging.elapsed().as_secs_f64();
                    if stop.is_cancelled() {
                        return Ok(());
                    }
                    match outcome {
                        MergeOutcome::Merged(merged) => merged,
                        MergeOutcome::Full { previous, incoming } => {
                            undersized_partitions +=
                                usize::from(previous.memory_size() < config.output_target_bytes);
                            collect_pending_write(
                                &mut pending_write,
                                &mut partitions,
                                &mut files,
                                &mut write_seconds,
                            )
                            .await?;
                            if stop.is_cancelled() {
                                return Ok(());
                            }
                            let write_store = store.clone();
                            let write_stop = stop.clone();
                            pending_write = Some(spawn(async move {
                                let writing = Instant::now();
                                let (id, written) =
                                    merge::write_run(*previous, write_store.as_ref(), &write_stop)
                                        .await?;
                                Ok((id, written, writing.elapsed().as_secs_f64()))
                            }));
                            incoming
                        }
                    }
                }
                None => {
                    // `builder` moves into the pre-reserved merger working set.
                    drop(lease);
                    builder
                }
            });
            if let Some(builder) = &accumulated {
                max_output_bytes = max_output_bytes.max(builder.memory_size());
            }
            if let Some(builder) =
                accumulated.take_if(|builder| builder.memory_size() >= config.output_target_bytes)
            {
                collect_pending_write(
                    &mut pending_write,
                    &mut partitions,
                    &mut files,
                    &mut write_seconds,
                )
                .await?;
                if stop.is_cancelled() {
                    return Ok(());
                }
                let write_store = store.clone();
                let write_stop = stop.clone();
                pending_write = Some(spawn(async move {
                    let writing = Instant::now();
                    let (id, written) =
                        merge::write_run(builder, write_store.as_ref(), &write_stop).await?;
                    Ok((id, written, writing.elapsed().as_secs_f64()))
                }));
            }
        }
        collect_pending_write(
            &mut pending_write,
            &mut partitions,
            &mut files,
            &mut write_seconds,
        )
        .await
    }
    .await;

    if let Err(error) = loop_result {
        stop.cancel();
        let _ = drain_pending_write_on_exit(&mut pending_write).await;
        return Err(error);
    }
    if stop.is_cancelled() {
        let _ = drain_pending_write_on_exit(&mut pending_write).await;
        return Ok(WorkerOutput::default());
    }
    log::info!(
        "FTS_PIPELINE_WORKER_COMPLETE worker={} runs={} partitions={} merge_task_seconds={:.3} write_seconds={:.3} \
         undersized_partitions={} max_run_bytes={} max_output_bytes={} tail_bytes={} elapsed_seconds={:.3}",
        worker,
        runs,
        partitions.len(),
        merge_seconds,
        write_seconds,
        undersized_partitions,
        max_run_bytes,
        max_output_bytes,
        accumulated.as_ref().map_or(0, InnerBuilder::memory_size),
        started.elapsed().as_secs_f64()
    );
    Ok(WorkerOutput {
        partitions,
        files,
        tail_partition: accumulated.map(|builder| TailPartition {
            builder,
            lease: None,
        }),
    })
}

pub(super) async fn finish_tails(
    mut output: WorkerOutput,
    mut tails: Vec<InnerBuilder>,
    store: Arc<dyn IndexStore>,
    config: Config,
    mut merge_reservation: Option<&mut MemoryReservation>,
    stop: &Stop,
) -> Result<WorkerOutput> {
    // Producers and consumers are joined. Merge smallest tails first so a large
    // tail cannot strand smaller ones. When a `MemoryReservation` is active,
    // any working set above the current reservation MUST be explicitly
    // re-acquired via `try_grow` before merging and released afterward so
    // pipeline tail merges never spend beyond their pool reservation.
    tails.sort_unstable_by_key(|builder| std::cmp::Reverse(builder.memory_size()));
    let mut idle_bytes = tails.iter().try_fold(0u64, |bytes, tail| {
        bytes
            .checked_add(tail.memory_size())
            .ok_or_else(|| Error::invalid_input("FTS pipeline tail memory overflow"))
    })?;
    let base_reserved = merge_reservation
        .as_deref()
        .map_or(0, MemoryReservation::size);
    let mut accumulated: Option<InnerBuilder> = None;
    let tail_count = tails.len();
    let previous_partitions = output.partitions.len();
    while let Some(incoming) = tails.pop() {
        if stop.is_cancelled() {
            return Ok(WorkerOutput::default());
        }
        idle_bytes -= incoming.memory_size();
        accumulated = Some(match accumulated.take() {
            Some(previous) => {
                let max_budget = config
                    .total_memory_bytes
                    .checked_sub(idle_bytes)
                    .ok_or_else(|| {
                        Error::invalid_input("FTS pipeline tails exceed total budget")
                    })?;
                let (retained_growth, transient_scratch) =
                    previous.estimate_merge_admission_bytes(&incoming)?;
                let combined = previous
                    .memory_size()
                    .checked_add(incoming.memory_size())
                    .ok_or_else(|| {
                        Error::invalid_input("FTS pipeline merge memory size overflow")
                    })?;
                let scratch =
                    incoming
                        .posting_lists
                        .iter()
                        .try_fold(0u64, |maximum, posting| {
                            posting
                                .merge_scratch_bytes()
                                .map(|bytes| maximum.max(bytes))
                        })?;
                let exact_admission = combined
                    .checked_add(retained_growth as u64)
                    .and_then(|bytes| bytes.checked_add(transient_scratch as u64))
                    .ok_or_else(|| Error::invalid_input("FTS pipeline tail admission overflow"))?;
                let required_working_set = combined
                    .checked_mul(2)
                    .and_then(|bytes| bytes.checked_add(scratch))
                    .ok_or_else(|| Error::invalid_input("FTS pipeline tail working set overflow"))?
                    .max(exact_admission);

                let (admitted, effective_budget, grew_by) = if required_working_set >= max_budget {
                    (false, 0, 0usize)
                } else if let Some(reservation) = merge_reservation.as_deref_mut() {
                    let required_total = idle_bytes
                        .checked_add(required_working_set)
                        .and_then(|b| b.checked_add(1))
                        .unwrap_or(u64::MAX);
                    let target_reserved = usize::try_from(required_total).unwrap_or(usize::MAX);
                    let current_reserved = reservation.size();
                    if target_reserved > current_reserved {
                        let extra = target_reserved - current_reserved;
                        if reservation.try_grow(extra).is_ok() {
                            let reserved_budget = (reservation.size() as u64)
                                .saturating_sub(idle_bytes)
                                .min(max_budget);
                            (true, reserved_budget, extra)
                        } else {
                            (false, 0, 0)
                        }
                    } else {
                        let reserved_budget = (current_reserved as u64)
                            .saturating_sub(idle_bytes)
                            .min(max_budget);
                        (true, reserved_budget, 0)
                    }
                } else {
                    (true, max_budget, 0)
                };

                let outcome = if admitted {
                    let res =
                        spawn_cpu(move || merge_runs(previous, incoming, effective_budget)).await?;
                    if grew_by > 0
                        && let Some(reservation) = merge_reservation.as_deref_mut()
                    {
                        let live_after = match &res {
                            MergeOutcome::Merged(b) => idle_bytes.saturating_add(b.memory_size()),
                            MergeOutcome::Full { previous, incoming } => idle_bytes
                                .saturating_add(previous.memory_size())
                                .saturating_add(incoming.memory_size()),
                        };
                        let shrink_target = base_reserved
                            .max(usize::try_from(live_after).unwrap_or(usize::MAX))
                            .min(reservation.size());
                        let shrink_by = reservation.size().saturating_sub(shrink_target);
                        if shrink_by > 0 {
                            reservation.shrink(shrink_by);
                        }
                    }
                    res
                } else {
                    MergeOutcome::Full {
                        previous: Box::new(previous),
                        incoming,
                    }
                };
                if stop.is_cancelled() {
                    return Ok(WorkerOutput::default());
                }
                match outcome {
                    MergeOutcome::Merged(builder) => builder,
                    MergeOutcome::Full { previous, incoming } => {
                        let (id, files) = merge::write_run(*previous, store.as_ref(), stop).await?;
                        output.files.extend(files);
                        output.partitions.push(id);
                        incoming
                    }
                }
            }
            None => incoming,
        });
        if let Some(builder) =
            accumulated.take_if(|builder| builder.memory_size() >= config.output_target_bytes)
        {
            let (id, files) = merge::write_run(builder, store.as_ref(), stop).await?;
            output.files.extend(files);
            output.partitions.push(id);
        }
    }
    if !stop.is_cancelled()
        && let Some(builder) = accumulated
    {
        let (id, files) = merge::write_run(builder, store.as_ref(), stop).await?;
        output.files.extend(files);
        output.partitions.push(id);
    }
    log::info!(
        "FTS_PIPELINE_TAILS_COMPLETE tails={} partitions={}",
        tail_count,
        output.partitions.len() - previous_partitions
    );
    output.partitions.sort_unstable();
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::inverted::index::TokenSetFormat;
    use crate::scalar::lance_format::LanceIndexStore;
    use arrow_array::cast::AsArray;
    use lance_core::cache::LanceCache;
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use std::sync::atomic::AtomicBool;
    use tokio::sync::oneshot;

    fn small_run(id: u64) -> InnerBuilder {
        let mut builder = InnerBuilder::new(id, false, TokenSetFormat::default());
        builder.tokens.get_or_add(&format!("token{id}"));
        let mut posting = super::super::PostingListBuilder::new(false);
        for row in 0..128 {
            let doc = builder.docs.append(id * 128 + row, 1);
            posting.add(doc, super::super::PositionRecorder::Count(1));
        }
        builder.posting_lists.push(posting);
        builder
    }

    #[rstest::rstest]
    #[case::query_target(2 << 30)]
    #[case::streamed_output_larger_than_memory(32 << 30)]
    fn final_target_does_not_change_live_memory_reservations(#[case] target: u64) -> Result<()> {
        let original = Config::new(16 << 30, 16, 2, None, Some(64 << 20), None)?;
        assert_eq!(original.final_target_bytes, None);
        let tuned = original.with_final_target(target)?;
        assert_eq!(tuned.final_target_bytes, Some(target));
        assert_eq!(tuned.total_memory_bytes, original.total_memory_bytes);
        assert_eq!(tuned.merge_workers, original.merge_workers);
        assert_eq!(tuned.output_target_bytes, original.output_target_bytes);
        assert_eq!(tuned.max_run_bytes, original.max_run_bytes);
        assert_eq!(tuned.queue_memory_bytes, original.queue_memory_bytes);
        assert_eq!(
            tuned.merge_memory_limit_bytes,
            original.merge_memory_limit_bytes
        );
        Ok(())
    }

    #[test]
    fn final_target_rejects_zero() -> Result<()> {
        let error = Config::new(16 << 30, 16, 2, None, Some(64 << 20), None)?
            .with_final_target(0)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("FINAL_TARGET_MIB must be positive")
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_output_target_is_not_the_working_set_limit() -> Result<()> {
        let target_bytes = 64 << 10;
        let config = Config::new(2 << 20, 1, 1, Some(target_bytes), None, None)?;
        let builders = (0..8).map(small_run).collect::<Vec<_>>();
        let retained = builders.iter().map(InnerBuilder::memory_size).sum::<u64>();
        assert!(retained < target_bytes && 4 * retained > target_bytes);
        let (sender, receiver) = RunSender::new(config);
        let producer = tokio::spawn(async move {
            for builder in builders {
                sender.send(builder, None).await?;
            }
            Result::Ok(())
        });
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("index"),
            Arc::new(LanceCache::no_cache()),
        ));
        let output = consume_worker(receiver, store, config, 0, Stop::default()).await?;
        producer.await??;
        assert_eq!(
            output.partitions.len() + usize::from(output.tail_partition.is_some()),
            1,
            "runs that fit one final partition must not be cut at target / 4"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_drains_all_merger_tails_together() -> Result<()> {
        let config = Config::new(2 << 20, 1, 3, Some(64 << 10), None, None)?;
        assert_eq!(config.merge_workers, 3);
        let mut tasks = JoinSet::new();
        for id in 0..3 {
            tasks.spawn(async move {
                Ok(WorkerOutput {
                    tail_partition: Some(TailPartition {
                        builder: small_run(id),
                        lease: None,
                    }),
                    ..Default::default()
                })
            });
        }
        let stop = Stop::default();
        let (output, tails) = finish_workers(tasks, &stop).await?;
        assert_eq!(tails.len(), 3);
        assert!(output.files.is_empty() && output.partitions.is_empty());
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("index"),
            Arc::new(LanceCache::no_cache()),
        ));
        let output = finish_tails(output, tails, store.clone(), config, None, &stop).await?;
        assert_eq!(output.partitions.len(), 1);
        let docs = store
            .open_index_file(&super::super::doc_file_path(output.partitions[0]))
            .await?;
        assert_eq!(docs.num_rows(), 384);
        let batch = docs.read_range(0..384, None).await?;
        let mut rows = batch[lance_core::ROW_ADDR]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values()
            .to_vec();
        rows.sort_unstable();
        assert_eq!(rows, (0..384).collect::<Vec<u64>>());
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_closed_channel_does_not_hide_consumer_error() -> Result<()> {
        let mut tasks = JoinSet::new();
        tasks.spawn(async {
            Result::<WorkerOutput>::Err(Error::prerequisite_failed("consumer closed"))
        });
        tasks.spawn(async {
            tokio::task::yield_now().await;
            Result::<WorkerOutput>::Err(Error::io("injected original write error"))
        });
        let error = finish_workers(tasks, &Stop::default())
            .await
            .err()
            .expect("the write failure must be returned");
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("injected original write error"));
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_failure_waits_for_inflight_cpu() -> Result<()> {
        let mut tasks = JoinSet::new();
        let (started, running) = oneshot::channel();
        let completed = Arc::new(AtomicBool::new(false));
        let cpu_completed = completed.clone();
        let owner = Arc::new(());
        let weak_owner = Arc::downgrade(&owner);
        tasks.spawn(async move {
            spawn_cpu(move || {
                // Notify the failing async sibling, then do fixed CPU work.
                // The CPU pool never waits on a channel or test barrier.
                let _ = started.send(());
                let mut state = 0u64;
                for value in 0..2_000_000 {
                    state = std::hint::black_box(state.rotate_left(7) ^ value);
                }
                std::hint::black_box(state);
                drop(owner);
                cpu_completed.store(true, Ordering::SeqCst);
                Result::Ok(())
            })
            .await?;
            Result::Ok(WorkerOutput::default())
        });
        tasks.spawn(async move {
            running.await.expect("CPU work must start");
            Err(Error::io("injected failure during CPU merge"))
        });
        let stop = Stop::default();
        let error = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            finish_workers(tasks, &stop),
        )
        .await
        .expect("supervisor must drain fixed CPU work")
        .err()
        .expect("the original failure must be returned");
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure during CPU merge")
        );
        assert!(completed.load(Ordering::SeqCst));
        assert!(weak_owner.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn test_pipeline_reserves_decoded_positions_before_merging() -> Result<()> {
        let mut previous = InnerBuilder::new_with_format_version_and_block_size(
            0,
            true,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V3,
            256,
        );
        previous.docs.append(0, 0);
        let mut incoming = InnerBuilder::new_with_format_version_and_block_size(
            1,
            true,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V3,
            256,
        );
        incoming.tokens.get_or_add("repeated");
        let doc = incoming.docs.append(1, 65_536);
        let mut posting =
            super::super::PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                true,
                incoming.posting_tail_codec,
                256,
            );
        posting.add(
            doc,
            super::super::PositionRecorder::Position((0..65_536).collect()),
        );
        incoming.posting_lists.push(posting);
        let budget = 512 << 10;
        assert!(4 * (previous.memory_size() + incoming.memory_size()) < budget);
        // The compressed runs fit, but decoding all positions in this posting
        // would exceed the merger's working set. Keep both valid partitions.
        assert!(matches!(
            merge_runs(previous, incoming, budget)?,
            MergeOutcome::Full { .. }
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_merge_failure_releases_queued_runs() -> Result<()> {
        let config = Config::new(256 << 10, 1, 1, None, None, Some(2))?;
        let (sender, receiver) = RunSender::new(config);
        let credit = sender.bytes.clone();
        let stop = sender.stop.clone();
        for (id, positions) in [(0, false), (1, true)] {
            let mut builder = InnerBuilder::new(id, positions, TokenSetFormat::default());
            builder.docs.append(id, 0);
            sender.send(builder, None).await?;
        }
        drop(sender);
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("index"),
            Arc::new(LanceCache::no_cache()),
        ));
        let error = consume_worker(receiver, store.clone(), config, 0, stop)
            .await
            .err()
            .expect("merging incompatible runs must fail");
        assert!(matches!(error, Error::Index { .. }), "{error}");
        assert!(error.to_string().contains("mismatched positions"));
        assert_eq!(
            credit.available_permits(),
            (config.queue_memory_bytes / QUEUE_UNIT_BYTES) as usize
        );
        assert!(store.list_files_with_sizes().await?.is_empty());
        Ok(())
    }

    #[rstest::rstest]
    #[case::no_positions(false)]
    #[case::with_positions(true)]
    fn test_posting_append_from_matches_entrywise_merge(
        #[case] with_positions: bool,
        #[values(128, 256)] block_size: u32,
    ) -> Result<()> {
        use crate::scalar::inverted::index::{
            PostingListBuilder, PostingMergeScratch, PostingTailCodec,
        };

        let make_positions = |doc: u32, count: u32| -> Vec<u32> {
            (0..count)
                .map(|i| (doc % 7) * 3 + i * (1 + (doc % 5)))
                .collect()
        };
        let build_list = |doc_count: u32, freq_pattern: u32| -> PostingListBuilder {
            let mut builder = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                with_positions,
                PostingTailCodec::VarintDelta,
                block_size as usize,
            );
            for doc in 0..doc_count {
                let freq = match freq_pattern {
                    0 => 1 + (doc % 3),
                    1 if doc.is_multiple_of(block_size) => 200, // PFor frequency exception
                    1 => 10 + (doc % 9),
                    _ => 1 + (doc % 20),
                };
                if with_positions {
                    builder.add(
                        doc * 2,
                        super::super::PositionRecorder::Position(make_positions(doc, freq).into()),
                    );
                } else {
                    builder.add(doc * 2, super::super::PositionRecorder::Count(freq));
                }
            }
            builder
        };

        // Cover: empty self (offset 0 & >0), aligned self (tail_len == 0),
        // non-crossing tail merge (both empty and non-empty encoded_bytes),
        // exact boundary crossing, and multi-block crossing.
        let cases: &[(u32, u32, u32, u32, u32)] = &[
            (0, 0, 17, 0, 0),
            (0, 0, 2 * block_size + 4, 1, 50),
            (block_size, 0, 2 * block_size + 9, 1, 4 * block_size),
            (block_size, 1, block_size, 0, 4 * block_size),
            (15, 0, 20, 0, 40),
            (15, 1, 20, 1, 40),
            (20, 1, block_size - 20, 0, 100),
            (50, 1, 2 * block_size + 14, 2, 300),
            (block_size + 72, 2, 2 * block_size + 44, 1, 7 * block_size),
        ];
        let mut scratch = PostingMergeScratch::default();
        for &(lhs_docs, lhs_pat, rhs_docs, rhs_pat, offset) in cases {
            let mut fast = build_list(lhs_docs, lhs_pat);
            let rhs_fast = build_list(rhs_docs, rhs_pat);
            let mut reference = build_list(lhs_docs, lhs_pat);
            let rhs_ref = build_list(rhs_docs, rhs_pat);

            fast.append_from(rhs_fast, offset, &mut scratch)?;
            rhs_ref.for_each_entry(|doc_id, freq, positions| {
                let rec = match positions {
                    Some(pos) => super::super::PositionRecorder::Position(pos.into()),
                    None => super::super::PositionRecorder::Count(freq),
                };
                reference.add(doc_id + offset, rec);
                Ok::<(), Error>(())
            })?;

            assert_eq!(
                fast.iter().collect::<Vec<_>>(),
                reference.iter().collect::<Vec<_>>(),
                "mismatch for case ({lhs_docs}, {lhs_pat}, {rhs_docs}, {rhs_pat}, {offset})"
            );
            assert_eq!(
                fast.merge_scratch_bytes()?,
                reference.merge_scratch_bytes()?,
                "scratch bound mismatch for case ({lhs_docs}, {lhs_pat}, {rhs_docs}, {rhs_pat}, {offset})"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_pipeline_async_write_overlap_emits_all_partitions() -> Result<()> {
        let first = small_run(0);
        let run_size = first.memory_size().div_ceil(1024) * 1024;
        // Set output_target so every second run triggers a background write.
        let target = run_size + run_size / 2;
        let config = Config {
            requested_merge_workers: 1,
            merge_workers: 1,
            queue_runs: 2,
            queue_memory_bytes: 4 * run_size,
            run_memory_limit_bytes: run_size,
            max_run_bytes: 2 * run_size,
            output_target_bytes: target,
            total_memory_bytes: 16 * target,
            final_target_bytes: None,
            merge_memory_limit_bytes: 3 * target,
        };
        let (sender, receiver) = RunSender::new(config);
        let producer = tokio::spawn(async move {
            for id in 0..7 {
                sender.send(small_run(id), None).await?;
            }
            Result::Ok(())
        });
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::memory()),
            Path::from("index"),
            Arc::new(LanceCache::no_cache()),
        ));
        let output = consume_worker(receiver, store.clone(), config, 0, Stop::default()).await?;
        producer.await??;
        // All 7 runs (7 * 128 = 896 docs) must be accounted for across written
        // partitions and the remaining tail partition.
        let mut total_docs = output
            .tail_partition
            .as_ref()
            .map_or(0, |tail| tail.builder.docs.len());
        assert!(
            output.partitions.len() >= 2,
            "expected multiple overlapped background writes, got {}",
            output.partitions.len()
        );
        for id in output.partitions {
            let docs = store
                .open_index_file(&super::super::doc_file_path(id))
                .await?;
            total_docs += docs.num_rows();
        }
        assert_eq!(total_docs, 7 * 128);
        Ok(())
    }
}
