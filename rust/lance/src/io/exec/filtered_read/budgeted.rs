// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Filtered reads under a session read memory budget: the read units a
//! scan's partitions share, and the streams that admit them before reading.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;

use lance_datafusion::resources::DataFusionMemoryReserver;
use lance_io::scheduler::SchedulerConfig;

use super::super::{budget_wait_time, utils::query_read_budget};
use super::*;

impl FilteredReadExec {
    pub(crate) fn with_accounted_batches(&self, batch_size: u32) -> Result<Self> {
        if !matches!(self.input, RowSelector::AllRows)
            || !matches!(
                self.options.threading_mode,
                FilteredReadThreadingMode::OnePartitionMultipleThreads(_)
            )
            || self.options.full_filter.is_some()
            || self.options.refine_filter.is_some()
        {
            return Err(Error::not_supported(
                "accounted scans require a single-partition read without filters or index input",
            ));
        }
        let mut read = self.carry_read_estimates(Self::try_new(
            self.dataset.clone(),
            self.options.clone(),
            None,
        )?);
        read.plan = self.plan.clone();
        read.accounted_batch_size = Some(batch_size);
        Ok(read)
    }

    pub(crate) fn supplies_accounted_batches(&self) -> bool {
        self.accounted_batch_size.is_some()
    }
}

pub(super) fn scan_budget(
    dataset: &Dataset,
    options: &FilteredReadOptions,
    context: &Arc<TaskContext>,
    metrics: &ExecutionPlanMetricsSet,
    partition: usize,
    decoded_column_widths: Option<Arc<DecodedColumnWidths>>,
    accounted_batch_size: Option<u32>,
) -> Result<Option<ScanBudget>> {
    let scan_budget = query_read_budget(&dataset.session, context).map(|reader| {
        ScanBudget::new(
            reader,
            budget_wait_time(metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition)),
        )
        .with_decoded_column_widths(decoded_column_widths)
    });
    let Some(batch_size) = accounted_batch_size else {
        return Ok(scan_budget);
    };
    let budget = scan_budget.ok_or_else(|| {
        Error::invalid_input("accounted scan requires a session read memory budget")
    })?;
    let resources = DataFusionMemoryReserver::from_context(context)?.ok_or_else(|| {
        Error::invalid_input("accounted scan requires an accounted scan TaskContext")
    })?;
    let schema = Arc::new(options.projection.to_arrow_schema());
    budget
        .with_resources(resources, schema, batch_size as usize)
        .map(Some)
}

pub(super) type FragmentUnit = (Arc<OpenedFragmentRead>, ReadUnit);
pub(super) type FragmentUnitStream = BoxStream<'static, Result<FragmentUnit>>;

/// The units of a budgeted read, which its partitions take from a bounded
/// channel, so a partition whose consumer stops polling holds no lock the
/// others need.
pub(super) struct SharedUnits {
    units: async_channel::Receiver<Result<FragmentUnit>>,
    /// Shared with every partition's stream, which may outlive the plan.
    producer: Arc<SpawnedTask<()>>,
    scan_budget: ScanBudget,
    /// Units each partition reads ahead: the scan's read-ahead split among
    /// its partitions.
    readahead: usize,
}

impl SharedUnits {
    fn new(
        mut units: FragmentUnitStream,
        readahead: usize,
        partitions: usize,
        scan_budget: ScanBudget,
    ) -> Self {
        let (sender, receiver) = async_channel::bounded(readahead.max(1));
        let producer = SpawnedTask::spawn(capture_compute_concurrency(async move {
            loop {
                // A panic would otherwise close the channel, which partitions
                // take as the end of the read.
                let (unit, last) = match AssertUnwindSafe(units.next()).catch_unwind().await {
                    Ok(Some(unit)) => (unit, false),
                    Ok(None) => return,
                    Err(_) => (
                        Err(Error::internal("producing read units panicked".to_string())),
                        true,
                    ),
                };
                if sender.send(unit).await.is_err() || last {
                    return;
                }
            }
        }));
        Self {
            units: receiver,
            producer: Arc::new(producer),
            scan_budget,
            readahead: readahead.div_ceil(partitions.max(1)),
        }
    }
}

impl FilteredReadStream {
    /// Create the I/O scheduler for a read, with the I/O buffer of
    /// [`io_buffer_size`]
    pub(super) fn make_scan_scheduler(
        dataset: &Dataset,
        options: &FilteredReadOptions,
    ) -> Arc<ScanScheduler> {
        let obj_store = dataset.table_state.object_store.clone();
        let scheduler_config = match io_buffer_size(dataset, options) {
            Some(io_buffer_size_bytes) => SchedulerConfig::new(io_buffer_size_bytes),
            None => SchedulerConfig::max_bandwidth(obj_store.as_ref()),
        };
        ScanScheduler::new(obj_store, scheduler_config)
    }

    pub(super) fn init_scan_scheduler(
        dataset: &Dataset,
        options: &FilteredReadOptions,
        scheduler: Option<Arc<ScanScheduler>>,
        budget: Option<&ScanBudget>,
    ) -> Result<Arc<ScanScheduler>> {
        let scheduler = scheduler.unwrap_or_else(|| Self::make_scan_scheduler(dataset, options));
        if let Some(pool) = budget.and_then(ScanBudget::memory_reserver) {
            scheduler.with_memory_reserver(pool)
        } else {
            Ok(scheduler)
        }
    }

    /// The read's tasks under a read memory limit. With several partitions, the
    /// partitions take the units from the returned [`SharedUnits`] instead
    /// and the task stream is empty.
    pub(super) fn budgeted_streams(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        threading_mode: FilteredReadThreadingMode,
        scan_budget: ScanBudget,
    ) -> (
        BoxStream<'static, Result<MaterializedReadBatchesFut>>,
        Option<SharedUnits>,
    ) {
        if scan_budget.is_whole_read() {
            let tasks =
                Self::budgeted_whole_read_stream(opener, scoped_fragments, readahead, scan_budget);
            return (tasks, None);
        }
        let units =
            Self::budgeted_unit_stream(opener, scoped_fragments, readahead, scan_budget.clone());
        match threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => (
                Self::budgeted_task_stream(units, readahead, scan_budget),
                None,
            ),
            FilteredReadThreadingMode::MultiplePartitions(partitions) => {
                let shared = SharedUnits::new(units, readahead, partitions, scan_budget);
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
    ) -> FragmentUnitStream {
        futures::stream::iter(scoped_fragments)
            .map(move |scoped_fragment| {
                let scan = scan.clone();
                let opener = opener.clone();
                SpawnedTask::spawn(capture_compute_concurrency(
                    async move {
                        let fragment = opener.open(scoped_fragment).await?;
                        let units = fragment.plan_units(&scan).await?;
                        Ok::<_, Error>(futures::stream::iter(
                            units
                                .into_iter()
                                .map(move |unit| Ok((fragment.clone(), unit))),
                        ))
                    }
                    .in_current_span(),
                ))
                .map(|thread_result| thread_result.unwrap())
            })
            .buffered(readahead)
            .try_flatten()
            .boxed()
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
            let unit_reservation = admission.reserve_unit(&mut unit).await?;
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

    /// One partition's tasks from the shared units, admitted with its own
    /// reader since partitions are consumed independently.
    pub(super) fn partition_task_stream(
        shared: &SharedUnits,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let scan_budget = shared.scan_budget.sibling();
        let units = (shared.units.clone(), shared.producer.clone());
        let units = futures::stream::unfold(units, |(units, producer)| async move {
            let unit = units.recv().await.ok()?;
            Some((unit, (units, producer)))
        })
        .boxed();
        Self::split_units(units, scan_budget.clone())
            .map(move |unit| Self::read_budgeted_unit(scan_budget.admission(), unit))
            .buffered(shared.readahead.max(1))
            .try_flatten()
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
            let unit_reservation = admission.reserve(rows, estimate).await?;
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
            let unit_reservation = admission.reserve_with_probe(rows, estimate, probe).await?;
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
        let io_parallelism = self.dataset.table_state.object_store.io_parallelism();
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
