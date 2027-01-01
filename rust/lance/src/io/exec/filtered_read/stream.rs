// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// Given a sorted iterator of deleted row offsets, return a sorted iterator of valid row ranges
///
/// For example, given a fragment with 100 rows, and a deletion vector of 10, 15, 16 this would
/// return 0..10, 11..15, 17..100
pub(super) struct DvToValidRanges<I: Iterator<Item = u64> + Send> {
    deleted_rows: I,
    num_rows: u64,
    position: u64,
}

impl<I: Iterator<Item = u64> + Send> DvToValidRanges<I> {
    pub(super) fn new(deleted_rows: I, num_rows: u64) -> Self {
        Self {
            deleted_rows,
            num_rows,
            position: 0,
        }
    }
}

impl<I: Iterator<Item = u64> + Send> Iterator for DvToValidRanges<I> {
    type Item = Range<u64>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.num_rows {
            return None;
        }
        for next_deleted_row in self.deleted_rows.by_ref() {
            if next_deleted_row == self.position {
                self.position += 1;
            } else {
                let position = self.position;
                self.position = next_deleted_row + 1;
                return Some(position..next_deleted_row);
            }
        }
        let position = self.position;
        self.position = self.num_rows;
        if position == self.num_rows {
            // Last deleted row was end of the fragment, return None
            None
        } else {
            // Still some rows after the last deleted row, return them
            Some(position..self.num_rows)
        }
    }
}

/// The stream of filtered rows that satisfies the FilteredReadExec node
///
/// This represents a scan of a Lance dataset.  Upon creation of the stream we will
/// load the fragments, execute any scalar index query, and then plan out which portions
/// of the fragments we need to read.
///
/// For each fragment, we may read the entire fragment or we may read a portion of it.  We
/// can use both the scan range and the index result to limit the amount of a fragment that
/// we read.
pub(super) struct FilteredReadStream {
    /// The schema of the output of the scan
    pub(super) output_schema: SchemaRef,
    /// The stream of filtered rows, expressed as a stream of tasks (batch futures)
    ///
    /// This stream can be shared by multiple partitions
    pub(super) task_stream: Arc<AsyncMutex<BoxStream<'static, Result<MaterializedReadBatchesFut>>>>,
    /// Under a read memory limit with multiple partitions, the partitions
    /// pull decoded batches from here instead and `task_stream` is empty.
    pub(super) budgeted_tasks: Option<SharedAdmittedTasks>,
    /// The scan scheduler for the scan
    scan_scheduler: Arc<ScanScheduler>,
    /// The global metrics for the scan
    metrics: Arc<FilteredReadGlobalMetrics>,
    /// The number of partitions currently running
    ///
    /// We need to know when the final partition completes so that we can
    /// gather the final I/O stats
    active_partitions_counter: Arc<AtomicUsize>,
    /// The threading mode for the scan
    threading_mode: FilteredReadThreadingMode,
    /// Range to apply to the result stream if not already pushed down in planning phase
    scan_range_after_filter: Option<Range<u64>>,
    /// Optional adaptive fragment readahead state for unindexed filtered LIMIT scans
    adaptive: Option<Arc<AdaptiveReadaheadState>>,
    /// Fragments planned non-empty, and their total planned rows; the output
    /// side uses these to detect take-shaped plans (batch size resolves at
    /// execute time, so the detection lives there too)
    pub(super) touched_fragments: usize,
    pub(super) planned_rows: u64,
    /// The dataset's primary store, whose labels the scan's `metrics` counters carry
    storage: Arc<Storage>,
}

/// Below this many fragments there are too few handoffs to be worth
/// consolidating
pub(super) const CONSOLIDATE_MIN_FRAGMENTS: usize = 8;

/// Above this per-fragment average, batches are big enough to amortize
/// their handoff
pub(super) const CONSOLIDATE_MAX_AVG_PLANNED_ROWS_PER_FRAGMENT: u64 = 1024;

/// Pump a take-shaped read on a spawned task, handing the consumer
/// consolidated batches. Inline polling would otherwise execute the
/// per-batch pipeline work on the consumer, which serializes concurrent
/// small reads.
pub(super) fn consolidated_stream(
    inner: SendableRecordBatchStream,
    target: usize,
) -> SendableRecordBatchStream {
    let mut builder = RecordBatchReceiverStream::builder(inner.schema(), 4);
    let tx = builder.tx();
    builder.spawn(lance_core::cache::with_current_admission(async move {
        let mut stream = coalesce_batches(inner, target).boxed();
        while let Some(item) = stream.next().await {
            if tx.send(item).await.is_err() {
                // Receiver dropped: the query was cancelled
                break;
            }
        }
        Ok(())
    }));
    builder.build()
}

/// Merge consecutive batches while the merged batch stays within `target`
/// rows; a batch already at or above the target passes through whole (never
/// split). Order is preserved.
pub fn coalesce_batches(
    input: SendableRecordBatchStream,
    target: usize,
) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
    struct Coalescer {
        input: SendableRecordBatchStream,
        schema: SchemaRef,
        target: usize,
        buffered: Vec<RecordBatch>,
        buffered_rows: usize,
        exhausted: bool,
    }

    impl Coalescer {
        fn ready_to_emit(&self) -> bool {
            self.buffered_rows >= self.target || (self.exhausted && !self.buffered.is_empty())
        }

        fn buffer(&mut self, batch: RecordBatch) {
            self.buffered_rows += batch.num_rows();
            self.buffered.push(batch);
        }

        fn emit(&mut self) -> DataFusionResult<RecordBatch> {
            self.buffered_rows = 0;
            if self.buffered.len() > 1 {
                let batch = arrow::compute::concat_batches(&self.schema, self.buffered.iter())?;
                self.buffered.clear();
                Ok(batch)
            } else {
                self.buffered.pop().ok_or_else(|| {
                    DataFusionError::Internal(
                        "coalesce_batches emitted with an empty buffer".to_string(),
                    )
                })
            }
        }
    }

    let schema = input.schema();
    let coalescer = Coalescer {
        input,
        schema,
        target,
        buffered: Vec::new(),
        buffered_rows: 0,
        exhausted: false,
    };
    futures::stream::try_unfold(coalescer, |mut this| async move {
        loop {
            if this.ready_to_emit() {
                return Ok(Some((this.emit()?, this)));
            }
            if this.exhausted {
                return Ok::<_, DataFusionError>(None);
            }
            match this.input.try_next().await? {
                Some(batch)
                    if !this.buffered.is_empty()
                        && this.buffered_rows + batch.num_rows() > this.target =>
                {
                    // Emit the partial buffer on its own so merging never
                    // overshoots the target; a batch already at the target
                    // then passes through whole on the next iteration
                    let out = this.emit()?;
                    this.buffer(batch);
                    return Ok(Some((out, this)));
                }
                Some(batch) if batch.num_rows() > 0 => this.buffer(batch),
                Some(_) => {}
                None => this.exhausted = true,
            }
        }
    })
}

impl std::fmt::Debug for FilteredReadStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilteredReadStream").finish()
    }
}

/// Estimate the full primitive buffers of each indexed fragment, including columns
/// needed to recheck a predicate. Physical row counts include deleted and skipped
/// rows. The scheduler still accounts for actual reads and their encoded sizes.
pub(super) fn indexed_fragment_window<'a>(
    bytes: u64,
    slots: usize,
    fragments: impl ExactSizeIterator<Item = (&'a Projection, Option<usize>)>,
) -> usize {
    let fallback = fragment_readahead_for_budget(bytes);
    let ceiling = fragments.len().min(slots).min(128);
    if bytes == 0 || ceiling <= fallback {
        return fallback;
    }

    let mut widths = HashMap::new();
    let mut window = ceiling;
    for (projection, rows) in fragments {
        let Some(rows) = rows.filter(|rows| *rows > 0) else {
            return fallback;
        };
        // plan_to_scoped_fragments shares a projection across all fragments
        // using the same residual predicate.
        let row_bits = widths
            .entry(std::ptr::from_ref(projection))
            .or_insert_with(|| {
                if projection.with_row_id
                    || projection.with_row_addr
                    || projection.with_row_last_updated_at_version
                    || projection.with_row_created_at_version
                {
                    return None;
                }
                projection
                    .to_bare_schema()
                    .fields
                    .iter()
                    .try_fold(0u64, |bits, f| {
                        let width = f.data_type().primitive_width()? as u64;
                        bits.checked_add(width * 8 + u64::from(f.nullable))
                    })
            });
        let Some(bits) = *row_bits else {
            return fallback;
        };
        let fragment_bytes = (rows as u64).saturating_mul(bits).div_ceil(8);
        let Some(count) = bytes.checked_div(fragment_bytes) else {
            return fallback;
        };
        window = window.min(usize::try_from(count).unwrap_or(usize::MAX));
        if window <= fallback {
            return fallback;
        }
    }
    window
}

impl FilteredReadStream {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_test_parts(
        output_schema: SchemaRef,
        task_stream: BoxStream<'static, Result<MaterializedReadBatchesFut>>,
        budgeted_tasks: Option<SharedAdmittedTasks>,
        scan_scheduler: Arc<ScanScheduler>,
        metrics: Arc<FilteredReadGlobalMetrics>,
        threading_mode: FilteredReadThreadingMode,
        scan_range_after_filter: Option<Range<u64>>,
        adaptive: Option<Arc<AdaptiveReadaheadState>>,
        touched_fragments: usize,
        planned_rows: u64,
        storage: Arc<Storage>,
    ) -> Self {
        Self {
            output_schema,
            task_stream: Arc::new(AsyncMutex::new(task_stream)),
            budgeted_tasks,
            scan_scheduler,
            metrics,
            active_partitions_counter: Arc::new(AtomicUsize::new(0)),
            threading_mode,
            scan_range_after_filter,
            adaptive,
            touched_fragments,
            planned_rows,
            storage,
        }
    }

    /// Create a new FilteredReadStream from a pre-computed internal plan.
    /// Fragment handles are constructed I/O-free from the manifest
    /// descriptors, only for the fragments the plan selects. A `None`
    /// scheduler is created here; the row-stream path injects its per-query
    /// shared one and a per-batch priority offset. Fails if a filter in the
    /// plan cannot be planned.
    #[instrument(name = "init_filtered_read_stream", skip_all)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_new(
        dataset: Arc<Dataset>,
        options: FilteredReadOptions,
        fragment_descriptors: Arc<Vec<Fragment>>,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        plan: FilteredReadInternalPlan,
        scan_scheduler: Option<Arc<ScanScheduler>>,
        base_schedulers: Option<BaseSchedulers>,
        priority_offset: Option<u32>,
        indexed_scan: bool,
        materialization_context: Arc<BlobMaterializationContext>,
        materialize_blob_v2_binary: bool,
        scan_budget: Option<ScanBudget>,
        plan_metrics: Option<&ExecutionPlanMetricsSet>,
        dynamic_pruner: Option<Arc<dynamic_filter::DynamicFragmentPruner>>,
        pushed_dynamic_filter: Option<Arc<dyn PhysicalExpr>>,
    ) -> Result<Self> {
        let scan_scheduler =
            scan_scheduler.unwrap_or_else(|| Self::make_scan_scheduler(&dataset, &options));
        let base_schedulers =
            base_schedulers.unwrap_or_else(|| Self::make_base_schedulers(&dataset, &options));
        let threading_mode = options.threading_mode;

        let io_parallelism = dataset.table_state.storage.io_parallelism();
        let storage = dataset.table_state.storage.clone();

        let output_schema = options.with_fragment_id_schema(scan_output_schema(
            &options.projection,
            materialize_blob_v2_binary,
        ));
        // Get scan_range_after_filter from the plan
        let scan_range_after_filter = plan.scan_range_after_filter.clone();

        // Convert plan to scoped fragments for I/O
        let mut scoped_fragments = Self::plan_to_scoped_fragments(
            &plan,
            &fragment_descriptors,
            &dataset,
            &options,
            scan_scheduler.clone(),
            base_schedulers,
            materialize_blob_v2_binary,
        )?;
        let fragment_readahead = options.fragment_window(
            *DEFAULT_FRAGMENT_READAHEAD,
            scan_scheduler.io_buffer_size(),
            io_parallelism,
            indexed_scan,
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
        log::debug!(
            "Filtered read on {} fragments with frag_readahead={} and io_parallelism={}",
            fragment_descriptors.len(),
            fragment_readahead,
            io_parallelism
        );
        if let Some(priority_offset) = priority_offset.filter(|offset| *offset != 0) {
            for scoped in &mut scoped_fragments {
                scoped.priority = scoped.priority.saturating_add(priority_offset);
            }
        }

        let adaptive = if scan_budget
            .as_ref()
            .is_some_and(|budget| budget.is_whole_read())
        {
            None
        } else {
            AdaptiveReadaheadState::try_new(
                &options,
                *DEFAULT_FRAGMENT_READAHEAD,
                indexed_scan,
                scan_range_after_filter.as_ref(),
                &scoped_fragments,
                fragment_readahead,
            )
        };

        let opener = FragmentOpener {
            dataset,
            global_metrics: global_metrics.clone(),
            soft_limit: scan_range_after_filter.as_ref().map(|r| r.end),
            materialization_context,
            dynamic_pruner,
            pushed_dynamic_filter,
            adaptive: adaptive.clone(),
        };
        #[cfg(test)]
        let decode_probe = options.decode_probe.clone();
        let explicit_fragment_readahead =
            options.fragment_readahead.is_some() || DEFAULT_FRAGMENT_READAHEAD.is_some();
        let (task_stream, budgeted_tasks) = match scan_budget {
            Some(scan_budget) => Self::budgeted_streams(
                opener,
                scoped_fragments,
                fragment_readahead,
                explicit_fragment_readahead,
                threading_mode,
                scan_budget,
                plan_metrics,
                &storage,
                #[cfg(test)]
                decode_probe.clone(),
                adaptive.clone(),
            ),
            None => {
                let task_stream = if let Some(state) = adaptive.clone() {
                    AdaptiveFlattenBuffered::new(
                        futures::stream::iter(scoped_fragments.into_iter().enumerate()),
                        move |(idx, scoped_fragment)| {
                            SpawnedTask::spawn(lance_core::cache::with_current_admission(
                                capture_compute_concurrency(
                                    opener
                                        .clone()
                                        .read_adaptive(scoped_fragment, idx == 0)
                                        .in_current_span(),
                                ),
                            ))
                            .map(|thread_result| thread_result.unwrap())
                        },
                        state,
                    )
                    .boxed()
                } else {
                    futures::stream::iter(scoped_fragments)
                        .map(move |scoped_fragment| {
                            SpawnedTask::spawn(lance_core::cache::with_current_admission(
                                capture_compute_concurrency(
                                    opener.clone().read(scoped_fragment).in_current_span(),
                                ),
                            ))
                            .map(|thread_result| thread_result.unwrap())
                        })
                        .buffered(fragment_readahead)
                        .try_flatten()
                        .boxed()
                };
                (task_stream, None)
            }
        };
        #[cfg(test)]
        let task_stream = match decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };

        // A batch never spans fragments, so a plan touching many fragments
        // with few rows each emits one tiny batch per fragment. Fragments
        // planned empty produce no batch and don't count. Filtered scans
        // stay dense here: their planned rows are a pre-refine upper bound.
        let add_fragment = |(fragments, rows), fragment_rows| {
            (
                fragments + usize::from(fragment_rows > 0),
                rows + fragment_rows,
            )
        };
        let (touched_fragments, planned_rows) = if let Some(selection) = &plan.physical_selection {
            fragment_descriptors
                .iter()
                .filter_map(|fragment| match selection.get(&(fragment.id as u32))? {
                    RowAddrSelection::Full => fragment.physical_rows.map(|rows| rows as u64),
                    RowAddrSelection::Partial(bitmap) => Some(bitmap.len()),
                })
                .fold((0, 0), add_fragment)
        } else {
            plan.rows
                .values()
                .map(|ranges| {
                    ranges
                        .iter()
                        .map(|range| range.end - range.start)
                        .sum::<u64>()
                })
                .fold((0, 0), add_fragment)
        };
        Ok(Self {
            output_schema,
            task_stream: Arc::new(AsyncMutex::new(task_stream)),
            budgeted_tasks,
            scan_scheduler,
            metrics: global_metrics,
            active_partitions_counter: Arc::new(AtomicUsize::new(0)),
            threading_mode,
            scan_range_after_filter,
            adaptive,
            touched_fragments,
            planned_rows,
            storage,
        })
    }

    /// Drain the entire read into batches (used by the row-stream path,
    /// which is the stream's only consumer and records metrics per batch)
    pub(super) async fn collect_all(
        &self,
        decode_parallelism: usize,
    ) -> Result<Vec<MaterializedBlobBatch>> {
        let mut task_stream = self.task_stream.lock().await;
        (&mut *task_stream)
            .try_buffered(decode_parallelism)
            .try_concat()
            .await
    }

    pub(super) async fn load_fragments_with_row_ids(
        dataset: &Arc<Dataset>,
        options: &FilteredReadOptions,
    ) -> Result<Vec<LoadedFragment>> {
        let io_parallelism = dataset.table_state.storage.io_parallelism();
        let fragments = options.load_selected_fragments(dataset).await?;
        let table = Arc::new(dataset.table_view().to_table());
        // Ideally we don't need to collect here but if we don't we get "implementation of FnOnce is
        // not general enough" false positives from rustc
        let frag_futs = fragments
            .iter()
            .map(|frag| {
                Result::Ok(Self::load_fragment(
                    dataset.clone(),
                    table.clone(),
                    frag.clone(),
                    // Route IDs by physical offset. The row-stream reader checks
                    // deletions when it opens the matching fragments.
                    /*include_deleted_rows=*/
                    true,
                    true,
                ))
            })
            .collect::<Vec<_>>();
        futures::stream::iter(frag_futs)
            // Cannot use unordered because we need to populate logical_offset based on user-provided order
            .try_buffered(io_parallelism)
            .try_collect::<Vec<_>>()
            .await
    }

    /// Create the I/O scheduler for a read, with the I/O buffer of
    /// [`io_buffer_size`]
    pub(super) fn make_scan_scheduler(
        dataset: &Dataset,
        options: &FilteredReadOptions,
    ) -> Arc<ScanScheduler> {
        let obj_store = dataset.table_state.storage.clone();
        let scheduler_config = match io_buffer_size(dataset, options) {
            Some(io_buffer_size_bytes) => SchedulerConfig::new(io_buffer_size_bytes),
            None => SchedulerConfig::max_bandwidth(obj_store.as_ref()),
        };
        ScanScheduler::new(obj_store, scheduler_config)
    }

    /// Create the per-base scheduler cache for a read, sized like the scan
    /// scheduler
    pub(super) fn make_base_schedulers(
        dataset: &Dataset,
        options: &FilteredReadOptions,
    ) -> BaseSchedulers {
        match io_buffer_size(dataset, options) {
            Some(io_buffer_size_bytes) => BaseSchedulers::new(io_buffer_size_bytes),
            None => BaseSchedulers::max_bandwidth(),
        }
    }

    pub(super) async fn load_fragment(
        dataset: Arc<Dataset>,
        table: Arc<Table>,
        frag: Fragment,
        include_deleted_rows: bool,
        needs_row_ids: bool,
    ) -> Result<LoadedFragment> {
        let file_fragment = FileFragment::from_table(dataset.clone(), table.clone(), frag);
        let frag = file_fragment.metadata();
        let deletion_vector = if include_deleted_rows {
            None
        } else {
            file_fragment.get_deletion_vector().await?
        };

        let num_physical_rows = file_fragment.physical_rows().await? as u64;
        let num_deleted_rows = deletion_vector
            .as_ref()
            .map_or(0_u64, |deletion_vector| deletion_vector.len() as u64);
        // Scan ranges use visible ordinals, so ordinary scans must exclude the loaded
        // deletions. When deleted rows are requested the deletion vector is intentionally
        // absent.
        let num_logical_rows =
            num_physical_rows
                .checked_sub(num_deleted_rows)
                .ok_or_else(|| {
                    Error::corrupt_file(
                        dataset.table_state.base.clone(),
                        format!(
                            "Fragment {} has {} physical rows but {} deleted rows",
                            frag.id, num_physical_rows, num_deleted_rows
                        ),
                    )
                })?;
        // Only the row-stream take-by-id path needs a `RowIdSequence` (see
        // `LoadedFragment::row_id_sequence`).
        let row_id_sequence = if !needs_row_ids {
            None
        } else if dataset.manifest.uses_stable_row_ids() {
            Some(load_row_id_sequence(&table, frag).await?)
        } else {
            let row_ids_start = frag.id << 32;
            let row_ids_end = row_ids_start + num_physical_rows;
            Some(Arc::new(RowIdSequence::from(row_ids_start..row_ids_end)))
        };
        Ok(LoadedFragment {
            row_id_sequence,
            fragment: Arc::new(file_fragment),
            num_physical_rows,
            num_logical_rows,
            deletion_vector,
        })
    }

    // This method is a bit complicated
    //
    // We start with a list of fragments, potentially a scalar index result, and a scan range.
    //
    // We need to figure out which ranges to read from each fragment.
    //
    // If the scan range is ignoring the filters we can push it down here.
    // If the scan range is not ignoring the filters we can only push it down if:
    // 1. The index result is an exact match (we know exactly which rows will be in the result)
    // 2. The index result is AtLeast and its guaranteed matches fill the range before the first
    //    row that still needs a recheck
    // Returns: FilteredReadInternalPlan
    #[instrument(name = "plan_scan", skip_all)]
    pub(super) async fn plan_scan(
        fragments: impl Stream<Item = Result<LoadedFragment>>,
        evaluated_index: &Option<Arc<EvaluatedIndex>>,
        options: &FilteredReadOptions,
    ) -> Result<FilteredReadInternalPlan> {
        // For pushing down scan_range_after_filter.
        //
        // This is only valid when there is no refine filter left to evaluate.  An exact scalar
        // index result is exact for the indexed predicate, but not for the full predicate if a
        // refine filter can still reject rows.
        let can_push_down_scan_range_after_filter =
            options.refine_filter.is_none() && options.pushed_dynamic_filters.is_empty();
        let mut scan_planned_with_limit_pushed_down = false;
        let mut to_skip = if can_push_down_scan_range_after_filter {
            options
                .scan_range_after_filter
                .as_ref()
                .map(|r| r.start)
                .unwrap_or(0)
        } else {
            0
        };
        let mut to_take = if can_push_down_scan_range_after_filter {
            options
                .scan_range_after_filter
                .as_ref()
                .map(|r| r.end - r.start)
                .unwrap_or(u64::MAX)
        } else {
            u64::MAX
        };

        // Full fragment ranges to read before applying scan_range_after_filter
        let mut fragments_to_read: BTreeMap<u32, Vec<Range<u64>>> = BTreeMap::new();
        // Fragment ranges to read after applying scan_range_after_filter
        // Adds an extra map because if scan_range_after_filter cannot be fulfilled we need to
        // fall back to read the full fragment in fragments_to_read
        // Used only when index guarantees enough rows to satisfy scan_range_after_filter
        let mut scan_push_down_fragments_to_read: BTreeMap<u32, Vec<Range<u64>>> = BTreeMap::new();
        // True once a queued fragment has no mirror in scan_push_down_fragments_to_read.
        // Swapping in the pushdown map would then drop that fragment's rows. The
        // index can leave out a fragment that comes before covered ones, e.g. after
        // a column rewrite in place or when the caller reorders the fragments.
        let mut has_fragment_without_pushdown_mirror = false;

        // The current offset, includes filtered rows, but not deleted rows
        let mut range_offset = 0;
        let mut fragments = std::pin::pin!(fragments);
        while let Some(LoadedFragment {
            fragment,
            num_logical_rows,
            num_physical_rows,
            deletion_vector,
            ..
        }) = fragments.try_next().await?
        {
            if let Some(range_before_filter) = &options.scan_range_before_filter
                && range_offset >= range_before_filter.end
            {
                break;
            }

            let mut to_read = if let Some(rows) = &options.physical_row_addr_prefilter {
                match rows.get(&(fragment.id() as u32)) {
                    Some(RowAddrSelection::Partial(bitmap)) => {
                        let ranges = RowStreamRead::partial_fragment_ranges(
                            bitmap,
                            num_physical_rows,
                            deletion_vector.as_deref(),
                        );
                        if ranges.is_empty() {
                            continue;
                        }
                        ranges
                    }
                    Some(RowAddrSelection::Full) => {
                        Self::full_frag_range(num_physical_rows, &deletion_vector)
                    }
                    None => continue,
                }
            } else {
                Self::full_frag_range(num_physical_rows, &deletion_vector)
            };

            if let Some(range_before_filter) = &options.scan_range_before_filter {
                let range_start = range_offset;
                let range_end = if options.with_deleted_rows {
                    range_offset += num_physical_rows;
                    range_start + num_physical_rows
                } else {
                    range_offset += num_logical_rows;
                    range_start + num_logical_rows
                };
                to_read = Self::trim_ranges(to_read, range_start..range_end, range_before_filter);
                if to_read.is_empty() {
                    continue;
                }
            }

            // Apply index and apply scan range after filter if applicable
            Self::apply_index_to_fragment(
                evaluated_index,
                &fragment,
                to_read,
                &mut to_skip,
                &mut to_take,
                &mut fragments_to_read,
                &mut scan_push_down_fragments_to_read,
                options.only_indexed_fragments,
            )?;

            let fragment_id = fragment.id() as u32;
            if fragments_to_read.contains_key(&fragment_id)
                && !scan_push_down_fragments_to_read.contains_key(&fragment_id)
            {
                has_fragment_without_pushdown_mirror = true;
            }

            if can_push_down_scan_range_after_filter
                && to_take == 0
                && !has_fragment_without_pushdown_mirror
            {
                scan_planned_with_limit_pushed_down = true;
                fragments_to_read = scan_push_down_fragments_to_read;
                break;
            }
        }

        // Build filters for each fragment. Fragments share the filter by `Arc`
        // so it is copied and planned once, not once per fragment.
        let full_filter = options.full_filter.clone().map(Arc::new);
        let refine_filter = options.refine_filter.clone().map(Arc::new);
        let mut filters = HashMap::new();
        for (&fragment_id, to_read) in &fragments_to_read {
            if to_read.is_empty() {
                continue;
            }
            let can_skip_recheck = evaluated_index.as_ref().is_some_and(|index| {
                let result = &index.index_result;
                index.applicable_fragments.contains(fragment_id)
                    && (result.is_exact()
                        || (result.is_at_least() && scan_planned_with_limit_pushed_down))
            });
            let filter = if can_skip_recheck {
                &refine_filter
            } else {
                &full_filter
            };
            if let Some(filter) = filter {
                filters.insert(fragment_id, filter.clone());
            }
            log::trace!(
                "Planning {} ranges ({} rows) from fragment {} with filter: {:?}",
                to_read.len(),
                to_read
                    .iter()
                    .map(|range| range.end - range.start)
                    .sum::<u64>(),
                fragment_id,
                filters.get(&fragment_id)
            );
        }

        // If scan_range_after_filter was pushed down, don't include it in the plan
        let scan_range_after_filter = if scan_planned_with_limit_pushed_down {
            None
        } else {
            options.scan_range_after_filter.clone()
        };

        Ok(FilteredReadInternalPlan {
            ranges_exclude_deletions: options.fragments.is_none() && !options.with_deleted_rows,
            rows: fragments_to_read,
            all_live_rows: false,
            physical_selection: None,
            filters,
            scan_range_after_filter,
        })
    }

    /// Apply index to a fragment and apply skip/take to matched ranges if possible
    #[allow(clippy::too_many_arguments)]
    fn apply_index_to_fragment(
        evaluated_index: &Option<Arc<EvaluatedIndex>>,
        fragment: &FileFragment,
        to_read: Vec<Range<u64>>,
        to_skip: &mut u64,
        to_take: &mut u64,
        fragments_to_read: &mut BTreeMap<u32, Vec<Range<u64>>>,
        scan_push_down_fragments_to_read: &mut BTreeMap<u32, Vec<Range<u64>>>,
        only_indexed_fragments: bool,
    ) -> Result<()> {
        let fragment_id = fragment.id() as u32;

        if let Some(evaluated_index) = evaluated_index {
            if evaluated_index.applicable_fragments.contains(fragment_id) {
                let _span = tracing::span!(tracing::Level::DEBUG, "apply_index_result").entered();

                let index_result = &evaluated_index.index_result;
                if index_result.is_exact() {
                    // lower == upper; either side gives the precise answer.
                    let mut matched_ranges =
                        Self::intersect_index_ranges(&to_read, fragment_id, &index_result.upper);
                    fragments_to_read.insert(fragment_id, matched_ranges.clone());

                    Self::apply_skip_take_to_ranges(&mut matched_ranges, to_skip, to_take);
                    scan_push_down_fragments_to_read.insert(fragment_id, matched_ranges);
                } else if index_result.is_at_least() {
                    // upper is universe; lower is the guaranteed-match set
                    // used for the skip/take push-down path.
                    let mut guaranteed_ranges =
                        Self::intersect_index_ranges(&to_read, fragment_id, &index_result.lower);
                    // Rows outside the lower bound may match as well, so the
                    // guaranteed matches serve the requested range only before
                    // the first such candidate; past it, a guaranteed row could
                    // take the place of a matching candidate.
                    let first_candidate = Self::first_uncovered_row(&to_read, &guaranteed_ranges);
                    if let Some(first_candidate) = first_candidate {
                        guaranteed_ranges.retain(|range| range.end <= first_candidate);
                    }
                    // Candidates outside the lower bound still need a recheck if
                    // the guaranteed matches cannot satisfy the requested limit.
                    fragments_to_read.insert(fragment_id, to_read);

                    Self::apply_skip_take_to_ranges(&mut guaranteed_ranges, to_skip, to_take);
                    // A fragment left without a mirror keeps the regular plan,
                    // which rechecks the candidates in scan order.
                    if first_candidate.is_none() || *to_take == 0 {
                        scan_push_down_fragments_to_read.insert(fragment_id, guaranteed_ranges);
                    }
                } else {
                    // AtMost or true Refined: read everything in `upper`
                    // and rely on the full-filter recheck for survivors.
                    //
                    // For AtMost the index gives no lower bound, so there's
                    // no skip/take push-down to do. For Refined the lower
                    // bound *is* a guaranteed-match set, but exploiting it
                    // requires per-range filter push-down (different filter
                    // per range within a fragment), which the current plan
                    // doesn't support. The recheck-skip opportunity on the
                    // `lower` portion would also be visible up at the
                    // `can_skip_recheck` block — both are deferred. See
                    // TODO(refined-pushdown).
                    let matched_ranges =
                        Self::intersect_index_ranges(&to_read, fragment_id, &index_result.upper);
                    fragments_to_read.insert(fragment_id, matched_ranges);
                }
            } else {
                // Fragment not indexed.  Normally we add the full fragment to keep
                // results complete.  Fast search intentionally accepts staleness.
                if !only_indexed_fragments {
                    fragments_to_read.insert(fragment_id, to_read);
                }
            }
        } else if !only_indexed_fragments {
            // No index at all - add full fragment to unindexed_ranges
            fragments_to_read.insert(fragment_id, to_read);
        }
        Ok(())
    }

    /// Trim physical ranges to skip `to_skip` rows and take at most `to_take` rows
    pub(super) fn trim_ranges_by_offset(
        physical_ranges: &mut Vec<Range<u64>>,
        to_skip: u64,
        to_take: u64,
    ) {
        let mut skip_remaining = to_skip;
        let mut take_remaining = to_take;
        let mut write_idx = 0;

        for read_idx in 0..physical_ranges.len() {
            if take_remaining == 0 {
                break;
            }
            let range = physical_ranges[read_idx].clone();
            let range_size = range.end - range.start;

            if range_size <= skip_remaining {
                skip_remaining -= range_size;
                continue;
            }

            if skip_remaining == 0 && take_remaining >= range_size {
                physical_ranges[write_idx] = range;
                write_idx += 1;
                take_remaining -= range_size;
                continue;
            }

            let skip_in_range = skip_remaining;
            let available_in_range = range_size.saturating_sub(skip_in_range);
            let take_from_range = available_in_range.min(take_remaining);

            let new_start = range.start + skip_in_range;
            let new_end = new_start + take_from_range;
            physical_ranges[write_idx] = new_start..new_end;
            write_idx += 1;
            skip_remaining = 0;
            take_remaining -= take_from_range;
        }

        physical_ranges.truncate(write_idx);
    }

    /// Intersect two sets of sorted ranges.
    pub(super) fn intersect_ranges(
        ranges1: &[Range<u64>],
        ranges2: &[Range<u64>],
    ) -> Vec<Range<u64>> {
        let mut result = Vec::new();
        let mut i = 0;
        let mut j = 0;

        while i < ranges1.len() && j < ranges2.len() {
            let r1 = &ranges1[i];
            let r2 = &ranges2[j];

            // Check for intersection
            let start = r1.start.max(r2.start);
            let end = r1.end.min(r2.end);

            if start < end {
                result.push(start..end);
            }

            // Advance the range that ends first
            if r1.end <= r2.end {
                i += 1;
            } else {
                j += 1;
            }
        }

        result
    }

    /// The first row of `ranges` missing from `covered`, a sorted subset of `ranges`.
    fn first_uncovered_row(ranges: &[Range<u64>], covered: &[Range<u64>]) -> Option<u64> {
        let mut covered = covered.iter().peekable();
        for range in ranges {
            let mut row = range.start;
            while row < range.end {
                let Some(next) = covered.next_if(|next| next.start == row) else {
                    return Some(row);
                };
                row = next.end;
            }
        }
        None
    }

    /// Intersect `to_read` with `index_mask`'s selection for `fragment_id`.
    ///
    /// The mask is address-domain, so a fragment's selection is read directly off
    /// it — `(fragment_id, offset)` — with no `RowIdSequence` lookup needed. Mirrors
    /// `RowStreamRead::plan_batch_from_addresses`'s per-fragment address handling.
    pub(super) fn intersect_index_ranges(
        to_read: &[Range<u64>],
        fragment_id: u32,
        index_mask: &RowAddrMask,
    ) -> Vec<Range<u64>> {
        if let Some(allow_list) = index_mask.allow_list() {
            match allow_list.get(&fragment_id) {
                None => Vec::new(),
                Some(RowAddrSelection::Full) => to_read.to_vec(),
                Some(RowAddrSelection::Partial(bitmap)) => {
                    Self::intersect_ranges_with_bitmap(to_read, bitmap)
                }
            }
        } else {
            let block_list = index_mask
                .block_list()
                .expect("a RowAddrMask is always an allow-list or a block-list");
            match block_list.get(&fragment_id) {
                None => to_read.to_vec(),
                Some(RowAddrSelection::Full) => Vec::new(),
                Some(RowAddrSelection::Partial(bitmap)) => {
                    Self::subtract_bitmap_from_ranges(to_read, bitmap)
                }
            }
        }
    }

    /// Intersect sorted, non-overlapping `ranges` with `bitmap` without
    /// materializing an intermediate `Vec<Range<u64>>` for the full bitmap.
    pub(super) fn intersect_ranges_with_bitmap(
        ranges: &[Range<u64>],
        bitmap: &RoaringBitmap,
    ) -> Vec<Range<u64>> {
        if ranges.is_empty() || bitmap.is_empty() {
            return Vec::new();
        }
        let mut result = Vec::new();
        let mut ri = 0;
        let mut iter = bitmap.iter();
        let mut cur_bm = iter.next_range();
        while ri < ranges.len() {
            let Some(bm_r) = cur_bm.as_ref() else {
                break;
            };
            let a = &ranges[ri];
            let b_start = u64::from(*bm_r.start());
            let b_end = u64::from(*bm_r.end()) + 1;
            if b_end <= a.start {
                cur_bm = iter.next_range();
                continue;
            }
            if b_start >= a.end {
                ri += 1;
                continue;
            }
            let start = a.start.max(b_start);
            let end = a.end.min(b_end);
            if start < end {
                result.push(start..end);
            }
            if a.end <= b_end {
                ri += 1;
            } else {
                cur_bm = iter.next_range();
            }
        }
        result
    }

    /// Subtract `bitmap` holes from sorted, non-overlapping `ranges` without
    /// materializing an intermediate `Vec<Range<u64>>` for the full bitmap.
    pub(super) fn subtract_bitmap_from_ranges(
        ranges: &[Range<u64>],
        bitmap: &RoaringBitmap,
    ) -> Vec<Range<u64>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        if bitmap.is_empty() {
            return ranges.to_vec();
        }
        let mut result = Vec::new();
        let mut iter = bitmap.iter();
        let mut cur_hole = iter.next_range();
        for range in ranges {
            let mut cur = range.start;
            while cur < range.end {
                while cur_hole.as_ref().is_some_and(|h| u64::from(*h.end()) < cur) {
                    cur_hole = iter.next_range();
                }
                match cur_hole.as_ref() {
                    Some(hole) if u64::from(*hole.start()) < range.end => {
                        let h_start = u64::from(*hole.start());
                        let h_end = u64::from(*hole.end()) + 1;
                        if h_start > cur {
                            result.push(cur..h_start);
                        }
                        cur = h_end.min(range.end);
                        if h_end > range.end {
                            // This hole extends past `range` — leave `cur_hole`
                            // pointing at it so the next range's pass can still subtract it.
                            break;
                        }
                        cur_hole = iter.next_range();
                    }
                    _ => {
                        result.push(cur..range.end);
                        break;
                    }
                }
            }
        }
        result
    }

    /// Subtract `holes` from `ranges`. Both must be sorted, non-overlapping ranges.
    #[cfg(test)]
    pub(super) fn subtract_ranges(ranges: &[Range<u64>], holes: &[Range<u64>]) -> Vec<Range<u64>> {
        let mut result = Vec::new();
        let mut hi = 0;
        for range in ranges {
            let mut cur = range.start;
            while cur < range.end {
                while hi < holes.len() && holes[hi].end <= cur {
                    hi += 1;
                }
                match holes.get(hi) {
                    Some(hole) if hole.start < range.end => {
                        if hole.start > cur {
                            result.push(cur..hole.start);
                        }
                        cur = hole.end.min(range.end);
                        if hole.end > range.end {
                            // This hole extends past `range` — leave `hi` pointing at
                            // it so the next range's pass can still subtract it.
                            break;
                        }
                    }
                    _ => {
                        result.push(cur..range.end);
                        break;
                    }
                }
            }
        }
        result
    }

    /// Apply skip and take to ranges and update the counters
    fn apply_skip_take_to_ranges(
        to_read: &mut Vec<Range<u64>>,
        to_skip: &mut u64,
        to_take: &mut u64,
    ) {
        if *to_take == 0 {
            to_read.clear();
            *to_skip = 0;
            return;
        }
        let original_rows: u64 = to_read.iter().map(|r| r.end - r.start).sum();
        if *to_skip >= original_rows {
            to_read.clear();
            *to_skip -= original_rows;
            return;
        }
        Self::trim_ranges_by_offset(to_read, *to_skip, *to_take);
        let rows_taken: u64 = to_read.iter().map(|r| r.end - r.start).sum();
        *to_skip = 0;
        *to_take = to_take.saturating_sub(rows_taken);
    }

    #[instrument(level = "debug", skip_all)]
    pub(super) fn full_frag_range(
        num_physical_rows: u64,
        deletion_vector: &Option<Arc<DeletionVector>>,
    ) -> Vec<Range<u64>> {
        if let Some(deletion_vector) = deletion_vector {
            DvToValidRanges::new(
                deletion_vector.to_sorted_iter().map(|pos| pos as u64),
                num_physical_rows,
            )
            .collect()
        } else {
            vec![0..num_physical_rows]
        }
    }

    // Given a logical position and bounds, calculate the number of rows to skip and take
    fn calculate_fetch(
        position: Range<u64>, // position of the fragment in dataset/fragment coordinates
        bounds: &Range<u64>,  // bounds of the scan in dataset/fragment coordinates
    ) -> (u64, u64) {
        // Position:         | --- |
        // Bounds  : | --- |
        // Result  : to_skip = 0, to_take = 0
        //
        // Position: | --- |
        // Bounds  :         | --- |
        // Result  : to_skip = 0, to_take = 0
        //
        // Position: | --- |
        // Bounds  :   | --- |
        // Result  : to_skip > 0, to_take = (position.end - bounds.start)
        //
        // Position:   | --- |
        // Bounds  : | -------- |
        // Result  : to_skip = 0, to_take = (position.end - position.start)
        //
        // Position:   | --- |
        // Bounds  : | --- |
        // Result  : to_skip = 0, to_take = (bounds.end - position.start)
        let to_skip = bounds.start.saturating_sub(position.start);
        let to_take = bounds
            .end
            .min(position.end)
            .saturating_sub(position.start.max(bounds.start));

        // Note: to_skip may be > 0 even if to_take == 0
        (to_skip, to_take)
    }

    #[instrument(level = "debug", skip_all)]
    pub(super) fn trim_ranges(
        physical_ranges: Vec<Range<u64>>,
        logical_position: Range<u64>,
        bounds: &Range<u64>,
    ) -> Vec<Range<u64>> {
        let num_logical_rows = logical_position.end - logical_position.start;
        let (mut to_skip, mut to_take) = Self::calculate_fetch(logical_position, bounds);

        if to_skip == 0 && to_take == num_logical_rows {
            return physical_ranges;
        }

        let mut trimmed = Vec::with_capacity(physical_ranges.len());
        for range in physical_ranges {
            let range_len = range.end - range.start;
            if to_skip >= range_len {
                to_skip -= range_len;
                continue;
            }
            let avail_here = range_len - to_skip;
            let to_take_here = avail_here.min(to_take);
            to_take -= to_take_here;
            if to_take_here > 0 {
                trimmed.push(range.start + to_skip..range.start + to_skip + to_take_here);
            }
            to_skip = 0;
            if to_take == 0 {
                break;
            }
        }

        trimmed
    }

    // There is one underlying task stream, and it can be shared by as many partitions as we
    // want.
    //
    // The behavior of this method depends on the threading mode.  If the threading mode is
    // `OneThreadedPartition` then this method should only be called once.  We will create a
    // stream with readahead using buffered.
    //
    // If the threading mode is `MultiplePartitions` then this method should be called once per
    // partition.  Each stream will have a copy of the same underlying task stream.  Only one stream
    // can poll the underlying task stream at a time (there is a lock on the task stream).  This is
    // generally fine because grabbing a task is cheap (unless we are waiting on I/O).
    //
    // If the threading mode is `MultiplePartitions` then we may operate on the data out-of-order.
    pub(super) fn get_stream(
        &self,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
    ) -> SendableRecordBatchStream {
        self.active_partitions_counter
            .fetch_add(1, Ordering::Relaxed);

        // Each partition needs these to record incremental metrics.
        let global_metrics = self.metrics.clone();
        let scan_scheduler = self.scan_scheduler.clone();

        let partition_metrics = Arc::new(if self.budgeted_tasks.is_some() {
            FilteredReadPartitionMetrics::new_shared_decode(metrics, partition, &self.storage)
        } else {
            FilteredReadPartitionMetrics::new(metrics, partition, &self.storage)
        });

        match self.threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(num_threads) => {
                assert_eq!(partition, 0);
                let output_schema = self.output_schema.clone();
                let task_stream = self.task_stream.clone();
                let partition_metrics_clone = partition_metrics.clone();
                let futures_stream = futures::stream::try_unfold(task_stream, {
                    move |task_stream| {
                        let partition_metrics = partition_metrics_clone.clone();
                        async move {
                            // There is no compute we can meaningfully measure here.  The actual work is
                            // done by spawned background threads.
                            let _timer =
                                partition_metrics.baseline_metrics.elapsed_compute().timer();
                            let maybe_task = {
                                let _timer = partition_metrics.task_wait_timer();
                                task_stream.lock().await.next().await
                            };
                            Result::Ok(maybe_task.transpose()?.map(|task| {
                                let partition_metrics = partition_metrics.clone();
                                let task = async move {
                                    let _timer = partition_metrics.decode_timer();
                                    task.await
                                };
                                (task, task_stream)
                            }))
                        }
                    }
                });
                let partition_metrics_clone = partition_metrics.clone();
                let base_batch_stream = futures_stream
                    .try_buffered(num_threads)
                    .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                    .try_flatten()
                    .map_ok(MaterializedBlobBatch::into_batch)
                    .try_filter_map(move |batch| {
                        std::future::ready(Ok(if batch.num_rows() == 0 {
                            None
                        } else {
                            Some(batch)
                        }))
                    });

                let batch_stream = if let Some(ref range) = self.scan_range_after_filter {
                    Self::apply_hard_range_with_adaptive(
                        base_batch_stream,
                        range.clone(),
                        self.adaptive.clone(),
                    )
                    .boxed()
                } else {
                    // Need to box here otherwise the if/else returns incompatible types
                    base_batch_stream.boxed()
                };

                // Clone so the finally handler can record a final snapshot even when
                // no output batches were produced (inspect_ok never fires in that case).
                let global_metrics_final = global_metrics.clone();
                let scan_scheduler_final = scan_scheduler.clone();
                let batch_stream = batch_stream
                    .inspect_ok(move |batch| {
                        partition_metrics_clone
                            .baseline_metrics
                            .record_output(batch.num_rows());
                        global_metrics.io_metrics.record(&scan_scheduler);
                    })
                    .finally(move || {
                        global_metrics_final
                            .io_metrics
                            .record(&scan_scheduler_final);
                        partition_metrics.baseline_metrics.done();
                    })
                    .map_err(|e: lance_core::Error| DataFusionError::External(e.into()))
                    .boxed();

                Box::pin(RecordBatchStreamAdapter::new(output_schema, batch_stream))
            }
            FilteredReadThreadingMode::MultiplePartitions(num_partitions) => {
                assert!(partition < num_partitions);
                let output_schema = self.output_schema.clone();
                if let Some(shared) = &self.budgeted_tasks {
                    let batch_stream = Self::partition_batch_stream(
                        shared,
                        partition_metrics,
                        global_metrics,
                        scan_scheduler,
                    );
                    return Box::pin(RecordBatchStreamAdapter::new(output_schema, batch_stream));
                }
                let task_stream = self.task_stream.clone();
                let global_metrics_clone = global_metrics.clone();
                let scan_scheduler_clone = scan_scheduler.clone();
                let batch_stream = futures::stream::try_unfold(task_stream, {
                    move |task_stream| {
                        let partition_metrics = partition_metrics.clone();
                        let global_metrics = global_metrics_clone.clone();
                        let scan_scheduler = scan_scheduler_clone.clone();
                        async move {
                            // This isn't quite right.  It's counting I/O time in addition to
                            // compute time.
                            //
                            // TODO: Modify the "read task" concept to have a way of marking when
                            // the 'wait' portion of the task is complete.
                            let _timer =
                                partition_metrics.baseline_metrics.elapsed_compute().timer();
                            let maybe_task = {
                                let _timer = partition_metrics.task_wait_timer();
                                task_stream.lock().await.next().await
                            };
                            if let Some(task) = maybe_task {
                                let task = task?;
                                let batches = {
                                    let _timer = partition_metrics.decode_timer();
                                    task.await
                                };
                                let batches = batches?;
                                let batch_rows = batches
                                    .iter()
                                    .map(|batch| batch.batch().num_rows())
                                    .sum::<usize>();
                                partition_metrics.baseline_metrics.record_output(batch_rows);

                                global_metrics.io_metrics.record(&scan_scheduler);

                                Ok::<_, lance_core::Error>(Some((batches, task_stream)))
                            } else {
                                partition_metrics.baseline_metrics.done();
                                Ok(None)
                            }
                        }
                        .instrument(tracing::debug_span!("filtered_read_task"))
                    }
                })
                .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                .try_flatten()
                .map_ok(MaterializedBlobBatch::into_batch)
                .try_filter_map(move |batch| {
                    std::future::ready(Ok(if batch.num_rows() == 0 {
                        None
                    } else {
                        Some(batch)
                    }))
                })
                .map_err(|e: lance_core::Error| DataFusionError::External(e.into()));
                Box::pin(RecordBatchStreamAdapter::new(output_schema, batch_stream))
            }
        }
    }

    pub(super) fn apply_soft_limit<S>(
        stream: S,
        limit: u64,
        rows_read: Arc<AtomicUsize>,
    ) -> impl Stream<Item = Result<MaterializedReadBatchesFut>>
    where
        S: Stream<Item = Result<MaterializedReadBatchesFut>> + Send + 'static,
    {
        futures::stream::unfold(
            (stream.boxed(), rows_read),
            move |(mut stream, rows_read)| async move {
                if rows_read.load(Ordering::Relaxed) >= limit as usize {
                    return None;
                }
                let batch_fut_result = stream.next().await?;
                if rows_read.load(Ordering::Relaxed) >= limit as usize {
                    return None;
                }
                let rows_read_for_batch = rows_read.clone();
                let wrapped = batch_fut_result.map(move |batch_fut| {
                    batch_fut
                        .map(move |batch_result| {
                            batch_result.inspect(|batches| {
                                let batch_rows =
                                    batches.iter().map(|b| b.batch().num_rows()).sum::<usize>();
                                rows_read_for_batch.fetch_add(batch_rows, Ordering::Relaxed);
                            })
                        })
                        .boxed()
                });
                Some((wrapped, (stream, rows_read)))
            },
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn apply_hard_range<S>(
        stream: S,
        range: Range<u64>,
    ) -> impl Stream<Item = Result<RecordBatch>>
    where
        S: Stream<Item = Result<RecordBatch>>,
    {
        Self::apply_hard_range_with_adaptive(stream, range, None)
    }

    pub(super) fn apply_hard_range_with_adaptive<S>(
        stream: S,
        range: Range<u64>,
        adaptive: Option<Arc<AdaptiveReadaheadState>>,
    ) -> impl Stream<Item = Result<RecordBatch>>
    where
        S: Stream<Item = Result<RecordBatch>>,
    {
        let take = range.end.saturating_sub(range.start);
        futures::stream::try_unfold(
            (take > 0).then_some((Box::pin(stream), range.start, take, adaptive)),
            |state| async move {
                let Some((mut stream, mut remaining_skip, mut remaining_take, adaptive)) = state
                else {
                    return Ok(None);
                };
                while let Some(batch) = stream.try_next().await? {
                    let rows = batch.num_rows() as u64;
                    if let Some(adaptive) = &adaptive {
                        adaptive.record_ordered_matched(rows);
                    }
                    let skip = remaining_skip.min(rows);
                    remaining_skip -= skip;
                    let take = remaining_take.min(rows - skip);
                    if take == 0 {
                        continue;
                    }
                    let batch = if take == rows {
                        batch
                    } else {
                        batch.slice(skip as usize, take as usize)
                    };
                    remaining_take -= take;
                    // Release pending I/O as soon as we yield the final batch.
                    let next = (remaining_take > 0).then_some((
                        stream,
                        remaining_skip,
                        remaining_take,
                        adaptive,
                    ));
                    return Ok(Some((batch, next)));
                }
                Ok(None)
            },
        )
    }
}
