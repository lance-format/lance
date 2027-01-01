// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::EquivalenceProperties;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, Stream};
use futures::{FutureExt, TryFutureExt, stream};
use futures::{StreamExt, TryStreamExt};
use lance_arrow::SchemaExt;
use lance_core::utils::tokio::{capture_compute_concurrency, get_num_compute_intensive_cpus};
use lance_core::utils::tracing::StreamTracingExt;
use lance_core::{
    Error, ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION_FIELD, ROW_ID_FIELD,
    ROW_LAST_UPDATED_AT_VERSION_FIELD,
};
use lance_datafusion::utils::{ExecutionPlanMetricsSetExt, READ_BUDGET_WAIT_TIME_METRIC};
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_io::read_budget::BudgetReader;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_table::format::Fragment;
use lance_table::utils::stream::ReadBatchFut;
use log::debug;
use tracing::Instrument;

use lance_table_runtime::FragmentReadContext;
use lance_table_runtime::fragment::read_defaults::fragment_readahead_for_budget;

use crate::dataset::Dataset;
use crate::dataset::fragment::{BaseSchedulers, FragReadConfig, FragmentOpenCache, FragmentReader};
use crate::dataset::scanner::{
    BATCH_SIZE_FALLBACK, DEFAULT_FRAGMENT_READAHEAD, LEGACY_DEFAULT_FRAGMENT_READAHEAD,
    default_io_buffer_size,
};
use crate::datatypes::Schema;

use super::FragmentIdColumn;
use super::column_width::{self, MeasuredWidths};
use super::read_budget::{DecodedColumnWidths, ReadUnit, ScanBudget, UnitSplitter, plan_units};
use super::utils::{
    IoMetrics, buffered_fragment_opens, estimated_bytes_per_row, estimated_total_byte_size,
};

async fn open_file(
    read_ctx: Arc<FragmentReadContext>,
    fragment: Fragment,
    projection: Arc<Schema>,
    mut read_config: FragReadConfig,
    with_make_deletions_null: bool,
    scan_scheduler: Option<(Arc<ScanScheduler>, u32)>,
    open_cache: Option<&FragmentOpenCache>,
) -> Result<FragmentReader> {
    if let Some((scan_scheduler, reader_priority)) = scan_scheduler {
        read_config = read_config
            .with_scan_scheduler(scan_scheduler)
            .with_reader_priority(reader_priority);
    }

    let mut reader = match open_cache {
        Some(open_cache) => {
            FragmentReader::open_with_open_cache(
                &read_ctx,
                &fragment,
                projection.as_ref(),
                read_config,
                open_cache,
            )
            .await?
        }
        None => {
            FragmentReader::open(&read_ctx, &fragment, projection.as_ref(), read_config).await?
        }
    };

    if with_make_deletions_null {
        reader.with_make_deletions_null();
    };
    Ok(reader)
}

/// Opens a fragment for a scan.
#[allow(clippy::too_many_arguments)]
async fn open_scan_fragment(
    read_ctx: Arc<FragmentReadContext>,
    fragment: Fragment,
    projection: Arc<Schema>,
    scan_scheduler: Arc<ScanScheduler>,
    base_schedulers: BaseSchedulers,
    config: LanceScanConfig,
    priority: u32,
    force_row_address: bool,
    open_cache: Option<&FragmentOpenCache>,
) -> Result<FragmentReader> {
    let mut frag_config = FragReadConfig::default()
        .with_row_id(config.with_row_id)
        .with_row_address(config.with_row_address || force_row_address)
        .with_row_last_updated_at_version(config.with_row_last_updated_at_version)
        .with_row_created_at_version(config.with_row_created_at_version);
    if let Some(file_reader_options) = config.file_reader_options {
        frag_config = frag_config.with_file_reader_options(file_reader_options);
    }
    frag_config = frag_config.with_base_schedulers(base_schedulers);
    open_file(
        read_ctx,
        fragment,
        projection,
        frag_config,
        config.with_make_deletions_null,
        Some((scan_scheduler, priority)),
        open_cache,
    )
    .await
}

type FragmentBatchStream = BoxStream<'static, Result<BoxFuture<'static, Result<RecordBatch>>>>;

/// Reads `file_fragments` a unit at a time under a read memory limit,
/// admitting units in the order the scan consumes them.
#[allow(clippy::too_many_arguments)]
fn budgeted_fragment_batches(
    read_ctx: Arc<FragmentReadContext>,
    file_fragments: Vec<FragmentWithRange>,
    projection: Arc<Schema>,
    open_cache: Arc<FragmentOpenCache>,
    scan_scheduler: Arc<ScanScheduler>,
    base_schedulers: BaseSchedulers,
    config: LanceScanConfig,
    readahead: usize,
    force_row_address: bool,
    scan_budget: ScanBudget,
) -> BoxStream<'static, Result<FragmentBatchStream>> {
    let planning = scan_budget.clone();
    let batch_size = config.batch_size as u32;
    stream::iter(file_fragments.into_iter().enumerate())
        .map(move |(priority, file_fragment)| {
            let read_ctx = read_ctx.clone();
            let open_cache = open_cache.clone();
            let planning = planning.clone();
            let fragment = file_fragment.fragment.clone();
            let scan_scheduler = scan_scheduler.clone();
            let base_schedulers = base_schedulers.clone();
            let projection = projection.clone();
            let config = config.clone();
            SpawnedTask::spawn(lance_core::cache::with_current_admission(
                capture_compute_concurrency(
                    async move {
                        let mut reader = open_scan_fragment(
                            read_ctx.clone(),
                            fragment.clone(),
                            projection,
                            scan_scheduler,
                            base_schedulers,
                            config,
                            priority as u32,
                            force_row_address,
                            Some(&open_cache),
                        )
                        .await?;
                        // A scan range counts rows after deletions, like `read_range`.
                        // A whole fragment is read by physical row, like `read_all`,
                        // which keeps deleted rows when they are made null.
                        let range = file_fragment.range.map(|range| range.start..range.end);
                        let rows = match &range {
                            Some(range) => range.start as u64..range.end as u64,
                            None => 0..read_ctx.physical_rows(&fragment).await? as u64,
                        };
                        if range.is_none() {
                            reader.observe_widths_for_full_read(std::slice::from_ref(&rows));
                        }
                        let reader = Arc::new(reader);
                        let units = plan_units(&reader, &[rows], batch_size, &planning).await?;
                        Ok::<_, DataFusionError>(stream::iter(units.into_iter().map(move |unit| {
                            Ok::<_, DataFusionError>((reader.clone(), range.is_some(), unit))
                        })))
                    }
                    .in_current_span(),
                ),
            ))
            .map(|res| res.unwrap())
        })
        .buffered(readahead)
        .try_flatten()
        .map_ok({
            let scan_budget = scan_budget.clone();
            move |(reader, has_scan_range, unit)| {
                let scan_budget = scan_budget.clone();
                let splitter = UnitSplitter::new(unit, batch_size);
                stream::try_unfold(splitter, move |mut splitter| {
                    let reader = reader.clone();
                    let scan_budget = scan_budget.clone();
                    async move {
                        let unit = splitter.next_unit(&reader, &scan_budget).await?;
                        Ok::<_, DataFusionError>(
                            unit.map(|unit| ((reader, has_scan_range, unit), splitter)),
                        )
                    }
                })
            }
        })
        .try_flatten()
        .map(move |unit: Result<(Arc<FragmentReader>, bool, ReadUnit)>| {
            // Admissions are taken here, in order; the rest runs in its own
            // task so units are set up in parallel.
            let admission = scan_budget.admission();
            let read = async move {
                let (reader, has_scan_range, mut unit) = unit?;
                let unit_reservation = admission.reserve_unit(&mut unit).await;
                // The unit records its requests so its reservation covers
                // what it loads.
                let reader = reader.with_io_stats(unit_reservation.clone());
                let batches = if has_scan_range {
                    // A unit of one range is one contiguous range.
                    let range =
                        unit.ranges[0].start as u32..unit.ranges[unit.ranges.len() - 1].end as u32;
                    reader.read_range(range, batch_size).await?
                } else {
                    reader.read_ranges(unit.ranges.into(), batch_size).await?
                };
                // Held until the unit's last batch is decoded.
                Result::Ok(
                    batches
                        .map(move |batch_fut| {
                            let unit_reservation = unit_reservation.clone();
                            Result::Ok(
                                batch_fut
                                    .map(move |batch| {
                                        let batch = batch
                                            .map_err(|e| DataFusionError::External(Box::new(e)))?;
                                        unit_reservation.observe_decoded(&batch);
                                        Ok(batch)
                                    })
                                    .boxed(),
                            )
                        })
                        .boxed(),
                )
            };
            SpawnedTask::spawn(lance_core::cache::with_current_admission(
                capture_compute_concurrency(read.in_current_span()),
            ))
            .map(|res| res.unwrap())
        })
        .buffered(readahead)
        .boxed()
}

struct FragmentWithRange {
    fragment: Fragment,
    range: Option<Range<u32>>,
}

struct ScanMetrics {
    baseline_metrics: BaselineMetrics,
    io_metrics: IoMetrics,
}

impl ScanMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            io_metrics: IoMetrics::new(metrics, partition),
        }
    }
}

/// Default behavior
/// polling method for non-strict batch size mode.
///
/// # Use Case
/// When strict batch size is disabled, this method allows natural batch sizes from storage,
/// concatenating residuals across fragments. Ideal for streaming scenarios prioritizing throughput
/// over consistent batch sizes.
///
/// # Example
/// With batch_size=5 and a fragment containing 7 rows:
/// Output batches: [5 rows], [2 rows]
/// Next fragment with 4 rows won't combine residuals with the next fragment.:
/// Output batches: [4 rows]
impl Stream for LanceStream {
    type Item = Result<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let timer = this.scan_metrics.baseline_metrics.elapsed_compute().timer();

        let inner_poll = this.inner_stream.poll_next_unpin(cx);
        timer.done();

        let poll_result = match inner_poll {
            Poll::Ready(None) => {
                if let Some(scheduler) = &this.scan_scheduler {
                    this.scan_metrics.io_metrics.record(scheduler);
                }
                Poll::Ready(None)
            }
            Poll::Ready(Some(Ok(batch))) => Poll::Ready(Some(Ok(batch))),
            other => other,
        };

        this.scan_metrics.baseline_metrics.record_poll(poll_result)
    }
}

/// Dataset Scan Node.
pub struct LanceStream {
    inner_stream: stream::BoxStream<'static, Result<RecordBatch>>,

    /// Manifest of the dataset
    projection: Arc<Schema>,

    config: LanceScanConfig,
    fragment_id_column: Option<FragmentIdColumn>,

    scan_metrics: ScanMetrics,

    /// Scan scheduler for the scan node.
    ///
    /// Only set on v2 scans.  Used to record scan metrics.
    scan_scheduler: Option<Arc<ScanScheduler>>,
}

impl LanceStream {
    /// Create a new dataset scan node.
    ///
    /// Parameters
    ///
    ///  - ***dataset***: The source dataset.
    ///  - ***fragments***: The fragments to scan.
    ///  - ***offsets***: The range of offsets to scan (scan all rows if None).
    ///  - ***projection***: the projection [Schema].
    ///  - ***filter***: filter [`PhysicalExpr`], optional.
    ///  - ***read_size***: the number of rows to read for each request.
    ///  - ***batch_readahead***: the number of batches to read ahead.
    ///  - ***fragment_readahead***: the number of fragments to read ahead (only
    ///    if scan_in_order = false).
    ///  - ***with_row_id***: load row ID from the datasets.
    ///  - ***with_row_address***: load row address from the datasets.
    ///  - ***with_make_deletions_null***: make deletions null.
    ///  - ***scan_in_order***: whether to scan the fragments in the provided order.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        offsets: Option<Range<u64>>,
        projection: Arc<Schema>,
        config: LanceScanConfig,
        scan_budget: Option<ScanBudget>,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        fragment_id_column: Option<FragmentIdColumn>,
    ) -> Result<Self> {
        let version = dataset.manifest().data_storage_format.lance_file_format();
        crate::dataset::versions::create_scan_stream(
            version,
            dataset,
            fragments,
            offsets,
            projection,
            config,
            scan_budget,
            metrics,
            partition,
            fragment_id_column,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_v2(
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        offsets: Option<Range<u64>>,
        projection: Arc<Schema>,
        config: LanceScanConfig,
        scan_budget: Option<ScanBudget>,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
    ) -> Result<Self> {
        let scan_metrics = ScanMetrics::new(metrics, partition);
        let timer = scan_metrics.baseline_metrics.elapsed_compute().timer();
        let materialize_blob_v2_binary =
            crate::dataset::blob::schema_has_blob_v2_binary_view(projection.as_ref());
        let read_projection = if materialize_blob_v2_binary {
            Arc::new(crate::dataset::blob::blob_v2_descriptor_schema(
                projection.as_ref(),
            ))
        } else {
            projection.clone()
        };
        let project_schema = read_projection;
        let output_projection = if materialize_blob_v2_binary {
            let mut output_projection = projection.as_ref().clone();
            let mut system_fields = Vec::with_capacity(4);
            if config.with_row_id {
                system_fields.push(ROW_ID_FIELD.clone());
            }
            if config.with_row_address {
                system_fields.push(ROW_ADDR_FIELD.clone());
            }
            if config.with_row_last_updated_at_version {
                system_fields.push(ROW_LAST_UPDATED_AT_VERSION_FIELD.clone());
            }
            if config.with_row_created_at_version {
                system_fields.push(ROW_CREATED_AT_VERSION_FIELD.clone());
            }
            output_projection.extend(&system_fields)?;
            Arc::new(output_projection)
        } else {
            projection.clone()
        };
        let io_parallelism = dataset.table_state.storage.io_parallelism();
        let frag_parallelism = config
            .fragment_readahead
            .or(*DEFAULT_FRAGMENT_READAHEAD)
            .unwrap_or_else(|| fragment_readahead_for_budget(config.io_buffer_size))
            // fragment_readhead=0 doesn't make sense so we just bump it to 1
            .max(1);
        debug!(
            "Given io_parallelism={} and num_columns={} we will read {} fragments at once while scanning v2 dataset",
            io_parallelism,
            projection.fields.len(),
            frag_parallelism
        );

        let read_ctx = Arc::new(dataset.table_view().read_context());
        let open_cache = Arc::new(FragmentOpenCache::for_context(
            &read_ctx,
            project_schema.clone(),
        ));
        let mut file_fragments = fragments
            .iter()
            .map(|fragment| FragmentWithRange {
                fragment: fragment.clone(),
                range: None,
            })
            .collect::<Vec<_>>();

        if let Some(offsets) = offsets {
            let mut rows_to_skip = offsets.start;
            let mut rows_to_take = offsets.end - offsets.start;
            let mut filtered_fragments = Vec::with_capacity(file_fragments.len());

            let mut frags_iter = file_fragments.into_iter();
            while rows_to_take > 0 {
                if let Some(next_frag) = frags_iter.next() {
                    let num_rows_in_frag = read_ctx
                        .live_rows(&next_frag.fragment)
                        // live_rows should be a fast operation in v2 files
                        .now_or_never()
                        .ok_or(Error::internal(
                            "Encountered fragment without row count metadata in v2 file"
                                .to_string(),
                        ))??;
                    if rows_to_skip >= num_rows_in_frag as u64 {
                        rows_to_skip -= num_rows_in_frag as u64;
                    } else {
                        let rows_to_take_in_frag =
                            (num_rows_in_frag as u64 - rows_to_skip).min(rows_to_take);
                        let range =
                            Some(rows_to_skip as u32..(rows_to_skip + rows_to_take_in_frag) as u32);
                        filtered_fragments.push(FragmentWithRange {
                            fragment: next_frag.fragment,
                            range,
                        });
                        rows_to_skip = 0;
                        rows_to_take -= rows_to_take_in_frag;
                    }
                } else {
                    log::warn!(
                        "Ran out of fragments before we were done scanning for range: {:?}",
                        offsets
                    );
                    rows_to_take = 0;
                }
            }
            file_fragments = filtered_fragments;
        }

        let scan_scheduler = ScanScheduler::new(
            dataset.table_state.storage.clone(),
            SchedulerConfig::new(config.io_buffer_size),
        );
        // Shared for this scan so every base file reuses one scheduler per base
        // at the scan's own io_buffer_size, matching the primary scheduler.
        let base_schedulers = BaseSchedulers::new(config.io_buffer_size);

        let scan_scheduler_clone = scan_scheduler.clone();

        let materialize_dataset = dataset;
        let materialization_context = crate::dataset::blob::BlobMaterializationContext::new(
            Some(config.io_buffer_size),
            config.materialization_readahead_bytes,
        );
        let config_for_stream = config.clone();
        let payload_reader = scan_budget.as_ref().map(ScanBudget::payload_reader);
        let batches = if let Some(scan_budget) = scan_budget {
            budgeted_fragment_batches(
                read_ctx,
                file_fragments,
                project_schema,
                open_cache,
                scan_scheduler,
                base_schedulers,
                config.clone(),
                frag_parallelism,
                materialize_blob_v2_binary,
                scan_budget,
            )
        } else {
            stream::iter(file_fragments.into_iter().enumerate())
                .map(move |(priority, file_fragment)| {
                    let read_ctx = read_ctx.clone();
                    let open_cache = open_cache.clone();
                    let project_schema = project_schema.clone();
                    let scan_scheduler = scan_scheduler.clone();
                    let base_schedulers = base_schedulers.clone();
                    let config = config_for_stream.clone();
                    let force_row_address = materialize_blob_v2_binary;
                    #[allow(clippy::type_complexity)]
                    let frag_task: BoxFuture<
                        Result<BoxStream<Result<BoxFuture<Result<RecordBatch>>>>>,
                    > = lance_core::utils::tokio::spawn(lance_core::cache::with_current_admission(
                        (async move {
                            let reader = open_scan_fragment(
                                read_ctx,
                                file_fragment.fragment,
                                project_schema,
                                scan_scheduler,
                                base_schedulers,
                                config.clone(),
                                priority as u32,
                                force_row_address,
                                Some(&open_cache),
                            )
                            .await?;
                            let batch_stream = if let Some(range) = file_fragment.range {
                                reader
                                    .read_range(range, config.batch_size as u32)
                                    .await?
                                    .boxed()
                            } else {
                                reader.read_all(config.batch_size as u32).await?.boxed()
                            };
                            let batch_stream: BoxStream<Result<BoxFuture<Result<RecordBatch>>>> =
                                batch_stream
                                    .map(|fut| {
                                        Result::Ok(
                                            fut.map_err(|e| DataFusionError::External(Box::new(e)))
                                                .boxed(),
                                        )
                                    })
                                    .boxed();
                            Result::Ok(batch_stream)
                        })
                        .in_current_span(),
                    ))
                    .map(|res_res| res_res.unwrap())
                    .boxed();
                    Ok(frag_task)
                })
                // We need two levels of try_buffered here.  The first kicks off the tasks to read the fragments.
                // As soon as we open the fragment we will start scheduling and that will kick off many background
                // tasks (not tracked by this stream) to read I/O.  The limit here is really to limit how many open
                // files we have.  It's not going to have much affect on how much RAM we are using.
                .try_buffered(frag_parallelism)
                .boxed()
        };
        let inner_stream = batches
            .try_flatten()
            // The second try_buffered controls how many CPU decode tasks we kick off in parallel.
            //
            // TODO: Ideally this will eventually get tied into datafusion as a # of partitions.  This will let
            // us fully fuse decode into the first half of the plan.  Currently there is likely to be a thread
            // transfer between the two steps.
            .try_buffered(
                get_num_compute_intensive_cpus()
                    .min(config.parallelism_cap.unwrap_or(usize::MAX))
                    .max(1),
            )
            .stream_in_current_span()
            .boxed();
        let batch_size_bytes = config
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let inner_stream = if materialize_blob_v2_binary {
            inner_stream
                .map_ok(move |batch| {
                    let dataset = materialize_dataset.clone();
                    let output_projection = output_projection.clone();
                    let materialization_context = materialization_context.clone();
                    let admission = materialization_context
                        .admission(payload_reader.as_ref().map(BudgetReader::admission));
                    async move {
                        crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                            &dataset,
                            output_projection.as_ref(),
                            batch,
                            &materialization_context,
                            admission,
                        )
                        .await
                        .map_err(DataFusionError::from)
                    }
                })
                .try_buffered(config.batch_readahead)
                .map_ok(|batch| batch.into_batch())
                .and_then(move |batch| {
                    futures::future::ready(if let Some(budget) = batch_size_bytes {
                        crate::dataset::blob::split_batch_by_bytes(batch, (budget * 2) as usize)
                            .map_err(DataFusionError::from)
                    } else {
                        Ok(vec![batch])
                    })
                })
                .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                .try_flatten()
                .boxed()
        } else {
            inner_stream
        };

        timer.done();
        Ok(Self {
            inner_stream,
            projection,
            config,
            fragment_id_column: None,
            scan_metrics,
            scan_scheduler: Some(scan_scheduler_clone),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_v1(
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        _offsets: Option<Range<u64>>,
        projection: Arc<Schema>,
        config: LanceScanConfig,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        fragment_id_column: Option<FragmentIdColumn>,
    ) -> Result<Self> {
        let scan_metrics = ScanMetrics::new(metrics, partition);
        let timer = scan_metrics.baseline_metrics.elapsed_compute().timer();
        let project_schema = projection.clone();
        let fragment_readahead = config
            .fragment_readahead
            .unwrap_or(LEGACY_DEFAULT_FRAGMENT_READAHEAD);
        let batch_readahead = config
            .batch_readahead
            .min(config.parallelism_cap.unwrap_or(usize::MAX))
            .max(1);
        debug!(
            "Scanning v1 dataset with frag_readahead={} and batch_readahead={}",
            fragment_readahead, batch_readahead
        );

        let read_ctx = Arc::new(dataset.table_view().read_context());
        let fragment_list = fragments.iter().cloned().collect::<Vec<_>>();

        let readers = buffered_fragment_opens(
            stream::iter(fragment_list),
            fragment_readahead,
            move |fragment| {
                let read_ctx = read_ctx.clone();
                let fragment_id = fragment.id as usize;
                let reader = open_file(
                    read_ctx,
                    fragment,
                    project_schema.clone(),
                    FragReadConfig::default()
                        .with_row_id(config.with_row_id)
                        .with_row_address(config.with_row_address)
                        .with_row_last_updated_at_version(config.with_row_last_updated_at_version)
                        .with_row_created_at_version(config.with_row_created_at_version),
                    config.with_make_deletions_null,
                    None,
                    None,
                );
                async move { Ok((reader.await?, fragment_id)) }
            },
        );
        let source_column = fragment_id_column.clone();
        let tasks = readers.and_then(move |(reader, fragment_id)| {
            let source_column = source_column.clone();
            async move {
                let tasks = reader.read_all(config.batch_size as u32).await?;
                let tasks: BoxStream<'static, lance_core::Result<ReadBatchFut>> =
                    if let Some(column) = source_column {
                        tasks
                            .map(move |task| {
                                let column = column.clone();
                                Ok(task
                                    .and_then(move |batch| async move {
                                        column.add_to_batch(&batch, fragment_id)
                                    })
                                    .boxed())
                            })
                            .boxed()
                    } else {
                        tasks.map(Ok).boxed()
                    };
                Ok(tasks)
            }
        });
        let batches = if config.ordered_output {
            tasks
                // We must be waiting to finish a file before moving onto thenext. That's an issue.
                .try_flatten()
                // We buffer up to `batch_readahead` batches across all streams.
                .try_buffered(batch_readahead)
                .stream_in_current_span()
                .boxed()
        } else {
            // When we flatten the streams (one stream per fragment), we allow
            // `fragment_readahead` stream to be read concurrently.
            tasks
                .try_flatten_unordered(config.fragment_readahead)
                // We buffer up to `batch_readahead` batches across all streams.
                .try_buffer_unordered(batch_readahead)
                .stream_in_current_span()
                .boxed()
        };

        let inner_stream = Box::pin(batches.map_err(|e| DataFusionError::External(Box::new(e))))
            as Pin<Box<dyn Stream<Item = Result<_, _>> + Send>>;

        timer.done();
        Ok(Self {
            inner_stream,
            projection,
            config,
            fragment_id_column,
            scan_metrics,
            scan_scheduler: None,
        })
    }
}

impl core::fmt::Debug for LanceStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceStream")
            .field("projection", &self.projection)
            .field("with_row_id", &self.config.with_row_id)
            .field("with_row_address", &self.config.with_row_address)
            .finish()
    }
}

impl RecordBatchStream for LanceStream {
    fn schema(&self) -> SchemaRef {
        let output_projection =
            crate::dataset::blob::public_blob_v2_binary_output_schema(self.projection.as_ref());
        let mut schema: ArrowSchema = (&output_projection).into();
        if self.config.with_row_id {
            schema = schema.try_with_column(ROW_ID_FIELD.clone()).unwrap();
        }
        if self.config.with_row_address {
            schema = schema.try_with_column(ROW_ADDR_FIELD.clone()).unwrap();
        }
        if self.config.with_row_last_updated_at_version {
            schema = schema
                .try_with_column((*lance_core::ROW_LAST_UPDATED_AT_VERSION_FIELD).clone())
                .unwrap();
        }
        if self.config.with_row_created_at_version {
            schema = schema
                .try_with_column((*lance_core::ROW_CREATED_AT_VERSION_FIELD).clone())
                .unwrap();
        }
        if let Some(column) = &self.fragment_id_column {
            schema = column.add_to_schema(&schema);
        }
        Arc::new(schema)
    }
}

#[derive(Debug, Clone)]
pub struct LanceScanConfig {
    pub batch_size: usize,
    pub batch_readahead: usize,
    pub fragment_readahead: Option<usize>,
    pub io_buffer_size: u64,
    pub materialization_readahead_bytes: Option<u64>,
    pub with_row_id: bool,
    pub with_row_address: bool,
    pub with_row_last_updated_at_version: bool,
    pub with_row_created_at_version: bool,
    pub with_make_deletions_null: bool,
    pub ordered_output: bool,
    pub file_reader_options: Option<FileReaderOptions>,
    /// Upper bound on frag_parallelism and CPU decode concurrency. Set from
    /// DataFusion's `target_partitions` session config in `LanceScanExec::execute`.
    pub parallelism_cap: Option<usize>,
}

// This is mostly for testing purposes, end users are unlikely to create this
// on their own.
impl Default for LanceScanConfig {
    fn default() -> Self {
        Self {
            batch_size: BATCH_SIZE_FALLBACK,
            batch_readahead: get_num_compute_intensive_cpus(),
            fragment_readahead: None,
            io_buffer_size: default_io_buffer_size(),
            materialization_readahead_bytes: None,
            with_row_id: false,
            with_row_address: false,
            with_row_last_updated_at_version: false,
            with_row_created_at_version: false,
            with_make_deletions_null: false,
            ordered_output: false,
            file_reader_options: None,
            parallelism_cap: None,
        }
    }
}

/// DataFusion [ExecutionPlan] for scanning one Lance dataset
///
/// Deprecation: This node is being replaced by FilteredReadExec. It remains in use
/// for v1 files and whole-fragment fallback scans on modern datasets, including
/// index coverage gaps and ordinary full scans.
///
/// Prefer targeted correctness fixes over general optimization or refactoring.
#[derive(Debug)]
pub struct LanceScanExec {
    dataset: Arc<Dataset>,
    fragments: Arc<Vec<Fragment>>,
    range: Option<Range<u64>>,
    projection: Arc<Schema>,
    output_schema: Arc<ArrowSchema>,
    decoded_column_widths: Option<Arc<DecodedColumnWidths>>,
    /// Cached from the output schema and dataset blob metadata at construction.
    bytes_per_row: Option<f64>,
    properties: Arc<PlanProperties>,
    config: LanceScanConfig,
    fragment_id_column: Option<FragmentIdColumn>,
    metrics: ExecutionPlanMetricsSet,
}

impl DisplayAs for LanceScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let columns = self
            .projection
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "LanceScan: uri={}, projection=[{}], row_id={}, row_addr={}, ordered={}, range={:?}",
                    self.dataset.data_dir(),
                    columns,
                    self.config.with_row_id,
                    self.config.with_row_address,
                    self.config.ordered_output,
                    self.range
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "LanceScan\nuri={}\nprojection=[{}]\nrow_id={}\nrow_addr={}\nordered={}\nrange={:?}",
                    self.dataset.data_dir(),
                    columns,
                    self.config.with_row_id,
                    self.config.with_row_address,
                    self.config.ordered_output,
                    self.range
                )
            }
        }
    }
}

impl LanceScanExec {
    /// Copies read estimates to a rebuilt node for the same dataset snapshot.
    /// Field hints are matched at read time. The aggregate bytes per row used
    /// for statistics transfer only when the output schema is unchanged.
    /// If the snapshots cannot be matched, returns the rebuilt node unchanged.
    ///
    /// ```
    /// # use lance::io::exec::LanceScanExec;
    /// # fn example(source: &LanceScanExec, rebuilt: LanceScanExec) -> LanceScanExec {
    /// source.carry_read_estimates(rebuilt)
    /// # }
    /// ```
    pub fn carry_read_estimates(&self, mut rebuilt: Self) -> Self {
        if !column_width::same_snapshot(&self.dataset, &rebuilt.dataset) {
            return rebuilt;
        }
        rebuilt.decoded_column_widths = self.decoded_column_widths.clone();
        if rebuilt.schema() == self.schema() {
            rebuilt.bytes_per_row = self.bytes_per_row;
        }
        rebuilt
    }

    /// Returns the initial hints supplied to this node, excluding session measurements.
    /// Prefer [`Self::carry_read_estimates`] when rebuilding a node. It checks
    /// the snapshot and also preserves compatible statistics.
    ///
    /// ```
    /// # use lance::io::exec::LanceScanExec;
    /// # fn example(source: &LanceScanExec, rebuilt: LanceScanExec) -> LanceScanExec {
    /// let hints = source.decoded_column_widths();
    /// source.carry_read_estimates(rebuilt)
    /// # }
    /// ```
    pub fn decoded_column_widths(&self) -> Option<&Arc<DecodedColumnWidths>> {
        self.decoded_column_widths.as_ref()
    }

    /// Sets initial decoded bytes per row for the session read budget.
    /// A matching measurement for a file takes precedence over these hints.
    ///
    /// ```
    /// # use lance::io::exec::LanceScanExec;
    /// # use lance::dataset::scanner::DecodedColumnWidths;
    /// # fn example(scan: LanceScanExec) -> lance::Result<LanceScanExec> {
    /// let mut widths = DecodedColumnWidths::default();
    /// if let Some(field) = scan.projection().field("payload") {
    ///     widths.insert(field, 1024.0)?;
    /// }
    /// Ok(scan.with_decoded_column_widths(widths))
    /// # }
    /// ```
    pub fn with_decoded_column_widths(
        mut self,
        widths: impl Into<Arc<DecodedColumnWidths>>,
    ) -> Self {
        self.decoded_column_widths = Some(widths.into());
        self
    }

    #[allow(clippy::too_many_arguments)]
    /// Returns this node with widths measured by earlier scans folded in.
    ///
    /// Separate from [`Self::new`] because reading them is async. A caller that
    /// does not call this keeps the schema-only estimate.
    pub fn with_measured_widths(&self, measured: &MeasuredWidths) -> Self {
        Self {
            dataset: self.dataset.clone(),
            fragments: self.fragments.clone(),
            range: self.range.clone(),
            projection: self.projection.clone(),
            decoded_column_widths: self.decoded_column_widths.clone(),
            bytes_per_row: estimated_bytes_per_row(
                self.output_schema.as_ref(),
                self.dataset.schema(),
                measured,
            ),
            output_schema: self.output_schema.clone(),
            properties: self.properties.clone(),
            config: self.config.clone(),
            fragment_id_column: self.fragment_id_column.clone(),
            // Shared: the rewritten node stands in for this one, so execution
            // must report through the metrics handle the caller already holds.
            metrics: self.metrics.clone(),
        }
    }

    pub fn new(
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        range: Option<Range<u64>>,
        projection: Arc<Schema>,
        config: LanceScanConfig,
    ) -> Self {
        Self::new_with_fragment_id(dataset, fragments, range, projection, config, None)
    }

    pub(crate) fn new_with_fragment_id(
        dataset: Arc<Dataset>,
        fragments: Arc<Vec<Fragment>>,
        range: Option<Range<u64>>,
        projection: Arc<Schema>,
        config: LanceScanConfig,
        fragment_id_column: Option<FragmentIdColumn>,
    ) -> Self {
        let output_projection =
            crate::dataset::blob::public_blob_v2_binary_output_schema(projection.as_ref());
        let mut output_schema: ArrowSchema = (&output_projection).into();

        if config.with_row_id {
            output_schema = output_schema.try_with_column(ROW_ID_FIELD.clone()).unwrap();
        }
        if config.with_row_address {
            output_schema = output_schema
                .try_with_column(ROW_ADDR_FIELD.clone())
                .unwrap();
        }
        if config.with_row_last_updated_at_version {
            output_schema = output_schema
                .try_with_column((*lance_core::ROW_LAST_UPDATED_AT_VERSION_FIELD).clone())
                .unwrap();
        }
        if config.with_row_created_at_version {
            output_schema = output_schema
                .try_with_column((*lance_core::ROW_CREATED_AT_VERSION_FIELD).clone())
                .unwrap();
        }
        if let Some(column) = &fragment_id_column {
            output_schema = column.add_to_schema(&output_schema);
        }
        let output_schema = Arc::new(output_schema);
        let bytes_per_row = estimated_bytes_per_row(
            output_schema.as_ref(),
            dataset.schema(),
            &MeasuredWidths::default(),
        );

        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(output_schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            dataset,
            fragments,
            range,
            projection,
            output_schema,
            decoded_column_widths: None,
            bytes_per_row,
            properties,
            config,
            fragment_id_column,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Get the dataset for this scan.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Get the fragments for this scan.
    pub fn fragments(&self) -> &Arc<Vec<Fragment>> {
        &self.fragments
    }

    /// Get the range for this scan.
    pub fn range(&self) -> &Option<Range<u64>> {
        &self.range
    }

    /// Get the projection for this scan.
    pub fn projection(&self) -> &Arc<Schema> {
        &self.projection
    }

    // Get the scan config for this scan.
    pub fn config(&self) -> &LanceScanConfig {
        &self.config
    }
}

impl ExecutionPlan for LanceScanExec {
    fn name(&self) -> &str {
        "LanceScanExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    /// Scan is the leaf node, so returns an empty vector.
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Internal(
                "LanceScanExec cannot be assigned children".to_string(),
            ))
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let dataset = self.dataset.clone();
        let fragments = self.fragments.clone();
        let range = self.range.clone();
        let projection = self.projection.clone();
        let target_partitions = context.session_config().target_partitions();
        let config = LanceScanConfig {
            parallelism_cap: Some(target_partitions),
            ..self.config.clone()
        };
        let metrics = self.metrics.clone();
        let scan_budget =
            super::utils::query_read_budget(&dataset.session, &context).map(|reader| {
                ScanBudget::new(
                    reader,
                    super::budget_wait_time(
                        metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                    ),
                )
                .with_decoded_column_widths(self.decoded_column_widths.clone())
            });
        let fragment_id_column = self.fragment_id_column.clone();

        let lance_fut_stream = stream::once(async move {
            LanceStream::try_new(
                dataset,
                fragments,
                range,
                projection,
                config,
                scan_budget,
                &metrics,
                partition,
                fragment_id_column,
            )
        });
        let lance_stream = lance_fut_stream.try_flatten();

        // Measure what the scan decodes and record it when the scan finishes.
        // Only a scan over the dataset's own current fragment list measures the
        // column rather than a slice of it. A matching count or matching ids is
        // not enough: callers can pass duplicates or stale fragments that happen
        // to have the same shape.
        let representative = self.range.is_none()
            && Arc::ptr_eq(&self.fragments, self.dataset.fragments())
            && !self.config.with_make_deletions_null;
        let measured_stream = column_width::measuring(
            lance_stream.boxed(),
            self.dataset.table_state.metadata_cache.clone(),
            self.dataset.manifest().version,
            self.dataset
                .table_state
                .manifest_location
                .e_tag
                .clone()
                .map(Arc::<str>::from),
            self.schema(),
            representative,
        );

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            measured_stream,
        )))
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> Result<Arc<Statistics>> {
        if self.config.with_make_deletions_null {
            // Ranges use visible-row offsets. Trust `physical_rows` only with a writer version.
            if self.range.is_some() || self.dataset.manifest().writer_version.is_none() {
                return Ok(Arc::new(Statistics {
                    num_rows: Precision::Absent,
                    ..Statistics::new_unknown(self.schema().as_ref())
                }));
            }
            let num_rows = self
                .fragments
                .iter()
                .map(|fragment| fragment.physical_rows)
                .sum::<Option<usize>>()
                .map_or(Precision::Absent, Precision::Exact);
            return Ok(Arc::new(Statistics {
                num_rows,
                total_byte_size: estimated_total_byte_size(num_rows, self.bytes_per_row),
                ..Statistics::new_unknown(self.schema().as_ref())
            }));
        }
        // Some fragments from older datasets might have the row count stats missing.
        let (row_count, is_exact) =
            self.fragments
                .iter()
                .fold(
                    (0, true),
                    |(row_count, is_exact), fragment| match fragment.num_rows() {
                        Some(num_rows) => (row_count + num_rows, is_exact),
                        None => (row_count, false),
                    },
                );
        // Only the v2 scan honors `range`. `LanceStream::try_new_v1` takes `_offsets`
        // and reads every fragment, leaving the limit to a node above it.
        let honors_range = !matches!(
            self.dataset
                .manifest()
                .data_storage_format
                .lance_file_format(),
            ConcreteFileVersion::V1
        );

        let num_rows = match is_exact {
            true => Precision::Exact(match self.range.as_ref().filter(|_| honors_range) {
                // The range slices the fragments concatenated end to end, so the scan
                // emits the part of it overlapping rows that exist. A range reaching
                // past the last row yields the rows up to it, not its full width.
                Some(range) => {
                    let end = range.end.min(row_count as u64);
                    end.saturating_sub(range.start) as usize
                }
                None => row_count,
            }),
            false => Precision::Absent,
        };

        Ok(Arc::new(Statistics {
            num_rows,
            total_byte_size: estimated_total_byte_size(num_rows, self.bytes_per_row),
            ..Statistics::new_unknown(self.schema().as_ref())
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Int32Type;
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use datafusion::prelude::SessionConfig;
    use futures::TryStreamExt;
    use lance_datagen::{array, gen_batch};
    use lance_file::version::LanceFileVersion;
    use rstest::rstest;

    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::io::exec::filtered_read::{FilteredReadExec, FilteredReadOptions};
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, NoContextTestFixture};

    use super::*;

    #[test]
    fn no_context_scan() {
        // These tests ensure we can create nodes and call execute without a tokio Runtime
        // being active.  This is a requirement for proper implementation of a Datafusion foreign
        // table provider.
        let fixture = NoContextTestFixture::new();

        let scan = LanceScanExec::new(
            Arc::new(fixture.dataset.clone()),
            fixture.dataset.fragments().clone(),
            None,
            Arc::new(fixture.dataset.schema().clone()),
            LanceScanConfig::default(),
        );

        scan.execute(0, Arc::new(TaskContext::default())).unwrap();
    }

    const FRAGMENTS: u32 = 4;
    const ROWS_PER_FRAGMENT: u32 = 100;
    const TOTAL_ROWS: usize = (FRAGMENTS * ROWS_PER_FRAGMENT) as usize;

    async fn ranged_scan_dataset(version: LanceFileVersion) -> Arc<Dataset> {
        let dataset = gen_batch()
            .col("x", array::step::<Int32Type>())
            .col(
                "v",
                array::rand_vec::<arrow_array::types::Float32Type>(lance_datagen::Dimension::from(
                    4,
                )),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(FRAGMENTS),
                FragmentRowCount::from(ROWS_PER_FRAGMENT),
                Some(WriteParams {
                    max_rows_per_file: ROWS_PER_FRAGMENT as usize,
                    data_storage_version: Some(version),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        Arc::new(dataset)
    }

    async fn scanned_rows(scan: &LanceScanExec) -> usize {
        let batches = scan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        batches.iter().map(|batch| batch.num_rows()).sum()
    }

    /// The reported count must match what the scan emits: DataFusion reads it back as a
    /// result, not just as a plan hint. See `partition_statistics` for the consumers.
    #[rstest]
    #[case::no_range(None, TOTAL_ROWS)]
    #[case::from_the_start(Some(0..10), 10)]
    #[case::with_an_offset(Some(350..400), 50)]
    #[case::spanning_fragments(Some(50..250), 200)]
    #[case::past_the_last_row(Some(390..500), 10)]
    #[case::starting_past_the_last_row(Some(500..600), 0)]
    #[case::empty_range(Some(0..0), 0)]
    #[tokio::test]
    async fn statistics_follow_the_scan_range(
        #[case] range: Option<Range<u64>>,
        #[case] expected_rows: usize,
    ) {
        let dataset = ranged_scan_dataset(LanceFileVersion::Stable).await;
        let scan = LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            range,
            Arc::new(dataset.schema().clone()),
            LanceScanConfig::default(),
        );

        let stats = StatisticsContext::new()
            .compute(&scan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(expected_rows));
        // Nullable int32 plus a four-float vector, including estimated validity.
        assert_eq!(
            stats.total_byte_size,
            Precision::Inexact((expected_rows as f64 * 20.75).ceil() as usize)
        );

        // The estimate is only worth anything if it matches what the scan emits.
        assert_eq!(scanned_rows(&scan).await, expected_rows);
    }

    /// v1 ignores `range` -- `LanceStream::try_new_v1` takes `_offsets` and reads every
    /// fragment -- so the full count is the honest answer and the limit stays with the
    /// node above. Clamping here would hand DataFusion the exact zero that lets it
    /// delete that node, and `limit(0)` over a legacy dataset would return every row.
    #[rstest]
    #[case::no_range(None)]
    #[case::from_the_start(Some(0..10))]
    #[case::empty_range(Some(0..0))]
    #[tokio::test]
    async fn legacy_statistics_ignore_the_scan_range(#[case] range: Option<Range<u64>>) {
        let dataset = ranged_scan_dataset(LanceFileVersion::Legacy).await;
        let scan = LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            range,
            Arc::new(dataset.schema().clone()),
            LanceScanConfig::default(),
        );

        let stats = StatisticsContext::new()
            .compute(&scan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(TOTAL_ROWS));
        assert_eq!(stats.total_byte_size, Precision::Inexact(8300));
        assert_eq!(scanned_rows(&scan).await, TOTAL_ROWS);
    }

    #[rstest]
    #[case::known(None, false, Precision::Exact(TOTAL_ROWS))]
    #[case::missing_rows(None, true, Precision::Absent)]
    #[case::ranged(Some(0..10), false, Precision::Absent)]
    #[tokio::test]
    async fn deletion_null_statistics(
        #[case] range: Option<Range<u64>>,
        #[case] has_missing_row_counts: bool,
        #[case] expected: Precision<usize>,
    ) {
        let mut dataset = ranged_scan_dataset(LanceFileVersion::Stable)
            .await
            .as_ref()
            .clone();
        dataset.delete("x = 0").await.unwrap();
        let mut fragments = dataset.fragments().clone();
        if has_missing_row_counts {
            Arc::make_mut(&mut fragments)[0].physical_rows = None;
        }
        let dataset = Arc::new(dataset);
        let scan = LanceScanExec::new(
            dataset.clone(),
            fragments,
            range.clone(),
            Arc::new(dataset.schema().clone()),
            LanceScanConfig {
                with_row_id: true,
                with_make_deletions_null: true,
                ..Default::default()
            },
        );

        assert_eq!(
            StatisticsContext::new()
                .compute(&scan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            expected
        );
        if range.is_none() {
            assert_eq!(scanned_rows(&scan).await, TOTAL_ROWS);
        }
    }

    #[derive(Debug)]
    enum PhysicalRowMetadata {
        Present,
        Untrusted,
        Missing,
    }

    #[rstest]
    #[case::legacy(
        LanceFileVersion::Legacy,
        "LanceScan:",
        PhysicalRowMetadata::Present,
        true,
        Precision::Exact(8)
    )]
    #[case::stable(
        LanceFileVersion::Stable,
        "LanceRead:",
        PhysicalRowMetadata::Present,
        true,
        Precision::Exact(8)
    )]
    #[case::legacy_untrusted(
        LanceFileVersion::Legacy,
        "LanceScan:",
        PhysicalRowMetadata::Untrusted,
        false,
        Precision::Absent
    )]
    #[case::stable_untrusted(
        LanceFileVersion::Stable,
        "LanceRead:",
        PhysicalRowMetadata::Untrusted,
        false,
        Precision::Absent
    )]
    #[case::legacy_missing_physical_rows(
        LanceFileVersion::Legacy,
        "LanceScan:",
        PhysicalRowMetadata::Missing,
        false,
        Precision::Absent
    )]
    #[case::stable_missing_physical_rows(
        LanceFileVersion::Stable,
        "LanceRead:",
        PhysicalRowMetadata::Missing,
        false,
        Precision::Absent
    )]
    #[tokio::test]
    async fn include_deleted_rows_statistics(
        #[case] version: LanceFileVersion,
        #[case] scan_node: &str,
        #[case] metadata: PhysicalRowMetadata,
        #[case] deleted: bool,
        #[case] expected: Precision<usize>,
    ) {
        let mut dataset = gen_batch()
            .col("x", array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(4),
                Some(WriteParams {
                    max_rows_per_file: 4,
                    data_storage_version: Some(version),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        if deleted {
            dataset.delete("x = 0").await.unwrap();
        }
        let mut fragments = dataset.fragments().as_ref().clone();
        match metadata {
            PhysicalRowMetadata::Present => {}
            PhysicalRowMetadata::Untrusted => {
                Arc::make_mut(&mut dataset.manifest).writer_version = None;
                fragments[0].physical_rows = Some(999);
            }
            PhysicalRowMetadata::Missing => {
                fragments[0].physical_rows = None;
            }
        }
        let mut scanner = dataset.scan();
        scanner
            .with_fragments(fragments)
            .with_row_id()
            .include_deleted_rows();
        let plan = scanner.create_plan().await.unwrap();
        let description = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(description.contains(scan_node), "{description}");
        assert_eq!(
            StatisticsContext::new()
                .compute(plan.as_ref(), &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            expected
        );
        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 8);
        assert_eq!(batch["_rowid"].null_count(), usize::from(deleted));
    }

    /// Keeping deleted rows means emitting them, so the statistics have to count
    /// the fragment's physical rows. `num_rows` reports the live ones, which
    /// understates both the count and the byte size scaled from it -- and an
    /// `Exact` count that is wrong is what `AggregateStatistics` folds `COUNT(*)`
    /// to.
    #[rstest]
    #[case::deletions_dropped(false, 60)]
    #[case::deletions_kept_as_null(true, 100)]
    #[tokio::test]
    async fn test_partition_statistics_count_the_rows_a_scan_emits(
        #[case] with_make_deletions_null: bool,
        #[case] expected_rows: usize,
    ) {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_datagen::array;

        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("x", array::step::<arrow_array::types::Int32Type>())
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        dataset.delete("x < 40").await.unwrap();
        let dataset = Arc::new(dataset);

        let exec = LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            Arc::new(dataset.schema().clone()),
            LanceScanConfig {
                with_row_id: true,
                with_make_deletions_null,
                ..Default::default()
            },
        );

        let stats = StatisticsContext::new()
            .compute(&exec, &StatisticsArgs::new())
            .unwrap();
        let emitted = scanned_rows(&exec).await;

        assert_eq!(
            emitted, expected_rows,
            "fixture no longer emits what it claims"
        );
        assert_eq!(stats.num_rows, Precision::Exact(emitted));
        // 4 bytes of int32 and a validity bit, plus 8 of nullable row id and a bit
        // of its own: 12.25 bytes per row.
        assert_eq!(
            stats.total_byte_size,
            Precision::Inexact((expected_rows as f64 * 12.25).ceil() as usize)
        );
    }

    /// Execution is the only place that sees a string column's real width, so a
    /// completed scan has to leave it behind.
    #[tokio::test]
    async fn executing_a_scan_records_a_measured_width() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_datagen::array;

        use super::super::column_width::MeasuredWidthKey;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let written = gen_batch()
            .col("name", array::cycle_utf8_literals(&["alpha", "bb", "c"]))
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        let dataset = Arc::new(
            DatasetBuilder::from_uri(written.uri())
                .with_session(written.session())
                .load()
                .await
                .unwrap(),
        );
        let schema = dataset.schema().into();
        let name: &arrow_schema::Schema = &schema;
        let name = name.field_with_name("name").unwrap();
        let generation = dataset
            .table_state
            .manifest_location
            .e_tag
            .as_deref()
            .expect("a local dataset has an e-tag");
        let key = MeasuredWidthKey {
            generation,
            version: dataset.version().version,
            column: name.name(),
            layout: name.data_type(),
        };

        assert!(
            dataset
                .table_state
                .metadata_cache
                .get_with_key(&key)
                .await
                .is_none(),
            "nothing is measured before the scan runs"
        );

        let exec = LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            Arc::new(dataset.schema().clone()),
            LanceScanConfig::default(),
        );
        let stream = exec.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        let emitted: usize = batches.iter().map(|batch| batch.num_rows()).sum();
        assert_eq!(emitted, 100, "fixture no longer emits what it claims");

        let measured = dataset.table_state.metadata_cache.get_with_key(&key).await;
        let width = measured.expect("the drained scan must record a width").0;
        assert!(
            width > 0.0,
            "a string column cannot measure as free, got {width}"
        );
    }

    /// A fragment list with the dataset's fragment count is not necessarily the
    /// dataset's fragment set. Publishing a width from one would let a later
    /// unrestricted scan believe a subset speaks for the whole column.
    #[tokio::test]
    async fn a_same_count_fragment_subset_does_not_publish_a_width() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_datagen::array;

        use super::super::column_width;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let written = gen_batch()
            .col("name", array::cycle_utf8_literals(&["alpha", "bb", "c"]))
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();
        let dataset = Arc::new(
            DatasetBuilder::from_uri(written.uri())
                .with_session(written.session())
                .load()
                .await
                .unwrap(),
        );
        let arrow_schema: arrow_schema::Schema = dataset.schema().into();
        let name = arrow_schema.field_with_name("name").unwrap();
        let projection = Arc::new(dataset.schema().clone());
        let build = |fragments| {
            LanceScanExec::new(
                dataset.clone(),
                fragments,
                None,
                projection.clone(),
                LanceScanConfig::default(),
            )
        };
        let resolve = || {
            column_width::resolve(
                &dataset.table_state.metadata_cache,
                dataset.version().version,
                dataset.table_state.manifest_location.e_tag.as_deref(),
                [name].into_iter(),
            )
        };

        // Same count as the dataset, but fragment 0 twice instead of both
        // fragments. The scan still drains successfully; it just must not speak
        // for the column.
        let duplicate = Arc::new(vec![
            dataset.fragments()[0].clone(),
            dataset.fragments()[0].clone(),
        ]);
        assert_eq!(duplicate.len(), dataset.fragments().len());
        let subset = build(duplicate);
        let _: Vec<_> = subset
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            resolve().await.get(name).is_none(),
            "a same-count fragment subset must not publish a version-wide width"
        );

        let full = build(dataset.fragments().clone());
        let _: Vec<_> = full
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            resolve().await.get(name).is_some(),
            "the dataset's own fragment list must still publish a width"
        );
    }

    /// A scan over a string column reports no byte size until one has measured it.
    #[tokio::test]
    async fn a_scan_reports_a_byte_size_once_a_width_has_been_measured() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_datagen::array;

        use super::super::column_width;
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let written = gen_batch()
            .col("name", array::cycle_utf8_literals(&["alpha", "bb", "c"]))
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        let dataset = Arc::new(
            DatasetBuilder::from_uri(written.uri())
                .with_session(written.session())
                .load()
                .await
                .unwrap(),
        );
        let version = dataset.version().version;
        let build = || {
            LanceScanExec::new(
                dataset.clone(),
                dataset.fragments().clone(),
                None,
                Arc::new(dataset.schema().clone()),
                LanceScanConfig::default(),
            )
        };

        let uninformed = build();
        // Unmeasured, the string column reports the decoder's 64-byte seed.
        let Precision::Inexact(seeded) = StatisticsContext::new()
            .compute(&uninformed, &StatisticsArgs::new())
            .unwrap()
            .total_byte_size
        else {
            panic!("an unmeasured string column still reports the seed");
        };

        let stream = uninformed
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let _: Vec<_> = stream.try_collect().await.unwrap();

        let measured = column_width::resolve(
            &dataset.table_state.metadata_cache,
            version,
            dataset.table_state.manifest_location.e_tag.as_deref(),
            build().schema().fields().iter().map(|f| f.as_ref()),
        )
        .await;
        let informed = build().with_measured_widths(&measured);
        assert!(informed.decoded_column_widths().is_none());
        let rebuilt = informed.carry_read_estimates(build());
        let stats = StatisticsContext::new()
            .compute(&rebuilt, &StatisticsArgs::new())
            .unwrap();

        let filtered = || {
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::basic_full_read(&dataset),
                None,
            )
            .unwrap()
        };
        let read = filtered().with_measured_widths(&measured);
        assert!(read.decoded_column_widths().is_none());
        let rebuilt = read.carry_read_estimates(filtered());
        assert_eq!(
            StatisticsContext::new()
                .compute(&rebuilt, &StatisticsArgs::new())
                .unwrap()
                .total_byte_size,
            stats.total_byte_size
        );

        // Adding the row ID changes the output width. Keep the new node's seed.
        let with_ids = FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::new(dataset.full_projection().with_row_id()),
            None,
        )
        .unwrap();
        let expected = StatisticsContext::new()
            .compute(&with_ids, &StatisticsArgs::new())
            .unwrap()
            .total_byte_size;
        assert_ne!(expected, stats.total_byte_size);
        let changed = read.carry_read_estimates(with_ids);
        assert_eq!(
            StatisticsContext::new()
                .compute(&changed, &StatisticsArgs::new())
                .unwrap()
                .total_byte_size,
            expected
        );

        let Precision::Inexact(measured) = stats.total_byte_size else {
            panic!("expected a byte size, got {:?}", stats.total_byte_size);
        };
        assert!(measured > 0, "100 rows of text cannot cost nothing");
        assert!(
            measured < seeded,
            "the measurement must replace the seed: seeded={seeded}, measured={measured}"
        );
    }

    /// Verify that executing with target_partitions=1 produces the same row count as the
    /// default context. Regression guard for the parallelism cap.
    #[tokio::test]
    async fn test_target_partitions_cap_produces_correct_results() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_datagen::{Dimension, array};

        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

        let tmp = TempStrDir::default();
        let dataset = gen_batch()
            .col("x", array::step::<arrow_array::types::Int32Type>())
            .col(
                "v",
                array::rand_vec::<arrow_array::types::Float32Type>(Dimension::from(4)),
            )
            .into_dataset(
                tmp.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let scan = LanceScanExec::new(
            dataset.clone(),
            dataset.fragments().clone(),
            None,
            Arc::new(dataset.schema().clone()),
            LanceScanConfig::default(),
        );

        let low_ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::default().with_target_partitions(1)),
        );
        let stream = scan.execute(0, low_ctx).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 400);
    }
}
