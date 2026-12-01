// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
mod read_schemas;
mod row_stream;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, hash_map::Entry};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Poll;
use std::{
    ops::{Range, RangeInclusive},
    sync::Arc,
    time::Instant,
};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchOptions, UInt32Array};
use arrow_buffer::BooleanBufferBuilder;
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use datafusion::catalog::Session;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::ChildStats;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::StatisticsContext;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::stream::{RecordBatchReceiverStream, RecordBatchStreamAdapter};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    execution_plan::{Boundedness, EmissionType},
};
use datafusion_expr::Expr;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::projection::project_ordering;
use datafusion_physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion_physical_plan::Statistics;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::metrics::{BaselineMetrics, Count, MetricsSet, Time};
use futures::stream::BoxStream;
use futures::{FutureExt, Stream, StreamExt, TryFutureExt, TryStreamExt, future};
use lance_arrow::{DataTypeExt, RecordBatchExt};
use lance_core::datatypes::{Field, OnMissing, Schema as LanceSchema, format_field_path_minimal};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::futures::FinallyStreamExt;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION_FIELD, ROW_ID, ROW_ID_FIELD,
    ROW_LAST_UPDATED_AT_VERSION_FIELD, Result, datatypes::Projection,
};
use lance_datafusion::chunker::StrictBatchSizeStream;
use lance_datafusion::planner::Planner;
use lance_datafusion::utils::{
    DECODE_TIME_METRIC, ExecutionPlanMetricsSetExt, FRAGMENTS_SCANNED_METRIC,
    RANGES_SCANNED_METRIC, READ_BUDGET_WAIT_TIME_METRIC, ROWS_SCANNED_METRIC,
    TASK_WAIT_TIME_METRIC,
};
use lance_file::reader::{FileReaderOptions, ReadEstimate};
use lance_index::scalar::expression::FilterPlan;
use lance_io::object_store::{
    METRIC_SCAN_DECODE_TIME, METRIC_SCAN_TASK_WAIT_TIME, ObjectStore, StoreCounter,
};
use lance_io::read_budget::{BudgetReader, QueryId};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_select::{
    IndexExprResult, RowAddrMask, RowAddrSelection, RowAddrTreeMap, RowSetOps, bitmap_to_ranges,
    ranges_to_bitmap, result::IndexExprResultWireFormat,
};
use lance_table::format::Fragment;
use lance_table::rowids::RowIdSequence;
use lance_table::utils::stream::ReadBatchFut;
use lance_table_runtime::fragment::read_defaults::fragment_readahead_for_budget;
use lance_table_runtime::{Table, rowids::load_row_id_sequence};
use roaring::RoaringBitmap;
use tokio::sync::{Mutex as AsyncMutex, OnceCell};
use tracing::{Instrument, instrument};

use crate::Dataset;
use crate::dataset::blob::{BlobMaterializationContext, MaterializedBlobBatch};
use crate::dataset::fragment::{BaseSchedulers, FileFragment, FragReadConfig, FragmentReader};
use crate::dataset::fragment_slice::validate_physical_rows;
use crate::dataset::scanner::{
    BATCH_SIZE_FALLBACK, DEFAULT_FRAGMENT_READAHEAD, get_default_batch_size,
    get_default_io_buffer_size_override,
};
use crate::dataset::versions;
use read_schemas::FragmentReadSchemas;

use super::FragmentIdColumn;
use super::column_width::{self, MeasuredWidths};
use super::read_budget::{self, ChunkAdmission, ChunkBudget, ChunkSize, ReadChunk, ScanBudget};
use super::utils::{
    IoMetrics, estimated_bytes_per_row, estimated_total_byte_size, schema_fixes_width,
};

type MaterializedReadBatchFut = futures::future::BoxFuture<'static, Result<MaterializedBlobBatch>>;
type MaterializedReadBatchesFut =
    futures::future::BoxFuture<'static, Result<Vec<MaterializedBlobBatch>>>;
type FragmentChunk = (Arc<OpenedFragmentRead>, ReadChunk);
type FragmentChunkStream = BoxStream<'static, Result<FragmentChunk>>;

/// The chunks of a budgeted read that its partitions take from.
struct SharedChunks {
    chunks: Arc<ChunkQueue>,
    scan_budget: ScanBudget,
    /// Chunks each partition reads ahead: the scan's read-ahead split among
    /// its partitions.
    readahead: usize,
}

/// The chunks of a budgeted read, shared by its partitions through a bounded
/// channel, so a partition whose consumer stops polling holds no lock the
/// others need.
struct ChunkQueue {
    receiver: async_channel::Receiver<Result<FragmentChunk>>,
    /// The chunks and their sender, until the first partition starts the
    /// producer task; the read is planned outside a runtime.
    unstarted: std::sync::Mutex<
        Option<(
            FragmentChunkStream,
            async_channel::Sender<Result<FragmentChunk>>,
        )>,
    >,
    producer: std::sync::OnceLock<SpawnedTask<()>>,
}

impl ChunkQueue {
    fn new(chunks: FragmentChunkStream, capacity: usize) -> Arc<Self> {
        let (sender, receiver) = async_channel::bounded(capacity.max(1));
        Arc::new(Self {
            receiver,
            unstarted: std::sync::Mutex::new(Some((chunks, sender))),
            producer: Default::default(),
        })
    }

    /// The next chunk, or `None` once the read has none left. Shaped for
    /// [`futures::stream::unfold`].
    async fn pop(self: Arc<Self>) -> Option<(Result<FragmentChunk>, Arc<Self>)> {
        if let Some((mut chunks, sender)) = self.unstarted.lock().unwrap().take() {
            let _ = self.producer.set(SpawnedTask::spawn(async move {
                while let Some(chunk) = chunks.next().await {
                    if sender.send(chunk).await.is_err() {
                        return;
                    }
                }
            }));
        }
        let chunk = self.receiver.recv().await.ok()?;
        Some((chunk, self))
    }
}

fn public_blob_v2_binary_projection_schema(projection: &Projection) -> SchemaRef {
    let schema = projection.to_schema();
    let schema = crate::dataset::blob::public_blob_v2_binary_output_schema(&schema);
    let schema: ArrowSchema = (&schema).into();
    Arc::new(schema)
}

fn scan_output_schema(projection: &Projection, materialize_blob_v2_binary: bool) -> SchemaRef {
    if materialize_blob_v2_binary {
        public_blob_v2_binary_projection_schema(projection)
    } else {
        Arc::new(ArrowSchema::from(
            &crate::dataset::blob::blob_v2_descriptor_schema(&projection.to_schema()),
        ))
    }
}

#[derive(Debug)]
pub struct EvaluatedIndex {
    index_result: IndexExprResult,
    applicable_fragments: RoaringBitmap,
}

enum FragmentMetadataLoad {
    Skip,
    Load,
}

impl EvaluatedIndex {
    /// Get the row id mask representing which rows matched the index filter.
    pub fn index_result(&self) -> &IndexExprResult {
        &self.index_result
    }

    /// Get a reference to the applicable fragments bitmap, containing the set of fragment IDs
    /// implicated by the filter.
    pub fn applicable_fragments(&self) -> &RoaringBitmap {
        &self.applicable_fragments
    }

    pub fn try_from_arrow(batch: &RecordBatch) -> Result<Self> {
        let (index_result, applicable_fragments) = IndexExprResult::deserialize(batch)?;

        Ok(Self {
            index_result,
            applicable_fragments,
        })
    }

    /// Block `rows` (stale overlay row addresses) from the index result so the index never
    /// emits them. Their fragments stay in the covered set, so non-stale rows keep the index;
    /// the blocked rows are re-evaluated against their current (overlay-merged) values on a
    /// separate targeted take path built by the scanner.
    fn without_rows(mut self, block_list: &RowAddrTreeMap) -> Self {
        self.index_result.upper =
            std::mem::take(&mut self.index_result.upper).also_block(block_list.clone());
        self.index_result.lower =
            std::mem::take(&mut self.index_result.lower).also_block(block_list.clone());
        self
    }

    /// Decide whether planning needs full metadata from `fragment`.
    ///
    /// The upper mask is address-domain, so its high 32 bits identify the fragment
    /// directly — this never needs a fragment's row-id sequence (unlike legacy
    /// row-id-domain masks), so it avoids opening deletion metadata, row counts,
    /// and data files for non-candidate fragments without any I/O at all.
    fn fragment_metadata_load(
        &self,
        fragment: &Fragment,
        only_indexed_fragments: bool,
    ) -> FragmentMetadataLoad {
        let fragment_id = fragment.id as u32;
        if !self.applicable_fragments.contains(fragment_id) {
            return if only_indexed_fragments {
                FragmentMetadataLoad::Skip
            } else {
                FragmentMetadataLoad::Load
            };
        }
        let Some(candidate_rows) = self.index_result.upper.allow_list() else {
            // A block-list may select rows from every fragment.
            return FragmentMetadataLoad::Load;
        };
        if candidate_rows.iter().next().is_none() {
            return FragmentMetadataLoad::Skip;
        }
        match candidate_rows.get(&fragment_id) {
            Some(RowAddrSelection::Full) => FragmentMetadataLoad::Load,
            Some(RowAddrSelection::Partial(rows)) if !rows.is_empty() => FragmentMetadataLoad::Load,
            Some(RowAddrSelection::Partial(_)) | None => FragmentMetadataLoad::Skip,
        }
    }
}

/// A fragment along with ranges of row offsets to read
struct ScopedFragmentRead {
    fragment: Arc<FileFragment>,
    // Physical offsets selected before coalescing reads across small holes.
    selected_offsets: Option<Arc<RoaringBitmap>>,
    ranges: Vec<Range<u64>>,
    // The scan's projection plus the columns the filter needs
    read_projection: Arc<Projection>,
    schemas: Arc<FragmentReadSchemas>,
    with_deleted_rows: bool,
    fragment_id_column: Option<FragmentIdColumn>,
    batch_size: u32,
    file_reader_options: Option<FileReaderOptions>,
    // An in-memory filter to apply after reading the fragment (whatever couldn't be
    // pushed down into the index query)
    physical_filter: Option<Arc<dyn PhysicalExpr>>,
    priority: u32,
    scan_scheduler: Arc<ScanScheduler>,
    base_schedulers: BaseSchedulers,
}

impl ScopedFragmentRead {
    fn frag_read_config(&self) -> FragReadConfig {
        let mut config = FragReadConfig::default()
            .with_row_id(self.with_deleted_rows || self.read_projection.with_row_id)
            .with_row_address(self.read_projection.with_row_addr)
            .with_row_last_updated_at_version(self.read_projection.with_row_last_updated_at_version)
            .with_row_created_at_version(self.read_projection.with_row_created_at_version)
            .with_scan_scheduler(self.scan_scheduler.clone())
            .with_base_schedulers(self.base_schedulers.clone())
            .with_reader_priority(self.priority);
        if self.schemas.has_blob_v2_binary {
            config = config.with_row_address(true);
        }
        if let Some(file_reader_options) = &self.file_reader_options {
            config = config.with_file_reader_options(file_reader_options.clone());
        }
        config
    }
}

/// A fragment with the metadata needed to plan physical read ranges
#[derive(Debug, Clone)]
struct LoadedFragment {
    /// Only needed by the row-stream take-by-id path (`plan_batch_from_row_ids`),
    /// to resolve a stream of `_rowid` keys to physical offsets. The index-driven
    /// scan path needs no `RowIdSequence` at all, since its mask is address-domain.
    row_id_sequence: Option<Arc<RowIdSequence>>,
    deletion_vector: Option<Arc<DeletionVector>>,
    fragment: Arc<FileFragment>,
    // The number of physical rows in the fragment
    //
    // This count includes deleted rows
    num_physical_rows: u64,
    // The number of logical rows in the fragment
    //
    // This count does not include deleted rows
    num_logical_rows: u64,
}

/// Given a sorted iterator of deleted row offsets, return a sorted iterator of valid row ranges
///
/// For example, given a fragment with 100 rows, and a deletion vector of 10, 15, 16 this would
/// return 0..10, 11..15, 17..100
struct DvToValidRanges<I: Iterator<Item = u64> + Send> {
    deleted_rows: I,
    num_rows: u64,
    position: u64,
}

impl<I: Iterator<Item = u64> + Send> DvToValidRanges<I> {
    fn new(deleted_rows: I, num_rows: u64) -> Self {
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

/// Global metrics for the FilteredReadExec node
///
/// These represent work that is not divisible by partition and this work is always
/// reported on partition 0
pub struct FilteredReadGlobalMetrics {
    fragments_scanned: Count,
    ranges_scanned: Count,
    rows_scanned: Count,
    io_metrics: IoMetrics,
}

impl FilteredReadGlobalMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            fragments_scanned: metrics.new_count(FRAGMENTS_SCANNED_METRIC, 0),
            ranges_scanned: metrics.new_count(RANGES_SCANNED_METRIC, 0),
            rows_scanned: metrics.new_count(ROWS_SCANNED_METRIC, 0),
            io_metrics: IoMetrics::new(metrics, 0),
        }
    }
}

/// Partition metrics for the FilteredReadExec node
///
/// These represent work that is divisible by partition and this work is reported on the
/// partition that it belongs to
pub struct FilteredReadPartitionMetrics {
    /// Time waiting for the next decode task, i.e. for its I/O to be scheduled.
    /// Large means the scan is I/O bound.
    task_wait_time: Time,
    /// Wall time of the decode tasks themselves. Tasks run concurrently, so the
    /// sum can exceed the elapsed time.
    decode_time: Time,
    baseline_metrics: BaselineMetrics,
    /// The two timers again, as cumulative process-wide `metrics` counters a
    /// scrape can read while the scan runs; the plan metrics exist only once
    /// it has ended.
    task_wait_counter: StoreCounter,
    decode_counter: StoreCounter,
}

impl FilteredReadPartitionMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize, store: &ObjectStore) -> Self {
        Self {
            task_wait_time: metrics.new_time(TASK_WAIT_TIME_METRIC, partition),
            decode_time: metrics.new_time(DECODE_TIME_METRIC, partition),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            task_wait_counter: store.counter(METRIC_SCAN_TASK_WAIT_TIME),
            decode_counter: store.counter(METRIC_SCAN_DECODE_TIME),
        }
    }

    fn task_wait_timer(&self) -> ScanTimer<'_> {
        ScanTimer::new(&self.task_wait_time, &self.task_wait_counter)
    }

    fn decode_timer(&self) -> ScanTimer<'_> {
        ScanTimer::new(&self.decode_time, &self.decode_counter)
    }
}

/// Records the same elapsed duration to a plan timer and its facade counter when
/// dropped, including when the future is cancelled or the stream ends early.
struct ScanTimer<'a> {
    time: &'a Time,
    counter: &'a StoreCounter,
    start: Instant,
}

impl<'a> ScanTimer<'a> {
    fn new(time: &'a Time, counter: &'a StoreCounter) -> Self {
        Self {
            time,
            counter,
            start: Instant::now(),
        }
    }
}

impl Drop for ScanTimer<'_> {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        self.time.add_duration(elapsed);
        self.counter.increment(elapsed.as_nanos().max(1) as u64);
    }
}

/// Tracks the number of ranges scanned based on the number of rows processed
struct RangeMetricsTracker {
    ranges: Vec<Range<u64>>,
    cumulative_rows: usize,
    current_range_index: usize,
    rows_processed_in_range: usize,
}

impl RangeMetricsTracker {
    fn new(ranges: Vec<Range<u64>>) -> Self {
        Self {
            ranges,
            cumulative_rows: 0,
            current_range_index: 0,
            rows_processed_in_range: 0,
        }
    }

    // Counts ranges started scanning (not necessarily finished).
    fn incremental_ranges_scanned(&mut self, num_rows: usize) -> usize {
        self.cumulative_rows += num_rows;
        let mut additional_ranges = 0;

        while self.current_range_index < self.ranges.len() {
            let current_range = &self.ranges[self.current_range_index];
            let range_size = (current_range.end - current_range.start) as usize;

            if self.cumulative_rows >= range_size {
                // We've completed this range
                if self.rows_processed_in_range == 0 {
                    // We are completing a range we never started
                    additional_ranges += 1;
                }
                self.cumulative_rows -= range_size;
                self.current_range_index += 1;
                self.rows_processed_in_range = 0;
            } else {
                // Still within the current range
                if self.rows_processed_in_range == 0 {
                    additional_ranges += 1;
                }
                self.rows_processed_in_range += num_rows;
                break;
            }
        }

        additional_ranges
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilteredReadThreadingMode {
    /// This mode allows for multi-threading to be used even if there is only a single
    /// partition.  In this mode, readahead will be added via the try_buffered method.
    ///
    /// This mode is slightly less efficient as it is unlikely the decode will happen
    /// on the same thread as any downstream logic.  However, it is simple, and the reads
    /// are sequential.
    ///
    /// The number of threads is specified by the parameter
    OnePartitionMultipleThreads(usize),

    /// This mode will use a single thread per partition.  This is more traditional for
    /// DataFusion and should give better performance for complex queries that have a
    /// lot of downstream processing.  However, you will want to make sure to create the
    /// node with enough partitions or else you will not get any parallelism.
    ///
    /// The number of partitions is specified by the parameter.
    MultiplePartitions(usize),
}

/// A fragment opened for reading. A scan reads its planned ranges either all at
/// once or, under a read memory budget, a chunk at a time.
struct OpenedFragmentRead {
    dataset: Arc<Dataset>,
    reader: FragmentReader,
    /// The planned ranges, sorted.
    ranges: Vec<Range<u64>>,
    batch_size: u32,
    batch_size_bytes: Option<u64>,
    physical_filter: Option<Arc<dyn PhysicalExpr>>,
    schemas: Arc<FragmentReadSchemas>,
    /// Physical offsets selected before coalescing reads across small holes;
    /// other rows in the ranges are dropped from each batch.
    selected_offsets: Option<Arc<RoaringBitmap>>,
    /// Whether `_rowaddr` was read only to apply `selected_offsets`.
    drop_row_addr: bool,
    fragment_id: usize,
    fragment_id_column: Option<FragmentIdColumn>,
    materialization_context: Arc<BlobMaterializationContext>,
    global_metrics: Arc<FilteredReadGlobalMetrics>,
    fragment_counted: Arc<AtomicBool>,
    range_tracker: Arc<Mutex<RangeMetricsTracker>>,
    /// Stop reading the fragment after this many rows.
    soft_limit: Option<u64>,
    /// Rows read so far, across all chunks.
    rows_read: Arc<AtomicUsize>,
}

impl OpenedFragmentRead {
    fn reached_soft_limit(&self) -> bool {
        self.soft_limit
            .is_some_and(|limit| self.rows_read.load(Ordering::Relaxed) >= limit as usize)
    }

    async fn plan_chunks(&self, chunk_size: &ChunkSize) -> Result<Vec<ReadChunk>> {
        read_budget::plan_chunks(&self.reader, &self.ranges, self.batch_size, chunk_size).await
    }

    async fn read_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        chunk_budget: Option<Arc<ChunkBudget>>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        let dataset = self.dataset.clone();
        let global_metrics = self.global_metrics.clone();
        let fragment_counted = self.fragment_counted.clone();
        let range_tracker = self.range_tracker.clone();
        let materialize_blob_v2_binary = self.schemas.materialize_blob_v2_binary;
        let output_read_schema = self.schemas.output_read_schema.clone();
        let materialization_context = self.materialization_context.clone();
        let physical_filter = self.physical_filter.clone();
        let output_schema = self.schemas.output_schema.clone();
        let batch_size_bytes = self.batch_size_bytes;
        let selected_offsets = self.selected_offsets.clone();
        let drop_row_addr = self.drop_row_addr;
        let fragment_id = self.fragment_id;
        let fragment_id_column = self.fragment_id_column.clone();
        let chunk_budget_for_output = chunk_budget.clone();
        let payload_reader = chunk_budget.as_ref().map(|chunk| chunk.payload_reader());
        // A chunk records its requests so its reservation covers what it loads.
        let chunk_reader = chunk_budget
            .as_ref()
            .map(|chunk| self.reader.with_io_stats(chunk.clone()));
        let fragment_stream = chunk_reader
            .as_ref()
            .unwrap_or(&self.reader)
            .read_ranges(ranges.into(), self.batch_size)
            .await?
            .map(move |batch_fut: ReadBatchFut| {
                let global_metrics = global_metrics.clone();
                let fragment_counted = fragment_counted.clone();
                let range_tracker = range_tracker.clone();
                let decoded_budget = chunk_budget.clone();
                let batch_fut = batch_fut
                    .inspect_ok(move |batch| {
                        if let Some(chunk_budget) = &decoded_budget {
                            chunk_budget.observe_decoded(batch);
                        }
                        let num_rows = batch.num_rows();
                        global_metrics.rows_scanned.add(num_rows);
                        if !fragment_counted.swap(true, Ordering::Relaxed) {
                            global_metrics.fragments_scanned.add(1);
                        }
                        // Note: this is an approximation. Batches may come in out-of-order,
                        // in which case this might be inaccurate.
                        if let Ok(mut range_tracker) = range_tracker.lock() {
                            let additional_ranges =
                                range_tracker.incremental_ranges_scanned(num_rows);
                            global_metrics.ranges_scanned.add(additional_ranges);
                        }
                    })
                    .boxed();
                let batch_fut = if let Some(selected) = selected_offsets.clone() {
                    batch_fut
                        .and_then(move |batch| async move {
                            let addresses = batch[ROW_ADDR].as_primitive::<UInt64Type>();
                            let mask = FilteredReadStream::vector_offset_mask(addresses, &selected);
                            let filtered =
                                arrow_select::filter::filter_record_batch(&batch, &mask)?;
                            if drop_row_addr {
                                Ok(filtered.drop_column(ROW_ADDR)?)
                            } else {
                                Ok(filtered)
                            }
                        })
                        .boxed()
                } else {
                    batch_fut
                };
                if materialize_blob_v2_binary {
                    let dataset = dataset.clone();
                    let output_read_schema = output_read_schema.clone();
                    let materialization_context = materialization_context.clone();
                    let admission = materialization_context
                        .admission(payload_reader.as_ref().map(BudgetReader::admission));
                    let chunk_budget = chunk_budget.clone();
                    batch_fut
                        .and_then(move |batch| async move {
                            // The descriptors are charged as output; the
                            // payloads are admitted before they are read.
                            let descriptors = chunk_budget.map(|chunk_budget| {
                                chunk_budget.charge_output(batch.get_array_memory_size() as u64)
                            });
                            let materialized =
                                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                                    &dataset,
                                    output_read_schema.as_ref(),
                                    batch,
                                    &materialization_context,
                                    admission,
                                )
                                .await?;
                            Ok(match descriptors {
                                Some(descriptors) => {
                                    materialized.with_reservation(Arc::new(descriptors))
                                }
                                None => materialized,
                            })
                        })
                        .boxed()
                } else {
                    batch_fut.map_ok(MaterializedBlobBatch::unreserved).boxed()
                }
            })
            .zip(futures::stream::repeat((
                physical_filter.clone(),
                output_schema.clone(),
            )))
            .map(|(batch_fut, args)| {
                FilteredReadStream::wrap_with_filter(batch_fut, args.0, args.1)
            })
            .map(move |batch_fut_result| {
                let batch_fut = batch_fut_result?;
                let chunk_budget = chunk_budget_for_output.clone();
                let fragment_id_column = fragment_id_column.clone();
                Ok(batch_fut
                    .and_then(move |mut batch| async move {
                        if let Some(column) = fragment_id_column {
                            let tagged = column.add_to_batch(batch.batch(), fragment_id)?;
                            batch = batch.with_batch(tagged);
                        }
                        // Blob batches were charged before materialization.
                        let batch = match chunk_budget.filter(|_| !materialize_blob_v2_binary) {
                            Some(chunk_budget) => {
                                let bytes = batch.batch().get_array_memory_size() as u64;
                                batch.with_reservation(Arc::new(chunk_budget.charge_output(bytes)))
                            }
                            None => batch,
                        };
                        if let Some(budget) = batch_size_bytes {
                            batch.split_by_bytes((budget * 2) as usize)
                        } else {
                            Ok(vec![batch])
                        }
                    })
                    .boxed())
            });

        let result = if let Some(limit) = self.soft_limit {
            FilteredReadStream::apply_soft_limit(fragment_stream, limit, self.rows_read.clone())
                .boxed()
        } else {
            fragment_stream.boxed()
        };
        Ok(result)
    }
}

/// The I/O buffer of a read: the explicit option, else none under a
/// session read memory limit, else the env override; `None` means max
/// bandwidth. The limit's admissions already count the bytes a read has
/// in flight, so a per-scan buffer would only hold back read-ahead the
/// limit allows.
pub(crate) fn io_buffer_size(dataset: &Dataset, options: &FilteredReadOptions) -> Option<u64> {
    options.io_buffer_size_bytes.or_else(|| {
        if dataset.session.read_budget().is_some() {
            Some(0)
        } else {
            get_default_io_buffer_size_override()
        }
    })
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
struct FilteredReadStream {
    /// The schema of the output of the scan
    output_schema: SchemaRef,
    /// The stream of filtered rows, expressed as a stream of tasks (batch futures)
    ///
    /// This stream can be shared by multiple partitions
    task_stream: Arc<AsyncMutex<BoxStream<'static, Result<MaterializedReadBatchesFut>>>>,
    /// Under a read memory budget with multiple partitions, the partitions
    /// take chunks from here instead and `task_stream` is empty.
    budgeted_chunks: Option<SharedChunks>,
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
    /// Fragments planned non-empty, and their total planned rows; the output
    /// side uses these to detect take-shaped plans (batch size resolves at
    /// execute time, so the detection lives there too)
    touched_fragments: usize,
    planned_rows: u64,
    /// The dataset's primary store, whose labels the scan's `metrics` counters carry
    object_store: Arc<ObjectStore>,
}

/// Below this many fragments there are too few handoffs to be worth
/// consolidating
const CONSOLIDATE_MIN_FRAGMENTS: usize = 8;

/// Above this per-fragment average, batches are big enough to amortize
/// their handoff
const CONSOLIDATE_MAX_AVG_PLANNED_ROWS_PER_FRAGMENT: u64 = 1024;

/// Pump a take-shaped read on a spawned task, handing the consumer
/// consolidated batches. Inline polling would otherwise execute the
/// per-batch pipeline work on the consumer, which serializes concurrent
/// small reads.
fn consolidated_stream(
    inner: SendableRecordBatchStream,
    target: usize,
) -> SendableRecordBatchStream {
    let mut builder = RecordBatchReceiverStream::builder(inner.schema(), 4);
    let tx = builder.tx();
    builder.spawn(async move {
        let mut stream = coalesce_batches(inner, target).boxed();
        while let Some(item) = stream.next().await {
            if tx.send(item).await.is_err() {
                // Receiver dropped: the query was cancelled
                break;
            }
        }
        Ok(())
    });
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
fn indexed_fragment_window<'a>(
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
    /// Create a new FilteredReadStream from a pre-computed internal plan.
    /// Fragment handles are constructed I/O-free from the manifest
    /// descriptors, only for the fragments the plan selects. A `None`
    /// scheduler is created here; the row-stream path injects its per-query
    /// shared one and a per-batch priority offset. Fails if a filter in the
    /// plan cannot be planned.
    #[instrument(name = "init_filtered_read_stream", skip_all)]
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        dataset: Arc<Dataset>,
        options: FilteredReadOptions,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        plan: FilteredReadInternalPlan,
        scan_scheduler: Option<Arc<ScanScheduler>>,
        base_schedulers: Option<BaseSchedulers>,
        priority_offset: Option<u32>,
        indexed_scan: bool,
        materialization_context: Arc<BlobMaterializationContext>,
        materialize_blob_v2_binary: bool,
        scan_budget: Option<ScanBudget>,
    ) -> Result<Self> {
        let scan_scheduler =
            scan_scheduler.unwrap_or_else(|| Self::make_scan_scheduler(&dataset, &options));
        let base_schedulers =
            base_schedulers.unwrap_or_else(|| Self::make_base_schedulers(&dataset, &options));
        let threading_mode = options.threading_mode;

        let io_parallelism = dataset.table_state.object_store.io_parallelism();
        let object_store = dataset.table_state.object_store.clone();
        let fragment_descriptors = options
            .fragments
            .clone()
            .unwrap_or_else(|| dataset.fragments().clone());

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

        let limit = scan_range_after_filter.as_ref().map(|r| r.end);
        let mut budgeted_chunks = None;
        let task_stream = match scan_budget {
            Some(scan_budget) if scan_budget.is_whole_read() => Self::budgeted_whole_read_stream(
                dataset,
                scoped_fragments,
                global_metrics.clone(),
                limit,
                materialization_context,
                fragment_readahead,
                scan_budget,
            ),
            Some(scan_budget) => {
                let chunks = Self::budgeted_chunk_stream(
                    dataset,
                    scoped_fragments,
                    global_metrics.clone(),
                    limit,
                    materialization_context,
                    fragment_readahead,
                    scan_budget.chunk_size(),
                );
                match threading_mode {
                    FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => {
                        Self::budgeted_task_stream(chunks, fragment_readahead, scan_budget)
                    }
                    FilteredReadThreadingMode::MultiplePartitions(partitions) => {
                        budgeted_chunks = Some(SharedChunks {
                            chunks: ChunkQueue::new(chunks, fragment_readahead),
                            scan_budget,
                            readahead: fragment_readahead.div_ceil(partitions.max(1)),
                        });
                        futures::stream::empty().boxed()
                    }
                }
            }
            None => {
                let global_metrics_clone = global_metrics.clone();

                let fragment_streams = futures::stream::iter(scoped_fragments)
                    .map({
                        let scan_range_after_filter = scan_range_after_filter.clone();
                        move |scoped_fragment| {
                            let metrics = global_metrics_clone.clone();
                            let limit = scan_range_after_filter.as_ref().map(|r| r.end);
                            let dataset = dataset.clone();
                            let materialization_context = materialization_context.clone();
                            SpawnedTask::spawn(
                                Self::read_fragment(
                                    dataset,
                                    scoped_fragment,
                                    metrics,
                                    limit,
                                    materialization_context,
                                )
                                .in_current_span(),
                            )
                            .map(|thread_result| thread_result.unwrap())
                        }
                    })
                    .buffered(fragment_readahead);
                fragment_streams.try_flatten().boxed()
            }
        };
        #[cfg(test)]
        let task_stream = match options.decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };

        // A batch never spans fragments, so a plan touching many fragments
        // with few rows each emits one tiny batch per fragment. Fragments
        // planned empty produce no batch and don't count. Filtered scans
        // stay dense here: their planned rows are a pre-refine upper bound.
        let (touched_fragments, planned_rows) =
            plan.rows
                .values()
                .fold((0usize, 0u64), |(fragments, rows), ranges| {
                    let fragment_rows: u64 =
                        ranges.iter().map(|range| range.end - range.start).sum();
                    if fragment_rows > 0 {
                        (fragments + 1, rows + fragment_rows)
                    } else {
                        (fragments, rows)
                    }
                });
        Ok(Self {
            output_schema,
            task_stream: Arc::new(AsyncMutex::new(task_stream)),
            budgeted_chunks,
            scan_scheduler,
            metrics: global_metrics,
            active_partitions_counter: Arc::new(AtomicUsize::new(0)),
            threading_mode,
            scan_range_after_filter,
            touched_fragments,
            planned_rows,
            object_store,
        })
    }

    /// Drain the entire read into batches (used by the row-stream path,
    /// which is the stream's only consumer and records metrics per batch)
    async fn collect_all(&self, decode_parallelism: usize) -> Result<Vec<MaterializedBlobBatch>> {
        let mut task_stream = self.task_stream.lock().await;
        (&mut *task_stream)
            .try_buffered(decode_parallelism)
            .try_concat()
            .await
    }

    async fn load_fragments_with_row_ids(
        dataset: &Arc<Dataset>,
        options: &FilteredReadOptions,
    ) -> Result<Vec<LoadedFragment>> {
        let io_parallelism = dataset.table_state.object_store.io_parallelism();
        let fragments = options.selected_fragments(dataset.as_ref());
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
                    options.with_deleted_rows,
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
    fn make_scan_scheduler(dataset: &Dataset, options: &FilteredReadOptions) -> Arc<ScanScheduler> {
        let obj_store = dataset.table_state.object_store.clone();
        let scheduler_config = match io_buffer_size(dataset, options) {
            Some(io_buffer_size_bytes) => SchedulerConfig::new(io_buffer_size_bytes),
            None => SchedulerConfig::max_bandwidth(obj_store.as_ref()),
        };
        ScanScheduler::new(obj_store, scheduler_config)
    }

    /// Create the per-base scheduler cache for a read, sized like the scan
    /// scheduler
    fn make_base_schedulers(dataset: &Dataset, options: &FilteredReadOptions) -> BaseSchedulers {
        match io_buffer_size(dataset, options) {
            Some(io_buffer_size_bytes) => BaseSchedulers::new(io_buffer_size_bytes),
            None => BaseSchedulers::max_bandwidth(),
        }
    }

    async fn load_fragment(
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
    fn plan_scan(
        fragments: Vec<LoadedFragment>,
        evaluated_index: &Option<Arc<EvaluatedIndex>>,
        options: &FilteredReadOptions,
    ) -> Result<FilteredReadInternalPlan> {
        // For pushing down scan_range_after_filter.
        //
        // This is only valid when there is no refine filter left to evaluate.  An exact scalar
        // index result is exact for the indexed predicate, but not for the full predicate if a
        // refine filter can still reject rows.
        let can_push_down_scan_range_after_filter = options.refine_filter.is_none();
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
        for LoadedFragment {
            fragment,
            num_logical_rows,
            num_physical_rows,
            deletion_vector,
            ..
        } in fragments.iter()
        {
            if let Some(range_before_filter) = &options.scan_range_before_filter
                && range_offset >= range_before_filter.end
            {
                break;
            }

            let mut to_read: Vec<Range<u64>> =
                Self::full_frag_range(*num_physical_rows, deletion_vector);

            if let Some(rows) = &options.physical_row_addr_prefilter {
                let fragment_id = fragment.id() as u32;
                let Some(selection) = rows.get(&fragment_id) else {
                    continue;
                };
                if let RowAddrSelection::Partial(bitmap) = selection {
                    let requested = bitmap_to_ranges(bitmap);
                    to_read = Self::intersect_ranges(&to_read, &requested);
                    if to_read.is_empty() {
                        continue;
                    }
                }
            }

            if let Some(range_before_filter) = &options.scan_range_before_filter {
                let range_start = range_offset;
                let range_end = if options.with_deleted_rows {
                    range_offset += *num_physical_rows;
                    range_start + *num_physical_rows
                } else {
                    range_offset += *num_logical_rows;
                    range_start + *num_logical_rows
                };
                to_read = Self::trim_ranges(to_read, range_start..range_end, range_before_filter);
                if to_read.is_empty() {
                    continue;
                }
            }

            // Apply index and apply scan range after filter if applicable
            Self::apply_index_to_fragment(
                evaluated_index,
                fragment,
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
        for fragment in fragments.iter() {
            let fragment_id = fragment.fragment.id() as u32;
            if let Some(to_read) = fragments_to_read.get(&fragment_id) {
                if !to_read.is_empty() {
                    // Resolve filter for this fragment
                    let filter = if let Some(evaluated_index) = evaluated_index {
                        if evaluated_index.applicable_fragments.contains(fragment_id) {
                            let r = &evaluated_index.index_result;
                            // `Exact` results don't need a recheck. `AtLeast`
                            // results can also skip recheck when the
                            // skip/take pushdown is in play (we only read the
                            // guaranteed-match ranges in that case).
                            let can_skip_recheck = r.is_exact()
                                || (r.is_at_least() && scan_planned_with_limit_pushed_down);
                            if can_skip_recheck {
                                refine_filter.clone()
                            } else {
                                full_filter.clone()
                            }
                        } else {
                            full_filter.clone()
                        }
                    } else {
                        full_filter.clone()
                    };

                    if let Some(f) = filter {
                        filters.insert(fragment_id, f);
                    }

                    log::trace!(
                        "Planning {} ranges ({} rows) from fragment {} with filter: {:?}",
                        to_read.len(),
                        to_read.iter().map(|r| r.end - r.start).sum::<u64>(),
                        fragment_id,
                        filters.get(&fragment_id)
                    );
                } else {
                    log::trace!(
                        "Skipping fragment {} because it was outside the scan range",
                        fragment_id
                    );
                }
            }
        }

        // If scan_range_after_filter was pushed down, don't include it in the plan
        let scan_range_after_filter = if scan_planned_with_limit_pushed_down {
            None
        } else {
            options.scan_range_after_filter.clone()
        };

        Ok(FilteredReadInternalPlan {
            rows: fragments_to_read,
            filters,
            scan_range_after_filter,
        })
    }

    /// Handles are constructed here, I/O-free, only for the fragments the
    /// plan selects; priority is the fragment's position in the candidate
    /// list so a sparse plan keeps the original I/O order. Each distinct
    /// filter is planned once here and shared by the fragments that use it;
    /// fails if a filter cannot be planned.
    fn plan_to_scoped_fragments(
        plan: &FilteredReadInternalPlan,
        fragments: &[Fragment],
        dataset: &Arc<Dataset>,
        options: &FilteredReadOptions,
        scan_scheduler: Arc<ScanScheduler>,
        base_schedulers: BaseSchedulers,
        materialize_blob_v2_binary: bool,
    ) -> Result<Vec<ScopedFragmentRead>> {
        let default_batch_size = options.batch_size.unwrap_or_else(|| {
            get_default_batch_size().unwrap_or_else(|| {
                std::cmp::max(
                    dataset.table_state.object_store.as_ref().block_size() / 4,
                    BATCH_SIZE_FALLBACK,
                )
            }) as u32
        });
        let projection = Arc::new(options.projection.clone());
        let block_bytes = dataset.table_state.object_store.block_size();
        let vector_row_bytes = options.vector_row_bytes();
        let mut scoped_fragments = Vec::new();
        let table = Arc::new(dataset.table_view().to_table());
        // Read projection and physical filter for each distinct filter, keyed by
        // `Arc` identity since fragments share their filter's `Arc`
        let mut planned_filters: HashMap<*const Expr, (Arc<Projection>, Arc<dyn PhysicalExpr>)> =
            HashMap::new();
        // Keyed by `Arc` identity like `planned_filters`; `projection` and
        // `planned_filters` keep every key alive for the loop
        let mut read_schemas: HashMap<*const Projection, Arc<FragmentReadSchemas>> = HashMap::new();
        let output_schema = scan_output_schema(&options.projection, materialize_blob_v2_binary);

        for (priority, fragment) in fragments.iter().enumerate() {
            let fragment_id = fragment.id as u32;

            // Check if this fragment is in the plan
            if let Some(ranges) = plan.rows.get(&fragment_id) {
                if ranges.is_empty() {
                    continue;
                }

                let (read_projection, physical_filter) = match plan.filters.get(&fragment_id) {
                    None => (projection.clone(), None),
                    Some(filter) => {
                        let (read_projection, physical_filter) =
                            match planned_filters.entry(Arc::as_ptr(filter)) {
                                Entry::Occupied(planned) => planned.into_mut(),
                                Entry::Vacant(entry) => {
                                    let (read_projection, physical_filter) =
                                        options.plan_filter(filter)?;
                                    entry.insert((Arc::new(read_projection), physical_filter))
                                }
                            };
                        (read_projection.clone(), Some(physical_filter.clone()))
                    }
                };

                let mut ranges = ranges.clone();
                // A full predicate with no per-fragment recheck means the
                // planned offsets already satisfy it. Uncovered fragments
                // still evaluate the full predicate on their ordinary read.
                let selected_offsets = if physical_filter.is_none() && ranges.len() > 1 {
                    vector_row_bytes.and_then(|row_bytes| {
                        Self::coalesce_vector_ranges(
                            &mut ranges,
                            (block_bytes / row_bytes) as u64,
                            (64 * 1024 / row_bytes) as u64,
                            fragment.physical_rows,
                        )
                    })
                } else {
                    None
                };

                let schemas = read_schemas
                    .entry(Arc::as_ptr(&read_projection))
                    .or_insert_with(|| {
                        Arc::new(FragmentReadSchemas::new(
                            dataset,
                            &read_projection,
                            output_schema.clone(),
                            materialize_blob_v2_binary,
                        ))
                    })
                    .clone();

                scoped_fragments.push(ScopedFragmentRead {
                    fragment: Arc::new(FileFragment::from_table(
                        dataset.clone(),
                        table.clone(),
                        fragment.clone(),
                    )),
                    ranges,
                    selected_offsets,
                    read_projection,
                    schemas,
                    with_deleted_rows: options.with_deleted_rows,
                    fragment_id_column: options.fragment_id_column.clone(),
                    batch_size: default_batch_size,
                    file_reader_options: options.file_reader_options.clone(),
                    physical_filter,
                    priority: priority as u32,
                    scan_scheduler: scan_scheduler.clone(),
                    base_schedulers: base_schedulers.clone(),
                });
            }
        }

        Ok(scoped_fragments)
    }

    /// Merge nearby ranges, or stream across the hits when every sequential
    /// read window in this fragment contains a hit. The selection is exact
    /// even when the physical read spans gaps or deleted offsets.
    fn coalesce_vector_ranges(
        ranges: &mut Vec<Range<u64>>,
        block_rows: u64,
        sequential_window_rows: u64,
        physical_rows: Option<usize>,
    ) -> Option<Arc<RoaringBitmap>> {
        if block_rows == 0 {
            return None;
        }
        ranges.retain(|range| !range.is_empty());
        ranges.sort_unstable_by_key(|range| range.start);
        // A dispersed selection can put a small read in every 64 KiB of vector
        // data. At that point streaming between the outer hits avoids a request
        // per run. Fragments with untouched windows keep their sparse reads.
        let stream = sequential_window_rows > block_rows
            && physical_rows.is_some_and(|rows| {
                ranges
                    .first()
                    .is_some_and(|first| first.start < sequential_window_rows)
                    && ranges.last().is_some_and(|last| {
                        last.end.div_ceil(sequential_window_rows)
                            == (rows as u64).div_ceil(sequential_window_rows)
                    })
                    && ranges.windows(2).all(|w| {
                        w[1].start / sequential_window_rows
                            <= (w[0].end - 1) / sequential_window_rows + 1
                    })
            });
        let close =
            |end: u64, start: u64| stream || start / block_rows <= (end - 1) / block_rows + 2;
        if !ranges.windows(2).any(|w| close(w[0].end, w[1].start)) {
            return None;
        }
        let mut selected = RoaringBitmap::new();
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for range in ranges.drain(..) {
            // Inclusive upper bound also admits the last u32 physical offset.
            selected.insert_range(range.start as u32..=(range.end - 1) as u32);
            if let Some(last) = merged.last_mut()
                && close(last.end, range.start)
            {
                last.end = last.end.max(range.end);
            } else {
                merged.push(range);
            }
        }
        *ranges = merged;
        Some(Arc::new(selected))
    }

    /// Enumerate matching offsets directly in a contiguous physical batch.
    fn vector_offset_mask(
        addresses: &arrow_array::UInt64Array,
        selected: &RoaringBitmap,
    ) -> BooleanArray {
        let values = addresses.values();
        if let (Some(&first), Some(&last)) = (values.first(), values.last())
            && addresses.null_count() == 0
            && first >> 32 == last >> 32
            && last.checked_sub(first) == Some((values.len() - 1) as u64)
            && values.windows(2).all(|w| w[0].checked_add(1) == Some(w[1]))
        {
            let mut mask = BooleanBufferBuilder::new(values.len());
            mask.append_n(values.len(), false);
            for offset in selected.range(first as u32..=last as u32) {
                mask.set_bit((offset - first as u32) as usize, true);
            }
            return BooleanArray::new(mask.finish(), None);
        }
        BooleanArray::from_iter(
            addresses
                .iter()
                .map(|addr| addr.map(|a| selected.contains(a as u32))),
        )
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
    fn trim_ranges_by_offset(physical_ranges: &mut Vec<Range<u64>>, to_skip: u64, to_take: u64) {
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
    fn intersect_ranges(ranges1: &[Range<u64>], ranges2: &[Range<u64>]) -> Vec<Range<u64>> {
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
    fn intersect_index_ranges(
        to_read: &[Range<u64>],
        fragment_id: u32,
        index_mask: &RowAddrMask,
    ) -> Vec<Range<u64>> {
        if let Some(allow_list) = index_mask.allow_list() {
            match allow_list.get(&fragment_id) {
                None => Vec::new(),
                Some(RowAddrSelection::Full) => to_read.to_vec(),
                Some(RowAddrSelection::Partial(bitmap)) => {
                    Self::intersect_ranges(to_read, &bitmap_to_ranges(bitmap))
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
                    Self::subtract_ranges(to_read, &bitmap_to_ranges(bitmap))
                }
            }
        }
    }

    /// Subtract `holes` from `ranges`. Both must be sorted, non-overlapping ranges.
    fn subtract_ranges(ranges: &[Range<u64>], holes: &[Range<u64>]) -> Vec<Range<u64>> {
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
    fn full_frag_range(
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
    fn trim_ranges(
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
    fn get_stream(
        &self,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
    ) -> SendableRecordBatchStream {
        self.active_partitions_counter
            .fetch_add(1, Ordering::Relaxed);

        // Each partition needs these to record incremental metrics.
        let global_metrics = self.metrics.clone();
        let scan_scheduler = self.scan_scheduler.clone();

        let partition_metrics = Arc::new(FilteredReadPartitionMetrics::new(
            metrics,
            partition,
            &self.object_store,
        ));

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
                    Self::apply_hard_range(base_batch_stream, range.clone()).boxed()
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
                let task_stream = match &self.budgeted_chunks {
                    Some(shared) => Arc::new(AsyncMutex::new(Self::partition_task_stream(shared))),
                    None => self.task_stream.clone(),
                };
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

    /// Opens the fragments and splits each one's ranges into chunks of about
    /// `chunk_size` of memory.
    #[allow(clippy::too_many_arguments)]
    fn budgeted_chunk_stream(
        dataset: Arc<Dataset>,
        scoped_fragments: Vec<ScopedFragmentRead>,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        fragment_soft_limit: Option<u64>,
        materialization_context: Arc<BlobMaterializationContext>,
        readahead: usize,
        chunk_size: ChunkSize,
    ) -> FragmentChunkStream {
        futures::stream::iter(scoped_fragments)
            .map(move |scoped_fragment| {
                let chunk_size = chunk_size.clone();
                let open = Self::open_fragment(
                    dataset.clone(),
                    scoped_fragment,
                    global_metrics.clone(),
                    fragment_soft_limit,
                    materialization_context.clone(),
                );
                SpawnedTask::spawn(
                    async move {
                        let fragment = open.await?;
                        let chunks = fragment.plan_chunks(&chunk_size).await?;
                        Ok::<_, Error>(futures::stream::iter(
                            chunks
                                .into_iter()
                                .map(move |chunk| Ok((fragment.clone(), chunk))),
                        ))
                    }
                    .in_current_span(),
                )
                .map(|thread_result| thread_result.unwrap())
            })
            .buffered(readahead)
            .try_flatten()
            .boxed()
    }

    /// Reads a chunk once the budget admits it, in its own task so chunks are
    /// set up in parallel.
    fn read_budgeted_chunk(
        admission: ChunkAdmission,
        chunk: Result<FragmentChunk>,
    ) -> impl Future<Output = Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>>> {
        let read = async move {
            let (fragment, chunk) = chunk?;
            if fragment.reached_soft_limit() {
                return Ok::<_, Error>(futures::stream::empty().boxed());
            }
            let chunk_budget = admission.reserve(chunk.rows(), chunk.estimate).await;
            fragment.read_ranges(chunk.ranges, Some(chunk_budget)).await
        };
        SpawnedTask::spawn(read.in_current_span()).map(|thread_result| thread_result.unwrap())
    }

    /// Reads the chunks with up to `readahead` of them admitted ahead, taking
    /// admissions in the order the scan consumes the chunks.
    fn budgeted_task_stream(
        chunks: FragmentChunkStream,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        chunks
            .map(move |chunk| Self::read_budgeted_chunk(scan_budget.admission(), chunk))
            .buffered(readahead)
            .try_flatten()
            .boxed()
    }

    /// One partition's tasks from the shared chunks, admitted with its own
    /// reader since partitions are consumed independently.
    fn partition_task_stream(
        shared: &SharedChunks,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let scan_budget = shared.scan_budget.sibling();
        futures::stream::unfold(shared.chunks.clone(), ChunkQueue::pop)
            .map(move |chunk| Self::read_budgeted_chunk(scan_budget.admission(), chunk))
            .buffered(shared.readahead.max(1))
            .try_flatten()
            .boxed()
    }

    /// Reads the fragments under one reservation for the whole read, taken
    /// before any of their pages are requested.
    #[allow(clippy::too_many_arguments)]
    fn budgeted_whole_read_stream(
        dataset: Arc<Dataset>,
        scoped_fragments: Vec<ScopedFragmentRead>,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        fragment_soft_limit: Option<u64>,
        materialization_context: Arc<BlobMaterializationContext>,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let admission = scan_budget.admission();
        futures::stream::once(async move {
            let fragments: Vec<Arc<OpenedFragmentRead>> = futures::stream::iter(scoped_fragments)
                .map(|scoped_fragment| {
                    Self::open_fragment(
                        dataset.clone(),
                        scoped_fragment,
                        global_metrics.clone(),
                        fragment_soft_limit,
                        materialization_context.clone(),
                    )
                })
                .buffered(readahead)
                .try_collect()
                .await?;
            let (mut rows, mut estimate) = (0, ReadEstimate::default());
            for fragment in &fragments {
                rows += fragment.ranges.iter().map(|r| r.end - r.start).sum::<u64>();
                estimate = estimate
                    + fragment
                        .reader
                        .estimate_read(fragment.ranges.clone().into())
                        .await?;
            }
            let chunk_budget = admission.reserve(rows, estimate).await;
            let reads = futures::future::try_join_all(fragments.iter().map(|fragment| {
                fragment.read_ranges(fragment.ranges.clone(), Some(chunk_budget.clone()))
            }))
            .await?;
            Ok::<_, Error>(futures::stream::iter(reads).flatten())
        })
        .try_flatten()
        .boxed()
    }

    // Reads a single fragment into a stream of batch tasks
    #[instrument(name = "read_fragment", level = "debug", skip_all)]
    async fn read_fragment(
        dataset: Arc<Dataset>,
        fragment_read_task: ScopedFragmentRead,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        fragment_soft_limit: Option<u64>,
        materialization_context: Arc<BlobMaterializationContext>,
    ) -> Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>> {
        let fragment = Self::open_fragment(
            dataset,
            fragment_read_task,
            global_metrics,
            fragment_soft_limit,
            materialization_context,
        )
        .await?;
        let ranges = fragment.ranges.clone();
        fragment.read_ranges(ranges, None).await
    }

    #[instrument(name = "open_fragment", level = "debug", skip_all)]
    async fn open_fragment(
        dataset: Arc<Dataset>,
        mut fragment_read_task: ScopedFragmentRead,
        global_metrics: Arc<FilteredReadGlobalMetrics>,
        fragment_soft_limit: Option<u64>,
        materialization_context: Arc<BlobMaterializationContext>,
    ) -> Result<Arc<OpenedFragmentRead>> {
        let batch_size_bytes = fragment_read_task
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let schemas = fragment_read_task.schemas.clone();
        let selected_offsets = fragment_read_task.selected_offsets.take();
        let drop_row_addr =
            !fragment_read_task.read_projection.with_row_addr && !schemas.has_blob_v2_binary;
        let mut frag_read_config = fragment_read_task.frag_read_config();
        if selected_offsets.is_some() {
            frag_read_config = frag_read_config.with_row_address(true);
        }
        let mut reader = fragment_read_task
            .fragment
            .open_with_open_cache(
                schemas.read_schema.as_ref(),
                frag_read_config,
                &schemas.open_cache,
            )
            .await?;

        if fragment_read_task.with_deleted_rows {
            reader.with_make_deletions_null();
        }

        // The reader expects sorted ranges and it may be possible to get non-sorted ranges if
        // the row ids are not contiguous
        fragment_read_task.ranges.sort_by_key(|r| r.start);

        Ok(Arc::new(OpenedFragmentRead {
            dataset,
            reader,
            range_tracker: Arc::new(Mutex::new(RangeMetricsTracker::new(
                fragment_read_task.ranges.clone(),
            ))),
            ranges: fragment_read_task.ranges,
            batch_size: fragment_read_task.batch_size,
            batch_size_bytes,
            physical_filter: fragment_read_task.physical_filter,
            schemas,
            selected_offsets,
            drop_row_addr,
            fragment_id: fragment_read_task.fragment.id(),
            fragment_id_column: fragment_read_task.fragment_id_column,
            materialization_context,
            global_metrics,
            // We are going to count the fragment as scanned on the first batch we
            // read. This might miss empty fragments, but we assume that wouldn't be
            // used in the scan anyways.
            fragment_counted: Arc::new(AtomicBool::new(false)),
            soft_limit: fragment_soft_limit,
            rows_read: Arc::new(AtomicUsize::new(0)),
        }))
    }

    fn wrap_with_filter(
        batch_fut: MaterializedReadBatchFut,
        filter: Option<Arc<dyn PhysicalExpr>>,
        output_schema: SchemaRef,
    ) -> Result<MaterializedReadBatchFut> {
        if let Some(filter) = filter {
            Ok(batch_fut
                .map(move |batch| {
                    let batch = batch?;
                    let filtered =
                        datafusion_physical_plan::filter::batch_filter(batch.batch(), &filter)
                            .map_err(|e| {
                                Error::execution(format!(
                                    "Error applying filter expression to batch: {e}"
                                ))
                            })?;
                    // Drop any fields loaded purely for the purpose of applying the filter
                    Ok(batch.with_batch(filtered.project_by_schema(output_schema.as_ref())?))
                })
                .boxed())
        } else {
            Ok(batch_fut)
        }
    }

    fn apply_soft_limit<S>(
        stream: S,
        limit: u64,
        rows_read: Arc<AtomicUsize>,
    ) -> impl Stream<Item = Result<MaterializedReadBatchesFut>>
    where
        S: Stream<Item = Result<MaterializedReadBatchesFut>>,
    {
        stream
            .take_while({
                let rows_read = rows_read.clone();
                move |_| future::ready(rows_read.load(Ordering::Relaxed) < limit as usize)
            })
            .map(move |batch_fut_result| {
                let rows_read = rows_read.clone();
                batch_fut_result.map(move |batch_fut| {
                    batch_fut
                        .map(move |batch_result| {
                            batch_result.inspect(|batches| {
                                let batch_rows =
                                    batches.iter().map(|b| b.batch().num_rows()).sum::<usize>();
                                rows_read.fetch_add(batch_rows, Ordering::Relaxed);
                            })
                        })
                        .boxed()
                })
            })
    }

    fn apply_hard_range<S>(stream: S, range: Range<u64>) -> impl Stream<Item = Result<RecordBatch>>
    where
        S: Stream<Item = Result<RecordBatch>>,
    {
        let start = range.start as usize;
        let end = range.end as usize;
        let rows_seen = Arc::new(AtomicUsize::new(0));
        let rows_seen_clone = rows_seen.clone();

        stream
            .take_while(move |_| {
                let rows_seen = rows_seen.load(Ordering::Relaxed);
                future::ready(rows_seen <= end)
            })
            .try_filter_map(move |batch| {
                if batch.num_rows() == 0 {
                    return future::ready(Ok(None));
                }

                let batch_rows = batch.num_rows();
                let current_position = rows_seen_clone.fetch_add(batch_rows, Ordering::Relaxed);
                let batch_end = current_position + batch_rows;

                if batch_end <= start || current_position >= end {
                    return future::ready(Ok(None));
                }

                let skip = start.saturating_sub(current_position);
                let end_pos = (end - current_position).min(batch_rows);
                let take = end_pos.saturating_sub(skip);

                if take == 0 {
                    return future::ready(Ok(None));
                }

                let result = if skip == 0 && take == batch_rows {
                    batch
                } else {
                    batch.slice(skip, take)
                };
                future::ready(Ok(Some(result)))
            })
    }
}

/// Columns a filter needs read, with a column that appears only as the operand
/// of `IS NULL` / `IS NOT NULL` replaced by its narrowest fixed-width leaf.
///
/// A nested column's validity is carried by every leaf under it, so the check
/// is answered from one narrow leaf instead of the whole column. A column with
/// no such leaf (a bare `large_binary`, a blob) is read whole.
pub(crate) fn filter_read_columns(filter: &Expr, projection: &Projection) -> Vec<String> {
    let null_checked = null_check_only_columns(filter);
    let schema = projection.base_schema();
    Planner::column_names_in_expr(filter)
        .into_iter()
        .map(|column| {
            if !null_checked.contains(&column) {
                return column;
            }
            schema
                .resolve(&column)
                .and_then(|fields| validity_leaf(fields.last()?))
                .map(|leaf| format!("{column}.{leaf}"))
                .unwrap_or(column)
        })
        .collect()
}

/// Columns referenced only as the direct operand of a null check.
fn null_check_only_columns(filter: &Expr) -> HashSet<String> {
    let mut null_checked = HashSet::new();
    let mut other = HashSet::new();
    filter
        .apply(|expr| {
            match expr {
                Expr::IsNull(inner) | Expr::IsNotNull(inner) => {
                    if let Expr::Column(column) = inner.as_ref() {
                        null_checked.insert(column.name.clone());
                        return Ok(TreeNodeRecursion::Jump);
                    }
                }
                Expr::Column(column) => {
                    other.insert(column.name.clone());
                }
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .expect("infallible visitor");
    null_checked.difference(&other).cloned().collect()
}

/// Path, relative to `field`, of its narrowest fixed-width leaf, preferring
/// leaves under fewer list levels. `None` when `field` is a leaf, is stored as
/// one physical column (blob, packed struct, map), or has no such leaf.
fn validity_leaf(field: &Field) -> Option<String> {
    field
        .validity_leaf_path()
        .map(|path| format_field_path_minimal(&path))
}

/// Top-level names of the projected fields, listing a partially projected
/// nested field by the paths of its projected leaves.
fn projected_column_names(projection: &Projection) -> Vec<String> {
    fn leaf_count(field: &Field) -> usize {
        if field.children.is_empty() {
            1
        } else {
            field.children.iter().map(leaf_count).sum()
        }
    }
    fn leaf_paths<'a>(field: &'a Field, prefix: &mut Vec<&'a str>, names: &mut Vec<String>) {
        prefix.push(&field.name);
        if field.children.is_empty() {
            names.push(format_field_path_minimal(prefix));
        } else {
            for child in &field.children {
                leaf_paths(child, prefix, names);
            }
        }
        prefix.pop();
    }
    let base = projection.base_schema();
    let mut names = Vec::new();
    for field in &projection.to_bare_schema().fields {
        let whole = field.is_blob()
            || base
                .field_by_id(field.id)
                .is_none_or(|base_field| leaf_count(base_field) == leaf_count(field));
        if whole {
            names.push(field.name.clone());
        } else {
            leaf_paths(field, &mut Vec::new(), &mut names);
        }
    }
    names
}

/// Options for a filtered read.
#[derive(Debug, Clone)]
pub struct FilteredReadOptions {
    /// A terminal ranked page may attach columns in storage or completion order.
    pub(crate) unordered_row_stream: bool,
    /// Upper bound on already selected, reorderable search hits, when known.
    pub(crate) selected_page_rows: Option<usize>,
    #[cfg(test)]
    decode_probe: Option<Arc<row_stream::DecodeProbe>>,
    /// The range of rows to read before applying the filter.
    pub scan_range_before_filter: Option<Range<u64>>,
    /// The range of rows to read after applying the filter.
    pub scan_range_after_filter: Option<Range<u64>>,
    /// Include deleted rows in the scan; they are returned with a null row id
    pub with_deleted_rows: bool,
    pub(crate) fragment_id_column: Option<FragmentIdColumn>,
    /// The maximum number of rows per batch
    pub batch_size: Option<u32>,
    /// File reader options to use when reading data files.
    pub file_reader_options: Option<FileReaderOptions>,
    /// Controls how many fragments to read ahead
    pub fragment_readahead: Option<usize>,
    /// The fragments to read
    pub fragments: Option<Arc<Vec<Fragment>>>,
    /// Physical `(fragment_id, row_offset)` allow-list applied before filters.
    pub(crate) physical_row_addr_prefilter: Option<Arc<RowAddrTreeMap>>,
    /// The projection to use for the scan
    pub projection: Projection,
    /// If there is a scalar index input, and the index result we get from that input is exact,
    /// then we will only apply the refine filter to batches covered by the result.
    pub refine_filter: Option<Expr>,
    /// The filter to apply during the read.  If possible we will try and use the scalar index
    /// result to avoid applying this (and instead only apply the refine filter) but in some cases
    /// the index result does not cover all fragments or is not exact.
    pub full_filter: Option<Expr>,
    physical_filters: Vec<(Expr, Arc<dyn PhysicalExpr>)>,
    /// The threading mode to use for the scan
    pub threading_mode: FilteredReadThreadingMode,
    /// The size of the I/O buffer to use for the scan
    pub io_buffer_size_bytes: Option<u64>,
    /// Total memory budget for asynchronously materialized blob v2 batches
    pub materialization_readahead_bytes: Option<u64>,
    /// If true, skip fragments that are not covered by the scalar index result.
    pub only_indexed_fragments: bool,
    /// Row IDs whose index entries may be stale because an overlay committed after the
    /// index was built touches an indexed field. They are blocked from the index result so the
    /// index never emits them; the scanner re-evaluates just these rows against their current
    /// (overlay-merged) values on a targeted take path. Their fragments stay in the covered set,
    /// so non-stale rows keep the index. This must be a block list in the index result's
    /// identifier domain: stable row IDs on stable-ID datasets, physical addresses otherwise.
    /// `None` on the common no-overlay fast path.
    pub overlay_block: Option<RowAddrMask>,
}

impl FilteredReadOptions {
    /// Recognize fragment-scoped vector + row-id reads, including KNN residuals,
    /// using the same options available on a remote executor.
    fn vector_row_bytes(&self) -> Option<usize> {
        if self.fragments.is_none()
            || self.full_filter.is_none()
            || self.with_deleted_rows
            || !self.projection.with_row_id
        {
            return None;
        }
        let schema = self.projection.to_bare_schema();
        let [field] = schema.fields.as_slice() else {
            return None;
        };
        let data_type = field.data_type();
        if !matches!(data_type, arrow_schema::DataType::FixedSizeList(_, _)) {
            return None;
        }
        data_type.byte_width_opt().filter(|width| *width != 0)
    }

    fn fragment_window<'a>(
        &self,
        env_override: Option<usize>,
        bytes: u64,
        slots: usize,
        indexed_scan: bool,
        fragments: impl ExactSizeIterator<Item = (&'a Projection, Option<usize>)>,
    ) -> usize {
        self.fragment_readahead
            .or(env_override)
            .unwrap_or_else(|| {
                if indexed_scan && !self.with_deleted_rows {
                    indexed_fragment_window(bytes, slots, fragments)
                } else {
                    fragment_readahead_for_budget(bytes)
                }
            })
            .max(1)
    }

    /// Create a basic full scan of the dataset
    ///
    /// This will read all data, without any filters, and will read all
    /// columns (but not the row id or row address).  Deleted rows will
    /// not be included and the default batch size will be used.
    ///
    /// This is the default behavior and you can use the various builder
    /// methods on this type to modify the behavior.
    pub fn basic_full_read(dataset: &Arc<Dataset>) -> Self {
        Self::new(dataset.full_projection())
    }

    pub fn new(projection: Projection) -> Self {
        Self {
            unordered_row_stream: false,
            selected_page_rows: None,
            #[cfg(test)]
            decode_probe: None,
            scan_range_before_filter: None,
            scan_range_after_filter: None,
            with_deleted_rows: false,
            fragment_id_column: None,
            batch_size: None,
            file_reader_options: None,
            fragment_readahead: None,
            fragments: None,
            physical_row_addr_prefilter: None,
            projection,
            refine_filter: None,
            full_filter: None,
            physical_filters: Vec::new(),
            io_buffer_size_bytes: None,
            materialization_readahead_bytes: None,
            only_indexed_fragments: false,
            overlay_block: None,
            threading_mode: FilteredReadThreadingMode::OnePartitionMultipleThreads(
                get_num_compute_intensive_cpus(),
            ),
        }
    }

    fn with_fragment_id_schema(&self, schema: SchemaRef) -> SchemaRef {
        match &self.fragment_id_column {
            Some(column) => Arc::new(column.add_to_schema(&schema)),
            None => schema,
        }
    }

    /// Block the given stale overlay row addresses (see the `overlay_block` field) from the
    /// scalar index result so the index never emits them.
    pub fn with_overlay_block(mut self, block: RowAddrMask) -> Self {
        self.overlay_block = Some(block);
        self
    }

    /// Include deleted rows in the scan
    ///
    /// This is currently only supported if there is no scan_range specified
    ///
    /// The projection will be updated to always include the row id column.  The
    /// row id column will be null for all deleted rows.
    ///
    /// This function only materializes deleted rows that are masked by a deletion
    /// vector.  If the deleted row has been materialized via compaction, or if an
    /// entire fragment was deleted, it will not be read by this function.
    pub fn with_deleted_rows(mut self) -> Result<Self> {
        if self.scan_range_before_filter.is_some() || self.scan_range_after_filter.is_some() {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        self.with_deleted_rows = true;
        Ok(self)
    }

    /// Specify the range of rows to read before applying the filter.
    ///
    /// This can be used to pushdown a limit/offset when there is no filter.
    ///
    /// It's also possible to specify this when there is a filter, in order to only scan
    /// a subset of the data (and apply the filter on this subset).  For example, if the
    /// data as a column `count` that steps from 0 to 1000 and the filter is `count > 200`
    /// and the range is 100..300, then scan will read rows 100..300 and return rows 200..300
    pub fn with_scan_range_before_filter(mut self, scan_range: Range<u64>) -> Result<Self> {
        if self.physical_row_addr_prefilter.is_some() {
            return Err(Error::invalid_input(
                "scan_range_before_filter cannot be combined with physical row selection",
            ));
        }
        if self.with_deleted_rows {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        if scan_range.start > scan_range.end {
            return Err(Error::invalid_input_source(
                format!(
                    "scan range start ({}) is greater than its end ({})",
                    scan_range.start, scan_range.end
                )
                .into(),
            ));
        }
        self.scan_range_before_filter = Some(scan_range);
        Ok(self)
    }

    /// The range of rows to read after applying the filter.
    ///
    /// In many cases we are not able to push this down and the range will be applied after-the-fact.
    ///
    /// However, if there is a scalar index on the column, and that scalar index returns an exact
    /// match, then we can use this to skip reading the data entirely.
    ///
    /// We currently do not support setting this when there is more than one partition.
    pub fn with_scan_range_after_filter(mut self, scan_range: Range<u64>) -> Result<Self> {
        if self.with_deleted_rows {
            return Err(Error::invalid_input_source(
                "with_deleted_rows is not supported when there is a scan range".into(),
            ));
        }
        if scan_range.start > scan_range.end {
            return Err(Error::invalid_input_source(
                format!(
                    "scan range start ({}) is greater than its end ({})",
                    scan_range.start, scan_range.end
                )
                .into(),
            ));
        }
        self.scan_range_after_filter = Some(scan_range);
        Ok(self)
    }

    fn selected_fragments(&self, dataset: &Dataset) -> Arc<Vec<Fragment>> {
        let fragments = self
            .fragments
            .clone()
            .unwrap_or_else(|| dataset.fragments().clone());
        match &self.physical_row_addr_prefilter {
            Some(rows) => Arc::new(
                fragments
                    .iter()
                    .filter(|fragment| rows.get(&(fragment.id as u32)).is_some())
                    .cloned()
                    .collect(),
            ),
            None => fragments,
        }
    }

    /// Specify the fragments to read.
    ///
    /// Scan results will be returned in the order of the fragments given here.
    pub fn with_fragments(mut self, fragments: Arc<Vec<Fragment>>) -> Self {
        self.fragments = Some(fragments);
        self
    }

    pub(crate) fn with_physical_row_addr_prefilter(mut self, rows: Arc<RowAddrTreeMap>) -> Self {
        self.physical_row_addr_prefilter = Some(rows);
        self
    }

    /// Specify the batch size to use for the read
    ///
    /// This will be a maximum number of rows per batch.  It is possible for batches to be smaller
    /// either due to filtering or because we have reached the end of a fragment (we do not combine
    /// batches across fragments).
    ///
    /// A CoalesceBatchesExec can (and often should) be used to merge together tiny batches
    pub fn with_batch_size(mut self, batch_size: u32) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Specify the file reader options to use when reading data files.
    pub fn with_file_reader_options(mut self, file_reader_options: FileReaderOptions) -> Self {
        self.file_reader_options = Some(file_reader_options);
        self
    }

    /// Controls how many fragments to read ahead.
    ///
    /// Defaults to `LANCE_DEFAULT_FRAGMENT_READAHEAD`, then a window sized from
    /// the scan's I/O byte budget. Indexed scans can widen that window using
    /// physical row counts and the projected primitive columns.
    pub fn with_fragment_readahead(mut self, fragment_readahead: usize) -> Self {
        self.fragment_readahead = Some(fragment_readahead);
        self
    }

    /// Specify the filter plan to use for the scan.
    ///
    /// This consists of up to two filters.  The full filter is the filter that needs to be satisfied
    /// by the read.
    ///
    /// The refine filter is a smaller filter that is applied to batches that have exact matches from the
    /// index search.  Since these batches matched the index exactly we already know some predicates about
    /// the rows in the batch and may not have to apply the full filter.
    ///
    /// If the full_filter is None then the refine_filter must be None.
    ///
    /// If the full_filter is Some and the refine_filter is None then that means the filter is completely
    /// satisfied by the index search.  If we get an exact match from the index search we can skip filtering
    /// entirely.
    pub fn with_filter(
        mut self,
        refine_filter: Option<Expr>,
        full_filter: Option<Expr>,
    ) -> Result<Self> {
        if refine_filter.is_some() && full_filter.is_none() {
            return Err(Error::invalid_input_source(
                "refine_filter is set but full_filter is not".into(),
            ));
        }
        self.physical_filters.clear();
        self.refine_filter = refine_filter;
        self.full_filter = full_filter;
        Ok(self)
    }

    /// An alternative to [`Self::with_filter`] to set the filters from a FilterPlan if you already have one
    pub fn with_filter_plan(mut self, filter_plan: FilterPlan) -> Self {
        // This infallible setter does not validate the refine/full pairing, so
        // statistics must check for refine filters even without a full filter.
        self.physical_filters.clear();
        self.refine_filter = filter_plan.refine_expr;
        self.full_filter = filter_plan.full_expr;
        self
    }

    /// Plan configured filters with the supplied DataFusion session.
    pub(crate) fn with_physical_filters(mut self, session: &dyn Session) -> Result<Self> {
        for filter in [&self.full_filter, &self.refine_filter]
            .into_iter()
            .flatten()
        {
            if self
                .physical_filters
                .iter()
                .any(|(planned_filter, _)| planned_filter == filter)
            {
                continue;
            }

            let filter_columns = filter_read_columns(filter, &self.projection);
            let projection = self
                .projection
                .clone()
                .union_columns(filter_columns, OnMissing::Error)?;
            let schema = public_blob_v2_binary_projection_schema(&projection);
            let physical_filter =
                Planner::new(schema).create_physical_expr_with_session(filter, session)?;
            self.physical_filters
                .push((filter.clone(), physical_filter));
        }
        Ok(self)
    }

    fn physical_filter(&self, filter: &Expr) -> Option<Arc<dyn PhysicalExpr>> {
        self.physical_filters
            .iter()
            .find(|(planned_filter, _)| planned_filter == filter)
            .map(|(_, physical_filter)| physical_filter.clone())
    }

    /// Plan `filter` for a read: returns the projection to read (the scan's
    /// projection plus the columns the filter needs) and the physical filter,
    /// reusing the one planned by [`Self::with_physical_filters`] if any.
    fn plan_filter(&self, filter: &Expr) -> Result<(Projection, Arc<dyn PhysicalExpr>)> {
        let read_projection = self.projection.clone().union_columns(
            filter_read_columns(filter, &self.projection),
            OnMissing::Error,
        )?;
        let physical_filter = match self.physical_filter(filter) {
            Some(physical_filter) => physical_filter,
            None => Planner::new(public_blob_v2_binary_projection_schema(&read_projection))
                .create_physical_expr(filter)?,
        };
        Ok((read_projection, physical_filter))
    }

    /// Specify the projection to use for the scan
    ///
    /// If the row id or row address are requested then they will be placed at the end
    /// of the output schema.  If both are requested then the row id will come before
    /// the row address.
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.physical_filters.clear();
        self.projection = projection;
        self
    }

    /// [`Self::with_projection`], keeping the filters planned by
    /// [`Self::with_physical_filters`] (and their session bindings) rebound to
    /// the new projection.
    pub(crate) fn with_projection_keeping_filters(
        mut self,
        projection: Projection,
    ) -> Result<Self> {
        self.projection = projection;
        for (filter, physical_filter) in &mut self.physical_filters {
            let projection = self.projection.clone().union_columns(
                filter_read_columns(filter, &self.projection),
                OnMissing::Error,
            )?;
            let schema = public_blob_v2_binary_projection_schema(&projection);
            *physical_filter = physical_filter
                .clone()
                .transform(|expr| {
                    let Some(column) = expr.downcast_ref::<Column>() else {
                        return Ok(Transformed::no(expr));
                    };
                    let index = schema.index_of(column.name())?;
                    Ok(Transformed::yes(
                        Arc::new(Column::new(column.name(), index)) as Arc<dyn PhysicalExpr>,
                    ))
                })?
                .data;
        }
        Ok(self)
    }

    /// Specify the size of the I/O buffer (in bytes) to use for the scan
    ///
    /// See [`crate::dataset::scanner::Scanner::io_buffer_size`] for more details.
    pub fn with_io_buffer_size(mut self, io_buffer_size: u64) -> Self {
        self.io_buffer_size_bytes = Some(io_buffer_size);
        self
    }

    /// Specify the memory budget for asynchronous blob v2 materialization.
    pub fn with_materialization_readahead_bytes(mut self, size: u64) -> Self {
        self.materialization_readahead_bytes = Some(size);
        self
    }

    /// Only read fragments covered by a scalar index result.
    pub fn with_only_indexed_fragments(mut self) -> Self {
        self.only_indexed_fragments = true;
        self
    }

    /// Specify the threading mode to use for the scan.
    ///
    /// This controls how decode work is parallelized.  For the default single-partition
    /// scan, the parameter of [`FilteredReadThreadingMode::OnePartitionMultipleThreads`]
    /// bounds how many batch-decode tasks are buffered in flight (via `try_buffered`).
    ///
    /// The parallelism must be greater than 0.  A value of 0 is rejected by
    /// [`FilteredReadExec::try_new`].
    pub fn with_threading_mode(mut self, threading_mode: FilteredReadThreadingMode) -> Self {
        self.threading_mode = threading_mode;
        self
    }
}

/// A plan node that reads a dataset, applying an optional filter and projection.
///
/// This node may execute a scan or it may execute a take.  By default, it picks the best
/// approach based the expected query cost which is determined by:
///  - Size of data in desired columns
///  - Number of rows matching the index search
///  - Filesystem parameters (e.g. block size)
///
/// This decision is made during execution, after the index search is complete, and not during
/// planning.
///
/// In the future, we may introduce high-level cardinality statistics similar to those used by query
/// engines like Postgres.  This might allow us to know, without executing an index search, that a scan
/// would be better.  In that case we accept the force_scan hint to skip the index search.
#[derive(Debug)]
pub struct FilteredReadExec {
    dataset: Arc<Dataset>,
    options: FilteredReadOptions,
    /// Cached from the output schema and dataset blob metadata at construction.
    bytes_per_row: Option<f64>,
    materialization_context: Arc<BlobMaterializationContext>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    input: RowSelector,
    // Precomputed internal plan
    plan: Arc<OnceCell<FilteredReadInternalPlan>>,
    // When execute is first called we will initialize the FilteredReadStream.  In order to support
    // multiple partitions, each partition will share the stream.
    running_stream: Arc<AsyncMutex<Option<FilteredReadStream>>>,
}

/// Describes which rows a [`FilteredReadExec`] should read
///
/// `Clone` shares the input plan rather than copying it, which is what
/// [`FilteredReadExec::with_measured_widths`] needs.
#[derive(Debug, Clone)]
enum RowSelector {
    /// Every live row of the dataset (no input plan)
    AllRows,
    /// A set of rows: one serialized [`IndexExprResult`] batch.  Output is in
    /// storage order and deduplicated.
    RowSet(Arc<dyn ExecutionPlan>),
    /// A stream of rows: record batches with a `_rowid`/`_rowaddr` column
    /// and other payload columns (just carried)
    RowStream(Arc<RowStreamSource>),
}

impl RowSelector {
    fn row_set_plan(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        match self {
            Self::RowSet(plan) => Some(plan),
            _ => None,
        }
    }

    fn child(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        match self {
            Self::AllRows => None,
            Self::RowSet(plan) => Some(plan),
            Self::RowStream(source) => Some(&source.plan),
        }
    }
}

/// State derived at construction for a row-stream source
#[derive(Debug)]
struct RowStreamSource {
    plan: Arc<dyn ExecutionPlan>,
    /// The stream column identifying rows: [`ROW_ID`] or [`ROW_ADDR`]
    key_column: &'static str,
    /// Options for the internal fragment read; carries the projection that
    /// reflects the actual columns to read (plus the alignment key column)
    read_options: FilteredReadOptions,
    /// Positions in an explicit fragment scope, which can be in caller-defined order.
    scoped_fragment_positions: HashMap<u32, usize>,
    /// The schema for newly read columns
    new_fields_schema: SchemaRef,
    /// Descriptor-bearing output before Blob v2 payload materialization
    intermediate_output_schema: SchemaRef,
    /// Final schema used to materialize one complete row-stream output batch
    materialization_output_schema: Option<Arc<LanceSchema>>,
}

/// Public plan for distributed execution - uses bitmap for flexibility
#[derive(Clone)]
pub struct FilteredReadPlan {
    /// What fragments and physical rows to read
    pub rows: RowAddrTreeMap,
    /// Filter to apply per fragment
    /// fragments not here don't need filtering
    pub filters: HashMap<u32, Arc<Expr>>,
    /// Row offset range to apply after filtering (skip N rows, take M rows).
    /// If the index guarantees enough matching rows, this is pushed down during planning
    /// and set to None. Otherwise, it's applied during execution.
    pub scan_range_after_filter: Option<Range<u64>>,
}

/// Internal plan representation - uses ranges for efficiency in local execution
/// This avoids expensive range↔bitmap conversion
#[derive(Clone, Debug)]
struct FilteredReadInternalPlan {
    /// Fragment ID to ranges to read (BTreeMap for deterministic order with scan_range_after_filter)
    rows: BTreeMap<u32, Vec<Range<u64>>>,
    /// Filter to apply per fragment (fragments not here don't need filtering)
    filters: HashMap<u32, Arc<Expr>>,
    /// Row offset range to apply after filtering (skip N rows, take M rows).
    /// If the index guarantees enough matching rows, this is pushed down during planning
    /// and set to None. Otherwise, it's applied during execution.
    scan_range_after_filter: Option<Range<u64>>,
}

impl FilteredReadInternalPlan {
    /// Convert internal plan (ranges) to external plan (bitmap) for distributed execution
    fn to_external_plan(&self) -> FilteredReadPlan {
        let mut rows = RowAddrTreeMap::new();
        for (fragment_id, ranges) in &self.rows {
            if !ranges.is_empty() {
                rows.insert_bitmap(*fragment_id, ranges_to_bitmap(ranges, true));
            }
        }
        FilteredReadPlan {
            rows,
            filters: self.filters.clone(),
            scan_range_after_filter: self.scan_range_after_filter.clone(),
        }
    }
}

impl FilteredReadExec {
    /// Create a new filtered read
    /// Carries this node's width onto `rebuilt`, when the two report the same
    /// schema.
    ///
    /// `try_new` seeds the width from the schema alone, so every rebuild -- a
    /// limit pushed down, a child rewritten -- would otherwise discard what an
    /// earlier scan measured and fall back to no byte size at all.
    fn carry_measured_width(&self, mut rebuilt: Self) -> Self {
        if rebuilt.schema() == self.schema() {
            rebuilt.bytes_per_row = self.bytes_per_row;
        }
        rebuilt
    }

    /// Returns this node with widths measured by earlier reads folded in.
    ///
    /// Separate from [`Self::try_new`] because reading them is async. The plan and
    /// running stream are shared: this node stands in for the original.
    pub fn with_measured_widths(&self, measured: &MeasuredWidths) -> Self {
        Self {
            dataset: self.dataset.clone(),
            options: self.options.clone(),
            bytes_per_row: estimated_bytes_per_row(
                self.schema().as_ref(),
                self.dataset.schema(),
                measured,
            ),
            materialization_context: self.materialization_context.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            input: self.input.clone(),
            plan: self.plan.clone(),
            running_stream: self.running_stream.clone(),
        }
    }

    pub fn try_new(
        dataset: Arc<Dataset>,
        options: FilteredReadOptions,
        input: Option<Arc<dyn ExecutionPlan>>,
    ) -> Result<Self> {
        // Validate here as well as in setters: options can be assembled in either order.
        if options.physical_row_addr_prefilter.is_some()
            && options.scan_range_before_filter.is_some()
        {
            return Err(Error::invalid_input(
                "scan_range_before_filter cannot be combined with physical row selection",
            ));
        }
        if options.materialization_readahead_bytes == Some(0) {
            return Err(Error::invalid_input_source(
                "materialization_readahead_bytes must be greater than 0, got 0".into(),
            ));
        }
        match input {
            Some(input) if Self::is_index_query_schema(input.schema().as_ref()) => {
                Self::try_new_scan(dataset, options, Some(input))
            }
            Some(input) => Self::try_new_row_stream(dataset, options, input),
            None => Self::try_new_scan(dataset, options, None),
        }
    }

    /// Whether `schema` is one of the serialized [`IndexExprResult`] wire
    /// layouts (see [`IndexExprResultWireFormat`])
    fn is_index_query_schema(schema: &arrow_schema::Schema) -> bool {
        [
            IndexExprResultWireFormat::TwoMask,
            IndexExprResultWireFormat::ThreeVariant,
        ]
        .iter()
        .any(|format| schema.fields() == format.schema().fields())
    }

    /// The input columns that carry through to the output: identity columns
    /// appear iff their flag is requested, ordinary columns always carry
    fn carried_schema(input_schema: &arrow_schema::Schema, projection: &Projection) -> SchemaRef {
        Arc::new(arrow_schema::Schema::new(
            input_schema
                .fields()
                .iter()
                .filter(|f| {
                    (f.name() != ROW_ID || projection.with_row_id)
                        && (f.name() != ROW_ADDR || projection.with_row_addr)
                })
                .cloned()
                .collect::<Vec<_>>(),
        ))
    }

    /// Construct a read over a row-stream source
    fn try_new_row_stream(
        dataset: Arc<Dataset>,
        options: FilteredReadOptions,
        input: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        versions::validate_row_stream_read(
            dataset.manifest().data_storage_format.lance_file_format(),
        )?;
        if options.refine_filter.is_some() || options.full_filter.is_some() {
            return Err(Error::invalid_input_source(
                "filters are not supported when taking rows from an input plan".into(),
            ));
        }
        // A limit is safer to apply upstream, on the cheap keyed rows
        if options.scan_range_before_filter.is_some() || options.scan_range_after_filter.is_some() {
            return Err(Error::invalid_input_source(
                "scan ranges are not supported when taking rows from an input plan".into(),
            ));
        }
        // Row-stream reads do not support deleted rows yet; deleted rows are
        // excluded from the output by default
        if options.with_deleted_rows || options.only_indexed_fragments {
            return Err(Error::invalid_input_source(
                "with_deleted_rows / only_indexed_fragments are not supported when taking rows from an input plan".into(),
            ));
        }
        let input_schema = input.schema();
        let key_column = if input_schema.column_with_name(ROW_ID).is_some() {
            ROW_ID
        } else if input_schema.column_with_name(ROW_ADDR).is_some() {
            ROW_ADDR
        } else {
            return Err(Error::invalid_input_source(
                format!(
                    "a row-stream input plan must have a column named '{}' or '{}'",
                    ROW_ADDR, ROW_ID
                )
                .into(),
            ));
        };

        let fields_to_read = options
            .projection
            .clone()
            .subtract_arrow_schema(input_schema.as_ref(), OnMissing::Ignore)?;
        let synthesize_row_id = fields_to_read.with_row_id;
        let synthesize_row_addr = fields_to_read.with_row_addr;
        if fields_to_read.is_empty() {
            return Err(Error::invalid_input_source(
                "the input plan already contains every projected field; there is nothing to read"
                    .into(),
            ));
        }

        let carried_schema = Self::carried_schema(input_schema.as_ref(), &options.projection);

        // Output = carried columns ⊕ fetched fields ⊕ synthesized identity
        let materialization_output_schema = super::TakeExec::calculate_output_schema(
            dataset.schema(),
            carried_schema.as_ref(),
            &fields_to_read,
        );
        let output_schema = Arc::new(arrow_schema::Schema::from(
            &crate::dataset::blob::public_blob_v2_binary_output_schema(
                &materialization_output_schema,
            ),
        ));
        let bytes_per_row = estimated_bytes_per_row(
            output_schema.as_ref(),
            dataset.schema(),
            &MeasuredWidths::default(),
        );

        // Row-stream reads preserve input order, but can drop identity columns.
        // Remap sort expressions to the output schema and retain only valid prefixes.
        let orderings = input
            .equivalence_properties()
            .oeq_class()
            .iter()
            .filter(|_| !options.unordered_row_stream)
            .filter_map(|ordering| project_ordering(ordering, &output_schema));
        let equivalence_properties =
            EquivalenceProperties::new_with_orderings(output_schema.clone(), orderings);

        // Partitioning and emission behavior follow the input
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(equivalence_properties),
        );

        let bare_lance_schema = fields_to_read.to_bare_schema();
        let materialize_blob_v2_binary =
            crate::dataset::blob::schema_has_blob_v2_binary_view(&bare_lance_schema);
        let read_lance_schema = if materialize_blob_v2_binary {
            crate::dataset::blob::blob_v2_descriptor_schema(&bare_lance_schema)
        } else {
            bare_lance_schema
        };
        let bare_schema = arrow_schema::Schema::from(&read_lance_schema);
        let mut new_fields = bare_schema.fields().iter().cloned().collect::<Vec<_>>();
        if synthesize_row_id {
            new_fields.push(Arc::new(ROW_ID_FIELD.clone()));
        }
        if (synthesize_row_addr || materialize_blob_v2_binary)
            && !new_fields.iter().any(|field| field.name() == ROW_ADDR)
        {
            new_fields.push(Arc::new(ROW_ADDR_FIELD.clone()));
        }
        if fields_to_read.with_row_last_updated_at_version {
            new_fields.push(Arc::new(ROW_LAST_UPDATED_AT_VERSION_FIELD.clone()));
        }
        if fields_to_read.with_row_created_at_version {
            new_fields.push(Arc::new(ROW_CREATED_AT_VERSION_FIELD.clone()));
        }
        let new_fields_schema = Arc::new(arrow_schema::Schema::new(new_fields));

        let intermediate_lance_schema = if materialize_blob_v2_binary {
            crate::dataset::blob::blob_v2_descriptor_schema(&materialization_output_schema)
        } else {
            materialization_output_schema.clone()
        };
        let mut intermediate_fields = arrow_schema::Schema::from(&intermediate_lance_schema)
            .fields()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        if materialize_blob_v2_binary
            && !intermediate_fields
                .iter()
                .any(|field| field.name() == ROW_ADDR)
        {
            intermediate_fields.push(Arc::new(ROW_ADDR_FIELD.clone()));
        }
        let intermediate_output_schema = Arc::new(arrow_schema::Schema::new(intermediate_fields));

        let materialization_output_schema =
            materialize_blob_v2_binary.then(|| Arc::new(materialization_output_schema));

        // fields_to_read keeps the synthesis flags; add the key column on top
        let mut read_options = options.clone();
        read_options.projection = if key_column == ROW_ID {
            fields_to_read.with_row_id()
        } else {
            fields_to_read.with_row_addr()
        };
        if materialize_blob_v2_binary {
            read_options.projection = read_options.projection.with_row_addr();
        }

        let scoped_fragment_positions =
            if key_column == ROW_ID && dataset.manifest.uses_stable_row_ids() {
                HashMap::new()
            } else {
                read_options
                    .fragments
                    .iter()
                    .flat_map(|fragments| fragments.iter().enumerate())
                    .map(|(position, fragment)| (fragment.id as u32, position))
                    .collect()
            };

        Ok(Self {
            materialization_context: BlobMaterializationContext::new(
                options.io_buffer_size_bytes,
                options.materialization_readahead_bytes,
            ),
            dataset,
            options,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            bytes_per_row,
            input: RowSelector::RowStream(Arc::new(RowStreamSource {
                plan: input,
                key_column,
                read_options,
                scoped_fragment_positions,
                new_fields_schema,
                intermediate_output_schema,
                materialization_output_schema,
            })),
            plan: Arc::new(OnceCell::new()),
            running_stream: Arc::new(AsyncMutex::new(None)),
        })
    }

    fn try_new_scan(
        dataset: Arc<Dataset>,
        mut options: FilteredReadOptions,
        index_input: Option<Arc<dyn ExecutionPlan>>,
    ) -> Result<Self> {
        let input = match index_input {
            Some(plan) => RowSelector::RowSet(plan),
            None => RowSelector::AllRows,
        };
        if options.with_deleted_rows {
            // Ensure we have the row id column if with_deleted_rows is set
            options.projection = options.projection.with_row_id();
        }

        if options.projection.is_empty() {
            return Err(Error::invalid_input_source("no columns were selected and with_row_id / with_row_address is false, there is nothing to scan"
                .into()));
        }

        // A parallelism of 0 would cause `try_buffered(0)` to hang forever instead of erroring
        match options.threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(0) => {
                return Err(Error::invalid_input_source(
                    "FilteredReadThreadingMode::OnePartitionMultipleThreads must be greater than 0, got 0"
                        .into(),
                ));
            }
            FilteredReadThreadingMode::MultiplePartitions(0) => {
                return Err(Error::invalid_input_source(
                    "FilteredReadThreadingMode::MultiplePartitions must be greater than 0, got 0"
                        .into(),
                ));
            }
            _ => {}
        }

        if options.scan_range_after_filter.is_some() {
            // Validate that there's a filter when using scan_range_after_filter
            if options.full_filter.is_none()
                && options.refine_filter.is_none()
                && input.row_set_plan().is_none()
            {
                return Err(Error::invalid_input_source("scan_range_after_filter requires a filter to be applied. Use scan_range_before_filter for unfiltered scans."
                    .into()));
            }

            // TODO: support multi partition
            if matches!(
                options.threading_mode,
                FilteredReadThreadingMode::MultiplePartitions(_)
            ) {
                return Err(Error::not_supported_source(
                    "scan_range_after_filter not yet supported with multiple partitions"
                        .to_string()
                        .into(),
                ));
            }
        }
        let output_schema = options
            .with_fragment_id_schema(public_blob_v2_binary_projection_schema(&options.projection));
        let bytes_per_row = estimated_bytes_per_row(
            output_schema.as_ref(),
            dataset.schema(),
            &MeasuredWidths::default(),
        );
        let num_partitions = match options.threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => 1,
            FilteredReadThreadingMode::MultiplePartitions(n) => n,
        };

        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(output_schema),
            Partitioning::RoundRobinBatch(num_partitions),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        let metrics = ExecutionPlanMetricsSet::new();

        Ok(Self {
            materialization_context: BlobMaterializationContext::new(
                options.io_buffer_size_bytes,
                options.materialization_readahead_bytes,
            ),
            dataset,
            options,
            bytes_per_row,
            properties,
            running_stream: Arc::new(AsyncMutex::new(None)),
            metrics,
            input,
            plan: Arc::new(OnceCell::new()),
        })
    }

    /// Set the pre-computed plan for execution
    pub async fn with_plan(self, plan: FilteredReadPlan) -> Result<Self> {
        let mut rows = BTreeMap::new();
        for (fragment_id, selection) in plan.rows.iter() {
            let ranges = match selection {
                RowAddrSelection::Partial(bitmap) => bitmap_to_ranges(bitmap),
                RowAddrSelection::Full => {
                    let fragment = self
                        .dataset
                        .get_fragment(*fragment_id as usize)
                        .ok_or_else(|| {
                            Error::invalid_input_source(
                                format!("Fragment {} not found", fragment_id).into(),
                            )
                        })?;
                    let num_rows = fragment.physical_rows().await?;
                    vec![0..num_rows as u64]
                }
            };
            if !ranges.is_empty() {
                rows.insert(*fragment_id, ranges);
            }
        }
        let internal_plan = FilteredReadInternalPlan {
            rows,
            filters: plan.filters,
            scan_range_after_filter: plan.scan_range_after_filter,
        };
        let plan_cell = Arc::new(OnceCell::new());
        let _ = plan_cell.set(internal_plan);
        Ok(Self {
            plan: plan_cell,
            ..self
        })
    }

    /// Get or create the internal plan
    async fn get_or_create_plan_impl<'a>(
        plan_cell: &'a OnceCell<FilteredReadInternalPlan>,
        dataset: Arc<Dataset>,
        options: &FilteredReadOptions,
        index_input: Option<&Arc<dyn ExecutionPlan>>,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<&'a FilteredReadInternalPlan> {
        plan_cell
            .get_or_try_init(|| async {
                if let Some(rows) = &options.physical_row_addr_prefilter {
                    validate_physical_rows(&dataset, rows).await?;
                }
                // Execute index if present
                let mut evaluated_index = None;
                if let Some(index_input) = index_input {
                    let mut index_search = index_input.execute(partition, ctx)?;
                    let index_search_result = index_search.next().await.ok_or_else(|| {
                        Error::internal("Index search did not yield any results".to_string())
                    })??;
                    let mut idx = EvaluatedIndex::try_from_arrow(&index_search_result)?;
                    // `overlay_block` is always constructed as a block list (see
                    // `Scanner::stale_rows_block_mask`), so `block_list()` is always `Some`.
                    if let Some(block_list) =
                        options.overlay_block.as_ref().and_then(|b| b.block_list())
                    {
                        idx = idx.without_rows(block_list);
                    }
                    evaluated_index = Some(Arc::new(idx));
                }

                // Load fragments to compute the plan
                let io_parallelism = dataset.table_state.object_store.io_parallelism();
                let fragments = options.selected_fragments(dataset.as_ref());
                let table = Arc::new(dataset.table_view().to_table());

                let with_deleted_rows = options.with_deleted_rows;
                // A range before filtering is expressed in dataset/fragment order. Planning it
                // needs every preceding fragment's logical row count, including fragments that
                // the index later eliminates. Without that range, discard covered non-candidate
                // fragments before opening their full metadata.
                let needs_fragment_offsets = options.scan_range_before_filter.is_some();
                let only_indexed_fragments = options.only_indexed_fragments;
                let frag_futs = fragments
                    .iter()
                    .map(|fragment| {
                        let dataset = dataset.clone();
                        let evaluated_index = evaluated_index.clone();
                        let table = table.clone();
                        let fragment = fragment.clone();
                        async move {
                            let metadata_load = if needs_fragment_offsets {
                                FragmentMetadataLoad::Load
                            } else if let Some(index) = &evaluated_index {
                                index.fragment_metadata_load(&fragment, only_indexed_fragments)
                            } else if only_indexed_fragments {
                                FragmentMetadataLoad::Skip
                            } else {
                                FragmentMetadataLoad::Load
                            };
                            match metadata_load {
                                FragmentMetadataLoad::Skip => Ok::<_, Error>(None),
                                FragmentMetadataLoad::Load => Ok(Some(
                                    // The scan-mask path is address-domain and never
                                    // needs a `RowIdSequence` (see
                                    // `LoadedFragment::row_id_sequence`).
                                    FilteredReadStream::load_fragment(
                                        dataset,
                                        table,
                                        fragment,
                                        with_deleted_rows,
                                        false,
                                    )
                                    .await?,
                                )),
                            }
                        }
                    })
                    .collect::<Vec<_>>();
                let loaded_fragments = futures::stream::iter(frag_futs)
                    .buffered(io_parallelism)
                    .try_collect::<Vec<Option<_>>>()
                    .await?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>();

                // Plan the scan; the metadata loaded here drops when planning
                // finishes — stream construction rebuilds I/O-free handles
                // from the manifest descriptors
                FilteredReadStream::plan_scan(loaded_fragments, &evaluated_index, options)
            })
            .await
    }

    /// Get the existing plan or create it if it doesn't exist
    pub async fn get_or_create_plan(&self, ctx: Arc<TaskContext>) -> Result<FilteredReadPlan> {
        if self.row_stream_input().is_some() {
            return Err(Error::not_supported_source(
                "a FilteredReadExec with a row-stream source does not have a precomputable plan"
                    .to_string()
                    .into(),
            ));
        }
        let internal_plan = Self::get_or_create_plan_impl(
            &self.plan,
            self.dataset.clone(),
            &self.options,
            self.input.row_set_plan(),
            0,
            ctx,
        )
        .await?;
        Ok(internal_plan.to_external_plan())
    }

    fn obtain_stream(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> SendableRecordBatchStream {
        // There are two subtleties here:
        //
        // First, we need to defer execution until first polled (hence the once/flatten)
        //
        // Second, multiple partitions all share the same underlying task stream (see get_stream)
        let running_stream_lock = self.running_stream.clone();
        let dataset = self.dataset.clone();
        let target_partitions = context.session_config().target_partitions();
        let mut options = self.options.clone();
        if let FilteredReadThreadingMode::OnePartitionMultipleThreads(n) = options.threading_mode {
            options.threading_mode = FilteredReadThreadingMode::OnePartitionMultipleThreads(
                n.min(target_partitions).max(1),
            );
        }
        let batch_size_rows = options.batch_size;
        let batch_size_bytes = options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let metrics = self.metrics.clone();
        let index_input = self.input.row_set_plan().cloned();
        let plan_cell = self.plan.clone();
        let materialization_context = self.materialization_context.clone();
        let single_partition = matches!(
            options.threading_mode,
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_)
        );

        let stream = futures::stream::once(async move {
            let mut running_stream = running_stream_lock.lock().await;
            let inner = if let Some(running_stream) = &*running_stream {
                running_stream.get_stream(&metrics, partition)
            } else {
                let plan = Self::get_or_create_plan_impl(
                    &plan_cell,
                    dataset.clone(),
                    &options,
                    index_input.as_ref(),
                    partition,
                    context.clone(),
                )
                .await
                .map_err(|e| DataFusionError::External(e.into()))?;
                let scan_budget = dataset.session.read_budget().map(|budget| {
                    ScanBudget::new(
                        budget.reader(QueryId::of(&context)),
                        super::budget_wait_time(
                            metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                        ),
                    )
                });
                let new_running_stream = FilteredReadStream::try_new(
                    dataset,
                    options,
                    Arc::new(FilteredReadGlobalMetrics::new(&metrics)),
                    plan.clone(),
                    None,
                    None,
                    None,
                    index_input.is_some(),
                    materialization_context,
                    true,
                    scan_budget,
                )
                .map_err(|e| DataFusionError::External(e.into()))?;
                let first_stream = new_running_stream.get_stream(&metrics, partition);
                *running_stream = Some(new_running_stream);
                first_stream
            };
            // Only masked reads consolidate; plain scans keep their batch
            // boundaries, and the byte-based rechunk merges on its own
            let consolidate = if index_input.is_some() && batch_size_bytes.is_none() {
                running_stream.as_ref().and_then(|running| {
                    // Explicit option → lance env default → session batch size
                    let batch_target_rows = batch_size_rows
                        .map(|batch_size| batch_size as usize)
                        .or_else(get_default_batch_size)
                        .unwrap_or_else(|| context.session_config().batch_size());
                    let is_sparse_plan = batch_target_rows > 0
                        && running.touched_fragments >= CONSOLIDATE_MIN_FRAGMENTS
                        && running.planned_rows
                            < running.touched_fragments as u64
                                * CONSOLIDATE_MAX_AVG_PLANNED_ROWS_PER_FRAGMENT;
                    is_sparse_plan.then_some(batch_target_rows)
                })
            } else {
                None
            };
            // With one partition there is nothing to share: the stream owns the
            // read, so dropping it releases what the read holds even while the
            // plan is kept.
            if single_partition {
                *running_stream = None;
            }
            drop(running_stream);

            let stream = match (consolidate, batch_size_bytes) {
                (Some(target), _) => consolidated_stream(inner, target),
                (None, Some(bytes)) => {
                    let schema = inner.schema();
                    Box::pin(RecordBatchStreamAdapter::new(
                        schema.clone(),
                        lance_arrow::stream::rechunk_stream_by_size(
                            inner,
                            schema,
                            0,
                            bytes as usize,
                        ),
                    ))
                }
                (None, None) => inner,
            };
            DataFusionResult::<SendableRecordBatchStream>::Ok(stream)
        })
        .try_flatten();

        Box::pin(RecordBatchStreamAdapter::new(self.schema(), stream))
    }

    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    pub fn options(&self) -> &FilteredReadOptions {
        &self.options
    }

    pub fn index_input(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        self.input.row_set_plan()
    }

    pub fn row_stream_input(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        match &self.input {
            RowSelector::RowStream(source) => Some(&source.plan),
            _ => None,
        }
    }

    /// This read with `projection`, keeping its precomputed plan and
    /// session-planned filters.
    pub(crate) fn with_projection(&self, projection: Projection) -> Result<Self> {
        let options = self
            .options
            .clone()
            .with_projection_keeping_filters(projection)?;
        let read = Self::try_new(self.dataset.clone(), options, self.index_input().cloned())?;
        if let Some(plan) = self.plan.get() {
            let _ = read.plan.set(plan.clone());
        }
        Ok(read)
    }

    /// Return the pre-computed plan if one exists, without triggering initialization.
    pub fn plan(&self) -> Option<FilteredReadPlan> {
        self.plan.get().map(|p| p.to_external_plan())
    }

    fn execute_row_stream(
        &self,
        source: &Arc<RowStreamSource>,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let query = QueryId::of(&context);
        let input_stream = source.plan.execute(partition, context)?;
        let dataset = self.dataset.clone();
        let source = source.clone();
        let carried_schema =
            Self::carried_schema(source.plan.schema().as_ref(), &self.options.projection);
        let output_schema = self.schema();
        let fixed_row_limit = source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|options| options.batch_size_bytes)
            .zip(self.bytes_per_row)
            .filter(|_| {
                versions::supports_byte_bounded_decode(
                    dataset.manifest().data_storage_format.lance_file_format(),
                ) && output_schema
                    .fields()
                    .iter()
                    .all(|field| schema_fixes_width(field.data_type()))
            })
            .map(|(bytes, width)| ((bytes as f64 / width) as usize).max(1));
        let metrics = self.metrics.clone();
        let materialization_context = self.materialization_context.clone();

        let options = self.options.clone();
        let lazy_stream = futures::stream::once(async move {
            if let Some(rows) = &options.physical_row_addr_prefilter {
                validate_physical_rows(&dataset, rows).await?;
            }
            let row_stream_read = Arc::new(RowStreamRead::new(
                dataset,
                source,
                carried_schema,
                output_schema,
                &metrics,
                partition,
                materialization_context,
                query,
            ));
            Ok::<_, DataFusionError>(row_stream_read.apply(input_stream, fixed_row_limit))
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            lazy_stream,
        )))
    }

    fn retained_physical_row_count(&self, fragments: &[Fragment]) -> Option<u64> {
        self.dataset.manifest().writer_version.as_ref()?;
        fragments
            .iter()
            .map(|fragment| fragment.physical_rows)
            .sum::<Option<usize>>()
            .map(|physical_rows| physical_rows as u64)
    }
}

/// How many batches run concurrently.  Each batch's read already carries
/// the full fragment-readahead and decode parallelism, so a shallow pipeline
/// keeps the I/O pipe full; running every batch at once only multiplies that
/// into lock contention
const ROW_STREAM_CONCURRENT_BATCHES: usize = 4;

/// Stable row-ID routing metadata, shared across batches of a row stream.
struct StableRowIdFragments {
    /// All dataset (or scoped) fragments, in dataset order
    fragments: Vec<LoadedFragment>,
    /// Each fragment's row-id span, for skipping fragments a batch cannot
    /// touch (None = empty fragment)
    id_spans: Vec<Option<RangeInclusive<u64>>>,
}

/// Executes a [`FilteredReadExec`] over a row-stream source
struct RowStreamRead {
    dataset: Arc<Dataset>,
    source: Arc<RowStreamSource>,
    /// The input columns that carry through to the output
    carried_schema: SchemaRef,
    output_schema: SchemaRef,
    scan_scheduler: Arc<ScanScheduler>,
    base_schedulers: BaseSchedulers,
    materialization_context: Arc<BlobMaterializationContext>,
    stable_row_id_fragments: OnceCell<StableRowIdFragments>,
    global_metrics: Arc<FilteredReadGlobalMetrics>,
    baseline_metrics: BaselineMetrics,
    /// Under a read memory budget, the reader whose siblings read each batch.
    scan_budget: Option<ScanBudget>,
}

/// Rows sampled to estimate what a row-stream read loads per row.
const SAMPLED_ROWS: u64 = 64;

impl RowStreamRead {
    #[allow(clippy::too_many_arguments)]
    fn new(
        dataset: Arc<Dataset>,
        source: Arc<RowStreamSource>,
        carried_schema: SchemaRef,
        output_schema: SchemaRef,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        materialization_context: Arc<BlobMaterializationContext>,
        query: QueryId,
    ) -> Self {
        let scan_scheduler =
            FilteredReadStream::make_scan_scheduler(&dataset, &source.read_options);
        let base_schedulers =
            FilteredReadStream::make_base_schedulers(&dataset, &source.read_options);
        let dataset_budget = dataset.session.read_budget().cloned();
        Self {
            dataset,
            source,
            carried_schema,
            output_schema,
            scan_scheduler,
            base_schedulers,
            materialization_context,
            stable_row_id_fragments: OnceCell::new(),
            global_metrics: Arc::new(FilteredReadGlobalMetrics::new(metrics)),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            // `collect_all` gathers each batch's whole read before returning it.
            scan_budget: dataset_budget.map(|budget| {
                ScanBudget::whole_read(
                    budget.reader(query),
                    super::budget_wait_time(
                        metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                    ),
                )
            }),
        }
    }

    /// Under a read memory budget, the rows per batch that keep one batch's
    /// read to about one chunk, estimated from single rows spread over the
    /// first fragment, as if the stream's rows were scattered. A dense stream
    /// then gets smaller batches than it needs; that costs batches, not
    /// memory, since each batch's read is reserved from its own rows. Falls
    /// back to `batch_rows`, with a debug log, if the estimate fails.
    async fn budgeted_batch_rows(&self, batch_rows: usize) -> usize {
        let Some(scan_budget) = &self.scan_budget else {
            return batch_rows;
        };
        if batch_rows == 0 {
            return batch_rows;
        }
        let Some((fragment, physical_rows)) =
            self.dataset
                .get_fragments()
                .into_iter()
                .find_map(|fragment| {
                    let rows = fragment.metadata().physical_rows.unwrap_or(0) as u64;
                    (rows > 0).then_some((fragment, rows))
                })
        else {
            return batch_rows;
        };
        let schema = crate::dataset::blob::blob_v2_descriptor_schema(
            &self.source.read_options.projection.to_bare_schema(),
        );
        let reader = match fragment.open(&schema, FragReadConfig::default()).await {
            Ok(reader) => reader,
            Err(err) => {
                log::debug!("Row-stream batch sizing kept {batch_rows} rows: {err}");
                return batch_rows;
            }
        };
        let step = (physical_rows / SAMPLED_ROWS).max(1);
        let sample: Vec<Range<u64>> = (0..physical_rows)
            .step_by(step as usize)
            .map(|row| row..row + 1)
            .collect();
        let rows = sample.len() as u64;
        let estimate = match reader.estimate_read(sample.into()).await {
            Ok(estimate) => estimate,
            Err(err) => {
                log::debug!("Row-stream batch sizing kept {batch_rows} rows: {err}");
                return batch_rows;
            }
        };
        let chunk_size = scan_budget.chunk_size();
        let memory_per_row = (chunk_size.memory(estimate) / rows as f64).max(1.0);
        (chunk_size.chunk_bytes as f64 / memory_per_row).clamp(1.0, batch_rows as f64) as usize
    }

    async fn load_stable_row_id_fragments(&self) -> Result<&StableRowIdFragments> {
        self.stable_row_id_fragments
            .get_or_try_init(|| async {
                let fragments = FilteredReadStream::load_fragments_with_row_ids(
                    &self.dataset,
                    &self.source.read_options,
                )
                .await?;
                let id_spans = fragments
                    .iter()
                    .map(|fragment| {
                        fragment
                            .row_id_sequence
                            .as_ref()
                            .and_then(|sequence| sequence.row_id_range())
                    })
                    .collect();
                Ok(StableRowIdFragments {
                    fragments,
                    id_spans,
                })
            })
            .await
    }

    /// Load only the fragments identified by the batch's physical row addresses.
    async fn plan_batch_from_addresses(
        &self,
        addrs: &RowAddrTreeMap,
    ) -> Result<(FilteredReadInternalPlan, Vec<Fragment>)> {
        let options = &self.source.read_options;
        let table = Arc::new(self.dataset.table_view().to_table());
        let fragment_futures = addrs
            .iter()
            .filter_map(|(&fragment_id, requested)| {
                // Unknown and out-of-scope fragments drop like stale keys.
                let (position, descriptor) = match &options.fragments {
                    Some(fragments) => {
                        let position = *self.source.scoped_fragment_positions.get(&fragment_id)?;
                        (position, &fragments[position])
                    }
                    None => (
                        fragment_id as usize,
                        self.dataset.find_fragment(u64::from(fragment_id))?,
                    ),
                };
                let dataset = self.dataset.clone();
                let table = table.clone();
                let descriptor = descriptor.clone();
                Some(async move {
                    let fragment =
                        FilteredReadStream::load_fragment(dataset, table, descriptor, false, false)
                            .await?;
                    let matched = match requested {
                        RowAddrSelection::Full => {
                            let valid = FilteredReadStream::full_frag_range(
                                fragment.num_physical_rows,
                                &fragment.deletion_vector,
                            );
                            let physical_range = 0..fragment.num_physical_rows;
                            FilteredReadStream::intersect_ranges(
                                &valid,
                                std::slice::from_ref(&physical_range),
                            )
                        }
                        RowAddrSelection::Partial(bitmap) => Self::partial_fragment_ranges(
                            bitmap,
                            fragment.num_physical_rows,
                            fragment.deletion_vector.as_deref(),
                        ),
                    };
                    Ok::<_, Error>((position, fragment_id, fragment.fragment, matched))
                })
            })
            .collect::<Vec<_>>();
        let mut matched_fragments = futures::stream::iter(fragment_futures)
            .buffered(self.dataset.table_state.object_store.io_parallelism())
            .try_collect::<Vec<_>>()
            .await?;
        matched_fragments.sort_unstable_by_key(|(position, _, _, _)| *position);

        let mut rows = BTreeMap::new();
        let mut fragments = Vec::with_capacity(matched_fragments.len());
        for (_, fragment_id, fragment, ranges) in matched_fragments {
            if !ranges.is_empty() {
                fragments.push(fragment.metadata().clone());
                rows.insert(fragment_id, ranges);
            }
        }
        Ok((
            FilteredReadInternalPlan {
                rows,
                filters: HashMap::new(),
                scan_range_after_filter: None,
            },
            fragments,
        ))
    }

    fn partial_fragment_ranges(
        requested: &RoaringBitmap,
        num_physical_rows: u64,
        deletion_vector: Option<&DeletionVector>,
    ) -> Vec<Range<u64>> {
        // Roaring converts bitsets with at most this many offsets to arrays.
        const ROARING_ARRAY_LIMIT: u64 = 4096;

        let mut requested = Cow::Borrowed(requested);
        if let Ok(end) = u32::try_from(num_physical_rows)
            && requested.max().is_some_and(|offset| offset >= end)
        {
            requested.to_mut().remove_range(end..);
        }

        // Bitmap subtraction pays off for many nearby offsets. Probing avoids
        // allocating a bitmap for small requests and walking deletion containers
        // for scattered requests.
        let count = requested.len();
        let has_high_container_occupancy =
            || count >= 32 * u64::from(requested.statistics().n_containers);
        let bounds = if count >= 128 {
            requested.min().zip(requested.max())
        } else {
            None
        };
        let is_dense = bounds.is_some_and(|(start, end)| {
            count >= (u64::from(end) - u64::from(start) + 1).div_ceil(4)
        });
        match deletion_vector {
            None | Some(DeletionVector::NoDeletions) => bitmap_to_ranges(&requested),
            Some(DeletionVector::Bitmap(deleted)) if is_dense => {
                // In-place subtraction only looks up deletion containers
                // that overlap the request.
                let mut surviving = requested.into_owned();
                surviving -= deleted;
                bitmap_to_ranges(&surviving)
            }
            // A distant offset can span many empty containers. Use the
            // occupancy of the request containers to amortize copying, since
            // array containers can also hold long consecutive runs.
            Some(DeletionVector::Bitmap(deleted))
                if count >= 128 && has_high_container_occupancy() =>
            {
                let mut surviving = requested.into_owned();
                surviving -= deleted;
                if surviving.statistics().n_bitset_containers > 0 {
                    bitmap_to_ranges(&surviving)
                } else {
                    Self::requested_ranges_minus_sorted_offsets(&surviving, std::iter::empty())
                }
            }
            // Point removal avoids sorting when every removal is a bit clear.
            Some(DeletionVector::Set(offsets))
                if count > ROARING_ARRAY_LIMIT
                    && bounds.is_some_and(|(first, last)| {
                        if first >> u16::BITS != last >> u16::BITS
                            || requested.statistics().n_bitset_containers != 1
                        {
                            return false;
                        }
                        let max_point_deletions = (count - ROARING_ARRAY_LIMIT - 1) as usize;
                        // The span bounds the number of removals even when it has gaps.
                        offsets.len() <= max_point_deletions
                            || offsets
                                .iter()
                                .filter(|offset| (first..=last).contains(*offset))
                                .nth(max_point_deletions)
                                .is_none()
                    }) =>
            {
                let mut surviving = requested.into_owned();
                for &offset in offsets {
                    surviving.remove(offset);
                }
                bitmap_to_ranges(&surviving)
            }
            // Sorting a small set once lets us apply deletions to whole runs.
            // Dense or well-occupied requests can amortize sorting a larger set.
            Some(DeletionVector::Set(offsets))
                if count >= 128
                    && (offsets.len() as u64 <= count / 8
                        || (offsets.len() as u64 <= count
                            && (is_dense || has_high_container_occupancy()))) =>
            {
                let mut sorted_deletions: Vec<u32> = offsets
                    .iter()
                    .copied()
                    .filter(|offset| {
                        bounds.is_some_and(|(first, last)| (first..=last).contains(offset))
                    })
                    .collect();
                sorted_deletions.sort_unstable();
                Self::requested_ranges_minus_sorted_offsets(
                    &requested,
                    sorted_deletions.into_iter(),
                )
            }
            Some(deleted) => {
                let mut ranges: Vec<Range<u64>> = Vec::new();
                for offset in requested.iter().filter(|offset| !deleted.contains(*offset)) {
                    let start = u64::from(offset);
                    if let Some(last) = ranges.last_mut().filter(|range| range.end == start) {
                        last.end += 1;
                    } else {
                        ranges.push(start..start + 1);
                    }
                }
                ranges
            }
        }
    }

    fn requested_ranges_minus_sorted_offsets(
        requested: &RoaringBitmap,
        sorted_deletions: impl Iterator<Item = u32>,
    ) -> Vec<Range<u64>> {
        let mut deleted = sorted_deletions.map(u64::from).peekable();
        let mut offsets = requested.iter();
        let mut next = offsets.next();
        let mut ranges = Vec::new();
        while let Some(first) = next {
            let mut start = u64::from(first);
            let mut end = start + 1;
            next = offsets.next();
            // Walk short runs with the cheaper scalar iterator. Use the range
            // iterator once there are enough adjacent offsets to amortize it.
            while end < start + 8 && next.is_some_and(|offset| u64::from(offset) == end) {
                end += 1;
                next = offsets.next();
            }
            if next.is_some_and(|offset| u64::from(offset) == end) {
                end += 1;
                let mut rest = offsets.clone();
                if let Some(tail) = rest.next_range()
                    && u64::from(*tail.start()) == end
                {
                    end = u64::from(*tail.end()) + 1;
                    offsets = rest;
                }
                next = offsets.next();
            }
            while let Some(deletion) = deleted.next_if(|&offset| offset < end) {
                if start < deletion {
                    ranges.push(start..deletion);
                }
                start = start.max(deletion + 1);
            }
            if start < end {
                ranges.push(start..end);
            }
        }
        ranges
    }

    /// Build a batch's read ranges by resolving stable row ids through the
    /// fragments' row-id sequences
    fn plan_batch_from_row_ids(
        ids: RowAddrTreeMap,
        keys: &arrow_array::PrimitiveArray<UInt64Type>,
        fragments: &StableRowIdFragments,
        physical_row_addr_prefilter: Option<&RowAddrTreeMap>,
    ) -> Result<FilteredReadInternalPlan> {
        let mut rows: BTreeMap<u32, Vec<Range<u64>>> = BTreeMap::new();
        let (Some(min_key), Some(max_key)) = (arrow::compute::min(keys), arrow::compute::max(keys))
        else {
            // Every key is null
            return Ok(FilteredReadInternalPlan {
                rows,
                filters: HashMap::new(),
                scan_range_after_filter: None,
            });
        };
        let requested = RowAddrMask::from_allowed(ids);
        for (fragment, id_span) in fragments.fragments.iter().zip(&fragments.id_spans) {
            // Only fragments whose id span overlaps the batch's key range
            // can hold requested rows
            let sequence = fragment.row_id_sequence.as_ref().ok_or_else(|| {
                Error::internal(format!(
                    "Row IDs were not loaded for row-stream fragment {}",
                    fragment.fragment.id()
                ))
            })?;
            let Some(id_span) = id_span else { continue };
            if *id_span.end() < min_key || *id_span.start() > max_key {
                continue;
            }
            let offsets = sequence.mask_to_offset_ranges(&requested);
            if offsets.is_empty() {
                continue;
            }
            let fragment_id = fragment.fragment.id() as u32;
            let offsets = match physical_row_addr_prefilter {
                Some(allowed) => match allowed.get(&fragment_id) {
                    Some(RowAddrSelection::Full) => offsets,
                    Some(RowAddrSelection::Partial(bitmap)) => {
                        FilteredReadStream::intersect_ranges(&offsets, &bitmap_to_ranges(bitmap))
                    }
                    None => continue,
                },
                None => offsets,
            };
            let valid = FilteredReadStream::full_frag_range(
                fragment.num_physical_rows,
                &fragment.deletion_vector,
            );
            let matched = FilteredReadStream::intersect_ranges(&valid, &offsets);
            if !matched.is_empty() {
                rows.insert(fragment_id, matched);
            }
        }
        Ok(FilteredReadInternalPlan {
            rows,
            filters: HashMap::new(),
            scan_range_after_filter: None,
        })
    }

    fn key_array<'a>(
        &self,
        batch: &'a RecordBatch,
        producer: &str,
    ) -> DataFusionResult<&'a arrow_array::PrimitiveArray<UInt64Type>> {
        let keys = batch
            .column_by_name(self.source.key_column)
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "the row-stream {} is missing the '{}' column",
                    producer, self.source.key_column
                ))
            })?;
        keys.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
            DataFusionError::Internal(format!(
                "expected the row-stream column '{}' to be UInt64 but it was {}",
                self.source.key_column,
                keys.data_type()
            ))
        })
    }

    async fn plan_batch(
        &self,
        keys: &arrow_array::PrimitiveArray<UInt64Type>,
    ) -> DataFusionResult<(FilteredReadInternalPlan, FilteredReadOptions)> {
        let compute_timer = self.baseline_metrics.elapsed_compute().timer();
        // Null keys are excluded; attach_columns drops their rows
        let mut batch_keys = if keys.null_count() == 0 {
            RowAddrTreeMap::from_iter(keys.values().iter().copied())
        } else {
            RowAddrTreeMap::from_iter(keys.iter().flatten())
        };
        drop(compute_timer);

        let options = self.source.read_options.clone();
        // Non-stable row IDs encode the physical address too.
        if self.source.key_column == ROW_ADDR || !self.dataset.manifest.uses_stable_row_ids() {
            if let Some(allowed) = options.physical_row_addr_prefilter.as_deref() {
                batch_keys &= allowed;
            }
            let (plan, fragments) = self.plan_batch_from_addresses(&batch_keys).await?;
            Ok((plan, options.with_fragments(Arc::new(fragments))))
        } else {
            let fragments = self.load_stable_row_id_fragments().await?;
            let plan = Self::plan_batch_from_row_ids(
                batch_keys,
                keys,
                fragments,
                options.physical_row_addr_prefilter.as_deref(),
            )?;
            Ok((plan, options))
        }
    }

    /// Read the batch's planned ranges through the same executor as a scan,
    /// returning the rows in storage order, deduplicated, with the key
    /// column included
    fn planned_read(
        &self,
        internal_plan: FilteredReadInternalPlan,
        options: FilteredReadOptions,
        batch_index: u32,
    ) -> DataFusionResult<FilteredReadStream> {
        let fragment_count = self
            .source
            .read_options
            .fragments
            .as_ref()
            .unwrap_or_else(|| self.dataset.fragments())
            .len();
        // Use the full scope as the stride even when this batch reads a subset.
        let priority_offset = batch_index.saturating_mul(fragment_count as u32);
        Ok(FilteredReadStream::try_new(
            self.dataset.clone(),
            options,
            self.global_metrics.clone(),
            internal_plan,
            Some(self.scan_scheduler.clone()),
            Some(self.base_schedulers.clone()),
            Some(priority_offset),
            false,
            self.materialization_context.clone(),
            false,
            self.scan_budget.as_ref().map(ScanBudget::sibling),
        )?)
    }

    fn decode_parallelism(&self) -> usize {
        match self.source.read_options.threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(n) => n,
            FilteredReadThreadingMode::MultiplePartitions(n) => n,
        }
        .max(1)
    }

    /// Align the read rows back to the batch's row order and merge the
    /// fetched columns on
    fn attach_columns(
        &self,
        batch: RecordBatch,
        read_data: MaterializedBlobBatch,
    ) -> DataFusionResult<MaterializedBlobBatch> {
        let _compute_timer = self.baseline_metrics.elapsed_compute().timer();
        let keys = self.key_array(&batch, "input")?;
        let read_keys = self.key_array(read_data.batch(), "read")?;
        let output = attach_read_columns(
            &batch,
            keys,
            read_data.batch(),
            read_keys,
            self.carried_schema.as_ref(),
            self.source.new_fields_schema.as_ref(),
            &self.source.intermediate_output_schema,
        )?;
        Ok(read_data.with_batch(output))
    }

    async fn execute_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        admission: crate::dataset::blob::BlobMaterializationAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        if batch.num_rows() == 0 {
            return Ok(vec![MaterializedBlobBatch::unreserved(
                RecordBatch::new_empty(self.output_schema.clone()),
            )]);
        }
        let (internal_plan, options) = self.plan_batch(self.key_array(&batch, "input")?).await?;
        let read = self.planned_read(internal_plan, options, batch_index)?;
        let read_batches = read.collect_all(decode_parallelism).await?;
        let read_data = MaterializedBlobBatch::concat(&read.output_schema, read_batches)?;
        let attached = self.attach_columns(batch, read_data)?;
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let result = if let Some(output_schema) = &self.source.materialization_output_schema {
            let (batch, reservations) = attached.into_parts();
            reservations.into_iter().fold(
                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                    &self.dataset,
                    output_schema,
                    batch,
                    &self.materialization_context,
                    admission,
                )
                .await?,
                MaterializedBlobBatch::with_reservation,
            )
        } else {
            drop(admission);
            attached
        };
        if let Some(budget) = batch_size_bytes {
            Ok(result.split_by_bytes((budget * 2) as usize)?)
        } else {
            Ok(vec![result])
        }
    }
}

/// Align `read_data` rows back to a keyed batch's row order and merge the
/// fetched columns on.
///
/// `keys` is the row-id-space key of each `batch` row (usually the batch's
/// own key column; a caller that keys by address passes the resolved ids
/// instead) and `read_keys` the key of each `read_data` row, which must be
/// unique. Input rows whose key has no read row — null or stale keys — are
/// DROPPED; duplicate input keys re-expand through the gather. Output
/// columns follow `output_schema`: `carried_schema` names come from `batch`,
/// `new_fields_schema` names from `read_data`.
pub fn attach_read_columns(
    batch: &RecordBatch,
    keys: &arrow_array::PrimitiveArray<UInt64Type>,
    read_data: &RecordBatch,
    read_keys: &arrow_array::PrimitiveArray<UInt64Type>,
    carried_schema: &arrow_schema::Schema,
    new_fields_schema: &arrow_schema::Schema,
    output_schema: &SchemaRef,
) -> DataFusionResult<RecordBatch> {
    // Fast path: one read row per input row with an identical key sequence —
    // already aligned, skip the hash map and the permutation
    if keys.null_count() == 0
        && read_data.num_rows() == batch.num_rows()
        && read_keys.values() == keys.values()
    {
        let new_data = read_data.project_by_schema(new_fields_schema)?;
        let carried = batch.project_by_schema(carried_schema)?;
        return Ok(carried.merge_with_schema(&new_data, output_schema.as_ref())?);
    }

    let key_to_index: HashMap<u64, u32> = read_keys
        .values()
        .iter()
        .enumerate()
        .map(|(index, key)| (*key, index as u32))
        .collect();

    // Sizes differ only when some input keys have no live row (null or
    // stale keys): drop those input rows first
    let (batch, keys) = if read_data.num_rows() != batch.num_rows() {
        let matched: BooleanArray = keys
            .iter()
            .map(|key| key.map(|key| key_to_index.contains_key(&key)))
            .collect();
        let keys = arrow::compute::filter(keys, &matched)?
            .as_primitive::<UInt64Type>()
            .clone();
        (arrow::compute::filter_record_batch(batch, &matched)?, keys)
    } else {
        (batch.clone(), keys.clone())
    };
    if batch.num_rows() == 0 {
        return Ok(RecordBatch::new_empty(output_schema.clone()));
    }

    // Gather the read rows into input order — every remaining key hits
    let indices = UInt32Array::from_iter_values(keys.values().iter().map(|key| key_to_index[key]));
    let new_data = arrow_select::take::take_record_batch(read_data, &indices)?;
    let new_data = new_data.project_by_schema(new_fields_schema)?;
    let carried = batch.project_by_schema(carried_schema)?;
    Ok(carried.merge_with_schema(&new_data, output_schema.as_ref())?)
}

impl DisplayAs for FilteredReadExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if let RowSelector::RowStream(source) = &self.input {
            let columns = source
                .new_fields_schema
                .fields
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let order = if self.options.unordered_row_stream {
                ", output_order=unspecified"
            } else {
                ""
            };
            return match t {
                DisplayFormatType::Default | DisplayFormatType::Verbose => {
                    write!(
                        f,
                        "LanceRead: uri={}, projection=[{}], source=stream({}){order}",
                        self.dataset.data_dir(),
                        columns,
                        source.key_column,
                    )
                }
                DisplayFormatType::TreeRender => {
                    write!(
                        f,
                        "LanceRead\nuri={}\nprojection=[{}]\nsource=stream({}){order}",
                        self.dataset.data_dir(),
                        columns,
                        source.key_column,
                    )
                }
            };
        }
        let columns = projected_column_names(&self.options.projection).join(", ");
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "LanceRead: uri={}, projection=[{}], num_fragments={}, range_before={:?}, range_after={:?}, row_id={}, row_addr={}, full_filter={}, refine_filter={}",
                    self.dataset.data_dir(),
                    columns,
                    self.options
                        .fragments
                        .as_ref()
                        .map(|f| f.len())
                        .unwrap_or(self.dataset.fragments().len()),
                    self.options.scan_range_before_filter,
                    self.options.scan_range_after_filter,
                    self.options.projection.with_row_id,
                    self.options.projection.with_row_addr,
                    self.options
                        .full_filter
                        .as_ref()
                        .map(|i| i.to_string())
                        .unwrap_or("--".to_string()),
                    self.options
                        .refine_filter
                        .as_ref()
                        .map(|i| i.to_string())
                        .unwrap_or("--".to_string()),
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "LanceRead\nuri={}\nprojection=[{}]\nnum_fragments={}\nrange_before={:?}\nrange_after={:?}\nrow_id={}\nrow_addr={}\nfull_filter={}\nrefine_filter={}",
                    self.dataset.data_dir(),
                    columns,
                    self.options
                        .fragments
                        .as_ref()
                        .map(|f| f.len())
                        .unwrap_or(self.dataset.fragments().len()),
                    self.options.scan_range_before_filter,
                    self.options.scan_range_after_filter,
                    self.options.projection.with_row_id,
                    self.options.projection.with_row_addr,
                    self.options
                        .full_filter
                        .as_ref()
                        .map(|i| i.to_string())
                        .unwrap_or("true".to_string()),
                    self.options
                        .refine_filter
                        .as_ref()
                        .map(|i| i.to_string())
                        .unwrap_or("true".to_string()),
                )
            }
        }
    }
}

impl ExecutionPlan for FilteredReadExec {
    fn name(&self) -> &str {
        "FilteredReadExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        if let Some(child) = self.input.child() {
            vec![child]
        } else {
            vec![]
        }
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // Partitioning a row-stream read would create multiple I/O schedulers
        // (RAM heavy); the other selectors have no row input
        vec![false; self.children().len()]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Row-stream reads realign fetched rows to the incoming keys and emit
        // concurrent batches in input order. Row-set inputs only select scan rows.
        vec![
            self.row_stream_input().is_some() && !self.options.unordered_row_stream;
            self.children().len()
        ]
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        // Only a row-stream input bounds the output rows; a row-set input is
        // costed from the fragments it selects from.
        match &self.input {
            RowSelector::AllRows => vec![],
            RowSelector::RowSet(_) => vec![ChildStats::Skip],
            RowSelector::RowStream(_) => vec![ChildStats::At(partition)],
        }
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> datafusion::error::Result<Arc<Statistics>> {
        let partition = args.partition();
        if let RowSelector::RowStream(_) = &self.input {
            // At most one output row per input row, since keys of deleted or
            // missing rows are dropped
            let num_rows = input_stats[0].num_rows.to_inexact();
            return Ok(Arc::new(Statistics {
                num_rows,
                total_byte_size: estimated_total_byte_size(num_rows, self.bytes_per_row),
                ..Statistics::new_unknown(self.schema().as_ref())
            }));
        }
        let fragments = self.options.selected_fragments(&self.dataset);

        let total_rows = if self.options.with_deleted_rows {
            if self.options.scan_range_before_filter.is_some()
                || self.options.scan_range_after_filter.is_some()
            {
                return Ok(Arc::new(Statistics::new_unknown(self.schema().as_ref())));
            }
            let Some(total_rows) = self.retained_physical_row_count(fragments.as_ref()) else {
                return Ok(Arc::new(Statistics::new_unknown(self.schema().as_ref())));
            };
            total_rows
        } else {
            if fragments.iter().any(|f| f.num_rows().is_none()) {
                return Err(DataFusionError::Internal(
                    "Fragments are missing row count stats".to_string(),
                ));
            }
            fragments.iter().map(|f| f.num_rows().unwrap() as u64).sum()
        };
        let total_rows = self
            .options
            .physical_row_addr_prefilter
            .as_ref()
            .and_then(|rows| rows.len())
            .map_or(total_rows, |selected| total_rows.min(selected));

        let Some(filter) = self.options.full_filter.as_ref() else {
            // If there is no filter, we just return the total number of rows (sans any before-filter range)
            // divided by the number of partitions.
            let total_rows =
                if let Some(scan_range_before_filter) = &self.options.scan_range_before_filter {
                    // The range slices the scanned fragments end to end, so the scan emits
                    // the part of it overlapping rows that exist. A range reaching past the
                    // last of those rows yields the rows up to it, not its full width.
                    let end = scan_range_before_filter.end.min(total_rows);
                    end.saturating_sub(scan_range_before_filter.start)
                } else {
                    total_rows
                };

            // Legal here alongside a row-set input, where it limits what the node
            // returns from the rows the index selected.
            let total_rows =
                if let Some(scan_range_after_filter) = &self.options.scan_range_after_filter {
                    let end = scan_range_after_filter.end.min(total_rows);
                    end.saturating_sub(scan_range_after_filter.start)
                } else {
                    total_rows
                };

            let total_rows = if partition.is_some() {
                match self.options.threading_mode {
                    FilteredReadThreadingMode::MultiplePartitions(num_partitions) => {
                        total_rows / num_partitions as u64
                    }
                    // Pretty sure this shouldn't be encountered in practice
                    FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => total_rows,
                }
            } else {
                total_rows
            };

            // An index search, a refine filter or a row-address prefilter can select
            // rows without a full filter expression, so the fragment row count is then
            // only an estimate.
            let nothing_selects = self.input.row_set_plan().is_none()
                && self.options.refine_filter.is_none()
                && self.options.physical_row_addr_prefilter.is_none();
            let num_rows = if nothing_selects {
                Precision::Exact(total_rows as usize)
            } else {
                Precision::Inexact(total_rows as usize)
            };
            return Ok(Arc::new(Statistics {
                num_rows,
                total_byte_size: estimated_total_byte_size(num_rows, self.bytes_per_row),
                ..datafusion::physical_plan::Statistics::new_unknown(self.schema().as_ref())
            }));
        };

        // We could evaluate the indexed filter here but this is still during the planning
        // phase so we want to avoid that.
        //
        // Instead, we create a mock input which is the filtered read (without the filter)
        // and then use DF's FilterExec logic to calculate the statistics (which uses column
        // stats and basic filter shape)

        // Need to add in filter columns even though they aren't part of the projection
        let (read_projection, physical_filter) = self.options.plan_filter(filter)?;
        let read_schema = self
            .options
            .with_fragment_id_schema(public_blob_v2_binary_projection_schema(&read_projection));

        let mock_input = Arc::new(Self::try_new(
            self.dataset.clone(),
            FilteredReadOptions {
                scan_range_after_filter: None,
                refine_filter: None,
                full_filter: None,
                projection: read_projection,
                ..self.options.clone()
            },
            None,
        )?);
        let df_filter_exec = FilterExec::try_new(physical_filter, mock_input)?;
        let mut df_stats =
            Arc::unwrap_or_clone(StatisticsContext::new().compute(&df_filter_exec, args)?);

        // If we have an after-filter range, we should apply it to the stats (the before-filter range
        // is applied in the mock input)
        let total_rows =
            if let Some(scan_range_after_filter) = &self.options.scan_range_after_filter {
                // Saturating: the setters reject an inverted range, but the field
                // is public, so the subtraction could still wrap.
                df_stats.num_rows.min(&Precision::Exact(
                    scan_range_after_filter
                        .end
                        .saturating_sub(scan_range_after_filter.start) as usize,
                ))
            } else {
                df_stats.num_rows
            };
        df_stats.num_rows = total_rows;

        let schema = self.schema();

        // We might have added some columns to the schema so the filter compiles but we drop this
        // columns during the filtered read and they aren't part of the output.  So we need to make
        // sure and drop them from the column stats as well.
        assert_eq!(read_schema.fields.len(), df_stats.column_statistics.len());
        let mut proj_iter = schema.fields.iter().peekable();
        let mut stats_iter = read_schema.fields.iter();
        df_stats.column_statistics.retain(|_| {
            let stats_field = stats_iter.next().unwrap();
            if let Some(proj_field) = proj_iter.peek() {
                if proj_field.name() == stats_field.name() {
                    proj_iter.next();
                    true
                } else {
                    false
                }
            } else {
                false
            }
        });

        // Recompute rather than keep what `FilterExec` derived: that figure covers
        // the filter-only columns we just dropped and predates the range clamp above.
        df_stats.total_byte_size = estimated_total_byte_size(df_stats.num_rows, self.bytes_per_row);

        Ok(Arc::new(df_stats))
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        apply_expression_roots(
            self.options
                .physical_filters
                .iter()
                .map(|(_, physical_filter)| physical_filter),
            f,
        )
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() > 1 {
            Err(DataFusionError::External(
                Error::internal("A FilteredReadExec cannot have two children".to_string()).into(),
            ))
        } else {
            // Rebuild via try_new so the selector and derived state are
            // re-derived from the new child's schema
            let child = children.into_iter().next();
            let rebuilt = Self::try_new(self.dataset.clone(), self.options.clone(), child)
                .map_err(|e| DataFusionError::External(e.into()))?;
            Ok(Arc::new(self.carry_measured_width(rebuilt)))
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let stream = match &self.input {
            RowSelector::RowStream(source) => self.execute_row_stream(source, partition, context),
            _ => Ok(self.obtain_stream(partition, context)),
        }?;

        // Readers can omit the logical schema metadata, while row-stream merges
        // can retain metadata from their input. Normalize once at the execution
        // boundary so every selector satisfies RecordBatchStream's exact schema
        // contract. Rebuilding the batch reuses the arrays without copying them.
        let output_schema = self.schema();
        let batch_schema = output_schema.clone();
        let stream = stream.map(move |batch| {
            let batch = batch?;
            if batch.schema_ref() == &batch_schema {
                return Ok(batch);
            }
            let (_, columns, row_count) = batch.into_parts();
            RecordBatch::try_new_with_options(
                batch_schema.clone(),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(row_count)),
            )
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
        });
        // Measure what the read decodes and record it when the read finishes.
        // A filter, a refine, an index input, a range, a fragment subset or a row
        // address allow-list all mean this read saw a sample. Only an unrestricted
        // read measures the column.
        let representative = self.options.full_filter.is_none()
            && self.options.refine_filter.is_none()
            // Every selector but `AllRows` carries a chosen subset: a row set from
            // an index, or a stream of rows another node already filtered.
            && matches!(self.input, RowSelector::AllRows)
            && self.options.scan_range_before_filter.is_none()
            && self.options.scan_range_after_filter.is_none()
            && !self.options.only_indexed_fragments
            && !self.options.with_deleted_rows
            && self.options.fragments.is_none()
            && self.options.physical_row_addr_prefilter.is_none()
            // Each partition wraps its own slice of the shared task stream and
            // writes the same cache key, so the last one to finish would speak for
            // the column. Only a single-partition read observes all of it.
            && !matches!(
                self.options.threading_mode,
                FilteredReadThreadingMode::MultiplePartitions(_)
            );
        let measured = column_width::measuring(
            stream.boxed(),
            self.dataset.table_state.metadata_cache.clone(),
            self.dataset.manifest().version,
            self.dataset
                .table_state
                .manifest_location
                .e_tag
                .clone()
                .map(Arc::<str>::from),
            output_schema.clone(),
            representative,
        );

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            measured,
        )))
    }

    fn fetch(&self) -> Option<usize> {
        if self.row_stream_input().is_some() {
            return None;
        }
        if self.options.full_filter.is_none() {
            self.options
                .scan_range_before_filter
                .as_ref()
                .map(|range| (range.end - range.start) as usize)
        } else {
            self.options
                .scan_range_after_filter
                .as_ref()
                .map(|range| (range.end - range.start) as usize)
        }
    }

    fn supports_limit_pushdown(&self) -> bool {
        // A limit pushes through to a row-stream input (one output row per
        // input row); the other selectors have no node to push it to
        self.row_stream_input().is_some()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        if self.row_stream_input().is_some() {
            return None;
        }
        // TODO: Support multiple partitions in the future by coordinating limits across partitions
        if matches!(
            self.options.threading_mode,
            FilteredReadThreadingMode::MultiplePartitions(_)
        ) {
            return None;
        }
        let limit = limit?;

        if self.dataset.manifest.uses_stable_row_ids() {
            return None;
        }

        let mut updated_options = self.options.clone();

        if self.options.full_filter.is_none() && self.options.refine_filter.is_none() {
            // A before-filter range trims raw scan positions, which is only valid for
            // an unindexed full scan. With an index_input (e.g. an external row mask or
            // a scalar-index result) the rows are selected by that input, so a pre-range
            // would apply before selection and keep the wrong rows; leave the limit to a
            // node above the read instead.
            if self.options.scan_range_before_filter.is_some()
                || self.options.physical_row_addr_prefilter.is_some()
                || self.index_input().is_some()
            {
                return None;
            }
            updated_options.scan_range_before_filter = Some(0..(limit as u64));
        } else {
            if self.options.scan_range_after_filter.is_some() {
                return None;
            }
            updated_options.scan_range_after_filter = Some(0..(limit as u64));
        }

        match Self::try_new(
            self.dataset.clone(),
            updated_options,
            self.input.row_set_plan().cloned(),
        ) {
            Ok(exec) => Some(Arc::new(self.carry_measured_width(exec))),
            Err(e) => {
                log::warn!(
                    "Failed to create FilteredReadExec for {} with fetch limit: {}",
                    self.dataset.uri(),
                    e
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use datafusion::physical_plan::ChildrenPropertiesMode;
    use datafusion::physical_plan::ReplaceChildrenOptions;
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::index::DatasetIndexExt;
    use arrow::datatypes::{Int32Type, Int64Type};
    use arrow::{
        compute::concat_batches,
        datatypes::{Float32Type, UInt32Type, UInt64Type},
    };
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, Int64Array,
        LargeBinaryArray, ListArray, RecordBatch, RecordBatchIterator, StructArray, UInt32Array,
        cast::AsArray,
    };
    use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields};
    use itertools::Itertools;
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::OnMissing;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::OneShotExec;
    use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_index::{
        IndexType,
        optimize::OptimizeOptions,
        scalar::{ScalarIndexParams, expression::create_filter_plan},
    };
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;
    use tracing_subscriber::{
        Layer,
        layer::{Context, SubscriberExt},
    };

    use crate::{
        dataset::{
            ColumnAlteration, InsertBuilder, NewColumnTransform, WriteDestination, WriteMode,
            WriteParams,
        },
        index::loading::DatasetIndexInternalExt,
        io::exec::scalar_index::ScalarIndexExec,
        utils::test::{DatagenExt, FragmentCount, FragmentRowCount},
    };

    use super::*;

    #[test]
    fn indexed_fragment_window_uses_heaviest_physical_projection() {
        let projection = |ty| {
            let schema = ArrowSchema::new(vec![arrow_schema::Field::new("value", ty, true)]);
            Projection::full(Arc::new(LanceSchema::try_from(&schema).unwrap()))
        };
        let id = projection(DataType::Int64);
        let text = projection(DataType::Utf8);
        let wide = projection(DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", DataType::Int32, true)),
            64,
        ));
        let bytes = 64 << 20;
        let fragments = vec![(&id, Some(262144)); 41];
        // At eight bytes per value plus a validity bit, 31 whole fragments fit.
        assert_eq!(
            indexed_fragment_window(bytes, 128, fragments.iter().copied()),
            31
        );
        assert_eq!(
            indexed_fragment_window(bytes, 7, fragments.iter().copied()),
            7
        );
        assert_eq!(
            indexed_fragment_window(0, 128, fragments.iter().copied()),
            fragment_readahead_for_budget(0)
        );
        let row_ids = id.clone().with_row_id();
        for last in [
            (&text, Some(1)),
            (&wide, Some(1)),
            (&row_ids, Some(1)),
            (&id, None),
            (&id, Some(0)),
            (&id, Some(usize::MAX)),
        ] {
            let mut mixed = fragments.clone();
            *mixed.last_mut().unwrap() = last;
            assert_eq!(indexed_fragment_window(bytes, 128, mixed.into_iter()), 4);
        }
    }

    #[test]
    fn filtered_fragment_window_respects_scan_and_environment_overrides() {
        let schema = ArrowSchema::new(vec![arrow_schema::Field::new("id", DataType::Int64, true)]);
        let id = Projection::full(Arc::new(LanceSchema::try_from(&schema).unwrap()));
        let mut options = FilteredReadOptions::new(id.clone());
        let window = |options: &FilteredReadOptions, env_override, bytes, indexed| {
            options.fragment_window(
                env_override,
                bytes,
                128,
                indexed,
                std::iter::repeat_n((&id, Some(262144)), 41),
            )
        };
        assert_eq!(window(&options, None, 32 << 20, true), 15);
        assert_eq!(window(&options, None, 64 << 20, true), 31);
        assert_eq!(window(&options, None, 64 << 20, false), 4);
        assert_eq!(window(&options, Some(7), 64 << 20, true), 7);
        options = options.with_fragment_readahead(3);
        assert_eq!(window(&options, Some(7), 64 << 20, true), 3);
        options = options.with_fragment_readahead(0);
        assert_eq!(window(&options, Some(7), 64 << 20, true), 1);
    }

    #[derive(Clone, Default)]
    struct MaskToOffsetRangesCounter {
        count: Arc<AtomicUsize>,
    }

    impl<S> Layer<S> for MaskToOffsetRangesCounter
    where
        S: tracing::Subscriber,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _id: &tracing::span::Id,
            _ctx: Context<'_, S>,
        ) {
            if attrs.metadata().name() == "mask_to_offset_ranges" {
                self.count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    struct TestFixture {
        _tmp_path: TempStrDir,
        dataset: Arc<Dataset>,
    }

    /// The test dataset first creates 200 rows and then 200 more, each
    /// with 100 rows per fragment, for a total of 4 fragments.  The column
    /// fully_indexed is indexed on all 4 fragments.  The column partly_indexed
    /// is only indexed on the first 2 fragments.
    ///
    /// The second fragment is then deleted, leaving a gap in the fragment sequence
    /// The third fragment has a deletion file with 50 rows deleted.
    ///
    /// The fragment ids are 0 (values 0..100), 2 (values 250..300), 3 (values 300..400)
    impl TestFixture {
        async fn new() -> Self {
            let tmp_path = TempStrDir::default();

            let mut dataset = gen_batch()
                .col("fully_indexed", array::step::<UInt32Type>())
                .col("partly_indexed", array::step::<UInt64Type>())
                .col("not_indexed", array::step::<UInt32Type>())
                .col(
                    "recheck_idx",
                    array::cycle_utf8_literals(&["cat", "caterpillar", "dog"]),
                )
                .col("vector", array::rand_vec::<Float32Type>(Dimension::from(4)))
                .into_dataset(
                    tmp_path.as_str(),
                    FragmentCount::from(2),
                    FragmentRowCount::from(100),
                )
                .await
                .unwrap();

            dataset
                .create_index(
                    &["fully_indexed"],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["partly_indexed"],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["recheck_idx"],
                    IndexType::NGram,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();

            let new_data = gen_batch()
                .col("fully_indexed", array::step_custom::<UInt32Type>(200, 1))
                .col("partly_indexed", array::step_custom::<UInt64Type>(200, 1))
                .col("not_indexed", array::step_custom::<UInt32Type>(200, 1))
                .into_reader_rows(RowCount::from(100), BatchCount::from(2))
                .try_collect()
                .unwrap();

            let mut dataset =
                InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset.clone())))
                    .with_params(&WriteParams {
                        mode: WriteMode::Append,
                        max_rows_per_file: 100,
                        ..Default::default()
                    })
                    .execute(new_data)
                    .await
                    .unwrap();

            dataset
                .optimize_indices(&OptimizeOptions::new().index_names(vec![
                    "fully_indexed_idx".to_string(),
                    "recheck_idx_idx".to_string(),
                ]))
                .await
                .unwrap();

            dataset
                .delete("fully_indexed >= 100 AND fully_indexed < 250")
                .await
                .unwrap();

            dataset.load_indices().await.unwrap();

            Self {
                _tmp_path: tmp_path,
                dataset: Arc::new(dataset),
            }
        }

        async fn index_input(
            &self,
            options: &FilteredReadOptions,
        ) -> Option<Arc<dyn ExecutionPlan>> {
            if let Some(filter) = &options.full_filter {
                let planner = Planner::new(Arc::new(self.dataset.schema().into()));
                let index_info = self.dataset.scalar_index_info().await.unwrap();
                let filter_plan = create_filter_plan(
                    planner.optimize_expr(filter.clone()).unwrap(),
                    &index_info,
                    true,
                )
                .unwrap();
                if let Some(index_query) = filter_plan.index_query {
                    Some(Arc::new(ScalarIndexExec::new(
                        self.dataset.clone(),
                        index_query,
                        IndexExprResultWireFormat::default(),
                    )))
                } else {
                    None
                }
            } else {
                None
            }
        }

        async fn make_plan(&self, options: FilteredReadOptions) -> FilteredReadExec {
            let index_input = self.index_input(&options).await;
            FilteredReadExec::try_new(self.dataset.clone(), options, index_input).unwrap()
        }

        async fn test_plan(&self, options: FilteredReadOptions, expected: &dyn Array) {
            let index_input = self.index_input(&options).await;
            let plan =
                FilteredReadExec::try_new(self.dataset.clone(), options, index_input).unwrap();

            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let schema = stream.schema();
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();

            let batch = concat_batches(&schema, &batches).unwrap();

            assert_eq!(batch.num_rows(), expected.len());

            let col = batch.column(0);
            assert_eq!(col.as_ref(), expected);
        }

        fn frags(&self, ids: &[u32]) -> Arc<Vec<Fragment>> {
            Arc::new(
                ids.iter()
                    .map(|id| {
                        self.dataset
                            .fragments()
                            .iter()
                            .find(|f| f.id == *id as u64)
                            .unwrap()
                            .clone()
                    })
                    .collect(),
            )
        }

        async fn filter_plan(&self, filter: &str, use_scalar_index: bool) -> FilterPlan {
            let arrow_schema = Arc::new(arrow_schema::Schema::from(self.dataset.schema()));
            let planner = Planner::new(arrow_schema);
            let expr = planner.parse_filter(filter).unwrap();
            let index_info = self.dataset.scalar_index_info().await.unwrap();
            create_filter_plan(
                planner.optimize_expr(expr).unwrap(),
                &index_info,
                use_scalar_index,
            )
            .unwrap()
        }
    }

    async fn dataset_with_bloom_filter_nulls() -> (TempStrDir, Arc<Dataset>) {
        let tmp_path = TempStrDir::default();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "value",
            arrow_schema::DataType::Int32,
            true,
        )]));
        let values: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(1),
            None,
            Some(2),
            None,
            Some(3),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());
        let mut dataset = Dataset::write(reader, tmp_path.as_str(), None)
            .await
            .unwrap();
        dataset
            .create_index(
                &["value"],
                IndexType::BloomFilter,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        (tmp_path, Arc::new(dataset))
    }

    #[rstest]
    #[case::unfiltered(None)]
    #[case::filtered(Some("value > 2"))]
    #[tokio::test]
    async fn test_output_batches_preserve_schema_metadata(#[case] filter: Option<&str>) {
        let tmp_path = TempStrDir::default();
        let metadata = HashMap::from([(
            "embedding_functions".to_string(),
            "[{\"name\":\"test\"}]".to_string(),
        )]);
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![arrow_schema::Field::new(
                "value",
                arrow_schema::DataType::Int32,
                true,
            )],
            metadata.clone(),
        ));
        let batch = arrow_array::record_batch!(("value", Int32, [1, 2, 3, 4]))
            .unwrap()
            .with_schema(schema.clone())
            .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Arc::new(
            Dataset::write(
                reader,
                tmp_path.as_str(),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        assert_eq!(dataset.get_fragments().len(), 2);

        let mut options = FilteredReadOptions::basic_full_read(&dataset);
        if let Some(filter) = filter {
            let arrow_schema = Arc::new(ArrowSchema::from(dataset.schema()));
            let planner = Planner::new(arrow_schema);
            let expr = planner.parse_filter(filter).unwrap();
            options = options.with_filter(Some(expr.clone()), Some(expr)).unwrap();
        }

        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let expected_schema = plan.schema();
        assert_eq!(expected_schema.metadata(), &metadata);
        let batches = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert!(!batches.is_empty());
        assert!(
            batches
                .iter()
                .all(|batch| batch.schema() == expected_schema),
            "output schema metadata was not preserved with filter {filter:?}"
        );
    }

    fn u32s(ranges: Vec<Range<u32>>) -> Arc<dyn Array> {
        Arc::new(UInt32Array::from_iter_values(
            ranges.into_iter().flat_map(|r| r.into_iter()),
        ))
    }

    async fn metadata_pruning_dataset(uses_stable_row_ids: bool) -> (TempStrDir, Arc<Dataset>) {
        let tmp_path = TempStrDir::default();
        let dataset = Arc::new(
            gen_batch()
                .col("value", array::step::<UInt32Type>())
                .into_dataset_with_params(
                    tmp_path.as_str(),
                    FragmentCount::from(4),
                    FragmentRowCount::from(10),
                    Some(WriteParams {
                        max_rows_per_file: 10,
                        enable_stable_row_ids: uses_stable_row_ids,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
        );
        assert_eq!(
            dataset.manifest().uses_stable_row_ids(),
            uses_stable_row_ids
        );
        (tmp_path, dataset)
    }

    fn index_result_input(
        result: IndexExprResult,
        fragments: &[Fragment],
    ) -> Arc<dyn ExecutionPlan> {
        let covered: RoaringBitmap = fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        index_result_input_with_coverage(result, &covered)
    }

    fn index_result_input_with_coverage(
        result: IndexExprResult,
        covered: &RoaringBitmap,
    ) -> Arc<dyn ExecutionPlan> {
        let batch = result
            .serialize(covered, IndexExprResultWireFormat::default())
            .unwrap();
        let schema = batch.schema();
        let index_stream = futures::stream::once(async move { Ok(batch) });
        Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            index_stream,
        ))))
    }

    /// An exact empty index result should finish without opening metadata for any covered
    /// fragment. The invalid file paths are sentinels that make an attempted open fail, turning
    /// the metadata-I/O behavior into a deterministic regression assertion.
    #[rstest]
    #[case::address(false)]
    #[case::stable(true)]
    #[tokio::test]
    async fn test_exact_empty_index_skips_fragment_metadata(#[case] uses_stable_row_ids: bool) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

        let mut fragments = dataset.fragments().as_ref().clone();
        for fragment in &mut fragments {
            fragment.physical_rows = None;
            fragment.files[0].path = "must-not-open.lance".to_string();
            if uses_stable_row_ids {
                fragment.row_id_meta = None;
            }
        }
        let index_input = index_result_input(
            IndexExprResult::exact(RowAddrMask::allow_nothing()),
            &fragments,
        );

        let options =
            FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let batches = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(batches.is_empty());
    }

    /// A sparse non-empty result should only open full metadata for candidate fragments,
    /// regardless of whether the dataset uses stable row ids — the index mask is always
    /// address-domain, so it never needs a fragment's row-id sequence to route candidates,
    /// and must not open the data file or deletion metadata of non-candidate fragments.
    #[rstest]
    #[case::address(false)]
    #[case::stable(true)]
    #[tokio::test]
    async fn test_sparse_index_skips_non_candidate_fragment_metadata(
        #[case] uses_stable_row_ids: bool,
    ) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

        let mut fragments = dataset.fragments().as_ref().clone();
        for fragment in fragments.iter_mut().skip(1) {
            fragment.physical_rows = None;
            fragment.files[0].path = "must-not-open.lance".to_string();
        }
        let candidate: u64 = RowAddress::new_from_parts(0, 3).into();
        let candidates = RowAddrTreeMap::from_iter([candidate]);
        let index_input = index_result_input(
            IndexExprResult::exact(RowAddrMask::from_allowed(candidates)),
            &fragments,
        );

        let options =
            FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();

        assert_eq!(batch["value"].as_primitive::<UInt32Type>().values(), &[3]);
    }

    /// The scan path consumes an address-domain index mask directly: a mask entry
    /// already names its `(fragment_id, offset)`, so routing it is arithmetic. It
    /// must never reach for `RowIdSequence::mask_to_offset_ranges`, which costs
    /// O(segments) per call, even on a stable-row-id dataset.
    /// `subtract_ranges` is the block-list half of index-range routing, used for
    /// every dataset, not only stable-row-id ones.
    #[test]
    fn test_subtract_ranges() {
        let subtract = FilteredReadStream::subtract_ranges;

        // No holes, and holes that miss entirely, leave the ranges alone.
        assert_eq!(subtract(&[0..10], &[]), vec![0..10]);
        assert_eq!(subtract(&[], &[0..10]), Vec::<Range<u64>>::new());
        assert_eq!(subtract(&[2..5], &[0..2, 5..9]), vec![2..5]);

        // A hole inside a range splits it; one covering it removes it.
        assert_eq!(subtract(&[0..10], &[4..6]), vec![0..4, 6..10]);
        assert_eq!(subtract(&[0..10], &[0..10]), Vec::<Range<u64>>::new());
        assert_eq!(subtract(&[0..10], &[2..4, 6..8]), vec![0..2, 4..6, 8..10]);

        // A hole touching an edge trims rather than splits.
        assert_eq!(subtract(&[0..10], &[0..3]), vec![3..10]);
        assert_eq!(subtract(&[0..10], &[7..10]), vec![0..7]);

        // A hole spanning two ranges must still apply to the second one: the
        // first range's pass consumes only the part that overlaps it.
        assert_eq!(subtract(&[0..5, 8..14], &[3..10]), vec![0..3, 10..14]);
        assert_eq!(
            subtract(&[0..5, 6..9, 20..24], &[3..22]),
            vec![0..3, 22..24]
        );

        // Holes past the end of every range contribute nothing.
        assert_eq!(subtract(&[0..5], &[8..9, 20..30]), vec![0..5]);
        assert_eq!(subtract(&[0..5, 8..10], &[12..14]), vec![0..5, 8..10]);
    }

    /// Both halves of `intersect_index_ranges` read the mask's selection for one
    /// fragment directly off the address domain, including the whole-fragment
    /// (`Full`) shortcut on either side.
    #[test]
    fn test_intersect_index_ranges_by_domain() {
        let to_read = vec![0..4u64, 8..12];
        let partial = |offsets: &[u32]| {
            let mut map = RowAddrTreeMap::new();
            for offset in offsets {
                map.insert(u64::from(RowAddress::new_from_parts(7, *offset)));
            }
            map
        };
        let full = || {
            let mut map = RowAddrTreeMap::new();
            map.insert_fragment(7);
            map
        };
        let intersect =
            |mask: &RowAddrMask| FilteredReadStream::intersect_index_ranges(&to_read, 7, mask);

        // Allow-list: nothing for this fragment, everything, or the overlap.
        assert_eq!(
            intersect(&RowAddrMask::from_allowed(RowAddrTreeMap::new())),
            Vec::<Range<u64>>::new()
        );
        assert_eq!(intersect(&RowAddrMask::from_allowed(full())), to_read);
        assert_eq!(
            intersect(&RowAddrMask::from_allowed(partial(&[1, 2, 6, 9, 10]))),
            vec![1..3, 9..11]
        );

        // Block-list: the same three shapes, inverted.
        assert_eq!(
            intersect(&RowAddrMask::from_block(RowAddrTreeMap::new())),
            to_read
        );
        assert_eq!(
            intersect(&RowAddrMask::from_block(full())),
            Vec::<Range<u64>>::new()
        );
        assert_eq!(
            intersect(&RowAddrMask::from_block(partial(&[1, 2, 6, 9, 10]))),
            vec![0..1, 3..4, 8..9, 11..12]
        );

        // Another fragment's entries never affect this one.
        let mut other = RowAddrTreeMap::new();
        other.insert_fragment(8);
        assert_eq!(
            FilteredReadStream::intersect_index_ranges(
                &to_read,
                7,
                &RowAddrMask::from_allowed(other.clone())
            ),
            Vec::<Range<u64>>::new()
        );
        assert_eq!(
            FilteredReadStream::intersect_index_ranges(
                &to_read,
                7,
                &RowAddrMask::from_block(other)
            ),
            to_read
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn test_dense_index_scan_never_consults_row_id_sequence() {
        let (_tmp_path, dataset) = metadata_pruning_dataset(true).await;
        let fragments = dataset.fragments().as_ref().clone();
        let mut addrs = RowAddrTreeMap::new();
        for fragment in &fragments {
            let start = u64::from(RowAddress::new_from_parts(fragment.id as u32, 0));
            let rows = fragment.physical_rows.unwrap() as u64;
            addrs.insert_range(start..start + rows);
        }
        let index_input = index_result_input(
            IndexExprResult::exact(RowAddrMask::from_allowed(addrs)),
            &fragments,
        );
        let options = FilteredReadOptions::basic_full_read(&dataset);
        let read = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let counter = MaskToOffsetRangesCounter::default();
        let subscriber = tracing_subscriber::registry().with(counter.clone());
        let _guard = tracing::subscriber::set_default(subscriber);

        let plan = read
            .get_or_create_plan(Arc::new(TaskContext::default()))
            .await
            .unwrap();

        assert_eq!(counter.count.load(Ordering::Relaxed), 0);
        assert_eq!(plan.rows.iter().count(), 4);
        for (_, selection) in plan.rows.iter() {
            let RowAddrSelection::Partial(offsets) = selection else {
                panic!("dense address-domain plan should contain explicit offsets");
            };
            assert_eq!(offsets.iter().collect_vec(), (0..10).collect_vec());
        }
    }

    /// Pruning must use the upper bound of an inexact result. The lower bound alone contains row
    /// 3, while row 13 is only a possible match in the upper bound and must still be read.
    #[rstest]
    #[case::address(false)]
    #[case::stable(true)]
    #[tokio::test]
    async fn test_refined_index_prunes_from_upper_bound(#[case] uses_stable_row_ids: bool) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

        let mut fragments = dataset.fragments().as_ref().clone();
        for fragment in fragments.iter_mut().skip(2) {
            fragment.physical_rows = None;
            fragment.files[0].path = "must-not-open.lance".to_string();
        }
        // The index mask is always address-domain, regardless of whether the
        // dataset uses stable row ids — only the physical read underneath cares
        // about that distinction.
        let candidate =
            |fragment_id, offset| -> u64 { RowAddress::new_from_parts(fragment_id, offset).into() };
        let definite_row = candidate(0, 3);
        let possible_row = candidate(1, 3);
        let result = IndexExprResult::new(
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([definite_row])),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([definite_row, possible_row])),
        );
        let index_input = index_result_input(result, &fragments);

        let options =
            FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();

        assert_eq!(
            batch["value"].as_primitive::<UInt32Type>().values(),
            &[3, 13]
        );
    }

    #[rstest]
    #[case::no_limit(None, vec![3, 13, 23, 33])]
    #[case::limit_fallback(Some(0..10), vec![3, 13, 23, 33])]
    #[case::offset_fallback(Some(1..10), vec![13, 23, 33])]
    #[case::partial_limit_fallback(Some(0..3), vec![3, 13, 23])]
    #[case::partial_offset_fallback(Some(1..3), vec![13, 23])]
    #[case::first_match(Some(0..1), vec![3])]
    #[tokio::test]
    async fn test_at_least_index_preserves_candidates(
        #[case] scan_range: Option<Range<u64>>,
        #[case] expected_values: Vec<u32>,
        #[values(false, true)] uses_stable_row_ids: bool,
        // Fragments whose match (offset 3) the lower bound guarantees.
        #[values(vec![], vec![0], vec![1, 2, 3])] guaranteed_fragments: Vec<u32>,
    ) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
        // An empty lower bound models untokenizable NGram needles; other results
        // can guarantee a match while leaving further rows to recheck, including
        // rows that come before the guaranteed ones.
        let guaranteed_rows = guaranteed_fragments
            .into_iter()
            .map(|fragment_id| {
                if uses_stable_row_ids {
                    u64::from(fragment_id) * 10 + 3
                } else {
                    RowAddress::new_from_parts(fragment_id, 3).into()
                }
            })
            .collect::<RowAddrTreeMap>();
        let index_input = index_result_input(
            IndexExprResult::at_least(RowAddrMask::from_allowed(guaranteed_rows)),
            dataset.fragments(),
        );
        let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
        let filter = planner.parse_filter("value % 10 = 3").unwrap();
        let filter = planner.optimize_expr(filter).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_filter(None, Some(filter))
            .unwrap();
        if let Some(scan_range) = scan_range {
            options = options.with_scan_range_after_filter(scan_range).unwrap();
        }
        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();
        assert_eq!(
            batch["value"]
                .as_primitive::<UInt32Type>()
                .values()
                .as_ref(),
            expected_values.as_slice()
        );
    }

    /// The guaranteed matches of an `AtLeast` result can serve a limit on their own
    /// only while no row that still needs a recheck comes before them.
    #[rstest]
    #[case::guaranteed_first(0..5, true)]
    #[case::candidates_first(5..10, false)]
    #[tokio::test]
    async fn test_at_least_limit_pushdown_needs_guaranteed_prefix(
        #[case] guaranteed_rows: Range<u64>,
        #[case] is_pushed_down: bool,
        #[values(false, true)] uses_stable_row_ids: bool,
    ) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
        // Fragment 0's row addresses and initial stable row ids are both 0..10.
        let index_input = index_result_input(
            IndexExprResult::at_least(RowAddrMask::from_allowed(RowAddrTreeMap::from(
                guaranteed_rows,
            ))),
            dataset.fragments(),
        );
        let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
        let filter = planner.parse_filter("value < 1000").unwrap();
        let filter = planner.optimize_expr(filter).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_filter(None, Some(filter))
            .unwrap()
            .with_scan_range_after_filter(1..4)
            .unwrap();
        let read = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();

        let plan = read
            .get_or_create_plan(Arc::new(TaskContext::default()))
            .await
            .unwrap();
        assert_eq!(plan.scan_range_after_filter.is_none(), is_pushed_down);

        let stream = read.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();
        assert_eq!(
            batch["value"].as_primitive::<UInt32Type>().values(),
            &[1, 2, 3]
        );
    }

    /// An empty result only eliminates fragments covered by the index. Uncovered fragments must
    /// still be scanned for a complete query, while fast search intentionally omits them.
    #[rstest]
    #[case::address_complete(false, false)]
    #[case::address_fast(false, true)]
    #[case::stable_complete(true, false)]
    #[case::stable_fast(true, true)]
    #[tokio::test]
    async fn test_empty_index_preserves_uncovered_fragments(
        #[case] uses_stable_row_ids: bool,
        #[case] only_indexed_fragments: bool,
    ) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;

        let mut fragments = dataset.fragments().as_ref().clone();
        let covered: RoaringBitmap = fragments
            .iter()
            .take(3)
            .map(|fragment| fragment.id as u32)
            .collect();
        for fragment in fragments.iter_mut().take(3) {
            fragment.physical_rows = None;
            fragment.files[0].path = "must-not-open.lance".to_string();
            if uses_stable_row_ids {
                fragment.row_id_meta = None;
            }
        }
        let index_input = index_result_input_with_coverage(
            IndexExprResult::exact(RowAddrMask::allow_nothing()),
            &covered,
        );

        let mut options =
            FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(fragments));
        if only_indexed_fragments {
            options = options.with_only_indexed_fragments();
        }
        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();

        let expected = if only_indexed_fragments {
            UInt32Array::from(Vec::<u32>::new())
        } else {
            UInt32Array::from((30..40).collect::<Vec<_>>())
        };
        assert_eq!(batch["value"].as_ref(), &expected);
    }

    /// Limit pushdown must not discard an uncovered fragment that the caller
    /// lists before the covered fragment satisfying the limit.  The pushdown
    /// plan only mirrors covered fragments, so swapping it in would drop the
    /// uncovered fragment's rows, which belong first in the caller's order.
    #[rstest]
    #[case::limit(0..2, vec![10, 11])]
    #[case::offset_and_limit(1..3, vec![11, 12])]
    #[tokio::test]
    async fn test_limit_pushdown_keeps_preceding_uncovered_fragments(
        #[case] scan_range: Range<u64>,
        #[case] expected_values: Vec<u32>,
        #[values(false, true)] uses_stable_row_ids: bool,
    ) {
        let (_tmp_path, dataset) = metadata_pruning_dataset(uses_stable_row_ids).await;
        let all_fragments = dataset.fragments().as_ref().clone();
        let fragment = |id: u64| {
            all_fragments
                .iter()
                .find(|fragment| fragment.id == id)
                .unwrap()
                .clone()
        };
        // Uncovered fragment 1 precedes covered fragment 0 in the caller's
        // order; fragment 1 holds values 10..20, fragment 0 holds values 0..10.
        let fragments = Arc::new(vec![fragment(1), fragment(0)]);

        // Exact result covering only fragment 0, where every row matches.
        // (Fragment 0's row addresses and initial stable row ids are both 0..10.)
        let covered = RoaringBitmap::from_iter([0u32]);
        let index_input = index_result_input_with_coverage(
            IndexExprResult::exact(RowAddrMask::from_allowed(RowAddrTreeMap::from(0u64..10))),
            &covered,
        );

        let planner = Planner::new(Arc::new(arrow_schema::Schema::from(dataset.schema())));
        let filter = planner.parse_filter("value < 1000").unwrap();
        let filter = planner.optimize_expr(filter).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_fragments(fragments)
            .with_filter(None, Some(filter))
            .unwrap()
            .with_scan_range_after_filter(scan_range)
            .unwrap();

        let plan = FilteredReadExec::try_new(dataset, options, Some(index_input)).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();

        assert_eq!(
            batch["value"]
                .as_primitive::<UInt32Type>()
                .values()
                .as_ref(),
            expected_values.as_slice(),
            "limit pushdown dropped the uncovered fragment preceding the covered one"
        );
    }

    /// Take-shaped masked reads consolidate their tiny per-fragment batches;
    /// few-fragment and dense masked reads keep per-fragment boundaries.
    #[test_log::test(tokio::test)]
    async fn test_take_shaped_mask_consolidation() {
        // 20 fragments x 2000 rows, value = global row number
        let tmp_path = TempStrDir::default();
        let data = gen_batch()
            .col("value", array::step::<UInt32Type>())
            .into_reader_rows(RowCount::from(2000), BatchCount::from(20));
        let dataset = Arc::new(
            Dataset::write(
                data,
                tmp_path.as_str(),
                Some(WriteParams {
                    max_rows_per_file: 2000,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );

        let mask_input = |addrs: Vec<u64>| -> Arc<dyn ExecutionPlan> {
            let covered: RoaringBitmap = dataset.fragments().iter().map(|f| f.id as u32).collect();
            let batch =
                IndexExprResult::exact(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(addrs)))
                    .serialize(&covered, IndexExprResultWireFormat::default())
                    .unwrap();
            let schema = batch.schema();
            let stream = futures::stream::once(async move { Ok(batch) });
            Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
                schema, stream,
            ))))
        };
        let run = |input: Arc<dyn ExecutionPlan>| {
            let dataset = dataset.clone();
            async move {
                // Pin the batch size so batch-count assertions don't depend
                // on LANCE_DEFAULT_BATCH_SIZE
                let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(2000);
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
                stream.try_collect::<Vec<_>>().await.unwrap()
            }
        };
        let addr = |frag: u32, offset: u32| u64::from(RowAddress::new_from_parts(frag, offset));

        // Take shape: 20 fragments, 2 rows each -> one consolidated batch,
        // rows in fragment order
        let addrs: Vec<u64> = (0..20u32).flat_map(|f| [addr(f, 3), addr(f, 7)]).collect();
        let batches = run(mask_input(addrs)).await;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 40);
        assert_eq!(batches.len(), 1);
        let expected =
            UInt32Array::from_iter_values((0..20u32).flat_map(|f| [f * 2000 + 3, f * 2000 + 7]));
        assert_eq!(batches[0].column(0).as_ref(), &expected);

        // Too few fragments -> inline path, one batch per fragment
        let batches = run(mask_input(vec![addr(0, 3), addr(1, 7)])).await;
        assert_eq!(batches.len(), 2);

        // Dense (2000 planned rows per fragment) -> inline path
        let addrs: Vec<u64> = (0..8u32)
            .flat_map(|f| (0..2000u32).map(move |o| addr(f, o)))
            .collect();
        let batches = run(mask_input(addrs)).await;
        assert_eq!(batches.len(), 8);
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 16000);
    }

    /// Round-trip every interval shape through the arrow wire format and
    /// confirm the endpoints survive. Exercises both
    /// `IndexExprResult::serialize` and `EvaluatedIndex::try_from_arrow`
    /// so the schema names stay in sync.
    #[test]
    fn test_index_expr_result_serialize_roundtrip() {
        use lance_select::{RowAddrMask, RowAddrTreeMap};

        let mk = |rows: &[u64]| RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(rows));

        let mut frags = RoaringBitmap::new();
        frags.insert(0);
        frags.insert(7);

        let cases = vec![
            ("exact", IndexExprResult::exact(mk(&[1, 2, 3]))),
            ("at_most", IndexExprResult::at_most(mk(&[1, 2, 3]))),
            ("at_least", IndexExprResult::at_least(mk(&[1, 2]))),
            // Refined: non-empty lower strictly inside non-universe upper.
            ("refined", IndexExprResult::new(mk(&[1, 2]), mk(&[1, 2, 3]))),
        ];

        for (name, original) in cases {
            let batch = original
                .serialize(&frags, IndexExprResultWireFormat::default())
                .unwrap_or_else(|e| panic!("serialize {name}: {e}"));
            let decoded = EvaluatedIndex::try_from_arrow(&batch)
                .unwrap_or_else(|e| panic!("try_from_arrow {name}: {e}"));

            // The underlying RowAddrTreeMap is PartialEq; compare via mask
            // emptiness + symmetric difference being empty would be more
            // robust, but the canonical builders preserve representation.
            assert_eq!(
                decoded.index_result.lower, original.lower,
                "{name}: lower endpoint changed across batch-trip",
            );
            assert_eq!(
                decoded.index_result.upper, original.upper,
                "{name}: upper endpoint changed across batch-trip",
            );
            assert_eq!(
                decoded.applicable_fragments, frags,
                "{name}: applicable fragments changed across batch-trip",
            );
        }
    }

    #[test_log::test(tokio::test)]
    async fn test_bloom_filter_is_not_null_prefilter() {
        let (_tmp_path, dataset) = dataset_with_bloom_filter_nulls().await;
        let arrow_schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
        let planner = Planner::new(arrow_schema);
        let expr = planner.parse_filter("value IS NOT NULL").unwrap();
        let index_info = dataset.scalar_index_info().await.unwrap();
        let filter_plan =
            create_filter_plan(planner.optimize_expr(expr).unwrap(), &index_info, true).unwrap();
        assert!(
            filter_plan.index_query.is_none(),
            "bloom filter IS NOT NULL should not use an index query"
        );

        let options = FilteredReadOptions::basic_full_read(&dataset).with_filter_plan(filter_plan);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let row_count: usize = batches.iter().map(|batch| batch.num_rows()).sum();

        assert_eq!(row_count, 3);
    }

    #[test_log::test(tokio::test)]
    async fn test_range_no_scalar_index() {
        let fixture = TestFixture::new().await;

        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        // Basic full scan
        fixture
            .test_plan(base_options.clone(), &u32s(vec![0..100, 250..400]))
            .await;

        // Basic range scan (whole dataset, no filter)
        let options = base_options
            .clone()
            .with_scan_range_before_filter(25..125)
            .unwrap();
        fixture
            .test_plan(options, &u32s(vec![25..100, 250..275]))
            .await;

        // Range scan against user-specified fragments
        let options = base_options
            .clone()
            .with_fragments(fixture.frags(&[3, 2]))
            .with_scan_range_before_filter(25..125)
            .unwrap();
        fixture
            .test_plan(options, &u32s(vec![325..400, 250..275]))
            .await;

        // Range scan that goes past the end of the dataset (100 rows
        // requested, only 50 can be returned)
        let options = base_options
            .clone()
            .with_scan_range_before_filter(200..300)
            .unwrap();
        fixture.test_plan(options, &u32s(vec![350..400])).await;

        // Range scan that completely misses the dataset
        let options = base_options
            .clone()
            .with_scan_range_before_filter(300..400)
            .unwrap();
        fixture.test_plan(options, &u32s(vec![])).await;
    }

    /// The reported row count steers DataFusion's `COUNT(*)` folding and its limit
    /// pushdown, so it has to match what the scan emits. `scan_range_before_filter`
    /// slices the scanned fragments end to end, so a range reaching past the last of
    /// those rows yields the rows up to it, not the range's full width.
    #[rstest]
    #[case::no_range(None, None, 250)]
    #[case::within_the_dataset(None, Some(25..125), 100)]
    #[case::past_the_last_row(None, Some(200..300), 50)]
    #[case::starting_past_the_last_row(None, Some(300..400), 0)]
    #[case::past_the_last_row_of_a_fragment_subset(Some(vec![2]), Some(25..125), 25)]
    #[test_log::test(tokio::test)]
    async fn test_range_statistics_match_the_scan(
        #[case] fragment_ids: Option<Vec<u32>>,
        #[case] range: Option<Range<u64>>,
        #[case] expected_rows: usize,
    ) {
        let fixture = TestFixture::new().await;

        let mut options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        if let Some(fragment_ids) = fragment_ids {
            options = options.with_fragments(fixture.frags(&fragment_ids));
        }
        if let Some(range) = range {
            options = options.with_scan_range_before_filter(range).unwrap();
        }

        let plan = fixture.make_plan(options).await;

        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(expected_rows));

        // The estimate is only worth anything if it matches what the scan emits.
        let batches = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let scanned: usize = batches.iter().map(|batch| batch.num_rows()).sum();
        assert_eq!(scanned, expected_rows);
    }

    #[test_log::test(tokio::test)]
    async fn test_batch_size() {
        let fixture = TestFixture::new().await;

        // First, test with the default batch size, which is bigger than any fragment in our
        // test dataset (we have tests for larger batch sizes in python, let's avoid duplicating
        // them here)
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        let plan = fixture.make_plan(base_options.clone()).await;

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
        assert_eq!(batch_sizes, vec![100, 50, 100]);

        // Now, test with a batch size that is smaller than any fragment in our
        // test dataset
        let options = base_options.with_batch_size(35);

        let plan = fixture.make_plan(options).await;

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();

        // Some batches will be smaller because we don't coalesce batches across fragments
        assert_eq!(batch_sizes, vec![35, 35, 30, 35, 15, 35, 35, 30]);
    }

    /// Each execution of a single-partition plan reads every row, however much
    /// of an earlier execution was read.
    #[tokio::test]
    async fn test_reexecuting_reads_every_row() {
        let fixture = TestFixture::new().await;
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset).with_batch_size(35);
        let plan = fixture.make_plan(options).await;

        let mut partial = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        partial.try_next().await.unwrap().unwrap();
        drop(partial);
        for _ in 0..2 {
            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();
            let rows = batches.iter().map(|b| b.num_rows()).sum::<usize>();
            assert_eq!(rows, 250);
        }
    }

    #[test_log::test(tokio::test)]
    async fn test_recheck() {
        let fixture = TestFixture::new().await;

        // First, test with the default batch size, which is bigger than any fragment in our
        // test dataset (we have tests for larger batch sizes in python, let's avoid duplicating
        // them here)
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        let filter_plan = fixture
            .filter_plan("contains(recheck_idx, 'cat')", true)
            .await;

        let options = base_options.clone().with_filter_plan(filter_plan);
        let plan = fixture.make_plan(options).await;

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch_sizes = batches.iter().map(|b| b.num_rows()).collect::<Vec<_>>();
        assert_eq!(batch_sizes, vec![67]);
    }

    #[test_log::test(tokio::test)]
    async fn test_projection() {
        let fixture = Arc::new(TestFixture::new().await);

        // By default we get all columns
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        let check_projection =
            |projection: Option<Projection>, expected_columns: Vec<&'static str>| {
                let fixture = fixture.clone();
                let base_options = base_options.clone();
                async move {
                    let mut options = base_options.clone();
                    if let Some(projection) = projection {
                        options = options.with_projection(projection);
                    }
                    let plan = fixture.make_plan(options).await;

                    let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
                    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
                    for batch in batches {
                        assert_eq!(batch.num_columns(), expected_columns.len());
                        for (i, col) in batch.schema().fields().iter().enumerate() {
                            assert_eq!(col.name(), expected_columns[i]);
                        }
                    }
                }
            };

        check_projection(
            None,
            vec![
                "fully_indexed",
                "partly_indexed",
                "not_indexed",
                "recheck_idx",
                "vector",
            ],
        )
        .await;
        let projection = fixture
            .dataset
            .empty_projection()
            .union_column("fully_indexed", OnMissing::Error)
            .unwrap();
        check_projection(Some(projection), vec!["fully_indexed"]).await;
        let row_id_only = fixture.dataset.empty_projection().with_row_id();
        check_projection(Some(row_id_only), vec!["_rowid"]).await;
        let row_addr_only = fixture.dataset.empty_projection().with_row_addr();
        check_projection(Some(row_addr_only), vec!["_rowaddr"]).await;
        let everything = fixture
            .dataset
            .full_projection()
            .with_row_addr()
            .with_row_id();
        check_projection(
            Some(everything),
            vec![
                "fully_indexed",
                "partly_indexed",
                "not_indexed",
                "recheck_idx",
                "vector",
                "_rowid",
                "_rowaddr",
            ],
        )
        .await;

        // It is an error to scan an empty projection
        let options = base_options
            .clone()
            .with_projection(fixture.dataset.empty_projection());
        let index_input = fixture.index_input(&options).await;
        let Err(Error::InvalidInput { source, .. }) =
            FilteredReadExec::try_new(fixture.dataset.clone(), options, index_input)
        else {
            panic!("Expected an InvalidInput error when given an empty projection");
        };
        assert!(source.to_string().contains("no columns were selected"));
    }

    #[test_log::test(tokio::test)]
    async fn test_filter_no_scalar_index() {
        let fixture = Arc::new(TestFixture::new().await);

        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Basic filter
        let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        fixture
            .test_plan(options, &u32s(vec![75..100, 250..400]))
            .await;

        // Filter matches no rows
        let filter_plan = fixture.filter_plan("not_indexed >= 1000", false).await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![])).await;

        // Filter with before_filter scan range
        let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
        let options = base_options
            .clone()
            .with_scan_range_before_filter(25..125)
            .unwrap()
            .with_filter_plan(filter_plan);
        fixture
            .test_plan(options, &u32s(vec![75..100, 250..275]))
            .await;

        // Filter removes all rows specified by the scan range
        let filter_plan = fixture.filter_plan("not_indexed >= 75", false).await;
        let options = base_options
            .clone()
            .with_scan_range_before_filter(25..50)
            .unwrap()
            .with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![])).await;

        // Can filter on columns with scalar index info, if use_scalar_index is false
        let filter_plan = fixture.filter_plan("fully_indexed >= 200", false).await;
        let options = base_options.clone().with_filter_plan(filter_plan);
        fixture.test_plan(options, &u32s(vec![250..400])).await;
    }

    /// Fragments that share a filter share its `Arc` and one planned physical
    /// filter, so a scan plans the filter once rather than once per fragment
    #[tokio::test]
    async fn test_filter_planned_once_per_scan() {
        let fixture = TestFixture::new().await;
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
            .with_filter_plan(fixture.filter_plan("not_indexed >= 75", false).await);
        let read =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
        let plan = read
            .get_or_create_plan(Arc::new(TaskContext::default()))
            .await
            .unwrap();
        let filters = plan.filters.values().collect::<Vec<_>>();
        assert_eq!(filters.len(), 3);
        assert!(filters.iter().all(|f| Arc::ptr_eq(f, filters[0])));

        let scoped = FilteredReadStream::plan_to_scoped_fragments(
            read.plan.get().unwrap(),
            fixture.dataset.fragments(),
            &fixture.dataset,
            &options,
            FilteredReadStream::make_scan_scheduler(&fixture.dataset, &options),
            FilteredReadStream::make_base_schedulers(&fixture.dataset, &options),
            true,
        )
        .unwrap();
        assert_eq!(scoped.len(), 3);
        let physical_filter = scoped[0].physical_filter.as_ref().unwrap();
        assert!(
            scoped
                .iter()
                .all(|s| Arc::ptr_eq(s.physical_filter.as_ref().unwrap(), physical_filter))
        );
    }

    #[test_log::test(tokio::test)]
    async fn test_filter_scalar_index() {
        let fixture = Arc::new(TestFixture::new().await);

        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        for index in ["fully_indexed", "partly_indexed"] {
            // Basic filter
            let filter_plan = fixture.filter_plan(&format!("{index} >= 200"), true).await;
            let options = base_options.clone().with_filter_plan(filter_plan);
            fixture.test_plan(options, &u32s(vec![250..400])).await;

            let filter_plan = fixture
                .filter_plan(&format!("{index} >= 230 AND {index} < 270"), true)
                .await;
            let options = base_options.clone().with_filter_plan(filter_plan);
            fixture.test_plan(options, &u32s(vec![250..270])).await;

            // Filter with before filter scan range
            let filter_plan = fixture.filter_plan(&format!("{index} < 270"), true).await;
            let options = base_options
                .clone()
                .with_scan_range_before_filter(25..125)
                .unwrap()
                .with_filter_plan(filter_plan);
            fixture
                .test_plan(options, &u32s(vec![25..100, 250..270]))
                .await;

            // Query asks for a subset of columns that does not include the
            // filter columns.
            let filter_plan = fixture.filter_plan(&format!("{index} >= 200"), true).await;
            let options = base_options
                .clone()
                .with_projection(
                    fixture
                        .dataset
                        .empty_projection()
                        .union_column("not_indexed", OnMissing::Error)
                        .unwrap(),
                )
                .with_filter_plan(filter_plan);
            fixture.test_plan(options, &u32s(vec![250..400])).await;
        }
    }

    #[test_log::test(tokio::test)]
    async fn test_filter_empty_batches() {
        let fixture = Arc::new(TestFixture::new().await);

        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        let filter_plan = fixture.filter_plan("not_indexed == 317", false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_batch_size(10);

        let plan = fixture.make_plan(options).await;

        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
    }

    #[test_log::test(tokio::test)]
    async fn test_with_deleted_rows() {
        let fixture = Arc::new(TestFixture::new().await);

        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Basic full scan
        fixture
            .test_plan(
                base_options.clone().with_deleted_rows().unwrap(),
                &u32s(vec![0..100, 200..400]),
            )
            .await;

        // With only row id
        let options = base_options
            .clone()
            .with_deleted_rows()
            .unwrap()
            .with_projection(fixture.dataset.empty_projection().with_row_id());
        let plan = fixture.make_plan(options).await;
        assert_eq!(
            StatisticsContext::new()
                .compute(&plan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Exact(300)
        );
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let num_rows = stream
            .map_ok(|batch| batch.num_rows())
            .try_fold(0, |acc, val| std::future::ready(Ok(acc + val)))
            .await
            .unwrap();
        assert_eq!(num_rows, 300);
        let mut scanner = fixture.dataset.scan();
        scanner.with_row_id().include_deleted_rows();
        assert_eq!(scanner.count_rows().await.unwrap(), 300);

        let mut selected = RowAddrTreeMap::new();
        selected.insert_fragment(2);
        let options = base_options
            .clone()
            .with_deleted_rows()
            .unwrap()
            .with_physical_row_addr_prefilter(Arc::new(selected));
        let plan = fixture.make_plan(options.clone()).await;
        assert_eq!(
            StatisticsContext::new()
                .compute(&plan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Inexact(100)
        );
        fixture.test_plan(options, &u32s(vec![200..300])).await;

        let filter = fixture.filter_plan("not_indexed >= 250", false).await;
        let options = base_options
            .with_deleted_rows()
            .unwrap()
            .with_filter_plan(filter);
        let plan = fixture.make_plan(options.clone()).await;
        assert_eq!(
            StatisticsContext::new()
                .compute(&plan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Inexact(300)
        );
        fixture.test_plan(options, &u32s(vec![250..400])).await;
    }

    /// A stale (not rebuilt after a delete) index hit drops on the live view
    /// and returns as a null-_rowid tombstone with with_deleted_rows
    #[test_log::test(tokio::test)]
    async fn test_with_deleted_rows_stale_index() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Row 220 is deletion-vector-deleted but still in the index
        let filter_plan = fixture.filter_plan("fully_indexed == 220", true).await;

        // Live view: the stale index hit drops
        fixture
            .test_plan(
                base_options.clone().with_filter_plan(filter_plan),
                &u32s(vec![]),
            )
            .await;

        // Physical view: the tombstone returns
        let filter_plan = fixture.filter_plan("fully_indexed == 220", true).await;
        let options = base_options
            .with_deleted_rows()
            .unwrap()
            .with_filter_plan(filter_plan);
        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 1);
        let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
        let values = batch
            .column_by_name("fully_indexed")
            .unwrap()
            .as_primitive::<UInt32Type>();
        assert_eq!(values.value(0), 220);
        let row_ids = batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>();
        assert!(row_ids.is_null(0));
    }

    #[test]
    fn test_dv_to_ranges() {
        let dv = Arc::new(DeletionVector::from_iter(vec![1]));
        let ranges = DvToValidRanges::new(dv.iter().map(|i| i as u64), 2).collect::<Vec<_>>();
        assert_eq!(ranges, vec![0..1]);
    }

    #[rstest]
    #[case::scan(false)]
    #[case::row_stream(true)]
    #[tokio::test]
    async fn test_physical_selection_execution_validation(#[case] row_stream: bool) {
        let fixture = TestFixture::new().await;
        let dataset = fixture.dataset.clone();
        let mut source_options = FilteredReadOptions::new(dataset.empty_projection());
        source_options.projection.with_row_addr = true;
        let source =
            Arc::new(FilteredReadExec::try_new(dataset.clone(), source_options, None).unwrap());
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_physical_row_addr_prefilter(Arc::new(RowAddrTreeMap::from_iter([999])));
        let input = row_stream.then_some(source as Arc<dyn ExecutionPlan>);
        let plan = FilteredReadExec::try_new(dataset, options, input).unwrap();
        let error = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("physical_row_count"), "{error}");
    }

    #[tokio::test]
    async fn test_statistics() {
        let fixture = Arc::new(TestFixture::new().await);

        let full_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        let full_plan = fixture.make_plan(full_options.clone()).await;
        // The fixture's utf8 column is seeded from the decoder's estimate, so the
        // whole row reports a width rather than withdrawing.
        assert_eq!(
            StatisticsContext::new()
                .compute(&full_plan, &StatisticsArgs::new())
                .unwrap()
                .total_byte_size,
            Precision::Inexact(25282)
        );

        // Exclude the variable-width string. The remaining integers and vector
        // use 33 bytes per row, including parent and child validity bits.
        let projection = fixture
            .dataset
            .empty_projection()
            .union_columns(
                ["fully_indexed", "partly_indexed", "not_indexed", "vector"],
                OnMissing::Error,
            )
            .unwrap();
        let base_options = full_options.with_projection(projection);

        let plan = fixture.make_plan(base_options.clone()).await;

        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        // With no filter and no range we have an exact count
        assert_eq!(stats.num_rows, Precision::Exact(250));
        assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

        // A physical selection can exclude rows within a fragment, so the
        // fragment row count is only an upper bound until the read is planned.
        let mut physical_rows = RowAddrTreeMap::new();
        physical_rows.insert_range(0..3);
        let options = base_options
            .clone()
            .with_physical_row_addr_prefilter(Arc::new(physical_rows));
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(3));

        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_fragment(0);
        let plan = fixture
            .make_plan(
                base_options
                    .clone()
                    .with_physical_row_addr_prefilter(Arc::new(full_fragment)),
            )
            .await;
        assert_eq!(
            StatisticsContext::new()
                .compute(&plan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Inexact(100)
        );

        let mut source_options = FilteredReadOptions::new(fixture.dataset.empty_projection());
        source_options.projection.with_row_addr = true;
        let source = fixture.make_plan(source_options).await;
        assert_eq!(
            StatisticsContext::new()
                .compute(&source, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Exact(250)
        );
        let stream_plan = FilteredReadExec::try_new(
            fixture.dataset.clone(),
            base_options
                .clone()
                .with_physical_row_addr_prefilter(Arc::new(RowAddrTreeMap::from_iter([0]))),
            Some(Arc::new(source)),
        )
        .unwrap();
        assert_eq!(
            StatisticsContext::new()
                .compute(&stream_plan, &StatisticsArgs::new())
                .unwrap()
                .num_rows,
            Precision::Inexact(250)
        );

        // An unfiltered scan with a before-filter range still has an exact count.
        let options = base_options
            .clone()
            .with_scan_range_before_filter(25..125)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(100));
        assert_eq!(stats.total_byte_size, Precision::Inexact(3300));

        // A scalar-index input selects rows without any expression being set, so it
        // reaches the no-filter branch above while producing a subset of what the
        // fragments hold. The count there is an upper bound, not a promise.
        let index_filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
        let index_input = fixture
            .index_input(&base_options.clone().with_filter_plan(index_filter_plan))
            .await;
        assert!(index_input.is_some(), "expected a scalar-index input");
        let plan = FilteredReadExec::try_new(
            fixture.dataset.clone(),
            base_options.clone(),
            index_input.clone(),
        )
        .unwrap();
        assert!(plan.options().full_filter.is_none() && plan.options().refine_filter.is_none());
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(250));
        assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

        // A range also caps an index-selected read without a filter expression.
        let options = base_options
            .clone()
            .with_scan_range_after_filter(0..10)
            .unwrap();
        let plan =
            FilteredReadExec::try_new(fixture.dataset.clone(), options, index_input).unwrap();
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(10));
        assert_eq!(stats.total_byte_size, Precision::Inexact(330));

        // `with_deleted_rows` emits the deleted rows as well, so the node produces
        // the fragments' physical rows (300) and not the live ones (250) that
        // `Fragment::num_rows` counts. Reporting the live count would under-report
        // what a join above has to hold.
        let options = base_options.clone().with_deleted_rows().unwrap();
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(300));
        // Keeping deleted rows also adds a nullable row id: 41.125 bytes per row.
        assert_eq!(stats.total_byte_size, Precision::Inexact(12338));

        // A range that starts past the end leaves nothing at all.
        let options = base_options
            .clone()
            .with_scan_range_before_filter(300..400)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Exact(0));
        assert_eq!(stats.total_byte_size, Precision::Inexact(0));

        // With a filter, we don't know the exact count but DF can make some guesses

        // In this case DF recognizes the expression as simple and without column stats it errs on
        // the side of nothing getting filtered out.
        let options = base_options
            .clone()
            .with_filter_plan(fixture.filter_plan("not_indexed >= 200", false).await);
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(250));
        assert_eq!(stats.total_byte_size, Precision::Inexact(8250));

        // In this case DF doesn't recognize the expression as simple and so it assumes a default
        // selectivity of 0.2
        let options = base_options
            .clone()
            .with_filter_plan(fixture.filter_plan("random() < 0.5", false).await);
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(50));
        assert_eq!(stats.total_byte_size, Precision::Inexact(1650));

        // An after-filter range is a limit: the count has to follow the rows the
        // limit leaves, not the rows the unlimited scan would have read.
        let options = base_options
            .clone()
            .with_filter_plan(fixture.filter_plan("random() < 0.5", false).await)
            .with_scan_range_after_filter(0..10)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(10));
        assert_eq!(stats.total_byte_size, Precision::Inexact(330));

        // Filter columns not part of projection, make sure statistics using correct input schema
        let options = base_options
            .clone()
            .with_filter_plan(fixture.filter_plan("not_indexed >= 200", false).await)
            .with_projection(
                fixture
                    .dataset
                    .empty_projection()
                    // Loading a vector here regresses a bug found during development where the input schema
                    // to the filter exec in statistics was incorrect.
                    .union_column("vector", OnMissing::Error)
                    .unwrap(),
            );
        let plan = fixture.make_plan(options).await;
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(250));
        assert_eq!(stats.column_statistics.len(), 1);
        // Only the vector is projected, so only the vector is billed: 16 bytes of
        // values, its own validity bit and one per float, or 16.625 a row.
        // `not_indexed` is read to evaluate the filter but never output.
        assert_eq!(stats.total_byte_size, Precision::Inexact(4157));
    }

    #[test_log::test(tokio::test)]
    async fn test_limit_offset_with_deleted_rows() {
        // This test reproduces the issue from the Python test_limit_offset[stable] failure
        // Create a simple dataset with 10 rows (0-9)
        let tmp_path = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("a", array::step::<UInt32Type>())
            .into_dataset(
                tmp_path.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(10),
            )
            .await
            .unwrap();

        // Delete rows where a > 2 AND a < 7 (should delete a=3,4,5,6)
        // This leaves: a=0,1,2,7,8,9
        dataset.delete("a > 2 AND a < 7").await.unwrap();
        let dataset = Arc::new(dataset);

        // Test offset=3, limit=1 which should return a=7 (the 4th remaining row)
        let base_options = FilteredReadOptions::basic_full_read(&dataset);
        let options = base_options.with_scan_range_before_filter(3..4).unwrap();

        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let batch = concat_batches(&schema, &batches).unwrap();

        // This should return 1 row with a=7
        assert_eq!(
            batch.num_rows(),
            1,
            "Expected 1 row but got {}",
            batch.num_rows()
        );

        if batch.num_rows() > 0 {
            let col = batch.column(0).as_primitive::<UInt32Type>();
            assert_eq!(col.value(0), 7, "Expected a=7 but got a={}", col.value(0));
        }
    }

    #[test]
    fn vector_read_coalesces_nearby_matches_and_preserves_offsets() {
        let mut sparse = vec![0..1, 32..33, 1024..1026];
        assert!(FilteredReadStream::coalesce_vector_ranges(&mut sparse, 8, 128, None).is_none());
        assert_eq!(sparse, [0..1, 32..33, 1024..1026]);

        let last = u64::from(u32::MAX);
        let mut clustered = vec![65..66, 2..3, 17..19, last..last + 1];
        let selected =
            FilteredReadStream::coalesce_vector_ranges(&mut clustered, 8, 128, None).unwrap();
        assert_eq!(clustered, [2..19, 65..66, last..last + 1]);
        assert_eq!(
            selected.iter().collect::<Vec<_>>(),
            [2, 17, 18, 65, u32::MAX]
        );
    }

    #[test]
    fn dispersed_vector_matches_stream_only_across_occupied_windows() {
        let distributed: Vec<_> = (10..640).step_by(100).map(|row| row..row + 1).collect();
        let mut ranges = distributed.clone();
        let selected =
            FilteredReadStream::coalesce_vector_ranges(&mut ranges, 8, 128, Some(640)).unwrap();
        assert_eq!(ranges, [10..611]);
        assert_eq!(
            selected.iter().collect::<Vec<_>>(),
            [10, 110, 210, 310, 410, 510, 610]
        );

        // The same hits are clustered at the start of a larger fragment.
        let mut ranges = distributed.clone();
        assert!(
            FilteredReadStream::coalesce_vector_ranges(&mut ranges, 8, 128, Some(65_536)).is_none()
        );
        assert_eq!(ranges, distributed);
        let mut sparse = vec![0..1, 200..201, 635..636];
        assert!(
            FilteredReadStream::coalesce_vector_ranges(&mut sparse, 8, 128, Some(640)).is_none()
        );
    }

    #[test]
    fn vector_offset_selection_handles_contiguous_gapped_and_nullable_addresses() {
        let selected = RoaringBitmap::from_iter([11, 13, u32::MAX]);
        let base = 7_u64 << 32;
        for offsets in [
            vec![Some(10), Some(11), Some(12), Some(13)],
            vec![Some(10), Some(13), Some(u32::MAX)],
            vec![Some(10), Some(12), Some(11), Some(13)],
            vec![None, Some(13)],
            vec![Some(u32::MAX - 1), Some(u32::MAX)],
            vec![],
        ] {
            let addresses = arrow_array::UInt64Array::from_iter(
                offsets.iter().map(|v| v.map(|row| base + u64::from(row))),
            );
            let actual = FilteredReadStream::vector_offset_mask(&addresses, &selected);
            let expected: Vec<_> = offsets
                .iter()
                .map(|v| v.map(|row| selected.contains(row)))
                .collect();
            assert_eq!(actual.iter().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn test_trim_ranges() {
        let ranges = vec![0..10, 15..25, 30..40];

        assert_eq!(
            FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(0..10)),
            vec![0..10]
        );

        assert_eq!(
            FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(10..15)),
            vec![15..20]
        );

        assert_eq!(
            FilteredReadStream::trim_ranges(ranges.clone(), 0..25, &(15..20)),
            vec![20..25]
        );

        assert_eq!(
            FilteredReadStream::trim_ranges(ranges, 0..25, &(15..25)),
            vec![20..25, 30..35]
        );
    }

    #[test]
    fn test_full_frag_range() {
        let dv = Arc::new(DeletionVector::Set(HashSet::from_iter([
            13, 52, 51, 51, 17,
        ])));
        let ranges = FilteredReadStream::full_frag_range(53, &Some(dv));
        let expected = vec![0..13, 14..17, 18..51];
        assert_eq!(ranges, expected);
    }

    #[rstest]
    #[case::single_outlier(8192, 1, 0, 1)]
    #[case::mixed(8160, 1, 0, 32)]
    #[case::cluster_after_outliers(8160, 1, 64, 0)]
    #[case::cluster_between_outliers(8160, 1, 64, 64)]
    #[case::two_clusters(8064, 2, 64, 64)]
    #[case::four_clusters(8064, 4, 64, 64)]
    #[case::ten_clusters(8064, 10, 64, 64)]
    #[case::sixty_four_clusters(8064, 64, 64, 64)]
    fn test_partial_fragment_ranges_with_distant_offset_and_few_deletions(
        #[case] clustered_rows: u32,
        #[case] run_count: u32,
        #[case] leading: u32,
        #[case] trailing: u32,
    ) {
        const PHYSICAL_ROWS: u32 = 10_000_000;
        let runs = (0..run_count).map(|index| {
            let start = (index + 1) * 100_000;
            let run_len =
                clustered_rows / run_count + u32::from(index < clustered_rows % run_count);
            start..start + run_len
        });
        let before = (0..leading).map(|index| index * 2);
        let after = (0..trailing).map(|index| 9_000_000 + index * 2);
        let mut requested: RoaringBitmap = before
            .clone()
            .chain(runs.clone().flatten())
            .chain(after.clone())
            .collect();
        requested.insert(PHYSICAL_ROWS);
        let first = runs.clone().next().unwrap();
        let deleted_offset = first.start + (first.end - first.start) / 2;
        let deleted = DeletionVector::Set(HashSet::from([deleted_offset]));

        let ranges = RowStreamRead::partial_fragment_ranges(
            &requested,
            u64::from(PHYSICAL_ROWS),
            Some(&deleted),
        );

        let expected = before
            .map(|offset| offset..offset + 1)
            .chain([first.start..deleted_offset, deleted_offset + 1..first.end])
            .chain(runs.skip(1))
            .chain(after.map(|offset| offset..offset + 1))
            .map(|range| u64::from(range.start)..u64::from(range.end))
            .collect::<Vec<_>>();
        assert_eq!(ranges, expected);
    }

    #[test]
    fn test_partial_fragment_ranges_split_short_and_long_runs() {
        let requested: RoaringBitmap = [1, 2, 5, 7, 8, 10]
            .into_iter()
            .chain(100..500)
            .chain([u32::MAX - 1, u32::MAX])
            .collect();
        let deleted = DeletionVector::Set(HashSet::from([0, 2, 4, 7, 10, 100, 499, u32::MAX]));

        let ranges = RowStreamRead::partial_fragment_ranges(
            &requested,
            u64::from(u32::MAX) + 1,
            Some(&deleted),
        );

        assert_eq!(
            ranges,
            vec![
                1..2,
                5..6,
                8..9,
                101..499,
                u64::from(u32::MAX - 1)..u64::from(u32::MAX),
            ]
        );
    }

    fn assert_partial_fragment_ranges(
        requested: &RoaringBitmap,
        physical_rows: u32,
        deleted: &DeletionVector,
    ) {
        let mut expected: Vec<Range<u64>> = Vec::new();
        for offset in requested.iter() {
            if offset >= physical_rows || deleted.contains(offset) {
                continue;
            }
            let start = u64::from(offset);
            if let Some(last) = expected.last_mut().filter(|range| range.end == start) {
                last.end += 1;
            } else {
                expected.push(start..start + 1);
            }
        }

        assert_eq!(
            RowStreamRead::partial_fragment_ranges(
                requested,
                u64::from(physical_rows),
                Some(deleted)
            ),
            expected
        );
    }

    #[rstest]
    #[case::dense_run(128, None, false)]
    #[case::short_run(8191, Some(900_000_001), false)]
    #[case::long_run(65_536, Some(900_000_001), false)]
    #[case::scattered_survivors(8191, Some(900_000_001), true)]
    fn test_partial_fragment_ranges_with_dispersed_bitmap_deletions(
        #[case] run_len: u32,
        #[case] distant: Option<u32>,
        #[case] delete_alternating: bool,
    ) {
        const PHYSICAL_ROWS: u32 = 1_000_000_000;
        let requested: RoaringBitmap = (0..run_len).chain(distant).chain([PHYSICAL_ROWS]).collect();
        let mut bitmap: RoaringBitmap = if delete_alternating {
            (0..run_len).step_by(2).collect()
        } else {
            RoaringBitmap::from_iter([run_len / 2])
        };
        bitmap.extend((0..(6000 - bitmap.len()) as u32).map(|index| 100_000 + index * 166_000));
        assert_eq!(bitmap.len(), 6000);
        assert_partial_fragment_ranges(&requested, PHYSICAL_ROWS, &DeletionVector::Bitmap(bitmap));
    }

    #[rstest]
    #[case::outside_request((100_000..102_048).collect())]
    #[case::alternating_in_request((0..4096).step_by(2).collect())]
    fn test_partial_fragment_ranges_with_large_deletion_set(
        #[case] offsets: HashSet<u32>,
        #[values(false, true)] include_distant: bool,
    ) {
        let requested: RoaringBitmap = if include_distant {
            (0..8191).chain([500_000]).collect()
        } else {
            let dense: RoaringBitmap = (0..4096).collect();
            assert_eq!(dense.statistics().n_array_containers, 1);
            dense
        };
        assert_eq!(offsets.len(), 2048);
        assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
    }

    #[rstest]
    #[case::short_runs(0)]
    #[case::one_above_array_limit(453)]
    #[case::at_array_limit(454)]
    fn test_partial_fragment_ranges_with_bitset_and_set_deletions(#[case] extra_deletions: u32) {
        let requested: RoaringBitmap = (0..910).flat_map(|run| run * 10..run * 10 + 9).collect();
        assert_eq!(requested.len(), 8190);
        assert_eq!(requested.statistics().n_bitset_containers, 1);
        let offsets = (0..910)
            .flat_map(|run| run * 10..run * 10 + 4)
            .chain((0..extra_deletions).map(|run| run * 10 + 4))
            .collect();

        assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
    }

    #[rstest]
    #[case::unpadded(0..0)]
    #[case::padding_in_bitset(11_000..12_000)]
    #[case::padding_in_other_container(100_000..101_000)]
    fn test_partial_fragment_ranges_with_set_deletions_outside_bitset_span(
        #[case] padding: Range<u32>,
    ) {
        let requested: RoaringBitmap = (0..10_920).filter(|offset| offset % 12 < 9).collect();
        assert_eq!(requested.len(), 8190);
        assert_eq!(requested.statistics().n_bitset_containers, 1);
        let offsets = (0..10_920).step_by(3).chain(padding).collect();

        assert_partial_fragment_ranges(&requested, 1_000_000, &DeletionVector::Set(offsets));
    }

    #[test]
    fn test_partial_fragment_ranges_with_bitmap_deletions_and_array_runs() {
        let runs = (0..16u32).map(|index| {
            let start = index * (1 << 20);
            start..start + 4096
        });
        let requested: RoaringBitmap = runs.flatten().collect();
        let layout = requested.statistics();
        assert_eq!(requested.len(), 65_536);
        assert_eq!(layout.n_containers, 16);
        assert_eq!(layout.n_array_containers, 16);

        let deleted: RoaringBitmap = (2048..8048).collect();
        let expected: RoaringBitmap = requested
            .iter()
            .filter(|&offset| !deleted.contains(offset))
            .collect();
        let ranges = RowStreamRead::partial_fragment_ranges(
            &requested,
            1 << 24,
            Some(&DeletionVector::Bitmap(deleted)),
        );

        assert_eq!(ranges, bitmap_to_ranges(&expected));
    }

    #[test]
    fn test_trim_ranges_by_offset() {
        // Test case 1: No skip, take all
        let mut ranges = vec![0..10, 20..30, 40..50];
        let expected = ranges.clone();
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 100);
        assert_eq!(ranges, expected);

        // Test case 2: Skip some, take all remaining
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 5, 100);
        assert_eq!(ranges, vec![5..10, 20..30, 40..50]);

        // Test case 3: Skip first range entirely
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 10, 100);
        assert_eq!(ranges, vec![20..30, 40..50]);

        // Test case 4: Skip into second range
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 15, 100);
        assert_eq!(ranges, vec![25..30, 40..50]);

        // Test case 5: Take limited rows
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 15);
        assert_eq!(ranges, vec![0..10, 20..25]);

        // Test case 6: Skip and take limited
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 5, 10);
        assert_eq!(ranges, vec![5..10, 20..25]);

        // Test case 7: Skip all
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 100, 10);
        assert_eq!(ranges, vec![]);

        // Test case 8: Take 0
        let mut ranges = vec![0..10, 20..30, 40..50];
        FilteredReadStream::trim_ranges_by_offset(&mut ranges, 0, 0);
        assert_eq!(ranges, vec![]);
    }

    #[tokio::test]
    async fn test_with_fetch_limit_pushdown() {
        // Test that with_fetch() properly updates scan ranges for limit pushdown
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Case 1: No filter, no existing scan_range - should set scan_range_before_filter
        {
            let plan = fixture.make_plan(base_options.clone()).await;
            assert_eq!(plan.options().scan_range_before_filter, None);
            assert_eq!(plan.fetch(), None);
            let new_plan = plan.with_fetch(Some(100)).unwrap();
            let new_plan = new_plan.downcast_ref::<FilteredReadExec>().unwrap();
            assert_eq!(new_plan.options().scan_range_before_filter, Some(0..100));
            assert_eq!(new_plan.fetch(), Some(100));
        }

        // Case 2: No filter with existing scan_range_before_filter - should reject (return None)
        {
            let options = base_options
                .clone()
                .with_scan_range_before_filter(50..200)
                .unwrap();
            let plan = fixture.make_plan(options).await;
            assert_eq!(plan.options().scan_range_before_filter, Some(50..200));
            assert_eq!(plan.fetch(), Some(150));

            // Should return None because scan_range_before_filter already exists
            let result = plan.with_fetch(Some(80));
            assert!(result.is_none());
        }

        // Case 3: With filter, no existing scan_range_after_filter - should set scan_range_after_filter
        {
            let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
            let options = base_options.clone().with_filter_plan(filter_plan);
            let plan = fixture.make_plan(options).await;
            assert_eq!(plan.options().scan_range_after_filter, None);
            assert_eq!(plan.fetch(), None);
            let new_plan = plan.with_fetch(Some(50)).unwrap();
            let new_plan = new_plan.downcast_ref::<FilteredReadExec>().unwrap();
            assert_eq!(new_plan.options().scan_range_after_filter, Some(0..50));
            assert_eq!(new_plan.fetch(), Some(50));
        }

        // Case 4: With filter and existing scan_range_after_filter - should reject (return None)
        {
            let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
            let options = base_options
                .clone()
                .with_filter_plan(filter_plan)
                .with_scan_range_after_filter(100..300)
                .unwrap();
            let plan = fixture.make_plan(options).await;
            assert_eq!(plan.options().scan_range_after_filter, Some(100..300));

            // Should return None because scan_range_after_filter already exists
            let result = plan.with_fetch(Some(50));
            assert!(result.is_none());
        }

        // Case 5: Multiple partitions mode - with_fetch should reject pushdown
        {
            let mut options = base_options.clone();
            options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
            let filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
            options = options.with_filter_plan(filter_plan);
            let plan = fixture.make_plan(options).await;
            let result = plan.with_fetch(Some(100));
            assert!(result.is_none());
        }

        // Case 6: None limit value - should be rejected
        {
            let plan = fixture.make_plan(base_options.clone()).await;
            let result = plan.with_fetch(None);
            assert!(result.is_none());
        }

        // Case 7: index_input present with no filter (the external-row-mask
        // plain-scan shape) - with_fetch must reject before-filter pushdown, since
        // the index_input selects the rows and a raw before-filter range would trim
        // scan positions before that selection.
        {
            // Build a real scalar-index input, then attach it to options that carry
            // no filter of their own.
            let index_filter_plan = fixture.filter_plan("fully_indexed < 200", false).await;
            let index_input = fixture
                .index_input(&base_options.clone().with_filter_plan(index_filter_plan))
                .await;
            assert!(index_input.is_some(), "expected a scalar-index input");

            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                base_options.clone(),
                index_input,
            )
            .unwrap();
            assert!(plan.index_input().is_some());
            assert!(plan.options().full_filter.is_none() && plan.options().refine_filter.is_none());

            let result = plan.with_fetch(Some(100));
            assert!(
                result.is_none(),
                "with_fetch must reject before-filter pushdown when index_input is present"
            );
        }
    }

    #[tokio::test]
    async fn test_with_fetch_limit_after_scalar_index_refine_filter() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        let filter_plan = fixture
            .filter_plan("fully_indexed < 50 AND not_indexed >= 10", true)
            .await;
        let options = base_options.with_filter_plan(filter_plan);
        let plan = fixture.make_plan(options).await;

        assert!(plan.index_input().is_some());
        assert!(plan.options().refine_filter.is_some());

        let limited_plan = plan.with_fetch(Some(10)).unwrap();
        let limited_plan = limited_plan.downcast_ref::<FilteredReadExec>().unwrap();
        assert_eq!(limited_plan.options().scan_range_after_filter, Some(0..10));

        let stream = limited_plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let actual_values = get_fully_indexed_values(batches).await;
        assert_eq!(actual_values, (10..20).collect::<Vec<_>>());
    }

    /// Refine-only options must not expose an exact unfiltered row count that
    /// DataFusion could fold into `COUNT(*)`.
    #[tokio::test]
    async fn a_refine_filter_alone_leaves_the_row_count_inexact() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        let unfiltered = fixture.make_plan(base_options.clone()).await;
        let Precision::Exact(rows) = StatisticsContext::new()
            .compute(&unfiltered, &StatisticsArgs::new())
            .unwrap()
            .num_rows
        else {
            panic!("a read with nothing selecting rows knows how many it returns");
        };

        // Public fields can bypass the pairing check in `with_filter` and the
        // proto decoder.
        let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
        let mut options = base_options;
        options.refine_filter = filter_plan.full_expr.clone();
        assert!(options.full_filter.is_none());
        let plan = fixture.make_plan(options).await;
        assert!(
            plan.input.row_set_plan().is_none(),
            "the refine filter has to be the only thing selecting rows here"
        );

        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(rows));
    }

    /// An inverted range is rejected where it is set, and cannot wrap the
    /// subtraction that turns an after-filter range into a row cap.
    #[tokio::test]
    async fn an_inverted_scan_range_is_rejected_not_wrapped() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        // Built field by field because clippy rejects the literal form.
        let inverted = Range {
            start: 100u64,
            end: 50,
        };

        for result in [
            base_options
                .clone()
                .with_scan_range_before_filter(inverted.clone()),
            base_options
                .clone()
                .with_scan_range_after_filter(inverted.clone()),
        ] {
            let error = result.expect_err("an inverted range is not a window over any rows");
            assert!(matches!(error, Error::InvalidInput { .. }));
            let message = error.to_string();
            assert!(
                message.contains("(100)") && message.contains("(50)"),
                "the error should name both bounds, got: {message}"
            );
        }

        // The field is public, so the statistics have to hold without the setter.
        // A filter exercises the separate after-filter subtraction, which must
        // saturate even when validation was bypassed.
        let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
        let mut options = base_options.with_filter_plan(filter_plan);
        options.scan_range_after_filter = Some(inverted);
        let plan = fixture.make_plan(options).await;

        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(stats.num_rows, Precision::Inexact(0));
    }

    #[tokio::test]
    async fn test_limit_pushdown_comprehensive() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Test 1: No index with limit - should pushdown to scan_range_before_filter
        let options = base_options
            .clone()
            .with_scan_range_before_filter(0..100)
            .unwrap();
        let plan = fixture.make_plan(options.clone()).await;
        assert_eq!(plan.options().scan_range_before_filter, Some(0..100));
        assert_eq!(plan.options().scan_range_after_filter, None);
        test_scan_range(&fixture, options, (0..100).collect(), "No index with limit").await;

        // Test 2: Exact match index with limit
        let filter_plan = fixture.filter_plan("fully_indexed < 50", false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(0..25)
            .unwrap()
            .with_batch_size(10);
        let plan = fixture.make_plan(options.clone()).await;
        assert_eq!(plan.options().scan_range_after_filter, Some(0..25));
        assert_eq!(plan.options().scan_range_before_filter, None);
        test_scan_range(
            &fixture,
            options,
            (0..25).collect(),
            "Exact match index with limit",
        )
        .await;

        // Test 3: Regression test for batch boundary bug
        let filter_plan = fixture.filter_plan("not_indexed >= 0", false).await;
        let options = base_options
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(0..250)
            .unwrap()
            .with_batch_size(50);
        let expected_values: Vec<u32> = (0..100).chain(250..400).take(250).collect();
        test_scan_range(
            &fixture,
            options,
            expected_values,
            "Batch boundary regression",
        )
        .await;
    }

    /// Helper to extract fully_indexed column values from batches
    async fn get_fully_indexed_values(batches: Vec<RecordBatch>) -> Vec<u32> {
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("fully_indexed")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::UInt32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Helper to test scan range with expected values
    async fn test_scan_range(
        fixture: &TestFixture,
        options: FilteredReadOptions,
        expected_values: Vec<u32>,
        test_description: &str,
    ) {
        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let actual_values = get_fully_indexed_values(batches).await;
        assert_eq!(
            actual_values, expected_values,
            "Failed test: {}",
            test_description
        );
    }

    /// Helper to compute expected values for scan range tests
    /// Dataset layout: [0..100] deleted:[100..250] [250..400]
    fn compute_range_values(range: Range<u64>) -> Vec<u32> {
        let mut result = Vec::new();
        for pos in range {
            if pos < 100 {
                result.push(pos as u32);
            } else if pos < 250 {
                // Positions 100-249 map to values 250-399
                result.push((250 + (pos - 100)) as u32);
            }
        }
        result
    }

    #[tokio::test]
    async fn test_no_filter_scan_range_before_filter() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Test cases: (scan_range, description)
        let test_cases = vec![
            // Basic cases
            (0..50, "Limit from start"),
            (30..80, "Offset + limit"),
            (0..250, "Limit equals total rows"),
            (0..500, "Limit exceeds total rows"),
            // Edge cases
            (0..1, "Single row"),
            (99..100, "Last row of first fragment"),
            (100..101, "First row of second fragment (deleted area)"),
            (249..250, "Last available row"),
            // Fragment boundaries
            (0..100, "Entire first fragment"),
            (100..200, "Middle of dataset (deleted area)"),
            (50..150, "Across fragment boundary"),
            (90..110, "Around deletion boundary"),
            // Large offsets
            (200..250, "Large offset into second fragment"),
            (240..260, "Near end with overrun"),
            (300..400, "Beyond available data"),
            // Zero-width ranges
            (50..50, "Empty range in data"),
            (150..150, "Empty range in deleted area"),
            (400..400, "Empty range beyond data"),
        ];

        for (range, description) in test_cases {
            let options = base_options
                .clone()
                .with_scan_range_before_filter(range.clone())
                .unwrap();
            let expected = compute_range_values(range);
            test_scan_range(&fixture, options, expected, description).await;
        }
    }

    #[tokio::test]
    async fn test_exact_match_filter_scan_range_after_filter() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Test cases: (filter, scan_range, expected_values, description)
        let test_cases = vec![
            // Basic limit tests with diverse ranges
            (
                "fully_indexed < 100",
                0..50,
                (0..50).collect(),
                "Limit < matches",
            ),
            (
                "fully_indexed < 100",
                20..50,
                (20..50).collect(),
                "Offset + limit within matches",
            ),
            (
                "fully_indexed < 100",
                0..100,
                (0..100).collect(),
                "Limit = matches",
            ),
            (
                "fully_indexed < 50",
                0..200,
                (0..50).collect(),
                "Limit > matches",
            ),
            ("fully_indexed < 100", 0..1, vec![0], "Single row"),
            (
                "fully_indexed < 100",
                99..100,
                vec![99],
                "Last matching row",
            ),
            (
                "fully_indexed < 100",
                5..15,
                (5..15).collect(),
                "Small window",
            ),
            (
                "fully_indexed < 100",
                90..110,
                (90..100).collect(),
                "Range beyond matches",
            ),
            (
                "fully_indexed < 100",
                45..55,
                (45..55).collect(),
                "Mid-range window",
            ),
            (
                "fully_indexed < 100",
                0..10000,
                (0..100).collect(),
                "Huge limit",
            ),
            // Range filter tests with more diverse ranges
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                0..20,
                (50..70).collect(),
                "Range filter with limit",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                10..25,
                (60..75).collect(),
                "Range filter with offset+limit",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                0..30,
                (50..80).collect(),
                "Range filter exact match",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                0..100,
                (50..80).collect(),
                "Range filter limit exceeds",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                0..5,
                (50..55).collect(),
                "First 5 rows",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                25..30,
                (75..80).collect(),
                "Last 5 rows",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                15..16,
                vec![65],
                "Single row middle",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                2..8,
                (52..58).collect(),
                "Small offset window",
            ),
            (
                "fully_indexed >= 50 AND fully_indexed < 80",
                100..200,
                vec![],
                "Offset beyond data",
            ),
            // Boundary tests
            ("fully_indexed = 0", 0..10, vec![0], "Single value at start"),
            (
                "fully_indexed = 99",
                0..10,
                vec![99],
                "Single value at fragment end",
            ),
            (
                "fully_indexed = 250",
                0..10,
                vec![250],
                "Single value at second fragment start",
            ),
            (
                "fully_indexed = 399",
                0..10,
                vec![399],
                "Single value at dataset end",
            ),
            // Empty result tests
            (
                "fully_indexed = 150",
                0..10,
                vec![],
                "No match in deleted range",
            ),
            (
                "fully_indexed > 500",
                0..100,
                vec![],
                "No match beyond data",
            ),
            // Fragment boundary tests with diverse ranges
            (
                "fully_indexed > 200",
                0..100,
                (250..350).collect(),
                "Filter skips deleted fragment",
            ),
            (
                "fully_indexed >= 250",
                0..50,
                (250..300).collect(),
                "Start of second fragment",
            ),
            (
                "fully_indexed >= 350",
                0..100,
                (350..400).collect(),
                "End of second fragment",
            ),
            (
                "fully_indexed < 400",
                200..250,
                (350..400).collect(),
                "Large offset into second fragment",
            ),
            (
                "fully_indexed >= 250",
                0..1,
                vec![250],
                "First row second fragment",
            ),
            (
                "fully_indexed >= 250",
                149..150,
                vec![399],
                "Last row second fragment",
            ),
            (
                "fully_indexed >= 250",
                10..20,
                (260..270).collect(),
                "Small window in second",
            ),
            (
                "fully_indexed >= 250",
                75..100,
                (325..350).collect(),
                "Middle of second fragment",
            ),
            (
                "fully_indexed >= 250",
                100..200,
                (350..400).collect(),
                "End portion of second",
            ),
            (
                "fully_indexed >= 300",
                25..75,
                (325..375).collect(),
                "Mid to late second fragment",
            ),
            // Complex filters with various ranges
            (
                "fully_indexed IN (5, 15, 25, 35, 45)",
                0..10,
                vec![5, 15, 25, 35, 45],
                "IN clause all",
            ),
            (
                "fully_indexed IN (5, 15, 25, 35, 45)",
                0..3,
                vec![5, 15, 25],
                "IN clause first 3",
            ),
            (
                "fully_indexed IN (5, 15, 25, 35, 45)",
                2..4,
                vec![25, 35],
                "IN clause middle 2",
            ),
            (
                "fully_indexed IN (5, 15, 25, 35, 45)",
                1..5,
                vec![15, 25, 35, 45],
                "IN clause skip first",
            ),
            (
                "fully_indexed % 10 = 0",
                0..15,
                vec![
                    0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 250, 260, 270, 280, 290,
                ],
                "Modulo all",
            ),
            (
                "fully_indexed % 10 = 0",
                0..3,
                vec![0, 10, 20],
                "Modulo first 3",
            ),
            (
                "fully_indexed % 10 = 0",
                5..10,
                vec![50, 60, 70, 80, 90],
                "Modulo middle range",
            ),
            (
                "fully_indexed % 10 = 0",
                8..12,
                vec![80, 90, 250, 260],
                "Modulo cross fragment",
            ),
            (
                "fully_indexed % 10 = 0",
                10..15,
                vec![250, 260, 270, 280, 290],
                "Modulo second fragment",
            ),
            (
                "fully_indexed >= 80 AND fully_indexed <= 280",
                0..50,
                vec![
                    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
                    250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265,
                    266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279,
                ],
                "Cross-fragment full",
            ),
            (
                "fully_indexed >= 80 AND fully_indexed <= 280",
                0..10,
                (80..90).collect(),
                "Cross-fragment first 10",
            ),
            (
                "fully_indexed >= 80 AND fully_indexed <= 280",
                15..25,
                vec![95, 96, 97, 98, 99, 250, 251, 252, 253, 254],
                "Cross-fragment boundary",
            ),
            (
                "fully_indexed >= 80 AND fully_indexed <= 280",
                20..40,
                (250..270).collect(),
                "Cross-fragment second only",
            ),
            (
                "fully_indexed >= 80 AND fully_indexed <= 280",
                18..22,
                vec![98, 99, 250, 251],
                "Cross-fragment exact boundary",
            ),
            // Edge cases
            ("fully_indexed < 400", 0..0, vec![], "Zero-width range"),
            (
                "fully_indexed >= 0",
                1000..2000,
                vec![],
                "Huge offset beyond data",
            ),
            (
                "fully_indexed BETWEEN 95 AND 255",
                3..8,
                vec![98, 99, 250, 251, 252],
                "BETWEEN crossing deletion",
            ),
        ];

        for (filter_expr, range, expected, description) in test_cases {
            let filter_plan = fixture.filter_plan(filter_expr, false).await;
            let options = base_options
                .clone()
                .with_filter_plan(filter_plan)
                .with_scan_range_after_filter(range)
                .unwrap();
            test_scan_range(&fixture, options, expected, description).await;
        }
    }

    #[tokio::test]
    async fn test_at_least_match_filter_scan_range_after_filter() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        struct TestCase {
            filter: &'static str,
            scan_range: Range<u64>,
            validate: Box<dyn Fn(Vec<u32>)>,
        }

        let test_cases = vec![
            TestCase {
                filter: "recheck_idx = 'cat'",
                scan_range: 0..30,
                validate: Box::new(|values| {
                    assert!(values.len() <= 30, "Should have at most 30 rows");
                    for val in &values {
                        assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                    }
                }),
            },
            TestCase {
                filter: "recheck_idx = 'cat'",
                scan_range: 10..40,
                validate: Box::new(|values| {
                    assert!(values.len() <= 30, "Should have at most 30 rows");
                    assert!(
                        values[0] > 0,
                        "Should have skipped initial matches due to offset"
                    );
                    for val in &values {
                        assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                    }
                }),
            },
            TestCase {
                filter: "recheck_idx = 'cat' AND fully_indexed < 100",
                scan_range: 0..20,
                validate: Box::new(|values| {
                    assert!(values.len() <= 20, "Should have at most 20 rows");
                    for val in &values {
                        assert!(*val < 100, "Values should be < 100");
                        assert_eq!(*val % 3, 0, "Values should be multiples of 3");
                    }
                }),
            },
        ];

        for test_case in test_cases {
            let filter_plan = fixture.filter_plan(test_case.filter, false).await;
            let options = base_options
                .clone()
                .with_filter_plan(filter_plan)
                .with_scan_range_after_filter(test_case.scan_range)
                .unwrap();

            let plan = fixture.make_plan(options).await;
            let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();
            let values = get_fully_indexed_values(batches).await;
            (test_case.validate)(values);
        }
    }

    #[tokio::test]
    async fn test_edge_cases_limit_pushdown() {
        let fixture = Arc::new(TestFixture::new().await);
        let base_options = FilteredReadOptions::basic_full_read(&fixture.dataset);

        // Test 5.1: Batch boundary test (regression for original bug)
        let filter_plan = fixture.filter_plan("not_indexed >= 0", false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(0..250)
            .unwrap()
            .with_batch_size(24);
        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 250);

        // Test 5.2: Empty result set
        let filter_plan = fixture.filter_plan("fully_indexed < 0", false).await;
        let options = base_options
            .clone()
            .with_filter_plan(filter_plan)
            .with_scan_range_after_filter(0..100)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let num_rows = stream
            .map_ok(|batch| batch.num_rows())
            .try_fold(0, |acc, val| std::future::ready(Ok(acc + val)))
            .await
            .unwrap();
        assert_eq!(num_rows, 0);

        // Test 5.3: Offset + Limit combination
        let options = base_options
            .clone()
            .with_scan_range_before_filter(100..150)
            .unwrap();
        let plan = fixture.make_plan(options).await;
        let stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 50);

        // Due to fragment deletion, rows 100-199 don't exist
        // Row offset 100 starts at fragment 2 which has values 250+
        let all_values: Vec<u32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column_by_name("fully_indexed")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::UInt32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();
        let expected: Vec<u32> = (250..300).collect();
        assert_eq!(all_values, expected);
    }

    #[tokio::test]
    async fn test_metrics_with_limit_partial_fragment() {
        let fixture = TestFixture::new().await;
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset).with_batch_size(10);
        let filtered_read =
            Arc::new(FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap());

        let batches = filtered_read
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .take(3)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 30);

        // Check metrics reflect partial fragment read
        let metrics = filtered_read.metrics().unwrap();

        // Should show approximately 30 rows scanned (might be slightly more due to buffering)
        // But should be significantly less than full fragment (100 rows)
        let rows_scanned = metrics
            .sum_by_name("rows_scanned")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert!(
            (30..100).contains(&rows_scanned),
            "rows_scanned ({}) should be close to limit (30), not full fragment (100)",
            rows_scanned
        );

        // Should show 1 fragment was accessed
        let fragments_scanned = metrics
            .sum_by_name("fragments_scanned")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert_eq!(fragments_scanned, 1);

        let ranges_scanned = metrics
            .sum_by_name("ranges_scanned")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert!(ranges_scanned > 0, "Should have scanned some ranges");

        // Should have some IO metrics
        let iops = metrics
            .sum_by_name("iops")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert!(iops > 0, "Should have recorded IO operations");
    }

    // Reproduces a bug where bytes_read (and iops/requests) stay at 0 when a filter matches
    // no rows. io_metrics.record is only called inside inspect_ok on the output batch stream,
    // so when the filter produces zero output batches, the I/O that did occur is never counted.
    #[tokio::test]
    async fn test_io_metrics_recorded_when_filter_matches_no_rows() {
        let fixture = TestFixture::new().await;
        // not_indexed values in the fixture go up to ~400; this filter matches nothing
        let filter_plan = fixture.filter_plan("not_indexed > 10000", false).await;
        let options =
            FilteredReadOptions::basic_full_read(&fixture.dataset).with_filter_plan(filter_plan);
        let filtered_read =
            Arc::new(FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap());

        let batches = filtered_read
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|b| b.num_rows()).sum::<usize>(),
            0,
            "filter should match no rows"
        );

        let metrics = filtered_read.metrics().unwrap();

        let rows_scanned = metrics
            .sum_by_name("rows_scanned")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert!(
            rows_scanned > 0,
            "rows_scanned ({}) should be > 0: data was read even though filter matched nothing",
            rows_scanned
        );

        let bytes_read = metrics
            .sum_by_name("bytes_read")
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert!(
            bytes_read > 0,
            "bytes_read ({}) should be > 0: io_metrics.record is only called when output batches \
             are produced, so bytes_read stays 0 even though I/O occurred",
            bytes_read
        );
    }

    /// Test that direct execution gives the same result as get_plan + execute_with_plan
    #[test_log::test(tokio::test)]
    async fn test_plan_batch_trip() {
        let fixture = TestFixture::new().await;
        let ctx = Arc::new(TaskContext::default());

        // Test with filter
        let filter_plan = fixture.filter_plan("fully_indexed = 50", true).await;
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
            .with_filter_plan(filter_plan.clone());

        // Path 1: Direct execution (no plan provided)
        let index_input = fixture.index_input(&options).await;
        let exec1 =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input)
                .unwrap();
        let stream1 = exec1.execute(0, ctx.clone()).unwrap();
        let schema1 = stream1.schema();
        let batches1 = stream1.try_collect::<Vec<_>>().await.unwrap();
        let result1 = concat_batches(&schema1, &batches1).unwrap();

        // Path 2: Get plan first, then create new exec with plan via with_plan
        let index_input = fixture.index_input(&options).await;
        let exec2 =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input)
                .unwrap();
        let plan = exec2.get_or_create_plan(ctx.clone()).await.unwrap();

        // Create new exec and use with_plan to set the plan
        let index_input = fixture.index_input(&options).await;
        let exec3 =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), index_input)
                .unwrap()
                .with_plan(plan)
                .await
                .unwrap();
        let stream3 = exec3.execute(0, ctx.clone()).unwrap();
        let schema3 = stream3.schema();
        let batches3 = stream3.try_collect::<Vec<_>>().await.unwrap();
        let result3 = concat_batches(&schema3, &batches3).unwrap();

        // Results should match
        assert_eq!(result1.num_rows(), result3.num_rows());
        assert_eq!(result1.schema(), result3.schema());
        for i in 0..result1.num_columns() {
            assert_eq!(result1.column(i).as_ref(), result3.column(i).as_ref());
        }

        // Test with range scan
        let options = FilteredReadOptions::basic_full_read(&fixture.dataset)
            .with_scan_range_before_filter(10..50)
            .unwrap();

        // Path 1: Direct execution
        let exec1 =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
        let stream1 = exec1.execute(0, ctx.clone()).unwrap();
        let schema1 = stream1.schema();
        let batches1 = stream1.try_collect::<Vec<_>>().await.unwrap();
        let result1 = concat_batches(&schema1, &batches1).unwrap();

        // Path 2: Get plan, then create new exec with_plan
        let exec2 =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();
        let plan = exec2.get_or_create_plan(ctx.clone()).await.unwrap();

        let exec3 = FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None)
            .unwrap()
            .with_plan(plan)
            .await
            .unwrap();
        let stream3 = exec3.execute(0, ctx.clone()).unwrap();
        let schema3 = stream3.schema();
        let batches3 = stream3.try_collect::<Vec<_>>().await.unwrap();
        let result3 = concat_batches(&schema3, &batches3).unwrap();

        // Results should match
        assert_eq!(result1.num_rows(), result3.num_rows());
        for i in 0..result1.num_columns() {
            assert_eq!(result1.column(i).as_ref(), result3.column(i).as_ref());
        }
    }

    /// Verify that executing with target_partitions=1 produces the same results as the default
    /// context and does not panic. This is a regression guard for the parallelism cap.
    #[test_log::test(tokio::test)]
    async fn test_target_partitions_cap_produces_correct_results() {
        use datafusion::prelude::SessionConfig;

        let fixture = TestFixture::new().await;

        let options = FilteredReadOptions::basic_full_read(&fixture.dataset);
        let plan =
            FilteredReadExec::try_new(fixture.dataset.clone(), options.clone(), None).unwrap();

        // Execute with default context (high thread count)
        let default_ctx = Arc::new(TaskContext::default());
        let stream = plan.execute(0, default_ctx).unwrap();
        let schema = stream.schema();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        let default_result = concat_batches(&schema, &batches).unwrap();

        // Execute fresh plan with target_partitions=1
        let plan2 = FilteredReadExec::try_new(fixture.dataset.clone(), options, None).unwrap();
        let low_ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::default().with_target_partitions(1)),
        );
        let stream2 = plan2.execute(0, low_ctx).unwrap();
        let schema2 = stream2.schema();
        let batches2 = stream2.try_collect::<Vec<_>>().await.unwrap();
        let capped_result = concat_batches(&schema2, &batches2).unwrap();

        assert_eq!(default_result.num_rows(), capped_result.num_rows());
    }

    // Row-stream selector tests

    mod row_stream {
        use super::*;
        use arrow_array::types::Int32Type;
        use arrow_array::{Float32Array, LargeBinaryArray, StringArray, UInt64Array};
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
        use datafusion::physical_plan::ExecutionPlanProperties;
        use datafusion::physical_plan::sorts::sort::SortExec;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_datafusion::exec::OneShotExec;
        use rstest::rstest;

        use crate::blob::{BlobArrayBuilder, blob_field};
        use crate::dataset::fragment::tests::demand_row_ids::{
            fixture as row_id_fixture, lineage_reads,
        };
        use crate::dataset::{Dataset, WriteParams};
        use crate::utils::test::NoContextTestFixture;
        use lance_core::datatypes::BlobHandling;

        struct TakeFixture {
            dataset: Arc<Dataset>,
            _tmp_dir: TempStrDir,
        }

        /// 30 rows across 3 fragments with columns i, s, and struct{x, y}
        async fn take_fixture_with_metadata(
            stable_row_ids: bool,
            metadata: HashMap<String, String>,
        ) -> TakeFixture {
            let struct_fields = Fields::from(vec![
                Arc::new(ArrowField::new("x", DataType::Int32, false)),
                Arc::new(ArrowField::new("y", DataType::Int32, false)),
            ]);
            let schema = Arc::new(ArrowSchema::new_with_metadata(
                vec![
                    ArrowField::new("i", DataType::Int32, false),
                    ArrowField::new("s", DataType::Utf8, false),
                    ArrowField::new("struct", DataType::Struct(struct_fields.clone()), false),
                ],
                metadata,
            ));
            let batches: Vec<RecordBatch> = (0..3)
                .map(|batch_id| {
                    let value_range = batch_id * 10..batch_id * 10 + 10;
                    RecordBatch::try_new(
                        schema.clone(),
                        vec![
                            Arc::new(Int32Array::from_iter_values(value_range.clone())),
                            Arc::new(StringArray::from_iter_values(
                                value_range.clone().map(|v| format!("s-{v}")),
                            )),
                            Arc::new(arrow_array::StructArray::new(
                                struct_fields.clone(),
                                vec![
                                    Arc::new(Int32Array::from_iter(value_range.clone())),
                                    Arc::new(Int32Array::from_iter(value_range)),
                                ],
                                None,
                            )),
                        ],
                    )
                    .unwrap()
                })
                .collect();

            let tmp_dir = TempStrDir::default();
            let uri = tmp_dir.as_str();
            let params = WriteParams {
                max_rows_per_file: 10,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            };
            let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
            Dataset::write(reader, uri, Some(params)).await.unwrap();
            TakeFixture {
                dataset: Arc::new(Dataset::open(uri).await.unwrap()),
                _tmp_dir: tmp_dir,
            }
        }

        async fn take_fixture(stable_row_ids: bool) -> TakeFixture {
            take_fixture_with_metadata(stable_row_ids, HashMap::new()).await
        }

        /// Wrap batches of (payload, key) rows into an input plan
        fn rows_input(batches: Vec<RecordBatch>) -> Arc<dyn ExecutionPlan> {
            let schema = batches[0].schema();
            let stream = futures::stream::iter(batches.into_iter().map(Ok));
            let stream = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
            Arc::new(OneShotExec::new(stream))
        }

        fn take_plan(
            dataset: &Arc<Dataset>,
            input: Arc<dyn ExecutionPlan>,
            columns: &[&str],
        ) -> Result<FilteredReadExec> {
            let projection = dataset
                .empty_projection()
                .union_columns(columns, OnMissing::Error)
                .unwrap();
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(input),
            )
        }

        fn take_plan_sized(
            dataset: &Arc<Dataset>,
            input: Arc<dyn ExecutionPlan>,
            columns: &[&str],
            batch_size: u32,
        ) -> Result<FilteredReadExec> {
            let projection = dataset
                .empty_projection()
                .union_columns(columns, OnMissing::Error)
                .unwrap();
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::new(projection).with_batch_size(batch_size),
                Some(input),
            )
        }

        async fn run(plan: &FilteredReadExec) -> Vec<RecordBatch> {
            plan.execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }

        #[rstest]
        #[case::row_ids(true)]
        #[case::row_addresses(false)]
        #[tokio::test]
        async fn row_stream_loads_only_for_id_mapping(#[case] stable_ids: bool) {
            let (_dir, dataset) = row_id_fixture(true).await;
            let dataset = Arc::new(dataset);
            let fragments = dataset.get_fragments();
            let keys = [Some(14_u64), None, Some(2), Some(13), Some(2)].map(|id| {
                id.map(|id| {
                    if stable_ids {
                        id
                    } else {
                        RowAddress::new_from_parts(
                            fragments[id as usize / 12].id() as u32,
                            id as u32 % 12,
                        )
                        .into()
                    }
                })
            });
            let key_column = if stable_ids { ROW_ID } else { ROW_ADDR };
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                key_column,
                DataType::UInt64,
                true,
            )]));
            let input =
                RecordBatch::try_new(schema, vec![Arc::new(UInt64Array::from(keys.to_vec()))])
                    .unwrap();
            let input = rows_input(vec![input]);
            let options = FilteredReadOptions::basic_full_read(&dataset);
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            dataset.table_state.object_store.io_stats_incremental();
            let batches = run(&plan).await;
            let batch = concat_batches(&plan.schema(), &batches).unwrap();
            assert_eq!(
                batch["i"].as_primitive::<Int32Type>().values().as_ref(),
                [14, 2, 2]
            );
            let stats = dataset.table_state.object_store.io_stats_incremental();
            for fragment in fragments {
                assert_eq!(
                    lineage_reads(&stats, &fragment) > 0,
                    stable_ids,
                    "{stats:?}"
                );
            }
        }

        #[rstest]
        #[case::unique(vec![Some(14_u64), None, Some(2), Some(13)], vec![(2, 2), (14, 0)])]
        #[case::duplicate(vec![Some(14_u64), None, Some(2), Some(13), Some(2)], vec![(2, 2), (2, 4), (14, 0)])]
        #[tokio::test]
        async fn unordered_row_stream_keeps_occurrence_payload(
            #[case] keys: Vec<Option<u64>>,
            #[case] expected: Vec<(i32, u32)>,
        ) {
            let (_dir, dataset) = row_id_fixture(true).await;
            let dataset = Arc::new(dataset);
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new(ROW_ID, DataType::UInt64, true),
                ArrowField::new("occurrence", DataType::UInt32, false),
            ]));
            let input = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt64Array::from(keys.clone())),
                    Arc::new(UInt32Array::from_iter_values(0..keys.len() as u32)),
                ],
            )
            .unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset);
            options.unordered_row_stream = true;
            let read =
                FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
            assert_eq!(read.maintains_input_order(), [false]);
            assert!(read.properties().output_ordering().is_none());
            let batches = run(&read).await;
            let result = concat_batches(&read.schema(), &batches).unwrap();
            let mut pairs: Vec<_> = result["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    result["occurrence"]
                        .as_primitive::<arrow_array::types::UInt32Type>()
                        .values()
                        .iter()
                        .copied(),
                )
                .collect();
            pairs.sort_unstable();
            assert_eq!(pairs, expected);
        }

        #[rstest]
        #[case::retain_ordering(true, false)]
        #[case::remap_and_keep_prefix(false, false)]
        #[case::retain_key_ordering(true, true)]
        #[case::drop_missing_leading_key(false, true)]
        #[tokio::test]
        async fn row_stream_preserves_ordering_properties(
            #[case] retain_row_id: bool,
            #[case] order_by_row_id_first: bool,
        ) {
            let fixture = take_fixture(false).await;
            let batch = arrow_array::record_batch!(
                ("_rowid", UInt64, [2, 0, 1]),
                ("payload", Float32, [1.0, 3.0, 2.0])
            )
            .unwrap();
            let input = rows_input(vec![batch]);
            let columns = if order_by_row_id_first {
                [ROW_ID, "payload"]
            } else {
                ["payload", ROW_ID]
            };
            let ordering =
                LexOrdering::new(columns.iter().map(|name| {
                    PhysicalSortExpr::new_default(col(name, &input.schema()).unwrap())
                }))
                .unwrap();
            let sorted = Arc::new(SortExec::new(ordering, input.clone()));
            let mut projection = fixture
                .dataset
                .empty_projection()
                .union_column("i", OnMissing::Error)
                .unwrap();
            projection.with_row_id = retain_row_id;
            let plan = Arc::new(
                FilteredReadExec::try_new(
                    fixture.dataset.clone(),
                    FilteredReadOptions::new(projection),
                    Some(sorted),
                )
                .unwrap(),
            );
            assert_eq!(plan.maintains_input_order(), vec![true]);

            let expected = LexOrdering::new(
                columns
                    .iter()
                    .take_while(|name| **name != ROW_ID || retain_row_id)
                    .map(|name| PhysicalSortExpr::new_default(col(name, &plan.schema()).unwrap()))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(plan.properties().output_ordering(), expected.as_ref());

            // Replacing the input must not leave stale ordering properties.
            let rebuilt = plan
                .replace_children(
                    vec![input],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .unwrap();
            assert!(rebuilt.output_ordering().is_none());
            assert_eq!(rebuilt.maintains_input_order(), vec![true]);

            let scan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::basic_full_read(&fixture.dataset),
                None,
            )
            .unwrap();
            assert!(scan.maintains_input_order().is_empty());
            assert!(scan.properties().output_ordering().is_none());
        }

        #[rstest]
        #[case::aligned(false, HashMap::new())]
        #[case::reordered(
            true,
            HashMap::from([("input_only".to_string(), "true".to_string())])
        )]
        #[tokio::test]
        async fn row_stream_output_preserves_plan_schema_metadata(
            #[case] reordered: bool,
            #[case] input_metadata: HashMap<String, String>,
        ) {
            let dataset_metadata = HashMap::from([(
                "embedding_functions".to_string(),
                "[{\"name\":\"test\"}]".to_string(),
            )]);
            let fixture = take_fixture_with_metadata(false, dataset_metadata.clone()).await;
            let addr = |frag: u64, off: u64| (frag << 32) | off;
            let keys = if reordered {
                vec![addr(1, 0), addr(0, 0)]
            } else {
                vec![addr(0, 0), addr(0, 1)]
            };
            let input_schema = Arc::new(ArrowSchema::new_with_metadata(
                vec![
                    ArrowField::new("payload", DataType::Float32, false),
                    ArrowField::new(ROW_ADDR, DataType::UInt64, false),
                ],
                input_metadata,
            ));
            let input = RecordBatch::try_new(
                input_schema,
                vec![
                    Arc::new(Float32Array::from(vec![0.5, 1.5])),
                    Arc::new(UInt64Array::from(keys)),
                ],
            )
            .unwrap();

            let plan = take_plan(&fixture.dataset, rows_input(vec![input]), &["i"]).unwrap();
            let expected_schema = plan.schema();
            assert_eq!(expected_schema.metadata(), &dataset_metadata);
            let batches = run(&plan).await;

            assert!(!batches.is_empty());
            assert!(
                batches
                    .iter()
                    .all(|batch| batch.schema() == expected_schema),
                "row-stream output did not match the plan schema for reordered={reordered}"
            );
        }

        /// A sparse plan constructs fragment handles only for the fragments
        /// it selects, keeping their candidate-list position as priority —
        /// no metadata is loaded or retained for unselected fragments
        #[tokio::test]
        async fn sparse_plan_scopes_only_selected_fragments() {
            let fixture = take_fixture(false).await;
            let dataset = &fixture.dataset;
            let descriptors = dataset.fragments().clone();
            assert_eq!(descriptors.len(), 3);

            let mut rows = BTreeMap::new();
            rows.insert(2u32, vec![0u64..5]);
            let plan = FilteredReadInternalPlan {
                rows,
                filters: HashMap::new(),
                scan_range_after_filter: None,
            };
            let options = FilteredReadOptions::basic_full_read(dataset);
            let scheduler = FilteredReadStream::make_scan_scheduler(dataset, &options);
            let base_schedulers = FilteredReadStream::make_base_schedulers(dataset, &options);

            let scoped = FilteredReadStream::plan_to_scoped_fragments(
                &plan,
                &descriptors,
                dataset,
                &options,
                scheduler,
                base_schedulers,
                true,
            )
            .unwrap();
            assert_eq!(scoped.len(), 1);
            assert_eq!(scoped[0].fragment.id(), 2);
            assert_eq!(scoped[0].priority, 2);
        }

        /// Fragment reads planned for one scan carry the same base scheduler
        /// cache, so files on another base (a shallow clone) share one
        /// scheduler instead of building one per opened file
        #[tokio::test]
        async fn scoped_fragments_share_one_scheduler_per_base() {
            let fixture = take_fixture(false).await;
            let mut source = fixture.dataset.as_ref().clone();
            source
                .tags()
                .create("to_clone", source.version().version)
                .await
                .unwrap();
            let clone_dir = TempStrDir::default();
            let cloned = Arc::new(
                source
                    .shallow_clone(&clone_dir, "to_clone", None)
                    .await
                    .unwrap(),
            );
            let descriptors = cloned.fragments().clone();
            assert_eq!(descriptors.len(), 3);
            assert!(
                descriptors
                    .iter()
                    .all(|frag| frag.files.iter().all(|file| file.base_id.is_some()))
            );

            let rows = descriptors
                .iter()
                .map(|frag| (frag.id as u32, vec![0u64..10]))
                .collect::<BTreeMap<_, _>>();
            let plan = FilteredReadInternalPlan {
                rows,
                filters: HashMap::new(),
                scan_range_after_filter: None,
            };
            let options = FilteredReadOptions::basic_full_read(&cloned);
            let scheduler = FilteredReadStream::make_scan_scheduler(&cloned, &options);
            let base_schedulers = FilteredReadStream::make_base_schedulers(&cloned, &options);
            let scoped = FilteredReadStream::plan_to_scoped_fragments(
                &plan,
                &descriptors,
                &cloned,
                &options,
                scheduler,
                base_schedulers.clone(),
                true,
            )
            .unwrap();
            assert_eq!(scoped.len(), 3);

            for scoped_fragment in &scoped {
                scoped_fragment
                    .fragment
                    .open(cloned.schema(), scoped_fragment.frag_read_config())
                    .await
                    .unwrap();
            }
            assert_eq!(base_schedulers.num_cached_bases(), 1);
        }

        /// Output preserves the input's row order, duplicates, and payload
        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR)]
        #[case::by_row_id(false, ROW_ID)]
        #[case::stable_by_row_addr(true, ROW_ADDR)]
        #[case::stable_by_row_id(true, ROW_ID)]
        #[tokio::test]
        async fn take_preserves_order_dups_and_payload(
            #[case] stable_row_ids: bool,
            #[case] key: &str,
        ) {
            let fixture = take_fixture(stable_row_ids).await;

            // Stable row ids are assigned sequentially on write, so the id of
            // row `i` is `i`; without them id == address
            let addr = |frag: u64, off: u64| (frag << 32) | off;
            let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
                vec![21, 3, 15, 21, 0]
            } else {
                vec![
                    addr(2, 1), // i = 21
                    addr(0, 3), // i = 3
                    addr(1, 5), // i = 15
                    addr(2, 1), // i = 21 (duplicate)
                    addr(0, 0), // i = 0
                ]
            };
            let expected_i: Vec<i32> = vec![21, 3, 15, 21, 0];

            let input_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("payload", DataType::Float32, false),
                ArrowField::new(key, DataType::UInt64, true),
            ]));
            let payload: Vec<f32> = (0..keys.len()).map(|v| v as f32 * 0.5).collect();
            let batch = RecordBatch::try_new(
                input_schema.clone(),
                vec![
                    Arc::new(Float32Array::from(payload.clone())),
                    Arc::new(UInt64Array::from(keys.clone())),
                ],
            )
            .unwrap();
            let batches = vec![batch.slice(0, 3), batch.slice(3, 2)];

            let plan = take_plan(&fixture.dataset, rows_input(batches), &["s", "i"]).unwrap();
            assert!(plan.row_stream_input().is_some());
            // Input columns, then new fields; the unrequested key is stripped
            assert_eq!(
                plan.schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
                vec!["payload", "i", "s"]
            );

            let result = run(&plan).await;
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].num_rows(), 5);
            let result = concat_batches(&plan.schema(), &result).unwrap();

            let i_col = result.column_by_name("i").unwrap();
            assert_eq!(
                i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
                &expected_i[..]
            );
            let s_col = result.column_by_name("s").unwrap().as_string::<i32>();
            for (row, i) in expected_i.iter().enumerate() {
                assert_eq!(s_col.value(row), format!("s-{i}"));
            }
            let payload_col = result
                .column_by_name("payload")
                .unwrap()
                .as_primitive::<Float32Type>();
            assert_eq!(payload_col.values(), &payload[..]);
        }

        #[tokio::test]
        async fn blob_take_reserves_one_complete_duplicate_expanded_output() {
            let tmp_dir = TempStrDir::default();
            let first_payload = vec![0x11; 1024];
            let second_payload = vec![0x22; 1024];
            let mut blobs = BlobArrayBuilder::new(2);
            blobs.push_bytes(&first_payload).unwrap();
            blobs.push_bytes(&second_payload).unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![blob_field("blob", false)]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
            let dataset = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    tmp_dir.as_str(),
                    Some(WriteParams {
                        data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                        max_rows_per_file: 1,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let first = 0_u64;
            let second = 1_u64 << 32;
            let mut keys = vec![first; 100];
            keys.push(second);
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ADDR,
                DataType::UInt64,
                false,
            )]));
            let input = RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))])
                .unwrap();
            let projection = dataset
                .empty_projection()
                .union_columns(["blob"], OnMissing::Error)
                .unwrap()
                .with_blob_handling(BlobHandling::AllBinary);
            let plan = FilteredReadExec::try_new(
                dataset,
                FilteredReadOptions::new(projection)
                    .with_batch_size(101)
                    .with_materialization_readahead_bytes(512),
                Some(rows_input(vec![input])),
            )
            .unwrap();

            let batches = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                run(&plan).await
            })
            .await
            .expect("row-stream blob materialization must make progress");
            let output = concat_batches(&plan.schema(), &batches).unwrap();
            assert!(
                plan.materialization_context.peak_reserved_bytes()
                    >= (101 * first_payload.len()) as u64
            );
            let blobs = output
                .column_by_name("blob")
                .unwrap()
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .unwrap();
            assert_eq!(blobs.len(), 101);
            assert!(
                blobs
                    .iter()
                    .take(100)
                    .all(|value| value == Some(first_payload.as_slice()))
            );
            assert_eq!(blobs.value(100), second_payload.as_slice());
        }

        /// Tiny input batches merge up to the target and oversized ones pass
        /// through whole, preserving order across the boundaries
        #[tokio::test]
        async fn take_coalesces_input_to_batch_size() {
            let fixture = take_fixture(false).await;

            let addr = |frag: u64, off: u64| (frag << 32) | off;
            let keys: Vec<u64> = vec![
                addr(2, 3), // i = 23
                addr(0, 1), // i = 1
                addr(1, 4), // i = 14
                addr(0, 7), // i = 7
                addr(2, 0), // i = 20
                addr(1, 1), // i = 11
                addr(0, 2), // i = 2
            ];
            let expected_i: Vec<i32> = vec![23, 1, 14, 7, 20, 11, 2];
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ADDR,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(
                input_schema.clone(),
                vec![Arc::new(UInt64Array::from(keys.clone()))],
            )
            .unwrap();

            let assert_batches =
                |result: Vec<RecordBatch>, schema: SchemaRef, expected_sizes: Vec<usize>| {
                    assert_eq!(
                        result.iter().map(|b| b.num_rows()).collect::<Vec<_>>(),
                        expected_sizes
                    );
                    let merged = concat_batches(&schema, &result).unwrap();
                    let i_col = merged.column_by_name("i").unwrap();
                    assert_eq!(
                        i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
                        &expected_i[..]
                    );
                };

            // Seven one-row batches merge whenever the buffer reaches 3 rows
            let tiny = (0..7).map(|i| batch.slice(i, 1)).collect::<Vec<_>>();
            let plan = take_plan_sized(&fixture.dataset, rows_input(tiny), &["i"], 3).unwrap();
            assert_batches(run(&plan).await, plan.schema(), vec![3, 3, 1]);

            // One oversized batch passes through whole — never split
            let plan =
                take_plan_sized(&fixture.dataset, rows_input(vec![batch.clone()]), &["i"], 3)
                    .unwrap();
            assert_batches(run(&plan).await, plan.schema(), vec![7]);

            // A large batch flushes the partial buffer and passes through
            let mixed = vec![batch.slice(0, 2), batch.slice(2, 5)];
            let plan = take_plan_sized(&fixture.dataset, rows_input(mixed), &["i"], 3).unwrap();
            assert_batches(run(&plan).await, plan.schema(), vec![2, 5]);

            // A batch that would push the buffer past the target flushes it
            // first, so merged batches never exceed the target
            let pairs = vec![
                batch.slice(0, 2),
                batch.slice(2, 2),
                batch.slice(4, 2),
                batch.slice(6, 1),
            ];
            let plan = take_plan_sized(&fixture.dataset, rows_input(pairs), &["i"], 3).unwrap();
            assert_batches(run(&plan).await, plan.schema(), vec![2, 2, 3]);

            // Mixed sizes: small batches merge without overshooting, and a
            // batch at the target after a partial buffer passes through whole
            let mixed = vec![
                batch.slice(0, 1),
                batch.slice(1, 1),
                batch.slice(2, 2),
                batch.slice(4, 3),
            ];
            let plan = take_plan_sized(&fixture.dataset, rows_input(mixed), &["i"], 3).unwrap();
            assert_batches(run(&plan).await, plan.schema(), vec![2, 2, 3]);
        }

        /// Storage-ordered input exercises the aligned fast path
        #[rstest]
        #[case::by_row_addr(ROW_ADDR)]
        #[case::by_row_id(ROW_ID)]
        #[tokio::test]
        async fn take_aligned_input_fast_path(#[case] key: &str) {
            let fixture = take_fixture(false).await;

            let addr = |frag: u64, off: u64| (frag << 32) | off;
            let keys: Vec<u64> = vec![
                addr(0, 0), // i = 0
                addr(0, 3), // i = 3
                addr(1, 5), // i = 15
                addr(2, 1), // i = 21
                addr(2, 9), // i = 29
            ];
            let expected_i: Vec<i32> = vec![0, 3, 15, 21, 29];

            let input_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("payload", DataType::Float32, false),
                ArrowField::new(key, DataType::UInt64, true),
            ]));
            let payload: Vec<f32> = (0..keys.len()).map(|v| v as f32 * 0.5).collect();
            let batch = RecordBatch::try_new(
                input_schema,
                vec![
                    Arc::new(Float32Array::from(payload.clone())),
                    Arc::new(UInt64Array::from(keys)),
                ],
            )
            .unwrap();

            let plan = take_plan(&fixture.dataset, rows_input(vec![batch]), &["i"]).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(result.num_rows(), 5);
            let i_col = result.column_by_name("i").unwrap();
            assert_eq!(
                i_col.as_primitive::<arrow::datatypes::Int32Type>().values(),
                &expected_i[..]
            );
            let payload_col = result
                .column_by_name("payload")
                .unwrap()
                .as_primitive::<Float32Type>();
            assert_eq!(payload_col.values(), &payload[..]);
        }

        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR, false)]
        #[case::by_row_id(false, ROW_ID, false)]
        #[case::stable_by_row_addr(true, ROW_ADDR, false)]
        #[case::explicit_scope(false, ROW_ADDR, true)]
        #[tokio::test]
        async fn take_skips_unrequested_fragment_metadata(
            #[case] stable_row_ids: bool,
            #[case] key: &str,
            #[case] explicit_scope: bool,
        ) {
            let fixture = take_fixture(stable_row_ids).await;
            let mut dataset = fixture.dataset.as_ref().clone();
            let manifest = Arc::make_mut(&mut dataset.manifest);
            let unrelated = &mut Arc::make_mut(&mut manifest.fragments)[1];
            // Looking up this fragment's physical row count would open its file.
            unrelated.physical_rows = None;
            unrelated.files[0].path = "must-not-open.lance".to_string();
            let dataset = Arc::new(dataset);

            let input = arrow_array::record_batch!((
                key,
                UInt64,
                vec![
                    u64::from(RowAddress::new_from_parts(2, 1)),
                    u64::from(RowAddress::new_from_parts(0, 3)),
                ]
            ))
            .unwrap();
            let projection = dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap();
            let mut options = FilteredReadOptions::new(projection);
            if explicit_scope {
                let fragments = dataset.fragments().iter().rev().cloned().collect();
                options = options.with_fragments(Arc::new(fragments));
            }
            let plan =
                FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();

            assert_eq!(
                result["i"]
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values(),
                &[21, 3]
            );
        }

        /// A fragment-scoped take reads from the scoped fragments only; keys
        /// pointing outside the scope drop like stale rows
        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR)]
        #[case::by_row_id(false, ROW_ID)]
        #[case::stable_by_row_addr(true, ROW_ADDR)]
        #[case::stable_by_row_id(true, ROW_ID)]
        #[tokio::test]
        async fn take_scoped_to_fragments(#[case] stable_row_ids: bool, #[case] key: &str) {
            let fixture = take_fixture(stable_row_ids).await;
            let subset = Arc::new(vec![fixture.dataset.fragments()[1].clone()]);

            let addr = |frag: u64, off: u64| (frag << 32) | off;
            // i = 12 inside the scoped fragment, i = 3 outside the scope
            let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
                vec![12, 3]
            } else {
                vec![addr(1, 2), addr(0, 3)]
            };
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                key,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))])
                .unwrap();

            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection).with_fragments(subset),
                Some(rows_input(vec![batch])),
            )
            .unwrap();

            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(result.num_rows(), 1);
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.value(0), 12);
        }

        /// A physical selection further narrows row-stream keys within each fragment.
        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR)]
        #[case::by_row_id(false, ROW_ID)]
        #[case::stable_by_row_addr(true, ROW_ADDR)]
        #[case::stable_by_row_id(true, ROW_ID)]
        #[tokio::test]
        async fn take_intersects_physical_selection(
            #[case] stable_row_ids: bool,
            #[case] key: &str,
        ) {
            let fixture = take_fixture(stable_row_ids).await;
            let addr = |frag: u64, off: u64| (frag << 32) | off;
            // Rows 3 and 21 are inside the physical selection. Row 8 is in a
            // selected fragment but outside its range, and row 15 is in an
            // unselected fragment.
            let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
                vec![3, 8, 21, 15]
            } else {
                vec![addr(0, 3), addr(0, 8), addr(2, 1), addr(1, 5)]
            };
            let input_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("score", DataType::Float32, false),
                ArrowField::new(key, DataType::UInt64, true),
            ]));
            let input = RecordBatch::try_new(
                input_schema,
                vec![
                    Arc::new(Float32Array::from(vec![0.9, 0.8, 0.7, 0.6])),
                    Arc::new(UInt64Array::from(keys)),
                ],
            )
            .unwrap();

            let mut physical_rows = RowAddrTreeMap::new();
            physical_rows.insert_range(addr(0, 2)..addr(0, 5));
            physical_rows.insert_range(addr(2, 0)..addr(2, 2));
            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection)
                    .with_physical_row_addr_prefilter(Arc::new(physical_rows)),
                Some(rows_input(vec![input])),
            )
            .unwrap();

            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(
                result
                    .column_by_name("i")
                    .unwrap()
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values(),
                &[3, 21]
            );
            assert_eq!(
                result
                    .column_by_name("score")
                    .unwrap()
                    .as_primitive::<Float32Type>()
                    .values(),
                &[0.9, 0.7]
            );
        }

        #[rstest]
        #[case::sparse(false, true)]
        #[case::dense(true, true)]
        #[case::stale_offsets(false, false)]
        #[tokio::test]
        async fn take_physical_selection_with_deletions(
            #[case] is_dense: bool,
            #[case] has_allowlist: bool,
        ) {
            const ROWS_PER_FRAGMENT: u32 = 11_000;
            let batch = arrow_array::record_batch!((
                "i",
                Int32,
                (0..3 * ROWS_PER_FRAGMENT as i32).collect::<Vec<_>>()
            ))
            .unwrap();
            let schema = batch.schema();
            let reader = RecordBatchIterator::new([Ok(batch)], schema);
            let params = WriteParams {
                max_rows_per_file: ROWS_PER_FRAGMENT as usize,
                ..Default::default()
            };
            let mut dataset = Dataset::write(reader, "memory://", Some(params))
                .await
                .unwrap();
            dataset
                .delete("i = 2 OR (i >= 22000 AND i % 2 = 0)")
                .await
                .unwrap();
            let dataset = Arc::new(dataset);
            let fragments = dataset.get_fragments();
            for (fragment, is_bitmap) in [(&fragments[0], false), (&fragments[2], true)] {
                let deleted = fragment.get_deletion_vector().await.unwrap().unwrap();
                assert!(matches!(
                    (deleted.as_ref(), is_bitmap),
                    (DeletionVector::Set(_), false) | (DeletionVector::Bitmap(_), true)
                ));
            }

            let addr = |fragment, offset| u64::from(RowAddress::new_from_parts(fragment, offset));
            let addresses = [
                Some(addr(2, 3)),
                Some(addr(0, 3)),
                Some(addr(0, 2)), // deleted from a set
                None,
                Some(addr(1, 1)),                 // outside fragment scope
                Some(addr(0, 8)),                 // outside the allowlist
                Some(addr(2, ROWS_PER_FRAGMENT)), // stale offset in a live fragment
                Some(addr(9, 0)),                 // stale fragment
                Some(addr(0, 3)),                 // duplicate
            ];
            let end = if is_dense { ROWS_PER_FRAGMENT } else { 7 };
            let offsets = (0..end).rev();
            let set_offsets = 100..if is_dense { 356 } else { 100 };
            let keys: Vec<_> = addresses
                .into_iter()
                .chain(offsets.clone().map(|offset| Some(addr(2, offset))))
                .chain(set_offsets.clone().map(|offset| Some(addr(0, offset))))
                .collect();
            let scores = (0..keys.len() as u32).collect::<Vec<_>>();
            let input =
                arrow_array::record_batch!((ROW_ADDR, UInt64, keys), ("score", UInt32, scores))
                    .unwrap();
            let projection = dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap();
            let scope = vec![
                dataset.fragments()[2].clone(),
                dataset.fragments()[0].clone(),
            ];
            let mut options = FilteredReadOptions::new(projection)
                .with_batch_size(2 * ROWS_PER_FRAGMENT)
                .with_fragments(Arc::new(scope));
            if has_allowlist {
                let mut allowed = RowAddrTreeMap::from_iter([addr(1, 1)]);
                allowed.insert_range(addr(0, 2)..addr(0, 6));
                allowed.insert_range(addr(0, 100)..addr(0, 356));
                allowed.insert_range(addr(2, 1)..addr(2, ROWS_PER_FRAGMENT));
                options = options.with_physical_row_addr_prefilter(Arc::new(allowed));
            }
            let plan =
                FilteredReadExec::try_new(dataset, options, Some(rows_input(vec![input]))).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let mut expected_prefix = vec![(22_003, 0), (3, 1)];
            if !has_allowlist {
                expected_prefix.push((8, 5));
            }
            expected_prefix.push((3, 8));
            let expected_i = expected_prefix
                .iter()
                .map(|&(value, _)| value)
                .chain(
                    offsets
                        .clone()
                        .filter(|offset| offset % 2 == 1)
                        .map(|offset| 22_000 + offset as i32),
                )
                .chain(set_offsets.clone().map(|offset| offset as i32))
                .collect::<Vec<_>>();
            let expected_scores = expected_prefix
                .iter()
                .map(|&(_, score)| score)
                .chain(
                    offsets
                        .enumerate()
                        .filter(|(_, offset)| offset % 2 == 1)
                        .map(|(index, _)| (addresses.len() + index) as u32),
                )
                .chain(
                    (addresses.len() as u32 + end)
                        ..(addresses.len() as u32 + end + set_offsets.len() as u32),
                )
                .collect::<Vec<_>>();
            assert_eq!(
                result["i"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values(),
                &expected_i
            );
            assert_eq!(
                result["score"]
                    .as_primitive::<arrow_array::types::UInt32Type>()
                    .values(),
                &expected_scores
            );
        }

        /// A batch whose keys span the whole id range but hit only two rows:
        /// the span prefilter must not misread coverage as membership
        #[tokio::test]
        async fn take_stable_ids_wide_key_span() {
            let fixture = take_fixture(true).await;
            // Last row of the last fragment, first row of the first: every
            // fragment's span overlaps, only two rows match
            let keys: Vec<u64> = vec![29, 0];
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ID,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))])
                .unwrap();

            let plan = take_plan(&fixture.dataset, rows_input(vec![batch]), &["i"]).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.values(), &[29, 0]);
        }

        /// Identity flags: requested-but-missing columns are synthesized,
        /// carried ones kept, unrequested carried ones stripped
        #[rstest]
        #[case::unstable(false)]
        #[case::stable(true)]
        #[tokio::test]
        async fn take_identity_flags(#[case] stable_row_ids: bool) {
            let fixture = take_fixture(stable_row_ids).await;
            let addr = |frag: u64, off: u64| (frag << 32) | off;

            let ids: Vec<u64> = if stable_row_ids {
                vec![21, 3]
            } else {
                vec![addr(2, 1), addr(0, 3)]
            };
            let expected_addrs: Vec<u64> = vec![addr(2, 1), addr(0, 3)];
            let expected_i: Vec<i32> = vec![21, 3];
            let id_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ID,
                DataType::UInt64,
                true,
            )]));
            let id_batch =
                RecordBatch::try_new(id_schema, vec![Arc::new(UInt64Array::from(ids.clone()))])
                    .unwrap();

            // Keep the carried _rowid and synthesize _rowaddr
            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap()
                .with_row_id()
                .with_row_addr();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(rows_input(vec![id_batch.clone()])),
            )
            .unwrap();
            assert_eq!(
                plan.schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
                vec![ROW_ID, "i", ROW_ADDR]
            );
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let id_col = result
                .column_by_name(ROW_ID)
                .unwrap()
                .as_primitive::<arrow::datatypes::UInt64Type>();
            assert_eq!(id_col.values(), &ids[..]);
            let addr_col = result
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<arrow::datatypes::UInt64Type>();
            assert_eq!(addr_col.values(), &expected_addrs[..]);
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.values(), &expected_i[..]);

            // Synthesize _rowaddr but strip the unrequested carried _rowid
            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap()
                .with_row_addr();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(rows_input(vec![id_batch.clone()])),
            )
            .unwrap();
            assert_eq!(
                plan.schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
                vec!["i", ROW_ADDR]
            );
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let addr_col = result
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<arrow::datatypes::UInt64Type>();
            assert_eq!(addr_col.values(), &expected_addrs[..]);

            // Address-keyed input, synthesize _rowid (the reverse direction)
            let addr_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ADDR,
                DataType::UInt64,
                true,
            )]));
            let addr_batch = RecordBatch::try_new(
                addr_schema,
                vec![Arc::new(UInt64Array::from(expected_addrs.clone()))],
            )
            .unwrap();
            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap()
                .with_row_id();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(rows_input(vec![addr_batch])),
            )
            .unwrap();
            assert_eq!(
                plan.schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
                vec!["i", ROW_ID]
            );
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let id_col = result
                .column_by_name(ROW_ID)
                .unwrap()
                .as_primitive::<arrow::datatypes::UInt64Type>();
            assert_eq!(id_col.values(), &ids[..]);

            // Fetch nothing, synthesize only (the AddRowAddrExec shape)
            let projection = fixture
                .dataset
                .empty_projection()
                .with_row_id()
                .with_row_addr();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(rows_input(vec![id_batch])),
            )
            .unwrap();
            assert_eq!(
                plan.schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
                vec![ROW_ID, ROW_ADDR]
            );
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let addr_col = result
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<arrow::datatypes::UInt64Type>();
            assert_eq!(addr_col.values(), &expected_addrs[..]);
        }

        #[rstest]
        #[case::created("_row_created_at_version")]
        #[case::updated("_row_last_updated_at_version")]
        #[tokio::test]
        async fn take_version_columns(
            #[case] version: &str,
            #[values(false, true)] with_data: bool,
            #[values(false, true)] all_null: bool,
            #[values(ROW_ID, ROW_ADDR)] key: &str,
        ) {
            let fixture = take_fixture(true).await;
            let ids = if all_null {
                vec![None, None]
            } else {
                vec![Some(21_u64), None, Some(3), Some(999), Some(21)]
            };
            let keys = ids
                .into_iter()
                .map(|id| {
                    id.map(|id| {
                        if key == ROW_ID {
                            id
                        } else {
                            u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                                (id / 10) as u32,
                                (id % 10) as u32,
                            ))
                        }
                    })
                })
                .collect::<Vec<_>>();
            let input = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    key,
                    DataType::UInt64,
                    true,
                )])),
                vec![Arc::new(UInt64Array::from(keys))],
            )
            .unwrap();
            let columns = if with_data {
                vec!["i", version]
            } else {
                vec![version]
            };
            let plan = take_plan(&fixture.dataset, rows_input(vec![input]), &columns).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let expected_rows = if all_null { 0 } else { 3 };
            assert_eq!(result.num_rows(), expected_rows);
            assert_eq!(result.num_columns(), 1 + usize::from(with_data));
            assert_eq!(result.schema(), plan.schema());
            assert_eq!(
                result[version]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .as_ref(),
                vec![1; expected_rows]
            );
            if with_data {
                let expected: &[i32] = if all_null { &[] } else { &[21, 3, 21] };
                assert_eq!(
                    result["i"]
                        .as_primitive::<arrow_array::types::Int32Type>()
                        .values()
                        .as_ref(),
                    expected
                );
            }
        }

        /// New sub-fields merge into an existing struct column
        #[tokio::test]
        async fn take_merges_nested_struct() {
            let fixture = take_fixture(false).await;

            let data = fixture
                .dataset
                .scan()
                .project(&["struct"])
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            // Rebuild the input with only struct.y so struct.x must be taken
            let full_struct = data.column_by_name("struct").unwrap().as_struct();
            let y_only = arrow_array::StructArray::new(
                Fields::from(vec![Arc::new(ArrowField::new("y", DataType::Int32, false))]),
                vec![full_struct.column_by_name("y").unwrap().clone()],
                None,
            );
            let input_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("struct", y_only.data_type().clone(), false),
                ArrowField::new(ROW_ID, DataType::UInt64, true),
            ]));
            let data = RecordBatch::try_new(
                input_schema,
                vec![
                    Arc::new(y_only),
                    data.column_by_name(ROW_ID).unwrap().clone(),
                ],
            )
            .unwrap();

            let projection = fixture
                .dataset
                .empty_projection()
                .union_column("struct.x", OnMissing::Error)
                .unwrap();
            let plan = FilteredReadExec::try_new(
                fixture.dataset.clone(),
                FilteredReadOptions::new(projection),
                Some(rows_input(vec![data])),
            )
            .unwrap();

            let expected_struct_type = DataType::Struct(Fields::from(vec![
                Arc::new(ArrowField::new("x", DataType::Int32, false)),
                Arc::new(ArrowField::new("y", DataType::Int32, false)),
            ]));
            assert_eq!(
                plan.schema().field_with_name("struct").unwrap().data_type(),
                &expected_struct_type
            );

            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(result.num_rows(), 30);
            let struct_col = result.column_by_name("struct").unwrap().as_struct();
            assert_eq!(
                struct_col.column_by_name("x").unwrap(),
                struct_col.column_by_name("y").unwrap()
            );
        }

        /// Input rows whose key no longer exists (deleted rows) are dropped
        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR)]
        #[case::by_row_id(false, ROW_ID)]
        #[case::stable_by_row_addr(true, ROW_ADDR)]
        #[case::stable_by_row_id(true, ROW_ID)]
        #[tokio::test]
        async fn take_drops_stale_keys(#[case] stable_row_ids: bool, #[case] key: &str) {
            let fixture = take_fixture(stable_row_ids).await;
            let mut dataset = fixture.dataset.as_ref().clone();
            dataset.delete("i = 15").await.unwrap();
            let dataset = Arc::new(dataset);

            let addr = |frag: u64, off: u64| (frag << 32) | off;
            // The pre-delete identifiers of rows 15 (now deleted) and 16
            let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
                vec![15, 16]
            } else {
                vec![addr(1, 5), addr(1, 6)]
            };
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                key,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(
                input_schema.clone(),
                vec![Arc::new(UInt64Array::from(keys))],
            )
            .unwrap();

            // The input knows its exact row count; the take can only bound its own
            let input =
                MemorySourceConfig::try_new_exec(&[vec![batch]], input_schema, None).unwrap();
            let plan = take_plan(&dataset, input, &["i"]).unwrap();
            assert_eq!(
                StatisticsContext::new()
                    .compute(&plan, &StatisticsArgs::new())
                    .unwrap()
                    .num_rows,
                Precision::Inexact(2)
            );
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(result.num_rows(), 1);
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.value(0), 16);
        }

        /// Keys of a fully deleted fragment (gone from the manifest) are
        /// dropped like stale rows
        #[rstest]
        #[case::by_row_addr(false, ROW_ADDR)]
        #[case::by_row_id(false, ROW_ID)]
        #[case::stable_by_row_addr(true, ROW_ADDR)]
        #[case::stable_by_row_id(true, ROW_ID)]
        #[tokio::test]
        async fn take_drops_keys_of_deleted_fragment(
            #[case] stable_row_ids: bool,
            #[case] key: &str,
        ) {
            let fixture = take_fixture(stable_row_ids).await;
            let mut dataset = fixture.dataset.as_ref().clone();
            dataset.delete("i >= 10 and i < 20").await.unwrap();
            let dataset = Arc::new(dataset);

            let addr = |frag: u64, off: u64| (frag << 32) | off;
            // The pre-delete identifiers of row 15 (fragment 1, now gone
            // from the manifest) and row 20 (fragment 2, still live)
            let keys: Vec<u64> = if key == ROW_ID && stable_row_ids {
                vec![15, 20]
            } else {
                vec![addr(1, 5), addr(2, 0)]
            };
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                key,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))])
                .unwrap();

            let plan = take_plan(&dataset, rows_input(vec![batch]), &["i"]).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            assert_eq!(result.num_rows(), 1);
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.value(0), 20);
        }

        /// After delete + compaction the stable row-id sequences are no
        /// longer simple contiguous ranges; ids must still resolve to the
        /// moved rows and deleted ids must still drop
        #[tokio::test]
        async fn take_stable_ids_after_compaction() {
            use crate::dataset::optimize::{CompactionOptions, compact_files};

            let fixture = take_fixture(true).await;
            let mut dataset = fixture.dataset.as_ref().clone();
            // Punch holes, then rewrite all fragments into one
            dataset.delete("i % 3 = 0").await.unwrap();
            compact_files(&mut dataset, CompactionOptions::default(), None)
                .await
                .unwrap();
            let dataset = Arc::new(dataset);
            assert_eq!(dataset.get_fragments().len(), 1);

            // Survivors in scattered order, plus a compacted-away id (15)
            let keys: Vec<u64> = vec![25, 1, 15, 14];
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ID,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(keys))])
                .unwrap();

            let plan = take_plan(&dataset, rows_input(vec![batch]), &["i"]).unwrap();
            let result = concat_batches(&plan.schema(), &run(&plan).await).unwrap();
            let i_col = result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<arrow::datatypes::Int32Type>();
            assert_eq!(i_col.values(), &[25, 1, 14]);
        }

        /// with_deleted_rows is rejected for a row-stream read
        #[rstest]
        #[case::unstable(false)]
        #[case::stable(true)]
        #[tokio::test]
        async fn take_rejects_with_deleted_rows(#[case] stable_row_ids: bool) {
            let fixture = take_fixture(stable_row_ids).await;
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ADDR,
                DataType::UInt64,
                true,
            )]));
            let batch =
                RecordBatch::try_new(input_schema, vec![Arc::new(UInt64Array::from(vec![0_u64]))])
                    .unwrap();
            let projection = fixture
                .dataset
                .empty_projection()
                .union_columns(["i"], OnMissing::Error)
                .unwrap();
            let err = FilteredReadExec::try_new(
                fixture.dataset,
                FilteredReadOptions::new(projection)
                    .with_deleted_rows()
                    .unwrap(),
                Some(rows_input(vec![batch])),
            )
            .unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("with_deleted_rows"));
        }

        /// Construction errors: no key column, nothing to read
        #[tokio::test]
        async fn take_construction_errors() {
            let fixture = take_fixture(false).await;
            let no_key_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "payload",
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(
                no_key_schema,
                vec![Arc::new(UInt64Array::from(vec![0_u64]))],
            )
            .unwrap();
            let err = take_plan(&fixture.dataset, rows_input(vec![batch]), &["s"]).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("must have a column"));

            // Taking fields the input already has: nothing to read
            let with_s_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new(ROW_ADDR, DataType::UInt64, true),
                ArrowField::new("s", DataType::Utf8, false),
            ]));
            let with_s_batch = RecordBatch::try_new(
                with_s_schema,
                vec![
                    Arc::new(UInt64Array::from(vec![0_u64])),
                    Arc::new(StringArray::from(vec!["x"])),
                ],
            )
            .unwrap();
            let err =
                take_plan(&fixture.dataset, rows_input(vec![with_s_batch]), &["s"]).unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("nothing to read"));
        }

        /// with_new_children re-derives the row-stream source and preserves the schema
        #[tokio::test]
        async fn take_with_new_children() {
            let fixture = take_fixture(false).await;
            let input_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                ROW_ID,
                DataType::UInt64,
                true,
            )]));
            let batch = RecordBatch::try_new(
                input_schema,
                vec![Arc::new(UInt64Array::from(vec![0_u64, 1]))],
            )
            .unwrap();
            let input = rows_input(vec![batch]);
            let plan: Arc<dyn ExecutionPlan> =
                Arc::new(take_plan(&fixture.dataset, input.clone(), &["s"]).unwrap());
            let rebuilt = plan
                .clone()
                .replace_children(
                    vec![input],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .unwrap();
            assert_eq!(plan.schema(), rebuilt.schema());
            assert!(
                rebuilt
                    .downcast_ref::<FilteredReadExec>()
                    .unwrap()
                    .row_stream_input()
                    .is_some()
            );
        }

        /// Take-mode nodes can be created and executed without an active
        /// tokio runtime (required for DataFusion foreign table providers)
        #[test]
        fn no_context_take_rows() {
            use lance_datafusion::datagen::DatafusionDatagenExt;
            use lance_datagen::{BatchCount, RowCount};

            let fixture = NoContextTestFixture::new();
            let dataset = Arc::new(fixture.dataset);
            let input = lance_datagen::gen_batch()
                .col(ROW_ID, lance_datagen::array::step::<UInt64Type>())
                .into_df_exec(RowCount::from(50), BatchCount::from(2));
            let plan = take_plan(&dataset, input, &["text"]).unwrap();
            plan.execute(0, Arc::new(TaskContext::default())).unwrap();
        }
    }

    fn null_check_schema() -> ArrowSchema {
        use arrow_schema::{Field as ArrowField, Fields};
        let narrow_wide = |narrow: ArrowField| {
            DataType::Struct(Fields::from(vec![
                narrow,
                ArrowField::new("data", DataType::LargeBinary, true),
            ]))
        };
        let list = |item: DataType| DataType::List(Arc::new(ArrowField::new("item", item, true)));
        let idx = || ArrowField::new("idx", DataType::Int32, true);
        ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("cells", list(narrow_wide(idx())), true),
            ArrowField::new(
                "st",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("name", DataType::Utf8, true),
                    ArrowField::new("flag", DataType::Boolean, true),
                    ArrowField::new("data", DataType::LargeBinary, true),
                ])),
                true,
            ),
            ArrowField::new("deep", list(list(narrow_wide(idx()))), true),
            // The leaf under no list wins over the narrower one under a list
            ArrowField::new(
                "mix",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("tags", list(DataType::Int8), true),
                    ArrowField::new(
                        "inner",
                        narrow_wide(ArrowField::new("n", DataType::Int64, true)),
                        true,
                    ),
                    ArrowField::new("blob", DataType::LargeBinary, true),
                ])),
                true,
            ),
            ArrowField::new("raw", DataType::LargeBinary, true),
            ArrowField::new("rawlist", list(DataType::LargeBinary), true),
            ArrowField::new(
                "wide",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("a", DataType::Utf8, true),
                    ArrowField::new("b", DataType::LargeBinary, true),
                ])),
                true,
            ),
            ArrowField::new(
                "dict",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            ArrowField::new(
                "dstruct",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new(
                        "d",
                        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                        true,
                    ),
                    ArrowField::new("n", DataType::Int16, true),
                ])),
                true,
            ),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    4,
                ),
                true,
            ),
            ArrowField::new(
                "fsl",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", narrow_wide(idx()), true)),
                    2,
                ),
                true,
            ),
            ArrowField::new(
                "dotted",
                narrow_wide(ArrowField::new("a.b", DataType::Int32, true)),
                true,
            ),
            ArrowField::new(
                "tick",
                narrow_wide(ArrowField::new("a`b", DataType::Int32, true)),
                true,
            ),
            ArrowField::new("packed", narrow_wide(idx()), true).with_metadata(HashMap::from([(
                "lance-encoding:packed".to_string(),
                "true".to_string(),
            )])),
            ArrowField::new("lb", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                "lance-encoding:blob".to_string(),
                "true".to_string(),
            )])),
            crate::blob::blob_field("b2", true),
            ArrowField::new(
                "m",
                DataType::Map(
                    Arc::new(ArrowField::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            ArrowField::new("keys", DataType::Utf8, false),
                            ArrowField::new("values", DataType::Int32, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ])
    }

    #[rstest]
    #[case::list_of_struct("cells IS NULL", &["cells.item.idx"])]
    #[case::is_not_null("cells IS NOT NULL", &["cells.item.idx"])]
    #[case::negated("NOT (cells IS NULL)", &["cells.item.idx"])]
    #[case::with_other_column("cells IS NULL OR id > 5", &["cells.item.idx", "id"])]
    #[case::both_checks("cells IS NULL AND NOT (cells IS NOT NULL)", &["cells.item.idx"])]
    #[case::referenced_elsewhere("st IS NULL AND st.name = 'x'", &["st", "st.name"])]
    #[case::struct_only_boolean_leaf("st IS NULL", &["st.flag"])]
    #[case::nested_lists("deep IS NULL", &["deep.item.item.idx"])]
    #[case::fewer_lists_beats_narrower("mix IS NULL", &["mix.inner.n"])]
    #[case::bare_binary("raw IS NULL", &["raw"])]
    #[case::list_of_binary("rawlist IS NULL", &["rawlist"])]
    #[case::struct_of_wide("wide IS NULL", &["wide"])]
    #[case::dictionary("dict IS NULL", &["dict"])]
    #[case::dictionary_sibling("dstruct IS NULL", &["dstruct.n"])]
    #[case::fixed_size_list("vec IS NULL", &["vec"])]
    #[case::fixed_size_list_of_struct("fsl IS NULL", &["fsl.item.idx"])]
    #[case::dotted_leaf("dotted IS NULL", &["dotted.`a.b`"])]
    #[case::backtick_leaf("tick IS NULL", &["tick.`a``b`"])]
    #[case::packed_struct("packed IS NULL", &["packed"])]
    #[case::legacy_blob("lb IS NULL", &["lb"])]
    #[case::blob_v2("b2 IS NULL", &["b2"])]
    #[case::map("m IS NULL", &["m"])]
    fn test_filter_read_columns(#[case] filter: &str, #[case] expected: &[&str]) {
        let arrow_schema = null_check_schema();
        let schema = Arc::new(LanceSchema::try_from(&arrow_schema).unwrap());
        let expr = Planner::new(Arc::new(arrow_schema))
            .parse_filter(filter)
            .unwrap();
        let columns = filter_read_columns(&expr, &Projection::empty(schema.clone()));
        assert_eq!(columns, expected);
        for column in &columns {
            assert!(
                schema.resolve(column).is_some(),
                "{column} does not resolve"
            );
        }
    }

    #[test]
    fn test_filter_read_columns_projected_column_stays_whole() {
        let arrow_schema = null_check_schema();
        let schema = Arc::new(LanceSchema::try_from(&arrow_schema).unwrap());
        let expr = Planner::new(Arc::new(arrow_schema))
            .parse_filter("cells IS NULL")
            .unwrap();
        let projection = Projection::empty(schema.clone())
            .union_column("cells", OnMissing::Error)
            .unwrap();
        let columns = filter_read_columns(&expr, &projection);
        let read = projection
            .clone()
            .union_columns(columns, OnMissing::Error)
            .unwrap();
        assert_eq!(read.field_ids, projection.field_ids);
        assert_eq!(projected_column_names(&read), vec!["cells"]);

        let narrow = Projection::empty(schema)
            .union_columns(["id", "cells.item.idx"], OnMissing::Error)
            .unwrap();
        assert_eq!(
            projected_column_names(&narrow),
            vec!["id", "cells.item.idx"]
        );
    }

    /// The scan timers also reach the `metrics` facade, as cumulative counters
    /// a scrape can read while a scan runs.
    #[cfg(feature = "metrics")]
    #[test]
    fn test_scan_timers_reach_the_metrics_facade() {
        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        // A thread-local recorder: the counters are registered when the scan
        // starts, on this thread, so a current-thread runtime keeps every
        // increment on them visible to it.
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    let dataset = gen_batch()
                        .col("x", array::step::<UInt32Type>())
                        .into_dataset(
                            "memory://scan_timers",
                            FragmentCount::from(4),
                            FragmentRowCount::from(16),
                        )
                        .await
                        .unwrap();
                    let batch = dataset.scan().try_into_batch().await.unwrap();
                    assert_eq!(batch.num_rows(), 64);

                    let counters = |name: &str| {
                        snapshotter
                            .snapshot()
                            .into_vec()
                            .into_iter()
                            .filter_map(|(key, _, _, value)| {
                                let DebugValue::Counter(value) = value else {
                                    return None;
                                };
                                if key.key().name() != name {
                                    return None;
                                }
                                let labels = key
                                    .key()
                                    .labels()
                                    .map(|label| {
                                        (label.key().to_string(), label.value().to_string())
                                    })
                                    .collect::<HashMap<_, _>>();
                                Some((labels, value))
                            })
                            .collect::<Vec<_>>()
                    };
                    let total_counter = |name: &str| {
                        counters(name)
                            .into_iter()
                            .map(|(_, value)| value)
                            .sum::<u64>()
                    };
                    let wait_before = total_counter(METRIC_SCAN_TASK_WAIT_TIME);
                    let decode_before = total_counter(METRIC_SCAN_DECODE_TIME);

                    let timer_metrics = ExecutionPlanMetricsSet::new();
                    let partition_metrics = Arc::new(FilteredReadPartitionMetrics::new(
                        &timer_metrics,
                        0,
                        &dataset.table_state.object_store,
                    ));
                    let mut cancelled = Box::pin({
                        let partition_metrics = partition_metrics.clone();
                        async move {
                            let _wait_timer = partition_metrics.task_wait_timer();
                            let _decode_timer = partition_metrics.decode_timer();
                            std::future::pending::<()>().await;
                        }
                    });
                    assert!(futures::poll!(cancelled.as_mut()).is_pending());
                    drop(cancelled);

                    assert!(partition_metrics.task_wait_time.value() > 0);
                    assert!(partition_metrics.decode_time.value() > 0);
                    assert!(total_counter(METRIC_SCAN_TASK_WAIT_TIME) > wait_before);
                    assert!(total_counter(METRIC_SCAN_DECODE_TIME) > decode_before);

                    for name in [METRIC_SCAN_DECODE_TIME, METRIC_SCAN_TASK_WAIT_TIME] {
                        let recorded = counters(name);
                        assert_eq!(recorded.len(), 1, "{name}: {recorded:?}");
                        let (labels, value) = &recorded[0];
                        assert_eq!(labels.get("base").map(String::as_str), Some("memory"));
                        assert!(!labels.contains_key("dataset"), "{labels:?}");
                        assert!(*value > 0, "{name}: {recorded:?}");
                    }
                });
        });
    }

    mod open_cache;
}
