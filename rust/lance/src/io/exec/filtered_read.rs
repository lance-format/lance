// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
mod adaptive_readahead;
mod budgeted;
mod dynamic_filter;
mod filter;
mod fragment_scope;
mod opened_fragment;
mod options;
mod physical_windows;
mod read_estimates;
mod read_schemas;
mod row_stream;
mod stream;
mod struct_projection;
#[cfg(test)]
mod tests;

pub(crate) use options::projected_column_names;
pub use options::{FilteredReadOptions, FilteredReadThreadingMode};
pub(crate) use options::{filter_read_columns, io_buffer_size};
pub use stream::coalesce_batches;
use stream::{
    CONSOLIDATE_MAX_AVG_PLANNED_ROWS_PER_FRAGMENT, CONSOLIDATE_MIN_FRAGMENTS, FilteredReadStream,
    consolidated_stream,
};

use adaptive_readahead::{
    AdaptiveFlattenBuffered, AdaptiveReadaheadState, ProbeGuard, ProbeWindowStream,
    split_prefix_ranges,
};
use budgeted::{MultipartConsumers, SharedAdmittedTasks};
use opened_fragment::{FragmentOpener, OpenedFragmentRead};
use physical_windows::PhysicalReadWindows;
#[cfg(test)]
pub(crate) use row_stream::GatherProbe;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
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
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use datafusion::common::config::ConfigOptions;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::ChildStats;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::StatisticsContext;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase, FilterPushdownPropagation,
    PushedDown,
};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::stream::{RecordBatchReceiverStream, RecordBatchStreamAdapter};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    execution_plan::{Boundedness, EmissionType},
};
use datafusion_expr::Expr;
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, DynamicFilterTracking};
use datafusion_physical_expr::projection::project_ordering;
use datafusion_physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion_physical_plan::Statistics;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::metrics::{BaselineMetrics, Count, MetricsSet, Time};
use datafusion_physical_plan::projection::ProjectionExec;
use futures::stream::BoxStream;
use futures::{FutureExt, Stream, StreamExt, TryFutureExt, TryStreamExt, future};
use lance_arrow::{DataTypeExt, RecordBatchExt};
use lance_core::datatypes::{OnMissing, Schema as LanceSchema};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::futures::FinallyStreamExt;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::tokio::capture_compute_concurrency;
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION_FIELD, ROW_ID, ROW_ID_FIELD,
    ROW_LAST_UPDATED_AT_VERSION_FIELD, Result, datatypes::Projection, is_system_column,
};
use lance_datafusion::chunker::StrictBatchSizeStream;
use lance_datafusion::utils::{
    DECODE_TIME_METRIC, ExecutionPlanMetricsSetExt, FRAGMENTS_SCANNED_METRIC,
    RANGES_SCANNED_METRIC, READ_BUDGET_WAIT_TIME_METRIC, ROWS_SCANNED_METRIC,
    TASK_WAIT_TIME_METRIC,
};
use lance_file::reader::{FileReaderOptions, ReadEstimates};
use lance_io::read_budget::BudgetReader;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::{
    METRIC_SCAN_DECODE_TIME, METRIC_SCAN_TASK_WAIT_TIME, Storage, StoreCounter,
};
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
use crate::dataset::fragment_slice::{has_repeated_fragment_ids, validate_physical_rows};
use crate::dataset::scanner::{
    BATCH_SIZE_FALLBACK, DEFAULT_FRAGMENT_READAHEAD, get_default_batch_size,
};
use crate::dataset::versions;
use crate::index::scalar_logical::OpenedScalarIndexCache;
use read_schemas::FragmentReadSchemas;

use super::FragmentIdColumn;
use super::column_width::{self, MeasuredWidths};
use super::knn::{capped_cpu_pool_size, explicit_target_partitions};
use super::read_budget::{
    self, DecodedColumnWidths, GateProbe, ReadUnit, ScanBudget, UnitAdmission, UnitReservation,
    UnitSplitter,
};
use super::scalar_index::{
    ScalarIndexExec, attach_shared_opened_indices, default_working_set_cap_bytes,
    finalize_to_row_addrs, realized_mask_exceeds_working_set_cap,
};
use super::utils::{
    IoMetrics, estimated_bytes_per_row, estimated_total_byte_size, query_read_budget,
    schema_fixes_width,
};

type MaterializedReadBatchFut = futures::future::BoxFuture<'static, Result<MaterializedBlobBatch>>;
type MaterializedReadBatchesFut =
    futures::future::BoxFuture<'static, Result<Vec<MaterializedBlobBatch>>>;

const INLINE_FILTER_MAX_ROWS: usize = 4096;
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
    // Read every live row. `ranges` is then filled when the fragment is opened.
    all_live_rows: bool,
    physical_selection: Option<Arc<RowAddrTreeMap>>,
    // The scan's projection plus the columns the filter needs
    read_projection: Arc<Projection>,
    schemas: Arc<FragmentReadSchemas>,
    with_deleted_rows: bool,
    ignore_deletions: bool,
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
            .with_ignore_deletions(self.ignore_deletions)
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

/// Global metrics for the FilteredReadExec node
///
/// These represent work that is not divisible by partition and this work is always
/// reported on partition 0
pub struct FilteredReadGlobalMetrics {
    fragments_scanned: Count,
    ranges_scanned: Count,
    rows_scanned: Count,
    io_metrics: IoMetrics,
    scoped_io_stats: Option<Arc<dyn IoStatsRecorder>>,
}

impl FilteredReadGlobalMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            fragments_scanned: metrics.new_count(FRAGMENTS_SCANNED_METRIC, 0),
            ranges_scanned: metrics.new_count(RANGES_SCANNED_METRIC, 0),
            rows_scanned: metrics.new_count(ROWS_SCANNED_METRIC, 0),
            io_metrics: IoMetrics::new(metrics, 0),
            scoped_io_stats: None,
        }
    }
}

/// Owned decode timer shared by producer-driven decode tasks so each decode
/// records its duration once on completion, error, or cancellation.
#[derive(Clone)]
pub(super) struct SharedDecodeMetrics {
    time: Time,
    counter: Arc<StoreCounter>,
}

impl SharedDecodeMetrics {
    pub(super) fn new(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        store: &Storage,
    ) -> Self {
        Self {
            time: metrics.new_time(DECODE_TIME_METRIC, partition),
            counter: Arc::new(store.counter(METRIC_SCAN_DECODE_TIME)),
        }
    }

    pub(super) fn timer(&self) -> OwnedScanTimer {
        OwnedScanTimer {
            time: self.time.clone(),
            counter: self.counter.clone(),
            start: Instant::now(),
        }
    }
}

pub(super) struct OwnedScanTimer {
    time: Time,
    counter: Arc<StoreCounter>,
    start: Instant,
}

impl Drop for OwnedScanTimer {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        self.time.add_duration(elapsed);
        self.counter.increment(elapsed.as_nanos().max(1) as u64);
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
    /// sum can exceed the elapsed time. `None` when producer-driven decode tasks
    /// record directly to [`SharedDecodeMetrics`].
    decode_time: Option<Time>,
    baseline_metrics: BaselineMetrics,
    /// The two timers again, as cumulative process-wide `metrics` counters a
    /// scrape can read while the scan runs; the plan metrics exist only once
    /// it has ended.
    task_wait_counter: StoreCounter,
    decode_counter: StoreCounter,
}

impl FilteredReadPartitionMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize, store: &Storage) -> Self {
        Self {
            task_wait_time: metrics.new_time(TASK_WAIT_TIME_METRIC, partition),
            decode_time: Some(metrics.new_time(DECODE_TIME_METRIC, partition)),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            task_wait_counter: store.counter(METRIC_SCAN_TASK_WAIT_TIME),
            decode_counter: store.counter(METRIC_SCAN_DECODE_TIME),
        }
    }

    pub(super) fn new_shared_decode(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        store: &Storage,
    ) -> Self {
        Self {
            task_wait_time: metrics.new_time(TASK_WAIT_TIME_METRIC, partition),
            decode_time: None,
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            task_wait_counter: store.counter(METRIC_SCAN_TASK_WAIT_TIME),
            decode_counter: store.counter(METRIC_SCAN_DECODE_TIME),
        }
    }

    fn task_wait_timer(&self) -> ScanTimer<'_> {
        ScanTimer::new(Some(&self.task_wait_time), &self.task_wait_counter)
    }

    fn decode_timer(&self) -> ScanTimer<'_> {
        ScanTimer::new(self.decode_time.as_ref(), &self.decode_counter)
    }
}

/// Records the same elapsed duration to a plan timer and its facade counter when
/// dropped, including when the future is cancelled or the stream ends early.
struct ScanTimer<'a> {
    time: Option<&'a Time>,
    counter: &'a StoreCounter,
    start: Instant,
}

impl<'a> ScanTimer<'a> {
    fn new(time: Option<&'a Time>, counter: &'a StoreCounter) -> Self {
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
        if let Some(time) = self.time {
            time.add_duration(elapsed);
        }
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
    decoded_column_widths: Option<Arc<DecodedColumnWidths>>,
    /// Cached from the output schema and dataset blob metadata at construction.
    bytes_per_row: Option<f64>,
    materialization_context: Arc<BlobMaterializationContext>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    input: RowSelector,
    // Precomputed internal plan
    plan: Arc<OnceCell<FilteredReadInternalPlan>>,
    /// True only when `plan` was explicitly supplied via [`Self::with_plan`], so
    /// `reset_state()` preserves explicit precomputed plans while clearing lazily cached ones.
    has_precomputed_plan: bool,
    // When execute is first called we will initialize the FilteredReadStream.  In order to support
    // multiple partitions, each partition will share the stream.
    running_stream: Arc<AsyncMutex<Option<FilteredReadStream>>>,
    multipart_consumers: Arc<MultipartConsumers>,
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
    /// Only internal scans over manifest descriptors, and those that load the deletions
    /// of a fragment as they open it, guarantee live physical ranges.
    /// Imported and row-stream plans must keep the reader's deletion check.
    ranges_exclude_deletions: bool,
    /// Fragment ID to ranges to read (BTreeMap for deterministic order with scan_range_after_filter)
    rows: BTreeMap<u32, Vec<Range<u64>>>,
    /// Read every live row of the selected fragments; `rows` is then empty.
    /// The deletions of a fragment are loaded when it is opened, so a scan
    /// that stops early does not load the others, and the ranges between
    /// scattered deletions are held only for the fragments being read.
    all_live_rows: bool,
    /// For physical scans without an index, defer range expansion and deletion
    /// checks to each fragment's read windows.
    physical_selection: Option<Arc<RowAddrTreeMap>>,
    /// Filter to apply per fragment (fragments not here don't need filtering)
    filters: HashMap<u32, Arc<Expr>>,
    /// Row offset range to apply after filtering (skip N rows, take M rows).
    /// If the index guarantees enough matching rows, this is pushed down during planning
    /// and set to None. Otherwise, it's applied during execution.
    scan_range_after_filter: Option<Range<u64>>,
}

impl FilteredReadInternalPlan {
    fn empty(scan_range_after_filter: Option<Range<u64>>) -> Self {
        Self {
            ranges_exclude_deletions: true,
            rows: BTreeMap::new(),
            all_live_rows: false,
            physical_selection: None,
            filters: HashMap::new(),
            scan_range_after_filter,
        }
    }

    /// Read every live row of the selected fragments. Which rows those are is
    /// left to the reads of the fragments, so this plan needs no I/O.
    async fn for_all_live_rows(dataset: &Dataset, options: &FilteredReadOptions) -> Result<Self> {
        Ok(Self {
            ranges_exclude_deletions: true,
            rows: BTreeMap::new(),
            all_live_rows: true,
            physical_selection: None,
            filters: options.filters_without_index(dataset).await?,
            scan_range_after_filter: options.scan_range_after_filter.clone(),
        })
    }

    /// Stream an evaluated `AllowList` index mask via `physical_selection` so
    /// per-fragment range expansion and deletion checks happen lazily as each
    /// fragment opens, avoiding a scan-wide `BTreeMap<u32, Vec<Range<u64>>>`
    /// working-set spike while still skipping recheck column reads on exact
    /// covered fragments.
    fn from_streaming_allow_list(
        scoped_fragments: &[Fragment],
        options: &FilteredReadOptions,
        evaluated: &EvaluatedIndex,
    ) -> Self {
        let allowed = evaluated
            .index_result
            .upper
            .allow_list()
            .expect("from_streaming_allow_list requires an AllowList upper bound");
        let full_filter = options.full_filter.clone().map(Arc::new);
        let refine_filter = options.refine_filter.clone().map(Arc::new);
        let mut selection = RowAddrTreeMap::new();
        let mut filters = HashMap::new();
        for fragment in scoped_fragments {
            let fragment_id = fragment.id as u32;
            let prefilter_bitmap = match &options.physical_row_addr_prefilter {
                None => None,
                Some(prefilter) => match prefilter.get(&fragment_id) {
                    None => continue,
                    Some(RowAddrSelection::Full) => None,
                    Some(RowAddrSelection::Partial(pbm)) if pbm.is_empty() => continue,
                    Some(RowAddrSelection::Partial(pbm)) => Some(pbm),
                },
            };
            if evaluated.applicable_fragments.contains(fragment_id) {
                let selected = match (allowed.get(&fragment_id), prefilter_bitmap) {
                    (None, _) => false,
                    (Some(RowAddrSelection::Full), None) => {
                        selection.insert_fragment(fragment_id);
                        true
                    }
                    (Some(RowAddrSelection::Full), Some(pbm)) => {
                        selection.insert_bitmap(fragment_id, pbm.clone());
                        true
                    }
                    (Some(RowAddrSelection::Partial(bm)), None) if !bm.is_empty() => {
                        selection.insert_bitmap(fragment_id, bm.clone());
                        true
                    }
                    (Some(RowAddrSelection::Partial(bm)), Some(pbm)) if !bm.is_empty() => {
                        let intersected = bm & pbm;
                        if !intersected.is_empty() {
                            selection.insert_bitmap(fragment_id, intersected);
                            true
                        } else {
                            false
                        }
                    }
                    (Some(RowAddrSelection::Partial(_)), _) => false,
                };
                if selected {
                    let filter = if evaluated.index_result.is_exact() {
                        &refine_filter
                    } else {
                        &full_filter
                    };
                    if let Some(filter) = filter {
                        filters.insert(fragment_id, filter.clone());
                    }
                }
            } else if !options.only_indexed_fragments {
                match prefilter_bitmap {
                    None => selection.insert_fragment(fragment_id),
                    Some(pbm) => selection.insert_bitmap(fragment_id, pbm.clone()),
                }
                if let Some(filter) = &full_filter {
                    filters.insert(fragment_id, filter.clone());
                }
            }
        }
        Self {
            ranges_exclude_deletions: false,
            rows: BTreeMap::new(),
            all_live_rows: false,
            physical_selection: Some(Arc::new(selection)),
            filters,
            scan_range_after_filter: None,
        }
    }

    /// Restrict every fragment-keyed selection representation in this plan to `candidates`.
    /// Callers with `all_live_rows == true` must also narrow execution-local `options.fragments`.
    fn retain_fragments(&mut self, candidates: &RoaringBitmap) {
        self.rows
            .retain(|fragment_id, _| candidates.contains(*fragment_id));
        self.filters
            .retain(|fragment_id, _| candidates.contains(*fragment_id));
        if let Some(selection) = &self.physical_selection {
            let mut filtered = RowAddrTreeMap::new();
            for (&fragment_id, rows) in selection.iter() {
                if !candidates.contains(fragment_id) {
                    continue;
                }
                match rows {
                    RowAddrSelection::Full => filtered.insert_fragment(fragment_id),
                    RowAddrSelection::Partial(bitmap) => {
                        filtered.insert_bitmap(fragment_id, bitmap.clone());
                    }
                }
            }
            self.physical_selection = Some(Arc::new(filtered));
        }
    }

    /// Convert internal plan (ranges) to external plan (bitmap) for distributed execution
    fn to_external_plan(&self, fragments: &[Fragment]) -> FilteredReadPlan {
        let mut rows = RowAddrTreeMap::new();
        if self.all_live_rows {
            for fragment in fragments {
                if fragment.physical_rows == Some(0) {
                    continue;
                }
                rows.insert_fragment(fragment.id as u32);
            }
        }
        for (fragment_id, ranges) in &self.rows {
            if !ranges.is_empty() {
                rows.insert_bitmap(*fragment_id, ranges_to_bitmap(ranges, true));
            }
        }
        if let Some(selection) = &self.physical_selection {
            for fragment in fragments {
                let id = fragment.id as u32;
                match selection.get(&id) {
                    Some(RowAddrSelection::Full) => rows.insert_fragment(id),
                    Some(RowAddrSelection::Partial(bitmap)) if !bitmap.is_empty() => {
                        rows.insert_bitmap(id, bitmap.clone());
                    }
                    _ => {}
                }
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
        .any(|format| format.matches_schema(schema))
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
        let public_output_schema = crate::dataset::blob::public_blob_v2_binary_output_schema(
            &materialization_output_schema,
        );
        let output_schema = Arc::new(super::TakeExec::output_arrow_schema(
            dataset.schema(),
            carried_schema.as_ref(),
            &fields_to_read,
            &public_output_schema,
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
        let mut intermediate_fields = super::TakeExec::output_arrow_schema(
            dataset.schema(),
            carried_schema.as_ref(),
            &fields_to_read,
            &intermediate_lance_schema,
        )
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
            decoded_column_widths: None,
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
            has_precomputed_plan: false,
            running_stream: Arc::new(AsyncMutex::new(None)),
            multipart_consumers: Arc::default(),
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
            decoded_column_widths: None,
            bytes_per_row,
            properties,
            running_stream: Arc::new(AsyncMutex::new(None)),
            multipart_consumers: Arc::default(),
            metrics,
            input,
            plan: Arc::new(OnceCell::new()),
            has_precomputed_plan: false,
        })
    }

    /// Set the pre-computed plan for execution
    pub async fn with_plan(self, plan: FilteredReadPlan) -> Result<Self> {
        validate_physical_rows(&self.dataset, &plan.rows).await?;
        let internal_plan = FilteredReadInternalPlan {
            ranges_exclude_deletions: false,
            rows: BTreeMap::new(),
            all_live_rows: false,
            physical_selection: Some(Arc::new(plan.rows)),
            filters: plan.filters,
            scan_range_after_filter: plan.scan_range_after_filter,
        };
        let plan_cell = Arc::new(OnceCell::new());
        let _ = plan_cell.set(internal_plan);
        Ok(Self {
            plan: plan_cell,
            has_precomputed_plan: true,
            ..self
        })
    }

    fn propagate_precomputed_plan(&self, target: &mut Self) {
        if self.has_precomputed_plan
            && let Some(plan) = self.plan.get()
        {
            let _ = target.plan.set(plan.clone());
            target.has_precomputed_plan = true;
        }
    }

    async fn evaluate_index_input(
        dataset: &Dataset,
        options: &FilteredReadOptions,
        index_input: &Arc<dyn ExecutionPlan>,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<Arc<EvaluatedIndex>> {
        let mut index_search = index_input.execute(partition, ctx)?;
        let index_search_result = index_search.next().await.ok_or_else(|| {
            Error::internal("Index search did not yield any results".to_string())
        })??;
        let mut idx = EvaluatedIndex::try_from_arrow(&index_search_result)?;
        idx.index_result = finalize_to_row_addrs(dataset, idx.index_result).await?;
        // `overlay_block` is always constructed as a block list (see
        // `Scanner::stale_rows_block_mask`), so `block_list()` is always `Some`.
        if let Some(block_list) = options.overlay_block.as_ref().and_then(|b| b.block_list()) {
            idx = idx.without_rows(block_list);
        }
        Ok(Arc::new(idx))
    }

    async fn build_internal_plan_with_evaluated_index(
        dataset: Arc<Dataset>,
        options: &FilteredReadOptions,
        evaluated_index: Option<Arc<EvaluatedIndex>>,
        candidate_fragments: Option<&RoaringBitmap>,
    ) -> Result<FilteredReadInternalPlan> {
        if let Some(candidates) = candidate_fragments
            && candidates.is_empty()
        {
            return Ok(FilteredReadInternalPlan::empty(
                options.scan_range_after_filter.clone(),
            ));
        }

        if let Some(rows) = &options.physical_row_addr_prefilter {
            validate_physical_rows(&dataset, rows).await?;
            if evaluated_index.is_none() {
                let mut plan = FilteredReadInternalPlan {
                    ranges_exclude_deletions: false,
                    rows: BTreeMap::new(),
                    all_live_rows: false,
                    physical_selection: (!options.only_indexed_fragments).then(|| rows.clone()),
                    filters: options.filters_without_index(&dataset).await?,
                    scan_range_after_filter: options.scan_range_after_filter.clone(),
                };
                if let Some(candidates) = candidate_fragments {
                    plan.retain_fragments(candidates);
                }
                return Ok(plan);
            }
        }

        // Load fragments to compute the plan
        let io_parallelism = dataset.table_state.storage.io_parallelism();
        let fragments = options.load_selected_fragments(&dataset).await?;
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
            .filter(|fragment| {
                if !needs_fragment_offsets
                    && let Some(candidates) = candidate_fragments
                    && !candidates.contains(fragment.id as u32)
                {
                    return false;
                }
                needs_fragment_offsets
                    || match &evaluated_index {
                        Some(index) => matches!(
                            index.fragment_metadata_load(fragment, only_indexed_fragments),
                            FragmentMetadataLoad::Load
                        ),
                        None => !only_indexed_fragments,
                    }
            })
            .map(|fragment| {
                // Scan masks contain physical addresses and never need a row-ID sequence.
                FilteredReadStream::load_fragment(
                    dataset.clone(),
                    table.clone(),
                    fragment.clone(),
                    with_deleted_rows,
                    false,
                )
            })
            .collect::<Vec<_>>();
        // An explicit physical selection only needs one deletion
        // vector at a time during planning. Do not hold every
        // selected fragment's vectors until the plan is constructed.
        let metadata_readahead = if options.physical_row_addr_prefilter.is_some() {
            1
        } else {
            io_parallelism
        };
        let loaded_fragments = futures::stream::iter(frag_futs).buffered(metadata_readahead);
        let mut plan =
            FilteredReadStream::plan_scan(loaded_fragments, &evaluated_index, options).await?;
        if let Some(candidates) = candidate_fragments {
            plan.retain_fragments(candidates);
        }
        Ok(plan)
    }

    /// Evaluate `index_input` and build an internal plan subject to the
    /// scalar-index cost gate and realized-mask working-set cap. Shared by both
    /// local execution (`obtain_stream`) and distributed plan export
    /// (`get_or_create_plan`) so exported plans never bypass the memory guard.
    async fn build_internal_plan_for_index(
        dataset: Arc<Dataset>,
        options: &FilteredReadOptions,
        index_input: &Arc<dyn ExecutionPlan>,
        partition: usize,
        ctx: Arc<TaskContext>,
        candidate_fragments: Option<&RoaringBitmap>,
    ) -> Result<FilteredReadInternalPlan> {
        if let Some(candidates) = candidate_fragments
            && candidates.is_empty()
        {
            return Ok(FilteredReadInternalPlan::empty(
                options.scan_range_after_filter.clone(),
            ));
        }

        let evaluated =
            Self::evaluate_index_input(dataset.as_ref(), options, index_input, partition, ctx)
                .await?;

        let explicit_scalar_gate = index_input
            .downcast_ref::<ScalarIndexExec>()
            .and_then(|s| s.cost_gate());
        let can_fallback_to_full_filter = !options.only_indexed_fragments
            && options.overlay_block.is_none()
            && options.full_filter.is_some();
        let explicit_declined_sentinel = can_fallback_to_full_filter
            && evaluated.applicable_fragments.is_empty()
            && !evaluated.index_result.is_exact()
            && evaluated.index_result.upper == RowAddrMask::all_rows();
        let gate_active = can_fallback_to_full_filter
            && (explicit_scalar_gate.is_some() || options.scalar_index_cost_gated);
        let can_stream_allow_list = !explicit_declined_sentinel
            && !evaluated.applicable_fragments.is_empty()
            && matches!(evaluated.index_result.upper, RowAddrMask::AllowList(_))
            && options.scan_range_before_filter.is_none()
            && options.scan_range_after_filter.is_none()
            && options.overlay_block.is_none();

        let declined = if explicit_declined_sentinel
            || (gate_active && evaluated.applicable_fragments.is_empty())
        {
            true
        } else if gate_active || can_stream_allow_list {
            let working_set_cap = explicit_scalar_gate
                .map(|g| g.working_set_cap_bytes)
                .unwrap_or_else(|| default_working_set_cap_bytes(1));
            let selected = options.load_selected_fragments(&dataset).await?;
            let scoped_frags = match candidate_fragments {
                Some(candidates) => Arc::new(
                    selected
                        .iter()
                        .filter(|f| candidates.contains(f.id as u32))
                        .cloned()
                        .collect(),
                ),
                None => selected,
            };
            let mut exceeds_cap = realized_mask_exceeds_working_set_cap(
                &scoped_frags,
                &evaluated.applicable_fragments,
                &evaluated.index_result.upper,
                options.physical_row_addr_prefilter.as_deref(),
                options.only_indexed_fragments,
                options.scan_range_after_filter.is_some(),
                options.with_deleted_rows,
                working_set_cap,
            );
            if !exceeds_cap && evaluated.index_result.is_at_least() {
                exceeds_cap = realized_mask_exceeds_working_set_cap(
                    &scoped_frags,
                    &evaluated.applicable_fragments,
                    &evaluated.index_result.lower,
                    options.physical_row_addr_prefilter.as_deref(),
                    options.only_indexed_fragments,
                    options.scan_range_after_filter.is_some(),
                    options.with_deleted_rows,
                    working_set_cap,
                );
            }
            if exceeds_cap && can_stream_allow_list {
                if let Some(rows) = &options.physical_row_addr_prefilter {
                    validate_physical_rows(&dataset, rows).await?;
                }
                return Ok(FilteredReadInternalPlan::from_streaming_allow_list(
                    &scoped_frags,
                    options,
                    &evaluated,
                ));
            }
            exceeds_cap && gate_active
        } else {
            false
        };

        if declined {
            if options.reads_all_live_rows() {
                FilteredReadInternalPlan::for_all_live_rows(&dataset, options).await
            } else {
                // Preserve physical_selection / scan_range_before_filter /
                // with_deleted_rows when reads_all_live_rows() is false.
                Self::build_internal_plan_with_evaluated_index(
                    dataset,
                    options,
                    None,
                    candidate_fragments,
                )
                .await
            }
        } else {
            Self::build_internal_plan_with_evaluated_index(
                dataset,
                options,
                Some(evaluated),
                candidate_fragments,
            )
            .await
        }
    }

    /// Build an internal read plan, optionally restricting fragment planning and
    /// every selection representation to `candidate_fragments` before opening
    /// fragment deletion vectors or row-count metadata.
    async fn build_internal_plan(
        dataset: Arc<Dataset>,
        options: &FilteredReadOptions,
        index_input: Option<&Arc<dyn ExecutionPlan>>,
        partition: usize,
        ctx: Arc<TaskContext>,
        candidate_fragments: Option<&RoaringBitmap>,
    ) -> Result<FilteredReadInternalPlan> {
        if let Some(candidates) = candidate_fragments
            && candidates.is_empty()
        {
            return Ok(FilteredReadInternalPlan::empty(
                options.scan_range_after_filter.clone(),
            ));
        }

        if let Some(index_input) = index_input {
            return Self::build_internal_plan_for_index(
                dataset,
                options,
                index_input,
                partition,
                ctx,
                candidate_fragments,
            )
            .await;
        }
        Self::build_internal_plan_with_evaluated_index(dataset, options, None, candidate_fragments)
            .await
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
            .get_or_try_init(|| {
                Self::build_internal_plan(dataset, options, index_input, partition, ctx, None)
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
        let fragments = self.options.load_fragments(&self.dataset).await?;
        Ok(internal_plan.to_external_plan(&fragments))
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
        let decoded_column_widths = self.decoded_column_widths.clone();
        let plan_cell = self.plan.clone();
        let materialization_context = self.materialization_context.clone();
        let single_partition = matches!(
            options.threading_mode,
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_)
        );
        let consumers = self.multipart_consumers.clone();
        // Track returned streams even before their first poll. An unpolled
        // sibling can still consume units after another partition stops.
        let consumer = (!single_partition).then(|| consumers.subscribe());

        let output_schema = self.schema();
        let stream = futures::stream::once(async move {
            let mut running_stream = running_stream_lock.lock().await;
            let inner = if let Some(running_stream) = &*running_stream {
                running_stream.get_stream(&metrics, partition)
            } else {
                let has_dynamic_filters = !options.pushed_dynamic_filters.is_empty();
                let pushed_dynamic_conjunction =
                    dynamic_filter::combine_physical_conjuncts(&options.pushed_dynamic_filters);
                let mut dynamic_pruner_for_opener = None;
                let mut initial_candidates: Option<RoaringBitmap> = None;
                let mut shared_opened_indices: Option<OpenedScalarIndexCache> = None;

                if plan_cell.get().is_none()
                    && !options.with_deleted_rows
                    && options.scan_range_before_filter.is_none()
                {
                    let pushed_static_expr = options.active_pushed_static_filter_expr();
                    if pushed_dynamic_conjunction.is_some() || pushed_static_expr.is_some() {
                        shared_opened_indices = Some(OpenedScalarIndexCache::default());
                    }

                    if let Some(conjunction) = pushed_dynamic_conjunction.clone() {
                        let (pruner, is_watching) = dynamic_filter::DynamicFragmentPruner::new(
                            dataset.clone(),
                            output_schema.clone(),
                            conjunction,
                            options.use_scalar_index,
                            options.ignored_scalar_index_names.clone(),
                            options.fragments.as_deref().map(Vec::as_slice),
                            shared_opened_indices.clone().unwrap_or_default(),
                        )
                        .await
                        .map_err(|e| DataFusionError::External(e.into()))?;
                        let pruner = Arc::new(pruner);
                        if let Some(candidates) = pruner
                            .initial_candidates()
                            .await
                            .map_err(|e| DataFusionError::External(e.into()))?
                        {
                            initial_candidates = Some(candidates.as_ref().clone());
                        }
                        if is_watching {
                            dynamic_pruner_for_opener = Some(pruner);
                        }
                    }

                    if let Some(pushed_static_expr) = pushed_static_expr
                        && !initial_candidates
                            .as_ref()
                            .is_some_and(RoaringBitmap::is_empty)
                    {
                        let mut static_cache = None;
                        let mut static_candidates = dataset
                            .candidate_fragment_ids_for_expr_cached(
                                &pushed_static_expr,
                                options.use_scalar_index,
                                options.ignored_scalar_index_names.as_ref(),
                                &mut static_cache,
                                shared_opened_indices.as_ref(),
                            )
                            .await
                            .map_err(|e| DataFusionError::External(e.into()))?;
                        static_candidates |= dynamic_filter::non_manifest_fragment_bitmap(
                            dataset.as_ref(),
                            options.fragments.as_deref().map(Vec::as_slice),
                        )
                        .await
                        .map_err(|e| DataFusionError::External(e.into()))?;
                        initial_candidates = Some(match initial_candidates {
                            Some(existing) => existing & static_candidates,
                            None => static_candidates,
                        });
                    }
                }

                // Build the internal plan. An explicit precomputed plan (`plan_cell`)
                // remains strictly authoritative (never bypassed by `build_internal_plan`).
                // Dynamic/static filter pruning NEVER mutates shared `plan_cell` (`self.plan`),
                // and eliminates pruned fragments before opening deletion vectors or data files.
                let plan = if let Some(existing_plan) = plan_cell.get() {
                    existing_plan.clone()
                } else if let Some(candidates) = &initial_candidates
                    && candidates.is_empty()
                {
                    options.fragments = Some(Arc::new(Vec::new()));
                    FilteredReadInternalPlan::empty(options.scan_range_after_filter.clone())
                } else if index_input.is_none() && options.reads_all_live_rows() {
                    if let Some(candidates) = &initial_candidates {
                        let narrowed: Vec<Fragment> = options
                            .load_fragments(&dataset)
                            .await
                            .map_err(|e| DataFusionError::External(e.into()))?
                            .iter()
                            .filter(|fragment| candidates.contains(fragment.id as u32))
                            .cloned()
                            .collect();
                        options.fragments = Some(Arc::new(narrowed));
                    }
                    FilteredReadInternalPlan::for_all_live_rows(&dataset, &options)
                        .await
                        .map_err(|e| DataFusionError::External(e.into()))?
                } else if let Some(input) = &index_input {
                    let scoped_index_input = match &shared_opened_indices {
                        Some(cache) => attach_shared_opened_indices(input, &dataset, cache)
                            .map_err(|e| DataFusionError::External(e.into()))?,
                        None => input.clone(),
                    };
                    let plan = Self::build_internal_plan_for_index(
                        dataset.clone(),
                        &options,
                        &scoped_index_input,
                        partition,
                        context.clone(),
                        initial_candidates.as_ref(),
                    )
                    .await
                    .map_err(|e| DataFusionError::External(e.into()))?;
                    if let Some(candidates) = &initial_candidates {
                        let narrowed: Vec<Fragment> = options
                            .load_fragments(&dataset)
                            .await
                            .map_err(|e| DataFusionError::External(e.into()))?
                            .iter()
                            .filter(|fragment| candidates.contains(fragment.id as u32))
                            .cloned()
                            .collect();
                        options.fragments = Some(Arc::new(narrowed));
                    } else if !has_dynamic_filters {
                        let _ = plan_cell.set(plan.clone());
                    }
                    plan
                } else if has_dynamic_filters || initial_candidates.is_some() {
                    let plan = Self::build_internal_plan(
                        dataset.clone(),
                        &options,
                        None,
                        partition,
                        context.clone(),
                        initial_candidates.as_ref(),
                    )
                    .await
                    .map_err(|e| DataFusionError::External(e.into()))?;
                    if let Some(candidates) = &initial_candidates {
                        let narrowed: Vec<Fragment> = options
                            .load_fragments(&dataset)
                            .await
                            .map_err(|e| DataFusionError::External(e.into()))?
                            .iter()
                            .filter(|fragment| candidates.contains(fragment.id as u32))
                            .cloned()
                            .collect();
                        options.fragments = Some(Arc::new(narrowed));
                    }
                    plan
                } else {
                    Self::get_or_create_plan_impl(
                        &plan_cell,
                        dataset.clone(),
                        &options,
                        None,
                        partition,
                        context.clone(),
                    )
                    .await
                    .map_err(|e| DataFusionError::External(e.into()))?
                    .clone()
                };
                let used_index = index_input.is_some() && !plan.all_live_rows;
                // Release the execution-local cache reference before data I/O starts;
                // non-watching scans drop all retained segments immediately here.
                drop(shared_opened_indices);
                let scan_budget = query_read_budget(&dataset.session, &context).map(|reader| {
                    ScanBudget::new(
                        reader,
                        super::budget_wait_time(
                            metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                        ),
                    )
                    .with_decoded_column_widths(decoded_column_widths)
                });
                let fragments = options
                    .load_fragments(&dataset)
                    .await
                    .map_err(|e| DataFusionError::External(e.into()))?;
                let new_running_stream = FilteredReadStream::try_new(
                    dataset,
                    options,
                    fragments,
                    Arc::new(FilteredReadGlobalMetrics::new(&metrics)),
                    plan,
                    None,
                    None,
                    None,
                    used_index,
                    materialization_context,
                    true,
                    scan_budget,
                    Some(&metrics),
                    dynamic_pruner_for_opener,
                    pushed_dynamic_conjunction,
                )
                .map_err(|e| DataFusionError::External(e.into()))?;
                if let Some(shared) = &new_running_stream.budgeted_tasks {
                    consumers.attach(shared);
                }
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
        .try_flatten()
        .finally(move || drop(consumer));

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

    #[cfg(test)]
    pub(crate) async fn peak_live_units(&self) -> Option<usize> {
        self.running_stream
            .lock()
            .await
            .as_ref()
            .and_then(|s| s.budgeted_tasks.as_ref())
            .map(SharedAdmittedTasks::peak_live_units)
    }

    pub(crate) fn with_native_scalar_index_range(&self, range: Range<u64>) -> Result<Option<Self>> {
        let options = &self.options;
        if !self.dataset.manifest.uses_stable_row_ids()
            || !self
                .index_input()
                .is_some_and(|input| input.is::<ScalarIndexExec>())
            || self.plan.get().is_some()
            || !matches!(
                options.threading_mode,
                FilteredReadThreadingMode::OnePartitionMultipleThreads(_)
            )
            || options.full_filter.is_none()
            || options.refine_filter.is_some()
            || !options.pushed_dynamic_filters.is_empty()
            || options.scan_range_before_filter.is_some()
            || options.scan_range_after_filter.is_some()
            || options.physical_row_addr_prefilter.is_some()
            || options.overlay_block.is_some()
            || options.with_deleted_rows
            || options
                .fragments
                .as_ref()
                .is_some_and(|fragments| has_repeated_fragment_ids(fragments))
        {
            return Ok(None);
        }

        let options = options.clone().with_scan_range_after_filter(range)?;
        let read = Self::try_new(self.dataset.clone(), options, self.index_input().cloned())?;
        Ok(Some(self.carry_read_estimates(read)))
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
        let mut read = Self::try_new(self.dataset.clone(), options, self.index_input().cloned())?;
        self.propagate_precomputed_plan(&mut read);
        Ok(self.carry_read_estimates(read))
    }

    /// Rebind any pushed dynamic filter consumer whose `expression_id` matches
    /// `old_expression_id` onto `new_producer`, preserving the consumer's existing
    /// source-expression children mapping (e.g. across swapped column aliases).
    /// Returns `Ok(None)` if `old_expression_id` is not present.
    pub(crate) fn with_rebound_dynamic_filter(
        &self,
        old_expression_id: u64,
        new_producer: &Arc<DynamicFilterPhysicalExpr>,
    ) -> Result<Option<Self>> {
        if self.options.pushed_dynamic_filters.is_empty() {
            return Ok(None);
        }
        let mut found = false;
        let mut rebound_filters = Vec::with_capacity(self.options.pushed_dynamic_filters.len());
        let expected_arity = new_producer.children().len();
        for filter in &self.options.pushed_dynamic_filters {
            let mut drop_filter = false;
            let transformed = filter
                .clone()
                .transform_up(|node| {
                    let Some(existing) = node.downcast_ref::<DynamicFilterPhysicalExpr>() else {
                        return Ok(Transformed::no(node));
                    };
                    if existing.expression_id() != Some(old_expression_id) {
                        return Ok(Transformed::no(node));
                    }
                    found = true;
                    let preserved_children: Vec<Arc<dyn PhysicalExpr>> =
                        existing.children().into_iter().cloned().collect();
                    if preserved_children.len() != expected_arity {
                        drop_filter = true;
                        return Ok(Transformed::no(node));
                    }
                    let rebound = new_producer.clone().with_new_children(preserved_children)?;
                    Ok(Transformed::yes(rebound))
                })?
                .data;
            if !drop_filter {
                rebound_filters.push(transformed);
            }
        }
        if !found {
            return Ok(None);
        }
        let mut options = self.options.clone();
        options.pushed_dynamic_filters = rebound_filters;
        let mut read = Self::try_new(self.dataset.clone(), options, self.index_input().cloned())?;
        self.propagate_precomputed_plan(&mut read);
        Ok(Some(self.carry_read_estimates(read)))
    }

    /// Return the pre-computed plan if one exists, without triggering initialization.
    pub fn plan(&self) -> Option<FilteredReadPlan> {
        self.plan.get().map(|p| {
            let fragments = self
                .options
                .fragments
                .as_ref()
                .unwrap_or_else(|| self.dataset.fragments());
            p.to_external_plan(fragments)
        })
    }

    fn execute_row_stream(
        &self,
        source: &Arc<RowStreamSource>,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let budget_reader = query_read_budget(&self.dataset.session, &context);
        let target_partitions = explicit_target_partitions(context.session_config());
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
        let decoded_column_widths = self.decoded_column_widths.clone();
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
                budget_reader,
                decoded_column_widths,
            ));
            Ok::<_, DataFusionError>(row_stream_read.apply(
                input_stream,
                fixed_row_limit,
                target_partitions,
            ))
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

/// How many batches run concurrently by default.  Each batch's read already
/// carries the full fragment-readahead and decode parallelism, so a shallow
/// pipeline keeps the I/O pipe full when the rows are scattered; running every
/// batch at once only multiplies that into lock contention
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
    /// Under a read memory limit, the reader whose siblings read each batch.
    scan_budget: Option<ScanBudget>,
}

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
        budget_reader: Option<BudgetReader>,
        decoded_column_widths: Option<Arc<DecodedColumnWidths>>,
    ) -> Self {
        let scan_scheduler =
            FilteredReadStream::make_scan_scheduler(&dataset, &source.read_options);
        let base_schedulers =
            FilteredReadStream::make_base_schedulers(&dataset, &source.read_options);
        let mut global_metrics = FilteredReadGlobalMetrics::new(metrics);
        global_metrics.scoped_io_stats = source.read_options.scoped_io_stats.clone();
        Self {
            dataset,
            source,
            carried_schema,
            output_schema,
            scan_scheduler,
            base_schedulers,
            materialization_context,
            stable_row_id_fragments: OnceCell::new(),
            global_metrics: Arc::new(global_metrics),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            // `collect_all` gathers each batch's whole read before returning it.
            scan_budget: budget_reader.map(|reader| {
                ScanBudget::whole_read(
                    reader,
                    super::budget_wait_time(
                        metrics.new_time(READ_BUDGET_WAIT_TIME_METRIC, partition),
                    ),
                )
                .with_decoded_column_widths(decoded_column_widths)
            }),
        }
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
        // Unknown and out-of-scope fragments drop like stale keys.
        let descriptors: Vec<Option<(usize, Cow<'_, Fragment>)>> = match &options.fragments {
            Some(fragments) => addrs
                .iter()
                .map(|(fragment_id, _)| {
                    let position = *self.source.scoped_fragment_positions.get(fragment_id)?;
                    Some((position, Cow::Borrowed(&fragments[position])))
                })
                .collect(),
            None => {
                let ids: Vec<u64> = addrs.iter().map(|(&id, _)| u64::from(id)).collect();
                let fragments = self.dataset.load_fragments(&ids).await?;
                ids.iter()
                    .zip(fragments)
                    .map(|(&id, fragment)| Some((id as usize, fragment?)))
                    .collect()
            }
        };
        let fragment_futures = addrs
            .iter()
            .zip(descriptors)
            .filter_map(|((&fragment_id, requested), descriptor)| {
                let (position, descriptor) = descriptor?;
                let dataset = self.dataset.clone();
                let table = table.clone();
                let descriptor = descriptor.into_owned();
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
            .buffered(self.dataset.table_state.storage.io_parallelism())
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
                ranges_exclude_deletions: false,
                rows,
                all_live_rows: false,
                physical_selection: None,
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
                ranges_exclude_deletions: false,
                rows,
                all_live_rows: false,
                physical_selection: None,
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
                        FilteredReadStream::intersect_ranges_with_bitmap(&offsets, bitmap)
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
            ranges_exclude_deletions: false,
            rows,
            all_live_rows: false,
            physical_selection: None,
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
    async fn planned_read(
        &self,
        internal_plan: FilteredReadInternalPlan,
        options: FilteredReadOptions,
        batch_index: u32,
    ) -> DataFusionResult<FilteredReadStream> {
        let fragment_count = self.source.read_options.fragments.as_ref().map_or_else(
            || self.dataset.count_fragments(),
            |fragments| fragments.len(),
        );
        // Use the full scope as the stride even when this batch reads a subset.
        let priority_offset = batch_index.saturating_mul(fragment_count as u32);
        let fragments = options.load_fragments(&self.dataset).await?;
        Ok(FilteredReadStream::try_new(
            self.dataset.clone(),
            options,
            fragments,
            self.global_metrics.clone(),
            internal_plan,
            Some(self.scan_scheduler.clone()),
            Some(self.base_schedulers.clone()),
            Some(priority_offset),
            false,
            self.materialization_context.clone(),
            false,
            self.scan_budget.as_ref().map(ScanBudget::sibling),
            None,
            None,
            None,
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
        // A key that repeats in the input gets one copy of its fetched row
        // per repeat; charge those copies beyond what the read reserved.
        let copies = match &self.scan_budget {
            Some(scan_budget) => {
                let fetched = |batch: &RecordBatch| -> DataFusionResult<u64> {
                    let columns = batch.project_by_schema(&self.source.new_fields_schema)?;
                    Ok(columns.get_array_memory_size() as u64)
                };
                let growth = fetched(&output)?.saturating_sub(fetched(read_data.batch())?);
                (growth > 0).then(|| scan_budget.charge(growth))
            }
            None => None,
        };
        let attached = read_data.with_batch(output);
        Ok(match copies {
            Some(copies) => attached.with_reservation(Arc::new(copies)),
            None => attached,
        })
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
            let mut columns = projected_column_names(&source.read_options.projection);
            // The internal projection can include the input key for row alignment.
            // Show the system columns from the schema of newly read fields.
            columns.extend(
                source
                    .new_fields_schema
                    .fields()
                    .iter()
                    .filter(|field| is_system_column(field.name()))
                    .map(|field| field.name().clone()),
            );
            let columns = columns.join(", ");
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
        let dynamic_filters = if self.options.pushed_dynamic_filters.is_empty() {
            None
        } else {
            Some(
                self.options
                    .pushed_dynamic_filters
                    .iter()
                    .map(|f| f.to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        };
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
                        .unwrap_or_else(|| self.dataset.count_fragments()),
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
                )?;
                if let Some(dynamic_filters) = dynamic_filters {
                    write!(f, ", dynamic_filter=[{}]", dynamic_filters)?;
                }
                Ok(())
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
                        .unwrap_or_else(|| self.dataset.count_fragments()),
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
                )?;
                if let Some(dynamic_filters) = dynamic_filters {
                    write!(f, "\ndynamic_filter=[{}]", dynamic_filters)?;
                }
                Ok(())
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
                && !self.options.has_any_filter()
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
        df_stats.num_rows = if self.options.pushed_dynamic_filters.is_empty() {
            total_rows
        } else {
            total_rows.to_inexact()
        };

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
                .map(|(_, physical_filter)| physical_filter)
                .chain(self.options.pushed_dynamic_filters.iter()),
            f,
        )
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> DataFusionResult<FilterDescription> {
        Ok(FilterDescription::all_unsupported(
            &parent_filters,
            &self.children(),
        ))
    }

    fn handle_child_pushdown_result(
        &self,
        phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> DataFusionResult<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let num_filters = child_pushdown_result.parent_filters.len();
        if num_filters == 0 {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![],
            ));
        }
        if self.row_stream_input().is_some()
            || self.options.scan_range_before_filter.is_some()
            || self.options.scan_range_after_filter.is_some()
            || self.options.with_deleted_rows
            || self.plan.get().is_some()
        {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; num_filters],
            ));
        }

        let output_schema = self.schema();
        let dataset_schema = ArrowSchema::from(self.dataset.schema());
        let has_index_input = self.index_input().is_some();
        let mut updated_options = self.options.clone();
        let mut any_pushed = false;
        let mut results = Vec::with_capacity(num_filters);

        for parent_filter in child_pushdown_result.parent_filters {
            let expr = parent_filter.filter;
            if !dynamic_filter::validate_physical_expr_columns(&expr, output_schema.as_ref()) {
                results.push(PushedDown::No);
                continue;
            }

            if DynamicFilterTracking::classify(&expr).contains_dynamic_filter() {
                if phase != FilterPushdownPhase::Post {
                    results.push(PushedDown::No);
                    continue;
                }
                let already_present = updated_options
                    .pushed_dynamic_filters
                    .iter()
                    .any(|existing| Arc::ptr_eq(existing, &expr) || existing.eq(&expr));
                if !already_present {
                    updated_options.pushed_dynamic_filters.push(expr);
                    any_pushed = true;
                }
                results.push(PushedDown::Yes);
                continue;
            }

            let Some(logical_expr) =
                dynamic_filter::physical_expr_to_logical_expr(&expr, output_schema.as_ref())
            else {
                results.push(PushedDown::No);
                continue;
            };
            if !dynamic_filter::is_wire_safe_static_filter(&logical_expr, &dataset_schema) {
                results.push(PushedDown::No);
                continue;
            }
            let Ok(read_proj) = updated_options.projection.clone().union_columns(
                filter_read_columns(&logical_expr, &updated_options.projection),
                OnMissing::Error,
            ) else {
                results.push(PushedDown::No);
                continue;
            };
            let read_schema = public_blob_v2_binary_projection_schema(&read_proj);
            if lance_datafusion::planner::Planner::new(read_schema)
                .create_physical_expr(&logical_expr)
                .is_err()
            {
                results.push(PushedDown::No);
                continue;
            }
            if updated_options
                .merge_pushed_static_filter(logical_expr, expr, has_index_input)
                .is_err()
            {
                results.push(PushedDown::No);
                continue;
            }
            any_pushed = true;
            results.push(PushedDown::Yes);
        }

        let mut propagation: FilterPushdownPropagation<Arc<dyn ExecutionPlan>> =
            FilterPushdownPropagation::with_parent_pushdown_result(results);
        if any_pushed {
            let rebuilt = Self::try_new(
                self.dataset.clone(),
                updated_options,
                self.input.row_set_plan().cloned(),
            )
            .map_err(|e| DataFusionError::External(e.into()))?;
            let updated: Arc<dyn ExecutionPlan> = Arc::new(self.carry_read_estimates(rebuilt));
            propagation = propagation.with_updated_node(updated);
        }
        Ok(propagation)
    }

    fn reset_state(self: Arc<Self>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let mut options = self.options.clone();
        options.pushed_dynamic_filters.clear();
        let child = self.input.child().cloned();
        let mut rebuilt = Self::try_new(self.dataset.clone(), options, child)
            .map_err(|e| DataFusionError::External(e.into()))?;
        if self.has_precomputed_plan {
            self.propagate_precomputed_plan(&mut rebuilt);
        }
        Ok(Arc::new(self.carry_read_estimates(rebuilt)))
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
            let mut rebuilt = Self::try_new(self.dataset.clone(), self.options.clone(), child)
                .map_err(|e| DataFusionError::External(e.into()))?;
            self.propagate_precomputed_plan(&mut rebuilt);
            Ok(Arc::new(self.carry_read_estimates(rebuilt)))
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
        let representative = !self.options.has_any_filter()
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

    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
        self.try_narrow_structs(projection)
    }

    fn fetch(&self) -> Option<usize> {
        if self.row_stream_input().is_some() || !self.options.pushed_dynamic_filters.is_empty() {
            return None;
        }
        if self.options.full_filter.is_none() {
            self.options
                .scan_range_before_filter
                .as_ref()
                .map(|range| (range.end - range.start) as usize)
        } else if !self.dataset.manifest.uses_stable_row_ids() {
            self.options
                .scan_range_after_filter
                .as_ref()
                .map(|range| (range.end - range.start) as usize)
        } else {
            // An existing stable-ID page cannot be replaced by with_fetch.
            // Keep DataFusion from treating a tighter outer limit as satisfied.
            None
        }
    }

    fn supports_limit_pushdown(&self) -> bool {
        // A limit pushes through to a row-stream input (one output row per
        // input row); the other selectors have no node to push it to
        self.row_stream_input().is_some()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let options = &self.options;
        if self.row_stream_input().is_some()
            || !options.pushed_dynamic_filters.is_empty()
            || self.has_precomputed_plan
            || self.plan.get().is_some()
        {
            return None;
        }
        // TODO: Support multiple partitions in the future by coordinating limits across partitions
        if matches!(
            options.threading_mode,
            FilteredReadThreadingMode::MultiplePartitions(_)
        ) {
            return None;
        }
        let limit = limit?;

        if self.dataset.manifest.uses_stable_row_ids()
            || options
                .fragments
                .as_ref()
                .is_some_and(|fragments| has_repeated_fragment_ids(fragments))
        {
            return None;
        }

        let mut updated_options = options.clone();

        if options.full_filter.is_none() && options.refine_filter.is_none() {
            // A before-filter range trims raw scan positions, which is only valid for
            // an unindexed full scan. With an index_input (e.g. an external row mask or
            // a scalar-index result) the rows are selected by that input, so a pre-range
            // would apply before selection and keep the wrong rows; leave the limit to a
            // node above the read instead.
            if options.scan_range_before_filter.is_some()
                || options.physical_row_addr_prefilter.is_some()
                || self.index_input().is_some()
            {
                return None;
            }
            updated_options.scan_range_before_filter = Some(0..(limit as u64));
        } else {
            if options.scan_range_after_filter.is_some() {
                return None;
            }
            updated_options.scan_range_after_filter = Some(0..(limit as u64));
        }

        match Self::try_new(
            self.dataset.clone(),
            updated_options,
            self.input.row_set_plan().cloned(),
        ) {
            Ok(exec) => Some(Arc::new(self.carry_read_estimates(exec))),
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
