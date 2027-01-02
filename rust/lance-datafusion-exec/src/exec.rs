// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for working with datafusion execution plans

use std::{
    collections::{HashMap, HashSet},
    num::NonZero,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use arrow_array::RecordBatch;
use arrow_schema::Schema as ArrowSchema;
use datafusion_common::config::ConfigNonZeroUsize;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{DataFusionError, Statistics, utils::get_available_parallelism};
use datafusion_execution::{
    TaskContext,
    config::SessionConfig,
    disk_manager::DiskManagerBuilder,
    memory_pool::{
        FairSpillPool, MemoryLimit, MemoryPool, PeakRecordingPool, TrackConsumersPool,
        UnboundedMemoryPool,
    },
    runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
};
use datafusion_physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion_physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, SendableRecordBatchStream, StatisticsArgs,
    coalesce_partitions::CoalescePartitionsExec,
    display::DisplayableExecutionPlan,
    execution_plan::{Boundedness, CardinalityEffect, EmissionType},
    metrics::MetricValue,
    sorts::sort_preserving_merge::SortPreservingMergeExec,
    stream::RecordBatchStreamAdapter,
};

use futures::{Stream, StreamExt, stream};
use lance_arrow::SchemaExt;
use lance_core::{
    Error, Result,
    memory::{
        Component, cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes, register_component,
    },
    utils::{
        futures::FinallyStreamExt,
        tracing::{EXECUTION_PLAN_RUN, TRACE_EXECUTION},
    },
};
use log::{debug, info, warn};

use crate::{
    chunker::StrictBatchSizeStream,
    utils::{
        BYTES_READ_METRIC, INDEX_CACHE_HITS_METRIC, INDEX_CACHE_MISSES_METRIC,
        INDEX_COMPARISONS_METRIC, INDICES_LOADED_METRIC, IOPS_METRIC, MetricsExt,
        PARTS_LOADED_METRIC, PEAK_RESERVED_BYTES_METRIC, READ_MAX_GAP_TIME_NS_METRIC,
        READ_MAX_TIME_NS_METRIC, REQUESTS_METRIC,
    },
};

mod record_batch;
pub use record_batch::RecordBatchExec;

/// An source execution node created from an existing stream
///
/// It can only be used once, and will return the stream.  After that the node
/// is exhausted.
///
/// Note: the stream should be finite, otherwise we will report datafusion properties
/// incorrectly.
pub struct OneShotExec {
    stream: Mutex<Option<SendableRecordBatchStream>>,
    // We save off a copy of the schema to speed up formatting and so ExecutionPlan::schema & display_as
    // can still function after exhausted
    schema: Arc<ArrowSchema>,
    properties: Arc<PlanProperties>,
}

impl OneShotExec {
    /// Create a new instance from a given stream
    pub fn new(stream: SendableRecordBatchStream) -> Self {
        let schema = stream.schema();
        Self {
            stream: Mutex::new(Some(stream)),
            schema: schema.clone(),
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::RoundRobinBatch(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        }
    }

    pub fn from_batch(batch: RecordBatch) -> Self {
        let schema = batch.schema();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        Self::new(stream)
    }
}

impl std::fmt::Debug for OneShotExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stream = self.stream.lock().unwrap();
        f.debug_struct("OneShotExec")
            .field("exhausted", &stream.is_none())
            .field("schema", self.schema.as_ref())
            .finish()
    }
}

impl DisplayAs for OneShotExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let stream = self.stream.lock().unwrap();
        let exhausted = if stream.is_some() { "" } else { "EXHAUSTED" };
        let columns = self
            .schema
            .field_names()
            .iter()
            .copied()
            .cloned()
            .collect::<Vec<_>>();
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "OneShotStream: {}columns=[{}]",
                    exhausted,
                    columns.join(",")
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "OneShotStream\nexhausted={}\ncolumns=[{}]",
                    exhausted,
                    columns.join(",")
                )
            }
        }
    }
}

impl ExecutionPlan for OneShotExec {
    fn name(&self) -> &str {
        "OneShotExec"
    }

    fn schema(&self) -> arrow_schema::SchemaRef {
        self.schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion_common::Result<TreeNodeRecursion>,
    ) -> datafusion_common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        // OneShotExec has no children, so this should only be called with an empty vector
        if !children.is_empty() {
            return Err(datafusion_common::DataFusionError::Internal(
                "OneShotExec does not support children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> datafusion_common::Result<SendableRecordBatchStream> {
        let stream = self
            .stream
            .lock()
            .map_err(|err| DataFusionError::Execution(err.to_string()))?
            .take();
        if let Some(stream) = stream {
            Ok(stream)
        } else {
            Err(DataFusionError::Execution(
                "OneShotExec has already been executed".to_string(),
            ))
        }
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
}

/// Callback for reporting statistics after a scan
pub type ExecutionStatsCallback = Arc<dyn Fn(&ExecutionSummaryCounts) + Send + Sync>;

/// Terminal state at the diagnostics finalization boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionOutcome {
    /// The output stream was exhausted successfully.
    Complete,
    /// Execution returned an error; measurements describe partial work.
    Failed,
    /// The consumer dropped the stream before exhaustion; work may still be stopping.
    Cancelled,
}

/// Measurements captured once when a diagnostic stream ends, fails, or is dropped.
#[derive(Clone, Debug)]
pub struct ExecutionDiagnostics {
    /// First execution error, absent on successful exhaustion or early drop without error.
    pub error: Option<String>,
    /// Whether output was completely consumed.
    pub outcome: ExecutionOutcome,
    /// Independently measured wall time since starting execution.
    pub elapsed: Duration,
    /// Compatible count/time aggregation, possibly partial.
    pub summary: ExecutionSummaryCounts,
    /// Individual operator measurements, including unaggregated memory peaks.
    pub operators: Vec<OperatorMetrics>,
}

/// Receives exactly one terminal report per successfully created diagnostic stream.
pub type ExecutionDiagnosticsCallback = Arc<dyn Fn(&ExecutionDiagnostics) + Send + Sync>;

struct DiagnosticStream {
    error: Option<String>,
    stream: SendableRecordBatchStream,
    plan: Arc<dyn ExecutionPlan>,
    started: Instant,
    callback: Option<ExecutionDiagnosticsCallback>,
}

impl DiagnosticStream {
    fn finish(&mut self, outcome: ExecutionOutcome) {
        if let Some(callback) = self.callback.take() {
            let mut summary = ExecutionSummaryCounts::default();
            collect_execution_metrics(self.plan.as_ref(), &mut summary);
            callback(&ExecutionDiagnostics {
                error: self.error.clone(),
                outcome,
                elapsed: self.started.elapsed(),
                summary,
                operators: collect_operator_metrics(self.plan.as_ref()),
            });
        }
    }
}

impl Stream for DiagnosticStream {
    type Item = datafusion_common::Result<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let result = this.stream.as_mut().poll_next(cx);
        match &result {
            Poll::Ready(None) => this.finish(ExecutionOutcome::Complete),
            Poll::Ready(Some(Err(error))) => {
                this.error = Some(error.to_string());
                this.finish(ExecutionOutcome::Failed);
            }
            _ => {}
        }
        result
    }
}

impl Drop for DiagnosticStream {
    fn drop(&mut self) {
        self.finish(ExecutionOutcome::Cancelled);
    }
}

/// Execute with terminal diagnostics without changing the existing scan callback contract.
///
/// The callback runs once on exhaustion, the first stream error, or early drop.
/// Failure/cancellation snapshots may precede background task shutdown and are
/// explicitly partial. No callback is made when starting execution fails.
/// The callback must not panic. This API adds no sampler or process metric labels.
pub fn execute_plan_with_diagnostics(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    context: Arc<TaskContext>,
    callback: ExecutionDiagnosticsCallback,
) -> Result<SendableRecordBatchStream> {
    let started = Instant::now();
    let plan = prepare_plan_for_execution(plan, &options)?;
    let stream = execute_prepared_plan_with_context(plan.clone(), options, context)?;
    let schema = stream.schema();
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        DiagnosticStream {
            error: None,
            stream,
            plan,
            started,
            callback: Some(callback),
        },
    )))
}

/// A numeric operator measurement, without aggregation across partitions or nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionMetricValue {
    /// Cumulative events, rows, or bytes, as identified by the metric name.
    Count(usize),
    /// A current value or high-water mark. Peaks must not be summed into a query peak.
    Gauge(usize),
    /// Operator peak accounted memory, in bytes. This is not a query-wide peak.
    PeakMemoryBytes(usize),
    /// Accumulated stage time; concurrent stages can overlap.
    Time(Duration),
}

/// One measurement at its original operator and partition boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionMetric {
    /// Producer-defined name, including the unit for byte measurements.
    pub name: String,
    /// Partition number, or `None` for an operator-wide measurement.
    pub partition: Option<usize>,
    /// Producer labels, retained independently of process metric export.
    pub labels: Vec<(String, String)>,
    /// Typed value. Missing measurements are omitted rather than filled with zero.
    pub value: ExecutionMetricValue,
}

/// Metrics for a single node in a physical execution plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperatorMetrics {
    /// Child indices from the root; distinguishes repeated instances of the same operator.
    pub path: Vec<usize>,
    /// [`ExecutionPlan::name`] of the producer.
    pub name: String,
    /// Numeric measurements. Unsupported custom metrics and timestamps are omitted.
    pub metrics: Vec<ExecutionMetric>,
}

/// Snapshot numeric metrics while preserving operator identity, kind, and partition.
///
/// An empty metric list means the operator exposes no supported measurements.
/// Gauge values are never aggregated. Use [`collect_execution_metrics`] for the
/// compatible count/time summary.
pub fn collect_operator_metrics(plan: &dyn ExecutionPlan) -> Vec<OperatorMetrics> {
    fn visit(plan: &dyn ExecutionPlan, path: Vec<usize>, output: &mut Vec<OperatorMetrics>) {
        let metrics = plan
            .metrics()
            .map(|metrics| {
                metrics
                    .iter()
                    .filter_map(|metric| {
                        let value = match metric.value() {
                            MetricValue::OutputRows(count)
                            | MetricValue::OutputBytes(count)
                            | MetricValue::OutputBatches(count)
                            | MetricValue::SpillCount(count)
                            | MetricValue::SpilledBytes(count)
                            | MetricValue::SpilledRows(count)
                            | MetricValue::Count { count, .. } => {
                                ExecutionMetricValue::Count(count.value())
                            }
                            MetricValue::PeakMemoryUsage { gauge, .. } => {
                                ExecutionMetricValue::PeakMemoryBytes(gauge.value())
                            }
                            MetricValue::CurrentMemoryUsage(gauge)
                            | MetricValue::Gauge { gauge, .. } => {
                                ExecutionMetricValue::Gauge(gauge.value())
                            }
                            MetricValue::ElapsedCompute(time) | MetricValue::Time { time, .. } => {
                                ExecutionMetricValue::Time(
                                    Duration::from_nanos(time.value() as u64),
                                )
                            }
                            _ => return None,
                        };
                        Some(ExecutionMetric {
                            name: metric.value().name().to_owned(),
                            partition: metric.partition(),
                            labels: metric
                                .labels()
                                .iter()
                                .map(|label| (label.name().to_owned(), label.value().to_owned()))
                                .collect(),
                            value,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        output.push(OperatorMetrics {
            path: path.clone(),
            name: plan.name().to_owned(),
            metrics,
        });
        for (index, child) in plan.children().into_iter().enumerate() {
            let mut child_path = path.clone();
            child_path.push(index);
            visit(child.as_ref(), child_path, output);
        }
    }
    let mut output = Vec::new();
    visit(plan, Vec::new(), &mut output);
    output
}

#[derive(Default, Clone)]
pub struct LanceExecutionOptions {
    pub use_spilling: bool,
    pub mem_pool_size: Option<u64>,
    pub max_temp_directory_size: Option<u64>,
    pub batch_size: Option<usize>,
    pub target_partition: Option<usize>,
    pub execution_stats_callback: Option<ExecutionStatsCallback>,
    pub skip_logging: bool,
}

impl std::fmt::Debug for LanceExecutionOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceExecutionOptions")
            .field("use_spilling", &self.use_spilling)
            .field("mem_pool_size", &self.mem_pool_size)
            .field("max_temp_directory_size", &self.max_temp_directory_size)
            .field("batch_size", &self.batch_size)
            .field("target_partition", &self.target_partition)
            .field("skip_logging", &self.skip_logging)
            .field(
                "execution_stats_callback",
                &self.execution_stats_callback.is_some(),
            )
            .finish()
    }
}

const DEFAULT_LANCE_MEM_POOL_SIZE_PER_PARTITION: u64 = 150 * 1024 * 1024;
/// Maximum headroom reserved for one external sort's non-spillable merge phase.
const MAX_SORT_SPILL_RESERVATION_BYTES: u64 = 40 * 1024 * 1024;
const DEFAULT_LANCE_MAX_TEMP_DIRECTORY_SIZE: u64 = 100 * 1024 * 1024 * 1024; // 100GB

impl LanceExecutionOptions {
    /// The number of partitions the DataFusion session will actually run with.
    ///
    /// When `target_partition` is not set we do not override the session config,
    /// so the session falls back to DataFusion's default `target_partitions`,
    /// which is the available parallelism (number of CPU cores). The memory pool
    /// must be sized for that effective partition count, not for a single
    /// partition, or sort-heavy plans exhaust the pool.
    fn effective_target_partition(&self) -> u64 {
        // DataFusion treats zero as "use the default", so the pool must use the
        // same effective partition count instead of sizing itself to zero bytes.
        match self.target_partition {
            Some(partitions) if partitions > 0 => partitions as u64,
            _ => get_available_parallelism() as u64,
        }
    }

    pub fn mem_pool_size(&self) -> u64 {
        self.mem_pool_size_with_default(DEFAULT_LANCE_MEM_POOL_SIZE_PER_PARTITION)
    }

    /// Resolves the memory-pool size for one execution partition.
    ///
    /// An explicit value always takes precedence over the supplied fallback.
    /// Otherwise `LANCE_MEM_POOL_SIZE` is used when set, and the fallback is
    /// multiplied by the effective partition count only when the environment
    /// variable is absent.
    ///
    /// ```
    /// use lance_datafusion_exec::exec::LanceExecutionOptions;
    ///
    /// let options = LanceExecutionOptions {
    ///     mem_pool_size: Some(64 * 1024 * 1024),
    ///     ..Default::default()
    /// };
    /// assert_eq!(
    ///     options.mem_pool_size_with_default(256 * 1024 * 1024),
    ///     64 * 1024 * 1024
    /// );
    /// ```
    pub fn mem_pool_size_with_default(&self, default_per_partition: u64) -> u64 {
        let num_partitions = self.effective_target_partition();
        self.mem_pool_size.unwrap_or_else(|| {
            std::env::var("LANCE_MEM_POOL_SIZE")
                .map(|s| match s.parse::<u64>() {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("Failed to parse LANCE_MEM_POOL_SIZE: {}, using default", e);
                        default_per_partition * num_partitions
                    }
                })
                .unwrap_or(default_per_partition * num_partitions)
        })
    }

    /// Headroom for merging one external sort's runs within the execution pool.
    ///
    /// ```
    /// use lance_datafusion_exec::exec::LanceExecutionOptions;
    /// let options = LanceExecutionOptions { mem_pool_size: Some(9000), ..Default::default() };
    /// assert_eq!(options.sort_spill_reservation_bytes(), 3000);
    /// ```
    pub fn sort_spill_reservation_bytes(&self) -> usize {
        (self.mem_pool_size() / 3).min(MAX_SORT_SPILL_RESERVATION_BYTES) as usize
    }

    pub fn max_temp_directory_size(&self) -> u64 {
        self.max_temp_directory_size.unwrap_or_else(|| {
            std::env::var("LANCE_MAX_TEMP_DIRECTORY_SIZE")
                .map(|s| match s.parse::<u64>() {
                    Ok(v) => v,
                    Err(e) => {
                        warn!(
                            "Failed to parse LANCE_MAX_TEMP_DIRECTORY_SIZE: {}, using default",
                            e
                        );
                        DEFAULT_LANCE_MAX_TEMP_DIRECTORY_SIZE
                    }
                })
                .unwrap_or(DEFAULT_LANCE_MAX_TEMP_DIRECTORY_SIZE)
        })
    }

    pub fn use_spilling(&self) -> bool {
        if !self.use_spilling {
            return false;
        }
        // Presence enables the bypass; the value is not parsed as a boolean.
        std::env::var("LANCE_BYPASS_SPILLING")
            .map(|_| {
                info!("Bypassing spilling because LANCE_BYPASS_SPILLING is set");
                false
            })
            .unwrap_or(true)
    }

    /// The batch size override for one execution, if any.
    ///
    /// Task contexts write this straight into the session config, which skips
    /// the `batch_size > 0` check that `SessionConfig::with_batch_size`
    /// asserts, so a zero is rejected here instead.
    pub fn validated_batch_size(&self) -> Result<Option<usize>> {
        match self.batch_size {
            Some(0) => Err(Error::invalid_input(
                "batch_size must be greater than 0, got 0",
            )),
            batch_size => Ok(batch_size),
        }
    }
}

/// Session-config extension holding the `target_partitions` a session was left
/// with because [`LanceExecutionOptions::target_partition`] was not set.
///
/// The default equals the core count, so the value alone cannot tell an
/// implicit default from an explicit limit of that size. A config whose
/// `target_partitions` differs from the held value was changed afterwards.
#[derive(Debug)]
pub struct DefaultTargetPartitions(pub usize);

/// Builds the session config for executing plans with `options`.
///
/// This ignores [`LanceExecutionOptions::batch_size`], which applies to one
/// execution rather than to a session.
pub fn new_session_config(options: &LanceExecutionOptions) -> SessionConfig {
    let mut session_config = SessionConfig::new();
    session_config = match options.target_partition {
        Some(target_partition) => session_config.with_target_partitions(target_partition),
        None => {
            let default = DefaultTargetPartitions(session_config.target_partitions());
            session_config.with_extension(Arc::new(default))
        }
    };
    if options.use_spilling() {
        // Reserve sort/merge headroom for each spillable sort, using up to 40 MiB
        // instead of DataFusion's 10 MiB default. Limit it to one third of the pool
        // to leave room for input batches in small pools. This reservation comes
        // out of the same pool; it does not guarantee that every batch will fit.
        session_config = session_config
            .with_sort_spill_reservation_bytes(options.sort_spill_reservation_bytes());
    }
    session_config
}

/// Builds the runtime environment, including the memory pool and the spill
/// directory, for executing plans with `options`.
pub fn new_runtime_env(options: &LanceExecutionOptions) -> Arc<RuntimeEnv> {
    let mut runtime_env_builder = RuntimeEnvBuilder::new();
    if options.use_spilling() {
        let disk_manager_builder = DiskManagerBuilder::default()
            .with_max_temp_directory_size(options.max_temp_directory_size());
        runtime_env_builder = runtime_env_builder
            .with_disk_manager_builder(disk_manager_builder)
            .with_memory_pool(Arc::new(TrackConsumersPool::new(
                FairSpillPool::new(options.mem_pool_size() as usize),
                NonZero::try_from(16).unwrap(),
            )));
    }
    // Without spilling, DataFusion's default UnboundedMemoryPool accepts all
    // reservations. This bypasses the configured pool limit, not actual RAM limits.
    let runtime_env = runtime_env_builder.build_arc().unwrap();
    // The pool rather than the environment: every reservation holds its pool,
    // so the pool and the bytes reserved in it can outlive the environment.
    register_component(
        Component::DataFusionPool,
        &runtime_env.memory_pool,
        pool_reserved_bytes,
    );
    runtime_env
}

fn pool_reserved_bytes(pool: &(dyn MemoryPool + 'static)) -> u64 {
    pool.reserved() as u64
}

/// Return whether an execution needs summary metrics collected and reported
/// (either via an explicit stats callback or an enabled `TRACE_EXECUTION` INFO
/// event subscriber).
fn should_report_summary(options: &LanceExecutionOptions) -> bool {
    options.execution_stats_callback.is_some()
        || (!options.skip_logging
            && tracing::event_enabled!(target: TRACE_EXECUTION, tracing::Level::INFO))
}

/// Prepare `task_context` to record its execution's peak memory reservation.
///
/// The wrapper is installed when the caller or an active `lance::execution`
/// tracing subscriber asks for the summary of the execution (as a
/// `lance::execution` event or through `options.execution_stats_callback`), or
/// when `options.use_spilling()` is enabled so spilling operators and tests can
/// always inspect peak reservations. A pool tells only how much is reserved now,
/// and the pool of a session serves every plan that the session runs, so the
/// summary takes the peak of the execution from the wrapper, see
/// [`ExecutionSummaryCounts::peak_reserved_bytes`].
///
/// The wrapper only records: it passes every reservation on to the pool it
/// wraps, which still enforces the limit and decides when operators spill.
pub fn track_execution_memory(
    task_context: TaskContext,
    options: &LanceExecutionOptions,
) -> TaskContext {
    if !should_report_summary(options) && !options.use_spilling() {
        return task_context;
    }
    // A clone keeps the session's caches untouched, while
    // `RuntimeEnvBuilder::build` would reset their limits on every execution.
    let mut runtime = RuntimeEnv::clone(&task_context.runtime_env());
    runtime.memory_pool = Arc::new(PeakRecordingPool::new(Arc::clone(&runtime.memory_pool)));
    task_context.with_runtime(Arc::new(runtime))
}

/// Create a tracked, peak-recording spillable memory pool for a single
/// operation and register it once with process memory telemetry.
#[doc(hidden)]
pub fn new_tracked_memory_pool(pool_size: usize) -> Arc<PeakRecordingPool> {
    let inner: Arc<dyn MemoryPool> = Arc::new(TrackConsumersPool::new(
        FairSpillPool::new(pool_size),
        NonZero::try_from(16).unwrap(),
    ));
    let pool = Arc::new(PeakRecordingPool::new(inner));
    let dyn_pool: Arc<dyn MemoryPool> = Arc::clone(&pool) as Arc<dyn MemoryPool>;
    register_component(Component::DataFusionPool, &dyn_pool, pool_reserved_bytes);
    pool
}

/// Resolve the per-build scalar memory-pool size override given an optional
/// cgroup `memory_limit`, an optional explicit pool override (e.g.
/// `LANCE_MEM_POOL_SIZE` or an injected pool limit), and `default_pool_size`.
///
/// Returns `Some(capped_bytes)` when `memory_limit` is present and no explicit
/// override supersedes it: under constrained cgroups (`< 2 GiB`), caps at
/// `limit / 5`; at `>= 2 GiB`, caps at `limit / 4`. Returns `None` when no
/// override applies.
#[doc(hidden)]
pub fn resolve_scalar_pool_bytes(
    memory_limit: Option<u64>,
    explicit_pool_override: Option<u64>,
    default_pool_size: u64,
) -> Option<u64> {
    match (memory_limit, explicit_pool_override) {
        (Some(limit), None) => {
            let divisor = if constrained_cgroup_limit_bytes(Some(limit)).is_some() {
                5
            } else {
                4
            };
            Some(default_pool_size.min((limit / divisor).max(1)))
        }
        _ => None,
    }
}

/// Construct a single per-build/per-merge [`PeakRecordingPool`] using the
/// canonical scalar index memory-pool sizing policy:
///
/// 1. Honors `LANCE_BYPASS_SPILLING` (`UnboundedMemoryPool` wrapped in `PeakRecordingPool`).
/// 2. Honors explicit `LANCE_MEM_POOL_SIZE` (> 0).
/// 3. Caps `LanceExecutionOptions::default().mem_pool_size()` by `memory_limit_override`
///    (or `cgroup_memory_limit_bytes()`) via [`resolve_scalar_pool_bytes`].
/// 4. Wraps `FairSpillPool` in `TrackConsumersPool(16)` + `PeakRecordingPool` and registers
///    once with process memory telemetry (`Component::DataFusionPool`).
#[doc(hidden)]
pub fn new_scalar_build_memory_pool(memory_limit_override: Option<u64>) -> Arc<PeakRecordingPool> {
    let exec_options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };
    if !exec_options.use_spilling() {
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(
            UnboundedMemoryPool::default(),
        )));
        let dyn_pool: Arc<dyn MemoryPool> = Arc::clone(&pool) as Arc<dyn MemoryPool>;
        register_component(Component::DataFusionPool, &dyn_pool, pool_reserved_bytes);
        return pool;
    }
    let explicit_env = std::env::var("LANCE_MEM_POOL_SIZE")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0);
    let default_bytes = exec_options.mem_pool_size();
    let memory_limit = memory_limit_override.or_else(cgroup_memory_limit_bytes);
    let pool_bytes = explicit_env
        .or_else(|| resolve_scalar_pool_bytes(memory_limit, explicit_env, default_bytes))
        .unwrap_or(default_bytes);
    let pool_bytes = usize::try_from(pool_bytes).unwrap_or(usize::MAX).max(1);
    new_tracked_memory_pool(pool_bytes)
}

/// Builds a [`RuntimeEnv`] backed by an already-constructed `memory_pool`.
///
/// Unlike [`new_runtime_env`], this does not allocate a fresh pool or register
/// a duplicate process memory component, allowing multiple stages of one build
/// or merge to share one pool.
#[doc(hidden)]
pub fn new_runtime_env_with_pool(
    options: &LanceExecutionOptions,
    memory_pool: Arc<dyn MemoryPool>,
) -> Arc<RuntimeEnv> {
    let mut runtime_env_builder = RuntimeEnvBuilder::new().with_memory_pool(memory_pool);
    if options.use_spilling() {
        let disk_manager_builder = DiskManagerBuilder::default()
            .with_max_temp_directory_size(options.max_temp_directory_size());
        runtime_env_builder = runtime_env_builder.with_disk_manager_builder(disk_manager_builder);
    }
    runtime_env_builder.build_arc().unwrap()
}

/// Returns a new task context backed by an already-constructed `memory_pool`.
///
/// Preserves the exact caller `Arc<dyn MemoryPool>` without wrapping it in a
/// duplicate [`PeakRecordingPool`], so a single per-build pool observes all
/// stages executed under this context.
#[doc(hidden)]
pub fn new_task_context_with_pool(
    options: &LanceExecutionOptions,
    memory_pool: Arc<dyn MemoryPool>,
) -> Result<Arc<TaskContext>> {
    let mut sizing_options = options.clone();
    if sizing_options.mem_pool_size.is_none()
        && let MemoryLimit::Finite(limit) = memory_pool.memory_limit()
    {
        sizing_options.mem_pool_size = Some(limit as u64);
    }
    let mut session_config = new_session_config(&sizing_options);
    if let Some(batch_size) = options.validated_batch_size()? {
        session_config.options_mut().execution.batch_size = ConfigNonZeroUsize::try_new(batch_size)
            .map_err(|_| {
                Error::invalid_input(format!(
                    "batch_size must be greater than 0, got {batch_size}"
                ))
            })?;
    }
    let task_context = TaskContext::default()
        .with_session_config(session_config)
        .with_runtime(new_runtime_env_with_pool(&sizing_options, memory_pool));
    Ok(Arc::new(task_context))
}

/// Returns a new task context to execute one plan with `options`.
///
/// The context has no registered functions, so it can only execute plans
/// whose expressions are already resolved. Each call gets its own runtime
/// environment, so concurrent spilling executions do not share a memory pool.
pub fn new_task_context(options: &LanceExecutionOptions) -> Result<Arc<TaskContext>> {
    let mut session_config = new_session_config(options);
    if let Some(batch_size) = options.validated_batch_size()? {
        session_config.options_mut().execution.batch_size = ConfigNonZeroUsize::try_new(batch_size)
            .map_err(|_| {
                Error::invalid_input(format!(
                    "batch_size must be greater than 0, got {batch_size}"
                ))
            })?;
    }
    let task_context = TaskContext::default()
        .with_session_config(session_config)
        .with_runtime(new_runtime_env(options));
    Ok(Arc::new(track_execution_memory(task_context, options)))
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct ExecutionSummaryCounts {
    /// The number of I/O operations performed
    pub iops: usize,
    /// The number of requests made to the storage layer (may be larger or smaller than iops
    /// depending on coalescing configuration)
    pub requests: usize,
    /// The number of bytes read during the execution of the plan
    pub bytes_read: usize,
    /// The number of top-level indices loaded
    pub indices_loaded: usize,
    /// The number of index partitions loaded
    pub parts_loaded: usize,
    /// The number of index comparisons performed (the exact meaning depends on the index type)
    pub index_comparisons: usize,
    /// Additional metrics for more detailed statistics.  These are subject to change in the future
    /// and should only be used for debugging purposes.
    ///
    /// Newer metrics (e.g. [`INDEX_CACHE_HITS_METRIC`], [`INDEX_CACHE_MISSES_METRIC`]) are added
    /// here rather than as `pub` fields, so this struct stays backwards compatible for callers
    /// that construct or destructure it. Prefer the typed accessors below.
    pub all_counts: HashMap<String, usize>,
    /// Additional time metrics for more detailed statistics, stored in nanoseconds.
    /// Operator baseline times use `<ExecutionPlan::name()>_elapsed_compute` keys.
    /// Timings may be nested and accumulate across concurrent work; they are not
    /// exclusive stages that can be added to recover query wall time.
    /// These are subject to change in the future and should only be used for debugging purposes.
    pub all_times: HashMap<String, usize>,
}

impl ExecutionSummaryCounts {
    /// Operator spill files produced, or `None` when no producer registered the metric.
    pub fn spill_count(&self) -> Option<usize> {
        self.all_counts.get("spill_count").copied()
    }

    /// Bytes written by DataFusion spill operators, excluding replay and scratch files.
    /// `None` means unmeasured; `Some(0)` means a producer measured no spilling.
    pub fn spilled_bytes(&self) -> Option<usize> {
        self.all_counts.get("spilled_bytes").copied()
    }

    /// Rows written by DataFusion spill operators, or `None` when unmeasured.
    pub fn spilled_rows(&self) -> Option<usize> {
        self.all_counts.get("spilled_rows").copied()
    }
    /// Number of index cache page lookups where the loader was not executed
    /// (per-page granularity).
    ///
    /// A "hit" is any page-level lookup at an instrumented cache boundary that
    /// did not run the loader on this call. That covers both a true cache hit
    /// on an already-populated entry and a coalesced concurrent load where an
    /// in-flight loader started by a different caller produced the value.
    ///
    /// Instrumented boundaries in this release:
    /// BTree page, IVF partition (v2, `write_cache=true` scan path), inverted
    /// posting list (grouped and per-token), inverted per-token metadata
    /// (`PostingMetadataKey`), inverted phrase positions (`PositionKey`),
    /// bitmap posting (Equals / Range / IsIn), ngram posting, and rtree page
    /// / null slot.
    ///
    /// Caveats:
    /// * IVF v2 streaming scans and legacy v1 IVF partitions run
    ///   `load_partition` with `write_cache=false`. Those loads always execute
    ///   the loader and never write the result back, so they are reported as a
    ///   miss on every call. See [`Self::index_cache_hit_ratio`].
    /// * A cold posting-list lookup on the grouped inverted layout can record
    ///   up to two misses (posting-list group + per-token metadata) for a
    ///   single term.
    ///
    /// Other index cache boundaries such as HNSW graph pages and quantizer
    /// codebooks are not yet instrumented; a scan that only touches those
    /// paths returns `0` here.
    pub fn index_cache_hits(&self) -> usize {
        self.all_counts
            .get(INDEX_CACHE_HITS_METRIC)
            .copied()
            .unwrap_or(0)
    }

    /// Number of index cache page lookups that had to execute the loader
    /// (per-page granularity).
    ///
    /// A "miss" is any page-level lookup at an instrumented cache boundary
    /// where the loader ran, i.e. the page was not resident and had to be
    /// materialised (typically from storage). See
    /// [`Self::index_cache_hits`] for the paired counter and the list of
    /// instrumented boundaries.
    pub fn index_cache_misses(&self) -> usize {
        self.all_counts
            .get(INDEX_CACHE_MISSES_METRIC)
            .copied()
            .unwrap_or(0)
    }

    /// The most bytes that the operators of the plan held reserved at once in
    /// DataFusion's memory pool, or `None` when the plan ran in a task context
    /// that [`track_execution_memory`] did not prepare.
    ///
    /// This is what the execution claimed against the limit of the pool, not
    /// the memory it allocated. Operators reserve the buffers of sorts,
    /// aggregations and joins and the batches that repartitioning queues, and a
    /// sort that may spill also sets aside `sort_spill_reservation_bytes` for its
    /// merge. A plan whose operators reserve nothing reports 0. Lance's own read
    /// buffers are not reserved in the pool.
    pub fn peak_reserved_bytes(&self) -> Option<usize> {
        self.all_counts.get(PEAK_RESERVED_BYTES_METRIC).copied()
    }

    /// Ratio of index cache hits to total lookups. Returns `0.0` when no lookups
    /// were recorded in this scan.
    ///
    /// This ratio only reflects paths that write their result back to the
    /// index cache. Streaming scans (IVF v2 `write_cache=false` and legacy v1
    /// IVF `load_partition_stream`) intentionally bypass the cache and are
    /// counted as misses on every call, so a workload dominated by streaming
    /// vector scans will report a hit ratio near `0.0` regardless of cache
    /// size.
    pub fn index_cache_hit_ratio(&self) -> f32 {
        // Widen to u128 before summing so a pathological (hits + misses)
        // overflow can't panic in debug builds nor wrap in release builds.
        let hits = self.index_cache_hits() as u128;
        let total = hits + self.index_cache_misses() as u128;
        if total == 0 {
            0.0
        } else {
            hits as f32 / total as f32
        }
    }
}

/// Add the metrics of every node of a plan to `counts`. A node under several
/// parents, such as a prefilter that full-text fields share, is added once.
pub fn collect_execution_metrics(node: &dyn ExecutionPlan, counts: &mut ExecutionSummaryCounts) {
    collect_unvisited_metrics(node, &mut HashSet::new(), counts);
}

fn collect_unvisited_metrics(
    node: &dyn ExecutionPlan,
    visited: &mut HashSet<*const ()>,
    counts: &mut ExecutionSummaryCounts,
) {
    if !visited.insert(std::ptr::from_ref(node).cast()) {
        return;
    }
    if let Some(metrics) = node.metrics() {
        // These are specialized DataFusion variants, excluded by iter_counts().
        for metric in metrics.iter() {
            if let MetricValue::SpillCount(count)
            | MetricValue::SpilledBytes(count)
            | MetricValue::SpilledRows(count) = metric.value()
            {
                *counts
                    .all_counts
                    .entry(metric.value().name().to_owned())
                    .or_default() += count.value();
            }
        }
        for (metric_name, count) in metrics.iter_counts() {
            match metric_name.as_ref() {
                IOPS_METRIC => counts.iops += count.value(),
                REQUESTS_METRIC => counts.requests += count.value(),
                BYTES_READ_METRIC => counts.bytes_read += count.value(),
                INDICES_LOADED_METRIC => counts.indices_loaded += count.value(),
                PARTS_LOADED_METRIC => counts.parts_loaded += count.value(),
                INDEX_COMPARISONS_METRIC => counts.index_comparisons += count.value(),
                _ => {
                    let existing = counts
                        .all_counts
                        .entry(metric_name.as_ref().to_string())
                        .or_insert(0);
                    *existing += count.value();
                }
            }
        }
        for (metric_name, time) in metrics.iter_times() {
            let existing = counts
                .all_times
                .entry(metric_name.as_ref().to_string())
                .or_insert(0);
            *existing += time.value();
        }
        // Keep operator baselines separate: ANN elapsed time includes asynchronous waits,
        // while operators such as SortExec report compute time. Summing them hides the stages.
        if let Some(elapsed) = metrics.elapsed_compute() {
            *counts
                .all_times
                .entry(format!("{}_elapsed_compute", node.name()))
                .or_default() += elapsed;
        }
        // Include gauge-based I/O metrics (some nodes record I/O as gauges)
        for (metric_name, gauge) in metrics.iter_gauges() {
            match metric_name.as_ref() {
                IOPS_METRIC => counts.iops += gauge.value(),
                REQUESTS_METRIC => counts.requests += gauge.value(),
                BYTES_READ_METRIC => counts.bytes_read += gauge.value(),
                // Longest single reads, so adding them up would describe no read.
                READ_MAX_TIME_NS_METRIC | READ_MAX_GAP_TIME_NS_METRIC => {
                    let name = metric_name.as_ref().to_string();
                    let longest = counts.all_counts.entry(name).or_default();
                    *longest = gauge.value().max(*longest);
                }
                _ => {}
            }
        }
    }
    for child in node.children() {
        collect_unvisited_metrics(child.as_ref(), visited, counts);
    }
}

fn report_plan_summary_metrics(
    plan: &dyn ExecutionPlan,
    options: &LanceExecutionOptions,
    peak_reserved_bytes: Option<usize>,
) {
    let output_rows = plan
        .metrics()
        .map(|m| m.output_rows().unwrap_or(0))
        .unwrap_or(0);
    let mut counts = ExecutionSummaryCounts::default();
    collect_execution_metrics(plan, &mut counts);
    if let Some(peak_reserved_bytes) = peak_reserved_bytes {
        counts
            .all_counts
            .insert(PEAK_RESERVED_BYTES_METRIC.to_string(), peak_reserved_bytes);
    }
    if !options.skip_logging
        && tracing::event_enabled!(target: TRACE_EXECUTION, tracing::Level::INFO)
    {
        tracing::info!(
            target: TRACE_EXECUTION,
            r#type = EXECUTION_PLAN_RUN,
            plan_summary = display_plan_one_liner(plan),
            output_rows,
            iops = counts.iops,
            requests = counts.requests,
            bytes_read = counts.bytes_read,
            indices_loaded = counts.indices_loaded,
            parts_loaded = counts.parts_loaded,
            index_comparisons = counts.index_comparisons,
            index_cache_hits = counts.index_cache_hits(),
            index_cache_misses = counts.index_cache_misses(),
            peak_reserved_bytes,
        );
    }
    if let Some(callback) = options.execution_stats_callback.as_ref() {
        callback(&counts);
    }
}

/// Create a one-line rough summary of the given execution plan.
///
/// The summary just shows the name of the operators in the plan. It omits any
/// details such as parameters or schema information.
///
/// Example: `Projection(Take(CoalesceBatches(Filter(LanceScan))))`
fn display_plan_one_liner(plan: &dyn ExecutionPlan) -> String {
    let mut output = String::new();

    display_plan_one_liner_impl(plan, &mut output);

    output
}

fn display_plan_one_liner_impl(plan: &dyn ExecutionPlan, output: &mut String) {
    // Remove the "Exec" suffix from the plan name if present for brevity
    let name = plan.name().trim_end_matches("Exec");
    output.push_str(name);

    let children = plan.children();
    if !children.is_empty() {
        output.push('(');
        for (i, child) in children.iter().enumerate() {
            if i > 0 {
                output.push(',');
            }
            display_plan_one_liner_impl(child.as_ref(), output);
        }
        output.push(')');
    }
}

/// Executes a plan under a task context built by [`new_task_context`].
///
/// Plans that need registered functions at execution time should use
/// `lance_datafusion::exec::execute_plan`, which runs under a session context.
pub fn execute_plan(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
) -> Result<SendableRecordBatchStream> {
    let task_context = new_task_context(&options)?;
    execute_plan_with_context(plan, options, task_context)
}

/// Executes a plan under a task context sharing an existing `memory_pool`.
#[doc(hidden)]
pub fn execute_plan_with_pool(
    plan: Arc<dyn ExecutionPlan>,
    mut options: LanceExecutionOptions,
    memory_pool: Arc<dyn MemoryPool>,
) -> Result<SendableRecordBatchStream> {
    if options.mem_pool_size.is_none()
        && let MemoryLimit::Finite(limit) = memory_pool.memory_limit()
    {
        options.mem_pool_size = Some(limit as u64);
    }
    let task_context = new_task_context_with_pool(&options, memory_pool)?;
    execute_plan_with_context(plan, options, task_context)
}

/// Merge the output partitions of an optimized plan, preserving its declared ordering.
///
/// An ordered scan can still have several partitions after optimization. A plain
/// coalesce would interleave their rows in scheduling order.
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion_physical_plan::ExecutionPlan;
/// # use lance_datafusion_exec::exec::into_single_partition;
/// # fn example(plan: Arc<dyn ExecutionPlan>) {
/// let output = into_single_partition(plan);
/// assert_eq!(output.properties().partitioning.partition_count(), 1);
/// # }
/// ```
pub fn into_single_partition(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    if plan.properties().partitioning.partition_count() == 1 {
        plan
    } else if let Some(ordering) = plan.output_ordering() {
        Arc::new(SortPreservingMergeExec::new(ordering.clone(), plan))
    } else {
        Arc::new(CoalescePartitionsExec::new(plan))
    }
}

fn prepare_plan_for_execution(
    plan: Arc<dyn ExecutionPlan>,
    options: &LanceExecutionOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    let plan = into_single_partition(plan);
    if options.use_spilling() {
        let pool_bytes = options.mem_pool_size();
        if (crate::byte_bounded_sort::MIN_CONSTRAINED_SORT_POOL_BYTES
            ..crate::byte_bounded_sort::CONSTRAINED_SORT_POOL_THRESHOLD_BYTES)
            .contains(&pool_bytes)
        {
            return Ok(crate::byte_bounded_sort::rewrite_constrained_sorts(
                plan,
                pool_bytes as usize,
            )?);
        }
    }
    Ok(plan)
}

fn execute_prepared_plan_with_context(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    task_context: Arc<TaskContext>,
) -> Result<SendableRecordBatchStream> {
    if !options.skip_logging {
        debug!(
            "Executing plan:\n{}",
            DisplayableExecutionPlan::new(plan.as_ref()).indent(true)
        );
    }

    if !should_report_summary(&options) {
        return Ok(plan.execute(0, task_context)?);
    }

    let memory_pool = Arc::clone(task_context.memory_pool());
    let stream = plan.execute(0, task_context)?;

    let schema = stream.schema();
    let stream = stream.finally(move || {
        let peak_reserved_bytes = PeakRecordingPool::from_pool(memory_pool.as_ref())
            .map(PeakRecordingPool::peak_reserved);
        report_plan_summary_metrics(plan.as_ref(), &options, peak_reserved_bytes);
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
}

/// Executes a plan under `task_context`, reporting its metrics through `options`
/// once the stream finishes. The report has the peak memory reservation of the
/// execution when [`track_execution_memory`] prepared `task_context`.
///
/// A plan with more than one partition is merged into one.
pub fn execute_plan_with_context(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    task_context: Arc<TaskContext>,
) -> Result<SendableRecordBatchStream> {
    let plan = prepare_plan_for_execution(plan, &options)?;
    execute_prepared_plan_with_context(plan, options, task_context)
}

#[derive(Clone, Debug)]
pub struct StrictBatchSizeExec {
    input: Arc<dyn ExecutionPlan>,
    batch_size: usize,
}

impl StrictBatchSizeExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, batch_size: usize) -> Self {
        Self { input, batch_size }
    }
}

impl DisplayAs for StrictBatchSizeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "StrictBatchSizeExec")
    }
}

impl ExecutionPlan for StrictBatchSizeExec {
    fn name(&self) -> &str {
        "StrictBatchSizeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion_common::Result<TreeNodeRecursion>,
    ) -> datafusion_common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children[0].clone(),
            batch_size: self.batch_size,
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion_common::Result<SendableRecordBatchStream> {
        let stream = self.input.execute(partition, context)?;
        let schema = stream.schema();
        let stream = StrictBatchSizeStream::new(stream, self.batch_size);
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> datafusion_common::Result<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }
}

/// Exec node that rechunks batches so no output batch exceeds `max_bytes`.
///
/// # Why this exists
///
/// DataFusion's sort operator must reserve memory for an entire input batch,
/// including estimated sort/merge overhead. It can spill buffered batches and
/// retry, but still fails if the new batch's reservation cannot fit. This is
/// separate from the historical allocation issues fixed by DataFusion PR #14644
/// (<https://github.com/apache/datafusion/pull/14644>).
///
/// This node bounds input batch sizes before sorting, at the cost of potentially
/// expensive deep copies. It does not guarantee success for every memory pool:
/// spill/merge reservations and other consumers also need room in the pool.
///
/// # Deep copy
///
/// After slicing a RecordBatch, `get_array_memory_size` still reports the
/// size of the *original* backing buffers, not the slice.  To get accurate
/// sizes the slices must be deep-copied.  This is a last resort and can be
/// expensive for large batches, but the deep copy is only performed when a
/// batch actually needs to be sliced — batches that are already within the
/// target range pass through at zero cost.
///
/// An indivisible row larger than `max_bytes` passes through as a single-row
/// batch. The downstream operator's memory pool remains the source of truth for
/// whether that row can be processed safely.
#[derive(Clone, Debug)]
pub struct HardCapBatchSizeExec {
    input: Arc<dyn ExecutionPlan>,
    max_bytes: usize,
}

impl HardCapBatchSizeExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, max_bytes: usize) -> Self {
        Self { input, max_bytes }
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }
}

impl DisplayAs for HardCapBatchSizeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "HardCapBatchSizeExec(max_bytes={})", self.max_bytes)
    }
}

fn data_type_shares_take_buffers(dt: &arrow_schema::DataType) -> bool {
    match dt {
        arrow_schema::DataType::Utf8View
        | arrow_schema::DataType::BinaryView
        | arrow_schema::DataType::Dictionary(_, _) => true,
        arrow_schema::DataType::List(f)
        | arrow_schema::DataType::LargeList(f)
        | arrow_schema::DataType::ListView(f)
        | arrow_schema::DataType::LargeListView(f)
        | arrow_schema::DataType::FixedSizeList(f, _)
        | arrow_schema::DataType::Map(f, _) => data_type_shares_take_buffers(f.data_type()),
        arrow_schema::DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_shares_take_buffers(f.data_type())),
        arrow_schema::DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| data_type_shares_take_buffers(f.data_type())),
        arrow_schema::DataType::RunEndEncoded(_, v) => data_type_shares_take_buffers(v.data_type()),
        _ => false,
    }
}

fn schema_shares_take_buffers(schema: &ArrowSchema) -> bool {
    schema
        .fields()
        .iter()
        .any(|f| data_type_shares_take_buffers(f.data_type()))
}

/// Estimate how many rows starting at `offset` (up to `max_rows`) fit in
/// `max_bytes` after `deep_copy_batch_sliced` materializes aliased byte-view
/// payloads.
fn estimate_row_slice_len(
    batch: &RecordBatch,
    offset: usize,
    max_rows: usize,
    max_bytes: usize,
) -> usize {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;

    let end = (offset + max_rows).min(batch.num_rows());
    let mut acc = 0usize;
    let mut rows = 0usize;
    for row in offset..end {
        let mut row_bytes = 0usize;
        for col in batch.columns() {
            row_bytes = row_bytes.saturating_add(match col.data_type() {
                DataType::Utf8View => {
                    let view = col.as_string_view();
                    let payload = if view.is_valid(row) {
                        let len = view.value(row).len();
                        if len > 12 { len } else { 0 }
                    } else {
                        0
                    };
                    std::mem::size_of::<u128>() + payload + 1
                }
                DataType::BinaryView => {
                    let view = col.as_binary_view();
                    let payload = if view.is_valid(row) {
                        let len = view.value(row).len();
                        if len > 12 { len } else { 0 }
                    } else {
                        0
                    };
                    std::mem::size_of::<u128>() + payload + 1
                }
                dt => dt
                    .primitive_width()
                    .map(|w| w + 1)
                    .unwrap_or_else(|| col.get_array_memory_size().div_ceil(col.len().max(1))),
            });
        }
        if rows > 0 && acc.saturating_add(row_bytes) > max_bytes {
            break;
        }
        acc = acc.saturating_add(row_bytes);
        rows += 1;
    }
    rows.max(1)
}

fn take_bounded_row_slice(
    batch: &RecordBatch,
    offset: usize,
    max_rows: usize,
    max_bytes: usize,
) -> datafusion_common::Result<(RecordBatch, usize)> {
    let mut len = estimate_row_slice_len(batch, offset, max_rows, max_bytes);
    loop {
        let slice = lance_arrow::deepcopy::deep_copy_batch_sliced(&batch.slice(offset, len))
            .map_err(DataFusionError::from)?;
        if len == 1 || slice.get_array_memory_size() <= max_bytes {
            return Ok((slice, offset + len));
        }
        len = (len / 2).max(1);
    }
}

/// Incrementally split any batch with `num_rows() > max_rows` into compacted
/// slices of at most `max_rows` rows and at most `max_bytes` bytes (except
/// single oversized rows).
///
/// DataFusion's `SortExec` splits each input batch into `ceil(num_rows / batch_size)`
/// chunks via `take_record_batch` and sums `get_record_batch_memory_size` across all
/// chunks. For `Utf8View`, `BinaryView`, and `Dictionary`, Arrow `take` shares the
/// input backing buffer across every chunk, which multiplies the accounted memory by
/// the chunk count unless each input batch already has `num_rows <= batch_size`.
fn cap_batch_rows_deep_copy<S>(
    stream: S,
    max_rows: usize,
    max_bytes: usize,
) -> impl Stream<Item = datafusion_common::Result<RecordBatch>> + Send
where
    S: Stream<Item = datafusion_common::Result<RecordBatch>> + Send + Unpin,
{
    struct State<S> {
        stream: S,
        pending: Option<(RecordBatch, usize)>,
        max_rows: usize,
        max_bytes: usize,
    }

    stream::try_unfold(
        State {
            stream,
            pending: None,
            max_rows: max_rows.max(1),
            max_bytes,
        },
        |mut state| async move {
            if let Some((batch, offset)) = state.pending.take() {
                let (slice, next_offset) =
                    take_bounded_row_slice(&batch, offset, state.max_rows, state.max_bytes)?;
                if next_offset < batch.num_rows() {
                    state.pending = Some((batch, next_offset));
                }
                return Ok(Some((slice, state)));
            }

            let Some(batch) = state.stream.next().await.transpose()? else {
                return Ok(None);
            };
            if batch.num_rows() <= state.max_rows {
                return Ok(Some((batch, state)));
            }

            let (slice, next_offset) =
                take_bounded_row_slice(&batch, 0, state.max_rows, state.max_bytes)?;
            if next_offset < batch.num_rows() {
                state.pending = Some((batch, next_offset));
            }
            Ok(Some((slice, state)))
        },
    )
}

impl ExecutionPlan for HardCapBatchSizeExec {
    fn name(&self) -> &str {
        "HardCapBatchSizeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion_common::Result<TreeNodeRecursion>,
    ) -> datafusion_common::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children[0].clone(),
            max_bytes: self.max_bytes,
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion_common::Result<SendableRecordBatchStream> {
        let session_batch_size = context.session_config().batch_size();
        let stream = self.input.execute(partition, context)?;
        let schema = stream.schema();
        let max_bytes = self.max_bytes;
        let rechunked = lance_arrow::stream::rechunk_stream_by_size_deep_copy(
            stream,
            schema.clone(),
            0,
            max_bytes,
        );
        let warn_oversized = move |result: datafusion_common::Result<RecordBatch>| {
            if let Ok(batch) = &result {
                let batch_bytes = batch.get_array_memory_size();
                if batch.num_rows() == 1 && batch_bytes > max_bytes {
                    warn!(
                        "HardCapBatchSizeExec cannot split a single-row batch of {batch_bytes} bytes, which exceeds the maximum batch size of {max_bytes} bytes; passing it through unchanged"
                    );
                }
            }
            result
        };
        if schema_shares_take_buffers(schema.as_ref()) {
            let capped =
                cap_batch_rows_deep_copy(Box::pin(rechunked), session_batch_size, max_bytes)
                    .map(warn_oversized);
            Ok(Box::pin(RecordBatchStreamAdapter::new(schema, capped)))
        } else {
            let rechunked = rechunked.map(warn_oversized);
            Ok(Box::pin(RecordBatchStreamAdapter::new(schema, rechunked)))
        }
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> datafusion_common::Result<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Int32Array, cast::AsArray, record_batch, types::Int32Type};
    use arrow_select::concat::concat_batches;
    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryLimit};
    use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::col};
    use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder};
    use datafusion_physical_plan::sorts::sort::SortExec;
    use datafusion_physical_plan::union::UnionExec;
    use futures::TryStreamExt;
    use rstest::rstest;

    use crate::utils::SCALAR_INDEX_EVALUATIONS_METRIC;

    #[rstest]
    #[case::complete(ExecutionOutcome::Complete, true, true)]
    #[case::error_then_drop(ExecutionOutcome::Failed, true, false)]
    #[case::error_then_eof(ExecutionOutcome::Failed, true, true)]
    #[case::cancelled(ExecutionOutcome::Cancelled, true, false)]
    #[case::unpolled_drop(ExecutionOutcome::Cancelled, false, false)]
    #[tokio::test]
    async fn test_terminal_diagnostics(
        #[case] expected: ExecutionOutcome,
        #[case] poll: bool,
        #[case] exhaust: bool,
    ) {
        let batch = record_batch!(("x", Int32, [1])).unwrap();
        let schema = batch.schema();
        let batches = if expected == ExecutionOutcome::Failed {
            vec![
                Ok(batch),
                Err(DataFusionError::Execution("source failure".to_owned())),
            ]
        } else {
            vec![Ok(batch)]
        };
        let plan = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(batches),
        ))));
        let reports = Arc::new(Mutex::new(Vec::new()));
        let output = reports.clone();
        let exhausted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let original = exhausted.clone();
        let options = LanceExecutionOptions {
            execution_stats_callback: Some(Arc::new(move |_| {
                original.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })),
            ..Default::default()
        };
        let context = new_task_context(&options).unwrap();
        let mut stream = execute_plan_with_diagnostics(
            plan,
            options,
            context,
            Arc::new(move |report| {
                output.lock().unwrap().push(report.clone());
            }),
        )
        .unwrap();
        if poll {
            assert!(stream.next().await.unwrap().is_ok());
        }
        if expected == ExecutionOutcome::Failed {
            assert!(stream.next().await.unwrap().is_err());
        }
        if exhaust {
            assert!(stream.next().await.is_none());
            assert!(stream.next().await.is_none());
        }
        drop(stream);
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].outcome, expected);
        assert_eq!(
            exhausted.load(std::sync::atomic::Ordering::Relaxed),
            usize::from(exhaust)
        );
        assert_eq!(
            reports[0].error.is_some(),
            expected == ExecutionOutcome::Failed
        );
    }

    #[tokio::test]
    async fn test_terminal_diagnostics_start_failure() {
        let plan = Arc::new(OneShotExec::from_batch(
            record_batch!(("x", Int32, [1])).unwrap(),
        ));
        drop(plan.execute(0, Arc::new(TaskContext::default())).unwrap());
        let reports = Arc::new(Mutex::new(Vec::new()));
        let output = reports.clone();
        let result = execute_plan_with_diagnostics(
            plan,
            LanceExecutionOptions::default(),
            Arc::new(TaskContext::default()),
            Arc::new(move |report| output.lock().unwrap().push(report.clone())),
        );
        let error = result.err().unwrap();
        assert!(matches!(error, Error::Execution { .. }));
        assert!(error.to_string().contains("already been executed"));
        assert!(reports.lock().unwrap().is_empty());
    }

    #[derive(Debug)]
    struct MetricTestExec {
        input: Arc<dyn ExecutionPlan>,
        metrics: ExecutionPlanMetricsSet,
    }

    impl DisplayAs for MetricTestExec {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "MetricTestExec")
        }
    }

    impl ExecutionPlan for MetricTestExec {
        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(
                &Arc<dyn PhysicalExpr>,
            ) -> datafusion_common::Result<TreeNodeRecursion>,
        ) -> datafusion_common::Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
        fn name(&self) -> &str {
            "MetricTestExec"
        }
        fn properties(&self) -> &Arc<PlanProperties> {
            self.input.properties()
        }
        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }
        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(Self {
                input: children[0].clone(),
                metrics: self.metrics.clone(),
            }))
        }
        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> datafusion_common::Result<SendableRecordBatchStream> {
            self.input.execute(partition, context)
        }
        fn metrics(&self) -> Option<datafusion_physical_plan::metrics::MetricsSet> {
            Some(self.metrics.clone_inner())
        }
    }

    #[rstest]
    #[case::no_spill(0, 0)]
    #[case::spilled(2, 128)]
    fn test_spill_metrics_preserve_availability_and_operator_peaks(
        #[case] spill_count: usize,
        #[case] spilled_bytes: usize,
    ) {
        let batch = record_batch!(("x", Int32, [2, 1])).unwrap();
        let input = Arc::new(OneShotExec::from_batch(batch));
        let metrics = ExecutionPlanMetricsSet::new();
        MetricBuilder::new(&metrics).spill_count(0).add(spill_count);
        MetricBuilder::new(&metrics)
            .spilled_bytes(0)
            .add(spilled_bytes);
        MetricBuilder::new(&metrics).spilled_rows(0).add(4);
        MetricBuilder::new(&metrics)
            .spilled_bytes(1)
            .add(spilled_bytes / 2);
        MetricBuilder::new(&metrics)
            .peak_memory_usage("peak_mem_used", 0)
            .set(1024);
        MetricBuilder::new(&metrics)
            .peak_memory_usage("peak_mem_used", 1)
            .set(512);
        let plan = MetricTestExec { input, metrics };
        let mut counts = ExecutionSummaryCounts::default();
        assert_eq!(counts.spill_count(), None);
        collect_execution_metrics(&plan, &mut counts);
        assert_eq!(counts.spill_count(), Some(spill_count));
        assert_eq!(
            counts.spilled_bytes(),
            Some(spilled_bytes + spilled_bytes / 2)
        );
        assert_eq!(counts.spilled_rows(), Some(4));
        assert!(!counts.all_counts.contains_key("peak_mem_used"));
        let operators = collect_operator_metrics(&plan);
        assert_eq!(operators[0].path, Vec::<usize>::new());
        assert_eq!(operators[1].path, vec![0]);
        let peaks: Vec<_> = operators[0]
            .metrics
            .iter()
            .filter_map(|metric| {
                if let ExecutionMetricValue::PeakMemoryBytes(bytes) = metric.value {
                    Some((metric.partition, bytes))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(peaks, vec![(Some(0), 1024), (Some(1), 512)]);
    }

    /// A shared node is added once; two nodes with equal metrics each add theirs.
    #[rstest]
    #[case::one_source_under_both_parents(true, 1)]
    #[case::a_source_for_each_parent(false, 2)]
    fn test_summary_adds_a_shared_node_once(#[case] is_shared: bool, #[case] expected: usize) {
        let source = || -> Arc<dyn ExecutionPlan> {
            let metrics = ExecutionPlanMetricsSet::new();
            MetricBuilder::new(&metrics)
                .counter(INDICES_LOADED_METRIC, 0)
                .add(1);
            MetricBuilder::new(&metrics)
                .counter(SCALAR_INDEX_EVALUATIONS_METRIC, 0)
                .add(1);
            let batch = record_batch!(("x", Int32, [1])).unwrap();
            Arc::new(MetricTestExec {
                input: Arc::new(OneShotExec::from_batch(batch)),
                metrics,
            })
        };
        let parent = |input| -> Arc<dyn ExecutionPlan> {
            Arc::new(MetricTestExec {
                input,
                metrics: ExecutionPlanMetricsSet::new(),
            })
        };
        let first = source();
        let second = if is_shared { first.clone() } else { source() };
        let plan = UnionExec::try_new(vec![parent(first), parent(second)]).unwrap();

        let mut counts = ExecutionSummaryCounts::default();
        collect_execution_metrics(plan.as_ref(), &mut counts);
        assert_eq!(counts.indices_loaded, expected);
        assert_eq!(counts.all_counts[SCALAR_INDEX_EVALUATIONS_METRIC], expected);
    }

    #[test]
    fn test_new_task_context() {
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(64 * 1024 * 1024),
            target_partition: Some(3),
            batch_size: Some(17),
            ..Default::default()
        };
        let task_ctx = new_task_context(&options).unwrap();
        assert_eq!(task_ctx.session_config().batch_size(), 17);
        assert_eq!(task_ctx.session_config().target_partitions(), 3);
        assert!(matches!(
            task_ctx.memory_pool().memory_limit(),
            MemoryLimit::Finite(limit) if limit == 64 * 1024 * 1024
        ));
        // The batch size applies to one execution, not to the session config.
        assert_ne!(new_session_config(&options).batch_size(), 17);
        // Only a session whose target_partitions nobody set is marked as default.
        assert!(
            new_session_config(&options)
                .get_extension::<DefaultTargetPartitions>()
                .is_none()
        );
        let default_config = new_session_config(&LanceExecutionOptions::default());
        assert_eq!(
            default_config
                .get_extension::<DefaultTargetPartitions>()
                .map(|default| default.0),
            Some(default_config.target_partitions())
        );

        let zero_target_partition = LanceExecutionOptions {
            use_spilling: true,
            target_partition: Some(0),
            ..Default::default()
        };
        let task_ctx = new_task_context(&zero_target_partition).unwrap();
        assert_eq!(
            task_ctx.session_config().target_partitions(),
            get_available_parallelism()
        );
        assert!(matches!(
            task_ctx.memory_pool().memory_limit(),
            MemoryLimit::Finite(limit) if limit > 0
        ));

        let zero_batch_size = LanceExecutionOptions {
            batch_size: Some(0),
            ..Default::default()
        };
        let err = new_task_context(&zero_batch_size).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("batch_size must be greater than 0")
        );

        // Each reservation fits its own pool, but any two exceed a shared pool.
        let reservations: Vec<_> = (0..3)
            .map(|_| {
                let task_ctx = new_task_context(&options).unwrap();
                let reservation =
                    MemoryConsumer::new("ExternalSorterMerge[0]").register(task_ctx.memory_pool());
                reservation.try_grow(40 * 1024 * 1024).unwrap();
                reservation
            })
            .collect();
        assert_eq!(reservations.len(), 3);

        // Non-spilling executions only wrap `PeakRecordingPool` when their
        // summary is reported (via callback or an enabled `TRACE_EXECUTION`
        // event subscriber), while spilling executions always record peak
        // reservations.
        let tracked = |options: &LanceExecutionOptions| {
            let task_ctx = new_task_context(options).unwrap();
            PeakRecordingPool::from_pool(task_ctx.memory_pool().as_ref()).is_some()
        };
        assert!(tracked(&options));
        let unreported = LanceExecutionOptions {
            skip_logging: true,
            ..Default::default()
        };
        assert!(!tracked(&unreported));
        let callback: ExecutionStatsCallback = Arc::new(|_: &ExecutionSummaryCounts| {});
        assert!(tracked(&LanceExecutionOptions {
            execution_stats_callback: Some(callback),
            ..unreported
        }));
    }

    #[tokio::test]
    async fn test_forced_sort_spill_is_collected() {
        // Each batch owns its buffer: the sorter reserves a shared buffer only
        // once, which would understate what sorting the clones needs.
        let new_batch =
            || record_batch!(("x", Int32, (0..128).rev().collect::<Vec<i32>>())).unwrap();
        let batch = new_batch();
        let batches: Vec<_> = (0..128).map(|_| Ok(new_batch())).collect();
        let input = OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter(batches),
        )));
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(
            col("x", &batch.schema()).unwrap(),
        )])
        .unwrap();
        let plan = Arc::new(SortExec::new(ordering, Arc::new(input)));
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(64 * 1024),
            target_partition: Some(1),
            batch_size: Some(128),
            ..Default::default()
        };
        let mut output = execute_plan(plan.clone(), options).unwrap();
        let mut rows = 0;
        let mut previous = 0;
        while let Some(batch) = output.try_next().await.unwrap() {
            for value in batch["x"].as_primitive::<Int32Type>().values() {
                assert!(*value >= previous);
                previous = *value;
            }
            rows += batch.num_rows();
        }
        assert_eq!(rows, 128 * 128);
        let mut counts = ExecutionSummaryCounts::default();
        collect_execution_metrics(plan.as_ref(), &mut counts);
        assert!(counts.spill_count().unwrap() > 0);
        assert!(counts.spilled_bytes().unwrap() > 0);
        assert!(counts.spilled_rows().unwrap() > 0);
    }

    #[rstest]
    #[case::session_batch_size(None, &[6])]
    #[case::batch_size_override(Some(4), &[4, 2])]
    #[tokio::test]
    async fn test_execute_plan_batch_size(
        #[case] batch_size: Option<usize>,
        #[case] expected_batch_rows: &[usize],
    ) {
        let batch = record_batch!(("x", Int32, [5, 3, 1, 4, 2, 0])).unwrap();
        let sort_expr = PhysicalSortExpr::new_default(col("x", &batch.schema()).unwrap());
        let plan = Arc::new(SortExec::new(
            LexOrdering::new([sort_expr]).unwrap(),
            Arc::new(OneShotExec::from_batch(batch.clone())),
        ));
        let options = LanceExecutionOptions {
            batch_size,
            ..Default::default()
        };
        let batches: Vec<RecordBatch> = execute_plan(plan, options)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let batch_rows: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(batch_rows, expected_batch_rows);
        let sorted = concat_batches(&batch.schema(), &batches).unwrap();
        assert_eq!(
            sorted["x"].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![0, 1, 2, 3, 4, 5])
        );
    }

    /// The summary carries the peak of the reservations made through the task
    /// context of the execution: 0 when there were none, unlike the `None` of
    /// an execution that is not tracked.
    #[rstest]
    #[case::reserved(1000)]
    #[case::nothing(0)]
    #[tokio::test]
    async fn test_execution_reports_its_peak_reservation(#[case] peak: usize) {
        let summary = Arc::new(Mutex::new(None));
        let options = LanceExecutionOptions {
            execution_stats_callback: Some(Arc::new({
                let summary = Arc::clone(&summary);
                move |counts: &ExecutionSummaryCounts| {
                    *summary.lock().unwrap() = Some(counts.clone());
                }
            })),
            skip_logging: true,
            ..Default::default()
        };
        let task_ctx = new_task_context(&options).unwrap();
        // What an operator of the plan reserves at its peak and frees again.
        let reservation = MemoryConsumer::new("operator").register(task_ctx.memory_pool());
        reservation.grow(peak);
        reservation.shrink(peak / 2);
        drop(reservation);
        let batch = record_batch!(("x", Int32, [1, 2, 3])).unwrap();
        let plan = Arc::new(OneShotExec::from_batch(batch));
        let _: Vec<RecordBatch> = execute_plan_with_context(plan, options, task_ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let summary = summary.lock().unwrap().take().unwrap();
        assert_eq!(summary.peak_reserved_bytes(), Some(peak));
    }

    #[tokio::test]
    async fn test_hard_cap_passes_through_oversized_single_row() {
        let value = "x".repeat(1024);
        let batch = arrow_array::record_batch!(("value", Utf8, [value.as_str()])).unwrap();
        let max_bytes = 64;
        assert!(batch.get_array_memory_size() > max_bytes);

        let input = Arc::new(OneShotExec::from_batch(batch.clone()));
        let exec = HardCapBatchSizeExec::new(input, max_bytes);
        let context = Arc::new(TaskContext::default());
        let mut output = exec.execute(0, context).unwrap();

        assert_eq!(output.next().await.unwrap().unwrap(), batch);
        assert!(output.next().await.is_none());
    }

    #[test]
    fn test_mem_pool_size_scales_with_partitions() {
        let default_per_partition = DEFAULT_LANCE_MEM_POOL_SIZE_PER_PARTITION;

        // No partitions specified → the session runs with DataFusion's default
        // target_partitions (available parallelism), so the pool must be sized
        // for that effective partition count.
        let opts = LanceExecutionOptions::default();
        assert_eq!(
            opts.mem_pool_size(),
            default_per_partition * get_available_parallelism() as u64
        );

        // 4 partitions → 4x the per-partition size
        let opts = LanceExecutionOptions {
            target_partition: Some(4),
            ..Default::default()
        };
        assert_eq!(opts.mem_pool_size(), default_per_partition * 4);
        assert_eq!(opts.mem_pool_size_with_default(256), 256 * 4);

        // 8 partitions → 8x the per-partition size
        let opts = LanceExecutionOptions {
            target_partition: Some(8),
            ..Default::default()
        };
        assert_eq!(opts.mem_pool_size(), default_per_partition * 8);
        assert_eq!(opts.mem_pool_size_with_default(256), 256 * 8);

        // Explicit mem_pool_size is not scaled
        let opts = LanceExecutionOptions {
            mem_pool_size: Some(50 * 1024 * 1024),
            target_partition: Some(8),
            ..Default::default()
        };
        assert_eq!(opts.mem_pool_size(), 50 * 1024 * 1024);
        assert_eq!(opts.mem_pool_size_with_default(256), 50 * 1024 * 1024);
    }

    #[test]
    fn test_default_pool_fits_sort_merge_reservations_per_partition() {
        let options = LanceExecutionOptions {
            use_spilling: true,
            ..Default::default()
        };
        let num_partitions = options.effective_target_partition() as usize;
        let task_ctx = new_task_context(&options).unwrap();
        let pool = task_ctx.memory_pool();

        // External sort merges cannot spill their own reservations. Keep three
        // merge reservations per execution partition while leaving 30 MiB per
        // partition for input batches and other operators. Before the default
        // pool followed the effective partition count, the fourth reservation
        // exhausted the single 150 MiB pool on machines with multiple cores.
        let num_reservations = num_partitions * 3;
        let mut reservations = Vec::with_capacity(num_reservations);
        for _ in 0..num_reservations {
            let reservation = MemoryConsumer::new("ExternalSorterMerge[0]").register(pool);
            reservation
                .try_grow(MAX_SORT_SPILL_RESERVATION_BYTES as usize)
                .unwrap();
            reservations.push(reservation);
        }

        assert_eq!(
            pool.reserved(),
            num_reservations * MAX_SORT_SPILL_RESERVATION_BYTES as usize
        );
    }

    #[tokio::test]
    async fn test_hard_cap_batch_size_aliased_utf8_view_row_split_respects_max_bytes() {
        use arrow::buffer::{Buffer, ScalarBuffer};
        use arrow_array::StringViewArray;
        use arrow_schema::{DataType, Field};
        use futures::TryStreamExt;

        // 128 rows all aliasing the same 4 KiB backing buffer -> raw batch is ~6 KiB
        // (<= max_bytes = 32 KiB), but num_rows (128) > session batch_size (64), so the
        // row-split path deep-copies via `.gc()`. Every emitted slice must STILL obey
        // both `num_rows <= 64` and `get_array_memory_size() <= 32 KiB`.
        let payload = "a".repeat(4096);
        let buf = Buffer::from(payload.as_bytes());
        let view = arrow_array::builder::make_view(payload.as_bytes(), 0, 0);
        let views = ScalarBuffer::from(vec![view; 128]);
        let arr = StringViewArray::try_new(views, vec![buf], None).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(arr)]).unwrap();
        let max_bytes = 32 * 1024;
        assert!(batch.get_array_memory_size() <= max_bytes);

        let plan = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::from_batch(batch)),
            max_bytes,
        ));
        let out: Vec<RecordBatch> = execute_plan(
            plan,
            LanceExecutionOptions {
                batch_size: Some(64),
                ..Default::default()
            },
        )
        .unwrap()
        .try_collect()
        .await
        .unwrap();

        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 128);
        for b in &out {
            assert!(b.num_rows() <= 64, "rows {} > 64", b.num_rows());
            assert!(
                b.get_array_memory_size() <= max_bytes,
                "aliased Utf8View split exceeded max_bytes: {} > {max_bytes}",
                b.get_array_memory_size()
            );
        }
    }

    #[tokio::test]
    async fn test_execute_plan_with_diagnostics_reports_rewritten_byte_bounded_sort_metrics() {
        use arrow_array::{StringArray, UInt64Array};
        use arrow_schema::{DataType, Field, SortOptions};
        use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
        use datafusion_physical_plan::sorts::sort::SortExec;
        use futures::TryStreamExt;
        use std::sync::Mutex;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let mut batches = Vec::new();
        for i in (0..6u64).rev() {
            let mut s = format!("diag_{i:02}_");
            s.push_str(&"z".repeat(4 * 1024 * 1024 - s.len()));
            batches.push(Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![s.as_str()])),
                    Arc::new(UInt64Array::from(vec![i])),
                ],
            )
            .unwrap()));
        }
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::iter(batches),
        ));
        let capped = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::new(stream)),
            4 * 1024 * 1024,
        ));
        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new("value", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let plan: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new([sort_expr].into(), capped));

        let options = LanceExecutionOptions {
            mem_pool_size: Some(20 * 1024 * 1024),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&options).unwrap();
        let captured: Arc<Mutex<Option<ExecutionDiagnostics>>> = Arc::new(Mutex::new(None));
        let captured_clone = Arc::clone(&captured);
        let out_stream = execute_plan_with_diagnostics(
            plan,
            options,
            ctx,
            Arc::new(move |diag| {
                *captured_clone.lock().unwrap() = Some(diag.clone());
            }),
        )
        .unwrap();
        let out: Vec<RecordBatch> = out_stream.try_collect().await.unwrap();
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);

        let diag = captured
            .lock()
            .unwrap()
            .take()
            .expect("diagnostics callback must fire");
        assert_eq!(diag.outcome, ExecutionOutcome::Complete);
        assert!(
            diag.summary.spill_count().unwrap_or(0) > 0,
            "diagnostics summary must report spills from rewritten ByteBoundedSortExec"
        );
        let sort_op = diag
            .operators
            .iter()
            .find(|op| op.name == "ByteBoundedSortExec")
            .expect("diagnostics operators must include rewritten ByteBoundedSortExec");
        let has_intermediate = sort_op.metrics.iter().any(|m| {
            m.name == "intermediate_merge_runs_written"
                && matches!(m.value, ExecutionMetricValue::Count(n) if n > 0)
        });
        assert!(
            has_intermediate,
            "ByteBoundedSortExec diagnostics must report positive intermediate_merge_runs_written: {:?}",
            sort_op.metrics
        );
    }

    #[tokio::test]
    async fn test_event_only_tracing_subscriber_receives_plan_run_summary() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct EventOnlySubscriber {
            events: Arc<AtomicUsize>,
        }

        impl tracing::Subscriber for EventOnlySubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                // Intentionally reject `Kind::HINT` probes (which `tracing::enabled!`
                // emits) and accept only real `Kind::EVENT` callsites on `TRACE_EXECUTION`.
                metadata.is_event() && metadata.target() == TRACE_EXECUTION
            }

            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }

            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }

            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().target() == TRACE_EXECUTION {
                    self.events.fetch_add(1, Ordering::SeqCst);
                }
            }

            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let events = Arc::new(AtomicUsize::new(0));
        let subscriber = EventOnlySubscriber {
            events: Arc::clone(&events),
        };
        // Keep a second live dispatcher for the duration of this test so
        // `tracing-core` disables its `has_just_one` fast path, preventing
        // parallel test threads without a subscriber from caching
        // `Interest::never()` on newly registered callsites.
        let _multi_dispatch_guard =
            tracing::Dispatch::new(tracing::subscriber::NoSubscriber::new());
        let dispatch = tracing::Dispatch::new(subscriber);
        let batch = record_batch!(("x", Int32, [1, 2, 3])).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(batch));
        let options = LanceExecutionOptions::default();

        let stream = tracing::dispatcher::with_default(&dispatch, || {
            let ctx = new_task_context(&options).unwrap();
            assert!(
                PeakRecordingPool::from_pool(ctx.memory_pool().as_ref()).is_some(),
                "event-only TRACE_EXECUTION subscriber must enable PeakRecordingPool"
            );
            execute_plan_with_context(plan, options, ctx).unwrap()
        });
        let batches: Vec<RecordBatch> = tracing::dispatcher::with_default(&dispatch, || {
            futures::executor::block_on(stream.try_collect())
        })
        .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            events.load(Ordering::SeqCst),
            1,
            "event-only TRACE_EXECUTION subscriber must receive plan_run summary event"
        );
    }
}
