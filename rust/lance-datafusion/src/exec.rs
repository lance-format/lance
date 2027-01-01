// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for working with datafusion execution plans

use std::{
    collections::HashMap,
    fmt::{self, Formatter},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use chrono::{DateTime, Utc};

use arrow_schema::Schema as ArrowSchema;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::{
    catalog::{TableProvider, streaming::StreamingTable},
    dataframe::DataFrame,
    execution::{
        TaskContext,
        context::{SessionConfig, SessionContext},
        memory_pool::{MemoryLimit, PeakRecordingPool},
        runtime_env::RuntimeEnv,
    },
    logical_expr::LogicalPlan,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
        analyze::AnalyzeExec, coalesce_partitions::CoalescePartitionsExec, metrics::MetricType,
        metrics::MetricValue, stream::RecordBatchStreamAdapter, streaming::PartitionStream,
    },
};
use datafusion_common::config::ConfigNonZeroUsize;
use futures::StreamExt;
use lance_core::{Error, Result, utils::tracing::StreamTracingExt};
use tracing::Span;

pub use lance_datafusion_exec::exec::{
    DefaultTargetPartitions, ExecutionDiagnostics, ExecutionDiagnosticsCallback, ExecutionMetric,
    ExecutionMetricValue, ExecutionOutcome, ExecutionStatsCallback, ExecutionSummaryCounts,
    HardCapBatchSizeExec, LanceExecutionOptions, OneShotExec, OperatorMetrics, RecordBatchExec,
    StrictBatchSizeExec, collect_execution_metrics, collect_operator_metrics,
    execute_plan_with_context, execute_plan_with_diagnostics, into_single_partition,
};
use lance_datafusion_exec::exec::{new_runtime_env, new_session_config, track_execution_memory};

use crate::udf::{filter_function_generation, register_functions};

struct TracedExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    span: Span,
}

impl TracedExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, span: Span) -> Self {
        Self {
            properties: input.properties().clone(),
            input,
            span,
        }
    }
}

impl DisplayAs for TracedExec {
    fn fmt_as(
        &self,
        t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "TracedExec")
            }
        }
    }
}

impl std::fmt::Debug for TracedExec {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "TracedExec")
    }
}
impl ExecutionPlan for TracedExec {
    fn name(&self) -> &str {
        "TracedExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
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
            properties: self.properties.clone(),
            span: self.span.clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> datafusion_common::Result<SendableRecordBatchStream> {
        let _guard = self.span.enter();
        let stream = self.input.execute(partition, context)?;
        let schema = stream.schema();
        let stream = stream.stream_in_span(self.span.clone());
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

pub fn new_session_context(options: &LanceExecutionOptions) -> SessionContext {
    session_with_lance_functions(new_session_config(options), new_runtime_env(options))
}

/// Creates an uncached Lance session using the caller's DataFusion runtime.
///
/// Lance builds the session configuration and registers its functions. The runtime
/// supplies the memory pool, spill policy, and other runtime services. With
/// spilling enabled in the runtime, sort headroom uses the pool's reported limit, or
/// `options.mem_pool_size()` if the pool has no known finite limit.
///
/// ```
/// use std::sync::Arc;
/// use datafusion::execution::runtime_env::RuntimeEnv;
/// use lance_datafusion::exec::{LanceExecutionOptions, new_session_context_with_runtime};
///
/// # fn example(runtime: Arc<RuntimeEnv>) {
/// let options = LanceExecutionOptions::default();
/// let session = new_session_context_with_runtime(&options, runtime.clone());
/// assert!(Arc::ptr_eq(&session.runtime_env(), &runtime));
/// # }
/// ```
pub fn new_session_context_with_runtime(
    options: &LanceExecutionOptions,
    runtime: Arc<RuntimeEnv>,
) -> SessionContext {
    let mut sizing_options = options.clone();
    // The runtime owns spilling policy. Size sort headroom below from the same
    // pool and disk manager the sort will execute with.
    sizing_options.use_spilling = false;
    let mut config = new_session_config(&sizing_options);
    if runtime.disk_manager.tmp_files_enabled() {
        if let MemoryLimit::Finite(limit) = runtime.memory_pool.memory_limit() {
            sizing_options.mem_pool_size = Some(limit as u64);
        }
        config =
            config.with_sort_spill_reservation_bytes(sizing_options.sort_spill_reservation_bytes());
    }
    session_with_lance_functions(config, runtime)
}

fn session_with_lance_functions(config: SessionConfig, runtime: Arc<RuntimeEnv>) -> SessionContext {
    let session = SessionContext::new_with_config_rt(config, runtime);
    register_functions(&session);
    session
}

/// Build a fresh operation-owned session that records DataFusion pool reservations.
///
/// This records accounted allocations only, not process RSS, cache occupancy, or
/// all Arrow buffers. It starts no sampler and preserves the configured limits.
pub fn new_session_context_with_memory_tracking(
    options: &LanceExecutionOptions,
) -> Result<SessionContext> {
    let mut runtime = Arc::try_unwrap(new_runtime_env(options))
        .map_err(|_| Error::internal("new operation runtime unexpectedly shared"))?;
    runtime.memory_pool = Arc::new(PeakRecordingPool::new(runtime.memory_pool));
    Ok(session_with_lance_functions(
        new_session_config(options),
        Arc::new(runtime),
    ))
}

/// Cache key for session contexts based on explicit non-spilling configuration
/// values.
///
/// `SessionContextCache` is only used when `options.use_spilling() == false`,
/// where `new_runtime_env` uses an `UnboundedMemoryPool` and never reads
/// `LANCE_MEM_POOL_SIZE` or `LANCE_MAX_TEMP_DIRECTORY_SIZE`. Keying on the
/// explicit `Option<u64>` fields avoids per-query `std::env::var` lookups while
/// preserving distinct cache slots for callers that pass explicit sizes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SessionContextCacheKey {
    mem_pool_size: Option<u64>,
    max_temp_directory_size: Option<u64>,
    target_partition: Option<usize>,
    filter_function_generation: u64,
}

impl SessionContextCacheKey {
    fn from_options(options: &LanceExecutionOptions, filter_function_generation: u64) -> Self {
        Self {
            mem_pool_size: options.mem_pool_size,
            max_temp_directory_size: options.max_temp_directory_size,
            target_partition: options.target_partition,
            filter_function_generation,
        }
    }
}

struct CachedSessionContext {
    key: SessionContextCacheKey,
    context: SessionContext,
    last_access: AtomicU64,
}

struct SessionContextCache {
    capacity: usize,
    entries: ArcSwap<Vec<Arc<CachedSessionContext>>>,
    latest_tick: AtomicU64,
    write_lock: Mutex<()>,
}

impl SessionContextCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: ArcSwap::from_pointee(Vec::new()),
            latest_tick: AtomicU64::new(0),
            write_lock: Mutex::new(()),
        }
    }

    fn touch(&self, entries: &[Arc<CachedSessionContext>], entry: &CachedSessionContext) {
        if entries.len() <= 1 {
            return;
        }
        let latest = self.latest_tick.load(Ordering::Relaxed);
        if entry.last_access.load(Ordering::Relaxed) == latest {
            return;
        }
        let next = self.latest_tick.fetch_add(1, Ordering::Relaxed) + 1;
        entry.last_access.store(next, Ordering::Relaxed);
    }

    fn get_or_create(
        &self,
        options: &LanceExecutionOptions,
        filter_function_generation: u64,
    ) -> SessionContext {
        let key = SessionContextCacheKey::from_options(options, filter_function_generation);
        let entries = self.entries.load();
        if let Some(entry) = entries.iter().find(|entry| entry.key == key) {
            self.touch(&entries, entry);
            return entry.context.clone();
        }

        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let current = self.entries.load();
        if let Some(entry) = current.iter().find(|entry| entry.key == key) {
            self.touch(&current, entry);
            return entry.context.clone();
        }

        let context = new_session_context(options);
        if self.capacity == 0 {
            return context;
        }

        let mut next_entries: Vec<Arc<CachedSessionContext>> = current.iter().cloned().collect();
        if next_entries.len() >= self.capacity
            && let Some((lru_idx, _)) = next_entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_access.load(Ordering::Relaxed))
        {
            next_entries.swap_remove(lru_idx);
        }

        let tick = self.latest_tick.fetch_add(1, Ordering::Relaxed) + 1;
        next_entries.push(Arc::new(CachedSessionContext {
            key,
            context: context.clone(),
            last_access: AtomicU64::new(tick),
        }));
        self.entries.store(Arc::new(next_entries));
        context
    }
}

fn get_session_cache() -> &'static SessionContextCache {
    const DEFAULT_CACHE_SIZE: usize = 4;
    static SESSION_CACHE: OnceLock<SessionContextCache> = OnceLock::new();
    SESSION_CACHE.get_or_init(|| {
        let capacity = std::env::var("LANCE_SESSION_CACHE_SIZE")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_CACHE_SIZE);
        SessionContextCache::new(capacity)
    })
}

/// Reuses unbounded sessions, while giving each spilling caller a fresh bounded
/// memory pool so concurrent sorts cannot consume each other's headroom.
pub fn get_session_context(options: &LanceExecutionOptions) -> SessionContext {
    if options.use_spilling() {
        return new_session_context(options);
    }

    get_session_cache().get_or_create(options, filter_function_generation())
}

/// Returns a new task context to execute one plan with `options`.
///
/// Every execution needs its own context: Lance operators treat a task
/// context's identity as the identity of one plan execution, for example to
/// share a MultiMatch prefilter mask only between the fields of one query.
pub fn get_task_context(
    session_ctx: &SessionContext,
    options: &LanceExecutionOptions,
) -> Result<Arc<TaskContext>> {
    // Build from the session state in place. `SessionContext::state` would clone
    // the whole state (every function map, rule list and option) only to drop
    // it, which is a measurable share of CPU for short queries.
    configure_task_context(TaskContext::from(session_ctx), options)
}

/// Create a fresh execution context without copying the session's function registries.
///
/// Use only for plans known to perform no function lookup at execution time,
/// including their children. Other plans must use [`get_task_context`].
pub fn get_task_context_for_resolved_plan(
    session_ctx: &SessionContext,
    options: &LanceExecutionOptions,
) -> Result<Arc<TaskContext>> {
    // Mirror DataFusion's From<&SessionState> under one read lock. Keep the
    // session's runtime and config, but avoid cloning hundreds of UDF names.
    let task = {
        let state = session_ctx.state_ref();
        let state = state.read();
        TaskContext::new(
            None,
            state.session_id().to_owned(),
            state.config().clone(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            Arc::clone(state.runtime_env()),
        )
    };
    configure_task_context(task, options)
}

fn configure_task_context(
    task: TaskContext,
    options: &LanceExecutionOptions,
) -> Result<Arc<TaskContext>> {
    let task_ctx = track_execution_memory(task, options);
    let Some(batch_size) = options.validated_batch_size()? else {
        return Ok(Arc::new(task_ctx));
    };
    let batch_size = ConfigNonZeroUsize::try_new(batch_size).map_err(|_| {
        Error::invalid_input(format!(
            "LanceExecutionOptions.batch_size must be greater than 0, got {batch_size}"
        ))
    })?;
    let mut session_config = task_ctx.session_config().clone();
    session_config.options_mut().execution.batch_size = batch_size;
    Ok(Arc::new(task_ctx.with_session_config(session_config)))
}

/// Executes a plan under a task context of the cached session for `options`,
/// which has Lance's functions registered.
///
/// See [`execute_plan_with_context`] for how partitions and metrics are handled.
pub fn execute_plan(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
) -> Result<SendableRecordBatchStream> {
    let task_context = get_task_context(&get_session_context(&options), &options)?;
    execute_plan_with_context(plan, options, task_context)
}

/// Executes a plan with an existing session context.
///
/// This is useful when resources created outside the physical plan, such as
/// replay spill files, must share the context's memory or disk managers with
/// operators in the plan. `options` must describe the supplied context.
pub fn execute_plan_with_session_context(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    session_ctx: &SessionContext,
) -> Result<SendableRecordBatchStream> {
    let task_context = get_task_context(session_ctx, &options)?;
    execute_plan_with_context(plan, options, task_context)
}

/// Execute under a session's configuration with an additional terminal diagnostic callback.
///
/// Applies the same per-execution batch override as [`execute_plan_with_session_context`].
/// The original statistics callback remains exhaustion-only; diagnostics also report drop/errors.
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion::{execution::context::SessionContext, physical_plan::ExecutionPlan};
/// # use lance_datafusion::exec::{execute_plan_with_session_diagnostics, LanceExecutionOptions};
/// # fn example(plan: Arc<dyn ExecutionPlan>, session: &SessionContext) -> lance_core::Result<()> {
/// let stream = execute_plan_with_session_diagnostics(
///     plan, LanceExecutionOptions::default(), session,
///     Arc::new(|report| { let _outcome = report.outcome; }),
/// )?;
/// drop(stream); // Reports cancellation when output was not consumed.
/// # Ok(())
/// # }
/// ```
pub fn execute_plan_with_session_diagnostics(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    session: &SessionContext,
    callback: ExecutionDiagnosticsCallback,
) -> Result<SendableRecordBatchStream> {
    let context = get_task_context(session, &options)?;
    execute_plan_with_diagnostics(plan, options, context, callback)
}

pub async fn analyze_plan(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
) -> Result<String> {
    analyze_plan_with_context(plan, options, None).await
}

/// Structured diagnostics from one execution, without retaining output batches.
#[derive(Clone, Debug)]
pub struct ExecutionAnalysis {
    /// Formatted plan and metrics from the same execution as the structured fields.
    pub plan: String,
    /// Terminal execution state; only `Complete` denotes complete measurements.
    pub outcome: ExecutionOutcome,
    /// Execution error text on failure, absent on success.
    pub error: Option<String>,
    /// Independently measured execution wall time, excluding planning and cleanup.
    pub elapsed: Duration,
    /// Peak pool reservations in bytes, when the supplied context records them.
    /// `None` means unsupported. This is the pool's lifetime high-water mark;
    /// it is operation-exclusive only when the context belongs to this operation.
    /// It excludes allocations not registered with DataFusion and is not RSS.
    pub pool_peak_reserved_bytes: Option<usize>,
    /// Backwards-compatible additive count/time summary.
    pub summary: ExecutionSummaryCounts,
    /// Unaggregated metrics, including operator memory gauges and peaks.
    pub operators: Vec<OperatorMetrics>,
}

/// Execute a physical plan once and return structured diagnostics.
///
/// The output is drained batch by batch. Execution errors are retained in the
/// returned partial report; invalid context configuration returns an error.
/// Execution can perform writes: callers own transaction commit and cleanup.
/// This uses a fresh pool recorder without starting a process memory sampler.
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion::physical_plan::ExecutionPlan;
/// # use lance_core::Result;
/// # use lance_datafusion::exec::{analyze_plan_report, LanceExecutionOptions, ExecutionOutcome};
/// # async fn example(plan: Arc<dyn ExecutionPlan>) -> Result<()> {
/// let report = analyze_plan_report(plan, LanceExecutionOptions::default()).await?;
/// assert_eq!(report.outcome, ExecutionOutcome::Complete);
/// # Ok(())
/// # }
/// ```
pub async fn analyze_plan_report(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
) -> Result<ExecutionAnalysis> {
    let session = new_session_context_with_memory_tracking(&options)?;
    let context = get_task_context(&session, &options)?;
    analyze_plan_report_with_context(plan, options, context).await
}

/// [`analyze_plan_report`] using an operation-owned context, including its resource limits.
pub async fn analyze_plan_report_with_context(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    context: Arc<TaskContext>,
) -> Result<ExecutionAnalysis> {
    analyze_plan_report_with_error(plan, options, context)
        .await
        .map(|(analysis, _)| analysis)
}

/// [`analyze_plan_report_with_context`] that also returns the execution
/// error itself, which the report keeps only as text, for a caller that acts
/// on what kind of error it is.
pub async fn analyze_plan_report_with_error(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    context: Arc<TaskContext>,
) -> Result<(ExecutionAnalysis, Option<Error>)> {
    let plan = into_single_partition(plan);
    let memory_pool = context.memory_pool().clone();
    let captured: Arc<Mutex<Option<ExecutionDiagnostics>>> = Arc::new(Mutex::new(None));
    let captured_cb = Arc::clone(&captured);
    let start = Instant::now();
    let result = async {
        let mut stream = execute_plan_with_diagnostics(
            plan.clone(),
            options,
            context,
            Arc::new(move |diag| {
                *captured_cb.lock().unwrap() = Some(diag.clone());
            }),
        )?;
        while let Some(batch) = stream.next().await {
            batch?;
        }
        Ok::<_, Error>(())
    }
    .await;
    let elapsed = start.elapsed();
    let diag = captured.lock().unwrap().take();
    let (summary, operators) = if let Some(diag) = diag {
        (diag.summary, diag.operators)
    } else {
        let mut summary = ExecutionSummaryCounts::default();
        collect_execution_metrics(plan.as_ref(), &mut summary);
        (summary, collect_operator_metrics(plan.as_ref()))
    };
    let formatted_plan = format_plan_with_executed_operators(plan.clone(), &operators);
    let error = result.err();
    let analysis = ExecutionAnalysis {
        plan: formatted_plan,
        outcome: if error.is_none() {
            ExecutionOutcome::Complete
        } else {
            ExecutionOutcome::Failed
        },
        error: error.as_ref().map(|error| error.to_string()),
        elapsed,
        pool_peak_reserved_bytes: PeakRecordingPool::from_pool(memory_pool.as_ref())
            .map(|pool| pool.max_reserved()),
        summary,
        operators,
    };
    Ok((analysis, error))
}

/// Analyze a plan, optionally under a caller-provided [`TaskContext`].
///
/// When `task_context` is `Some`, the plan executes under it instead of the
/// context derived from `options`. Callers whose nodes read session-config
/// extensions at execution time (e.g. distributed routing identity) must pass
/// the context carrying those extensions. Errors from executing the plan or
/// reading its output are propagated to the caller.
pub async fn analyze_plan_with_context(
    plan: Arc<dyn ExecutionPlan>,
    options: LanceExecutionOptions,
    task_context: Option<Arc<TaskContext>>,
) -> Result<String> {
    // This is needed as AnalyzeExec launches a thread task per
    // partition, and we want these to be connected to the parent span
    let plan = Arc::new(TracedExec::new(plan, Span::current()));

    // TODO(tsaucer) I chose SUMMARY here but do we also want DEV?
    let analyze = Arc::new(
        AnalyzeExec::builder(true, true, plan, LogicalPlan::explain_schema())
            .with_metric_types(vec![MetricType::Summary])
            .build(),
    );

    let task_context = match task_context {
        Some(task_context) => task_context,
        None => get_task_context(&get_session_context(&options), &options)?,
    };
    assert_eq!(analyze.properties().partitioning.partition_count(), 1);
    let mut stream = analyze
        .execute(0, task_context)
        .map_err(|err| Error::io(format!("Failed to execute analyze plan: {}", err)))?;

    // fully execute the plan
    while let Some(batch) = stream.next().await {
        batch?;
    }

    let result = format_plan(analyze);
    Ok(result)
}

pub fn format_plan(plan: Arc<dyn ExecutionPlan>) -> String {
    format_plan_with_executed_operators(plan, &[])
}

fn format_executed_operator_metrics(metrics: &[ExecutionMetric]) -> String {
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    enum AggregatedValue {
        Count(usize),
        PeakMemoryBytes(usize),
        Time(Duration),
    }

    type MetricKey = (String, Vec<(String, String)>);

    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct GaugeEntry {
        name: String,
        labels: Vec<(String, String)>,
        partition: Option<usize>,
        value: usize,
    }

    let mut aggregated: BTreeMap<MetricKey, AggregatedValue> = BTreeMap::new();
    let mut gauges: Vec<GaugeEntry> = Vec::new();

    for metric in metrics {
        match metric.value {
            ExecutionMetricValue::Count(v) => {
                aggregated
                    .entry((metric.name.clone(), metric.labels.clone()))
                    .and_modify(|existing| {
                        if let AggregatedValue::Count(sum) = existing {
                            *sum = sum.saturating_add(v);
                        }
                    })
                    .or_insert(AggregatedValue::Count(v));
            }
            ExecutionMetricValue::PeakMemoryBytes(v) => {
                aggregated
                    .entry((metric.name.clone(), metric.labels.clone()))
                    .and_modify(|existing| {
                        if let AggregatedValue::PeakMemoryBytes(peak) = existing {
                            *peak = (*peak).max(v);
                        }
                    })
                    .or_insert(AggregatedValue::PeakMemoryBytes(v));
            }
            ExecutionMetricValue::Time(d) => {
                aggregated
                    .entry((metric.name.clone(), metric.labels.clone()))
                    .and_modify(|existing| {
                        if let AggregatedValue::Time(sum) = existing {
                            *sum = sum.saturating_add(d);
                        }
                    })
                    .or_insert(AggregatedValue::Time(d));
            }
            ExecutionMetricValue::Gauge(v) => {
                gauges.push(GaugeEntry {
                    name: metric.name.clone(),
                    labels: metric.labels.clone(),
                    partition: metric.partition,
                    value: v,
                });
            }
        }
    }

    let format_name = |name: &str, labels: &[(String, String)]| -> String {
        if labels.is_empty() {
            name.to_owned()
        } else {
            let label_str = labels
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{name}{{{label_str}}}")
        }
    };

    let mut formatted: Vec<String> = aggregated
        .into_iter()
        .map(|((name, labels), value)| {
            let val = match value {
                AggregatedValue::Count(v) | AggregatedValue::PeakMemoryBytes(v) => v.to_string(),
                AggregatedValue::Time(d) => format!("{d:?}"),
            };
            format!("{}={val}", format_name(&name, &labels))
        })
        .collect();

    gauges.sort();
    for entry in gauges {
        let mut display = format_name(&entry.name, &entry.labels);
        if let Some(partition) = entry.partition {
            display.push_str(&format!("[{partition}]"));
        }
        formatted.push(format!("{display}={}", entry.value));
    }

    formatted.join(", ")
}

fn collect_rebuilt_paths(
    plan: &Arc<dyn ExecutionPlan>,
    path: &mut Vec<usize>,
    executed_by_path: &HashMap<&[usize], &OperatorMetrics>,
    rebuilt_paths: &mut std::collections::HashSet<Vec<usize>>,
) -> bool {
    let mut rebuilt = executed_by_path
        .get(path.as_slice())
        .is_some_and(|op| op.name != plan.name());
    for (idx, child) in plan.children().into_iter().enumerate() {
        path.push(idx);
        if collect_rebuilt_paths(child, path, executed_by_path, rebuilt_paths) {
            rebuilt = true;
        }
        path.pop();
    }
    if rebuilt {
        rebuilt_paths.insert(path.clone());
    }
    rebuilt
}

fn format_plan_with_executed_operators(
    plan: Arc<dyn ExecutionPlan>,
    executed_operators: &[OperatorMetrics],
) -> String {
    let executed_by_path: HashMap<&[usize], &OperatorMetrics> = executed_operators
        .iter()
        .map(|op| (op.path.as_slice(), op))
        .collect();
    let mut rebuilt_paths = std::collections::HashSet::new();
    if !executed_by_path.is_empty() {
        let mut path = Vec::new();
        collect_rebuilt_paths(&plan, &mut path, &executed_by_path, &mut rebuilt_paths);
    }

    /// A visitor which calculates additional metrics for all the plans.
    struct CalculateVisitor {
        highest_index: usize,
        index_to_elapsed: HashMap<usize, Duration>,
    }

    /// Result of calculating metrics for a subtree
    struct SubtreeMetrics {
        min_start: Option<DateTime<Utc>>,
        max_end: Option<DateTime<Utc>>,
    }

    impl CalculateVisitor {
        fn calculate_metrics(&mut self, plan: &Arc<dyn ExecutionPlan>) -> SubtreeMetrics {
            self.highest_index += 1;
            let plan_index = self.highest_index;

            // Get timestamps for this node
            let (mut min_start, mut max_end) = Self::node_timerange(plan);

            // Accumulate from children
            for child in plan.children() {
                let child_metrics = self.calculate_metrics(child);
                min_start = Self::min_option(min_start, child_metrics.min_start);
                max_end = Self::max_option(max_end, child_metrics.max_end);
            }

            // Calculate wall clock duration for this subtree (only if we have timestamps)
            let elapsed = match (min_start, max_end) {
                (Some(start), Some(end)) => Some((end - start).to_std().unwrap_or_default()),
                _ => None,
            };

            if let Some(e) = elapsed {
                self.index_to_elapsed.insert(plan_index, e);
            }

            SubtreeMetrics { min_start, max_end }
        }

        fn node_timerange(
            plan: &Arc<dyn ExecutionPlan>,
        ) -> (Option<DateTime<Utc>>, Option<DateTime<Utc>>) {
            let Some(metrics) = plan.metrics() else {
                return (None, None);
            };
            let min_start = metrics
                .iter()
                .filter_map(|m| match m.value() {
                    MetricValue::StartTimestamp(ts) => ts.value(),
                    _ => None,
                })
                .min();
            let max_end = metrics
                .iter()
                .filter_map(|m| match m.value() {
                    MetricValue::EndTimestamp(ts) => ts.value(),
                    _ => None,
                })
                .max();
            (min_start, max_end)
        }

        fn min_option(a: Option<DateTime<Utc>>, b: Option<DateTime<Utc>>) -> Option<DateTime<Utc>> {
            [a, b].into_iter().flatten().min()
        }

        fn max_option(a: Option<DateTime<Utc>>, b: Option<DateTime<Utc>>) -> Option<DateTime<Utc>> {
            [a, b].into_iter().flatten().max()
        }
    }

    /// A visitor which prints out all the plans.
    struct PrintVisitor<'a> {
        highest_index: usize,
        indent: usize,
        path: Vec<usize>,
        executed_by_path: &'a HashMap<&'a [usize], &'a OperatorMetrics>,
        rebuilt_paths: &'a std::collections::HashSet<Vec<usize>>,
    }
    impl PrintVisitor<'_> {
        fn write_output(
            &mut self,
            plan: &Arc<dyn ExecutionPlan>,
            f: &mut Formatter,
            calcs: &CalculateVisitor,
        ) -> std::fmt::Result {
            self.highest_index += 1;
            write!(f, "{:indent$}", "", indent = self.indent * 2)?;

            let executed = self.executed_by_path.get(self.path.as_slice()).copied();
            let is_rebuilt = self.rebuilt_paths.contains(self.path.as_slice());

            if let Some(executed) = executed.filter(|op| op.name != plan.name()) {
                let metrics_str = format_executed_operator_metrics(&executed.metrics);
                writeln!(f, "{}, metrics=[{metrics_str}]", executed.name)?;
            } else {
                // Format the plan description
                let displayable = datafusion::physical_plan::display::DisplayableExecutionPlan::new(
                    plan.as_ref(),
                );
                let plan_str = displayable.one_line().to_string();
                let plan_str = plan_str.trim();

                // Write operator with elapsed time inserted after the name
                match calcs.index_to_elapsed.get(&self.highest_index) {
                    Some(elapsed) => match plan_str.find(": ") {
                        Some(i) => write!(
                            f,
                            "{}: elapsed={elapsed:?}, {}",
                            &plan_str[..i],
                            &plan_str[i + 2..]
                        )?,
                        None => write!(f, "{plan_str}, elapsed={elapsed:?}")?,
                    },
                    None => write!(f, "{plan_str}")?,
                }

                if is_rebuilt {
                    let metrics_str = executed
                        .map(|op| format_executed_operator_metrics(&op.metrics))
                        .unwrap_or_default();
                    write!(f, ", metrics=[{metrics_str}]")?;
                } else if let Some(metrics) = plan.metrics() {
                    let metrics = metrics
                        .aggregate_by_name()
                        .sorted_for_display()
                        .timestamps_removed();

                    write!(f, ", metrics=[{metrics}]")?;
                } else {
                    write!(f, ", metrics=[]")?;
                }
                writeln!(f)?;
            }
            self.indent += 1;
            for (idx, child) in plan.children().into_iter().enumerate() {
                self.path.push(idx);
                self.write_output(child, f, calcs)?;
                self.path.pop();
            }
            self.indent -= 1;
            std::fmt::Result::Ok(())
        }
    }
    // A wrapper which prints out a plan.
    struct PrintWrapper<'a> {
        plan: Arc<dyn ExecutionPlan>,
        executed_by_path: HashMap<&'a [usize], &'a OperatorMetrics>,
        rebuilt_paths: std::collections::HashSet<Vec<usize>>,
    }
    impl fmt::Display for PrintWrapper<'_> {
        fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
            let mut calcs = CalculateVisitor {
                highest_index: 0,
                index_to_elapsed: HashMap::new(),
            };
            calcs.calculate_metrics(&self.plan);
            let mut prints = PrintVisitor {
                highest_index: 0,
                indent: 0,
                path: Vec::new(),
                executed_by_path: &self.executed_by_path,
                rebuilt_paths: &self.rebuilt_paths,
            };
            prints.write_output(&self.plan, f, &calcs)
        }
    }
    let wrapper = PrintWrapper {
        plan,
        executed_by_path,
        rebuilt_paths,
    };
    format!("{}", wrapper)
}

pub trait SessionContextExt {
    /// Creates a DataFrame for reading a stream of data
    ///
    /// This dataframe may only be queried once, future queries will fail
    fn read_one_shot(
        &self,
        data: SendableRecordBatchStream,
    ) -> datafusion::common::Result<DataFrame>;
}

pub struct OneShotPartitionStream {
    data: Arc<Mutex<Option<SendableRecordBatchStream>>>,
    schema: Arc<ArrowSchema>,
}

impl std::fmt::Debug for OneShotPartitionStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let data = self.data.lock().unwrap();
        f.debug_struct("OneShotPartitionStream")
            .field("exhausted", &data.is_none())
            .field("schema", self.schema.as_ref())
            .finish()
    }
}

impl OneShotPartitionStream {
    pub fn new(data: SendableRecordBatchStream) -> Self {
        let schema = data.schema();
        Self {
            data: Arc::new(Mutex::new(Some(data))),
            schema,
        }
    }
}

impl PartitionStream for OneShotPartitionStream {
    fn schema(&self) -> &arrow_schema::SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let mut stream = self.data.lock().unwrap();
        stream
            .take()
            .expect("Attempt to consume a one shot dataframe multiple times")
    }
}

impl SessionContextExt for SessionContext {
    fn read_one_shot(
        &self,
        data: SendableRecordBatchStream,
    ) -> datafusion::common::Result<DataFrame> {
        let schema = data.schema();
        let part_stream = Arc::new(OneShotPartitionStream::new(data));
        let provider = StreamingTable::try_new(schema, vec![part_stream])?;
        self.read_table(Arc::new(provider))
    }
}

/// Scan a [`TableProvider`] into a single-partition [`SendableRecordBatchStream`].
///
/// Multi-partition providers are coalesced into a single partition. This adapts a
/// re-scannable provider back into the one stream the writer pipeline consumes;
/// re-scanning the same provider (e.g. on a write retry) yields a fresh stream.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{Int32Array, RecordBatch};
/// # use arrow_schema::{DataType, Field, Schema};
/// # use datafusion::catalog::TableProvider;
/// # use datafusion::datasource::MemTable;
/// # use futures::TryStreamExt;
/// # use lance_datafusion::exec::provider_to_stream;
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
/// let batch =
///     RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2, 3]))])?;
/// let provider: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);
///
/// // A re-scannable provider yields a fresh stream on each call.
/// let batches: Vec<RecordBatch> = provider_to_stream(provider).await?.try_collect().await?;
/// assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
/// # Ok(())
/// # }
/// ```
pub async fn provider_to_stream(
    provider: Arc<dyn TableProvider>,
) -> Result<SendableRecordBatchStream> {
    let ctx = SessionContext::new();
    let plan = provider.scan(&ctx.state(), None, &[], None).await?;
    let plan: Arc<dyn ExecutionPlan> =
        if plan.properties().output_partitioning().partition_count() > 1 {
            Arc::new(CoalescePartitionsExec::new(plan))
        } else {
            plan
        };
    Ok(plan.execute(0, ctx.task_ctx())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::record_batch;
    use datafusion::execution::{
        memory_pool::{GreedyMemoryPool, MemoryConsumer, PeakRecordingPool},
        runtime_env::RuntimeEnvBuilder,
    };
    use datafusion_common::DataFusionError;

    use datafusion::execution::memory_pool::MemoryLimit;
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion_physical_expr::{EquivalenceProperties, Partitioning};
    use futures::stream;

    #[tokio::test]
    async fn test_structured_analysis_reports_execution_failure() {
        let batch = record_batch!(("x", Int32, [1, 2])).unwrap();
        let source = RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([
                Ok(batch),
                Err(DataFusionError::Execution("source failed".to_owned())),
            ]),
        );
        let report = analyze_plan_report(
            Arc::new(OneShotExec::new(Box::pin(source))),
            LanceExecutionOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(report.outcome, ExecutionOutcome::Failed);
        assert!(report.error.as_ref().unwrap().contains("source failed"));
        assert_eq!(report.summary.spilled_bytes(), None);
        assert_eq!(report.operators[0].name, "OneShotExec");
    }

    #[tokio::test]
    async fn test_structured_analysis_reports_success_and_start_failure() {
        let batch = record_batch!(("x", Int32, [1, 2])).unwrap();
        let plan = Arc::new(OneShotExec::from_batch(batch));
        let report = analyze_plan_report(plan.clone(), LanceExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(report.outcome, ExecutionOutcome::Complete);
        assert_eq!(report.error, None);
        assert_eq!(report.pool_peak_reserved_bytes, Some(0));
        assert!(report.plan.contains("OneShotStream"));
        let failed = analyze_plan_report(plan, LanceExecutionOptions::default())
            .await
            .unwrap();
        assert_eq!(failed.outcome, ExecutionOutcome::Failed);
        assert!(failed.error.unwrap().contains("already been executed"));
    }

    #[test]
    fn test_operation_memory_peaks_are_isolated() {
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(1024),
            target_partition: Some(1),
            ..Default::default()
        };
        let first = new_session_context_with_memory_tracking(&options).unwrap();
        let second = new_session_context_with_memory_tracking(&options).unwrap();
        let first_pool = &first.runtime_env().memory_pool;
        let second_pool = &second.runtime_env().memory_pool;
        let first_reservation = MemoryConsumer::new("first").register(first_pool);
        let second_reservation = MemoryConsumer::new("second").register(second_pool);
        first_reservation.try_grow(512).unwrap();
        second_reservation.try_grow(256).unwrap();
        first_reservation.shrink(512);
        assert_eq!(first_pool.reserved(), 0);
        assert_eq!(
            PeakRecordingPool::from_pool(first_pool.as_ref())
                .unwrap()
                .max_reserved(),
            512
        );
        assert_eq!(
            PeakRecordingPool::from_pool(second_pool.as_ref())
                .unwrap()
                .max_reserved(),
            256
        );
        assert!(matches!(
            first_pool.memory_limit(),
            MemoryLimit::Finite(1024)
        ));
    }

    #[test]
    fn test_session_context_cache() {
        let cache = SessionContextCache::new(2);
        let options = LanceExecutionOptions {
            mem_pool_size: Some(1024),
            target_partition: Some(1),
            ..Default::default()
        };
        let first = cache.get_or_create(&options, 0);
        let reused = cache.get_or_create(&options, 0);
        assert!(Arc::ptr_eq(&first.state_ref(), &reused.state_ref()));

        let other_options = LanceExecutionOptions {
            target_partition: Some(2),
            ..options
        };
        let other = cache.get_or_create(&other_options, 0);
        assert!(!Arc::ptr_eq(&first.state_ref(), &other.state_ref()));
        assert_eq!(other.copied_config().target_partitions(), 2);
    }

    #[test]
    fn test_spilling_executions_have_independent_memory_pools() {
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(150 * 1024 * 1024),
            target_partition: Some(1),
            ..Default::default()
        };
        let contexts: Vec<_> = (0..3).map(|_| get_session_context(&options)).collect();
        let mut reservations = Vec::with_capacity(contexts.len());

        // Each reservation fits its own pool, but any two exceed a shared pool.
        for context in &contexts {
            let task_context = context.task_ctx();
            let pool = task_context.memory_pool();
            let reservation = MemoryConsumer::new("ExternalSorterMerge[0]").register(pool);
            reservation.try_grow(100 * 1024 * 1024).unwrap();
            assert_eq!(pool.reserved(), 100 * 1024 * 1024);
            reservations.push(reservation);
        }

        assert_eq!(reservations.len(), 3);
    }

    fn test_udf(name: &str) -> Arc<datafusion::logical_expr::ScalarUDF> {
        Arc::new(datafusion::logical_expr::create_udf(
            name,
            vec![arrow_schema::DataType::Utf8],
            arrow_schema::DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        ))
    }

    #[test]
    fn test_registered_filter_function_survives_cache_eviction() {
        let cache = SessionContextCache::new(1);
        let options = LanceExecutionOptions::default();
        let previous = cache.get_or_create(&options, filter_function_generation());

        crate::udf::register_filter_function(test_udf("test_filter_udf_echo")).unwrap();
        let generation = filter_function_generation();
        let session = cache.get_or_create(&options, generation);
        assert!(!Arc::ptr_eq(&previous.state_ref(), &session.state_ref()));

        let schema = Arc::new(ArrowSchema::new(vec![arrow_schema::Field::new(
            "s",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        let planner = crate::planner::Planner::new_with_session(schema.clone(), session.clone());
        let expr = planner.parse_expr("test_filter_udf_echo(s)").unwrap();
        let physical = planner.create_physical_expr(&expr).unwrap();
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::StringArray::from(vec!["a", "b"]))],
        )
        .unwrap();
        let result = physical.evaluate(&batch).unwrap().into_array(2).unwrap();
        assert_eq!(result.as_ref(), batch.column(0).as_ref());

        let other_options = LanceExecutionOptions {
            target_partition: Some(1),
            ..options.clone()
        };
        cache.get_or_create(&other_options, generation);
        let recreated = cache.get_or_create(&options, generation);
        assert!(!Arc::ptr_eq(&session.state_ref(), &recreated.state_ref()));
        assert!(
            crate::planner::Planner::new_with_session(schema, recreated)
                .parse_expr("test_filter_udf_echo(s)")
                .is_ok()
        );
    }

    #[test]
    fn test_register_filter_function_rejects_conflicts() {
        crate::udf::register_filter_function(test_udf("test_filter_udf_conflict")).unwrap();

        let err =
            crate::udf::register_filter_function(test_udf("test_filter_udf_conflict")).unwrap_err();
        assert!(err.to_string().contains("already registered"), "{err}");

        let err = crate::udf::register_filter_function(test_udf("json_exists")).unwrap_err();
        assert!(
            err.to_string()
                .contains("conflicts with a built-in function"),
            "{err}"
        );
    }

    #[test]
    fn test_register_filter_function_rejects_alias_collisions() {
        use arrow_array::cast::AsArray;

        let schema = Arc::new(ArrowSchema::new(vec![arrow_schema::Field::new(
            "s",
            arrow_schema::DataType::Utf8,
            false,
        )]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::StringArray::from(vec!["MiXeD"]))],
        )
        .unwrap();
        let evaluate_lower = || {
            let planner = crate::planner::Planner::new(batch.schema());
            let expr = planner.parse_expr("lower(s)").unwrap();
            planner
                .create_physical_expr(&expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(1)
                .unwrap()
                .as_string::<i32>()
                .value(0)
                .to_string()
        };
        assert_eq!(evaluate_lower(), "mixed");

        let echo = datafusion::logical_expr::create_udf(
            "test_filter_udf_alias_echo",
            vec![arrow_schema::DataType::Utf8],
            arrow_schema::DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        )
        .with_aliases(["lower"]);
        let err = crate::udf::register_filter_function(Arc::new(echo)).unwrap_err();
        assert!(
            err.to_string()
                .contains("conflicts with a built-in function"),
            "{err}"
        );
        assert_eq!(evaluate_lower(), "mixed");

        let reserved = datafusion::logical_expr::create_udf(
            "test_filter_udf_reserved",
            vec![arrow_schema::DataType::Utf8],
            arrow_schema::DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        )
        .with_aliases(["test_filter_udf_reserved_alias"]);
        crate::udf::register_filter_function(Arc::new(reserved)).unwrap();

        let colliding_alias = datafusion::logical_expr::create_udf(
            "test_filter_udf_other",
            vec![arrow_schema::DataType::Utf8],
            arrow_schema::DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        )
        .with_aliases(["test_filter_udf_reserved_alias"]);
        let err = crate::udf::register_filter_function(Arc::new(colliding_alias)).unwrap_err();
        assert!(err.to_string().contains("already registered"), "{err}");

        let err = crate::udf::register_filter_function(test_udf("test_filter_udf_reserved_alias"))
            .unwrap_err();
        assert!(err.to_string().contains("already registered"), "{err}");
    }

    #[test]
    fn test_register_filter_function_rejects_reserved_names() {
        for name in [
            crate::planner::IS_VALID_FUNCTION,
            crate::planner::CAST_LIST_F16_FUNCTION,
        ] {
            for variant in [name.to_string(), name.to_ascii_uppercase()] {
                let err = crate::udf::register_filter_function(test_udf(&variant)).unwrap_err();
                assert!(
                    err.to_string()
                        .contains("conflicts with a built-in function"),
                    "{err}"
                );
            }
        }

        let aliased = datafusion::logical_expr::create_udf(
            "test_filter_udf_reserved_name_alias",
            vec![arrow_schema::DataType::Utf8],
            arrow_schema::DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        )
        .with_aliases(["IS_VALID"]);
        let err = crate::udf::register_filter_function(Arc::new(aliased)).unwrap_err();
        assert!(
            err.to_string()
                .contains("conflicts with a built-in function"),
            "{err}"
        );
    }

    #[test]
    fn test_reserved_filter_names_match_planner_behavior() {
        let schema = Arc::new(ArrowSchema::new(vec![
            arrow_schema::Field::new("s", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new(
                "vec",
                arrow_schema::DataType::FixedSizeList(
                    Arc::new(arrow_schema::Field::new(
                        "item",
                        arrow_schema::DataType::Float32,
                        true,
                    )),
                    2,
                ),
                false,
            ),
        ]));
        let planner = crate::planner::Planner::new(schema);

        let expr = planner
            .parse_expr(&format!("{}(s)", crate::planner::IS_VALID_FUNCTION))
            .unwrap();
        assert!(
            matches!(expr, datafusion::logical_expr::Expr::IsNotNull(_)),
            "{expr}"
        );

        let expr = planner
            .parse_expr(&format!("{}(vec)", crate::planner::CAST_LIST_F16_FUNCTION))
            .unwrap();
        assert!(
            matches!(
                expr,
                datafusion::logical_expr::Expr::ScalarFunction(ref call)
                    if call.func.name() == crate::planner::CAST_LIST_F16_FUNCTION
            ),
            "{expr}"
        );
    }

    #[test]
    fn test_session_context_cache_lru_eviction() {
        let cache = SessionContextCache::new(2);
        let lookup = |mem_pool_size| {
            let options = LanceExecutionOptions {
                mem_pool_size: Some(mem_pool_size),
                ..Default::default()
            };
            cache.get_or_create(&options, 0).state_ref()
        };

        let first = lookup(1024);
        let second = lookup(2048);
        lookup(1024);
        let third = lookup(4096);

        // The hit on the first entry makes the second entry the eviction victim.
        assert!(Arc::ptr_eq(&first, &lookup(1024)));
        assert!(Arc::ptr_eq(&third, &lookup(4096)));
        assert!(!Arc::ptr_eq(&second, &lookup(2048)));
    }

    #[test]
    fn resolved_task_context_keeps_execution_state_but_skips_function_maps() {
        let options = LanceExecutionOptions {
            batch_size: Some(17),
            execution_stats_callback: Some(Arc::new(|_: &ExecutionSummaryCounts| {})),
            ..Default::default()
        };
        let session = get_session_context(&options);
        let first = get_task_context_for_resolved_plan(&session, &options).unwrap();
        let second = get_task_context_for_resolved_plan(&session, &options).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(first.session_id(), session.session_id());
        assert_eq!(first.session_config().batch_size(), 17);
        assert_eq!(
            first.session_config().target_partitions(),
            session.copied_config().target_partitions()
        );
        assert!(first.scalar_functions().is_empty());
        assert!(first.higher_order_functions().is_empty());
        assert!(first.aggregate_functions().is_empty());
        assert!(first.window_functions().is_empty());
        assert!(PeakRecordingPool::from_pool(first.memory_pool().as_ref()).is_some());
        assert!(!Arc::ptr_eq(first.memory_pool(), second.memory_pool()));
        let full = get_task_context(&session, &options).unwrap();
        assert!(full.scalar_functions().contains_key("contains_tokens"));
        let invalid = LanceExecutionOptions {
            batch_size: Some(0),
            ..Default::default()
        };
        assert!(get_task_context_for_resolved_plan(&session, &invalid).is_err());
    }

    #[test]
    fn resolved_task_context_preserves_session_extension_identity() {
        // Read budgets can use a session extension to identify one logical query.
        let identity = Arc::new(RequiredExtension);
        let config = SessionConfig::new().with_extension(Arc::clone(&identity));
        let session = SessionContext::new_with_config(config);
        let original_batch_size = session.copied_config().batch_size();

        for batch_size in [None, Some(17)] {
            let options = LanceExecutionOptions {
                batch_size,
                ..Default::default()
            };
            let task = get_task_context_for_resolved_plan(&session, &options).unwrap();
            let inherited = task
                .session_config()
                .get_extension::<RequiredExtension>()
                .unwrap();
            assert!(Arc::ptr_eq(&identity, &inherited));
        }
        assert_eq!(session.copied_config().batch_size(), original_batch_size);
    }

    #[test]
    fn test_task_context_per_execution() {
        let default_options = LanceExecutionOptions::default();
        let session_ctx = get_session_context(&default_options);
        let task_ctx = get_task_context(&session_ctx, &default_options).unwrap();
        let other_task_ctx = get_task_context(&session_ctx, &default_options).unwrap();
        // Lance operators key per-execution state on the task context's identity.
        assert!(!Arc::ptr_eq(&task_ctx, &other_task_ctx));
        assert_eq!(task_ctx.session_id(), session_ctx.session_id());
        assert_eq!(
            task_ctx.session_config().batch_size(),
            session_ctx.copied_config().batch_size()
        );
        assert!(task_ctx.scalar_functions().contains_key("contains_tokens"));
        // Without a stats callback or an active `TRACE_EXECUTION` subscriber,
        // `get_task_context` avoids cloning `RuntimeEnv` / wrapping
        // `PeakRecordingPool`.
        assert_eq!(
            PeakRecordingPool::from_pool(task_ctx.memory_pool().as_ref()).is_some(),
            tracing::enabled!(
                target: lance_core::utils::tracing::TRACE_EXECUTION,
                tracing::Level::INFO
            )
        );
        // When a stats callback is registered, each execution records the peak
        // of its own reservations while still delegating to the session's pool.
        let tracked_options = LanceExecutionOptions {
            execution_stats_callback: Some(Arc::new(|_: &ExecutionSummaryCounts| {})),
            ..default_options
        };
        let tracked_ctx = get_task_context(&session_ctx, &tracked_options).unwrap();
        let other_tracked_ctx = get_task_context(&session_ctx, &tracked_options).unwrap();
        let peak = |task_ctx: &TaskContext| {
            PeakRecordingPool::from_pool(task_ctx.memory_pool().as_ref())
                .unwrap()
                .peak_reserved()
        };
        let reservation = MemoryConsumer::new("execution").register(tracked_ctx.memory_pool());
        reservation.grow(1000);
        let other_reservation =
            MemoryConsumer::new("other execution").register(other_tracked_ctx.memory_pool());
        other_reservation.grow(10);
        assert_eq!(peak(&tracked_ctx), 1000);
        assert_eq!(peak(&other_tracked_ctx), 10);

        let spill_options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(64 * 1024 * 1024),
            target_partition: Some(3),
            batch_size: Some(17),
            execution_stats_callback: Some(Arc::new(|_: &ExecutionSummaryCounts| {})),
            ..Default::default()
        };
        let spill_session_ctx = get_session_context(&spill_options);
        let spill_task_ctx = get_task_context(&spill_session_ctx, &spill_options).unwrap();
        assert_eq!(spill_task_ctx.session_config().batch_size(), 17);
        assert_eq!(spill_task_ctx.session_config().target_partitions(), 3);
        assert!(
            spill_task_ctx
                .scalar_functions()
                .contains_key("contains_tokens")
        );
        // The batch size override applies to this execution only, and the
        // execution still reserves from the session's memory pool.
        assert_ne!(spill_session_ctx.copied_config().batch_size(), 17);
        assert!(matches!(
            spill_task_ctx.memory_pool().memory_limit(),
            MemoryLimit::Finite(limit) if limit == 64 * 1024 * 1024
        ));
        let spill_reservation =
            MemoryConsumer::new("spilling execution").register(spill_task_ctx.memory_pool());
        spill_reservation.grow(1000);
        assert_eq!(spill_session_ctx.runtime_env().memory_pool.reserved(), 1000);
        assert_eq!(peak(&spill_task_ctx), 1000);
    }

    #[tokio::test]
    async fn test_zero_batch_size_is_rejected() {
        let batch = record_batch!(("x", Int32, [1, 2, 3])).unwrap();
        let options = LanceExecutionOptions {
            batch_size: Some(0),
            ..Default::default()
        };

        let plan = Arc::new(OneShotExec::from_batch(batch.clone()));
        let Err(err) = execute_plan(plan, options.clone()) else {
            panic!("execute_plan accepted batch_size 0");
        };
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("batch_size must be greater than 0")
        );

        let plan = Arc::new(OneShotExec::from_batch(batch));
        let err = analyze_plan(plan, options).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("batch_size must be greater than 0")
        );
    }

    /// A marker a node reads from the session-config extensions at execute time.
    #[derive(Debug)]
    struct RequiredExtension;

    /// Execution node that only succeeds when [`RequiredExtension`] is present
    /// on the task context's session config. This mirrors distributed routing
    /// nodes that read a session-config identity extension during `execute`.
    #[derive(Debug)]
    struct NeedsExtensionExec {
        properties: Arc<PlanProperties>,
        /// Set once the node reaches execution with the extension present.
        /// Observed by the test so that dropping context forwarding (which
        /// makes `execute` error before this point) is detectable.
        executed: Arc<std::sync::atomic::AtomicBool>,
    }

    impl NeedsExtensionExec {
        fn new(executed: Arc<std::sync::atomic::AtomicBool>) -> Self {
            let schema = Arc::new(ArrowSchema::empty());
            Self {
                properties: Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(schema),
                    Partitioning::UnknownPartitioning(1),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                )),
                executed,
            }
        }
    }

    impl DisplayAs for NeedsExtensionExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
            write!(f, "NeedsExtensionExec")
        }
    }

    impl ExecutionPlan for NeedsExtensionExec {
        fn name(&self) -> &str {
            "NeedsExtensionExec"
        }
        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }
        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }
        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(
                &Arc<dyn PhysicalExpr>,
            ) -> datafusion_common::Result<TreeNodeRecursion>,
        ) -> datafusion_common::Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }
        fn execute(
            &self,
            _partition: usize,
            context: Arc<TaskContext>,
        ) -> datafusion_common::Result<SendableRecordBatchStream> {
            if context
                .session_config()
                .get_extension::<RequiredExtension>()
                .is_none()
            {
                return Err(DataFusionError::Execution(
                    "missing required session-config extension".to_string(),
                ));
            }
            self.executed
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let schema = self.schema();
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            )))
        }
    }

    #[test]
    fn caller_runtime_is_isolated_from_session_cache() {
        let options = LanceExecutionOptions {
            target_partition: Some(2),
            mem_pool_size: Some(1024 * 1024),
            ..Default::default()
        };
        let cached = get_session_context(&options);
        let runtime_with_limit = |bytes| {
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::new(GreedyMemoryPool::new(bytes)))
                .build_arc()
                .unwrap()
        };
        let first = runtime_with_limit(3000);
        let second = runtime_with_limit(6000);
        for (runtime, reservation) in [(first, 1000), (second, 2000)] {
            let session = new_session_context_with_runtime(&options, runtime.clone());
            assert!(Arc::ptr_eq(&session.runtime_env(), &runtime));
            assert!(!Arc::ptr_eq(&cached.runtime_env(), &runtime));
            let config = session.copied_config();
            assert_eq!(config.target_partitions(), 2);
            assert_eq!(
                config.options().execution.sort_spill_reservation_bytes,
                reservation
            );
        }
    }

    // Analyze must pass the caller's session-config extensions to the plan.
    #[tokio::test]
    async fn test_analyze_plan_uses_provided_task_context() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let executed = Arc::new(AtomicBool::new(false));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(NeedsExtensionExec::new(executed.clone()));

        // The default context lacks the extension, so execution must fail.
        let error = analyze_plan(plan.clone(), LanceExecutionOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Execution { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("missing required session-config extension"),
            "{error}"
        );
        assert!(
            !executed.load(Ordering::SeqCst),
            "node must not execute successfully without the extension"
        );

        // A context carrying the extension executes the node successfully.
        let options = LanceExecutionOptions::default();
        let session_ctx = get_session_context(&options);
        let config = session_ctx
            .task_ctx()
            .session_config()
            .clone()
            .with_extension(Arc::new(RequiredExtension));
        let task_ctx = session_ctx.task_ctx();
        let task_ctx = Arc::new(TaskContext::new(
            task_ctx.task_id(),
            task_ctx.session_id(),
            config,
            task_ctx.scalar_functions().clone(),
            task_ctx.higher_order_functions().clone(),
            task_ctx.aggregate_functions().clone(),
            task_ctx.window_functions().clone(),
            task_ctx.runtime_env(),
        ));
        let report = analyze_plan_with_context(plan, options, Some(task_ctx))
            .await
            .expect("analyze should succeed when the extension is present");
        assert!(report.contains("NeedsExtensionExec"));
        // The node only reaches this flag when the supplied context is actually
        // forwarded to `execute`; dropping the forwarding fails this assertion.
        assert!(
            executed.load(Ordering::SeqCst),
            "supplied context must be forwarded so the node executes"
        );
    }

    #[tokio::test]
    async fn test_analyze_plan_report_reports_rewritten_byte_bounded_sort_metrics() {
        use arrow_array::{RecordBatch, StringArray, UInt64Array};
        use arrow_schema::{DataType, Field, SortOptions};
        use datafusion::physical_expr::{PhysicalExpr, PhysicalSortExpr, expressions::Column};
        use datafusion::physical_plan::projection::ProjectionExec;
        use datafusion::physical_plan::sorts::sort::SortExec;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("value", DataType::Utf8, false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));
        let mut batches = Vec::new();
        for i in (0..6u64).rev() {
            let mut s = format!("rep_{i:02}_");
            s.push_str(&"q".repeat(4 * 1024 * 1024 - s.len()));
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
        let sort: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new([sort_expr].into(), capped));
        // Wrap the rewritten sort in a ProjectionExec parent whose `with_new_children`
        // allocates a fresh ExecutionPlanMetricsSet during the rewrite.
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            ProjectionExec::try_new(
                vec![
                    (
                        Arc::new(Column::new("value", 0)) as Arc<dyn PhysicalExpr>,
                        "value".to_owned(),
                    ),
                    (
                        Arc::new(Column::new("_rowaddr", 1)) as Arc<dyn PhysicalExpr>,
                        "_rowaddr".to_owned(),
                    ),
                ],
                sort,
            )
            .unwrap(),
        );

        let report = analyze_plan_report(
            plan,
            LanceExecutionOptions {
                mem_pool_size: Some(20 * 1024 * 1024),
                use_spilling: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(report.outcome, ExecutionOutcome::Complete);
        assert!(
            report.summary.spill_count().unwrap_or(0) > 0,
            "analyze_plan_report must collect spills from rewritten ByteBoundedSortExec"
        );
        let proj_op = report
            .operators
            .iter()
            .find(|op| op.name == "ProjectionExec")
            .expect("analyze_plan_report operators must include rebuilt ProjectionExec parent");
        let proj_output_rows = proj_op
            .metrics
            .iter()
            .find_map(|m| match (m.name.as_str(), &m.value) {
                ("output_rows", ExecutionMetricValue::Count(n)) => Some(*n),
                _ => None,
            })
            .expect("ProjectionExec operator metrics must record output_rows");
        assert_eq!(proj_output_rows, 6);
        let proj_plan_line = report
            .plan
            .lines()
            .find(|line| line.contains("ProjectionExec"))
            .expect("report.plan must include ProjectionExec parent");
        assert!(
            proj_plan_line.contains(&format!("output_rows={proj_output_rows}")),
            "report.plan ProjectionExec line must match executed output_rows={proj_output_rows}, got:\n{}",
            report.plan
        );
        let sort_op = report
            .operators
            .iter()
            .find(|op| op.name == "ByteBoundedSortExec")
            .expect("analyze_plan_report operators must include rewritten ByteBoundedSortExec");
        let has_intermediate = sort_op.metrics.iter().any(|m| {
            m.name == "intermediate_merge_runs_written"
                && matches!(m.value, ExecutionMetricValue::Count(n) if n > 0)
        });
        assert!(
            has_intermediate,
            "analyze_plan_report must include positive intermediate_merge_runs_written: {:?}",
            sort_op.metrics
        );
        assert!(
            report.plan.contains("ByteBoundedSortExec"),
            "report.plan must name the executed ByteBoundedSortExec, got:\n{}",
            report.plan
        );
        assert!(
            !report.plan.contains("SortExec:"),
            "report.plan must not report an idle SortExec after rewrite, got:\n{}",
            report.plan
        );
        assert!(
            report.plan.contains("intermediate_merge_runs_written="),
            "report.plan must include executed ByteBoundedSortExec metrics, got:\n{}",
            report.plan
        );
    }

    #[test]
    fn test_session_context_cache_concurrent_hits_and_misses() {
        let cache = Arc::new(SessionContextCache::new(4));
        let default_opts = LanceExecutionOptions::default();
        let baseline = cache.get_or_create(&default_opts, 0).state_ref();

        std::thread::scope(|scope| {
            for t in 0..8usize {
                let cache = Arc::clone(&cache);
                let baseline = Arc::clone(&baseline);
                scope.spawn(move || {
                    let opts = LanceExecutionOptions::default();
                    for i in 0..200 {
                        let ctx = cache.get_or_create(&opts, 0);
                        if t < 6 {
                            assert!(Arc::ptr_eq(&ctx.state_ref(), &baseline));
                        } else {
                            let alt = LanceExecutionOptions {
                                target_partition: Some((i % 2) + 1),
                                ..Default::default()
                            };
                            let _ = cache.get_or_create(&alt, 0);
                        }
                    }
                });
            }
        });
    }
}
