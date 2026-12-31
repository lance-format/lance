// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cost-based adaptive probing with stateful mask continuation for filtered
//! [`OrderedIndexScanExec`] queries.
//!
//! When a bounded ordered scan carries a broad secondary B-tree filter, building
//! the full row-address mask up front can read and assemble millions of entries
//! before emitting a single row. Conversely, unconditionally probing a fixed
//! prefix fails on large tables with low relative selectivity, on correlated
//! misses near the sort boundary, and on scattered remote object-store takes.
//!
//! This module replaces static probing with a four-part adaptive strategy:
//!
//! 1. **Directory-only cost and selectivity estimation** across arbitrary
//!    B-tree [`ScalarIndexExpr`] trees (`Query`, `And`, `Or`, `Not`), using
//!    relative selectivity (`covered_rows / total_rows`) rather than absolute
//!    page counts alone.
//! 2. **Storage-aware admission and remote scatter gating** so scattered
//!    cross-fragment random takes on remote object stores abort before issuing
//!    remote `Take` requests.
//! 3. **Progressive exponential probing with online Bayesian early bailout**
//!    that starts with small batches (avoiding over-fetching dense filters) and
//!    bails out early when the observed local pass rate indicates probing will
//!    exceed its budget.
//! 4. **Zero-waste stateful continuation**: on fallback, already-confirmed
//!    matches are retained and the filter mask is published into each segment's
//!    [`LiveRows`] stream via [`AdaptiveControl`] so scanning resumes from the
//!    exact in-page cursor without re-reading earlier B-tree pages.

use std::collections::{HashMap, VecDeque};
use std::ops::Bound;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{
    ExecutionPlan, SendableRecordBatchStream, stream::RecordBatchStreamAdapter,
};
use datafusion::scalar::ScalarValue;
use futures::future::{BoxFuture, try_join_all};
use futures::{FutureExt, TryStreamExt, stream};
use lance_core::{Error, ROW_ADDR, Result, utils::address::RowAddress};
use lance_datafusion::projection::ProjectionPlan;
use lance_datafusion::utils::ExecutionPlanMetricsSetExt;
use lance_derive::async_trait;
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::btree::BTreeIndex;
use lance_index::scalar::expression::{ScalarIndexExpr, ScalarIndexLoader};
use lance_index::scalar::{SargableQuery, ScalarIndex, SearchOptions};
use lance_select::{NullableIndexExprResult, RowAddrMask, RowSetOps};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::super::Planner;
use super::super::utils::IndexMetrics;
use super::OrderedIndexScanExec;
use crate::Dataset;
use crate::dataset::{ProjectionRequest, TakeBuilder};
use crate::index::DatasetIndexInternalExt;
use crate::index::scalar_logical::{LogicalScalarIndex, load_named_scalar_segments};

/// Minimum uncached B-tree filter pages on local storage before probing is
/// considered (~262K rows at the default 4096-row B-tree page size).
const MIN_UNCACHED_PAGES_LOCAL: usize = 64;

/// Minimum uncached B-tree filter pages on remote object stores before probing
/// is considered (8 × `PAGE_PREFETCH_CHUNK_SIZE = 128` sequential prefetch
/// chunks). Because a cold-fragment remote `Take` can incur up to 3 sequential
/// RTTs (footer, column metadata, data page), gating below 1024 uncached pages
/// ensures a miss stays bounded to ~10% of the mask work we tried to avoid.
const MIN_UNCACHED_PAGES_REMOTE: usize = 1024;

/// Maximum speculative probe rows budgeted per uncached B-tree page on local
/// storage. Keeping this small ensures a fallback costs far less than the mask
/// work we attempted to avoid.
const LOCAL_PROBE_ROWS_PER_UNCACHED_PAGE: usize = 2;

/// Hard ceiling on total probed rows on local storage.
const MAX_PROBE_ROWS_LOCAL: usize = 1024;

/// Uncached B-tree pages required per budgeted probe row on remote storage.
const REMOTE_UNCACHED_PAGES_PER_PROBE_ROW: usize = 4;

/// Hard ceiling on total probed rows on remote storage.
const MAX_PROBE_ROWS_REMOTE: usize = 256;

/// Uncached B-tree pages required per distinct remote fragment touched by
/// speculative takes. Aligned with `PAGE_PREFETCH_CHUNK_SIZE = 128` so remote
/// probing only runs when distinct fragment takes stay comparable to the
/// mask's sequential GET count.
const REMOTE_PAGES_PER_FRAG_READ: usize = 128;

/// Bounds on cumulative distinct remote fragments touched during probing.
const MIN_REMOTE_FRAG_READS: usize = 4;
const MAX_REMOTE_FRAG_READS: usize = 16;

/// Minimum follow-up probe batch size and minimum initial batch on remote
/// storage.
const MIN_PROBE_BATCH: usize = 32;

/// Target first probe batch on local storage. Because `TakeBuilder` incurs
/// fixed per-fragment setup and mini-block decode overhead that dominates small
/// row counts, taking up to 256 rows in a single call satisfies both dense and
/// moderately skewed (~5% local) windows in one round-trip while letting a pure
/// miss bail out after a single take.
const LOCAL_INITIAL_PROBE_BATCH: usize = 256;

/// Upper cap on the first probe batch on remote object storage to bound scatter
/// and latency on the initial probe.
const REMOTE_MAX_INITIAL_PROBE_BATCH: usize = 64;

/// Maximum growth multiplier between consecutive probe batches. A 3x cap keeps
/// moderately selective filters (e.g. ~5% local hit rate) to at most 2-3 takes.
const PROBE_BATCH_GROWTH_FACTOR: usize = 3;

/// Shared coordination channel between the adaptive probe driver and each
/// segment's [`LiveRows`] stream.
pub(super) struct AdaptiveControl {
    /// Filter mask published when probing switches to mask-continuation mode.
    pub(super) mask: OnceLock<Arc<RowAddrMask>>,
    /// Per-yield cap on unfiltered live rows while probing so [`LiveRows`] does
    /// not scan entire 4096-row pages or load deletion vectors beyond the active
    /// probe window.
    pub(super) probe_yield_rows: AtomicUsize,
    /// Remaining matching rows needed once `mask` is published. Written with
    /// `Release` before `mask.set(...)` and read with `Acquire` after seeing
    /// `mask.get().is_some()`.
    pub(super) remaining_after_fallback: AtomicUsize,
}

impl AdaptiveControl {
    pub(super) fn new(initial_yield_rows: usize) -> Self {
        Self {
            mask: OnceLock::new(),
            probe_yield_rows: AtomicUsize::new(initial_yield_rows.max(1)),
            remaining_after_fallback: AtomicUsize::new(0),
        }
    }

    /// Publish `mask` and remaining row target so all active [`LiveRows`]
    /// streams transition in place to mask-filtered execution.
    pub(super) fn publish_mask(&self, mask: Arc<RowAddrMask>, remaining: usize) {
        self.remaining_after_fallback
            .store(remaining, Ordering::Release);
        let _ = self.mask.set(mask);
    }
}

type OpenedSegments = Vec<(IndexMetadata, Arc<dyn ScalarIndex>)>;

/// Reuses B-tree segments already opened during directory cost estimation so
/// declined or fallback scans never re-open the same index on cold caches or
/// remote object stores.
pub(super) struct PreloadedIndexLoader<'a> {
    dataset: &'a Dataset,
    opened: HashMap<(String, String), OpenedSegments>,
}

impl<'a> PreloadedIndexLoader<'a> {
    pub(super) fn new(dataset: &'a Dataset) -> Self {
        Self {
            dataset,
            opened: HashMap::new(),
        }
    }

    async fn load_or_open_segments(
        &mut self,
        column: &str,
        index_name: &str,
        metrics: &IndexMetrics,
    ) -> Result<&[(IndexMetadata, Arc<dyn ScalarIndex>)]> {
        let key = (column.to_string(), index_name.to_string());
        if !self.opened.contains_key(&key) {
            let segments = load_named_scalar_segments(self.dataset, column, index_name).await?;
            if segments.is_empty() {
                return Ok(&[]);
            }
            let dataset = self.dataset;
            let loaded = try_join_all(segments.into_iter().map(|segment| async move {
                let index = dataset
                    .open_scalar_index(column, &segment.uuid, metrics)
                    .await?;
                Ok::<_, Error>((segment, index))
            }))
            .await?;
            self.opened.insert(key.clone(), loaded);
        }
        Ok(self.opened.get(&key).map_or(&[], Vec::as_slice))
    }
}

#[async_trait]
impl ScalarIndexLoader for PreloadedIndexLoader<'_> {
    async fn load_index(
        &self,
        column: &str,
        index_name: &str,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if let Some(segments) = self
            .opened
            .get(&(column.to_string(), index_name.to_string()))
        {
            if metrics.records_index_segments() {
                metrics.record_index_segments(
                    &segments
                        .iter()
                        .map(|(meta, _)| meta.uuid.to_string())
                        .collect::<Vec<_>>(),
                );
            }
            return match segments.as_slice() {
                [(_, index)] => Ok(index.clone()),
                _ => Ok(Arc::new(
                    LogicalScalarIndex::try_new(
                        self.dataset,
                        index_name.to_string(),
                        column.to_string(),
                        segments.clone(),
                    )
                    .await?,
                )),
            };
        }
        ScalarIndexLoader::load_index(self.dataset, column, index_name, metrics).await
    }

    async fn row_id_result_to_row_addrs(
        &self,
        result: NullableIndexExprResult,
    ) -> Result<NullableIndexExprResult> {
        ScalarIndexLoader::row_id_result_to_row_addrs(self.dataset, result).await
    }
}

/// Directory-only cost and selectivity estimate for a [`ScalarIndexExpr`].
#[derive(Debug)]
struct FilterEstimate {
    /// Matched B-tree pages not bypassed by a resident query-result cache entry.
    uncached_pages: usize,
    /// Estimated matched B-tree pages not yet resident in the per-page cache
    /// (`BTreePageKey`), representing actual storage I/O avoided by probing.
    uncached_io_pages: usize,
    /// Conservative lower bound on global selectivity in `[0.0, 1.0]`.
    selectivity_lower: f64,
    /// Conservative upper bound on global selectivity in `[0.0, 1.0]`.
    selectivity_upper: f64,
    /// Unique top-level column names referenced by the expression.
    columns: Vec<String>,
}

/// Compiled plan for adaptive probing over a filtered ordered scan.
pub(super) struct AdaptiveFilterPlan {
    predicate: Arc<dyn PhysicalExpr>,
    eval_schema: SchemaRef,
    /// Columns required from the ordered candidate batch vs taken batch, in
    /// `eval_schema` column order.
    column_sources: Vec<EvalColumnSource>,
    /// Pre-built take projection for non-order filter columns plus `_rowaddr`.
    /// `None` when the filter references only the ordering column (zero-take).
    take_projection: Option<Arc<ProjectionPlan>>,
    fetch: usize,
    initial_batch_rows: usize,
    max_probe_rows: usize,
    is_remote_storage: bool,
    max_remote_frag_reads: usize,
}

#[derive(Clone, Debug)]
enum EvalColumnSource {
    /// Reuse column 0 of the ordered index stream directly without a take.
    OrderColumn,
    /// Read the named column from the `TakeBuilder` result batch.
    TakenColumn(String),
}

impl AdaptiveFilterPlan {
    pub(super) fn initial_batch_rows(&self) -> usize {
        self.initial_batch_rows
    }

    /// Estimate whether adaptive probing is cost-effective for `expr` and, if
    /// so, compile the predicate and take projection once for the scan.
    pub(super) async fn try_plan(
        exec: &OrderedIndexScanExec,
        expr: &ScalarIndexExpr,
        fetch: usize,
        loader: &mut PreloadedIndexLoader<'_>,
        metrics: &IndexMetrics,
    ) -> Result<Option<Self>> {
        if fetch == 0
            || !exec.allow_filter_takes
            || exec.cached_filter_mask.get().is_some()
            || exec.dataset.manifest.uses_stable_row_ids()
        {
            return Ok(None);
        }

        let Some(estimate) =
            estimate_filter_expr(&exec.dataset, expr, false, loader, metrics).await?
        else {
            return Ok(None);
        };

        let take_columns: Vec<String> = estimate
            .columns
            .iter()
            .filter(|col| col.as_str() != exec.column)
            .cloned()
            .collect();

        let is_remote_storage =
            !take_columns.is_empty() && exec.dataset.table_state.storage.is_cloud();

        // On cloud object storage, reading warm in-RAM B-tree pages costs zero
        // remote GETs and beats a network round-trip `Take`, so cloud admission
        // and budgets scale from `uncached_io_pages`. On local storage, even
        // warm per-page assembly over hundreds of pages is slower than one
        // local `Take`, so local admission uses ResultCache-aware `uncached_pages`.
        let effective_uncached_pages = if is_remote_storage {
            estimate.uncached_io_pages
        } else {
            estimate.uncached_pages
        };

        let (min_uncached_pages, max_probe_rows, max_remote_frag_reads) = if take_columns.is_empty()
        {
            // Predicate only touches the ordering column, which is already in
            // the index stream. Zero random takes are needed.
            (
                MIN_UNCACHED_PAGES_LOCAL,
                effective_uncached_pages.saturating_mul(16).clamp(256, 4096),
                usize::MAX,
            )
        } else if !is_remote_storage {
            (
                MIN_UNCACHED_PAGES_LOCAL,
                effective_uncached_pages
                    .saturating_mul(LOCAL_PROBE_ROWS_PER_UNCACHED_PAGE)
                    .min(MAX_PROBE_ROWS_LOCAL),
                usize::MAX,
            )
        } else {
            (
                MIN_UNCACHED_PAGES_REMOTE,
                (effective_uncached_pages / REMOTE_UNCACHED_PAGES_PER_PROBE_ROW)
                    .min(MAX_PROBE_ROWS_REMOTE),
                (effective_uncached_pages / REMOTE_PAGES_PER_FRAG_READ)
                    .clamp(MIN_REMOTE_FRAG_READS, MAX_REMOTE_FRAG_READS),
            )
        };

        if effective_uncached_pages < min_uncached_pages || estimate.selectivity_lower <= 0.0 {
            return Ok(None);
        }

        // Require at least 2x headroom between expected probe rows (under the
        // global selectivity lower bound) and the probe budget. This prevents
        // scale-blind probing when an absolute page count represents a tiny
        // selectivity on a very large table.
        let expected_rows = (fetch as f64 / estimate.selectivity_lower).ceil() as usize;
        let budget_half = max_probe_rows / 2;
        if expected_rows > budget_half || fetch > budget_half {
            return Ok(None);
        }

        // On cloud object storage with an active index cache, apply 2-hit
        // ski-rental admission when the filter's pages comfortably fit in RAM:
        // the first query probes for immediate O(1) speedup, and a repeated
        // identical filter warms the in-memory page cache once so subsequent
        // queries run with zero extra remote `Take` RTTs.
        if is_remote_storage
            && should_warm_remote_cache_for_expr(expr, false, loader, effective_uncached_pages)
        {
            return Ok(None);
        }

        let raw_initial = (fetch as f64 * 1.5 / estimate.selectivity_lower).ceil() as usize;
        let initial_batch_rows = if is_remote_storage || take_columns.is_empty() {
            let cap = REMOTE_MAX_INITIAL_PROBE_BATCH
                .min(max_probe_rows)
                .max(MIN_PROBE_BATCH.min(max_probe_rows));
            raw_initial
                .next_multiple_of(16)
                .clamp(MIN_PROBE_BATCH.min(max_probe_rows), cap)
        } else {
            let local_target = LOCAL_INITIAL_PROBE_BATCH.min(max_probe_rows);
            raw_initial
                .next_multiple_of(32)
                .clamp(local_target, LOCAL_INITIAL_PROBE_BATCH.min(max_probe_rows))
        };

        let dataset_schema = exec.dataset.schema();
        let order_field = exec.schema().field(0).as_ref().clone();
        let mut eval_fields = Vec::with_capacity(estimate.columns.len());
        let mut column_sources = Vec::with_capacity(estimate.columns.len());
        for col in &estimate.columns {
            if col == &exec.column {
                eval_fields.push(order_field.clone().with_nullable(true));
                column_sources.push(EvalColumnSource::OrderColumn);
            } else {
                let Some(field) = dataset_schema.fields.iter().find(|f| &f.name == col) else {
                    return Ok(None);
                };
                eval_fields.push(Field::new(col, field.data_type(), true));
                column_sources.push(EvalColumnSource::TakenColumn(col.clone()));
            }
        }
        let eval_schema = Arc::new(Schema::new(eval_fields));

        let planner = Planner::new(eval_schema.clone());
        let Ok(optimized) = planner.optimize_expr(expr.to_expr()) else {
            return Ok(None);
        };
        let Ok(predicate) = planner.create_physical_expr(&optimized) else {
            return Ok(None);
        };

        let take_projection = if take_columns.is_empty() {
            None
        } else {
            let mut proj_cols: Vec<&str> = Vec::with_capacity(take_columns.len() + 1);
            proj_cols.extend(take_columns.iter().map(String::as_str));
            proj_cols.push(ROW_ADDR);
            let schema = dataset_schema.project_preserve_system_columns(&proj_cols)?;
            let plan = ProjectionRequest::from_schema(schema)
                .into_projection_plan(exec.dataset.clone())?;
            Some(Arc::new(plan))
        };

        Ok(Some(Self {
            predicate,
            eval_schema,
            column_sources,
            take_projection,
            fetch,
            initial_batch_rows,
            max_probe_rows,
            is_remote_storage,
            max_remote_frag_reads,
        }))
    }

    fn evaluate_candidates(
        &self,
        candidates: &RecordBatch,
        taken: Option<&RecordBatch>,
        max_select: usize,
    ) -> Result<Option<UInt32Array>> {
        if let Some(taken) = taken
            && taken.column_by_name(ROW_ADDR) != candidates.column_by_name(ROW_ADDR)
        {
            return Ok(None);
        }
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.column_sources.len());
        for source in &self.column_sources {
            match source {
                EvalColumnSource::OrderColumn => columns.push(candidates.column(0).clone()),
                EvalColumnSource::TakenColumn(name) => {
                    let taken = taken
                        .ok_or_else(|| Error::internal("adaptive filter expected taken columns"))?;
                    let col = taken.column_by_name(name).ok_or_else(|| {
                        Error::internal(format!(
                            "adaptive filter taken batch missing column '{name}'"
                        ))
                    })?;
                    columns.push(col.clone());
                }
            }
        }
        let eval_batch = RecordBatch::try_new(self.eval_schema.clone(), columns)?;
        let evaluated = self
            .predicate
            .evaluate(&eval_batch)?
            .into_array(eval_batch.num_rows())?;
        let mask = evaluated.as_boolean_opt().ok_or_else(|| {
            Error::internal(format!(
                "adaptive filter predicate returned non-boolean type {}",
                evaluated.data_type()
            ))
        })?;
        let mut selected = Vec::with_capacity(max_select.min(mask.len()));
        for i in 0..mask.len() {
            if mask.is_valid(i) && mask.value(i) {
                selected.push(i as u32);
                if selected.len() == max_select {
                    break;
                }
            }
        }
        Ok(Some(UInt32Array::from(selected)))
    }
}

/// Cursor over the merged indexed stream that supports exact-size pulls and
/// lossless pushback when remote scatter gating aborts a batch before `Take`.
struct CandidateCursor {
    stream: SendableRecordBatchStream,
    buffered: VecDeque<RecordBatch>,
    upstream_exhausted: bool,
}

impl CandidateCursor {
    fn new(stream: SendableRecordBatchStream) -> Self {
        Self {
            stream,
            buffered: VecDeque::new(),
            upstream_exhausted: false,
        }
    }

    fn is_exhausted(&self) -> bool {
        self.upstream_exhausted && self.buffered.is_empty()
    }

    fn prepend(&mut self, batch: RecordBatch) {
        if batch.num_rows() > 0 {
            self.buffered.push_front(batch);
        }
    }

    async fn take_rows(&mut self, max_rows: usize, schema: &SchemaRef) -> Result<RecordBatch> {
        if max_rows == 0 {
            return Ok(RecordBatch::new_empty(schema.clone()));
        }
        let mut pieces = Vec::new();
        let mut collected = 0;
        while collected < max_rows {
            let next = if let Some(batch) = self.buffered.pop_front() {
                batch
            } else if self.upstream_exhausted {
                break;
            } else {
                match self.stream.try_next().await? {
                    Some(batch) => batch,
                    None => {
                        self.upstream_exhausted = true;
                        break;
                    }
                }
            };
            if next.num_rows() == 0 {
                continue;
            }
            let need = max_rows - collected;
            if next.num_rows() <= need {
                collected += next.num_rows();
                pieces.push(next);
            } else {
                pieces.push(next.slice(0, need));
                self.buffered
                    .push_front(next.slice(need, next.num_rows() - need));
                collected += need;
            }
        }
        match pieces.len() {
            0 => Ok(RecordBatch::new_empty(schema.clone())),
            1 => Ok(pieces.pop().expect("len checked")),
            _ => Ok(concat_batches(schema, &pieces)?),
        }
    }
}

/// Execute the indexed portion of [`OrderedIndexScanExec`] with adaptive
/// progressive probing and zero-waste stateful continuation on fallback.
pub(super) async fn execute_adaptive_indexed_stream(
    exec: &OrderedIndexScanExec,
    partition: usize,
    context: Arc<TaskContext>,
    expr: &ScalarIndexExpr,
    plan: AdaptiveFilterPlan,
    loader: &PreloadedIndexLoader<'_>,
    index_metrics: &IndexMetrics,
) -> Result<SendableRecordBatchStream> {
    let fetch = plan.fetch;
    let schema = exec.schema();
    let control = Arc::new(AdaptiveControl::new(plan.initial_batch_rows()));
    let indexed_stream = exec
        .ordered_indexed_stream(
            partition,
            context.clone(),
            None,
            Some(control.clone()),
            plan.initial_batch_rows(),
        )
        .await?;

    let prefix_rows_metric = exec.metrics.new_count("prefix_rows", partition);
    let prefix_batches_metric = exec.metrics.new_count("prefix_batches", partition);
    let prefix_take_time = exec.metrics.new_time("prefix_take_time", partition);

    let mut cursor = CandidateCursor::new(indexed_stream);
    let mut confirmed: Vec<RecordBatch> = Vec::new();
    let mut matched_rows = 0_usize;
    let mut probed_rows = 0_usize;
    let mut remote_frag_reads = 0_usize;
    let mut batch_size = plan.initial_batch_rows;
    let mut need_full_restart = false;

    while matched_rows < fetch && !cursor.is_exhausted() {
        control
            .probe_yield_rows
            .store(batch_size, Ordering::Relaxed);
        let candidates = cursor.take_rows(batch_size, &schema).await?;
        let n = candidates.num_rows();
        if n == 0 {
            break;
        }

        if plan.is_remote_storage {
            let distinct_frags = count_distinct_fragments(&candidates)?;
            if remote_frag_reads.saturating_add(distinct_frags) > plan.max_remote_frag_reads {
                // Abort before issuing scattered remote takes and hand these
                // already-pulled candidates straight to mask continuation.
                cursor.prepend(candidates);
                break;
            }
            remote_frag_reads = remote_frag_reads.saturating_add(distinct_frags);
        }

        prefix_rows_metric.add(n);
        let taken = if let Some(projection) = &plan.take_projection {
            prefix_batches_metric.add(1);
            let addresses = candidates
                .column_by_name(ROW_ADDR)
                .and_then(|a| a.as_primitive_opt::<UInt64Type>())
                .ok_or_else(|| Error::internal("ordered prefix missing row addresses"))?;
            let timer = prefix_take_time.timer();
            let batch = TakeBuilder::try_new_from_addresses(
                exec.dataset.clone(),
                addresses.values().to_vec(),
                projection.clone(),
            )?
            // LiveRows has already excluded deletions on this pinned snapshot.
            .with_ignore_deletions(true)
            .execute()
            .await?;
            drop(timer);
            Some(batch)
        } else {
            None
        };

        let Some(selected) =
            plan.evaluate_candidates(&candidates, taken.as_ref(), fetch - matched_rows)?
        else {
            need_full_restart = true;
            break;
        };

        let batch_matches = selected.len();
        if batch_matches > 0 {
            matched_rows += batch_matches;
            confirmed.push(take_record_batch(&candidates, &selected)?);
        }
        probed_rows += n;

        if matched_rows >= fetch || cursor.is_exhausted() {
            break;
        }

        let remaining_needed = fetch - matched_rows;
        let remaining_budget = plan.max_probe_rows.saturating_sub(probed_rows);
        if remaining_budget == 0 {
            break;
        }

        // Online Laplace-smoothed local hit rate. Taking the minimum with the
        // latest batch's rate once a batch reaches 64+ rows detects regime
        // changes (e.g., a few top matches followed by a long dead zone)
        // instead of letting early hits mask consecutive empty batches.
        let cumulative_rate = (matched_rows as f64 + 1.0) / (probed_rows as f64 + 2.0);
        let local_rate = if n >= MIN_PROBE_BATCH * 2 {
            let batch_rate = (batch_matches as f64 + 1.0) / (n as f64 + 2.0);
            cumulative_rate.min(batch_rate)
        } else {
            cumulative_rate
        };
        let est_remaining = (remaining_needed as f64 / local_rate).ceil() as usize;
        if est_remaining > remaining_budget {
            break;
        }

        let target =
            ((remaining_needed as f64 * 1.25 / local_rate).ceil() as usize).max(MIN_PROBE_BATCH);
        batch_size = target
            .min(batch_size.saturating_mul(PROBE_BATCH_GROWTH_FACTOR))
            .min(remaining_budget);
    }

    if need_full_restart {
        exec.metrics.new_count("prefix_fallbacks", partition).add(1);
        let mask = exec
            .resolve_filter_mask(partition, expr, loader, index_metrics)
            .await?;
        return exec.masked_indexed_stream(partition, context, mask).await;
    }

    if matched_rows >= fetch || cursor.is_exhausted() {
        exec.metrics.new_count("prefix_hits", partition).add(1);
        return Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(confirmed.into_iter().map(Ok)),
        )));
    }

    // Cost/budget/scatter bailout: resolve the exact mask once, publish it to
    // all active LiveRows streams, emit confirmed prefix matches, and continue
    // streaming from the exact cursor position without re-scanning earlier rows.
    exec.metrics.new_count("prefix_fallbacks", partition).add(1);
    let mask = exec
        .resolve_filter_mask(partition, expr, loader, index_metrics)
        .await?;
    let remaining_needed = fetch - matched_rows;
    control.publish_mask(mask.clone(), remaining_needed);

    let continuation = mask_continuation_stream(
        schema.clone(),
        VecDeque::from(confirmed),
        cursor,
        mask,
        remaining_needed,
    );
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        continuation,
    )))
}

struct MaskContinuationState {
    confirmed: VecDeque<RecordBatch>,
    cursor: CandidateCursor,
    mask: Arc<RowAddrMask>,
    remaining: usize,
}

fn mask_continuation_stream(
    _schema: SchemaRef,
    confirmed: VecDeque<RecordBatch>,
    cursor: CandidateCursor,
    mask: Arc<RowAddrMask>,
    remaining: usize,
) -> impl futures::Stream<Item = datafusion::error::Result<RecordBatch>> + Send {
    let mask_is_empty = mask.allow_list().is_some_and(|rows| rows.is_empty());
    let state = MaskContinuationState {
        confirmed,
        cursor,
        mask,
        remaining: if mask_is_empty { 0 } else { remaining },
    };
    stream::try_unfold(state, |mut state| async move {
        if let Some(batch) = state.confirmed.pop_front() {
            return Ok(Some((batch, state)));
        }
        while state.remaining > 0 {
            let batch = if let Some(buffered) = state.cursor.buffered.pop_front() {
                buffered
            } else if state.cursor.upstream_exhausted {
                break;
            } else {
                match state.cursor.stream.try_next().await? {
                    Some(batch) => batch,
                    None => break,
                }
            };
            if batch.num_rows() == 0 {
                continue;
            }
            let filtered = filter_batch_by_mask(&batch, &state.mask, state.remaining)?;
            if filtered.num_rows() > 0 {
                state.remaining = state.remaining.saturating_sub(filtered.num_rows());
                return Ok(Some((filtered, state)));
            }
        }
        Ok(None)
    })
}

fn filter_batch_by_mask(
    batch: &RecordBatch,
    mask: &RowAddrMask,
    max_rows: usize,
) -> datafusion::error::Result<RecordBatch> {
    let addrs = batch
        .column_by_name(ROW_ADDR)
        .and_then(|a| a.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| DataFusionError::Internal("ordered stream missing row addresses".into()))?;
    let values = addrs.values();
    let mut selected = Vec::with_capacity(max_rows.min(values.len()));
    for (idx, &addr) in values.iter().enumerate() {
        if mask.selected(addr) {
            selected.push(idx as u32);
            if selected.len() == max_rows {
                break;
            }
        }
    }
    if selected.is_empty() {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    if selected.len() == batch.num_rows() {
        return Ok(batch.clone());
    }
    Ok(take_record_batch(batch, &UInt32Array::from(selected))?)
}

fn count_distinct_fragments(batch: &RecordBatch) -> Result<usize> {
    let addrs = batch
        .column_by_name(ROW_ADDR)
        .and_then(|a| a.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::internal("ordered prefix missing row addresses"))?;
    let frags: RoaringBitmap = addrs
        .values()
        .iter()
        .map(|&addr| RowAddress::from(addr).fragment_id())
        .collect();
    Ok(frags.len() as usize)
}

fn estimate_filter_expr<'a>(
    dataset: &'a Dataset,
    expr: &'a ScalarIndexExpr,
    track_nulls: bool,
    loader: &'a mut PreloadedIndexLoader<'_>,
    metrics: &'a IndexMetrics,
) -> BoxFuture<'a, Result<Option<FilterEstimate>>> {
    async move {
        match expr {
            ScalarIndexExpr::Query(search) => {
                if search.needs_recheck || !search.index_type.eq_ignore_ascii_case("btree") {
                    return Ok(None);
                }
                let Some(query) = search.query.as_any().downcast_ref::<SargableQuery>() else {
                    return Ok(None);
                };
                if !is_evaluable_sargable_query(query) {
                    return Ok(None);
                }
                let Some(field) = dataset
                    .schema()
                    .fields
                    .iter()
                    .find(|f| f.name == search.column)
                else {
                    return Ok(None);
                };
                if !is_supported_filter_field(field) {
                    return Ok(None);
                }

                let segments = loader
                    .load_or_open_segments(&search.column, &search.index_name, metrics)
                    .await?;
                if segments.is_empty() {
                    return Ok(None);
                }
                let options = SearchOptions::default().with_track_nulls(track_nulls);
                let costs = try_join_all(segments.iter().map(|(_, index)| async move {
                    let Some(btree) = index.as_any().downcast_ref::<BTreeIndex>() else {
                        return Ok::<_, Error>(None);
                    };
                    match btree.estimate_filter_cost(query, options).await {
                        Ok(cost) => Ok(Some(cost)),
                        Err(_) => Ok(None),
                    }
                }))
                .await?;

                let mut total_rows = 0_u64;
                let mut covered_rows = 0_u64;
                let mut matched_rows = 0_u64;
                let mut uncached_pages = 0_usize;
                let mut uncached_io_pages = 0_usize;
                for maybe_cost in costs {
                    let Some(cost) = maybe_cost else {
                        return Ok(None);
                    };
                    total_rows = total_rows
                        .saturating_add((cost.total_pages as u64).saturating_mul(cost.page_rows));
                    covered_rows = covered_rows
                        .saturating_add((cost.covered_pages as u64).saturating_mul(cost.page_rows));
                    matched_rows = matched_rows
                        .saturating_add((cost.matched_pages as u64).saturating_mul(cost.page_rows));
                    uncached_pages = uncached_pages.saturating_add(cost.uncached_pages);
                    uncached_io_pages = uncached_io_pages.saturating_add(cost.uncached_io_pages);
                }
                if total_rows == 0 {
                    return Ok(None);
                }
                let selectivity_lower = (covered_rows as f64 / total_rows as f64).clamp(0.0, 1.0);
                let selectivity_upper = (matched_rows as f64 / total_rows as f64).clamp(0.0, 1.0);
                Ok(Some(FilterEstimate {
                    uncached_pages,
                    uncached_io_pages,
                    selectivity_lower,
                    selectivity_upper,
                    columns: vec![search.column.clone()],
                }))
            }
            ScalarIndexExpr::And(lhs, rhs) => {
                let (Some(left), Some(right)) = (
                    estimate_filter_expr(dataset, lhs, track_nulls, loader, metrics).await?,
                    estimate_filter_expr(dataset, rhs, track_nulls, loader, metrics).await?,
                ) else {
                    return Ok(None);
                };
                let mut columns = left.columns;
                for col in right.columns {
                    if !columns.contains(&col) {
                        columns.push(col);
                    }
                }
                Ok(Some(FilterEstimate {
                    uncached_pages: left.uncached_pages.saturating_add(right.uncached_pages),
                    uncached_io_pages: left
                        .uncached_io_pages
                        .saturating_add(right.uncached_io_pages),
                    selectivity_lower: (left.selectivity_lower * right.selectivity_lower)
                        .clamp(0.0, 1.0),
                    selectivity_upper: left
                        .selectivity_upper
                        .min(right.selectivity_upper)
                        .clamp(0.0, 1.0),
                    columns,
                }))
            }
            ScalarIndexExpr::Or(lhs, rhs) => {
                let (Some(left), Some(right)) = (
                    estimate_filter_expr(dataset, lhs, track_nulls, loader, metrics).await?,
                    estimate_filter_expr(dataset, rhs, track_nulls, loader, metrics).await?,
                ) else {
                    return Ok(None);
                };
                let mut columns = left.columns;
                for col in right.columns {
                    if !columns.contains(&col) {
                        columns.push(col);
                    }
                }
                Ok(Some(FilterEstimate {
                    uncached_pages: left.uncached_pages.saturating_add(right.uncached_pages),
                    uncached_io_pages: left
                        .uncached_io_pages
                        .saturating_add(right.uncached_io_pages),
                    selectivity_lower: left
                        .selectivity_lower
                        .max(right.selectivity_lower)
                        .clamp(0.0, 1.0),
                    selectivity_upper: (left.selectivity_upper + right.selectivity_upper)
                        .clamp(0.0, 1.0),
                    columns,
                }))
            }
            ScalarIndexExpr::Not(inner) => {
                // Under SQL 3VL, NOT evaluates NULL to UNKNOWN (dropped by WHERE),
                // so pages that may contain TRUE or NULL under `inner` must be
                // excluded from the lower bound of `NOT(inner)`.
                let Some(inner) =
                    estimate_filter_expr(dataset, inner, true, loader, metrics).await?
                else {
                    return Ok(None);
                };
                Ok(Some(FilterEstimate {
                    uncached_pages: inner.uncached_pages,
                    uncached_io_pages: inner.uncached_io_pages,
                    selectivity_lower: (1.0 - inner.selectivity_upper).clamp(0.0, 1.0),
                    selectivity_upper: (1.0 - inner.selectivity_lower).clamp(0.0, 1.0),
                    columns: inner.columns,
                }))
            }
        }
    }
    .boxed()
}

fn should_warm_remote_cache_for_expr(
    expr: &ScalarIndexExpr,
    track_nulls: bool,
    loader: &PreloadedIndexLoader<'_>,
    total_uncached_pages: usize,
) -> bool {
    match expr {
        ScalarIndexExpr::Query(search) => {
            let Some(query) = search.query.as_any().downcast_ref::<SargableQuery>() else {
                return false;
            };
            let Some(segments) = loader
                .opened
                .get(&(search.column.clone(), search.index_name.clone()))
            else {
                return false;
            };
            if segments.is_empty() {
                return false;
            }
            let options = SearchOptions::default().with_track_nulls(track_nulls);
            let mut all_repeat = true;
            for (_, index) in segments {
                let Some(btree) = index.as_any().downcast_ref::<BTreeIndex>() else {
                    return false;
                };
                if !btree.should_warm_remote_page_cache(query, options, total_uncached_pages) {
                    all_repeat = false;
                }
            }
            all_repeat
        }
        ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
            let left =
                should_warm_remote_cache_for_expr(lhs, track_nulls, loader, total_uncached_pages);
            let right =
                should_warm_remote_cache_for_expr(rhs, track_nulls, loader, total_uncached_pages);
            left && right
        }
        ScalarIndexExpr::Not(inner) => {
            should_warm_remote_cache_for_expr(inner, true, loader, total_uncached_pages)
        }
    }
}

fn is_supported_filter_field(field: &lance_core::datatypes::Field) -> bool {
    if field.metadata.contains_key("ARROW:extension:name") {
        return false;
    }
    matches!(
        field.data_type(),
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
    )
}

fn scalar_is_nan(value: &ScalarValue) -> bool {
    match value {
        ScalarValue::Float16(Some(v)) => v.is_nan(),
        ScalarValue::Float32(Some(v)) => v.is_nan(),
        ScalarValue::Float64(Some(v)) => v.is_nan(),
        _ => false,
    }
}

fn bound_is_nan(bound: &Bound<ScalarValue>) -> bool {
    matches!(bound, Bound::Included(v) | Bound::Excluded(v) if scalar_is_nan(v))
}

fn is_evaluable_sargable_query(query: &SargableQuery) -> bool {
    match query {
        SargableQuery::FullTextSearch(_) => false,
        SargableQuery::Equals(v) => !scalar_is_nan(v),
        SargableQuery::Range(start, end) => !bound_is_nan(start) && !bound_is_nan(end),
        SargableQuery::IsIn(values) => match values.data_type() {
            DataType::Float16 => !values
                .as_primitive::<arrow_array::types::Float16Type>()
                .iter()
                .flatten()
                .any(|v| v.is_nan()),
            DataType::Float32 => !values
                .as_primitive::<arrow_array::types::Float32Type>()
                .iter()
                .flatten()
                .any(|v| v.is_nan()),
            DataType::Float64 => !values
                .as_primitive::<arrow_array::types::Float64Type>()
                .iter()
                .flatten()
                .any(|v| v.is_nan()),
            _ => true,
        },
        SargableQuery::IsNull() | SargableQuery::LikePrefix(_) => true,
    }
}
