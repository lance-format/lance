// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded per-source search across primary-key updates.

use std::{fmt, sync::Arc};

use arrow_array::{Array, Float32Array, UInt32Array};
use arrow_row::{RowConverter, SortField};
use arrow_schema::SortOptions;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::{TaskContext, memory_pool::MemoryConsumer};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    ExecutionPlanMetricsSet, MetricBuilder, MetricValue, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchReceiverStream;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
    execute_stream,
};
use datafusion::prelude::Expr;
use futures::TryStreamExt;
use lance_core::{Error, Result};
use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC, REQUESTS_METRIC};
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::{DOC_INDEX_COL, SCORE_COL};

use super::super::block_list::GenMembership;
use super::super::exec::filter_blocked_keys;
use super::super::generation_read::GenerationRead;
use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;
use crate::dataset::scanner::Scanner;

pub(super) enum SourceScanner {
    Dataset(Box<Scanner>),
    MemTable(Box<MemTableScanner>),
}

/// The dataset version or memtable prefix, projection and filters stay fixed
/// across candidate budgets. A transient memtable index is also reused.
pub(super) struct SourceSearch {
    pub(super) scanner: SourceScanner,
    pub(super) query: FullTextSearchQuery,
    pub(super) reconciliation: Option<(GenerationRead, Option<Expr>)>,
}

impl SourceSearch {
    pub(super) async fn plan(&self, budget: Option<usize>) -> Result<Arc<dyn ExecutionPlan>> {
        let limit = budget.map(i64::try_from).transpose().map_err(|_| {
            Error::invalid_input(format!("FTS candidate limit {budget:?} exceeds i64::MAX"))
        })?;
        let query = self.query.clone().limit(limit);
        let plan = match &self.scanner {
            SourceScanner::Dataset(scanner) => {
                let mut scanner = scanner.as_ref().clone();
                scanner.full_text_search(query)?;
                Box::pin(scanner.create_plan()).await?
            }
            SourceScanner::MemTable(scanner) => {
                let mut scanner = scanner.as_ref().clone();
                scanner.full_text_search(query)?;
                Box::pin(scanner.create_plan()).await?
            }
        };
        match &self.reconciliation {
            Some((generation, above)) => generation.reconcile_above(plan, above),
            None => Ok(plan),
        }
    }
}

fn round_is_tie_complete(
    live_scores: &mut [f32],
    k: usize,
    seen: usize,
    budget: usize,
    min_seen_score: f32,
) -> bool {
    if seen < budget {
        return true;
    }
    if live_scores.len() < k {
        return false;
    }
    let (_, kth, _) = live_scores.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    kth.total_cmp(&min_seen_score) == std::cmp::Ordering::Greater
}

fn next_retry_budget(current: usize, k: usize, live: usize) -> Option<usize> {
    if live >= k || current >= i64::MAX as usize {
        // Enough live rows, but a score tie straddles k: switch directly to the
        // streaming unbounded fallback rather than buffering wider payloads.
        None
    } else {
        Some(current.saturating_mul(2).min(i64::MAX as usize))
    }
}

fn extract_batch_scores(batch: &arrow_array::RecordBatch) -> DFResult<Vec<f32>> {
    let col = batch.column_by_name(SCORE_COL).ok_or_else(|| {
        DataFusionError::Internal(format!("{SCORE_COL} missing from FTS source batch"))
    })?;
    let scores = col.as_any().downcast_ref::<Float32Array>().ok_or_else(|| {
        DataFusionError::Internal(format!(
            "expected Float32Array for {SCORE_COL}, got {:?}",
            col.data_type()
        ))
    })?;
    let mut out = Vec::with_capacity(scores.len());
    for i in 0..scores.len() {
        out.push(if scores.is_null(i) {
            f32::NEG_INFINITY
        } else {
            scores.value(i)
        });
    }
    Ok(out)
}

type PkBlockFilter = (Arc<[String]>, Arc<[GenMembership]>);

/// Keep only the top-`k` rows of `batch` under the merged FTS order
/// `(_score DESC, pk_columns ASC, _doc_index ASC)` so downstream `SortExec`
/// never retains an oversized uncompacted batch during an unbounded fallback.
fn top_k_batch(
    batch: arrow_array::RecordBatch,
    pk_columns: &[String],
    k: usize,
) -> DFResult<arrow_array::RecordBatch> {
    if batch.num_rows() <= k {
        return Ok(batch);
    }
    let schema = batch.schema();
    let score_idx = schema.index_of(SCORE_COL).map_err(|_| {
        DataFusionError::Internal(format!("{SCORE_COL} missing from FTS source batch"))
    })?;
    let mut sort_fields = vec![SortField::new_with_options(
        schema.field(score_idx).data_type().clone(),
        SortOptions {
            descending: true,
            nulls_first: false,
        },
    )];
    let mut key_arrays = vec![batch.column(score_idx).clone()];
    let asc = SortOptions {
        descending: false,
        nulls_first: false,
    };
    for pk in pk_columns {
        if let Ok(idx) = schema.index_of(pk) {
            sort_fields.push(SortField::new_with_options(
                schema.field(idx).data_type().clone(),
                asc,
            ));
            key_arrays.push(batch.column(idx).clone());
        }
    }
    if let Ok(idx) = schema.index_of(DOC_INDEX_COL) {
        sort_fields.push(SortField::new_with_options(
            schema.field(idx).data_type().clone(),
            asc,
        ));
        key_arrays.push(batch.column(idx).clone());
    }
    let converter = RowConverter::new(sort_fields)?;
    let rows = converter.convert_columns(&key_arrays)?;
    let mut indices: Vec<u32> = (0..batch.num_rows() as u32).collect();
    indices.select_nth_unstable_by(k - 1, |&a, &b| {
        rows.row(a as usize).cmp(&rows.row(b as usize))
    });
    indices.truncate(k);
    let indices = UInt32Array::from(indices);
    Ok(arrow::compute::take_record_batch(&batch, &indices)?)
}

#[allow(clippy::too_many_arguments)]
fn execute_refill_stream(
    name: &'static str,
    schema: arrow_schema::SchemaRef,
    first: Arc<dyn ExecutionPlan>,
    search: Arc<SourceSearch>,
    k: usize,
    initial_budget: usize,
    sort_pk_columns: Arc<[String]>,
    pk_filter: Option<PkBlockFilter>,
    metrics: ExecutionPlanMetricsSet,
    partition: usize,
    ctx: Arc<TaskContext>,
) -> DFResult<SendableRecordBatchStream> {
    let mut result = RecordBatchReceiverStream::builder(schema, 1);
    let tx = result.tx();
    let mut plan = first;
    let candidates = MetricBuilder::new(&metrics).counter("candidates_read", partition);
    let reservation = MemoryConsumer::new(name).register(ctx.memory_pool());
    result.spawn(async move {
        let mut budget = Some(initial_budget);
        loop {
            let mut stream = execute_stream(plan.clone(), ctx.clone())?;
            let mut seen = 0usize;
            let mut min_seen_score = f32::INFINITY;
            let mut live_scores = Vec::new();
            let mut pending = Vec::new();
            while let Some(batch) = stream.try_next().await? {
                if batch.num_rows() == 0 {
                    continue;
                }
                seen += batch.num_rows();
                candidates.add(batch.num_rows());
                if budget.is_none() {
                    // The unbounded fallback always completes: stream directly
                    // to downstream top-k sort without retaining payloads here.
                    let batch = match &pk_filter {
                        Some((pk_columns, blocked)) => {
                            let batch = filter_blocked_keys(batch, pk_columns, blocked).await?;
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            batch
                        }
                        None => batch,
                    };
                    let batch = top_k_batch(batch, &sort_pk_columns, k)?;
                    if tx.send(Ok(batch)).await.is_err() {
                        return Ok(());
                    }
                    continue;
                }
                let batch_scores = extract_batch_scores(&batch)?;
                for &score in &batch_scores {
                    if score.total_cmp(&min_seen_score) == std::cmp::Ordering::Less {
                        min_seen_score = score;
                    }
                }
                let (batch, filtered_scores) = match &pk_filter {
                    Some((pk_columns, blocked)) => {
                        let batch = filter_blocked_keys(batch, pk_columns, blocked).await?;
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        let scores = extract_batch_scores(&batch)?;
                        (batch, scores)
                    }
                    None => (batch, batch_scores),
                };
                live_scores.extend(filtered_scores);
                let held = reservation.new_empty();
                held.try_grow(batch.get_array_memory_size())?;
                pending.push((batch, held));
            }
            if budget != Some(initial_budget) {
                // The first plan is a visible child. Preserve the storage
                // and index metrics from dynamically planned retries too.
                plan.apply(|node| {
                    if let Some(set) = node.metrics() {
                        for metric in set.iter() {
                            let keep = match metric.value() {
                                MetricValue::Count { .. } | MetricValue::Time { .. } => true,
                                MetricValue::Gauge { name, .. } => matches!(
                                    name.as_ref(),
                                    IOPS_METRIC | REQUESTS_METRIC | BYTES_READ_METRIC
                                ),
                                _ => false,
                            };
                            if keep {
                                metrics.register(metric.clone());
                            }
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
            }
            let Some(current) = budget else {
                return Ok(());
            };
            if round_is_tie_complete(&mut live_scores, k, seen, current, min_seen_score) {
                for (batch, _held) in pending {
                    if tx.send(Ok(batch)).await.is_err() {
                        break;
                    }
                }
                return Ok(());
            }
            // Re-run with a wider (or unbounded) budget on the same snapshot.
            // Discard the earlier prefix: ties need not break in the same order.
            drop(pending);
            budget = next_retry_budget(current, k, live_scores.len());
            plan = Box::pin(search.plan(budget)).await?;
        }
    });
    Ok(result.build())
}

#[derive(Clone)]
pub(super) struct FtsRefillExec {
    first: Arc<dyn ExecutionPlan>,
    search: Arc<SourceSearch>,
    k: usize,
    initial_budget: usize,
    sort_pk_columns: Arc<[String]>,
    pk_filter: Option<PkBlockFilter>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl FtsRefillExec {
    pub(super) fn new(
        first: Arc<dyn ExecutionPlan>,
        search: SourceSearch,
        k: usize,
        initial_budget: usize,
        sort_pk_columns: Vec<String>,
        pk_filter: Option<(Vec<String>, Vec<GenMembership>)>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(first.schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            first,
            search: Arc::new(search),
            k,
            initial_budget,
            sort_pk_columns: sort_pk_columns.into(),
            pk_filter: pk_filter.map(|(pks, blocked)| (pks.into(), blocked.into())),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    fn exec_name(&self) -> &'static str {
        if self.pk_filter.is_some() {
            "FtsRefillExec"
        } else {
            "FtsTieCompleteExec"
        }
    }
}

impl fmt::Debug for FtsRefillExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(self.exec_name())
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for FtsRefillExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: k={}", self.exec_name(), self.k)
    }
}

impl ExecutionPlan for FtsRefillExec {
    fn name(&self) -> &str {
        self.exec_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.first]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let [first] = children.try_into().map_err(|_| {
            DataFusionError::Internal(format!("{} requires one child", self.exec_name()))
        })?;
        Ok(Arc::new(Self {
            first,
            metrics: ExecutionPlanMetricsSet::new(),
            ..self.as_ref().clone()
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "{} expected partition 0, got {partition}",
                self.exec_name()
            )));
        }
        execute_refill_stream(
            self.exec_name(),
            self.schema(),
            self.first.clone(),
            self.search.clone(),
            self.k,
            self.initial_budget,
            self.sort_pk_columns.clone(),
            self.pk_filter.clone(),
            self.metrics.clone(),
            partition,
            ctx,
        )
    }
}
