// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded per-source search across primary-key updates.

use std::{fmt, sync::Arc};

use arrow_array::{Array, Float32Array};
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
use lance_index::scalar::inverted::SCORE_COL;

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

const TIE_COMPLETE_STEP: usize = 128;

fn round_is_tie_complete(
    live_scores: &mut [f32],
    k: usize,
    seen: usize,
    budget: Option<usize>,
    min_seen_score: f32,
) -> bool {
    let Some(budget) = budget else {
        return true;
    };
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
    if live >= k {
        // Enough live rows, but a score tie straddles k: widen once by a fixed
        // tie margin, then fall back to an unbounded scan.
        let widened = k.saturating_add(TIE_COMPLETE_STEP);
        if current < widened {
            Some(widened)
        } else {
            None
        }
    } else if current >= i64::MAX as usize {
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

#[allow(clippy::too_many_arguments)]
fn execute_refill_stream(
    name: &'static str,
    schema: arrow_schema::SchemaRef,
    first: Arc<dyn ExecutionPlan>,
    search: Arc<SourceSearch>,
    k: usize,
    initial_budget: usize,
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
                for score in extract_batch_scores(&batch)? {
                    if score.total_cmp(&min_seen_score) == std::cmp::Ordering::Less {
                        min_seen_score = score;
                    }
                }
                let batch = match &pk_filter {
                    Some((pk_columns, blocked)) => {
                        filter_blocked_keys(batch, pk_columns, blocked).await?
                    }
                    None => batch,
                };
                if batch.num_rows() == 0 {
                    continue;
                }
                live_scores.extend(extract_batch_scores(&batch)?);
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
            if round_is_tie_complete(&mut live_scores, k, seen, budget, min_seen_score) {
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
            let current = budget.expect("unbounded round always completes");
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
    pk_columns: Arc<[String]>,
    blocked: Arc<[GenMembership]>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl FtsRefillExec {
    pub(super) fn new(
        first: Arc<dyn ExecutionPlan>,
        search: SourceSearch,
        k: usize,
        initial_budget: usize,
        pk_columns: Vec<String>,
        blocked: Vec<GenMembership>,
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
            pk_columns: pk_columns.into(),
            blocked: blocked.into(),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl fmt::Debug for FtsRefillExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FtsRefillExec")
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for FtsRefillExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "FtsRefillExec: k={}", self.k)
    }
}

impl ExecutionPlan for FtsRefillExec {
    fn name(&self) -> &str {
        "FtsRefillExec"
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
            DataFusionError::Internal("FtsRefillExec requires one child".to_owned())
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
                "FtsRefillExec expected partition 0, got {partition}"
            )));
        }
        execute_refill_stream(
            "FtsRefillExec",
            self.schema(),
            self.first.clone(),
            self.search.clone(),
            self.k,
            self.initial_budget,
            Some((self.pk_columns.clone(), self.blocked.clone())),
            self.metrics.clone(),
            partition,
            ctx,
        )
    }
}

/// Completes a bounded per-source FTS search when a score tie straddles `k`,
/// so the outer merge's tie key (`pk`, `_doc_index`) sees every tied row.
#[derive(Clone)]
pub(super) struct FtsTieCompleteExec {
    first: Arc<dyn ExecutionPlan>,
    search: Arc<SourceSearch>,
    k: usize,
    initial_budget: usize,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl FtsTieCompleteExec {
    pub(super) fn new(
        first: Arc<dyn ExecutionPlan>,
        search: SourceSearch,
        k: usize,
        initial_budget: usize,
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
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl fmt::Debug for FtsTieCompleteExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FtsTieCompleteExec")
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for FtsTieCompleteExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "FtsTieCompleteExec: k={}", self.k)
    }
}

impl ExecutionPlan for FtsTieCompleteExec {
    fn name(&self) -> &str {
        "FtsTieCompleteExec"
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
            DataFusionError::Internal("FtsTieCompleteExec requires one child".to_owned())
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
                "FtsTieCompleteExec expected partition 0, got {partition}"
            )));
        }
        execute_refill_stream(
            "FtsTieCompleteExec",
            self.schema(),
            self.first.clone(),
            self.search.clone(),
            self.k,
            self.initial_budget,
            None,
            self.metrics.clone(),
            partition,
            ctx,
        )
    }
}
