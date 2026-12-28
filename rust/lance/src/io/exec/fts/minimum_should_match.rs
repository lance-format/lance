// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact root Boolean matching with a minimum number of optional clauses.

use std::collections::{HashMap, hash_map::Entry};
use std::fmt;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tracing::StreamTracingExt;
use lance_datafusion::utils::{MetricsExt, PARTITIONS_SEARCHED_METRIC};

use super::matches::{
    DocumentKey, batch_document_keys, batch_scored_document_keys,
    batch_scored_document_keys_sum_scores, fused_documents_batch, native_search_error,
};
use super::selection::FtsIndexMetrics;

#[derive(Debug)]
pub struct MinimumShouldMatchExec {
    // Do not union these inputs: each child is one vote, independently of
    // how many partitions, batches or terms it uses.
    should: Vec<Arc<dyn ExecutionPlan>>,
    must: Option<Arc<dyn ExecutionPlan>>,
    must_not: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    minimum: usize,
    limit: Option<usize>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl MinimumShouldMatchExec {
    pub fn new(
        should: Vec<Arc<dyn ExecutionPlan>>,
        must: Option<Arc<dyn ExecutionPlan>>,
        must_not: Arc<dyn ExecutionPlan>,
        schema: SchemaRef,
        minimum: usize,
        limit: Option<usize>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            should,
            must,
            must_not,
            schema,
            minimum,
            limit,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for MinimumShouldMatchExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MinimumShouldMatch: {}/{}",
            self.minimum,
            self.should.len()
        )
    }
}

#[derive(Default)]
struct MatchedDocument {
    score: f32,
    count: usize,
    last_clause: Option<usize>,
}

impl ExecutionPlan for MinimumShouldMatchExec {
    fn name(&self) -> &str {
        "MinimumShouldMatchExec"
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.should
            .iter()
            .chain(self.must.iter())
            .chain(std::iter::once(&self.must_not))
            .collect()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition; self.children().len()]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != self.children().len() {
            return Err(DataFusionError::Internal(
                "Unexpected number of minimum-should-match children".into(),
            ));
        }
        let must_not = children.pop().ok_or_else(|| {
            DataFusionError::Internal("Missing minimum-should-match MUST_NOT child".into())
        })?;
        let must = if self.must.is_some() {
            children.pop()
        } else {
            None
        };
        Ok(Arc::new(Self::new(
            children,
            must,
            must_not,
            self.schema.clone(),
            self.minimum,
            self.limit,
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let should = self.should.clone();
        let must = self.must.clone();
        let must_not = self.must_not.clone();
        let minimum = self.minimum;
        let limit = self.limit;
        let schema = self.schema.clone();
        let metrics = Arc::new(FtsIndexMetrics::new(&self.metrics, partition));
        let stream = stream::once(async move {
            let elapsed_time = metrics.baseline_metrics.elapsed_compute();
            let mut documents: HashMap<DocumentKey, MatchedDocument> = HashMap::new();
            if let Some(must) = &must {
                let mut input = must.execute(partition, context.clone())?;
                while let Some(batch) = input.try_next().await? {
                    let _timer = elapsed_time.timer();
                    for (key, score) in batch_scored_document_keys_sum_scores(&batch)? {
                        documents.insert(
                            key,
                            MatchedDocument {
                                score,
                                ..Default::default()
                            },
                        );
                    }
                }
            }

            // Every entry already in the map is guaranteed to have at least
            // this many votes: zero for a MUST-derived entry that hasn't
            // matched any SHOULD clause yet, one for anything inserted by the
            // SHOULD loop below (which only ever inserts at count 1). This
            // lets the sweep below be skipped outright when it provably
            // cannot remove anything, instead of paying for a full pass over
            // the map every clause regardless.
            let floor_count = usize::from(must.is_none());

            // Preserve the ordinary Boolean score's required-first, then
            // optional-clause order. Membership is independent of score.
            for (clause, plan) in should.iter().enumerate() {
                // However many of the clauses after this one go on to match, a
                // document can gain at most one vote from each: this is a sound
                // upper bound on its final count, not an estimate.
                let remaining_after_this_clause = should.len() - clause - 1;
                let mut input = plan.execute(partition, context.clone())?;
                while let Some(batch) = input.try_next().await? {
                    let _timer = elapsed_time.timer();
                    for (key, score) in batch_scored_document_keys(&batch)? {
                        match documents.entry(key) {
                            Entry::Occupied(mut entry) => {
                                let doc = entry.get_mut();
                                doc.score += score;
                                if doc.last_clause != Some(clause) {
                                    doc.count += 1;
                                    doc.last_clause = Some(clause);
                                }
                            }
                            // Skip documents seen for the first time here whose
                            // upper bound already falls short of `minimum`: every
                            // remaining clause would have to match and it still
                            // wouldn't be enough, so there's no point paying for
                            // the insert only to prune it right back out below.
                            Entry::Vacant(entry)
                                if must.is_none() && 1 + remaining_after_this_clause >= minimum =>
                            {
                                entry.insert(MatchedDocument {
                                    score,
                                    count: 1,
                                    last_clause: Some(clause),
                                });
                            }
                            Entry::Vacant(_) => {}
                        }
                    }
                }
                // Bound the map to documents that can still reach `minimum`.
                // Once a document's upper bound (its current count plus every
                // clause it hasn't been checked against yet) falls short, no
                // later clause can save it -- removing it now is exact, not an
                // approximation, and keeps the map's peak size governed by what
                // is still reachable instead of by every document that has ever
                // matched any one of potentially many SHOULD clauses.
                //
                // Skip the sweep entirely when even the lowest-count entry in
                // the map (the `floor_count` every entry is guaranteed to
                // meet) still clears `minimum`: nothing can possibly be
                // removed, so scanning the whole map to confirm that is pure
                // overhead. Without this guard, a low `minimum` relative to
                // what's already guaranteed (e.g. `minimum = 2` with no MUST
                // clause, where every stored entry already has `count >= 1`)
                // turns every remaining clause into a full no-op pass over
                // the map -- exactly the skewed, low-threshold shape this
                // guard exists for.
                if remaining_after_this_clause > 0
                    && floor_count + remaining_after_this_clause < minimum
                {
                    documents.retain(|_, doc| doc.count + remaining_after_this_clause >= minimum);
                }
            }

            let mut input = must_not.execute(partition, context)?;
            while let Some(batch) = input.try_next().await? {
                let _timer = elapsed_time.timer();
                for key in batch_document_keys(&batch)? {
                    documents.remove(&key);
                }
            }

            let mut partitions_searched = 0;
            for plan in should
                .iter()
                .chain(must.iter())
                .chain(std::iter::once(&must_not))
            {
                if let Some(metrics) = plan.metrics() {
                    for (name, count) in metrics.iter_counts() {
                        if name.as_ref() == PARTITIONS_SEARCHED_METRIC {
                            partitions_searched += count.value();
                        }
                    }
                }
            }
            metrics.record_parts_searched(partitions_searched);

            let _timer = elapsed_time.timer();
            let batch = fused_documents_batch(
                schema,
                documents
                    .into_iter()
                    .filter_map(|(key, doc)| (doc.count >= minimum).then_some((key, doc.score))),
                limit,
                None,
                None,
            )
            .await
            .map_err(native_search_error)?;
            metrics.baseline_metrics.record_output(batch.num_rows());
            Ok::<_, DataFusionError>(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream.stream_in_current_span().boxed(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
}
