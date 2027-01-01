// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact counts for unbounded, single-column indexed text searches.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

use arrow_array::{Int64Array, RecordBatch};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryLimit;
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::PhysicalExpr;
use futures::{StreamExt, stream};
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{MatchQuery, try_collect_query_tokens};
use lance_table::format::IndexMetadata;

use super::query_tokens::{TokenizedQuery, record_tokenized_query};
use super::segments::open_fts_segments;
use super::selection::{FtsIndexMetrics, FtsSegmentSelection};
use crate::Dataset;

#[derive(Debug, Clone)]
pub struct FtsCountExec {
    dataset: Arc<Dataset>,
    selection: FtsSegmentSelection,
    column: String,
    leaves: Arc<[MatchQuery]>,
    tokenized: Arc<[OnceLock<TokenizedQuery>]>,
    physical_rows: Arc<HashMap<u32, usize>>,
    fallback: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
}

impl FtsCountExec {
    pub(crate) fn new(
        dataset: Arc<Dataset>,
        segments: Vec<IndexMetadata>,
        column: String,
        leaves: Vec<MatchQuery>,
        physical_rows: HashMap<u32, usize>,
        fallback: Arc<dyn ExecutionPlan>,
    ) -> Self {
        Self {
            dataset,
            selection: FtsSegmentSelection::exact_resolved(segments.into()),
            column,
            tokenized: (0..leaves.len()).map(|_| OnceLock::new()).collect(),
            leaves: leaves.into(),
            physical_rows: Arc::new(physical_rows),
            fallback,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    async fn count(
        &self,
        context: &Arc<TaskContext>,
        metrics: &FtsIndexMetrics,
    ) -> DataFusionResult<Option<u64>> {
        // The direct counter has no FtsSearchMemory admission for its
        // posting buffers. Leave bounded and unknown pools to normal search.
        // As in FtsSearchMemory, an unlimited pool needs no reservation,
        // so a cold address read can use compact, windowed decoding.
        if !matches!(context.memory_pool().memory_limit(), MemoryLimit::Infinite) {
            return Ok(None);
        }
        let segments = self
            .selection
            .resolve(
                &self.dataset,
                &self.column,
                DocumentGranularity::Row,
                &metrics.segment_bind_duration,
            )
            .await?;
        let indices = open_fts_segments(
            &self.dataset,
            &self.column,
            &segments,
            &metrics.index_metrics,
        )
        .await?;
        let [index] = indices.as_slice() else {
            return Ok(None);
        };
        if index.is_legacy()
            || index.params().get_document_granularity() != DocumentGranularity::Row
        {
            return Ok(None);
        }
        // Keep leaf boundaries through analysis. Concatenating raw terms can
        // change the vocabulary (for example, with the raw tokenizer).
        let mut terms = BTreeSet::new();
        for (leaf, snapshot) in self.leaves.iter().zip(self.tokenized.iter()) {
            let mut tokenizer = index.tokenizer_for_match_query(leaf.fuzziness);
            if !matches!(tokenizer.doc_type(), DocType::Text) {
                return Ok(None);
            }
            let tokens = try_collect_query_tokens(&leaf.terms, &mut tokenizer)?;
            if tokens.is_empty() || (self.leaves.len() > 1 && tokens.len() != 1) {
                return Ok(None);
            }
            record_tokenized_query(snapshot, &tokens);
            terms.extend(tokens);
        }
        let count = index
            .try_count_unfiltered_term_rows(&terms, &self.physical_rows, &metrics.index_metrics)
            .await?;
        if count.is_some() {
            metrics.record_parts_searched(index.partition_count());
        }
        Ok(count)
    }
}

impl DisplayAs for FtsCountExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FtsCountExec: column={}", self.column)?;
        if self.tokenized.iter().all(|tokens| tokens.get().is_some()) {
            write!(f, ", tokenized_query=")?;
            let compound = self.tokenized.len() > 1;
            if compound {
                write!(f, "[")?;
            }
            for (i, tokens) in self.tokenized.iter().filter_map(OnceLock::get).enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{tokens}")?;
            }
            if compound {
                write!(f, "]")?;
            }
        }
        Ok(())
    }
}

impl ExecutionPlan for FtsCountExec {
    fn name(&self) -> &str {
        "FtsCountExec"
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        // Expose the original plan so analyze_count_plan also reports the
        // work done by a runtime fallback (zero on a posting-only count).
        vec![&self.fallback]
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.fallback.properties()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [child] = children.as_slice() else {
            return Err(DataFusionError::Internal(
                "FtsCountExec expects the original count plan".into(),
            ));
        };
        if Arc::ptr_eq(child, &self.fallback) {
            Ok(self)
        } else {
            // Our eligibility proof only applies to the original subtree.
            Ok(child.clone())
        }
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let exec = self.clone();
        let schema = self.schema();
        let result = stream::once(async move {
            let metrics = FtsIndexMetrics::new(&exec.metrics, partition);
            let count = {
                let _timer = metrics.baseline_metrics.elapsed_compute().timer();
                exec.count(&context, &metrics).await
            };
            metrics.index_metrics.flush_io();
            let batch = match count? {
                Some(count) => {
                    let count = i64::try_from(count).map_err(|_| {
                        DataFusionError::Execution("FTS count exceeds Int64".into())
                    })?;
                    MetricBuilder::new(&exec.metrics)
                        .counter("fts_count_success", partition)
                        .add(1);
                    Ok::<_, DataFusionError>(RecordBatch::try_new(
                        schema,
                        vec![Arc::new(Int64Array::from(vec![count]))],
                    )?)
                }
                None => {
                    MetricBuilder::new(&exec.metrics)
                        .counter("fts_count_fallback", partition)
                        .add(1);
                    // Discard any provisional counts. The original global
                    // aggregate produces exactly one row, including on no hits.
                    let mut stream = exec.fallback.execute(partition, context)?;
                    stream
                        .next()
                        .await
                        .ok_or_else(|| DataFusionError::Internal("missing FTS aggregate".into()))?
                }
            }?;
            metrics.baseline_metrics.record_output(batch.num_rows());
            Ok(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            result,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}
