// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::Schema;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType};
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ADDR_FIELD;
use lance_select::{MaskDomain, RowAddrTreeMap};

use super::{InstrumentedRecordBatchStreamAdapter, PreFilterSource, source_mask_in_domain};
use crate::Dataset;

/// Emit the matching addresses in the flat branch's scope. The indexed and
/// flat branches consume the same query-local set; only these rows need a take.
#[derive(Debug)]
pub struct ScopedFilteredRowsExec {
    dataset: Arc<Dataset>,
    hits: Arc<dyn ExecutionPlan>,
    scope: Arc<RowAddrTreeMap>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl ScopedFilteredRowsExec {
    pub(crate) fn new(
        dataset: Arc<Dataset>,
        hits: Arc<dyn ExecutionPlan>,
        scope: Arc<RowAddrTreeMap>,
    ) -> Self {
        let schema = Arc::new(Schema::new(vec![ROW_ADDR_FIELD.clone()]));
        Self {
            dataset,
            hits,
            scope,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for ScopedFilteredRowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "ScopedFilteredRows")
    }
}

impl ExecutionPlan for ScopedFilteredRowsExec {
    fn name(&self) -> &str {
        "ScopedFilteredRowsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.hits]
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [hits] = children.try_into().map_err(|_| {
            DataFusionError::Internal("ScopedFilteredRowsExec requires one row source".into())
        })?;
        Ok(Arc::new(Self::new(
            self.dataset.clone(),
            hits,
            self.scope.clone(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let batch_size = context.session_config().batch_size();
        let hits = source_mask_in_domain(
            context,
            partition,
            &PreFilterSource::FilteredRowIds(self.hits.clone()),
            &self.metrics,
            self.dataset.clone(),
            MaskDomain::RowAddress,
        )?
        .expect("FilteredRowIds always produces a mask");
        let scope = self.scope.clone();
        let schema = self.schema();
        let stream = futures::stream::once(async move {
            let hits = hits.await?;
            let matching = hits.allow_list().ok_or_else(|| {
                DataFusionError::Internal("filtered rows must produce an allow-list".into())
            })?;
            let mut rows = matching.intersection(&scope).into_addr_iter();
            let batches = std::iter::from_fn(move || {
                let addrs = UInt64Array::from_iter_values(rows.by_ref().take(batch_size));
                (!addrs.is_empty()).then(|| {
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(addrs)]).map_err(Into::into)
                })
            });
            Ok::<_, DataFusionError>(futures::stream::iter(batches))
        })
        .try_flatten()
        .boxed();
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            self.schema(),
            stream,
            partition,
            &self.metrics,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}
