// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{Float32Array, RecordBatch, UInt64Array};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr,
};
use futures::{TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_index::vector::DIST_COL;

use super::KNN_INDEX_SCHEMA;

type Candidate = (Option<f32>, Option<u64>);

fn nulls_last<T>(a: Option<T>, b: Option<T>, cmp: impl FnOnce(T, T) -> Ordering) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => cmp(a, b),
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (None, None) => Ordering::Equal,
    }
}

fn select_page(rows: &mut Vec<Candidate>, k: usize) {
    if rows.len() > k {
        rows.select_nth_unstable_by(k, |a, b| {
            nulls_last(a.0, b.0, |a, b| a.total_cmp(&b))
                .then_with(|| nulls_last(a.1, b.1, |a, b| a.cmp(&b)))
        });
        rows.truncate(k);
    }
}

/// Terminal top-k on narrow ANN candidates. A shared-heap index already emits
/// at most k rows when it searches a single segment in one pass.
#[derive(Debug)]
pub(crate) struct UnorderedAnnTopK {
    input: Arc<dyn ExecutionPlan>,
    k: usize,
    ordering: LexOrdering,
    properties: Arc<PlanProperties>,
}

impl UnorderedAnnTopK {
    pub(crate) fn from_sort(sort: &SortExec, k: usize) -> Option<Self> {
        let keys = sort.expr();
        if k == 0
            || sort.preserve_partitioning()
            || keys.len() != 2
            || sort.schema().as_ref() != KNN_INDEX_SCHEMA.as_ref()
            || !keys.iter().zip([DIST_COL, ROW_ID]).all(|(key, name)| {
                !key.options.descending
                    && !key.options.nulls_first
                    && key
                        .expr
                        .downcast_ref::<Column>()
                        .is_some_and(|col| col.name() == name)
            })
        {
            return None;
        }
        Some(Self {
            input: sort.input().clone(),
            k,
            ordering: keys.clone(),
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(sort.schema()),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
        })
    }

    async fn select(mut input: SendableRecordBatchStream, k: usize) -> Result<RecordBatch> {
        let schema = input.schema();
        let Some(first) = input.try_next().await? else {
            return Ok(RecordBatch::new_empty(schema));
        };
        let second = input.try_next().await?;
        if second.is_none() && first.num_rows() <= k {
            return Ok(first);
        }
        // Consume even a large input batch incrementally. Grow on demand when
        // the requested k exceeds the total number of actual candidates.
        let max_rows = 2 * k;
        let mut rows = Vec::new();
        let mut append = |batch: RecordBatch| {
            let distances = batch.column(0).as_primitive::<Float32Type>();
            let ids = batch.column(1).as_primitive::<UInt64Type>();
            let mut candidates = distances.iter().zip(ids.iter());
            while candidates.len() > 0 {
                let count = candidates.len().min(max_rows - rows.len());
                let required = rows.len() + count;
                if required > rows.capacity() {
                    let capacity = rows.capacity().saturating_mul(2).clamp(required, max_rows);
                    rows.reserve_exact(capacity - rows.len());
                }
                rows.extend(candidates.by_ref().take(count));
                if rows.len() == max_rows {
                    select_page(&mut rows, k);
                }
            }
        };
        append(first);
        if let Some(batch) = second {
            append(batch);
        }
        while let Some(batch) = input.try_next().await? {
            append(batch);
        }
        select_page(&mut rows, k);
        let distances = Float32Array::from_iter(rows.iter().map(|r| r.0));
        let ids = UInt64Array::from_iter(rows.iter().map(|r| r.1));
        Ok(RecordBatch::try_new(
            schema,
            vec![Arc::new(distances), Arc::new(ids)],
        )?)
    }
}

impl DisplayAs for UnorderedAnnTopK {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "UnorderedAnnTopK: k={}", self.k)
    }
}

impl ExecutionPlan for UnorderedAnnTopK {
    fn name(&self) -> &str {
        "UnorderedAnnTopK"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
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
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children
            .try_into()
            .map_err(|_| DataFusionError::Internal("UnorderedAnnTopK requires one child".into()))?;
        Ok(Arc::new(Self {
            input,
            k: self.k,
            ordering: self.ordering.clone(),
            properties: self.properties.clone(),
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Reserve the candidate vector and the outgoing nullable Arrow columns
        // before polling input. Under pressure the original sort can spill.
        let bytes = self
            .k
            .checked_mul(2 * std::mem::size_of::<Candidate>() + 16);
        let mut reservation = MemoryConsumer::new(self.name()).register(context.memory_pool());
        if !bytes.is_some_and(|bytes| reservation.try_grow(bytes).is_ok()) {
            return SortExec::new(self.ordering.clone(), self.input.clone())
                .with_fetch(Some(self.k))
                .execute(partition, context);
        }
        let input = self.input.execute(partition, context)?;
        let k = self.k;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream::once(async move {
                let result = Self::select(input, k).await;
                drop(reservation);
                result
            }),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn constrained_pool_reuses_the_ranked_sort() {
        use arrow_schema::SortOptions;
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::execution::memory_pool::GreedyMemoryPool;
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion_physical_expr::PhysicalSortExpr;

        let schema = KNN_INDEX_SCHEMA.clone();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float32Array::from(vec![3.0, 1.0, 2.0])),
                Arc::new(UInt64Array::from(vec![30, 10, 20])),
            ],
        )
        .unwrap();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let order =
            LexOrdering::new([DIST_COL, ROW_ID].into_iter().enumerate().map(|(i, name)| {
                PhysicalSortExpr::new(
                    Arc::new(Column::new(name, i)),
                    SortOptions {
                        descending: false,
                        nulls_first: false,
                    },
                )
            }))
            .unwrap();
        let k = 10_000;
        let sort = SortExec::new(order, input).with_fetch(Some(k));
        let exec = UnorderedAnnTopK::from_sort(&sort, k).unwrap();
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(512 * 1024)))
            .build_arc()
            .unwrap();
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
        let result = exec
            .execute(0, ctx)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            result[0][ROW_ID].as_primitive::<UInt64Type>().values(),
            &[10, 20, 30]
        );
    }

    #[test]
    fn tied_cutoff_uses_row_id_and_arrow_float_order() {
        let mut candidates = vec![
            (Some(1.0), Some(6)),
            (Some(f32::NAN), Some(0)),
            (Some(0.0), Some(1)),
            (None, Some(5)),
            (Some(-0.0), Some(7)),
            (Some(1.0), Some(2)),
        ];
        select_page(&mut candidates, 3);
        let mut ids: Vec<_> = candidates.iter().map(|r| r.1.unwrap()).collect();
        ids.sort_unstable();
        assert_eq!(ids, [1, 2, 7]);
        select_page(&mut candidates, 1);
        assert_eq!(candidates[0].1, Some(7));
    }
}
