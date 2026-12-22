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

fn compare_candidates(a: &Candidate, b: &Candidate) -> Ordering {
    nulls_last(a.0, b.0, |a, b| a.total_cmp(&b))
        .then_with(|| nulls_last(a.1, b.1, |a, b| a.cmp(&b)))
}

fn select_page(rows: &mut Vec<Candidate>, k: usize) {
    if rows.len() > k {
        rows.select_nth_unstable_by(k, compare_candidates);
        rows.truncate(k);
    }
}

/// Selects a bounded page from narrow ANN candidates. A shared-heap index already emits
/// at most k rows when it searches a single segment in one pass.
#[derive(Debug)]
pub struct AnnTopK {
    input: Arc<dyn ExecutionPlan>,
    k: usize,
    ordering: LexOrdering,
    ordered: bool,
    properties: Arc<PlanProperties>,
}

impl AnnTopK {
    pub fn from_sort(sort: &SortExec, k: usize) -> Option<Self> {
        Self::from_sort_with_order(sort, k, false)
    }

    pub fn ordered_from_sort(sort: &SortExec) -> Option<Self> {
        Self::from_sort_with_order(sort, sort.fetch()?, true)
    }

    fn from_sort_with_order(sort: &SortExec, k: usize, ordered: bool) -> Option<Self> {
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
        let equivalence = if ordered {
            EquivalenceProperties::new_with_orderings(sort.schema(), [keys.clone()])
        } else {
            EquivalenceProperties::new(sort.schema())
        };
        Some(Self {
            input: sort.input().clone(),
            k,
            ordering: keys.clone(),
            ordered,
            properties: Arc::new(PlanProperties::new(
                equivalence,
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
        })
    }

    async fn select(
        mut input: SendableRecordBatchStream,
        k: usize,
        ordered: bool,
    ) -> Result<RecordBatch> {
        let schema = input.schema();
        let Some(first) = input.try_next().await? else {
            return Ok(RecordBatch::new_empty(schema));
        };
        let second = input.try_next().await?;
        if !ordered && second.is_none() && first.num_rows() <= k {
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
        if ordered {
            rows.sort_unstable_by(compare_candidates);
        }
        let distances = Float32Array::from_iter(rows.iter().map(|r| r.0));
        let ids = UInt64Array::from_iter(rows.iter().map(|r| r.1));
        Ok(RecordBatch::try_new(
            schema,
            vec![Arc::new(distances), Arc::new(ids)],
        )?)
    }
}

impl DisplayAs for AnnTopK {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: k={}", self.name(), self.k)
    }
}

impl ExecutionPlan for AnnTopK {
    fn name(&self) -> &str {
        if self.ordered {
            "OrderedAnnTopK"
        } else {
            "UnorderedAnnTopK"
        }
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
            .map_err(|_| DataFusionError::Internal("AnnTopK requires one child".into()))?;
        Ok(Arc::new(Self {
            input,
            k: self.k,
            ordering: self.ordering.clone(),
            ordered: self.ordered,
            properties: self.properties.clone(),
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Reserve the candidate vector and the outgoing Arrow columns before
        // polling input. On rejection, let the original sort handle its own budget.
        let bytes = self
            .k
            .checked_mul(2 * std::mem::size_of::<Candidate>() + 16);
        let reservation = MemoryConsumer::new(self.name()).register(context.memory_pool());
        if !bytes.is_some_and(|bytes| reservation.try_grow(bytes).is_ok()) {
            return SortExec::new(self.ordering.clone(), self.input.clone())
                .with_fetch(Some(self.k))
                .execute(partition, context);
        }
        let batch_size = context.session_config().batch_size();
        let input = self.input.execute(partition, context)?;
        let k = self.k;
        let ordered = self.ordered;
        let page = stream::once(async move {
            let result = Self::select(input, k, ordered).await;
            drop(reservation);
            result
        });
        let schema = self.schema();
        if !ordered {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, page)));
        }
        let batches = page
            .map_ok(move |batch| {
                let num_rows = batch.num_rows();
                stream::iter(
                    (0..num_rows).step_by(batch_size).map(move |offset| {
                        Ok(batch.slice(offset, batch_size.min(num_rows - offset)))
                    }),
                )
            })
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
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
        let exec = AnnTopK::from_sort(&sort, k).unwrap();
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

    #[tokio::test]
    async fn ordered_selection_keeps_candidates_for_reranking() {
        use arrow_schema::SortOptions;
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion_physical_expr::PhysicalSortExpr;

        let schema = KNN_INDEX_SCHEMA.clone();
        let unsorted = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float32Array::from(vec![4., 8., 2., 6., 5., 2., 1., 3.])),
                Arc::new(UInt64Array::from(vec![40, 80, 21, 60, 50, 20, 10, 30])),
            ],
        )
        .unwrap();
        let input = MemorySourceConfig::try_new_exec(
            &[vec![unsorted.slice(0, 4), unsorted.slice(4, 4)]],
            schema,
            None,
        )
        .unwrap();
        let ordering =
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
        let sort = SortExec::new(ordering, input).with_fetch(Some(6));
        let block = AnnTopK::ordered_from_sort(&sort).unwrap();
        let batches = block
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let ids = batches[0][ROW_ID].as_primitive::<UInt64Type>().values();
        assert_eq!(ids, &[10, 20, 21, 30, 40, 50]);

        // The ANN rank-six candidate is closest in the final scorer, which
        // returns only two rows. Truncating the ANN page to two erases it.
        let nearest = ids.iter().min_by_key(|&&id| u64::abs_diff(id, 50));
        assert_eq!(nearest, Some(&50));
    }
}
