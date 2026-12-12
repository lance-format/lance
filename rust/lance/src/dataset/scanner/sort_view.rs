// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, FieldRef, Schema};
use datafusion::common::Result as DFResult;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::ColumnarValue;
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::logical_expr::sort_properties::ExprProperties;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    SendableRecordBatchStream, Statistics, StatisticsArgs,
};
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr};
use futures::{Stream, StreamExt, stream};
use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_META_KEY};
use lance_core::datatypes::Projection;
use lance_datafusion::exec::HardCapBatchSizeExec;

pub(super) fn sort_with_byte_views(
    input: Arc<dyn ExecutionPlan>,
    ordering: LexOrdering,
    requested: &Projection,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let mut view_types = HashMap::new();
    for column in ordering
        .iter()
        .filter_map(|key| key.expr.downcast_ref::<Column>())
    {
        let field = schema.field(column.index());
        if field.metadata().contains_key(ARROW_EXT_NAME_KEY)
            || field.metadata().contains_key(BLOB_META_KEY)
        {
            continue;
        }
        let view_type = match field.data_type() {
            DataType::Utf8 => DataType::Utf8View,
            // DataFusion has a specialized merge cursor for a single Binary
            // key. BinaryView would fall back to encoding keys as rows.
            DataType::Binary if ordering.len() > 1 => DataType::BinaryView,
            _ => continue,
        };
        view_types.insert(column.index(), view_type);
    }
    if view_types.is_empty() {
        return Ok(Arc::new(SortExec::new(ordering, input)));
    }

    let view_projection = schema.fields().iter().enumerate().map(|(index, field)| {
        let column = Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
        let expr = match view_types.get(&index) {
            Some(data_type) => Arc::new(CastExpr::new(column, data_type.clone(), None)),
            None => column,
        };
        (expr, field.name().clone())
    });
    let views = Arc::new(ProjectionExec::try_new(view_projection, input)?);
    let sorted = Arc::new(SortExec::new(ordering, views));

    let requested = requested.to_arrow_schema();
    let restore = schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(index, field)| {
            let column = Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
            let expr = match view_types.get(&index) {
                None => column,
                Some(_) if requested.field_with_name(field.name()).is_err() => return None,
                Some(_) => Arc::new(RestoreByteArray(CastExpr::new_with_target_field(
                    column,
                    field.clone(),
                    None,
                ))),
            };
            Some((expr, field.name().clone()))
        });
    Ok(Arc::new(ProjectionExec::try_new(restore, sorted)?))
}

/// The view and offset layouts compare the same bytes. DataFusion's general
/// cast does not advertise this, which would hide the scanner's output order.
#[derive(Debug, PartialEq, Eq, Hash)]
struct RestoreByteArray(CastExpr);

impl Display for RestoreByteArray {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.0, formatter)
    }
}

impl PhysicalExpr for RestoreByteArray {
    fn return_field(&self, input_schema: &Schema) -> DFResult<FieldRef> {
        self.0.return_field(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DFResult<ColumnarValue> {
        self.0.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.0.children()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DFResult<Arc<dyn PhysicalExpr>> {
        let [column] = children.as_slice() else {
            return datafusion::common::internal_err!("Restoring a byte array requires one column");
        };
        Ok(Arc::new(Self(CastExpr::new_with_target_field(
            column.clone(),
            self.0.target_field().clone(),
            None,
        ))))
    }

    fn get_properties(&self, children: &[ExprProperties]) -> DFResult<ExprProperties> {
        Ok(children[0]
            .clone()
            .with_range(Interval::make_unbounded(self.0.cast_type())?))
    }

    fn fmt_sql(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt_sql(formatter)
    }
}

fn data_type_shares_take_buffers(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8View | DataType::BinaryView | DataType::Dictionary(_, _) => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_shares_take_buffers(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_shares_take_buffers(f.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| data_type_shares_take_buffers(f.data_type())),
        DataType::RunEndEncoded(_, v) => data_type_shares_take_buffers(v.data_type()),
        _ => false,
    }
}

fn schema_shares_take_buffers(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|f| data_type_shares_take_buffers(f.data_type()))
}

/// Bound sort-input batches from both below and above:
/// - Coalesce small non-shared-buffer batches up to `min(max_bytes / 4, 4 MiB)`
///   so DataFusion's `ExternalSorter` does not accumulate hundreds of tiny
///   `8192`-row batches whose spill-merge fan-in exhausts `ExternalSorterMerge`
///   on 2-CPU (`300 MiB` pool) pods.
/// - Wrap with `HardCapBatchSizeExec(max_bytes)` so oversized batches (e.g.
///   V2.0 wide strings or shared-backing views/dictionaries) are incrementally
///   split and compacted before entering `SortExec`.
pub(super) fn bound_sort_input(
    input: Arc<dyn ExecutionPlan>,
    max_bytes: usize,
) -> Arc<dyn ExecutionPlan> {
    let min_bytes = (max_bytes / 4).min(4 << 20);
    let coalesced = if min_bytes > 0 && !schema_shares_take_buffers(input.schema().as_ref()) {
        Arc::new(CoalesceSortInputExec::new(input, min_bytes, max_bytes)) as Arc<dyn ExecutionPlan>
    } else {
        input
    };
    Arc::new(HardCapBatchSizeExec::new(coalesced, max_bytes))
}

#[derive(Clone, Debug)]
struct CoalesceSortInputExec {
    input: Arc<dyn ExecutionPlan>,
    min_bytes: usize,
    max_bytes: usize,
}

impl CoalesceSortInputExec {
    fn new(input: Arc<dyn ExecutionPlan>, min_bytes: usize, max_bytes: usize) -> Self {
        Self {
            input,
            min_bytes,
            max_bytes,
        }
    }
}

impl DisplayAs for CoalesceSortInputExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CoalesceSortInputExec(min_bytes={}, max_bytes={})",
            self.min_bytes, self.max_bytes
        )
    }
}

impl ExecutionPlan for CoalesceSortInputExec {
    fn name(&self) -> &str {
        "CoalesceSortInputExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children[0].clone(),
            min_bytes: self.min_bytes,
            max_bytes: self.max_bytes,
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = input.schema();
        let coalesced =
            coalesce_small_batches(input, schema.clone(), self.min_bytes, self.max_bytes);
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, coalesced)))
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
    ) -> DFResult<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }
}

fn coalesce_small_batches<S>(
    input: S,
    schema: Arc<Schema>,
    min_bytes: usize,
    max_bytes: usize,
) -> impl Stream<Item = DFResult<RecordBatch>> + Send
where
    S: Stream<Item = DFResult<RecordBatch>> + Send + Unpin,
{
    struct State<S> {
        input: S,
        schema: Arc<Schema>,
        pending: Vec<RecordBatch>,
        acc_bytes: usize,
        overflow: Option<RecordBatch>,
        done: bool,
        min_bytes: usize,
        max_bytes: usize,
    }

    fn flush_pending(
        schema: &Arc<Schema>,
        pending: &mut Vec<RecordBatch>,
    ) -> DFResult<RecordBatch> {
        if pending.len() == 1 {
            Ok(pending.pop().unwrap())
        } else {
            let out = arrow_select::concat::concat_batches(schema, pending.iter())?;
            pending.clear();
            Ok(out)
        }
    }

    stream::try_unfold(
        State {
            input,
            schema,
            pending: Vec::new(),
            acc_bytes: 0,
            overflow: None,
            done: false,
            min_bytes,
            max_bytes,
        },
        |mut state| async move {
            if let Some(batch) = state.overflow.take() {
                return Ok(Some((batch, state)));
            }

            loop {
                if state.done {
                    if state.pending.is_empty() {
                        return Ok(None);
                    }
                    let out = flush_pending(&state.schema, &mut state.pending)?;
                    state.acc_bytes = 0;
                    return Ok(Some((out, state)));
                }

                match state.input.next().await {
                    Some(Ok(batch)) => {
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        let batch_bytes = batch.get_array_memory_size();
                        if batch_bytes >= state.min_bytes {
                            if state.pending.is_empty() {
                                return Ok(Some((batch, state)));
                            }
                            let out = flush_pending(&state.schema, &mut state.pending)?;
                            state.acc_bytes = 0;
                            state.overflow = Some(batch);
                            return Ok(Some((out, state)));
                        }
                        if !state.pending.is_empty()
                            && state.acc_bytes.saturating_add(batch_bytes) > state.max_bytes
                        {
                            let out = flush_pending(&state.schema, &mut state.pending)?;
                            state.acc_bytes = batch_bytes;
                            state.pending.push(batch);
                            return Ok(Some((out, state)));
                        }
                        state.acc_bytes = state.acc_bytes.saturating_add(batch_bytes);
                        state.pending.push(batch);
                        if state.acc_bytes >= state.min_bytes {
                            let out = flush_pending(&state.schema, &mut state.pending)?;
                            state.acc_bytes = 0;
                            return Ok(Some((out, state)));
                        }
                    }
                    Some(Err(e)) => return Err(e),
                    None => {
                        state.done = true;
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, StringArray, StringViewArray};
    use arrow_schema::Field;
    use futures::TryStreamExt;
    use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};

    #[tokio::test]
    async fn test_bound_sort_input_coalesces_small_utf8_and_caps_oversized() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        // 8 small batches of ~32 KiB each + 1 oversized batch of ~200 KiB.
        let mut batches = Vec::new();
        for b in 0..8 {
            let arr = StringArray::from(
                (0..512)
                    .map(|i| format!("b{b}_{i:04}_{}", "x".repeat(52)))
                    .collect::<Vec<_>>(),
            );
            batches.push(Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arr)],
            )
            .unwrap()));
        }
        let big = StringArray::from(
            (0..100)
                .map(|i| format!("big_{i:04}_{}", "y".repeat(2048)))
                .collect::<Vec<_>>(),
        );
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(big)],
        )
        .unwrap()));

        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)));
        // max_bytes = 128 KiB -> min_bytes = 32 KiB (coalesces small batches, splits the 200 KiB batch).
        let plan = bound_sort_input(Arc::new(OneShotExec::new(stream)), 128 * 1024);
        let out: Vec<RecordBatch> = execute_plan(plan, LanceExecutionOptions::default())
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 8 * 512 + 100);
        for batch in &out {
            assert!(
                batch.get_array_memory_size() <= 128 * 1024,
                "output batch {} exceeded 128 KiB cap",
                batch.get_array_memory_size()
            );
        }
    }

    #[tokio::test]
    async fn test_bound_sort_input_skips_coalescing_for_utf8_view() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let arr = StringViewArray::from(vec!["short_a", "short_b"]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(arr)]).unwrap();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch.clone()), Ok(batch)]),
        ));
        let plan = bound_sort_input(Arc::new(OneShotExec::new(stream)), 128 * 1024);
        assert_eq!(plan.name(), "HardCapBatchSizeExec");
        assert_eq!(plan.children()[0].name(), "OneShotExec");
        let out: Vec<RecordBatch> = execute_plan(plan, LanceExecutionOptions::default())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].column(0).len(), 2);
    }
}
