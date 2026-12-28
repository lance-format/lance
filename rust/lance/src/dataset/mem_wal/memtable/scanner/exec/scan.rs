// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemTableScanExec - Full table scan with MVCC visibility filtering.

use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::{Array, BooleanArray, RecordBatch, UInt64Array};
use arrow_schema::SchemaRef;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion::prelude::Expr;
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExprRef};
use futures::Stream;

use crate::dataset::blob::prepared_blob_batch_to_descriptors;
use crate::dataset::mem_wal::memtable::batch_store::{BatchStore, StoredBatch};
use crate::dataset::mem_wal::memtable::scanner::exec::take_projected_columns;

/// Column name for row address (consistent with base table scanner).
pub const ROW_ADDRESS_COLUMN: &str = "_rowaddr";

/// ExecutionPlan node that scans the readable prefix of a MemTable.
///
/// Returns only the batches at `batch_position < readable_count`.
///
/// Supports filter pushdown for efficient predicate evaluation during scan.
pub struct MemTableScanExec {
    batch_store: Arc<BatchStore>,
    readable_count: usize,
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    /// Schema of the source data (before projection), used for filter evaluation.
    source_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// Whether to include _rowid column (row position) in output.
    with_row_id: bool,
    /// Whether to include _rowaddr column (row position, same as _rowid but different name).
    with_row_address: bool,
    /// Optional filter predicate (physical expression).
    filter_predicate: Option<PhysicalExprRef>,
    /// Original filter expression for display purposes.
    filter_expr: Option<Expr>,
}

impl Debug for MemTableScanExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemTableScanExec")
            .field("readable_count", &self.readable_count)
            .field("projection", &self.projection)
            .field("with_row_id", &self.with_row_id)
            .field("with_row_address", &self.with_row_address)
            .field("has_filter", &self.filter_predicate.is_some())
            .finish()
    }
}

impl MemTableScanExec {
    /// Create a new MemTableScanExec without filter.
    ///
    /// # Arguments
    ///
    /// * `batch_store` - Lock-free batch store containing data
    /// * `readable_count` - Exclusive count of batch positions this scan may read
    /// * `projection` - Optional column indices to project
    /// * `output_schema` - Schema after projection (should include _rowid/_rowaddr if requested)
    /// * `with_row_id` - Whether to include _rowid column (row position)
    pub fn new(
        batch_store: Arc<BatchStore>,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        output_schema: SchemaRef,
        with_row_id: bool,
    ) -> Self {
        Self::with_filter(
            batch_store,
            readable_count,
            projection,
            output_schema.clone(),
            output_schema,
            with_row_id,
            false, // with_row_address
            None,
            None,
        )
    }

    /// Create a new MemTableScanExec with optional filter pushdown.
    ///
    /// # Arguments
    ///
    /// * `batch_store` - Lock-free batch store containing data
    /// * `readable_count` - Exclusive count of batch positions this scan may read
    /// * `projection` - Optional column indices to project
    /// * `output_schema` - Schema after projection (should include _rowid/_rowaddr if requested)
    /// * `source_schema` - Schema of source data (before projection), used for filter evaluation
    /// * `with_row_id` - Whether to include _rowid column (row position)
    /// * `with_row_address` - Whether to include _rowaddr column (row position, for LSM scanner)
    /// * `filter_predicate` - Optional physical expression for filtering
    /// * `filter_expr` - Optional logical expression for display
    #[allow(clippy::too_many_arguments)]
    pub fn with_filter(
        batch_store: Arc<BatchStore>,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        output_schema: SchemaRef,
        source_schema: SchemaRef,
        with_row_id: bool,
        with_row_address: bool,
        filter_predicate: Option<PhysicalExprRef>,
        filter_expr: Option<Expr>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(output_schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        Self {
            batch_store,
            readable_count,
            projection,
            output_schema,
            source_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            with_row_id,
            with_row_address,
            filter_predicate,
            filter_expr,
        }
    }
}

/// Lazily scans, filters, and projects the captured visible batches in order.
struct MemTableScanStream {
    /// Visible batch handles snapshotted at `execute()`.
    batches: std::vec::IntoIter<StoredBatch>,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
    with_row_id: bool,
    with_row_address: bool,
    filter_predicate: Option<PhysicalExprRef>,
    finished: bool,
}

impl MemTableScanStream {
    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let Self {
            batches,
            projection,
            schema,
            with_row_id,
            with_row_address,
            filter_predicate,
            ..
        } = self;
        let schema: &SchemaRef = schema;
        let projection: &Option<Vec<usize>> = projection;
        let filter_predicate: &Option<PhysicalExprRef> = filter_predicate;
        let with_row_id = *with_row_id;
        let with_row_address = *with_row_address;
        let need_row_offsets = with_row_id || with_row_address;
        for stored in batches.by_ref() {
            let batch = prepared_blob_batch_to_descriptors(&stored.data)
                .map_err(|error| DataFusionError::External(Box::new(error)))?;
            // Apply filter first (on unprojected data).
            let (filtered_batch, filtered_row_offsets) = if let Some(predicate) = filter_predicate {
                let filter_array = predicate.evaluate(&batch)?.into_array(batch.num_rows())?;
                let Some(filter_array) = filter_array.as_any().downcast_ref::<BooleanArray>()
                else {
                    return Err(DataFusionError::Internal(
                        "Filter predicate did not evaluate to boolean".to_string(),
                    ));
                };
                let filtered = arrow_select::filter::filter_record_batch(&batch, filter_array)?;
                let row_offsets = if need_row_offsets {
                    let mut offsets = Vec::with_capacity(filtered.num_rows());
                    for (i, valid) in filter_array.iter().enumerate() {
                        if valid.unwrap_or(false) {
                            offsets.push(stored.row_offset + i as u64);
                        }
                    }
                    offsets
                } else {
                    vec![]
                };
                (filtered, row_offsets)
            } else {
                let row_offsets = if need_row_offsets {
                    (0..batch.num_rows() as u64)
                        .map(|i| stored.row_offset + i)
                        .collect()
                } else {
                    vec![]
                };
                (batch, row_offsets)
            };

            // Skip empty batches after filtering.
            if filtered_batch.num_rows() == 0 {
                continue;
            }

            // Apply projection. `indices` name whole top-level columns; a
            // projected struct leaf is narrowed against `schema`.
            let mut columns: Vec<Arc<dyn Array>> = if let Some(indices) = projection {
                let batch_schema = filtered_batch.schema();
                take_projected_columns(
                    filtered_batch.columns(),
                    batch_schema.fields(),
                    indices,
                    schema.as_ref(),
                    filtered_batch.num_rows(),
                )?
            } else {
                filtered_batch.columns().to_vec()
            };

            // Add _rowid column if requested.
            if with_row_id {
                columns.push(Arc::new(UInt64Array::from(filtered_row_offsets.clone())));
            }

            // Add _rowaddr column if requested (same value as _rowid, different name).
            if with_row_address {
                columns.push(Arc::new(UInt64Array::from(filtered_row_offsets)));
            }

            return RecordBatch::try_new(schema.clone(), columns)
                .map(Some)
                .map_err(DataFusionError::from);
        }
        Ok(None)
    }
}

impl Stream for MemTableScanStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        match self.next_batch() {
            Ok(Some(batch)) => Poll::Ready(Some(Ok(batch))),
            Ok(None) => {
                self.finished = true;
                Poll::Ready(None)
            }
            Err(error) => {
                // End the stream after an error so a later poll cannot keep
                // scanning batches past the failed one.
                self.finished = true;
                Poll::Ready(Some(Err(error)))
            }
        }
    }
}

impl RecordBatchStream for MemTableScanStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl DisplayAs for MemTableScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        let projection_names: Vec<&str> = self
            .output_schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        let filter_str = self
            .filter_expr
            .as_ref()
            .map(|e| format!(", filter={}", e))
            .unwrap_or_default();
        let row_addr_str = if self.with_row_address {
            ", with_row_address=true"
        } else {
            ""
        };
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "MemTableScanExec: projection=[{}], with_row_id={}{}{}",
                    projection_names.join(", "),
                    self.with_row_id,
                    row_addr_str,
                    filter_str
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "MemTableScanExec\nprojection=[{}]\nwith_row_id={}{}{}",
                    projection_names.join(", "),
                    self.with_row_id,
                    row_addr_str,
                    filter_str
                )
            }
        }
    }
}

impl ExecutionPlan for MemTableScanExec {
    fn name(&self) -> &str {
        "MemTableScanExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        apply_expression_roots(&self.filter_predicate, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(datafusion::error::DataFusionError::Internal(
                "MemTableScanExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        // Snapshot the visible prefix (batch handles + row offsets) now; all
        // per-batch work is deferred to the stream.
        let batches: Vec<StoredBatch> = self
            .batch_store
            .visible_batches(self.readable_count)
            .into_iter()
            .cloned()
            .collect();
        let _ = &self.source_schema;

        Ok(Box::pin(MemTableScanStream {
            batches: batches.into_iter(),
            projection: self.projection.clone(),
            schema: self.output_schema.clone(),
            with_row_id: self.with_row_id,
            with_row_address: self.with_row_address,
            filter_predicate: self.filter_predicate.clone(),
            finished: false,
        }))
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DataFusionResult<Arc<Statistics>> {
        // Report statistics as Absent to avoid DataFusion analysis bugs
        // with selectivity calculation on in-memory tables.
        Ok(Arc::new(Statistics {
            num_rows: Precision::Absent,
            total_byte_size: Precision::Absent,
            column_statistics: Statistics::unknown_column(&self.schema()),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::CountingPredicate;
    use super::*;
    use arrow_array::{BooleanArray, Int32Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use datafusion::prelude::{col, lit};
    use futures::TryStreamExt;
    use lance_datafusion::planner::Planner;
    use std::sync::atomic::Ordering;

    fn create_test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &Schema, start_id: i32, count: usize) -> RecordBatch {
        let ids: Vec<i32> = (start_id..start_id + count as i32).collect();
        let names: Vec<String> = ids.iter().map(|id| format!("name_{}", id)).collect();

        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(names)),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_scan_exec_basic() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let batch = create_test_batch(&schema, 0, 10);
        batch_store.append(batch).unwrap();

        // Batch is at position 0, max_readable=0 means position 0 is visible
        let exec = MemTableScanExec::new(batch_store, 1, None, schema, false);

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 10);
    }

    #[tokio::test]
    async fn test_scan_exec_visibility() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Insert 3 batches at positions 0, 1, 2
        batch_store
            .append(create_test_batch(&schema, 0, 10))
            .unwrap();
        batch_store
            .append(create_test_batch(&schema, 10, 10))
            .unwrap();
        batch_store
            .append(create_test_batch(&schema, 20, 10))
            .unwrap();

        // readable_count=1 means positions 0 and 1 are visible (2 batches)
        let exec = MemTableScanExec::new(batch_store.clone(), 2, None, schema.clone(), false);
        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        assert_eq!(batches.len(), 2);
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 20);
    }

    #[tokio::test]
    async fn test_scan_exec_projection() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let batch = create_test_batch(&schema, 0, 10);
        batch_store.append(batch).unwrap();

        // Project only "id" column (index 0)
        let projected_schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let exec = MemTableScanExec::new(batch_store, 1, Some(vec![0]), projected_schema, false);

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_columns(), 1);
        assert_eq!(batches[0].schema().field(0).name(), "id");
    }

    #[tokio::test]
    async fn test_scan_exec_empty() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Empty store with max_readable=0 should return no batches
        let exec = MemTableScanExec::new(batch_store, 1, None, schema, false);

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        assert!(batches.is_empty());
    }

    #[tokio::test]
    async fn test_scan_exec_statistics() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        batch_store
            .append(create_test_batch(&schema, 0, 10))
            .unwrap();
        batch_store
            .append(create_test_batch(&schema, 10, 20))
            .unwrap();

        // max_readable=1 means positions 0 and 1 are visible
        let exec = MemTableScanExec::new(batch_store, 2, None, schema, false);

        let stats = StatisticsContext::new()
            .compute(&exec, &StatisticsArgs::new())
            .unwrap();
        // Statistics are Absent to avoid DataFusion analysis bugs
        assert_eq!(stats.num_rows, Precision::Absent);
        assert_eq!(stats.column_statistics.len(), exec.schema().fields().len());
    }

    /// A union merges its inputs' statistics column by column, so a memtable
    /// scan planned beside another read (as an LSM read plans one beside the
    /// base table) must report an entry for every output column.
    #[tokio::test]
    async fn test_scan_exec_statistics_merge_under_union() {
        use datafusion::physical_plan::empty::EmptyExec;
        use datafusion::physical_plan::union::UnionExec;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        batch_store
            .append(create_test_batch(&schema, 0, 10))
            .unwrap();
        let scan: Arc<dyn ExecutionPlan> =
            Arc::new(MemTableScanExec::new(batch_store, 1, None, schema, false));
        let other: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(scan.schema()));

        let union = UnionExec::try_new(vec![scan, other]).unwrap();
        StatisticsContext::new()
            .compute(union.as_ref(), &StatisticsArgs::new())
            .unwrap();
    }

    #[tokio::test]
    async fn test_scan_exec_with_row_id() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Insert 2 batches: first with 5 rows, second with 3 rows
        batch_store
            .append(create_test_batch(&schema, 0, 5))
            .unwrap();
        batch_store
            .append(create_test_batch(&schema, 5, 3))
            .unwrap();

        // Schema with _rowid column
        let schema_with_rowid = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("_rowid", DataType::UInt64, true),
        ]));

        let exec = MemTableScanExec::new(batch_store, 2, None, schema_with_rowid, true);

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        assert_eq!(batches.len(), 2);

        // First batch should have row_ids 0-4
        let row_ids_1 = batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(row_ids_1.len(), 5);
        assert_eq!(row_ids_1.value(0), 0);
        assert_eq!(row_ids_1.value(4), 4);

        // Second batch should have row_ids 5-7
        let row_ids_2 = batches[1]
            .column(2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(row_ids_2.len(), 3);
        assert_eq!(row_ids_2.value(0), 5);
        assert_eq!(row_ids_2.value(2), 7);
    }

    #[tokio::test]
    async fn execute_is_lazy_and_unconsumed_batches_are_not_touched() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(32));
        for batch_idx in 0..20 {
            batch_store
                .append(create_test_batch(&schema, batch_idx * 2, 2))
                .unwrap();
        }
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("_rowid", DataType::UInt64, true),
            Field::new("_rowaddr", DataType::UInt64, true),
        ]));
        let (predicate, evaluations) = CountingPredicate::instrumented(true, None);
        let exec = MemTableScanExec::with_filter(
            batch_store,
            20,
            None,
            out_schema,
            schema,
            true,
            true,
            Some(predicate),
            None,
        );
        let ctx = Arc::new(TaskContext::default());
        let mut stream = exec.execute(0, ctx).unwrap();
        assert_eq!(
            evaluations.load(Ordering::SeqCst),
            0,
            "execute() must not evaluate any batch"
        );

        let first = stream.try_next().await.unwrap().unwrap();
        let ids = first
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let row_ids = first
            .column_by_name("_rowid")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(ids.values(), &[0, 1]);
        assert_eq!(row_ids.values(), &[0, 1]);
        assert_eq!(evaluations.load(Ordering::SeqCst), 1);

        let second = stream.try_next().await.unwrap().unwrap();
        let ids = second
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let row_ids = second
            .column_by_name("_rowid")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(ids.values(), &[2, 3]);
        assert_eq!(row_ids.values(), &[2, 3]);
        assert_eq!(evaluations.load(Ordering::SeqCst), 2);

        drop(stream);
        assert_eq!(
            evaluations.load(Ordering::SeqCst),
            2,
            "dropping the stream must leave the remaining 18 batches unread"
        );
    }

    #[tokio::test]
    async fn batch_errors_surface_from_the_stream_and_end_it() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        for batch_idx in 0..3 {
            batch_store
                .append(create_test_batch(&schema, batch_idx * 2, 2))
                .unwrap();
        }
        let (predicate, evaluations) = CountingPredicate::instrumented(true, Some(1));
        let exec = MemTableScanExec::with_filter(
            batch_store,
            3,
            None,
            schema.clone(),
            schema,
            false,
            false,
            Some(predicate),
            None,
        );
        let ctx = Arc::new(TaskContext::default());
        let mut stream = exec.execute(0, ctx).unwrap();
        let error = stream.try_next().await.unwrap_err();
        assert!(
            error.to_string().contains("counting predicate failure"),
            "{error}"
        );
        assert_eq!(evaluations.load(Ordering::SeqCst), 1);
        assert!(
            stream.try_next().await.unwrap().is_none(),
            "the stream must stay finished after an error"
        );
        assert_eq!(evaluations.load(Ordering::SeqCst), 1);
    }

    fn filtered_scan_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new("_tombstone", DataType::Boolean, false),
        ]))
    }

    fn filtered_scan_batch(rows: &[(i32, Option<i32>, bool)]) -> RecordBatch {
        let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
        let values: Vec<Option<i32>> = rows.iter().map(|(_, value, _)| *value).collect();
        let tombstones: Vec<bool> = rows.iter().map(|(_, _, tomb)| *tomb).collect();
        RecordBatch::try_new(
            filtered_scan_schema(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(values)),
                Arc::new(BooleanArray::from(tombstones)),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn full_consume_over_20_batches_matches_forward_order_filter_and_row_ids() {
        let source_schema = filtered_scan_schema();
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new("_rowid", DataType::UInt64, true),
            Field::new("_rowaddr", DataType::UInt64, true),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(32));
        let mut expected = Vec::new();
        for b in 0..20i32 {
            let rows = vec![
                (b * 4, Some(b), false),
                (b * 4 + 1, Some(b * 10), false),
                (b * 4 + 2, Some(999), true),
                (b * 4 + 3, None, false),
            ];
            let (_, offset, _) = batch_store.append(filtered_scan_batch(&rows)).unwrap();
            for (row, &(id, value, tombstone)) in rows.iter().enumerate() {
                let position = offset + row as u64;
                if !tombstone && value.is_some_and(|value| value >= 5) {
                    expected.push((id, value, position));
                }
            }
        }

        let planner = Planner::new(source_schema);
        let filter_expr = col("_tombstone")
            .eq(lit(false))
            .and(col("value").gt_eq(lit(5)));
        let optimized = planner.optimize_expr(filter_expr).unwrap();
        let predicate = planner.create_physical_expr(&optimized).unwrap();
        let exec = MemTableScanExec::with_filter(
            batch_store,
            20,
            Some(vec![0, 1]),
            out_schema,
            filtered_scan_schema(),
            true,
            true,
            Some(predicate),
            None,
        );
        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut actual = Vec::new();
        for batch in &batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let values = batch
                .column_by_name("value")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let row_ids = batch
                .column_by_name("_rowid")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let row_addrs = batch
                .column_by_name("_rowaddr")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                assert_eq!(row_ids.value(row), row_addrs.value(row));
                let value = (!values.is_null(row)).then(|| values.value(row));
                actual.push((ids.value(row), value, row_ids.value(row)));
            }
        }
        assert_eq!(actual, expected);
    }
}
