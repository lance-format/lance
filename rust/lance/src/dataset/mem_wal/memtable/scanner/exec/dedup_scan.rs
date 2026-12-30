// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemTableDedupScanExec — newest-per-PK scan over the active memtable that
//! fuses within-source dedup with the scalar predicate in a single pass.
//!
//! The active memtable is an append log, so a PK update is a later append
//! with the same key. [`super::MemTableScanExec`] pushes the filter into the
//! scan, which removes a PK's newest row *before* dedup runs — an older row
//! that still satisfies the predicate then leaks through (a "phantom").
//!
//! This exec walks rows newest-first (batches reversed, rows iterated
//! back-to-front), seeds a seen-set from the *newest* occurrence of every PK
//! regardless of the predicate (so older versions stay suppressed even when
//! the newest row fails the filter), and records the keep/drop verdict into a
//! forward-aligned mask. A single `filter_record_batch` over the original
//! batch then emits the survivors with no per-column reverse copy.

use std::collections::HashSet;
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchOptions, UInt64Array};
use arrow_schema::SchemaRef;
use arrow_select::filter::FilterBuilder;
use datafusion::common::ScalarValue;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion::prelude::Expr;
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExprRef};
use futures::Stream;
use futures::stream::{self, StreamExt, TryStreamExt};
use tokio::sync::watch;

use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::memtable::batch_store::{BatchStore, StoredBatch};
use crate::dataset::mem_wal::memtable::scanner::exec::{scan_record_batch, take_projected_columns};
use crate::dataset::mem_wal::scanner::exec::PkHashBatch;

/// Scans the active memtable newest-first and emits the newest-per-PK rows
/// that satisfy the (optional) predicate. See the module doc.
pub struct MemTableDedupScanExec {
    batch_store: Arc<BatchStore>,
    readable_count: usize,
    /// Column indices to project (into the source schema).
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    /// Column indices of the primary key in the source schema.
    pk_indices: Vec<usize>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    with_row_id: bool,
    with_row_address: bool,
    filter_predicate: Option<PhysicalExprRef>,
    /// Original filter expression, for display only.
    filter_expr: Option<Expr>,
    count_pk_index: Option<Arc<IndexStore>>,
    count_caller: Option<watch::Receiver<()>>,
}

impl Debug for MemTableDedupScanExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemTableDedupScanExec")
            .field("readable_count", &self.readable_count)
            .field("projection", &self.projection)
            .field("pk_indices", &self.pk_indices)
            .field("with_row_address", &self.with_row_address)
            .field("has_filter", &self.filter_predicate.is_some())
            .finish()
    }
}

impl MemTableDedupScanExec {
    /// Create a new fused dedup + predicate scan over the active memtable.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        batch_store: Arc<BatchStore>,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        output_schema: SchemaRef,
        pk_indices: Vec<usize>,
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
            pk_indices,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            with_row_id,
            with_row_address,
            filter_predicate,
            filter_expr,
            count_pk_index: None,
            count_caller: None,
        }
    }

    pub(crate) fn with_count_pk_index(
        mut self,
        index: Arc<IndexStore>,
        caller: Option<watch::Receiver<()>>,
    ) -> Self {
        self.count_pk_index = Some(index);
        self.count_caller = caller;
        self
    }

    fn execute_indexed_count(&self, index: Arc<IndexStore>) -> SendableRecordBatchStream {
        let store = self.batch_store.clone();
        let max_row = store.max_visible_row(self.readable_count);
        let batches = (0..self.readable_count).rev();
        let pk_indices = self.pk_indices.clone();
        let output = DedupOutput::from(self);
        let caller = self.count_caller.clone();
        let stream = stream::iter(batches)
            .then(move |batch_position| {
                let result = (|| {
                    // A filtered-out batch never reaches the count consumer.
                    // Check the caller before reading and probing each input batch.
                    if caller
                        .as_ref()
                        .is_some_and(|caller| caller.has_changed().is_err())
                    {
                        return Err(DataFusionError::Execution("WAL count stream closed".into()));
                    }
                    let stored = store.get(batch_position).ok_or_else(|| {
                        DataFusionError::Internal(format!(
                            "MemTable count prefix is missing batch {batch_position}"
                        ))
                    })?;
                    let Some(max_row) = max_row else {
                        return Ok(None);
                    };
                    let batch = scan_record_batch(&stored.data)?;
                    if batch.num_rows() == 0 {
                        return Ok(None);
                    }
                    let mut key = Vec::with_capacity(pk_indices.len());
                    output.filter_batch(&batch, stored.row_offset, |row| {
                        key.clear();
                        for &col in &pk_indices {
                            key.push(ScalarValue::try_from_array(batch.column(col), row)?);
                        }
                        // Probe at the captured prefix even if more rows have
                        // been indexed since it was read.
                        Ok(index.pk_is_newest(&key, stored.row_offset + row as u64, max_row))
                    })
                })();
                async move {
                    // A count can poll consecutive ready batches in one turn.
                    // Yield between them so cancellation is observed even if
                    // every batch produces rows.
                    tokio::task::yield_now().await;
                    result
                }
            })
            .try_filter_map(|batch| std::future::ready(Ok(batch)));
        Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            stream,
        ))
    }
}

struct DedupOutput {
    schema: SchemaRef,
    projection: Option<Vec<usize>>,
    with_row_id: bool,
    with_row_address: bool,
    predicate: Option<PhysicalExprRef>,
}

impl From<&MemTableDedupScanExec> for DedupOutput {
    fn from(exec: &MemTableDedupScanExec) -> Self {
        Self {
            schema: exec.output_schema.clone(),
            projection: exec.projection.clone(),
            with_row_id: exec.with_row_id,
            with_row_address: exec.with_row_address,
            predicate: exec.filter_predicate.clone(),
        }
    }
}

impl DedupOutput {
    fn filter_batch(
        &self,
        batch: &RecordBatch,
        row_offset: u64,
        mut is_newest: impl FnMut(usize) -> DataFusionResult<bool>,
    ) -> DataFusionResult<Option<RecordBatch>> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(None);
        }
        let predicate = self
            .predicate
            .as_ref()
            .map(|predicate| {
                predicate
                    .evaluate(batch)?
                    .into_array(rows)?
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .cloned()
                    .ok_or_else(|| {
                        DataFusionError::Internal(
                            "Filter predicate did not evaluate to boolean".to_string(),
                        )
                    })
            })
            .transpose()?;
        let mut keep = vec![false; rows];
        for row in (0..rows).rev() {
            let newest = is_newest(row)?;
            keep[row] = newest
                && predicate
                    .as_ref()
                    .is_none_or(|mask| mask.is_valid(row) && mask.value(row));
        }
        let mask = BooleanArray::from(keep);
        let row_count = mask.true_count();
        if row_count == 0 {
            return Ok(None);
        }
        // Project before filtering so a PK-only count does not copy payload
        // columns merely because they shared the source batch with a key.
        let mut columns = match &self.projection {
            Some(indices) => take_projected_columns(
                batch.columns(),
                batch.schema().fields(),
                indices,
                self.schema.as_ref(),
                rows,
            )?,
            None => batch.columns().to_vec(),
        };
        let filter = FilterBuilder::new(&mask).optimize().build();
        for column in &mut columns {
            *column = filter.filter(column.as_ref())?;
        }
        if self.with_row_id || self.with_row_address {
            let offsets = (0..rows)
                .filter(|&row| mask.value(row))
                .map(|row| row_offset + row as u64)
                .collect::<Vec<_>>();
            let offsets = Arc::new(UInt64Array::from(offsets));
            if self.with_row_id {
                columns.push(offsets.clone());
            }
            if self.with_row_address {
                columns.push(offsets);
            }
        }
        Ok(Some(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(row_count)),
        )?))
    }
}

/// Lazily deduplicates and filters the captured visible batches newest-first.
struct MemTableDedupScanStream {
    /// Visible batch handles snapshotted at `execute()`, newest first.
    batches: std::vec::IntoIter<StoredBatch>,
    /// Primary-key hashes already seen in newer batches.
    seen: HashSet<u64>,
    pk_indices: Vec<usize>,
    output: DedupOutput,
    schema: SchemaRef,
    finished: bool,
}

impl MemTableDedupScanStream {
    fn next_batch(&mut self) -> DataFusionResult<Option<RecordBatch>> {
        let Self {
            batches,
            seen,
            pk_indices,
            output,
            ..
        } = self;
        let pk_indices: &[usize] = pk_indices.as_slice();
        for stored in batches.by_ref() {
            let batch = scan_record_batch(&stored.data)?;
            if batch.num_rows() == 0 {
                continue;
            }
            let pk_hasher = PkHashBatch::new(&batch, pk_indices);
            let seen = &mut *seen;
            if let Some(emitted) = output.filter_batch(&batch, stored.row_offset, |row| {
                // Without a primary key every row counts.
                Ok(pk_indices.is_empty() || seen.insert(pk_hasher.hash_row(row)))
            })? {
                return Ok(Some(emitted));
            }
        }
        Ok(None)
    }
}

impl Stream for MemTableDedupScanStream {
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

impl RecordBatchStream for MemTableDedupScanStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl DisplayAs for MemTableDedupScanExec {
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
        let count = if self.count_pk_index.is_some() {
            ", indexed_count=true"
        } else {
            ""
        };
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "MemTableDedupScanExec: projection=[{}], with_row_id={}{}{}{}",
                projection_names.join(", "),
                self.with_row_id,
                row_addr_str,
                filter_str,
                count
            ),
            DisplayFormatType::TreeRender => write!(
                f,
                "MemTableDedupScanExec\nprojection=[{}]\nwith_row_id={}{}{}",
                projection_names.join(", "),
                self.with_row_id,
                row_addr_str,
                filter_str
            ),
        }
    }
}

impl ExecutionPlan for MemTableDedupScanExec {
    fn name(&self) -> &str {
        "MemTableDedupScanExec"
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
                "MemTableDedupScanExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        if let Some(index) = &self.count_pk_index {
            return Ok(self.execute_indexed_count(index.clone()));
        }

        // Snapshot the visible prefix (batch handles + row offsets) now, then
        // reverse for newest-first iteration. Rows are walked back-to-front
        // within each batch by `filter_batch`.
        let mut batches: Vec<StoredBatch> = self
            .batch_store
            .visible_batches(self.readable_count)
            .into_iter()
            .cloned()
            .collect();
        batches.reverse();

        Ok(Box::pin(MemTableDedupScanStream {
            batches: batches.into_iter(),
            seen: HashSet::new(),
            pk_indices: self.pk_indices.clone(),
            output: DedupOutput::from(self),
            schema: self.output_schema.clone(),
            finished: false,
        }))
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DataFusionResult<Arc<Statistics>> {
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
    use arrow_array::{BooleanArray, Int32Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::{col, lit};
    use futures::TryStreamExt;
    use lance_datafusion::planner::Planner;
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    fn source_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
        ]))
    }

    fn output_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new(
                crate::dataset::mem_wal::memtable::scanner::exec::ROW_ADDRESS_COLUMN,
                DataType::UInt64,
                true,
            ),
        ]))
    }

    /// id PK + nullable value. Each tuple is one appended row, in order.
    fn batch(rows: &[(i32, Option<i32>)]) -> RecordBatch {
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        let values: Vec<Option<i32>> = rows.iter().map(|(_, v)| *v).collect();
        RecordBatch::try_new(
            source_schema(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(values)),
            ],
        )
        .unwrap()
    }

    /// Run the exec and collect (id -> (value, rowaddr)).
    async fn run(
        store: Arc<BatchStore>,
        readable_count: usize,
        filter: Option<Expr>,
    ) -> HashMap<i32, (Option<i32>, u64)> {
        let filter_predicate = filter.map(|expr| {
            let planner = Planner::new(source_schema());
            let optimized = planner.optimize_expr(expr).unwrap();
            planner.create_physical_expr(&optimized).unwrap()
        });
        let filter_expr = None;
        let exec = MemTableDedupScanExec::new(
            store,
            readable_count,
            None,
            output_schema(),
            vec![0],
            false,
            true,
            filter_predicate,
            filter_expr,
        );
        let ctx = Arc::new(TaskContext::default());
        let batches: Vec<RecordBatch> = exec.execute(0, ctx).unwrap().try_collect().await.unwrap();

        let mut out = HashMap::new();
        for b in &batches {
            let ids = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let values = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            let addrs = b.column(2).as_any().downcast_ref::<UInt64Array>().unwrap();
            for i in 0..b.num_rows() {
                let value = (!values.is_null(i)).then(|| values.value(i));
                let prev = out.insert(ids.value(i), (value, addrs.value(i)));
                assert!(prev.is_none(), "duplicate PK {} in output", ids.value(i));
            }
        }
        out
    }

    /// Within a single batch: insert + update of one PK collapses to newest,
    /// and a predicate that the newest version fails must NOT resurrect the old.
    #[tokio::test]
    async fn within_batch_phantom_suppressed() {
        let store = Arc::new(BatchStore::with_capacity(16));
        // id=10 inserted (100) then updated to NULL, all in one batch.
        store.append(batch(&[(10, Some(100)), (10, None)])).unwrap();

        let no_filter = run(store.clone(), 1, None).await;
        assert_eq!(no_filter.len(), 1);
        assert_eq!(no_filter[&10].0, None, "newest version of id=10 is NULL");

        let not_null = run(store, 1, Some(col("value").is_not_null())).await;
        assert!(
            !not_null.contains_key(&10),
            "id=10 newest is NULL; the stale value=100 must not leak under value IS NOT NULL"
        );
    }

    /// Cross-batch dedup + predicate, mirroring the design doc worked example.
    #[tokio::test]
    async fn cross_batch_newest_per_pk_with_filter() {
        let store = Arc::new(BatchStore::with_capacity(16));
        store
            .append(batch(&[(10, Some(100)), (20, Some(200)), (10, None)]))
            .unwrap();
        store.append(batch(&[(20, Some(999)), (30, None)])).unwrap();

        // No filter: newest per PK = {10:NULL@2, 20:999@3, 30:NULL@4}.
        let all = run(store.clone(), 2, None).await;
        assert_eq!(all.len(), 3);
        assert_eq!(all[&10], (None, 2));
        assert_eq!(all[&20], (Some(999), 3));
        assert_eq!(all[&30], (None, 4));

        // value IS NOT NULL: only id=20 (newest 999) survives; 10 and 30 are
        // newest-NULL so they must be absent (no stale leak).
        let not_null = run(store, 2, Some(col("value").is_not_null())).await;
        assert_eq!(not_null.len(), 1);
        assert_eq!(not_null[&20], (Some(999), 3));
    }

    /// value IS NULL is the mirror case: a PK whose newest version is non-NULL
    /// must not leak an older NULL version.
    #[tokio::test]
    async fn is_null_predicate_no_stale_leak() {
        let store = Arc::new(BatchStore::with_capacity(16));
        // id=40 inserted NULL then updated to 400 (newest non-NULL).
        store.append(batch(&[(40, None), (40, Some(400))])).unwrap();

        let is_null = run(store, 1, Some(col("value").is_null())).await;
        assert!(
            !is_null.contains_key(&40),
            "id=40 newest is 400; the stale NULL must not leak under value IS NULL"
        );
    }

    #[tokio::test]
    async fn execute_is_lazy_and_unconsumed_batches_are_not_touched() {
        let store = Arc::new(BatchStore::with_capacity(32));
        for i in 0..20 {
            store.append(batch(&[(i, Some(i))])).unwrap();
        }
        let (predicate, evaluations) = CountingPredicate::instrumented(true, None);
        let exec = MemTableDedupScanExec::new(
            store,
            20,
            None,
            output_schema(),
            vec![0],
            false,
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

        // Newest batch first: only id=19 is evaluated and emitted.
        let first = stream.try_next().await.unwrap().unwrap();
        let ids = first
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.values(), &[19]);
        assert_eq!(evaluations.load(Ordering::SeqCst), 1);

        let second = stream.try_next().await.unwrap().unwrap();
        let ids = second
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(ids.values(), &[18]);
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
        let store = Arc::new(BatchStore::with_capacity(8));
        for i in 0..3 {
            store.append(batch(&[(i, Some(i))])).unwrap();
        }
        // First batch succeeds, second batch fails.
        let (predicate, evaluations) = CountingPredicate::instrumented(true, Some(2));
        let exec = MemTableDedupScanExec::new(
            store,
            3,
            None,
            output_schema(),
            vec![0],
            false,
            true,
            Some(predicate),
            None,
        );
        let ctx = Arc::new(TaskContext::default());
        let mut stream = exec.execute(0, ctx).unwrap();
        assert!(stream.try_next().await.unwrap().is_some());
        let error = stream.try_next().await.unwrap_err();
        assert!(
            error.to_string().contains("counting predicate failure"),
            "{error}"
        );
        assert_eq!(evaluations.load(Ordering::SeqCst), 2);
        assert!(
            stream.try_next().await.unwrap().is_none(),
            "the stream must stay finished after an error"
        );
        assert_eq!(evaluations.load(Ordering::SeqCst), 2);
    }

    fn tombstone_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new("_tombstone", DataType::Boolean, false),
        ]))
    }

    fn tombstone_batch(rows: &[(i32, Option<i32>, bool)]) -> RecordBatch {
        let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
        let values: Vec<Option<i32>> = rows.iter().map(|(_, value, _)| *value).collect();
        let tombstones: Vec<bool> = rows.iter().map(|(_, _, tomb)| *tomb).collect();
        RecordBatch::try_new(
            tombstone_schema(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(values)),
                Arc::new(BooleanArray::from(tombstones)),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn full_consume_over_20_batches_matches_latest_tombstone_filter_and_row_ids() {
        let source_schema = tombstone_schema();
        let out_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
            Field::new("_rowid", DataType::UInt64, true),
            Field::new("_rowaddr", DataType::UInt64, true),
        ]));
        let store = Arc::new(BatchStore::with_capacity(32));
        // Latest (position, value, tombstone) per PK over every appended row.
        let mut latest: HashMap<i32, (u64, Option<i32>, bool)> = HashMap::new();
        let mut batches: Vec<Vec<(i32, Option<i32>, bool)>> = Vec::new();
        let mut offsets = Vec::new();
        for b in 0..20i32 {
            let mut rows = vec![
                // Repeatedly rewrites keys 0..4 across batches.
                (b % 5, Some(b), false),
                // A unique key per batch.
                (100 + b, Some(b * 10), false),
            ];
            if b == 3 {
                rows.push((200, Some(7), false));
            }
            if b == 15 {
                // Older live value for 200 must stay suppressed by this tombstone.
                rows.push((200, None, true));
            }
            if b == 18 {
                // Same-batch update order: this tombstone is newer than row 0's id=3.
                rows.push((3, None, true));
            }
            if b == 19 {
                // Same-batch update order: this value is newer than row 0's id=4.
                rows.push((4, Some(999), false));
            }
            let (_, offset, _) = store.append(tombstone_batch(&rows)).unwrap();
            offsets.push(offset);
            for (row, &(id, value, tombstone)) in rows.iter().enumerate() {
                latest.insert(id, (offset + row as u64, value, tombstone));
            }
            batches.push(rows);
        }

        let planner = Planner::new(source_schema);
        let filter_expr = col("_tombstone")
            .eq(lit(false))
            .and(col("value").gt_eq(lit(5)));
        let optimized = planner.optimize_expr(filter_expr).unwrap();
        let predicate = planner.create_physical_expr(&optimized).unwrap();
        let exec = MemTableDedupScanExec::new(
            store,
            20,
            Some(vec![0, 1]),
            out_schema,
            vec![0],
            true,
            true,
            Some(predicate),
            None,
        );
        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let emitted: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut actual = Vec::new();
        for batch in &emitted {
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

        let mut expected = Vec::new();
        for (b, rows) in batches.iter().enumerate().rev() {
            for (row, &(id, value, tombstone)) in rows.iter().enumerate() {
                let position = offsets[b] + row as u64;
                if latest[&id].0 == position && !tombstone && value.is_some_and(|value| value >= 5)
                {
                    expected.push((id, value, position));
                }
            }
        }
        assert_eq!(actual, expected);
        assert!(!actual.iter().any(|(id, _, _)| *id == 3 || *id == 200));
        assert!(
            actual
                .iter()
                .any(|(id, value, _)| *id == 4 && *value == Some(999))
        );
    }
}
