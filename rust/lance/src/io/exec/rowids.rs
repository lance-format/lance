// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, OnceLock};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array, cast::AsArray, types::UInt64Type};
use arrow_schema::{Schema, SchemaRef};
use datafusion::common::ColumnStatistics;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ChildStats;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_plan::Statistics;
use datafusion_physical_plan::execution_plan::CardinalityEffect;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt};
use lance_core::{
    Error as LanceError, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, ROW_OFFSET, ROW_OFFSET_FIELD,
    Result as LanceResult,
};
use lance_table::rowids::RowIdIndex;

use crate::Dataset;
use crate::dataset::rowids::get_row_id_index;
use crate::utils::future::SharedPrerequisite;

/// Add a `_rowaddr` column to a stream of record batches that have a `_rowid`.
///
/// It's generally more efficient to scan the `_rowaddr` column, but this can be
/// useful when reading secondary indices, which only have the `_rowid` column.
#[derive(Clone)]
pub struct AddRowAddrExec {
    input: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    /// Task to get the rowid index. Is not initialized until the first call to
    /// `execute`.
    row_id_index: OnceLock<Arc<SharedPrerequisite<Option<Arc<RowIdIndex>>>>>,
    /// Position in the input schema where the rowids are located
    rowid_pos: usize,
    /// Position in the output schema where to insert the row address
    rowaddr_pos: usize,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,

    metrics: ExecutionPlanMetricsSet,
}

impl std::fmt::Debug for AddRowAddrExec {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("AddRowAddrExec")
            .field("input", &self.input)
            .field("dataset", &self.dataset)
            .field("rowid_pos", &self.rowid_pos)
            .field("rowaddr_pos", &self.rowaddr_pos)
            .field("output_schema", &self.output_schema)
            .field("properties", &self.properties)
            .finish()
    }
}

impl AddRowAddrExec {
    /// Create a new AddRowAddrExec node.
    ///
    /// This adds a `_rowaddr` column to streams where there is a `_rowid`
    /// column.
    ///
    /// # Errors
    ///
    /// If the `_rowid` field is not found in the input schema.
    ///
    /// # Arguments
    /// * `input` - The input plan to add row addresses to.
    /// * `dataset` - The dataset to get the row id index from.
    /// * `rowaddr_pos` - The position in the output schema where to insert the row address.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
        rowaddr_pos: usize,
    ) -> Result<Self> {
        // Need to know the physical position of the row id field, so we don't
        // have to do a schema lookup for every batch.
        let input_schema = input.schema();
        let rowid_pos = input_schema
            .fields()
            .iter()
            .position(|f| f.name() == ROW_ID)
            .ok_or_else(|| {
                DataFusionError::Internal("rowid field not found in input schema".into())
            })?;

        let mut fields = input_schema.fields().iter().cloned().collect::<Vec<_>>();
        fields.insert(rowaddr_pos, Arc::new(ROW_ADDR_FIELD.clone()));
        let output_schema = Arc::new(Schema::new_with_metadata(
            fields,
            input_schema.metadata().clone(),
        ));

        let row_id_index = OnceLock::new();

        // Is just a simple projections, so it inherits the partitioning and
        // execution mode from parent.
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(output_schema.clone())),
        );

        Ok(Self {
            input,
            dataset,
            row_id_index,
            rowid_pos,
            rowaddr_pos,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    fn compute_row_addrs(
        row_ids: &ArrayRef,
        row_id_index: Option<&RowIdIndex>,
    ) -> Result<ArrayRef> {
        let row_id_values = row_ids.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
            DataFusionError::Internal("AddRowAddrExec: rowid column is not a UInt64Array".into())
        })?;
        if let Some(row_id_index) = row_id_index {
            if row_id_values.null_count() > 0 {
                let mut builder = arrow::array::UInt64Builder::with_capacity(row_id_values.len());
                for rowid in row_id_values.iter() {
                    if let Some(rowid) = rowid {
                        if let Some(row_addr) =
                            row_id_index.get(rowid).map_err(DataFusionError::from)?
                        {
                            builder.append_value(row_addr.into());
                        } else {
                            return Err(DataFusionError::Internal(format!(
                                "AddRowAddrExec: rowid not found in index: {}",
                                rowid
                            )));
                        }
                    } else {
                        builder.append_null();
                    }
                }
                Ok(Arc::new(builder.finish()))
            } else {
                // Fast path - no branching for null values
                let mut rowaddrs: Vec<u64> = Vec::with_capacity(row_id_values.len());
                for rowid in row_id_values.values() {
                    if let Some(row_addr) =
                        row_id_index.get(*rowid).map_err(DataFusionError::from)?
                    {
                        rowaddrs.push(row_addr.into());
                    } else {
                        return Err(DataFusionError::Internal(format!(
                            "AddRowAddrExec: rowid not found in index: {}",
                            rowid
                        )));
                    }
                }
                Ok(Arc::new(UInt64Array::from(rowaddrs)))
            }
        } else {
            // No index, then we should just copy the rowids
            Ok(row_ids.clone())
        }
    }

    fn do_execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let index_prereq = self
            .row_id_index
            .get_or_init(|| {
                let dataset = self.dataset.clone();
                let fut = async move { get_row_id_index(dataset.as_ref()).await };
                SharedPrerequisite::spawn(fut)
            })
            .clone();

        let input_stream = self.input.execute(partition, context)?;

        let rowid_pos = self.rowid_pos;
        let rowaddr_pos = self.rowaddr_pos;
        let output_schema = self.output_schema.clone();
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let elapsed_compute = baseline.elapsed_compute().clone();
        let stream = input_stream.then(move |batch_result| {
            let output_schema = output_schema.clone();
            let index_prereq = index_prereq.clone();
            let elapsed_compute = elapsed_compute.clone();
            async move {
                let batch = batch_result?;
                index_prereq.wait_ready().await?;
                let row_id_index = index_prereq.get_ready();
                let index_ref = row_id_index.as_deref();

                let _t = elapsed_compute.timer();
                let row_addr = Self::compute_row_addrs(batch.column(rowid_pos), index_ref)?;

                let mut columns = Vec::with_capacity(batch.num_columns() + 1);
                let existing_columns = batch.columns();
                columns.extend_from_slice(&existing_columns[..rowaddr_pos]);
                columns.push(row_addr);
                columns.extend_from_slice(&existing_columns[rowaddr_pos..]);

                Ok(RecordBatch::try_new(output_schema.clone(), columns)?)
            }
        });
        let stream = stream.map(move |batch| {
            let poll = baseline.record_poll(std::task::Poll::Ready(Some(batch)));
            match poll {
                std::task::Poll::Ready(Some(b)) => b,
                _ => unreachable!("record_poll preserves Ready(Some) input"),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            stream,
        )))
    }
}

impl DisplayAs for AddRowAddrExec {
    fn fmt_as(
        &self,
        _format_type: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        write!(f, "AddRowAddrExec")
    }
}

impl ExecutionPlan for AddRowAddrExec {
    fn name(&self) -> &str {
        "AddRowAddrExec"
    }

    fn schema(&self) -> Arc<Schema> {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // We aren't doing much work here, best to avoid the thread overhead
        vec![false]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            Err(DataFusionError::Internal(
                "AddRowAddrExec: invalid number of children".into(),
            ))
        } else {
            Ok(Arc::new(Self::try_new(
                children.into_iter().next().unwrap(),
                self.dataset.clone(),
                self.rowaddr_pos,
            )?))
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let this = self.clone();
        let stream = futures::stream::once(async move { this.do_execute(partition, context) });
        let stream = stream.try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let mut stats = Statistics::clone(&input_stats[0]);

        let row_id_col_stats = stats.column_statistics.get(self.rowid_pos).ok_or_else(|| {
            DataFusionError::Internal("RowAddrExec: rowid column stats not found".into())
        })?;
        let row_addr_col_stats = ColumnStatistics {
            null_count: row_id_col_stats.null_count,
            distinct_count: row_id_col_stats.distinct_count,
            sum_value: Precision::Absent,
            max_value: Precision::Absent,
            min_value: Precision::Absent,
            byte_size: Precision::Absent,
        };

        let base_size = std::mem::size_of::<UInt64Array>();
        // Buffer size is the number of rows times 8 bytes per row, but there
        // is a minimum size of 64 bytes.
        let mut added_byte_size = stats
            .num_rows
            .map(|n| n * 8)
            .add(&Precision::Exact(base_size));
        if row_id_col_stats
            .null_count
            .get_value()
            .map(|v| *v > 0)
            .unwrap_or_default()
        {
            // Account for null buffer.
            added_byte_size = added_byte_size.add(&stats.num_rows.map(|n| n.div_ceil(8).max(64)));
        }
        stats.total_byte_size = stats.total_byte_size.add(&added_byte_size);
        stats
            .column_statistics
            .insert(self.rowaddr_pos, row_addr_col_stats);

        Ok(Arc::new(stats))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
}

/// Add a `_rowoffset` column to a stream of record batches that have a `_rowaddr` column.
///
/// The row offset is the number of rows between the current row and the first row in the dataset.
#[derive(Clone, Debug)]
pub struct AddRowOffsetExec {
    input: Arc<dyn ExecutionPlan>,
    row_addr_pos: usize,
    dataset: Arc<Dataset>,
    properties: Arc<PlanProperties>,
}

impl AddRowOffsetExec {
    fn internal_new(input: Arc<dyn ExecutionPlan>, dataset: Arc<Dataset>) -> LanceResult<Self> {
        let input_schema = input.schema();
        let row_addr_pos = input_schema.index_of(ROW_ADDR).map_err(|_| {
            LanceError::internal(format!("Input plan does not have a {} column", ROW_ADDR))
        })?;

        if input_schema.field_with_name(ROW_OFFSET).is_ok() {
            return Err(LanceError::internal(format!(
                "Input plan already has a {} column",
                ROW_OFFSET
            )));
        }

        let mut fields = input.schema().fields().iter().cloned().collect::<Vec<_>>();
        fields.push(Arc::new(ROW_OFFSET_FIELD.clone()));
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            input.schema().metadata().clone(),
        ));

        let new_eq_props =
            EquivalenceProperties::new(schema).extend(input.properties().eq_properties.clone())?;
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(new_eq_props),
        );

        Ok(Self {
            input,
            row_addr_pos,
            dataset,
            properties,
        })
    }

    pub async fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
    ) -> LanceResult<Self> {
        Self::internal_new(input, dataset)
    }

    pub async fn compute_row_offset_array(
        row_addr: &ArrayRef,
        dataset: Arc<Dataset>,
    ) -> Result<ArrayRef> {
        let mut lookup = dataset.table_view().row_offset_lookup();
        Ok(Arc::new(
            lookup
                .compute(row_addr.as_primitive::<UInt64Type>())
                .await?,
        ))
    }
}

impl DisplayAs for AddRowOffsetExec {
    fn fmt_as(
        &self,
        _format_type: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        write!(f, "AddRowOffsetExec")
    }
}

impl ExecutionPlan for AddRowOffsetExec {
    fn name(&self) -> &str {
        "AddRowOffsetExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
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
    ) -> Result<Arc<Statistics>> {
        let mut stats = Statistics::clone(&input_stats[0]);
        stats
            .column_statistics
            .push(ColumnStatistics::new_unknown());
        // The input's byte count excludes the appended row-offset array.
        stats.total_byte_size = Precision::Absent;
        Ok(Arc::new(stats))
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            Err(DataFusionError::Internal(
                "AddRowOffsetExec: invalid number of children".into(),
            ))
        } else {
            Ok(Arc::new(Self::internal_new(
                children.into_iter().next().unwrap(),
                self.dataset.clone(),
            )?))
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context)?;
        let schema = self.schema();
        let row_addr_pos = self.row_addr_pos;
        let lookup = self.dataset.table_view().row_offset_lookup();
        let stream =
            futures::stream::try_unfold((input_stream, lookup), move |(mut input, mut lookup)| {
                let schema = schema.clone();
                async move {
                    let Some(batch) = input.try_next().await? else {
                        return Ok(None);
                    };
                    let row_addr = batch.column(row_addr_pos).as_primitive::<UInt64Type>();
                    let mut columns = batch.columns().to_vec();
                    columns.push(Arc::new(lookup.compute(row_addr).await?));
                    let batch = RecordBatch::try_new(schema, columns)?;
                    Ok(Some((batch, (input, lookup))))
                }
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

#[cfg(test)]
mod test {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{Int32Array, RecordBatchIterator, record_batch};
    use arrow_schema::{DataType, Field};
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use datafusion::{datasource::memory::MemorySourceConfig, prelude::SessionContext};
    use futures::TryStreamExt;
    use lance_core::utils::address::RowAddress;
    use lance_core::{ROW_ADDR, ROW_ID_FIELD};
    use lance_datafusion::exec::OneShotExec;
    use lance_io::storage::BackendWrapper;
    use lance_table::io::deletion::DELETIONS_DIR;
    use rstest::rstest;

    use crate::dataset::WriteParams;

    use super::*;

    async fn apply_to_batch(batch: RecordBatch, dataset: Arc<Dataset>) -> Result<RecordBatch> {
        let memory_exec = OneShotExec::from_batch(batch);
        let exec = AddRowAddrExec::try_new(Arc::new(memory_exec), dataset, 0)?;
        let session = SessionContext::new();
        let task_ctx = session.task_ctx();
        let stream = exec.execute(0, task_ctx)?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        assert_eq!(batches.len(), 1);
        Ok(batches.into_iter().next().unwrap())
    }

    #[tokio::test]
    async fn test_address_style_ids() {
        // Creating a dataset with no stable row ids means that the row address
        // will be the same as the row id.
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let reader = RecordBatchIterator::new(vec![], schema.clone());
        let dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dataset = Arc::new(dataset);

        let rowids = Arc::new(UInt64Array::from(vec![1, 2, 3]));
        let schema = Schema::new(vec![ROW_ID_FIELD.clone()]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![rowids.clone()]).unwrap();

        let result = apply_to_batch(batch, dataset).await.unwrap();
        let result = result[ROW_ADDR].clone();

        assert_eq!(result.as_ref(), rowids.as_ref() as &dyn Array);
        // The array should be just a copy of the _rowid array pointer.
        assert_eq!(Arc::as_ptr(&result), Arc::as_ptr(&rowids));
    }

    async fn sample_dataset_with_rowid_index() -> Arc<Dataset> {
        // Create a row id index
        // 0 -> 0
        // 1 -> 1 << 32
        // 2 -> 2 << 32
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);
        Arc::new(dataset)
    }

    #[tokio::test]
    async fn test_row_ids_no_nulls() {
        let dataset = sample_dataset_with_rowid_index().await;

        let rowids = Arc::new(UInt64Array::from(vec![0, 1, 2]));
        let schema = Schema::new(vec![ROW_ID_FIELD.clone()]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![rowids.clone()]).unwrap();

        let result = apply_to_batch(batch, dataset).await.unwrap();
        let result = result[ROW_ADDR].clone();

        assert_eq!(
            result.as_ref(),
            Arc::new(UInt64Array::from(vec![0, 1 << 32, 2 << 32])).as_ref() as &dyn Array
        );
    }

    #[tokio::test]
    async fn test_row_ids_with_nulls() {
        let dataset = sample_dataset_with_rowid_index().await;

        let rowids = Arc::new(UInt64Array::from(vec![Some(0), None, Some(2)]));
        let schema = Schema::new(vec![ROW_ID_FIELD.clone()]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![rowids.clone()]).unwrap();

        let result = apply_to_batch(batch, dataset).await.unwrap();
        let result = result[ROW_ADDR].clone();

        assert_eq!(
            result.as_ref(),
            Arc::new(UInt64Array::from(vec![Some(0), None, Some(2 << 32)])).as_ref() as &dyn Array
        );
    }

    #[tokio::test]
    async fn test_invalid_schema() {
        let dataset = sample_dataset_with_rowid_index().await;

        let rowids = Arc::new(Int32Array::from(vec![0, 1, 2]));
        let schema = Schema::new(vec![Field::new("invalid", DataType::Int32, true)]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![rowids.clone()]).unwrap();

        let result = apply_to_batch(batch, dataset).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_stats() {
        let dataset = sample_dataset_with_rowid_index().await;

        let rowids = Arc::new(UInt64Array::from(vec![Some(0), None, Some(2)]));
        let schema = Arc::new(Schema::new(vec![ROW_ID_FIELD.clone()]));
        let batch = RecordBatch::try_new(schema.clone(), vec![rowids.clone()]).unwrap();

        let memory_exec =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], schema, None).unwrap();
        let exec = AddRowAddrExec::try_new(memory_exec, dataset.clone(), 0).unwrap();
        let stats = StatisticsContext::new()
            .compute(&exec, &StatisticsArgs::new())
            .unwrap();
        let result = apply_to_batch(batch, dataset).await.unwrap();

        assert_eq!(stats.num_rows, Precision::Exact(3));
        assert_eq!(stats.column_statistics.len(), 2);
        assert_eq!(stats.column_statistics[0].null_count, Precision::Exact(1));
        assert_eq!(stats.column_statistics[1].null_count, Precision::Exact(1));

        let actual_byte_size = result
            .columns()
            .iter()
            .fold(0, |acc, col| acc + col.get_array_memory_size());
        assert_eq!(stats.total_byte_size, Precision::Exact(actual_byte_size));
    }

    #[rstest]
    #[case::global(None, false)]
    #[case::first_partition(Some(0), false)]
    #[case::second_partition(Some(1), false)]
    #[case::unknown(None, true)]
    #[tokio::test]
    async fn test_row_offset_statistics(
        #[case] partition: Option<usize>,
        #[case] has_unknown_statistics: bool,
    ) {
        let batch = record_batch!(
            ("payload", Utf8, [Some("a"), None]),
            (ROW_ADDR, UInt64, [0, 1])
        )
        .unwrap();
        let input: Arc<dyn ExecutionPlan> = if has_unknown_statistics {
            Arc::new(OneShotExec::from_batch(batch))
        } else {
            MemorySourceConfig::try_new_exec(
                &[vec![batch.clone()], vec![batch.slice(0, 1)]],
                batch.schema(),
                None,
            )
            .unwrap()
        };
        let args = StatisticsArgs::new().with_partition(partition);
        let input_stats = StatisticsContext::new()
            .compute(input.as_ref(), &args)
            .unwrap();
        let exec =
            AddRowOffsetExec::try_new(input.clone(), sample_dataset_with_rowid_index().await)
                .await
                .unwrap();
        let stats = StatisticsContext::new().compute(&exec, &args).unwrap();

        assert_eq!(stats.column_statistics.len(), exec.schema().fields().len());
        assert_eq!(stats.num_rows, input_stats.num_rows);
        assert_eq!(
            stats.column_statistics[..input_stats.column_statistics.len()],
            input_stats.column_statistics
        );
        assert_eq!(
            stats.column_statistics.last().unwrap(),
            &ColumnStatistics::new_unknown()
        );
        // Even an exact input size excludes the newly allocated row-offset array.
        assert_eq!(stats.total_byte_size, Precision::Absent);
        if !has_unknown_statistics {
            assert!(matches!(input_stats.total_byte_size, Precision::Exact(_)));
        }
        assert_eq!(
            StatisticsContext::new()
                .compute(input.as_ref(), &args)
                .unwrap(),
            input_stats
        );
    }

    /// Forwards every request, but for deletion-file reads records how many
    /// were in flight at once. Instantaneous reads never overlap, so a short
    /// delay on just those reads is what makes concurrency observable.
    #[derive(Debug)]
    struct DeletionReadCounter {
        target: Arc<dyn lance_io::storage::StorageBackend>,
        in_flight: Arc<AtomicUsize>,
        max_in_flight: Arc<AtomicUsize>,
    }

    impl DeletionReadCounter {
        fn is_deletion_path(location: &lance_io::storage::Path) -> bool {
            location.as_ref().contains(DELETIONS_DIR)
        }

        async fn enter(&self) {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl std::fmt::Display for DeletionReadCounter {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "DeletionReadCounter({})", self.target)
        }
    }

    #[lance_derive::async_trait]
    impl lance_io::storage::StorageBackend for DeletionReadCounter {
        async fn put_opts(
            &self,
            location: &lance_io::storage::Path,
            payload: lance_io::storage::PutPayload,
            opts: lance_io::storage::PutOptions,
        ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
            self.target.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &lance_io::storage::Path,
            opts: lance_io::storage::PutMultipartOptions,
        ) -> lance_io::storage::Result<Box<dyn lance_io::storage::MultipartUpload>> {
            self.target.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &lance_io::storage::Path,
            options: lance_io::storage::GetOptions,
        ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
            if Self::is_deletion_path(location) {
                self.enter().await;
            }
            self.target.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &lance_io::storage::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
            if Self::is_deletion_path(location) {
                self.enter().await;
            }
            self.target.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                lance_io::storage::Result<lance_io::storage::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::Path>>
        {
            self.target.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::ObjectMeta>,
        > {
            self.target.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&lance_io::storage::Path>,
            offset: &lance_io::storage::Path,
        ) -> futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::ObjectMeta>,
        > {
            self.target.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
            self.target.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: lance_io::storage::PaginatedListOptions,
        ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
            self.target.list_paginated(prefix, options).await
        }

        async fn copy_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: lance_io::storage::CopyOptions,
        ) -> lance_io::storage::Result<()> {
            self.target.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: lance_io::storage::RenameOptions,
        ) -> lance_io::storage::Result<()> {
            self.target.rename_opts(from, to, opts).await
        }
    }

    /// Installs a [`DeletionReadCounter`] around a dataset's object store.
    #[derive(Debug)]
    struct DeletionReadCounterWrapper {
        max_in_flight: Arc<AtomicUsize>,
    }

    impl BackendWrapper for DeletionReadCounterWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn lance_io::storage::StorageBackend>,
        ) -> Arc<dyn lance_io::storage::StorageBackend> {
            Arc::new(DeletionReadCounter {
                target: original,
                in_flight: Arc::new(AtomicUsize::new(0)),
                max_in_flight: self.max_in_flight.clone(),
            })
        }
    }

    /// Deletion reads should overlap in the first batch and in later batches.
    #[tokio::test]
    async fn test_row_offset_overlaps_deletion_reads() {
        const NUM_FRAGMENTS: usize = 32;
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter(
                (0..NUM_FRAGMENTS * 2).map(|i| i as i32),
            ))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), NUM_FRAGMENTS);
        // One deletion per fragment, so every fragment has a deletion file to fetch.
        dataset.delete("i % 2 = 0").await.unwrap();

        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let dataset = dataset.with_object_store_wrappers([Arc::new(DeletionReadCounterWrapper {
            max_in_flight: max_in_flight.clone(),
        }) as Arc<dyn BackendWrapper>]);

        let parallelism = dataset.object_store(None).await.unwrap().io_parallelism();
        let mut lookup = dataset.table_view().row_offset_lookup();
        let half = NUM_FRAGMENTS as u32 / 2;
        for ids in [0..half, half..NUM_FRAGMENTS as u32] {
            max_in_flight.store(0, Ordering::SeqCst);
            let addresses = UInt64Array::from_iter_values(
                ids.clone()
                    .map(|id| u64::from(RowAddress::new_from_parts(id, 1))),
            );
            let offsets = lookup.compute(&addresses).await.unwrap();
            assert_eq!(
                offsets.values(),
                &ids.map(u64::from).collect::<Vec<_>>()[..]
            );
            let peak = max_in_flight.load(Ordering::SeqCst);
            assert!(
                (parallelism.min(2)..=parallelism).contains(&peak),
                "peak={peak}, parallelism={parallelism}"
            );
        }
    }
}

/// Add a `_rowid` column to a stream of record batches that have a `_rowaddr`.
///
/// The inverse of [`AddRowAddrExec`], and needed for the same reason in the
/// other direction: a plan that identifies its rows physically -- full-text
/// search ranks and pages on the row address its postings store -- still has to
/// hand back the logical row id when the caller projected one. Translating here,
/// above the plan's own ordering and fetch, keeps the identifier the plan ranks
/// on out of it: the row id is an output column, not a sort key.
///
/// A dataset without stable row ids needs no translation at all, since a row id
/// *is* a row address there; the `_rowaddr` column is then copied under its
/// other name.
///
/// The lookup is built from the fragments the batches actually name, not from
/// the whole manifest: this node sits above the plan's fetch, so a bounded
/// query hands it `limit` rows spanning a handful of fragments, and building
/// the whole dataset's would read every live fragment's row id sequence and
/// deletion vector to answer for a few.
#[derive(Clone)]
pub struct AddRowIdExec {
    input: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    rowaddr_pos: usize,
    rowid_pos: usize,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

type RowAddrToRowIdLookup = Box<dyn Fn(u64) -> Option<u64> + Send + Sync>;

/// A `row_addr -> row_id` lookup grown to cover the fragments asked of it.
///
/// One stream's batches usually repeat the same few fragments, so the built
/// lookup is kept and only rebuilt when a batch names a fragment it does not
/// already cover -- rebuilt over the union, so it never shrinks.
#[derive(Default)]
struct FragmentScopedLookup {
    covered: std::collections::BTreeSet<u32>,
    lookup: Option<RowAddrToRowIdLookup>,
}

impl FragmentScopedLookup {
    /// The lookup, extended if `fragment_ids` reaches past what it covers.
    async fn get(
        &mut self,
        dataset: &Dataset,
        fragment_ids: impl IntoIterator<Item = u32>,
    ) -> LanceResult<&RowAddrToRowIdLookup> {
        let before = self.covered.len();
        self.covered.extend(fragment_ids);
        if self.lookup.is_none() || self.covered.len() != before {
            let scope = self.covered.iter().copied().collect::<Vec<_>>();
            let lookup =
                crate::dataset::rowids::live_row_addr_to_row_id_lookup(dataset, scope).await?;
            self.lookup = Some(Box::new(lookup) as RowAddrToRowIdLookup);
        }
        Ok(self
            .lookup
            .as_ref()
            .expect("the lookup was just built if it was missing"))
    }
}

impl AddRowIdExec {
    /// `rowid_pos` is where the new column lands in the output schema.
    ///
    /// # Errors
    ///
    /// If the input schema has no `_rowaddr` column.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
        rowid_pos: usize,
    ) -> Result<Self> {
        let input_schema = input.schema();
        let rowaddr_pos = input_schema
            .fields()
            .iter()
            .position(|field| field.name() == ROW_ADDR)
            .ok_or_else(|| {
                DataFusionError::Internal("rowaddr field not found in input schema".into())
            })?;
        let mut fields = input_schema.fields().iter().cloned().collect::<Vec<_>>();
        fields.insert(rowid_pos, Arc::new(lance_core::ROW_ID_FIELD.clone()));
        let output_schema = Arc::new(Schema::new_with_metadata(
            fields,
            input_schema.metadata().clone(),
        ));
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(output_schema.clone())),
        );
        Ok(Self {
            input,
            dataset,
            rowaddr_pos,
            rowid_pos,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    fn compute_row_ids(
        row_addrs: &ArrayRef,
        lookup: Option<&RowAddrToRowIdLookup>,
    ) -> Result<ArrayRef> {
        let Some(lookup) = lookup else {
            // No stable row ids: the address is the row id.
            return Ok(row_addrs.clone());
        };
        let values = row_addrs.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
            DataFusionError::Internal("AddRowIdExec: rowaddr column is not a UInt64Array".into())
        })?;
        let mut builder = arrow::array::UInt64Builder::with_capacity(values.len());
        for row_addr in values.iter() {
            // An address with no live row id is one the dataset no longer
            // stores; a null row id reports that rather than inventing one.
            match row_addr.and_then(lookup) {
                Some(row_id) => builder.append_value(row_id),
                None => builder.append_null(),
            }
        }
        Ok(Arc::new(builder.finish()))
    }

    fn do_execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context)?;
        let rowaddr_pos = self.rowaddr_pos;
        let rowid_pos = self.rowid_pos;
        let output_schema = self.output_schema.clone();
        let dataset = self.dataset.clone();
        let translates = dataset.manifest.uses_stable_row_ids();
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let elapsed_compute = baseline.elapsed_compute().clone();
        // Per stream, not per node: the batches of one partition share it, and
        // nothing is built until a batch names the fragments to build it over.
        let lookup = Arc::new(tokio::sync::Mutex::new(FragmentScopedLookup::default()));
        let stream = input_stream.then(move |batch_result| {
            let output_schema = output_schema.clone();
            let dataset = dataset.clone();
            let lookup = lookup.clone();
            let elapsed_compute = elapsed_compute.clone();
            async move {
                let batch = batch_result?;
                let row_addrs = batch.column(rowaddr_pos).clone();
                let row_ids = if translates {
                    let values = row_addrs.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
                        DataFusionError::Internal(
                            "AddRowIdExec: rowaddr column is not a UInt64Array".into(),
                        )
                    })?;
                    let fragment_ids = values.iter().flatten().map(|addr| {
                        lance_core::utils::address::RowAddress::from(addr).fragment_id()
                    });
                    let mut lookup = lookup.lock().await;
                    let lookup = lookup.get(&dataset, fragment_ids).await?;
                    let _t = elapsed_compute.timer();
                    Self::compute_row_ids(&row_addrs, Some(lookup))?
                } else {
                    let _t = elapsed_compute.timer();
                    Self::compute_row_ids(&row_addrs, None)?
                };

                let mut columns = Vec::with_capacity(batch.num_columns() + 1);
                let existing_columns = batch.columns();
                columns.extend_from_slice(&existing_columns[..rowid_pos]);
                columns.push(row_ids);
                columns.extend_from_slice(&existing_columns[rowid_pos..]);
                Ok(RecordBatch::try_new(output_schema.clone(), columns)?)
            }
        });
        let stream = stream.map(move |batch| {
            let poll = baseline.record_poll(std::task::Poll::Ready(Some(batch)));
            match poll {
                std::task::Poll::Ready(Some(b)) => b,
                _ => unreachable!("record_poll preserves Ready(Some) input"),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            stream,
        )))
    }
}

impl std::fmt::Debug for AddRowIdExec {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("AddRowIdExec")
            .field("rowaddr_pos", &self.rowaddr_pos)
            .field("rowid_pos", &self.rowid_pos)
            .finish()
    }
}

impl DisplayAs for AddRowIdExec {
    fn fmt_as(
        &self,
        _format_type: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        write!(f, "AddRowIdExec")
    }
}

impl ExecutionPlan for AddRowIdExec {
    fn name(&self) -> &str {
        "AddRowIdExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "AddRowIdExec: invalid number of children".into(),
            ));
        }
        Ok(Arc::new(Self::try_new(
            children.into_iter().next().unwrap(),
            self.dataset.clone(),
            self.rowid_pos,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let this = self.clone();
        let stream = futures::stream::once(async move { this.do_execute(partition, context) });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream.try_flatten(),
        )))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
}
