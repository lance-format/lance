// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result as DFResult};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::{
    execution::{SendableRecordBatchStream, TaskContext, context::SessionContext},
    physical_plan::{
        DisplayAs, ExecutionPlan, PlanProperties,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
};
use datafusion_physical_expr::{EquivalenceProperties, Partitioning};
use futures::{StreamExt, stream};
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::exec::LanceExecutionOptions;

use crate::Dataset;
use crate::dataset::write::WriteParams;
use crate::dataset::write::merge_insert::logical_plan::MergeInsertWriteNode;
use crate::dataset::write::merge_insert::{
    MERGE_ACTION_COLUMN, MERGE_SOURCE_SENTINEL, MergeInsertJob, MergeInsertParams,
    MergeInsertWriteStrategy, MergeStats, resolve_target_bases,
};

use super::ledger::{ControlColumnIndices, MergeLedger};
use super::{
    MergeInsertMetrics, MergeInsertOutput, MergeInsertWriteResult, WriteInputLayout,
    add_source_skipped_duplicates,
};
use crate::dataset::write::merge_insert::analysis;

/// Applies matched updates without moving rows or producing deletion vectors.
/// The ledger selects updates using `__action` and checks duplicate targets.
/// Both writers consume the resulting patch stream keyed by `_rowaddr`:
/// column rewrites fill untouched rows, while overlays stage only changed cells.
pub struct InPlaceMergeInsertExec {
    input: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    params: MergeInsertParams,
    write: MergeInsertWriteStrategy,
    /// Duplicates the source stream dropped before the join, in `FirstSeen`
    /// mode. Counted there rather than here, so it has to be folded into the
    /// stats this node reports.
    source_skipped_duplicates: Arc<AtomicU64>,
    spill_session_context: SessionContext,
    spill_execution_options: LanceExecutionOptions,
    /// The caller's write parameters, for the new fragments `update_fragments`
    /// would write. Eligibility forbids inserts here, so none are expected.
    write_params: Arc<WriteParams>,
    update_if_deferred: bool,
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    output: Arc<Mutex<Option<MergeInsertOutput>>>,
}

impl std::fmt::Debug for InPlaceMergeInsertExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InPlaceMergeInsertExec")
            .field("input", &self.input)
            .field("dataset", &self.dataset)
            .field("params", &self.params)
            .field("write", &self.write)
            .field("source_skipped_duplicates", &self.source_skipped_duplicates)
            .field("spill_execution_options", &self.spill_execution_options)
            .field("update_if_deferred", &self.update_if_deferred)
            .field("properties", &self.properties)
            .field("metrics", &self.metrics)
            .field("has_output", &self.output.lock().is_ok_and(|g| g.is_some()))
            .finish_non_exhaustive()
    }
}

impl InPlaceMergeInsertExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        node: &MergeInsertWriteNode,
        write_params: Arc<WriteParams>,
    ) -> DFResult<Self> {
        let empty_schema = Arc::new(Schema::empty());
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(empty_schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        Ok(Self {
            input,
            dataset: node.dataset.clone(),
            params: node.params.clone(),
            write: node.write,
            source_skipped_duplicates: node.source_skipped_duplicates.clone(),
            spill_session_context: node.spill_session_context.clone(),
            spill_execution_options: node.spill_execution_options.clone(),
            write_params,
            update_if_deferred: node.deferred.update_if.is_some(),
            pending_data_uploads: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            output: Arc::new(Mutex::new(None)),
        })
    }

    pub(crate) fn with_pending_data_uploads(
        mut self,
        pending: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Self {
        self.pending_data_uploads = pending;
        self
    }

    /// Takes the physical execution output if the execution has completed.
    pub(crate) fn take_output(&self) -> Option<MergeInsertOutput> {
        self.output.lock().ok().and_then(|mut guard| guard.take())
    }

    /// Locates the control columns and the source data columns in the input.
    ///
    /// The output stream carries `_rowaddr` followed by the data columns, which
    /// is the schema [`MergeInsertJob::update_fragments`] expects. `_rowid` is
    /// read for duplicate detection but not forwarded. Data columns are ordered
    /// by the dataset schema so the written file layout does not depend on the
    /// order the source happened to provide.
    fn prepare_stream_schema(&self, input_schema: &SchemaRef) -> DFResult<WriteInputLayout> {
        let controls = ControlColumnIndices::locate(input_schema, "in-place merge insert")?;

        let mut by_name = std::collections::HashMap::new();
        for (idx, field) in input_schema.fields().iter().enumerate() {
            if idx == controls.row_addr()
                || Some(idx) == controls.row_id()
                || idx == controls.action()
            {
                continue;
            }
            let name = field.name().as_str();
            if name == ROW_ADDR
                || name == ROW_ID
                || name == MERGE_ACTION_COLUMN
                || name == MERGE_SOURCE_SENTINEL
            {
                continue;
            }
            by_name.insert(name, idx);
        }

        let mut data_column_indices = Vec::with_capacity(by_name.len());
        // `_rowaddr` is nullable because that is the schema
        // `update_fragments` expects; this node only ever emits non-null
        // addresses (the ledger rejects an update without one).
        let mut output_fields = vec![Arc::new(arrow_schema::Field::new(
            ROW_ADDR,
            arrow_schema::DataType::UInt64,
            true,
        ))];
        for dataset_field in self.dataset.schema().fields.iter() {
            if let Some(idx) = by_name.remove(dataset_field.name.as_str()) {
                data_column_indices.push(idx);
                output_fields.push(Arc::new(input_schema.field(idx).clone()));
            }
        }

        if !by_name.is_empty() {
            let mut unknown: Vec<&str> = by_name.into_keys().collect();
            unknown.sort_unstable();
            return Err(DataFusionError::Internal(format!(
                "In-place merge insert input carries column(s) {unknown:?} that are not \
                 dataset fields"
            )));
        }
        if data_column_indices.is_empty() {
            return Err(DataFusionError::Internal(
                "No data columns found in in-place merge insert input".to_string(),
            ));
        }

        Ok(WriteInputLayout {
            controls,
            data_column_indices,
            output_schema: Arc::new(Schema::new(output_fields)),
        })
    }

    /// Drops the rows that must not be written and projects the rest down to
    /// `_rowaddr` + data columns.
    fn create_patch_stream(
        &self,
        input_stream: SendableRecordBatchStream,
        mut ledger: MergeLedger,
    ) -> DFResult<SendableRecordBatchStream> {
        let WriteInputLayout {
            controls,
            data_column_indices,
            output_schema,
        } = self.prepare_stream_schema(&input_stream.schema())?;

        let schema = output_schema.clone();
        let stream = input_stream.map(move |batch_result| -> DFResult<RecordBatch> {
            let batch = batch_result?;
            let selection = ledger.apply(&controls.view(&batch)?)?;
            project_kept_rows(
                &batch,
                selection.updates,
                controls.row_addr(),
                &data_column_indices,
                schema.clone(),
            )
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream,
        )))
    }
}

fn project_kept_rows(
    batch: &RecordBatch,
    keep_rows: Vec<u32>,
    rowaddr_idx: usize,
    data_column_indices: &[usize],
    output_schema: SchemaRef,
) -> DFResult<RecordBatch> {
    let mut source_indices = Vec::with_capacity(data_column_indices.len() + 1);
    source_indices.push(rowaddr_idx);
    source_indices.extend_from_slice(data_column_indices);

    if keep_rows.is_empty() {
        let empty = output_schema
            .fields()
            .iter()
            .map(|field| arrow_array::new_empty_array(field.data_type()))
            .collect::<Vec<_>>();
        return RecordBatch::try_new(output_schema, empty).map_err(DataFusionError::from);
    }

    let indices = arrow_array::UInt32Array::from(keep_rows);
    let taken = arrow_select::take::take_record_batch(batch, &indices)?;
    let columns = source_indices
        .iter()
        .map(|&idx| taken.column(idx).clone())
        .collect::<Vec<_>>();
    RecordBatch::try_new(output_schema, columns).map_err(DataFusionError::from)
}

impl DisplayAs for InPlaceMergeInsertExec {
    fn fmt_as(
        &self,
        t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            datafusion::physical_plan::DisplayFormatType::Default
            | datafusion::physical_plan::DisplayFormatType::Verbose => {
                let when_matched =
                    super::when_matched_label(&self.params.when_matched, self.update_if_deferred);
                write!(
                    f,
                    "InPlaceMergeInsert: on=[{}], when_matched={}, mode={:?}",
                    self.params.on.join(", "),
                    when_matched,
                    self.write
                )
            }
            datafusion::physical_plan::DisplayFormatType::TreeRender => {
                write!(f, "InPlaceMergeInsert[{}]", self.dataset.uri())
            }
        }
    }
}

impl ExecutionPlan for InPlaceMergeInsertExec {
    fn name(&self) -> &str {
        "InPlaceMergeInsertExec"
    }

    fn schema(&self) -> SchemaRef {
        Arc::new(Schema::empty())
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
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "InPlaceMergeInsertExec requires exactly one child".to_string(),
            ));
        }
        Ok(Arc::new(Self {
            input: children[0].clone(),
            dataset: self.dataset.clone(),
            params: self.params.clone(),
            write: self.write,
            source_skipped_duplicates: self.source_skipped_duplicates.clone(),
            spill_session_context: self.spill_session_context.clone(),
            spill_execution_options: self.spill_execution_options.clone(),
            write_params: self.write_params.clone(),
            update_if_deferred: self.update_if_deferred,
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            output: self.output.clone(),
            pending_data_uploads: self.pending_data_uploads.clone(),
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

    fn required_input_distribution(&self) -> Vec<datafusion_physical_expr::Distribution> {
        vec![datafusion_physical_expr::Distribution::SinglePartition]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let _baseline_metrics = BaselineMetrics::new(&self.metrics, partition);
        let write_time =
            MetricBuilder::new(&self.metrics).subset_time("merge_write_time", partition);
        let metrics = MergeInsertMetrics::new(&self.metrics, partition);

        let input_stream = self.input.execute(partition, context)?;
        let ledger = MergeLedger::patch_columns(
            self.params.on.clone(),
            self.params.source_dedupe_behavior,
            metrics.clone(),
        );
        let patch_stream = self.create_patch_stream(input_stream, ledger)?;

        let dataset = self.dataset.clone();
        let params = self.params.clone();
        let write = self.write;
        let output_holder = self.output.clone();
        let source_skipped_duplicates = self.source_skipped_duplicates.clone();
        let spill_session_context = self.spill_session_context.clone();
        let spill_execution_options = self.spill_execution_options.clone();
        let write_params = self.write_params.clone();
        let pending_data_uploads = self.pending_data_uploads.clone();

        let result_stream = stream::once(async move {
            // Time lazy execution, including upstream waits, rather than stream construction.
            let _write_timer = write_time.timer();
            let (write_result, target_bases_info, created_blob_payloads) =
                if write == MergeInsertWriteStrategy::DataOverlay {
                    let write_result = Box::pin(MergeInsertJob::write_overlays(
                        dataset.clone(),
                        patch_stream,
                        &spill_session_context,
                        &spill_execution_options,
                        params.write_version(&dataset),
                        &params.on,
                        write_params.file_writer_options.as_ref(),
                    ))
                    .await?;
                    (write_result, None, None)
                } else {
                    let target_bases_info = resolve_target_bases(&dataset, &params).await?;
                    let blob_inventory = analysis::scope(&spill_session_context)
                        .map(|scope| scope.blobs.clone())
                        .unwrap_or_default();
                    let write_result = MergeInsertJob::update_fragments(
                        dataset.clone(),
                        patch_stream,
                        target_bases_info.clone(),
                        &spill_session_context,
                        &spill_execution_options,
                        params.write_version(&dataset),
                        &params.on,
                        write_params,
                        false,
                        blob_inventory.clone(),
                        None,
                        pending_data_uploads,
                    )
                    .await?;

                    let MergeInsertWriteResult::RewriteColumns {
                        inserted_fragments, ..
                    } = &write_result
                    else {
                        return Err(DataFusionError::Internal(
                            "In-place merge insert unexpectedly moved rows".to_string(),
                        ));
                    };

                    // Eligibility forbids inserts and the join is therefore an inner
                    // join, so every row carries a target address and no row is routed
                    // to a new fragment.
                    debug_assert!(
                        inserted_fragments.is_empty(),
                        "in-place merge insert produced {} new fragment(s)",
                        inserted_fragments.len()
                    );
                    (
                        write_result,
                        target_bases_info,
                        (!blob_inventory.is_empty()).then_some(blob_inventory),
                    )
                };

            let (bytes_written, num_files_written) = write_result.written_file_stats();
            metrics.bytes_written.add(bytes_written as usize);
            metrics.num_files_written.add(num_files_written as usize);

            let mut stats = MergeStats::from(&metrics);
            add_source_skipped_duplicates(&mut stats, &source_skipped_duplicates)?;

            let output = MergeInsertOutput {
                read_version: dataset.manifest.version,
                write_result,
                inserted_rows_filter: None,
                condition_target_columns: Vec::new(),
                target_bases_info,
                created_blob_payloads,
                stats,
            };
            if let Ok(mut guard) = output_holder.lock() {
                guard.replace(output);
            }

            Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::new(Schema::empty()),
            result_stream,
        )))
    }
}
