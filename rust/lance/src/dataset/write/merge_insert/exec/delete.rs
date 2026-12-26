// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, Mutex, atomic::AtomicU64};

use arrow_array::{RecordBatch, cast::AsArray};
use datafusion::common::Result as DFResult;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::{
    execution::{SendableRecordBatchStream, TaskContext},
    physical_plan::{
        DisplayAs, ExecutionPlan, PlanProperties,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
};
use datafusion_physical_expr::{EquivalenceProperties, Partitioning};
use futures::StreamExt;
use lance_core::ROW_ADDR;
use lance_select::RowAddrTreeMap;
use lance_table_runtime::write::{DeletionWriteOptions, write_deletions};

use crate::Dataset;
use crate::dataset::write::merge_insert::inserted_rows::KeyExistenceFilterBuilder;
use crate::dataset::write::merge_insert::{MergeInsertParams, MergeStats, resolve_target_bases};

use super::ledger::{ControlColumnIndices, LedgerOutcome, MergeLedger, control_column_index};
use super::{
    MergeInsertMetrics, MergeInsertOutput, MergeInsertWriteResult, add_source_skipped_duplicates,
    all_preserving_field_ids,
};

/// Names this node's input in errors for a missing control column.
const INPUT_NAME: &str = "delete-only merge insert";

/// Specialized physical execution node for delete-only merge insert operations.
///
/// This is an optimized path for when `WhenMatched::Delete` is used without inserts.
/// Unlike `FullSchemaMergeInsertExec`, this node:
/// - Only reads `_rowaddr` and `__action` columns (no data columns needed)
/// - Skips the write step entirely (no new fragments created)
/// - Only applies deletions to existing fragments
///
/// This is significantly more efficient for bulk delete operations where
/// we only need to identify matching rows and mark them as deleted.
#[derive(Debug)]
pub struct DeleteOnlyMergeInsertExec {
    input: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    params: MergeInsertParams,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    output: Arc<Mutex<Option<MergeInsertOutput>>>,
    source_skipped_duplicates: Arc<AtomicU64>,
    deletion_write_options: Option<DeletionWriteOptions>,
}

impl DeleteOnlyMergeInsertExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
        params: MergeInsertParams,
        source_skipped_duplicates: Arc<AtomicU64>,
    ) -> DFResult<Self> {
        let empty_schema = Arc::new(arrow_schema::Schema::empty());
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(empty_schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        Ok(Self {
            input,
            dataset,
            params,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            output: Arc::new(Mutex::new(None)),
            source_skipped_duplicates,
            deletion_write_options: None,
        })
    }

    pub(in crate::dataset::write::merge_insert) fn with_deletion_write_options(
        mut self,
        options: DeletionWriteOptions,
    ) -> Self {
        self.deletion_write_options = Some(options);
        self
    }

    /// Takes the physical execution output if the execution has completed.
    pub(crate) fn take_output(&self) -> Option<MergeInsertOutput> {
        self.output.lock().ok().and_then(|mut guard| guard.take())
    }

    async fn collect_deletions(
        mut input_stream: SendableRecordBatchStream,
        mut ledger: MergeLedger,
        unmatched_only: bool,
    ) -> DFResult<LedgerOutcome> {
        let schema = input_stream.schema();

        if unmatched_only {
            let rowaddr_idx = control_column_index(&schema, ROW_ADDR, INPUT_NAME)?;
            while let Some(batch) = input_stream.next().await.transpose()? {
                let row_addrs = batch
                    .column(rowaddr_idx)
                    .as_primitive::<arrow_array::types::UInt64Type>();
                ledger.record_unmatched_deletes(row_addrs);
            }
            return Ok(ledger.finish());
        }

        let controls = ControlColumnIndices::locate_without_row_id(&schema, INPUT_NAME)?;
        while let Some(batch) = input_stream.next().await.transpose()? {
            ledger.apply(&controls.view(&batch)?)?;
        }
        Ok(ledger.finish())
    }
}

impl DisplayAs for DeleteOnlyMergeInsertExec {
    fn fmt_as(
        &self,
        t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        match t {
            datafusion::physical_plan::DisplayFormatType::Default
            | datafusion::physical_plan::DisplayFormatType::Verbose => {
                let on_keys = self.params.on.join(", ");
                if self.params.deletes_only_unmatched_targets() {
                    return write!(
                        f,
                        "DeleteOnlyMergeInsert: on=[{on_keys}], when_not_matched_by_source=Delete"
                    );
                }
                write!(
                    f,
                    "DeleteOnlyMergeInsert: on=[{}], when_matched={}, when_not_matched=DoNothing",
                    on_keys,
                    if self.params.matched_delete_if.is_some() {
                        "DeleteIf(MergeCondition)"
                    } else {
                        "Delete"
                    }
                )
            }
            datafusion::physical_plan::DisplayFormatType::TreeRender => {
                write!(f, "DeleteOnlyMergeInsert[{}]", self.dataset.uri())
            }
        }
    }
}

impl ExecutionPlan for DeleteOnlyMergeInsertExec {
    fn name(&self) -> &str {
        "DeleteOnlyMergeInsertExec"
    }

    fn schema(&self) -> arrow_schema::SchemaRef {
        Arc::new(arrow_schema::Schema::empty())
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
            return Err(datafusion::error::DataFusionError::Internal(
                "DeleteOnlyMergeInsertExec requires exactly one child".to_string(),
            ));
        }
        Ok(Arc::new(Self {
            input: children[0].clone(),
            dataset: self.dataset.clone(),
            params: self.params.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            output: self.output.clone(),
            source_skipped_duplicates: self.source_skipped_duplicates.clone(),
            deletion_write_options: self.deletion_write_options.clone(),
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

        let dataset = self.dataset.clone();
        let params = self.params.clone();
        let output_holder = self.output.clone();
        let source_dedupe_behavior = self.params.source_dedupe_behavior;
        let on_columns = self.params.on.clone();
        let source_skipped_duplicates = self.source_skipped_duplicates.clone();
        let deletion_write_options = self.deletion_write_options.clone();

        let result_stream = futures::stream::once(async move {
            // Time lazy execution, including upstream waits, rather than stream construction.
            let _write_timer = write_time.timer();
            // Delete-only merges write no data files, but still validate any
            // requested target bases so unknown bases fail on every path.
            resolve_target_bases(&dataset, &params).await?;
            let ledger =
                MergeLedger::delete_only(on_columns, source_dedupe_behavior, metrics.clone());
            let outcome = Self::collect_deletions(
                input_stream,
                ledger,
                params.deletes_only_unmatched_targets(),
            )
            .await?;
            let delete_row_addrs = outcome.removed_row_addrs;

            let deletions = write_deletions(
                dataset.table_view(),
                &delete_row_addrs,
                deletion_write_options
                    .as_ref()
                    .unwrap_or(&DeletionWriteOptions::default()),
            )
            .await
            .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;

            // A primary-key anti join depends on the absence of other target keys.
            // An empty filter records that dependency without claiming any inserted keys.
            let inserted_rows_filter = if params.deletes_only_unmatched_targets() {
                params
                    .primary_key_field_ids(dataset.schema())
                    .map(|ids| KeyExistenceFilterBuilder::new(ids).build())
            } else {
                None
            };

            let mut stats = MergeStats {
                num_deleted_rows: delete_row_addrs.len(),
                num_inserted_rows: 0,
                num_updated_rows: 0,
                bytes_written: 0,
                num_files_written: 0,
                num_attempts: 1,
                num_skipped_duplicates: metrics.num_skipped_duplicates.value() as u64,
            };
            add_source_skipped_duplicates(&mut stats, &source_skipped_duplicates)?;

            let output = MergeInsertOutput {
                read_version: dataset.manifest.version,
                write_result: MergeInsertWriteResult::RewriteRows {
                    deletions,
                    updated_fragments: Vec::new(),
                    inserted_fragments: Vec::new(),
                    fields_for_preserving_frag_bitmap: all_preserving_field_ids(dataset.schema()),
                    affected_rows: Some(RowAddrTreeMap::from(delete_row_addrs)),
                },
                inserted_rows_filter,
                condition_target_columns: Vec::new(),
                target_bases_info: None,
                created_blob_payloads: None,
                stats,
            };
            if let Ok(mut output_guard) = output_holder.lock() {
                output_guard.replace(output);
            }

            let empty_schema = Arc::new(arrow_schema::Schema::empty());
            let empty_batch = RecordBatch::new_empty(empty_schema);
            Ok(empty_batch)
        });

        let empty_schema = Arc::new(arrow_schema::Schema::empty());
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            empty_schema,
            result_stream,
        )))
    }
}
