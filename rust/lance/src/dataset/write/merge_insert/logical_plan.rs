// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::common::Result as DFResult;
use datafusion::{
    catalog::Session,
    common::DFSchema,
    execution::context::SessionContext,
    physical_plan::ExecutionPlan,
    physical_planner::{ExtensionPlanner, PhysicalPlanner},
};
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{Expr, LogicalPlan, UserDefinedLogicalNode, UserDefinedLogicalNodeCore};
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID};
use lance_datafusion::exec::LanceExecutionOptions;
use lance_derive::async_trait;
use std::{
    cmp::Ordering,
    sync::{Arc, atomic::AtomicU64},
};

use crate::Dataset;
use crate::dataset::write::merge_insert::exec::{
    DeleteOnlyMergeInsertExec, FullSchemaMergeInsertExec, InPlaceMergeInsertExec,
    MergeConditionExec,
};
use crate::dataset::{WhenMatched, WhenNotMatchedBySource, WriteParams};

use super::{MERGE_ACTION_COLUMN, MERGE_SOURCE_SENTINEL, MergeInsertParams};

/// Which write half a planned merge insert will use.
///
/// This is the *resolved* choice, so it has no `Auto`: the caller's
/// [`MergeInsertWriteMode`](super::MergeInsertWriteMode) is resolved against the
/// operation by [`MergeInsertJob::select_write_sink`](super::MergeInsertJob) before
/// the plan is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WriteSink {
    /// Delete the matched rows and write whole rows into new fragments.
    RewriteRows,
    /// Attach new data files for the source columns to the fragments that
    /// already hold the matched rows and tombstone the old versions of those
    /// columns.
    RewriteColumns,
}

/// Conditions over target columns, evaluated by [`MergeConditionExec`] on the
/// rows they gate rather than folded into `__action`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd)]
pub struct DeferredConditions {
    /// `UpdateIf`, on the matched rows.
    pub update_if: Option<Expr>,
    /// `DeleteIf`, on the target-only rows.
    pub delete_if: Option<Expr>,
}

/// Logical plan node for merge insert write.
///
/// Expects input schema:
/// * `source.{col1, col2, ...}` - columns from the source relation
/// * `target.{col1, col2, ...}` - columns from the target relation
/// * `target._rowaddr` - special column to locate existing rows in the target
/// * `__action` - unqualified column that describes the action to perform.
///   See [`super::assign_action::merge_insert_action`]
///
/// Output is empty.
pub struct MergeInsertWriteNode {
    input: LogicalPlan,
    pub(crate) dataset: Arc<Dataset>,
    pub(crate) params: MergeInsertParams,
    pub(crate) source_skipped_duplicates: Arc<AtomicU64>,
    pub(crate) write_sink: WriteSink,
    pub(crate) spill_session_context: SessionContext,
    pub(crate) spill_execution_options: LanceExecutionOptions,
    /// Blob columns supplied by the source, excluding target-filled columns.
    pub(crate) source_blob_columns: Vec<String>,
    pub(crate) deferred: DeferredConditions,
    schema: Arc<DFSchema>,
}

impl std::fmt::Debug for MergeInsertWriteNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MergeInsertWriteNode")
            .field("input", &self.input)
            .field("dataset", &self.dataset)
            .field("params", &self.params)
            .field("source_skipped_duplicates", &self.source_skipped_duplicates)
            .field("write_sink", &self.write_sink)
            .field("spill_execution_options", &self.spill_execution_options)
            .field("source_blob_columns", &self.source_blob_columns)
            .field("deferred", &self.deferred)
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl PartialEq for MergeInsertWriteNode {
    fn eq(&self, other: &Self) -> bool {
        self.params == other.params
            && self.write_sink == other.write_sink
            && self.source_blob_columns == other.source_blob_columns
            && self.deferred == other.deferred
            && self.input == other.input
            && self.dataset.table_state.base == other.dataset.table_state.base
    }
}

impl Eq for MergeInsertWriteNode {}

impl std::hash::Hash for MergeInsertWriteNode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.params.hash(state);
        self.write_sink.hash(state);
        self.source_blob_columns.hash(state);
        self.deferred.hash(state);
        self.input.hash(state);
        self.dataset.table_state.base.hash(state);
    }
}

impl PartialOrd for MergeInsertWriteNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match self.params.partial_cmp(&other.params) {
            Some(Ordering::Equal) => match self.write_sink.cmp(&other.write_sink) {
                Ordering::Equal => match self.source_blob_columns.cmp(&other.source_blob_columns) {
                    Ordering::Equal => match self.deferred.partial_cmp(&other.deferred) {
                        Some(Ordering::Equal) => self.input.partial_cmp(&other.input),
                        cmp => cmp,
                    },
                    cmp => Some(cmp),
                },
                cmp => Some(cmp),
            },
            cmp => cmp,
        }
    }
}

impl MergeInsertWriteNode {
    #[allow(
        clippy::too_many_arguments,
        reason = "The node carries both source provenance and operation-scoped spill resources"
    )]
    pub fn new(
        input: LogicalPlan,
        dataset: Arc<Dataset>,
        params: MergeInsertParams,
        source_skipped_duplicates: Arc<AtomicU64>,
        write_sink: WriteSink,
        spill_session_context: SessionContext,
        spill_execution_options: LanceExecutionOptions,
        source_blob_columns: Vec<String>,
        deferred: DeferredConditions,
    ) -> Self {
        let empty_schema = Arc::new(arrow_schema::Schema::empty());
        let schema = Arc::new(DFSchema::try_from(empty_schema).unwrap());
        Self {
            input,
            dataset,
            params,
            source_skipped_duplicates,
            write_sink,
            spill_session_context,
            spill_execution_options,
            source_blob_columns,
            deferred,
            schema,
        }
    }
}

impl UserDefinedLogicalNodeCore for MergeInsertWriteNode {
    fn name(&self) -> &str {
        "MergeInsertWrite"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &Arc<DFSchema> {
        &self.schema
    }

    fn expressions(&self) -> Vec<datafusion_expr::Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let on_keys = self.params.on.join(", ");
        let when_matched = match &self.params.when_matched {
            crate::dataset::WhenMatched::DoNothing => "DoNothing",
            crate::dataset::WhenMatched::UpdateAll => "UpdateAll",
            crate::dataset::WhenMatched::UpdateIf(_) => "UpdateIf",
            crate::dataset::WhenMatched::UpdateIfExpr(_) => "UpdateIfExpr",
            crate::dataset::WhenMatched::Fail => "Fail",
            crate::dataset::WhenMatched::Delete => "Delete",
        };
        let when_not_matched = if self.params.insert_not_matched {
            "InsertAll"
        } else {
            "DoNothing"
        };
        let when_not_matched_by_source = match &self.params.delete_not_matched_by_source {
            crate::dataset::WhenNotMatchedBySource::Keep => "Keep",
            crate::dataset::WhenNotMatchedBySource::Delete => "Delete",
            crate::dataset::WhenNotMatchedBySource::DeleteIf(_) => "DeleteIf",
        };

        write!(
            f,
            "MergeInsertWrite: on=[{}], when_matched={}, when_not_matched={}, when_not_matched_by_source={}",
            on_keys, when_matched, when_not_matched, when_not_matched_by_source
        )?;
        if self.write_sink == WriteSink::RewriteColumns {
            write!(f, ", mode=RewriteColumns")?;
        }
        Ok(())
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<datafusion_expr::Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion::error::Result<Self> {
        if !exprs.is_empty() {
            return Err(datafusion::error::DataFusionError::Internal(
                "MergeInsertWriteNode does not accept expressions".to_string(),
            ));
        }
        if inputs.len() != 1 {
            return Err(datafusion::error::DataFusionError::Internal(
                "MergeInsertWriteNode requires exactly one input".to_string(),
            ));
        }
        Ok(Self::new(
            inputs[0].clone(),
            self.dataset.clone(),
            self.params.clone(),
            self.source_skipped_duplicates.clone(),
            self.write_sink,
            self.spill_session_context.clone(),
            self.spill_execution_options.clone(),
            self.source_blob_columns.clone(),
            self.deferred.clone(),
        ))
    }

    fn necessary_children_exprs(&self, _output_columns: &[usize]) -> Option<Vec<Vec<usize>>> {
        // Going to need:
        // * the dataset columns from the `source` relation (or just key columns for delete-only)
        // * `__action` column (unqualified)
        // * `target._rowaddr` column specifically

        let input_schema = self.input.schema();
        let mut necessary_columns = Vec::new();

        // Check if this is a delete-only operation (no writes needed)
        // In delete-only mode, we only need the key columns from source for matching.
        // This must agree with the exec `MergeInsertPlanner` picks: every other exec
        // reads the dataset columns the source carries from `source.*`.
        let delete_only = MergeInsertPlanner::is_delete_only(&self.params);

        for (i, (qualifier, field)) in input_schema.iter().enumerate() {
            let should_include = match qualifier {
                // For delete-only: only include source KEY columns (for matching) plus the
                // sentinel column needed for action determination.
                // For other ops: include the source's dataset columns - they contain the new data
                // to write, and the exec looks up every dataset column by name even when it
                // writes nothing. A source column the dataset lacks is never read.
                Some(qualifier) if qualifier.table() == "source" => {
                    if delete_only {
                        self.params.on.iter().any(|k| k == field.name())
                            || field.name() == MERGE_SOURCE_SENTINEL
                    } else {
                        self.dataset
                            .schema()
                            .fields
                            .iter()
                            .any(|f| f.name == *field.name())
                            || field.name() == MERGE_SOURCE_SENTINEL
                    }
                }

                // Include target._rowaddr specifically - needed to locate existing rows for updates/deletes
                Some(qualifier) if qualifier.table() == "target" && field.name() == ROW_ADDR => {
                    true
                }

                // Include target._rowid specifically - needed to locate existing rows for updates
                Some(qualifier) if qualifier.table() == "target" && field.name() == ROW_ID => true,

                // Present only when the row rewrite can spill carried lineage.
                Some(qualifier)
                    if qualifier.table() == "target" && field.name() == ROW_CREATED_AT_VERSION =>
                {
                    true
                }

                // Include unqualified columns like "__action" - tells us what operation to perform
                None if field.name() == MERGE_ACTION_COLUMN => true,

                // Partial-schema upsert: the `create_plan` builder adds
                // unqualified columns (named after dataset fields) for every
                // column missing from the source, filled from the target
                // side of the join or with NULL. Those columns carry the
                // values that should be written for non-source columns, so
                // they must flow through to the write exec alongside
                // `source.*`.
                None if self
                    .dataset
                    .schema()
                    .fields
                    .iter()
                    .any(|f| f.name == *field.name()) =>
                {
                    true
                }

                // Skip other target columns (target.value, target.key, target._rowid) - not needed for write
                _ => false,
            };

            if should_include {
                necessary_columns.push(i);
            }
        }

        Some(vec![necessary_columns])
    }
}

/// Physical planner for MergeInsertWriteNode.
pub struct MergeInsertPlanner {
    /// The job's write parameters for the data files the planned node writes.
    /// They live on the planner because the logical node must stay comparable.
    pub(crate) write_params: Arc<WriteParams>,
    pub(super) deletion_write_options: Option<lance_table_runtime::write::DeletionWriteOptions>,
    pub(super) separate_update_and_insert_fragments: bool,
    pub(super) preserve_row_lineage_below: Option<u64>,
}

impl MergeInsertPlanner {
    /// Check if this is a delete-only operation that can use the optimized path.
    ///
    /// In addition to deleting only unmatched target rows, supports matched deletes when:
    /// - `when_matched` is `Delete`
    /// - `insert_not_matched` is `false` (no inserts)
    /// - `delete_not_matched_by_source` is `Keep` (no additional deletes of unmatched target rows)
    fn is_delete_only(params: &MergeInsertParams) -> bool {
        params.deletes_only_unmatched_targets()
            || matches!(params.when_matched, WhenMatched::Delete)
                && !params.insert_not_matched
                && matches!(
                    params.delete_not_matched_by_source,
                    WhenNotMatchedBySource::Keep
                )
    }
}

#[async_trait]
impl ExtensionPlanner for MergeInsertPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        _planning_ctx: &PhysicalPlanningContext,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        Ok(
            if let Some(write_node) = node.as_any().downcast_ref::<MergeInsertWriteNode>() {
                assert_eq!(logical_inputs.len(), 1, "Inconsistent number of inputs");
                assert_eq!(physical_inputs.len(), 1, "Inconsistent number of inputs");

                let mut input = physical_inputs[0].clone();
                let update_if_deferred = write_node.deferred.update_if.is_some();
                if write_node.deferred != DeferredConditions::default() {
                    input = Arc::new(MergeConditionExec::try_new(
                        input,
                        logical_inputs[0].schema(),
                        write_node.dataset.clone(),
                        write_node.deferred.update_if.clone(),
                        write_node.deferred.delete_if.clone(),
                        session,
                    )?);
                }

                let exec: Arc<dyn ExecutionPlan> = if Self::is_delete_only(&write_node.params) {
                    let mut exec = DeleteOnlyMergeInsertExec::try_new(
                        input,
                        write_node.dataset.clone(),
                        write_node.params.clone(),
                        write_node.source_skipped_duplicates.clone(),
                    )?;
                    if let Some(options) = &self.deletion_write_options {
                        exec = exec.with_deletion_write_options(options.clone());
                    }
                    Arc::new(exec)
                } else if write_node.write_sink == WriteSink::RewriteColumns {
                    let exec = InPlaceMergeInsertExec::try_new(
                        input,
                        write_node.dataset.clone(),
                        write_node.params.clone(),
                        write_node.source_skipped_duplicates.clone(),
                        write_node.spill_session_context.clone(),
                        write_node.spill_execution_options.clone(),
                        self.write_params.clone(),
                    )?;
                    match update_if_deferred {
                        true => Arc::new(exec.with_update_if_deferred()),
                        false => Arc::new(exec),
                    }
                } else {
                    let mut exec = FullSchemaMergeInsertExec::try_new(
                        input,
                        write_node.dataset.clone(),
                        write_node.params.clone(),
                        write_node.source_skipped_duplicates.clone(),
                        write_node.source_blob_columns.clone(),
                        self.write_params.clone(),
                    )?;
                    if let Some(options) = &self.deletion_write_options {
                        exec = exec.with_deletion_write_options(options.clone());
                    }
                    if self.separate_update_and_insert_fragments {
                        exec = exec.with_separate_update_and_insert_fragments(true);
                    }
                    if let Some(limit) = self.preserve_row_lineage_below {
                        exec = exec.with_preserve_row_lineage_below(Some(limit));
                    }
                    match update_if_deferred {
                        true => Arc::new(exec.with_update_if_deferred()),
                        false => Arc::new(exec),
                    }
                };
                Some(exec)
            } else {
                None
            },
        )
    }
}
