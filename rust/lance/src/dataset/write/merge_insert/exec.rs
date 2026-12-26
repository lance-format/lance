// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod condition;
mod delete;
mod in_place;
mod ledger;
mod write;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_schema::SchemaRef;
use datafusion::common::{DataFusionError, Result as DFResult};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder};
use lance_core::Result;
use lance_select::RowAddrTreeMap;
use lance_table::format::{DataFile, Fragment};
use lance_table::transaction::DataOverlayGroup;
use lance_table_runtime::write::{
    AppliedDeletions, DeletionArtifacts, FragmentColumnRewrite, materialize_column_rewrites,
    rewritten_column_files, rewritten_column_offsets,
};

pub use condition::MergeConditionExec;
pub use delete::DeleteOnlyMergeInsertExec;
pub use in_place::InPlaceMergeInsertExec;
pub use write::FullSchemaMergeInsertExec;

use super::inserted_rows::KeyExistenceFilter;
use super::{MergeInsertParams, MergeStats};
use crate::Dataset;
use crate::dataset::WhenMatched;
use crate::dataset::blob::BlobPayloadInventory;
use crate::dataset::transaction::{Operation, Transaction, TransactionBuilder, UpdateMode};
use crate::dataset::write::{CommitArtifacts, TargetBaseInfo};
use ledger::ControlColumnIndices;

#[derive(Debug)]
pub(in crate::dataset) enum MergeInsertWriteResult {
    RewriteRows {
        deletions: DeletionArtifacts,
        updated_fragments: Vec<Fragment>,
        inserted_fragments: Vec<Fragment>,
        fields_for_preserving_frag_bitmap: Vec<u32>,
        affected_rows: Option<RowAddrTreeMap>,
    },
    RewriteColumns {
        rewritten_fragments: Vec<FragmentColumnRewrite>,
        inserted_fragments: Vec<Fragment>,
        fields_modified: Vec<u32>,
    },
    DataOverlay {
        groups: Vec<DataOverlayGroup>,
    },
}

impl MergeInsertWriteResult {
    /// Total bytes written and count of new data files staged by this write result.
    pub(super) fn written_file_stats(&self) -> (u64, u64) {
        fn count<'a>(files: impl Iterator<Item = &'a DataFile>) -> (u64, u64) {
            files.fold((0, 0), |(bytes, count), file| {
                (
                    bytes + file.file_size_bytes.get().map_or(0, u64::from),
                    count + 1,
                )
            })
        }
        match self {
            Self::RewriteRows {
                updated_fragments,
                inserted_fragments,
                ..
            } => count(
                updated_fragments
                    .iter()
                    .chain(inserted_fragments)
                    .flat_map(|f| &f.files),
            ),
            Self::RewriteColumns {
                rewritten_fragments,
                inserted_fragments,
                ..
            } => count(
                rewritten_fragments
                    .iter()
                    .flat_map(|f| &f.added_files)
                    .chain(inserted_fragments.iter().flat_map(|f| &f.files)),
            ),
            Self::DataOverlay { groups } => count(super::overlay::overlay_files(groups)),
        }
    }
}

/// Physical outputs emitted by merge-insert execution before lowering into a
/// legacy or staged transaction.
pub(in crate::dataset) struct MergeInsertOutput {
    pub(super) read_version: u64,
    pub(in crate::dataset) write_result: MergeInsertWriteResult,
    pub(in crate::dataset) inserted_rows_filter: Option<KeyExistenceFilter>,
    pub(in crate::dataset) condition_target_columns: Vec<String>,
    pub(in crate::dataset) target_bases_info: Option<Vec<TargetBaseInfo>>,
    pub(super) created_blob_payloads: Option<BlobPayloadInventory>,
    pub(in crate::dataset) stats: MergeStats,
}

impl std::fmt::Debug for MergeInsertOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MergeInsertOutput")
            .field("read_version", &self.read_version)
            .field("write_result", &self.write_result)
            .field("inserted_rows_filter", &self.inserted_rows_filter)
            .field("condition_target_columns", &self.condition_target_columns)
            .field(
                "target_bases_count",
                &self.target_bases_info.as_ref().map(Vec::len),
            )
            .field(
                "has_blob_payloads",
                &self
                    .created_blob_payloads
                    .as_ref()
                    .is_some_and(|p| !p.is_empty()),
            )
            .field("stats", &self.stats)
            .finish()
    }
}

impl MergeInsertOutput {
    pub(super) fn affected_rows(&self) -> Option<&RowAddrTreeMap> {
        match &self.write_result {
            MergeInsertWriteResult::RewriteRows { affected_rows, .. } => affected_rows.as_ref(),
            MergeInsertWriteResult::RewriteColumns { .. }
            | MergeInsertWriteResult::DataOverlay { .. } => None,
        }
    }

    pub(super) fn fragments_touched(&self) -> usize {
        match &self.write_result {
            MergeInsertWriteResult::RewriteRows { deletions, .. } => {
                deletions.updated.len() + deletions.removed_fragment_ids.len()
            }
            MergeInsertWriteResult::RewriteColumns {
                rewritten_fragments,
                ..
            } => rewritten_fragments.len(),
            MergeInsertWriteResult::DataOverlay { groups } => groups.len(),
        }
    }

    pub(in crate::dataset) fn commit_artifacts(&self) -> CommitArtifacts {
        let (data_fragments, data_files, deletion_files) = match &self.write_result {
            MergeInsertWriteResult::RewriteRows {
                deletions,
                updated_fragments,
                inserted_fragments,
                ..
            } => (
                updated_fragments
                    .iter()
                    .chain(inserted_fragments.iter())
                    .cloned()
                    .collect(),
                Vec::new(),
                deletions.external_relative_paths(),
            ),
            MergeInsertWriteResult::RewriteColumns {
                rewritten_fragments,
                inserted_fragments,
                ..
            } => (
                inserted_fragments.clone(),
                rewritten_column_files(rewritten_fragments),
                Vec::new(),
            ),
            MergeInsertWriteResult::DataOverlay { groups } => (
                Vec::new(),
                super::overlay::overlay_files(groups).cloned().collect(),
                Vec::new(),
            ),
        };
        let mut artifacts = CommitArtifacts::new()
            .with_data_fragments(data_fragments)
            .with_data_files(data_files)
            .with_target_bases(self.target_bases_info.clone())
            .with_deletion_files(deletion_files);
        if let Some(payloads) = self
            .created_blob_payloads
            .as_ref()
            .filter(|payloads| !payloads.is_empty())
        {
            artifacts = artifacts.with_blob_payloads(Some(payloads.clone()));
        }
        artifacts
    }

    pub(super) async fn into_transaction(
        self,
        dataset: &Dataset,
        params: &MergeInsertParams,
        transaction_properties: Option<Arc<HashMap<String, String>>>,
    ) -> Result<Transaction> {
        let operation = match self.write_result {
            MergeInsertWriteResult::RewriteRows {
                deletions,
                updated_fragments,
                inserted_fragments,
                fields_for_preserving_frag_bitmap,
                ..
            } => {
                let AppliedDeletions {
                    updated_fragments: deletion_updated_fragments,
                    removed_fragment_ids,
                } = deletions.into_applied_deletions(dataset.table_view())?;
                let mut new_fragments = updated_fragments;
                new_fragments.extend(inserted_fragments);
                Operation::Update {
                    removed_fragment_ids,
                    updated_fragments: deletion_updated_fragments,
                    new_fragments,
                    fields_modified: vec![],
                    compacted_sstables: params.compacted_sstables.clone(),
                    mem_wal_dir_id: params.mem_wal_dir_id.clone(),
                    fields_for_preserving_frag_bitmap,
                    update_mode: Some(UpdateMode::RewriteRows),
                    inserted_rows_filter: self.inserted_rows_filter,
                    updated_fragment_offsets: None,
                }
            }
            MergeInsertWriteResult::RewriteColumns {
                rewritten_fragments,
                inserted_fragments,
                fields_modified,
            } => {
                let matched_offsets = rewritten_column_offsets(&rewritten_fragments);
                let updated_fragments = materialize_column_rewrites(
                    dataset.table_view(),
                    rewritten_fragments,
                    dataset.manifest.version.saturating_add(1),
                )
                .await?;
                Operation::Update {
                    removed_fragment_ids: Vec::new(),
                    updated_fragments,
                    new_fragments: inserted_fragments,
                    fields_modified,
                    compacted_sstables: params.compacted_sstables.clone(),
                    mem_wal_dir_id: params.mem_wal_dir_id.clone(),
                    fields_for_preserving_frag_bitmap: vec![],
                    update_mode: Some(UpdateMode::RewriteColumns),
                    inserted_rows_filter: self.inserted_rows_filter,
                    updated_fragment_offsets: Some(matched_offsets),
                }
            }
            MergeInsertWriteResult::DataOverlay { groups } => Operation::DataOverlay { groups },
        };
        Ok(TransactionBuilder::new(self.read_version, operation)
            .transaction_properties(transaction_properties)
            .build())
    }
}

pub(super) fn take_exec_output(plan: &dyn ExecutionPlan) -> Option<MergeInsertOutput> {
    if let Some(full_exec) = plan.downcast_ref::<FullSchemaMergeInsertExec>() {
        full_exec.take_output()
    } else if let Some(in_place_exec) = plan.downcast_ref::<InPlaceMergeInsertExec>() {
        in_place_exec.take_output()
    } else if let Some(delete_exec) = plan.downcast_ref::<DeleteOnlyMergeInsertExec>() {
        delete_exec.take_output()
    } else {
        None
    }
}

pub(super) fn all_preserving_field_ids(schema: &lance_core::datatypes::Schema) -> Vec<u32> {
    schema.fields_pre_order().map(|f| f.id as u32).collect()
}

/// `when_matched` for a write node's plan display; an `UpdateIf` gated by
/// `MergeConditionExec` names that node rather than a predicate it does not evaluate.
pub(super) fn when_matched_label(when_matched: &WhenMatched, update_if_deferred: bool) -> String {
    match when_matched {
        WhenMatched::UpdateIf(_) | WhenMatched::UpdateIfExpr(_) if update_if_deferred => {
            "UpdateIf(MergeCondition)".to_string()
        }
        WhenMatched::UpdateIf(condition) => format!("UpdateIf({condition})"),
        WhenMatched::UpdateIfExpr(expr) => format!("UpdateIf({})", expr.human_display()),
        other => format!("{other:?}"),
    }
}

#[derive(Clone)]
pub(super) struct MergeInsertMetrics {
    pub num_inserted_rows: Count,
    pub num_updated_rows: Count,
    pub num_deleted_rows: Count,
    pub bytes_written: Count,
    pub num_files_written: Count,
    pub num_skipped_duplicates: Count,
}

/// Where a write node finds its control and data columns, and the schema of
/// the batches it writes.
pub(super) struct WriteInputLayout {
    controls: ControlColumnIndices,
    /// Input positions of the data columns, in output order.
    data_column_indices: Vec<usize>,
    output_schema: SchemaRef,
}

/// Folds in the duplicates the source stream dropped before the join in
/// `FirstSeen` mode; a write node only sees the rows that survived.
fn add_source_skipped_duplicates(
    stats: &mut MergeStats,
    source_skipped_duplicates: &AtomicU64,
) -> DFResult<()> {
    stats.num_skipped_duplicates = stats
        .num_skipped_duplicates
        .checked_add(source_skipped_duplicates.load(Ordering::Relaxed))
        .ok_or_else(|| {
            DataFusionError::Execution(
                "merge insert skipped duplicate count overflowed u64".to_string(),
            )
        })?;
    Ok(())
}

impl From<&MergeInsertMetrics> for MergeStats {
    fn from(value: &MergeInsertMetrics) -> Self {
        Self {
            num_deleted_rows: value.num_deleted_rows.value() as u64,
            num_inserted_rows: value.num_inserted_rows.value() as u64,
            num_updated_rows: value.num_updated_rows.value() as u64,
            bytes_written: value.bytes_written.value() as u64,
            num_files_written: value.num_files_written.value() as u64,
            num_skipped_duplicates: value.num_skipped_duplicates.value() as u64,
            num_attempts: 1,
        }
    }
}

impl MergeInsertMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        let num_inserted_rows = MetricBuilder::new(metrics).counter("num_inserted_rows", partition);
        let num_updated_rows = MetricBuilder::new(metrics).counter("num_updated_rows", partition);
        let num_deleted_rows = MetricBuilder::new(metrics).counter("num_deleted_rows", partition);
        let bytes_written = MetricBuilder::new(metrics).counter("bytes_written", partition);
        let num_files_written = MetricBuilder::new(metrics).counter("num_files_written", partition);
        let num_skipped_duplicates =
            MetricBuilder::new(metrics).counter("num_skipped_duplicates", partition);
        Self {
            num_inserted_rows,
            num_updated_rows,
            num_deleted_rows,
            bytes_written,
            num_files_written,
            num_skipped_duplicates,
        }
    }
}
