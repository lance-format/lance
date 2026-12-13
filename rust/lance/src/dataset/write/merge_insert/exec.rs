// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod condition;
mod delete;
mod in_place;
mod write;

use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder};

pub use condition::MergeConditionExec;
pub use delete::DeleteOnlyMergeInsertExec;
pub use in_place::InPlaceMergeInsertExec;
pub use write::FullSchemaMergeInsertExec;

use super::MergeStats;
use crate::dataset::WhenMatched;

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

pub(super) struct MergeInsertMetrics {
    pub num_inserted_rows: Count,
    pub num_updated_rows: Count,
    pub num_deleted_rows: Count,
    pub bytes_written: Count,
    pub num_files_written: Count,
    pub num_skipped_duplicates: Count,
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
