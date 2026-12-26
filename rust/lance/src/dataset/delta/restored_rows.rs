// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{BooleanArray, RecordBatch};
use datafusion::error::DataFusionError;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};
use lance_datafusion::projection::ProjectionPlan;
use lance_io::stream::RecordBatchStream;

use super::RowChange;
use crate::Result;
use crate::dataset::scanner::{DatasetRecordBatchStream, Scanner};
use crate::dataset::transaction::Operation;
use crate::dataset::{Dataset, ProjectionRequest};

/// Limit transaction lookups before streaming; wider ranges compare endpoints
/// so catch-up queries do not depend on the length of the retained history.
const MAX_HISTORY_VERSIONS: u64 = 32;

pub(super) async fn requires_snapshot_comparison(
    begin: &Dataset,
    end_version: u64,
) -> Result<bool> {
    let begin_version = begin.version().version;
    if end_version - begin_version > MAX_HISTORY_VERSIONS {
        return Ok(true);
    }
    // Read forward from the beginning: the end manifest may have local metadata edits.
    let mut transactions = stream::iter((begin_version + 1)..=end_version)
        .map(|version| begin.read_transaction_by_version(version))
        .buffered(get_num_compute_intensive_cpus());
    while let Some(transaction) = transactions.next().await {
        match transaction {
            Ok(Some(transaction)) => {
                if matches!(transaction.operation, Operation::Restore { .. }) {
                    return Ok(true);
                }
            }
            // Retained endpoints can outlive intermediate manifests or transactions.
            // Without that history, version filters cannot rule out a restore.
            Ok(None) => return Ok(true),
            Err(error)
                if error.is_not_found()
                    || matches!(
                        error,
                        Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
                    ) =>
            {
                return Ok(true);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(false)
}

pub(super) fn compare_snapshot_rows(
    begin: Arc<Dataset>,
    end: Arc<Dataset>,
    rows: DatasetRecordBatchStream,
    projection: ProjectionPlan,
    change: RowChange,
) -> Result<DatasetRecordBatchStream> {
    let schema = rows.schema();
    // Classify metadata batches before loading user columns. Compaction and wide
    // ranges can otherwise read all end data even when no rows changed.
    let rows = rows
        .try_filter_map(move |batch| {
            let begin = begin.clone();
            async move {
                let mask = snapshot_row_mask(&begin, &batch, change).await?;
                if mask.true_count() == 0 {
                    return Ok(None);
                }
                Ok(Some(arrow_select::filter::filter_record_batch(
                    &batch, &mask,
                )?))
            }
        })
        .map_err(DataFusionError::from);
    let input = Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
        schema, rows,
    ))));
    let physical_projection = projection.physical_projection.clone();
    let mut scanner = Scanner::new(end);
    scanner.set_projection_plan(projection);
    let plan = scanner.take(input, physical_projection)?;
    let output = scanner.calculate_final_projection(plan.schema().as_ref())?;
    let plan = Arc::new(ProjectionExec::try_new(output, plan)?);
    Ok(DatasetRecordBatchStream::new(execute_plan(
        plan,
        LanceExecutionOptions::default(),
    )?))
}

pub(super) async fn snapshot_row_mask(
    begin: &Dataset,
    batch: &RecordBatch,
    change: RowChange,
) -> Result<BooleanArray> {
    let ids = batch
        .column_by_name(ROW_ID)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::internal("snapshot comparison is missing stable row ids"))?;
    let versions = batch
        .column_by_name(ROW_LAST_UPDATED_AT_VERSION)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::internal("snapshot comparison is missing row update versions"))?;
    let projection =
        ProjectionRequest::try_from_columns([ROW_ID, ROW_LAST_UPDATED_AT_VERSION], begin.schema())?;
    // Read only metadata for this batch's ids. Deleted and unknown ids are omitted.
    let old = begin.take_rows(ids.values(), projection).await?;
    let old_ids = old
        .column_by_name(ROW_ID)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::internal("snapshot take is missing stable row ids"))?;
    let old_versions = old
        .column_by_name(ROW_LAST_UPDATED_AT_VERSION)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| Error::internal("snapshot take is missing row update versions"))?;
    let old_versions: HashMap<_, _> = old_ids
        .values()
        .iter()
        .copied()
        .zip(old_versions.iter())
        .collect();
    Ok(ids
        .values()
        .iter()
        .zip(versions.iter())
        .map(|(id, version)| match (change, old_versions.get(id)) {
            (RowChange::Inserted | RowChange::Upserted, None) => true,
            (RowChange::Updated | RowChange::Upserted, Some(old_version)) => {
                *old_version != version
            }
            _ => false,
        })
        .collect())
}
