// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reader side: check one assigned task against the reader's dataset and scan it.

use std::sync::Arc;

use arrow_schema::Schema as ArrowSchema;
use datafusion_expr::utils::conjunction;
use lance_core::{Error, Result};
use lance_datafusion::exec::{LanceExecutionOptions, get_session_context};
use lance_datafusion::substrait::{parse_substrait, prune_schema_for_substrait};

use super::ScanDescriptor;
use crate::Dataset;
use crate::dataset::scanner::DatasetRecordBatchStream;

/// Stream the rows of the task in `assignment`, one of the assignments that
/// [`plan_scan_tasks`](crate::dataset::scanner::plan_scan_tasks) encoded with
/// `descriptor`.
///
/// Experimental: the planner and the readers must run the same Lance build.
///
/// `dataset` is the reader's own handle, opened with its own storage options
/// at the planned version. Its URI, version and manifest ETag must match the
/// plan. The [table UUID](Dataset::uuid) and
/// [snapshot identity](Dataset::snapshot_identity) must each match the plan
/// in both presence and value. A handle without an ETag returns
/// [`Error::NotSupported`]. When both identities are absent, independent
/// `memory://` stores can share the same URI, version and ETag.
/// The assignment must hold one unaltered task of the descriptor's task set.
/// These checks run before any data is read. Dropping the stream cancels the
/// scan.
///
/// ```
/// # use futures::TryStreamExt;
/// # use lance::dataset::scanner::execute_scan_task;
/// # use lance::{Dataset, Result};
/// # async fn example(worker: &Dataset, descriptor: &[u8], assignment: &[u8]) -> Result<()> {
/// let stream = execute_scan_task(worker, descriptor, assignment).await?;
/// let batches = stream.try_collect::<Vec<_>>().await?;
/// # Ok(())
/// # }
/// ```
pub async fn execute_scan_task(
    dataset: &Dataset,
    descriptor: &[u8],
    assignment: &[u8],
) -> Result<DatasetRecordBatchStream> {
    let descriptor = ScanDescriptor::decode(descriptor)?;
    let slices = descriptor.decode_assignment(assignment)?;
    check_table(&descriptor, dataset)?;

    let table = &descriptor.table;
    let schema = Arc::new(prune_schema_for_substrait(&ArrowSchema::from(
        dataset.schema(),
    )));
    let state = get_session_context(&LanceExecutionOptions::default()).state();
    let mut filters = Vec::with_capacity(descriptor.predicates.len());
    for (index, predicate) in descriptor.predicates.iter().enumerate() {
        let filter = parse_substrait(predicate, schema.clone(), &state)
            .await
            .map_err(|err| {
                Error::invalid_input(format!(
                    "cannot decode predicate {index} of the scan of version {} of dataset {}: \
                     {err}",
                    table.version, table.uri
                ))
            })?;
        filters.push(filter);
    }
    let mut scanner = dataset.scan();
    scanner.project(&descriptor.columns)?;
    if let Some(filter) = conjunction(filters) {
        scanner.filter_expr(filter);
    }
    scanner.with_fragment_slices(&slices).await?;
    scanner.try_into_stream().await
}

/// Check that `dataset` is the table version named by the descriptor.
fn check_table(descriptor: &ScanDescriptor, dataset: &Dataset) -> Result<()> {
    let table = &descriptor.table;
    if dataset.uri() != table.uri || dataset.version_id() != table.version {
        return Err(Error::invalid_input(format!(
            "the supplied dataset is not version {} of dataset {} that the scan was planned on: \
             it is version {} of dataset {}",
            table.version,
            table.uri,
            dataset.version_id(),
            dataset.uri()
        )));
    }
    // Another store can repeat the URI, the version and the manifest ETag.
    let supplied_uuid = dataset.uuid();
    if supplied_uuid != descriptor.table_uuid {
        return Err(Error::invalid_input(format!(
            "the supplied dataset is not version {} of dataset {} that the scan was planned on: \
             its table UUID is {supplied_uuid:?}, the planned one is {:?}",
            table.version, table.uri, descriptor.table_uuid
        )));
    }
    let supplied = dataset.snapshot_identity().map(|id| id.to_string());
    if supplied != descriptor.snapshot_id {
        return Err(Error::invalid_input(format!(
            "the supplied dataset is not version {} of dataset {} that the scan was planned on: \
             its snapshot identity is {supplied:?}, the planned one is {:?}",
            table.version, table.uri, descriptor.snapshot_id
        )));
    }
    // URI and version alone do not tell apart two tables written at one path.
    match (&table.manifest_etag, &dataset.manifest_location().e_tag) {
        (Some(planned), Some(supplied)) if planned == supplied => Ok(()),
        (Some(planned), Some(supplied)) => Err(Error::invalid_input(format!(
            "the supplied dataset is not version {} of dataset {} that the scan was planned on: \
             its manifest ETag is {supplied}, the planned one is {planned}",
            table.version, table.uri
        ))),
        (planned, supplied) => Err(Error::not_supported(format!(
            "cannot check that the supplied dataset is version {} of dataset {} that the scan \
             was planned on: the planned manifest ETag is {planned:?}, the supplied one is \
             {supplied:?}",
            table.version, table.uri
        ))),
    }
}
