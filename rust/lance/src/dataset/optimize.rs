// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Table maintenance for optimizing table layout.
//!
//! As a table is updated, its layout can become suboptimal. For example, if
//! a series of small streaming appends are performed, eventually there will be
//! a large number of small files. This imposes an overhead to track the large
//! number of files and for very small files can make it harder to read data
//! efficiently. In this case, files can be compacted into fewer larger files.
//!
//! To compact files in a table, use the [compact_files] method. This currently
//! can compact in two cases:
//!
//! 1. If a fragment has fewer rows than the target number of rows per fragment.
//!    A reliable main data file must also be below the configured small-file
//!    size threshold. The fragment must have neighbors that are candidates for
//!    compaction.
//! 2. If a fragment has a higher percentage of deleted rows than the provided
//!    threshold.
//!
//! In addition to the rules above there may be restrictions due to indexes.
//! When a fragment is compacted its row ids change and any index that contained
//! that fragment will be remapped.  However, we cannot combine indexed fragments
//! with unindexed fragments.
//!
//! ```rust
//! # use std::sync::Arc;
//! # use tokio::runtime::Runtime;
//! # use arrow_array::{RecordBatch, RecordBatchIterator, Int64Array};
//! # use arrow_schema::{Schema, Field, DataType};
//! use lance::{dataset::WriteParams, Dataset, dataset::optimize::compact_files};
//! // Remapping indices is ignored in this example.
//! use lance::dataset::optimize::IgnoreRemap;
//!
//! # let mut rt = Runtime::new().unwrap();
//! # rt.block_on(async {
//! #
//! # let test_dir = lance_core::utils::tempfile::TempStrDir::default();
//! # let uri = test_dir.to_string();
//! let schema = Arc::new(Schema::new(vec![Field::new("test", DataType::Int64, false)]));
//! let data = RecordBatch::try_new(
//!     schema.clone(),
//!     vec![Arc::new(Int64Array::from_iter_values(0..10_000))]
//! ).unwrap();
//! let reader = RecordBatchIterator::new(vec![Ok(data)], schema);
//!
//! // Write 100 small files
//! let write_params = WriteParams { max_rows_per_file: 100, ..Default::default()};
//! let mut dataset = Dataset::write(reader, &uri, Some(write_params)).await.unwrap();
//! assert_eq!(dataset.get_fragments().len(), 100);
//!
//! // Use compact_files() to consolidate the data to 1 fragment
//! let metrics = compact_files(&mut dataset, Default::default(), None).await.unwrap();
//! assert_eq!(metrics.fragments_removed, 100);
//! assert_eq!(metrics.fragments_added, 1);
//! assert_eq!(dataset.get_fragments().len(), 1);
//! # })
//! ```
//!
//! ## Distributed execution
//!
//! The [compact_files] method internally can use multiple threads, but
//! sometimes you might want to run it across multiple machines. To do this,
//! use the task API.
//!
//! ```text
//!                                      ┌──► CompactionTask.execute() ─► RewriteResult ─┐
//! plan_compaction() ─► CompactionPlan ─┼──► CompactionTask.execute() ─► RewriteResult ─┼─► commit_compaction()
//!                                      └──► CompactionTask.execute() ─► RewriteResult ─┘
//! ```
//!
//! [plan_compaction()] produces a [CompactionPlan]. This can be split into multiple
//! [CompactionTask], which can be serialized and sent to other machines. Calling
//! [CompactionTask::execute()] performs the compaction and returns a [RewriteResult].
//! The [RewriteResult] can be sent back to the coordinator, which can then call
//! [commit_compaction()] to commit the changes to the dataset.
//!
//! It's not required that all tasks are passed to [commit_compaction]. If some
//! didn't complete successfully or before a deadline, they can be omitted and
//! the successful tasks can be committed. You can also commit in batches if
//! you wish. As long as the tasks don't rewrite any of the same fragments,
//! they can be committed in any order.
use std::sync::Arc;

use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::utils::tracing::{DATASET_COMPACTING_EVENT, TRACE_DATASET_EVENTS};
use lance_table_runtime::optimize as runtime;
use serde::{Deserialize, Serialize};
use tracing::info;

use super::index::DatasetIndexRemapperOptions;
use crate::{Dataset, Result};

mod hooks;
mod planner;
mod regroup;
pub mod remapping;

pub use lance_table_runtime::blob::evacuation::{PackEvacuationMetrics, PackEvacuationOptions};
pub use planner::{
    CompactionPlan, CompactionPlanWithOutputBases, CompactionPlanner, CompactionPlanningResult,
    CompactionPlanningResultWithOutputBases, DefaultCompactionPlanner, plan_compaction,
};
pub use regroup::RegroupMetrics;
pub(crate) use regroup::regroup_column_groups;
pub use remapping::{IgnoreRemap, IndexRemapper, IndexRemapperOptions, RemappedIndex};
pub use runtime::{
    COMPACTION_CONFIG_PREFIX, CompactionCommitError, CompactionGroup, CompactionMetrics,
    CompactionMode, CompactionOptions, CompactionPhaseOutcome, CompactionProgress,
    CompactionProgressCallback, CompactionScope, CompactionTaskKind, IndexRemapMode,
    RepackFileSpec, RepackFragmentRequest, RepackedFiles, RepackedPlanFiles, RewriteResult,
    SourceBudgetLimit, SourceBudgetMode, SourceBudgetSummary, TaskData,
};

use hooks::LanceCompactionHooks;

/// Restore per-group files without changing the group width.
///
/// Compaction and update repair use this so routine maintenance does not split
/// an anchored group; the explicit [`Dataset::regroup_column_groups`] keeps
/// that freedom.
pub(crate) async fn regroup_columns_preserving_groups(
    dataset: &mut Dataset,
    options: &CompactionOptions,
) -> Result<Option<RegroupMetrics>> {
    regroup::regroup_columns_preserving_groups(dataset, options).await
}

/// Compacts the files in the dataset.
///
/// By default, this does a few things:
///  * Removes deleted rows from fragments.
///  * Removes dropped columns from fragments.
///  * Merges fragments that are too small.
///
/// With [`CompactionOptions::max_data_files_per_fragment`] set, it also
/// repacks the columns of a fragment spread over too many data files into
/// fewer files without moving its rows. A run that both
/// rewrites fragments and repacks columns commits the two separately (see
/// [`commit_compaction`]). [`CompactionOptions::scope`] limits a run to one
/// kind of task.
///
/// Each rewrite task preserves the relative order of surviving rows. Rewritten
/// fragments receive new IDs, so compaction can change row order across the dataset.
///
/// If no compaction is needed, this method will not make a new version of the table.
pub async fn compact_files(
    dataset: &mut Dataset,
    options: CompactionOptions,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>, // These will be deprecated later
) -> Result<CompactionMetrics> {
    compact_files_impl(dataset, options, remap_options, None).await
}

/// Compact files and report task execution progress as tasks complete.
///
/// The callback is called once with zero completed tasks and the plan's task
/// count, then once per successfully executed task. Tasks may finish in any
/// order. A count equal to the total does not mean the rewrite is committed;
/// wait for this function to return successfully before treating it as published.
/// A no-op plan reports zero completed and zero total tasks. Keep callbacks
/// short and non-blocking.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::optimize::*;
/// # async fn run(dataset: &mut Dataset) -> Result<()> {
/// let _metrics = compact_files_with_progress(dataset, Default::default(), None, &|p| {
///     tracing::info!(completed = p.completed_tasks, total = p.total_tasks);
/// }).await?;
/// # Ok(()) }
/// ```
pub async fn compact_files_with_progress(
    dataset: &mut Dataset,
    options: CompactionOptions,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>,
    progress: &CompactionProgressCallback<'_>,
) -> Result<CompactionMetrics> {
    compact_files_impl(dataset, options, remap_options, Some(progress)).await
}

async fn compact_files_impl(
    dataset: &mut Dataset,
    options: CompactionOptions,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>,
    progress: Option<&CompactionProgressCallback<'_>>,
) -> Result<CompactionMetrics> {
    info!(target: TRACE_DATASET_EVENTS, event=DATASET_COMPACTING_EVENT, uri = &dataset.table_state.uri);
    let remap_options =
        remap_options.unwrap_or_else(|| Arc::new(DatasetIndexRemapperOptions::default()));
    let planner =
        DefaultCompactionPlanner::new(options)?.with_index_remapper(remap_options.as_ref());
    // Keep the compaction state machine from inflating callers' futures.
    Box::pin(compact_files_with_planner_impl(
        dataset,
        Some(remap_options),
        &planner,
        progress,
    ))
    .await
}

pub async fn compact_files_with_planner(
    dataset: &mut Dataset,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>, // These will be deprecated later
    planner: &dyn CompactionPlanner,
) -> Result<CompactionMetrics> {
    compact_files_with_planner_impl(dataset, remap_options, planner, None).await
}

async fn compact_files_with_planner_impl(
    dataset: &mut Dataset,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>,
    planner: &dyn CompactionPlanner,
    progress: Option<&CompactionProgressCallback<'_>>,
) -> Result<CompactionMetrics> {
    let remap_options =
        remap_options.unwrap_or_else(|| Arc::new(DatasetIndexRemapperOptions::default()));
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let plan = planner.plan(dataset).await?;
    let regroup_options = plan.options().clone();
    let bindings = LanceCompactionHooks::new(dataset, Some(remap_options.as_ref()));
    let mut table = dataset.table_view().to_table();
    let result = runtime::execute_compaction_plan_with_progress(
        &mut table,
        plan.into(),
        &bindings.runtime(),
        &scope.stages(),
        progress,
    )
    .await;
    dataset.set_table(table);
    let mut metrics = result?;
    scope.finish();

    // A fragment rewrite writes one all-column file per output fragment. That
    // file spans every column group, so without this pass a routine compaction
    // would either leave the file in the root or drop the column-group layout.
    // Repacking the rewritten fragments restores per-group files without moving
    // rows. This is a no-op for datasets without column groups.
    if let Some(regroup) = Box::pin(regroup::regroup_columns_preserving_groups(
        dataset,
        &regroup_options,
    ))
    .await?
    {
        info!(
            "Regrouped {} fragments into per-column-group files: +{} / -{} files",
            regroup.fragments, regroup.files_added, regroup.files_removed
        );
        metrics.files_added += regroup.files_added;
        metrics.files_removed += regroup.files_removed;
    }

    Ok(metrics)
}

/// Execute and commit an explicit grouped plan using the destinations it recorded.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::optimize::*;
/// # async fn compact(dataset: &mut Dataset, group: CompactionGroup, base_id: u32) -> Result<()> {
/// let planner = DefaultCompactionPlanner::new(CompactionOptions::default())?;
/// let planned = planner.plan_groups_with_output_bases(dataset, vec![(group, Some(base_id))]).await?;
/// execute_compaction_plan_with_output_bases(dataset, planned.plan, None).await?;
/// # Ok(()) }
/// ```
pub async fn execute_compaction_plan_with_output_bases(
    dataset: &mut Dataset,
    plan: CompactionPlanWithOutputBases,
    remap_options: Option<Arc<dyn IndexRemapperOptions>>,
) -> Result<CompactionMetrics> {
    let remap_options =
        remap_options.unwrap_or_else(|| Arc::new(DatasetIndexRemapperOptions::default()));
    let bindings = LanceCompactionHooks::new(dataset, Some(remap_options.as_ref()));
    let mut table = dataset.table_view().to_table();
    let result =
        runtime::execute_compaction_plan_with_output_bases(&mut table, plan.0, &bindings.runtime())
            .await;
    dataset.set_table(table);
    result
}

/// Plan explicit V2 column repacks for the specified fragments.
///
/// Each [RepackFileSpec] maps top-level non-Blob field IDs to a single file
/// in primary storage or a registered base. The plan pins the input snapshot.
/// Only read batch size, I/O buffer size, writer cache size, output file
/// version, and transaction properties can override compaction defaults.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::optimize::*;
/// # async fn move_column(dataset: &mut Dataset, fragment_id: u64, field_id: i32, base_id: u32) -> Result<()> {
/// let plan = plan_repack_columns_with_output_bases(dataset, vec![RepackFragmentRequest {
///     fragment_id,
///     files: vec![RepackFileSpec {
///         columns: vec![field_id],
///         output_base_id: Some(base_id),
///     }],
/// }], CompactionOptions::default())?;
/// execute_repack_plan_with_output_bases(dataset, plan).await?;
/// # Ok(()) }
/// ```
pub fn plan_repack_columns_with_output_bases(
    dataset: &Dataset,
    requests: Vec<RepackFragmentRequest>,
    options: CompactionOptions,
) -> Result<RepackPlanWithOutputBases> {
    let table = dataset.table_view().to_table();
    runtime::plan_repack_columns_with_output_bases(&table, requests, options)
        .map(RepackPlanWithOutputBases)
}

/// Plan column repacks that are published together with the V2 column-group
/// actions which own the new layout (the explicit regroup path).
pub(crate) fn plan_repack_columns_for_group_actions(
    dataset: &Dataset,
    requests: Vec<RepackFragmentRequest>,
    options: CompactionOptions,
) -> Result<RepackPlanWithOutputBases> {
    let table = dataset.table_view().to_table();
    runtime::plan_repack_columns_for_group_actions(&table, requests, options)
        .map(RepackPlanWithOutputBases)
}

/// Rewrite the specified column groups serially and publish one snapshot.
/// See [plan_repack_columns_with_output_bases] for an example.
/// Fragment IDs, row addresses, and index coverage are preserved.
pub async fn execute_repack_plan_with_output_bases(
    dataset: &mut Dataset,
    plan: RepackPlanWithOutputBases,
) -> Result<CompactionMetrics> {
    let bindings = LanceCompactionHooks::new(dataset, None);
    let mut table = dataset.table_view().to_table();
    let result =
        runtime::execute_repack_plan_with_output_bases(&mut table, plan.0, &bindings.runtime())
            .await;
    dataset.set_table(table);
    result
}

/// Execute an explicit column-repack plan and return the new files without
/// publishing them.
///
/// Used by the explicit regroup API, which publishes the files inside a V2
/// composite that also updates the column-group definitions. The caller owns
/// the returned files until it commits them; see
/// [`cleanup_repacked_plan_files`] for abandoning an unpublished result.
pub(crate) async fn execute_repack_plan_files(
    dataset: &Dataset,
    plan: RepackPlanWithOutputBases,
) -> Result<RepackedPlanFiles> {
    let table = dataset.table_view().to_table();
    let bindings = LanceCompactionHooks::new(dataset, None);
    runtime::execute_repack_plan_files(&table, plan.0, &bindings.runtime()).await
}

/// Delete the files of a repack plan that was executed but never committed.
///
/// Only valid before the commit is attempted; once a commit may have landed,
/// leave the files to dataset GC.
pub(crate) async fn cleanup_repacked_plan_files(dataset: &Dataset, files: &RepackedPlanFiles) {
    let table = dataset.table_view().to_table();
    runtime::cleanup_repacked_plan_files(&table, files).await;
}

/// Commit the results of file compaction.
///
/// It is not required that all tasks are passed to this method. If some failed,
/// they can be omitted and the successful tasks can be committed. However, once
/// some of the tasks have been committed, the remainder of the tasks will not
/// be able to be committed and should be considered cancelled.
///
/// Fragment rewrites commit as one `Operation::Rewrite`, then column repacks
/// as one `Operation::DataReplacement` that moves values without changing
/// them. A fragment in both kinds of result is rejected before either commit.
/// If the repack commit fails, the rewrite stays committed and `dataset` is
/// left at its version; plan again rather than passing the same results back,
/// since their rewrites would conflict with the commit that landed.
///
/// With stable row IDs, tasks that recorded their row-address moves (see
/// [`CompactionOptions::defer_index_remap`]) commit them even if `options` does not
/// set `defer_index_remap`; either all rewrite results or none must have
/// recorded them. Results that did not record commit without recording, also
/// on a table that has a fragment reuse index.
pub async fn commit_compaction(
    dataset: &mut Dataset,
    completed_tasks: Vec<RewriteResult>,
    remap_options: Arc<dyn IndexRemapperOptions>,
    options: &CompactionOptions,
) -> Result<CompactionMetrics> {
    commit_compaction_with_outcome(dataset, completed_tasks, remap_options, options)
        .await
        .map_err(|error| error.source)
}

/// Commit distributed tasks and report each data phase's publication if the call fails.
///
/// Use this when the coordinator must account for a rewrite that published before
/// a repack failed. Only published phases carry a version and completed metrics.
/// Replan against a fresh snapshot after a conflict or an unknown outcome.
///
/// ```
/// # use std::sync::Arc;
/// # use lance::Dataset;
/// # use lance::dataset::{index::DatasetIndexRemapperOptions, optimize::*};
/// # async fn example(dataset: &mut Dataset, tasks: Vec<RewriteResult>) -> lance::Result<()> {
/// let remapper = Arc::new(DatasetIndexRemapperOptions::default());
/// if let Err(error) = commit_compaction_with_outcome(dataset, tasks, remapper, &Default::default()).await {
///     if let CompactionPhaseOutcome::Published { version, .. } = error.rewrite {
///         tracing::info!(version, "fragment rewrites published");
///     }
///     return Err(error.source);
/// }
/// # Ok(())
/// # }
/// ```
pub async fn commit_compaction_with_outcome(
    dataset: &mut Dataset,
    completed_tasks: Vec<RewriteResult>,
    remap_options: Arc<dyn IndexRemapperOptions>,
    options: &CompactionOptions,
) -> std::result::Result<CompactionMetrics, Box<CompactionCommitError>> {
    let mut table = dataset.table_view().to_table();
    let bindings = LanceCompactionHooks::new(dataset, Some(remap_options.as_ref()));
    let result = runtime::commit_compaction_with_outcome(
        &mut table,
        completed_tasks,
        options,
        &bindings.runtime(),
    )
    .await;
    // If a later repack fails, the earlier rewrite can already be published.
    dataset.set_table(table);
    result
}

/// A standalone task that can be serialized and sent to another machine for
/// execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionTask {
    pub task: TaskData,
    pub read_version: u64,
    pub options: CompactionOptions,
}

impl CompactionTask {
    /// Run the compaction task and return the result. A
    /// [`CompactionTaskKind::RewriteFragments`] task rewrites its fragments
    /// into new ones; a [`CompactionTaskKind::RepackColumns`] task writes new
    /// data files for its fragment.
    ///
    /// This result should be later passed to
    /// [`crate::dataset::optimize::commit_compaction`] to commit
    /// the changes to the dataset.
    ///
    /// Note: you should pass the version of the dataset that is the same as
    /// the read version for this task (the same version from which the
    /// compaction was planned).
    pub async fn execute(&self, dataset: &Dataset) -> Result<RewriteResult> {
        let table = dataset.table_view().to_table();
        let bindings = LanceCompactionHooks::new(dataset, None);
        runtime::execution::execute_task(
            &table,
            self.read_version,
            &self.task,
            &self.options,
            &bindings.runtime(),
        )
        .await
    }
}

/// A serializable grouped rewrite task with its output placement.
///
/// Use [CompactionPlanWithOutputBases::compaction_tasks] to obtain these tasks
/// and send them to workers that support this task type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CompactionTaskWithOutputBase(pub(super) runtime::CompactionTaskWithOutputBase);

impl CompactionTaskWithOutputBase {
    /// The registered destination base ID, or `None` for primary storage.
    pub fn output_base_id(&self) -> Option<u32> {
        self.0.output_base_id()
    }

    /// Execute the rewrite on its planned snapshot and return an ordinary rewrite
    /// result for [commit_compaction].
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::optimize::{CompactionTaskWithOutputBase, RewriteResult};
    /// # async fn run(dataset: &Dataset, task: CompactionTaskWithOutputBase) -> Result<RewriteResult> {
    /// task.execute(dataset).await
    /// # }
    /// ```
    pub async fn execute(&self, dataset: &Dataset) -> Result<RewriteResult> {
        let table = dataset.table_view().to_table();
        let bindings = LanceCompactionHooks::new(dataset, None);
        self.0.execute_with_hooks(&table, &bindings.runtime()).await
    }
}

/// A planned set of explicit column-repack tasks targeting registered output bases.
///
/// Build it with [plan_repack_columns_with_output_bases], then write and commit
/// it with [execute_repack_plan_with_output_bases] on the same dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RepackPlanWithOutputBases(pub(super) runtime::RepackPlanWithOutputBases);

impl RepackPlanWithOutputBases {
    /// Number of fragment repack tasks in this plan.
    pub fn num_tasks(&self) -> usize {
        self.0.num_tasks()
    }

    /// Dataset version this plan was built against.
    pub fn read_version(&self) -> u64 {
        self.0.read_version()
    }

    /// Compaction options carried by this plan.
    pub fn options(&self) -> &CompactionOptions {
        self.0.options()
    }
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
use tests::rewrite_files;
