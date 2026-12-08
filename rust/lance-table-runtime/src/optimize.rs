// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Plan, execute and publish table compaction.
//!
//! Use [compact_files] for a local run. To distribute work, call
//! [plan_compaction], serialize the [CompactionTask]s returned by
//! [CompactionPlan::compaction_tasks], then execute them against the same
//! table and pass the results to [commit_compaction].

use std::collections::{HashMap, hash_map::Entry};
use std::sync::atomic::{AtomicBool, Ordering};

use futures::{StreamExt, future::ready};
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::utils::tracing::{DATASET_COMPACTING_EVENT, TRACE_DATASET_EVENTS};
use lance_core::{Error, Result};
use lance_table::format::{ColumnGroupPlacement, Manifest};
use tracing::info;

use crate::Table;
use crate::blob::BlobPayloadInventory;
use crate::write::{cleanup_data_fragments, resolve_column_group_bases};

mod binary_copy;
mod column_layout;
#[doc(hidden)]
pub mod commit;
#[doc(hidden)]
pub mod execution;
mod hooks;
#[doc(hidden)]
pub mod planning;
mod reader;
pub mod remapping;
#[doc(hidden)]
pub mod repack;

pub use column_layout::FragmentColumnLayoutStats;
pub use commit::{
    CompactionCommitError, CompactionPhaseOutcome, commit_compaction, commit_compaction_with_hooks,
    commit_compaction_with_outcome,
};
pub use execution::{
    CompactionMetrics, CompactionTask, CompactionTaskWithOutputBase, RepackedFiles, RewriteResult,
};
pub use hooks::{
    CompactionHooks, CompactionIndexHook, CompactionIndexSegment, IndexRemapperFactory,
};
pub use planning::{
    COMPACTION_CONFIG_PREFIX, CompactionGroup, CompactionMode, CompactionOptions, CompactionPlan,
    CompactionPlanWithOutputBases, CompactionPlanner, CompactionPlanningResult,
    CompactionPlanningResultWithOutputBases, CompactionScope, CompactionTaskKind,
    DefaultCompactionPlanner, IndexRemapMode, SourceBudgetLimit, SourceBudgetMode,
    SourceBudgetSummary, TaskData, plan_compaction,
};
pub use remapping::{IgnoreRemap, IndexRemapper, RemapResult, RemappedIndex};
pub use repack::{
    RepackFileSpec, RepackFragmentRequest, RepackPlanWithOutputBases,
    execute_repack_plan_with_output_bases, plan_repack_columns_with_output_bases,
};

use execution::{
    compaction_snapshot, refuse_stale_output_clustering, resolve_rewrite_output_base,
    validate_grouped_rewrite_task,
};
use planning::validate_fragment_groups_preserve_index_boundaries;

fn validate_automatic_repacks<'a>(
    manifest: &Manifest,
    task_kinds: impl IntoIterator<Item = &'a CompactionTaskKind>,
) -> Result<()> {
    if task_kinds
        .into_iter()
        .any(|kind| matches!(kind, CompactionTaskKind::RepackColumns { .. }))
        && ColumnGroupPlacement::from_manifest(manifest)?.is_some()
    {
        return Err(Error::not_supported(
            "Automatic column repacking would discard active column group placement; use an explicit migration or a fragment rewrite",
        ));
    }
    Ok(())
}

/// Merge small fragments and materialize deletions and overlays without
/// reordering the rows within a task. See [CompactionOptions] for repacking
/// columns without moving rows.
pub async fn compact_files(
    table: &mut Table,
    options: CompactionOptions,
) -> Result<CompactionMetrics> {
    info!(target: TRACE_DATASET_EVENTS, event=DATASET_COMPACTING_EVENT, uri = table.uri());
    let planner = DefaultCompactionPlanner::new(options)?;
    Box::pin(compact_files_with_planner(table, &planner)).await
}

/// Compact a table using a caller-supplied planning strategy.
pub async fn compact_files_with_planner(
    table: &mut Table,
    planner: &dyn CompactionPlanner,
) -> Result<CompactionMetrics> {
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let plan = planner.plan(table).await?;
    let metrics = execute_compaction_plan_with_stages(
        table,
        plan,
        &CompactionHooks::default(),
        &scope.stages(),
    )
    .await?;
    scope.finish();
    Ok(metrics)
}

/// Execute and publish an already computed plan using locally bound hooks.
pub async fn execute_compaction_plan(
    table: &mut Table,
    plan: CompactionPlan,
    hooks: &CompactionHooks<'_>,
) -> Result<CompactionMetrics> {
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let metrics = execute_compaction_plan_with_stages(table, plan, hooks, &scope.stages()).await?;
    scope.finish();
    Ok(metrics)
}

/// Execute and publish a grouped plan with explicitly selected output bases.
///
/// Files are written to the bases from the plan's read snapshot. If the rewrite
/// is known not to have been published, those same locations are used for cleanup.
///
/// ```
/// # use lance_core::Result;
/// # use lance_table_runtime::{Table, optimize::*};
/// # async fn run(table: &mut Table, group: CompactionGroup, base_id: u32) -> Result<()> {
/// let hooks = CompactionHooks::default();
/// let planner = DefaultCompactionPlanner::new(CompactionOptions::default())?;
/// let plan = planner
///     .plan_groups_with_output_bases_and_hooks(table, vec![(group, Some(base_id))], &hooks)
///     .await?.plan;
/// execute_compaction_plan_with_output_bases(table, plan, &hooks).await?;
/// # Ok(()) }
/// ```
pub async fn execute_compaction_plan_with_output_bases(
    table: &mut Table,
    plan: CompactionPlanWithOutputBases,
    hooks: &CompactionHooks<'_>,
) -> Result<CompactionMetrics> {
    for (task, _) in &plan.tasks_with_output_bases {
        validate_grouped_rewrite_task(task)?;
    }
    let scope = OperationScope::start(ObservedOperation::Compaction, || None)?;
    let metrics = execute_tasks_with_stages(
        table,
        plan.tasks_with_output_bases,
        plan.read_version,
        &plan.options,
        hooks,
        &scope.stages(),
    )
    .await?;
    scope.finish();
    Ok(metrics)
}

/// Execute a plan within the caller's compaction operation.
#[doc(hidden)]
pub async fn execute_compaction_plan_with_stages(
    table: &mut Table,
    plan: CompactionPlan,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
) -> Result<CompactionMetrics> {
    execute_tasks_with_stages(
        table,
        plan.tasks.into_iter().map(|task| (task, None)).collect(),
        plan.read_version,
        &plan.options,
        hooks,
        stages,
    )
    .await
}

async fn execute_tasks_with_stages(
    table: &mut Table,
    tasks: Vec<(TaskData, Option<u32>)>,
    read_version: u64,
    options: &CompactionOptions,
    hooks: &CompactionHooks<'_>,
    stages: &StageReporter,
) -> Result<CompactionMetrics> {
    if !hooks
        .remapper
        .is_some_and(|remapper| remapper.supports_vector_segment_replacement())
        || options.defer_index_remap
        || table.manifest.uses_stable_row_ids()
    {
        validate_fragment_groups_preserve_index_boundaries(
            table,
            tasks.iter().map(|(task, _)| task.fragments.as_slice()),
            hooks,
        )
        .await?;
    }

    // A custom plan can bypass the option validation normally done at planning.
    if options.num_threads == Some(0) {
        return Err(Error::invalid_input(
            "CompactionOptions::num_threads must be greater than 0 (use None for the default)",
        ));
    }
    if tasks.is_empty() {
        return Ok(CompactionMetrics::default());
    }
    let has_rewrites = tasks
        .iter()
        .any(|(task, _)| task.kind == CompactionTaskKind::RewriteFragments);
    if has_rewrites && !options.defer_index_remap {
        commit::reject_eager_remap_on_tagged_fri(table).await?;
    }
    let snapshot = compaction_snapshot(table, read_version).await?;
    // Validate caller-supplied plans against the task snapshot before any task can write.
    validate_automatic_repacks(&snapshot.manifest, tasks.iter().map(|(task, _)| &task.kind))?;
    let mut target_bases = HashMap::new();
    for (task, output_base_id) in &tasks {
        refuse_stale_output_clustering(&table.manifest, task)?;
        if let Some(base_id) = *output_base_id
            && let Entry::Vacant(entry) = target_bases.entry(base_id)
        {
            entry.insert(resolve_rewrite_output_base(&snapshot, options, base_id).await?);
        }
    }
    let placement = if has_rewrites {
        ColumnGroupPlacement::from_manifest(&snapshot.manifest)?
    } else {
        None
    };
    if let Some(placement) = &placement {
        let mut bases: Vec<_> = target_bases.into_values().collect();
        resolve_column_group_bases(&snapshot, placement, &mut bases).await?;
        target_bases = bases.into_iter().map(|base| (base.base_id, base)).collect();
    }

    let concurrency = options
        .num_threads
        .unwrap_or_else(get_num_compute_intensive_cpus);
    // Concurrent tasks share a stage and execute against one read snapshot.
    let execution_stage = stages.start(if has_rewrites {
        "rewrite_files"
    } else {
        "repack_files"
    });
    // Managed blob payloads sit outside every fragment's file list.
    let created_blob_payloads = BlobPayloadInventory::default();
    let mut results = Vec::new();
    {
        let snapshot = snapshot.as_ref();
        let keep_scheduling = AtomicBool::new(true);
        let mut running = futures::stream::iter(tasks)
            .take_while(|_| ready(keep_scheduling.load(Ordering::Relaxed)))
            .map(|(task, output_base_id)| {
                let created_blob_payloads = created_blob_payloads.clone();
                // All explicit IDs were resolved before starting any work.
                let target_base = output_base_id.map(|base_id| &target_bases[&base_id]);
                async move {
                    execution::execute_task_inner(
                        snapshot,
                        &task,
                        options,
                        hooks,
                        Some(created_blob_payloads),
                        target_base,
                    )
                    .await
                }
            })
            .buffer_unordered(concurrency);
        let mut first_error = None;
        while let Some(result) = running.next().await {
            match result {
                Ok(result) => results.push(result),
                Err(error) if target_bases.is_empty() && placement.is_none() => return Err(error),
                Err(error) => {
                    // Finish already-started tasks so all their outputs can be
                    // reclaimed. Ordinary compaction keeps its existing behavior.
                    keep_scheduling.store(false, Ordering::Relaxed);
                    first_error.get_or_insert(error);
                }
            }
        }
        if let Some(error) = first_error {
            let cleanup_bases = target_bases.values().cloned().collect::<Vec<_>>();
            for result in results {
                cleanup_data_fragments(
                    &snapshot.state.object_store,
                    &snapshot.state.base,
                    Some(&cleanup_bases),
                    &result.new_fragments,
                )
                .await;
            }
            created_blob_payloads.delete_all().await;
            return Err(error);
        }
    }
    drop(snapshot);
    execution_stage.complete();
    commit::commit_fresh_compaction(
        table,
        results,
        options,
        hooks,
        stages,
        &created_blob_payloads,
        &target_bases,
    )
    .await
}
