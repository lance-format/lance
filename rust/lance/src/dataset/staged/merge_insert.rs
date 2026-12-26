// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Merge-insert execution and Transaction V2 lowering for [`StagedTransaction`].

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::execution::runtime_env::RuntimeEnv;
use lance_core::{Error, Result};
use lance_datafusion::utils::StreamingWriteSource;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_table::transaction::action::{
    Action, RefreshRowVersionMetadata, RowSelection, SelectedRows,
};
use lance_table_runtime::commit::{
    load_last_updated_at_lineage_for_rewrites, load_rewrite_row_lineage,
};

use super::StagedTransaction;
use crate::dataset::WriteParams;
use crate::dataset::write::merge_insert::exec::{MergeInsertOutput, MergeInsertWriteResult};
use crate::dataset::write::merge_insert::{
    MergeInsertBuilder, MergeInsertParams, MergeInsertWriteMode, MergeStats, SourceDedupeBehavior,
    StagedWriteContext, WhenMatched, WhenNotMatched, WhenNotMatchedBySource,
    resolve_top_level_field_id,
};
use crate::dataset::write::{CommitArtifacts, TargetBaseInfo};

const OVERLAY_UNSUPPORTED: &str =
    "Staged transactions do not support MergeInsertWriteMode::DataOverlay";

/// Builder for executing a merge-insert step inside a [`StagedTransaction`].
pub struct StagedMergeInsertBuilder<'a> {
    tx: &'a mut StagedTransaction,
    builder: MergeInsertBuilder,
}

impl<'a> StagedMergeInsertBuilder<'a> {
    pub(super) fn try_new<I, S>(tx: &'a mut StagedTransaction, on: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let on: Vec<String> = on.into_iter().map(|s| s.as_ref().to_owned()).collect();
        let target = tx.staged_dataset()?;
        let builder = MergeInsertBuilder::try_new(target, on)?;
        Ok(Self { tx, builder })
    }

    /// Specify what should happen when a target row matches a row in the source.
    pub fn when_matched(mut self, behavior: WhenMatched) -> Self {
        self.builder.when_matched(behavior);
        self
    }

    /// Specify what should happen when a source row has no match in the target.
    pub fn when_not_matched(mut self, behavior: WhenNotMatched) -> Self {
        self.builder.when_not_matched(behavior);
        self
    }

    /// Specify what should happen when a target row has no match in the source.
    pub fn when_not_matched_by_source(mut self, behavior: WhenNotMatchedBySource) -> Self {
        self.builder.when_not_matched_by_source(behavior);
        self
    }

    /// Controls whether to use scalar indices for the join probe.
    pub fn use_index(mut self, use_index: bool) -> Self {
        self.builder.use_index(use_index);
        self
    }

    /// Selects how matched rows are written to disk.
    /// Staged transactions do not support [`MergeInsertWriteMode::DataOverlay`].
    pub fn write_mode(mut self, mode: MergeInsertWriteMode) -> Self {
        self.builder.write_mode(mode);
        self
    }

    /// Specify how to handle duplicate source rows.
    pub fn source_dedupe_behavior(mut self, behavior: SourceDedupeBehavior) -> Self {
        self.builder.source_dedupe_behavior(behavior);
        self
    }

    /// Set the exact V2 data file version for rows written by this merge.
    pub fn data_storage_version(mut self, version: LanceFileVersion) -> Self {
        self.builder.data_storage_version(version);
        self
    }

    /// Set the write parameters for the data files this merge writes.
    pub fn with_params(mut self, params: &WriteParams) -> Self {
        self.builder.with_params(params);
        self
    }

    /// Route new fragments produced by this merge to registered base IDs.
    pub fn target_bases(mut self, base_ids: Vec<u32>) -> Self {
        self.builder.target_bases(base_ids);
        self
    }

    /// Like [`Self::target_bases`], referencing bases by name or path URI.
    pub fn target_base_names_or_paths(mut self, refs: Vec<String>) -> Self {
        self.builder.target_base_names_or_paths(refs);
        self
    }

    /// Route new fragments across all registered bases.
    pub fn target_all_bases(mut self, include_primary: bool) -> Self {
        self.builder.target_all_bases(include_primary);
        self
    }

    /// Use the caller's DataFusion runtime for this merge step.
    pub fn with_runtime_env(mut self, runtime: Arc<RuntimeEnv>) -> Self {
        self.builder.with_runtime_env(runtime);
        self
    }

    /// Execute the merge-insert step over a streaming source into the owning transaction.
    pub async fn execute(mut self, source: impl StreamingWriteSource) -> Result<MergeStats> {
        let params = self.builder.params().clone();
        let output = self.build_job()?.execute_uncommitted_output(source).await?;
        self.finish_execution(params, output).await
    }

    /// Execute the merge-insert step over collected batches into the owning transaction.
    pub async fn execute_batches(mut self, batches: Vec<RecordBatch>) -> Result<MergeStats> {
        let params = self.builder.params().clone();
        let output = self
            .build_job()?
            .execute_uncommitted_output_batches(batches)
            .await?;
        self.finish_execution(params, output).await
    }

    fn build_job(&mut self) -> Result<crate::dataset::write::merge_insert::MergeInsertJob> {
        if self.builder.params().write_mode == MergeInsertWriteMode::DataOverlay {
            return Err(Error::not_supported(OVERLAY_UNSUPPORTED));
        }
        let deletion_options = self.tx.deletion_write_options();
        let preserve_below = self
            .tx
            .state
            .changes
            .working_manifest()
            .uses_stable_row_ids()
            .then_some(self.tx.base.manifest.next_row_id);
        Ok(self
            .builder
            .try_build()?
            .with_staged_context(StagedWriteContext {
                deletion_write_options: deletion_options,
                preserve_row_lineage_below: preserve_below,
            }))
    }

    async fn finish_execution(
        mut self,
        params: MergeInsertParams,
        output: MergeInsertOutput,
    ) -> Result<MergeStats> {
        let mut step_artifacts = output.commit_artifacts();
        let applied = self.apply_output(params, output, &mut step_artifacts).await;
        self.tx.finalize_step(step_artifacts, applied).await
    }

    async fn apply_output(
        &mut self,
        params: MergeInsertParams,
        output: MergeInsertOutput,
        step_artifacts: &mut CommitArtifacts,
    ) -> Result<MergeStats> {
        let mut stats = output.stats.clone();
        let write_version = params.write_version(self.builder.dataset());
        let schema = self.builder.dataset().schema();
        let has_by_source_delete = !matches!(
            params.delete_not_matched_by_source,
            WhenNotMatchedBySource::Keep
        );
        let key_filter =
            if stats.num_inserted_rows > 0 && params.primary_key_field_ids(schema).is_some() {
                Some(output.inserted_rows_filter.ok_or_else(|| {
                    Error::internal(
                        "Primary-key merge_insert inserted rows without an inserted_rows_filter",
                    )
                })?)
            } else {
                None
            };
        let mut read_fields_for_fence: Vec<i32> = params
            .on
            .iter()
            .chain(output.condition_target_columns.iter())
            .map(|name| {
                resolve_top_level_field_id(schema, name).ok_or_else(|| {
                    Error::internal(format!(
                        "Merge insert referenced unknown top-level column '{name}' for conflict fencing"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        read_fields_for_fence.sort_unstable();
        read_fields_for_fence.dedup();
        let target_bases_info = output.target_bases_info;

        match output.write_result {
            MergeInsertWriteResult::DataOverlay { .. } => {
                return Err(Error::not_supported(OVERLAY_UNSUPPORTED));
            }
            MergeInsertWriteResult::RewriteRows {
                deletions,
                updated_fragments,
                inserted_fragments,
                ..
            } => {
                self.apply_row_rewrite(
                    deletions,
                    updated_fragments,
                    inserted_fragments,
                    read_fields_for_fence,
                    key_filter,
                    write_version,
                    target_bases_info.as_deref(),
                    &mut stats,
                    step_artifacts,
                )
                .await?;
            }
            MergeInsertWriteResult::RewriteColumns {
                rewritten_fragments,
                inserted_fragments,
                ..
            } => {
                self.apply_column_rewrite(
                    rewritten_fragments,
                    inserted_fragments,
                    read_fields_for_fence,
                    key_filter,
                )
                .await?;
            }
        }

        // By-source deletes depend on no concurrent commit adding rows or changing
        // join/predicate values on untouched fragments since the scanned snapshot.
        if has_by_source_delete {
            self.tx.state.changes.pin_base_version();
        }

        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    async fn apply_row_rewrite(
        &mut self,
        mut deletions: lance_table_runtime::write::DeletionArtifacts,
        mut updated_fragments: Vec<lance_table::format::Fragment>,
        inserted_fragments: Vec<lance_table::format::Fragment>,
        read_fields_for_fence: Vec<i32>,
        key_filter: Option<lance_table::format::key_existence::KeyExistenceFilter>,
        write_version: ConcreteFileVersion,
        target_bases_info: Option<&[TargetBaseInfo]>,
        stats: &mut MergeStats,
        step_artifacts: &mut CommitArtifacts,
    ) -> Result<()> {
        if deletions.is_empty() && updated_fragments.is_empty() && inserted_fragments.is_empty() {
            return Ok(());
        }

        let carry_over_fragments = if self
            .tx
            .state
            .changes
            .working_manifest()
            .uses_stable_row_ids()
            && !updated_fragments.is_empty()
        {
            let local_ids: HashSet<u64> = self
                .tx
                .state
                .changes
                .local_fragment_ids()
                .into_iter()
                .collect();
            let updated_ids: HashSet<u64> = deletions
                .updated
                .iter()
                .map(|entry| entry.fragment_id)
                .collect();
            let removed_ids: HashSet<u64> =
                deletions.removed_fragment_ids.iter().copied().collect();
            let loaded = load_rewrite_row_lineage(
                self.builder.dataset().table_view(),
                &updated_fragments,
                &updated_ids,
                &removed_ids,
            )
            .await?;
            if !loaded.is_empty() {
                self.tx
                    .state
                    .changes
                    .extend_spilled_row_lineage(&Arc::new(loaded))?;
            }
            self.tx
                .state
                .changes
                .resolve_created_at_versions(&mut updated_fragments)?;
            let local_committed_ids = super::local_committed_fragment_ids(
                &self.builder.dataset().manifest.fragments,
                &local_ids,
                self.tx.base.manifest.next_row_id,
            )?;
            let carry_over = super::carry_over_local_committed_fragments(
                self.builder.dataset(),
                &local_committed_ids,
                &mut [&mut deletions],
                write_version,
                Some(self.builder.write_params()),
                target_bases_info,
                step_artifacts,
            )
            .await?;
            add_written_fragment_stats(stats, &carry_over);
            carry_over
        } else {
            Vec::new()
        };

        let fenced_fields = if stats.num_updated_rows > 0 {
            // Row-rewrite updates copy unmodified columns from touched fragments into
            // new fragments; fence assertable columns on touched fragments while
            // Forbid::RelocationFrom guards non-assertable columns.
            self.builder
                .dataset()
                .schema()
                .fields
                .iter()
                .filter(|field| field.children.is_empty() || field.is_packed_struct())
                .map(|field| field.id)
                .collect()
        } else {
            read_fields_for_fence
        };

        let mut step = self.tx.state.changes.step("merge_insert");
        let fence_selections = super::committed_deletion_selections(&step, &deletions)?;
        step.assert_cells_unchanged(fenced_fields, fence_selections)?;
        super::stage_deletions(&mut step, deletions)?;
        step.add_fragments(updated_fragments)?;
        step.add_fragments(inserted_fragments)?;
        if !carry_over_fragments.is_empty() {
            step.add_fragments(carry_over_fragments)?;
        }
        if let Some(key_filter) = key_filter {
            step.assert_unique_keys(key_filter)?;
        }
        step.commit()?;
        Ok(())
    }

    async fn apply_column_rewrite(
        &mut self,
        rewritten_fragments: Vec<lance_table::transaction::FragmentColumnRewrite>,
        inserted_fragments: Vec<lance_table::format::Fragment>,
        read_fields_for_fence: Vec<i32>,
        key_filter: Option<lance_table::format::key_existence::KeyExistenceFilter>,
    ) -> Result<()> {
        if rewritten_fragments.is_empty() && inserted_fragments.is_empty() {
            return Ok(());
        }

        let uses_stable_row_ids = self
            .tx
            .state
            .changes
            .working_manifest()
            .uses_stable_row_ids();
        if uses_stable_row_ids {
            let skip_ids: HashSet<u64> = self
                .tx
                .state
                .changes
                .local_fragment_ids()
                .into_iter()
                .chain(
                    rewritten_fragments
                        .iter()
                        .filter(|rewrite| {
                            self.tx
                                .state
                                .changes
                                .working_manifest()
                                .spilled_row_lineage_for(rewrite.fragment_id)
                                .and_then(|lineage| lineage.last_updated_at.as_ref())
                                .is_some()
                        })
                        .map(|rewrite| rewrite.fragment_id),
                )
                .collect();
            let loaded = load_last_updated_at_lineage_for_rewrites(
                self.tx.base.table_view(),
                &rewritten_fragments,
                &skip_ids,
            )
            .await?;
            if !loaded.is_empty() {
                self.tx
                    .state
                    .changes
                    .extend_spilled_row_lineage(&Arc::new(loaded))?;
            }
        }

        let mut has_changes = !inserted_fragments.is_empty();
        let mut step = self.tx.state.changes.step("merge_insert");
        let mut refresh_selections = Vec::new();
        let mut fence_selections = Vec::new();

        for frag in rewritten_fragments {
            let has_tombstones = !frag.tombstoned_fields.is_empty();
            let has_added_files = !frag.added_files.is_empty();
            let is_committed = step.fragment_ref(frag.fragment_id).committed().is_some();

            if has_tombstones {
                has_changes = true;
                step.tombstone_field_data(frag.fragment_id, frag.tombstoned_fields);
            }
            for file in frag.added_files {
                has_changes = true;
                step.add_data_file(frag.fragment_id, file)?;
            }

            if is_committed {
                let committed_frag_id = u32::try_from(frag.fragment_id).map_err(|_| {
                    Error::invalid_input(format!(
                        "Committed fragment id {} exceeds u32 selection range",
                        frag.fragment_id
                    ))
                })?;
                let has_offsets = !frag.updated_row_offsets.is_empty();
                let selected_rows = if frag.full_coverage || !has_offsets {
                    SelectedRows::Full
                } else {
                    SelectedRows::Offsets(frag.updated_row_offsets)
                };
                if uses_stable_row_ids && (has_tombstones || has_added_files || has_offsets) {
                    has_changes = true;
                    refresh_selections.push(RowSelection {
                        fragment_id: committed_frag_id,
                        rows: selected_rows.clone(),
                    });
                }
                if has_tombstones || has_added_files || has_offsets {
                    fence_selections.push(RowSelection {
                        fragment_id: committed_frag_id,
                        rows: selected_rows,
                    });
                }
            }
        }

        if !has_changes {
            return Ok(());
        }

        if !refresh_selections.is_empty() {
            step.push_action(Action::RefreshRowVersionMetadata(
                RefreshRowVersionMetadata::try_new(refresh_selections)?,
            ))?;
        }
        step.assert_cells_unchanged(read_fields_for_fence, fence_selections)?;
        step.add_fragments(inserted_fragments)?;
        if let Some(key_filter) = key_filter {
            step.assert_unique_keys(key_filter)?;
        }
        step.commit()?;
        Ok(())
    }
}

fn add_written_fragment_stats(stats: &mut MergeStats, fragments: &[lance_table::format::Fragment]) {
    for frag in fragments {
        stats.num_files_written += frag.files.len() as u64;
        stats.bytes_written += frag
            .files
            .iter()
            .filter_map(|file| file.file_size_bytes.get().map(u64::from))
            .sum::<u64>();
    }
}
