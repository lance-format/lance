// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Update execution and Transaction V2 lowering for [`StagedTransaction`].

use std::collections::HashSet;
use std::sync::Arc;

use datafusion::prelude::Expr;
use lance_core::{Error, FieldId, Result};
use lance_file::version::LanceFileVersion;
use lance_table::format::{Fragment, RowIdMeta};
use lance_table::rowids::read_row_ids;

use super::StagedTransaction;
use crate::dataset::write::CommitArtifacts;
use crate::dataset::{UpdateBuilder, UpdateJob};

/// Builder for executing an update step inside a [`StagedTransaction`].
pub struct StagedUpdateBuilder<'a> {
    tx: &'a mut StagedTransaction,
    builder: UpdateBuilder,
}

impl<'a> StagedUpdateBuilder<'a> {
    pub(super) fn try_new(tx: &'a mut StagedTransaction) -> Result<Self> {
        let target = tx.staged_dataset()?;
        let builder = UpdateBuilder::new(target);
        Ok(Self { tx, builder })
    }

    /// Filter rows to update with a SQL predicate string.
    pub fn update_where(mut self, filter: &str) -> Result<Self> {
        self.builder = self.builder.update_where(filter)?;
        Ok(self)
    }

    /// Filter rows to update with a DataFusion expression.
    pub fn update_where_expr(mut self, expr: Expr) -> Result<Self> {
        self.builder = self.builder.update_where_expr(expr)?;
        Ok(self)
    }

    /// Assign the SQL expression `value` to `column` in every matched row.
    pub fn set(mut self, column: impl AsRef<str>, value: &str) -> Result<Self> {
        self.builder = self.builder.set(column, value)?;
        Ok(self)
    }

    /// Set the exact V2 data file version for rewritten rows.
    pub fn data_storage_version(mut self, version: LanceFileVersion) -> Self {
        self.builder = self.builder.data_storage_version(version);
        self
    }

    /// Execute the update step against the current staged table view and stage its changes.
    ///
    /// Returns the number of rows matched and updated.
    pub async fn execute(self) -> Result<u64> {
        let deletion_options = self.tx.deletion_write_options();
        let target = Arc::clone(self.builder.dataset());
        let predicate_pins_base = self
            .builder
            .condition()
            .is_some_and(|expr| super::predicate_fence_fields(target.schema(), expr).1);
        let read_field_ids: Vec<FieldId> = target
            .schema()
            .fields
            .iter()
            .filter(|field| field.children.is_empty() || field.is_packed_struct())
            .map(|field| field.id)
            .collect();
        let base_job = self
            .builder
            .build()?
            .with_deletion_options(deletion_options);
        let carry_over_job = base_job.clone();
        let (passes, local_committed_ids) = build_update_passes(
            base_job,
            &target.manifest.fragments,
            &self.tx.state.changes.local_fragment_ids(),
            self.tx.base.manifest.next_row_id,
            self.tx
                .state
                .changes
                .working_manifest()
                .uses_stable_row_ids(),
        )?;

        let mut artifacts = CommitArtifacts::new();
        let mut uncommitted_list = Vec::new();
        for pass in passes {
            match pass.execute_uncommitted_with_artifacts().await {
                Ok(executed) => {
                    artifacts.extend(executed.commit_artifacts());
                    if !executed.uncommitted.is_noop() {
                        uncommitted_list.push(executed.uncommitted);
                    }
                }
                Err(err) => {
                    artifacts
                        .reclaim(
                            &self.tx.base.table_state.object_store,
                            &self.tx.base.table_state.base,
                        )
                        .await;
                    return Err(err);
                }
            }
        }

        if uncommitted_list.is_empty() {
            return Ok(0);
        }

        // `validate_supplied_row_ids` compares raw inline row-ID sequences across
        // fragments added in the same transaction without subtracting deletion files.
        // When a later update partially rewrites an earlier local fragment carrying
        // committed row IDs, carry its remaining untouched live rows into a new
        // replacement fragment and remove the old local fragment.
        let mut carry_over_frags = Vec::new();
        let mut rewritten_local_ids = HashSet::new();
        if !local_committed_ids.is_empty() {
            for uncommitted in &uncommitted_list {
                for entry in &uncommitted.deletions.updated {
                    if local_committed_ids.contains(&entry.fragment_id)
                        && entry.deletion_file.is_some()
                        && rewritten_local_ids.insert(entry.fragment_id)
                    {
                        let mut frag = target
                            .manifest
                            .find_present_fragment(entry.fragment_id)
                            .ok_or_else(|| {
                                Error::internal(format!(
                                    "Staged update touched missing local fragment {}",
                                    entry.fragment_id
                                ))
                            })?
                            .clone();
                        frag.deletion_file = entry.deletion_file.clone();
                        carry_over_frags.push(frag);
                    }
                }
            }
        }
        let carry_over_fragments = if carry_over_frags.is_empty() {
            Vec::new()
        } else {
            match carry_over_job
                .into_fragment_copy(carry_over_frags)
                .execute_uncommitted_with_artifacts()
                .await
            {
                Ok(executed) => {
                    artifacts.extend(executed.commit_artifacts());
                    for uncommitted in &mut uncommitted_list {
                        uncommitted.deletions.updated.retain(|entry| {
                            if rewritten_local_ids.contains(&entry.fragment_id) {
                                uncommitted
                                    .deletions
                                    .removed_fragment_ids
                                    .push(entry.fragment_id);
                                false
                            } else {
                                true
                            }
                        });
                    }
                    executed.uncommitted.new_fragments
                }
                Err(err) => {
                    artifacts
                        .reclaim(
                            &self.tx.base.table_state.object_store,
                            &self.tx.base.table_state.base,
                        )
                        .await;
                    return Err(err);
                }
            }
        };

        // Row-rewrite updates read predicates, SET expressions, and copy all unmodified
        // columns from each touched fragment into new fragments; fence every assertable
        // column on touched committed fragments against concurrent column rewrites.
        // Row relocation itself still emits Forbid::RelocationFrom over touched fragments.
        let staged = (|| {
            let mut step = self.tx.state.changes.step("update");
            let mut fence_selections = Vec::new();
            for uncommitted in &uncommitted_list {
                fence_selections.extend(super::committed_deletion_selections(
                    &step,
                    &uncommitted.deletions,
                )?);
            }
            let pin_base = predicate_pins_base && !fence_selections.is_empty();
            step.assert_cells_unchanged(read_field_ids, fence_selections)?;

            let mut total_rows_updated = 0u64;
            for uncommitted in uncommitted_list {
                total_rows_updated += uncommitted.rows_updated;
                super::stage_deletions(&mut step, uncommitted.deletions)?;
                step.add_fragments(uncommitted.new_fragments)?;
            }
            if !carry_over_fragments.is_empty() {
                step.add_fragments(carry_over_fragments)?;
            }
            step.commit()?;
            if pin_base {
                self.tx.state.changes.pin_base_version();
            }
            Ok(total_rows_updated)
        })();
        self.tx.finalize_step(artifacts, staged).await
    }
}

/// Split fragments between rows carrying committed row IDs (`< base_next_row_id`, whose
/// row IDs and `created_at` versions must be preserved) and local fragments holding newly
/// appended uncommitted rows (`>= base_next_row_id`, which must omit row lineage so commit
/// mints fresh IDs). Checking `local_fragment_ids` alone is insufficient because an earlier
/// staged `update` creates a local fragment whose rows still carry committed row IDs.
fn build_update_passes(
    job: UpdateJob,
    fragments: &[Fragment],
    local_ids: &[u64],
    base_next_row_id: u64,
    uses_stable_row_ids: bool,
) -> Result<(Vec<UpdateJob>, HashSet<u64>)> {
    if !uses_stable_row_ids || local_ids.is_empty() {
        return Ok((vec![job], HashSet::new()));
    }
    let local_ids: HashSet<u64> = local_ids.iter().copied().collect();

    let mut committed_frags = Vec::new();
    let mut uncommitted_frags = Vec::new();
    let mut local_committed_ids = HashSet::new();
    for frag in fragments {
        if !local_ids.contains(&frag.id) {
            committed_frags.push(frag.clone());
            continue;
        }
        match &frag.row_id_meta {
            Some(RowIdMeta::Inline(bytes)) => {
                let sequence = read_row_ids(bytes)?;
                match sequence.row_id_range() {
                    Some(range) if *range.start() >= base_next_row_id => {
                        uncommitted_frags.push(frag.clone());
                    }
                    None => {
                        local_committed_ids.insert(frag.id);
                        committed_frags.push(frag.clone());
                    }
                    Some(range) if *range.end() < base_next_row_id => {
                        local_committed_ids.insert(frag.id);
                        committed_frags.push(frag.clone());
                    }
                    Some(range) => {
                        return Err(Error::invalid_input(format!(
                            "Staged fragment {} mixes reserved (< {base_next_row_id}) and \
                             provisional row IDs ({}..={})",
                            frag.id,
                            range.start(),
                            range.end()
                        )));
                    }
                }
            }
            Some(RowIdMeta::Column) => {
                local_committed_ids.insert(frag.id);
                committed_frags.push(frag.clone());
            }
            None => uncommitted_frags.push(frag.clone()),
        }
    }

    let passes = if !committed_frags.is_empty() && !uncommitted_frags.is_empty() {
        vec![
            job.clone().with_fragments(committed_frags),
            job.with_fragments(uncommitted_frags)
                .with_preserve_row_lineage(false),
        ]
    } else if !uncommitted_frags.is_empty() {
        vec![job.with_preserve_row_lineage(false)]
    } else {
        vec![job]
    };
    Ok((passes, local_committed_ids))
}
