// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental staged transactions.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use arrow_array::RecordBatch;
use datafusion::prelude::Expr;
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID};
use lance_datafusion::utils::StreamingWriteSource;
use lance_file::version::ConcreteFileVersion;
use lance_table::format::{Fragment, IndexMetadata, Manifest, RowIdMeta, is_detached_version};
use lance_table::io::commit::{CommitHandler, ManifestLocation};
use lance_table::rowids::read_row_ids;
use lance_table::transaction::action::{RowSelection, SelectedRows};
use lance_table::transaction::{StagedChanges, StagedStep};
use lance_table_runtime::write::{DeletionArtifacts, DeletionWriteOptions};
use uuid::Uuid;

use super::write::{CommitArtifacts, DeleteBuilder, TargetBaseInfo, WrittenFragments};
use super::{
    CommitBuilder, InsertBuilder, ManifestBuildConfig, Scanner, UpdateJob, WriteMode, WriteParams,
};
use crate::index::loading::load_all_indices;
use crate::{Dataset, Error, Result};

mod merge_insert;
mod update;

pub use lance_table::format::STAGED_VERSION;
pub use merge_insert::StagedMergeInsertBuilder;
pub use update::StagedUpdateBuilder;

/// An experimental staged transaction committed as one dataset version.
///
/// Supports appending, deleting, updating, and merge-inserting rows against the
/// staged table view built by preceding steps in the same transaction. Appends
/// that have not been scanned can rebase over concurrent commits, though a
/// concurrent legacy `Append` still conflicts until `CompositeOperation` rebases
/// over it. [`Self::scan`], [`Self::delete`], [`Self::update`], and
/// [`Self::merge_insert`] pin or assert against read state where needed so
/// concurrent commits cannot invalidate staged reads. A commit with no staged
/// steps returns the base dataset and does not check for a newer version.
///
/// A failed step leaves the previous staged view in place. Aborting or dropping
/// the transaction deletes nothing, so an earlier scanner can finish. Nothing
/// protects the uncommitted files from cleanup. `delete_unverified` removes
/// them, and any cleanup removes a staged file older than seven days. A later
/// commit would then point at missing files. The same cleanup reclaims files
/// from failed writes. A blob object that a staged row borrows is unprotected
/// too. Cleanup that drops its last committed reference leaves the later
/// commit pointing at a missing object.
///
/// [`Self::commit`] consumes the transaction even when it fails. An error
/// after submission can mean the commit landed. Do not resubmit it or delete
/// its files. Compare [`Self::id`] with the dataset history first.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use arrow_array::RecordBatch;
/// # async fn example(dataset: &Dataset, batches: Vec<RecordBatch>) -> Result<()> {
/// let mut tx = dataset.begin_experimental_transaction().await?;
/// tx.append(batches).await?;
/// let rows = tx.scan()?.try_into_batch().await?;
/// let committed = tx.commit().await?;
/// # let _ = (rows, committed);
/// # Ok(())
/// # }
/// ```
pub struct StagedTransaction {
    base: Arc<Dataset>,
    id: String,
    state: StagedState,
}

/// Publication options for a [`StagedTransaction`].
///
/// Retry settings apply only while the transaction can rebase over concurrent
/// commits. After [`StagedTransaction::scan`] has pinned the base, publication
/// gets one attempt.
pub struct StagedCommitBuilder {
    transaction: StagedTransaction,
    commit: CommitBuilder<'static>,
    transaction_properties: Option<HashMap<String, String>>,
}

impl StagedCommitBuilder {
    /// Set how many times publication retries when it can rebase over
    /// concurrent commits.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.commit = self.commit.with_max_retries(max_retries);
        self
    }

    /// Set how long publication keeps retrying.
    pub fn with_retry_timeout(mut self, retry_timeout: Duration) -> Self {
        self.commit = self.commit.with_retry_timeout(retry_timeout);
        self
    }

    /// Bound the whole publication by `timeout`. `None` means no bound.
    ///
    /// A zero timeout is rejected when publication runs.
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.commit = self.commit.with_timeout(timeout);
        self
    }

    /// Publish through `commit_handler` instead of the handler the dataset was
    /// opened with.
    pub fn with_commit_handler(mut self, commit_handler: Arc<dyn CommitHandler>) -> Self {
        self.commit = self.commit.with_commit_handler(commit_handler);
        self
    }

    /// Record `transaction_properties` on the committed transaction.
    pub fn with_transaction_properties(
        mut self,
        transaction_properties: HashMap<String, String>,
    ) -> Self {
        self.transaction_properties = Some(transaction_properties);
        self
    }

    /// Publish every staged append as one version.
    ///
    /// See [`StagedTransaction::commit`] for a transaction with no staged
    /// writes, and for a commit whose outcome is unknown.
    pub async fn execute(self) -> Result<Dataset> {
        let StagedTransaction { base, id, state } = self.transaction;
        // Defensive: `StagedChanges::new` already refuses a B-layout base, but
        // an alternative construction path must not publish staged writes into
        // a table whose group state it cannot maintain.
        if base.manifest.has_column_groups() {
            return Err(Error::not_supported(
                "staged transactions are not supported on tables with column-group state \
                 (B layout); commit a V2 transaction with the column-group actions instead",
            ));
        }
        let requires_original_version = state.changes.requires_original_version();
        let Some(transaction) =
            state
                .changes
                .into_transaction(id, None, self.transaction_properties.map(Arc::new))
        else {
            return Ok(base.as_ref().clone());
        };
        let mut commit = self.commit;
        if requires_original_version {
            commit = commit.with_expected_latest_version(base.manifest.version);
        }
        if !state.artifacts.is_empty() {
            commit = commit.with_artifacts(state.artifacts);
        }
        commit.execute(transaction).await
    }
}

struct StagedState {
    changes: StagedChanges,
    staged_dataset: Option<Arc<Dataset>>,
    /// Last staged view whose schema matches the working manifest. Starts at
    /// `base` and advances when a staged step changes the effective write
    /// schema (for example, legacy blob promotion).
    append_base: Arc<Dataset>,
    artifacts: CommitArtifacts,
}

pub struct StagedIndices {
    pub(crate) metadata: Arc<Vec<IndexMetadata>>,
    // Appends preserve existing fragments. Verify their index claims against
    // the committed history, never against the synthetic STAGED_VERSION.
    pub(crate) base: Arc<Dataset>,
}

impl Dataset {
    pub(crate) fn ensure_published(&self) -> Result<()> {
        if self.manifest.version == STAGED_VERSION {
            return Err(Error::invalid_input(
                "Operation requires a committed dataset. Commit the uncommitted staged dataset's owning staged transaction first",
            ));
        }
        Ok(())
    }

    fn with_staged_manifest(
        self: &Arc<Self>,
        mut manifest: Manifest,
        indices: Vec<IndexMetadata>,
    ) -> Self {
        manifest.version = STAGED_VERSION;
        // Not a committed manifest. A fresh location keeps the snapshot out of
        // the committed manifest cache.
        let identity = format!("private-{}", Uuid::new_v4());
        let location = ManifestLocation {
            version: manifest.version,
            path: self
                .table_state
                .base
                .clone()
                .join("_staged")
                .join(identity.as_str()),
            size: None,
            naming_scheme: self.manifest_location().naming_scheme,
            e_tag: Some(identity.clone()),
            identity: Some(identity),
            last_modified: None,
        };
        let mut dataset = self.as_ref().clone();
        dataset.set_manifest(Arc::new(manifest), location);
        dataset.staged_indices = Some(Arc::new(StagedIndices {
            metadata: Arc::new(indices),
            base: self.clone(),
        }));
        dataset
    }

    /// Begin an experimental append transaction from this committed version.
    ///
    /// See [`StagedTransaction`].
    pub async fn begin_experimental_transaction(&self) -> Result<StagedTransaction> {
        self.ensure_published()?;
        if is_detached_version(self.manifest.version) {
            return Err(Error::not_supported(format!(
                "Staged transactions require a mainline dataset version, got detached version {}",
                self.manifest.version
            )));
        }
        // B-10: refuse before loading indices or writing anything, so a rejected
        // request leaves no staged state, files or group objects behind.
        if self.manifest.has_column_groups() {
            return Err(Error::not_supported(
                "staged transactions are not supported on tables with column-group state \
                 (B layout); commit a V2 transaction with the column-group actions instead",
            ));
        }
        let indices = load_all_indices(self).await?;
        let changes = StagedChanges::new(
            self.manifest.clone(),
            Arc::unwrap_or_clone(indices),
            &ManifestBuildConfig::default(),
        )?;
        let base = Arc::new(self.clone());
        Ok(StagedTransaction {
            id: Uuid::new_v4().to_string(),
            state: StagedState {
                changes,
                staged_dataset: None,
                append_base: base.clone(),
                artifacts: CommitArtifacts::new(),
            },
            base,
        })
    }
}

impl StagedTransaction {
    /// Transaction id used to check an ambiguous commit.
    ///
    /// Save this before calling [`Self::commit`] or [`Self::commit_with`], which
    /// consume the transaction. After publication returns an unknown outcome,
    /// compare the saved id with [`Dataset::read_transaction_by_version`]. Do
    /// not write the same files again only because the acknowledgement was lost.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Committed version this transaction started from.
    pub fn base_version(&self) -> u64 {
        self.base.manifest.version
    }

    fn staged_dataset(&mut self) -> Result<Arc<Dataset>> {
        if let Some(cached) = self.state.staged_dataset.as_ref() {
            return Ok(cached.clone());
        }
        let (manifest, indices) = self.state.changes.built_manifest()?;
        self.state.changes.clear_write_schema_dirty();
        let built = Arc::new(self.base.with_staged_manifest(manifest, indices));
        self.state.staged_dataset = Some(built.clone());
        self.state.append_base = built.clone();
        Ok(built)
    }

    fn append_dataset(&mut self) -> Result<Arc<Dataset>> {
        if !self.state.changes.write_schema_dirty() {
            return Ok(self.state.append_base.clone());
        }
        let (manifest, indices) = self.state.changes.built_manifest()?;
        self.state.changes.clear_write_schema_dirty();
        let built = Arc::new(self.base.with_staged_manifest(manifest, indices));
        self.state.append_base = built.clone();
        Ok(built)
    }

    /// Scan the uncommitted snapshot.
    ///
    /// Calling this method pins a non-empty commit to [`Self::base_version`],
    /// even if the returned scanner is never polled.
    pub fn scan(&mut self) -> Result<Scanner> {
        let dataset = self.staged_dataset()?;
        self.state.changes.pin_base_version();
        Ok(dataset.scan())
    }

    /// Append batches.
    ///
    /// An error leaves the previous snapshot usable. Use [`Self::append_stream`]
    /// when the input does not fit in memory.
    pub async fn append(&mut self, batches: Vec<RecordBatch>) -> Result<()> {
        self.append_with_params(batches, &append_params()).await
    }

    /// Append batches with the writer's file, encoding, progress, and blob options.
    ///
    /// `mode` must be [`WriteMode::Append`]. The writer inherits the dataset's
    /// stable row id setting and ignores `enable_stable_row_ids`. `store_params`
    /// configures reads of external blob sources. The destination store and
    /// session come from the dataset.
    ///
    /// `commit_handler`, `auto_cleanup`, `transaction_properties`, `session`,
    /// `base_store_params`, and `initial_bases` must stay unset. `target_bases`
    /// routes files to committed bases. `enable_v2_manifest_paths` and
    /// `skip_auto_cleanup` must stay at their defaults. Publication is
    /// [`Self::commit`]. A rejected setting leaves the previous snapshot intact.
    pub async fn append_with_params(
        &mut self,
        batches: Vec<RecordBatch>,
        params: &WriteParams,
    ) -> Result<()> {
        self.validate_append_params(params)?;
        let target = self.append_dataset()?;
        let (written, artifacts) = InsertBuilder::new(target)
            .with_params(params)
            .write_uncommitted_fragments_with_artifacts(batches)
            .await?;
        self.stage_append(written, artifacts).await
    }

    /// Append a stream without collecting it first.
    ///
    /// A cancelled or failed write can leave orphan files. It does not replace
    /// the last valid snapshot.
    pub async fn append_stream(&mut self, source: impl StreamingWriteSource) -> Result<()> {
        self.append_stream_with_params(source, &append_params())
            .await
    }

    /// Append a stream with the same options and restrictions as
    /// [`Self::append_with_params`]. The params are checked before the source
    /// is read.
    pub async fn append_stream_with_params(
        &mut self,
        source: impl StreamingWriteSource,
        params: &WriteParams,
    ) -> Result<()> {
        self.validate_append_params(params)?;
        let target = self.append_dataset()?;
        let (written, artifacts) = InsertBuilder::new(target)
            .with_params(params)
            .write_uncommitted_fragments_stream_with_artifacts(source)
            .await?;
        self.stage_append(written, artifacts).await
    }

    /// Delete rows matching `predicate` from the current staged table view.
    ///
    /// Returns the number of rows deleted.
    pub async fn delete(&mut self, predicate: impl Into<String>) -> Result<u64> {
        let predicate = predicate.into();
        let target = self.staged_dataset()?;
        let mut filter_scanner = target.scan();
        filter_scanner.with_row_id();
        filter_scanner.filter(&predicate)?;
        let filter_expr = filter_scanner.get_expr_filter()?;
        let (predicate_field_ids, predicate_pins_base) = filter_expr
            .as_ref()
            .map(|expr| predicate_fence_fields(target.schema(), expr))
            .unwrap_or_default();

        let deletion_options = self.deletion_write_options();
        let delete_builder = match filter_expr {
            Some(expr) => DeleteBuilder::from_expr(target, expr),
            None => DeleteBuilder::new(target, predicate),
        };
        let (deletions, num_deleted_rows) = delete_builder
            .with_deletion_options(deletion_options)
            .execute_uncommitted_artifacts()
            .await?;
        if deletions.is_empty() {
            return Ok(num_deleted_rows);
        }
        let artifacts =
            CommitArtifacts::new().with_deletion_files(deletions.external_relative_paths());
        let staged = (|| {
            let mut step = self.state.changes.step("delete");
            let fence_selections = committed_deletion_selections(&step, &deletions)?;
            let pin_base = predicate_pins_base && !fence_selections.is_empty();
            step.assert_cells_unchanged(predicate_field_ids, fence_selections)?;
            stage_deletions(&mut step, deletions)?;
            step.commit()?;
            if pin_base {
                self.state.changes.pin_base_version();
            }
            Ok(num_deleted_rows)
        })();
        self.finalize_step(artifacts, staged).await
    }

    /// Configure an update operation over the current staged table view.
    pub fn update(&mut self) -> Result<StagedUpdateBuilder<'_>> {
        StagedUpdateBuilder::try_new(self)
    }

    /// Configure a merge-insert operation over the current staged table view.
    ///
    /// When `on` is empty, falls back to the table schema's unenforced primary key.
    /// Rebases over concurrent appends when all fenced columns are assertable and
    /// carried row lineage stays inline; non-assertable columns, spilled lineage,
    /// or by-source deletes pin the base version on commit.
    pub fn merge_insert<I, S>(&mut self, on: I) -> Result<StagedMergeInsertBuilder<'_>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        StagedMergeInsertBuilder::try_new(self, on)
    }

    pub(super) fn deletion_write_options(&self) -> DeletionWriteOptions {
        DeletionWriteOptions::default()
            .with_read_version(self.base_version())
            .with_explicit_paths_for(self.state.changes.local_fragment_ids())
    }

    fn validate_append_params(&self, params: &WriteParams) -> Result<()> {
        if !matches!(params.mode, WriteMode::Append) {
            return Err(Error::invalid_input(format!(
                "Staged append requires mode Append, got {:?}",
                params.mode
            )));
        }
        for (field, unsupported) in [
            ("commit_handler", params.commit_handler.is_some()),
            ("auto_cleanup", params.auto_cleanup.is_some()),
            (
                "transaction_properties",
                params.transaction_properties.is_some(),
            ),
            ("session", params.session.is_some()),
            ("base_store_params", params.base_store_params.is_some()),
            ("initial_bases", params.initial_bases.is_some()),
            ("enable_v2_manifest_paths", !params.enable_v2_manifest_paths),
            ("skip_auto_cleanup", params.skip_auto_cleanup),
        ] {
            if unsupported {
                return Err(Error::invalid_input(format!(
                    "WriteParams.{field} cannot be set on one staged append. Leave it at the default"
                )));
            }
        }
        Ok(())
    }

    pub(super) async fn finalize_step<T>(
        &mut self,
        artifacts: CommitArtifacts,
        result: Result<T>,
    ) -> Result<T> {
        match result {
            Ok(value) => {
                self.state.artifacts.extend(artifacts);
                self.state.staged_dataset = None;
                Ok(value)
            }
            Err(err) => {
                artifacts
                    .reclaim(&self.base.table_state.storage, &self.base.table_state.base)
                    .await;
                Err(err)
            }
        }
    }

    async fn stage_append(
        &mut self,
        written: WrittenFragments,
        artifacts: CommitArtifacts,
    ) -> Result<()> {
        if written.fragments.is_empty() {
            return Ok(());
        }
        let staged = (|| {
            let mut step = self.state.changes.step("append");
            step.add_fragments(written.fragments)?;
            step.commit()?;
            Ok(())
        })();
        self.finalize_step(artifacts, staged).await
    }

    /// Set retries, timeout, properties, or a commit handler, then publish.
    pub fn commit_with(self) -> StagedCommitBuilder {
        let commit =
            CommitBuilder::new(self.base.clone()).with_experimental_composite_operations(true);
        StagedCommitBuilder {
            transaction: self,
            commit,
            transaction_properties: None,
        }
    }

    /// Publish every append as one version.
    ///
    /// The transaction is consumed on failure. No staged appends returns the
    /// original snapshot, including after a scan or a concurrent commit.
    pub async fn commit(self) -> Result<Dataset> {
        self.commit_with().execute().await
    }

    /// Abandon this transaction without publishing.
    ///
    /// No objects are deleted. A scanner that already started can finish, and
    /// unpublished objects stay eligible for orphan cleanup.
    pub fn abort(self) {}
}

fn append_params() -> WriteParams {
    WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    }
}

pub(super) fn predicate_fence_fields(schema: &LanceSchema, expr: &Expr) -> (Vec<i32>, bool) {
    let mut field_ids = Vec::new();
    let mut pins_base_version = false;
    for col in expr.column_refs() {
        let name = match col.relation.as_ref() {
            None => col.name.as_str(),
            Some(datafusion::common::TableReference::Bare { table }) => table.as_ref(),
            Some(datafusion::common::TableReference::Partial { schema, .. }) => schema.as_ref(),
            Some(datafusion::common::TableReference::Full { catalog, .. }) => catalog.as_ref(),
        };
        if let Some(id) = schema
            .resolve_case_insensitive(name)
            .and_then(|path| path.first().map(|field| field.id))
        {
            field_ids.push(id);
        } else if col.relation.is_none()
            && (name.eq_ignore_ascii_case(ROW_ID)
                || name.eq_ignore_ascii_case(ROW_ADDR)
                || name.eq_ignore_ascii_case(ROW_CREATED_AT_VERSION))
        {
            continue;
        } else {
            pins_base_version = true;
        }
    }
    (field_ids, pins_base_version)
}

pub(super) fn committed_deletion_selections(
    step: &StagedStep<'_>,
    deletions: &DeletionArtifacts,
) -> Result<Vec<RowSelection>> {
    let mut frag_ids: Vec<u64> = deletions
        .removed_fragment_ids
        .iter()
        .copied()
        .chain(deletions.updated.iter().map(|entry| entry.fragment_id))
        .filter(|&frag_id| step.fragment_ref(frag_id).committed().is_some())
        .collect();
    frag_ids.sort_unstable();
    frag_ids.dedup();
    frag_ids
        .into_iter()
        .map(|frag_id| {
            let fragment_id = u32::try_from(frag_id).map_err(|_| {
                Error::invalid_input(format!(
                    "Committed fragment id {frag_id} exceeds u32 selection range"
                ))
            })?;
            Ok(RowSelection {
                fragment_id,
                rows: SelectedRows::Full,
            })
        })
        .collect()
}

pub(super) fn stage_deletions(
    step: &mut StagedStep<'_>,
    deletions: DeletionArtifacts,
) -> Result<()> {
    for frag_id in deletions.removed_fragment_ids {
        step.remove_fragment(frag_id);
    }
    for entry in deletions.updated {
        if let Some(deletion_file) = entry.deletion_file {
            step.set_deletion_file(entry.fragment_id, deletion_file)?;
        }
    }
    Ok(())
}

/// Return local fragment IDs whose rows carry committed stable row IDs (`< base_next_row_id`).
pub(super) fn local_committed_fragment_ids(
    fragments: &[Fragment],
    local_ids: &HashSet<u64>,
    base_next_row_id: u64,
) -> Result<HashSet<u64>> {
    let mut local_committed = HashSet::new();
    for frag in fragments {
        if !local_ids.contains(&frag.id) {
            continue;
        }
        match &frag.row_id_meta {
            Some(RowIdMeta::Inline(bytes)) => {
                let sequence = read_row_ids(bytes)?;
                match sequence.row_id_range() {
                    Some(range) if *range.start() >= base_next_row_id => {}
                    None => {
                        local_committed.insert(frag.id);
                    }
                    Some(range) if *range.end() < base_next_row_id => {
                        local_committed.insert(frag.id);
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
                local_committed.insert(frag.id);
            }
            None => {}
        }
    }
    Ok(local_committed)
}

/// `validate_supplied_row_ids` compares raw inline row-ID sequences across fragments added in the
/// same transaction without subtracting deletion files. When a later step partially deletes or
/// rewrites a local fragment carrying committed row IDs, copy its untouched live rows into a new
/// replacement fragment and remove the old local fragment.
pub(super) async fn carry_over_local_committed_fragments(
    target: &Arc<Dataset>,
    local_committed_ids: &HashSet<u64>,
    deletions: &mut [&mut DeletionArtifacts],
    write_version: ConcreteFileVersion,
    write_params: Option<&WriteParams>,
    target_bases_info: Option<&[TargetBaseInfo]>,
    artifacts: &mut CommitArtifacts,
) -> Result<Vec<Fragment>> {
    if local_committed_ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut carry_over_frags = Vec::new();
    let mut rewritten_local_ids = HashSet::new();
    for del in deletions.iter() {
        for entry in &del.updated {
            if local_committed_ids.contains(&entry.fragment_id)
                && entry.deletion_file.is_some()
                && rewritten_local_ids.insert(entry.fragment_id)
            {
                let mut frag = target
                    .manifest
                    .find_present_fragment(entry.fragment_id)
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Staged step touched missing local fragment {}",
                            entry.fragment_id
                        ))
                    })?
                    .clone();
                frag.deletion_file = entry.deletion_file.clone();
                carry_over_frags.push(frag);
            }
        }
    }
    if carry_over_frags.is_empty() {
        return Ok(Vec::new());
    }
    let mut job = UpdateJob::fragment_copy(Arc::clone(target), carry_over_frags, write_version);
    if let Some(params) = write_params {
        job = job.with_write_params(params.clone());
    }
    if let Some(bases) = target_bases_info {
        job = job.with_target_bases(bases.to_vec());
    }
    let executed = job.execute_uncommitted_with_artifacts().await?;
    artifacts.extend(executed.commit_artifacts());
    for del in deletions.iter_mut() {
        del.updated.retain(|entry| {
            if rewritten_local_ids.contains(&entry.fragment_id) {
                del.removed_fragment_ids.push(entry.fragment_id);
                false
            } else {
                true
            }
        });
    }
    Ok(executed.uncommitted.new_fragments)
}

#[cfg(test)]
mod tests;
