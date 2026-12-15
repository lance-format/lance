// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::io::deletion::{deletion_mask_shrank, inline_deletions_max_bytes, revives_rows};
use lance_table::transaction::action::SettledDeletions;

impl<'a> TransactionRebase<'a> {
    /// Finish the rebase, writing merged deletion vectors when required.
    pub async fn finish(self, dataset: &Table) -> Result<Transaction> {
        Ok(self.finish_with_tagged_rewrite(dataset).await?.0)
    }

    /// [`Self::finish`], also returning what a rewrite on a tagged fragment
    /// reuse history assembled for this attempt: the complete entry merged
    /// against `dataset`'s manifest, which the commit hands to the manifest
    /// build as `FragReuseUpdate::Rewrite` on the prepared index list. The transaction
    /// itself keeps the caller's entry, so the next attempt diffs the same
    /// intent again instead of treating this assembly as its own.
    pub async fn finish_with_tagged_rewrite(
        self,
        dataset: &Table,
    ) -> Result<(Transaction, Option<Arc<TaggedRewriteAssembly>>)> {
        self.finish_with_index_hook(dataset, None).await
    }

    /// Finish the rebase with an index implementation for file inspection.
    #[tracing::instrument(level = "debug", skip_all)]
    pub async fn finish_with_index_hook(
        self,
        dataset: &Table,
        index_hook: Option<&dyn CommitIndexHook>,
    ) -> Result<(Transaction, Option<Arc<TaggedRewriteAssembly>>)> {
        // Boxed so the span's wrapper stays under the `large_futures` limit.
        let (transaction, assembly, _) =
            Box::pin(self.finish_with_stats(dataset, index_hook)).await?;
        Ok((transaction, assembly))
    }

    /// [`Self::finish_with_index_hook`], also returning what only the resolver
    /// can count: for a Delete, the rows this commit removes that no earlier
    /// version had removed.
    pub async fn finish_with_stats(
        self,
        dataset: &Table,
        index_hook: Option<&dyn CommitIndexHook>,
    ) -> Result<(Transaction, Option<Arc<TaggedRewriteAssembly>>, Option<u64>)> {
        if matches!(&self.transaction.operation, Operation::Rewrite { .. }) {
            let (transaction, assembly) = self.finish_rewrite(dataset, index_hook).await?;
            return Ok((transaction, assembly, None));
        }
        let (transaction, newly_deleted_rows) = self.finish_other(dataset, index_hook).await?;
        Ok((transaction, None, newly_deleted_rows))
    }

    async fn finish_other(
        self,
        dataset: &Table,
        index_hook: Option<&dyn CommitIndexHook>,
    ) -> Result<(Transaction, Option<u64>)> {
        match &self.transaction.operation {
            Operation::Delete { .. } | Operation::Update { .. } => {
                self.finish_delete_update(dataset).await
            }
            Operation::CreateIndex { .. } => {
                Ok((self.finish_create_index(dataset, index_hook).await?, None))
            }
            Operation::Rewrite { .. } => unreachable!("finish_with_tagged_rewrite handles Rewrite"),
            Operation::DataOverlay { .. } => Ok((self.finish_data_overlay(dataset).await?, None)),
            Operation::Append { .. }
            | Operation::Overwrite { .. }
            | Operation::DataReplacement { .. }
            | Operation::Merge { .. }
            | Operation::Restore { .. }
            | Operation::ReserveFragments { .. }
            | Operation::Project { .. }
            | Operation::Clone { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateMemWalState { .. }
            | Operation::UpdateBases { .. } => Ok((self.transaction, None)),
            Operation::CompositeOperation(_) => Ok((self.finish_action_set(dataset).await?, None)),
            Operation::Unknown { .. } => Err(Error::not_supported(format!(
                "Transaction {} has an operation written by a newer version of Lance \
                 and cannot be committed by this version",
                self.transaction.uuid
            ))),
        }
    }

    async fn finish_delete_update(mut self, dataset: &Table) -> Result<(Transaction, Option<u64>)> {
        self.check_row_history(dataset).await?;
        self.check_superseded_deletions(dataset).await?;
        if let Operation::Delete {
            updated_fragments, ..
        } = &mut self.transaction.operation
        {
            for updated in updated_fragments {
                if let Some(current) = dataset.manifest.find_present_fragment(updated.id)
                    && updated.files != current.files
                {
                    // The manifest applies only the deletion file to the current
                    // fragment. Record its file layout for later conflict checks.
                    updated.files.clone_from(&current.files);
                }
            }
        }
        if dataset.manifest.uses_stable_row_ids()
            && let Operation::Update {
                updated_fragments,
                update_mode,
                ..
            } = &mut self.transaction.operation
            && matches!(update_mode, Some(UpdateMode::RewriteRows) | None)
        {
            for updated in updated_fragments {
                let Some((read, _)) = self.initial_fragments.get(&updated.id) else {
                    continue;
                };
                if update_mode.is_none() && !is_deletion_only_post_image(updated, read) {
                    continue;
                }
                if let Some(current) = dataset.manifest.find_present_fragment(updated.id) {
                    // This post-image changes deletions only. A disjoint
                    // overlay can have stamped another row that stays here.
                    updated.last_updated_at_version_meta =
                        current.last_updated_at_version_meta.clone();
                }
            }
        }
        if self
            .initial_fragments
            .iter()
            .any(|(_, (_, needs_rewrite))| *needs_rewrite)
        {
            if let Some(affected_rows) = self.affected_rows {
                // Then we do the rebase

                // 1. Load the deletion files that need a rewrite.
                // 2. For an update, validate there is no overlap with the
                //    affected rows; for a delete, overlap unions harmlessly.
                // 3. Write out new deletion files with existing deletes | affected rows.
                // 4. Update the transaction with the new deletion files.

                let fragments_ids_to_rewrite = self
                    .initial_fragments
                    .iter()
                    .filter_map(|(_, (fragment, needs_rewrite))| {
                        if *needs_rewrite {
                            Some(fragment.id)
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>();
                // A delete has to count every affected fragment, not just the ones
                // this attempt rewrites: a retry can rewrite a different fragment
                // than the earlier attempt did, and the count still has to exclude
                // every row a concurrent delete removed.
                let mut fragments_to_read = fragments_ids_to_rewrite.clone();
                if matches!(&self.transaction.operation, Operation::Delete { .. }) {
                    fragments_to_read.extend(
                        affected_rows
                            .iter()
                            .map(|(fragment_id, _)| u64::from(*fragment_id)),
                    );
                    fragments_to_read.sort_unstable();
                    fragments_to_read.dedup();
                }
                // We read the deletion files on the *current* dataset.
                let files_to_read = dataset
                    .fragments()
                    .as_slice()
                    .iter()
                    .filter_map(|fragment| {
                        if fragments_to_read.contains(&fragment.id) {
                            Some((fragment.id, fragment.deletion_file.clone()))
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>();
                let existing_deletion_vecs = futures::stream::iter(files_to_read)
                    .map(|(fragment_id, deletion_file)| async move {
                        let dv = match deletion_file {
                            Some(file) => {
                                read_table_deletion_file(dataset, fragment_id, &file).await?
                            }
                            None => Arc::new(DeletionVector::NoDeletions),
                        };
                        Ok::<_, Error>((fragment_id, dv))
                    })
                    .buffered(dataset.state.object_store.as_ref().io_parallelism())
                    .try_collect::<Vec<_>>()
                    .await?;

                // Rows the current version already deleted, by fragment.
                let mut existing_deletions = RowAddrTreeMap::new();
                for (fragment_id, deletion_vec) in existing_deletion_vecs {
                    existing_deletions
                        .insert_bitmap(fragment_id as u32, deletion_vec.as_ref().into());
                }

                // Check for row-level conflicts. A delete only marks rows
                // removed, so a row a concurrent delete already removed needs no
                // conflict: the two deletion sets union, and deleting an
                // already-deleted row is a no-op. A concurrent update may have
                // moved or changed the row before this delete read it, so it
                // keeps the check.
                let deletion_only = matches!(&self.transaction.operation, Operation::Delete { .. })
                    && !self.delete_row_overlap_requires_retry;
                if !deletion_only {
                    let conflicting_rows = existing_deletions.clone() & affected_rows.clone();
                    if conflicting_rows.len().map(|v| v > 0).unwrap_or(true) {
                        let sample_addressed = conflicting_rows
                            .row_addrs()
                            .unwrap()
                            .take(5)
                            .collect::<Vec<_>>();
                        return Err(Error::retryable_commit_conflict_source(dataset.manifest.version, format!(
                            "This {} transaction was preempted by concurrent transaction {} (both modified rows at addresses {:?}). Please retry",
                            self.transaction.uuid,
                            dataset.manifest.version,
                            sample_addressed.as_slice()
                        )
                            .into()));
                    }
                }

                let merged = existing_deletions.clone() | affected_rows.clone();

                let mut new_deleted_frag_ids = Vec::new();
                let mut new_deletion_files = HashMap::with_capacity(fragments_ids_to_rewrite.len());
                for fragment_id in fragments_ids_to_rewrite.iter() {
                    let offsets = merged.get_fragment_bitmap(*fragment_id as u32).ok_or_else(|| {
                        Error::retryable_commit_conflict_source(dataset.manifest.version,
                            format!("Missing physical deletion offsets for fragment {fragment_id} during rebase").into())
                    })?;
                    // If we've deleted all rows in the fragment, we can delete it.
                    // It's acceptable if we don't handle it here, as the commit step
                    // can handle it later. Though it should be rare that physical_rows
                    // is missing.
                    if let Some(physical_rows) = self
                        .initial_fragments
                        .get(fragment_id)
                        .and_then(|(fragment, _)| fragment.physical_rows)
                    {
                        if let Some(last) = offsets.max()
                            && last as usize >= physical_rows
                        {
                            return Err(Error::retryable_commit_conflict_source(dataset.manifest.version,
                                format!("Deletion offset {last} exceeds the {physical_rows} physical rows in fragment {fragment_id}").into()));
                        }
                        if offsets.len() == physical_rows as u64 {
                            new_deleted_frag_ids.push(*fragment_id);
                            continue;
                        }
                    }

                    let dv = DeletionVector::from(offsets.clone());
                    let new_deletion_file = write_deletion_file(
                        &dataset.state.base,
                        *fragment_id,
                        dataset.manifest.version,
                        &dv,
                        dataset.state.object_store.as_ref(),
                        inline_deletions_max_bytes(&dataset.manifest)?,
                    )
                    .await?;

                    // Make sure this is available in the cache for future conflict resolution.
                    if let Some(deletion_file) = &new_deletion_file {
                        let key = crate::caches::DeletionFileKey::try_new(
                            *fragment_id,
                            deletion_file,
                            &dataset.manifest.base_paths,
                        )?;
                        dataset
                            .state
                            .metadata_cache
                            .insert_with_key(&key, Arc::new(dv))
                            .await;
                    }

                    // TODO: also cleanup the old deletion file.
                    new_deletion_files.insert(*fragment_id, new_deletion_file);
                }

                match &mut self.transaction.operation {
                    Operation::Update {
                        updated_fragments,
                        removed_fragment_ids,
                        ..
                    }
                    | Operation::Delete {
                        updated_fragments,
                        deleted_fragment_ids: removed_fragment_ids,
                        ..
                    } => {
                        for updated in updated_fragments {
                            if let Some(new_deletion_file) = new_deletion_files.get(&updated.id) {
                                updated.deletion_file = new_deletion_file.clone();
                            }
                        }
                        removed_fragment_ids.extend(new_deleted_frag_ids);
                    }
                    _ => {}
                }

                // Rows this delete removes that no earlier version had removed.
                // Only the resolver knows this: a concurrent delete can have
                // removed some of the rows this transaction selected.
                let newly_deleted_rows =
                    if matches!(&self.transaction.operation, Operation::Delete { .. }) {
                        let already_deleted = existing_deletions.clone() & affected_rows.clone();
                        affected_rows
                            .len()
                            .zip(already_deleted.len())
                            .map(|(affected, already)| affected.saturating_sub(already))
                    } else {
                        None
                    };

                Ok((
                    Transaction {
                        read_version: dataset.manifest.version,
                        ..self.transaction
                    },
                    newly_deleted_rows,
                ))
            } else {
                // We shouldn't hit this.
                Err(Error::internal(
                    "We have a transaction that needs to be rebased, but we don't have any affected rows.",
                ))
            }
        } else {
            Ok((
                Transaction {
                    read_version: dataset.manifest.version,
                    ..self.transaction
                },
                None,
            ))
        }
    }

    /// Adapt the set to what landed since it read. The check already left
    /// out the fields dropped since; index coverage the commits since
    /// invalidated is withdrawn here. Otherwise an action set needs no
    /// rewriting to move to a newer version: its minted ids are allocated when
    /// the actions are applied, against whichever manifest they land on, and
    /// its committed references name coordinates that do not move.
    ///
    /// Then settle the fragments `flag_rows_to_check` flagged against
    /// `dataset`, the latest version, the way `finish_delete_update` and
    /// `finish_data_overlay` settle them for a named operation.
    async fn finish_action_set(mut self, dataset: &Table) -> Result<Transaction> {
        self.repair_index_coverage();
        self.check_superseded_deletions(dataset).await?;
        let mut flagged: Vec<u64> = self
            .initial_fragments
            .iter()
            .filter_map(|(id, (_, flagged))| flagged.then_some(*id))
            .collect();
        flagged.sort_unstable();
        let rows_to_settle: Vec<RowsToSettle> = futures::stream::iter(flagged)
            .map(|fragment_id| self.read_rows_to_settle(dataset, fragment_id))
            .buffered(dataset.state.object_store.io_parallelism())
            .try_collect()
            .await?;
        for rows in rows_to_settle {
            self.settle_rows(dataset, rows).await?;
        }
        Ok(self.transaction)
    }

    /// Conflict if a deletion committed since this transaction read was undone
    /// again. The latest deletions then no longer show every row that was
    /// deleted or moved in between, so comparing this transaction's rows with
    /// them would miss a conflict.
    async fn check_superseded_deletions(&self, dataset: &Table) -> Result<()> {
        futures::stream::iter(self.superseded_deletions.iter().map(Ok))
            .try_for_each_concurrent(
                dataset.state.object_store.io_parallelism(),
                |(fragment_id, superseded)| async move {
                    let latest = dataset
                        .manifest
                        .fragment_by_id(*fragment_id)
                        .and_then(|fragment| fragment.deletion_file.as_ref());
                    let read = |file| read_table_deletion_file(dataset, *fragment_id, file);
                    if deletion_mask_shrank(Some(superseded), latest, read, read).await? {
                        return Err(self.preempted_on(
                            dataset,
                            *fragment_id,
                            "a concurrent transaction removed deletions made since it read".into(),
                        ));
                    }
                    Ok(())
                },
            )
            .await
    }

    fn preempted_on(&self, dataset: &Table, fragment_id: u64, reason: String) -> Error {
        Error::retryable_commit_conflict_source(
            dataset.manifest.version,
            format!(
                "This {} transaction was preempted on fragment {fragment_id}: {reason}. \
                 Please retry.",
                self.transaction.uuid
            )
            .into(),
        )
    }

    /// Read the deletions a flagged fragment had when this set read it and
    /// has in the latest version, and the deletion file this set gives it.
    async fn read_rows_to_settle(&self, dataset: &Table, fragment_id: u64) -> Result<RowsToSettle> {
        let conflict = |reason: &str| self.preempted_on(dataset, fragment_id, reason.into());
        let Some(current) = dataset.manifest.fragment_by_id(fragment_id) else {
            return Err(conflict("a concurrent transaction removed it"));
        };
        let Some((initial, _)) = self.initial_fragments.get(&fragment_id) else {
            return Err(wrong_operation_err(&self.transaction.operation));
        };
        let Operation::CompositeOperation(composite_operation) = &self.transaction.operation else {
            return Err(wrong_operation_err(&self.transaction.operation));
        };
        let ours = match composite_operation.deletion_file_on(fragment_id) {
            None => None,
            Some(set) => Some(set.committed_file().ok_or_else(|| {
                conflict("its deletion file there is under a base path this transaction adds")
            })?),
        };
        let (current_deletions, initial_deletions, written) = futures::try_join!(
            read_fragment_deletion_bitmap(dataset, current),
            read_fragment_deletion_bitmap(dataset, initial),
            async {
                match &ours {
                    Some(ours) => read_table_deletion_file(dataset, fragment_id, ours)
                        .await
                        .map(|written| Some(RoaringBitmap::from(written.as_ref()))),
                    None => Ok(None),
                }
            },
        )?;
        Ok(RowsToSettle {
            fragment_id,
            physical_rows: current.physical_rows,
            current_deletions,
            initial_deletions,
            overlaid: overlaid_rows(composite_operation, fragment_id),
            written,
        })
    }

    /// Check one flagged fragment's rows against the latest version, and
    /// rewrite the deletion file this action set gives it to hold what was
    /// deleted there since it read.
    ///
    /// Only additions merge: a concurrent change that dropped a deletion, or a
    /// file of this set's that holds anything other than the rows it read as
    /// deleted plus the rows it says it deletes, conflicts.
    async fn settle_rows(&mut self, dataset: &Table, rows: RowsToSettle) -> Result<()> {
        let fragment_id = rows.fragment_id;
        // Rows passed for other fragments only say this set deletes none here.
        let none = RoaringBitmap::new();
        let affected = self.affected_rows.map(|affected| {
            u32::try_from(fragment_id)
                .ok()
                .and_then(|id| affected.get_fragment_bitmap(id))
                .unwrap_or(&none)
        });
        let merged = match rows.merge(affected) {
            Ok(Some(merged)) => merged,
            Ok(None) => return Ok(()),
            Err(reason) => return Err(self.preempted_on(dataset, fragment_id, reason)),
        };
        // An unchanged file needs no rewrite. This also keeps a file that
        // deletes nothing, which would otherwise write no file at all.
        if rows.written.as_ref() == Some(&merged) {
            return Ok(());
        }
        let merged_deletions = if rows
            .physical_rows
            .is_some_and(|rows| merged.len() == rows as u64)
        {
            SettledDeletions::AllRows
        } else {
            let merged = DeletionVector::from(merged);
            let deletion_file = write_deletion_file(
                &dataset.state.base,
                fragment_id,
                dataset.manifest.version,
                &merged,
                dataset.state.object_store.as_ref(),
                inline_deletions_max_bytes(&dataset.manifest)?,
            )
            .await?
            .ok_or_else(|| {
                Error::internal(format!(
                    "merged deletions of fragment {fragment_id} are empty yet differ from the \
                     file this transaction wrote"
                ))
            })?;
            let key = crate::caches::DeletionFileKey::try_new(
                fragment_id,
                &deletion_file,
                &dataset.manifest.base_paths,
            )?;
            dataset
                .state
                .metadata_cache
                .insert_with_key(&key, Arc::new(merged))
                .await;
            SettledDeletions::File(deletion_file)
        };
        let Operation::CompositeOperation(composite_operation) = &mut self.transaction.operation
        else {
            return Err(wrong_operation_err(&self.transaction.operation));
        };
        composite_operation.set_merged_deletions(fragment_id, merged_deletions)
    }

    /// Verify no concurrent row-moving Update dropped the values of any cell
    /// this overlay covers. `check_data_overlay_txn` flags (via the
    /// `initial_fragments` needs-check bool) each overlaid fragment on which a
    /// concurrent RewriteRows update relocated rows; here we read the deletion
    /// vectors and conflict only when the moved rows intersect the overlay's
    /// coverage.
    ///
    /// The moved rows are computed as the current deletion vector minus the
    /// read-time one. In the rare case where both a concurrent Delete and a
    /// concurrent Update touched the same flagged fragment, the Delete's rows are
    /// also counted and may trigger an unnecessary retry — never data loss. Pure
    /// concurrent deletes leave the fragment unflagged and are not examined here.
    async fn finish_data_overlay(self, dataset: &Table) -> Result<Transaction> {
        let fragments_to_check: HashSet<u64> = self
            .initial_fragments
            .iter()
            .filter_map(|(id, (_, needs_check))| needs_check.then_some(*id))
            .collect();
        if fragments_to_check.is_empty() {
            return Ok(Transaction {
                read_version: dataset.manifest.version,
                ..self.transaction
            });
        }

        // Coverage (physical offsets, unioned across fields) per flagged fragment.
        let Operation::DataOverlay { groups } = &self.transaction.operation else {
            return Err(wrong_operation_err(&self.transaction.operation));
        };
        let mut coverage_by_fragment: HashMap<u64, RoaringBitmap> = HashMap::new();
        for group in groups {
            if !fragments_to_check.contains(&group.fragment_id) {
                continue;
            }
            *coverage_by_fragment.entry(group.fragment_id).or_default() |=
                overlay_group_coverage(group);
        }

        for (fragment_id, coverage) in coverage_by_fragment {
            let Some(current_fragment) = dataset
                .fragments()
                .as_slice()
                .iter()
                .find(|f| f.id == fragment_id)
            else {
                // The fragment is gone entirely; the overlay is orphaned.
                return Err(Error::retryable_commit_conflict_source(
                    dataset.manifest.version,
                    format!(
                        "This {} transaction was preempted: overlaid fragment {} was removed by a concurrent transaction. Please retry.",
                        self.transaction.uuid, fragment_id
                    )
                    .into(),
                ));
            };
            let current_deletions =
                read_fragment_deletion_bitmap(dataset, current_fragment).await?;
            let initial_deletions = match self.initial_fragments.get(&fragment_id) {
                Some((initial_fragment, _)) => {
                    read_fragment_deletion_bitmap(dataset, initial_fragment).await?
                }
                None => RoaringBitmap::new(),
            };
            let moved_rows = &current_deletions - &initial_deletions;
            let conflicting = &moved_rows & &coverage;
            if !conflicting.is_empty() {
                let sample: Vec<u32> = conflicting.iter().take(5).collect();
                return Err(Error::retryable_commit_conflict_source(
                    dataset.manifest.version,
                    format!(
                        "This {} transaction was preempted by a concurrent update that moved overlaid rows on fragment {} (offsets {:?}). Please retry.",
                        self.transaction.uuid, fragment_id, sample.as_slice()
                    )
                    .into(),
                ));
            }
        }

        Ok(Transaction {
            read_version: dataset.manifest.version,
            ..self.transaction
        })
    }

    async fn finish_create_index(
        mut self,
        dataset: &Table,
        index_hook: Option<&dyn CommitIndexHook>,
    ) -> Result<Transaction> {
        self.repair_index_coverage();
        // Computed before the operation is borrowed mutably below.
        let self_is_superseded_prune = is_superseded_prune_transaction(&self.transaction);
        if let Operation::CreateIndex {
            new_indices,
            removed_indices,
            ..
        } = &mut self.transaction.operation
        {
            // A tagged trim is re-derived against the CURRENT entry whenever
            // this attempt builds on a version newer than the one it read,
            // mirroring the stable-partition rewrite's assemble-at-attempt:
            // a concurrent append's records are re-filtered in, a concurrent
            // trim's result is re-trimmed instead of spliced over. When
            // nothing is left to trim after the rebase (a concurrent commit,
            // such as an index catching up mid-trim, already satisfied it),
            // the attempt aborts with a marker conflict instead of writing an
            // empty no-op version; `cleanup_frag_reuse_index` treats exactly
            // that conflict as success.
            if is_tagged_trim_operation(new_indices, removed_indices)
                && dataset.manifest.version != self.transaction.read_version
            {
                match derive_tagged_trim(dataset, index_hook).await? {
                    TaggedTrimOutcome::NothingToTrim => {
                        return Err(Error::retryable_commit_conflict_source(
                            dataset.manifest.version,
                            TAGGED_TRIM_REBASED_TO_NOOP.into(),
                        ));
                    }
                    TaggedTrimOutcome::Replace {
                        new_entry,
                        current_entry,
                    } => {
                        *new_indices = vec![*new_entry];
                        *removed_indices = vec![*current_entry];
                    }
                    TaggedTrimOutcome::Delete { current_entry } => {
                        new_indices.clear();
                        *removed_indices = vec![*current_entry];
                    }
                }
                return Ok(self.transaction);
            }

            // A superseded-segment prune's removal of a segment is justified
            // by the coverage of kept same-name siblings, and a concurrent
            // commit can withdraw exactly that justification without touching
            // any segment in the removal set (e.g. a remap swap replacing a
            // kept sibling with a narrower-coverage one), so no conflict
            // predicate fires. Re-committing the original removal set after
            // such a rebase would silently drop index coverage. Mirror the
            // tagged trim: whenever this attempt builds on a version newer
            // than the one it read, re-derive the removal set wholesale
            // against the current manifest, and when nothing is superseded
            // anymore abort with a marker conflict instead of writing an
            // empty no-op version; `prune_superseded_segments` treats exactly
            // that conflict as success.
            if self_is_superseded_prune && dataset.manifest.version != self.transaction.read_version
            {
                let rederived = index_hook
                    .ok_or_else(|| {
                        Error::not_supported(
                            "Cannot rederive superseded index segments without a commit index hook",
                        )
                    })?
                    .superseded_segments(dataset)
                    .await?;
                if rederived.is_empty() {
                    return Err(Error::retryable_commit_conflict_source(
                        dataset.manifest.version,
                        SUPERSEDED_PRUNE_REBASED_TO_NOOP.into(),
                    ));
                }
                *removed_indices = rederived;
                return Ok(self.transaction);
            }

            if let Some(base) = self.frag_reuse_base.take() {
                let current = stored_frag_reuse_entry(dataset).await?;
                // A tagged history is refused by the commit gate instead.
                if !current.as_ref().is_some_and(is_tagged) && !base.is_current(current.as_ref()) {
                    return Err(base.changed_err(
                        &self.transaction.operation,
                        current.as_ref(),
                        dataset,
                        "Run the cleanup again on the latest version.",
                    ));
                }
            }

            // Cleanup can hide in-place rewrites and restores from transaction
            // checks. Added columns and further deletions keep coverage, but a
            // revived row was never indexed by this build.
            if dataset.manifest.version != self.transaction.read_version
                && let Some(read) = &self.read_fragments
            {
                let mut rewrites =
                    Transaction::merge_rewritten_fields(&read.fragments, dataset.fragments());
                if let Some(moved) = &read.moved_files {
                    keep_unmoved_rewrites(&mut rewrites, dataset.fragments(), moved);
                }
                // A restore can remove or bring back an overlay without
                // changing any base file. The query path only masks overlays
                // committed after the build.
                let read_version = self.transaction.read_version;
                let historical_overlays = dataset
                    .fragments()
                    .iter()
                    .filter(|fragment| {
                        fragment
                            .overlays
                            .iter()
                            .any(|overlay| overlay.committed_version <= read_version)
                    })
                    .map(|fragment| fragment.id)
                    .collect::<HashSet<_>>();
                let current = dataset.view();
                rewrites.extend(read.fragments.iter().filter_map(|before| {
                    if before.overlays.is_empty() && !historical_overlays.contains(&before.id) {
                        return None;
                    }
                    let after = current.find_fragment(before.id)?;
                    let mut fields = missing_overlay_fields(before, after, read_version);
                    fields.extend(missing_overlay_fields(after, before, read_version));
                    (!fields.is_empty()).then_some((before.id, fields))
                }));
                Transaction::withdraw_in_place_rewrites(
                    new_indices,
                    rewrites,
                    dataset.schema(),
                    dataset.state.fragment_bitmap.as_ref(),
                    self.current_lineage.as_ref(),
                );

                let covered_fragments = new_indices
                    .iter()
                    .filter(|index| !is_system_index(index))
                    .filter_map(|index| index.fragment_bitmap.as_ref())
                    .fold(RoaringBitmap::new(), |covered, bitmap| covered | bitmap);
                let previously_deleted_fragments = read
                    .fragments
                    .iter()
                    .filter(|fragment| fragment.deletion_file.is_some())
                    .map(|fragment| (fragment.id, fragment))
                    .collect::<HashMap<_, _>>();
                let mut revived_fragments = RoaringBitmap::new();
                // Both deletion files are addressable through the current dataset.
                for current in dataset.fragments().iter() {
                    if covered_fragments.contains(current.id as u32)
                        && let Some(previous) = previously_deleted_fragments.get(&current.id)
                        && revives_rows(
                            previous,
                            current,
                            |deletion| read_table_deletion_file(dataset, previous.id, deletion),
                            |deletion| read_table_deletion_file(dataset, current.id, deletion),
                        )
                        .await?
                    {
                        revived_fragments.insert(current.id as u32);
                    }
                }
                for index in new_indices
                    .iter_mut()
                    .filter(|index| !is_system_index(index))
                {
                    if let Some(coverage) = index.fragment_bitmap.as_mut() {
                        *coverage -= &revived_fragments;
                    }
                }
            }

            // A rewrite committed since this build started retired its source
            // fragments; a segment landing with coverage of them relies on
            // translating through the history at query time (the deferred
            // rule `check_create_index` admits). A segment whose type cannot
            // do that would land addressing provenance it can never
            // translate, so the retired part of its coverage is withdrawn
            // here, in the same commit, exactly as the rewrite's own commit
            // withdraws it in the other order.
            //
            // Only a REWRITE's sources are withdrawn: a fragment the history
            // records as consumed. A fragment that merely left the manifest
            // (a whole-fragment delete) carries no rows anywhere, so no
            // segment can serve them and the coverage the reader already
            // filters to the live set needs no narrowing. Without a walkable
            // history the whole retired set stays conservative.
            if dataset.manifest.version != self.transaction.read_version
                && let (Some(lineage), Some(live)) =
                    (self.current_lineage.as_ref(), self.current_live.as_ref())
            {
                let retired = new_indices
                    .iter()
                    .filter_map(|index| index.fragment_bitmap.as_ref())
                    .fold(RoaringBitmap::new(), |retired, bitmap| {
                        retired | (bitmap - live)
                    });
                let retired: RoaringBitmap = retired
                    .iter()
                    .filter(|fragment| {
                        lineage
                            .destinations_of(*fragment)
                            .is_none_or(|destinations| !destinations.is_empty())
                    })
                    .collect();
                // The helper's `rewritten` must still be live in the liveness
                // the withdrawal is measured against: that is what makes the
                // remainder rule fire only for provenance the segment was
                // ALREADY addressing across a rewrite when it was built. Here
                // the rewrite is already committed, so restore the liveness of
                // the transaction's read snapshot for exactly the sources this
                // rewrite retired. Older provenance, retired before the build
                // read the table, stays outside and keeps the conservative
                // ancestor and remainder rules.
                // The snapshot the transaction read, not the handle it was
                // submitted through: a handle already past the rewrite does
                // not list its sources, which would leave their pre-rewrite
                // liveness unrestored and clear the untouched remainder.
                let pre_rewrite_live = match self.read_fragments.as_ref() {
                    Some(read) => {
                        let read_live: RoaringBitmap = read
                            .fragments
                            .iter()
                            .filter_map(|fragment| u32::try_from(fragment.id).ok())
                            .collect();
                        live | (&retired & read_live)
                    }
                    None => live.clone(),
                };
                let undeferrable = crate::frag_reuse::undeferrable_segments_covering(
                    dataset,
                    new_indices.iter(),
                    &retired,
                    Some(lineage),
                    &pre_rewrite_live,
                    index_hook,
                )
                .await?;
                Transaction::withdraw_undeferrable_rewrite_coverage(
                    new_indices,
                    Some(lineage),
                    &pre_rewrite_live,
                    &undeferrable,
                    &retired,
                );
            }

            // Handle MEM_WAL_INDEX rebasing
            let has_mem_wal = new_indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME);

            if has_mem_wal && !self.conflicting_mem_wal_compacted_sstables.is_empty() {
                let pos = new_indices
                    .iter()
                    .position(|idx| idx.name == MEM_WAL_INDEX_NAME)
                    .unwrap();

                let mut details = load_mem_wal_index_details(new_indices[pos].clone())?;

                // Reconcile conflicting compacted_sstables by keeping each shard's higher
                // generation. Both sides are already-committed facts here, so the higher one
                // is correct; rejecting a stale proposal is the job of apply-time validation
                // against the latest state, which runs after this rebase.
                // We own self so we can consume conflicting_mem_wal_compacted_sstables directly
                for new_sstable in self.conflicting_mem_wal_compacted_sstables {
                    if let Some(existing) = details
                        .compacted_sstables
                        .iter_mut()
                        .find(|sstable| sstable.shard_id == new_sstable.shard_id)
                    {
                        if new_sstable.generation > existing.generation {
                            existing.generation = new_sstable.generation;
                        }
                    } else {
                        details.compacted_sstables.push(new_sstable);
                    }
                }

                // Replaced in place so the index list keeps its order.
                new_indices[pos] = new_mem_wal_index_meta(dataset.manifest.version, details)?;
            }

            for singleton_name in [FRAG_REUSE_INDEX_NAME, MEM_WAL_INDEX_NAME] {
                if new_indices.iter().any(|idx| idx.name == singleton_name) {
                    for existing_idx in dataset
                        .load_index_metadata()
                        .await?
                        .iter()
                        .filter(|idx| idx.name == singleton_name)
                        .cloned()
                    {
                        if !removed_indices
                            .iter()
                            .any(|removed_idx| removed_idx.uuid == existing_idx.uuid)
                        {
                            removed_indices.push(existing_idx);
                        }
                    }
                }
            }

            Ok(self.transaction)
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    async fn finish_rewrite(
        mut self,
        dataset: &Table,
        index_hook: Option<&dyn CommitIndexHook>,
    ) -> Result<(Transaction, Option<Arc<TaggedRewriteAssembly>>)> {
        if let Operation::Rewrite {
            groups,
            frag_reuse_index,
            ..
        } = &mut self.transaction.operation
        {
            let Some(proposed) = frag_reuse_index else {
                return Ok((self.transaction, None));
            };
            // A compaction that shaped itself for a v0 table can lose the
            // race to a concurrent commit that made the table tagged (a
            // stable-partition lift, or a tagged compaction). The two record
            // forms are informationally equivalent -- a legacy reuse group
            // is exactly an ordered-compaction transition, with the same
            // digest ordering and changed_row_addrs semantics -- so instead
            // of dying at the tagged gate, the retry CONVERTS: the legacy
            // versions this transaction's entry adds relative to the entry
            // at its read version become ordered-compaction transitions
            // handed to the tagged assembly below, which appends onto the
            // CURRENT entry with full revalidation and a refreshed base
            // version. The stale versions the v0 entry carried are not
            // re-spliced: the current entry is the authoritative history,
            // concurrent trims included. The conversion keys on
            // `uses_tagged_fri` -- the sticky FLAG_FRAGMENT_REUSE_INDEX or a
            // tagged current entry -- so it still fires when a concurrent
            // trim deleted a fully drained tagged entry: the flag survives
            // the trim and remains the final authority, and the assembly
            // then restarts the history tagged. A genuine v0 table never
            // enters this branch (neither flag nor tagged entry exists
            // there), keeping pure v0 behavior untouched; writers predating
            // tagged support are fenced off by the writer feature flag
            // before this point.
            if self.reuse.added_transitions.is_none() && proposed.index_version == 0 {
                let stored = load_all_indices(dataset, index_hook).await?;
                let current_uses_tagged =
                    lance_table::system_index::frag_reuse::metadata::uses_tagged_fri(
                        &dataset.manifest,
                        stored.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME),
                    );
                if current_uses_tagged {
                    let base = match self.reuse.read_entry.as_ref() {
                        Some(entry) => load_frag_reuse_records(dataset, entry).await?,
                        None => InlineContent::default(),
                    };
                    let added = records_added_since(
                        &base,
                        &load_frag_reuse_records(dataset, proposed).await?,
                    )?;
                    if !added.transitions.is_empty() {
                        return Err(Error::invalid_input(
                            "a v0 fragment reuse entry cannot carry tagged transitions",
                        ));
                    }
                    if added.legacy_versions.is_empty() {
                        return Err(Error::internal(
                            "a rewrite carrying a fragment reuse entry appended no reuse version"
                                .to_string(),
                        ));
                    }
                    self.reuse.added_transitions = Some(
                        added
                            .legacy_versions
                            .iter()
                            .flat_map(legacy_version_transitions)
                            .collect(),
                    );
                }
            }

            if let Some(transitions) = self.reuse.added_transitions.as_ref() {
                // Assembled (and re-assembled after a conflict) against the
                // FRI entry committed at the version this attempt builds on,
                // so a rebase appends onto the latest entry instead of a
                // stale one. This reassembly IS the merge with concurrent
                // history changes, stable-partition appends included: the
                // current entry already carries the concurrent writer's
                // transition (or reflects a concurrent trim), ours is
                // appended after it, and the assembly validation proves the
                // result sound -- row-map ids unique across the whole
                // ledger, per-transition conservation, lineage ordering,
                // unknown mappings rejected, destinations freshly reserved,
                // no transition recorded twice, and `build_manifest`'s
                // base-version guard at splice time.
                //
                // No separate concurrent-append detection is needed even
                // though the intent never enters a transaction file:
                // overlapping writers are rejected non-retryably by the
                // double-consumption rule in `check_rewrite_txn` from the
                // committed groups, the transaction walk cannot silently
                // skip an intervening commit (a missing transaction file
                // fails `load_new_transactions`), and even a hypothetically
                // unseen overlap still fails fragment liveness in
                // `handle_rewrite_fragments`, because its sources are no
                // longer in the manifest. What remains at this point is
                // proven disjoint, and disjoint transitions merge.
                let (entry, base_entry_version) =
                    build_frag_reuse_rewrite_entry(dataset, transitions, groups, index_hook)
                        .await?;
                // Established here, against the manifest THIS attempt builds
                // on, for the same reason the entry is: a concurrent
                // CreateIndex may have added a segment that cannot translate
                // through the history, and the withdrawal has to cover it.
                let rewritten: RoaringBitmap = groups
                    .iter()
                    .flat_map(|group| group.old_fragments.iter())
                    .filter_map(|fragment| u32::try_from(fragment.id).ok())
                    .collect();
                let undeferrable_segments = crate::frag_reuse::undeferrable_rewrite_segments(
                    dataset, &rewritten, index_hook,
                )
                .await?;
                let assembly = TaggedRewriteAssembly::new(
                    entry,
                    base_entry_version,
                    transitions,
                    undeferrable_segments,
                )?;
                return Ok((self.transaction, Some(Arc::new(assembly))));
            }

            // A v0 snapshot on a v0 table: the whole-history replacement contract.
            {
                let new_fri = proposed;
                let base = self.frag_reuse_base.take().ok_or_else(|| {
                    Error::internal("a v0 fragment reuse entry was rebased without its base")
                })?;
                let current = stored_frag_reuse_entry(dataset).await?;
                let mut new_fri_details =
                    Arc::unwrap_or_clone(load_frag_reuse_index_details(dataset, new_fri).await?);
                let mut own = new_fri_details.versions.pop();
                let base_versions = match &base.entry {
                    Some(entry) => load_frag_reuse_index_details(dataset, entry)
                        .await?
                        .versions
                        .clone(),
                    None => Vec::new(),
                };
                let shape_err = || {
                    Error::invalid_input(format!(
                        "the rewrite's fragment reuse entry must be the entry at version {} \
                         plus one version of its own",
                        base.version
                    ))
                };
                let is_trimmed = if base.is_current(current.as_ref()) {
                    if new_fri_details.versions != base_versions {
                        return Err(shape_err());
                    }
                    false
                } else {
                    // A cleanup only drops versions, so publishing the current ones
                    // plus our own keeps every mapping.
                    let current_versions = match (&base.entry, &current) {
                        (Some(_), Some(current_entry)) => {
                            load_frag_reuse_index_details(dataset, current_entry)
                                .await?
                                .versions
                                .clone()
                        }
                        _ => Vec::new(),
                    };
                    if base.entry.is_none()
                        || current.is_none()
                        || !is_ordered_subsequence(&current_versions, &base_versions)
                    {
                        return Err(base.changed_err(
                            &self.transaction.operation,
                            current.as_ref(),
                            dataset,
                            "Commit the rewrite again through a dataset at the latest version.",
                        ));
                    }
                    if !is_ordered_subsequence(&new_fri_details.versions, &base_versions) {
                        return Err(shape_err());
                    }
                    new_fri_details.versions = current_versions;
                    true
                };
                // Stamp the rewrite's own (last) version with the version this attempt
                // publishes on top of; a retry may land on a newer one.
                let is_restamped = match own.as_mut() {
                    Some(version) if version.dataset_version != dataset.manifest.version => {
                        version.dataset_version = dataset.manifest.version;
                        true
                    }
                    _ => false,
                };
                new_fri_details.versions.extend(own);
                if !is_trimmed && !is_restamped {
                    return Ok((self.transaction, None));
                }

                let new_frag_bitmap = new_fri_details.new_frag_bitmap();

                let new_frag_reuse_index_meta = build_frag_reuse_index_metadata(
                    dataset,
                    Some(new_fri),
                    new_fri_details,
                    new_frag_bitmap,
                )
                .await?;

                *new_fri = new_frag_reuse_index_meta;
                Ok((self.transaction, None))
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }
}

/// A flagged fragment's deletions, read before an action set settles it.
struct RowsToSettle {
    fragment_id: u64,
    physical_rows: Option<usize>,
    current_deletions: RoaringBitmap,
    initial_deletions: RoaringBitmap,
    /// The rows the action set's overlays there cover, if it adds any.
    overlaid: Option<RoaringBitmap>,
    /// The rows the action set's own deletion file there holds, or `None` if
    /// the set gives the fragment no deletion file.
    written: Option<RoaringBitmap>,
}

impl RowsToSettle {
    /// The fragment's deletions once `affected`, the rows the set says it
    /// deletes there, merge with every deletion made since it read. A set
    /// that does not say deletes the rows its file adds. `None` when the set
    /// gives the fragment no deletion file; an `Err` says why it conflicts.
    fn merge(
        &self,
        affected: Option<&RoaringBitmap>,
    ) -> std::result::Result<Option<RoaringBitmap>, String> {
        let deleted_since = &self.current_deletions - &self.initial_deletions;
        if let Some(overlaid) = &self.overlaid {
            let lost = &deleted_since & overlaid;
            if !lost.is_empty() {
                let sample: Vec<u32> = lost.iter().take(5).collect();
                return Err(format!(
                    "a concurrent transaction deleted or moved overlaid rows at offsets {sample:?}"
                ));
            }
        }
        let Some(written) = &self.written else {
            return Ok(None);
        };
        let added = written - &self.initial_deletions;
        let affected = affected.unwrap_or(&added);
        if !self.initial_deletions.is_subset(&self.current_deletions) {
            return Err("a concurrent transaction removed deletions this one read".into());
        }
        if *written != &self.initial_deletions | affected {
            return Err(
                "its deletion file does not add exactly the rows it deletes to the ones it read"
                    .into(),
            );
        }
        let both = &deleted_since & affected;
        if !both.is_empty() {
            let sample: Vec<u32> = both.iter().take(5).collect();
            return Err(format!(
                "a concurrent transaction also deleted the rows at offsets {sample:?}"
            ));
        }
        let merged = &self.current_deletions | affected;
        if let Some((last, physical_rows)) = merged.max().zip(self.physical_rows)
            && last as usize >= physical_rows
        {
            return Err(format!(
                "deletion offset {last} exceeds the {physical_rows} physical rows it has"
            ));
        }
        Ok(Some(merged))
    }
}

/// Read a fragment's deletion vector as a bitmap of physical offsets, or an
/// empty bitmap when the fragment has no deletion file.
async fn read_fragment_deletion_bitmap(
    dataset: &Table,
    fragment: &Fragment,
) -> Result<RoaringBitmap> {
    match &fragment.deletion_file {
        Some(deletion_file) => {
            let dv = read_table_deletion_file(dataset, fragment.id, deletion_file).await?;
            Ok(RoaringBitmap::from(dv.as_ref()))
        }
        None => Ok(RoaringBitmap::new()),
    }
}

/// Fields supplied by an overlay at or before the build version whose data is
/// missing from the other snapshot. Tombstones preserve other field positions.
fn missing_overlay_fields(source: &Fragment, other: &Fragment, read_version: u64) -> Vec<u32> {
    let mut missing = Vec::new();
    for overlay in source
        .overlays
        .iter()
        .filter(|overlay| overlay.committed_version <= read_version)
    {
        let file = &overlay.data_file;
        let matching = other.overlays.iter().find(|candidate| {
            candidate.committed_version == overlay.committed_version
                && candidate.data_file.path == file.path
                && candidate.data_file.base_id == file.base_id
                && candidate.data_file.column_indices == file.column_indices
                && candidate.data_file.file_major_version == file.file_major_version
                && candidate.data_file.file_minor_version == file.file_minor_version
                && candidate.coverage == overlay.coverage
        });
        missing.extend(file.fields.iter().enumerate().filter_map(|(pos, &field)| {
            let field_id = u32::try_from(field).ok()?;
            let retained =
                matching.is_some_and(|overlay| overlay.data_file.fields.get(pos) == Some(&field));
            (!retained).then_some(field_id)
        }));
    }
    missing
}

/// Drop from `rewrites` (`Transaction::merge_rewritten_fields` against the read
/// fragments) each field whose current data file is one of `moved`.
fn keep_unmoved_rewrites(
    rewrites: &mut Vec<(u64, Vec<u32>)>,
    fragments: &[Fragment],
    moved: &HashMap<u64, HashSet<String>>,
) {
    let fragments: HashMap<u64, &Fragment> = fragments.iter().map(|f| (f.id, f)).collect();
    rewrites.retain_mut(|(fragment_id, fields)| {
        let (Some(fragment), Some(paths)) = (fragments.get(fragment_id), moved.get(fragment_id))
        else {
            return true;
        };
        fields.retain(|field| {
            // The file `merge_rewritten_fields` takes as the field's: the
            // last one listing it.
            let file = fragment
                .files
                .iter()
                .rev()
                .find(|file| file.fields.contains(&(*field as i32)));
            !file.is_some_and(|file| paths.contains(&file.path))
        });
        !fields.is_empty()
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(current: &[u32], initial: &[u32], written: Option<&[u32]>) -> RowsToSettle {
        RowsToSettle {
            fragment_id: 0,
            physical_rows: Some(5),
            current_deletions: RoaringBitmap::from_iter(current.iter().copied()),
            initial_deletions: RoaringBitmap::from_iter(initial.iter().copied()),
            overlaid: None,
            written: written.map(|rows| RoaringBitmap::from_iter(rows.iter().copied())),
        }
    }

    #[rstest::rstest]
    #[case::adds_concurrent_deletions(rows(&[0, 2], &[0], Some(&[0, 1])), Some(vec![1]), Ok(Some(vec![0, 1, 2])))]
    #[case::sets_no_deletion_file(rows(&[0, 2], &[0], None), None, Ok(None))]
    #[case::rows_derived(rows(&[0, 2], &[0], Some(&[0, 1])), None, Ok(Some(vec![0, 1, 2])))]
    #[case::derived_rows_undelete(rows(&[0, 2], &[0], Some(&[1])), None, Err("does not add exactly"))]
    #[case::offset_out_of_range(rows(&[3], &[], Some(&[0, 1, 2, 100])), None, Err("offset 100 exceeds the 5 physical rows"))]
    #[case::deletion_dropped(rows(&[2], &[0], Some(&[0, 1])), Some(vec![1]), Err("removed deletions"))]
    #[case::file_not_exact(rows(&[2], &[], Some(&[0, 1])), Some(vec![1]), Err("does not add exactly"))]
    #[case::both_deleted(rows(&[1], &[], Some(&[1])), Some(vec![1]), Err("also deleted the rows at offsets [1]"))]
    fn test_merge(
        #[case] rows: RowsToSettle,
        #[case] affected: Option<Vec<u32>>,
        #[case] expected: std::result::Result<Option<Vec<u32>>, &str>,
    ) {
        let affected = affected.map(RoaringBitmap::from_iter);
        let merged = rows.merge(affected.as_ref());
        match expected {
            Ok(expected) => assert_eq!(merged, Ok(expected.map(RoaringBitmap::from_iter))),
            Err(reason) => assert!(
                merged.as_ref().is_err_and(|error| error.contains(reason)),
                "expected a conflict naming {reason:?}, got {merged:?}"
            ),
        }
    }

    #[test]
    fn test_merge_conflicts_when_overlaid_rows_were_deleted() {
        let mut rows = rows(&[3], &[], None);
        rows.overlaid = Some(RoaringBitmap::from_iter([3u32]));
        let merged = rows.merge(None);
        assert!(
            merged
                .as_ref()
                .is_err_and(|error| error.contains("overlaid rows at offsets [3]")),
            "got {merged:?}"
        );
    }
}
