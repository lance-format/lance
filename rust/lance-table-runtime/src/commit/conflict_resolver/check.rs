// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod create_index;
mod rewrite;

use super::*;
use lance_table::format::IndexDetailsType;
use lance_table::transaction::action::{
    Collision, Conflict, ConflictCause, FieldRef as ActionFieldRef, Footprint, Overlap, Verdict,
    Window,
};
use lance_table::transaction::coverage_repair::{CommittedSince, NewCoverage, stale_coverage};

impl<'a> TransactionRebase<'a> {
    pub fn check_txn(&mut self, other_transaction: &Transaction, other_version: u64) -> Result<()> {
        // Either order: the claim was checked without the write's data.
        let ours = &self.transaction.operation;
        let theirs = &other_transaction.operation;
        if (may_alter_nullability(ours) && supplies_values(theirs))
            || (supplies_values(ours) && may_alter_nullability(theirs))
        {
            return Err(self.retryable_conflict_err(other_transaction, other_version));
        }
        // Merge and Project carry complete schemas from their read versions.
        // In either commit order, rebasing them with a metadata update can keep
        // one side's schema while discarding metadata from the other side.
        if (matches!(ours, Operation::Merge { .. } | Operation::Project { .. })
            && updates_schema_or_field_metadata(theirs))
            || (updates_schema_or_field_metadata(ours)
                && matches!(theirs, Operation::Merge { .. } | Operation::Project { .. }))
        {
            return Err(self.retryable_conflict_err(other_transaction, other_version));
        }
        // Restore replaces table metadata as well as schema/field metadata.
        // A stale provider update could otherwise select a definition that
        // restore discarded. Re-reading cannot repair the computed update.
        let updates_restored_metadata = |operation: &Operation| {
            updates_schema_or_field_metadata(operation)
                || matches!(
                    operation,
                    Operation::UpdateConfig {
                        table_metadata_updates: Some(update),
                        ..
                    } if update.replace || !update.update_entries.is_empty()
                )
        };
        if (matches!(ours, Operation::Restore { .. }) && updates_restored_metadata(theirs))
            || (updates_restored_metadata(ours) && matches!(theirs, Operation::Restore { .. }))
        {
            return Err(self.incompatible_conflict_err(other_transaction, other_version));
        }

        let op = &self.transaction.operation;
        match op {
            Operation::Delete { .. } => self.check_delete_txn(other_transaction, other_version),
            Operation::Update { .. } => self.check_update_txn(other_transaction, other_version),
            Operation::CreateIndex { .. } => {
                self.check_create_index_txn(other_transaction, other_version)
            }
            Operation::Rewrite { .. } => self.check_rewrite_txn(other_transaction, other_version),
            Operation::Overwrite { .. } => {
                self.check_overwrite_txn(other_transaction, other_version)
            }
            Operation::Append { .. } => self.check_append_txn(other_transaction, other_version),
            Operation::DataReplacement { .. } => {
                self.check_data_replacement_txn(other_transaction, other_version)
            }
            Operation::DataOverlay { .. } => {
                self.check_data_overlay_txn(other_transaction, other_version)
            }
            Operation::Merge { .. } => self.check_merge_txn(other_transaction, other_version),
            Operation::Restore { .. } => self.check_restore_txn(other_transaction, other_version),
            Operation::ReserveFragments { .. } => {
                self.check_reserve_fragments_txn(other_transaction, other_version)
            }
            Operation::Project { .. } => self.check_project_txn(other_transaction, other_version),
            Operation::UpdateConfig { .. } => {
                self.check_update_config_txn(other_transaction, other_version)
            }
            Operation::UpdateMemWalState { .. } => {
                self.check_update_mem_wal_state_txn(other_transaction, other_version)
            }
            // Clone has no checker of its own, so the cross-form rule has to be
            // stated here: it is compatible with every named operation, and an
            // action set, checked alone, conflicts (see check_action_txn).
            Operation::Clone { .. } => {
                if matches!(
                    &other_transaction.operation,
                    Operation::CompositeOperation(_)
                ) {
                    self.check_action_txn(other_transaction, other_version)
                } else {
                    Ok(())
                }
            }
            Operation::UpdateBases { .. } => {
                self.check_add_bases_txn(other_transaction, other_version)
            }
            // An unrecognized operation cannot be checked: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
        }?;
        self.record_row_changes(other_transaction, other_version);
        Ok(())
    }

    /// Check this transaction against `committed`: the transactions committed
    /// after `since`, in version order, ending at `latest`.
    ///
    /// An action set is checked once, against the change from `since` to
    /// `latest` (see [`Footprint`]). A named operation is checked pair by
    /// pair, as [`Self::check_txn`] does, except that a stated one meets the
    /// action sets together, over the whole window, holding it to their facts.
    /// What the other commits changed then conflicts too, which fails safe.
    #[tracing::instrument(level = "debug", skip_all)]
    pub fn check_txns(
        &mut self,
        since: &Manifest,
        latest: &Manifest,
        committed: &[(u64, &Transaction)],
    ) -> Result<()> {
        // On a retry `since` is newer than what this transaction read, but it
        // was already checked against what came before.
        if matches!(self.transaction.operation, Operation::CompositeOperation(_)) {
            let pending = self.pending_footprint(since);
            let overlaps = self.check_window(&pending, since, latest, committed, |_| true)?;
            return self.rebase_past(&overlaps, since, committed);
        }
        if let Operation::Append { fragments } = &self.transaction.operation
            && let Some((version, readded_by)) =
                readded_written_field(fragments, since, latest, committed)
        {
            return Err(self.retryable_conflict_err(readded_by, version));
        }
        let is_action_set = |index: usize| {
            matches!(
                committed[index].1.operation,
                Operation::CompositeOperation(_)
            )
        };
        // A named operation needs its footprint only to meet action sets, so
        // most named commits skip building it.
        let mut windowed = false;
        if (0..committed.len()).any(is_action_set) {
            let pending = self.pending_footprint(since);
            windowed = !pending.is_opaque();
            if windowed {
                let overlaps =
                    self.check_window(&pending, since, latest, committed, is_action_set)?;
                self.rebase_past(&overlaps, since, committed)?;
            }
        }
        for (index, &(version, transaction)) in committed.iter().enumerate() {
            if windowed && is_action_set(index) {
                self.record_row_changes(transaction, version);
            } else {
                self.check_txn(transaction, version)?;
            }
        }
        Ok(())
    }

    /// Whether this transaction, checking `committed`, needs the
    /// [`CommittedHistory`] of its window: only to repair the index coverage
    /// it adds over committed fragments (see [`adds_index_coverage`]), and
    /// for a named `CreateIndex` only once an action set committed underneath
    /// it (see [`Self::repair_index_coverage`]).
    pub fn needs_committed_history(&self, committed: &[(u64, &Transaction)]) -> bool {
        if !adds_index_coverage(&self.transaction) {
            return false;
        }
        matches!(self.transaction.operation, Operation::CompositeOperation(_))
            || committed.iter().any(|(_, transaction)| {
                matches!(transaction.operation, Operation::CompositeOperation(_))
            })
    }

    /// Record `history` for the coverage repair. See
    /// [`Self::needs_committed_history`].
    pub fn record_history(&mut self, history: CommittedHistory) {
        #[cfg(any(test, feature = "test-util"))]
        super::probe::traced(history.traced_fragments());
        self.coverage_repair.history = Some(history);
    }

    /// Record the history `tracer` traced over the catch-up that found
    /// `committed`, if the coverage repair needs it. A caller traces only a
    /// transaction that [adds index coverage](adds_index_coverage).
    pub fn record_traced_history(
        &mut self,
        tracer: Option<Tracer>,
        committed: &[(u64, &Transaction)],
    ) {
        if let Some(tracer) = tracer
            && !committed.is_empty()
            && self.needs_committed_history(committed)
        {
            self.record_history(tracer.finish());
        }
    }

    /// This transaction's footprint, as read from `since`. A named operation
    /// without affected rows cannot merge its deletions with concurrent ones,
    /// so they count as replaced and the window check reports the conflict. An
    /// action set's are the ones its deletion file adds to `since`'s.
    fn pending_footprint(&self, since: &Manifest) -> Footprint {
        let pending = Footprint::of(&self.transaction, since);
        if self.affected_rows.is_none()
            && !matches!(self.transaction.operation, Operation::CompositeOperation(_))
        {
            pending.without_merged_deletions()
        } else {
            pending
        }
    }

    /// Check `pending`, this transaction's footprint, against the change from
    /// `since` to `latest`, holding it to what the commits in `committed` that
    /// `stated` picks did. The rest count toward the window but state nothing,
    /// so a change is never blamed on one commit while others could have made
    /// it. A compatible action set leaves out the fields dropped since here.
    /// Returns what `pending` overlaps and can be rebased past.
    fn check_window(
        &mut self,
        pending: &Footprint,
        since: &Manifest,
        latest: &Manifest,
        committed: &[(u64, &Transaction)],
        stated: impl Fn(usize) -> bool,
    ) -> Result<Vec<Overlap>> {
        let Some(&(latest_version, _)) = committed.last() else {
            return Ok(Vec::new());
        };
        #[cfg(any(test, feature = "test-util"))]
        super::probe::checked_window();
        // Of a committed footprint only what it did is read. `since` stands
        // in for the manifest each one read; `Window::new` corrects the
        // removals that shows twice.
        let footprints = committed
            .iter()
            .enumerate()
            .map(|(index, (_, transaction))| {
                if stated(index) {
                    Footprint::of(transaction, since)
                } else {
                    Footprint::default()
                }
            })
            .collect::<Vec<_>>();
        let verdict = match self.unrecorded_move_under_new_coverage(&footprints) {
            Some((position, fragment)) => Verdict::Conflict(Conflict {
                steps: Vec::new(),
                other_steps: 0,
                cause: ConflictCause::Collision(Collision::RowsMoved(fragment)),
                committed: Some(position),
            }),
            None => pending.check(&Window::new(since, latest, footprints)),
        };
        match verdict {
            Verdict::Compatible(rebase) => {
                if let Operation::CompositeOperation(composite_operation) =
                    &mut self.transaction.operation
                {
                    composite_operation.forget_dropped_fields(&rebase.dropped_fields);
                }
                Ok(rebase.overlaps)
            }
            Verdict::Conflict(conflict) => {
                let read_schema = self.read_schema.as_ref().unwrap_or(&since.schema);
                let version = conflict
                    .committed
                    .map_or(latest_version, |index| committed[index].0);
                Err(Error::retryable_commit_conflict_source(
                    version,
                    message::window_conflict_message(
                        &conflict,
                        &self.transaction.operation,
                        read_schema,
                        committed,
                    )
                    .into(),
                ))
            }
        }
    }

    /// Rebase this transaction past `overlaps`, what it overlaps in the window
    /// from `since` to the last of `committed`, or conflict where it cannot be.
    fn rebase_past(
        &mut self,
        overlaps: &[Overlap],
        since: &Manifest,
        committed: &[(u64, &Transaction)],
    ) -> Result<()> {
        let Some(&(last_version, last)) = committed.last() else {
            return Ok(());
        };
        if overlaps.is_empty() {
            return Ok(());
        }
        for overlap in overlaps {
            self.flag_rows_to_check(overlap, since);
            // An action set may have moved the rows it deleted, so a delete of
            // the same rows has to look at them again.
            let Overlap::Deletions { fragment, .. } = overlap;
            self.delete_row_overlap_requires_retry |= committed.iter().any(|(_, transaction)| {
                matches!(&transaction.operation, Operation::CompositeOperation(composite_operation)
                    if composite_operation.deletion_file_on(*fragment).is_some())
            });
        }
        // `finish` settles flagged fragments row by row: `finish_action_set`
        // for an action set, `finish_delete_update` for a Delete or Update.
        if matches!(
            self.transaction.operation,
            Operation::CompositeOperation(_) | Operation::Delete { .. } | Operation::Update { .. }
        ) {
            Ok(())
        } else {
            Err(self.retryable_conflict_err(last, last_version))
        }
    }

    /// A pair where at least one side is an action set, checked alone,
    /// conflicts: an action set is checked against a whole window, which only
    /// [`Self::check_txns`] has, and some named operations cannot state what
    /// they touch.
    fn check_action_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        Err(self.retryable_conflict_err(other_transaction, other_version))
    }

    /// Flag a fragment whose deletions `overlap` merges for `finish` to check
    /// row by row, as the legacy checks flag one through `initial_fragments`.
    fn flag_rows_to_check(&mut self, overlap: &Overlap, since: &Manifest) {
        let Overlap::Deletions {
            fragment,
            superseded,
        } = overlap;
        let fragment = *fragment;
        self.superseded_deletions
            .extend(superseded.iter().map(|file| (fragment, file.clone())));
        if let Some((_, flagged)) = self.initial_fragments.get_mut(&fragment) {
            *flagged = true;
            return;
        }
        // `since` holds the deletions this transaction's file was built on:
        // those it read, or on a retry those the previous attempt merged in.
        if let Some(initial) = since.fragment_by_id(fragment) {
            self.initial_fragments
                .insert(fragment, (initial.clone(), true));
        }
    }

    /// A fragment holding rows this transaction newly covers that a commit in
    /// `committed` compacted with no reuse record, and that commit's position
    /// in `committed`. That is a covered fragment with no recorded move, or the
    /// last fragment a chain of recorded moves put its rows in: an
    /// intermediate a later recorded move emptied was compacted on the record.
    /// The repair follows a recorded move; coverage across an unrecorded one
    /// names rows that are gone, so it retries, as legacy `CreateIndex` does
    /// over an eager compaction.
    fn unrecorded_move_under_new_coverage(&self, committed: &[Footprint]) -> Option<(usize, u64)> {
        if committed
            .iter()
            .all(|footprint| footprint.compacted_fragments().is_empty())
        {
            return None;
        }
        new_coverage(&self.transaction, &self.coverage_repair.widened_segments)
            .iter()
            .flat_map(|coverage| coverage.fragments.iter().copied())
            .flat_map(|fragment| match self.moved_to(fragment) {
                Some(moved) if moved.is_empty() => vec![fragment],
                Some(moved) => moved
                    .into_iter()
                    .filter(|destination| {
                        self.moved_to(*destination)
                            .is_some_and(|onward| onward.is_empty())
                    })
                    .collect(),
                None => Vec::new(),
            })
            .find_map(|fragment| {
                committed
                    .iter()
                    .position(|footprint| footprint.compacted_fragments().contains(&fragment))
                    .map(|index| (index, fragment))
            })
    }

    /// The fragments the latest fragment reuse index records `fragment`'s
    /// rows as moved into, following one compaction after another: empty
    /// when it records no move of `fragment`, and `None` when a tagged
    /// history has it on its lineage but cannot be walked.
    ///
    /// Only a move out of `fragment` counts, never one into it, so a
    /// compaction of a fragment some recorded move produced, which recorded
    /// nothing itself, is not taken for a recorded one.
    fn moved_to(&self, fragment: u64) -> Option<Vec<u64>> {
        let Ok(fragment) = u32::try_from(fragment) else {
            return Some(Vec::new());
        };
        let moved = if let Some(lineage) = &self.current_lineage {
            if !lineage.contains(fragment) {
                return Some(Vec::new());
            }
            lineage.destinations_of(fragment)?
        } else if let Some(reuse) = &self.untagged_reuse {
            reuse.moved_to(fragment)
        } else {
            Vec::new()
        };
        Some(moved.into_iter().map(u64::from).collect())
    }

    fn check_delete_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        if let Operation::Delete { .. } = &self.transaction.operation {
            match &other_transaction.operation {
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                Operation::CreateIndex { .. }
                | Operation::ReserveFragments { .. }
                | Operation::Clone { .. }
                | Operation::Project { .. }
                | Operation::Append { .. }
                | Operation::UpdateConfig { .. }
                | Operation::UpdateBases { .. } => Ok(()),
                Operation::DataOverlay { groups } => {
                    // An overlay preserves physical offsets and is inert on a
                    // deleted row, so the two commute structurally. But we
                    // chose our rows by reading values at our read version,
                    // and an overlay covering one of those rows may have
                    // changed the value our predicate matched on. Retry so
                    // the predicate is re-evaluated against the overlaid
                    // values; an overlay that only covers rows we keep is
                    // compatible.
                    //
                    // `affected_rows` holds the physical offsets (per
                    // fragment) we delete, the same space as the overlay's
                    // coverage. Without offsets for the fragment (a
                    // whole-fragment removal, or a commit that did not supply
                    // them) we cannot be precise, so we fall back to a
                    // fragment-granular conflict.
                    for group in groups {
                        if !self.modified_fragment_ids.contains(&group.fragment_id) {
                            continue;
                        }
                        let deleted = self
                            .affected_rows
                            .and_then(|rows| rows.get_fragment_bitmap(group.fragment_id as u32));
                        let misses_overlay = deleted.is_some_and(|deleted| {
                            deleted.is_disjoint(&overlay_group_coverage(group))
                        });
                        if !misses_overlay {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                    }
                    Ok(())
                }
                Operation::Rewrite { groups, .. } => {
                    if groups
                        .iter()
                        .flat_map(|f| f.old_fragments.iter().map(|f| f.id))
                        .any(|id| self.modified_fragment_ids.contains(&id))
                    {
                        Err(self.retryable_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::DataReplacement {
                    replacements,
                    data_change,
                } => {
                    // A repack preserves the values read by the delete and
                    // the physical offsets used by its deletion vector.
                    if *data_change
                        && replacements
                            .iter()
                            .any(|replacement| self.modified_fragment_ids.contains(&replacement.0))
                    {
                        Err(self.retryable_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::Update {
                    updated_fragments,
                    removed_fragment_ids,
                    ..
                }
                | Operation::Delete {
                    updated_fragments,
                    deleted_fragment_ids: removed_fragment_ids,
                    ..
                } => self.check_named_row_changes(
                    updated_fragments,
                    removed_fragment_ids,
                    other_transaction,
                    other_version,
                ),
                Operation::Merge { .. } => {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                }
                Operation::Overwrite { .. }
                | Operation::Restore { .. }
                | Operation::UpdateMemWalState { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
                // An unrecognized operation may touch anything: assume it conflicts.
                Operation::Unknown { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    fn check_named_row_changes(
        &mut self,
        updated_fragments: &[Fragment],
        removed_fragment_ids: &[u64],
        other: &Transaction,
        version: u64,
    ) -> Result<()> {
        let moves_rows = |operation: &Operation| {
            matches!(
                operation,
                Operation::Update {
                    update_mode: Some(UpdateMode::RewriteRows) | None,
                    new_fragments,
                    ..
                } if !new_fragments.is_empty()
            )
        };
        let check_inherited_stamps =
            moves_rows(&self.transaction.operation) && moves_rows(&other.operation);
        for id in removed_fragment_ids {
            if self.modified_fragment_ids.contains(id) {
                return Err(self.retryable_conflict_err(other, version));
            }
        }
        for updated in updated_fragments {
            if !self.modified_fragment_ids.contains(&updated.id) {
                continue;
            }
            if matches!(&self.transaction.operation, Operation::Delete { .. })
                && !matches!(&other.operation, Operation::Delete { .. })
            {
                // The other operation may have moved or changed the rows this
                // delete targets, so an overlapping row still needs a retry.
                self.delete_row_overlap_requires_retry = true;
            }
            let Some((original, needs_rewrite)) = self.initial_fragments.get_mut(&updated.id)
            else {
                return Err(self.retryable_conflict_err(other, version));
            };
            if self.affected_rows.is_none() || !staged_update::same_row_layout(original, updated) {
                return Err(self.retryable_conflict_err(other, version));
            }
            if original.last_updated_at_version_meta != updated.last_updated_at_version_meta {
                let Some(history) = self
                    .row_history
                    .as_mut()
                    .filter(|_| check_inherited_stamps && original.row_id_meta.is_some())
                else {
                    return Err(self.retryable_conflict_err(other, version));
                };
                history.require_inherited_stamp(version, updated);
            }
            *needs_rewrite |= updated.deletion_file != original.deletion_file;
        }
        Ok(())
    }

    fn check_update_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        if let Operation::Update {
            inserted_rows_filter: self_inserted_rows_filter,
            compacted_sstables: self_compacted_sstables,
            new_fragments: self_new_fragments,
            update_mode: self_update_mode,
            removed_fragment_ids: self_removed_fragment_ids,
            updated_fragments: self_updated_fragments,
            fields_modified: self_fields_modified,
            fields_for_preserving_frag_bitmap,
            mem_wal_dir_id,
            updated_fragment_offsets,
            ..
        } = &self.transaction.operation
        {
            if let Operation::Update {
                inserted_rows_filter: other_inserted_rows_filter,
                ..
            } = &other_transaction.operation
            {
                // The presence of inserted_rows_filter means this is a primary key operation
                // and strict conflict detection should be applied.
                match (self_inserted_rows_filter, other_inserted_rows_filter) {
                    (Some(self_keys), Some(other_keys)) => {
                        if self_keys.field_ids != other_keys.field_ids
                            || self.writes_key_fields(self_fields_modified, other_keys)
                        {
                            // Filters only describe inserts in the same key domain.
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                        // Check for intersection. If the bloom filter configs don't match
                        // (e.g., different number_of_items or probability), intersects() returns
                        // an error and we treat it as a conflict to be safe.
                        let Ok((has_intersection, _maybe_false_positive)) =
                            self_keys.intersects(other_keys)
                        else {
                            // Bloom filter configs don't match - treat as conflict
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        };
                        if has_intersection {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                    }
                    (None, Some(_))
                        if self_update_mode.is_none()
                            && !self_new_fragments.is_empty()
                            && self.modified_fragment_ids.is_empty()
                            && self_fields_modified.is_empty()
                            && fields_for_preserving_frag_bitmap.is_empty()
                            && self_compacted_sstables.is_empty()
                            && mem_wal_dir_id.is_none()
                            && updated_fragment_offsets.is_none()
                            && self.affected_rows.is_none() =>
                    {
                        // An unfiltered raw Update that only adds fragments is
                        // a blind append and does not opt into key checks.
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        // An unfiltered update can change a key or a value read by
                        // the other MERGE's predicate, even without inserting rows.
                        return Err(self.retryable_conflict_err(other_transaction, other_version));
                    }
                    (None, None) => {}
                }
            }

            match &other_transaction.operation {
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                Operation::CreateIndex { .. }
                | Operation::ReserveFragments { .. }
                | Operation::Clone { .. }
                | Operation::UpdateConfig { .. }
                | Operation::UpdateBases { .. } => Ok(()),
                Operation::Project { schema, .. } => {
                    // A project can drop fields, and this update writes
                    // replacement files for the fields it names. Committing
                    // over a projection that removed one leaves the fragment
                    // carrying a data file for a field the schema no longer
                    // has. Same rule `check_data_replacement_txn` applies to
                    // the other operation that rewrites a field in place.
                    for field in self_fields_modified {
                        if schema.field_by_id(*field as i32).is_none() {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                    }
                    Ok(())
                }
                Operation::DataOverlay { groups } => {
                    // Our update recomputed rows from the pre-overlay base, so if
                    // it commits over an overlay it would silently undo the
                    // overlay's values for any cell it recomputed.
                    //
                    // An in-place column rewrite (RewriteColumns) writes a
                    // replacement file covering *every* row of each fragment it
                    // touches, filled from the snapshot it read. `build_manifest`
                    // then tombstones every overlay for the fields it rewrote, so
                    // an overlay value on a row this update never matched is
                    // dropped and the stale copied value becomes visible. Retry
                    // whenever the overlay touches a fragment we rewrote and a
                    // field we rewrote; the retry re-reads the overlaid values.
                    if matches!(self_update_mode, Some(UpdateMode::RewriteColumns)) {
                        let rewritten: HashSet<u64> = self_updated_fragments
                            .iter()
                            .map(|fragment| fragment.id)
                            .collect();
                        for group in groups {
                            if !rewritten.contains(&group.fragment_id) {
                                continue;
                            }
                            let overlaps_rewritten_field = group.overlays.iter().any(|overlay| {
                                overlay.data_file.fields.iter().any(|&field| {
                                    field >= 0 && self_fields_modified.contains(&(field as u32))
                                })
                            });
                            // Old writers did not supply offsets. A staged
                            // stamp cannot be merged with a newer overlay's
                            // stamp without knowing which rows were rewritten.
                            let loses_overlay_stamp = self
                                .initial_fragments
                                .get(&group.fragment_id)
                                .is_some_and(|(read, _)| read.row_id_meta.is_some())
                                && !self_removed_fragment_ids.contains(&group.fragment_id)
                                && updated_fragment_offsets
                                    .as_ref()
                                    .and_then(|offsets| offsets.0.get(&group.fragment_id))
                                    .is_none_or(|offsets| offsets.is_empty())
                                && overlay_group_has_rows(group);
                            if overlaps_rewritten_field || loses_overlay_stamp {
                                return Err(
                                    self.retryable_conflict_err(other_transaction, other_version)
                                );
                            }
                        }
                        return Ok(());
                    }

                    // A row-moving or delete-only update (RewriteRows or None)
                    // chooses its rows by reading values at its read version,
                    // and an overlay covering one of those rows may have
                    // changed the value the operation matched on (and a moved
                    // row also drops its overlay value). Retry so the operation
                    // is re-evaluated against the overlaid values; an overlay
                    // that only covers kept rows is compatible.
                    //
                    // `affected_rows` holds the physical offsets (per fragment)
                    // this update removes or moves, the same space as the
                    // overlay's coverage. Without per-fragment offsets (a
                    // whole-fragment removal, a full-fragment selection, or a
                    // commit that did not supply them) we cannot be precise, so
                    // we fall back to a fragment-granular conflict.
                    for group in groups {
                        if !self.modified_fragment_ids.contains(&group.fragment_id) {
                            continue;
                        }
                        // Mode-less raw operations can also replace retained
                        // data. Do not treat those post-images as mask-only
                        // writes whose version metadata can be carried forward.
                        if self_update_mode.is_none()
                            && !self_removed_fragment_ids.contains(&group.fragment_id)
                            && let Some((read, _)) = self.initial_fragments.get(&group.fragment_id)
                            && read.row_id_meta.is_some()
                            && self_updated_fragments
                                .iter()
                                .find(|f| f.id == group.fragment_id)
                                .is_some_and(|staged| !is_deletion_only_post_image(staged, read))
                            && overlay_group_has_rows(group)
                        {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                        let removed_or_moved = self
                            .affected_rows
                            .and_then(|rows| rows.get_fragment_bitmap(group.fragment_id as u32));
                        let misses_overlay = !self_removed_fragment_ids
                            .contains(&group.fragment_id)
                            && removed_or_moved.is_some_and(|rows| {
                                rows.is_disjoint(&overlay_group_coverage(group))
                            });
                        if !misses_overlay {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                    }
                    Ok(())
                }
                Operation::Append { .. } => {
                    // If current transaction has primary key conflict detection,
                    // we can't safely commit against an Append because we don't
                    // know if the appended rows conflict with inserted rows.
                    if self_inserted_rows_filter.is_some() {
                        return Err(self.retryable_conflict_err(other_transaction, other_version));
                    }
                    Ok(())
                }
                Operation::Rewrite { groups, .. } => {
                    if groups
                        .iter()
                        .flat_map(|f| f.old_fragments.iter().map(|f| f.id))
                        .any(|id| self.modified_fragment_ids.contains(&id))
                    {
                        Err(self.retryable_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::DataReplacement { replacements, .. } => {
                    if replacements
                        .iter()
                        .map(|r| r.0)
                        .any(|id| self.modified_fragment_ids.contains(&id))
                    {
                        Err(self.retryable_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::Update {
                    updated_fragments,
                    removed_fragment_ids,
                    ..
                }
                | Operation::Delete {
                    updated_fragments,
                    deleted_fragment_ids: removed_fragment_ids,
                    ..
                } => self.check_named_row_changes(
                    updated_fragments,
                    removed_fragment_ids,
                    other_transaction,
                    other_version,
                ),
                Operation::Merge { .. } => {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                }
                Operation::Overwrite { .. } | Operation::Restore { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
                Operation::UpdateMemWalState {
                    compacted_sstables: other_compacted_sstables,
                    ..
                } => self.check_compacted_sstables_conflict(
                    other_compacted_sstables,
                    self_compacted_sstables,
                    other_transaction,
                    other_version,
                ),
                // An unrecognized operation may touch anything: assume it conflicts.
                Operation::Unknown { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    fn check_overwrite_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            Operation::Overwrite { .. } => {
                if self
                    .transaction
                    .operation
                    .upsert_key_conflict(&other_transaction.operation)
                {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                } else {
                    // Concurrent overwrites are retryable so user can decide
                    // if their overwrite should still proceed
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                }
            }
            Operation::UpdateConfig { .. } => {
                if self
                    .transaction
                    .operation
                    .upsert_key_conflict(&other_transaction.operation)
                {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                } else {
                    Ok(())
                }
            }
            Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            Operation::Append { .. }
            | Operation::Clone { .. }
            | Operation::Delete { .. }
            | Operation::CreateIndex { .. }
            | Operation::Rewrite { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. }
            | Operation::Merge { .. }
            | Operation::Restore { .. }
            | Operation::ReserveFragments { .. }
            | Operation::Update { .. }
            | Operation::Project { .. }
            | Operation::UpdateBases { .. } => Ok(()),
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_append_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        let Operation::Append { fragments } = &self.transaction.operation else {
            return Err(wrong_operation_err(&self.transaction.operation));
        };
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            // Append is not compatible with any operation that completely
            // overwrites the schema.
            Operation::Overwrite { .. }
            | Operation::Restore { .. }
            | Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            Operation::Merge { schema, .. } => {
                // Casts and dropped-and-readded columns replace field ids. Files
                // staged with the old ids would silently read back as null.
                // Negative ids are tombstones or internal fields outside the schema.
                if fragments
                    .iter()
                    .flat_map(|fragment| &fragment.files)
                    .flat_map(|file| file.fields.iter())
                    .any(|field| *field >= 0 && schema.field_by_id(*field).is_none())
                {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                } else {
                    Ok(())
                }
            }
            Operation::Append { .. }
            | Operation::Rewrite { .. }
            | Operation::CreateIndex { .. }
            | Operation::Delete { .. }
            | Operation::Update { .. }
            | Operation::ReserveFragments { .. }
            | Operation::Project { .. }
            | Operation::UpdateBases { .. }
            | Operation::UpdateConfig { .. }
            | Operation::Clone { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. } => Ok(()),
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_data_replacement_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        if let Operation::DataReplacement { replacements, .. } = &self.transaction.operation {
            match &other_transaction.operation {
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                Operation::Append { .. }
                | Operation::Clone { .. }
                | Operation::UpdateConfig { .. }
                | Operation::ReserveFragments { .. }
                // Both a column replacement and an overlay preserve physical row
                // addresses; the overlay is newer and wins its covered cells.
                | Operation::DataOverlay { .. }
                | Operation::UpdateBases { .. } => Ok(()),
                Operation::Project { schema, .. } => {
                    // A project operation can drop fields.  If the project
                    // dropped a field this operation was replacing then
                    // we have a conflict.
                    for replacement in replacements {
                        for field in replacement.1.fields.iter() {
                            if *field >= 0 && schema.field_by_id(*field).is_none() {
                                return Err(self.data_replacement_field_removed_err(
                                    *field,
                                    replacement.0,
                                    other_transaction,
                                    other_version,
                                ));
                            }
                        }
                    }
                    Ok(())
                }
                Operation::Merge { .. } => {
                    // Merge rewrites the whole fragment list; always conflict
                    // (symmetric with check_merge_txn).
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                }
                Operation::Delete {
                    deleted_fragment_ids,
                    ..
                } => {
                    // A delete only tombstones rows (deletion vector); our positional
                    // file stays aligned and the rebase preserves the deletion vector.
                    // Conflict only if our target fragment was removed outright.
                    for replacement in replacements {
                        if deleted_fragment_ids.contains(&replacement.0) {
                            return Err(self.data_replacement_target_removed_err(
                                replacement.0,
                                other_transaction,
                                other_version,
                            ));
                        }
                    }
                    Ok(())
                }
                Operation::Update {
                    removed_fragment_ids,
                    updated_fragments,
                    new_fragments,
                    fields_modified,
                    update_mode,
                    ..
                } => {
                    for replacement in replacements {
                        if removed_fragment_ids.contains(&replacement.0) {
                            return Err(self.data_replacement_target_removed_err(
                                replacement.0,
                                other_transaction,
                                other_version,
                            ));
                        }
                        if !updated_fragments.iter().any(|f| f.id == replacement.0) {
                            continue;
                        }
                        // A row-rewriting update moves the matched rows out to
                        // new_fragments our positional file does not cover; a horizontal
                        // update may rewrite one of our fields in place. Either makes the
                        // file stale. (RewriteColumns new_fragments are unrelated inserts,
                        // not moved rows, so they stay aligned.)
                        let moved_rows = !new_fragments.is_empty()
                            && matches!(update_mode, Some(UpdateMode::RewriteRows) | None);
                        let field_rewritten = replacement
                            .1
                            .fields
                            .iter()
                            .any(|f| *f >= 0 && fields_modified.contains(&(*f as u32)));
                        if moved_rows || field_rewritten {
                            return Err(
                                self.retryable_conflict_err(other_transaction, other_version)
                            );
                        }
                    }
                    Ok(())
                }
                Operation::CreateIndex { new_indices, .. } => {
                    // A data replacement only conflicts if it is updating a field the
                    // index depends on -- whether keyed on or merely carried (see
                    // `IndexMetadata::dependency_fields`).
                    //
                    // TODO: We could potentially just drop the fragments being replaced from
                    // the index's fragment bitmap, which would lead to fewer conflicts.  However
                    // this would introduce fragment bitmaps with holes which may not be well tested
                    // yet.  For now, we don't allow this case.
                    //
                    // Values that only moved still match what the index was
                    // built from, so those never conflict.
                    if self.only_moves_values() {
                        return Ok(());
                    }
                    let newly_depended_fields = new_indices
                        .iter()
                        .flat_map(|idx| idx.dependency_fields().into_owned())
                        .collect::<HashSet<_>>();
                    for replacement in replacements {
                        for field in replacement.1.fields.iter() {
                            if newly_depended_fields.contains(field) {
                                return Err(
                                    self.retryable_conflict_err(other_transaction, other_version)
                                );
                            }
                        }
                    }
                    Ok(())
                }
                Operation::Rewrite { groups, .. } => {
                    // These conflict if the rewrite touches any of the fragments being replaced.
                    for replacement in replacements {
                        for group in groups {
                            for old_fragment in &group.old_fragments {
                                if replacement.0 == old_fragment.id {
                                    return Err(self
                                        .retryable_conflict_err(other_transaction, other_version));
                                }
                            }
                        }
                    }

                    Ok(())
                }
                Operation::DataReplacement {
                    replacements: other_replacements,
                    ..
                } => {
                    // These conflict if there is overlap in fragment id && fields.
                    for replacement in replacements {
                        for other_replacement in other_replacements {
                            if replacement.0 != other_replacement.0 {
                                continue;
                            }

                            for field in replacement.1.fields.iter() {
                                if other_replacement.1.fields.contains(field) {
                                    return Err(self
                                        .retryable_conflict_err(other_transaction, other_version));
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Operation::Overwrite { .. }
                | Operation::Restore { .. }
                | Operation::UpdateMemWalState { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
                // An unrecognized operation may touch anything: assume it conflicts.
                Operation::Unknown { .. } => Err(self.incompatible_conflict_err(other_transaction, other_version)),
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    /// Conflict checks for our DataOverlay transaction against a concurrent one.
    ///
    /// Overlays are intentionally permissive (see the Data Overlay Files spec):
    /// they stack with other overlays and tolerate appends, index builds, data
    /// replacement, deletes, and in-place column rewrites (Update with
    /// `RewriteColumns`), because overlay coverage is addressed by physical offset
    /// and the version gate keeps indexes correct. A concurrent operation
    /// conflicts when it takes precedence over the overlay for cells the overlay
    /// covers, dropping the overlay's values: retryably when it rewrites the
    /// physical layout of one of our fragments (Rewrite, Merge), drops a field
    /// we overlay (Project), or re-creates the covered rows from the pre-overlay
    /// base (a row-moving Update — checked row-by-row in `finish_data_overlay`),
    /// or removes an overlaid fragment outright (a Delete / Update that drops the
    /// fragment); and incompatibly for whole-dataset replacements (Overwrite /
    /// Restore) and MemWAL state updates (UpdateMemWalState), which do not rebase
    /// against data operations.
    fn check_data_overlay_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            Operation::Append { .. }
            | Operation::CreateIndex { .. }
            | Operation::ReserveFragments { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateBases { .. }
            | Operation::Clone { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. } => Ok(()),
            // A concurrent Project that dropped a field we overlay discards our
            // values for it. Project only prunes the overlays already committed,
            // so ours would otherwise land covering a field that no longer exists.
            Operation::Project { schema, .. } => {
                let Operation::DataOverlay { groups } = &self.transaction.operation else {
                    return Err(wrong_operation_err(&self.transaction.operation));
                };
                let remaining_field_ids = schema
                    .fields_pre_order()
                    .map(|f| f.id)
                    .collect::<HashSet<_>>();
                let drops_our_field = groups
                    .iter()
                    .flat_map(|g| g.overlays.iter())
                    .flat_map(|o| o.data_file.fields.iter())
                    .any(|id| !remaining_field_ids.contains(id));
                if drops_our_field {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                } else {
                    Ok(())
                }
            }
            // A concurrent Delete only tombstones rows via a deletion vector,
            // which preserves physical offsets; the overlay value for a deleted
            // offset is simply inert. Conflict only if the whole overlaid
            // fragment was removed, orphaning the overlay.
            Operation::Delete {
                deleted_fragment_ids,
                ..
            } => {
                if deleted_fragment_ids
                    .iter()
                    .any(|id| self.modified_fragment_ids.contains(id))
                {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                } else {
                    Ok(())
                }
            }
            // A concurrent Update that removed an overlaid fragment orphans the
            // overlay outright — conflict. A row-moving update (RewriteRows)
            // deletes the rows it touches and re-creates them in new fragments;
            // the update took precedence and the re-created rows were computed
            // from the pre-overlay base, so the overlay's values for those cells
            // are lost. That is a per-row problem, not an offset one: only the
            // moved rows are affected. Comparing the moved rows against the
            // overlay's coverage needs the update's deletion vectors, so we mark
            // the fragment here and verify row-by-row in `finish_data_overlay`.
            // An in-place column rewrite (RewriteColumns) preserves rows and just
            // tombstones the overlaid fields at build time, so it never conflicts.
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                update_mode,
                ..
            } => {
                let removed_ours = removed_fragment_ids
                    .iter()
                    .any(|id| self.modified_fragment_ids.contains(id));
                if removed_ours {
                    return Err(self.retryable_conflict_err(other_transaction, other_version));
                }
                let moves_rows = !new_fragments.is_empty()
                    && matches!(update_mode, Some(UpdateMode::RewriteRows) | None);
                if moves_rows {
                    for updated in updated_fragments {
                        if let Some((_, needs_row_check)) =
                            self.initial_fragments.get_mut(&updated.id)
                        {
                            *needs_row_check = true;
                        }
                    }
                }
                Ok(())
            }
            Operation::Rewrite { groups, .. } => {
                // A rewrite (compaction / fold) of a fragment we are overlaying
                // changes its physical row addresses, so our offsets would be
                // invalid. Conflict only if it touches one of our fragments.
                let touches_our_fragment = groups
                    .iter()
                    .flat_map(|g| g.old_fragments.iter())
                    .any(|f| self.modified_fragment_ids.contains(&f.id));
                if touches_our_fragment {
                    Err(self.retryable_conflict_err(other_transaction, other_version))
                } else {
                    Ok(())
                }
            }
            Operation::Merge { .. } => {
                // Merge rewrites the whole fragment list; always conflict.
                Err(self.retryable_conflict_err(other_transaction, other_version))
            }
            // Overwrite/Restore replace the dataset; UpdateMemWalState does not
            // rebase against data operations (mirroring check_update_mem_wal_state_txn,
            // which likewise treats a concurrent DataOverlay as incompatible).
            Operation::Overwrite { .. }
            | Operation::Restore { .. }
            | Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_merge_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            // See the MemWAL exception in check_create_index_txn.
            // A merge that removes a field a concurrently created index
            // depends on (such as an `alter_columns` cast minting a new field
            // id) would otherwise drop that index during manifest build,
            // bypassing the cast-on-indexed-column guard. One that retypes the
            // field in place would leave the index describing the old type.
            // So would a cast of a field nested in it, such as the item of an
            // indexed list: the list keeps its id and logical type, so the
            // fields nested in it are checked as well.
            Operation::CreateIndex { new_indices, .. } => {
                let Operation::Merge { schema, .. } = &self.transaction.operation else {
                    return Err(wrong_operation_err(&self.transaction.operation));
                };
                if new_indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME) {
                    return Err(self.retryable_conflict_err(other_transaction, other_version));
                }
                if let Some(read_schema) = self.read_schema.as_ref() {
                    let field_invalidated = |field_id: i32| {
                        if field_id < 0 {
                            return false;
                        }
                        match read_schema.field_by_id(field_id) {
                            Some(before) => removed_or_retyped(before, schema),
                            None => schema.field_by_id(field_id).is_none(),
                        }
                    };
                    if new_indices.iter().any(|index| {
                        !is_system_index(index)
                            && index
                                .dependency_fields()
                                .iter()
                                .copied()
                                .any(field_invalidated)
                    }) {
                        return Err(self.retryable_conflict_err(other_transaction, other_version));
                    }
                }
                Ok(())
            }
            Operation::ReserveFragments { .. }
            | Operation::Clone { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateBases { .. } => Ok(()),

            Operation::Update { .. }
            | Operation::Append { .. }
            | Operation::Delete { .. }
            | Operation::Rewrite { .. }
            | Operation::Merge { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. } => {
                Err(self.retryable_conflict_err(other_transaction, other_version))
            }
            Operation::Overwrite { .. }
            | Operation::Restore { .. }
            | Operation::Project { .. }
            | Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_restore_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            Operation::Append { .. }
            | Operation::Delete { .. }
            | Operation::Overwrite { .. }
            | Operation::CreateIndex { .. }
            | Operation::Rewrite { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. }
            | Operation::Merge { .. }
            | Operation::Restore { .. }
            | Operation::ReserveFragments { .. }
            | Operation::UpdateBases { .. }
            | Operation::Update { .. }
            | Operation::Project { .. }
            | Operation::Clone { .. }
            | Operation::UpdateConfig { .. } => Ok(()),
            Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_reserve_fragments_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            Operation::Overwrite { .. } | Operation::Restore { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            Operation::Append { .. }
            | Operation::Delete { .. }
            | Operation::CreateIndex { .. }
            | Operation::Rewrite { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. }
            | Operation::Merge { .. }
            | Operation::ReserveFragments { .. }
            | Operation::Update { .. }
            | Operation::Project { .. }
            | Operation::Clone { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateMemWalState { .. }
            | Operation::UpdateBases { .. } => Ok(()),
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_project_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        match &other_transaction.operation {
            // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
            Operation::CompositeOperation(_) => {
                self.check_action_txn(other_transaction, other_version)
            }
            // Project is compatible with anything that doesn't change the schema
            Operation::Append { .. }
            | Operation::Update { .. }
            | Operation::Delete { .. }
            | Operation::UpdateConfig { .. }
            | Operation::CreateIndex { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. }
            | Operation::Rewrite { .. }
            | Operation::Clone { .. }
            | Operation::ReserveFragments { .. }
            | Operation::UpdateBases { .. } => Ok(()),
            Operation::Merge { .. } | Operation::Project { .. } => {
                // Need to recompute the schema
                Err(self.retryable_conflict_err(other_transaction, other_version))
            }
            Operation::Overwrite { .. }
            | Operation::Restore { .. }
            | Operation::UpdateMemWalState { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
            // An unrecognized operation may touch anything: assume it conflicts.
            Operation::Unknown { .. } => {
                Err(self.incompatible_conflict_err(other_transaction, other_version))
            }
        }
    }

    fn check_update_config_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        if let Operation::UpdateConfig {
            schema_metadata_updates,
            field_metadata_updates,
            ..
        } = &self.transaction.operation
        {
            match &other_transaction.operation {
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                Operation::Overwrite { .. } => {
                    // Updates to schema metadata or field metadata conflict with any kind
                    // of overwrite.
                    if schema_metadata_updates.is_some()
                        || !field_metadata_updates.is_empty()
                        || self
                            .transaction
                            .operation
                            .upsert_key_conflict(&other_transaction.operation)
                    {
                        Err(self.incompatible_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::UpdateConfig { .. } => {
                    if self
                        .transaction
                        .operation
                        .upsert_key_conflict(&other_transaction.operation)
                        || self
                            .transaction
                            .operation
                            .modifies_same_metadata(&other_transaction.operation)
                    {
                        Err(self.incompatible_conflict_err(other_transaction, other_version))
                    } else {
                        Ok(())
                    }
                }
                Operation::Append { .. }
                | Operation::Clone { .. }
                | Operation::Delete { .. }
                | Operation::CreateIndex { .. }
                | Operation::Rewrite { .. }
                | Operation::DataReplacement { .. }
                | Operation::DataOverlay { .. }
                | Operation::Merge { .. }
                | Operation::Restore { .. }
                | Operation::ReserveFragments { .. }
                | Operation::Update { .. }
                | Operation::Project { .. }
                | Operation::UpdateMemWalState { .. }
                | Operation::UpdateBases { .. } => Ok(()),
                // An unrecognized operation may touch anything: assume it conflicts.
                Operation::Unknown { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    fn check_update_mem_wal_state_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        // Activation rebases like any other MemWAL state update; its preconditions
        // are re-checked against the rebased index list when the commit applies.
        if let Operation::UpdateMemWalState {
            compacted_sstables: self_compacted_sstables,
            ..
        } = &self.transaction.operation
        {
            match &other_transaction.operation {
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                Operation::UpdateMemWalState {
                    compacted_sstables: other_compacted_sstables,
                    ..
                } => {
                    // Two UpdateMemWalState transactions conflict if they're updating
                    // the same shard's compacted SSTable
                    self.check_compacted_sstables_conflict(
                        other_compacted_sstables,
                        self_compacted_sstables,
                        other_transaction,
                        other_version,
                    )
                }
                Operation::Update {
                    compacted_sstables: other_compacted_sstables,
                    ..
                } => {
                    // Update transactions with compacted_sstables can conflict
                    self.check_compacted_sstables_conflict(
                        other_compacted_sstables,
                        self_compacted_sstables,
                        other_transaction,
                        other_version,
                    )
                }
                Operation::CreateIndex { new_indices, .. } => {
                    // Check if CreateIndex has a MemWalIndex with compacted_sstables
                    if let Some(mem_wal_idx) = new_indices
                        .iter()
                        .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
                    {
                        let details = load_mem_wal_index_details(mem_wal_idx.clone())?;
                        self.check_compacted_sstables_conflict(
                            &details.compacted_sstables,
                            self_compacted_sstables,
                            other_transaction,
                            other_version,
                        )
                    } else {
                        Ok(())
                    }
                }
                Operation::UpdateConfig { .. }
                | Operation::Rewrite { .. }
                | Operation::ReserveFragments { .. }
                | Operation::UpdateBases { .. } => Ok(()),
                Operation::Append { .. }
                | Operation::Overwrite { .. }
                | Operation::Delete { .. }
                | Operation::DataReplacement { .. }
                | Operation::DataOverlay { .. }
                | Operation::Merge { .. }
                | Operation::Restore { .. }
                | Operation::Clone { .. }
                | Operation::Project { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
                // An unrecognized operation may touch anything: assume it conflicts.
                Operation::Unknown { .. } => {
                    Err(self.incompatible_conflict_err(other_transaction, other_version))
                }
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    fn check_add_bases_txn(
        &mut self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        if let Operation::UpdateBases { new_bases } = &self.transaction.operation {
            match &other_transaction.operation {
                Operation::UpdateBases {
                    new_bases: committed_bases,
                } => {
                    // Check if any of the bases being added conflict with committed bases
                    for new_base in new_bases {
                        for committed_base in committed_bases {
                            // Check for ID conflicts (if both have non-zero IDs)
                            if new_base.id != 0
                                && committed_base.id != 0
                                && new_base.id == committed_base.id
                            {
                                return Err(self
                                    .incompatible_conflict_err(other_transaction, other_version));
                            }
                            // Check for name conflicts
                            if new_base.name == committed_base.name && new_base.name.is_some() {
                                return Err(self
                                    .incompatible_conflict_err(other_transaction, other_version));
                            }
                            // Check for path conflicts
                            if new_base.path == committed_base.path {
                                return Err(self
                                    .incompatible_conflict_err(other_transaction, other_version));
                            }
                        }
                    }
                    Ok(())
                }
                // Checked alone, a mixed named/action pair fails closed; see check_action_txn.
                Operation::CompositeOperation(_) => {
                    self.check_action_txn(other_transaction, other_version)
                }
                // UpdateBases doesn't conflict with data operations
                Operation::Append { .. }
                | Operation::Delete { .. }
                | Operation::Overwrite { .. }
                | Operation::CreateIndex { .. }
                | Operation::Rewrite { .. }
                | Operation::DataReplacement { .. }
                | Operation::DataOverlay { .. }
                | Operation::Merge { .. }
                | Operation::Restore { .. }
                | Operation::ReserveFragments { .. }
                | Operation::Update { .. }
                | Operation::Project { .. }
                | Operation::Clone { .. }
                | Operation::UpdateConfig { .. }
                | Operation::UpdateMemWalState { .. }
                | Operation::Unknown { .. } => Ok(()),
            }
        } else {
            Err(wrong_operation_err(&self.transaction.operation))
        }
    }

    fn check_compacted_sstables_conflict(
        &self,
        committed: &[CompactedSsTable],
        to_commit: &[CompactedSsTable],
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Result<()> {
        // Check if any shard has conflicting updates
        for committed_mg in committed {
            for to_commit_mg in to_commit {
                if committed_mg.shard_id == to_commit_mg.shard_id {
                    // Same shard being updated
                    // If committed >= to_commit, the SSTable is already compacted
                    // or superseded, so abort without retry.
                    // If committed < to_commit, can retry with new state
                    if committed_mg.generation >= to_commit_mg.generation {
                        return Err(
                            self.incompatible_conflict_err(other_transaction, other_version)
                        );
                    } else {
                        return Err(self.retryable_conflict_err(other_transaction, other_version));
                    }
                }
            }
        }
        Ok(())
    }

    /// Withdraw, from the index coverage this transaction adds or widens,
    /// whatever the commits since it read invalidated: a column rewritten
    /// under it, rows moved somewhere rewritten since, an overlay a
    /// compaction folded in. A no-op unless history was recorded (see
    /// [`Self::needs_committed_history`]). See
    /// [`lance_table::transaction::coverage_repair`].
    pub(super) fn repair_index_coverage(&mut self) {
        let Some(history) = &self.coverage_repair.history else {
            return;
        };
        let moved_to = |fragment| self.moved_to(fragment);
        let since = CommittedSince {
            history,
            moved_to: &moved_to,
        };
        let withdrawals: Vec<(uuid::Uuid, Vec<u64>)> =
            new_coverage(&self.transaction, &self.coverage_repair.widened_segments)
                .into_iter()
                .map(|coverage| (coverage.segment, stale_coverage(&since, &coverage)))
                .filter(|(_, stale)| !stale.is_empty())
                .collect();
        for (segment, stale) in withdrawals {
            match &mut self.transaction.operation {
                Operation::CompositeOperation(composite_operation) => {
                    for fragment in stale {
                        composite_operation.withdraw_index_coverage(segment, fragment);
                    }
                }
                Operation::CreateIndex { new_indices, .. } => {
                    if let Some(bitmap) = new_indices
                        .iter_mut()
                        .find(|index| index.uuid == segment)
                        .and_then(|index| index.fragment_bitmap.as_mut())
                    {
                        for fragment in stale {
                            if let Ok(fragment) = u32::try_from(fragment) {
                                bitmap.remove(fragment);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Whether index details describe an NGram index, whose segments cannot
/// reach rows through the fragment reuse history.
pub(super) fn is_ngram(details: Option<&Arc<prost_types::Any>>) -> bool {
    details.and_then(|details| IndexDetailsType::backing_type(details))
        == Some(IndexDetailsType::NGram)
}

/// Whether `transaction` adds or widens index coverage over committed
/// fragments, so its coverage may need repair against what committed since.
pub fn adds_index_coverage(transaction: &Transaction) -> bool {
    new_coverage(transaction, &HashMap::new())
        .iter()
        .any(|coverage| !coverage.fragments.is_empty())
}

/// Every index segment `transaction` adds or widens over committed fragments,
/// where `widened_segments` are the segments it widens as the latest manifest
/// records them. System indices cover no rows a commit could rewrite.
fn new_coverage(
    transaction: &Transaction,
    widened_segments: &HashMap<uuid::Uuid, WidenedSegment>,
) -> Vec<NewCoverage> {
    let committed_fields = |fields: &[ActionFieldRef], covering: &[ActionFieldRef]| {
        fields
            .iter()
            .chain(covering)
            .filter_map(|field| field.committed())
            .filter(|field| *field >= 0)
            .collect::<Vec<i32>>()
    };
    let committed_fragments = |fragments: &[ActionRef]| {
        fragments
            .iter()
            .filter_map(|fragment| fragment.committed())
            .collect::<Vec<u64>>()
    };
    match &transaction.operation {
        Operation::CreateIndex { new_indices, .. } => new_indices
            .iter()
            .filter(|index| !is_system_index(index))
            .filter_map(|index| {
                Some(NewCoverage {
                    segment: index.uuid,
                    fields: index.dependency_fields().into_owned(),
                    fragments: index
                        .fragment_bitmap
                        .as_ref()?
                        .iter()
                        .map(u64::from)
                        .collect(),
                    built_at: index.dataset_version,
                    cannot_follow_moves: is_ngram(index.index_details.as_ref()),
                })
            })
            .collect(),
        Operation::CompositeOperation(composite_operation) => composite_operation
            .iter_actions()
            .filter_map(|action| match action {
                Action::AddIndexSegment(segment) => {
                    let parts = segment.parts();
                    Some(NewCoverage {
                        segment: parts.uuid,
                        fields: committed_fields(&parts.fields, &parts.covering_fields),
                        fragments: committed_fragments(parts.covered_fragments.as_deref()?),
                        built_at: transaction.read_version,
                        cannot_follow_moves: is_ngram(parts.index_details.as_ref()),
                    })
                }
                Action::AdjustIndexCoverage(adjust) => {
                    let parts = adjust.parts();
                    let widened = widened_segments
                        .get(&parts.uuid)
                        .copied()
                        .unwrap_or(WidenedSegment::UNKNOWN);
                    Some(NewCoverage {
                        segment: parts.uuid,
                        fields: committed_fields(&parts.fields, &parts.covering_fields),
                        fragments: committed_fragments(&parts.add_fragments),
                        built_at: widened.built_at,
                        cannot_follow_moves: widened.cannot_follow_moves,
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Whether `field`, or a field nested in it, is missing from `schema` or has
/// another logical type there.
///
/// Fields are matched by id, so a child added under `field`, a rename and a
/// nullability change do not count: an index on `field` still fits those.
fn removed_or_retyped(
    field: &lance_core::datatypes::Field,
    schema: &lance_core::datatypes::Schema,
) -> bool {
    schema
        .field_by_id(field.id)
        .is_none_or(|now| now.logical_type != field.logical_type)
        || field
            .children
            .iter()
            .any(|child| removed_or_retyped(child, schema))
}
