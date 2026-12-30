// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The single interpreter of `__action` for the plan-path write nodes.
//!
//! The merge plan joins source and target and tags each joined row with an
//! [`Action`]. [`MergeLedger`] turns those tags into the rows a write node must
//! write, and keeps the bookkeeping every node needs: duplicate detection under
//! [`SourceDedupeBehavior`], the rows to delete, the row ids carried by updated
//! rows, the keys of inserted rows and the row counts, which go to the node's
//! metrics as rows are applied. It performs no I/O, so a write node only decides
//! what to do with the rows the ledger selects.
//!
//! ```text
//! joined batch ──► ControlColumns ──► MergeLedger::apply ──► RowSelection
//!                                          │                 (updates, inserts)
//!                                          ▼
//!                                 MergeLedger::finish ──► LedgerOutcome
//!                                                         (deletions, key filter,
//!                                                          captured row ids)
//! ```

use std::sync::{Arc, Mutex, MutexGuard};

use arrow_array::{
    Array, RecordBatch, UInt8Array, UInt64Array,
    cast::AsArray,
    types::{UInt8Type, UInt64Type},
};
use arrow_schema::Schema;
use datafusion::common::{DataFusionError, Result as DFResult};
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID};
use lance_table::format::RowDatasetVersionSequence;
use roaring::RoaringTreemap;

use super::MergeInsertMetrics;
use crate::dataset::utils::CapturedRowIds;
use crate::dataset::write::merge_insert::assign_action::Action;
use crate::dataset::write::merge_insert::inserted_rows::{
    KeyExistenceFilterBuilder, extract_key_value_from_batch,
};
use crate::dataset::write::merge_insert::{
    InsertedKeyTracker, MERGE_ACTION_COLUMN, SourceDedupeBehavior, create_duplicate_row_error,
    create_matched_row_error,
};

/// Finds a control column, naming the write node's `input` if it is missing.
pub(super) fn control_column_index(schema: &Schema, name: &str, input: &str) -> DFResult<usize> {
    schema
        .column_with_name(name)
        .map(|(idx, _)| idx)
        .ok_or_else(|| {
            DataFusionError::Internal(format!("Expected {name} column in {input} input"))
        })
}

fn downcast_u64<'a>(batch: &'a RecordBatch, idx: usize, name: &str) -> DFResult<&'a UInt64Array> {
    batch
        .column(idx)
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| DataFusionError::Internal(format!("Expected UInt64Array for {name} column")))
}

/// Positions of the control columns in a write node's input schema, resolved
/// once per stream and applied to every batch with [`Self::view`].
#[derive(Debug, Clone, Copy)]
pub(super) struct ControlColumnIndices {
    action: usize,
    row_addr: usize,
    /// `None` for inputs whose node never reads row ids (delete-only).
    row_id: Option<usize>,
    /// `None` for inputs that do not carry created-at versions.
    created_at: Option<usize>,
}

impl ControlColumnIndices {
    /// Locates `_rowaddr`, `_rowid`, `__action` and, if present,
    /// `_row_created_at_version`. `input` names the node's input in the error
    /// for a missing column.
    pub fn locate(schema: &Schema, input: &str) -> DFResult<Self> {
        let row_addr = control_column_index(schema, ROW_ADDR, input)?;
        let row_id = control_column_index(schema, ROW_ID, input)?;
        let action = control_column_index(schema, MERGE_ACTION_COLUMN, input)?;
        Ok(Self {
            action,
            row_addr,
            row_id: Some(row_id),
            created_at: schema
                .column_with_name(ROW_CREATED_AT_VERSION)
                .map(|(idx, _)| idx),
        })
    }

    /// Locates `_rowaddr` and `__action` only, for nodes that never read row ids.
    pub fn locate_without_row_id(schema: &Schema, input: &str) -> DFResult<Self> {
        let row_addr = control_column_index(schema, ROW_ADDR, input)?;
        let action = control_column_index(schema, MERGE_ACTION_COLUMN, input)?;
        Ok(Self {
            action,
            row_addr,
            row_id: None,
            created_at: None,
        })
    }

    pub fn has_created_at(&self) -> bool {
        self.created_at.is_some()
    }

    pub fn action(&self) -> usize {
        self.action
    }

    pub fn row_addr(&self) -> usize {
        self.row_addr
    }

    pub fn row_id(&self) -> Option<usize> {
        self.row_id
    }

    /// Downcasts the control columns of one batch of this input.
    pub fn view<'a>(&self, batch: &'a RecordBatch) -> DFResult<ControlColumns<'a>> {
        let row_addr = downcast_u64(batch, self.row_addr, ROW_ADDR)?;
        let row_id = self
            .row_id
            .map(|idx| downcast_u64(batch, idx, ROW_ID))
            .transpose()?;
        let action = batch
            .column(self.action)
            .as_primitive_opt::<UInt8Type>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "Expected UInt8Array for {MERGE_ACTION_COLUMN} column"
                ))
            })?;
        let created_at = self
            .created_at
            .map(|idx| downcast_u64(batch, idx, ROW_CREATED_AT_VERSION))
            .transpose()?;
        Ok(ControlColumns {
            batch,
            action,
            row_addr,
            row_id,
            created_at,
        })
    }
}

/// Typed view of the control columns of one joined batch.
///
/// The batch itself is kept for the join key columns, which the ledger reads
/// by name to detect duplicate inserts, build the inserted-key filter and
/// format error messages.
pub(super) struct ControlColumns<'a> {
    batch: &'a RecordBatch,
    action: &'a UInt8Array,
    /// Target row address; NULL for source rows without a match.
    row_addr: &'a UInt64Array,
    row_id: Option<&'a UInt64Array>,
    created_at: Option<&'a UInt64Array>,
}

impl ControlColumns<'_> {
    fn action(&self, row_idx: usize) -> DFResult<Action> {
        let code = self.action.value(row_idx);
        Action::try_from(code)
            .map_err(|e| DataFusionError::Internal(format!("Invalid action code {code}: {e}")))
    }

    fn row_ids(&self) -> DFResult<&UInt64Array> {
        self.row_id.ok_or_else(|| {
            DataFusionError::Internal(format!(
                "Expected {ROW_ID} column in merge insert input to track matched rows"
            ))
        })
    }

    fn created_at_versions(&self) -> DFResult<&UInt64Array> {
        self.created_at.ok_or_else(|| {
            DataFusionError::Internal(format!(
                "Expected {ROW_CREATED_AT_VERSION} column in merge insert input to carry lineage"
            ))
        })
    }
}

/// Rows of one batch a write node must write, as ascending batch indices.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct RowSelection {
    /// Rows that replace a matched target row.
    pub updates: Vec<u32>,
    /// Source rows without a match that become new target rows.
    pub inserts: Vec<u32>,
}

impl RowSelection {
    /// All selected rows in batch order, for writers that keep updates and
    /// inserts together.
    pub fn into_row_order(self) -> Vec<u32> {
        let Self { updates, inserts } = self;
        if inserts.is_empty() {
            return updates;
        }
        if updates.is_empty() {
            return inserts;
        }
        let mut rows = Vec::with_capacity(updates.len() + inserts.len());
        let (mut updates, mut inserts) = (updates.into_iter().peekable(), inserts.into_iter());
        for insert in inserts.by_ref() {
            while let Some(update) = updates.next_if(|update| *update < insert) {
                rows.push(update);
            }
            rows.push(insert);
        }
        rows.extend(updates);
        rows
    }
}

/// What the ledger collected once every batch has been applied.
pub(super) struct LedgerOutcome {
    /// Addresses of target rows to delete: those removed by a delete action
    /// and those replaced by an update. Empty for column patches, which keep
    /// the matched rows in place.
    pub removed_row_addrs: RoaringTreemap,
    /// Keys of inserted rows; `Some` only if requested with
    /// [`MergeLedger::with_inserted_rows_filter`].
    pub inserted_rows_filter: Option<KeyExistenceFilterBuilder>,
    /// Row ids of the updated rows in write order, with their created-at
    /// versions when tracked. Only populated with stable row ids.
    pub captured_row_ids: CapturedRowIds,
}

/// Which actions a write node accepts, and how it identifies a target row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteNodePolicy {
    /// `FullSchemaMergeInsertExec`: every action. Target rows are identified by
    /// address, which is also the deletion key.
    RewriteRows,
    /// `InPlaceMergeInsertExec`: updates only; inserts and deletes are routing
    /// bugs. Target rows are identified by row id.
    PatchColumns,
    /// `DeleteOnlyMergeInsertExec`: deletes only; every other action is
    /// ignored. Target rows are identified by address.
    DeleteOnly,
}

/// A ledger shared between the stream that applies it and the node's final
/// step, which reads its outcome once the stream is drained.
pub(super) type SharedLedger = Arc<Mutex<MergeLedger>>;

pub(super) fn lock_ledger(ledger: &SharedLedger) -> DFResult<MutexGuard<'_, MergeLedger>> {
    ledger
        .lock()
        .map_err(|e| DataFusionError::Internal(format!("Failed to lock merge ledger: {e}")))
}

/// Interprets the `__action` column of joined batches for one write node.
pub(super) struct MergeLedger {
    policy: WriteNodePolicy,
    on: Vec<String>,
    dedupe: SourceDedupeBehavior,
    stable_row_ids: bool,
    /// Local staged rows need fresh lineage when committed, even after an update.
    pub(super) preserve_row_lineage_below: Option<u64>,
    /// Targets seen so far, including matches rejected by update conditions,
    /// by address or row id per `policy`.
    seen_targets: RoaringTreemap,
    /// Addresses of target rows actually updated or deleted. Rejected matches
    /// must be checked for duplicates without marking their targets for removal.
    affected_targets: RoaringTreemap,
    captured_row_ids: CapturedRowIds,
    inserted_keys: InsertedKeyTracker,
    inserted_rows_filter: Option<KeyExistenceFilterBuilder>,
    /// Row counts are added to the node's metrics as rows are applied, so a
    /// running or failed merge reports its progress.
    metrics: MergeInsertMetrics,
}

impl MergeLedger {
    fn new(
        policy: WriteNodePolicy,
        on: Vec<String>,
        dedupe: SourceDedupeBehavior,
        stable_row_ids: bool,
        metrics: MergeInsertMetrics,
    ) -> Self {
        Self {
            policy,
            on,
            dedupe,
            stable_row_ids,
            preserve_row_lineage_below: None,
            seen_targets: RoaringTreemap::new(),
            affected_targets: RoaringTreemap::new(),
            captured_row_ids: CapturedRowIds::new(stable_row_ids),
            inserted_keys: InsertedKeyTracker::default(),
            inserted_rows_filter: None,
            metrics,
        }
    }

    /// A ledger for a node that deletes matched rows and writes updated and
    /// inserted rows to new fragments. With `stable_row_ids`, the row ids of
    /// updated rows are captured so the rewritten rows keep them.
    pub fn rewrite_rows(
        on: Vec<String>,
        dedupe: SourceDedupeBehavior,
        stable_row_ids: bool,
        metrics: MergeInsertMetrics,
    ) -> Self {
        Self::new(
            WriteNodePolicy::RewriteRows,
            on,
            dedupe,
            stable_row_ids,
            metrics,
        )
    }

    /// A ledger for a node that patches columns of matched rows in place.
    pub fn patch_columns(
        on: Vec<String>,
        dedupe: SourceDedupeBehavior,
        metrics: MergeInsertMetrics,
    ) -> Self {
        Self::new(WriteNodePolicy::PatchColumns, on, dedupe, false, metrics)
    }

    /// A ledger for a node that only deletes target rows.
    pub fn delete_only(
        on: Vec<String>,
        dedupe: SourceDedupeBehavior,
        metrics: MergeInsertMetrics,
    ) -> Self {
        Self::new(WriteNodePolicy::DeleteOnly, on, dedupe, false, metrics)
    }

    /// Records the keys of inserted rows in a filter over the fields
    /// `key_field_ids`, for conflict detection at commit.
    pub fn with_inserted_rows_filter(mut self, key_field_ids: Vec<i32>) -> Self {
        self.inserted_rows_filter = Some(KeyExistenceFilterBuilder::new(key_field_ids));
        self
    }

    /// Captures the created-at versions of updated rows alongside their row
    /// ids. Batches must then carry them (see
    /// [`ControlColumnIndices::has_created_at`]). No-op without stable row ids.
    pub fn track_created_at(&mut self) {
        if let CapturedRowIds::SequenceStyle { created_at, .. } = &mut self.captured_row_ids {
            *created_at = Some(RowDatasetVersionSequence::new());
        }
    }

    /// Applies the actions of one batch and returns the rows to write.
    ///
    /// Errors on a duplicate match under `SourceDedupeBehavior::Fail`. A `Fail`
    /// action, or one the node cannot handle, is also an error, except in a
    /// delete-only ledger, which ignores every action but `Delete`.
    pub fn apply(&mut self, columns: &ControlColumns<'_>) -> DFResult<RowSelection> {
        match self.policy {
            WriteNodePolicy::RewriteRows => self.apply_rewrite_rows(columns),
            WriteNodePolicy::PatchColumns => self.apply_patch_columns(columns),
            WriteNodePolicy::DeleteOnly => self.apply_delete_only(columns).map(|()| {
                // Deletes write nothing.
                RowSelection::default()
            }),
        }
    }

    /// Records target rows that the plan already selected for deletion and
    /// carries no `__action` for: the anti join of a merge that only deletes
    /// unmatched targets yields each target row at most once.
    pub fn record_unmatched_deletes(&mut self, row_addrs: &UInt64Array) {
        debug_assert_eq!(self.policy, WriteNodePolicy::DeleteOnly);
        self.affected_targets
            .extend(row_addrs.values().iter().copied());
        self.metrics.num_deleted_rows.add(row_addrs.len());
    }

    pub fn finish(self) -> LedgerOutcome {
        let removed_row_addrs = match self.policy {
            WriteNodePolicy::RewriteRows | WriteNodePolicy::DeleteOnly => self.affected_targets,
            WriteNodePolicy::PatchColumns => RoaringTreemap::new(),
        };
        LedgerOutcome {
            removed_row_addrs,
            inserted_rows_filter: self.inserted_rows_filter,
            captured_row_ids: self.captured_row_ids,
        }
    }

    /// Consumes a target match, including one whose update condition failed.
    /// A repeat fails or is skipped per the dedupe behavior.
    fn record_match(&mut self, target: u64, batch: &RecordBatch, row_idx: usize) -> DFResult<bool> {
        if self.seen_targets.insert(target) {
            return Ok(true);
        }
        match self.dedupe {
            SourceDedupeBehavior::Fail => Err(create_duplicate_row_error(batch, row_idx, &self.on)),
            SourceDedupeBehavior::FirstSeen => {
                self.metrics.num_skipped_duplicates.add(1);
                Ok(false)
            }
        }
    }

    fn apply_rewrite_rows(&mut self, columns: &ControlColumns<'_>) -> DFResult<RowSelection> {
        let batch = columns.batch;
        let row_ids = if self.stable_row_ids {
            Some(columns.row_ids()?)
        } else {
            None
        };
        let created_at = if self.captured_row_ids.created_at_sequence().is_some() {
            Some(columns.created_at_versions()?)
        } else {
            None
        };
        let mut selection = RowSelection::default();
        for row_idx in 0..batch.num_rows() {
            match columns.action(row_idx)? {
                Action::Delete => {
                    // Target-only deletes from `delete_not_matched_by_source`
                    // also land here but never repeat, so only duplicate
                    // source keys trip the dedupe policy.
                    if columns.row_addr.is_valid(row_idx)
                        && self.record_match(columns.row_addr.value(row_idx), batch, row_idx)?
                    {
                        self.affected_targets
                            .insert(columns.row_addr.value(row_idx));
                        self.metrics.num_deleted_rows.add(1);
                    }
                }
                Action::UpdateAll => {
                    // An update always has a matched target, so its address is
                    // never NULL. If one were, the created-at versions captured
                    // below would fall out of step with the row ids.
                    if columns.row_addr.is_valid(row_idx) {
                        if !self.record_match(columns.row_addr.value(row_idx), batch, row_idx)? {
                            continue;
                        }
                        self.affected_targets
                            .insert(columns.row_addr.value(row_idx));
                        if let Some(row_ids) = row_ids {
                            if row_ids.is_null(row_idx) {
                                return Err(DataFusionError::Internal(
                                    "Updated row has a null _rowid".to_string(),
                                ));
                            }
                            let id = row_ids.value(row_idx);
                            if self
                                .preserve_row_lineage_below
                                .is_some_and(|limit| id >= limit)
                            {
                                self.metrics.num_updated_rows.add(1);
                                selection.inserts.push(row_idx as u32);
                                continue;
                            }
                        }
                    }
                    self.metrics.num_updated_rows.add(1);
                    selection.updates.push(row_idx as u32);
                    if let Some(created_at) = created_at {
                        if created_at.is_null(row_idx) {
                            return Err(DataFusionError::Internal(
                                "Updated row has a null created-at version".to_string(),
                            ));
                        }
                        self.captured_row_ids
                            .capture_created_at(&[created_at.value(row_idx)]);
                    }
                }
                Action::Insert => {
                    if self.dedupe == SourceDedupeBehavior::FirstSeen
                        && !self.inserted_keys.insert(batch, row_idx, &self.on)?
                    {
                        self.metrics.num_skipped_duplicates.add(1);
                        continue;
                    }
                    if let Some(filter) = &mut self.inserted_rows_filter
                        && let Some(key) = extract_key_value_from_batch(batch, row_idx, &self.on)
                    {
                        filter
                            .insert(key)
                            .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    }
                    self.metrics.num_inserted_rows.add(1);
                    selection.inserts.push(row_idx as u32);
                }
                Action::Keep => {
                    if columns.row_addr.is_valid(row_idx) {
                        self.record_match(columns.row_addr.value(row_idx), batch, row_idx)?;
                    }
                }
                Action::Nothing => {}
                Action::Fail => return Err(create_matched_row_error(batch, row_idx, &self.on)),
            }
        }
        // Capture once per batch to avoid a sequence segment per sparse ID.
        // Selection indices are strictly increasing, so the endpoints tell us
        // whether we can borrow a contiguous run directly from Arrow.
        let updates = &selection.updates;
        if let (Some(ids), Some(&first), Some(&last)) = (row_ids, updates.first(), updates.last()) {
            if columns.row_addr.null_count() == 0 && (last - first) as usize == updates.len() - 1 {
                self.captured_row_ids
                    .capture(&ids.values()[first as usize..=last as usize])?;
            } else {
                let mut selected = Vec::with_capacity(updates.len());
                for &row in updates {
                    if columns.row_addr.is_valid(row as usize) {
                        selected.push(ids.value(row as usize));
                    }
                }
                if !selected.is_empty() {
                    self.captured_row_ids.capture(&selected)?;
                }
            }
        }
        Ok(selection)
    }

    fn apply_patch_columns(&mut self, columns: &ControlColumns<'_>) -> DFResult<RowSelection> {
        let batch = columns.batch;
        let row_ids = columns.row_ids()?;
        let mut updates = Vec::with_capacity(batch.num_rows());
        for row_idx in 0..batch.num_rows() {
            let action = columns.action(row_idx)?;
            match action {
                Action::UpdateAll | Action::Keep => {
                    if columns.row_addr.is_null(row_idx) {
                        return Err(DataFusionError::Internal(
                            "In-place merge insert produced an update without a row address"
                                .to_string(),
                        ));
                    }
                    if !self.record_match(row_ids.value(row_idx), batch, row_idx)? {
                        continue;
                    }
                    if action == Action::UpdateAll {
                        self.metrics.num_updated_rows.add(1);
                        updates.push(row_idx as u32);
                    }
                }
                Action::Nothing => {}
                Action::Fail => return Err(create_matched_row_error(batch, row_idx, &self.on)),
                // Eligibility keeps inserts and deletes off this path, so
                // reaching here means the routing and this node disagree.
                Action::Insert | Action::Delete => {
                    return Err(DataFusionError::Internal(format!(
                        "In-place merge insert cannot handle action {action:?}"
                    )));
                }
            }
        }
        Ok(RowSelection {
            updates,
            inserts: Vec::new(),
        })
    }

    fn apply_delete_only(&mut self, columns: &ControlColumns<'_>) -> DFResult<()> {
        let batch = columns.batch;
        for row_idx in 0..batch.num_rows() {
            // Delete-only never carries `delete_not_matched_by_source` here, so
            // every delete is a source match.
            if columns.action(row_idx)? == Action::Delete
                && columns.row_addr.is_valid(row_idx)
                && self.record_match(columns.row_addr.value(row_idx), batch, row_idx)?
            {
                self.affected_targets
                    .insert(columns.row_addr.value(row_idx));
                self.metrics.num_deleted_rows.add(1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::record_batch;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use lance_table::format::key_existence::KeyValue;
    use rstest::rstest;

    const NOTHING: u8 = Action::Nothing as u8;
    const UPDATE: u8 = Action::UpdateAll as u8;
    const INSERT: u8 = Action::Insert as u8;
    const DELETE: u8 = Action::Delete as u8;
    const FAIL: u8 = Action::Fail as u8;
    const KEEP: u8 = Action::Keep as u8;

    fn on() -> Vec<String> {
        vec!["key".to_string()]
    }

    fn metrics() -> MergeInsertMetrics {
        MergeInsertMetrics::new(&ExecutionPlanMetricsSet::new(), 0)
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    struct MergeCounts {
        inserted_rows: usize,
        updated_rows: usize,
        deleted_rows: usize,
        skipped_duplicates: usize,
    }

    fn counts(ledger: &MergeLedger) -> MergeCounts {
        MergeCounts {
            inserted_rows: ledger.metrics.num_inserted_rows.value(),
            updated_rows: ledger.metrics.num_updated_rows.value(),
            deleted_rows: ledger.metrics.num_deleted_rows.value(),
            skipped_duplicates: ledger.metrics.num_skipped_duplicates.value(),
        }
    }

    fn apply(ledger: &mut MergeLedger, batch: &RecordBatch) -> DFResult<RowSelection> {
        let controls = ControlColumnIndices::locate(&batch.schema(), "test").unwrap();
        ledger.apply(&controls.view(batch).unwrap())
    }

    fn assert_duplicate_error(error: DataFusionError, key: &str) {
        let message = error.to_string();
        assert!(matches!(error, DataFusionError::External(_)), "{message}");
        assert!(
            message.contains("Ambiguous merge inserts are prohibited")
                && message.contains("multiple source rows")
                && message.contains(key),
            "{message}"
        );
    }

    #[test]
    fn rewrite_rows_applies_every_action() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, false, metrics());
        let batch = record_batch!(
            ("key", Int32, [1, 2, 3, 4, 5]),
            (
                ROW_ADDR,
                UInt64,
                [Some(10), Some(20), None, Some(40), Some(50)]
            ),
            (
                ROW_ID,
                UInt64,
                [Some(10), Some(20), None, Some(40), Some(50)]
            ),
            (
                MERGE_ACTION_COLUMN,
                UInt8,
                [NOTHING, UPDATE, INSERT, DELETE, KEEP]
            )
        )
        .unwrap();

        let selection = apply(&mut ledger, &batch).unwrap();
        assert_eq!(
            selection,
            RowSelection {
                updates: vec![1],
                inserts: vec![2],
            }
        );
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(
            counts,
            MergeCounts {
                inserted_rows: 1,
                updated_rows: 1,
                deleted_rows: 1,
                skipped_duplicates: 0,
            }
        );
        // Both the replaced and the deleted target rows are removed.
        assert_eq!(
            outcome.removed_row_addrs.iter().collect::<Vec<_>>(),
            vec![20, 40]
        );
        assert!(outcome.inserted_rows_filter.is_none());
    }

    #[rstest]
    #[case::rewrite_rows(MergeLedger::rewrite_rows(
        on(),
        SourceDedupeBehavior::Fail,
        false,
        metrics()
    ))]
    #[case::patch_columns(MergeLedger::patch_columns(on(), SourceDedupeBehavior::Fail, metrics()))]
    fn fail_action_reports_key(#[case] mut ledger: MergeLedger) {
        let batch = record_batch!(
            ("key", Int32, [1, 7]),
            (ROW_ADDR, UInt64, [Some(10), Some(70)]),
            (ROW_ID, UInt64, [Some(10), Some(70)]),
            (MERGE_ACTION_COLUMN, UInt8, [NOTHING, FAIL])
        )
        .unwrap();

        let error = apply(&mut ledger, &batch).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Execution(message)
                if message == "Merge insert failed: found matching row with key values: key = 7"),
            "{error}"
        );
    }

    #[test]
    fn delete_only_ignores_other_actions() {
        let mut ledger = MergeLedger::delete_only(on(), SourceDedupeBehavior::Fail, metrics());
        let batch = record_batch!(
            ("key", Int32, [1, 2, 3, 4, 5]),
            (
                ROW_ADDR,
                UInt64,
                [Some(10), Some(20), None, Some(40), Some(50)]
            ),
            (
                MERGE_ACTION_COLUMN,
                UInt8,
                [NOTHING, UPDATE, INSERT, FAIL, DELETE]
            )
        )
        .unwrap();
        let controls =
            ControlColumnIndices::locate_without_row_id(&batch.schema(), "test").unwrap();

        let selection = ledger.apply(&controls.view(&batch).unwrap()).unwrap();
        assert_eq!(selection, RowSelection::default());
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(
            counts,
            MergeCounts {
                deleted_rows: 1,
                ..Default::default()
            }
        );
        assert_eq!(
            outcome.removed_row_addrs.iter().collect::<Vec<_>>(),
            vec![50]
        );
    }

    #[test]
    fn delete_only_records_unaffected_targets() {
        let mut ledger = MergeLedger::delete_only(on(), SourceDedupeBehavior::Fail, metrics());
        ledger.record_unmatched_deletes(&UInt64Array::from(vec![30, 10]));
        ledger.record_unmatched_deletes(&UInt64Array::from(vec![20]));
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(counts.deleted_rows, 3);
        assert_eq!(
            outcome.removed_row_addrs.iter().collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
    }

    #[rstest]
    #[case::insert(INSERT)]
    #[case::delete(DELETE)]
    fn patch_columns_rejects_routing_bugs(#[case] action: u8) {
        let mut ledger = MergeLedger::patch_columns(on(), SourceDedupeBehavior::Fail, metrics());
        let batch = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [Some(10)]),
            (ROW_ID, UInt64, [Some(10)]),
            (MERGE_ACTION_COLUMN, UInt8, [action])
        )
        .unwrap();

        let error = apply(&mut ledger, &batch).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Internal(message)
                if message.starts_with("In-place merge insert cannot handle action")),
            "{error}"
        );
    }

    #[test]
    fn patch_columns_requires_row_address() {
        let mut ledger = MergeLedger::patch_columns(on(), SourceDedupeBehavior::Fail, metrics());
        let batch = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [None]),
            (ROW_ID, UInt64, [Some(10)]),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE])
        )
        .unwrap();

        let error = apply(&mut ledger, &batch).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Internal(message)
                if message.contains("update without a row address")),
            "{error}"
        );
    }

    #[test]
    fn patch_columns_matches_by_row_id_and_removes_nothing() {
        let mut ledger =
            MergeLedger::patch_columns(on(), SourceDedupeBehavior::FirstSeen, metrics());
        // Rows 0 and 2 carry the same row id under different addresses.
        let batch = record_batch!(
            ("key", Int32, [1, 2, 1]),
            (ROW_ADDR, UInt64, [Some(10), Some(20), Some(30)]),
            (ROW_ID, UInt64, [Some(5), Some(6), Some(5)]),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE, NOTHING, UPDATE])
        )
        .unwrap();

        let selection = apply(&mut ledger, &batch).unwrap();
        assert_eq!(selection.updates, vec![0]);
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(
            counts,
            MergeCounts {
                updated_rows: 1,
                skipped_duplicates: 1,
                ..Default::default()
            }
        );
        assert!(outcome.removed_row_addrs.is_empty());
    }

    #[rstest]
    #[case::update(UPDATE)]
    #[case::delete(DELETE)]
    fn duplicate_match_fails(#[case] action: u8) {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, false, metrics());
        let first = record_batch!(
            ("key", Int32, [1, 3]),
            (ROW_ADDR, UInt64, [Some(10), Some(30)]),
            (ROW_ID, UInt64, [Some(10), Some(30)]),
            (MERGE_ACTION_COLUMN, UInt8, [action, action])
        )
        .unwrap();
        apply(&mut ledger, &first).unwrap();

        // The repeat match arrives in a later batch.
        let second = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [Some(10)]),
            (ROW_ID, UInt64, [Some(10)]),
            (MERGE_ACTION_COLUMN, UInt8, [action])
        )
        .unwrap();
        assert_duplicate_error(apply(&mut ledger, &second).unwrap_err(), "key = 1");
    }

    #[rstest]
    #[case::rewrite_rows(false)]
    #[case::patch_columns(true)]
    fn rejected_update_consumes_match(
        #[case] is_patch: bool,
        #[values(SourceDedupeBehavior::Fail, SourceDedupeBehavior::FirstSeen)]
        behavior: SourceDedupeBehavior,
    ) {
        let mut ledger = if is_patch {
            MergeLedger::patch_columns(on(), behavior, metrics())
        } else {
            MergeLedger::rewrite_rows(on(), behavior, true, metrics())
        };
        let first = record_batch!(
            ("key", Int32, [1, 2]),
            (ROW_ADDR, UInt64, [10, 20]),
            (ROW_ID, UInt64, [100, 200]),
            (MERGE_ACTION_COLUMN, UInt8, [KEEP, UPDATE])
        )
        .unwrap();
        assert_eq!(apply(&mut ledger, &first).unwrap().updates, vec![1]);

        let second = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [10]),
            (ROW_ID, UInt64, [100]),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE])
        )
        .unwrap();
        let result = apply(&mut ledger, &second);
        if behavior == SourceDedupeBehavior::Fail {
            assert_duplicate_error(result.unwrap_err(), "key = 1");
        } else {
            assert_eq!(result.unwrap(), RowSelection::default());
        }
        assert_eq!(
            counts(&ledger),
            MergeCounts {
                updated_rows: 1,
                skipped_duplicates: usize::from(behavior == SourceDedupeBehavior::FirstSeen),
                ..Default::default()
            }
        );
        let outcome = ledger.finish();
        if is_patch {
            assert!(outcome.removed_row_addrs.is_empty());
        } else {
            assert_eq!(
                outcome.removed_row_addrs.iter().collect::<Vec<_>>(),
                vec![20]
            );
            assert_eq!(
                outcome
                    .captured_row_ids
                    .row_id_sequence()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                vec![200]
            );
        }
    }

    #[rstest]
    #[case::update(UPDATE, MergeCounts { updated_rows: 2, skipped_duplicates: 1, ..Default::default() })]
    #[case::delete(DELETE, MergeCounts { deleted_rows: 2, skipped_duplicates: 1, ..Default::default() })]
    fn duplicate_match_first_seen(#[case] action: u8, #[case] expected: MergeCounts) {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::FirstSeen, true, metrics());
        let batch = record_batch!(
            ("key", Int32, [1, 1, 3]),
            (ROW_ADDR, UInt64, [Some(10), Some(10), Some(30)]),
            (ROW_ID, UInt64, [Some(100), Some(100), Some(300)]),
            (MERGE_ACTION_COLUMN, UInt8, [action, action, action])
        )
        .unwrap();

        let selection = apply(&mut ledger, &batch).unwrap();
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        let captured = outcome
            .captured_row_ids
            .row_id_sequence()
            .unwrap()
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(counts, expected);
        assert_eq!(
            outcome.removed_row_addrs.iter().collect::<Vec<_>>(),
            vec![10, 30]
        );
        if action == UPDATE {
            assert_eq!(selection.updates, vec![0, 2]);
            // The skipped duplicate's row id is not captured twice.
            assert_eq!(captured, vec![100, 300]);
        } else {
            assert_eq!(selection, RowSelection::default());
            assert!(captured.is_empty());
        }
    }

    #[rstest]
    #[case::first_seen(SourceDedupeBehavior::FirstSeen, vec![0, 2, 3, 4], 1)]
    // Without FirstSeen, duplicate inserts are not detected here.
    #[case::fail(SourceDedupeBehavior::Fail, vec![0, 1, 2, 3, 4], 0)]
    fn duplicate_inserts(
        #[case] dedupe: SourceDedupeBehavior,
        #[case] expected_inserts: Vec<u32>,
        #[case] expected_skipped: usize,
    ) {
        let mut ledger = MergeLedger::rewrite_rows(on(), dedupe, false, metrics());
        // NULL keys never equal each other under SQL equality, so rows 3 and 4
        // are both inserted.
        let batch = record_batch!(
            ("key", Int32, [Some(1), Some(1), Some(2), None, None]),
            (ROW_ADDR, UInt64, [None, None, None, None, None]),
            (ROW_ID, UInt64, [None, None, None, None, None]),
            (
                MERGE_ACTION_COLUMN,
                UInt8,
                [INSERT, INSERT, INSERT, INSERT, INSERT]
            )
        )
        .unwrap();

        let selection = apply(&mut ledger, &batch).unwrap();
        assert_eq!(selection.inserts, expected_inserts);
        let counts = counts(&ledger);
        assert_eq!(counts.inserted_rows, expected_inserts.len());
        assert_eq!(counts.skipped_duplicates, expected_skipped);
    }

    #[test]
    fn null_row_address() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, true, metrics());
        // Updates without an address are written but neither deduplicated nor
        // captured; deletes without one remove nothing.
        let batch = record_batch!(
            ("key", Int32, [1, 1, 2]),
            (ROW_ADDR, UInt64, [None, None, None]),
            (ROW_ID, UInt64, [Some(7), Some(7), None]),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE, UPDATE, DELETE])
        )
        .unwrap();

        let selection = apply(&mut ledger, &batch).unwrap();
        assert_eq!(selection.updates, vec![0, 1]);
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(outcome.captured_row_ids.row_id_sequence().unwrap().len(), 0);
        assert_eq!(
            counts,
            MergeCounts {
                updated_rows: 2,
                ..Default::default()
            }
        );
        assert!(outcome.removed_row_addrs.is_empty());
    }

    #[test]
    fn stable_row_ids_capture_lineage_of_updates() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, true, metrics());
        ledger.track_created_at();
        let batch = record_batch!(
            ("key", Int32, [1, 2, 3, 4]),
            (ROW_ADDR, UInt64, [Some(10), None, Some(30), Some(40)]),
            (ROW_ID, UInt64, [Some(9), None, Some(4), Some(8)]),
            (
                ROW_CREATED_AT_VERSION,
                UInt64,
                [Some(2), None, Some(2), Some(1)]
            ),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE, INSERT, UPDATE, DELETE])
        )
        .unwrap();

        apply(&mut ledger, &batch).unwrap();
        let captured = ledger.finish().captured_row_ids;
        let ids = captured.row_id_sequence().unwrap();
        assert_eq!(ids.iter().collect::<Vec<_>>(), vec![9, 4]);
        assert_eq!(ids.segments().len(), 1, "capture sparse updates together");
        assert_eq!(
            captured
                .created_at_sequence()
                .unwrap()
                .versions()
                .collect::<Vec<_>>(),
            vec![2, 2]
        );
    }

    #[test]
    fn updated_row_requires_created_at_version() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, true, metrics());
        ledger.track_created_at();
        let batch = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [Some(10)]),
            (ROW_ID, UInt64, [Some(9)]),
            (ROW_CREATED_AT_VERSION, UInt64, [None]),
            (MERGE_ACTION_COLUMN, UInt8, [UPDATE])
        )
        .unwrap();

        let error = apply(&mut ledger, &batch).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Internal(message)
                if message == "Updated row has a null created-at version"),
            "{error}"
        );
    }

    #[test]
    fn inserted_rows_filter_holds_non_null_inserted_keys() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, false, metrics())
                .with_inserted_rows_filter(vec![0]);
        let batch = record_batch!(
            ("key", Int32, [Some(1), Some(2), None, Some(4)]),
            (ROW_ADDR, UInt64, [None, Some(20), None, None]),
            (ROW_ID, UInt64, [None, Some(20), None, None]),
            (MERGE_ACTION_COLUMN, UInt8, [INSERT, UPDATE, INSERT, INSERT])
        )
        .unwrap();

        apply(&mut ledger, &batch).unwrap();
        let counts = counts(&ledger);
        let outcome = ledger.finish();
        assert_eq!(counts.inserted_rows, 3);
        let filter = outcome.inserted_rows_filter.unwrap();
        // The NULL key and the updated key are not recorded.
        assert_eq!(filter.len(), 2);
        assert_eq!(filter.field_ids(), &[0]);
        assert!(filter.contains(&KeyValue::Int64(1)));
        assert!(filter.contains(&KeyValue::Int64(4)));
    }

    #[test]
    fn invalid_action_code() {
        let mut ledger =
            MergeLedger::rewrite_rows(on(), SourceDedupeBehavior::Fail, false, metrics());
        let batch = record_batch!(
            ("key", Int32, [1]),
            (ROW_ADDR, UInt64, [Some(10)]),
            (ROW_ID, UInt64, [Some(10)]),
            (MERGE_ACTION_COLUMN, UInt8, [9])
        )
        .unwrap();

        let error = apply(&mut ledger, &batch).unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Internal(message)
                if message.starts_with("Invalid action code 9")),
            "{error}"
        );
    }

    #[test]
    fn missing_control_column_names_input() {
        let batch = record_batch!(("key", Int32, [1]), (ROW_ADDR, UInt64, [Some(10)])).unwrap();
        let error =
            ControlColumnIndices::locate(&batch.schema(), "in-place merge insert").unwrap_err();
        assert!(
            matches!(&error, DataFusionError::Internal(message)
                if message == "Expected _rowid column in in-place merge insert input"),
            "{error}"
        );
    }

    #[rstest]
    #[case::interleaved(vec![1, 4], vec![0, 2, 3, 5], vec![0, 1, 2, 3, 4, 5])]
    #[case::updates_only(vec![0, 3], vec![], vec![0, 3])]
    #[case::inserts_only(vec![], vec![2], vec![2])]
    #[case::trailing_updates(vec![3, 4], vec![1], vec![1, 3, 4])]
    fn selection_into_row_order(
        #[case] updates: Vec<u32>,
        #[case] inserts: Vec<u32>,
        #[case] expected: Vec<u32>,
    ) {
        assert_eq!(RowSelection { updates, inserts }.into_row_order(), expected);
    }
}
