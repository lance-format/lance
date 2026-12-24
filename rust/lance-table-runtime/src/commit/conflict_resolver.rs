// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::Table;
use crate::commit::lineage::overlay_group_has_rows;
use crate::commit::{CommitIndexHook, load_all_indices};
use crate::frag_reuse::{
    SUPERSEDED_PRUNE_REBASED_TO_NOOP, TAGGED_TRIM_REBASED_TO_NOOP, TaggedTrimOutcome,
    build_frag_reuse_index_metadata, build_frag_reuse_rewrite_entry, derive_tagged_trim,
    is_superseded_prune_transaction, is_tagged_trim_operation, legacy_version_transitions,
    load_frag_reuse_index_details, load_frag_reuse_records, records_added_since,
};
use crate::io::deletion::read_table_deletion_file;

use futures::{StreamExt, TryStreamExt};
use lance_core::{Error, Result, utils::deletion::DeletionVector};
use lance_select::{RowAddrTreeMap, RowSetOps};
use lance_table::format::DeletionFile;
use lance_table::format::IndexMetadata;
use lance_table::format::Manifest;
use lance_table::format::overlay::staleness::{field_affects_index, overlay_affects_index};
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::pb::fragment_reuse_index_details::{InlineContent, Transition};
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::system_index::frag_reuse::FragReuseVersion;
use lance_table::system_index::frag_reuse::lineage::TaggedLineage;
use lance_table::system_index::frag_reuse::metadata::is_tagged;
use lance_table::system_index::is_system_index;
use lance_table::system_index::mem_wal::{CompactedSsTable, MEM_WAL_INDEX_NAME};
use lance_table::system_index::mem_wal::{load_mem_wal_index_details, new_mem_wal_index_meta};
use lance_table::transaction::TaggedRewriteAssembly;
use lance_table::transaction::action::{Action, CompositeOperation, Ref as ActionRef};
use lance_table::transaction::coverage_repair::{CommittedHistory, Tracer};
use lance_table::transaction::{
    DataOverlayGroup, Operation, RewriteGroup, Transaction, UpdateMode,
};
use lance_table::{format::Fragment, io::deletion::write_deletion_file};
use roaring::RoaringBitmap;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// A caller-selected transaction property that identifies a logical append.
#[derive(Clone, Copy)]
pub(crate) struct AppendIdempotencyKey<'a> {
    pub property: &'a str,
    pub value: &'a str,
}

impl AppendIdempotencyKey<'_> {
    pub(crate) fn matches_properties(&self, properties: &HashMap<String, String>) -> bool {
        properties
            .get(self.property)
            .is_some_and(|value| value == self.value)
    }

    /// Search the commit window before checking ordinary rebase conflicts. A
    /// known match settles the outcome even if another version is missing.
    pub(crate) fn committed_version(
        &self,
        transactions: &[(u64, Arc<Transaction>)],
    ) -> Option<u64> {
        transactions.iter().find_map(|(version, transaction)| {
            (matches!(transaction.operation, Operation::Append { .. })
                && transaction
                    .transaction_properties
                    .as_deref()
                    .is_some_and(|properties| self.matches_properties(properties)))
            .then_some(*version)
        })
    }
}

#[derive(Debug)]
/// Rebase a staged transaction over committed changes to the table.
pub struct TransactionRebase<'a> {
    transaction: Transaction,
    /// Relevant fragments as they were at the read version of the transaction.
    /// Has original fragment, plus a bool indicating whether a rewrite is needed.
    initial_fragments: HashMap<u64, (Fragment, bool)>,
    /// Fragments that have been deleted or modified
    modified_fragment_ids: HashSet<u64>,
    affected_rows: Option<&'a RowAddrTreeMap>,
    /// The original read snapshot and masks checked before finishing a row rebase.
    row_history: Option<Box<staged_update::RowHistory>>,
    /// Boxed: the commit loop holds the rebase across awaits.
    frag_reuse_base: Option<Box<FragReuseBase>>,
    /// Compacted SSTables from conflicting UpdateMemWalState transactions.
    /// Used when rebasing CreateIndex of MemWalIndex.
    conflicting_mem_wal_compacted_sstables: Vec<CompactedSsTable>,
    /// The lineage the latest manifest's tagged fragment reuse entry records,
    /// with its transitions, loaded by [`Self::load_current_lineage`] for a
    /// CreateIndex; `None` otherwise.
    current_lineage: Option<TaggedLineage>,
    /// The latest manifest's live fragments, loaded with `current_lineage`.
    current_live: Option<RoaringBitmap>,
    /// The latest manifest's untagged fragment reuse index, as a CreateIndex
    /// on an untagged table sees it (empty when the table has none). Loaded by
    /// [`Self::load_current_lineage`]; `None` otherwise.
    untagged_reuse: Option<Box<UntaggedReuse>>,
    /// The latest manifest's schema, loaded with `current_lineage`: a
    /// rewritten field is expanded to its descendants through it (a packed
    /// struct is rewritten whole while an index on a child records the
    /// child's id).
    current_schema: Option<lance_core::datatypes::Schema>,
    /// The fragments and schema at the read version, kept for a CreateIndex
    /// to detect in-place column rewrites even after transaction cleanup and
    /// fields a concurrent `Merge` removed or retyped, and for a `Merge` to
    /// detect fields it removes or retypes that a concurrent `CreateIndex`
    /// depends on.
    read_fragments: Option<ReadFragments>,
    read_schema: Option<lance_core::datatypes::Schema>,
    /// For a `Rewrite` carrying a fragment reuse entry: what it adds relative
    /// to the entry at its read version (`RewriteReuseState`).
    reuse: RewriteReuseState,
    /// Set by the staged-segment replay (`replay_staged_segments`): the
    /// CreateIndex being carried is not about to be committed, so a
    /// same-name CreateIndex in the window (routine `optimize_indices` on the
    /// logical index the segments extend) is no conflict; the overlap rules
    /// settle it at commit time. A same-name CreateIndex that changed what
    /// the index is (its fields or type) still conflicts.
    staged_replay: bool,
    /// Deletion files committed since this transaction read that a later
    /// commit replaced, on the fragments whose deletions it merges.
    superseded_deletions: Vec<(u64, DeletionFile)>,
    /// A concurrent non-delete operation modified a fragment this delete also
    /// modifies. Overlapping rows then still conflict: that operation may have
    /// moved or changed the rows the delete predicate selected on, even when the
    /// rows are now covered by the same deletion vector.
    delete_row_overlap_requires_retry: bool,
    /// What the index coverage this transaction adds is repaired against.
    coverage_repair: CoverageRepair,
}

/// A segment an `AdjustIndexCoverage` widens, as the latest manifest records it.
#[derive(Debug, Clone, Copy)]
struct WidenedSegment {
    /// The segment's own `dataset_version`. Widening doesn't rebuild it, so
    /// overlays on the added fragments newer than this are masked by reads,
    /// not seen by the segment.
    built_at: u64,
    /// Whether it is an NGram segment, which cannot follow moved rows.
    cannot_follow_moves: bool,
}

impl WidenedSegment {
    /// For a segment missing from the latest manifest: assume it has seen
    /// nothing and cannot follow moves, which only withdraws coverage.
    const UNKNOWN: Self = Self {
        built_at: 0,
        cannot_follow_moves: true,
    };
}

/// What [`TransactionRebase::repair_index_coverage`] needs, gathered before
/// the check.
#[derive(Debug, Default)]
struct CoverageRepair {
    /// The segments the action set widens, as the latest manifest records
    /// them. An `AdjustIndexCoverage` carries neither the segment's
    /// `dataset_version` nor its index details, so they are looked up by
    /// [`TransactionRebase::load_current_lineage`].
    widened_segments: HashMap<uuid::Uuid, WidenedSegment>,
    /// What committed in the window. Recorded only for a transaction that
    /// adds index coverage over committed fragments, and for a legacy
    /// `CreateIndex` only once an action set committed underneath it, since
    /// its own checks settle what a named operation did. `None` otherwise,
    /// and then nothing is repaired.
    history: Option<CommittedHistory>,
}

/// The fragments a CreateIndex read, and the data files that replacements
/// which only moved values wrote over them since.
#[derive(Debug)]
struct ReadFragments {
    fragments: Arc<Vec<Fragment>>,
    /// The paths of the files `data_change: false` replacements wrote since
    /// the read version, by fragment id. The finish keeps coverage of a field
    /// whose current file is one of these: a change checked before the move
    /// already withdrew it in its own arm, and
    /// [`TransactionRebase::track_moved_files`] is called only when no change
    /// went unchecked. `None` when not tracking, and once a `Merge` is
    /// checked, since only the finish catches its in-place rewrites.
    moved_files: Option<HashMap<u64, HashSet<String>>>,
}

/// Whether a fragment-reuse index would corrupt `index` rather than repair it.
///
/// This happens when we have SRID, FRI, and row-id based indexes
fn corrupted_by_frag_reuse(index: &IndexMetadata) -> bool {
    !is_system_index(index) && !index.results_are_row_addrs()
}

/// Whether a deferred-remap rewrite conflicts with user indices in a concurrent
/// `CreateIndex`: either the table uses stable row IDs and an index stores row
/// IDs, an index lacks a fragment bitmap, or a rewrite group straddles an
/// index's fragment bitmap (directly or across earlier recorded compactions).
fn deferred_rewrite_conflicts_with_indices(
    new_indices: &[IndexMetadata],
    groups: &[RewriteGroup],
    uses_stable_row_ids: bool,
    untagged_reuse: Option<&UntaggedReuse>,
) -> bool {
    if uses_stable_row_ids && new_indices.iter().any(corrupted_by_frag_reuse) {
        return true;
    }
    for index in new_indices {
        let Some(frag_bitmap) = &index.fragment_bitmap else {
            return true;
        };
        for group in groups {
            let mut indexed = 0usize;
            let mut unindexed = 0usize;
            for frag in &group.old_fragments {
                let covered = match untagged_reuse {
                    Some(reuse) => !reuse
                        .compacted_from(frag.id as u32)
                        .is_disjoint(frag_bitmap),
                    None => frag_bitmap.contains(frag.id as u32),
                };
                if covered {
                    indexed += 1;
                } else {
                    unindexed += 1;
                }
            }
            if indexed > 0 && unindexed > 0 {
                return true;
            }
        }
    }
    false
}

/// A rewrite's fragment reuse intent as the rebase reads it: the entry at
/// the read version (the base the caller's complete entry is diffed against)
/// and, for a tagged entry, the transitions the caller's entry adds. Worked
/// out once per attempt from the same read version and the same transaction,
/// so every retry merges the same intent onto whatever the current entry has
/// become; the assembled result never feeds back into the transaction.
///
/// Contract: the caller's tagged entry was built from the snapshot at the
/// transaction's read version (its `dataset_version` says which), so the
/// base and the entry describe the same history plus this rewrite's own
/// records. An entry built from a later snapshot is refused.
#[derive(Debug, Default)]
struct RewriteReuseState {
    /// The fragment reuse entry at the read version, `None` when none existed.
    read_entry: Option<IndexMetadata>,
    /// The transitions the rewrite's entry adds relative to `read_entry`, for
    /// a tagged entry. `None` for a v0 entry, which `finish_rewrite` converts
    /// only when the table turned out tagged at commit.
    added_transitions: Option<Vec<Transition>>,
}

/// The fragment reuse entry of the handle a replacement is committed through, fixed across
/// attempts. Checked against the latest manifest since a Rewrite's transaction file omits it.
#[derive(Debug)]
struct FragReuseBase {
    version: u64,
    entry: Option<IndexMetadata>,
}

impl FragReuseBase {
    async fn load(dataset: &Table) -> Result<Self> {
        Ok(Self {
            version: dataset.manifest.version,
            entry: stored_frag_reuse_entry(dataset).await?,
        })
    }

    fn is_current(&self, current: Option<&IndexMetadata>) -> bool {
        self.entry.as_ref().map(|entry| entry.uuid) == current.map(|entry| entry.uuid)
    }

    fn changed_err(
        &self,
        operation: &Operation,
        current: Option<&IndexMetadata>,
        dataset: &Table,
        retry: &str,
    ) -> Error {
        let describe = |entry: Option<&IndexMetadata>| {
            entry.map_or_else(
                || "no entry".to_string(),
                |entry| format!("entry {}", entry.uuid),
            )
        };
        Error::retryable_commit_conflict_source(
            dataset.manifest.version,
            format!(
                "This {operation} transaction replaces the fragment reuse index, built from \
                 {} at version {}, but version {} has {}: a concurrent commit changed the \
                 fragment reuse history. {retry}",
                describe(self.entry.as_ref()),
                self.version,
                dataset.manifest.version,
                describe(current)
            )
            .into(),
        )
    }
}

async fn stored_frag_reuse_entry(dataset: &Table) -> Result<Option<IndexMetadata>> {
    Ok(load_all_indices(dataset, None)
        .await?
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .cloned())
}

fn is_ordered_subsequence(sub: &[FragReuseVersion], sup: &[FragReuseVersion]) -> bool {
    let mut sup = sup.iter();
    sub.iter()
        .all(|version| sup.any(|candidate| candidate == version))
}

/// Whether two segments describe the same logical index: the same keyed and
/// covering fields and the same index type.
fn same_logical_index(a: &IndexMetadata, b: &IndexMetadata) -> bool {
    let type_url = |index: &IndexMetadata| {
        index
            .index_details
            .as_ref()
            .map(|details| details.type_url.clone())
    };
    a.declares_same_fields(b) && type_url(a) == type_url(b)
}

/// Whether `operation` may make a nullability-affecting schema change: a
/// projection or merge that does not assert `preserves_nullability`. A
/// tightening projection scanned for nulls at its read version, and a merge
/// may introduce a field that data staged against an earlier schema cannot
/// safely omit; either is falsified by a concurrent value-write.
fn may_alter_nullability(operation: &Operation) -> bool {
    matches!(
        operation,
        Operation::Project {
            preserves_nullability: false,
            ..
        } | Operation::Merge {
            preserves_nullability: false,
            ..
        }
    )
}

/// Whether `operation` can commit rows that falsify such a change: by writing
/// a null into a scanned field, or by omitting a required column entirely (a
/// stale append's fragments read as null for columns they predate). `Delete`
/// only removes rows, and `Rewrite` and a `DataReplacement` with
/// `data_change: false` preserve the values they move; `Project` already conflicts
/// with projections and merges elsewhere.
fn supplies_values(operation: &Operation) -> bool {
    matches!(
        operation,
        Operation::Append { .. }
            | Operation::Update { .. }
            | Operation::DataReplacement {
                data_change: true,
                ..
            }
            | Operation::DataOverlay { .. }
    )
}

/// Whether an operation changes schema-level or per-field metadata. A merge or
/// projection carries the complete schema from its read version, so rebasing
/// either operation over the other can discard one side's metadata changes.
fn updates_schema_or_field_metadata(operation: &Operation) -> bool {
    let Operation::UpdateConfig {
        schema_metadata_updates,
        field_metadata_updates,
        ..
    } = operation
    else {
        return false;
    };

    schema_metadata_updates
        .as_ref()
        .is_some_and(|update| update.replace || !update.update_entries.is_empty())
        || field_metadata_updates
            .values()
            .any(|update| update.replace || !update.update_entries.is_empty())
}

mod check;
pub use check::adds_index_coverage;
mod finish;
mod init;
pub(crate) mod message;
mod missing_config;
mod staged_update;

/// Counters for the catch-up cost tests, which commit through the public path
/// and can't inspect the rebase. Thread-local because each test commits on its
/// own runtime thread.
#[cfg(any(test, feature = "test-util"))]
pub mod probe {
    use std::cell::Cell;

    thread_local! {
        static PEAK_TRACED: Cell<usize> = const { Cell::new(0) };
        static WINDOW_CHECKS: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Debug, Default, Clone, Copy)]
    pub struct Observed {
        /// The most fragments a rebase traced for the coverage repair.
        pub peak_traced: usize,
        /// How many times a window of committed footprints was checked.
        pub window_checks: usize,
    }

    /// What was observed since the last call, resetting the counts.
    pub fn take() -> Observed {
        Observed {
            peak_traced: PEAK_TRACED.with(|peak| peak.replace(0)),
            window_checks: WINDOW_CHECKS.with(|checks| checks.replace(0)),
        }
    }

    pub(super) fn traced(len: usize) {
        PEAK_TRACED.with(|peak| peak.set(peak.get().max(len)));
    }

    pub(super) fn checked_window() {
        WINDOW_CHECKS.with(|checks| checks.set(checks.get() + 1));
    }
}

impl<'a> TransactionRebase<'a> {
    #[track_caller]
    fn retryable_conflict_err(&self, other_transaction: &Transaction, other_version: u64) -> Error {
        // A user who lost to an action set knows its steps, not its operation.
        if matches!(
            other_transaction.operation,
            Operation::CompositeOperation(_)
        ) && !matches!(self.transaction.operation, Operation::CompositeOperation(_))
        {
            return Error::retryable_commit_conflict_source(
                other_version,
                message::named_conflict_message(
                    &self.transaction.operation,
                    other_transaction,
                    other_version,
                )
                .into(),
            );
        }
        Error::retryable_commit_conflict_source(
            other_version,
            format!(
                "This {} transaction was preempted by concurrent transaction {} at version {}. Please retry.",
                self.transaction.operation, other_transaction.operation, other_version
            )
            .into(),
        )
    }

    #[track_caller]
    fn incompatible_conflict_err(
        &self,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Error {
        Error::incompatible_transaction_source(
            format!(
                "This {} transaction is incompatible with concurrent transaction {} at version {}.",
                self.transaction.operation, other_transaction.operation, other_version
            )
            .into(),
        )
    }

    /// Whether this transaction is a replacement whose values only moved
    /// (compaction). A concurrent drop or delete of its target then fails it
    /// with a retryable conflict instead of an incompatible one, and a
    /// concurrent index build does not conflict with it.
    fn only_moves_values(&self) -> bool {
        matches!(
            self.transaction.operation,
            Operation::DataReplacement {
                data_change: false,
                ..
            }
        )
    }

    #[track_caller]
    fn data_replacement_target_removed_err(
        &self,
        fragment_id: u64,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Error {
        if self.only_moves_values() {
            return self.retryable_conflict_err(other_transaction, other_version);
        }
        Error::incompatible_transaction_source(
            format!(
                "DataReplacement target fragment {} was removed by concurrent {} at version {}.",
                fragment_id, other_transaction.operation, other_version
            )
            .into(),
        )
    }

    #[track_caller]
    fn data_replacement_field_removed_err(
        &self,
        field_id: i32,
        fragment_id: u64,
        other_transaction: &Transaction,
        other_version: u64,
    ) -> Error {
        if self.only_moves_values() {
            return self.retryable_conflict_err(other_transaction, other_version);
        }
        Error::incompatible_transaction_source(
            format!(
                "DataReplacement target field {} in fragment {} was dropped by concurrent {} at version {}.",
                field_id, fragment_id, other_transaction.operation, other_version
            )
            .into(),
        )
    }
}

/// The physical offsets a group's overlays cover, unioned across every overlay
/// and every field. This is the set of cells whose values the overlay supplies,
/// used to test whether a concurrent row-moving Update actually invalidates the
/// overlay, and whether a concurrent Delete removes a row the overlay changed.
fn overlay_group_coverage(group: &DataOverlayGroup) -> RoaringBitmap {
    overlays_coverage(&group.overlays)
}

fn overlays_coverage(overlays: &[DataOverlayFile]) -> RoaringBitmap {
    let mut union = RoaringBitmap::new();
    for overlay in overlays {
        match &overlay.coverage {
            OverlayCoverage::Shared(bitmap) => union |= bitmap.as_ref(),
            OverlayCoverage::PerField(bitmaps) => {
                for bitmap in bitmaps {
                    union |= bitmap.as_ref();
                }
            }
        }
    }
    union
}

fn is_deletion_only_post_image(staged: &Fragment, read: &Fragment) -> bool {
    staged_update::same_row_layout(read, staged)
        && staged.last_updated_at_version_meta == read.last_updated_at_version_meta
}

/// Refuse a concurrent transaction that could hand one of an allocating
/// clustering submission's key field ids to another column.
///
/// A definition keys on field ids the writer resolved in `read_schema`, a
/// snapshot that still used reusable ids. Until the allocation itself
/// activates the non-reusable contract, a schema replacement in the window
/// (an overwrite, a drop, a restore, or a merge that does not keep every read
/// field under its id with the same name, parent and type) may reassign an id,
/// and a drop followed by a re-add with the same name and type hides that in
/// the final shape. So the transaction, not the landing schema, is judged.
/// Appends, deletes, updates, index builds and additive merges rebase as usual.
pub(crate) fn refuse_field_identity_change(
    read_schema: &lance_core::datatypes::Schema,
    other_transaction: &Transaction,
    other_version: u64,
) -> Result<()> {
    let may_change_identity = match &other_transaction.operation {
        Operation::Overwrite { .. } | Operation::Project { .. } | Operation::Restore { .. } => true,
        Operation::Merge { schema, .. } => !keeps_every_field_identity(read_schema, schema),
        _ => false,
    };
    if may_change_identity {
        return Err(Error::incompatible_transaction_source(
            format!(
                "This UpdateConfig allocates clustering definitions keyed on field ids read \
                 before concurrent transaction {} at version {other_version}, which may have \
                 given one of those ids to another column; reload the table and rebuild the list.",
                other_transaction.operation
            )
            .into(),
        ));
    }
    Ok(())
}

/// The first commit in `committed` that brings back a field id the appended
/// `fragments` write after an earlier commit since `since` dropped it.
///
/// While field ids are reusable, dropping the highest-id column can free its
/// id, and the next column added takes it. The appended files would then read
/// back as that column: the dropped column's values under another name, or
/// data the new column's type cannot decode. A drop alone stays compatible;
/// the appended values are dropped with the column.
///
/// `Project` and `Merge` carry the schema they leave. An action set does not:
/// its `AddField` ids are only minted when it applies, so one that adds a
/// field while the id is gone counts as bringing it back once a later schema,
/// or `latest`, shows the id again.
fn readded_written_field<'t>(
    fragments: &[Fragment],
    since: &Manifest,
    latest: &Manifest,
    committed: &[(u64, &'t Transaction)],
) -> Option<(u64, &'t Transaction)> {
    let written = fragments
        .iter()
        .flat_map(|fragment| &fragment.files)
        .flat_map(|file| file.fields.iter().copied())
        .filter(|field_id| *field_id >= 0)
        .collect::<HashSet<_>>();
    written
        .into_iter()
        .filter_map(|field_id| {
            let mut present = since.schema.field_by_id(field_id).is_some();
            // An action set that may have minted the id while it was gone.
            let mut may_have_readded = None;
            for &(version, transaction) in committed {
                match &transaction.operation {
                    Operation::Project { schema, .. } | Operation::Merge { schema, .. } => {
                        let now_present = schema.field_by_id(field_id).is_some();
                        if now_present && !present {
                            return Some(may_have_readded.unwrap_or((version, transaction)));
                        }
                        present = now_present;
                        may_have_readded = None;
                    }
                    Operation::CompositeOperation(composite) => {
                        for action in composite.iter_actions() {
                            match action {
                                Action::DropField(dropped)
                                    if dropped.field().committed() == Some(field_id) =>
                                {
                                    present = false;
                                }
                                Action::AddField(_) if !present => {
                                    may_have_readded.get_or_insert((version, transaction));
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !present && latest.schema.field_by_id(field_id).is_some() {
                return may_have_readded.or_else(|| committed.last().copied());
            }
            None
        })
        .min_by_key(|(version, _)| *version)
}

/// Every field of `read` is still the same field under the same id in
/// `landing`: same name, logical type and parent. Since every read field is
/// checked, a parent's own identity covers the path above it, and a child's
/// covers the shape below. Added fields are fine; a missing, renamed, moved
/// or retyped one is not, while metadata and nullability edits are. One map
/// of the landing fields keeps this linear on wide schemas.
fn keeps_every_field_identity(
    read: &lance_core::datatypes::Schema,
    landing: &lance_core::datatypes::Schema,
) -> bool {
    let landed: HashMap<i32, &lance_core::datatypes::Field> = landing
        .fields_pre_order()
        .map(|field| (field.id, field))
        .collect();
    read.fields_pre_order().all(|field| {
        landed.get(&field.id).is_some_and(|other| {
            other.name == field.name
                && other.logical_type == field.logical_type
                && other.parent_id == field.parent_id
        })
    })
}

/// The physical offsets of `fragment` that the overlays `operation` adds to it
/// cover, or `None` when it adds none there.
fn overlaid_rows(operation: &CompositeOperation, fragment: u64) -> Option<RoaringBitmap> {
    operation
        .iter_actions()
        .filter_map(|action| match action {
            Action::AddOverlays(add) if add.fragment() == ActionRef::Committed(fragment) => {
                Some(overlays_coverage(add.overlays()))
            }
            _ => None,
        })
        .reduce(|union, more| union | more)
}

fn wrong_operation_err(op: &Operation) -> Error {
    Error::internal(format!("function called against a wrong operation: {}", op))
}

/// The latest manifest's untagged fragment reuse index, as a CreateIndex sees it.
#[derive(Debug)]
struct UntaggedReuse {
    /// Each recorded group's source fragment ids, sorted.
    groups: HashSet<Arc<[u64]>>,
    /// Each recorded group's output fragments, mapped to its source ids.
    sources: HashMap<u32, Arc<[u64]>>,
    /// The reverse of `sources`: each source fragment, mapped to the outputs of
    /// the groups that compacted it, so a move is followed without scanning
    /// every group.
    outputs: HashMap<u32, Vec<u32>>,
    /// The latest manifest, whose schema overlays are matched against.
    manifest: Arc<lance_table::format::Manifest>,
}

impl UntaggedReuse {
    /// Whether every group of a rewrite is recorded, so it deferred its index
    /// remap and the record is still there to translate an index built before it.
    fn records(&self, groups: &[RewriteGroup]) -> bool {
        !groups.is_empty()
            && groups.iter().all(|group| {
                self.groups
                    .contains(sorted_ids(group.old_fragments.iter().map(|f| f.id)).as_slice())
            })
    }

    /// Every fragment a recorded group moved `fragment`'s rows into, through
    /// later groups that compacted those in turn.
    fn moved_to(&self, fragment: u32) -> Vec<u32> {
        let mut reached = RoaringBitmap::new();
        let mut pending = vec![fragment];
        while let Some(id) = pending.pop() {
            for output in self.outputs.get(&id).into_iter().flatten() {
                if reached.insert(*output) {
                    pending.push(*output);
                }
            }
        }
        reached.into_iter().collect()
    }

    fn compacted_from(&self, fragment: u32) -> RoaringBitmap {
        let mut ids = RoaringBitmap::new();
        let mut pending = vec![fragment];
        while let Some(id) = pending.pop() {
            if ids.insert(id)
                && let Some(sources) = self.sources.get(&id)
            {
                pending.extend(sources.iter().map(|source| *source as u32));
            }
        }
        ids
    }

    /// Withdraws from each index the groups that folded in an overlay on one of
    /// its fields newer than it: nothing is left to mask the stale values.
    /// Returns false if an index with no fragment bitmap, which covers every
    /// fragment, needs a group withdrawn.
    fn withdraw_folded_overlays(
        &self,
        groups: &[RewriteGroup],
        indices: &mut [IndexMetadata],
    ) -> bool {
        for group in groups {
            for index in indices.iter_mut() {
                let dependency_fields = index.dependency_fields();
                let folded = group.old_fragments.iter().any(|fragment| {
                    fragment.overlays.iter().any(|overlay| {
                        overlay_affects_index(
                            overlay,
                            &dependency_fields,
                            index.dataset_version,
                            &self.manifest.schema,
                        )
                    })
                });
                if !folded {
                    continue;
                }
                let Some(bitmap) = &mut index.fragment_bitmap else {
                    return false;
                };
                for fragment in &group.old_fragments {
                    *bitmap -= self.compacted_from(fragment.id as u32);
                }
            }
        }
        true
    }
}

/// `fragment` and every fragment a recorded deferred compaction made it from:
/// the ids an index built before those compactions covers its rows under.
fn compacted_from(reuse: Option<&UntaggedReuse>, fragment: u32) -> RoaringBitmap {
    match reuse {
        Some(reuse) => reuse.compacted_from(fragment),
        None => RoaringBitmap::from_iter([fragment]),
    }
}

fn sorted_ids(ids: impl Iterator<Item = u64>) -> Vec<u64> {
    let mut ids: Vec<u64> = ids.collect();
    ids.sort_unstable();
    ids
}

#[cfg(test)]
mod tests;
