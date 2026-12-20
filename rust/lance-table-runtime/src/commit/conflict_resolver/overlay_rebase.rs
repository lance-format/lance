// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rebasing a DataOverlay over the commits made after its read version.
//!
//! `check_data_overlay_txn` records, in commit order, each commit that moved,
//! removed, or changed declared inputs of covered rows as an [`OverlayEvent`].
//! [`TransactionRebase::finish_data_overlay`] replays them against the overlay's
//! covered rows:
//!
//! - a compaction translates each covered row to its new address: by stable row
//!   id when the table has them, otherwise through the fragment reuse index's
//!   recorded mapping, otherwise by the ordered-compaction rule compaction
//!   itself uses (surviving rows keep their order across the new fragments);
//! - a delete drops the rows it deleted;
//! - on a table with stable row ids, an update that assigned only some fields
//!   moves each row it touched to a new address under the same row id, where
//!   the overlay's values follow it and still win for the overlay's fields;
//! - a move that rewrote every field (a merge insert, an upsert) or did not say
//!   which fields it assigned, and any move on a table without stable row ids,
//!   replaces the row: the new row outranks the overlay's values for the old
//!   one, which are dropped;
//! - a change to a declared input field of a covered row makes the row conflict.
//!
//! Only the overlay files that must change are rebuilt: the surviving values are
//! read back from the original overlay file by rank and written to new overlay
//! files on the rows' current fragments. The job that computed them is never
//! called again. What happened is recorded in the committed transaction's
//! [`DataOverlayRebase`].

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use arrow_array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
use arrow_select::take::take;
use lance_core::ROW_ADDR;
use lance_core::datatypes::Field;
use lance_core::utils::address::RowAddress;
use lance_table::format::overlay::{DataOverlayFile, TOMBSTONE_FIELD_ID};
use lance_table::system_index::frag_reuse::ledger::{FragReuseLedger, Mapping};
use lance_table::transaction::DataOverlayRebase;

use super::finish::read_fragment_deletion_bitmap;
use super::*;
use crate::FileFragment;
use crate::frag_reuse::{decode_frag_reuse_ledger, live_source_row_addrs};
use crate::fragment::FragReadConfig;
use crate::optimize::remapping::transpose_row_addrs;
use crate::overlay::fetch_overlay_values;
use crate::rowids::load_row_id_sequence;

/// A commit after a DataOverlay's read version that changes what the overlay
/// can commit.
#[derive(Debug)]
pub(super) enum OverlayEvent {
    /// A compaction committed at `version` rewrote these fragment groups.
    Rewrite {
        groups: Vec<RewriteGroup>,
        version: u64,
    },
    /// A Delete or Update committed these deletion vectors on fragments holding
    /// covered rows, and removed these fragments. `removal` says what became
    /// of the removed rows.
    Deletions {
        fragments: Vec<Fragment>,
        removed_fragment_ids: Vec<u64>,
        removal: RowRemoval,
    },
    /// New values for `fields` in `rows` of `fragment_id`: every row when
    /// `rows` is `None`, every fragment when `fragment_id` is `None`.
    FieldsChanged {
        fields: Vec<i32>,
        fragment_id: Option<u64>,
        rows: Option<Arc<RoaringBitmap>>,
    },
}

/// What became of the rows a Delete or Update removed.
#[derive(Debug)]
pub(super) enum RowRemoval {
    /// They were deleted.
    Deleted,
    /// An update committed at `version` re-created them in `new_fragments` with
    /// new values for the `assigned` fields (every field when empty: the commit
    /// did not say).
    Moved {
        assigned: Vec<i32>,
        new_fragments: Vec<Fragment>,
        version: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowFate {
    Live,
    Deleted,
    Replaced,
    Conflicting,
}

/// The covered rows of one fragment at the attempt's read version: the union of
/// its overlays' coverage, ascending, with where each row is now and what
/// happened to it.
struct CoveredRows {
    offsets: Vec<u32>,
    current: Vec<u64>,
    fate: Vec<RowFate>,
}

impl CoveredRows {
    fn new(fragment_id: u64, coverage: &RoaringBitmap) -> Self {
        let offsets = coverage.iter().collect::<Vec<_>>();
        let current = offsets
            .iter()
            .map(|&offset| u64::from(RowAddress::new_from_parts(fragment_id as u32, offset)))
            .collect();
        let fate = vec![RowFate::Live; offsets.len()];
        Self {
            offsets,
            current,
            fate,
        }
    }

    fn position(&self, offset: u32) -> Option<usize> {
        self.offsets.binary_search(&offset).ok()
    }
}

/// Replays [`OverlayEvent`]s over the covered rows of every overlaid fragment.
struct Replay<'d> {
    dataset: &'d Table,
    rows: BTreeMap<u64, CoveredRows>,
    /// The deletion vector last seen for each fragment now holding covered rows,
    /// read on first use.
    deletions: HashMap<u64, RoaringBitmap>,
    /// The overlaid fragments at the read version, whose deletion vectors are
    /// the baseline for the first Delete that touches them.
    initial: HashMap<u64, Fragment>,
    /// The declared input fields and their descendants.
    inputs: HashSet<i32>,
    /// The fragment reuse index each rewrite committed with, by the rewrite's
    /// version, decoded on first use. Not the latest one: history cleanup
    /// trims transitions once indexes catch up, and a trimmed transition would
    /// read as a rewrite that kept row order.
    ledgers: HashMap<u64, Option<FragReuseLedger>>,
}

impl Replay<'_> {
    fn has_inputs(&self) -> bool {
        !self.inputs.is_empty()
    }

    /// The live covered rows, grouped by the fragment each now lives in.
    fn live_by_fragment(&self) -> HashMap<u64, Vec<(u64, usize)>> {
        let mut found: HashMap<u64, Vec<(u64, usize)>> = HashMap::new();
        for (&source, rows) in &self.rows {
            for (i, &addr) in rows.current.iter().enumerate() {
                if rows.fate[i] == RowFate::Live {
                    found
                        .entry(u64::from(RowAddress::new_from_u64(addr).fragment_id()))
                        .or_default()
                        .push((source, i));
                }
            }
        }
        found
    }

    fn set_fate(&mut self, (source, i): (u64, usize), fate: RowFate) {
        if let Some(rows) = self.rows.get_mut(&source) {
            rows.fate[i] = fate;
        }
    }

    /// The fate of a covered row `removal` removed, or `None` when the row
    /// moved under its stable row id and must be followed.
    fn removed_fate(&self, removal: &RowRemoval) -> Option<RowFate> {
        let assigned = match removal {
            RowRemoval::Deleted => return Some(RowFate::Deleted),
            RowRemoval::Moved { assigned, .. } => assigned,
        };
        let schema = self.dataset.schema();
        let whole_row = assigned.is_empty()
            || schema
                .fields_pre_order()
                .all(|field| assigned.contains(&field.id));
        if !whole_row && self.dataset.manifest.uses_stable_row_ids() {
            if assigned.iter().any(|field| self.inputs.contains(field)) {
                return Some(RowFate::Conflicting);
            }
            return None;
        }
        Some(if self.has_inputs() {
            RowFate::Conflicting
        } else {
            RowFate::Replaced
        })
    }

    async fn apply(&mut self, event: &OverlayEvent) -> Result<()> {
        match event {
            OverlayEvent::Deletions {
                fragments,
                removed_fragment_ids,
                removal,
            } => {
                let fate = self.removed_fate(removal);
                let mut moved = Vec::new();
                let mut set_removed = |replay: &mut Self, row: (u64, usize)| match fate {
                    Some(fate) => replay.set_fate(row, fate),
                    None => moved.push(row),
                };
                let mut live_by_fragment = self.live_by_fragment();
                for fragment in fragments {
                    let Some(live) = live_by_fragment.remove(&fragment.id) else {
                        continue;
                    };
                    let now = read_fragment_deletion_bitmap(self.dataset, fragment).await?;
                    let before = match self.deletions.remove(&fragment.id) {
                        Some(before) => before,
                        None => match self.initial.get(&fragment.id) {
                            Some(initial) => {
                                read_fragment_deletion_bitmap(self.dataset, initial).await?
                            }
                            None => RoaringBitmap::new(),
                        },
                    };
                    for row in live {
                        let offset =
                            RowAddress::new_from_u64(self.rows[&row.0].current[row.1]).row_offset();
                        if now.contains(offset) && !before.contains(offset) {
                            set_removed(self, row);
                        }
                    }
                    self.deletions.insert(fragment.id, now);
                }
                for fragment_id in removed_fragment_ids {
                    for row in live_by_fragment.remove(fragment_id).unwrap_or_default() {
                        set_removed(self, row);
                    }
                }
                if let RowRemoval::Moved {
                    new_fragments,
                    version,
                    ..
                } = removal
                    && !moved.is_empty()
                {
                    self.follow_moved_rows(moved, new_fragments, *version)
                        .await?;
                }
            }
            OverlayEvent::Rewrite { groups, version } => {
                for group in groups {
                    self.translate(group, *version).await?;
                }
            }
            OverlayEvent::FieldsChanged {
                fields,
                fragment_id,
                rows,
            } => {
                if !fields.iter().any(|field| self.inputs.contains(field)) {
                    return Ok(());
                }
                let touched = match fragment_id {
                    Some(fragment_id) => self
                        .live_by_fragment()
                        .remove(fragment_id)
                        .unwrap_or_default(),
                    None => self
                        .rows
                        .iter()
                        .flat_map(|(&source, covered)| {
                            (0..covered.offsets.len())
                                .filter(|&i| covered.fate[i] == RowFate::Live)
                                .map(move |i| (source, i))
                        })
                        .collect(),
                };
                for row in touched {
                    let offset =
                        RowAddress::new_from_u64(self.rows[&row.0].current[row.1]).row_offset();
                    if rows.as_ref().is_none_or(|rows| rows.contains(offset)) {
                        self.set_fate(row, RowFate::Conflicting);
                    }
                }
            }
        }
        Ok(())
    }

    /// Move the live rows on `group`'s old fragments to their new addresses.
    async fn translate(&mut self, group: &RewriteGroup, version: u64) -> Result<()> {
        let mut live_by_fragment = self.live_by_fragment();
        let mut live = Vec::new();
        for old in &group.old_fragments {
            live.extend(live_by_fragment.remove(&old.id).unwrap_or_default());
        }
        if live.is_empty() {
            return Ok(());
        }
        let committed = self.dataset.checkout_version(version).await?;
        let group = &self.with_committed_fragments(group, &committed)?;
        let addrs = live
            .iter()
            .map(|&(source, i)| self.rows[&source].current[i])
            .collect::<Vec<_>>();
        let translated = if self.dataset.manifest.uses_stable_row_ids() {
            translate_by_row_id(self.dataset, group, &addrs).await?
        } else if let Some(translated) = self
            .translate_by_reuse_index(group, &addrs, &committed)
            .await?
        {
            translated
        } else {
            translate_in_order(self.dataset, group, &addrs).await?
        };
        for (row, new_addr) in live.into_iter().zip(translated) {
            match new_addr {
                Some(new_addr) => {
                    if let Some(rows) = self.rows.get_mut(&row.0) {
                        rows.current[row.1] = new_addr;
                    }
                }
                None => self.set_fate(row, RowFate::Deleted),
            }
        }
        for old in &group.old_fragments {
            self.deletions.remove(&old.id);
        }
        for new in &group.new_fragments {
            let deletions = read_fragment_deletion_bitmap(self.dataset, new).await?;
            self.deletions.insert(new.id, deletions);
        }
        Ok(())
    }

    /// Follow rows an update moved, under their stable row ids, from the
    /// fragments they were on before `version` to the `new_fragments` it
    /// committed. A row not found there was replaced.
    async fn follow_moved_rows(
        &mut self,
        moved: Vec<(u64, usize)>,
        new_fragments: &[Fragment],
        version: u64,
    ) -> Result<()> {
        let before = self.dataset.checkout_version(version - 1).await?;
        let sources = moved
            .iter()
            .map(|&(source, i)| {
                u64::from(RowAddress::new_from_u64(self.rows[&source].current[i]).fragment_id())
            })
            .collect::<HashSet<_>>();
        let group = RewriteGroup {
            old_fragments: before
                .manifest
                .fragments
                .iter()
                .filter(|fragment| sources.contains(&fragment.id))
                .cloned()
                .collect(),
            new_fragments: new_fragments.to_vec(),
        };
        let committed = self.dataset.checkout_version(version).await?;
        let group = self.with_committed_fragments(&group, &committed)?;
        let addrs = moved
            .iter()
            .map(|&(source, i)| self.rows[&source].current[i])
            .collect::<Vec<_>>();
        let translated = translate_by_row_id(self.dataset, &group, &addrs).await?;
        for (row, new_addr) in moved.into_iter().zip(translated) {
            match new_addr {
                Some(new_addr) => {
                    if let Some(rows) = self.rows.get_mut(&row.0) {
                        rows.current[row.1] = new_addr;
                    }
                }
                None => {
                    let fate = if self.has_inputs() {
                        RowFate::Conflicting
                    } else {
                        RowFate::Replaced
                    };
                    self.set_fate(row, fate);
                }
            }
        }
        Ok(())
    }

    /// `group` with its new fragments as the rewrite committed them in `committed`.
    /// A rewrite's transaction may carry new fragments without ids (0), which the
    /// commit assigns; a data file belongs to one fragment, so its path finds the
    /// committed fragment.
    fn with_committed_fragments(
        &self,
        group: &RewriteGroup,
        committed: &Table,
    ) -> Result<RewriteGroup> {
        let version = committed.manifest.version;
        let by_path = committed
            .manifest
            .fragments
            .iter()
            .filter_map(|fragment| Some((fragment.files.first()?.path.as_str(), fragment)))
            .collect::<HashMap<_, _>>();
        let new_fragments = group
            .new_fragments
            .iter()
            .map(|new| {
                new.files
                    .first()
                    .and_then(|file| by_path.get(file.path.as_str()))
                    .map(|&fragment| fragment.clone())
                    .ok_or_else(|| {
                        retryable_rebuild_err(
                            self.dataset,
                            group.old_fragments.first().map_or(0, |f| f.id),
                            &format!("the fragments compaction wrote at version {version} are not in that version"),
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RewriteGroup {
            old_fragments: group.old_fragments.clone(),
            new_fragments,
        })
    }

    /// Translate through the mapping the fragment reuse index recorded for the
    /// compaction that consumed the group's fragments, as `committed` (the
    /// compaction's own version) holds it. `None` when it recorded none, or
    /// not every address.
    async fn translate_by_reuse_index(
        &mut self,
        group: &RewriteGroup,
        addrs: &[u64],
        committed: &Table,
    ) -> Result<Option<Vec<Option<u64>>>> {
        let version = committed.manifest.version;
        if let Entry::Vacant(slot) = self.ledgers.entry(version) {
            let ledger = match stored_frag_reuse_entry(committed).await? {
                Some(entry) => Some(decode_frag_reuse_ledger(committed, &entry).await?),
                None => None,
            };
            slot.insert(ledger);
        }
        let Some(Some(ledger)) = self.ledgers.get(&version) else {
            return Ok(None);
        };
        let mut translated = Vec::with_capacity(addrs.len());
        for &addr in addrs {
            let fragment_id = RowAddress::new_from_u64(addr).fragment_id();
            let Some(consumer) = ledger.consumer(fragment_id) else {
                return Ok(None);
            };
            match ledger.transitions()[consumer].mapping() {
                Mapping::OrderedCompaction(remap) => match remap.get(addr) {
                    Some(new_addr) => translated.push(new_addr),
                    None => return Ok(None),
                },
                // A reordering recorded without row ids: refuse, as before.
                Mapping::StablePartition(_) => {
                    return Err(Error::retryable_commit_conflict_source(
                        self.dataset.manifest.version,
                        format!(
                            "fragment {fragment_id} was rewritten by a stable partition, which \
                             a data overlay cannot follow on a table without stable row ids; \
                             write the overlay again against the new fragments"
                        )
                        .into(),
                    ));
                }
            }
        }
        debug_assert!(
            group
                .old_fragments
                .iter()
                .all(|f| ledger.consumer(f.id as u32).is_some()),
            "a recorded compaction consumes every fragment of its group"
        );
        Ok(Some(translated))
    }
}

/// Translate by stable row id: each covered row keeps its row id, found again
/// in the group's new fragments. A row id that is gone was deleted.
async fn translate_by_row_id(
    dataset: &Table,
    group: &RewriteGroup,
    addrs: &[u64],
) -> Result<Vec<Option<u64>>> {
    let mut sequences = HashMap::new();
    for old in &group.old_fragments {
        sequences.insert(old.id, load_row_id_sequence(dataset, old).await?);
    }
    let mut wanted: HashMap<u64, Vec<usize>> = HashMap::with_capacity(addrs.len());
    for (i, &addr) in addrs.iter().enumerate() {
        let address = RowAddress::new_from_u64(addr);
        let row_id = sequences
            .get(&(address.fragment_id() as u64))
            .and_then(|sequence| sequence.get(address.row_offset() as usize))
            .ok_or_else(|| {
                Error::internal(format!(
                    "overlaid row {address} has no stable row id in the fragment a compaction \
                     rewrote"
                ))
            })?;
        wanted.entry(row_id).or_default().push(i);
    }
    let mut translated = vec![None; addrs.len()];
    for new in &group.new_fragments {
        let sequence = load_row_id_sequence(dataset, new).await?;
        for (offset, row_id) in sequence.iter().enumerate() {
            if let Some(positions) = wanted.get(&row_id) {
                let new_addr = u64::from(RowAddress::new_from_parts(new.id as u32, offset as u32));
                for &i in positions {
                    translated[i] = Some(new_addr);
                }
            }
        }
    }
    Ok(translated)
}

/// Translate by the ordered-compaction rule: the surviving rows of the old
/// fragments, in fragment and row order, fill the new fragments in order. This
/// is the mapping compaction uses to remap indexes when it records no other.
async fn translate_in_order(
    dataset: &Table,
    group: &RewriteGroup,
    addrs: &[u64],
) -> Result<Vec<Option<u64>>> {
    let live = live_source_row_addrs(dataset, &group.old_fragments).await?;
    let written = group
        .new_fragments
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap_or_default() as u64)
        .sum::<u64>();
    if live.len() != written {
        return Err(Error::retryable_commit_conflict_source(
            dataset.manifest.version,
            format!(
                "compacting fragments {:?} left {} live rows but wrote {written}, so a data \
                 overlay cannot follow its rows; write the overlay again against the new \
                 fragments",
                group.old_fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
                live.len()
            )
            .into(),
        ));
    }
    let mapping = transpose_row_addrs(live, &group.old_fragments, &group.new_fragments);
    Ok(addrs
        .iter()
        .map(|addr| mapping.get(addr).copied().flatten())
        .collect())
}

fn add_descendant_ids(field: &Field, out: &mut HashSet<i32>) {
    out.insert(field.id);
    for child in &field.children {
        add_descendant_ids(child, out);
    }
}

/// The declared input fields and every field nested under one in any of
/// `schemas`: the read version's, so a child dropped since still counts, and
/// the latest.
pub(super) fn input_field_ids(
    input_fields: &[i32],
    schemas: &[&lance_core::datatypes::Schema],
) -> HashSet<i32> {
    let mut ids = input_fields.iter().copied().collect::<HashSet<_>>();
    for schema in schemas {
        for &id in input_fields {
            if let Some(field) = schema.field_by_id(id) {
                add_descendant_ids(field, &mut ids);
            }
        }
    }
    ids
}

fn field_ids(field: &Field) -> HashSet<i32> {
    let mut ids = HashSet::new();
    add_descendant_ids(field, &mut ids);
    ids
}

/// The top-level fields an overlay file holds values for, with each one's
/// position in `data_file.fields`. `None` when a field was tombstoned in part,
/// which the rebuild cannot carry over.
fn overlay_top_fields<'s>(
    overlay: &DataOverlayFile,
    schema: &'s lance_core::datatypes::Schema,
) -> Option<Vec<(&'s Field, usize)>> {
    let fields = &overlay.data_file.fields;
    let held = fields
        .iter()
        .copied()
        .filter(|&id| id != TOMBSTONE_FIELD_ID)
        .collect::<HashSet<_>>();
    let has_tombstones = fields.contains(&TOMBSTONE_FIELD_ID);
    let mut tops = Vec::new();
    let mut claimed = HashSet::new();
    for top in &schema.fields {
        let ids = field_ids(top);
        // A file may list a struct's leaves without the struct itself; every
        // field under a top-level column shares its coverage, so any held id
        // gives the column's position.
        let Some(position) = fields.iter().position(|id| ids.contains(id)) else {
            continue;
        };
        // A column is staged whole: only a tombstone can have taken part of it.
        if has_tombstones && !leaf_ids(top).iter().all(|id| held.contains(id)) {
            return None;
        }
        claimed.extend(ids);
        tops.push((top, position));
    }
    // Every live id must belong to a whole top-level field the file holds.
    held.iter().all(|id| claimed.contains(id)).then_some(tops)
}

fn leaf_ids(field: &Field) -> Vec<i32> {
    if field.children.is_empty() {
        vec![field.id]
    } else {
        field.children.iter().flat_map(leaf_ids).collect()
    }
}

fn retryable_rebuild_err(dataset: &Table, fragment_id: u64, reason: &str) -> Error {
    Error::retryable_commit_conflict_source(
        dataset.manifest.version,
        format!(
            "the data overlay on fragment {fragment_id} cannot be rebased: {reason}; write the \
             overlay again against the latest version"
        )
        .into(),
    )
}

impl TransactionRebase<'_> {
    /// Replay the commits since the read version over the overlay's covered
    /// rows, rebuild the overlay files that must change, and record what
    /// happened in the transaction's [`DataOverlayRebase`].
    pub(super) async fn finish_data_overlay(self, dataset: &Table) -> Result<Transaction> {
        let Self {
            transaction,
            initial_fragments,
            overlay_events,
            read_schema,
            ..
        } = self;
        let (groups, input_fields, prior) = match transaction.operation {
            Operation::DataOverlay {
                groups,
                input_fields,
                rebase,
            } => (groups, input_fields, rebase),
            other => return Err(wrong_operation_err(&other)),
        };
        let latest_read_version = dataset.manifest.version;
        if overlay_events.is_empty() {
            return Ok(Transaction {
                read_version: latest_read_version,
                operation: Operation::DataOverlay {
                    groups,
                    input_fields,
                    rebase: prior,
                },
                ..transaction
            });
        }

        let schemas = read_schema
            .iter()
            .chain(std::iter::once(dataset.schema()))
            .collect::<Vec<_>>();
        let inputs = input_field_ids(&input_fields, &schemas);
        let mut coverage_by_fragment: BTreeMap<u64, RoaringBitmap> = BTreeMap::new();
        for group in &groups {
            *coverage_by_fragment.entry(group.fragment_id).or_default() |=
                overlay_group_coverage(group);
        }
        let initial = coverage_by_fragment
            .keys()
            .filter_map(|id| Some((*id, initial_fragments.get(id)?.0.clone())))
            .collect();
        let mut replay = Replay {
            dataset,
            rows: coverage_by_fragment
                .iter()
                .map(|(&fragment_id, coverage)| {
                    (fragment_id, CoveredRows::new(fragment_id, coverage))
                })
                .collect(),
            deletions: HashMap::new(),
            initial,
            inputs,
            ledgers: HashMap::new(),
        };
        for event in &overlay_events {
            replay.apply(event).await?;
        }

        let prior = prior.map(|prior| *prior);
        let origin_of = |addr: u64| {
            prior
                .as_ref()
                .and_then(|prior| prior.moved_rows.get(&addr).copied())
                .unwrap_or(addr)
        };
        let mut report = prior.clone().unwrap_or_else(|| DataOverlayRebase {
            read_version: transaction.read_version,
            ..Default::default()
        });
        let mut moved_rows = HashMap::new();
        for (&source, rows) in &replay.rows {
            for (i, &offset) in rows.offsets.iter().enumerate() {
                let start = u64::from(RowAddress::new_from_parts(source as u32, offset));
                let origin = origin_of(start);
                match rows.fate[i] {
                    RowFate::Live => {
                        if rows.current[i] != origin {
                            moved_rows.insert(rows.current[i], origin);
                        }
                    }
                    RowFate::Deleted => {
                        report.deleted_rows.insert(origin);
                    }
                    RowFate::Replaced => {
                        report.replaced_rows.insert(origin);
                    }
                    RowFate::Conflicting => {
                        report.conflicting_rows.insert(origin);
                    }
                }
            }
        }
        report.rows_translated = moved_rows.len() as u64;
        report.moved_rows = Arc::new(moved_rows);

        let live_fragments = dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.id)
            .collect::<HashSet<_>>();
        let table = Arc::new(dataset.clone());
        let mut rebased_groups = Vec::with_capacity(groups.len());
        for group in groups {
            let rows = &replay.rows[&group.fragment_id];
            let unchanged = live_fragments.contains(&group.fragment_id)
                && rows.fate.iter().all(|&fate| fate != RowFate::Conflicting)
                && rows
                    .offsets
                    .iter()
                    .zip(&rows.current)
                    .all(|(&offset, &addr)| {
                        addr == u64::from(RowAddress::new_from_parts(
                            group.fragment_id as u32,
                            offset,
                        ))
                    });
            if unchanged {
                rebased_groups.push(group);
                continue;
            }
            let Some((source_fragment, _)) = initial_fragments.get(&group.fragment_id) else {
                return Err(retryable_rebuild_err(
                    dataset,
                    group.fragment_id,
                    "its fragment is missing at the read version",
                ));
            };
            for overlay in &group.overlays {
                let (rebuilt, bytes) =
                    rebuild_overlay(&table, source_fragment, overlay, rows, group.fragment_id)
                        .await?;
                report.bytes_written += bytes;
                rebased_groups.extend(rebuilt);
            }
        }

        let rebase = (!report.is_empty()).then(|| Box::new(report));
        Ok(Transaction {
            read_version: latest_read_version,
            operation: Operation::DataOverlay {
                groups: rebased_groups,
                input_fields,
                rebase,
            },
            ..transaction
        })
    }
}

/// Write `overlay`'s values for its live rows to new overlay files on the
/// fragments those rows now live in. Returns the new groups and the bytes written.
async fn rebuild_overlay(
    table: &Arc<Table>,
    source_fragment: &Fragment,
    overlay: &DataOverlayFile,
    rows: &CoveredRows,
    fragment_id: u64,
) -> Result<(Vec<DataOverlayGroup>, u64)> {
    let schema = table.schema();
    let tops = overlay_top_fields(overlay, schema).ok_or_else(|| {
        retryable_rebuild_err(
            table,
            fragment_id,
            "one of its overlay files holds a partly tombstoned field",
        )
    })?;
    if tops.is_empty() {
        return Ok((Vec::new(), 0));
    }

    // Per field: the ranks of its live values, ascending, and where each goes.
    struct FieldMoves {
        ranks: Vec<u32>,
        targets: BTreeMap<u64, Vec<(u32, usize)>>,
    }
    let mut moves = Vec::with_capacity(tops.len());
    for &(_, position) in &tops {
        let coverage = overlay.coverage_for_field(position)?;
        let mut ranks = Vec::new();
        let mut targets: BTreeMap<u64, Vec<(u32, usize)>> = BTreeMap::new();
        for (rank, offset) in coverage.iter().enumerate() {
            let Some(i) = rows.position(offset) else {
                continue;
            };
            if rows.fate[i] != RowFate::Live {
                continue;
            }
            let address = RowAddress::new_from_u64(rows.current[i]);
            targets
                .entry(address.fragment_id() as u64)
                .or_default()
                .push((address.row_offset(), ranks.len()));
            ranks.push(rank as u32);
        }
        for entries in targets.values_mut() {
            entries.sort_unstable();
        }
        moves.push(FieldMoves { ranks, targets });
    }

    let projection = schema.project_by_ids(
        &tops.iter().map(|(top, _)| top.id).collect::<Vec<_>>(),
        true,
    );
    let source = FileFragment::new(table.clone(), source_fragment.clone());
    let reader = source
        .open_reader(
            &overlay.data_file,
            Some(&projection),
            &FragReadConfig::default(),
            None,
        )
        .await?
        .ok_or_else(|| {
            retryable_rebuild_err(table, fragment_id, "its overlay file could not be opened")
        })?;
    let mut values = Vec::with_capacity(tops.len());
    for ((top, _), field_moves) in tops.iter().zip(&moves) {
        let field_projection = Arc::new(schema.project_by_ids(&[top.id], true));
        values.push(
            fetch_overlay_values(reader.as_ref(), field_projection, &field_moves.ranks).await?,
        );
    }

    let target_fragments = moves
        .iter()
        .flat_map(|field_moves| field_moves.targets.keys().copied())
        .collect::<BTreeSet<_>>();
    let mut groups = Vec::with_capacity(target_fragments.len());
    let mut bytes = 0u64;
    for target in target_fragments {
        let Some(target_fragment) = table.get_fragment(target as usize) else {
            return Err(retryable_rebuild_err(
                table,
                fragment_id,
                &format!("its rows moved to fragment {target}, which no longer exists"),
            ));
        };
        let mut writer = target_fragment
            .write_overlay(&projection)
            .await
            .map_err(Error::from)?;
        for (((top, _), field_moves), field_values) in tops.iter().zip(&moves).zip(&values) {
            let Some(entries) = field_moves.targets.get(&target) else {
                continue;
            };
            let addrs: ArrayRef = Arc::new(UInt64Array::from(
                entries
                    .iter()
                    .map(|&(offset, _)| {
                        u64::from(RowAddress::new_from_parts(target as u32, offset))
                    })
                    .collect::<Vec<_>>(),
            ));
            let indices = UInt32Array::from(
                entries
                    .iter()
                    .map(|&(_, index)| index as u32)
                    .collect::<Vec<_>>(),
            );
            let column = take(field_values.as_ref(), &indices, None)?;
            let batch = RecordBatch::try_from_iter_with_nullable([
                (ROW_ADDR, addrs, true),
                (top.name.as_str(), column, true),
            ])?;
            writer.write_batch(&batch).await.map_err(Error::from)?;
        }
        if let Some(group) = writer.finish().await.map_err(Error::from)? {
            bytes += group
                .overlays
                .iter()
                .filter_map(|overlay| overlay.data_file.file_size_bytes.get())
                .map(|size| size.get())
                .sum::<u64>();
            groups.push(group);
        }
    }
    Ok((groups, bytes))
}
