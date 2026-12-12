// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Transaction-level fragment move extraction for row-id-domain indices on
//! stable-row-id tables.
//!
//! Non-deferred compactions (`Operation::Rewrite`) and pure row-moving updates
//! (`Operation::Update` in `RewriteRows` mode) can add new fragment IDs to a
//! row-id-domain index's `fragment_bitmap` without advancing `dataset_version`.
//! This module extracts those moves from committed transactions so freshness
//! checks can trace each added fragment back to the build snapshot and verify
//! that no indexed field changed across any hop.

use std::collections::{BTreeMap, HashSet};

use lance_core::datatypes::Schema as LanceSchema;
use lance_core::{Error, Result};
use lance_table::format::overlay::staleness::field_affects_index;
use lance_table::format::{Fragment, RowIdMeta};
use lance_table::rowids::read_row_ids;
use lance_table::transaction::{Operation, UpdateMode};

use super::{History, TableVersion};

/// A fragment move committed at a single version that can legitimately add
/// fragments to a row-id-domain index's `fragment_bitmap` without bumping
/// `dataset_version`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowIdFragmentMove {
    /// Fragments from which the moved rows originated.
    pub(crate) old_frags: Vec<u32>,
    /// Committed IDs of the fragments produced by this move.
    pub(crate) new_frags: Vec<u32>,
    /// Field IDs modified by this move (empty for `Rewrite`).
    pub(crate) modified_fields: Vec<i32>,
    /// Whether `old_frags` were retired by this move (`true` for `Rewrite`,
    /// `false` for `Update` where updated fragments can stay live).
    pub(crate) retires_old_frags: bool,
}

fn resolve_fragment_id(fragment: &Fragment, next_fragment_id: &mut u64) -> u32 {
    if fragment.id == 0 {
        let assigned = *next_fragment_id;
        *next_fragment_id += 1;
        assigned as u32
    } else {
        fragment.id as u32
    }
}

/// Mirrors `Transaction::collect_pure_rewrite_row_update_frags_ids`: a
/// fragment in a `RewriteRows` `Update` transaction is a pure update fragment
/// only when every physical row already carries a pre-existing row ID (i.e.
/// it contains no newly inserted rows).
fn is_pure_rewrite_row_update_fragment(fragment: &Fragment) -> Result<bool> {
    let physical_rows = fragment
        .physical_rows
        .ok_or_else(|| Error::internal("Fragment does not have physical rows"))?
        as u64;
    let Some(row_id_meta) = &fragment.row_id_meta else {
        return Ok(false);
    };
    let existing_row_count = match row_id_meta {
        RowIdMeta::Inline(data) => read_row_ids(data)?.len() as u64,
        // A spilled sequence covers every physical row.
        RowIdMeta::Column => physical_rows,
    };
    Ok(existing_row_count == physical_rows)
}

/// Extract row-id-domain fragment moves from a committed `Operation`,
/// resolving provisional fragment IDs (`0`) against `next_fragment_id` (the
/// prior manifest's `max_fragment_id() + 1`).
pub(super) fn extract_row_id_fragment_moves(
    operation: &Operation,
    mut next_fragment_id: u64,
) -> Result<Vec<RowIdFragmentMove>> {
    match operation {
        Operation::Rewrite { groups, .. } => {
            let mut moves = Vec::with_capacity(groups.len());
            for group in groups {
                let old_frags: Vec<u32> = group
                    .old_fragments
                    .iter()
                    .map(|frag| frag.id as u32)
                    .collect();
                let new_frags: Vec<u32> = group
                    .new_fragments
                    .iter()
                    .map(|frag| resolve_fragment_id(frag, &mut next_fragment_id))
                    .collect();
                if !old_frags.is_empty() && !new_frags.is_empty() {
                    moves.push(RowIdFragmentMove {
                        old_frags,
                        new_frags,
                        modified_fields: Vec::new(),
                        retires_old_frags: true,
                    });
                }
            }
            Ok(moves)
        }
        Operation::Update {
            update_mode: Some(UpdateMode::RewriteRows),
            removed_fragment_ids,
            updated_fragments,
            new_fragments,
            fields_for_preserving_frag_bitmap,
            fields_modified,
            ..
        } => {
            let mut seen_old =
                HashSet::with_capacity(removed_fragment_ids.len() + updated_fragments.len());
            let old_frags: Vec<u32> = removed_fragment_ids
                .iter()
                .copied()
                .chain(updated_fragments.iter().map(|frag| frag.id))
                .map(|id| id as u32)
                .filter(|id| seen_old.insert(*id))
                .collect();
            if old_frags.is_empty() {
                return Ok(Vec::new());
            }

            let mut pure_new_frags = Vec::with_capacity(new_fragments.len());
            for fragment in new_fragments {
                // Advance `next_fragment_id` for every provisional fragment so
                // later pure fragments receive the exact committed IDs.
                let committed_id = resolve_fragment_id(fragment, &mut next_fragment_id);
                if is_pure_rewrite_row_update_fragment(fragment)? {
                    pure_new_frags.push(committed_id);
                }
            }
            if pure_new_frags.is_empty() {
                return Ok(Vec::new());
            }

            let modified_fields: Vec<i32> = fields_for_preserving_frag_bitmap
                .iter()
                .chain(fields_modified.iter())
                .filter_map(|id| i32::try_from(*id).ok())
                .collect();

            Ok(vec![RowIdFragmentMove {
                old_frags,
                new_frags: pure_new_frags,
                modified_fields,
                retires_old_frags: false,
            }])
        }
        _ => Ok(Vec::new()),
    }
}

/// Whether `mv` modifies any field that `indexed_fields` depends on under
/// `schema`.
pub(super) fn move_affects_indexed_fields(
    mv: &RowIdFragmentMove,
    indexed_fields: &[i32],
    schema: &LanceSchema,
) -> bool {
    mv.modified_fields
        .iter()
        .any(|field_id| field_affects_index(*field_id, indexed_fields, schema))
}

/// Collect valid row-id-domain fragment moves committed in
/// `(min_build_version + 1)..=current_version`, keyed by commit version.
///
/// Only contiguous commits whose immediate predecessor snapshot is retained
/// are considered; a cleaned-up version breaks the chain so provenance never
/// skips unverified history.
pub(super) async fn collect_row_id_moves_by_version<T: TableVersion>(
    history: &mut History<'_, T>,
    min_build_version: u64,
    indexed_fields: &[i32],
) -> Result<BTreeMap<u64, Vec<RowIdFragmentMove>>> {
    let current_version = history.table.manifest().version;
    let versions: Vec<u64> = history
        .retained
        .iter()
        .copied()
        .filter(|&v| v > min_build_version && v <= current_version)
        .collect();
    let mut moves_by_version: BTreeMap<u64, Vec<RowIdFragmentMove>> = BTreeMap::new();
    for version in versions {
        let Some(before) = history.at(version - 1).await? else {
            continue;
        };
        let next_fragment_id = before
            .manifest()
            .max_fragment_id()
            .map(|id| id + 1)
            .unwrap_or(0);
        let schema = before.manifest().schema.clone();
        let moves = history
            .table
            .row_id_fragment_moves(version, next_fragment_id)
            .await?
            .into_iter()
            .filter(|mv| !move_affects_indexed_fields(mv, indexed_fields, &schema))
            .collect::<Vec<_>>();
        if !moves.is_empty() {
            moves_by_version.insert(version, moves);
        }
    }
    Ok(moves_by_version)
}
