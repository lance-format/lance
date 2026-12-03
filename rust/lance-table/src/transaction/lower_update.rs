// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Restate a staged merge-insert [`Operation::Update`] as Transaction V2
//! actions, so a writer can commit it together with actions of its own.

use std::collections::HashMap;

use lance_core::{Error, Result};

use super::Operation;
use super::UpdateMode;
use super::action::{
    Action, AddDataFile, AddFragment, AssertUniqueKeys, FieldRef, Ref, RemoveFragment,
    SetDeletionFile, UpdateCompactedSsTables,
};
use crate::format::key_existence::KeyExistenceFilter;
use crate::format::{DataFile, DeletionFile, Fragment, Manifest};

/// A merge-insert update restated as actions.
#[derive(Debug, Clone)]
pub struct UpdateActions {
    pub actions: Vec<Action>,
    /// The ref each of the update's new fragments is added at, in the order of
    /// its `new_fragments`, for later actions of the same operation to name.
    pub new_fragments: Vec<Ref>,
}

/// Restate `operation`, an update staged against `read`, as actions that
/// commit the same change.
///
/// Only a row-rewriting update on a table without stable row ids is supported:
/// moved rows keep their `created_at` version and index coverage through logic
/// that runs at manifest build, which no action expresses yet. Anything else is
/// rejected with [`Error::NotSupported`], and the caller commits the update as
/// is.
pub fn lower_update(operation: &Operation, read: &Manifest) -> Result<UpdateActions> {
    let Operation::Update {
        removed_fragment_ids,
        updated_fragments,
        new_fragments,
        fields_modified,
        compacted_sstables,
        mem_wal_dir_id,
        fields_for_preserving_frag_bitmap: _,
        update_mode,
        inserted_rows_filter,
        updated_fragment_offsets,
    } = operation
    else {
        return Err(Error::invalid_input(format!(
            "only an Update can be lowered, not {operation}"
        )));
    };
    if read.uses_stable_row_ids() {
        return Err(not_supported(
            "the table has stable row ids, whose moved rows keep their created_at versions \
             through logic no action expresses yet",
        ));
    }
    if matches!(update_mode, Some(UpdateMode::RewriteColumns))
        || !fields_modified.is_empty()
        || updated_fragment_offsets.is_some()
    {
        return Err(not_supported("the update rewrites columns in place"));
    }

    let mut actions = Vec::new();
    for id in removed_fragment_ids {
        actions.push(Action::RemoveFragment(RemoveFragment {
            fragment: Ref::Committed(*id),
            data_change: true,
        }));
    }

    let read_fragments: HashMap<u64, &Fragment> =
        read.fragments.iter().map(|f| (f.id, f)).collect();
    for updated in updated_fragments {
        let before = read_fragments.get(&updated.id).ok_or_else(|| {
            Error::invalid_input(format!(
                "the update changes fragment {}, which the read version does not have",
                updated.id
            ))
        })?;
        if updated.files != before.files || updated.physical_rows != before.physical_rows {
            return Err(not_supported(&format!(
                "the update changes more than fragment {}'s deletion file",
                updated.id
            )));
        }
        if updated.deletion_file == before.deletion_file {
            continue;
        }
        let Some(after) = &updated.deletion_file else {
            return Err(not_supported(&format!(
                "the update clears fragment {}'s deletion file",
                updated.id
            )));
        };
        actions.push(Action::SetDeletionFile(SetDeletionFile {
            fragment: Ref::Committed(updated.id),
            deletion_file: DeletionFile {
                base_id: None,
                ..after.clone()
            },
            data_change: true,
            base: after.base_id.map(|base| Ref::Committed(base.into())),
        }));
    }

    let mut new_refs = Vec::with_capacity(new_fragments.len());
    for (token, fragment) in new_fragments.iter().enumerate() {
        let id = Ref::Local(u32::try_from(token).map_err(|_| {
            Error::invalid_input("the update adds more fragments than local refs can name")
        })?);
        if fragment.deletion_file.is_some()
            || !fragment.overlays.is_empty()
            || fragment.row_id_meta.is_some()
            || fragment.last_updated_at_version_meta.is_some()
            || fragment.created_at_version_meta.is_some()
            || fragment.clustering_id.is_some()
            || !fragment.metadata.is_empty()
        {
            return Err(not_supported(
                "a new fragment carries a deletion file, overlays, row lineage, a clustering id \
                 or metadata, which an added fragment cannot",
            ));
        }
        let physical_rows = fragment
            .physical_rows
            .ok_or_else(|| Error::invalid_input("a new fragment has no physical row count"))?;
        actions.push(Action::AddFragment(AddFragment {
            id,
            physical_rows: physical_rows as u64,
            row_id_meta: None,
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            data_change: true,
        }));
        for file in &fragment.files {
            actions.push(Action::AddDataFile(add_data_file(id, file)));
        }
        new_refs.push(id);
    }

    if let Some(filter) = inserted_rows_filter
        && !filter.field_ids.is_empty()
    {
        actions.push(Action::AssertUniqueKeys(AssertUniqueKeys {
            key_fields: filter
                .field_ids
                .iter()
                .map(|id| FieldRef::Committed(*id))
                .collect(),
            filter: KeyExistenceFilter {
                field_ids: Vec::new(),
                ..filter.clone()
            },
        }));
    }

    if !compacted_sstables.is_empty() || mem_wal_dir_id.is_some() {
        actions.push(Action::UpdateCompactedSsTables(UpdateCompactedSsTables {
            compacted_sstables: compacted_sstables.clone(),
            mem_wal_dir_id: mem_wal_dir_id.clone(),
            sstable_source: None,
        }));
    }

    Ok(UpdateActions {
        actions,
        new_fragments: new_refs,
    })
}

fn add_data_file(fragment: Ref, file: &DataFile) -> AddDataFile {
    AddDataFile {
        fragment,
        file: DataFile {
            fields: Vec::<i32>::new().into(),
            base_id: None,
            ..file.clone()
        },
        field_ids: file
            .fields
            .iter()
            .map(|id| FieldRef::Committed(*id))
            .collect(),
        data_change: true,
        base: file.base_id.map(|base| Ref::Committed(base.into())),
    }
}

fn not_supported(reason: &str) -> Error {
    Error::not_supported(format!(
        "this update cannot be restated as actions: {reason}"
    ))
}
