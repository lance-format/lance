// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The commits that landed after a pending transaction read, seen as one
//! change of state, and the check of a pending [`Footprint`] against it.

use super::column_group::{self, GroupStateSummary};
use super::{ConfigMap, Conflict, ConflictCause, Footprint, Forbid, Part, Rebase, Verdict};
use crate::format::clustering::same_field_type_identity;
use crate::format::overlay::DataOverlayFile;
use crate::format::overlay::staleness::field_affects_index;
use crate::format::{DataFile, DeletionFile, Fragment, Manifest, RowDatasetVersionMeta, RowIdMeta};
use crate::transaction::action::apply::TOMBSTONED_FIELD;
use lance_core::datatypes::{Field, LogicalType};
#[cfg(test)]
use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

/// What changed between the manifest `since` and the latest one, and the
/// footprints of the transactions committed in between.
///
/// `since` is the manifest the pending transaction read, or on a retry the
/// previous attempt's latest, since the commits before it were already
/// checked.
pub struct Window<'a> {
    since: &'a Manifest,
    latest: &'a Manifest,
    committed: Vec<Footprint>,
    /// Committed fields any commit in the window removed. One may be back in
    /// the latest schema under the same id, reused by a field added since.
    removed_fields: HashSet<i32>,
    /// Committed fragments whose deletion file changed in the window.
    modified_deletions: OnceLock<HashSet<u64>>,
    /// The column-group state at each end of the window, computed once when a
    /// group part asks. All group summaries come from the root manifests, so
    /// no group object is ever loaded here.
    column_group_set: OnceLock<(GroupStateSummary, GroupStateSummary)>,
    /// How many fragments the check looked up, so a test can pin that the
    /// cost follows what the transactions touch rather than the table.
    #[cfg(test)]
    fragment_lookups: Cell<usize>,
}

impl<'a> Window<'a> {
    /// The change from `since` to `latest`, made by the transactions whose
    /// footprints are `committed`.
    pub fn new(since: &'a Manifest, latest: &'a Manifest, mut committed: Vec<Footprint>) -> Self {
        // A committed footprint is stated against `since`, not the manifest
        // it read, so a field an earlier commit removed looks removed by every
        // later one too, and one an earlier commit added looks added. Each
        // keeps only its own. An add that names no id may be any later
        // commit's apparent add, so from one on, adds stay as stated.
        let mut removed_before = HashSet::new();
        let mut added_before = HashSet::new();
        let mut unnamed_add_before = false;
        for footprint in &mut committed {
            let did = &mut footprint.did;
            did.removed_fields
                .retain(|field| !removed_before.contains(field));
            removed_before.extend(did.removed_fields.iter().copied());
            if !unnamed_add_before && !did.added_fields.is_empty() {
                did.added_fields
                    .retain(|field| !added_before.contains(field));
                did.adds_field = !did.added_fields.is_empty();
            }
            added_before.extend(did.added_fields.iter().copied());
            unnamed_add_before |= did.adds_field && did.added_fields.is_empty();
        }
        Self {
            since,
            latest,
            committed,
            removed_fields: removed_before,
            modified_deletions: OnceLock::new(),
            column_group_set: OnceLock::new(),
            #[cfg(test)]
            fragment_lookups: Cell::new(0),
        }
    }

    fn modified_deletions(&self) -> &HashSet<u64> {
        self.modified_deletions.get_or_init(|| {
            let total: usize = self
                .committed
                .iter()
                .map(|footprint| footprint.did.modified_deletions.len())
                .sum();
            if total == 0 {
                return HashSet::new();
            }
            let mut modified = HashSet::with_capacity(total);
            for footprint in &self.committed {
                modified.extend(footprint.did.modified_deletions.iter().copied());
            }
            modified
        })
    }

    /// The column-group state at each end of the window.
    fn column_group_set(&self) -> &(GroupStateSummary, GroupStateSummary) {
        self.column_group_set.get_or_init(|| {
            (
                column_group::group_state_summary(self.since),
                column_group::group_state_summary(self.latest),
            )
        })
    }

    /// Fragment `id` in `manifest`, counted in tests.
    fn fragment<'m>(&self, manifest: &'m Manifest, id: u64) -> Option<&'m Fragment> {
        #[cfg(test)]
        self.fragment_lookups.set(self.fragment_lookups.get() + 1);
        manifest.fragment_by_id(id)
    }

    #[cfg(test)]
    pub(super) fn fragment_lookups(&self) -> usize {
        self.fragment_lookups.get()
    }

    /// Whether `part` differs between the `since` and the latest manifest.
    pub(super) fn changed(&self, part: &Part) -> bool {
        let (since, latest) = (self.since, self.latest);
        match part {
            Part::FragmentExists(id) => {
                self.fragment(since, *id).is_some() != self.fragment(latest, *id).is_some()
            }
            Part::DataFiles(id) | Part::Overlays(id) | Part::RowVersions(id) => {
                self.piece_changed(*id, part)
            }
            Part::Deletions(id) => {
                self.modified_deletions().contains(id) || self.piece_changed(*id, part)
            }
            Part::FieldData { fragment, field } => {
                self.fragment(since, *fragment).map(|f| backing(f, *field))
                    != self.fragment(latest, *fragment).map(|f| backing(f, *field))
            }
            Part::Cells { fragment, field } => {
                self.fragment(since, *fragment)
                    .map(|f| (backing(f, *field), overlays_over(f, *field)))
                    != self
                        .fragment(latest, *fragment)
                        .map(|f| (backing(f, *field), overlays_over(f, *field)))
            }
            Part::IndexedFieldData { fragment, field } => {
                let (Some(was), Some(now)) = (
                    self.fragment(since, *fragment).map(|f| self.live(f)),
                    self.fragment(latest, *fragment).map(|f| self.live(f)),
                ) else {
                    return false;
                };
                [&since.schema, &latest.schema].into_iter().any(|schema| {
                    schema
                        .fields_pre_order()
                        .filter(|related| field_affects_index(related.id, &[*field], schema))
                        .any(|related| backing(&was, related.id) != backing(&now, related.id))
                })
            }
            Part::FieldExists(id) => {
                self.removed_fields.contains(id)
                    || since.schema.field_by_id(*id).is_some()
                        != latest.schema.field_by_id(*id).is_some()
            }
            Part::FieldDefinition(id) => {
                // A new field can reuse both the old id and its exact definition.
                self.removed_fields.contains(id)
                    || since.schema.field_by_id(*id).map(definition)
                        != latest.schema.field_by_id(*id).map(definition)
            }
            Part::FieldTypeIdentity(id) => match (
                since.schema.field_by_id(*id),
                latest.schema.field_by_id(*id),
            ) {
                (None, None) => false,
                (Some(_), Some(_)) => !same_field_type_identity(&since.schema, &latest.schema, *id),
                _ => true,
            },
            Part::NewRowSchema => {
                let was: HashMap<i32, &Field> = since
                    .schema
                    .fields_pre_order()
                    .map(|field| (field.id, field))
                    .collect();
                latest
                    .schema
                    .fields_pre_order()
                    .any(|field| match was.get(&field.id) {
                        Some(was) => was.nullable && !field.nullable,
                        None => !field.nullable || was.contains_key(&field.parent_id),
                    })
            }
            // Schema equality compares fields, their metadata included, but
            // not the schema's own metadata.
            Part::Schema => {
                since.schema != latest.schema || since.schema.metadata != latest.schema.metadata
            }
            Part::Fragments => {
                !std::sync::Arc::ptr_eq(&since.fragments, &latest.fragments)
                    && since.fragments != latest.fragments
            }
            Part::MapEntry { map, key } => {
                map_of(since, map).and_then(|entries| entries.get(key))
                    != map_of(latest, map).and_then(|entries| entries.get(key))
            }
            Part::Map(map) => map_of(since, map) != map_of(latest, map),
            Part::BaseName(name) => {
                let named = |manifest: &Manifest| {
                    manifest
                        .base_paths
                        .values()
                        .any(|base| base.name.as_ref() == Some(name))
                };
                named(since) != named(latest)
            }
            Part::BaseLocation(path) => {
                let located = |manifest: &Manifest| {
                    manifest.base_paths.values().any(|base| &base.path == path)
                };
                located(since) != located(latest)
            }
            Part::ColumnGroupSet => {
                let (since_state, latest_state) = self.column_group_set();
                since_state != latest_state
            }
            Part::ColumnGroupName => {
                column_group::group_name_keys(since) != column_group::group_name_keys(latest)
            }
            Part::ColumnGroupDefinition(group_id) => {
                column_group::definition_summary(since, *group_id)
                    != column_group::definition_summary(latest, *group_id)
            }
            Part::ColumnGroupData(group_id) => {
                column_group::group_data_summary(since, *group_id)
                    != column_group::group_data_summary(latest, *group_id)
            }
            Part::ColumnGroupFieldData(field) => {
                column_group::group_field_data_summary(since, *field)
                    != column_group::group_field_data_summary(latest, *field)
            }
        }
    }

    /// `fragment` with the latest schema's dropped fields tombstoned and
    /// emptied files pruned, as the drop itself does to every fragment, so
    /// the drop does not count as a write of the fragment.
    fn live(&self, fragment: &Fragment) -> Fragment {
        let schema = &self.latest.schema;
        let is_live = |field: &i32| *field >= 0 && schema.field_by_id(*field).is_some();
        let tombstone_dead = |fields: &[i32]| -> Vec<i32> {
            fields
                .iter()
                .map(|field| {
                    if is_live(field) {
                        *field
                    } else {
                        TOMBSTONED_FIELD
                    }
                })
                .collect()
        };
        let mut live = fragment.clone();
        for file in &mut live.files {
            file.fields = tombstone_dead(&file.fields).into();
        }
        live.files.retain(|file| file.fields.iter().any(is_live));
        for overlay in &mut live.overlays {
            overlay.data_file.fields = tombstone_dead(&overlay.data_file.fields).into();
        }
        live.overlays
            .retain(|overlay| overlay.data_file.fields.iter().any(is_live));
        live
    }

    /// Whether the piece of fragment `id` that `part` names differs between
    /// the `since` and the latest manifest, or the fragment is in only one.
    fn piece_changed(&self, id: u64, part: &Part) -> bool {
        let live = |manifest: &Manifest| {
            self.fragment(manifest, id)
                .map(|fragment| self.live(fragment))
        };
        let (since, latest) = (live(self.since), live(self.latest));
        let (Some(since), Some(latest)) = (&since, &latest) else {
            return since.is_some() != latest.is_some();
        };
        let (since, latest) = (Pieces::of(since), Pieces::of(latest));
        match part {
            Part::DataFiles(_) => since.data_files != latest.data_files,
            Part::Overlays(_) => since.overlays != latest.overlays,
            Part::RowVersions(_) => since.row_versions != latest.row_versions,
            Part::Deletions(_) => since.deletions != latest.deletions,
            _ => unreachable!("{part:?} is not a piece of a fragment"),
        }
    }
}

/// A fragment split into what each of the fragment parts compares.
/// Destructured without `..`, so a field added to [`Fragment`] has to be
/// placed in one.
struct Pieces<'f> {
    data_files: (
        &'f [DataFile],
        Option<usize>,
        Option<u32>,
        &'f HashMap<String, String>,
    ),
    overlays: &'f [DataOverlayFile],
    row_versions: (
        &'f Option<RowIdMeta>,
        &'f Option<RowDatasetVersionMeta>,
        &'f Option<RowDatasetVersionMeta>,
    ),
    deletions: &'f Option<DeletionFile>,
}

impl<'f> Pieces<'f> {
    fn of(fragment: &'f Fragment) -> Self {
        let Fragment {
            id: _,
            files,
            overlays,
            deletion_file,
            row_id_meta,
            physical_rows,
            last_updated_at_version_meta,
            created_at_version_meta,
            clustering_id,
            metadata,
        } = fragment;
        Self {
            data_files: (files, *physical_rows, *clustering_id, metadata),
            overlays,
            row_versions: (
                row_id_meta,
                created_at_version_meta,
                last_updated_at_version_meta,
            ),
            deletions: deletion_file,
        }
    }
}

impl Footprint {
    /// What it takes for this transaction, pending, to land at the end of
    /// `window`.
    pub fn check(&self, window: &Window<'_>) -> Verdict {
        match self.conflict_in(window) {
            None => Verdict::Compatible(Rebase {
                dropped_fields: window.removed_fields.clone(),
            }),
            Some(conflict) => Verdict::Conflict(conflict),
        }
    }

    /// Why this transaction cannot land at the end of `window`, if it cannot.
    ///
    /// Checks every part and forbid, which a compatible transaction costs
    /// anyway, so every conflicting step is found. An opaque committed
    /// transaction is blamed only when nothing the manifests show explains
    /// the conflict.
    fn conflict_in(&self, window: &Window<'_>) -> Option<Conflict> {
        if self.did.opaque {
            return Some(Conflict {
                steps: self.opaque_step.into_iter().collect(),
                other_steps: 0,
                cause: ConflictCause::Unstated,
                committed: (window.committed.len() == 1).then_some(0),
            });
        }
        let committed = &window.committed;
        if let Some(index) = committed.iter().position(|theirs| theirs.did.reset_table) {
            return Some(Self::whole_conflict(ConflictCause::TableReset, index));
        }

        let mut steps: BTreeSet<usize> = BTreeSet::new();
        let mut changed: Option<(&Part, &BTreeSet<usize>)> = None;
        for (part, part_steps) in &self.parts {
            if window.changed(part) {
                steps.extend(part_steps);
                changed.get_or_insert((part, part_steps));
            }
        }
        // Compare wide schemas at most once, and only for legacy clustering.
        let has_endpoint_schema_changes = !window.since.uses_non_reusable_field_ids()
            && self
                .forbids
                .iter()
                .any(|(forbid, _)| matches!(forbid, Forbid::LegacySchemaChanges))
            && (window.since.schema != window.latest.schema
                || window.since.schema.metadata != window.latest.schema.metadata);
        let mut collisions = vec![];
        // The commits that did something a forbid names.
        let mut offenders = BTreeSet::new();
        for (index, theirs) in committed.iter().enumerate() {
            for (forbid, step) in &self.forbids {
                if forbid.occurs_in(&theirs.did, window.since, has_endpoint_schema_changes) {
                    steps.extend(*step);
                    offenders.insert(index);
                    collisions.push((forbid.collision(), *step));
                }
            }
        }

        // The cause is given only for the steps it explains; the other
        // conflicting steps are counted.
        let (cause, cause_steps) = match (changed, collisions.first()) {
            (Some((part, part_steps)), _) => {
                (ConflictCause::Changed(part.clone()), part_steps.clone())
            }
            (None, Some((collision, _))) => {
                let collision_steps = collisions
                    .iter()
                    .filter(|(other, _)| other == collision)
                    .filter_map(|(_, step)| *step)
                    .collect();
                (ConflictCause::Collision(collision.clone()), collision_steps)
            }
            (None, None) => {
                return committed
                    .iter()
                    .position(|theirs| theirs.did.opaque)
                    .map(|index| Self::whole_conflict(ConflictCause::CommittedUnstated, index));
            }
        };
        // Name a commit only when it must be at fault: a changed part could be
        // any commit's doing, and an opaque commit trips no forbid.
        let culprit = if committed.len() == 1 {
            Some(0)
        } else if changed.is_none()
            && offenders.len() == 1
            && !committed.iter().any(|theirs| theirs.did.opaque)
        {
            offenders.first().copied()
        } else {
            None
        };
        Some(Conflict {
            other_steps: steps.len() - cause_steps.len(),
            steps: cause_steps.into_iter().collect(),
            cause,
            committed: culprit,
        })
    }

    /// A conflict of the whole transaction with the commit at `index`.
    fn whole_conflict(cause: ConflictCause, index: usize) -> Conflict {
        Conflict {
            steps: vec![],
            other_steps: 0,
            cause,
            committed: Some(index),
        }
    }
}

/// Which file, in which base, and which column in it, backs `field` in
/// `fragment`. A path is relative to its base, so the same path in another
/// base is other bytes.
fn backing(fragment: &Fragment, field: i32) -> Option<(Option<u32>, &str, Option<i32>)> {
    fragment.files.iter().find_map(|file| {
        let position = file
            .fields
            .iter()
            .position(|candidate| *candidate == field)?;
        Some((
            file.base_id,
            file.path.as_str(),
            file.column_indices.get(position).copied(),
        ))
    })
}

/// The overlays over `field` in `fragment`, by path and version.
fn overlays_over(fragment: &Fragment, field: i32) -> Vec<(&str, u64)> {
    fragment
        .overlays
        .iter()
        .filter(|overlay| overlay.data_file.fields.contains(&field))
        .map(|overlay| (overlay.data_file.path.as_str(), overlay.committed_version))
        .collect()
}

/// What a field's definition is, as [`Part::FieldDefinition`] compares it.
pub(super) fn definition(field: &Field) -> (&str, bool, &LogicalType, Vec<i32>) {
    (
        field.name.as_str(),
        field.nullable,
        &field.logical_type,
        field.children.iter().map(|child| child.id).collect(),
    )
}

fn map_of<'m>(manifest: &'m Manifest, map: &ConfigMap) -> Option<&'m HashMap<String, String>> {
    match map {
        ConfigMap::Config => Some(&manifest.config),
        ConfigMap::TableMetadata => Some(&manifest.table_metadata),
        ConfigMap::SchemaMetadata => Some(&manifest.schema.metadata),
        ConfigMap::Field(id) => manifest
            .schema
            .field_by_id(*id)
            .map(|field| &field.metadata),
    }
}
