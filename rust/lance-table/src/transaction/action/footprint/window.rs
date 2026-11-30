// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The commits that landed after a pending transaction read, seen as one
//! change of state, and the check of a pending [`Footprint`] against it.

use super::{Attribution, ConfigMap, Conflict, ConflictCause, Footprint, Part, Verdict};
use crate::format::overlay::DataOverlayFile;
use crate::format::overlay::staleness::field_affects_index;
use crate::format::{DataFile, DeletionFile, Fragment, Manifest, RowDatasetVersionMeta, RowIdMeta};
use crate::transaction::action::apply::TOMBSTONED_FIELD;
use lance_core::datatypes::{Field, LogicalType};
#[cfg(test)]
use std::cell::Cell;
use std::collections::HashMap;

/// What changed between the manifest `since` and the latest one, and the
/// footprints of the transactions committed in between.
///
/// On a first attempt, `since` is the manifest the pending transaction read.
/// On a retry, it is the previous attempt's latest manifest: the commits
/// before it were already checked.
///
/// Parts are looked up by key on demand, never by diffing the manifests.
pub struct Window<'a> {
    since: &'a Manifest,
    latest: &'a Manifest,
    committed: Vec<Footprint>,
    /// How many fragments the check looked up, so a test can pin that the
    /// cost follows what the transactions touch rather than the table.
    #[cfg(test)]
    fragment_lookups: Cell<usize>,
}

impl<'a> Window<'a> {
    /// The change from `since` to `latest`, made by the transactions whose
    /// footprints are `committed`.
    pub fn new(since: &'a Manifest, latest: &'a Manifest, committed: Vec<Footprint>) -> Self {
        Self {
            since,
            latest,
            committed,
            #[cfg(test)]
            fragment_lookups: Cell::new(0),
        }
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
    fn changed(&self, part: &Part) -> bool {
        let (since, latest) = (self.since, self.latest);
        match part {
            Part::FragmentExists(id) => {
                self.fragment(since, *id).is_some() != self.fragment(latest, *id).is_some()
            }
            Part::DataFiles(id)
            | Part::Overlays(id)
            | Part::RowVersions(id)
            | Part::Deletions(id) => self.piece_changed(*id, part),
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
                since.schema.field_by_id(*id).is_some() != latest.schema.field_by_id(*id).is_some()
            }
            Part::FieldDefinition(id) => {
                since.schema.field_by_id(*id).map(definition)
                    != latest.schema.field_by_id(*id).map(definition)
            }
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
        }
    }

    /// `fragment` without what the latest schema no longer has: a drop
    /// tombstones the dropped fields in every fragment's files and overlays,
    /// and prunes those left with nothing live, which
    /// is part of the drop rather than a write of the fragment. No reader
    /// sees those columns either way.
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
    /// the `since` and the latest manifest, a fragment that is there in only one
    /// of them included.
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
            None => Verdict::Compatible,
            Some(conflict) => Verdict::Conflict(conflict),
        }
    }

    /// Why this transaction cannot land at the end of `window`, if it cannot.
    ///
    /// A compatible transaction has every part and forbid checked once, as it
    /// must anyway. Only a conflicting one keeps looking past the first hit,
    /// until it has [`Conflict::MAX_STEPS`] steps to name. A committed
    /// transaction that cannot state what it touched is checked for last, so
    /// that a change the manifests do show explains the conflict instead.
    fn conflict_in(&self, window: &Window<'_>) -> Option<Conflict> {
        if self.did.opaque {
            return Some(Conflict {
                steps: self.opaque_step.into_iter().collect(),
                more_steps: 0,
                cause: ConflictCause::Unstated,
                committed: None,
            });
        }
        let committed = &window.committed;
        if let Some(index) = committed.iter().position(|theirs| theirs.did.reset_table) {
            return Some(self.whole_conflict(
                ConflictCause::TableReset,
                Some(Attribution { index, step: None }),
            ));
        }

        let mut steps: Vec<usize> = Vec::new();
        let mut cause: Option<(ConflictCause, Option<Attribution>)> = None;
        let full = |steps: &Vec<usize>| steps.len() >= Conflict::MAX_STEPS;

        let mut changed: Option<&Part> = None;
        for (part, step) in &self.parts {
            if window.changed(part) {
                if !steps.contains(step) {
                    steps.push(*step);
                }
                if changed.is_none_or(|plainest| part < plainest) {
                    changed = Some(part);
                }
                if full(&steps) {
                    break;
                }
            }
        }
        if let Some(part) = changed {
            cause = Some((ConflictCause::Changed(part.clone()), window.attribute(part)));
        }

        'committed: for (index, theirs) in committed.iter().enumerate() {
            for (forbid, step) in &self.forbids {
                if full(&steps) {
                    break 'committed;
                }
                if cause.is_some() && steps.contains(step) {
                    continue;
                }
                if forbid.occurs_in(&theirs.did, &window.since.schema) {
                    if !steps.contains(step) {
                        steps.push(*step);
                    }
                    if cause.is_none() {
                        cause = Some((
                            ConflictCause::Collision(forbid.collision()),
                            Some(Attribution { index, step: None }),
                        ));
                    }
                }
            }
        }

        if let Some((cause, committed)) = cause {
            steps.sort_unstable();
            return Some(Conflict {
                steps,
                more_steps: 0,
                cause,
                committed,
            });
        }
        committed
            .iter()
            .position(|theirs| theirs.did.opaque)
            .map(|index| {
                self.whole_conflict(
                    ConflictCause::CommittedUnstated,
                    Some(Attribution { index, step: None }),
                )
            })
    }

    /// A conflict with the whole of this transaction rather than a part of
    /// it, which names its first steps.
    fn whole_conflict(&self, cause: ConflictCause, committed: Option<Attribution>) -> Conflict {
        let named = self.steps.min(Conflict::MAX_STEPS);
        Conflict {
            steps: (0..named).collect(),
            more_steps: self.steps - named,
            cause,
            committed,
        }
    }
}

impl Window<'_> {
    /// The committed transaction that changed `part`: the first whose
    /// footprint touches it, else the first that touches the same fragment
    /// or field. Failing that, a committed transaction whose footprint cannot
    /// be stated, if it is the only one, or the only committed transaction.
    fn attribute(&self, part: &Part) -> Option<Attribution> {
        let touching = |touches: &dyn Fn(&Part) -> bool| {
            self.committed
                .iter()
                .enumerate()
                .find_map(|(index, theirs)| {
                    theirs
                        .parts
                        .iter()
                        .filter(|(theirs, _)| touches(theirs))
                        .map(|(_, step)| *step)
                        .min()
                        .map(|step| Attribution {
                            index,
                            step: Some(step),
                        })
                })
        };
        touching(&|theirs| theirs == part)
            .or_else(|| {
                part.fragment()
                    .and_then(|fragment| touching(&|theirs| theirs.fragment() == Some(fragment)))
            })
            .or_else(|| {
                part.field()
                    .and_then(|field| touching(&|theirs| theirs.field() == Some(field)))
            })
            .or_else(|| {
                let mut opaque = self
                    .committed
                    .iter()
                    .enumerate()
                    .filter(|(_, theirs)| theirs.did.opaque);
                match (opaque.next(), opaque.next()) {
                    (Some((index, _)), None) => Some(Attribution { index, step: None }),
                    _ => None,
                }
            })
            .or_else(|| {
                (self.committed.len() == 1).then_some(Attribution {
                    index: 0,
                    step: None,
                })
            })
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
fn definition(field: &Field) -> (&str, bool, &LogicalType, Vec<i32>) {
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
