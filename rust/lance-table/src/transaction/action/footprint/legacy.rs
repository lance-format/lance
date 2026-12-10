// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Footprints of the named [`Operation`]s.
//!
//! A named operation has no actions to ask, so its footprint is read straight
//! off the operation. Several carry post-images -- a fragment restated whole,
//! as `Delete` and `Update` do, or the whole schema, as `Merge` and `Project`
//! do -- and applying one replaces everything it names, not just the part the
//! operation meant to change. So whatever an operation restates, it reads
//! whole: any change to it since conflicts.
//!
//! Of a committed operation only what it did is read (see [`Footprint`]),
//! and a named operation states that as an action set does.

use super::{ConfigMap, FieldRef, Footprint, IndexWrite, Part, Ref, field_refs};
use crate::format::key_existence::KeyExistenceFilter;
use crate::format::{Fragment, IndexMetadata, Manifest, RowIdMeta};
use crate::rowids::read_row_ids;
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use crate::system_index::mem_wal::{CompactedSsTable, MEM_WAL_INDEX_NAME};
use crate::transaction::action::{AddOverlays, ConfigUpdate};
use crate::transaction::{Operation, RewriteGroup, RewrittenIndex};
use lance_core::datatypes::Schema;
use std::collections::HashSet;

impl Footprint {
    /// What the named `operation` reads and writes; see [`Footprint::of`].
    pub(super) fn of_named(operation: &Operation, read: &Manifest) -> Self {
        let mut footprint = Self::default();
        match operation {
            Operation::CompositeOperation(_) => {
                unreachable!("Footprint::of states an action set from its actions")
            }
            Operation::Append { fragments } => footprint.append(fragments),
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                ..
            } => {
                for fragment in updated_fragments {
                    footprint.restate_with_deletions_added(fragment.id);
                }
                for fragment in deleted_fragment_ids {
                    footprint.remove_fragment(*fragment);
                }
            }
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                fields_modified,
                compacted_sstables,
                inserted_rows_filter,
                ..
            } => {
                // With new fragments, the rows deleted here are taken to have
                // moved there, taking the values as they were.
                let moves_rows = !new_fragments.is_empty();
                for fragment in removed_fragment_ids {
                    footprint.remove_fragment(*fragment);
                    if moves_rows {
                        footprint.relocate_rows_out_of(*fragment);
                    }
                }
                for fragment in updated_fragments {
                    footprint.restate_with_deletions_added(fragment.id);
                    if moves_rows {
                        footprint.relocate_rows_out_of(fragment.id);
                    }
                    footprint.write_field_data(
                        Ref::Committed(fragment.id),
                        fields_modified
                            .iter()
                            .map(|field| FieldRef::Committed(*field as i32)),
                        true,
                    );
                }
                footprint.append(new_fragments);
                footprint.update_facts(inserted_rows_filter.as_ref(), compacted_sstables);
            }
            // The replacement swaps files in the fragment as it is at commit,
            // not in a post-image of it.
            Operation::DataReplacement { replacements, .. } => {
                for replacement in replacements {
                    footprint.write_field_data(
                        Ref::Committed(replacement.0),
                        field_refs(&replacement.1.fields),
                        true,
                    );
                }
            }
            // Overlays are appended to the fragment as it is at commit, so this
            // is the same edit as the action's.
            Operation::DataOverlay { groups } => {
                for group in groups {
                    AddOverlays::new_unchecked(
                        Ref::Committed(group.fragment_id),
                        group.overlays.clone(),
                    )
                    .footprint(&mut footprint);
                }
            }
            Operation::CreateIndex {
                new_indices,
                removed_indices,
            } => footprint.index_changes(new_indices, removed_indices),
            Operation::Rewrite {
                groups,
                rewritten_indices,
                frag_reuse_index,
            } => {
                for fragment in groups.iter().flat_map(|group| &group.old_fragments) {
                    footprint.compact_fragment(fragment.id);
                }
                footprint.rewrite_facts(groups, rewritten_indices, frag_reuse_index.is_some());
            }
            Operation::Overwrite {
                config_upsert_values,
                initial_bases,
                ..
            } => {
                footprint.reset_table();
                for key in config_upsert_values.iter().flat_map(|values| values.keys()) {
                    footprint.touch(Part::MapEntry {
                        map: ConfigMap::Config,
                        key: key.clone(),
                    });
                }
                for base in initial_bases.iter().flatten() {
                    footprint.add_base(base);
                }
            }
            // A restore puts back an older schema's metadata, and legacy rejects
            // a concurrent metadata edit rather than lose it.
            Operation::Restore { .. } => {
                footprint.reset_table();
                footprint.touch(Part::Map(ConfigMap::TableMetadata));
                footprint.touch(Part::Map(ConfigMap::SchemaMetadata));
                for field in read.schema.fields_pre_order() {
                    footprint.touch(Part::Map(ConfigMap::Field(field.id)));
                }
            }
            Operation::UpdateConfig {
                config_updates,
                table_metadata_updates,
                schema_metadata_updates,
                field_metadata_updates,
            } => {
                // The same edit as an action set's, key for key, so the two
                // forms get the same verdict.
                let mut update = ConfigUpdate::default();
                if let Some(updates) = config_updates {
                    update = update.with_config(updates.clone());
                }
                if let Some(updates) = table_metadata_updates {
                    update = update.with_table_metadata(updates.clone());
                }
                if let Some(updates) = schema_metadata_updates {
                    update = update.with_schema_metadata(updates.clone());
                }
                for (field, updates) in field_metadata_updates {
                    update =
                        update.with_field_metadata(FieldRef::Committed(*field), updates.clone());
                }
                update.footprint(&mut footprint);
            }
            Operation::UpdateBases { new_bases } => {
                for base in new_bases {
                    footprint.add_base(base);
                }
            }
            // Ids are counters a reservation only advances; whatever later
            // claims a reserved id claims it as a part of its own.
            Operation::ReserveFragments { .. } => {}
            // A clone commits into a dataset of its own, and legacy finds it
            // compatible with every operation.
            Operation::Clone { .. } => {}
            // A merge installs the schema and the fragment list it carries,
            // built from what it read: every fragment it read is restated,
            // and one added since is dropped, as is every field added since.
            // Committed, it wrote the values of every field whose files or
            // overlays it changed in a fragment it read.
            Operation::Merge {
                fragments, schema, ..
            } => {
                footprint.touch(Part::Schema);
                footprint.touch(Part::Fragments);
                footprint.add_required_column();
                footprint.tightenings(&read.schema, schema);
                footprint.append(&merged_fragments_added(fragments, read));
                footprint
                    .did
                    .wrote_values
                    .extend(merged_values_written(fragments, read));
                footprint.remove_fields(&read.schema, schema);
                footprint
                    .did
                    .replaced_fields
                    .extend(replaced_fields(&read.schema, schema));
            }
            // A projection installs the schema it carries, but prunes the files
            // of the fields it drops from the fragments as they are at commit.
            Operation::Project { schema, .. } => {
                footprint.touch(Part::Schema);
                footprint.tightenings(&read.schema, schema);
                footprint.remove_fields(&read.schema, schema);
            }
            // The MemWAL state is checked against the data it compacted, which
            // no part describes yet. An unknown operation may touch anything.
            Operation::UpdateMemWalState { .. } | Operation::Unknown { .. } => {
                footprint.mark_opaque()
            }
        }
        footprint
    }

    /// A fragment a `Delete` or `Update` restates whole from its read version,
    /// with deletions added. Any change to it since conflicts, a concurrent
    /// deletion included.
    fn restate_with_deletions_added(&mut self, fragment: u64) {
        self.touch(Part::FragmentExists(fragment));
        self.touch(Part::DataFiles(fragment));
        self.touch(Part::Overlays(fragment));
        self.touch(Part::RowVersions(fragment));
        self.touch(Part::Deletions(fragment));
    }

    /// Fragments added with rows that were not in the dataset before. Their
    /// ids are assigned at commit, so no concurrent writer can name one. Row
    /// ids they arrive carrying are claimed as an `AddFragment`'s are, and
    /// ids that do not decode make the footprint opaque.
    fn append(&mut self, fragments: &[Fragment]) {
        if fragments.is_empty() {
            return;
        }
        self.add_rows(true);
        for fragment in fragments {
            match &fragment.row_id_meta {
                Some(RowIdMeta::Inline(data)) => match read_row_ids(data) {
                    Ok(sequence) => self.supply_row_ids(&sequence.to_treemap()),
                    Err(_) => self.mark_opaque(),
                },
                // The ids live in the data files, which a footprint does not read.
                Some(RowIdMeta::Column) => self.mark_opaque(),
                None => {}
            }
            for file in &fragment.files {
                self.write_field_data(Ref::Local(0), field_refs(&file.fields), true);
            }
        }
    }

    /// The fields a schema installed over `read` tightens to non-nullable. A
    /// tightening was checked against the values the operation read, so it
    /// holds only if none were written since.
    fn tightenings(&mut self, read: &Schema, installed: &Schema) {
        for field in read.fields_pre_order() {
            if let Some(kept) = installed.field_by_id(field.id)
                && field.nullable
                && !kept.nullable
            {
                self.require_no_values_written(FieldRef::Committed(field.id));
                self.add_required_column();
            }
        }
    }

    /// The fields of `read` that `installed` leaves out.
    fn remove_fields(&mut self, read: &Schema, installed: &Schema) {
        for field in read.fields_pre_order() {
            if installed.field_by_id(field.id).is_none() {
                self.did.removed_fields.insert(field.id);
            }
        }
    }

    /// The key assertion and MemWAL compaction an `Update` carries.
    fn update_facts(
        &mut self,
        inserted_rows_filter: Option<&KeyExistenceFilter>,
        compacted_sstables: &[CompactedSsTable],
    ) {
        if let Some(filter) = inserted_rows_filter {
            self.assert_unique_keys(field_refs(&filter.field_ids).collect(), filter.clone());
        }
        if !compacted_sstables.is_empty() {
            self.rewrite_index(MEM_WAL_INDEX_NAME.to_string());
        }
    }

    /// The segments a `CreateIndex` adds and removes. Legacy replaces a
    /// same-named index rather than adding to it, so each new segment replaces
    /// the index and needs the data under its bitmap unchanged (see
    /// [`Part::IndexedFieldData`]).
    fn index_changes(&mut self, new_indices: &[IndexMetadata], removed_indices: &[IndexMetadata]) {
        for index in new_indices {
            self.write_index(IndexWrite {
                name: index.name.clone(),
                identity: None,
                adds: index
                    .fragment_bitmap
                    .as_ref()
                    .map(|bitmap| bitmap.iter().map(u64::from).collect()),
                replaces: true,
            });
            let fields: Vec<FieldRef> = field_refs(&index.fields)
                .chain(field_refs(&index.covering_fields))
                .collect();
            for field in fields.iter().copied() {
                self.require_field(field);
            }
            for fragment in index.fragment_bitmap.iter().flatten() {
                self.require_indexed_field_data(u64::from(fragment), fields.iter().copied());
            }
        }
        for index in removed_indices {
            self.write_segment(index.uuid);
            self.rewrite_index(index.name.clone());
        }
    }

    /// What a `Rewrite` does to the indices over the rows it moves.
    fn rewrite_facts(
        &mut self,
        groups: &[RewriteGroup],
        rewritten_indices: &[RewrittenIndex],
        writes_frag_reuse_index: bool,
    ) {
        self.remap_indices_over(
            groups
                .iter()
                .flat_map(|group| &group.old_fragments)
                .map(|fragment| fragment.id)
                .collect(),
        );
        for index in rewritten_indices {
            self.write_segment(index.old_id);
        }
        if writes_frag_reuse_index {
            self.rewrite_index(FRAG_REUSE_INDEX_NAME.to_string());
        }
    }
}

/// The fields the read version holds whose values a merge rewrote in a
/// fragment it read: those of a file or overlay it added to or removed from
/// the fragment. The first occurrence of a read id is that fragment, as in
/// [`merged_fragments_added`].
fn merged_values_written(fragments: &[Fragment], read: &Manifest) -> HashSet<i32> {
    let mut seen = HashSet::new();
    fragments
        .iter()
        .filter(|merged| seen.insert(merged.id))
        .filter_map(|merged| Some((merged, read.fragment_by_id(merged.id)?)))
        .flat_map(|(merged, was)| {
            let files = changed(&merged.files, &was.files);
            let overlays =
                changed(&merged.overlays, &was.overlays).map(|overlay| &overlay.data_file);
            files.chain(overlays)
        })
        .flat_map(|file| file.fields.iter().copied())
        .filter(|field| *field >= 0 && read.schema.field_by_id(*field).is_some())
        .collect()
}

/// What is in only one of `merged` and `was`. A field unbound from its file
/// reads as null, so losing a binding changes values as gaining one does.
fn changed<'a, T: PartialEq>(merged: &'a [T], was: &'a [T]) -> impl Iterator<Item = &'a T> {
    let added = merged.iter().filter(|item| !was.contains(item));
    let removed = was.iter().filter(|item| !merged.contains(item));
    added.chain(removed)
}

/// The fields of `read` that `installed` replaces, as a cast does: every one
/// it removes while it adds a field. Names are not matched, as a cast may
/// rename too, so a merge that drops one field and adds another counts as
/// replacing it.
fn replaced_fields(read: &Schema, installed: &Schema) -> Vec<i32> {
    let adds_field = installed
        .fields_pre_order()
        .any(|field| read.field_by_id(field.id).is_none());
    if !adds_field {
        return Vec::new();
    }
    read.fields_pre_order()
        .filter(|field| installed.field_by_id(field.id).is_none())
        .map(|field| field.id)
        .collect()
}

/// The fragments in a merge's list that are not the merged form of one it
/// read. As the apply decides it: the first occurrence of a read id is that
/// fragment, and everything else is new.
fn merged_fragments_added(fragments: &[Fragment], read: &Manifest) -> Vec<Fragment> {
    let read_ids: HashSet<u64> = read.fragments.iter().map(|fragment| fragment.id).collect();
    let mut seen = HashSet::new();
    fragments
        .iter()
        .filter(|fragment| !read_ids.contains(&fragment.id) || !seen.insert(fragment.id))
        .cloned()
        .collect()
}
