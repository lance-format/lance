// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure logical preparation for [`Operation::Update`].
//!
//! Logical preparation consumes [`ParentHeader`], [`PreparedIndices`], scoped
//! parent fragments for `removed_fragment_ids ∪ updated_fragments ∪ contested`
//! (`touched_parents`), a lazy `created_at` resolver (invoked only when
//! `uses_stable_row_ids` is active and `new_fragments` carries inline row IDs
//! without writer-placed lineage), and a lazy live-coverage predicate for
//! multi-segment untagged index pruning. It never receives or inspects the
//! parent's full fragment list.

use std::collections::{HashMap, HashSet};

use lance_core::{Error, FieldId, Result};
use roaring::RoaringBitmap;

use crate::format::clustering::ChangedReferences;
use crate::format::{Fragment, IndexMetadata, ManifestBuildConfig};
use crate::rowids::version::{
    DEFAULT_ROW_VERSION, refresh_row_latest_update_meta_for_partial_frag_rewrite_cols,
};
use crate::system_index::mem_wal::{check_mem_wal_dir_id, update_mem_wal_index_compacted_sstables};
use crate::transaction::UpdateMode::{RewriteColumns, RewriteRows};
use crate::transaction::logical::{
    FragmentChanges, LogicalChangesDraft, ParentHeader, PreparedFragmentChanges,
    ResolvedPreconditions, finalize_fragment_changes, resolve_logical_preconditions,
};
use crate::transaction::prepare::PreparedIndices;
use crate::transaction::row_version::resolve_update_version_metadata_with;
use crate::transaction::{Operation, Transaction};

impl Transaction {
    /// Pure logical preparation for [`Operation::Update`].
    ///
    /// Takes only the parent header (`parent`), prepared indices (`prepared`),
    /// scoped parent fragments for touched IDs (`removed_fragment_ids ∪
    /// updated_fragments ∪ contested_claimed_fragment_ids`), a lazy
    /// `created_at` resolver for carried inline stable row IDs, a lazy parent
    /// live-coverage predicate for multi-segment untagged index pruning, and
    /// build configuration (`config`).
    pub(crate) fn prepare_update(
        &self,
        parent: &ParentHeader<'_>,
        prepared: PreparedIndices,
        touched_parents: &HashMap<u64, &Fragment>,
        resolve_created_at: impl FnOnce(&HashSet<u64>) -> Result<HashMap<u64, u64>>,
        mut has_live_parent_coverage: impl FnMut(&IndexMetadata) -> bool,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedFragmentChanges> {
        let Operation::Update {
            removed_fragment_ids,
            updated_fragments,
            new_fragments,
            fields_modified,
            compacted_sstables,
            mem_wal_dir_id,
            fields_for_preserving_frag_bitmap,
            update_mode,
            updated_fragment_offsets,
            ..
        } = &self.operation
        else {
            return Err(Error::internal(format!(
                "prepare_update called for non-Update operation {}",
                self.operation.name()
            )));
        };

        let ResolvedPreconditions {
            original_indices,
            mut final_indices,
            frag_reuse: _,
            mut next_row_id,
        } = resolve_logical_preconditions(&self.operation, parent, prepared, config)?;

        let new_version = parent.version + 1;

        let mut removed_set = HashSet::with_capacity(removed_fragment_ids.len());
        let mut removed = Vec::with_capacity(removed_fragment_ids.len());
        for &id in removed_fragment_ids {
            if removed_set.insert(id) {
                removed.push(id);
            }
        }

        let live_field_ids: HashSet<FieldId> = parent
            .schema
            .fields_pre_order()
            .map(|field| field.id)
            .collect();
        let off_map = updated_fragment_offsets
            .as_ref()
            .filter(|m| {
                next_row_id.is_some()
                    && matches!(update_mode, Some(RewriteColumns))
                    && !m.0.is_empty()
            })
            .map(|m| &m.0);

        // Preserve first-wins semantics for repeated IDs in `updated_fragments`
        // and ignore IDs removed or absent from the parent snapshot.
        let mut seen_updated = HashSet::with_capacity(updated_fragments.len());
        let mut replaced = Vec::with_capacity(updated_fragments.len());
        for updated in updated_fragments {
            if removed_set.contains(&updated.id) || !seen_updated.insert(updated.id) {
                continue;
            }
            let Some(&current) = touched_parents.get(&updated.id) else {
                continue;
            };
            let mut merged = updated.clone();
            // Carry forward the fragment's current overlays (which
            // may include ones added by a concurrent commit). An
            // in-place column rewrite then tombstones the overlaid
            // fields it rewrote, since the fresh base values
            // supersede them.
            merged.overlays = current.overlays.clone();
            // The post-image describes the same fragment, so its
            // clustering reference and generic metadata are the
            // current fragment's, whatever the staged copy carried.
            merged.clustering_id = current.clustering_id;
            merged.metadata = current.metadata.clone();
            // A concurrent Project may have pruned files from the
            // current fragment after this post-image was staged.
            // Spilled lineage fields are absent from the schema,
            // but their carriers must survive just as in Project.
            let spilled = merged.spilled_row_lineage_field_ids();
            merged.files.retain(|file| {
                file.fields
                    .iter()
                    .any(|field_id| live_field_ids.contains(field_id) || spilled.contains(field_id))
            });
            if matches!(update_mode, Some(RewriteColumns)) {
                crate::format::overlay::tombstone_overlay_fields(
                    &mut merged.overlays,
                    fields_modified,
                );
            }
            replaced.push(merged);
        }

        if let Some(off_map) = off_map {
            // Sort by fragment ID before offset validation so error selection
            // matches scanning parent fragments in ascending ID order.
            replaced.sort_by_key(|fragment| fragment.id);
            // Defense-in-depth: only stamp fragments that were actually
            // rewritten (`replaced` contains only surviving `updated_fragments`).
            // validate_operation enforces this invariant before build_manifest is
            // called; this guard catches any path that bypasses validation.
            for fragment in &mut replaced {
                let Some(bitmap) = off_map.get(&fragment.id) else {
                    continue;
                };
                if bitmap.is_empty() {
                    continue;
                }
                let current = touched_parents.get(&fragment.id).copied();
                // Use committed lineage instead of the staged version stamps.
                if let Some(committed) = current {
                    fragment.last_updated_at_version_meta =
                        committed.last_updated_at_version_meta.clone();
                }
                let max_allowed = current.and_then(|f| f.physical_rows).unwrap_or(1 << 24);
                if bitmap.len() as usize > max_allowed {
                    return Err(Error::invalid_input(format!(
                        "updatedFragmentOffsets cardinality {} exceeds fragment {} limit {}",
                        bitmap.len(),
                        fragment.id,
                        max_allowed
                    )));
                }
                if let Some(max_off) = bitmap.max()
                    && max_off as usize >= max_allowed
                {
                    return Err(Error::invalid_input(format!(
                        "updatedFragmentOffsets max offset {} exceeds fragment {} limit {}",
                        max_off, fragment.id, max_allowed
                    )));
                }
                let offsets: Vec<usize> = bitmap.iter().map(|o| o as usize).collect();
                refresh_row_latest_update_meta_for_partial_frag_rewrite_cols(
                    fragment,
                    &offsets,
                    new_version,
                    DEFAULT_ROW_VERSION,
                    config.spilled_row_lineage(),
                )?;
            }
        }

        // The fragments whose indexed fields were rewritten were
        // withdrawn from their indices by `prepare_indices`.

        let mut next_fragment_id = parent.max_fragment_id.map(|id| id + 1).unwrap_or(0);
        let mut added = Vec::with_capacity(new_fragments.len());
        let mut was_auto_ids = Vec::with_capacity(new_fragments.len());
        for fragment in new_fragments {
            let mut fragment = fragment.clone();
            let was_auto_id = fragment.id == 0;
            Self::assign_fragment_id(&mut fragment, &mut next_fragment_id)?;
            // New fragments were staged against the same pre-Project schema.
            let spilled = fragment.spilled_row_lineage_field_ids();
            fragment.files.retain(|file| {
                file.fields
                    .iter()
                    .any(|field_id| live_field_ids.contains(field_id) || spilled.contains(field_id))
            });
            added.push(fragment);
            was_auto_ids.push(was_auto_id);
        }

        // Pure update fragments only have row ids on every row before new row ids are assigned.
        let pure_updated_frag_ids =
            if config.use_stable_row_ids() && *update_mode == Some(RewriteRows) {
                Self::collect_pure_rewrite_row_update_frags_ids(&added)?
            } else {
                Vec::new()
            };

        if let Some(next_row_id) = &mut next_row_id {
            resolve_update_version_metadata_with(
                &mut added,
                new_version,
                next_row_id,
                resolve_created_at,
            )?;
        }

        if !pure_updated_frag_ids.is_empty() {
            // collect all the original frag ids that contains the updated rows
            let original_fragment_ids: Vec<u64> = removed_fragment_ids
                .iter()
                .chain(updated_fragments.iter().map(|f| &f.id))
                .copied()
                .collect();
            // The original fragments that carried an overlay: their moved rows may have a
            // stale index entry (see `register_pure_rewrite_rows_update_frags_in_indices`).
            let original_overlaid_frags: HashMap<u32, &Fragment> = original_fragment_ids
                .iter()
                .filter_map(|id| {
                    let frag = *touched_parents.get(id)?;
                    (!frag.overlays.is_empty()).then_some((frag.id as u32, frag))
                })
                .collect();
            Self::register_pure_rewrite_rows_update_frags_in_indices(
                &mut final_indices,
                &pure_updated_frag_ids,
                &original_fragment_ids,
                fields_for_preserving_frag_bitmap,
                &original_overlaid_frags,
                parent.schema,
            )?;
        }

        let mut changed_clustering_references = ChangedReferences::default();
        for fragment in &added {
            changed_clustering_references.fragment(fragment);
        }

        let added_bitmap: RoaringBitmap = added
            .iter()
            .filter_map(|f| u32::try_from(f.id).ok())
            .collect();
        Self::retain_relevant_indices_with(&mut final_indices, parent.schema, |index| {
            index
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_disjoint(&added_bitmap))
                || has_live_parent_coverage(index)
        });

        // Checked even without progress: only a compaction's last chunk
        // records any, and earlier chunks must be refused too.
        if let Some(dir_id) = mem_wal_dir_id {
            check_mem_wal_dir_id(&final_indices, dir_id)?;
        }
        if !compacted_sstables.is_empty() {
            if mem_wal_dir_id.is_none() {
                return Err(Error::invalid_input(
                    "an Update recording MemWAL compaction progress must name \
                     the MemWAL it belongs to (mem_wal_dir_id)",
                ));
            }
            update_mem_wal_index_compacted_sstables(
                &mut final_indices,
                new_version,
                compacted_sstables.clone(),
            )?;
        }

        let existing_claimed_ids: RoaringBitmap = added
            .iter()
            .zip(was_auto_ids.iter())
            .filter(|(fragment, was_auto)| {
                !**was_auto && touched_parents.contains_key(&fragment.id)
            })
            .filter_map(|(fragment, _)| u32::try_from(fragment.id).ok())
            .collect();

        finalize_fragment_changes(
            parent,
            LogicalChangesDraft {
                fragments: FragmentChanges {
                    removed,
                    deletion_updates: Vec::new(),
                    replaced,
                    added,
                },
                was_auto_ids,
                original_indices,
                final_indices,
                changed_clustering_references,
                next_row_id,
            },
            &existing_claimed_ids,
            config,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        DataFile, DataStorageFormat, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, write_row_ids};
    use crate::system_index::mem_wal::CompactedSsTable;
    use crate::transaction::UpdatedFragmentOffsets;
    use crate::transaction::prepare::FragReuseUpdate;
    use crate::transaction::test_support::{
        default_build_config, overlay_with_field, sample_index_metadata,
    };
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;

    fn sample_schema() -> Schema {
        Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("val", DataType::Int32, true),
        ]))
        .unwrap()
    }

    fn header<'a>(
        schema: &'a Schema,
        fmt: &'a DataStorageFormat,
        uses_stable_row_ids: bool,
    ) -> ParentHeader<'a> {
        ParentHeader {
            version: 3,
            schema,
            data_storage_format: fmt,
            fragment_count: 5,
            max_fragment_id: Some(4),
            next_row_id: 50,
            field_high_water: FieldId::from(1),
            uses_stable_row_ids,
            uses_tagged_frag_reuse: false,
            clustering: &[],
            max_clustering_id: 0,
            range_segments_enabled: false,
        }
    }

    fn update_txn(
        read_version: u64,
        removed_fragment_ids: Vec<u64>,
        updated_fragments: Vec<Fragment>,
        new_fragments: Vec<Fragment>,
        fields_modified: Vec<FieldId>,
        update_mode: Option<crate::transaction::UpdateMode>,
        updated_fragment_offsets: Option<UpdatedFragmentOffsets>,
    ) -> Transaction {
        Transaction::new(
            read_version,
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                fields_modified,
                mem_wal_dir_id: None,
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![FieldId::from(1)],
                update_mode,
                inserted_rows_filter: None,
                updated_fragment_offsets,
            },
            None,
        )
    }

    #[test]
    fn prepare_update_rewrite_columns_skips_created_at_lookup_and_preserves_parent_state() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, true);

        let mut committed = Fragment::new(2).with_physical_rows(3);
        committed.overlays = vec![overlay_with_field(1, 2)];
        committed.metadata = HashMap::from([("owner".into(), "committed".into())]);
        committed.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(10u64..13)).into(),
        ));
        committed.last_updated_at_version_meta = Some(
            RowDatasetVersionMeta::from_sequence(
                &RowDatasetVersionSequence::from_uniform_row_count(3, 1),
            )
            .unwrap(),
        );

        let mut staged = Fragment::new(2).with_physical_rows(3);
        staged.files = vec![
            DataFile::new_legacy_from_fields(
                "live.lance",
                vec![FieldId::from(0), FieldId::from(1)],
                None,
            ),
            DataFile::new_legacy_from_fields("dropped.lance", vec![FieldId::from(99)], None),
        ];
        staged.row_id_meta = committed.row_id_meta.clone();
        staged.metadata = HashMap::from([("owner".into(), "stale".into())]);

        let touched = HashMap::from([(2u64, &committed)]);
        let offsets =
            UpdatedFragmentOffsets(HashMap::from([(2u64, RoaringBitmap::from_iter([1]))]));
        let txn = update_txn(
            parent.version,
            vec![],
            vec![staged],
            vec![],
            vec![FieldId::from(1)],
            Some(RewriteColumns),
            Some(offsets),
        );
        let prepared =
            PreparedIndices::new(Some(parent.version), vec![], vec![], FragReuseUpdate::None);
        let mut created_at_calls = 0usize;
        let out = txn
            .prepare_update(
                &parent,
                prepared,
                &touched,
                |_| {
                    created_at_calls += 1;
                    Ok(HashMap::new())
                },
                |_| true,
                &default_build_config(),
            )
            .unwrap();

        assert_eq!(created_at_calls, 0);
        assert_eq!(out.version, 4);
        assert_eq!(out.changed_fragment_ids(), vec![2]);
        let f2 = &out.fragments.replaced[0];
        assert_eq!(f2.files.len(), 1);
        assert_eq!(f2.files[0].path, "live.lance");
        assert_eq!(f2.metadata, committed.metadata);
        assert!(f2.overlays.is_empty());
        let last_upd = f2
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(last_upd.versions().collect::<Vec<_>>(), vec![1, 4, 1]);
    }

    #[test]
    fn prepare_update_rewrite_rows_resolves_carried_ids_and_registers_pure_update_index() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, true);

        let src = Fragment::new(1).with_physical_rows(2);
        let mut pure = Fragment::new(0).with_physical_rows(1);
        pure.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(11u64..12)).into(),
        ));
        let mut mixed = Fragment::new(0).with_physical_rows(2);
        mixed.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(12u64..13)).into(),
        ));

        let mut id_idx = sample_index_metadata("id_btree");
        id_idx.fields = vec![FieldId::from(0)];
        id_idx.fragment_bitmap = Some(RoaringBitmap::from_iter([1]));
        let mut id_idx_seg2 = sample_index_metadata("id_btree");
        id_idx_seg2.fields = vec![FieldId::from(0)];
        id_idx_seg2.fragment_bitmap = Some(RoaringBitmap::from_iter([2]));

        let txn = update_txn(
            parent.version,
            vec![1],
            vec![],
            vec![pure, mixed],
            vec![],
            Some(RewriteRows),
            None,
        );
        let indices = vec![id_idx.clone(), id_idx_seg2.clone()];
        let prepared = PreparedIndices::new(
            Some(parent.version),
            indices.clone(),
            indices,
            FragReuseUpdate::None,
        );
        let touched = HashMap::from([(1u64, &src)]);
        let mut seen_needed = HashSet::new();
        let cfg = default_build_config().with_use_stable_row_ids(true);
        let out = txn
            .prepare_update(
                &parent,
                prepared,
                &touched,
                |needed| {
                    seen_needed = needed.clone();
                    Ok(HashMap::from([(11u64, 2u64), (12u64, 1u64)]))
                },
                |idx| idx.uuid == id_idx_seg2.uuid,
                &cfg,
            )
            .unwrap();

        assert_eq!(seen_needed, HashSet::from([11, 12]));
        assert_eq!(out.fragments.removed, vec![1]);
        assert_eq!(
            out.fragments.added.iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![5, 6]
        );
        assert_eq!((out.max_fragment_id, out.next_row_id), (Some(6), Some(51)));
        // Pure fragment 5 registered in `id_idx` keeps segment 1 live via `added_bitmap`.
        let seg1 = out
            .final_indices
            .iter()
            .find(|i| i.uuid == id_idx.uuid)
            .unwrap();
        assert!(seg1.fragment_bitmap.as_ref().unwrap().contains(5));
        assert!(!seg1.fragment_bitmap.as_ref().unwrap().contains(6));
        let created_mixed = out.fragments.added[1]
            .created_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(created_mixed.versions().collect::<Vec<_>>(), vec![1, 4]);
    }

    #[test]
    fn prepare_update_rejects_stale_claim_bad_offsets_missing_memwal_and_accepts_full_replacement()
    {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, false);

        // 1. Pre-reserved non-zero ID covered by an index bitmap but absent from parent fails.
        let mut idx = sample_index_metadata("id_idx");
        idx.fields = vec![FieldId::from(0)];
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([9]));
        let claim_txn = update_txn(
            parent.version,
            vec![],
            vec![],
            vec![Fragment::new(9).with_physical_rows(1)],
            vec![],
            Some(RewriteRows),
            None,
        );
        let prepared = PreparedIndices::new(
            Some(parent.version),
            vec![idx.clone()],
            vec![idx],
            FragReuseUpdate::None,
        );
        let err = claim_txn
            .prepare_update(
                &parent,
                prepared,
                &HashMap::new(),
                |_| Ok(HashMap::new()),
                |_| true,
                &default_build_config(),
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("Cannot claim fragment id 9")
        );

        // 2. MemWAL compacted_sstables without mem_wal_dir_id fails.
        let memwal_txn = Transaction::new(
            parent.version,
            Operation::Update {
                removed_fragment_ids: vec![],
                updated_fragments: vec![],
                new_fragments: vec![],
                fields_modified: vec![],
                mem_wal_dir_id: None,
                compacted_sstables: vec![CompactedSsTable::new(uuid::Uuid::new_v4(), 1)],
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            None,
        );
        let err = memwal_txn
            .prepare_update(
                &parent,
                PreparedIndices::new(Some(parent.version), vec![], vec![], FragReuseUpdate::None),
                &HashMap::new(),
                |_| Ok(HashMap::new()),
                |_| true,
                &default_build_config(),
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("mem_wal_dir_id")
        );

        // 3. Full-table replacement on non-stable parent (`removed + replaced == fragment_count`)
        //    does not falsely report retained parent fragments without row IDs.
        let mut single_parent = header(&schema, &fmt, false);
        single_parent.fragment_count = 2;
        let committed0 = Fragment::new(0).with_physical_rows(2);
        let mut replaced0 = Fragment::new(0).with_physical_rows(2);
        replaced0.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0u64..2)).into(),
        ));
        let full_replace_txn = update_txn(
            single_parent.version,
            vec![1],
            vec![replaced0],
            vec![],
            vec![FieldId::from(0)],
            Some(RewriteColumns),
            None,
        );
        let out = full_replace_txn
            .prepare_update(
                &single_parent,
                PreparedIndices::new(
                    Some(single_parent.version),
                    vec![],
                    vec![],
                    FragReuseUpdate::None,
                ),
                &HashMap::from([(0u64, &committed0)]),
                |_| Ok(HashMap::new()),
                |_| true,
                &default_build_config(),
            )
            .unwrap();
        assert_eq!(out.fragments.removed, vec![1]);
        assert_eq!(out.fragments.replaced.len(), 1);
    }
}
