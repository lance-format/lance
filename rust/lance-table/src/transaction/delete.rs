// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure logical preparation for [`Operation::Delete`].
//!
//! Logical preparation consumes only [`ParentHeader`], [`PreparedIndices`],
//! and a caller-supplied live-coverage predicate for multi-segment index
//! pruning (`has_live_coverage`). It never receives or inspects the parent's
//! full fragment list.
//!
//! Partially deleted fragments are represented narrowly as
//! [`FragmentDeletionUpdate`] `(fragment_id, deletion_file)` pairs rather than
//! whole `Fragment` copies from the transaction's read version, so manifest
//! assembly applies only the deletion metadata onto the current surviving
//! fragment.

use std::collections::{HashMap, HashSet};

use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use crate::format::clustering::ChangedReferences;
use crate::format::{IndexMetadata, ManifestBuildConfig};
use crate::transaction::logical::{
    FragmentChanges, FragmentDeletionUpdate, LogicalChangesDraft, ParentHeader,
    PreparedFragmentChanges, ResolvedPreconditions, finalize_fragment_changes,
    resolve_logical_preconditions,
};
use crate::transaction::prepare::PreparedIndices;
use crate::transaction::{Operation, Transaction};

impl Transaction {
    /// Pure logical preparation for [`Operation::Delete`].
    ///
    /// Takes only the parent snapshot's header and watermarks (`parent`), the
    /// prepared index list (`prepared`), a live-coverage predicate for
    /// multi-segment untagged index pruning (`has_live_coverage`), and build
    /// configuration (`config`). Never inspects the parent's full fragment
    /// list.
    pub(crate) fn prepare_delete(
        &self,
        parent: &ParentHeader<'_>,
        prepared: PreparedIndices,
        has_live_coverage: impl FnMut(&IndexMetadata) -> bool,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedFragmentChanges> {
        let Operation::Delete {
            updated_fragments,
            deleted_fragment_ids,
            ..
        } = &self.operation
        else {
            return Err(Error::internal(format!(
                "prepare_delete called for non-Delete operation {}",
                self.operation.name()
            )));
        };

        let ResolvedPreconditions {
            original_indices,
            mut final_indices,
            frag_reuse: _,
            next_row_id,
        } = resolve_logical_preconditions(&self.operation, parent, prepared, config)?;

        let mut removed_set = HashSet::with_capacity(deleted_fragment_ids.len());
        let mut removed = Vec::with_capacity(deleted_fragment_ids.len());
        for &id in deleted_fragment_ids {
            if removed_set.insert(id) {
                removed.push(id);
            }
        }

        // Carry only `(fragment_id, deletion_file)` for partially deleted
        // fragments — never whole `Fragment` post-images from the read version.
        // Removed IDs take precedence over updates, and repeated IDs in
        // `updated_fragments` resolve last-wins.
        let mut deletion_updates: Vec<FragmentDeletionUpdate> =
            Vec::with_capacity(updated_fragments.len());
        let mut update_positions: HashMap<u64, usize> =
            HashMap::with_capacity(updated_fragments.len());
        for fragment in updated_fragments {
            if removed_set.contains(&fragment.id) {
                continue;
            }
            let update = FragmentDeletionUpdate {
                fragment_id: fragment.id,
                deletion_file: fragment.deletion_file.clone(),
            };
            if let Some(&pos) = update_positions.get(&fragment.id) {
                deletion_updates[pos] = update;
            } else {
                update_positions.insert(fragment.id, deletion_updates.len());
                deletion_updates.push(update);
            }
        }

        Self::retain_relevant_indices_with(&mut final_indices, parent.schema, has_live_coverage);

        finalize_fragment_changes(
            parent,
            LogicalChangesDraft {
                fragments: FragmentChanges {
                    removed,
                    deletion_updates,
                    replaced: Vec::new(),
                    added: Vec::new(),
                },
                was_auto_ids: Vec::new(),
                original_indices,
                final_indices,
                changed_clustering_references: ChangedReferences::default(),
                next_row_id,
            },
            &RoaringBitmap::new(),
            config,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        ClusteringDefinition, DataFile, DataStorageFormat, DeletionFile, DeletionFileType,
        Fragment, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, write_row_ids};
    use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use crate::transaction::prepare::FragReuseUpdate;
    use crate::transaction::test_support::{
        default_build_config, overlay_with_field, sample_index_metadata, tagged_entry,
    };
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use chrono::{TimeZone, Utc};
    use lance_core::datatypes::{FieldId, Schema};
    use lance_file::version::ConcreteFileVersion;
    use std::collections::HashMap;
    use uuid::Uuid;

    fn sample_schema() -> Schema {
        Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("val", DataType::Int32, true),
        ]))
        .unwrap()
    }

    fn header<'a>(
        schema: &'a Schema,
        storage_format: &'a DataStorageFormat,
        clustering: &'a [ClusteringDefinition],
        uses_stable_row_ids: bool,
    ) -> ParentHeader<'a> {
        ParentHeader {
            version: 5,
            schema,
            data_storage_format: storage_format,
            fragment_count: 10,
            max_fragment_id: Some(9),
            next_row_id: 100,
            field_high_water: schema.max_field_id().unwrap_or(FieldId::UNASSIGNED),
            uses_stable_row_ids,
            uses_tagged_frag_reuse: false,
            clustering,
            max_clustering_id: clustering.iter().map(|c| c.id).max().unwrap_or(0),
            range_segments_enabled: false,
        }
    }

    fn deletion_file(id: u64, num_deleted_rows: usize) -> DeletionFile {
        DeletionFile {
            read_version: 5,
            id,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(num_deleted_rows),
            base_id: None,
            path: None,
            inline: None,
        }
    }

    fn frag_with_del(id: u64, df: Option<DeletionFile>) -> Fragment {
        let mut f = Fragment::new(id);
        f.deletion_file = df;
        f
    }

    fn idx(name: &str, field: i32, bitmap: Option<&[u32]>, day: u32) -> IndexMetadata {
        let mut meta = sample_index_metadata(name);
        meta.fields = vec![FieldId::from(field)];
        meta.fragment_bitmap = bitmap.map(|ids| RoaringBitmap::from_iter(ids.iter().copied()));
        meta.created_at = Some(Utc.with_ymd_and_hms(2025, 1, day, 0, 0, 0).unwrap());
        meta
    }

    fn run_delete(
        parent: &ParentHeader<'_>,
        updated_fragments: Vec<Fragment>,
        deleted_fragment_ids: Vec<u64>,
        indices: Vec<IndexMetadata>,
        has_live_coverage: impl FnMut(&IndexMetadata) -> bool,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedFragmentChanges> {
        let prepared = PreparedIndices::new(
            Some(parent.version),
            indices.clone(),
            indices,
            FragReuseUpdate::None,
        );
        Transaction::new(
            parent.version,
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                predicate: "id > 0".to_string(),
            },
            None,
        )
        .prepare_delete(parent, prepared, has_live_coverage, config)
    }

    #[test]
    fn prepare_delete_without_manifest_emits_narrow_updates_and_preserves_watermarks() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, &[], true);

        let mut stale = frag_with_del(2, Some(deletion_file(42, 3))).with_physical_rows(50);
        stale.files = vec![DataFile::new_legacy_from_fields(
            "stale.lance",
            vec![FieldId::from(0), FieldId::from(1)],
            Some(7),
        )];
        stale.overlays = vec![overlay_with_field(0, 1)];
        stale.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0u64..50)).into(),
        ));
        let ver = Some(
            RowDatasetVersionMeta::from_sequence(
                &RowDatasetVersionSequence::from_uniform_row_count(50, 1),
            )
            .unwrap(),
        );
        stale.created_at_version_meta = ver.clone();
        stale.last_updated_at_version_meta = ver;
        stale.clustering_id = Some(99);
        stale.metadata = HashMap::from([("stale".into(), "1".into())]);

        let mut calls = 0;
        let out = run_delete(
            &parent,
            vec![stale],
            vec![9, 4],
            vec![],
            |_| {
                calls += 1;
                true
            },
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(
            (
                calls,
                out.version,
                out.promoted_schema.is_none(),
                out.fragments.added.is_empty()
            ),
            (0, 6, true, true)
        );
        assert_eq!(out.fragments.removed, vec![9, 4]);
        assert_eq!(
            out.fragments.deletion_updates,
            vec![FragmentDeletionUpdate {
                fragment_id: 2,
                deletion_file: Some(deletion_file(42, 3))
            }]
        );
        assert_eq!(out.changed_fragment_ids(), vec![9, 4, 2]);
        assert_eq!((out.max_fragment_id, out.next_row_id), (Some(9), Some(100)));
    }

    #[test]
    fn prepare_delete_handles_empty_overlap_and_duplicate_inputs() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, &[], false);

        let empty = run_delete(
            &parent,
            vec![],
            vec![],
            vec![],
            |_| true,
            &default_build_config(),
        )
        .unwrap();
        assert!(empty.changed_fragment_ids().is_empty());
        assert_eq!((empty.max_fragment_id, empty.next_row_id), (Some(9), None));

        let out = run_delete(
            &parent,
            vec![
                frag_with_del(3, Some(deletion_file(1, 1))),
                frag_with_del(5, Some(deletion_file(2, 2))),
                Fragment::new(6),
                frag_with_del(5, Some(deletion_file(3, 4))),
            ],
            vec![3, 7, 3],
            vec![],
            |_| true,
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out.fragments.removed, vec![3, 7]);
        assert_eq!(
            out.fragments.deletion_updates,
            vec![
                FragmentDeletionUpdate {
                    fragment_id: 5,
                    deletion_file: Some(deletion_file(3, 4))
                },
                FragmentDeletionUpdate {
                    fragment_id: 6,
                    deletion_file: None
                },
            ]
        );
        assert_eq!(out.changed_fragment_ids(), vec![3, 7, 5, 6]);
    }

    #[test]
    fn prepare_delete_index_retention_callback_rules() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, &[], false);

        // Single-segment + dropped-column: callback never invoked; single survives, dropped removed.
        let single = idx("id_single", 0, Some(&[1]), 1);
        let dropped_col = idx("dropped_col_idx", 99, Some(&[0, 1]), 1);
        let mut calls = 0;
        let out = run_delete(
            &parent,
            vec![],
            vec![1],
            vec![single.clone(), dropped_col],
            |_| {
                calls += 1;
                false
            },
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(calls, 0);
        assert_eq!(
            out.final_indices.iter().map(|i| i.uuid).collect::<Vec<_>>(),
            vec![single.uuid]
        );

        // Multi-segment untagged: callback queried only for bitmap segments; unknown kept;
        // empty pruned when sibling is live; earliest-created kept when all empty.
        let seg_live = idx("multi_idx", 0, Some(&[2]), 2);
        let seg_empty = idx("multi_idx", 0, Some(&[1]), 1);
        let seg_unknown = idx("multi_idx", 0, None, 3);
        let mut queried = Vec::new();
        let out_partial = run_delete(
            &parent,
            vec![],
            vec![1],
            vec![seg_live.clone(), seg_empty.clone(), seg_unknown.clone()],
            |i| {
                queried.push(i.uuid);
                i.uuid == seg_live.uuid
            },
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(queried.len(), 2);
        assert!(!queried.contains(&seg_unknown.uuid));
        assert_eq!(
            out_partial
                .final_indices
                .iter()
                .map(|i| i.uuid)
                .collect::<HashSet<Uuid>>(),
            HashSet::from([seg_live.uuid, seg_unknown.uuid])
        );

        let out_all_empty = run_delete(
            &parent,
            vec![],
            vec![1, 2],
            vec![seg_live.clone(), seg_empty.clone()],
            |_| false,
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(
            out_all_empty
                .final_indices
                .iter()
                .map(|i| i.uuid)
                .collect::<Vec<_>>(),
            vec![seg_empty.uuid]
        );

        // Tagged FRI table: callback never invoked; all segments + FRI survive.
        let fri = tagged_entry(&[(&[5], &[0])]);
        let mut tagged_parent = parent;
        tagged_parent.uses_tagged_frag_reuse = true;
        let mut tagged_calls = 0;
        let out_tagged = run_delete(
            &tagged_parent,
            vec![],
            vec![1, 2],
            vec![seg_live.clone(), seg_empty.clone(), fri.clone()],
            |_| {
                tagged_calls += 1;
                false
            },
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(tagged_calls, 0);
        assert_eq!(
            out_tagged
                .final_indices
                .iter()
                .map(|i| i.uuid)
                .collect::<HashSet<Uuid>>(),
            HashSet::from([seg_live.uuid, seg_empty.uuid, fri.uuid])
        );
        assert!(
            out_tagged
                .final_indices
                .iter()
                .any(|i| i.name == FRAG_REUSE_INDEX_NAME)
        );
    }

    #[test]
    fn prepare_delete_enforces_preconditions_and_clustering_header_validity() {
        let (schema, fmt) = (
            sample_schema(),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
        );
        let parent = header(&schema, &fmt, &[], false);

        let stale = PreparedIndices::new(Some(99), vec![], vec![], FragReuseUpdate::None);
        let err = Transaction::new(
            parent.version,
            Operation::Delete {
                updated_fragments: vec![],
                deleted_fragment_ids: vec![1],
                predicate: "true".into(),
            },
            None,
        )
        .prepare_delete(&parent, stale, |_| true, &default_build_config())
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains("prepared against manifest version")
        );

        let bad_cfg = default_build_config().with_clustering_definitions(vec![]);
        let err = run_delete(&parent, vec![], vec![1], vec![], |_| true, &bad_cfg).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains("can only be committed with UpdateConfig")
        );

        let mut tagged_parent = parent;
        tagged_parent.uses_tagged_frag_reuse = true;
        let mig_cfg = default_build_config().with_migration_next_row_id(50);
        let err = run_delete(
            &tagged_parent,
            vec![],
            vec![1],
            vec![tagged_entry(&[(&[5], &[0])])],
            |_| true,
            &mig_cfg,
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("stable row id migration")
        );

        let bad_clustering = vec![ClusteringDefinition {
            id: 5,
            columns: vec![FieldId::from(0)],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        let mut bad_cluster_parent = header(&schema, &fmt, &bad_clustering, false);
        bad_cluster_parent.max_clustering_id = 1;
        let err = run_delete(
            &bad_cluster_parent,
            vec![],
            vec![1],
            vec![],
            |_| true,
            &default_build_config(),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("above max_clustering_id")
        );
    }
}
