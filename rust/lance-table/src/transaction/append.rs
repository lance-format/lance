// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure logical preparation for [`Operation::Append`].
//!
//! Logical preparation consumes only [`ParentHeader`], [`PreparedIndices`],
//! and (only when an incoming fragment carries a pre-reserved non-zero ID
//! covered by an index bitmap) scoped existence information for those claimed
//! IDs. It never receives or inspects the parent's full fragment list.

use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use crate::format::ManifestBuildConfig;
use crate::format::clustering::ChangedReferences;
use crate::transaction::logical::{
    FragmentChanges, LogicalChangesDraft, ParentHeader, PreparedFragmentChanges,
    ResolvedPreconditions, finalize_fragment_changes, resolve_logical_preconditions,
};
use crate::transaction::prepare::PreparedIndices;
use crate::transaction::row_version::init_fresh_fragment_row_metadata;
use crate::transaction::{Operation, Transaction};

impl Transaction {
    /// Pure logical preparation for [`Operation::Append`].
    ///
    /// Takes only the parent snapshot's header and watermarks (`parent`), the
    /// prepared index list (`prepared`), scoped parent-existence info for any
    /// pre-reserved non-zero claimed IDs (`existing_claimed_ids`), and build
    /// configuration (`config`). Never inspects the parent's full fragment
    /// list.
    pub(crate) fn prepare_append(
        &self,
        parent: &ParentHeader<'_>,
        prepared: PreparedIndices,
        existing_claimed_ids: &RoaringBitmap,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedFragmentChanges> {
        let Operation::Append { fragments } = &self.operation else {
            return Err(Error::internal(format!(
                "prepare_append called for non-Append operation {}",
                self.operation.name()
            )));
        };

        let ResolvedPreconditions {
            original_indices,
            final_indices,
            frag_reuse: _,
            mut next_row_id,
        } = resolve_logical_preconditions(&self.operation, parent, prepared, config)?;

        let new_version = parent.version + 1;
        let mut next_fragment_id = parent.max_fragment_id.map(|id| id + 1).unwrap_or(0);

        let mut added = Vec::with_capacity(fragments.len());
        let mut was_auto_ids = Vec::with_capacity(fragments.len());
        for fragment in fragments {
            let mut fragment = fragment.clone();
            let was_auto_id = fragment.id == 0;
            Self::assign_fragment_id(&mut fragment, &mut next_fragment_id)?;
            added.push(fragment);
            was_auto_ids.push(was_auto_id);
        }

        if let Some(next_row_id) = &mut next_row_id {
            init_fresh_fragment_row_metadata(next_row_id, &mut added, new_version)?;
        }

        let mut changed_clustering_references = ChangedReferences::default();
        for fragment in &added {
            changed_clustering_references.fragment(fragment);
        }

        finalize_fragment_changes(
            parent,
            LogicalChangesDraft {
                fragments: FragmentChanges {
                    removed: Vec::new(),
                    deletion_updates: Vec::new(),
                    replaced: Vec::new(),
                    added,
                },
                was_auto_ids,
                original_indices,
                final_indices,
                changed_clustering_references,
                next_row_id,
            },
            existing_claimed_ids,
            config,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        ClusteringDefinition, DataFile, DataStorageFormat, DeletionFile, DeletionFileType,
        Fragment, IndexMetadata, ROW_ID_FIELD_ID, RowDatasetVersionMeta, RowDatasetVersionSequence,
        RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};
    use crate::transaction::logical::contested_claimed_fragment_ids;
    use crate::transaction::prepare::FragReuseUpdate;
    use crate::transaction::test_support::{default_build_config, sample_index_metadata};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::{FieldId, Schema};
    use lance_file::version::ConcreteFileVersion;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    fn sample_schema() -> Schema {
        let arrow = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
        Schema::try_from(&arrow).unwrap()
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

    fn run_append(
        parent: &ParentHeader<'_>,
        fragments: Vec<Fragment>,
        indices: Vec<IndexMetadata>,
        existing_claimed_ids: &RoaringBitmap,
        config: &ManifestBuildConfig,
    ) -> Result<PreparedFragmentChanges> {
        let prepared = PreparedIndices::new(
            Some(parent.version),
            indices.clone(),
            indices,
            FragReuseUpdate::None,
        );
        Transaction::new(parent.version, Operation::Append { fragments }, None).prepare_append(
            parent,
            prepared,
            existing_claimed_ids,
            config,
        )
    }

    fn inline_row_ids(frag: &Fragment) -> Vec<u64> {
        match frag.row_id_meta.as_ref().unwrap() {
            RowIdMeta::Inline(bytes) => read_row_ids(bytes).unwrap().iter().collect(),
            RowIdMeta::Column => panic!("expected inline row ids"),
        }
    }

    fn version_sequence(meta: &Option<RowDatasetVersionMeta>) -> Vec<u64> {
        meta.as_ref()
            .unwrap()
            .load_sequence()
            .unwrap()
            .versions()
            .collect()
    }

    fn btree_index(name: &str, index_version: i32) -> IndexMetadata {
        let mut idx = sample_index_metadata(name);
        idx.index_version = index_version;
        idx.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
            value: Vec::new(),
        }));
        idx
    }

    #[test]
    fn auto_id_append_prepares_without_manifest_or_parent_fragments() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], true);

        let mut f1 = Fragment::new(0).with_physical_rows(3);
        f1.add_file(
            "a.lance",
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );
        let mut f2 = Fragment::new(0).with_physical_rows(2);
        f2.add_file(
            "b.lance",
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
        );

        let mut idx = sample_index_metadata("id_idx");
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter(0..=9));

        assert!(
            contested_claimed_fragment_ids(&[f1.clone(), f2.clone()], std::slice::from_ref(&idx))
                .is_empty(),
            "auto-ID append must require zero scoped parent existence queries"
        );

        let out = run_append(
            &parent,
            vec![f1, f2],
            vec![idx],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();

        assert_eq!(out.version, 6);
        assert_eq!(out.max_fragment_id, Some(11));
        assert_eq!(out.next_row_id, Some(105));
        assert_eq!(out.changed_fragment_ids(), vec![10, 11]);
        assert!(out.fragments.removed.is_empty());
        assert!(out.promoted_schema.is_none());
        assert_eq!(inline_row_ids(&out.fragments.added[0]), vec![100, 101, 102]);
        assert_eq!(inline_row_ids(&out.fragments.added[1]), vec![103, 104]);

        for (frag, expected_len) in [(&out.fragments.added[0], 3), (&out.fragments.added[1], 2)] {
            assert_eq!(
                version_sequence(&frag.created_at_version_meta),
                vec![6; expected_len]
            );
            assert_eq!(
                version_sequence(&frag.last_updated_at_version_meta),
                vec![6; expected_len]
            );
        }
    }

    #[test]
    fn auto_id_append_rejects_stale_index_coverage_above_watermark_without_parent_reads() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], false);

        let mut idx = sample_index_metadata("stale_idx");
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 10]));

        let err = run_append(
            &parent,
            vec![Fragment::new(0).with_physical_rows(1)],
            vec![idx.clone()],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&format!(
                "Cannot claim fragment id 10: index stale_idx (segment {}) still records \
                 coverage for that id. Reserve a fresh fragment id",
                idx.uuid
            )),
            "{err}"
        );
    }

    #[test]
    fn pre_reserved_id_append_scoped_claim_validation() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], false);

        let mut idx = sample_index_metadata("id_idx");
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 4, 7]));

        let frag8 = Fragment::new(8).with_physical_rows(2);
        assert!(
            contested_claimed_fragment_ids(
                std::slice::from_ref(&frag8),
                std::slice::from_ref(&idx)
            )
            .is_empty()
        );
        let out8 = run_append(
            &parent,
            vec![frag8],
            vec![idx.clone()],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out8.changed_fragment_ids(), vec![8]);
        assert_eq!(out8.max_fragment_id, Some(9));

        let frag4 = Fragment::new(4).with_physical_rows(2);
        assert_eq!(
            contested_claimed_fragment_ids(
                std::slice::from_ref(&frag4),
                std::slice::from_ref(&idx)
            ),
            vec![4]
        );
        let err = run_append(
            &parent,
            vec![frag4.clone()],
            vec![idx.clone()],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&format!(
                "Cannot claim fragment id 4: index id_idx (segment {}) still records \
                 coverage for that id. Reserve a fresh fragment id",
                idx.uuid
            )),
            "{err}"
        );

        let out4_existing = run_append(
            &parent,
            vec![frag4],
            vec![idx],
            &RoaringBitmap::from_iter([4]),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out4_existing.changed_fragment_ids(), vec![4]);
    }

    #[test]
    fn prepare_append_promotes_legacy_blob_v2_and_validates_carriers_and_clustering() {
        let mut blob_field = ArrowField::new("blob", DataType::LargeBinary, true);
        blob_field.set_metadata(HashMap::from([(
            BLOB_META_KEY.to_string(),
            "true".to_string(),
        )]));
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            blob_field,
        ]);
        let schema = Schema::try_from(&arrow).unwrap();
        assert!(schema.field("blob").unwrap().is_blob());
        assert!(!schema.field("blob").unwrap().is_blob_v2());

        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let clustering = vec![ClusteringDefinition {
            id: 2,
            columns: vec![FieldId::from(0)],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        let mut parent = header(&schema, &storage_format, &clustering, false);
        parent.field_high_water = FieldId::from(10);

        let mut frag = Fragment::new(0).with_physical_rows(1);
        frag.files = vec![DataFile::new(
            "blob22.lance",
            vec![FieldId::from(0), FieldId::from(1)],
            vec![0, 1],
            ConcreteFileVersion::V2_2,
            None,
            None,
        )];
        frag.clustering_id = Some(2);
        let out = run_append(
            &parent,
            vec![frag],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        let promoted_schema = out.promoted_schema.expect("expected blob v2 promotion");
        let promoted = promoted_schema.field("blob").unwrap();
        assert!(promoted.is_blob_v2());
        assert!(promoted.children.iter().all(|c| c.id > FieldId::from(10)));

        let mut bad_cluster = Fragment::new(0).with_physical_rows(1);
        bad_cluster.clustering_id = Some(99);
        let err = run_append(
            &parent,
            vec![bad_cluster],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains("references clustering definition 99"),
            "{err}"
        );

        let mut bad_carrier = Fragment::new(0).with_physical_rows(1);
        bad_carrier.row_id_meta = Some(RowIdMeta::Column);
        bad_carrier.files = vec![DataFile::new(
            "no_carrier.lance",
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        )];
        let err = run_append(
            &parent,
            vec![bad_carrier],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(&ROW_ID_FIELD_ID.to_string())
                || err.to_string().contains("row lineage")
                || err.to_string().contains("row id"),
            "{err}"
        );
    }

    #[test]
    fn prepare_append_retry_rebase_and_unconditional_version_stamp() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let mut parent_v5 = header(&schema, &storage_format, &[], true);
        parent_v5.range_segments_enabled = true;

        let stale_meta = RowDatasetVersionMeta::from_sequence(
            &RowDatasetVersionSequence::from_uniform_row_count(4, 999),
        )
        .unwrap();
        let mut incoming = Fragment::new(0).with_physical_rows(4);
        incoming.created_at_version_meta = Some(stale_meta.clone());
        incoming.last_updated_at_version_meta = Some(stale_meta);

        let out_v6_a = run_append(
            &parent_v5,
            vec![incoming.clone()],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        let out_v6_b = run_append(
            &parent_v5,
            vec![incoming.clone()],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out_v6_a.fragments.added, out_v6_b.fragments.added);
        assert_eq!(out_v6_a.max_fragment_id, out_v6_b.max_fragment_id);
        assert_eq!(out_v6_a.next_row_id, out_v6_b.next_row_id);

        let mut parent_v6 = parent_v5;
        parent_v6.version = 6;
        parent_v6.max_fragment_id = Some(10);
        parent_v6.next_row_id = 110;
        let out_v7 = run_append(
            &parent_v6,
            vec![incoming],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out_v7.version, 7);
        assert_eq!(out_v7.changed_fragment_ids(), vec![11]);
        assert_eq!(out_v7.next_row_id, Some(114));
        assert_eq!(
            version_sequence(&out_v7.fragments.added[0].created_at_version_meta),
            vec![7, 7, 7, 7]
        );
        assert_eq!(
            version_sequence(&out_v7.fragments.added[0].last_updated_at_version_meta),
            vec![7, 7, 7, 7]
        );

        let mut gapped = RowIdSequence::from(110u64..120);
        gapped.extend(RowIdSequence::from(1_000_000u64..1_000_010));
        let original_bytes = write_row_ids(&gapped);
        let mut gapped_frag = Fragment::new(0).with_physical_rows(20);
        gapped_frag.row_id_meta = Some(RowIdMeta::Inline(original_bytes.clone().into()));
        let out_gapped = run_append(
            &parent_v6,
            vec![gapped_frag],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_ne!(
            out_gapped.fragments.added[0].row_id_meta,
            Some(RowIdMeta::Inline(original_bytes.into()))
        );
    }

    #[test]
    fn prepare_append_rejects_derived_deletion_file_on_id_reassignment() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], false);

        let mut frag = Fragment::new(0).with_physical_rows(5);
        frag.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });
        let err = run_append(
            &parent,
            vec![frag],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("Cannot assign fragment id 10"),
            "{err}"
        );
    }

    #[test]
    fn prepare_append_empty_parent_and_empty_append() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let mut parent = header(&schema, &storage_format, &[], false);
        parent.fragment_count = 0;
        parent.max_fragment_id = None;

        let empty = run_append(
            &parent,
            vec![],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(empty.max_fragment_id, None);
        assert!(empty.changed_fragment_ids().is_empty());
        assert_eq!(empty.next_row_id, None);

        let out = run_append(
            &parent,
            vec![
                Fragment::new(0).with_physical_rows(2),
                Fragment::new(0).with_physical_rows(3),
            ],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out.changed_fragment_ids(), vec![0, 1]);
        assert_eq!(out.max_fragment_id, Some(1));
        assert_eq!(out.next_row_id, None);
        for frag in &out.fragments.added {
            assert!(frag.row_id_meta.is_none());
            assert!(frag.created_at_version_meta.is_none());
            assert!(frag.last_updated_at_version_meta.is_none());
        }

        let mut idx = sample_index_metadata("stale_zero");
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
        let err = run_append(
            &parent,
            vec![Fragment::new(0).with_physical_rows(1)],
            vec![idx],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("Cannot claim fragment id 0"),
            "{err}"
        );
    }

    #[test]
    fn prepare_append_mixed_auto_and_pre_reserved_preserves_incoming_order() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], true);

        let out = run_append(
            &parent,
            vec![
                Fragment::new(4).with_physical_rows(2),
                Fragment::new(0).with_physical_rows(3),
                Fragment::new(2).with_physical_rows(1),
            ],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();

        assert_eq!(out.changed_fragment_ids(), vec![2, 4, 10]);
        assert_eq!(out.max_fragment_id, Some(10));
        assert_eq!(out.next_row_id, Some(106));
        assert_eq!(inline_row_ids(&out.fragments.added[0]), vec![105]);
        assert_eq!(inline_row_ids(&out.fragments.added[1]), vec![100, 101]);
        assert_eq!(inline_row_ids(&out.fragments.added[2]), vec![102, 103, 104]);

        let mut idx = sample_index_metadata("multi_idx");
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter([2, 4]));
        let err = run_append(
            &parent,
            vec![
                Fragment::new(4).with_physical_rows(2),
                Fragment::new(2).with_physical_rows(1),
            ],
            vec![idx],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("Cannot claim fragment id 4"),
            "{err}"
        );
    }

    #[test]
    fn prepare_append_rejects_row_ids_on_non_empty_non_stable_parent_and_allows_empty() {
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let non_empty_parent = header(&schema, &storage_format, &[], false);

        let mut aliased_idx = btree_index("btree_idx", 0);
        aliased_idx.local_fragment_aliases = BTreeMap::from([(0, 0)]);

        let mut frag_with_row_ids = Fragment::new(0).with_physical_rows(2);
        frag_with_row_ids.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0u64..2)).into(),
        ));

        let err = run_append(
            &non_empty_parent,
            vec![frag_with_row_ids.clone()],
            vec![aliased_idx],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("All fragments must have row ids"),
            "{err}"
        );

        let migration_config = default_build_config()
            .with_use_stable_row_ids(true)
            .with_migration_next_row_id(50);
        let err = run_append(
            &non_empty_parent,
            vec![Fragment::new(0).with_physical_rows(2)],
            vec![],
            &RoaringBitmap::new(),
            &migration_config,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("All fragments must have row ids"),
            "{err}"
        );

        let mut empty_parent = header(&schema, &storage_format, &[], false);
        empty_parent.fragment_count = 0;
        let out = run_append(
            &empty_parent,
            vec![frag_with_row_ids],
            vec![],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        assert_eq!(out.changed_fragment_ids(), vec![10]);

        let out_mig = run_append(
            &empty_parent,
            vec![Fragment::new(0).with_physical_rows(2)],
            vec![],
            &RoaringBitmap::new(),
            &migration_config,
        )
        .unwrap();
        assert_eq!(out_mig.next_row_id, Some(52));
    }

    #[test]
    fn prepare_append_defers_feature_flags_and_index_policy_to_manifest_assembly() {
        // Demonstrates the exact boundary when feature_flags.rs remains
        // `&mut Manifest`-coupled: `prepare_append` prepares fragments and
        // watermarks without deriving feature flags, rejecting invalid
        // `local_fragment_aliases`, or clearing untracked `minor_version`.
        // Callers that consume `PreparedFragmentChanges` without
        // `finalize_manifest` must apply those policy checks themselves.
        let schema = sample_schema();
        let storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &storage_format, &[], true);

        let mut aliased_idx = btree_index("aliased_idx", 0);
        aliased_idx.local_fragment_aliases = BTreeMap::from([(0, 0)]);
        aliased_idx.minor_version = 5;

        let mut frag = Fragment::new(0).with_physical_rows(2);
        frag.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(bytes::Bytes::from_static(&[1, 2, 3])),
        });

        let prepared = run_append(
            &parent,
            vec![frag],
            vec![aliased_idx],
            &RoaringBitmap::new(),
            &default_build_config(),
        )
        .unwrap();
        // Untracked minor_version and alias rejection are deferred to
        // manifest finalization (`assemble_manifest` + `apply_index_minor_versions`).
        assert_eq!(prepared.final_indices[0].minor_version, 5);
        assert!(
            prepared.final_indices[0]
                .validate_local_fragment_aliases_for_manifest(parent.uses_stable_row_ids)
                .is_err()
        );
    }
}
