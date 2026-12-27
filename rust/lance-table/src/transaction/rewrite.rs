// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure logical preparation for [`Operation::Rewrite`].
//!
//! Logical preparation consumes only [`ParentHeader`], [`PreparedIndices`],
//! scoped parent-existence information for the rewrite's source fragment IDs,
//! and (only when an output fragment carries a pre-reserved non-zero ID
//! covered by an index bitmap) scoped parent-existence information for those
//! claimed output IDs. It never receives or inspects the parent's full
//! fragment list.

use std::collections::HashSet;

use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::format::clustering::ChangedReferences;
use crate::format::{IndexMetadata, Manifest, ManifestBuildConfig};
use crate::system_index::frag_reuse::{FRAG_REUSE_INDEX_NAME, is_frag_reuse_index_entry};
use crate::transaction::logical::{
    FragmentChanges, LogicalChangesDraft, ParentHeader, PreparedFragmentChanges,
    ResolvedPreconditions, finalize_fragment_changes, resolve_logical_preconditions,
};
use crate::transaction::prepare::{FragReuseUpdate, PreparedIndices};
use crate::transaction::{Operation, RewriteGroup, Transaction};

/// Distinct source fragment IDs referenced by `groups` whose live presence in
/// the parent snapshot must be verified by [`Transaction::prepare_rewrite`].
pub(super) fn rewrite_source_fragment_ids(groups: &[RewriteGroup]) -> Vec<u64> {
    let mut ids: Vec<u64> = groups
        .iter()
        .flat_map(|group| group.old_fragments.iter().map(|f| f.id))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

impl Transaction {
    /// Pure logical preparation for [`Operation::Rewrite`].
    ///
    /// Takes only the parent snapshot's header and watermarks (`parent`), the
    /// prepared index list (`prepared`), scoped live-existence info for the
    /// rewrite's source fragment IDs (`existing_source_ids`), scoped
    /// parent-existence info for any contested pre-reserved non-zero output
    /// IDs (`existing_claimed_ids`, checked against the parent snapshot prior
    /// to removing `old_fragments`), and build configuration (`config`). Never
    /// inspects the parent's full fragment list.
    pub(crate) fn prepare_rewrite(
        &self,
        parent: &ParentHeader<'_>,
        prepared: PreparedIndices,
        existing_source_ids: &HashSet<u64>,
        existing_claimed_ids: &RoaringBitmap,
        config: &ManifestBuildConfig,
        current_manifest: Option<&Manifest>,
    ) -> Result<PreparedFragmentChanges> {
        let Operation::Rewrite { groups, .. } = &self.operation else {
            return Err(Error::internal(format!(
                "prepare_rewrite called for non-Rewrite operation {}",
                self.operation.name()
            )));
        };

        let ResolvedPreconditions {
            original_indices,
            mut final_indices,
            frag_reuse,
            next_row_id,
        } = resolve_logical_preconditions(&self.operation, parent, prepared, config)?;

        let mut next_fragment_id = parent.max_fragment_id.map(|id| id + 1).unwrap_or(0);

        let mut removed = Vec::new();
        let mut seen_sources = HashSet::new();
        let mut added = Vec::new();
        let mut was_auto_ids = Vec::new();
        let mut changed_clustering_references = ChangedReferences::default();

        // Version metadata for rewritten fragments is handled by the compaction code
        // (recalc_versions_for_rewritten_fragments) which preserves version information
        // from the original fragments. We don't modify it here.
        for group in groups {
            if group.old_fragments.is_empty() {
                return Err(Error::invalid_input(
                    "Rewrite groups must contain at least one old fragment",
                ));
            }
            for old_fragment in &group.old_fragments {
                if !existing_source_ids.contains(&old_fragment.id) {
                    return Err(Error::commit_conflict_source(
                        parent.version,
                        format!(
                            "dataset does not contain a fragment a rewrite operation wants to replace: id={}",
                            old_fragment.id
                        )
                        .into(),
                    ));
                }
                if !seen_sources.insert(old_fragment.id) {
                    return Err(Error::commit_conflict_source(
                        parent.version,
                        format!(
                            "a rewrite operation attempts to replace fragment id={} more than once",
                            old_fragment.id
                        )
                        .into(),
                    ));
                }
                removed.push(old_fragment.id);
            }
            for fragment in &group.new_fragments {
                let mut fragment = fragment.clone();
                let was_auto_id = fragment.id == 0;
                Self::assign_fragment_id(&mut fragment, &mut next_fragment_id)?;
                changed_clustering_references.fragment(&fragment);
                added.push(fragment);
                was_auto_ids.push(was_auto_id);
            }
        }

        self.apply_rewrite_index_maintenance(
            &mut final_indices,
            &frag_reuse,
            parent.schema,
            next_row_id.is_some(),
            &mut changed_clustering_references,
            current_manifest,
        )?;

        finalize_fragment_changes(
            parent,
            LogicalChangesDraft {
                fragments: FragmentChanges {
                    removed,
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

    /// Apply [`Operation::Rewrite`]'s index-bitmap maintenance,
    /// overlay-staleness pruning, and fragment-reuse-index splicing.
    fn apply_rewrite_index_maintenance(
        &self,
        final_indices: &mut Vec<IndexMetadata>,
        frag_reuse: &FragReuseUpdate,
        schema: &Schema,
        uses_stable_row_ids: bool,
        changed_clustering_references: &mut ChangedReferences,
        current_manifest: Option<&Manifest>,
    ) -> Result<()> {
        let Operation::Rewrite {
            groups,
            rewritten_indices,
            frag_reuse_index,
        } = &self.operation
        else {
            return Err(Error::internal(format!(
                "apply_rewrite_index_maintenance called for non-Rewrite operation {}",
                self.operation.name()
            )));
        };

        // Groups covered by the stable-partition transitions
        // redistribute rows across their destinations, so index
        // bitmaps must not follow them: the retired source ids stay
        // in the bitmaps as provenance and the tagged fragment reuse
        // entry records the row-level translation. Only the
        // order-preserving groups take part in bitmap maintenance
        // below.
        let assembly = match frag_reuse {
            FragReuseUpdate::Rewrite(assembly) => Some(assembly.as_ref()),
            _ => None,
        };
        let ordered_groups = Self::ordered_rewrite_groups(
            groups,
            assembly.map(|assembly| &assembly.reordered_sources),
        )?;

        if uses_stable_row_ids {
            // We can re-use indices, but need to rewrite the fragment bitmaps.
            //
            // An address-domain index the commit path remapped eagerly (no FRI,
            // no deferral) is already fully migrated here: its uuid, files and
            // bitmap were rewritten in place by `handle_rewrite_indices`, below,
            // exactly as a non-stable-row-id rewrite migrates one. The per-index
            // loop that follows must not touch those again, so it skips any index
            // whose uuid is one `handle_rewrite_indices` just produced.
            let remapped_new_ids: HashSet<Uuid> =
                rewritten_indices.iter().map(|idx| idx.new_id).collect();
            if !rewritten_indices.is_empty() {
                Self::handle_rewrite_indices(
                    final_indices,
                    rewritten_indices,
                    &ordered_groups,
                    current_manifest,
                )?;
            }
            let deferred_remap = frag_reuse_index.is_some() || assembly.is_some();
            for index in final_indices.iter_mut() {
                // Its bitmap is lineage, not coverage, and a straddling
                // group would fail the recalculation.
                if is_frag_reuse_index_entry(index) || remapped_new_ids.contains(&index.uuid) {
                    continue;
                }
                // The files still hold the source addresses. Readers can derive
                // the new coverage from the FRI for as long as it is retained.
                if deferred_remap && index.results_are_row_addrs() {
                    continue;
                }
                let can_follow_stable_row_ids = index.can_follow_stable_row_ids();
                if let Some(fragment_bitmap) = &mut index.fragment_bitmap {
                    *fragment_bitmap = if !can_follow_stable_row_ids {
                        // Stable row ids survive a rewrite, so a row-id-domain index
                        // can simply follow its data to the new fragments. An
                        // address-domain index this commit did not remap above
                        // cannot. Neither can a plugin whose identifier domain is
                        // unknown: its stored addresses may point into fragments the
                        // rewrite dropped. Claiming coverage of the new fragments
                        // would make it answer queries with addresses that no longer
                        // resolve, so drop the rewritten fragments from its coverage
                        // instead and let the scanner fall back to a full scan for
                        // them.
                        Self::drop_rewritten_fragments(fragment_bitmap, &ordered_groups)
                    } else {
                        Self::recalculate_fragment_bitmap(fragment_bitmap, &ordered_groups)?
                    };
                }
            }
        } else {
            Self::handle_rewrite_indices(
                final_indices,
                rewritten_indices,
                &ordered_groups,
                current_manifest,
            )?;
        }

        // A full compaction materializes a fragment's overlays into fresh
        // base data. Any index older than one of those overlays was built on
        // the pre-overlay values, so drop the rewritten fragment from its
        // coverage to keep it from serving stale values.
        Self::prune_overlay_stale_fields_from_indices(final_indices, groups, schema);

        match (frag_reuse_index, assembly) {
            // Tagged history: splice the entry the commit path
            // assembled against the current manifest, never the
            // operation's own entry (the caller's intent, which the
            // assembly merged and validated).
            (_, Some(assembly)) => {
                // A consistency check on the assembly, not the
                // concurrency protection. Concurrent rewrites are
                // handled by the commit path, which re-assembles the
                // entry against the latest manifest on every attempt
                // and commits with compare-and-swap, so an assembly
                // built on a stale entry never reaches this splice
                // through that path. What this refuses is an
                // assembled entry whose recorded base is not the
                // entry in the manifest being built (an entry
                // assembled by hand, or carried over from another
                // base): splicing it would replace the transitions
                // that entry already holds.
                let existing_version = final_indices
                    .iter()
                    .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                    .map(|idx| idx.dataset_version);
                if existing_version != assembly.base_entry_version {
                    return Err(Error::invalid_input(format!(
                        "the {} index entry in this manifest is at version {:?} but the \
                         rewrite's entry was assembled against version {:?}; rebuild it \
                         through the lance commit path, which assembles the entry against \
                         the manifest it commits to",
                        FRAG_REUSE_INDEX_NAME, existing_version, assembly.base_entry_version,
                    )));
                }
                final_indices.retain(|idx| idx.name != assembly.entry.name);
                changed_clustering_references.index_segment(&assembly.entry);
                final_indices.push(assembly.entry.clone());
            }
            // v0 snapshot: splice verbatim, byte-identical to the
            // historical behavior. The chokepoint above already
            // rejected tagged snapshots.
            (Some(entry), None) => {
                final_indices.retain(|idx| idx.name != entry.name);
                changed_clustering_references.index_segment(entry);
                final_indices.push(entry.clone());
            }
            (None, None) => {}
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        ClusteringDefinition, DataFile, DataStorageFormat, DeletionFile, DeletionFileType,
        Fragment, ROW_ID_FIELD_ID, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta,
    };
    use crate::rowids::{RowIdSequence, read_row_ids, write_row_ids};
    use crate::transaction::logical::contested_claimed_fragment_ids;
    use crate::transaction::test_support::{
        default_build_config, overlay_with_field, sample_index_metadata, tagged_entry,
    };
    use crate::transaction::{RewrittenIndex, TaggedRewriteAssembly};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;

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
        clustering: &'a [ClusteringDefinition],
        uses_stable_row_ids: bool,
    ) -> ParentHeader<'a> {
        ParentHeader {
            version: 5,
            schema,
            data_storage_format: fmt,
            fragment_count: 10,
            max_fragment_id: Some(19),
            next_row_id: 100,
            field_high_water: schema.max_field_id().unwrap_or(-1),
            uses_stable_row_ids,
            uses_tagged_frag_reuse: false,
            clustering,
            max_clustering_id: clustering.iter().map(|c| c.id).max().unwrap_or(0),
            range_segments_enabled: false,
        }
    }

    fn frag_with_lineage(
        id: u64,
        row_ids: std::ops::Range<u64>,
        created: u64,
        updated: u64,
    ) -> Fragment {
        let len = (row_ids.end - row_ids.start) as usize;
        let mut frag = Fragment::new(id).with_physical_rows(len);
        frag.add_file(
            format!("f_{id}.lance"),
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            None,
        );
        frag.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(row_ids)).into(),
        ));
        let vmeta = |v| {
            Some(
                RowDatasetVersionMeta::from_sequence(
                    &RowDatasetVersionSequence::from_uniform_row_count(len as u64, v),
                )
                .unwrap(),
            )
        };
        frag.created_at_version_meta = vmeta(created);
        frag.last_updated_at_version_meta = vmeta(updated);
        frag
    }

    fn btree(name: &str, ver: i32, bitmap: &[u32]) -> IndexMetadata {
        let mut idx = sample_index_metadata(name);
        idx.fields = vec![0];
        idx.dataset_version = 2;
        idx.index_version = ver;
        idx.fragment_bitmap = Some(RoaringBitmap::from_iter(bitmap.iter().copied()));
        idx.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".into(),
            value: Vec::new(),
        }));
        idx
    }

    #[derive(Default)]
    struct RewriteExtras {
        rewritten_indices: Vec<RewrittenIndex>,
        frag_reuse_index: Option<IndexMetadata>,
        indices: Vec<IndexMetadata>,
        frag_reuse: FragReuseUpdate,
        existing_claimed_ids: RoaringBitmap,
    }

    fn run_rewrite(
        parent: &ParentHeader<'_>,
        groups: Vec<RewriteGroup>,
        existing_source_ids: &HashSet<u64>,
        extras: RewriteExtras,
    ) -> Result<PreparedFragmentChanges> {
        let prepared = PreparedIndices::new(
            Some(parent.version),
            extras.indices.clone(),
            extras.indices,
            extras.frag_reuse,
        );
        Transaction::new(
            parent.version,
            Operation::Rewrite {
                groups,
                rewritten_indices: extras.rewritten_indices,
                frag_reuse_index: extras.frag_reuse_index,
            },
            None,
        )
        .prepare_rewrite(
            parent,
            prepared,
            existing_source_ids,
            &extras.existing_claimed_ids,
            &default_build_config(),
            None,
        )
    }

    #[test]
    fn prepare_rewrite_preserves_lineage_assigns_auto_ids_and_handles_past_the_end_sources() {
        let schema = sample_schema();
        let fmt = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &fmt, &[], true);

        let groups = vec![
            RewriteGroup {
                old_fragments: vec![Fragment::new(1), Fragment::new(2)],
                new_fragments: vec![
                    frag_with_lineage(15, 10..13, 2, 4),
                    frag_with_lineage(16, 20..22, 3, 5),
                ],
            },
            RewriteGroup {
                old_fragments: vec![Fragment::new(5), Fragment::new(8)],
                new_fragments: vec![frag_with_lineage(0, 30..32, 1, 2)],
            },
        ];
        assert_eq!(rewrite_source_fragment_ids(&groups), vec![1, 2, 5, 8]);
        let out = run_rewrite(
            &parent,
            groups,
            &HashSet::from([1, 2, 5, 8]),
            Default::default(),
        )
        .unwrap();
        assert_eq!(out.version, 6);
        assert_eq!(out.fragments.removed, vec![1, 2, 5, 8]);
        assert_eq!(
            out.fragments.added.iter().map(|f| f.id).collect::<Vec<_>>(),
            vec![15, 16, 20]
        );
        assert_eq!(out.changed_fragment_ids(), vec![1, 2, 5, 8, 15, 16, 20]);
        assert_eq!(out.max_fragment_id, Some(20));
        assert_eq!(out.next_row_id, Some(100));
        let RowIdMeta::Inline(bytes) = out.fragments.added[0].row_id_meta.as_ref().unwrap() else {
            panic!("expected inline row ids");
        };
        assert_eq!(
            read_row_ids(bytes).unwrap().iter().collect::<Vec<_>>(),
            vec![10, 11, 12]
        );
        assert_eq!(
            out.fragments.added[0]
                .last_updated_at_version_meta
                .as_ref()
                .unwrap()
                .load_sequence()
                .unwrap()
                .versions()
                .collect::<Vec<_>>(),
            vec![4, 4, 4]
        );

        // Non-contiguous past-the-end source order `[3, 0] -> [10]`.
        let mut small = header(&schema, &fmt, &[], false);
        small.fragment_count = 4;
        small.max_fragment_id = Some(3);
        let past_end = run_rewrite(
            &small,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(3), Fragment::new(0)],
                new_fragments: vec![Fragment::new(10)],
            }],
            &HashSet::from([0, 3]),
            Default::default(),
        )
        .unwrap();
        assert_eq!(past_end.fragments.removed, vec![3, 0]);
        assert_eq!(past_end.max_fragment_id, Some(10));
    }

    #[rstest]
    #[case::empty_old(vec![RewriteGroup { old_fragments: vec![], new_fragments: vec![Fragment::new(20)] }], true, "Rewrite groups must contain at least one old fragment")]
    #[case::missing_single(vec![RewriteGroup { old_fragments: vec![Fragment::new(7)], new_fragments: vec![Fragment::new(0)] }], false, "id=7")]
    #[case::missing_second(vec![RewriteGroup { old_fragments: vec![Fragment::new(1), Fragment::new(7)], new_fragments: vec![Fragment::new(0)] }], false, "id=7")]
    #[case::dup_within(vec![RewriteGroup { old_fragments: vec![Fragment::new(2), Fragment::new(2)], new_fragments: vec![Fragment::new(0)] }], false, "id=2")]
    #[case::dup_across(vec![
        RewriteGroup { old_fragments: vec![Fragment::new(1), Fragment::new(2)], new_fragments: vec![Fragment::new(0)] },
        RewriteGroup { old_fragments: vec![Fragment::new(2), Fragment::new(3)], new_fragments: vec![Fragment::new(0)] },
    ], false, "id=2")]
    fn prepare_rewrite_rejects_invalid_sources(
        #[case] groups: Vec<RewriteGroup>,
        #[case] expect_invalid_input: bool,
        #[case] expected: &str,
    ) {
        let schema = sample_schema();
        let fmt = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let err = run_rewrite(
            &header(&schema, &fmt, &[], false),
            groups,
            &HashSet::from([0, 1, 2, 3]),
            Default::default(),
        )
        .unwrap_err();
        if expect_invalid_input {
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        } else {
            assert!(matches!(err, Error::CommitConflict { .. }), "{err:?}");
        }
        assert!(err.to_string().contains(expected), "{err}");
    }

    #[test]
    fn prepare_rewrite_scoped_claim_validation() {
        let schema = sample_schema();
        let fmt = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let parent = header(&schema, &fmt, &[], false);
        let idx = btree("stale_idx", 1, &[1, 4, 20]);
        let src = HashSet::from([1]);

        let err = run_rewrite(
            &parent,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![Fragment::new(0)],
            }],
            &src,
            RewriteExtras {
                indices: vec![idx.clone()],
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("Cannot claim fragment id 20")
        );

        let ok_fresh = run_rewrite(
            &parent,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![Fragment::new(25)],
            }],
            &src,
            RewriteExtras {
                indices: vec![idx.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ok_fresh.changed_fragment_ids(), vec![1, 25]);

        let contested_groups = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1)],
            new_fragments: vec![Fragment::new(4)],
        }];
        assert_eq!(
            contested_claimed_fragment_ids(
                contested_groups.iter().flat_map(|g| g.new_fragments.iter()),
                std::slice::from_ref(&idx)
            ),
            vec![4]
        );
        let err = run_rewrite(
            &parent,
            contested_groups.clone(),
            &src,
            RewriteExtras {
                indices: vec![idx.clone()],
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("Cannot claim fragment id 4")
        );
        let ok = run_rewrite(
            &parent,
            contested_groups,
            &src,
            RewriteExtras {
                indices: vec![idx],
                existing_claimed_ids: RoaringBitmap::from_iter([4]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ok.changed_fragment_ids(), vec![1, 4]);
    }

    #[test]
    fn prepare_rewrite_index_maintenance_overlay_pruning_and_fri_splicing() {
        let schema = sample_schema();
        let fmt = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let clustering = vec![ClusteringDefinition {
            id: 3,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        let mut parent = header(&schema, &fmt, &clustering, true);

        let mut old1 = Fragment::new(1);
        old1.overlays.push(overlay_with_field(1, 5));
        let groups = vec![RewriteGroup {
            old_fragments: vec![old1, Fragment::new(2)],
            new_fragments: vec![frag_with_lineage(25, 0..4, 1, 2)],
        }];

        let row_id_idx = btree("row_id_idx", 0, &[0, 1, 2]);
        let mut overlay_stale = btree("overlay_stale", 0, &[0, 1, 2]);
        overlay_stale.fields = vec![1];
        let mut plugin = btree("plugin", 0, &[0, 1, 2]);
        plugin.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/example.Custom".into(),
            value: vec![1],
        }));
        let eager = btree("eager_addr", 1, &[0, 1, 2]);
        let eager_new_uuid = Uuid::new_v4();
        let unremapped = btree("unremapped_addr", 1, &[0, 1, 2]);

        let out = run_rewrite(
            &parent,
            groups,
            &HashSet::from([1, 2]),
            RewriteExtras {
                rewritten_indices: vec![RewrittenIndex {
                    old_id: eager.uuid,
                    new_id: eager_new_uuid,
                    new_index_details: (**eager.index_details.as_ref().unwrap()).clone(),
                    new_index_version: 1,
                    new_index_files: None,
                    new_minor_version: Some(3),
                }],
                indices: vec![row_id_idx, overlay_stale, plugin, eager, unremapped],
                ..Default::default()
            },
        )
        .unwrap();
        let bmap = |name: &str| {
            out.final_indices
                .iter()
                .find(|i| i.name == name)
                .unwrap()
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(bmap("row_id_idx"), vec![0, 25]);
        assert_eq!(bmap("overlay_stale"), vec![0]);
        assert_eq!(bmap("plugin"), vec![0]);
        assert_eq!(bmap("eager_addr"), vec![0, 25]);
        assert_eq!(bmap("unremapped_addr"), vec![0]);

        parent.uses_tagged_frag_reuse = true;
        let g1 = vec![RewriteGroup {
            old_fragments: vec![Fragment::new(1)],
            new_fragments: vec![frag_with_lineage(25, 0..2, 1, 2)],
        }];
        let mut v0_fri = sample_index_metadata(FRAG_REUSE_INDEX_NAME);
        v0_fri.index_version = 0;
        let err = run_rewrite(
            &parent,
            g1.clone(),
            &HashSet::from([1]),
            RewriteExtras {
                frag_reuse_index: Some(v0_fri),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("v0 fragment reuse snapshot")
        );

        let mut spliced = tagged_entry(&[(&[1], &[25])]);
        spliced.dataset_version = 6;
        spliced.clustering_id = Some(3);
        let addr = btree("addr", 1, &[0, 1]);
        let bad = Arc::new(TaggedRewriteAssembly {
            entry: spliced.clone(),
            base_entry_version: Some(99),
            reordered_sources: RoaringBitmap::from_iter([1]),
            undeferrable_segments: vec![],
        });
        let err = run_rewrite(
            &parent,
            g1.clone(),
            &HashSet::from([1]),
            RewriteExtras {
                indices: vec![addr.clone()],
                frag_reuse: FragReuseUpdate::Rewrite(bad),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains("assembled against version Some(99)")
        );

        let ok_asm = Arc::new(TaggedRewriteAssembly {
            entry: spliced.clone(),
            base_entry_version: None,
            reordered_sources: RoaringBitmap::from_iter([1]),
            undeferrable_segments: vec![],
        });
        let out_fri = run_rewrite(
            &parent,
            g1,
            &HashSet::from([1]),
            RewriteExtras {
                indices: vec![addr],
                frag_reuse: FragReuseUpdate::Rewrite(ok_asm),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            out_fri
                .final_indices
                .iter()
                .any(|i| i.name == FRAG_REUSE_INDEX_NAME && i.uuid == spliced.uuid)
        );
        assert_eq!(
            out_fri
                .final_indices
                .iter()
                .find(|i| i.name == "addr")
                .unwrap()
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn prepare_rewrite_row_id_consistency_blob_v2_range_segments_carriers_and_clustering() {
        let mut blob_field = ArrowField::new("blob", DataType::LargeBinary, true);
        blob_field.set_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())]));
        let schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            blob_field,
        ]))
        .unwrap();
        let fmt = DataStorageFormat::new(ConcreteFileVersion::V2_0);
        let clustering = vec![ClusteringDefinition {
            id: 2,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];

        let err = run_rewrite(
            &header(&schema, &fmt, &[], true),
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![Fragment::new(25).with_physical_rows(2)],
            }],
            &HashSet::from([1]),
            Default::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("All fragments must have row ids")
        );

        let mut ns = header(&schema, &fmt, &[], false);
        ns.fragment_count = 2;
        let err = run_rewrite(
            &ns,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![frag_with_lineage(25, 0..2, 1, 1)],
            }],
            &HashSet::from([1]),
            Default::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains("All fragments must have row ids")
        );
        let ok_full = run_rewrite(
            &ns,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(0), Fragment::new(1)],
                new_fragments: vec![frag_with_lineage(25, 0..2, 1, 1)],
            }],
            &HashSet::from([0, 1]),
            Default::default(),
        )
        .unwrap();
        assert_eq!(ok_full.changed_fragment_ids(), vec![0, 1, 25]);
        let ok_empty = run_rewrite(
            &header(&schema, &fmt, &[], true),
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![],
            }],
            &HashSet::from([1]),
            Default::default(),
        )
        .unwrap();
        assert!(ok_empty.fragments.added.is_empty());

        let mut parent = header(&schema, &fmt, &clustering, true);
        parent.field_high_water = 10;
        parent.range_segments_enabled = true;
        let mut gapped = RowIdSequence::from(0u64..10);
        gapped.extend(RowIdSequence::from(1_000_000u64..1_000_010));
        let orig = write_row_ids(&gapped);
        let mut frag = Fragment::new(25).with_physical_rows(20);
        frag.files = vec![DataFile::new(
            "blob22.lance",
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_2,
            None,
            None,
        )];
        frag.row_id_meta = Some(RowIdMeta::Inline(orig.clone().into()));
        frag.clustering_id = Some(2);
        let out = run_rewrite(
            &parent,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![frag],
            }],
            &HashSet::from([1]),
            Default::default(),
        )
        .unwrap();
        assert!(
            out.promoted_schema
                .unwrap()
                .field("blob")
                .unwrap()
                .is_blob_v2()
        );
        assert_ne!(
            out.fragments.added[0].row_id_meta,
            Some(RowIdMeta::Inline(orig.into()))
        );

        let mut bad_cluster = frag_with_lineage(25, 0..2, 1, 1);
        bad_cluster.clustering_id = Some(99);
        assert!(
            run_rewrite(
                &parent,
                vec![RewriteGroup {
                    old_fragments: vec![Fragment::new(1)],
                    new_fragments: vec![bad_cluster]
                }],
                &HashSet::from([1]),
                Default::default()
            )
            .unwrap_err()
            .to_string()
            .contains("clustering definition 99")
        );

        let mut bad_carrier = Fragment::new(25).with_physical_rows(1);
        bad_carrier.row_id_meta = Some(RowIdMeta::Column);
        bad_carrier.files = vec![DataFile::new(
            "no_carrier.lance",
            vec![0],
            vec![0],
            ConcreteFileVersion::V2_0,
            None,
            None,
        )];
        let err = run_rewrite(
            &parent,
            vec![RewriteGroup {
                old_fragments: vec![Fragment::new(1)],
                new_fragments: vec![bad_carrier],
            }],
            &HashSet::from([1]),
            Default::default(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(&ROW_ID_FIELD_ID.to_string())
                || err.to_string().contains("row lineage")
                || err.to_string().contains("row id")
        );

        let mut bad_del = frag_with_lineage(0, 0..2, 1, 1);
        bad_del.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 1,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });
        assert!(
            run_rewrite(
                &parent,
                vec![RewriteGroup {
                    old_fragments: vec![Fragment::new(1)],
                    new_fragments: vec![bad_del]
                }],
                &HashSet::from([1]),
                Default::default()
            )
            .unwrap_err()
            .to_string()
            .contains("Cannot assign fragment id 20")
        );
    }
}
