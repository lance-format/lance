// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared parent header, logical fragment changes, and pure preparation rules
//! for fragment-changing transaction operations (`Append`, `Delete`, `Rewrite`,
//! `Update`).
//!
//! Logical preparation consumes only [`ParentHeader`], [`PreparedIndices`],
//! and scoped parent-existence lookups for touched fragment IDs. It never
//! receives or inspects the parent's full fragment list.
//!
//! Feature-flag policy and representation remain owned by `feature_flags.rs`
//! during manifest assembly (`Transaction::assemble_manifest` and
//! `finalize_manifest`).

use lance_core::datatypes::{FieldId, Schema};
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use crate::format::clustering::{ChangedReferences, validate_clustering_references};
use crate::format::{
    ClusteringDefinition, DataStorageFormat, DeletionFile, Fragment, IndexMetadata,
    ManifestBuildConfig,
};
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use crate::transaction::manifest_build::{
    apply_range_segments_to_fragments, check_blob_nesting_schemas,
};
use crate::transaction::prepare::{FragReuseUpdate, PreparedIndices};
use crate::transaction::{Operation, Transaction};

/// Header and watermark state of the parent snapshot required for pure logical
/// operation preparation.
///
/// Deliberately omits the parent's full fragment list so logical preparation
/// cannot inspect or scan it.
#[derive(Debug, Clone, Copy)]
pub struct ParentHeader<'a> {
    /// Current snapshot version; prepared operations target `version + 1`.
    pub version: u64,
    /// Current dataset schema.
    pub schema: &'a Schema,
    /// Current data storage format (used for Blob v2 nesting validation).
    pub data_storage_format: &'a DataStorageFormat,
    /// Number of live fragments in the parent snapshot (O(1) count; never
    /// scans parent fragments).
    pub fragment_count: usize,
    /// Highest fragment ID allocated so far, or `None` if no fragments have
    /// been allocated yet. Automatic IDs (`id == 0`) are minted starting at
    /// `max_fragment_id.map(|id| id + 1).unwrap_or(0)`.
    pub max_fragment_id: Option<u64>,
    /// Current `next_row_id` watermark (used when stable row IDs are active).
    pub next_row_id: u64,
    /// Field-ID high-water mark used only when incoming 2.2+ files promote a
    /// legacy Blob v1 field to Blob v2.
    pub field_high_water: FieldId,
    /// Whether the parent snapshot has stable row IDs enabled.
    pub uses_stable_row_ids: bool,
    /// Whether the parent snapshot carries `FLAG_FRAGMENT_REUSE_INDEX` on its
    /// reader feature flags (sticky authority refusing v0 FRI snapshots even
    /// after a drained tagged entry was trimmed away).
    pub uses_tagged_frag_reuse: bool,
    /// Parent clustering definitions.
    pub clustering: &'a [ClusteringDefinition],
    /// Parent clustering ID high-water mark.
    pub max_clustering_id: u32,
    /// Whether `RANGE_SEGMENTS_CONFIG_KEY` is currently enabled on the parent.
    pub range_segments_enabled: bool,
}

/// Narrow per-fragment deletion metadata replacement produced by
/// [`Transaction::prepare_delete`].
///
/// Carries only the target fragment ID and its replacement `deletion_file` so
/// manifest assembly updates the current surviving fragment directly without
/// copying stale fragment state from the transaction's read version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentDeletionUpdate {
    pub fragment_id: u64,
    pub deletion_file: Option<DeletionFile>,
}

/// Logical fragment-set changes resolved by a pure operation preparation.
#[derive(Debug, Clone, Default)]
pub struct FragmentChanges {
    /// Distinct parent fragment IDs retired by this commit.
    pub removed: Vec<u64>,
    /// Narrow deletion-file updates applied onto surviving parent fragments.
    pub deletion_updates: Vec<FragmentDeletionUpdate>,
    /// Replacement post-images for surviving parent fragments (e.g. `Update`),
    /// already merged with committed overlays/metadata/clustering, normalized,
    /// carrier-checked, and range-segment re-encoded.
    pub replaced: Vec<Fragment>,
    /// Newly added fragments after ID assignment, validation, normalization
    /// (sorted by ID, tombstoned files removed, overlays verified
    /// newest-last), row-lineage carrier checks, and range-segment
    /// re-encoding.
    pub added: Vec<Fragment>,
}

impl FragmentChanges {
    /// Fragment IDs removed, updated, replaced, or added by this commit,
    /// derived directly from the resolved changes so manifest assembly's
    /// `reuse_encoded_fragments` needs no hand-maintained duplicate list.
    pub fn changed_fragment_ids(&self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(
            self.removed.len()
                + self.deletion_updates.len()
                + self.replaced.len()
                + self.added.len(),
        );
        ids.extend(self.removed.iter().copied());
        ids.extend(self.deletion_updates.iter().map(|u| u.fragment_id));
        ids.extend(self.replaced.iter().map(|f| f.id));
        ids.extend(self.added.iter().map(|f| f.id));
        ids
    }
}

/// Pure logical commit result shared by fragment-changing operations
/// ([`Transaction::prepare_append`], [`Transaction::prepare_delete`],
/// [`Transaction::prepare_rewrite`], and [`Transaction::prepare_update`]).
///
/// Feature-flag derivation and index-policy checks that operate on
/// `&mut Manifest` remain in manifest assembly (`feature_flags.rs`).
#[derive(Debug, Clone)]
pub struct PreparedFragmentChanges {
    /// Target version (`parent.version + 1`).
    pub version: u64,
    /// Promoted schema if incoming 2.2+ files triggered legacy Blob v1 ->
    /// Blob v2 promotion; `None` when the schema is unchanged from the parent
    /// (avoiding a `Schema` clone on ordinary commits).
    pub promoted_schema: Option<Schema>,
    /// Logical fragment additions, removals, and deletion-file updates.
    pub fragments: FragmentChanges,
    /// Final index list for this commit (before manifest assembly's optional
    /// MemWAL read-version coverage derivation and untracked `minor_version`
    /// clearing).
    pub final_indices: Vec<IndexMetadata>,
    /// Updated fragment-ID high-water mark.
    pub max_fragment_id: Option<u64>,
    /// Updated or preserved `next_row_id` watermark when stable row IDs are
    /// active.
    pub next_row_id: Option<u64>,
}

impl PreparedFragmentChanges {
    /// Fragment IDs touched by this commit.
    pub fn changed_fragment_ids(&self) -> Vec<u64> {
        self.fragments.changed_fragment_ids()
    }
}

fn covering_index(indices: &[IndexMetadata], id: u32) -> Option<&IndexMetadata> {
    indices.iter().find(|index| {
        index
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| bitmap.contains(id))
    })
}

/// Pre-reserved non-zero fragment IDs in `fragments` whose parent-snapshot
/// existence must be checked for stale-index claim validation (i.e. non-zero
/// IDs covered by at least one index bitmap in `original_indices`).
///
/// Always empty for automatic-ID fragments (`id == 0`) and when no index
/// bitmap covers any pre-reserved ID.
pub fn contested_claimed_fragment_ids<'a>(
    fragments: impl IntoIterator<Item = &'a Fragment>,
    original_indices: &[IndexMetadata],
) -> Vec<u64> {
    if original_indices.is_empty() {
        return Vec::new();
    }
    let mut ids = Vec::new();
    for fragment in fragments {
        if fragment.id == 0 {
            continue;
        }
        let Ok(id) = u32::try_from(fragment.id) else {
            continue;
        };
        if covering_index(original_indices, id).is_some() {
            ids.push(fragment.id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn validate_claimed_fragment_ids(
    added: &[Fragment],
    was_auto_ids: &[bool],
    original_indices: &[IndexMetadata],
    existing_claimed_ids: &RoaringBitmap,
) -> Result<()> {
    if original_indices.is_empty() {
        return Ok(());
    }
    debug_assert_eq!(added.len(), was_auto_ids.len());
    for (fragment, &was_auto_id) in added.iter().zip(was_auto_ids.iter()) {
        let Ok(id) = u32::try_from(fragment.id) else {
            continue;
        };
        // Automatic IDs (incoming `id == 0`) are minted above `max_fragment_id`
        // and are guaranteed absent from the parent, so they only need checking
        // against `original_indices` bitmaps. Pre-reserved non-zero IDs consult
        // the caller's scoped existence bitmap for those claimed IDs.
        let exists_in_parent = !was_auto_id && existing_claimed_ids.contains(id);
        if !exists_in_parent && let Some(index) = covering_index(original_indices, id) {
            return Err(Error::invalid_input(format!(
                "Cannot claim fragment id {id}: index {} (segment {}) still records \
                 coverage for that id. Reserve a fresh fragment id",
                index.name, index.uuid
            )));
        }
    }
    Ok(())
}

/// Shared commit preconditions and tagged-table write gate run by both pure
/// logical preparation and the general manifest builder.
pub(super) fn check_build_preconditions(
    operation: &Operation,
    parent_version: Option<u64>,
    uses_tagged_frag_reuse: bool,
    prepared: &PreparedIndices,
    config: &ManifestBuildConfig,
) -> Result<()> {
    // The production commit loop calls this path directly, so the only
    // operation that applies a definitions list has to be enforced here rather
    // than in the convenience wrapper: anything else would ignore the
    // caller's list and report success.
    if config.clustering_definitions().is_some()
        && !matches!(operation, Operation::UpdateConfig { .. })
    {
        return Err(Error::invalid_input(
            "a complete clustering definitions list can only be committed with UpdateConfig",
        ));
    }
    if prepared.manifest_version() != parent_version {
        return Err(Error::invalid_input(format!(
            "the index list was prepared against manifest version {:?} but the manifest \
             being built on is at version {:?}; every commit attempt prepares against the \
             manifest it builds on",
            prepared.manifest_version(),
            parent_version
        )));
    }
    // The tagged-table write gate, run again at this chokepoint (it is pure)
    // so a build cannot skip it whatever prepared the list.
    crate::system_index::frag_reuse::gate::classify_with_tagged_fri_flag(
        operation,
        uses_tagged_frag_reuse,
        prepared.original(),
        prepared.frag_reuse_update(),
        config.migration_next_row_id(),
    )?;
    Ok(())
}

/// Resolve the active `next_row_id` watermark and validate/strip indices for a
/// stable-row-ID migration. Shared by pure logical preparation and the general
/// manifest builder.
pub(super) fn resolve_row_id_and_migration(
    parent_row_id_state: Option<(bool, u64)>,
    original_indices: &[IndexMetadata],
    final_indices: &mut Vec<IndexMetadata>,
    config: &ManifestBuildConfig,
) -> Result<Option<u64>> {
    // Only use row ids if the feature flag is set already, this is dataset
    // creation with stable row ids enabled, or this is a migration activation
    // that explicitly provides the next_row_id.
    let next_row_id = match (
        parent_row_id_state,
        config.use_stable_row_ids(),
        config.migration_next_row_id(),
    ) {
        (Some((true, parent_next_row_id)), _, _) => Some(parent_next_row_id),
        (None, true, _) => Some(0),
        (_, false, _) => None,
        (Some((false, _)), true, Some(migration_nri)) => Some(migration_nri),
        (Some((false, _)), true, None) => {
            return Err(Error::not_supported_source(
                "This dataset was not created with the stable row ids feature.  Please run `migrate_to_stable_row_ids` before attempting to use stable row ids".into(),
            ));
        }
    };

    // The fragment-reuse index is internal bookkeeping registered by
    // compaction with deferred index remap, not something a user can
    // meaningfully drop and recreate, so it must not gate the migration. It is
    // dropped from the migrated manifest below, which is what makes ignoring
    // it here safe. Every other index, including the MemWAL index, still
    // blocks: only the fragment-reuse index is known to be discardable.
    if config.migration_next_row_id().is_some() {
        let blocking_indices: Vec<&str> = original_indices
            .iter()
            .filter(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
            .map(|idx| idx.name.as_str())
            .collect();
        if !blocking_indices.is_empty() {
            return Err(Error::invalid_input(format!(
                "Cannot migrate to stable row IDs while indexes exist on the dataset. \
                 Drop the following indexes first, then re-run the migration, and \
                 recreate them afterwards: {}",
                blocking_indices.join(", ")
            )));
        }
        // No index needs the fragment reuse history from before a
        // stable-row-id migration.
        final_indices.retain(|idx| idx.name != FRAG_REUSE_INDEX_NAME);
    }

    Ok(next_row_id)
}

pub(super) struct ResolvedPreconditions {
    pub(super) original_indices: Vec<IndexMetadata>,
    pub(super) final_indices: Vec<IndexMetadata>,
    pub(super) frag_reuse: FragReuseUpdate,
    pub(super) next_row_id: Option<u64>,
}

/// Shared commit preconditions, tagged-table write gate, and stable-row-ID /
/// migration resolution for pure logical operation preparation.
pub(super) fn resolve_logical_preconditions(
    operation: &Operation,
    parent: &ParentHeader<'_>,
    prepared: PreparedIndices,
    config: &ManifestBuildConfig,
) -> Result<ResolvedPreconditions> {
    check_build_preconditions(
        operation,
        Some(parent.version),
        parent.uses_tagged_frag_reuse,
        &prepared,
        config,
    )?;
    let (original_indices, mut final_indices, frag_reuse) = prepared.into_parts();
    let next_row_id = resolve_row_id_and_migration(
        Some((parent.uses_stable_row_ids, parent.next_row_id)),
        &original_indices,
        &mut final_indices,
        config,
    )?;

    Ok(ResolvedPreconditions {
        original_indices,
        final_indices,
        frag_reuse,
        next_row_id,
    })
}

/// Operation-specific intermediate state handed into
/// [`finalize_fragment_changes`] for shared claim, normalization, row-ID,
/// Blob v2, range-segment, clustering, and watermark finalization.
pub(super) struct LogicalChangesDraft {
    pub(super) fragments: FragmentChanges,
    pub(super) was_auto_ids: Vec<bool>,
    pub(super) original_indices: Vec<IndexMetadata>,
    pub(super) final_indices: Vec<IndexMetadata>,
    pub(super) changed_clustering_references: ChangedReferences,
    pub(super) next_row_id: Option<u64>,
}

/// Run the shared post-operation validation and normalization pipeline on a
/// [`LogicalChangesDraft`] and produce a [`PreparedFragmentChanges`].
pub(super) fn finalize_fragment_changes(
    parent: &ParentHeader<'_>,
    draft: LogicalChangesDraft,
    existing_claimed_ids: &RoaringBitmap,
    config: &ManifestBuildConfig,
) -> Result<PreparedFragmentChanges> {
    let LogicalChangesDraft {
        fragments:
            FragmentChanges {
                removed,
                deletion_updates,
                mut replaced,
                mut added,
            },
        was_auto_ids,
        original_indices,
        final_indices,
        changed_clustering_references,
        next_row_id,
    } = draft;

    // Validate claims in incoming fragment order (before sorting) to preserve
    // deterministic error selection.
    validate_claimed_fragment_ids(
        &added,
        &was_auto_ids,
        &original_indices,
        existing_claimed_ids,
    )?;
    drop(original_indices);

    if !replaced.is_empty() {
        Transaction::normalize_fragments(&mut replaced)?;
        Transaction::check_row_lineage_carriers(&replaced).map_err(|(_, error)| error)?;
    }
    Transaction::normalize_fragments(&mut added)?;
    Transaction::check_row_lineage_carriers(&added).map_err(|(_, error)| error)?;

    let any_row_ids = replaced
        .iter()
        .chain(added.iter())
        .any(|f| f.row_id_meta.is_some());
    let all_row_ids = replaced
        .iter()
        .chain(added.iter())
        .all(|f| f.row_id_meta.is_some());
    let parent_retains_fragments = parent.fragment_count > removed.len() + replaced.len();
    if config.auto_set_feature_flags()
        && (next_row_id.is_some() || any_row_ids)
        && ((!parent.uses_stable_row_ids && parent_retains_fragments) || !all_row_ids)
    {
        return Err(Error::invalid_input("All fragments must have row ids"));
    }

    let mut blob_v2_fields = Transaction::legacy_blobs_written_as_v2(parent.schema, &added)?;
    if !replaced.is_empty() {
        blob_v2_fields.extend(Transaction::legacy_blobs_written_as_v2(
            parent.schema,
            &replaced,
        )?);
    }
    let promoted_schema = if blob_v2_fields.is_empty() {
        None
    } else {
        let mut promoted = parent.schema.clone();
        Transaction::promote_blobs_to_v2(&mut promoted, blob_v2_fields, parent.field_high_water)?;
        check_blob_nesting_schemas(
            &promoted,
            parent.data_storage_format,
            Some((parent.schema, parent.data_storage_format)),
        )?;
        Some(promoted)
    };

    if parent.range_segments_enabled {
        if !replaced.is_empty() {
            apply_range_segments_to_fragments(&mut replaced)?;
        }
        apply_range_segments_to_fragments(&mut added)?;
    }

    #[cfg(test)]
    crate::transaction::manifest_build::record_clustering_visits(
        changed_clustering_references.visits(),
    );
    validate_clustering_references(
        parent.clustering,
        parent.max_clustering_id,
        &changed_clustering_references,
    )?;

    let max_fragment_id = added
        .iter()
        .map(|f| f.id)
        .max()
        .map(|new_max| {
            parent
                .max_fragment_id
                .map_or(new_max, |prev| prev.max(new_max))
        })
        .or(parent.max_fragment_id);

    Ok(PreparedFragmentChanges {
        version: parent.version + 1,
        promoted_schema,
        fragments: FragmentChanges {
            removed,
            deletion_updates,
            replaced,
            added,
        },
        final_indices,
        max_fragment_id,
        next_row_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_changes_changed_ids() {
        let empty = FragmentChanges::default();
        assert!(empty.changed_fragment_ids().is_empty());

        let append_only = FragmentChanges {
            removed: Vec::new(),
            deletion_updates: Vec::new(),
            replaced: Vec::new(),
            added: vec![Fragment::new(4), Fragment::new(7)],
        };
        assert_eq!(append_only.changed_fragment_ids(), vec![4, 7]);

        let rewrite = FragmentChanges {
            removed: vec![1, 2],
            deletion_updates: Vec::new(),
            replaced: Vec::new(),
            added: vec![Fragment::new(9)],
        };
        assert_eq!(rewrite.changed_fragment_ids(), vec![1, 2, 9]);

        let delete = FragmentChanges {
            removed: vec![3],
            deletion_updates: vec![FragmentDeletionUpdate {
                fragment_id: 5,
                deletion_file: None,
            }],
            replaced: Vec::new(),
            added: Vec::new(),
        };
        assert_eq!(delete.changed_fragment_ids(), vec![3, 5]);

        let update = FragmentChanges {
            removed: vec![1],
            deletion_updates: Vec::new(),
            replaced: vec![Fragment::new(2)],
            added: vec![Fragment::new(8)],
        };
        assert_eq!(update.changed_fragment_ids(), vec![1, 2, 8]);
    }
}
