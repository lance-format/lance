// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for remapping row ids. Necessary before stable row ids.
//!

use crate::index::field_dependencies::input_field_ids;

use crate::Result;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::write::CommitBuilder;
use crate::index::DatasetIndexExt;
use crate::index::append::is_definition_only_segment;
use crate::index::frag_reuse::{
    MissingCoverageReason, decode_frag_reuse_ledger, load_frag_reuse_index_details,
    open_frag_reuse_index,
};
use crate::index::frag_reuse_reader::{CachedMapping, open_mapping};
use crate::index::frag_reuse_with_stable_row_ids::{
    has_frag_reuse_with_stable_row_ids, is_hidden_by_frag_reuse,
};
use crate::index::lifecycle::DerivedIndexListing;
use crate::index::loading::{DatasetIndexInternalExt, load_all_indices};
use crate::index::optimize::{
    IndexSegmentResult, is_consolidation, optimizable_indices, optimization_unavailable_reason,
    verified_zone_coverage,
};
use crate::{Dataset, index};
use lance_core::Error;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_derive::async_trait;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
#[cfg(test)]
use lance_index::frag_reuse::FragDigest;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{
    BatchRowIdRemapper, DEFAULT_MATERIALIZATION_BUDGET_BYTES, RemapUnavailable, RowAddrTranslator,
};
#[cfg(test)]
use lance_table::format::Fragment;
use lance_table::format::overlay::staleness::remove_overlay_stale_frags;
use lance_table::format::{IndexDetailsType, IndexMetadata};
#[cfg(test)]
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::system_index::frag_reuse::ledger::{FragReuseLedger, Mapping};
use roaring::RoaringBitmap;
#[cfg(test)]
use roaring::RoaringTreemap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

mod zone_repair;
pub(crate) use zone_repair::{
    MAX_NEW_SUMMARY_BYTES, bloom_filter_geometry, open_budgeted_source_store,
    open_budgeted_source_store_for_inspection, stage_zonemap_repair_and_append, supports_repair,
    total_summary_bytes,
};
#[doc(hidden)]
pub use zone_repair::{
    ZonedIndexCost, ZonedIndexInspection, ZonedRepairStatus, inspect_zoned_index,
    inspect_zoned_repair_status,
};

pub use lance_table_runtime::optimize::remapping::{
    IgnoreRemap, IndexRemapper, RemapResult, RemappedIndex, transpose_row_addrs,
    transpose_row_ids_from_digest,
};

/// Options for creating an [IndexRemapper]
///
/// Currently we don't have any options but we may need options in the future and so we
/// want to keep a placeholder
#[async_trait]
pub trait IndexRemapperOptions: Send + Sync {
    /// Whether this publication path can atomically replace compatible vector
    /// segments connected by a rewrite. The default preserves physical boundaries.
    fn supports_vector_segment_replacement(&self) -> bool {
        false
    }

    /// Creates a remapper when the dataset has indices that need row address remapping.
    ///
    /// Returns `None` when no remappable indices exist, allowing compaction to avoid
    /// materializing an unused row address map.
    async fn create_remapper(&self, dataset: &Dataset) -> Result<Option<Box<dyn IndexRemapper>>>;
}

#[async_trait]
impl IndexRemapperOptions for IgnoreRemap {
    async fn create_remapper(&self, _: &Dataset) -> Result<Option<Box<dyn IndexRemapper>>> {
        Ok(None)
    }
}

/// Remap a given index using the fragment reuse index if possible.
/// If the frag reuse index does not exist, the operation fails with [Error::NotSupported]
/// If the frag reuse index exists but is empty, the operation succeeds without a commit.
#[cfg(test)]
async fn remap_index(dataset: &mut Dataset, index_id: &Uuid) -> Result<()> {
    let indices = dataset.load_indices().await?;
    let frag_reuse_index_meta = match indices.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME) {
        None => Err(Error::not_supported_source(
            "Fragment reuse index not found, cannot remap an index post compaction".into(),
        )),
        Some(frag_reuse_index_meta) => Ok(frag_reuse_index_meta),
    }?;

    // Hard fork by index_version: a tagged history remaps per-segment through
    // compaction-only chains in fresh code below, while the v0 path stays
    // exactly as it was.
    if frag_reuse_index_meta.index_version != 0 {
        return remap_index_tagged(dataset, index_id).await;
    }

    let frag_reuse_details = load_frag_reuse_index_details(dataset, frag_reuse_index_meta).await?;
    let frag_reuse_index =
        open_frag_reuse_index(frag_reuse_index_meta.uuid, frag_reuse_details.as_ref()).await?;

    if frag_reuse_index.is_empty() {
        return Ok(());
    }

    // Read the index's on-disk metadata once. Its stored row addresses are at
    // this baseline; we compose all reuse versions into a single remap so the
    // index file is rebuilt and committed exactly once, rather than once per
    // version (the reuse index can accumulate many versions before remap runs).
    let curr_index_meta = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?
        .into_iter()
        .find(|idx| idx.uuid == *index_id)
        .ok_or_else(|| {
            Error::index(format!(
                "index {index_id} not found in manifest; it may have been concurrently dropped"
            ))
        })?;

    remap_index_v0_with_snapshot(dataset, curr_index_meta, &frag_reuse_index).await
}

#[derive(Debug)]
enum V0BitmapRemap<T = ()> {
    Unchanged,
    Remap {
        bitmap_after_remap: RoaringBitmap,
        destinations: RoaringBitmap,
    },
    SplitRewriteGroup(T),
}

/// Project a v0 segment's manifest bitmap across legacy fragment-reuse groups.
/// Each item yields `(legacy_dataset_version, old_fragments, new_fragments, context)`.
/// Chaining is automatic: a group inserts its new fragments, which a later group
/// then sees as its old fragments. `data_predates_version` is evaluated against
/// the fixed baseline (inclusive: an index built at `version.dataset_version`
/// predates its rewrite), and the `new_frags` branch handles a bitmap that was
/// already coverage-remapped + persisted before the data was remapped (e.g. while
/// remapping a sibling index).
fn project_v0_bitmap_remap<T, I, O, N>(
    dataset_version: u64,
    stored: &RoaringBitmap,
    groups: I,
) -> V0BitmapRemap<T>
where
    I: IntoIterator<Item = (Option<u64>, O, N, T)>,
    O: IntoIterator<Item = u32>,
    N: IntoIterator<Item = u32>,
{
    let mut bitmap = stored.clone();
    let mut destinations = RoaringBitmap::new();
    let mut should_remap = false;
    for (stamp, old_frags, new_frags, context) in groups {
        let Some(stamp) = stamp else {
            continue;
        };
        let data_predates_version = dataset_version <= stamp;
        let mut old_count = 0usize;
        let mut old_in_index = 0usize;
        for old_id in old_frags {
            old_count += 1;
            if bitmap.remove(old_id) {
                old_in_index += 1;
            }
        }
        if old_in_index > 0 {
            if old_in_index != old_count {
                return V0BitmapRemap::SplitRewriteGroup(context);
            }
            for new_id in new_frags {
                if data_predates_version {
                    destinations.insert(new_id);
                }
                bitmap.insert(new_id);
            }
            should_remap = true;
        } else {
            let mut new_in_index = false;
            for new_id in new_frags {
                if data_predates_version {
                    destinations.insert(new_id);
                    if bitmap.contains(new_id) {
                        new_in_index = true;
                    }
                }
            }
            if new_in_index {
                should_remap = true;
            }
        }
    }
    if should_remap {
        V0BitmapRemap::Remap {
            bitmap_after_remap: bitmap,
            destinations,
        }
    } else {
        V0BitmapRemap::Unchanged
    }
}

/// Compute the composed v0 coverage (fragment bitmap) remap across every reuse
/// version in one pass, returning `(should_remap, bitmap_after_remap, destinations)`.
fn compute_v0_bitmap_remap(
    curr_index_meta: &IndexMetadata,
    frag_reuse_index: &lance_index::frag_reuse::CompactFragReuseIndex,
) -> Result<(bool, Option<RoaringBitmap>, RoaringBitmap)> {
    let Some(stored) = curr_index_meta.fragment_bitmap.as_ref() else {
        return Ok((true, None, RoaringBitmap::new()));
    };
    let groups = frag_reuse_index
        .details
        .versions
        .iter()
        .flat_map(|version| {
            version.groups.iter().map(move |group| {
                (
                    Some(version.dataset_version),
                    group.old_frags.iter().map(|f| f.id as u32),
                    group.new_frags.iter().map(|f| f.id as u32),
                    group,
                )
            })
        });
    match project_v0_bitmap_remap(curr_index_meta.dataset_version, stored, groups) {
        V0BitmapRemap::Unchanged => Ok((false, Some(stored.clone()), RoaringBitmap::new())),
        V0BitmapRemap::Remap {
            bitmap_after_remap,
            destinations,
        } => Ok((true, Some(bitmap_after_remap), destinations)),
        V0BitmapRemap::SplitRewriteGroup(group) => {
            // this should never happen because we always commit a full rewrite group
            // and we always reindex either the entire group or nothing.
            // We use invalid input to be consistent with
            // dataset::transaction::recalculate_fragment_bitmap
            Err(Error::invalid_input(format!(
                "The compaction plan included a rewrite group that was a split of indexed and non-indexed data: {:?}",
                group.old_frags
            )))
        }
    }
}

/// Execute the v0 fragment-reuse remap for a single segment using raw physical
/// `curr_index_meta` and an already-opened `frag_reuse_index` from the current
/// manifest snapshot.
async fn remap_index_v0_with_snapshot(
    dataset: &mut Dataset,
    curr_index_meta: IndexMetadata,
    frag_reuse_index: &lance_index::frag_reuse::CompactFragReuseIndex,
) -> Result<()> {
    let (should_remap, bitmap_after_remap, destinations) =
        compute_v0_bitmap_remap(&curr_index_meta, frag_reuse_index)?;
    if !should_remap {
        return Ok(());
    }

    let mut zone_has_stale_claim = false;
    if zone_repair::supports_repair(&curr_index_meta)
        && let Some(bitmap) = &bitmap_after_remap
    {
        let live_coverage = bitmap & dataset.fragment_bitmap().as_ref();
        if Box::pin(zone_repair::repair_v0_segment(
            dataset,
            &curr_index_meta,
            &live_coverage,
            frag_reuse_index,
            &destinations,
        ))
        .await?
        {
            return Ok(());
        }
        zone_has_stale_claim = true;
    }

    let Some(new_index_meta) = build_remapped_segment_v0_with_bitmap(
        dataset,
        &curr_index_meta,
        frag_reuse_index,
        zone_has_stale_claim,
        bitmap_after_remap,
    )
    .await?
    else {
        return Ok(());
    };
    commit_remapped_segment(dataset, new_index_meta, curr_index_meta).await
}

/// Build the remapped replacement metadata for a single segment against an
/// untagged v0 `frag_reuse_index` without committing. Uses the shared bounded
/// `zone_repair::build_v0_segment_repair` admission decision for supported
/// ZoneMap/BloomFilter segments so out-of-budget repairs preserve `SafeDefer`
/// (returning an empty `Vec` and retaining the existing segment and history)
/// instead of falling back to an unbounded full rebuild.
async fn build_remapped_segments_v0(
    dataset: &Dataset,
    curr_index_meta: &IndexMetadata,
    frag_reuse_index: &lance_index::frag_reuse::CompactFragReuseIndex,
    mut zone_has_stale_claim: bool,
) -> Result<Vec<IndexMetadata>> {
    let (should_remap, bitmap_after_remap, destinations) =
        compute_v0_bitmap_remap(curr_index_meta, frag_reuse_index)?;
    if !should_remap {
        return Ok(Vec::new());
    }
    if !zone_has_stale_claim
        && zone_repair::supports_repair(curr_index_meta)
        && let Some(bitmap) = &bitmap_after_remap
    {
        let live_coverage = bitmap & dataset.fragment_bitmap().as_ref();
        match Box::pin(zone_repair::build_v0_segment_repair(
            dataset,
            curr_index_meta,
            &live_coverage,
            frag_reuse_index,
            &destinations,
        ))
        .await?
        {
            zone_repair::V0ZonedRepairOutcome::Replaced(incoming) => return Ok(incoming),
            zone_repair::V0ZonedRepairOutcome::SafeDefer => return Ok(Vec::new()),
            zone_repair::V0ZonedRepairOutcome::RequireFullRebuild => {
                zone_has_stale_claim = true;
            }
        }
    }
    Ok(build_remapped_segment_v0_with_bitmap(
        dataset,
        curr_index_meta,
        frag_reuse_index,
        zone_has_stale_claim,
        bitmap_after_remap,
    )
    .await?
    .into_iter()
    .collect())
}

async fn build_remapped_segment_v0_with_bitmap(
    dataset: &Dataset,
    curr_index_meta: &IndexMetadata,
    frag_reuse_index: &lance_index::frag_reuse::CompactFragReuseIndex,
    zone_has_stale_claim: bool,
    mut bitmap_after_remap: Option<RoaringBitmap>,
) -> Result<Option<IndexMetadata>> {
    let index_id = &curr_index_meta.uuid;
    let has_unknown_coverage = curr_index_meta.fragment_bitmap.is_none();

    if let Some(bitmap) = &mut bitmap_after_remap
        && index::fts_covering::stored_fields(curr_index_meta).is_some()
    {
        // Validate both indexed and carried columns on each side of every
        // compact. Withdraw destinations whose source files changed in place.
        let fresh = index::provenance::fresh_fragments(
            dataset,
            frag_reuse_index,
            std::slice::from_ref(curr_index_meta),
        )
        .await?;
        *bitmap &= fresh;
    }

    // Apply the compact version chain directly while rebuilding the index. The
    // remapper passes intermediate moved addresses into later FRI versions and
    // leaves missing mappings unchanged, so no composed per-row map is needed.
    // This also handles the sibling-coverage-remap case: remapping is driven by
    // the row addresses stored in the index, not by its already-advanced bitmap.
    let remap_result = index::remap::remap_index(
        dataset,
        index_id,
        &RowAddrTranslator::sync(frag_reuse_index.row_addr_remap().clone()),
        None,
    )
    .await?;

    // Remapping advances the index watermark for fragment-reuse cleanup, but it
    // does not incorporate overlays committed after the source index was built.
    // Exclude those fragments so queries scan their current values instead.
    if let Some(fragment_bitmap) = &mut bitmap_after_remap {
        remove_overlay_stale_frags(
            fragment_bitmap,
            &dataset.load_all_fragments().await?,
            curr_index_meta,
            dataset.schema(),
        );
    }
    let new_dataset_version = if has_unknown_coverage {
        curr_index_meta.dataset_version
    } else {
        dataset.manifest.version
    };

    let new_index_meta = match remap_result {
        RemapResult::Drop => {
            let can_rebuild = matches!(
                curr_index_meta
                    .index_details
                    .as_deref()
                    .and_then(IndexDetailsType::backing_type),
                Some(IndexDetailsType::BloomFilter | IndexDetailsType::ZoneMap)
            );
            let Some(bitmap) = bitmap_after_remap.filter(|_| can_rebuild) else {
                return Ok(None);
            };
            // Remap compatible BloomFilter / ZoneMap zones in memory without
            // rereading already-indexed data files; fall back to rebuilding
            // live coverage (preserving index settings) when inexact, legacy,
            // JSON-wrapped, or empty.
            let coverage = bitmap & dataset.load_fragment_bitmap().await?.as_ref();
            if let Some(merged) = index::scalar::merge::try_summary_remap_segment(
                dataset,
                curr_index_meta,
                &coverage,
                frag_reuse_index,
                zone_has_stale_claim,
            )
            .await?
            {
                merged
            } else {
                let column = dataset.schema().field_path(curr_index_meta.fields[0])?;
                let scalar_index = dataset
                    .open_scalar_index_for_maintenance(&column, index_id, &NoOpMetricsCollector)
                    .await?;
                let params = scalar_index.derive_index_params()?;
                let mut ds = dataset.clone();
                let rebuilt = ds
                    .create_index_builder(&[&column], scalar_index.index_type(), &params)
                    .name(curr_index_meta.name.clone())
                    .replace(true)
                    .fragments(coverage.iter().collect())
                    .execute_uncommitted()
                    .await?;
                IndexMetadata {
                    created_at: curr_index_meta.created_at,
                    clustering_id: curr_index_meta.clustering_id,
                    metadata: curr_index_meta.metadata.clone(),
                    ..rebuilt
                }
            }
        }
        RemapResult::Keep(new_id) => IndexMetadata {
            uuid: new_id,
            name: curr_index_meta.name.clone(),
            fields: curr_index_meta.fields.clone(),
            covering_fields: curr_index_meta.covering_fields.clone(),
            dataset_version: new_dataset_version,
            fragment_bitmap: bitmap_after_remap,
            index_details: curr_index_meta.index_details.clone(),
            index_version: curr_index_meta.index_version,
            created_at: curr_index_meta.created_at,
            base_id: curr_index_meta.base_id,
            files: curr_index_meta.files.clone(),
            clustering_id: curr_index_meta.clustering_id,
            metadata: curr_index_meta.metadata.clone(),
            local_fragment_aliases: curr_index_meta.local_fragment_aliases.clone(),
            minor_version: crate::index::segment::merged_minor_version([curr_index_meta]),
        },
        RemapResult::Remapped(remapped_index) => IndexMetadata {
            uuid: remapped_index.new_id,
            name: curr_index_meta.name.clone(),
            fields: curr_index_meta.fields.clone(),
            covering_fields: curr_index_meta.covering_fields.clone(),
            dataset_version: new_dataset_version,
            fragment_bitmap: bitmap_after_remap,
            index_details: Some(Arc::new(remapped_index.index_details)),
            index_version: remapped_index.index_version as i32,
            created_at: curr_index_meta.created_at,
            base_id: None,
            files: remapped_index.files,
            clustering_id: curr_index_meta.clustering_id,
            metadata: curr_index_meta.metadata.clone(),
            local_fragment_aliases: Default::default(),
            minor_version: crate::index::segment::merged_minor_version([curr_index_meta]),
        },
    };

    Ok(Some(new_index_meta))
}

/// Commits `remapped` in place of `removed`. The remap has already narrowed
/// the segment's coverage to what holds at its read snapshot (no overlays
/// committed after the build, no fragments it no longer owns, no hops it
/// cannot apply), so a segment stamped with that snapshot is proven by it, as
/// a freshly built index is, and a replayed commit need not walk the history.
async fn commit_remapped_segment(
    dataset: &mut Dataset,
    remapped: IndexMetadata,
    removed: IndexMetadata,
) -> Result<()> {
    let read_version = dataset.manifest.version;
    let built_here = (remapped.dataset_version == read_version).then(|| remapped.clone());
    let transaction = Transaction::new(
        read_version,
        Operation::CreateIndex {
            new_indices: vec![remapped],
            removed_indices: vec![removed],
        },
        None,
    );
    *dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_local_built_indices(built_here.into_iter().collect())
        .execute(transaction)
        .await?;
    Ok(())
}

/// One planned hop of a segment's forward walk: an ordered compaction's
/// ready-made remap, or a stable-partition transition whose per-row
/// translation is materialized later (it needs row-map IO, and planning is
/// synchronous).
#[derive(Debug)]
enum PlannedHop {
    Compaction(RowAddrRemap),
    /// A stable-partition hop. `position` indexes `ledger.transitions()`;
    /// `enter_fragments` is the subset of that transition's SOURCE fragments
    /// the segment's addresses actually occupy when they reach this hop
    /// (its provenance pushed forward through the preceding hops, intersected
    /// with the transition's sources). It is the hop's source filter when
    /// batches are translated: only addresses in these fragments enter the
    /// row map, everything else passes through.
    StablePartition {
        position: usize,
        enter_fragments: RoaringBitmap,
    },
}

/// The outcome of walking a segment's stored provenance forward through a
/// tagged history's consumer edges.
#[derive(Debug)]
enum TaggedRemapPlan {
    /// No transition consumes any covered fragment; the segment is current.
    Identity,
    /// Every applied hop was fully covered: the ordered hops compose into
    /// one remap and the swapped bitmap claims `coverage`. A fully-covered
    /// stable-partition hop takes this path too (the free case): the segment
    /// owns every source, so the destinations are wholly its rows and the
    /// bitmap restamp arithmetic is exactly the compaction one.
    Remap {
        hops: Vec<PlannedHop>,
        coverage: RoaringBitmap,
        /// Every fragment the segment's rows may sit in along the retained
        /// lineage: the stored provenance plus the destinations of every
        /// applied hop, intermediates included. A merged segment keeps its
        /// sources' provenance while its pages hold the addresses the
        /// translating loader produced, so its rows can be anywhere on that
        /// path. A withdrawn source's transition is never applied, so
        /// nothing past it is admitted.
        admitted: RoaringBitmap,
    },
    /// A stable-partition hop is only partially covered: no coverage
    /// arithmetic can restamp the bitmap and full-coverage remap does not
    /// apply, so the segment cannot be remapped and is skipped cleanly
    /// (queries keep translating through the ledger; a rebuild catches the
    /// segment up). Also the verdict for a retired fragment the history once
    /// recorded but no longer maps: its addresses cannot be translated, and
    /// they are never treated as deletions.
    Blocked { fragment: u32 },
}

/// Walk FORWARD from the segment's provenance along consumer edges. A hop
/// with `sources ⊆ coverage` (compaction or stable partition) applies:
/// coverage evolves to the hop's destinations. A partial-overlap compaction
/// takes the v0 straddle fallback, but only before any stable-partition hop
/// has been applied: that coverage is dropped from the bitmap (sources
/// removed, destinations NOT added) and the walk continues; the dropped rows
/// are served by scan. A partial-overlap stable partition cannot be restamped
/// and blocks the whole plan ([`TaggedRemapPlan::Blocked`]): the segment is
/// skipped cleanly and a rebuild catches it up. Once a stable-partition hop
/// has been applied, ANY later partial overlap blocks as well: the fallback is
/// only sound while the segment's stored addresses are untouched. A restamped
/// file would carry addresses inside a fragment the later hop consumes while
/// its bitmap no longer names the partition's sources, so nothing would pin
/// the partition and a later trim could drop the mapping those addresses need.
/// A remap is published whole or not at all.
///
/// What the walk leaves retired in the coverage was consumed by no recorded
/// transition. On a tagged table a covered fragment leaves the manifest only
/// through a recorded transition or a whole-fragment delete, so such a
/// fragment is gone (deleted, or a destination deleted since; the bitmap
/// swap narrows to what the reader still serves), unless `lineage` (the
/// entry's cumulative bitmap) records it while the ledger no longer mentions
/// it: its mapping was trimmed away, the addresses that need it cannot be
/// translated, and the plan blocks rather than treating them as deletions.
///
/// Iron law (asserted, `Remap` plans): a swapped bitmap only ever claims
/// destination fragments the segment fully owns -- destinations are added
/// only by a hop applied with ALL of its sources covered, so no destination
/// mixing rows from uncovered sources can be claimed.
fn plan_tagged_remap(
    ledger: &FragReuseLedger,
    provenance: &RoaringBitmap,
    live: &RoaringBitmap,
    lineage: &RoaringBitmap,
) -> TaggedRemapPlan {
    let mut coverage = provenance.clone();
    let mut admitted = provenance.clone();
    let mut hops: Vec<PlannedHop> = Vec::new();
    let mut applied = vec![false; ledger.transitions().len()];
    let mut changed = false;
    // Set once a stable-partition hop is applied: from then on the segment's
    // stored addresses are being moved, and no partial hop may be skipped.
    let mut restamped = false;
    // Transitions are in lineage order (producers before consumers), so one
    // pass reaches a fixpoint.
    for (position, transition) in ledger.transitions().iter().enumerate() {
        let sources: RoaringBitmap = transition
            .sources()
            .iter()
            .map(|digest| digest.id as u32)
            .collect();
        let overlap = &sources & &coverage;
        if overlap.is_empty() {
            continue;
        }
        if overlap == sources {
            coverage -= &sources;
            let destinations: RoaringBitmap = transition
                .destinations()
                .iter()
                .map(|digest| digest.id as u32)
                .collect();
            coverage |= &destinations;
            admitted |= &destinations;
            hops.push(match transition.mapping() {
                Mapping::OrderedCompaction(remap) => PlannedHop::Compaction(remap.as_ref().clone()),
                // Fully covered: the segment owns every source of this
                // transition, so its entering fragment set is exactly the
                // sources (the free / restamp case).
                Mapping::StablePartition(_) => {
                    restamped = true;
                    PlannedHop::StablePartition {
                        position,
                        enter_fragments: overlap.clone(),
                    }
                }
            });
            applied[position] = true;
        } else {
            match transition.mapping() {
                // The v0 straddle fallback is only sound while the segment's
                // stored addresses are untouched.
                Mapping::OrderedCompaction(_) if !restamped => {
                    coverage -= &overlap;
                }
                // A partially covered stable partition cannot be restamped,
                // and a partial hop of any kind after a restamp would publish
                // a file whose addresses depend on a mapping its bitmap no
                // longer pins: skip the segment cleanly and let a rebuild
                // catch it up.
                Mapping::OrderedCompaction(_) | Mapping::StablePartition(_) => {
                    return TaggedRemapPlan::Blocked {
                        fragment: overlap.min().unwrap(),
                    };
                }
            }
        }
        changed = true;
    }
    // Iron law: any destination fragment the final bitmap claims comes from
    // an applied (fully-covered) hop or was directly covered to begin with.
    debug_assert!(
        ledger
            .transitions()
            .iter()
            .enumerate()
            .all(|(position, transition)| {
                applied[position]
                    || transition.destinations().iter().all(|digest| {
                        !coverage.contains(digest.id as u32)
                            || provenance.contains(digest.id as u32)
                    })
            }),
        "a remapped fragment bitmap may only claim destinations the segment fully owns"
    );
    for fragment in (&coverage - live).iter() {
        let mentioned = ledger.transitions().iter().any(|transition| {
            transition
                .sources()
                .iter()
                .chain(transition.destinations())
                .any(|digest| digest.id as u32 == fragment)
        });
        if lineage.contains(fragment) && !mentioned {
            return TaggedRemapPlan::Blocked { fragment };
        }
    }
    if !changed {
        TaggedRemapPlan::Identity
    } else {
        TaggedRemapPlan::Remap {
            hops,
            coverage,
            admitted,
        }
    }
}

/// The fragments a segment's FILE still addresses, recovered from its
/// stored bitmap.
///
/// Under the v0 reuse index a deferred compaction left an index file holding
/// SOURCE addresses while `load_all_indices` swapped the segment's stored
/// `fragment_bitmap` to the group's DESTINATIONS and the next commit
/// persisted that swap; the v0 remap planner compensates with its
/// `data_predates_version` rule (`index.dataset_version <
/// version.dataset_version` means the data still needs the group). A tagged
/// table lifts the v0 bytes verbatim and treats the stored bitmap as
/// provenance, so a segment that predates a lifted compaction would either
/// be skipped as already caught up, or, once a later transition consumes the
/// destinations, enter the remap with an `admitted` set that rejects every
/// address its file actually holds.
///
/// This walks the lifted legacy transitions in REVERSE lineage order and,
/// for each transition stamped `v_t` (`legacy_dataset_version`) where
/// `segment_dataset_version <= v_t`, whose destinations are all in the bitmap
/// and whose sources are absent from it, replaces the destinations by the
/// sources (`B = (B - destinations) | sources`). A segment stamped
/// after `v_t` is left alone (it was remapped, or built, after that
/// compaction), so nothing is reversed blindly. Reverse order unwinds
/// multi-round chains: with v1 `{2,3} -> D`, v2 `{0,1,D} -> X` and a stored
/// `{X}`, the v2 transition first yields `{0,1,D}`, then the v1 transition
/// `{0,1,2,3}`.
///
/// The result only seeds the plan; nothing about the stored bitmap is
/// persisted from it, the plan's `coverage` is what gets committed. Should a
/// file already hold destination addresses despite the stamp, a compaction
/// hop passes an address already in its destination through unchanged
/// (`remap.get(addr).unwrap_or(Some(addr))`), so it cannot be damaged.
/// Rewind legacy v0 coverage swaps in reverse transition order so a segment
/// stamped at or before a legacy compaction's watermark recovers its physical
/// source provenance.
fn rewind_legacy_bitmap<'a, I>(
    groups: I,
    segment_dataset_version: u64,
    stored: &RoaringBitmap,
) -> RoaringBitmap
where
    I: IntoIterator<
        Item = (
            Option<u64>,
            std::borrow::Cow<'a, RoaringBitmap>,
            std::borrow::Cow<'a, RoaringBitmap>,
        ),
    >,
    I::IntoIter: DoubleEndedIterator,
{
    let mut bitmap = stored.clone();
    for (legacy_version, sources, destinations) in groups.into_iter().rev() {
        let Some(legacy_version) = legacy_version else {
            continue;
        };
        // The legacy watermark is the version immediately before the rewrite
        // committed (#9620), so a segment stamped at it still predates the
        // compaction and holds source addresses: the boundary is inclusive,
        // as in the v0 remap (`data_predates_version`) and cleanup rules.
        if segment_dataset_version > legacy_version {
            continue;
        }
        if destinations.is_empty()
            || !destinations.is_subset(&bitmap)
            || !sources.is_disjoint(&bitmap)
        {
            continue;
        }
        bitmap -= destinations.as_ref();
        bitmap |= sources.as_ref();
    }
    bitmap
}

fn effective_provenance(
    ledger: &FragReuseLedger,
    stored: &RoaringBitmap,
    segment_dataset_version: u64,
) -> RoaringBitmap {
    rewind_legacy_bitmap(
        ledger.transitions().iter().map(|transition| {
            let sources: RoaringBitmap = transition
                .sources()
                .iter()
                .map(|digest| digest.id as u32)
                .collect();
            let destinations: RoaringBitmap = transition
                .destinations()
                .iter()
                .map(|digest| digest.id as u32)
                .collect();
            (
                transition.legacy_dataset_version(),
                std::borrow::Cow::Owned(sources),
                std::borrow::Cow::Owned(destinations),
            )
        }),
        segment_dataset_version,
        stored,
    )
}

/// One hop of a planned tagged remap, applied to a batch of addresses.
enum HopStep {
    /// A compaction's compact remap: an address it does not cover passes
    /// through unchanged.
    Compaction(Arc<RowAddrRemap>),
    /// A stable-partition hop. Only addresses in `sources` (the fragments
    /// the segment's rows occupy when they reach this hop) enter the row
    /// map, which is opened through the reader's chunk cache; every other
    /// address passes through unchanged.
    StablePartition {
        sources: RoaringBitmap,
        mapping: Arc<CachedMapping>,
    },
}

/// The planned hops of one segment, applied to each batch of addresses in
/// ledger order. Nothing is materialized up front: a batch is pushed through
/// the hops one hop at a time, so memory is the batch itself plus what the
/// stable-partition reader holds (one decoded block per request and the
/// shared chunk cache), never a map sized to the source rows.
///
/// Per batch and per hop: an address whose fragment the hop does not consume
/// passes through unchanged; a row a hop deletes becomes `None` and stays
/// `None`; input order and duplicates are preserved one to one. Hops are
/// applied strictly in ledger order, so a compaction after a stable
/// partition sees the partition's output and is never hoisted ahead of it.
///
/// The per-hop source filter is also what makes a second translation of an
/// already-translated address impossible: a destination address is never a
/// source of the hop that produced it, so a bitmap-family segment whose rows
/// were already translated at load (`V1Translate`) passes through every hop
/// unchanged.
///
/// An address enters the hops only if its fragment is `admitted`: the
/// segment's stored provenance or a destination of an applied hop, where a
/// row a merge already translated may sit (a merged segment keeps its
/// sources' provenance while its pages hold translated addresses). Any
/// other address, in a fragment the bitmap no longer claims (withdrawn after
/// an in-place column rewrite) or never covered, is dropped before the first
/// hop. After the last hop an
/// address is kept only if its fragment is `claimed`, the coverage the
/// replacement segment publishes: a row a partial compaction ceded to the
/// scan, a row a direct sibling took over, or a row in a fragment deleted
/// since is dropped even though its source was admitted. The remapped file
/// therefore carries no contribution its bitmap does not claim.
struct PlannedHopRemapper {
    steps: Vec<HopStep>,
    admitted: RoaringBitmap,
    claimed: RoaringBitmap,
    /// Physical row counts of every fragment the history or the manifest
    /// knows (live fragments from the manifest, retired and produced ones
    /// from the transitions' digests): what an index whose `remap` predates
    /// batch translation needs to enumerate the addresses it stores.
    fragment_rows: HashMap<u32, u64>,
    /// What that index's in-memory fallback may allocate.
    materialization_budget_bytes: u64,
}

impl std::fmt::Debug for PlannedHopRemapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlannedHopRemapper")
            .field("hops", &self.steps.len())
            .finish()
    }
}

#[async_trait]
impl BatchRowIdRemapper for PlannedHopRemapper {
    fn fragment_physical_rows(&self, fragment: u32) -> Option<u64> {
        self.fragment_rows.get(&fragment).copied()
    }

    fn materialization_budget_bytes(&self) -> u64 {
        self.materialization_budget_bytes
    }

    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        let mut current: Vec<Option<u64>> = row_ids
            .iter()
            .map(|&address| {
                self.admitted
                    .contains(RowAddress::from(address).fragment_id())
                    .then_some(address)
            })
            .collect();
        for step in &self.steps {
            match step {
                HopStep::Compaction(remap) => {
                    for slot in current.iter_mut() {
                        if let Some(addr) = *slot {
                            *slot = remap.get(addr).unwrap_or(Some(addr));
                        }
                    }
                }
                HopStep::StablePartition { sources, mapping } => {
                    let positions: Vec<usize> = current
                        .iter()
                        .enumerate()
                        .filter(|(_, slot)| {
                            slot.is_some_and(|addr| {
                                sources.contains(RowAddress::from(addr).fragment_id())
                            })
                        })
                        .map(|(position, _)| position)
                        .collect();
                    if positions.is_empty() {
                        continue;
                    }
                    let addrs: Vec<u64> = positions
                        .iter()
                        .map(|&position| current[position].expect("filtered to Some"))
                        .collect();
                    let translated = mapping.remap_row_ids(&addrs).await?;
                    if translated.len() != addrs.len() {
                        return Err(Error::internal(
                            "stable-partition mapping changed the translation batch length",
                        ));
                    }
                    for (position, address) in positions.into_iter().zip(translated) {
                        current[position] = address;
                    }
                }
            }
        }
        for slot in current.iter_mut() {
            if slot.is_some_and(|address| {
                !self
                    .claimed
                    .contains(RowAddress::from(address).fragment_id())
            }) {
                *slot = None;
            }
        }
        Ok(current)
    }
}

/// Bind the planned hops to their readers: a compaction hop carries its
/// compact remap, a stable-partition hop opens the transition's row map
/// through the reader's chunk cache. Nothing is translated here; the index
/// rewrite pulls batches through the returned translator.
async fn materialize_hops(
    dataset: &Dataset,
    ledger: &FragReuseLedger,
    hops: Vec<PlannedHop>,
    admitted: RoaringBitmap,
    claimed: RoaringBitmap,
) -> Result<RowAddrTranslator> {
    let mut steps = Vec::with_capacity(hops.len());
    for hop in hops {
        steps.push(match hop {
            PlannedHop::Compaction(remap) => HopStep::Compaction(Arc::new(remap)),
            PlannedHop::StablePartition {
                position,
                enter_fragments,
            } => HopStep::StablePartition {
                sources: enter_fragments,
                mapping: open_mapping(dataset, &ledger.transitions()[position]).await?,
            },
        });
    }
    Ok(RowAddrTranslator::Batch(Arc::new(PlannedHopRemapper {
        steps,
        admitted,
        claimed,
        fragment_rows: known_fragment_rows(dataset, ledger).await?,
        materialization_budget_bytes: DEFAULT_MATERIALIZATION_BUDGET_BYTES,
    })))
}

/// The physical row count of every fragment the manifest or the history
/// knows: live fragments from the manifest, retired sources and produced
/// destinations from the transitions' digests. A digest records the count
/// at the transition, which is the physical size the fragment keeps.
async fn known_fragment_rows(
    dataset: &Dataset,
    ledger: &FragReuseLedger,
) -> Result<HashMap<u32, u64>> {
    let mut rows = HashMap::new();
    for transition in ledger.transitions() {
        for digest in transition
            .sources()
            .iter()
            .chain(transition.destinations().iter())
        {
            if let Ok(id) = u32::try_from(digest.id) {
                rows.insert(id, digest.physical_rows);
            }
        }
    }
    for fragment in dataset.load_all_fragments().await?.iter() {
        if let (Ok(id), Some(physical_rows)) = (u32::try_from(fragment.id), fragment.physical_rows)
        {
            rows.insert(id, physical_rows as u64);
        }
    }
    Ok(rows)
}

/// Remap one segment of a user index through a tagged history's
/// compaction-only chain. Stable-partition-touching segments are skipped
/// cleanly (logged, not an error) so a maintenance pipeline proceeds to the
/// other segments and indices.
async fn remap_index_tagged(dataset: &mut Dataset, index_id: &Uuid) -> Result<()> {
    // Stored metadata: the segment's provenance bitmap and the entry, never
    // the query-rewritten listing `load_indices` produces on tagged tables.
    let stored = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    let entry = stored
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
        .ok_or_else(|| {
            Error::index("the fragment reuse index entry disappeared during remap".to_string())
        })?;
    let ledger = decode_frag_reuse_ledger(dataset, entry).await?;
    if ledger.has_unsupported_transitions() {
        return Err(Error::not_supported(
            "the tagged FRI history carries transitions this client cannot interpret; \
             upgrade to a newer version of Lance before remapping",
        ));
    }
    let curr_index_meta = stored
        .iter()
        .find(|idx| idx.uuid == *index_id)
        .cloned()
        .ok_or_else(|| {
            Error::index(format!(
                "index {index_id} not found in manifest; it may have been concurrently dropped"
            ))
        })?;
    if zone_repair::supports_repair(&curr_index_meta) {
        let existing: Vec<_> = stored
            .iter()
            .filter(|index| index.name == curr_index_meta.name)
            .cloned()
            .collect();
        Box::pin(zone_repair::repair_lifted_segment(
            dataset,
            &curr_index_meta,
            &ledger,
            &existing,
        ))
        .await?;
        return Ok(());
    }
    let Some(new_index_meta) = build_remapped_segment_tagged_with_snapshot(
        dataset,
        &curr_index_meta,
        entry,
        &ledger,
        None,
    )
    .await?
    else {
        return Ok(());
    };
    commit_remapped_segment(dataset, new_index_meta, curr_index_meta).await
}

/// Build the remapped replacement metadata for a single segment against a
/// tagged fragment-reuse history without committing. Returns `Ok(None)` when
/// the segment is already caught up, blocked, withdrawn, or non-remappable.
async fn build_remapped_segment_tagged_with_snapshot(
    dataset: &Dataset,
    curr_index_meta: &IndexMetadata,
    entry: &IndexMetadata,
    ledger: &FragReuseLedger,
    preloaded_listing: Option<&DerivedIndexListing>,
) -> Result<Option<IndexMetadata>> {
    let index_id = &curr_index_meta.uuid;
    // Eligibility is decided at the plan level, before any file is read: a
    // segment the reader derives no coverage for is skipped when it will be
    // replaced anyway (withdrawn, superseded) or cannot be translated by
    // this build (nothing to restamp), and refused when its metadata cannot
    // be interpreted. A remap never publishes a bitmap for rows it did not
    // translate.
    match crate::index::frag_reuse::segment_coverage_reason(dataset, curr_index_meta).await? {
        None => {}
        Some(
            reason @ (MissingCoverageReason::Withdrawn
            | MissingCoverageReason::NoDerivedCoverage
            | MissingCoverageReason::Unsupported),
        ) => {
            log::info!(
                "Skipping remap of index {} ({}): {reason}. A rebuild (optimize) replaces it; \
                 queries are unaffected",
                curr_index_meta.name,
                curr_index_meta.uuid
            );
            return Ok(None);
        }
        // Not a verdict about the segment: the store could not be read. The
        // caller named this index, so it hears that nothing was remapped and
        // can retry, rather than a success log for a remap that did nothing.
        Some(reason @ MissingCoverageReason::Unverifiable) => {
            return Err(Error::index(format!(
                "could not classify index {} (segment {}) for remapping: {reason}. \
                 Its format marker could not be read; retry once the index files \
                 are readable",
                curr_index_meta.name, curr_index_meta.uuid
            )));
        }
        Some(MissingCoverageReason::Corrupt) => {
            return Err(Error::index(format!(
                "index {} ({}) has metadata this build cannot interpret; rebuild the index",
                curr_index_meta.name, curr_index_meta.uuid
            )));
        }
    }
    // Runs after the segment's own probe above, which only reports an
    // unreadable marker for the segment it visits. Without this, a readable
    // older segment would be replaced while an unreadable newer sibling of the
    // same logical index is still unaccounted for.
    let owned_listing;
    let listing = match preloaded_listing {
        Some(listing) => listing,
        None => {
            owned_listing = dataset
                .derived_index_listing(Some(&curr_index_meta.name))
                .await?;
            &owned_listing
        }
    };
    if listing.unverifiable.contains(&curr_index_meta.name) {
        return Err(Error::index(format!(
            "could not verify the coverage of index {} (segment {}): a segment's index \
             file could not be read; retry once the index files are readable",
            curr_index_meta.name, curr_index_meta.uuid
        )));
    }
    let Some(stored_bitmap) = curr_index_meta.fragment_bitmap.clone() else {
        log::warn!(
            "Index {} ({}) has no stored fragment bitmap; its lineage through the tagged \
             history cannot be determined, skipping remap. Consider rebuilding the index",
            curr_index_meta.name,
            curr_index_meta.uuid
        );
        return Ok(None);
    };
    // A segment that predates a lifted v0 deferred compaction still holds
    // the group's source addresses behind a bitmap v0 swapped to the
    // destinations; plan from the fragments the file really addresses.
    let provenance = effective_provenance(ledger, &stored_bitmap, curr_index_meta.dataset_version);

    let lineage = entry.fragment_bitmap.clone().unwrap_or_default();
    let live = dataset.load_fragment_bitmap().await?;
    let plan = plan_tagged_remap(ledger, &provenance, &live, &lineage);
    let (hops, mut coverage, admitted) = match plan {
        TaggedRemapPlan::Identity => return Ok(None),
        TaggedRemapPlan::Blocked { fragment } => {
            log::info!(
                "Skipping remap of index {} ({}): at fragment {} its coverage reaches a \
                 transition it only partially covers (a stable partition, or any hop after \
                 a stable-partition restamp) or a retired fragment the history no longer \
                 maps. Queries keep translating through the reuse index; rebuild the index \
                 to catch it up",
                curr_index_meta.name,
                curr_index_meta.uuid,
                fragment
            );
            return Ok(None);
        }
        TaggedRemapPlan::Remap {
            hops,
            coverage,
            admitted,
        } => (hops, coverage, admitted),
    };

    if !hops.is_empty() {
        // The rewrite streams the segment through the reader's loading path,
        // and for index types that materialize their state at load (e.g.
        // bitmap) that path applies direct-coverage-wins: rows whose
        // translated destination is directly covered by a sibling segment
        // are ceded to it and absent from the loaded state. Publish only the
        // coverage the reader attributes to this segment, so the swapped
        // bitmap never claims rows the remapped file may not contain -- an
        // over-claim would later let segment pruning remove the sibling that
        // actually holds those rows. (For types that stream raw pages, e.g.
        // BTree, the rows the reader cedes are dropped by the translator's
        // claim filter below, so file and bitmap agree.)
        // The narrowing reads the same listing the guard above verified, so a
        // read outage between the two steps cannot change the published
        // ownership.
        if let Some(listed) = listing.indices.iter().find(|idx| idx.uuid == *index_id)
            && let Some(servable) = &listed.fragment_bitmap
        {
            coverage &= servable;
        }
    }

    // Overlays committed after the source index was built are not
    // incorporated by the remap; exclude those fragments so queries scan
    // their current values instead (mirrors the v0 path).
    remove_overlay_stale_frags(
        &mut coverage,
        &dataset.load_all_fragments().await?,
        curr_index_meta,
        dataset.schema(),
    );

    // Straddle-only outcome: coverage was dropped but no address moves, so
    // the index files stay as they are and only the swapped bitmap (plus the
    // advanced dataset_version) is committed. This also avoids opening the
    // index, which the query planner may refuse for a straddled segment.
    let remap_result = if hops.is_empty() {
        RemapResult::Keep(*index_id)
    } else {
        // Addresses enter the hops from anywhere on the retained lineage
        // (the plan's admitted set: provenance and every applied hop's
        // destinations); what the hops leave outside the published coverage
        // is dropped.
        let translator =
            materialize_hops(dataset, ledger, hops, admitted, coverage.clone()).await?;
        match index::remap::remap_index(dataset, index_id, &translator, None).await {
            Ok(result) => result,
            // The index only knows the legacy in-memory remap and this build
            // cannot prepare a complete mapping for it within budget: not an
            // error in the index or the history. The segment stays as it is,
            // with the history it translates through, and the rest of the
            // maintenance proceeds. Any other error (I/O, corrupt data, a
            // translation failure) propagates and nothing is published.
            Err(error) => match RemapUnavailable::from_error(&error) {
                Some(reason) => {
                    log::info!(
                        "Skipping remap of index {} ({}): {reason}. The segment keeps translating \
                         through the reuse index; rebuild the index to catch it up",
                        curr_index_meta.name,
                        curr_index_meta.uuid
                    );
                    return Ok(None);
                }
                None => return Err(error),
            },
        }
    };

    let mut new_index_meta = match remap_result {
        // The index type cannot be remapped (or the segment is otherwise
        // withdrawn by `remap_index`). On a tagged table that is not a drop:
        // the segment is kept as it is and queries keep translating through
        // the reuse index, exactly like a blocked hop.
        RemapResult::Drop => {
            log::info!(
                "Skipping remap of index {} ({}): its index type cannot be remapped. \
                 Queries keep translating through the reuse index; rebuild the index \
                 to catch it up",
                curr_index_meta.name,
                curr_index_meta.uuid
            );
            return Ok(None);
        }
        RemapResult::Keep(new_id) => IndexMetadata {
            uuid: new_id,
            name: curr_index_meta.name.clone(),
            fields: curr_index_meta.fields.clone(),
            covering_fields: curr_index_meta.covering_fields.clone(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(coverage),
            index_details: curr_index_meta.index_details.clone(),
            index_version: curr_index_meta.index_version,
            created_at: curr_index_meta.created_at,
            // The files are reused as-is; for a segment inherited through a
            // shallow clone they live in the source base, so the storage
            // base is carried along with them. (The Remapped arm below
            // correctly resets to None: its files are freshly written into
            // this dataset's own index directory.)
            base_id: curr_index_meta.base_id,
            files: curr_index_meta.files.clone(),
            clustering_id: curr_index_meta.clustering_id,
            metadata: curr_index_meta.metadata.clone(),
            local_fragment_aliases: curr_index_meta.local_fragment_aliases.clone(),
            minor_version: 0,
        },
        RemapResult::Remapped(remapped_index) => IndexMetadata {
            uuid: remapped_index.new_id,
            name: curr_index_meta.name.clone(),
            fields: curr_index_meta.fields.clone(),
            covering_fields: curr_index_meta.covering_fields.clone(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(coverage),
            index_details: Some(Arc::new(remapped_index.index_details)),
            index_version: remapped_index.index_version as i32,
            created_at: curr_index_meta.created_at,
            base_id: None,
            files: remapped_index.files,
            clustering_id: curr_index_meta.clustering_id,
            metadata: curr_index_meta.metadata.clone(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        },
    };
    new_index_meta.minor_version = crate::index::segment::merged_minor_version([curr_index_meta]);

    Ok(Some(new_index_meta))
}

/// Build per-segment fragment-reuse catch-up results for `optimize_indices()`
/// against the same `dataset` snapshot so all normal optimize outputs and
/// catch-up outputs publish in one atomic `Operation::CreateIndex` commit.
///
/// Whole-name capability checks (`zone_unverifiable` and
/// `optimization_unavailable_reason`) enforce exact `options.index_names`
/// semantics (skip unnamed / `Err(NotSupported)` named). Per-segment remap
/// failures are unconditionally isolated as best-effort (logged and skipped)
/// so transient remap faults leave queries accurate via auto-remap, retain
/// FRI history, and never break indexing jobs while still committing any
/// normal optimize output atomically.
pub(crate) async fn plan_and_build_frag_reuse_catchup(
    dataset: &Dataset,
    options: &OptimizeOptions,
    already_merged: &[IndexSegmentResult],
) -> Result<(Vec<IndexSegmentResult>, Vec<IndexMetadata>, HashSet<String>)> {
    if options.num_indices_to_merge == Some(0) || is_consolidation(options) {
        return Ok((Vec::new(), Vec::new(), HashSet::new()));
    }

    let raw_indices = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    let Some(fri_entry) = raw_indices
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok((Vec::new(), Vec::new(), HashSet::new()));
    };
    if has_frag_reuse_with_stable_row_ids(&dataset.manifest, &raw_indices)
        && raw_indices.iter().any(is_hidden_by_frag_reuse)
    {
        log::warn!(
            "Skipping deferred fragment-reuse catch-up: dataset uses stable row IDs with \
             incompatible legacy indices hidden by the fragment reuse index"
        );
        return Ok((Vec::new(), Vec::new(), HashSet::new()));
    }

    enum FriSnapshot<'a> {
        V0(lance_index::frag_reuse::CompactFragReuseIndex),
        Tagged {
            entry: &'a IndexMetadata,
            ledger: FragReuseLedger,
        },
    }

    let fri_snapshot = if fri_entry.index_version == 0 {
        let details = load_frag_reuse_index_details(dataset, fri_entry).await?;
        let fri = open_frag_reuse_index(fri_entry.uuid, details.as_ref()).await?;
        if fri.is_empty() {
            return Ok((Vec::new(), Vec::new(), HashSet::new()));
        }
        FriSnapshot::V0(fri)
    } else {
        let ledger = decode_frag_reuse_ledger(dataset, fri_entry).await?;
        if ledger.has_unsupported_transitions() {
            return Ok((Vec::new(), Vec::new(), HashSet::new()));
        }
        FriSnapshot::Tagged {
            entry: fri_entry,
            ledger,
        }
    };

    let already_replaced: HashSet<Uuid> = already_merged
        .iter()
        .flat_map(|result| result.replaces.iter().copied())
        .collect();
    let candidates: Vec<(String, Vec<&IndexMetadata>)> =
        optimizable_indices(raw_indices.as_slice(), options)?
            .into_iter()
            .filter(|(_, segments)| {
                segments
                    .iter()
                    .any(|segment| !already_replaced.contains(&segment.uuid))
            })
            .collect();
    if candidates.is_empty() {
        return Ok((Vec::new(), Vec::new(), HashSet::new()));
    }

    let projected_indices = load_all_indices(dataset).await?;
    let tagged_history = projected_indices
        .iter()
        .find(|index| lance_table::system_index::frag_reuse::metadata::is_tagged(index));
    let verified = if dataset.manifest.uses_stable_row_ids()
        && candidates.iter().any(|(_, segments)| {
            segments
                .iter()
                .any(|segment| segment.zone_coverage_requires_verification())
        }) {
        Some(
            dataset
                .load_verified_index_listing(&projected_indices)
                .await?,
        )
    } else {
        None
    };
    let v_slice = verified.as_ref().map(|(v, _)| v.as_slice());
    let named = options.index_names.is_some();
    let read_version = dataset.manifest.version;
    let plan_id = already_merged
        .first()
        .map(|result| result.plan_id)
        .unwrap_or_else(Uuid::new_v4);

    let mut catchup_results = Vec::new();
    let mut local_built = Vec::new();
    let mut preserve_order_names = HashSet::new();

    for (name, raw_segments) in candidates {
        let projected_segments: Vec<&IndexMetadata> = projected_indices
            .iter()
            .filter(|segment| segment.name == name)
            .collect();
        let capability_segments = if projected_segments.is_empty() {
            &raw_segments
        } else {
            &projected_segments
        };
        let verified_coverage = verified_zone_coverage(&name, capability_segments, v_slice);
        let zone_unverifiable = capability_segments
            .iter()
            .any(|segment| segment.zone_coverage_requires_verification())
            && verified
                .as_ref()
                .is_some_and(|(_, unverifiable)| unverifiable.contains(&name));
        let reason = if zone_unverifiable {
            Some("could not verify segment coverage".to_string())
        } else {
            optimization_unavailable_reason(dataset, capability_segments, tagged_history, true)
                .await?
        };
        if let Some(reason) = reason {
            if named {
                return Err(Error::not_supported(format!(
                    "Cannot optimize index '{name}': {reason}"
                )));
            }
            log::warn!("Skipping optimization of index '{name}': {reason}");
            continue;
        }

        let tagged_listing = if matches!(fri_snapshot, FriSnapshot::Tagged { .. }) {
            match dataset.derived_index_listing(Some(&name)).await {
                Ok(listing) => Some(listing),
                Err(err) => {
                    log::warn!(
                        "Skipping deferred fragment-reuse catch-up for index '{name}': \
                         could not load derived coverage listing: {err}"
                    );
                    continue;
                }
            }
        } else {
            None
        };

        let live = dataset.load_fragment_bitmap().await?;
        let zone_has_stale_claim = verified_coverage.as_ref().is_some_and(|verified| {
            capability_segments.iter().any(|segment| {
                segment.zone_coverage_requires_verification()
                    && segment
                        .effective_fragment_bitmap(&live)
                        .is_some_and(|live| !live.is_subset(verified))
            })
        });

        for segment in raw_segments {
            if already_replaced.contains(&segment.uuid) {
                continue;
            }
            if is_definition_only_segment(segment) || segment.fragment_bitmap.is_none() {
                continue;
            }
            match input_field_ids(segment) {
                Ok(fields) if fields.len() == 1 => {}
                Ok(fields) => {
                    log::warn!(
                        "Skipping deferred fragment-reuse catch-up for index '{}' segment {}: \
                         expected 1 keyed field, found {:?}",
                        name,
                        segment.uuid,
                        fields
                    );
                    continue;
                }
                Err(err) => {
                    log::warn!(
                        "Skipping deferred fragment-reuse catch-up for index '{}' segment {}: {err}",
                        name,
                        segment.uuid
                    );
                    continue;
                }
            }

            let built = match &fri_snapshot {
                FriSnapshot::V0(fri) => {
                    build_remapped_segments_v0(dataset, segment, fri, zone_has_stale_claim).await
                }
                FriSnapshot::Tagged { entry, ledger } => {
                    build_remapped_segment_tagged_with_snapshot(
                        dataset,
                        segment,
                        entry,
                        ledger,
                        tagged_listing.as_ref(),
                    )
                    .await
                    .map(|opt| opt.into_iter().collect())
                }
            };

            match built {
                Ok(incoming) if !incoming.is_empty() => {
                    for new_meta in incoming {
                        if new_meta.dataset_version == read_version {
                            local_built.push(new_meta.clone());
                        }
                        catchup_results.push(IndexSegmentResult {
                            plan_id,
                            read_version,
                            group: 0,
                            segment: new_meta,
                            replaces: vec![segment.uuid],
                        });
                    }
                    preserve_order_names.insert(name.clone());
                }
                Ok(_) => {}
                Err(err) => {
                    log::warn!(
                        "Skipping deferred fragment-reuse catch-up for index '{}' segment {}: \
                         {err}; keeping existing segment for auto-remap",
                        name,
                        segment.uuid
                    );
                }
            }
        }
    }

    Ok((catchup_results, local_built, preserve_order_names))
}

/// Remap every stored segment of the index named `name` (default
/// `{column}_idx`) on `columns[0]` through the fragment reuse history.
///
/// With stable row IDs and an untagged compaction history, Bloom filter and
/// ZoneMap segments are rebuilt over their live coverage using their existing
/// settings, since their zones cannot be remapped in place.
///
/// Segments are visited in manifest order and each one is committed on its
/// own, so the manifest may advance several times in one call. Segments that
/// disappear when a commit rebases over concurrent changes are skipped. A
/// segment that is already caught up, blocked by a partial compaction, withdrawn or without
/// coverage, bitmap-less, over the remap budget or of a type this build cannot
/// remap is skipped with a log and the pass continues. Corrupt metadata, a
/// history this build cannot interpret, and I/O or translation failures return
/// `Err`; commits of earlier segments in the pass have already landed then.
pub async fn remap_column_index(
    dataset: &mut Dataset,
    columns: &[&str],
    name: Option<String>,
) -> Result<()> {
    if columns.len() != 1 {
        return Err(Error::index(
            "Only support remapping index on 1 column at the moment".to_string(),
        ));
    }

    let column = columns[0];
    let Some(field) = dataset.schema().field(column) else {
        return Err(Error::index(format!(
            "RemapIndex: column '{column}' does not exist"
        )));
    };

    let index_name = name.unwrap_or(format!("{column}_idx"));

    // Snapshot every stored segment of the name. A committed remap appends
    // its replacement, but rebasing can also remove a sibling in this snapshot.
    // Tagged tables resolve from the stored list: the query listing may
    // exclude a straddled segment that maintenance must still reach.
    let all_indices = crate::index::loading::load_all_indices(dataset).await?;
    let fri = all_indices
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME);
    let tagged = fri.is_some_and(|idx| idx.index_version != 0);
    if fri.is_some()
        && all_indices.iter().any(|idx| {
            idx.name == index_name
                && zone_repair::supports_repair(idx)
                && input_field_ids(idx).is_ok_and(|ids| ids.as_ref() == [field.id])
        })
    {
        // Enforce remap resource admission before `dataset.load_indices()` can
        // open v0 ZoneMap or BloomFilter index files to verify coverage.
        lance_index::resources::admission::check_unscoped_index_build("index remap")?;
    }
    let segments: Vec<IndexMetadata> = if tagged {
        all_indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .cloned()
            .collect()
    } else {
        dataset
            .load_indices()
            .await?
            .iter()
            .filter(|idx| idx.name == index_name)
            .cloned()
            .collect()
    };
    if segments.is_empty() {
        return Err(Error::index(format!(
            "Index with name {} not found",
            index_name
        )));
    }
    let zoned_repair = tagged && segments.iter().all(zone_repair::supports_repair);
    for index in &segments {
        // The real question is "does this index belong to this column",
        // i.e. its one keyed field is `field.id`. Carried fields are
        // irrelevant here, same as in `index::remap::remap_index`.
        if input_field_ids(index)?.as_ref() != [field.id] {
            return Err(Error::index(format!(
                "Index name {} already exists with fields {:?} (carried fields {:?}); \
                 expected a single keyed field {}",
                index_name,
                crate::index::numeric_field_ids(&index.fields),
                crate::index::numeric_field_ids(&index.covering_fields),
                field.id
            )));
        }
        if !index.covering_fields.is_empty() && index::fts_covering::stored_fields(index).is_none()
        {
            // Same rule as `optimize_indices`, and for the same reason: no
            // index type carries the declared payload through a remap, so the
            // result would still claim values its storage does not hold. The
            // caller named this index, so refuse out loud -- compaction
            // withdraws instead only because it must not block a table-level
            // operation over one index it cannot remap.
            return Err(Error::index(format!(
                "Remapping index '{}' is not supported: it declares covering \
                 fields {:?}, which no index builder writes or preserves yet",
                index_name,
                crate::index::numeric_field_ids(&index.covering_fields),
            )));
        }
    }

    // Snapshot-local cache keyed by `dataset.manifest.version` so multi-segment
    // passes (e.g. 180 segments where only 2-3 were compacted) read raw
    // physical index metadata and open the v0 FRI once per manifest version
    // instead of repeating those reads for every unaffected segment.
    enum CachedRemapSnapshot {
        MissingFri {
            raw_indices: Vec<IndexMetadata>,
        },
        Tagged {
            raw_indices: Vec<IndexMetadata>,
        },
        V0 {
            raw_indices: Vec<IndexMetadata>,
            frag_reuse_index: lance_index::frag_reuse::CompactFragReuseIndex,
        },
    }

    let mut cached_version: Option<u64> = None;
    let mut cached_snapshot: Option<CachedRemapSnapshot> = None;

    for index in &segments {
        if cached_version != Some(dataset.manifest.version) {
            // Read raw physical metadata (never `load_all_indices`, which
            // projects v0 coverage and hides partial-coverage splits).
            let raw_indices = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await?;
            let fri_meta = raw_indices
                .iter()
                .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
                .cloned();
            let snapshot = match fri_meta {
                None => CachedRemapSnapshot::MissingFri { raw_indices },
                Some(fri) if fri.index_version != 0 => CachedRemapSnapshot::Tagged { raw_indices },
                Some(fri) => {
                    let details = load_frag_reuse_index_details(dataset, &fri).await?;
                    let frag_reuse_index =
                        open_frag_reuse_index(fri.uuid, details.as_ref()).await?;
                    CachedRemapSnapshot::V0 {
                        raw_indices,
                        frag_reuse_index,
                    }
                }
            };
            cached_version = Some(dataset.manifest.version);
            cached_snapshot = Some(snapshot);
        }

        let snapshot = cached_snapshot.as_ref().expect("snapshot initialized");
        let raw_indices = match snapshot {
            CachedRemapSnapshot::MissingFri { raw_indices }
            | CachedRemapSnapshot::Tagged { raw_indices }
            | CachedRemapSnapshot::V0 { raw_indices, .. } => raw_indices,
        };
        let Some(curr_index_meta) = raw_indices
            .iter()
            .find(|current| current.uuid == index.uuid)
            .cloned()
        else {
            log::info!(
                "Skipping remap of index {} ({}): segment is absent from manifest version {}",
                index.name,
                index.uuid,
                dataset.manifest.version
            );
            continue;
        };

        match snapshot {
            CachedRemapSnapshot::MissingFri { .. } => {
                return Err(Error::not_supported_source(
                    "Fragment reuse index not found, cannot remap an index post compaction".into(),
                ));
            }
            CachedRemapSnapshot::Tagged { .. } => {
                remap_index_tagged(dataset, &index.uuid).await?;
            }
            CachedRemapSnapshot::V0 {
                frag_reuse_index, ..
            } => {
                if frag_reuse_index.is_empty() {
                    continue;
                }
                remap_index_v0_with_snapshot(dataset, curr_index_meta, frag_reuse_index).await?;
            }
        }
    }
    if zoned_repair {
        Box::pin(zone_repair::repair_tagged_destinations(
            dataset,
            &index_name,
            zone_repair::MAX_TRAINING_ROWS,
        ))
        .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::frag_reuse::build_frag_reuse_index_metadata;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use arrow_array::types::Int32Type;
    use lance_core::datatypes::FieldId;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::frag_reuse::{FragReuseGroup, FragReuseIndexDetails, FragReuseVersion};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::ScalarIndexParams;
    use roaring::RoaringBitmap;
    use rstest::rstest;

    fn zonemap_group_batch(start: i32) -> arrow_array::RecordBatch {
        arrow_array::RecordBatch::try_from_iter([(
            "i",
            Arc::new(arrow_array::Int32Array::from_iter([
                Some(start),
                None,
                Some(start + 2),
                Some(start + 3),
            ])) as arrow_array::ArrayRef,
        )])
        .unwrap()
    }

    async fn append_split_fragments(
        dataset: &mut Dataset,
        batch: arrow_array::RecordBatch,
        rows_per_fragment: usize,
    ) {
        dataset
            .append(
                arrow_array::RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: rows_per_fragment,
                    max_rows_per_group: rows_per_fragment,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    async fn compact_deferred(dataset: &mut Dataset, target_rows_per_fragment: usize) {
        compact_files(
            dataset,
            CompactionOptions {
                target_rows_per_fragment,
                // Keep the indexed group next to fragment 0 so the ZoneMap rewrite
                // race can compact them together regardless of task timing.
                num_threads: Some(1),
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }

    async fn plan_single_zonemap_append(
        dataset: &Dataset,
    ) -> (
        Arc<Vec<IndexMetadata>>,
        OptimizeOptions,
        crate::index::optimize::OptimizeIndexTask,
    ) {
        use crate::index::optimize::{OptimizeExecution, plan_optimize_indices_or_skip};

        let mut options = OptimizeOptions::append();
        options.index_names = Some(vec!["i_idx".into()]);
        let indices = Arc::new(
            dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap(),
        );
        let plan =
            plan_optimize_indices_or_skip(dataset, &indices, &options, OptimizeExecution::Local)
                .await
                .unwrap()
                .expect("append optimize should plan one task");
        let [task] = plan.tasks.as_slice() else {
            panic!("expected one ZoneMap append task");
        };
        (indices, options, task.clone())
    }

    async fn assert_filtered_scans_match_unindexed(dataset: &Dataset, filters: &[&str]) {
        for filter in filters {
            let mut scan = dataset.scan();
            scan.filter(filter).unwrap();
            assert_eq!(
                scan.try_into_batch().await.unwrap(),
                scan.use_scalar_index(false).try_into_batch().await.unwrap(),
            );
        }
    }

    async fn assert_segments_match_physical_coverage(
        dataset: &Dataset,
        column: &str,
        segments: &[&IndexMetadata],
    ) {
        for segment in segments {
            let opened = dataset
                .open_scalar_index(column, &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert_eq!(
                &opened.calculate_included_frags().await.unwrap(),
                segment.fragment_bitmap.as_ref().unwrap()
            );
        }
    }

    async fn zonemap_combined_fixture(
        uri: &str,
        commit_handler: Option<Arc<dyn lance_table::io::commit::CommitHandler>>,
    ) -> Dataset {
        let unchanged = zonemap_group_batch(0);
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(unchanged.clone())], unchanged.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                commit_handler,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        append_split_fragments(&mut dataset, zonemap_group_batch(4), 2).await;
        dataset
            .create_index(
                &["i"],
                IndexType::ZoneMap,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        append_split_fragments(&mut dataset, zonemap_group_batch(8), 2).await;
        compact_deferred(&mut dataset, 4).await;
        dataset
    }

    #[rstest]
    #[case::original_bitmap(false)]
    #[case::projected_bitmap(true)]
    #[tokio::test]
    async fn zonemap_combines_repair_and_append_for_two_rewrite_groups(#[case] projected: bool) {
        let dir = TempStrDir::default();
        let mut dataset = Box::pin(zonemap_combined_fixture(dir.as_str(), None)).await;
        let kept: RoaringBitmap = [0].into_iter().collect();
        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let details = load_frag_reuse_index_details(&dataset, &fri).await.unwrap();
        let destination_for = |ids: [u64; 2]| -> RoaringBitmap {
            let group = details
                .versions
                .iter()
                .flat_map(|version| &version.groups)
                .find(|group| group.old_frags.iter().map(|frag| frag.id).eq(ids))
                .expect("compaction should keep indexed and unindexed groups separate");
            assert_eq!(group.new_frags.len(), 1);
            group.new_frags.iter().map(|frag| frag.id as u32).collect()
        };
        let repaired = destination_for([1, 2]);
        let appended = destination_for([3, 4]);
        assert_eq!(
            dataset.fragment_bitmap().as_ref(),
            &(&kept | &repaired | &appended)
        );
        if projected {
            let mut indices = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap();
            indices
                .iter_mut()
                .find(|index| index.name == "i_idx")
                .unwrap()
                .fragment_bitmap = Some(&kept | &repaired);
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        }
        let before = dataset.version_id();
        let mut options = OptimizeOptions::append();
        options.index_names = Some(vec!["i_idx".into()]);
        options.transaction_properties = Some(Arc::new(HashMap::from([(
            "maintenance".into(),
            "combined".into(),
        )])));
        let untouched = dataset.get_fragment(0).unwrap().metadata().files[0]
            .path
            .clone();
        dataset.table_state.storage.io_stats_incremental();
        dataset.optimize_indices(&options).await.unwrap();
        let io = dataset.table_state.storage.io_stats_incremental();
        assert!(
            !io.requests
                .iter()
                .any(|request| request.path.as_ref().ends_with(&untouched))
        );
        assert_eq!(dataset.version_id(), before + 1);
        let transaction = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(
            transaction.transaction_properties,
            options.transaction_properties
        );
        let Operation::CreateIndex {
            new_indices,
            removed_indices,
        } = transaction.operation
        else {
            panic!("expected both builds in one CreateIndex");
        };
        assert_eq!(removed_indices.len(), 1);
        assert_eq!(new_indices.len(), 2);
        assert_eq!(
            new_indices[0].fragment_bitmap.as_ref(),
            Some(&(&kept | &repaired))
        );
        assert_eq!(new_indices[1].fragment_bitmap.as_ref(), Some(&appended));
        let new_refs: Vec<_> = new_indices.iter().collect();
        assert_segments_match_physical_coverage(&dataset, "i", &new_refs).await;
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            load_frag_reuse_index_details(&dataset, &fri)
                .await
                .unwrap()
                .versions
                .is_empty()
        );
        assert_filtered_scans_match_unindexed(&dataset, &["i IS NULL", "i >= 3 AND i < 10"]).await;
    }

    #[tokio::test]
    async fn zonemap_append_skips_opening_disjoint_segments_with_pending_fri() {
        let dir = TempStrDir::default();
        let initial = zonemap_group_batch(0);
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["i"],
                IndexType::ZoneMap,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        append_split_fragments(&mut dataset, zonemap_group_batch(4), 2).await;
        compact_deferred(&mut dataset, 4).await;
        let expected_frags: RoaringBitmap = [0u32, 3].into_iter().collect();
        assert_eq!(dataset.fragment_bitmap().as_ref(), &expected_frags);

        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .expect("deferred compaction should create a v0 FRI");
        assert_eq!(fri.index_version, 0);
        let ledger = decode_frag_reuse_ledger(&dataset, &fri).await.unwrap();
        assert!(
            !ledger.transitions().is_empty(),
            "fixture must have a nonempty v0 FRI ledger"
        );

        let (indices, options, task) = plan_single_zonemap_append(&dataset).await;
        assert_eq!(task.fragments, vec![3]);
        let existing_uuid = indices
            .iter()
            .find(|index| index.name == "i_idx")
            .expect("existing ZoneMap segment")
            .uuid;

        dataset.table_state.storage.io_stats_incremental();
        let staged = stage_zonemap_repair_and_append(&dataset, &indices, &task, &options)
            .await
            .unwrap();
        let io = dataset.table_state.storage.io_stats_incremental();
        assert!(staged.is_none());
        let existing_dir = existing_uuid.to_string();
        assert!(
            !io.requests.iter().any(|request| {
                let path = request.path.as_ref();
                path.ends_with("zonemap.lance") || path.contains(&existing_dir)
            }),
            "disjoint append staging should not read existing zonemap.lance: {:?}",
            io.requests
        );

        dataset.optimize_indices(&options).await.unwrap();
        let updated = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let segments: Vec<_> = updated
            .iter()
            .filter(|index| index.name == "i_idx")
            .collect();
        assert_eq!(segments.len(), 2);
        assert_segments_match_physical_coverage(&dataset, "i", &segments).await;
        let covered = segments.iter().fold(RoaringBitmap::new(), |acc, seg| {
            acc | seg.fragment_bitmap.as_ref().unwrap()
        });
        assert_eq!(covered, expected_frags);
        assert_filtered_scans_match_unindexed(
            &dataset,
            &["i IS NULL", "i >= 2 AND i < 6", "i = 0", "i = 7"],
        )
        .await;
    }

    #[rstest]
    #[case::append("append")]
    #[case::update("update")]
    #[case::delete("delete")]
    #[case::rewrite("rewrite")]
    #[case::same_name_replacement("replace")]
    #[case::unknown_publication("unknown")]
    #[tokio::test]
    async fn zonemap_combined_publication_preserves_the_snapshot_on_failure(#[case] race: &str) {
        use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};
        use std::path::Path;
        use std::sync::atomic::Ordering;

        let dir = TempStrDir::default();
        let handler = Arc::new(AmbiguousCommitHandler::default());
        let mut dataset = Box::pin(zonemap_combined_fixture(
            dir.as_str(),
            Some(handler.clone()),
        ))
        .await;
        let (indices, options, task) = plan_single_zonemap_append(&dataset).await;
        let indices_dir = Path::new(dir.as_str()).join("_indices");
        let dirs = || -> std::collections::HashSet<_> {
            std::fs::read_dir(&indices_dir)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect()
        };
        let before = dirs();
        let staged = stage_zonemap_repair_and_append(&dataset, &indices, &task, &options)
            .await
            .unwrap()
            .expect("combined publication must be staged");
        let staged_dirs: Vec<_> = dirs().difference(&before).cloned().collect();
        assert_eq!(staged_dirs.len(), 2);
        let mut latest = dataset.clone();
        let read_version = dataset.version_id();
        match race {
            "append" => {
                let batch = zonemap_group_batch(20);
                latest
                    .append(
                        arrow_array::RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await
                    .unwrap();
            }
            "delete" => {
                latest.delete("i = 0").await.unwrap();
            }
            "update" => {
                latest = (*crate::dataset::UpdateBuilder::new(Arc::new(latest))
                    .update_where("i = 0")
                    .unwrap()
                    .set("i", "-1")
                    .unwrap()
                    .build()
                    .unwrap()
                    .execute()
                    .await
                    .unwrap()
                    .new_dataset)
                    .clone();
            }
            "rewrite" => {
                compact_deferred(&mut latest, 8).await;
            }
            "replace" => {
                latest
                    .create_index(
                        &["i"],
                        IndexType::ZoneMap,
                        Some("i_idx".into()),
                        &ScalarIndexParams::default(),
                        true,
                    )
                    .await
                    .unwrap();
            }
            "unknown" => {
                handler.fail_next(AmbiguousFailure::LandAndErrorWithoutVerification);
            }
            _ => unreachable!(),
        }
        if race != "unknown" {
            assert!(latest.version_id() > read_version, "{race} did not commit");
        }
        let error = staged.commit(&mut dataset, &options).await.unwrap_err();
        assert_eq!(dataset.version_id(), read_version);
        assert!(staged_dirs.iter().all(|dir| indices_dir.join(dir).is_dir()));
        if race == "unknown" {
            assert!(error.is_commit_status_unknown(), "{error:?}");
            handler.fail_resolve.store(false, Ordering::SeqCst);
            let reopened = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(reopened.version_id(), read_version + 1);
            assert_filtered_scans_match_unindexed(&reopened, &["i IS NULL OR i >= 8"]).await;
        } else {
            assert!(
                crate::io::commit::ConcurrentVersion::caused(&error),
                "{error:?}"
            );
            let reopened = Dataset::open(dir.as_str()).await.unwrap();
            assert_eq!(reopened.version_id(), latest.version_id());
            assert_eq!(
                reopened
                    .table_state
                    .read_index_metadata(&reopened.manifest)
                    .await
                    .unwrap(),
                latest
                    .table_state
                    .read_index_metadata(&latest.manifest)
                    .await
                    .unwrap(),
            );
        }
    }

    #[rstest]
    #[case::bloom_over_budget(IndexType::BloomFilter, 1_000_001, false)]
    #[case::zonemap_over_budget(IndexType::ZoneMap, 1_000_001, false)]
    #[case::zonemap_unbounded_endpoints(IndexType::ZoneMap, 2, true)]
    #[tokio::test]
    async fn zone_repair_defers_unbounded_v0_training(
        #[case] index_type: IndexType,
        #[case] half: usize,
        #[case] variable_width: bool,
    ) {
        use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{Field, Schema};

        let make_batch = |rows: usize| {
            let keys: ArrayRef = if variable_width {
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("{i:04096}")),
                ))
            } else {
                Arc::new(Int32Array::from_iter_values(0..rows as i32))
            };
            let schema = Arc::new(Schema::new(vec![Field::new(
                "i",
                keys.data_type().clone(),
                false,
            )]));
            RecordBatch::try_new(schema, vec![keys]).unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let batch = make_batch(2 * half);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2 * half,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Force the fallback fragment-scoped training path (rather than exact
        // in-memory v0 summary remap) using a partial physical rewrite group:
        // index fragments {0, 1}, append fragment 2, claim {0, 1, 2} in the
        // manifest, and compact {1, 2} -> {3}. `try_summary_remap_segment_verified`
        // must fall back to fragment-scoped training on destination fragment 3,
        // where `TrainingBudget` safely defers without reading data files.
        append_split_fragments(&mut dataset, batch.slice(0, half), half).await;
        let kept_id = dataset.fragments()[0].id;
        dataset
            .create_index(
                &["i"],
                index_type,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        append_split_fragments(&mut dataset, batch.slice(half, half), half).await;
        let mut damaged = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let seg = damaged
            .iter_mut()
            .find(|index| index.name == "i_idx")
            .unwrap();
        seg.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2]));
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, damaged).await;
        compact_deferred(&mut dataset, 2 * half).await;
        assert_eq!(dataset.fragments().len(), 2);
        assert_eq!(dataset.fragments()[0].id, kept_id);
        let before = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
        let history = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(history.index_version, 0);
        let status = inspect_zoned_repair_status(&dataset, true, None)
            .await
            .unwrap();
        let entry = status.get("i_idx").unwrap();
        assert!(
            !entry.has_work(),
            "inspect_zoned_repair_status must defer unbounded fallback v0 training"
        );
        assert_eq!(entry.target(), None);
        dataset.table_state.storage.io_stats_incremental();
        Box::pin(remap_column_index(&mut dataset, &["i"], None))
            .await
            .unwrap();
        let reads = dataset.table_state.storage.io_stats_incremental();
        assert!(
            reads
                .requests
                .iter()
                .all(|request| dataset.fragments().iter().all(|frag| frag
                    .files
                    .iter()
                    .all(|file| !request.path.as_ref().ends_with(&file.path))))
        );
        let after = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
        assert_eq!(after.uuid, before.uuid);
        assert_eq!(after.dataset_version, before.dataset_version);
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(
            dataset
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap()
                .uuid,
            history.uuid
        );
    }

    #[rstest]
    #[case::bloom_filter(IndexType::BloomFilter)]
    #[case::zone_map(IndexType::ZoneMap)]
    #[case::btree(IndexType::BTree)]
    #[tokio::test]
    async fn test_remap_drains_stable_row_id_history(
        #[case] index_type: IndexType,
        #[values(false, true)] concurrent: bool,
    ) {
        let params = match index_type {
            IndexType::BloomFilter => ScalarIndexParams::default()
                .with_params(&serde_json::json!({"number_of_items": 2, "probability": 0.01})),
            IndexType::ZoneMap => {
                ScalarIndexParams::default().with_params(&serde_json::json!({"rows_per_zone": 2}))
            }
            _ => ScalarIndexParams::default(),
        };
        let batch = arrow_array::record_batch!(
            (
                "i",
                Int32,
                [
                    None,
                    None,
                    None,
                    None,
                    Some(4),
                    Some(5),
                    None,
                    Some(7),
                    Some(8),
                    Some(9),
                    None,
                    Some(11)
                ]
            ),
            (
                "category",
                Utf8,
                ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            arrow_array::RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 3);
        dataset
            .create_index(
                &["category"],
                IndexType::Bitmap,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let mut stale = dataset.clone();
        if !concurrent {
            dataset
                .create_index(&["i"], index_type, None, &params, true)
                .await
                .unwrap();
        }
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        if concurrent {
            stale
                .create_index(&["i"], index_type, None, &params, true)
                .await
                .unwrap();
            dataset.checkout_latest().await.unwrap();
        }

        let indexed_fragments = dataset.fragment_bitmap().as_ref().clone();
        let original_params = dataset
            .open_scalar_index(
                "i",
                &dataset.load_indices_by_name("i_idx").await.unwrap()[0].uuid,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
            .derive_index_params()
            .unwrap();
        let appended = batch.slice(4, 4);
        dataset
            .append(
                arrow_array::RecordBatchIterator::new([Ok(appended)], batch.schema()),
                None,
            )
            .await
            .unwrap();

        // Remapping a sibling first persists the derived coverage of i_idx.
        for column in ["category", "i"] {
            remap_column_index(&mut dataset, &[column], None)
                .await
                .unwrap();
        }
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert!(
            dataset
                .frag_reuse_index()
                .await
                .unwrap()
                .unwrap()
                .is_empty()
        );
        let remapped = &dataset.load_indices_by_name("i_idx").await.unwrap()[0];
        assert_eq!(remapped.fragment_bitmap.as_ref(), Some(&indexed_fragments));
        let remapped_params = dataset
            .open_scalar_index("i", &remapped.uuid, &NoOpMetricsCollector)
            .await
            .unwrap()
            .derive_index_params()
            .unwrap();
        assert_eq!(remapped_params.params, original_params.params);

        // With the history gone, index results must still match a full scan,
        // including an all-null source fragment and mixed-null fragments.
        let plan = dataset
            .scan()
            .filter("i = 4")
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        for predicate in ["i = 4", "i = 8", "i = 999", "i IS NULL", "category = 'a'"] {
            let actual = dataset
                .scan()
                .filter(predicate)
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            let expected = dataset
                .scan()
                .use_scalar_index(false)
                .filter(predicate)
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(actual, expected, "{predicate}");
        }

        dataset.delete("category = 'a'").await.unwrap();
        let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        assert!(metrics.fragments_removed > 0);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 8);
    }

    /// A-rows: per-segment eligibility of the tagged remap walk.
    mod tagged_remap_plan {
        use super::*;
        use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
        use prost::Message;

        fn digest(id: u64, rows: u64, deleted: u64) -> pb_fri::FragmentDigest {
            pb_fri::FragmentDigest {
                id,
                physical_rows: rows,
                num_deleted_rows: deleted,
            }
        }

        fn addr(fragment: u32, offset: u32) -> u64 {
            RowAddress::new_from_parts(fragment, offset).into()
        }

        /// An ordered-compaction transition moving every (live) row of
        /// `sources` into `destinations`, in scan order.
        fn ordered(sources: &[u64], destinations: &[u64]) -> pb_fri::Transition {
            let rows_per_fragment = 4u64;
            let mut addrs = RoaringTreemap::new();
            for source in sources {
                for offset in 0..rows_per_fragment as u32 {
                    addrs.insert(addr(*source as u32, offset));
                }
            }
            let mut changed_row_addrs = Vec::new();
            addrs.serialize_into(&mut changed_row_addrs).unwrap();
            let total = rows_per_fragment * sources.len() as u64;
            let per_destination = total / destinations.len() as u64;
            pb_fri::Transition {
                sources: sources
                    .iter()
                    .map(|id| digest(*id, rows_per_fragment, 0))
                    .collect(),
                destinations: destinations
                    .iter()
                    .map(|id| digest(*id, per_destination, 0))
                    .collect(),
                mapping: Some(pb_fri::transition::Mapping::OrderedCompaction(
                    pb_fri::OrderedCompaction { changed_row_addrs },
                )),
            }
        }

        fn partition(sources: &[u64], destinations: &[u64]) -> pb_fri::Transition {
            let rows_per_fragment = 4u64;
            let total = rows_per_fragment * sources.len() as u64;
            let per_destination = total / destinations.len() as u64;
            pb_fri::Transition {
                sources: sources
                    .iter()
                    .map(|id| digest(*id, rows_per_fragment, 0))
                    .collect(),
                destinations: destinations
                    .iter()
                    .map(|id| digest(*id, per_destination, 0))
                    .collect(),
                mapping: Some(pb_fri::transition::Mapping::StablePartition(
                    pb_fri::StablePartition {
                        map_id: Uuid::new_v4().to_string(),
                        map_size_bytes: 1,
                        base_id: None,
                    },
                )),
            }
        }

        async fn ledger(transitions: Vec<pb_fri::Transition>) -> FragReuseLedger {
            let content = pb_fri::InlineContent {
                legacy_versions: vec![],
                transitions,
            }
            .encode_to_vec();
            crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(1, &content)
                .await
                .unwrap()
        }

        fn coverage(fragments: &[u32]) -> RoaringBitmap {
            fragments.iter().copied().collect()
        }

        /// Plan against a table where only the ledger retires fragments:
        /// live is everything named minus every source, the lineage is
        /// everything the ledger names.
        fn plan(ledger: &FragReuseLedger, provenance: &[u32]) -> TaggedRemapPlan {
            let mut lineage = RoaringBitmap::new();
            let mut sources = RoaringBitmap::new();
            for transition in ledger.transitions() {
                sources.extend(transition.sources().iter().map(|digest| digest.id as u32));
                lineage.extend(
                    transition
                        .sources()
                        .iter()
                        .chain(transition.destinations())
                        .map(|digest| digest.id as u32),
                );
            }
            let provenance = coverage(provenance);
            let live = (&provenance | &lineage) - &sources;
            plan_tagged_remap(ledger, &provenance, &live, &lineage)
        }

        /// Compose a compaction-only hop list; plan-level tests have no
        /// dataset to materialize stable-partition hops against.
        fn compose(hops: Vec<PlannedHop>) -> RowAddrRemap {
            RowAddrRemap::chained(hops.into_iter().map(|hop| match hop {
                PlannedHop::Compaction(remap) => remap,
                PlannedHop::StablePartition { position, .. } => {
                    panic!("hop {position} needs row-map IO; not composable in a plan test")
                }
            }))
        }

        fn digests(fragments: &[(u64, u64)]) -> Vec<pb_fri::FragmentDigest> {
            fragments
                .iter()
                .map(|&(id, rows)| digest(id, rows, 0))
                .collect()
        }

        /// The serialized changed-row bitmap of a compaction moving every
        /// row of `sources` (`(id, rows)` pairs).
        fn changed_rows(sources: &[(u64, u64)]) -> Vec<u8> {
            let mut addrs = RoaringTreemap::new();
            for &(id, rows) in sources {
                for offset in 0..rows as u32 {
                    addrs.insert(addr(id as u32, offset));
                }
            }
            let mut bytes = Vec::new();
            addrs.serialize_into(&mut bytes).unwrap();
            bytes
        }

        /// A v0 reuse version stamped `dataset_version` with one compaction
        /// group; fragments are `(id, rows)` pairs.
        fn legacy_version(
            dataset_version: u64,
            sources: &[(u64, u64)],
            destinations: &[(u64, u64)],
        ) -> pb_fri::Version {
            pb_fri::Version {
                dataset_version,
                groups: vec![pb_fri::Group {
                    changed_row_addrs: changed_rows(sources),
                    old_fragments: digests(sources),
                    new_fragments: digests(destinations),
                }],
            }
        }

        /// A stable partition with explicit `(id, rows)` fragments.
        fn partition_rows(
            sources: &[(u64, u64)],
            destinations: &[(u64, u64)],
        ) -> pb_fri::Transition {
            pb_fri::Transition {
                sources: digests(sources),
                destinations: digests(destinations),
                mapping: Some(pb_fri::transition::Mapping::StablePartition(
                    pb_fri::StablePartition {
                        map_id: Uuid::new_v4().to_string(),
                        map_size_bytes: 1,
                        base_id: None,
                    },
                )),
            }
        }

        /// A tagged ledger lifting v0 `legacy_versions` beside its own
        /// `transitions`.
        async fn ledger_with_legacy(
            legacy_versions: Vec<pb_fri::Version>,
            transitions: Vec<pb_fri::Transition>,
        ) -> FragReuseLedger {
            let content = pb_fri::InlineContent {
                legacy_versions,
                transitions,
            }
            .encode_to_vec();
            crate::index::frag_reuse::decode_frag_reuse_ledger_from_content(1, &content)
                .await
                .unwrap()
        }

        /// Two lifted v0 rounds (v10 `{2,3} -> D`, v12 `{0,1,D} -> X`) and a
        /// tagged partition of X: the effective provenance of a segment whose
        /// bitmap v0 swapped to `{X}` depends on which rounds its stamp
        /// predates, unwound newest first.
        #[tokio::test]
        async fn effective_provenance_unwinds_legacy_swaps_by_stamp() {
            const D: u64 = 20;
            const X: u64 = 30;
            const Y: u64 = 40;
            let ledger = ledger_with_legacy(
                vec![
                    legacy_version(10, &[(2, 4), (3, 4)], &[(D, 8)]),
                    legacy_version(12, &[(0, 4), (1, 4), (D, 8)], &[(X, 16)]),
                ],
                vec![partition_rows(&[(X, 16)], &[(Y, 16)])],
            )
            .await;
            assert_eq!(
                ledger
                    .transitions()
                    .iter()
                    .map(|transition| transition.legacy_dataset_version())
                    .collect::<Vec<_>>(),
                vec![Some(10), Some(12), None]
            );
            let stored = coverage(&[X as u32]);
            // Built before both rounds: the file holds the original
            // fragments' addresses.
            assert_eq!(
                effective_provenance(&ledger, &stored, 5),
                coverage(&[0, 1, 2, 3])
            );
            // Built after the second round: the bitmap is the truth.
            assert_eq!(effective_provenance(&ledger, &stored, 13), stored);
            // Built at the second round's watermark (the version right before
            // that compaction committed): it still predates the round, so the
            // second swap is unwound like for any earlier stamp.
            assert_eq!(
                effective_provenance(&ledger, &stored, 12),
                effective_provenance(&ledger, &stored, 11)
            );
            // Built between the rounds: only the second swap is unwound.
            assert_eq!(
                effective_provenance(&ledger, &stored, 11),
                coverage(&[0, 1, D as u32])
            );
            // A bitmap that already names the sources is left alone.
            let sources = coverage(&[0, 1, 2, 3]);
            assert_eq!(effective_provenance(&ledger, &sources, 5), sources);
            // The tagged partition is never unwound, whatever the stamp.
            let restamped = coverage(&[Y as u32]);
            assert_eq!(effective_provenance(&ledger, &restamped, 0), restamped);
        }

        /// A segment stamped after the lifted version was remapped (or built)
        /// after that compaction: its destination bitmap is kept.
        #[tokio::test]
        async fn caught_up_destination_bitmap_is_left_alone() {
            const D: u64 = 20;
            let ledger = ledger_with_legacy(
                vec![legacy_version(10, &[(2, 4), (3, 4)], &[(D, 8)])],
                vec![],
            )
            .await;
            let stored = coverage(&[D as u32]);
            assert_eq!(effective_provenance(&ledger, &stored, 11), stored);
            // Stamped at the watermark itself: still predates the compaction.
            assert_eq!(
                effective_provenance(&ledger, &stored, 10),
                coverage(&[2, 3])
            );
            // A bitmap naming only part of the destinations, or one of the
            // sources beside them, is not a v0 swap and is kept too.
            let mixed = coverage(&[2, D as u32]);
            assert_eq!(effective_provenance(&ledger, &mixed, 5), mixed);
            // The swap itself is unwound for a predating segment.
            assert_eq!(effective_provenance(&ledger, &stored, 9), coverage(&[2, 3]));
        }

        /// A1: coverage disjoint from the ledger is already current.
        #[tokio::test]
        async fn all_live_is_identity() {
            let ledger = ledger(vec![ordered(&[1], &[2])]).await;
            assert!(matches!(plan(&ledger, &[7]), TaggedRemapPlan::Identity));
        }

        /// A2: a single ordered hop with sources within coverage remaps and
        /// swaps the bitmap onto the destinations.
        #[tokio::test]
        async fn single_hop_compaction_remaps() {
            let ledger = ledger(vec![ordered(&[1, 2], &[5, 6])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1, 2]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([5u32, 6]));
            let remap = compose(hops);
            assert_eq!(remap.get(addr(1, 0)), Some(Some(addr(5, 0))));
            assert_eq!(remap.get(addr(2, 3)), Some(Some(addr(6, 3))));
            assert_eq!(remap.get(addr(9, 0)), None);
        }

        /// A3: multi-hop ordered chains compose into one remap.
        #[tokio::test]
        async fn multi_hop_compaction_composes() {
            let ledger = ledger(vec![ordered(&[1], &[2]), ordered(&[2], &[3])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([3u32]));
            assert_eq!(compose(hops).get(addr(1, 2)), Some(Some(addr(3, 2))));
        }

        /// A4 (revised): a fully covered stable-partition hop is the free
        /// case -- applied like a compaction hop, bitmap restamped onto the
        /// destinations, the hop left for materialization.
        #[tokio::test]
        async fn fully_covered_stable_partition_remaps() {
            let ledger = ledger(vec![partition(&[1], &[2])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([2u32]));
            assert!(matches!(
                hops.as_slice(),
                [PlannedHop::StablePartition { position: 0, .. }]
            ));
        }

        /// A partially-covered stable partition cannot be restamped (the
        /// segment owns only part of the destinations) and there is no
        /// address-only path, so the whole plan blocks: the segment is left
        /// untouched and keeps deriving coverage through the ledger until a
        /// rebuild catches it up.
        #[tokio::test]
        async fn partially_covered_stable_partition_blocks() {
            let ledger = ledger(vec![partition(&[5, 6], &[7, 8])]).await;
            let plan = plan(&ledger, &[5]);
            assert!(
                matches!(plan, TaggedRemapPlan::Blocked { fragment: 5 }),
                "expected Blocked on fragment 5, got {plan:?}"
            );
        }

        /// A partial compaction reached AFTER a fully covered stable partition
        /// blocks: the restamped file would hold addresses inside a fragment
        /// the compaction consumes, while its bitmap no longer names the
        /// partition's sources, so nothing would pin the mapping those
        /// addresses need. The chain is connected: the compaction consumes a
        /// destination of the partition.
        #[tokio::test]
        async fn partial_compaction_after_restamp_blocks() {
            let ledger = ledger(vec![partition(&[1, 2], &[3, 4]), ordered(&[3, 5], &[6])]).await;
            let plan = plan(&ledger, &[1, 2]);
            assert!(
                matches!(plan, TaggedRemapPlan::Blocked { fragment: 3 }),
                "expected Blocked on fragment 3, got {plan:?}"
            );
        }

        /// Order is not a dependency: a partial compaction BEFORE a stable
        /// partition blocks only when the chain is connected. Here the
        /// partition's sources include the compaction's destination, which
        /// the straddle fallback removed from coverage, so the partition is
        /// no longer fully covered and blocks.
        #[tokio::test]
        async fn connected_partial_compaction_before_stable_partition_blocks() {
            // The compaction packs the eight rows of 1 and 5 into 9; the
            // partition then consumes 9 (eight rows) together with 2, so its
            // digests must agree with the compaction's output.
            let partition_after_compaction = pb_fri::Transition {
                sources: vec![digest(9, 8, 0), digest(2, 4, 0)],
                destinations: vec![digest(3, 6, 0), digest(4, 6, 0)],
                mapping: Some(pb_fri::transition::Mapping::StablePartition(
                    pb_fri::StablePartition {
                        map_id: Uuid::new_v4().to_string(),
                        map_size_bytes: 1,
                        base_id: None,
                    },
                )),
            };
            let ledger = ledger(vec![ordered(&[1, 5], &[9]), partition_after_compaction]).await;
            let plan = plan(&ledger, &[1, 2]);
            assert!(
                matches!(plan, TaggedRemapPlan::Blocked { fragment: 2 }),
                "expected Blocked on fragment 2, got {plan:?}"
            );
        }

        /// The same two hops on DISCONNECTED fragment branches do not
        /// interact: the compaction straddle drops its coverage and the
        /// unrelated stable partition still applies in full.
        #[tokio::test]
        async fn disconnected_partial_compaction_does_not_block_stable_partition() {
            let ledger = ledger(vec![ordered(&[5, 7], &[8]), partition(&[1, 2], &[3, 4])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1, 2, 5]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([3u32, 4]));
            assert!(matches!(
                hops.as_slice(),
                [PlannedHop::StablePartition { position: 1, .. }]
            ));
        }

        /// A5 (revised): the free case composes downstream of a compaction
        /// hop, in chain order.
        #[tokio::test]
        async fn downstream_stable_partition_composes() {
            let ledger = ledger(vec![ordered(&[1], &[2]), partition(&[2], &[3])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([3u32]));
            assert!(matches!(
                hops.as_slice(),
                [
                    PlannedHop::Compaction(_),
                    PlannedHop::StablePartition { position: 1, .. }
                ]
            ));
        }

        /// A8: the owner's example. A segment covering only {3} of the chain
        /// 3,4 -> 5,6 -> 7,8 straddles the first hop: the group's coverage is
        /// dropped from the bitmap (sources removed, destinations NOT added)
        /// and nothing downstream applies, leaving an empty coverage and no
        /// address movement -- the rows are served by scan (A9).
        #[tokio::test]
        async fn straddled_first_hop_drops_group_coverage() {
            let ledger = ledger(vec![ordered(&[3, 4], &[5, 6]), ordered(&[5, 6], &[7, 8])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[3]) else {
                panic!("expected a (coverage-only) remap plan");
            };
            assert!(coverage.is_empty());
            assert_eq!(
                compose(hops).get(addr(3, 0)),
                None,
                "dropped rows are not moved"
            );

            // The same chain with full coverage composes both hops (A10: the
            // swapped bitmap claims exactly the fully-owned destinations).
            let full = plan(&ledger, &[3, 4]);
            let TaggedRemapPlan::Remap { hops, coverage, .. } = full else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([7u32, 8]));
            assert_eq!(compose(hops).get(addr(3, 0)), Some(Some(addr(7, 0))));
        }

        /// Straddling mid-chain drops only that hop's coverage while the
        /// other lineage keeps composing.
        #[tokio::test]
        async fn straddle_drop_is_per_group() {
            let ledger = ledger(vec![ordered(&[1], &[2]), ordered(&[5, 6], &[7, 8])]).await;
            let TaggedRemapPlan::Remap { hops, coverage, .. } = plan(&ledger, &[1, 5]) else {
                panic!("expected a remap plan");
            };
            // Fragment 5's coverage dropped (straddle), fragment 1 remapped.
            assert_eq!(coverage, RoaringBitmap::from_iter([2u32]));
            let remap = compose(hops);
            assert_eq!(remap.get(addr(1, 0)), Some(Some(addr(2, 0))));
            assert_eq!(remap.get(addr(5, 0)), None);
        }

        /// A retired fragment the entry's lineage records but the ledger no
        /// longer mentions has lost its mapping: the segment's addresses
        /// there can be neither translated nor proven gone, so the plan
        /// blocks instead of treating them as deletions.
        #[tokio::test]
        async fn retired_provenance_without_a_mapping_blocks() {
            let ledger = ledger(vec![ordered(&[1], &[2])]).await;
            let plan = plan_tagged_remap(
                &ledger,
                &coverage(&[1, 5]),
                &coverage(&[2]),
                &coverage(&[1, 2, 5]),
            );
            assert!(
                matches!(plan, TaggedRemapPlan::Blocked { fragment: 5 }),
                "expected Blocked on fragment 5, got {plan:?}"
            );
        }

        /// The admitted set spans the retained lineage: provenance plus the
        /// destinations of every applied hop, intermediates included, so a
        /// merged segment's already-translated pages enter the later hops.
        /// A withdrawn source's transition is never applied, so nothing past
        /// it is admitted.
        #[tokio::test]
        async fn admitted_spans_the_retained_lineage() {
            let chain = ledger(vec![partition(&[1, 2], &[3, 4]), ordered(&[3, 4], &[5, 6])]).await;
            let TaggedRemapPlan::Remap {
                coverage, admitted, ..
            } = plan(&chain, &[1, 2])
            else {
                panic!("expected a remap plan");
            };
            assert_eq!(coverage, RoaringBitmap::from_iter([5u32, 6]));
            assert_eq!(admitted, RoaringBitmap::from_iter([1u32, 2, 3, 4, 5, 6]));

            // Fragment 1's transition was withdrawn from this segment: the
            // walk never applies it, so 3 and 4 stay out; the other lineage
            // is admitted whole.
            let two_lineages = ledger(vec![ordered(&[1], &[3]), ordered(&[7], &[8])]).await;
            let TaggedRemapPlan::Remap { admitted, .. } = plan(&two_lineages, &[7]) else {
                panic!("expected a remap plan");
            };
            assert_eq!(admitted, RoaringBitmap::from_iter([7u32, 8]));
        }

        /// A retired fragment the ledger still names (a destination deleted
        /// wholesale since) or never recorded (deleted before any transition
        /// touched it) is gone, not unmapped: the walk proceeds and the
        /// bitmap swap narrows to what the reader still serves.
        #[tokio::test]
        async fn deleted_fragments_do_not_block() {
            let ledger = ledger(vec![partition(&[1], &[2, 3])]).await;
            let TaggedRemapPlan::Remap {
                coverage: claimed, ..
            } = plan_tagged_remap(
                &ledger,
                &coverage(&[1, 7]),
                &coverage(&[3]),
                &coverage(&[1, 2, 3]),
            )
            else {
                panic!("expected a remap plan");
            };
            assert_eq!(claimed, RoaringBitmap::from_iter([2u32, 3, 7]));
        }
    }

    /// A/C-rows end to end: eligibility, clean skips, and the remap-then-trim
    /// pipeline on a real tagged table.
    mod planned_hop_remapper {
        use super::*;
        use crate::index::frag_reuse_reader::CachedMapping;
        use lance_core::deepsize::{Context, DeepSizeOf};
        use lance_core::utils::fragment_reuse::MappingReader;
        use lance_index::scalar::{BatchRowIdRemapper, RowAddrTranslator};
        use std::sync::Mutex;

        /// A row map over an explicit table; an address outside it is an
        /// error, exactly like the real stable-partition reader.
        #[derive(Debug)]
        struct TableMapping {
            table: HashMap<u64, Option<u64>>,
            batches: Mutex<Vec<usize>>,
        }

        impl DeepSizeOf for TableMapping {
            fn deep_size_of_children(&self, _: &mut Context) -> usize {
                0
            }
        }

        #[async_trait]
        impl MappingReader for TableMapping {
            async fn remap_row_id(&self, row_id: u64) -> Result<Option<u64>> {
                self.table.get(&row_id).copied().ok_or_else(|| {
                    Error::invalid_input(format!("address {row_id} is outside the mapping"))
                })
            }

            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.batches.lock().unwrap().push(row_ids.len());
                let mut mapped = Vec::with_capacity(row_ids.len());
                for &row_id in row_ids {
                    mapped.push(self.remap_row_id(row_id).await?);
                }
                Ok(mapped)
            }
        }

        fn addr(fragment: u32, offset: u32) -> u64 {
            RowAddress::new_from_parts(fragment, offset).into()
        }

        fn table(entries: impl IntoIterator<Item = (u64, Option<u64>)>) -> Arc<TableMapping> {
            Arc::new(TableMapping {
                table: entries.into_iter().collect(),
                batches: Mutex::new(Vec::new()),
            })
        }

        fn partition_hop(sources: &[u32], mapping: &Arc<TableMapping>) -> HopStep {
            HopStep::StablePartition {
                sources: sources.iter().copied().collect(),
                mapping: CachedMapping::uncached(mapping.clone()),
            }
        }

        /// C -> SP -> C -> SP: hops apply in ledger order per batch (a
        /// compaction after the partition sees the partition's output),
        /// addresses outside a hop's sources pass through, deleted rows stay
        /// deleted, and input order and duplicates survive one to one.
        #[tokio::test]
        async fn hops_apply_in_ledger_order_per_batch() {
            // C1: F0 -> F2, row order kept.
            let c1 = RowAddrRemap::direct((0..4).map(|i| (addr(0, i), Some(addr(2, i)))).collect());
            // SP1 over F2: even rows compact into F4, odd rows are deleted.
            let sp1 = table((0..4).map(|i| (addr(2, i), (i % 2 == 0).then(|| addr(4, i / 2)))));
            // C2: F4 -> F6, meaningful only on SP1's output.
            let c2 = RowAddrRemap::direct((0..2).map(|j| (addr(4, j), Some(addr(6, j)))).collect());
            // SP2 over F6: shifts every row by one into F8.
            let sp2 = table((0..2).map(|j| (addr(6, j), Some(addr(8, j + 1)))));
            let remapper = PlannedHopRemapper {
                steps: vec![
                    HopStep::Compaction(Arc::new(c1)),
                    partition_hop(&[2], &sp1),
                    HopStep::Compaction(Arc::new(c2)),
                    partition_hop(&[6], &sp2),
                ],
                admitted: RoaringBitmap::from_iter([0u32, 9]),
                claimed: RoaringBitmap::from_iter(0u32..10),
                fragment_rows: HashMap::new(),
                materialization_budget_bytes: DEFAULT_MATERIALIZATION_BUDGET_BYTES,
            };
            let input = vec![addr(0, 0), addr(0, 1), addr(9, 5), addr(0, 0), addr(0, 2)];
            let output = remapper.remap_row_ids(&input).await.unwrap();
            assert_eq!(
                output,
                vec![
                    Some(addr(8, 1)),
                    None,
                    Some(addr(9, 5)),
                    Some(addr(8, 1)),
                    Some(addr(8, 2)),
                ]
            );
            // Each partition hop saw exactly the addresses in its sources (the
            // untouched F9 address never reached either), in one batch.
            assert_eq!(sp1.batches.lock().unwrap().as_slice(), &[4]);
            assert_eq!(sp2.batches.lock().unwrap().as_slice(), &[3]);
        }

        /// Only admitted addresses enter the hops: a fragment the segment's
        /// bitmap no longer claims (withdrawn after an in-place rewrite, or
        /// never covered) is dropped before any hop, whether the stored
        /// address is an old source address or an already translated live
        /// one; admitted addresses outside every hop pass through untouched.
        /// After the hops only claimed fragments survive: an admitted
        /// address the hops leave outside the published coverage (a retired
        /// fragment deleted since, a ceded destination) is dropped too.
        #[tokio::test]
        async fn addresses_outside_the_admitted_or_claimed_fragments_are_dropped() {
            let sp = table((0..4).map(|i| (addr(2, i), Some(addr(4, i)))));
            let remapper = PlannedHopRemapper {
                steps: vec![partition_hop(&[2], &sp)],
                admitted: RoaringBitmap::from_iter([2u32, 4, 7, 8]),
                claimed: RoaringBitmap::from_iter([4u32, 7]),
                fragment_rows: HashMap::new(),
                materialization_budget_bytes: DEFAULT_MATERIALIZATION_BUDGET_BYTES,
            };
            let input = vec![
                addr(2, 1),
                addr(7, 0),
                addr(4, 3),
                addr(0, 0),
                addr(9, 5),
                addr(8, 2),
            ];
            let output = remapper.remap_row_ids(&input).await.unwrap();
            assert_eq!(
                output,
                vec![
                    Some(addr(4, 1)),
                    Some(addr(7, 0)),
                    Some(addr(4, 3)),
                    None,
                    None,
                    None
                ]
            );
            assert_eq!(sp.batches.lock().unwrap().as_slice(), &[1]);
        }

        /// Driven through the translator, a large request reaches the hops in
        /// batches of at most 64K addresses, and `resolve` builds a map of
        /// exactly one unit of work: nothing sized to the source rows exists.
        #[tokio::test]
        async fn translator_bounds_batches_and_resolves_one_unit() {
            const ROWS: u32 = 150_000;
            let sp = table((0..ROWS).map(|i| (addr(1, i), Some(addr(3, i)))));
            let translator = RowAddrTranslator::Batch(Arc::new(PlannedHopRemapper {
                steps: vec![partition_hop(&[1], &sp)],
                admitted: RoaringBitmap::from_iter([1u32]),
                claimed: RoaringBitmap::from_iter([3u32]),
                fragment_rows: HashMap::new(),
                materialization_budget_bytes: DEFAULT_MATERIALIZATION_BUDGET_BYTES,
            }));
            assert!(!translator.is_empty());
            let input: Vec<u64> = (0..ROWS).map(|i| addr(1, i)).collect();
            let output = translator.remap_row_addrs(&input).await.unwrap();
            assert_eq!(output.len(), ROWS as usize);
            assert!(
                output
                    .iter()
                    .enumerate()
                    .all(|(i, out)| *out == Some(addr(3, i as u32)))
            );
            let batches = sp.batches.lock().unwrap().clone();
            assert_eq!(batches.iter().sum::<usize>(), ROWS as usize);
            assert!(batches.iter().all(|&len| len <= 64 * 1024), "{batches:?}");
            assert!(batches.len() >= 3, "{batches:?}");

            let page: Vec<u64> = (10..20).map(|i| addr(1, i)).collect();
            let resolved = translator.resolve(page.iter().copied()).await.unwrap();
            assert_eq!(resolved.get(addr(1, 15)), Some(Some(addr(3, 15))));
            assert_eq!(resolved.get(addr(1, 25)), None, "not part of the unit");
        }
    }

    mod tagged_remap_integration {
        use super::*;
        use crate::dataset::builder::DatasetBuilder;
        use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::dataset::write::CommitBuilder;
        use crate::dataset::{InsertBuilder, ReadParams, WriteMode, WriteParams};
        use crate::index::DatasetIndexExt;
        use crate::index::frag_reuse::decode_frag_reuse_ledger;
        use crate::index::frag_reuse_reader::tests as reader_tests;
        use crate::utils::test::FailingProxyStore;
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int32Type;
        use arrow_array::{ArrayRef, Int32Array, UInt64Array};
        use lance_index::IndexType;
        use lance_index::optimize::OptimizeOptions;
        use lance_index::scalar::ScalarIndexParams;
        use lance_io::storage::StorageParams;
        use lance_table::transaction::RewriteGroup;

        /// `i` indexed by `i_idx` over every fragment; `w`, an unindexed copy
        /// of `i`, keys in-place rewrites; `v` is the column a partial-schema
        /// source leaves alone (RewriteColumns needs one to skip).
        async fn keyed_dataset(fragments: u32) -> Dataset {
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .col("w", lance_datagen::array::step::<Int32Type>())
                .col("v", lance_datagen::array::step::<Int32Type>())
                .into_ram_dataset(FragmentCount::from(fragments), FragmentRowCount::from(4))
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            dataset
        }

        /// Rewrite `i` of the row keyed `w = key` in place (merge-insert
        /// RewriteColumns): an Update with `fields_modified`, the shape that
        /// withdraws index coverage on a tagged table.
        async fn rewrite_in_place(dataset: Dataset, key: i32, value: i32) -> Dataset {
            use crate::dataset::{
                MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched,
            };
            let schema = Arc::new(arrow_schema::Schema::from(
                &dataset.schema().project(&["w", "i"]).unwrap(),
            ));
            let source = arrow_array::RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(arrow_array::Int32Array::from(vec![key])),
                    Arc::new(arrow_array::Int32Array::from(vec![value])),
                ],
            )
            .unwrap();
            let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["w".into()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .write_mode(MergeInsertWriteMode::RewriteColumns)
                .try_build()
                .unwrap()
                .execute_batches(vec![source])
                .await
                .unwrap();
            Arc::try_unwrap(dataset).unwrap_or_else(|dataset| dataset.as_ref().clone())
        }

        /// The fragments whose addresses the stored `i_idx` segment itself
        /// returns for `i = value`, read straight from its files (no
        /// planner, no bitmap filter): what the remapped file holds.
        async fn segment_fragments_for(dataset: &Dataset, value: i32) -> Vec<u32> {
            use crate::index::loading::DatasetIndexInternalExt;
            use lance_index::metrics::NoOpMetricsCollector;
            use lance_index::scalar::{SargableQuery, SearchResult};
            let segment = stored_index(dataset, "i_idx").await;
            let index = dataset
                .open_scalar_index("i", &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let SearchResult::Exact(rows) = index
                .search(
                    &SargableQuery::Equals(datafusion::scalar::ScalarValue::Int32(Some(value))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected an exact scalar search result");
            };
            let mut fragments: Vec<u32> = rows
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
                .collect();
            fragments.sort_unstable();
            fragments.dedup();
            fragments
        }

        async fn reserve_fragments(dataset: &mut Dataset, num_fragments: u32) {
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::ReserveFragments { num_fragments },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        async fn commit_stable_partition(
            dataset: Dataset,
            source_ids: &[u64],
            dest_base_id: u64,
        ) -> Dataset {
            let old_fragments: Vec<Fragment> = source_ids
                .iter()
                .map(|id| {
                    dataset
                        .fragments()
                        .iter()
                        .find(|f| f.id == *id)
                        .unwrap()
                        .clone()
                })
                .collect();
            let (transition, destinations) =
                reader_tests::prepare_partition(&dataset, source_ids, dest_base_id).await;
            let read_version = dataset.manifest.version;
            let frag_reuse_index = Some(
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap(),
            );
            CommitBuilder::new(Arc::new(dataset))
                .execute(Transaction::new(
                    read_version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments,
                            new_fragments: destinations,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index,
                    },
                    None,
                ))
                .await
                .unwrap()
        }

        /// Commit an ordered compaction of `source_ids` into one new fragment
        /// `dest_id`, appending the transition to the tagged history. The
        /// planner never bins indexed fragments with unindexed ones, so a
        /// compaction that consumes a stable-partition destination together
        /// with an unrelated fragment has to be assembled by hand.
        async fn commit_ordered_compaction(
            dataset: Dataset,
            source_ids: &[u64],
            dest_id: u64,
        ) -> Dataset {
            use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
            let old_fragments: Vec<Fragment> = source_ids
                .iter()
                .map(|id| {
                    dataset
                        .fragments()
                        .iter()
                        .find(|f| f.id == *id)
                        .unwrap()
                        .clone()
                })
                .collect();
            let batch = {
                let mut scan = dataset.scan();
                scan.with_fragments(old_fragments.clone());
                scan.try_into_batch().await.unwrap()
            };
            let total_rows = batch.num_rows() as u64;
            let transaction = InsertBuilder::new(Arc::new(dataset.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                })
                .execute_uncommitted(vec![batch])
                .await
                .unwrap();
            let Operation::Append {
                fragments: mut new_fragments,
            } = transaction.operation
            else {
                unreachable!()
            };
            assert_eq!(new_fragments.len(), 1);
            new_fragments[0].id = dest_id;
            let mut changed = RoaringTreemap::new();
            let mut sources = Vec::new();
            for fragment in &old_fragments {
                let rows = fragment.physical_rows.unwrap() as u64;
                for offset in 0..rows as u32 {
                    changed.insert(RowAddress::new_from_parts(fragment.id as u32, offset).into());
                }
                sources.push(pb_fri::FragmentDigest {
                    id: fragment.id,
                    physical_rows: rows,
                    num_deleted_rows: 0,
                });
            }
            let mut changed_row_addrs = Vec::new();
            changed.serialize_into(&mut changed_row_addrs).unwrap();
            let transition = pb_fri::Transition {
                sources,
                destinations: vec![pb_fri::FragmentDigest {
                    id: dest_id,
                    physical_rows: total_rows,
                    num_deleted_rows: 0,
                }],
                mapping: Some(pb_fri::transition::Mapping::OrderedCompaction(
                    pb_fri::OrderedCompaction { changed_row_addrs },
                )),
            };
            let read_version = dataset.manifest.version;
            let frag_reuse_index = Some(
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap(),
            );
            CommitBuilder::new(Arc::new(dataset))
                .execute(Transaction::new(
                    read_version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments,
                            new_fragments,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index,
                    },
                    None,
                ))
                .await
                .unwrap()
        }

        async fn stored_index(dataset: &Dataset, name: &str) -> IndexMetadata {
            read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .find(|idx| idx.name == name)
            .unwrap()
        }

        /// Replace an index's stored bitmap with an under-claim; the segment
        /// then only answers for `covered` and everything else is scanned.
        async fn narrow_index_bitmap(dataset: &mut Dataset, name: &str, covered: &[u32]) {
            let original = stored_index(dataset, name).await;
            let mut narrowed = original.clone();
            narrowed.fragment_bitmap = Some(covered.iter().copied().collect());
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![narrowed],
                            removed_indices: vec![original],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }

        async fn append_two_fragments(dataset: Dataset) -> Dataset {
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(8, 1))
                .into_batch_rows(lance_datagen::RowCount::from(8))
                .unwrap();
            InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 4,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap()
        }

        async fn sorted_values(dataset: &Dataset, predicate: Option<&str>) -> Vec<i32> {
            let mut scan = dataset.scan();
            if let Some(predicate) = predicate {
                scan.filter(predicate).unwrap();
            }
            let batch = scan.try_into_batch().await.unwrap();
            let mut values: Vec<i32> = batch["i"]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.unwrap())
                .collect();
            values.sort_unstable();
            values
        }

        /// C2 + the pipeline: on one tagged table, a compaction-only segment
        /// remaps (bitmap swapped, version advanced), a segment owning ALL
        /// sources of the stable partition takes the free case (full remap
        /// through the whole chain, bitmap restamped onto the fully-owned
        /// destinations), and the following cleanup trims the drained
        /// history.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn remap_free_case_and_trim_pipeline() {
            // Fragments {0,1} indexed by i_idx; {2,3} appended after, with a
            // second index narrowed onto them.
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("b_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            narrow_index_bitmap(&mut dataset, "b_idx", &[2, 3]).await;
            let all_values: Vec<i32> = (0..16).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);

            // The table becomes tagged: {0,1} -> {10,11} by stable partition.
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;

            // A deferred tagged compaction rewrites the small fragments in
            // two groups: the SP destinations and the appended pair.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            let ledger = decode_frag_reuse_ledger(&dataset, &entry).await.unwrap();
            assert_eq!(ledger.transitions().len(), 3, "one SP and two OC groups");

            // i_idx owns BOTH stable-partition sources: the free case. The
            // whole chain (SP then the compaction of its destinations)
            // composes into one remap, and the swapped bitmap claims exactly
            // the fully-owned final destination (A14).
            let i_before = stored_index(&dataset, "i_idx").await;
            let version_before = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version_before + 1);
            let i_after = stored_index(&dataset, "i_idx").await;
            assert_ne!(i_after.uuid, i_before.uuid);
            assert!(i_after.dataset_version > i_before.dataset_version);
            let i_destination = ledger.transitions()[ledger
                .consumer(10)
                .expect("the SP destinations must be consumed by a compaction")]
            .destinations()[0]
                .id as u32;
            assert_eq!(
                i_after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([i_destination])
            );

            // b_idx's lineage is compaction-only: remapped, bitmap swapped to
            // the destination, dataset_version advanced.
            let b_before = stored_index(&dataset, "b_idx").await;
            remap_column_index(&mut dataset, &["i"], Some("b_idx".into()))
                .await
                .unwrap();
            let b_after = stored_index(&dataset, "b_idx").await;
            assert_ne!(b_after.uuid, b_before.uuid);
            // Advanced to the version the remap was built on (the commit
            // itself is one version later), same as the v0 path.
            assert_eq!(b_after.dataset_version, dataset.manifest.version - 1);
            assert!(b_after.dataset_version > b_before.dataset_version);
            let destination = ledger.transitions()[ledger
                .consumer(2)
                .expect("fragment 2 must be consumed by a compaction")]
            .destinations()[0]
                .id as u32;
            assert_eq!(
                b_after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([destination])
            );

            // Queries still return the exact values through every path.
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            assert_eq!(
                sorted_values(&dataset, Some("i >= 8 AND i < 12")).await,
                (8..12).collect::<Vec<_>>()
            );
            assert_eq!(sorted_values(&dataset, Some("i = 3")).await, vec![3]);

            // The pipeline's release: with both segments remapped, no index
            // needs any transition anymore, so cleanup trims the whole
            // history away.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let remaining = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .count();
            assert_eq!(remaining, 0, "the fully drained history is trimmed away");
            assert_eq!(sorted_values(&dataset, None).await, all_values);
        }

        /// A14: a segment covering ALL sources of a stable partition takes
        /// the free case -- a full remap with the bitmap restamped onto the
        /// destinations it now wholly owns (the iron-law assertion runs in
        /// this build), and queries stay correct.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn fully_covered_stable_partition_remaps_and_restamps() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await; // {2,3} uncovered
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;

            let before = stored_index(&dataset, "i_idx").await;
            let all_values: Vec<i32> = (0..16).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert!(after.dataset_version > before.dataset_version);
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([10u32, 11]),
                "the swapped bitmap must claim exactly the SP destinations"
            );
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            assert_eq!(sorted_values(&dataset, Some("i = 5")).await, vec![5]);
            assert_eq!(
                sorted_values(&dataset, Some("i < 4")).await,
                (0..4).collect::<Vec<_>>()
            );
        }

        /// A tagged remap replayed over later appends proves its coverage from
        /// its read snapshot instead of re-reading the table history since.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn replayed_tagged_remap_reads_no_table_history() {
            use crate::utils::test::captured_warnings::CapturedWarnings;
            use tracing_subscriber::layer::SubscriberExt;

            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let mut stale = dataset.clone();
            let read_version = stale.manifest.version;
            append_two_fragments(dataset).await;

            let warnings = CapturedWarnings::default();
            let subscriber = tracing_subscriber::registry().with(warnings.clone());
            let _guard = tracing::subscriber::set_default(subscriber);
            remap_column_index(&mut stale, &["i"], None).await.unwrap();

            assert!(
                !warnings.contains("Verifying index coverage by reading every table version"),
                "a replayed remap commit must not walk table history: {:?}",
                warnings.messages()
            );
            assert!(
                stale.manifest.version > read_version + 1,
                "committed over the appends"
            );
            let after = stored_index(&stale, "i_idx").await;
            assert_eq!(after.dataset_version, read_version);
            assert_eq!(sorted_values(&stale, Some("i = 5")).await, vec![5]);
        }

        /// The bitmap family translates its rows at load and again through
        /// the write-side hops; the per-hop source filter makes the second
        /// pass a no-op, so the streamed remap over a stable partition ends
        /// with exactly the rows a scan sees.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn fully_covered_stable_partition_remaps_bitmap_index() {
            let dataset = reader_tests::fixture_with_index(IndexType::Bitmap).await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;

            let before = stored_index(&dataset, "i_idx").await;
            let all_values: Vec<i32> = (0..16).collect();
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([10u32, 11])
            );
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            for value in 0..8 {
                assert_eq!(
                    sorted_values(&dataset, Some(&format!("i = {value}"))).await,
                    vec![value]
                );
            }
            let plan = dataset
                .scan()
                .filter("i = 5")
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        }

        /// Direct summaries cover a rewritten segment's whole contribution,
        /// so the tagged trim can remove the original and its mapping.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn zone_repair_replaces_a_fully_retired_segment_at_trim() {
            let dataset = reader_tests::fixture_with_index(IndexType::ZoneMap).await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;

            let before = stored_index(&dataset, "i_idx").await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let staged = segments_named(&dataset, "i_idx").await;
            assert_eq!(staged.len(), 2);
            assert!(staged.iter().any(|segment| segment.uuid == before.uuid));
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none()
            );
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert_eq!(
                after.fragment_bitmap,
                Some(RoaringBitmap::from_iter([10, 11]))
            );
            assert_eq!(sorted_values(&dataset, Some("i = 5")).await, vec![5]);
            assert_eq!(
                sorted_values(&dataset, None).await,
                (0..16).collect::<Vec<_>>()
            );
        }

        /// Deletes after tagging (a row of F11, then every row of F10, which
        /// drops the fragment) precede a full-coverage remap: the remapped
        /// segment claims only the surviving destination, the dropped rows
        /// translate to nothing, and every query equals the index-disabled
        /// scan.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deletes_after_tagging_then_remap_keeps_results() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await; // {2,3} uncovered
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            dataset.delete("i = 5").await.unwrap();
            dataset
                .delete("i = 0 OR i = 2 OR i = 4 OR i = 6")
                .await
                .unwrap();
            assert!(!dataset.fragments().iter().any(|f| f.id == 10));
            let expected: Vec<i32> = vec![1, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15];
            assert_eq!(sorted_values(&dataset, None).await, expected);

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([11u32]),
                "the remapped segment claims only the surviving destination"
            );
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 3")).await, vec![3]);
            assert_eq!(
                sorted_values(&dataset, Some("i = 5")).await,
                Vec::<i32>::new()
            );
            assert_eq!(
                sorted_values(&dataset, Some("i = 4")).await,
                Vec::<i32>::new()
            );
            let plan = dataset
                .scan()
                .filter("i = 3")
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        }

        /// A18: a stable-partition rewrite commit on a tagged table
        /// (deferred remap, no index work) leaves the covering user index's
        /// dataset_version AND fragment_bitmap untouched: nothing advances a
        /// user segment's version stamp except a remap swap or a rebuild,
        /// while every ledger append rewrites the FRI entry's stamp.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn stable_partition_commit_leaves_user_index_stamp_alone() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            let before = stored_index(&dataset, "i_idx").await;
            let dataset = commit_stable_partition(dataset, &[1, 2], 10).await;
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(after.uuid, before.uuid);
            assert_eq!(after.dataset_version, before.dataset_version);
            assert_eq!(after.fragment_bitmap, before.fragment_bitmap);
            // And the append stamped the FRI entry past the segment, which
            // is what arms (and later closes) the address-only gate.
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            assert!(entry.dataset_version > after.dataset_version);
        }

        /// A segment straddling a compaction (it covers only some of the
        /// group's sources) derives no coverage for the group's destination:
        /// the plan skips its remap outright and the manifest is untouched.
        /// The rows it covered come back through scans; a rebuild catches it
        /// up. (A segment that straddles one group while owning other coverage
        /// still remaps, dropping only the straddled group's coverage.)
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn straddled_segment_is_skipped_and_scans() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            // Tag the table via a stable partition on the OTHER fragments.
            let mut dataset = commit_stable_partition(dataset, &[2, 3], 10).await;
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            // i_idx now claims only fragment 0 of the compacted {0,1} group.
            narrow_index_bitmap(&mut dataset, "i_idx", &[0]).await;

            let before = stored_index(&dataset, "i_idx").await;
            let version_before = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(
                dataset.manifest.version, version_before,
                "nothing committed"
            );
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(after.uuid, before.uuid);
            assert_eq!(after.fragment_bitmap, before.fragment_bitmap);

            // The straddled rows come back correct through scans.
            assert_eq!(
                sorted_values(&dataset, Some("i < 4")).await,
                (0..4).collect::<Vec<_>>()
            );
            assert_eq!(
                sorted_values(&dataset, None).await,
                (0..16).collect::<Vec<_>>()
            );
        }

        /// A2 integration: a segment fully covering a stable partition whose
        /// destination is then partially consumed by a compaction is Blocked,
        /// not half-remapped. The index is left untouched (nothing is
        /// committed), trim keeps the mappings the segment still needs, and
        /// queries stay correct through translation.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn partial_compaction_after_restamp_blocks_remap_and_keeps_mappings() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_two_fragments(dataset).await;
            reserve_fragments(&mut dataset, 40).await;
            // {0,1} (all of i_idx) -> {10,11}, then {3,10} -> {20}: the
            // compaction consumes one partition destination together with an
            // unindexed fragment, so i_idx covers it only partially. (A
            // rewrite group must name its fragments in manifest order, which
            // is [2, 3, 10, 11] after the partition.)
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let mut dataset = commit_ordered_compaction(dataset, &[3, 10], 20).await;
            let all_values: Vec<i32> = (0..16).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);

            let before = stored_index(&dataset, "i_idx").await;
            let version_before = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            // Blocked is a clean skip: no commit, same segment, same bitmap.
            assert_eq!(dataset.manifest.version, version_before);
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(after.uuid, before.uuid);
            assert_eq!(after.fragment_bitmap, before.fragment_bitmap);
            assert_eq!(after.dataset_version, before.dataset_version);

            // Trim keeps both transitions: the segment's provenance names the
            // partition's sources and its rows reach the compaction through it.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            let ledger = decode_frag_reuse_ledger(&dataset, &entry).await.unwrap();
            assert_eq!(
                ledger.transitions().len(),
                2,
                "both mappings are still needed"
            );
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            assert_eq!(
                sorted_values(&dataset, Some("i < 8")).await,
                (0..8).collect::<Vec<_>>()
            );
        }

        /// Retired addresses left by a withdrawal: an in-place rewrite of a
        /// partition destination withdrew that transition's sources from a
        /// segment with two lineages. The remap translates what the bitmap
        /// still claims, drops the withdrawn sources' addresses (not
        /// admitted), claims only the surviving lineage's destination, and
        /// the rewritten value comes from the scan; trim then releases the
        /// history nothing pins.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn remap_drops_withdrawn_sources_and_translates_the_rest() {
            let mut dataset = keyed_dataset(4).await; // i_idx over {0,1,2,3}
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let dataset = commit_ordered_compaction(dataset, &[2, 3], 12).await;
            // i = 3 (w = 3) lives in F11 (the odd rows), a partition destination.
            let mut dataset = rewrite_in_place(dataset, 3, 333).await;
            let withdrawn = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                withdrawn.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([2u32, 3]),
                "the partition's sources are withdrawn, the compaction's kept"
            );
            let mut expected: Vec<i32> = (0..16).map(|i| if i == 3 { 333 } else { i }).collect();
            expected.sort_unstable();
            assert_eq!(sorted_values(&dataset, None).await, expected);

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, withdrawn.uuid);
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([12u32])
            );
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 333")).await, vec![333]);
            assert_eq!(
                sorted_values(&dataset, Some("i = 3")).await,
                Vec::<i32>::new()
            );
            assert_eq!(
                sorted_values(&dataset, Some("i >= 8")).await,
                (8..16).chain([333]).collect::<Vec<_>>()
            );
            let plan = dataset
                .scan()
                .filter("i = 9")
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 333")).await, vec![333]);
            assert_eq!(
                sorted_values(&dataset, Some("i >= 8")).await,
                (8..16).chain([333]).collect::<Vec<_>>()
            );
            // The history is drained, so the segment's files are read as they
            // are: the withdrawn sources' addresses are gone from them, the
            // compaction's rows were translated.
            let entries = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .count();
            assert_eq!(entries, 0, "the drained history is trimmed away");
            assert_eq!(segment_fragments_for(&dataset, 3).await, Vec::<u32>::new());
            assert_eq!(segment_fragments_for(&dataset, 0).await, Vec::<u32>::new());
            assert_eq!(segment_fragments_for(&dataset, 9).await, vec![12]);
        }

        /// Segments the reader derives no coverage for are not remapped: the
        /// plan decides before any file is read and the manifest is left
        /// alone. A translating segment a newer direct sibling superseded, the
        /// last segment of a name emptied by an in-place rewrite, and a
        /// legacy-format vector segment this build cannot translate.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn ineligible_segments_are_skipped_at_the_plan_level() {
            // Superseded: a direct sibling over both destinations.
            let mut dataset = keyed_dataset(2).await;
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let superseded = stored_index(&dataset, "i_idx").await;
            let direct = crate::index::CreateIndexBuilder::new(
                &mut dataset,
                &["i"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .name("i_idx".into())
            .replace(true)
            .fragments(vec![10, 11])
            .execute_uncommitted()
            .await
            .unwrap();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![direct.clone()],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            assert!(
                !dataset
                    .load_indices()
                    .await
                    .unwrap()
                    .iter()
                    .any(|idx| idx.uuid == superseded.uuid),
                "the direct sibling supersedes the translating segment"
            );
            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "nothing committed");
            let stored = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap();
            assert!(stored.iter().any(|idx| idx.uuid == superseded.uuid));
            assert!(stored.iter().any(|idx| idx.uuid == direct.uuid));

            // Withdrawn: the last segment of its name emptied by a rewrite.
            let mut dataset = keyed_dataset(2).await;
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let mut dataset = rewrite_in_place(dataset, 2, 222).await;
            let withdrawn = stored_index(&dataset, "i_idx").await;
            assert!(withdrawn.fragment_bitmap.as_ref().unwrap().is_empty());
            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "nothing committed");
            assert_eq!(stored_index(&dataset, "i_idx").await.uuid, withdrawn.uuid);

            // Unsupported: a legacy-format vector segment cannot be translated.
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .col(
                    "vector",
                    lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
                )
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
                .await
                .unwrap();
            let mut params = crate::index::vector::VectorIndexParams::ivf_pq(
                1,
                4,
                2,
                lance_linalg::distance::DistanceType::L2,
                10,
            );
            params.version(crate::index::vector::IndexFileVersion::Legacy);
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some("vector_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let legacy = stored_index(&dataset, "vector_idx").await;
            assert!(
                !dataset
                    .load_indices()
                    .await
                    .unwrap()
                    .iter()
                    .any(|idx| idx.uuid == legacy.uuid),
                "excluded: this build cannot translate a legacy-format segment"
            );
            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["vector"], Some("vector_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "nothing committed");
            assert_eq!(stored_index(&dataset, "vector_idx").await.uuid, legacy.uuid);
        }

        /// A merged segment commits its live coverage and its pages hold the
        /// addresses the translating loader produced. Remapping it across
        /// a later rewrite must admit those intermediate addresses into the
        /// hops: stable partition, index merge with new data, compaction of
        /// the partition's destinations, remap. The remapped file holds the
        /// merged rows at the compaction's destination and every query
        /// equals the scan.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn remap_admits_a_merged_segment_translated_pages() {
            use lance_index::optimize::OptimizeOptions;
            let mut dataset = keyed_dataset(2).await; // i_idx over {0,1}
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let mut dataset = append_two_fragments(dataset).await;
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
            let merged = stored_index(&dataset, "i_idx").await;
            let appended: Vec<u32> = dataset
                .fragments()
                .iter()
                .map(|f| f.id as u32)
                .filter(|id| *id > 11)
                .collect();
            assert_eq!(appended.len(), 2);
            assert_eq!(
                merged.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([10u32, 11].into_iter().chain(appended.iter().copied())),
                "the merge commits its live coverage"
            );
            assert_eq!(
                segment_fragments_for(&dataset, 3).await,
                vec![11],
                "and its pages hold translated addresses"
            );

            let mut dataset = commit_ordered_compaction(dataset, &[10, 11], 20).await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, merged.uuid);
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([20u32].into_iter().chain(appended.iter().copied()))
            );
            let expected: Vec<i32> = (0..16).collect();
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 3")).await, vec![3]);
            assert_eq!(
                sorted_values(&dataset, Some("i < 8")).await,
                (0..8).collect::<Vec<_>>()
            );
            assert_eq!(sorted_values(&dataset, Some("i = 9")).await, vec![9]);
            let plan = dataset
                .scan()
                .filter("i = 3")
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 3")).await, vec![3]);
            assert_eq!(segment_fragments_for(&dataset, 3).await, vec![20]);
            assert_eq!(segment_fragments_for(&dataset, 0).await, vec![20]);
        }

        /// Live addresses left by a withdrawal: a segment restamped by an
        /// earlier remap holds live addresses; an in-place rewrite of one of
        /// its fragments withdraws that fragment from the bitmap. The next
        /// remap (a compaction of the other fragment) drops the withdrawn
        /// fragment's addresses, live but no longer admitted, and claims
        /// only the compaction's destination.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn remap_drops_live_addresses_withdrawn_by_a_rewrite() {
            let mut dataset = keyed_dataset(2).await; // i_idx over {0,1}
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let restamped = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                restamped.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([10u32, 11])
            );
            let dataset = commit_ordered_compaction(dataset, &[11], 20).await;
            // i = 0 (w = 0) lives in F10 (the even rows).
            let mut dataset = rewrite_in_place(dataset, 0, 100).await;
            let withdrawn = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                withdrawn.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([11u32])
            );
            let expected: Vec<i32> = (1..8).chain([100]).collect();
            assert_eq!(sorted_values(&dataset, None).await, expected);

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, withdrawn.uuid);
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([20u32])
            );
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 100")).await, vec![100]);
            assert_eq!(
                sorted_values(&dataset, Some("i = 0")).await,
                Vec::<i32>::new()
            );
            assert_eq!(sorted_values(&dataset, Some("i = 1")).await, vec![1]);
            let plan = dataset
                .scan()
                .filter("i = 1")
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(sorted_values(&dataset, None).await, expected);
            assert_eq!(sorted_values(&dataset, Some("i = 100")).await, vec![100]);
            assert_eq!(sorted_values(&dataset, Some("i = 1")).await, vec![1]);
            // Read as they are: the withdrawn fragment's live addresses are
            // gone from the files, the compaction's rows were translated.
            assert_eq!(segment_fragments_for(&dataset, 0).await, Vec::<u32>::new());
            assert_eq!(segment_fragments_for(&dataset, 1).await, vec![20]);
        }

        /// A partial direct takeover must not let the remap publish more
        /// coverage than the remapped file contains. Bitmap-family indexes
        /// stream through the reader's loading path, which cedes rows whose
        /// translated destination a sibling covers directly -- so the swapped
        /// bitmap must claim only what the reader attributes to the segment,
        /// else pruning later removes the sibling that actually holds those
        /// rows and queries silently lose them.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn partial_direct_takeover_preserves_ceded_rows() {
            use crate::utils::test::DatagenExt;
            use lance_index::scalar::BuiltinIndexType;

            // Four indexed fragments so the deferred compaction forms two
            // ordered groups ({0,1} -> C and {2,3} -> D) both consumed from
            // the segment's coverage.
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_ram_dataset(
                    crate::utils::test::FragmentCount::from(4),
                    crate::utils::test::FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Bitmap,
                    Some("i_idx".into()),
                    &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                    false,
                )
                .await
                .unwrap();
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(16, 1))
                .into_batch_rows(lance_datagen::RowCount::from(8))
                .unwrap();
            let dataset = InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 4,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            let mut dataset = dataset;
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[4, 5], 10).await;
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            let ledger = decode_frag_reuse_ledger(&dataset, &entry).await.unwrap();
            let ceded = ledger.transitions()[ledger.consumer(0).expect("fragment 0 compacted")]
                .destinations()[0]
                .id as u32;
            let kept = ledger.transitions()[ledger.consumer(2).expect("fragment 2 compacted")]
                .destinations()[0]
                .id as u32;
            assert_ne!(ceded, kept, "the test needs two separate destinations");

            // A sibling takes over the first destination directly.
            let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
            let mut sibling = crate::index::CreateIndexBuilder::new(
                &mut dataset,
                &["i"],
                IndexType::Bitmap,
                &params,
            )
            .name("i_idx_delta".into())
            .execute_uncommitted()
            .await
            .unwrap();
            sibling.name = "i_idx".into();
            sibling.fragment_bitmap = Some([ceded].into_iter().collect());
            let sibling_uuid = sibling.uuid;
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![sibling],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            // The remapped segment claims only the destination it still
            // serves; the ceded one belongs to the sibling.
            let remapped: Vec<IndexMetadata> = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == "i_idx" && idx.uuid != sibling_uuid)
            .collect();
            assert_eq!(remapped.len(), 1);
            assert_eq!(
                remapped[0].fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([kept]),
                "the swapped bitmap must not claim the ceded destination"
            );

            // Segment pruning must therefore keep the sibling, and every row
            // of the ceded destination stays reachable.
            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
                .await
                .unwrap();
            let segments = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == "i_idx")
            .count();
            assert_eq!(segments, 2, "the ceded destination's owner must survive");
            assert_eq!(
                sorted_values(&dataset, Some("i < 8")).await,
                (0..8).collect::<Vec<_>>(),
                "the ceded destination's rows must all be answered"
            );
            assert_eq!(
                sorted_values(&dataset, None).await,
                (0..24).collect::<Vec<_>>()
            );
        }

        /// A straddle-only remap keeps the original files; for a segment
        /// inherited through a shallow clone those files live in the source
        /// base, so the committed metadata must carry the storage base along.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn keep_arm_preserves_clone_storage_base() {
            use arrow_array::RecordBatchIterator;
            use lance_core::utils::tempfile::TempStrDir;

            let dir = TempStrDir::default();
            let source_uri = format!("{}/source", dir.as_str());
            let clone_uri = format!("{}/clone", dir.as_str());

            // Source: fragments {0,1} of 4 rows, fragment {2} of 8 rows (at
            // the compaction target, so it stays untouched), indexed by
            // i_idx.
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_batch_rows(lance_datagen::RowCount::from(8))
                .unwrap();
            let schema = batch.schema();
            let source = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                &source_uri,
                Some(crate::dataset::WriteParams {
                    max_rows_per_file: 4,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(8, 1))
                .into_batch_rows(lance_datagen::RowCount::from(8))
                .unwrap();
            let mut source = InsertBuilder::new(Arc::new(source.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 8,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            source
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();

            let dataset = source
                .shallow_clone(&clone_uri, source.manifest.version, None)
                .await
                .unwrap();
            let inherited = stored_index(&dataset, "i_idx").await;
            assert!(
                inherited.base_id.is_some(),
                "precondition: the cloned segment's files live in the source base"
            );

            // Tag the clone through fragments the index does not cover.
            let batch = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step_custom::<Int32Type>(16, 1))
                .into_batch_rows(lance_datagen::RowCount::from(8))
                .unwrap();
            let dataset = InsertBuilder::new(Arc::new(dataset))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 4,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap();
            let mut dataset = dataset;
            reserve_fragments(&mut dataset, 40).await;
            let appended: Vec<u64> = dataset
                .fragments()
                .iter()
                .map(|f| f.id)
                .filter(|id| *id > 2)
                .collect();
            let mut dataset = commit_stable_partition(dataset, &appended, 10).await;
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            // The compaction consumed {0,1}; narrow the inherited segment so
            // the remap straddles that group while keeping live coverage of
            // the untouched fragment {2}.
            narrow_index_bitmap(&mut dataset, "i_idx", &[0, 2]).await;

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                after.uuid, inherited.uuid,
                "straddle-only remap keeps the files"
            );
            assert_eq!(
                after.base_id, inherited.base_id,
                "the storage base must travel with the reused files"
            );
            assert_eq!(
                after.fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([2u32])
            );

            // The surviving coverage is served by opening the files from the
            // source base.
            assert_eq!(
                sorted_values(&dataset, Some("i = 9")).await,
                vec![9],
                "queries must still open the inherited files from the source base"
            );
            assert_eq!(
                sorted_values(&dataset, None).await,
                (0..24).collect::<Vec<_>>()
            );
        }

        #[derive(Debug, Clone, Copy)]
        enum RemapPath {
            Untagged,
            Tagged,
        }

        /// `remap_index` publishes nothing for a covered index, so only the
        /// tagged path has a carried column to check.
        #[rstest::rstest]
        #[case::untagged_keyed(RemapPath::Untagged, &["i"], "i", true)]
        #[case::untagged_unrelated(RemapPath::Untagged, &["i"], "v", false)]
        #[case::tagged_keyed(RemapPath::Tagged, &["i"], "i", true)]
        #[case::tagged_carried(RemapPath::Tagged, &["i", "w"], "w", true)]
        #[case::tagged_unrelated(RemapPath::Tagged, &["i", "w"], "v", false)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn remap_drops_fragments_a_newer_overlay_made_stale(
            #[case] path: RemapPath,
            #[case] fields: &[&str],
            #[case] overlaid: &str,
            #[case] stale: bool,
        ) {
            let columns = |start: i32| {
                lance_datagen::gen_batch()
                    .col(
                        "i",
                        lance_datagen::array::step_custom::<Int32Type>(start, 1),
                    )
                    .col(
                        "w",
                        lance_datagen::array::step_custom::<Int32Type>(start, 1),
                    )
                    .col(
                        "v",
                        lance_datagen::array::step_custom::<Int32Type>(start, 1),
                    )
                    .into_batch_rows(lance_datagen::RowCount::from(8))
                    .unwrap()
            };
            let append = |dataset: Dataset, start: i32, max_rows_per_file: usize| async move {
                InsertBuilder::new(Arc::new(dataset))
                    .with_params(&WriteParams {
                        mode: WriteMode::Append,
                        max_rows_per_file,
                        ..Default::default()
                    })
                    .execute(vec![columns(start)])
                    .await
                    .unwrap()
            };
            // The compaction consumes {0,1}; {2} is at the target size and
            // takes the overlay.
            let dataset = InsertBuilder::new("memory://")
                .with_params(&WriteParams {
                    max_rows_per_file: 4,
                    ..Default::default()
                })
                .execute(vec![columns(0)])
                .await
                .unwrap();
            let mut dataset = append(dataset, 8, 8).await;
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let overlaid_id = dataset.schema().field_id(overlaid).unwrap();
            let batch = arrow_array::RecordBatch::try_from_iter_with_nullable([
                (
                    lance_core::ROW_ADDR,
                    Arc::new(UInt64Array::from(vec![u64::from(
                        RowAddress::new_from_parts(2, 0),
                    )])) as ArrayRef,
                    true,
                ),
                (
                    overlaid,
                    Arc::new(Int32Array::from(vec![-1])) as ArrayRef,
                    true,
                ),
            ])
            .unwrap();
            let mut writer = dataset
                .get_fragment(2)
                .unwrap()
                .write_overlay(&dataset.schema().project_by_ids(&[overlaid_id], true))
                .await
                .unwrap();
            writer.write_batch(&batch).await.unwrap();
            let group = writer.finish().await.unwrap().unwrap();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::DataOverlay {
                            groups: vec![group],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            if let RemapPath::Tagged = path {
                let mut appended = append(dataset, 16, 4).await;
                reserve_fragments(&mut appended, 40).await;
                dataset = commit_stable_partition(appended, &[3, 4], 10).await;
            }
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 8,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            if let RemapPath::Tagged = path {
                let original = stored_index(&dataset, "i_idx").await;
                let field_ids: Vec<FieldId> = fields
                    .iter()
                    .map(|name| dataset.schema().field_id(name).unwrap())
                    .collect();
                // Straddling the compacted {0,1} while keeping {2} moves no
                // address, so the remap keeps the files of a covered index.
                let segment = IndexMetadata {
                    fields: field_ids.clone(),
                    covering_fields: field_ids[1..].to_vec(),
                    fragment_bitmap: Some(RoaringBitmap::from_iter([0u32, 2])),
                    ..original.clone()
                };
                dataset
                    .apply_commit(
                        Transaction::new(
                            dataset.manifest.version,
                            Operation::CreateIndex {
                                new_indices: vec![segment],
                                removed_indices: vec![original],
                            },
                            None,
                        ),
                        &Default::default(),
                        &Default::default(),
                    )
                    .await
                    .unwrap();
            }

            let index_id = stored_index(&dataset, "i_idx").await.uuid;
            let version = dataset.manifest.version;
            match path {
                RemapPath::Untagged => remap_index(&mut dataset, &index_id).await.unwrap(),
                RemapPath::Tagged => remap_index_tagged(&mut dataset, &index_id).await.unwrap(),
            }
            assert!(
                dataset.manifest.version > version,
                "{path:?}: the remap commits"
            );
            let coverage = stored_index(&dataset, "i_idx")
                .await
                .fragment_bitmap
                .unwrap();
            assert_eq!(
                coverage.contains(2),
                !stale,
                "{path:?}, fields {fields:?}: an overlay on {overlaid} left coverage {coverage:?}"
            );
        }

        // ------------------------------------------------------------------
        // A v0 deferred remap carried into a tagged history.
        //
        // Under v0 a deferred compaction leaves the segment's file holding
        // the SOURCE addresses while its stored bitmap is swapped to the
        // DESTINATION; the tagged planner must remap such a segment from the
        // fragments its file really addresses. `remap_column_index` visits
        // every stored segment of the name in manifest order, so tests with
        // several segments pin the order and check each segment's outcome.
        // ------------------------------------------------------------------

        async fn fresh(uri: &str) -> Dataset {
            use crate::dataset::builder::DatasetBuilder;
            use crate::session::Session;
            DatasetBuilder::from_uri(uri)
                .with_session(Arc::new(Session::default()))
                .load()
                .await
                .unwrap()
        }

        /// Append `values` as one new fragment of the single-column table.
        async fn append_values(dataset: &Dataset, values: std::ops::Range<i32>) -> Dataset {
            let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
            let batch = arrow_array::RecordBatch::try_new(
                schema,
                vec![Arc::new(arrow_array::Int32Array::from_iter_values(values))],
            )
            .unwrap();
            InsertBuilder::new(Arc::new(dataset.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap()
        }

        /// A v0 table: `i_idx` over fragments {0,1} (i 0..8, four rows
        /// each) and the pair {2,3} (i 100..104, two rows each), then a v0
        /// compaction of the pair into one destination at target 4. Stops
        /// there: with `defer` the segment keeps the pair's addresses in its
        /// file while its stored bitmap is swapped to the destination; without
        /// it the segment is remapped eagerly under v0.
        async fn v0_compacted_fixture(uri: &str, defer: bool) -> Dataset {
            v0_compacted_fixture_with_index(uri, defer, IndexType::Scalar).await
        }

        async fn v0_compacted_fixture_with_index(
            uri: &str,
            defer: bool,
            index_type: IndexType,
        ) -> Dataset {
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
            let dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(4))
                .await
                .unwrap();
            let dataset = append_values(&dataset, 100..102).await;
            let mut dataset = append_values(&dataset, 102..104).await;
            dataset
                .create_index(
                    &["i"],
                    index_type,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: defer,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            dataset
        }

        async fn commit_fragment_segment(
            dataset: &mut Dataset,
            index_type: IndexType,
            fragments: Vec<u32>,
        ) {
            let segment = dataset
                .create_index_builder(&["i"], index_type, &ScalarIndexParams::default())
                .name("i_idx".into())
                .replace(true)
                .fragments(fragments)
                .execute_uncommitted()
                .await
                .unwrap();
            dataset
                .commit_existing_index_segments("i_idx", "i", vec![segment])
                .await
                .unwrap();
        }

        #[rstest::rstest]
        #[case::zonemap(IndexType::ZoneMap)]
        #[case::bloom_filter(IndexType::BloomFilter)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn zone_repair_eager_compaction_keeps_untouched_coverage(
            #[case] index_type: IndexType,
        ) {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let mut dataset =
                Box::pin(v0_compacted_fixture_with_index(uri, false, index_type)).await;
            assert!(legacy_versions(&dataset).await.is_empty());
            let before = stored_index(&dataset, "i_idx").await;
            let unchanged = RoaringBitmap::from_iter([0, 1]);
            let rewritten = dataset.fragment_bitmap().as_ref() - &unchanged;
            assert_eq!(rewritten.len(), 1);
            assert_eq!(
                before.fragment_bitmap.as_ref().unwrap() & dataset.fragment_bitmap().as_ref(),
                unchanged,
            );
            Box::pin(dataset.optimize_indices(&lance_index::optimize::OptimizeOptions::append()))
                .await
                .unwrap();
            let after = segments_named(&dataset, "i_idx").await;
            assert!(after.iter().any(|segment| segment.uuid == before.uuid));
            assert!(after.iter().any(|segment| segment.uuid != before.uuid
                && segment.fragment_bitmap.as_ref() == Some(&rewritten)));
            assert_index_matches_scan(&fresh(uri).await, (0..8).chain(100..104)).await;
        }

        #[rstest::rstest]
        #[case::zonemap(IndexType::ZoneMap)]
        #[case::bloom_filter(IndexType::BloomFilter)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn zone_repair_reuses_unaffected_data_after_lifting_v0(
            #[case] index_type: IndexType,
            #[values(false, true)] advanced_bitmap: bool,
            #[values(false, true)] direct_destination: bool,
        ) {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let dataset = Box::pin(v0_compacted_fixture_with_index(uri, true, index_type)).await;
            let legacy = legacy_versions(&dataset).await;
            let destination = v0_destination(&legacy[0]);
            let (mut dataset, _) = Box::pin(upgrade_via_unindexed_partition(dataset)).await;
            let original = stored_index(&dataset, "i_idx").await;
            if direct_destination {
                commit_fragment_segment(&mut dataset, index_type, vec![destination]).await;
            }
            if advanced_bitmap {
                let mut indices = dataset
                    .table_view()
                    .to_table()
                    .load_index_metadata()
                    .await
                    .unwrap()
                    .as_ref()
                    .clone();
                let source = indices
                    .iter_mut()
                    .find(|idx| idx.uuid == original.uuid)
                    .unwrap();
                source.fragment_bitmap = Some([0, 1, destination].into_iter().collect());
                source.dataset_version = legacy[0].dataset_version;
                crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices)
                    .await;
            }
            let before = segments_named(&dataset, "i_idx").await;
            let untouched_files: Vec<_> = dataset
                .fragments()
                .iter()
                .filter(|fragment| matches!(fragment.id, 0 | 1))
                .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
                .collect();
            assert_eq!(untouched_files.len(), 2);
            dataset.table_state.storage.io_stats_incremental();
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let repair_io = dataset.table_state.storage.io_stats_incremental();
            for request in repair_io.requests {
                assert!(
                    untouched_files
                        .iter()
                        .all(|file| !request.path.as_ref().ends_with(file)),
                    "repair reread untouched file {}",
                    request.path
                );
            }
            let after = segments_named(&dataset, "i_idx").await;
            assert!(!after.iter().any(|segment| segment.uuid == original.uuid));
            assert_eq!(after.len(), before.len());
            assert!(
                before
                    .iter()
                    .filter(|segment| segment.uuid != original.uuid)
                    .all(|sibling| after.iter().any(|segment| segment.uuid == sibling.uuid))
            );
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(legacy_versions(&dataset).await.is_empty());
            assert_index_matches_scan(&fresh(uri).await, (0..8).chain(100..104)).await;
        }

        #[rstest::rstest]
        #[case::zonemap(IndexType::ZoneMap)]
        #[case::bloom_filter(IndexType::BloomFilter)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn zone_repair_settles_a_partition_one_destination_at_a_time(
            #[case] index_type: IndexType,
            #[values(false, true)] newer_sibling: bool,
        ) {
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(uri, FragmentCount::from(4), FragmentRowCount::from(4))
                .await
                .unwrap();
            for fragments in [vec![0, 2], vec![1, 3]] {
                commit_fragment_segment(&mut dataset, index_type, fragments).await;
            }
            let originals = segments_named(&dataset, "i_idx").await;
            assert_eq!(originals.len(), 2);
            reserve_fragments(&mut dataset, 20).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            if newer_sibling {
                let mut indices = crate::index::loading::load_all_indices(&dataset)
                    .await
                    .unwrap()
                    .as_ref()
                    .clone();
                let sibling = indices
                    .iter_mut()
                    .find(|index| index.uuid == originals[1].uuid)
                    .unwrap();
                sibling.index_version = i32::MAX;
                let sibling_id = sibling.uuid.to_string();
                reader_tests::persist_fixture(&mut dataset, indices).await;
                let before = dataset.version_id();
                dataset.table_state.storage.io_stats_incremental();
                remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                    .await
                    .unwrap();
                let reads = dataset.table_state.storage.io_stats_incremental();
                assert!(
                    reads
                        .requests
                        .iter()
                        .all(|r| !r.path.as_ref().contains(&sibling_id))
                );
                assert_eq!(dataset.version_id(), before);
                return;
            }
            let first_rows = dataset
                .get_fragment(10)
                .unwrap()
                .metadata()
                .physical_rows
                .unwrap();
            Box::pin(super::super::zone_repair::repair_tagged_destinations(
                &mut dataset,
                "i_idx",
                first_rows as u64,
            ))
            .await
            .unwrap();
            let first = segments_named(&dataset, "i_idx").await;
            let direct = first
                .iter()
                .find(|segment| originals.iter().all(|old| segment.uuid != old.uuid))
                .unwrap();
            assert_eq!(direct.fragment_bitmap, Some(RoaringBitmap::from_iter([10])));
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_some()
            );
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                dataset
                    .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap()
                    .is_none()
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert!(
                originals
                    .iter()
                    .all(|old| after.iter().any(|new| new.uuid == old.uuid))
            );
            assert_index_matches_scan(&fresh(uri).await, 0..16).await;
        }

        /// The lifted v0 versions the reuse entry still carries (none once
        /// the entry is gone).
        async fn legacy_versions(
            dataset: &Dataset,
        ) -> Vec<lance_table::format::pb::fragment_reuse_index_details::Version> {
            let Some(entry) = read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME) else {
                return vec![];
            };
            crate::index::frag_reuse::load_frag_reuse_records(dataset, &entry)
                .await
                .unwrap()
                .legacy_versions
        }

        /// The one destination of a single-group v0 version.
        fn v0_destination(
            version: &lance_table::format::pb::fragment_reuse_index_details::Version,
        ) -> u32 {
            assert_eq!(version.groups.len(), 1);
            assert_eq!(version.groups[0].new_fragments.len(), 1);
            version.groups[0].new_fragments[0].id as u32
        }

        /// The bitmap of `name` as `load_all_indices` serves it: on a v0
        /// table the bitmap a deferred compaction swapped in memory.
        async fn loaded_bitmap(dataset: &Dataset, name: &str) -> RoaringBitmap {
            crate::index::loading::load_all_indices(dataset)
                .await
                .unwrap()
                .iter()
                .find(|idx| idx.name == name)
                .unwrap()
                .fragment_bitmap
                .clone()
                .unwrap()
        }

        /// Every stored segment of `name`, in manifest order.
        async fn segments_named(dataset: &Dataset, name: &str) -> Vec<IndexMetadata> {
            read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap()
            .into_iter()
            .filter(|idx| idx.name == name)
            .collect()
        }

        /// The fragments a scalar segment's FILE addresses for `i = value`,
        /// read straight from the index store with no reuse-index
        /// translation and no bitmap filter: what the bytes on disk hold.
        async fn raw_file_fragments_for(
            dataset: &Dataset,
            segment: &IndexMetadata,
            value: i32,
        ) -> Vec<u32> {
            use crate::dataset::index::LanceIndexStoreExt;
            use lance_core::cache::LanceCache;
            use lance_index::metrics::NoOpMetricsCollector;
            use lance_index::scalar::btree::BTreeIndexPlugin;
            use lance_index::scalar::lance_format::LanceIndexStore;
            use lance_index::scalar::registry::ScalarIndexPlugin;
            use lance_index::scalar::{SargableQuery, SearchResult};
            let store = LanceIndexStore::from_dataset_for_existing(dataset, segment)
                .await
                .unwrap();
            let index = BTreeIndexPlugin
                .load_index(
                    Arc::new(store),
                    &prost_types::Any::default(),
                    segment.index_version as u32,
                    None,
                    &LanceCache::no_cache(),
                )
                .await
                .unwrap();
            let SearchResult::Exact(rows) = index
                .search(
                    &SargableQuery::Equals(datafusion::scalar::ScalarValue::Int32(Some(value))),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected an exact scalar search result");
            };
            let mut fragments: Vec<u32> = rows
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
                .collect();
            fragments.sort_unstable();
            fragments.dedup();
            fragments
        }

        /// Sorted `i` for `predicate`, with the scalar index enabled or not.
        async fn values_with(dataset: &Dataset, predicate: &str, use_index: bool) -> Vec<i32> {
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap();
            scan.use_scalar_index(use_index);
            let batch = scan.try_into_batch().await.unwrap();
            let mut values: Vec<i32> = batch["i"]
                .as_primitive::<Int32Type>()
                .iter()
                .map(|value| value.unwrap())
                .collect();
            values.sort_unstable();
            values
        }

        /// Every `value` answered through the index equals the plain scan,
        /// by identity and multiplicity, and the index is what answers.
        async fn assert_index_matches_scan(dataset: &Dataset, values: impl Iterator<Item = i32>) {
            let mut scan = dataset.scan();
            scan.filter("i = 0").unwrap();
            assert!(
                scan.explain_plan(true)
                    .await
                    .unwrap()
                    .contains("ScalarIndexQuery"),
                "the scalar index must answer the predicate"
            );
            for value in values {
                let predicate = format!("i = {value}");
                assert_eq!(
                    values_with(dataset, &predicate, true).await,
                    values_with(dataset, &predicate, false).await,
                    "indexed result for {predicate}"
                );
            }
        }

        /// Upgrade a v0 table to a tagged history without touching the
        /// indexed lineage: append two unindexed fragments and stable-partition
        /// them. Returns the table and the partition's source ids.
        async fn upgrade_via_unindexed_partition(dataset: Dataset) -> (Dataset, [u64; 2]) {
            let dataset = append_values(&dataset, 500..504).await;
            let mut dataset = append_values(&dataset, 504..508).await;
            let fragments = dataset.fragments();
            let pair = [
                fragments[fragments.len() - 2].id,
                fragments[fragments.len() - 1].id,
            ];
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &pair, 10).await;
            assert_ne!(
                stored_index(&dataset, FRAG_REUSE_INDEX_NAME)
                    .await
                    .index_version,
                0
            );
            (dataset, pair)
        }

        /// The upgraded T1 table: the v0 destination, the legacy stamp and
        /// the segment as stored before any tagged remap.
        async fn upgraded_deferred_table(uri: &str) -> (Dataset, u32, u64, IndexMetadata) {
            // Boxed for CI clippy `large_futures`: the fixture future grew past 16 KiB.
            let dataset = Box::pin(v0_compacted_fixture(uri, true)).await;
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            assert_eq!(entry.index_version, 0);
            let legacy = legacy_versions(&dataset).await;
            assert_eq!(legacy.len(), 1);
            let destination = v0_destination(&legacy[0]);
            let stamp = legacy[0].dataset_version;
            let segment = stored_index(&dataset, "i_idx").await;
            // The v0 listing projects fragments through FRI. The manifest
            // and physical index keep the source fragments.
            assert_eq!(
                segment.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 2, 3])
            );
            assert_eq!(
                loaded_bitmap(&dataset, "i_idx").await,
                RoaringBitmap::from_iter([0, 1, destination])
            );
            // The segment predates the compaction's stamp.
            assert_eq!(
                raw_file_fragments_for(&dataset, &segment, 100).await,
                vec![2]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &segment, 103).await,
                vec![3]
            );
            assert!(segment.dataset_version < stamp);

            // The upgrade preserves the sources alongside the legacy mapping.
            let (dataset, _) = Box::pin(upgrade_via_unindexed_partition(dataset)).await;
            let segment = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                segment.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 2, 3])
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &segment, 100).await,
                vec![2]
            );
            assert!(segment.dataset_version < stamp);
            (dataset, destination, stamp, segment)
        }

        /// T1 (control, the liveness half): after the upgrade the tagged
        /// remap moves the deferred segment's file onto the v0 destination
        /// and advances its stamp, after which cleanup retires the legacy
        /// version. Without the fix the remap is an Identity no-op (the
        /// version does not advance) and the file keeps the source addresses.
        /// The legacy watermark is the version immediately before the v0
        /// compaction committed (#9620), so a segment built at exactly that
        /// version still holds source addresses behind its swapped bitmap.
        /// The boundary is inclusive: the remap recovers its provenance and a
        /// later partition of the destination keeps every row indexed.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn legacy_watermark_equality_preserves_indexed_rows() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, destination, stamp, before) =
                Box::pin(upgraded_deferred_table(uri)).await;

            // Model the watermark boundary: the old file still holds source
            // addresses and its build version equals the rewrite's preceding
            // version. Metadata only; the file is untouched.
            // Older writers persisted the projection. Install that legacy
            // form directly so the fixture does not depend on republishing it.
            let mut indices = dataset
                .table_view()
                .to_table()
                .load_index_metadata()
                .await
                .unwrap()
                .as_ref()
                .clone();
            let boundary = indices
                .iter_mut()
                .find(|entry| entry.uuid == before.uuid)
                .unwrap();
            boundary.dataset_version = stamp;
            boundary.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, destination]));
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
            assert_eq!(stored_index(&dataset, "i_idx").await.dataset_version, stamp);
            assert_eq!(
                raw_file_fragments_for(&dataset, &stored_index(&dataset, "i_idx").await, 100).await,
                vec![2]
            );
            let mut dataset = commit_stable_partition(dataset, &[destination as u64], 20).await;
            assert_index_matches_scan(&dataset, (0..8).chain(100..104)).await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_index_matches_scan(&fresh(uri).await, (0..8).chain(100..104)).await;
        }

        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn v0_deferred_segment_is_remapped_to_its_destinations_after_upgrade() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, destination, stamp, before) =
                Box::pin(upgraded_deferred_table(uri)).await;

            let version_before = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(
                dataset.manifest.version,
                version_before + 1,
                "the deferred segment must be remapped, not skipped as caught up"
            );
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert!(after.dataset_version > before.dataset_version);
            assert!(after.dataset_version >= stamp);
            assert_eq!(
                after.fragment_bitmap,
                Some(RoaringBitmap::from_iter([0, 1, destination]))
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &after, 100).await,
                vec![destination]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &after, 103).await,
                vec![destination]
            );
            assert_eq!(raw_file_fragments_for(&dataset, &after, 5).await, vec![1]);

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(legacy_versions(&dataset).await.is_empty());

            let reopened = fresh(uri).await;
            assert_index_matches_scan(&reopened, (0..8).chain(100..104)).await;
        }

        /// T2 (the reported row loss): a later stable partition consumes the
        /// v0 destination. The deferred segment's file still holds the source
        /// addresses; the remap must carry them through the compaction hop
        /// into the partition. Without the fix the plan admits only the
        /// destination, every source address is dropped at the entry gate,
        /// and i = 100..104 vanish from the indexed result while the scan
        /// still returns them. A newer segment over an appended fragment is
        /// left untouched throughout.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn v0_deferred_segment_survives_a_later_stable_partition_of_its_destination() {
            use lance_index::optimize::OptimizeOptions;
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (dataset, destination, stamp, old) = Box::pin(upgraded_deferred_table(uri)).await;

            // A second segment over an appended fragment (and the upgrade
            // partition's destinations, unindexed until now).
            let mut dataset = append_values(&dataset, 300..304).await;
            let appended = dataset.fragments().last().unwrap().id as u32;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let segments = segments_named(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2);
            assert_eq!(
                segments[0].uuid, old.uuid,
                "the old segment is stored first, the delta after it"
            );
            // The delta covers everything unindexed: the appended fragment
            // and the upgrade partition's destinations.
            let new = segments[1].clone();
            assert_eq!(
                new.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([10, 11, appended])
            );

            // The v0 destination is partitioned: {D} -> {20, 21} by parity.
            let mut dataset = commit_stable_partition(dataset, &[destination as u64], 20).await;

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let segments = segments_named(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2);
            let old_after = segments
                .iter()
                .find(|segment| segment.uuid != new.uuid)
                .unwrap()
                .clone();
            let new_after = segments
                .iter()
                .find(|segment| segment.uuid == new.uuid)
                .unwrap();
            assert_eq!(new_after.fragment_bitmap, new.fragment_bitmap);
            assert_eq!(new_after.dataset_version, new.dataset_version);
            assert_ne!(old_after.uuid, old.uuid);
            assert!(old_after.dataset_version >= stamp);
            assert_eq!(
                old_after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 20, 21])
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &old_after, 100).await,
                vec![20]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &old_after, 101).await,
                vec![21]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &old_after, 5).await,
                vec![1]
            );

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(legacy_versions(&dataset).await.is_empty());

            let reopened = fresh(uri).await;
            assert_index_matches_scan(
                &reopened,
                (0..8).chain(100..104).chain(300..304).chain(500..508),
            )
            .await;
        }

        /// T5: two deferred v0 rounds before the upgrade (the second bins
        /// the first destination with the other indexed fragments), then a
        /// partition of the final destination. The remap follows both legacy
        /// mappings and both versions retire.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn two_v0_deferred_rounds_are_unwound_before_a_later_partition() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            // Boxed for CI clippy `large_futures`: the fixture future grew past 16 KiB.
            let mut dataset = Box::pin(v0_compacted_fixture(uri, true)).await;
            let first = v0_destination(&legacy_versions(&dataset).await[0]);
            // Round two: {0, 1, first} -> one fragment of 12 rows.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 12,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let legacy = legacy_versions(&dataset).await;
            assert_eq!(legacy.len(), 2);
            let second = v0_destination(&legacy[1]);
            assert_eq!(
                legacy[1].groups[0]
                    .old_fragments
                    .iter()
                    .map(|digest| digest.id as u32)
                    .collect::<Vec<_>>(),
                vec![0, 1, first]
            );
            let (dataset, _) = Box::pin(upgrade_via_unindexed_partition(dataset)).await;
            let before = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                before.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 2, 3])
            );
            assert!(before.dataset_version < legacy[0].dataset_version);
            // The file still holds the original addresses of both rounds.
            assert_eq!(
                raw_file_fragments_for(&dataset, &before, 100).await,
                vec![2]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &before, 103).await,
                vec![3]
            );
            assert_eq!(raw_file_fragments_for(&dataset, &before, 5).await, vec![1]);

            let mut dataset = commit_stable_partition(dataset, &[second as u64], 20).await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "i_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert!(after.dataset_version >= legacy[1].dataset_version);
            assert_eq!(
                after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([20, 21])
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &after, 100).await,
                vec![20]
            );
            assert_eq!(raw_file_fragments_for(&dataset, &after, 5).await, vec![21]);

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(legacy_versions(&dataset).await.is_empty());

            let reopened = fresh(uri).await;
            assert_index_matches_scan(&reopened, (0..8).chain(100..104)).await;
        }

        /// T6: a segment stamped at or after the lifted version is left
        /// alone: remapping again after T1's remap commits nothing, and a
        /// segment remapped eagerly under v0 before the upgrade is an
        /// Identity for the tagged remap.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn caught_up_segments_are_left_alone_by_the_remap() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, _, _, _) = Box::pin(upgraded_deferred_table(uri)).await;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            let remapped = stored_index(&dataset, "i_idx").await;
            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "no second remap");
            let again = stored_index(&dataset, "i_idx").await;
            assert_eq!(again.uuid, remapped.uuid);
            assert_eq!(again.dataset_version, remapped.dataset_version);
            assert_eq!(again.fragment_bitmap, remapped.fragment_bitmap);

            // Eagerly remapped under v0: the file already holds the
            // destination, the bitmap is the truth.
            let eager_dir = tempfile::tempdir().unwrap();
            let eager_uri = eager_dir.path().to_str().unwrap();
            // Boxed for CI clippy `large_futures`: the fixture future grew past 16 KiB.
            let dataset = Box::pin(v0_compacted_fixture(eager_uri, false)).await;
            let destination = dataset.fragments().last().unwrap().id as u32;
            let before = stored_index(&dataset, "i_idx").await;
            assert_eq!(
                before.fragment_bitmap,
                Some(RoaringBitmap::from_iter([0, 1, destination]))
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &before, 100).await,
                vec![destination]
            );
            let (mut dataset, _) = Box::pin(upgrade_via_unindexed_partition(dataset)).await;
            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "identity remap");
            let after = stored_index(&dataset, "i_idx").await;
            assert_eq!(after.uuid, before.uuid);
            assert_eq!(after.dataset_version, before.dataset_version);
            assert_eq!(after.fragment_bitmap, before.fragment_bitmap);
            let reopened = fresh(eager_uri).await;
            assert_index_matches_scan(&reopened, (0..8).chain(100..104)).await;
        }

        // ---- the vector twin ----

        const VEC_DIM: u32 = 8;

        /// Append `rows` vectors keyed `i = start..` as one fragment, seeded
        /// so the batch differs from every other generated one.
        async fn append_vectors(dataset: &Dataset, start: i32, rows: u32, seed: u64) -> Dataset {
            use arrow_array::types::Float32Type;
            use lance_datagen::{Dimension, RowCount, Seed};
            let batch = lance_datagen::gen_batch()
                .with_seed(Seed(seed))
                .col(
                    "i",
                    lance_datagen::array::step_custom::<Int32Type>(start, 1),
                )
                .col(
                    "vec",
                    lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(VEC_DIM)),
                )
                .into_batch_rows(RowCount::from(rows as u64))
                .unwrap();
            InsertBuilder::new(Arc::new(dataset.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                })
                .execute(vec![batch])
                .await
                .unwrap()
        }

        /// The stored vector of the row keyed `i = key`.
        async fn vector_of(dataset: &Dataset, key: i32) -> Vec<f32> {
            use arrow_array::types::Float32Type;
            let mut scan = dataset.scan();
            scan.filter(&format!("i = {key}")).unwrap();
            scan.project(&["vec"]).unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), 1);
            let vecs = batch["vec"].as_fixed_size_list();
            vecs.value(0)
                .as_primitive::<Float32Type>()
                .values()
                .to_vec()
        }

        /// `i` of the `k` nearest rows, in rank order, and the plan text.
        async fn knn_keys(
            dataset: &Dataset,
            query: &[f32],
            k: usize,
            use_index: bool,
        ) -> (Vec<i32>, String) {
            let query = arrow_array::Float32Array::from_iter_values(query.iter().copied());
            let mut scan = dataset.scan();
            scan.nearest("vec", &query, k).unwrap();
            scan.nprobes(2);
            scan.use_index(use_index);
            scan.project(&["i"]).unwrap();
            let plan = scan.explain_plan(true).await.unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            let keys = batch["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            (keys, plan)
        }

        /// T4: the vector twin of T2. An IVF_FLAT segment over two 64-row
        /// fragments and an appended pair of 8-row fragments, the pair
        /// compacted under v0 with the remap deferred, then the upgrade, a
        /// partition of the v0 destination, the remap and the trim. A query
        /// vector taken from a compacted row must come back at top-1 through
        /// the index, with the full ranking equal to the index-disabled one.
        ///
        /// This scenario passed even before the provenance fix: the vector
        /// remap opens the old segment through the query-purpose reader,
        /// which on a tagged table translates its addresses through the
        /// reuse history before the maintenance translator sees them, so the
        /// entry gate never met a source address. It pins that the vector
        /// path stays correct under the shared planner.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn v0_deferred_vector_segment_survives_a_later_stable_partition() {
            use crate::index::vector::VectorIndexParams;
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
            use arrow_array::types::Float32Type;
            use lance_datagen::Dimension;
            use lance_index::vector::ivf::IvfBuildParams;
            use lance_linalg::distance::DistanceType;

            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .col(
                    "vec",
                    lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(VEC_DIM)),
                )
                .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(64))
                .await
                .unwrap();
            let dataset = append_vectors(&dataset, 128, 8, 1).await;
            let mut dataset = append_vectors(&dataset, 136, 8, 2).await;
            let params = VectorIndexParams::with_ivf_flat_params(
                DistanceType::L2,
                IvfBuildParams {
                    max_iters: 2,
                    num_partitions: Some(2),
                    sample_rate: 2,
                    ..Default::default()
                },
            );
            dataset
                .create_index(
                    &["vec"],
                    IndexType::Vector,
                    Some("vec_idx".into()),
                    &params,
                    false,
                )
                .await
                .unwrap();
            let original = stored_index(&dataset, "vec_idx").await;
            assert_eq!(
                original.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 2, 3])
            );

            // Deferred v0 compaction of the pair.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 64,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let legacy = legacy_versions(&dataset).await;
            assert_eq!(legacy.len(), 1);
            let destination = v0_destination(&legacy[0]);
            let stamp = legacy[0].dataset_version;
            let before = stored_index(&dataset, "vec_idx").await;
            assert_eq!(before.uuid, original.uuid);
            assert_eq!(before.fragment_bitmap, original.fragment_bitmap);
            assert_eq!(
                loaded_bitmap(&dataset, "vec_idx").await,
                RoaringBitmap::from_iter([0, 1, destination])
            );
            assert!(before.dataset_version < stamp);

            // Upgrade through an unindexed partition, then partition the
            // v0 destination itself.
            let dataset = append_vectors(&dataset, 200, 8, 3).await;
            let mut dataset = append_vectors(&dataset, 208, 8, 4).await;
            let fragments = dataset.fragments();
            let pair = [
                fragments[fragments.len() - 2].id,
                fragments[fragments.len() - 1].id,
            ];
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &pair, 10).await;
            let before = stored_index(&dataset, "vec_idx").await;
            assert_eq!(before.uuid, original.uuid);
            assert_eq!(before.fragment_bitmap, original.fragment_bitmap);
            let mut dataset = commit_stable_partition(dataset, &[destination as u64], 20).await;

            remap_column_index(&mut dataset, &["vec"], Some("vec_idx".into()))
                .await
                .unwrap();
            let after = stored_index(&dataset, "vec_idx").await;
            assert_ne!(after.uuid, before.uuid);
            assert!(after.dataset_version >= stamp);
            assert_eq!(
                after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1, 20, 21])
            );
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(legacy_versions(&dataset).await.is_empty());

            let reopened = fresh(uri).await;
            for key in [130, 139, 5] {
                let query = vector_of(&reopened, key).await;
                let (indexed, plan) = knn_keys(&reopened, &query, 10, true).await;
                assert!(plan.contains("ANN"), "{plan}");
                assert_eq!(indexed.first(), Some(&key), "top-1 for i = {key}");
                let (exact, plan) = knn_keys(&reopened, &query, 10, false).await;
                assert!(!plan.contains("ANN"), "{plan}");
                assert_eq!(indexed, exact, "ranking for i = {key}");
            }
        }

        /// A remap commits each vector segment it translates as a
        /// `CreateIndex`, whose check reads every segment of the index. A
        /// sibling the history cannot translate, here one without a fragment
        /// bitmap, is left for a rebuild, and its commit check reads it from
        /// its file rather than through the history.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn vector_remap_beside_an_untranslatable_segment() {
            use crate::index::frag_reuse::{MissingCoverageReason, segment_coverage_reason};
            use crate::index::vector::VectorIndexParams;
            use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
            use arrow_array::types::Float32Type;
            use lance_datagen::Dimension;
            use lance_linalg::distance::DistanceType;

            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .col(
                    "vec",
                    lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(VEC_DIM)),
                )
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
                .await
                .unwrap();
            let params = VectorIndexParams::ivf_flat(1, DistanceType::L2);
            dataset
                .create_index(
                    &["vec"],
                    IndexType::Vector,
                    Some("vec_idx".into()),
                    &params,
                    false,
                )
                .await
                .unwrap();
            let translated = stored_index(&dataset, "vec_idx").await.uuid;
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = commit_stable_partition(dataset, &[0, 1], 10).await;

            let mut sibling = dataset
                .create_index_builder(&["vec"], IndexType::Vector, &params)
                .name("worker_idx".into())
                .execute_uncommitted()
                .await
                .unwrap();
            sibling.name = "vec_idx".into();
            sibling.fragment_bitmap = None;
            let mut indices = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .as_ref()
                .clone();
            indices.push(sibling.clone());
            reader_tests::persist_fixture(&mut dataset, indices).await;
            assert_eq!(
                segment_coverage_reason(&dataset, &sibling).await.unwrap(),
                Some(MissingCoverageReason::Unsupported)
            );

            remap_column_index(&mut dataset, &["vec"], Some("vec_idx".into()))
                .await
                .unwrap();
            let segments = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .iter()
                .filter(|index| index.name == "vec_idx")
                .map(|index| (index.uuid, index.fragment_bitmap.clone()))
                .collect::<Vec<_>>();
            assert_eq!(segments.len(), 2, "{segments:?}");
            assert!(segments.contains(&(sibling.uuid, None)), "{segments:?}");
            assert!(
                segments.iter().all(|(uuid, _)| *uuid != translated),
                "the translatable segment is replaced by its remap: {segments:?}"
            );
        }

        // ------------------------------------------------------------------
        // One call visits every stored segment of the name.
        // ------------------------------------------------------------------

        /// A disk table whose `i_idx` has two segments stored as [A, B]: A
        /// over the fixture's fragments {0,1} (i 0..8) and the delta B that
        /// `optimize_indices(append)` builds over one appended fragment
        /// (i 100..104). Returns the table and the appended fragment's id.
        async fn two_segment_table(uri: &str) -> (Dataset, u32) {
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(4))
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let mut dataset = append_values(&dataset, 100..104).await;
            let appended = dataset.fragments().last().unwrap().id as u32;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let segments = segments_named(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2);
            assert_eq!(
                segments[0].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1])
            );
            assert_eq!(
                segments[1].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([appended])
            );
            (dataset, appended)
        }

        /// Stored order [A, B] with A already caught up (its lineage is
        /// untouched, an Identity plan) and B needing a hop: one call reaches
        /// B. Before the fix the pass ended at A's Identity, B kept its
        /// source addresses, its transition stayed pinned in the ledger and
        /// trim could never release it.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn later_segment_is_remapped_when_the_first_is_caught_up() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, appended) = Box::pin(two_segment_table(uri)).await;
            reserve_fragments(&mut dataset, 40).await;
            // Only the appended fragment is partitioned: {appended} -> {10, 11}.
            let mut dataset = commit_stable_partition(dataset, &[appended as u64], 10).await;
            let before = segments_named(&dataset, "i_idx").await;
            let (a_before, b_before) = (&before[0], &before[1]);
            assert_eq!(
                b_before.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([appended])
            );
            let version_before = dataset.manifest.version;

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();

            assert_eq!(
                dataset.manifest.version,
                version_before + 1,
                "exactly one segment (B) is committed"
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert_eq!(after.len(), 2);
            let a_after = after
                .iter()
                .find(|segment| segment.uuid == a_before.uuid)
                .expect("the caught-up segment is left in place");
            assert_eq!(a_after.dataset_version, a_before.dataset_version);
            assert_eq!(a_after.fragment_bitmap, a_before.fragment_bitmap);
            let b_after = after
                .iter()
                .find(|segment| segment.uuid != a_before.uuid)
                .unwrap();
            assert_ne!(b_after.uuid, b_before.uuid, "B must be remapped");
            assert!(b_after.dataset_version > b_before.dataset_version);
            assert_eq!(
                b_after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([10, 11]),
                "B's bitmap is restamped onto the partition destinations"
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 100).await,
                vec![10]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 101).await,
                vec![11]
            );

            // Nothing needs the partition any more: trim drains the history.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(
                segments_named(&dataset, FRAG_REUSE_INDEX_NAME).await.len(),
                0,
                "the released transition leaves an empty history, trimmed away"
            );

            let reopened = fresh(uri).await;
            assert_index_matches_scan(&reopened, (0..8).chain(100..104)).await;
        }

        /// Both segments need a hop (A: {0,1} -> {10,11}, B: {42} ->
        /// {20,21}): one call remaps both, a second call commits nothing.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn one_call_remaps_every_segment_that_needs_a_hop() {
            let mut dataset = reader_tests::fixture().await;
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let mut dataset = append_values(&dataset, 100..104).await;
            let appended = dataset.fragments().last().unwrap().id as u32;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let before = segments_named(&dataset, "i_idx").await;
            assert_eq!(before.len(), 2);
            assert_eq!(
                before[0].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1])
            );
            assert_eq!(
                before[1].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([appended]),
                "the delta covers only the appended fragment"
            );
            let mut dataset = commit_stable_partition(dataset, &[appended as u64], 20).await;
            let all_values: Vec<i32> = (0..8).chain(100..104).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);

            let version_before = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(
                dataset.manifest.version,
                version_before + 2,
                "each remapped segment is one commit"
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert_eq!(after.len(), 2);
            for segment in &before {
                assert!(
                    after.iter().all(|remapped| remapped.uuid != segment.uuid),
                    "segment {} must be replaced",
                    segment.uuid
                );
            }
            // Remapped in stored order, each landing at the end of the list.
            let bitmaps: Vec<RoaringBitmap> = after
                .iter()
                .map(|segment| segment.fragment_bitmap.clone().unwrap())
                .collect();
            assert_eq!(
                bitmaps,
                vec![
                    RoaringBitmap::from_iter([10, 11]),
                    RoaringBitmap::from_iter([20, 21])
                ]
            );
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            assert_eq!(sorted_values(&dataset, Some("i = 5")).await, vec![5]);
            assert_eq!(sorted_values(&dataset, Some("i = 101")).await, vec![101]);

            let version = dataset.manifest.version;
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(dataset.manifest.version, version, "nothing left to remap");
            let again: Vec<Uuid> = segments_named(&dataset, "i_idx")
                .await
                .iter()
                .map(|segment| segment.uuid)
                .collect();
            assert_eq!(
                again,
                after.iter().map(|segment| segment.uuid).collect::<Vec<_>>()
            );

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(
                segments_named(&dataset, FRAG_REUSE_INDEX_NAME).await.len(),
                0,
                "with every segment caught up the history is trimmed away"
            );
            assert_eq!(sorted_values(&dataset, None).await, all_values);
        }

        /// A segment the pass cannot remap does not end it. Stored order
        /// [A, B]: A fully covers a partition whose destination a later
        /// compaction consumes only partially (Blocked, kept as it is, the
        /// shape of `partial_compaction_after_restamp_blocks_remap_and_keeps_mappings`),
        /// B owns all sources of its own partition. One call skips A and
        /// remaps B; trim keeps the two transitions A still needs and
        /// releases B's.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn blocked_segment_does_not_end_the_pass() {
            let dataset = reader_tests::fixture().await;
            let mut dataset = append_values(&dataset, 100..104).await; // F2
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap(); // B over {2}
            let mut dataset = append_values(&dataset, 200..204).await; // F3, unindexed
            reserve_fragments(&mut dataset, 40).await;
            // A's lineage: {0,1} -> {10,11}, then {3,10} -> {20} consumes one
            // destination together with the unindexed fragment (manifest
            // order after the partition is [2, 3, 10, 11]).
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let dataset = commit_ordered_compaction(dataset, &[3, 10], 20).await;
            // B's lineage: {2} -> {30, 31}, fully owned.
            let mut dataset = commit_stable_partition(dataset, &[2], 30).await;
            let all_values: Vec<i32> = (0..8).chain(100..104).chain(200..204).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            let before = segments_named(&dataset, "i_idx").await;
            assert_eq!(before.len(), 2);
            let (a_before, b_before) = (&before[0], &before[1]);
            assert_eq!(
                a_before.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1])
            );
            assert_eq!(
                b_before.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([2])
            );
            let version_before = dataset.manifest.version;

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();

            assert_eq!(
                dataset.manifest.version,
                version_before + 1,
                "only B is committed"
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert_eq!(after.len(), 2);
            let a_after = after
                .iter()
                .find(|segment| segment.uuid == a_before.uuid)
                .expect("the blocked segment is kept as it is");
            assert_eq!(a_after.fragment_bitmap, a_before.fragment_bitmap);
            assert_eq!(a_after.dataset_version, a_before.dataset_version);
            let b_after = after
                .iter()
                .find(|segment| segment.uuid != a_before.uuid)
                .unwrap();
            assert_ne!(b_after.uuid, b_before.uuid, "B must be remapped");
            assert!(b_after.dataset_version > b_before.dataset_version);
            assert_eq!(
                b_after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([30, 31])
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 100).await,
                vec![30]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 101).await,
                vec![31]
            );

            // Trim: A still needs its partition and, through it, the
            // compaction; B's partition is released.
            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            let ledger = decode_frag_reuse_ledger(&dataset, &entry).await.unwrap();
            assert_eq!(
                ledger.transitions().len(),
                2,
                "A's two transitions stay, B's is released"
            );
            assert!(ledger.consumer(0).is_some(), "A's partition is kept");
            assert!(
                ledger.consumer(10).is_some(),
                "the compaction after it is kept"
            );
            assert!(ledger.consumer(2).is_none(), "B's partition is released");
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            assert_eq!(
                sorted_values(&dataset, Some("i < 8")).await,
                (0..8).collect::<Vec<_>>()
            );
            assert_eq!(sorted_values(&dataset, Some("i = 102")).await, vec![102]);
        }

        /// An untagged table whose `i_idx` has two segments stored as [A, B]:
        /// A over fragments {0,1} (i 0..8) and the delta B over the two-row
        /// pair {2,3} (i 100..104). A v0 deferred compaction of the pair at
        /// target 4 leaves A disjoint from the reuse chain (caught up) and B
        /// holding the pair's addresses behind its swapped bitmap. Returns the
        /// table and the compaction's destination fragment.
        async fn v0_two_segment_table(uri: &str) -> (Dataset, u32) {
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(4))
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            let dataset = append_values(&dataset, 100..102).await;
            let mut dataset = append_values(&dataset, 102..104).await;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            let segments = segments_named(&dataset, "i_idx").await;
            assert_eq!(segments.len(), 2);
            assert_eq!(
                segments[0].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([0, 1])
            );
            assert_eq!(
                segments[1].fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([2, 3])
            );
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let entry = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            assert_eq!(entry.index_version, 0, "the table stays v0");
            let legacy = legacy_versions(&dataset).await;
            assert_eq!(legacy.len(), 1);
            let destination = v0_destination(&legacy[0]);
            assert_eq!(
                loaded_bitmap(&dataset, "i_idx").await,
                RoaringBitmap::from_iter([0, 1]),
                "the first segment of the name is served as it is"
            );
            (dataset, destination)
        }

        /// The v0 branch of the same walk: stored order [A, B] with A
        /// disjoint from the reuse chain (no remap, no commit) and B the
        /// deferred segment. One call reaches B. Before the fix the name
        /// resolved to A alone, B's file kept the pair's addresses and the
        /// legacy version could never be trimmed.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn v0_later_segment_is_remapped_when_the_first_is_caught_up() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, destination) = Box::pin(v0_two_segment_table(uri)).await;
            let before = segments_named(&dataset, "i_idx").await;
            let (a_before, b_before) = (&before[0], &before[1]);
            assert_eq!(
                raw_file_fragments_for(&dataset, b_before, 100).await,
                vec![2]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_before, 103).await,
                vec![3]
            );
            let version_before = dataset.manifest.version;

            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();

            assert_eq!(
                dataset.manifest.version,
                version_before + 1,
                "exactly one segment (B) is committed"
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert_eq!(after.len(), 2);
            let a_after = after
                .iter()
                .find(|segment| segment.uuid == a_before.uuid)
                .expect("the caught-up segment is left in place");
            assert_eq!(a_after.dataset_version, a_before.dataset_version);
            assert_eq!(a_after.fragment_bitmap, a_before.fragment_bitmap);
            let b_after = after
                .iter()
                .find(|segment| segment.uuid != a_before.uuid)
                .unwrap();
            assert_ne!(b_after.uuid, b_before.uuid, "B must be remapped");
            assert!(b_after.dataset_version > b_before.dataset_version);
            assert_eq!(
                b_after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([destination])
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 100).await,
                vec![destination]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, b_after, 103).await,
                vec![destination]
            );

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert!(
                legacy_versions(&dataset).await.is_empty(),
                "with B caught up the legacy version is trimmed"
            );
            let reopened = fresh(uri).await;
            assert_index_matches_scan(&reopened, (0..8).chain(100..104)).await;
        }

        /// Both segments need a hop (A: {0,1} -> {10,11}, B: {appended} ->
        /// {20,21}) and B's commit hits an injected store error: the pass
        /// ends after A's commit with B untouched, and a retry once the store
        /// recovers commits B alone.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn io_error_on_a_later_segment_is_finished_by_a_retry() {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let (mut dataset, appended) = Box::pin(two_segment_table(uri)).await;
            reserve_fragments(&mut dataset, 40).await;
            let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
            let dataset = commit_stable_partition(dataset, &[appended as u64], 20).await;
            let all_values: Vec<i32> = (0..8).chain(100..104).collect();
            assert_eq!(sorted_values(&dataset, None).await, all_values);
            let before = segments_named(&dataset, "i_idx").await;
            assert_eq!(before.len(), 2);
            let (a_before, b_before) = (&before[0], &before[1]);
            let version_before = dataset.manifest.version;

            // Each remapped segment is one commit, so the second transaction
            // write of the pass is B's.
            let failing = Arc::new(FailingProxyStore::new());
            failing.fail_after_n("put", "_transactions", 1, "injected store failure");
            failing.fail_after_n(
                "put_multipart",
                "_transactions",
                1,
                "injected store failure",
            );
            let slashed = uri.replace('\\', "/");
            let prefix = if slashed.starts_with('/') { "" } else { "/" };
            let routed = format!("file-object-store://{prefix}{slashed}");
            let mut faulted = DatasetBuilder::from_uri(&routed)
                .with_read_params(ReadParams {
                    store_params: Some(StorageParams {
                        backend_wrappers: vec![failing],
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap();
            let error = remap_column_index(&mut faulted, &["i"], Some("i_idx".into()))
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("injected store failure"),
                "{error}"
            );
            assert_eq!(
                faulted.manifest.version,
                version_before + 1,
                "A's commit landed, B's did not"
            );
            let partial = segments_named(&faulted, "i_idx").await;
            assert_eq!(partial.len(), 2);
            let b_kept = partial
                .iter()
                .find(|segment| segment.uuid == b_before.uuid)
                .expect("B is untouched");
            assert_eq!(b_kept.dataset_version, b_before.dataset_version);
            assert_eq!(
                b_kept.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([appended])
            );
            let a_after = partial
                .iter()
                .find(|segment| segment.uuid != b_before.uuid)
                .unwrap();
            assert_ne!(a_after.uuid, a_before.uuid, "A is replaced");
            assert_eq!(
                a_after.fragment_bitmap.clone().unwrap(),
                RoaringBitmap::from_iter([10, 11])
            );

            // The store has recovered: a session without the fault finishes
            // the pass.
            let mut dataset = fresh(uri).await;
            assert_eq!(dataset.manifest.version, version_before + 1);
            remap_column_index(&mut dataset, &["i"], Some("i_idx".into()))
                .await
                .unwrap();
            assert_eq!(
                dataset.manifest.version,
                version_before + 2,
                "only B is committed by the retry"
            );
            let after = segments_named(&dataset, "i_idx").await;
            assert_eq!(after.len(), 2);
            assert_eq!(after[0].uuid, a_after.uuid, "A is left alone");
            assert_ne!(after[1].uuid, b_before.uuid, "B is replaced");
            let bitmaps: Vec<RoaringBitmap> = after
                .iter()
                .map(|segment| segment.fragment_bitmap.clone().unwrap())
                .collect();
            assert_eq!(
                bitmaps,
                vec![
                    RoaringBitmap::from_iter([10, 11]),
                    RoaringBitmap::from_iter([20, 21])
                ]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &after[1], 100).await,
                vec![20]
            );
            assert_eq!(
                raw_file_fragments_for(&dataset, &after[1], 103).await,
                vec![21]
            );

            cleanup_frag_reuse_index(&mut dataset).await.unwrap();
            assert_eq!(
                segments_named(&dataset, FRAG_REUSE_INDEX_NAME).await.len(),
                0,
                "with every segment caught up the history is trimmed away"
            );
            let reopened = fresh(uri).await;
            assert_index_matches_scan(&reopened, all_values.iter().copied()).await;
        }

        #[tokio::test]
        async fn inspect_zoned_repair_status_defers_lifted_segment_with_unadmitted_tagged_partition()
         {
            use arrow_array::{RecordBatchIterator, record_batch};
            use lance_index::scalar::BuiltinIndexType;

            for (index_type, builtin) in [
                (IndexType::ZoneMap, BuiltinIndexType::ZoneMap),
                (IndexType::BloomFilter, BuiltinIndexType::BloomFilter),
            ] {
                let dir = tempfile::tempdir().unwrap();
                let uri = dir.path().join("lifted_with_tagged_partition.lance");
                let uri = uri.to_str().unwrap();
                let batch0 = record_batch!(("i", Int32, [0, 1, 2, 3])).unwrap();
                let batch1 = record_batch!(("i", Int32, [4, 5, 6, 7])).unwrap();
                let batch23 = record_batch!(("i", Int32, [8, 9, 10, 11])).unwrap();
                // Address-based dataset: fragments 0, 1 (4 rows each) + fragments 2, 3 (2 rows each).
                let mut dataset = Dataset::write(
                    RecordBatchIterator::new([Ok(batch0.clone())], batch0.schema()),
                    uri,
                    Some(WriteParams {
                        max_rows_per_file: 4,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch1.clone())], batch1.schema()),
                        Some(WriteParams {
                            max_rows_per_file: 4,
                            ..Default::default()
                        }),
                    )
                    .await
                    .unwrap();
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch23.clone())], batch23.schema()),
                        Some(WriteParams {
                            max_rows_per_file: 2,
                            max_rows_per_group: 2,
                            ..Default::default()
                        }),
                    )
                    .await
                    .unwrap();
                let params = ScalarIndexParams::for_builtin(builtin);
                // Single segment covering {0, 1, 2, 3}.
                dataset
                    .create_index(&["i"], index_type, Some("i_idx".into()), &params, true)
                    .await
                    .unwrap();
                let seg_uuid = segments_named(&dataset, "i_idx").await.remove(0).uuid;
                // Lifted v0 rewrite: {2, 3} -> {4}.
                compact_files(
                    &mut dataset,
                    CompactionOptions {
                        target_rows_per_fragment: 4,
                        defer_index_remap: true,
                        ..Default::default()
                    },
                    None,
                )
                .await
                .unwrap();
                // Independent tagged partition: {0, 1} -> {10, 11}. Live fragments are {4, 10, 11}.
                reserve_fragments(&mut dataset, 40).await;
                let mut dataset = Box::pin(commit_stable_partition(dataset, &[0, 1], 10)).await;
                let fri = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
                assert_ne!(fri.index_version, 0);

                // Exceed `TrainingBudget` on both tagged destinations {10, 11} while
                // lifted destination 4 still fits. Inspection must NOT admit work
                // because `repair_lifted_segment` rejects `refresh = {4, 10, 11}`
                // (`!refresh.is_subset(&{4})`) and `repair_tagged_destinations`
                // admits neither 10 nor 11.
                let base_indices = dataset
                    .table_state
                    .read_index_metadata(&dataset.manifest)
                    .await
                    .unwrap();
                let original_rows: Vec<(u64, Option<usize>)> = dataset
                    .manifest
                    .fragments
                    .iter()
                    .filter(|fragment| fragment.id == 10 || fragment.id == 11)
                    .map(|fragment| (fragment.id, fragment.physical_rows))
                    .collect();
                {
                    let manifest = Arc::make_mut(&mut dataset.manifest);
                    for fragment in Arc::make_mut(&mut manifest.fragments).iter_mut() {
                        if fragment.id == 10 || fragment.id == 11 {
                            fragment.physical_rows =
                                Some(zone_repair::MAX_TRAINING_ROWS as usize + 1);
                        }
                    }
                }
                reader_tests::persist_fixture(&mut dataset, base_indices.clone()).await;

                let mut oversized_cold = Dataset::open(uri).await.unwrap();
                let oversized_status =
                    zone_repair::inspect_zoned_repair_status(&oversized_cold, true, None)
                        .await
                        .unwrap();
                let oversized_entry = oversized_status.get("i_idx").unwrap();
                assert!(!oversized_entry.is_legacy_ready());
                assert!(oversized_entry.destinations().is_empty());
                assert!(!oversized_entry.has_work());
                assert_eq!(oversized_entry.target(), None);

                let version_before = oversized_cold.version_id();
                Box::pin(remap_column_index(
                    &mut oversized_cold,
                    &["i"],
                    Some("i_idx".into()),
                ))
                .await
                .unwrap();
                assert_eq!(oversized_cold.version_id(), version_before);
                let live_segments = segments_named(&oversized_cold, "i_idx").await;
                assert_eq!(live_segments.len(), 1);
                assert_eq!(live_segments[0].uuid, seg_uuid);

                // Restore normal row counts on {10, 11}: first pass admits ONLY the
                // tagged destinations (NOT `legacy_ready`), builds sibling coverage
                // for {10, 11}, and unlocks bounded lifted repair of {4} on pass 2.
                {
                    let manifest = Arc::make_mut(&mut dataset.manifest);
                    for fragment in Arc::make_mut(&mut manifest.fragments).iter_mut() {
                        if let Some((_, rows)) =
                            original_rows.iter().find(|(id, _)| *id == fragment.id)
                        {
                            fragment.physical_rows = *rows;
                        }
                    }
                }
                reader_tests::persist_fixture(&mut dataset, base_indices).await;

                let mut cold = Dataset::open(uri).await.unwrap();
                let before = zone_repair::inspect_zoned_repair_status(&cold, true, None)
                    .await
                    .unwrap();
                let before_entry = before.get("i_idx").unwrap();
                assert!(!before_entry.is_legacy_ready());
                assert_eq!(
                    *before_entry.destinations(),
                    RoaringBitmap::from_iter([10, 11])
                );
                assert!(before_entry.has_work());

                Box::pin(remap_column_index(&mut cold, &["i"], Some("i_idx".into())))
                    .await
                    .unwrap();
                let after_first = zone_repair::inspect_zoned_repair_status(&cold, true, None)
                    .await
                    .unwrap();
                let after_first_entry = after_first.get("i_idx").unwrap();
                assert!(after_first_entry.is_legacy_ready());
                assert!(after_first_entry.destinations().is_empty());
                assert!(after_first_entry.continued_after(before_entry));

                Box::pin(remap_column_index(&mut cold, &["i"], Some("i_idx".into())))
                    .await
                    .unwrap();
                let after_second = zone_repair::inspect_zoned_repair_status(&cold, true, None)
                    .await
                    .unwrap();
                let after_second_entry = after_second.get("i_idx").unwrap();
                assert!(!after_second_entry.has_work());
                assert!(after_second_entry.covers_directly(3));
            }
        }

        #[tokio::test]
        async fn inspect_zoned_repair_status_rejects_lifted_index_when_zonemap_v1_sibling_is_unreadable()
         {
            use arrow_array::{RecordBatchIterator, record_batch};
            use lance_index::scalar::BuiltinIndexType;
            use lance_index::scalar::zonemap::ZoneMapIndexVersion;
            use std::collections::BTreeSet;

            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().join("lifted_unreadable_zonemap_v1.lance");
            let uri = uri.to_str().unwrap();
            let batch01 = record_batch!(("i", Int32, [0, 1, 2, 3])).unwrap();
            let batch23 = record_batch!(("i", Int32, [4, 5, 6, 7])).unwrap();
            let batch4 = record_batch!(("i", Int32, [8, 9, 10, 11])).unwrap();
            let batch5 = record_batch!(("i", Int32, [12, 13, 14, 15])).unwrap();
            // Address-based dataset: fragments 0, 1 (2 rows each) covered by ZoneMap V1 Segment A.
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(batch01.clone())], batch01.schema()),
                uri,
                Some(WriteParams {
                    max_rows_per_file: 2,
                    max_rows_per_group: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
            dataset
                .create_index(
                    &["i"],
                    IndexType::ZoneMap,
                    Some("i_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();
            let seg_a_uuid = segments_named(&dataset, "i_idx").await.remove(0).uuid;
            // Fragments 2, 3 (2 rows each) covered by ZoneMap V1 Segment B.
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch23.clone())], batch23.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 2,
                        max_rows_per_group: 2,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let seg_b = dataset
                .create_index_builder(&["i"], IndexType::ZoneMap, &params)
                .name("i_idx".into())
                .replace(true)
                .fragments(vec![2, 3])
                .execute_uncommitted()
                .await
                .unwrap();
            let seg_b_uuid = seg_b.uuid;
            dataset
                .commit_existing_index_segments("i_idx", "i", vec![seg_b])
                .await
                .unwrap();
            // Fragments 4, 5 (4 rows each, unindexed) to lift v0 FRI via a tagged partition.
            for batch in [batch4, batch5] {
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        Some(WriteParams {
                            max_rows_per_file: 4,
                            ..Default::default()
                        }),
                    )
                    .await
                    .unwrap();
            }
            // Compact {0, 1} -> {6} and {2, 3} -> {7} (lifted v0 rewrites).
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            // Lift v0 FRI into tagged FRI via unrelated partition {4, 5} -> {10, 11}.
            reserve_fragments(&mut dataset, 40).await;
            let mut dataset = Box::pin(commit_stable_partition(dataset, &[4, 5], 10)).await;
            let fri = stored_index(&dataset, FRAG_REUSE_INDEX_NAME).await;
            assert_ne!(fri.index_version, 0);

            let ledger = decode_frag_reuse_ledger(&dataset, &fri).await.unwrap();
            let seg_b_dest: RoaringBitmap = ledger
                .transitions()
                .iter()
                .find(|transition| {
                    transition
                        .sources()
                        .iter()
                        .map(|frag| frag.id as u32)
                        .collect::<RoaringBitmap>()
                        == RoaringBitmap::from_iter([2, 3])
                })
                .expect("lifted compaction for Segment B {2, 3}")
                .destinations()
                .iter()
                .map(|frag| frag.id as u32)
                .collect();
            assert_eq!(seg_b_dest.len(), 1);

            let base_indices = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap();
            for uuid in [seg_a_uuid, seg_b_uuid] {
                let seg = base_indices.iter().find(|idx| idx.uuid == uuid).unwrap();
                assert_eq!(seg.index_version, ZoneMapIndexVersion::V1 as i32);
                assert!(!seg.zone_coverage_requires_verification());
            }

            // Sub-case 1: Segment A is missing on disk (within size bound) while
            // Segment B is healthy. Inspection must refuse work because execution
            // propagates Segment A's `open_raw` error before reaching Segment B.
            let mut unreadable_a = base_indices.clone();
            let unreadable_uuid = Uuid::new_v4();
            let meta_a = unreadable_a
                .iter_mut()
                .find(|index| index.uuid == seg_a_uuid)
                .unwrap();
            meta_a.uuid = unreadable_uuid;
            reader_tests::persist_fixture(&mut dataset, unreadable_a).await;

            let mut cold = Dataset::open(uri).await.unwrap();
            let status = zone_repair::inspect_zoned_repair_status(&cold, true, None)
                .await
                .unwrap();
            let entry = status.get("i_idx").unwrap();
            assert!(!entry.is_legacy_ready());
            assert!(!entry.has_work());
            assert_eq!(entry.target(), None);
            assert!(
                Box::pin(remap_column_index(&mut cold, &["i"], Some("i_idx".into())))
                    .await
                    .is_err(),
                "remap_column_index must propagate Segment A's open_raw error"
            );
            let live_uuids: BTreeSet<Uuid> = segments_named(&cold, "i_idx")
                .await
                .into_iter()
                .map(|seg| seg.uuid)
                .collect();
            assert!(live_uuids.contains(&seg_b_uuid));

            // Sub-case 2: Oversized missing Segment A (> MAX_SOURCE_INDEX_BYTES)
            // is safely deferred by `open_raw` before any file read, allowing
            // bounded repair of healthy Segment B to proceed cleanly.
            let mut oversized_a = base_indices;
            let meta_a = oversized_a
                .iter_mut()
                .find(|index| index.uuid == seg_a_uuid)
                .unwrap();
            meta_a.uuid = unreadable_uuid;
            meta_a.files.as_mut().unwrap()[0].size_bytes = zone_repair::MAX_SOURCE_INDEX_BYTES + 1;
            reader_tests::persist_fixture(&mut dataset, oversized_a).await;

            let mut cold = Dataset::open(uri).await.unwrap();
            let before = zone_repair::inspect_zoned_repair_status(&cold, true, None)
                .await
                .unwrap();
            let before_entry = before.get("i_idx").unwrap();
            assert!(before_entry.is_legacy_ready());
            assert!(before_entry.has_work());
            assert_eq!(before_entry.target(), Some(("i", IndexType::ZoneMap)));

            Box::pin(remap_column_index(&mut cold, &["i"], Some("i_idx".into())))
                .await
                .unwrap();
            let live_segments = segments_named(&cold, "i_idx").await;
            assert!(live_segments.iter().any(|seg| seg.uuid == unreadable_uuid));
            assert!(!live_segments.iter().any(|seg| seg.uuid == seg_b_uuid));
            let repaired_b = live_segments
                .iter()
                .find(|seg| seg.uuid != unreadable_uuid)
                .expect("repaired Segment B");
            assert_eq!(repaired_b.fragment_bitmap, Some(seg_b_dest));
        }
    }

    #[test]
    fn test_compact_matches_transpose() {
        use lance_core::utils::row_addr_remap::GroupInputWithLayout;
        // Ascending old fragments (compaction's scan order), with deletions.
        let old = vec![
            FragDigest {
                id: 0,
                physical_rows: 5,
                num_deleted_rows: 2,
            },
            FragDigest {
                id: 1,
                physical_rows: 4,
                num_deleted_rows: 1,
            },
            FragDigest {
                id: 3,
                physical_rows: 3,
                num_deleted_rows: 0,
            },
        ];
        // 9 rewritten rows (offsets that survived in each old fragment).
        let rewritten = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 0),
            (1, 1),
            (1, 3),
            (3, 0),
            (3, 1),
            (3, 2),
        ];
        let addrs = RoaringTreemap::from_iter(
            rewritten
                .iter()
                .map(|(f, o)| u64::from(RowAddress::new_from_parts(*f, *o))),
        );
        // 9 rewritten rows split across two new fragments.
        let new = vec![
            FragDigest {
                id: 10,
                physical_rows: 4,
                num_deleted_rows: 0,
            },
            FragDigest {
                id: 11,
                physical_rows: 5,
                num_deleted_rows: 0,
            },
        ];

        let expected = transpose_row_ids_from_digest(addrs.clone(), &old, &new);
        let compact = RowAddrRemap::compact_with_layout([GroupInputWithLayout {
            rewritten_old_row_addrs: addrs,
            old_frags: old
                .iter()
                .map(|f| (f.id as u32, f.physical_rows as u32))
                .collect(),
            new_frags: new
                .iter()
                .map(|f| (f.id as u32, f.physical_rows as u32))
                .collect(),
        }])
        .unwrap();

        // Every real address in the old fragments must map identically.
        for f in &old {
            for o in 0..f.physical_rows as u32 {
                let a = u64::from(RowAddress::new_from_parts(f.id as u32, o));
                assert_eq!(
                    compact.get(a),
                    expected.get(&a).copied(),
                    "mismatch at ({}, {})",
                    f.id,
                    o
                );
            }
        }
        // A fragment outside the group is unaffected by both.
        let outside = u64::from(RowAddress::new_from_parts(99, 0));
        assert_eq!(compact.get(outside), expected.get(&outside).copied());

        // A fully deleted rewrite group has no rewritten addresses. Direct and
        // compact remapping must still report every old address as deleted,
        // including fragment 0 offset 0.
        let old = vec![FragDigest {
            id: 0,
            physical_rows: 3,
            num_deleted_rows: 3,
        }];
        let expected = transpose_row_ids_from_digest(RoaringTreemap::new(), &old, &[]);
        let compact = RowAddrRemap::compact_with_layout([GroupInputWithLayout {
            rewritten_old_row_addrs: RoaringTreemap::new(),
            old_frags: vec![(0, 3)],
            new_frags: vec![],
        }])
        .unwrap();

        for offset in 0..3 {
            let addr = u64::from(RowAddress::new_from_parts(0, offset));
            assert_eq!(
                compact.get(addr),
                expected.get(&addr).copied(),
                "mismatch at (0, {offset})"
            );
        }
    }

    /// A *physical* remap through the real production entry point,
    /// `remap_column_index`, must refuse a covered index rather than quietly do
    /// nothing. No index type carries the declared payload through a remap, and
    /// the caller named this index, so a silent no-op would hand back an index
    /// that covers nothing with no indication why.
    ///
    /// Asserting on committed metadata here would prove nothing: the flow is
    /// `remap_column_index` -> the private `remap_index` -> `index::remap::remap_index`,
    /// which withdraws a covered index before the fully-deleted `Keep` check, and
    /// the `Drop` arm returns without committing. The `Keep`/`Remapped` arms are
    /// therefore unreachable for a covered index, so a "declaration preserved"
    /// assertion would pass even if those arms stopped preserving it. Assert the
    /// refusal instead. A keys-only declaration must resolve its keyed field
    /// from the shape and then hit the same refusal.
    #[rstest::rstest]
    #[case::suffix(false)]
    #[case::keys_only(true)]
    #[tokio::test]
    async fn test_remap_column_index_refuses_a_covered_index(#[case] keys_only: bool) {
        use crate::dataset::index::DatasetIndexRemapperOptions;
        use crate::dataset::optimize::{
            CompactionOptions, commit_compaction, plan_compaction, rewrite_files,
        };
        use crate::dataset::transaction::{Operation, Transaction};
        use crate::utils::test::covering;
        use lance_core::utils::tempfile::TempStrDir;
        use std::borrow::Cow;

        let test_uri = TempStrDir::default();
        // Two fragments, so compaction has something to merge.
        let mut dataset = covering::write_vector_payload_dataset(&test_uri).await;
        covering::append_vector_payload_rows(&mut dataset, covering::ROWS_PER_FRAGMENT).await;
        covering::create_ivf_pq_index(&mut dataset, "vec").await;

        let (vec_field_id, id_field_id) =
            covering::declare_covering(&mut dataset, "vec", "payload").await;
        if keys_only {
            let suffix = dataset.load_indices().await.unwrap()[0].clone();
            let keys_only = IndexMetadata {
                fields: vec![vec_field_id],
                ..suffix.clone()
            };
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![keys_only],
                            removed_indices: vec![suffix],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
        }
        let index_name = dataset.load_indices().await.unwrap()[0].name.clone();

        // Delete some (not all) rows so the remap has real work to do and does
        // not take the all-fragments-deleted `RemapResult::Keep` shortcut.
        dataset.delete("payload < 100").await.unwrap();

        let options = CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        };
        let plan = plan_compaction(&dataset, &options).await.unwrap();
        assert!(
            !plan.tasks().is_empty(),
            "compaction plan must have work to do, or this test proves nothing"
        );
        for task in plan.tasks().iter() {
            let rewrite_result = rewrite_files(Cow::Borrowed(&dataset), task.clone(), &options)
                .await
                .unwrap();
            commit_compaction(
                &mut dataset,
                Vec::from([rewrite_result]),
                Arc::new(DatasetIndexRemapperOptions::default()),
                &options,
            )
            .await
            .unwrap();
        }

        let before = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|idx| idx.name == index_name)
            .cloned()
            .expect("precondition: the covered index exists");
        assert_eq!(
            before.requires_independent_contract(),
            keys_only,
            "precondition: the committed layout survived compaction"
        );
        assert_eq!(before.keyed_field(), Some(vec_field_id));

        // `remap_column_index` is user-directed -- the caller named this index --
        // so it must refuse rather than no-op. Refusing is also what makes this
        // test meaningful: the `Keep`/`Remapped` arms below are unreachable for a
        // covered index, so asserting on the committed metadata instead would
        // pass whether or not those arms preserved `covering_fields`.
        let error = remap_column_index(&mut dataset, &["vec"], Some(index_name.clone()))
            .await
            .expect_err("remapping a covered index must be refused");
        assert!(
            error.to_string().contains("declares covering fields"),
            "unexpected message: {error}"
        );

        // Refused, not half-applied.
        let after = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|idx| idx.name == index_name)
            .cloned()
            .expect("a refused remap must leave the index in place");
        assert_eq!(
            after.uuid, before.uuid,
            "a refused remap replaced the index"
        );
        assert_eq!(after.covering_fields, vec![id_field_id]);
        assert_eq!(after.fragment_bitmap, before.fragment_bitmap);
    }

    #[tokio::test]
    async fn test_remap_keep_preserves_base_id() {
        let source_dir = TempStrDir::default();
        let clone_dir = TempStrDir::default();
        let clone_uri = format!("{clone_dir}/clone");

        let mut source = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                &source_dir,
                FragmentCount::from(1),
                FragmentRowCount::from(100),
            )
            .await
            .unwrap();
        source
            .create_index(
                &["i"],
                IndexType::Scalar,
                Some("i_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let version = source.manifest.version;
        let mut clone = source
            .shallow_clone(&clone_uri, version, None)
            .await
            .unwrap();
        let cloned_index = clone.load_index_by_name("i_idx").await.unwrap().unwrap();
        assert!(cloned_index.base_id.is_some());

        // Dropping every indexed row makes `index::remap::remap_index` return `Keep`.
        let mut no_survivors = Vec::new();
        RoaringTreemap::new()
            .serialize_into(&mut no_survivors)
            .unwrap();
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: clone.manifest.version,
                groups: vec![FragReuseGroup {
                    changed_row_addrs: no_survivors,
                    old_frags: vec![FragDigest::from(&clone.manifest.fragments[0])],
                    new_frags: vec![],
                }],
            }],
        };
        let frag_reuse_index =
            build_frag_reuse_index_metadata(&clone, None, details, RoaringBitmap::new())
                .await
                .unwrap();
        clone
            .apply_commit(
                Transaction::new(
                    clone.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![frag_reuse_index],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        remap_column_index(&mut clone, &["i"], Some("i_idx".into()))
            .await
            .unwrap();

        let reopened = Dataset::open(&clone_uri).await.unwrap();
        let kept = reopened.load_index_by_name("i_idx").await.unwrap().unwrap();
        assert_eq!(kept.uuid, cloned_index.uuid);
        assert!(kept.dataset_version > cloned_index.dataset_version);
        assert_eq!(kept.base_id, cloned_index.base_id);
        reopened
            .open_scalar_index("i", &kept.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    mod fts_remap_tests {
        use super::*;
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field, Schema};

        /// Streaming FTS remap with positions must preserve exact phrase search
        /// results after deletions and deferred compaction without admitting
        /// opened scalar segments into `dataset.index_cache`.
        #[tokio::test]
        async fn test_remap_column_index_fts_positional_preserves_phrase_and_skips_cache_admission()
        {
            use lance_index::scalar::InvertedIndexParams;

            let dir = TempStrDir::default();
            let uri = dir.as_str();
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("text", DataType::Utf8, false),
            ]));
            let make_batch = |start: i32, count: i32| {
                let ids: Vec<i32> = (start..start + count).collect();
                let texts: Vec<String> = ids
                    .iter()
                    .map(|id| {
                        if id % 4 == 0 {
                            format!("alpha beta gamma unique_{id}")
                        } else {
                            format!("alpha delta gamma unique_{id}")
                        }
                    })
                    .collect();
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(ids)),
                        Arc::new(StringArray::from(texts)),
                    ],
                )
                .unwrap()
            };

            let mut dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(make_batch(0, 200))], schema.clone()),
                uri,
                None,
            )
            .await
            .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(make_batch(200, 200))], schema.clone()),
                    None,
                )
                .await
                .unwrap();

            let params = InvertedIndexParams::default().with_position(true);
            dataset
                .create_index(&["text"], IndexType::Inverted, None, &params, true)
                .await
                .unwrap();

            // Delete a subset across both fragments, then compact with deferred remap.
            dataset.delete("id % 8 = 0").await.unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();

            // Remap on a fresh dataset handle and verify remap does not admit
            // the opened scalar segment container into `dataset.index_cache`.
            let mut reopened = Dataset::open(uri).await.unwrap();
            let old_uuid = reopened
                .load_indices_by_name("text_idx")
                .await
                .unwrap()
                .first()
                .unwrap()
                .uuid;
            let pre_remap = reopened.clone();
            assert!(
                crate::index::scalar::cached_scalar_index_container(&pre_remap, &old_uuid)
                    .await
                    .is_none()
            );
            remap_column_index(&mut reopened, &["text"], None)
                .await
                .unwrap();
            assert!(
                crate::index::scalar::cached_scalar_index_container(&pre_remap, &old_uuid)
                    .await
                    .is_none(),
                "scalar remap must not admit opened segments into dataset.index_cache"
            );
            // Verify normal foreground open DOES populate the same cache key.
            pre_remap
                .open_scalar_index("text", &old_uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(
                crate::index::scalar::cached_scalar_index_container(&pre_remap, &old_uuid)
                    .await
                    .is_some()
            );

            // Explicit PhraseQuery `"alpha beta"` must match ONLY surviving rows
            // where `id % 4 == 0 && id % 8 != 0` (exact 50 IDs, not OR matches on `alpha`).
            use lance_index::scalar::inverted::query::{FtsQuery, PhraseQuery};
            let phrase_batch = reopened
                .scan()
                .full_text_search(
                    lance_index::scalar::FullTextSearchQuery::new_query(FtsQuery::Phrase(
                        PhraseQuery::new("alpha beta".to_owned()),
                    ))
                    .with_column("text".to_owned())
                    .unwrap(),
                )
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let mut got_ids: Vec<i32> = phrase_batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec();
            got_ids.sort_unstable();
            let expected_ids: Vec<i32> = (0..400i32)
                .filter(|id| id % 4 == 0 && id % 8 != 0)
                .collect();
            assert_eq!(got_ids, expected_ids);
        }

        /// Component D's snapshot cache must read raw physical index metadata
        /// (never `load_all_indices`) so a rewrite group splitting indexed and
        /// non-indexed fragments still returns `Error::InvalidInput`.
        #[tokio::test]
        async fn test_remap_column_index_preserves_partial_coverage_error_with_snapshot_cache() {
            let dir = TempStrDir::default();
            let uri = dir.as_str();
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("text", DataType::Utf8, false),
            ]));
            let make_batch = |start: i32| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![start, start + 1])),
                        Arc::new(StringArray::from(vec![
                            format!("row_{start}"),
                            format!("row_{}", start + 1),
                        ])),
                    ],
                )
                .unwrap()
            };

            let mut dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(make_batch(0))], schema.clone()),
                uri,
                None,
            )
            .await
            .unwrap();
            dataset
                .create_index(
                    &["text"],
                    IndexType::Inverted,
                    None,
                    &lance_index::scalar::InvertedIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            // Append a second fragment NOT covered by `text_idx`, then commit a
            // v0 FRI rewrite group spanning both `{0, 1} -> {2}` directly so we
            // exercise the partial-coverage split error regardless of planner
            // separation.
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(make_batch(2))], schema.clone()),
                    None,
                )
                .await
                .unwrap();
            let mut changed = RoaringTreemap::new();
            for frag_id in 0u64..2 {
                for row_offset in 0u64..2 {
                    changed.insert((frag_id << 32) | row_offset);
                }
            }
            let mut changed_bytes = Vec::new();
            changed.serialize_into(&mut changed_bytes).unwrap();
            let details = FragReuseIndexDetails {
                versions: vec![FragReuseVersion {
                    dataset_version: dataset.manifest.version,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: changed_bytes,
                        old_frags: vec![
                            FragDigest::from(&dataset.manifest.fragments[0]),
                            FragDigest::from(&dataset.manifest.fragments[1]),
                        ],
                        new_frags: vec![FragDigest {
                            id: 2,
                            physical_rows: 4,
                            num_deleted_rows: 0,
                        }],
                    }],
                }],
            };
            let frag_reuse_index =
                build_frag_reuse_index_metadata(&dataset, None, details, RoaringBitmap::new())
                    .await
                    .unwrap();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![frag_reuse_index],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();

            let err = remap_column_index(&mut dataset, &["text"], None)
                .await
                .expect_err("partial-coverage rewrite group must return Error::InvalidInput");
            assert!(
                matches!(err, Error::InvalidInput { .. })
                    && err
                        .to_string()
                        .contains("split of indexed and non-indexed data"),
                "expected partial-coverage Error::InvalidInput, got {err:?}"
            );
        }
    }
}
