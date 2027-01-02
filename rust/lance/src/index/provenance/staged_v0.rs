// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use lance_index::frag_reuse::{CompactFragReuseIndex, FragReuseVersion};
use lance_index::pb::JsonIndexDetails;
use lance_table::format::{IndexDetailsType, IndexMetadata};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::{
    Freshness, History, Snapshot, StagedCoverageMode, StagedCoverageRecord,
    fragments_with_freshness, fresh_fragments_in_history, has_overlay_newer_than,
    local_built_coverage, matches_merge_source, read_staged_coverage_record, same_physical_segment,
    validate_staged_coverage_record,
};
use crate::index::frag_reuse::{self, SegmentRemappingPlan};
use crate::index::frag_reuse_remapping::{
    inverted_supports_batch_remapping, vector_supports_batch_remapping,
};
use crate::index::frag_reuse_with_stable_row_ids::is_hidden_by_frag_reuse;
use crate::index::scalar::SCALAR_INDEX_PLUGIN_REGISTRY;
use crate::index::segment::{
    index_is_usable, segment_has_bloomfilter_details, segment_has_btree_details,
    segment_has_inverted_details, segment_has_zonemap_details,
};
use crate::{Dataset, Error, Result};

pub(super) async fn fresh_fragments_with_build_receipts(
    dataset: &Dataset,
    reuse: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
    local_built_indices: &[IndexMetadata],
) -> Result<RoaringBitmap> {
    let mut history = History::new(dataset).await?;
    let (sources, unverified) = sources_with_build_receipts(
        &history,
        StagedCoverageMode::Commit,
        reuse,
        segments,
        local_built_indices,
    )
    .await?;
    fragments_with_freshness(
        &mut history,
        reuse,
        &sources,
        unverified,
        Freshness::Verified,
    )
    .await
}

/// Only proven contributions can supply postings. Publication also needs
/// the rejected fragments to invalidate destinations with incomplete inputs.
pub(super) async fn sources_with_build_receipts(
    history: &History<'_, Dataset>,
    mode: StagedCoverageMode,
    reuse: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
    local_built_indices: &[IndexMetadata],
) -> Result<(Vec<IndexMetadata>, RoaringBitmap)> {
    let dataset = history.table;
    let registered = dataset
        .table_view()
        .to_table()
        .load_index_metadata()
        .await?;

    let mut sources = Vec::with_capacity(segments.len());
    let mut unverified = RoaringBitmap::new();
    for mut segment in segments.iter().cloned() {
        let mut known = RoaringBitmap::new();
        let mut has_registered_match = false;
        if let Some(stored) = registered
            .iter()
            .find(|stored| same_physical_segment(stored, &segment))
        {
            has_registered_match = true;
            if let Some(stored_bitmap) = &stored.fragment_bitmap {
                let mut projected = stored_bitmap.clone();
                reuse.remap_fragment_bitmap_for_index(&mut projected, &segment.name)?;
                known |= stored_bitmap;
                known |= projected;
            }
        }
        if segment.dataset_version == dataset.manifest.version
            && let Some(built) = local_built_coverage(local_built_indices, &segment)
        {
            known |= built;
        }
        let is_known_coverage = segment
            .fragment_bitmap
            .as_ref()
            .is_none_or(|coverage| coverage.is_subset(&known));
        let check_srid_merge_receipt = dataset.manifest.uses_stable_row_ids()
            && uses_build_receipt(&segment)
            && segment.dataset_version < dataset.version_id();
        if !is_known_coverage || check_srid_merge_receipt {
            let receipt = read_staged_coverage_record(dataset, &segment).await?;
            if let Some((record, snapshot)) = receipt {
                if record.snapshot_version < segment.dataset_version {
                    add_restamped_build_sources(
                        dataset,
                        segment,
                        record,
                        snapshot,
                        &mut sources,
                        &mut unverified,
                    )
                    .await?;
                    continue;
                }
                if !is_known_coverage && record.snapshot_version == segment.dataset_version {
                    if segment.dataset_version >= dataset.version_id()
                        && segment_has_inverted_details(&segment)
                    {
                        validate_staged_coverage_record(
                            dataset,
                            &segment,
                            &record,
                            snapshot.clone(),
                            Some(dataset),
                            None,
                        )
                        .await?;
                    }
                    // Existence at the build version does not prove membership.
                    // A saved listing can also name a complete rewrite of the
                    // recorded sources. Verify its lineage in the claim walk.
                    let mut recorded: RoaringBitmap = record.fragments.iter().copied().collect();
                    if let Some(bitmap) = segment.fragment_bitmap.as_mut()
                        && !bitmap.is_subset(&recorded)
                    {
                        known |= &recorded;
                        reuse.remap_fragment_bitmap_for_index(&mut recorded, &segment.name)?;
                        known |= recorded;
                        unverified |= &*bitmap - &known;
                        *bitmap &= &known;
                    }
                }
                let newer_receipt = record.snapshot_version > segment.dataset_version;
                let missing_build = history
                    .retained
                    .binary_search(&record.snapshot_version)
                    .is_err();
                if newer_receipt || check_srid_merge_receipt || missing_build {
                    let build =
                        validate_build(dataset, &segment, Some((record, snapshot)), mode).await?;
                    if build.is_none() && newer_receipt && !is_known_coverage {
                        if let Some(coverage) = segment.fragment_bitmap.take() {
                            unverified |= &coverage - &known;
                            segment.fragment_bitmap = Some(coverage & &known);
                        }
                        sources.push(segment);
                    } else {
                        add_build_sources(segment, build, &mut sources, &mut unverified);
                    }
                    continue;
                }
            } else if has_registered_match
                && !is_known_coverage
                && let Some(coverage) = segment.fragment_bitmap.take()
            {
                unverified |= &coverage - &known;
                segment.fragment_bitmap = Some(coverage & &known);
            }
        }
        sources.push(segment);
    }
    Ok((sources, unverified))
}

pub(super) struct ValidatedBuild {
    snapshot: Arc<Snapshot<Dataset>>,
    pub(super) physical: RoaringBitmap,
    recorded_version: u64,
    allow_legacy_coverage: bool,
}

pub(super) fn is_zoned_details(details: Option<&prost_types::Any>) -> bool {
    details.is_some_and(|details| {
        details.type_url.ends_with("ZoneMapIndexDetails")
            || details.type_url.ends_with("BloomFilterIndexDetails")
    })
}

pub(super) fn is_zoned_segment(segment: &IndexMetadata) -> bool {
    is_zoned_details(segment.index_details.as_deref())
}

pub(super) fn uses_build_receipt(segment: &IndexMetadata) -> bool {
    segment_has_btree_details(segment) || is_zoned_segment(segment)
}

/// Whether a tagged ZoneMap/BloomFilter merge should defer an older receipt on
/// retired fragments to the merge kernel's own translation refusal.
pub(super) async fn tagged_zoned_merge_will_refuse(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    record: &StagedCoverageRecord,
) -> Result<bool> {
    if !is_zoned_segment(segment) || record.snapshot_version > dataset.manifest.version {
        return Ok(false);
    }
    let live_fragments = dataset.load_fragment_bitmap().await?;
    if record
        .fragments
        .iter()
        .any(|id| live_fragments.contains(*id))
    {
        return Ok(false);
    }
    let mut candidate = segment.clone();
    candidate.fragment_bitmap = Some(coverage.clone());
    Ok(matches!(
        frag_reuse::plan_staged_segments(dataset, std::slice::from_ref(&candidate))
            .await?
            .and_then(|mut plans| plans.remove(&segment.uuid)),
        Some(SegmentRemappingPlan::Translate { .. })
    ))
}

pub(super) async fn stored_zone_fragments(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<RoaringBitmap>> {
    use crate::dataset::index::LanceIndexStoreExt;
    use arrow_array::{cast::AsArray, types::UInt64Type};
    use lance_index::scalar::bloomfilter::read_bloomfilter_zone_fragments;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::zonemap::{ZoneMapIndex, ZoneMapIndexVersion};

    if segment_has_zonemap_details(segment) {
        let version = ZoneMapIndexVersion::from_metadata(segment.index_version as u32)?;
        let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
        let zones =
            ZoneMapIndex::load_zone_statistics(&store, version, &segment.local_fragment_aliases)
                .await?;
        let fragments = zones["fragment_id"]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        return Ok(Some(fragments));
    }
    if segment_has_bloomfilter_details(segment) {
        let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
        let mut fragments = read_bloomfilter_zone_fragments(&store).await?;
        if !segment.local_fragment_aliases.is_empty() {
            fragments = fragments
                .into_iter()
                .map(|id| {
                    segment
                        .local_fragment_aliases
                        .get(&id)
                        .copied()
                        .unwrap_or(id)
                })
                .collect();
        }
        return Ok(Some(fragments));
    }
    Ok(None)
}

pub(super) async fn validate_build(
    dataset: &Dataset,
    segment: &IndexMetadata,
    receipt: Option<(StagedCoverageRecord, Option<Arc<Dataset>>)>,
    mode: StagedCoverageMode,
) -> Result<Option<ValidatedBuild>> {
    let Some((record, snapshot)) = receipt else {
        return Ok(None);
    };
    if record.snapshot_version < segment.dataset_version {
        return Ok(None);
    }
    let watermark = match mode {
        StagedCoverageMode::Merge if record.snapshot_version == segment.dataset_version => {
            mode.overlay_watermark(segment)
        }
        _ => None,
    };
    validate_build_from_record(dataset, segment, record, snapshot, watermark).await
}

async fn validate_build_from_record(
    dataset: &Dataset,
    segment: &IndexMetadata,
    record: StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
    overlay_watermark: Option<u64>,
) -> Result<Option<ValidatedBuild>> {
    let Some((built, physical)) = validate_staged_coverage_record(
        dataset,
        segment,
        &record,
        snapshot,
        None,
        overlay_watermark,
    )
    .await?
    else {
        return Ok(None);
    };
    let physical = physical_coverage(dataset, segment, physical, &built).await?;
    Ok(Some(ValidatedBuild {
        recorded_version: record.snapshot_version,
        allow_legacy_coverage: built.version_id() == record.snapshot_version
            && record
                .original_watermark()
                .is_none_or(|version| version == segment.dataset_version),
        snapshot: Arc::new(Snapshot::new(built).await?),
        physical,
    }))
}

pub(super) async fn physical_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
    mut physical: RoaringBitmap,
    built: &Dataset,
) -> Result<RoaringBitmap> {
    if let Some(zones) = stored_zone_fragments(dataset, segment).await? {
        let empty_live: RoaringBitmap = built
            .load_all_fragments()
            .await?
            .iter()
            .filter(|fragment| fragment.num_rows() == Some(0))
            .map(|fragment| fragment.id as u32)
            .collect();
        physical &= zones | empty_live;
    }
    Ok(physical)
}

impl ValidatedBuild {
    fn fresh_at_build(&self, segment: &IndexMetadata, physical: &RoaringBitmap) -> RoaringBitmap {
        self.fresh_at_version(segment, physical, segment.dataset_version)
    }

    fn fresh_at_version(
        &self,
        segment: &IndexMetadata,
        physical: &RoaringBitmap,
        watermark: u64,
    ) -> RoaringBitmap {
        let fields: Vec<_> = segment
            .fields
            .iter()
            .chain(&segment.covering_fields)
            .copied()
            .collect();
        // A merge can copy entries behind an overlay that was masked at
        // query time. Compact can fold that overlay into the base data.
        physical
            .iter()
            .filter(|id| {
                self.snapshot.fragment(*id).is_some_and(|fragment| {
                    !has_overlay_newer_than(
                        fragment,
                        watermark,
                        &fields,
                        &self.snapshot.manifest().schema,
                    )
                })
            })
            .collect()
    }
}

/// Anchor a restamped segment at its validated receipt snapshot, or mark its
/// coverage unverified when the receipt cannot prove that snapshot.
pub(super) async fn add_restamped_build_sources(
    dataset: &Dataset,
    mut segment: IndexMetadata,
    record: StagedCoverageRecord,
    snapshot: Option<Arc<Dataset>>,
    sources: &mut Vec<IndexMetadata>,
    unverified: &mut RoaringBitmap,
) -> Result<()> {
    let Some(coverage) = segment.fragment_bitmap.as_ref().cloned() else {
        return Ok(());
    };
    let Some(build) = validate_build_from_record(dataset, &segment, record, snapshot, None).await?
    else {
        *unverified |= &coverage;
        segment.fragment_bitmap = Some(RoaringBitmap::new());
        sources.push(segment);
        return Ok(());
    };
    let build_version = build.snapshot.manifest().version;
    let physical = &coverage & &build.physical;
    let anchored = build.fresh_at_version(&segment, &physical, build_version);
    *unverified |= &coverage - &anchored;
    segment.dataset_version = build_version;
    segment.fragment_bitmap = Some(anchored);
    sources.push(segment);
    Ok(())
}

/// Anchor only the physical coverage named by the receipt. Replay unproven
/// contributions alongside verified ones so a shared destination stays stale.
pub(super) fn add_build_sources(
    mut segment: IndexMetadata,
    build: Option<ValidatedBuild>,
    sources: &mut Vec<IndexMetadata>,
    unverified: &mut RoaringBitmap,
) {
    let (Some(build), Some(coverage)) = (build, segment.fragment_bitmap.as_ref()) else {
        sources.push(segment);
        return;
    };
    let physical = coverage & &build.physical;
    // Direct builds have no older postings. Recovery already compared the
    // recorded inputs, allowing only overlays the merge can refresh.
    let anchored = if build.recorded_version == segment.dataset_version {
        physical.clone()
    } else {
        build.fresh_at_build(&segment, &physical)
    };
    *unverified |= &physical - &anchored;
    let legacy = coverage - &physical;
    if !build.allow_legacy_coverage {
        // A substitute snapshot or a caller-supplied earlier version cannot
        // prove membership for fragments absent from the build record.
        *unverified |= legacy;
    } else if !legacy.is_empty() {
        let mut legacy_source = segment.clone();
        legacy_source.fragment_bitmap = Some(legacy);
        sources.push(legacy_source);
    }
    // The replay opens build snapshots on demand and can evict them after
    // their final use. Retain only the version and fragment evidence here.
    segment.dataset_version = build.snapshot.manifest().version;
    segment.fragment_bitmap = Some(anchored);
    sources.push(segment);
}

pub(super) fn destinations_since(
    reuse: &CompactFragReuseIndex,
    version: u64,
) -> impl Iterator<Item = u32> + '_ {
    reuse
        .details
        .versions
        .iter()
        .filter(move |entry| entry.dataset_version >= version)
        .flat_map(|entry| &entry.groups)
        .flat_map(|group| group.new_frags.iter().map(|fragment| fragment.id as u32))
}

/// Keep pre-compaction fragment IDs for finalized staged files that can still
/// serve their translated rows. The live bitmap used to plan publication is
/// derived separately, just as it is when opening a v0 index.
pub(in crate::index) async fn restore_staged_v0_sources(
    dataset: &Dataset,
    reuse: &CompactFragReuseIndex,
    retired_by_segment: &HashMap<Uuid, RoaringBitmap>,
    segments: &mut [IndexMetadata],
) -> Result<bool> {
    let live_fragments = dataset.load_fragment_bitmap().await?;
    let live = live_fragments.as_ref();
    let mut restored = false;
    let mut history = None;
    for segment in segments {
        let (Some(retired), Some(coverage)) = (
            retired_by_segment.get(&segment.uuid),
            segment.fragment_bitmap.as_ref(),
        ) else {
            continue;
        };
        if !coverage.is_subset(live) || !supports_v0_translation(dataset, segment).await? {
            // The already-registered recovery path may have supplied its own
            // source IDs. Do not extend those using a separate proof.
            continue;
        }
        let Some(build) = validate_build(
            dataset,
            segment,
            read_staged_coverage_record(dataset, segment).await?,
            StagedCoverageMode::Commit,
        )
        .await?
        else {
            continue;
        };
        let build_version = build.snapshot.manifest().version;
        let sources = build.fresh_at_build(segment, &(retired & &build.physical));
        drop(build);
        if sources.is_empty() {
            continue;
        }

        // A merge's published watermark can precede the snapshot that supplied
        // its values. Only the validated receipt can anchor the first hop.
        let mut proof = segment.clone();
        proof.dataset_version = build_version;
        proof.fragment_bitmap = Some(sources.clone());
        let history = match &mut history {
            Some(history) => history,
            slot => slot.insert(History::new(dataset).await?),
        };
        let fresh = fresh_fragments_in_history(history, reuse, &[proof]).await?;
        let sources = sources_with_fresh_destinations(
            &reuse.details.versions,
            &sources,
            build_version,
            &fresh,
        );
        if sources.is_empty() {
            continue;
        }
        let mut destinations = sources.clone();
        reuse.remap_fragment_bitmap_for_index(&mut destinations, &segment.name)?;
        if destinations.is_empty()
            || !destinations.is_subset(&fresh)
            || !destinations.is_disjoint(coverage)
        {
            continue;
        }

        segment.fragment_bitmap = Some(coverage | &sources);
        restored = true;
    }
    Ok(restored)
}

struct HistoricalSource {
    position: usize,
    unresolved: RoaringBitmap,
    built: RoaringBitmap,
}

impl HistoricalSource {
    fn needs_version(&self, source: &IndexMetadata, version: &FragReuseVersion) -> bool {
        if version.dataset_version < source.dataset_version {
            return false;
        }
        // A physical BTree listing only needs the rewrite that retired its sources.
        !self.unresolved.is_empty()
            || source.fragment_bitmap.as_ref().is_some_and(|claimed| {
                version.groups.iter().any(|group| {
                    group
                        .old_frags
                        .iter()
                        .any(|fragment| claimed.contains(fragment.id as u32))
                })
            })
    }
}

/// Recover physical coverage for saved listings before admitting addresses from their files.
pub(super) async fn restore_v0_merge_coverage(
    dataset: &Dataset,
    sources: &mut [IndexMetadata],
    registered: &[IndexMetadata],
    reuse: &CompactFragReuseIndex,
    entries: &mut [Option<IndexMetadata>],
) -> Result<()> {
    let pending = prepare_merge_sources(dataset, sources, registered, reuse, entries).await?;
    if !pending.is_empty() {
        restore_historical_sources(
            &mut History::new(dataset).await?,
            reuse,
            pending,
            sources,
            entries,
        )
        .await?;
    }
    Ok(())
}

async fn prepare_merge_sources(
    dataset: &Dataset,
    sources: &mut [IndexMetadata],
    registered: &[IndexMetadata],
    reuse: &CompactFragReuseIndex,
    entries: &mut [Option<IndexMetadata>],
) -> Result<Vec<HistoricalSource>> {
    let mut pending = Vec::new();
    for (position, source) in sources.iter_mut().enumerate() {
        if let Some(lookup) = prepare_merge_source(
            dataset,
            source,
            registered,
            reuse,
            position,
            &mut entries[position],
        )
        .await?
        {
            pending.push(lookup);
        }
    }
    Ok(pending)
}

async fn prepare_merge_source(
    dataset: &Dataset,
    source: &mut IndexMetadata,
    registered: &[IndexMetadata],
    reuse: &CompactFragReuseIndex,
    position: usize,
    entry: &mut Option<IndexMetadata>,
) -> Result<Option<HistoricalSource>> {
    let Some(claimed) = &source.fragment_bitmap else {
        return Ok(None);
    };
    let live_fragments = dataset.load_fragment_bitmap().await?;
    let versions = &reuse.details.versions;
    let mut projected: RoaringBitmap = destinations_since(reuse, source.dataset_version).collect();
    let was_physical = claimed.is_disjoint(&projected);
    if was_physical
        && (!segment_has_btree_details(source) || claimed.is_subset(live_fragments.as_ref()))
    {
        return Ok(None);
    }
    let stored = registered
        .iter()
        .find(|stored| matches_merge_source(stored, source));
    if was_physical && stored.is_some() {
        return Ok(None);
    }
    let physical = stored.and_then(|stored| stored.fragment_bitmap.as_ref());
    if let Some(physical) = physical
        && physical.is_disjoint(&projected)
        && let Some(restored) = restore_v0_merge_sources(versions, physical, claimed, &projected)
    {
        source.fragment_bitmap = Some(restored);
        return Ok(None);
    }
    // The declared version can belong to an older input of a staged merge
    // whose output files physically contain later fragments.
    let mut built = RoaringBitmap::new();
    if !was_physical
        && source.local_fragment_aliases.is_empty()
        && let Some(build) = validate_build(
            dataset,
            source,
            read_staged_coverage_record(dataset, source).await?,
            StagedCoverageMode::Merge,
        )
        .await?
    {
        built = build.physical;
        projected -= &built;
    }
    if let Some(physical) = physical
        && source.local_fragment_aliases.is_empty()
        && segment_has_zonemap_details(source)
    {
        // A legacy registered bitmap can contain projection bits. Only
        // direct file verification can recover them without a receipt.
        let ambiguous = claimed & &projected & physical & live_fragments.as_ref();
        if !ambiguous.is_empty() {
            projected -=
                crate::index::scalar::zonemap::verify_staged_coverage(dataset, source, &ambiguous)
                    .await?;
        }
    }
    if !was_physical && claimed.is_disjoint(&projected) {
        return Ok(None);
    }

    if let Some(physical) = physical
        && let Some(restored) = restore_v0_merge_sources(versions, physical, claimed, &projected)
    {
        source.fragment_bitmap = Some(restored);
        return Ok(None);
    }
    if let Some(stored) = stored
        && let Some((restored, physical_entry)) =
            recover_zoned_v0_sources(dataset, source, stored, reuse, claimed, &projected).await?
    {
        source.fragment_bitmap = Some(restored);
        *entry = Some(physical_entry);
        return Ok(None);
    }
    let unresolved = claimed & &projected;
    if stored.is_none() {
        // Keep only this source's evidence, not a copy of all rewrite destinations per source.
        return Ok(Some(HistoricalSource {
            position,
            unresolved,
            built,
        }));
    }
    Err(unresolved_projection(dataset, source, &unresolved))
}

fn unresolved_projection(
    dataset: &Dataset,
    source: &IndexMetadata,
    unresolved: &RoaringBitmap,
) -> Error {
    Error::invalid_input(format!(
        "Cannot recover physical coverage for projected fragments {unresolved:?} of index segment {}. Rebuild it from version {}",
        source.uuid,
        dataset.version_id(),
    ))
}

/// Drop and replacement remove the current entry without removing its files.
/// Check all pending sources against each pre-rewrite listing before releasing it.
async fn restore_historical_sources(
    history: &mut History<'_, Dataset>,
    reuse: &CompactFragReuseIndex,
    mut pending: Vec<HistoricalSource>,
    sources: &mut [IndexMetadata],
    entries: &mut [Option<IndexMetadata>],
) -> Result<()> {
    let dataset = history.table;
    let mut candidates = Vec::with_capacity(pending.len());
    for version in &reuse.details.versions {
        candidates.clear();
        for (i, lookup) in pending.iter().enumerate() {
            if lookup.needs_version(&sources[lookup.position], version) {
                candidates.push(i);
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let Some(prior) = history.at(version.dataset_version).await? else {
            continue;
        };
        let indices = prior
            .table
            .table_view()
            .to_table()
            .load_index_metadata()
            .await?;
        if version.dataset_version != dataset.version_id() {
            history.snapshots.remove(&version.dataset_version);
        }
        for &i in &candidates {
            let lookup = &pending[i];
            let source = &mut sources[lookup.position];
            let Some(claimed) = &source.fragment_bitmap else {
                continue;
            };
            let Some(original) = indices.iter().find(|original| {
                original.base_id.is_none() && matches_merge_source(original, source)
            }) else {
                continue;
            };
            let mut projected: RoaringBitmap =
                destinations_since(reuse, source.dataset_version).collect();
            projected -= &lookup.built;
            if let Some(physical) = original.fragment_bitmap.as_ref()
                && let Some(restored) =
                    restore_v0_merge_sources(&reuse.details.versions, physical, claimed, &projected)
            {
                source.fragment_bitmap = Some(restored);
                entries[lookup.position] = Some(original.clone());
            } else if let Some((restored, physical_entry)) =
                recover_zoned_v0_sources(dataset, source, original, reuse, claimed, &projected)
                    .await?
            {
                source.fragment_bitmap = Some(restored);
                entries[lookup.position] = Some(physical_entry);
            }
        }
        pending.retain(|lookup| entries[lookup.position].is_none());
        if pending.is_empty() {
            break;
        }
    }
    if let Some(lookup) = pending.iter().find(|lookup| !lookup.unresolved.is_empty()) {
        return Err(unresolved_projection(
            dataset,
            &sources[lookup.position],
            &lookup.unresolved,
        ));
    }
    Ok(())
}

async fn recover_zoned_v0_sources(
    dataset: &Dataset,
    source: &IndexMetadata,
    registered_entry: &IndexMetadata,
    reuse: &CompactFragReuseIndex,
    claimed: &RoaringBitmap,
    projected: &RoaringBitmap,
) -> Result<Option<(RoaringBitmap, IndexMetadata)>> {
    let Some(stored_bitmap) = registered_entry.fragment_bitmap.as_ref() else {
        return Ok(None);
    };
    let Some(zones) = stored_zone_fragments(dataset, source).await? else {
        return Ok(None);
    };
    let empty_live: RoaringBitmap = dataset
        .load_all_fragments()
        .await?
        .iter()
        .filter(|fragment| fragment.num_rows() == Some(0))
        .map(|fragment| fragment.id as u32)
        .collect();
    let physical = &zones | &(stored_bitmap & &empty_live);
    let Some(restored) =
        restore_v0_merge_sources(&reuse.details.versions, &physical, claimed, projected)
    else {
        return Ok(None);
    };
    let mut remapped_restored = restored.clone();
    reuse.remap_fragment_bitmap_for_index(&mut remapped_restored, &source.name)?;
    let mut remapped_stored = stored_bitmap.clone();
    reuse.remap_fragment_bitmap_for_index(&mut remapped_stored, &registered_entry.name)?;
    if !remapped_restored.is_subset(&remapped_stored) {
        return Ok(None);
    }
    let mut physical_entry = registered_entry.clone();
    physical_entry.fragment_bitmap = Some(physical);
    Ok(Some((restored, physical_entry)))
}

fn restore_v0_merge_sources(
    versions: &[FragReuseVersion],
    physical: &RoaringBitmap,
    claimed: &RoaringBitmap,
    projected: &RoaringBitmap,
) -> Option<RoaringBitmap> {
    // Stored coverage can itself retain projected IDs after only some of a
    // rewrite group's destinations survive. These cannot prove physical rows.
    let mut reachable = physical - projected;
    let mut applied = Vec::new();
    for group in versions.iter().flat_map(|version| &version.groups) {
        let sources: RoaringBitmap = group
            .old_frags
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        if reachable.is_disjoint(&sources) {
            continue;
        }
        let covers_sources = sources.is_subset(&reachable);
        reachable -= &sources;
        // A partial source group cannot claim its destinations.
        if covers_sources {
            let destinations: RoaringBitmap = group
                .new_frags
                .iter()
                .map(|fragment| fragment.id as u32)
                .collect();
            let projected_only = &destinations - &reachable;
            reachable |= &destinations;
            applied.push((sources, destinations, projected_only));
        }
    }

    let mut restored = claimed.clone();
    for (sources, destinations, projected_only) in applied.into_iter().rev() {
        // Replacing just some destinations with all their sources could
        // reintroduce coverage the caller withdrew.
        if !projected_only.is_empty() && destinations.is_subset(&restored) {
            restored -= projected_only;
            restored |= sources;
        }
    }
    restored.is_disjoint(projected).then_some(restored)
}

async fn supports_v0_translation(dataset: &Dataset, segment: &IndexMetadata) -> Result<bool> {
    if !index_is_usable(segment)
        || segment.index_version < 0
        || (dataset.manifest.uses_stable_row_ids() && is_hidden_by_frag_reuse(segment))
    {
        return Ok(false);
    }
    let Some(details) = segment.index_details.as_deref() else {
        return Ok(false);
    };
    let kind = IndexDetailsType::from_url(&details.type_url);
    match kind {
        Some(IndexDetailsType::Inverted) => {
            // The partitioned loader translates row addresses and keeps document
            // metadata aligned. The unpartitioned loader cannot do so.
            inverted_supports_batch_remapping(dataset, segment).await
        }
        Some(IndexDetailsType::Vector) => {
            // The modern vector-file dispatch only opens native IVF types and
            // passes the v0 remapper to their storage; legacy dispatch is mixed.
            vector_supports_batch_remapping(dataset, segment).await
        }
        Some(IndexDetailsType::Json) => {
            let Ok(json) = JsonIndexDetails::decode(details.value.as_slice()) else {
                return Ok(false);
            };
            Ok(json.target_details.as_ref().is_some_and(|target| {
                !matches!(
                    IndexDetailsType::from_url(&target.type_url),
                    Some(
                        IndexDetailsType::Json
                            | IndexDetailsType::Vector
                            | IndexDetailsType::Inverted
                    )
                ) && SCALAR_INDEX_PLUGIN_REGISTRY
                    .get_plugin_by_details(target)
                    .is_ok_and(|plugin| {
                        plugin.supports_staged_v0_translation()
                            && json.effective_target_version(target) <= plugin.version()
                    })
            }))
        }
        _ => Ok(SCALAR_INDEX_PLUGIN_REGISTRY
            .get_plugin_by_details(details)
            .is_ok_and(|plugin| plugin.supports_staged_v0_translation())),
    }
}

/// V0 projects one segment at a time. Its bitmap can represent all of a
/// rewrite group's outputs or none. A later group can join earlier groups, so
/// if one branch lacks proof every source connected to it must be withdrawn.
fn sources_with_fresh_destinations(
    versions: &[FragReuseVersion],
    sources: &RoaringBitmap,
    build_version: u64,
    fresh: &RoaringBitmap,
) -> RoaringBitmap {
    let mut projected = sources.clone();
    let mut connected: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut unproven = Vec::new();
    for version in versions {
        for group in &version.groups {
            let mut present = group
                .old_frags
                .iter()
                .map(|fragment| fragment.id as u32)
                .filter(|id| projected.remove(*id))
                .collect::<Vec<_>>();
            let Some(root) = present.pop() else {
                continue;
            };
            if present.len() + 1 != group.old_frags.len()
                || version.dataset_version < build_version
                || group.new_frags.is_empty()
            {
                unproven.push(root);
                unproven.extend(present);
                continue;
            }
            for output in &group.new_frags {
                let output = output.id as u32;
                projected.insert(output);
                present.push(output);
            }
            for id in present {
                connected.entry(root).or_default().push(id);
                connected.entry(id).or_default().push(root);
            }
        }
    }
    // A source untouched by the recorded groups also ends here, where it
    // cannot be fresh because it is retired.
    unproven.extend(&projected - fresh);
    let mut withdrawn = RoaringBitmap::new();
    while let Some(id) = unproven.pop() {
        if withdrawn.insert(id)
            && let Some(neighbors) = connected.remove(&id)
        {
            unproven.extend(neighbors);
        }
    }
    sources - &withdrawn
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::DatasetIndexExt;
    use crate::index::tests::support::write_two_int_column_dataset;
    use crate::utils::test::stage_index_segments;
    use lance_index::IndexType;
    use lance_index::frag_reuse::{FragDigest, FragReuseGroup, FragReuseIndexDetails};
    use lance_index::scalar::ScalarIndexParams;
    use rstest::rstest;

    fn group(old: &[u64], new: &[u64]) -> FragReuseGroup {
        let digests = |ids: &[u64]| {
            ids.iter()
                .map(|&id| FragDigest {
                    id,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                })
                .collect()
        };
        FragReuseGroup {
            changed_row_addrs: Vec::new(),
            old_frags: digests(old),
            new_frags: digests(new),
        }
    }

    #[tokio::test]
    async fn test_v0_merge_releases_historical_snapshots() -> Result<()> {
        let mut dataset = write_two_int_column_dataset("memory://", 4).await;
        let params = ScalarIndexParams::default();
        let staged = stage_index_segments(
            &mut dataset,
            "id",
            IndexType::BTree,
            &params,
            "idx",
            vec![0, 1],
        )
        .await;
        let build = dataset.version_id();
        dataset
            .commit_existing_index_segments("idx", "id", staged)
            .await?;
        let registered = dataset.version_id();
        let originals = dataset.load_indices_by_name("idx").await?;
        assert_eq!(originals.len(), 2);
        dataset.drop_index("idx").await?;

        // Both saved projections need the second listing to recover their original fragments.
        let versions = vec![
            FragReuseVersion {
                dataset_version: build,
                groups: vec![group(&[2], &[3])],
            },
            FragReuseVersion {
                dataset_version: registered,
                groups: vec![group(&[0], &[10]), group(&[1], &[11])],
            },
        ];
        let reuse = CompactFragReuseIndex::from_row_id_maps(
            Uuid::new_v4(),
            vec![],
            FragReuseIndexDetails { versions },
        );
        let mut saved = originals.clone();
        for source in &mut saved {
            reuse.remap_fragment_bitmap(source.fragment_bitmap.as_mut().unwrap())?;
        }
        let mut entries = vec![None; saved.len()];
        let pending =
            prepare_merge_sources(&dataset, &mut saved, &[], &reuse, &mut entries).await?;
        let mut history = History::new(&dataset).await?;
        restore_historical_sources(&mut history, &reuse, pending, &mut saved, &mut entries).await?;
        assert_eq!(saved, originals);
        assert_eq!(history.peak_snapshots, 2);
        assert_eq!(history.snapshots.len(), 1);
        Ok(())
    }

    #[rstest]
    #[case::saved_projection(&[0, 1, 2], &[10, 11, 2], Some(&[0, 1, 2][..]))]
    #[case::selected_group(&[0, 1, 2], &[10, 11], Some(&[0, 1][..]))]
    #[case::current_projection(&[0, 1, 2], &[10, 20], Some(&[0, 1, 2][..]))]
    #[case::split_destination(&[0, 1, 2], &[10], None)]
    #[case::missing_source(&[0, 2], &[10, 11], None)]
    fn test_v0_merge_restores_only_complete_selected_sources(
        #[case] physical: &[u32],
        #[case] claimed: &[u32],
        #[case] expected: Option<&[u32]>,
    ) {
        let versions = [
            FragReuseVersion {
                dataset_version: 2,
                groups: vec![group(&[0, 1], &[10, 11])],
            },
            FragReuseVersion {
                dataset_version: 4,
                groups: vec![group(&[2, 11], &[20])],
            },
        ];
        assert_eq!(
            restore_v0_merge_sources(
                &versions,
                &physical.iter().copied().collect(),
                &claimed.iter().copied().collect(),
                &RoaringBitmap::from_iter([10, 11, 20]),
            ),
            expected.map(|ids| ids.iter().copied().collect()),
        );
    }

    #[rstest]
    #[case::fully_covered(&[0, 1, 2, 3], &[10, 13, 20], &[0, 1, 2, 3])]
    #[case::stale_output(&[0, 1, 2, 3], &[13, 20], &[3])]
    #[case::split_group(&[0, 2, 3], &[10, 13, 20], &[3])]
    #[case::missing_move(&[0, 1, 2, 3, 4], &[10, 13, 20], &[0, 1, 2, 3])]
    fn test_v0_recovers_only_complete_fresh_components(
        #[case] sources: &[u32],
        #[case] fresh: &[u32],
        #[case] expected: &[u32],
    ) {
        let versions = [
            FragReuseVersion {
                dataset_version: 2,
                groups: vec![
                    group(&[0, 1], &[10, 11]),
                    group(&[2], &[12]),
                    group(&[3], &[13]),
                ],
            },
            FragReuseVersion {
                dataset_version: 4,
                groups: vec![group(&[11, 12], &[20])],
            },
        ];
        assert_eq!(
            sources_with_fresh_destinations(
                &versions,
                &sources.iter().copied().collect(),
                1,
                &fresh.iter().copied().collect(),
            ),
            expected.iter().copied().collect::<RoaringBitmap>(),
        );
    }
}
