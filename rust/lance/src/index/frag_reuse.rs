// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::Dataset;
#[doc(hidden)]
pub use crate::index::append::fragment_reuse_details_affect_segment;
#[doc(hidden)]
pub use crate::index::frag_reuse_reader::segment_plans_for_ledger;
use crate::index::frag_reuse_reader::{CoverageMembership, SegmentOwnership, SegmentPlanParts};
use crate::index::frag_reuse_v0_cache::{
    V0HistoryDigests, V0HistoryDigestsKey, v0_segment_cache_id,
};
#[doc(hidden)]
pub use crate::index::frag_reuse_with_stable_row_ids::{
    ensure_frag_reuse_recording_allowed, is_hidden_by_frag_reuse,
};
use lance_core::Error;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_index::frag_reuse::{
    CompactFragReuseIndex, CompactFragReuseIndexHandle, FRAG_REUSE_INDEX_NAME,
    FragReuseIndexDetails,
};
#[cfg(test)]
use lance_index::frag_reuse::{FragReuseGroup, FragReuseVersion};
use lance_index::scalar::{BatchRowIdRemapper, MetricsCollector, RowIdRemapper};
#[cfg(test)]
use lance_table::format::pb::FragmentReuseIndexDetails;
use lance_table::format::pb::fragment_reuse_index_details::{self as pb_fri};
#[cfg(test)]
use lance_table::format::pb::fragment_reuse_index_details::{Content, InlineContent};
use lance_table::format::{IndexDetailsType, IndexMetadata};
use lance_table_runtime::frag_reuse as table_fri;
#[cfg(test)]
use table_fri::{AddedRecords, encode_length_delimited_field, records_added_since};
pub(crate) use table_fri::{decode_frag_reuse_ledger_from_content, extract_raw_frag_reuse_content};

#[cfg(test)]
use lance_io::storage::Path;
#[cfg(test)]
use lance_table::transaction::RewriteGroup;
#[cfg(test)]
use prost::Message;
use roaring::RoaringBitmap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

mod pruning;
pub(crate) use pruning::ScopedPruningIndices;

/// The remapper resolved for one index open.
///
/// The FRI version picks the interface and the segment's need picks the
/// behavior: `V0` feeds the pre-existing synchronous consumers exactly as
/// before tagged histories existed; `V1Identity` carries no remapper at all
/// (the segment's rows are untouched, so the plugin's original load path
/// applies); `V1Translate` feeds the additive `*_with_remapping` entry points
/// that may await row-map reads.
#[derive(Clone)]
pub(crate) enum ResolvedRemapping {
    /// A v0 FRI mapping served by the compact in-memory handle.
    V0 {
        remapper: Arc<dyn RowIdRemapper>,
        /// See [`v0_segment_cache_id`].
        cache_id: Option<Uuid>,
    },
    /// A tagged history under which this segment's rows are unchanged.
    V1Identity,
    /// A tagged-history mapping whose payload may need asynchronous reads.
    V1Translate {
        remapper: Arc<dyn BatchRowIdRemapper>,
        /// The segment's translation identity (see
        /// [`super::frag_reuse_reader::FragmentReuseIndex::translation_fingerprint`]).
        fingerprint: [u8; 32],
    },
}

impl std::fmt::Debug for ResolvedRemapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::V0 { cache_id, .. } => f
                .debug_struct("V0")
                .field("cache_id", cache_id)
                .finish_non_exhaustive(),
            Self::V1Identity => f.debug_tuple("V1Identity").finish(),
            Self::V1Translate { remapper, .. } => {
                f.debug_tuple("V1Translate").field(remapper).finish()
            }
        }
    }
}

pub(crate) fn v0_cache_identity(dataset: &Dataset, entry: &IndexMetadata) -> Uuid {
    lance_table_runtime::frag_reuse::v0_cache_identity(&dataset.manifest, entry)
}

/// The FRI identity that belongs in an index's cache namespace, if any.
///
/// Only a v0 history is applied while the index is decoded (its remapper is
/// handed to the plugin's load path), so only then does the history, by
/// [`v0_segment_cache_id`], identify cached content. Under a tagged history the
/// FRI is deliberately left out: every rewrite and trim mints a new UUID, even
/// for transitions a segment never touches, and the translated namespace from
/// [`scoped_index_cache`] already carries the segment's own translation
/// identity.
pub(crate) fn fri_cache_id(resolved: &Option<(Uuid, ResolvedRemapping)>) -> Option<&Uuid> {
    match resolved {
        Some((_, ResolvedRemapping::V0 { cache_id, .. })) => cache_id.as_ref(),
        _ => None,
    }
}

/// Scope the dataset-level index cache for one resolved remapping.
///
/// This owns the single cache-scoping rule, which classifies cached objects
/// by what they depend on rather than by snapshot:
///
/// * Content decoded without translation (an identity segment under a
///   tagged history, a v0 history, no history) depends only on the index
///   file, so it lives in the plain per-index namespace and an append or an
///   unrelated rewrite never cold-starts it.
/// * Content that embeds translated addresses (pages, postings, partitions
///   loaded through a `V1Translate` remapper) depends on the segment's
///   translation state, so it lives under a namespace named by the segment's
///   translation fingerprint. The entry goes cold exactly when that state
///   changes: a transition on the segment's path trimmed or replaced, a
///   fragment on its path dropped from the manifest, a sibling taking direct
///   ownership of one of its destinations. An append, a row-level delete, or
///   a rewrite of fragments the segment never covered leaves the fingerprint,
///   and the entry, in place.
///
/// Soundness rests on the fingerprint covering every input of
/// `remap_row_ids_excluding` (see `translation_fingerprint`); cached
/// translated objects hold the `FragmentReuseIndex` they were filled with, so
/// a stale one must never be served under a changed state.
pub(crate) fn scoped_index_cache(
    dataset: &Dataset,
    resolved: &Option<(Uuid, ResolvedRemapping)>,
) -> crate::session::index_caches::DSIndexCache {
    crate::session::index_caches::DSIndexCache(match resolved {
        Some((_, ResolvedRemapping::V1Translate { fingerprint, .. })) => dataset
            .index_cache
            .with_key_prefix(&translated_namespace(fingerprint)),
        _ => dataset.index_cache.0.clone(),
    })
}

/// The cache namespace of translated content for one translation identity.
fn translated_namespace(fingerprint: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut prefix = String::with_capacity("fri-xlat/".len() + 2 * fingerprint.len());
    prefix.push_str("fri-xlat/");
    for byte in fingerprint {
        write!(prefix, "{byte:02x}").expect("writing to a String cannot fail");
    }
    prefix
}

/// Why a segment is being opened. A query takes its segments from the
/// listing and must never see one the tagged reader excluded (it derives no
/// coverage for it, so nothing scheduled a scan of its rows); maintenance
/// opens by uuid to rebuild or replace a segment and reads such a segment as
/// contributing nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenPurpose {
    Query,
    Maintenance,
}

/// The translation inputs one segment needs under fragment reuse.
#[derive(Clone, Debug)]
pub(crate) enum SegmentRemappingPlan {
    /// Limit a v0 merge input to the physical fragments its files still cover.
    V0Merge(RoaringBitmap),
    /// The segment's stored coverage cannot intersect any rewritten path.
    Identity,
    /// The rewritten query coverage plus the fragments owned by other
    /// selected sibling segments of the same logical index, and the
    /// translation identity derived from them.
    Translate {
        coverage: RoaringBitmap,
        excluded_fragments: RoaringBitmap,
        /// Which stored rows the segment may translate, from its manifest
        /// bitmap; `None` without one (a staged segment), which admits every
        /// resolved row.
        ownership: Option<SegmentOwnership>,
        fingerprint: [u8; 32],
        /// Set only for a staged source that is not registered in the
        /// manifest and whose derived coverage lies within its own declared
        /// live coverage: the addresses its file stores on that coverage are
        /// then already current, and the remapper reports those fragments as
        /// unchanged.
        keeps_live_addresses: bool,
    },
    /// Committed metadata exists but the reader derives no query coverage
    /// for this segment; the reason decides what maintenance may do with it.
    MissingCoverage(MissingCoverageReason),
}

/// The cache identity of a `Translate` plan. A plan that keeps live addresses
/// opens an object that answers differently from one that does not, so it
/// gets its own identity; every other plan keeps the translation fingerprint
/// as it is.
fn plan_fingerprint(translation: [u8; 32], keeps_live_addresses: bool) -> [u8; 32] {
    if !keeps_live_addresses {
        return translation;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fri-translation/keeps-live-addresses");
    hasher.update(&translation);
    *hasher.finalize().as_bytes()
}

/// Why the reader derives no coverage for a registered segment. Queries
/// refuse every kind by uuid (the listing excludes the segment, so no scan
/// was scheduled for its rows); maintenance consumes the reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MissingCoverageReason {
    /// The stored bitmap is empty: every fragment the segment covered was
    /// withdrawn (an in-place rewrite), or it is a deferred definition.
    /// Maintenance reads it as an empty translation and replaces it.
    Withdrawn,
    /// The backtrack derives nothing from a non-empty bitmap: newer siblings
    /// own its direct coverage (superseded), or a destination lacks
    /// contributing sources. Maintenance reads it as an empty translation.
    NoDerivedCoverage,
    /// This build cannot translate the segment: its type has no batch
    /// remapper, its coverage is unknown (no stored bitmap), or the history
    /// carries transitions this build cannot interpret. Maintenance skips it.
    Unsupported,
    /// The stored metadata cannot be interpreted (no or undecodable index
    /// details). Maintenance fails.
    Corrupt,
    /// The segment's format marker could not be read, so whether this build
    /// can translate it is unknown. Not a verdict on the segment: maintenance
    /// skips it and a later call reclassifies it once the read succeeds.
    Unverifiable,
}

impl std::fmt::Display for MissingCoverageReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Withdrawn => "its coverage was withdrawn",
            Self::NoDerivedCoverage => {
                "the reader derives no coverage for it (superseded, or missing contributors)"
            }
            Self::Unsupported => "this build cannot translate it",
            Self::Corrupt => "its metadata cannot be interpreted",
            Self::Unverifiable => "its format marker could not be read",
        })
    }
}

/// Why a [`CompositionPlanner`] leaves a segment out of coverage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoverageExclusion {
    /// `Unsupported`: the segment needs translation and its index type has no
    /// batch remapper in this build.
    NoBatchRemapper,
    /// `Unsupported`: the history carries transitions this build cannot
    /// interpret.
    UnsupportedHistory,
    /// A reason specific to this segment's own files or details.
    Segment(MissingCoverageReason),
}

impl CoverageExclusion {
    pub(crate) fn reason(self) -> MissingCoverageReason {
        match self {
            Self::NoBatchRemapper | Self::UnsupportedHistory => MissingCoverageReason::Unsupported,
            Self::Segment(reason) => reason,
        }
    }
}

/// The plan of a registered segment the snapshot plan does not know (a
/// stale cached plan): nothing is derived for it.
const PLAN_MISS: SegmentRemappingPlan =
    SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::NoDerivedCoverage);

/// Snapshot-level plan of every committed segment's translation inputs.
///
/// Which rows a segment owns is decided once per manifest snapshot, from one
/// pass over the same `load_indices` output every per-open resolution used to
/// re-scan. Openers only look their segment up by UUID.
#[derive(Clone, Debug)]
pub(crate) struct FriQueryPlan {
    pub(crate) segments: HashMap<Uuid, SegmentRemappingPlan>,
    fts_withdrawals: HashMap<Uuid, RoaringBitmap>,
    zone_withdrawals: HashMap<Uuid, RoaringBitmap>,
}

impl DeepSizeOf for FriQueryPlan {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        self.segments
            .values()
            .map(|segment| match segment {
                SegmentRemappingPlan::Translate {
                    coverage,
                    excluded_fragments,
                    ownership,
                    fingerprint,
                    keeps_live_addresses: _,
                } => {
                    coverage.serialized_size()
                        + excluded_fragments.serialized_size()
                        + ownership.as_ref().map_or(0, |ownership| {
                            ownership.stored.serialized_size()
                                + ownership.descendants.serialized_size()
                        })
                        + fingerprint.len()
                }
                _ => 0,
            })
            .sum::<usize>()
            + self.segments.len() * std::mem::size_of::<(Uuid, SegmentRemappingPlan)>()
            + self
                .fts_withdrawals
                .values()
                .map(RoaringBitmap::serialized_size)
                .sum::<usize>()
            + self
                .zone_withdrawals
                .values()
                .map(RoaringBitmap::serialized_size)
                .sum::<usize>()
    }
}

#[derive(Clone)]
pub(crate) struct FriQueryPlanKey<'a> {
    pub(crate) fri_uuid: &'a Uuid,
    pub(crate) withdrawn_segment: Option<Uuid>,
}

impl CacheKey for FriQueryPlanKey<'_> {
    type ValueType = FriQueryPlan;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        match self.withdrawn_segment {
            Some(segment) => format!("{}/{}", self.fri_uuid, segment).into(),
            None => self.fri_uuid.to_string().into(),
        }
    }

    fn type_name() -> &'static str {
        "FriQueryPlan"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.fri-query-plan", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.fri_uuid.as_bytes());
        if let Some(segment) = self.withdrawn_segment {
            builder.write_some();
            builder.write_fixed_bytes(segment.as_bytes());
        } else {
            builder.write_none();
        }
    }
}

/// Build or fetch the snapshot's FRI query plan.
///
/// Cached in the tagged (manifest-path scoped) namespace, so warm opens never
/// recompute coverage. A plan built from an unverifiable listing, or holding an
/// `Unverifiable` segment, is returned uncached, so concurrent cold builds of
/// such a snapshot each run the derivation -- the cost of re-probing instead of
/// freezing a transient fault for the snapshot. A healthy snapshot's cold
/// builds run the derivation concurrently too; the raw ledger, mapping and
/// format-marker readers they go through stay cached.
async fn fri_query_plan(
    dataset: &Dataset,
    fri: &IndexMetadata,
    stored: &[IndexMetadata],
    mapping: &Arc<super::frag_reuse_reader::FragmentReuseIndex>,
    selected: &[&IndexMetadata],
) -> lance_core::Result<Arc<FriQueryPlan>> {
    fri_query_plan_for_listing(dataset, fri, stored, mapping, selected, None).await
}

async fn fri_query_plan_for_listing(
    dataset: &Dataset,
    fri: &IndexMetadata,
    stored: &[IndexMetadata],
    mapping: &Arc<super::frag_reuse_reader::FragmentReuseIndex>,
    selected: &[&IndexMetadata],
    scoped: Option<&ScopedPruningIndices>,
) -> lance_core::Result<Arc<FriQueryPlan>> {
    // The plan is shared across logical indices. Only the selected groups
    // may require publication I/O, and their withdrawals affect translation
    // fingerprints as well as the final row masks.
    let mut fts_withdrawals = HashMap::new();
    if dataset.manifest.uses_stable_row_ids() {
        let mut seen = HashSet::new();
        for index in selected {
            if super::provenance::is_plain_address_fts(index) && seen.insert(&index.name) {
                let removed = dataset.fts_withdrawals(&index.name).await?;
                fts_withdrawals
                    .extend(removed.iter().map(|(uuid, bitmap)| (*uuid, bitmap.clone())));
            }
        }
    }
    let cache = dataset
        .table_state
        .index_listing_cache(&dataset.manifest, &dataset.index_cache)
        // A newly derived private view may have observed different marker
        // failures (including a missing sibling). Only pair a cached plan
        // with the complete, healthy listing from the same incarnation.
        .filter(|_| scoped.is_none_or(|s| s.from_cached_listing))
        .map(|cache| cache.with_key_prefix(dataset.table_state.manifest_location.path.as_ref()));
    // Keep ordinary opens warm alongside each affected logical index. A
    // representative UUID bounds the number of variants by the segment count
    // even for mixed selections. The full comparison below rejects collisions.
    let key = FriQueryPlanKey {
        fri_uuid: &fri.uuid,
        withdrawn_segment: fts_withdrawals.keys().min().copied(),
    };
    if let Some(cache) = &cache
        && let Some(cached) = cache.get_with_key(&key).await
        && cached.fts_withdrawals == fts_withdrawals
    {
        return Ok(cached);
    }
    #[cfg(test)]
    let _ = FRI_QUERY_PLAN_BUILDS
        .try_with(|count| count.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    // The listing's own `unverifiable` set, not a guess from the plan's
    // contents: a segment the reader dropped for an unreadable marker is
    // simply absent here, and `missing_coverage_reason` below may then probe
    // it successfully and return a DEFINITIVE reason. Caching a plan built
    // from those two inconsistent views would freeze "no coverage" for the
    // whole snapshot.
    let full;
    let (indices, unverifiable) = match scoped {
        Some(scoped) => (&scoped.indices, &scoped.unverifiable),
        None => {
            full = dataset
                .derive_index_listing(super::loading::load_all_indices(dataset).await?)
                .await?;
            (&full.indices, &full.unverifiable)
        }
    };
    let narrowed_zone = if dataset.manifest.uses_stable_row_ids()
        && stored
            .iter()
            .any(IndexMetadata::zone_coverage_requires_verification)
    {
        Some(
            Box::pin(dataset.verify_zone_coverage_in_listing(
                Arc::new(stored.to_vec()),
                Some(fri),
                Some(mapping.as_ref()),
            ))
            .await?,
        )
    } else {
        None
    };
    let (effective_stored, zone_withdrawals) = match &narrowed_zone {
        Some((narrowed, _, bad_uuids)) => {
            let withdrawals: HashMap<Uuid, RoaringBitmap> = stored
                .iter()
                .zip(narrowed.iter())
                .filter(|(raw, _)| !bad_uuids.contains(&raw.uuid))
                .filter_map(|(raw, nar)| {
                    let removed = raw.fragment_bitmap.as_ref()? - nar.fragment_bitmap.as_ref()?;
                    (!removed.is_empty()).then_some((raw.uuid, removed))
                })
                .collect();
            (narrowed.as_slice(), withdrawals)
        }
        None => (stored, HashMap::new()),
    };
    let stored_by_uuid: HashMap<Uuid, &IndexMetadata> = effective_stored
        .iter()
        .map(|entry| (entry.uuid, entry))
        .collect();
    // Group the filtered listing by logical index name; the
    // backtrack derives each member's sibling exclusions from the
    // stored provenance of the whole group in one pass, so
    // "direct coverage wins" is owned by one algorithm.
    let mut filtered_by_uuid: HashMap<Uuid, &IndexMetadata> = HashMap::with_capacity(indices.len());
    let mut groups: HashMap<&str, Vec<Uuid>> = HashMap::new();
    for entry in indices.iter() {
        filtered_by_uuid.insert(entry.uuid, entry);
        if entry.name != FRAG_REUSE_INDEX_NAME {
            groups
                .entry(entry.name.as_str())
                .or_default()
                .push(entry.uuid);
        }
    }
    let mut parts_by_uuid: HashMap<Uuid, SegmentPlanParts> = HashMap::new();
    for members in groups.into_values() {
        let provenance: Vec<RoaringBitmap> = members
            .iter()
            .map(|uuid| {
                stored_by_uuid
                    .get(uuid)
                    .and_then(|source| source.fragment_bitmap.clone())
                    .unwrap_or_default()
            })
            .collect();
        for (uuid, parts) in members.iter().zip(mapping.segment_plans(&provenance)) {
            parts_by_uuid.insert(*uuid, parts);
        }
    }
    let mut segments = HashMap::with_capacity(effective_stored.len());
    for source in effective_stored.iter() {
        let plan = if narrowed_zone
            .as_ref()
            .is_some_and(|(_, _, uuids)| uuids.contains(&source.uuid))
        {
            SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable)
        } else if source
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| bitmap.is_empty())
        {
            // An empty bitmap needs no translation, but its pages
            // may still hold the withdrawn rows: never identity.
            SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Withdrawn)
        } else if !mapping.may_need_translation(source.fragment_bitmap.as_ref()) {
            SegmentRemappingPlan::Identity
        } else if let Some(entry) = filtered_by_uuid.get(&source.uuid)
            && let Some(bitmap) = &entry.fragment_bitmap
        {
            let live = dataset.load_fragment_bitmap().await?;
            let mut coverage = bitmap & live.as_ref();
            if let Some(removed) = fts_withdrawals.get(&source.uuid) {
                coverage -= removed;
            }
            // Other selected segments own their direct coverage.
            // Drop paths entering those fragments before later
            // mappings can merge them with this segment's
            // contribution.
            let parts = parts_by_uuid.remove(&source.uuid).unwrap_or_default();
            let ownership = source
                .fragment_bitmap
                .as_ref()
                .map(|stored| mapping.segment_ownership(stored));
            let fingerprint = mapping.translation_fingerprint_with_ownership(
                &coverage,
                &parts.excluded,
                ownership.as_ref(),
                &parts.path,
            );
            SegmentRemappingPlan::Translate {
                coverage,
                excluded_fragments: parts.excluded,
                ownership,
                fingerprint,
                keeps_live_addresses: false,
            }
        } else if unverifiable.contains(&source.name)
            || narrowed_zone
                .as_ref()
                .is_some_and(|(_, names, _)| names.contains(&source.name))
        {
            // This segment's own logical group lost a segment to an
            // unreadable marker, so its absence here says nothing
            // about its coverage. Re-probing could answer a definitive
            // reason built on a group listing that is already known to
            // be incomplete; report the uncertainty instead (the plan
            // is uncached below). Another group's uncertainty leaves
            // this segment's reason to the probe.
            SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable)
        } else {
            SegmentRemappingPlan::MissingCoverage(
                missing_coverage_reason(dataset, mapping, source).await?,
            )
        };
        segments.insert(source.uuid, plan);
    }
    let plan = Arc::new(FriQueryPlan {
        segments,
        fts_withdrawals,
        zone_withdrawals,
    });
    // A reason of `Unverifiable`, or a listing that lost a segment to an
    // unreadable marker, holds for this call alone: caching the plan would
    // keep the segment unverifiable for the whole snapshot. Return it
    // uncached so the next call re-probes.
    if scoped.is_none()
        && let Some(cache) = cache
        && unverifiable.is_empty()
        && !plan.segments.values().any(|plan| {
            matches!(
                plan,
                SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable)
            )
        })
    {
        cache.insert_with_key(&key, plan.clone()).await;
    }
    Ok(plan)
}

/// Resolve the current fragment coverage for committed query segments.
///
/// Tagged histories derive coverage from [`FriQueryPlan`]; all other histories use the segment
/// metadata resolved for the query listing. Query callers must not substitute provenance for
/// derived coverage, and an unknown or unavailable plan is refused instead of treated as empty
/// coverage.
pub(crate) async fn resolve_query_segment_coverages(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> lance_core::Result<Vec<RoaringBitmap>> {
    let stored = super::loading::load_all_indices(dataset).await?;
    resolve_query_segment_coverages_from_metadata(dataset, segments, &stored).await
}

/// Resolve query coverage using the unfiltered index listing for this snapshot.
pub(crate) async fn resolve_query_segment_coverages_from_metadata(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    stored: &[IndexMetadata],
) -> lance_core::Result<Vec<RoaringBitmap>> {
    let live = dataset.load_fragment_bitmap().await?;
    let Some(fri) = stored
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME)
    else {
        return segments
            .iter()
            .map(|segment| direct_coverage(&live, segment))
            .collect();
    };
    if fri.index_version == 0 {
        return segments
            .iter()
            .map(|segment| direct_coverage(&live, segment))
            .collect();
    }
    if fri.index_version != 1 {
        return Err(Error::not_supported(format!(
            "FRI index_version {} is unsupported. Please upgrade to a newer version",
            fri.index_version
        )));
    }

    let mapping = open_tagged_mapping_for_current_scope(dataset, fri).await?;
    let plan = fri_query_plan(dataset, fri, stored, &mapping, segments).await?;
    tagged_segment_coverages(dataset, segments, stored, &plan).await
}

fn direct_coverage(
    live: &RoaringBitmap,
    segment: &IndexMetadata,
) -> lance_core::Result<RoaringBitmap> {
    segment.effective_fragment_bitmap(live).ok_or_else(|| {
        Error::invalid_input(format!(
            "Index '{}' segment {} is missing fragment coverage",
            segment.name, segment.uuid
        ))
    })
}

pub(crate) async fn tagged_segment_coverages(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    stored: &[IndexMetadata],
    plan: &FriQueryPlan,
) -> lance_core::Result<Vec<RoaringBitmap>> {
    let live = dataset.load_fragment_bitmap().await?;
    let stored_by_uuid: HashMap<Uuid, &IndexMetadata> =
        stored.iter().map(|entry| (entry.uuid, entry)).collect();
    segments
        .iter()
        .map(|segment| match plan.segments.get(&segment.uuid) {
            Some(SegmentRemappingPlan::Identity) => {
                let stored = stored_by_uuid.get(&segment.uuid).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Index segment {} is not registered in the manifest",
                        segment.uuid
                    ))
                })?;
                let mut coverage = direct_coverage(&live, stored)?;
                if let Some(removed) = plan.fts_withdrawals.get(&segment.uuid) {
                    coverage -= removed;
                }
                if let Some(removed) = plan.zone_withdrawals.get(&segment.uuid) {
                    coverage -= removed;
                }
                Ok(coverage)
            }
            Some(SegmentRemappingPlan::Translate { coverage, .. }) => Ok(coverage.clone()),
            Some(SegmentRemappingPlan::V0Merge(_)) => Err(Error::internal(
                "Found a v0 merge plan in tagged query coverage",
            )),
            Some(SegmentRemappingPlan::MissingCoverage(reason)) => {
                Err(Error::not_supported(format!(
                    "FRI query coverage is unavailable for segment {} ({reason})",
                    segment.uuid
                )))
            }
            None if stored_by_uuid.contains_key(&segment.uuid) => {
                Err(Error::not_supported(format!(
                    "FRI query coverage is unavailable for segment {} (the reader derives no \
                     coverage for it)",
                    segment.uuid
                )))
            }
            None => Err(Error::invalid_input(format!(
                "Index segment {} is not registered in the manifest",
                segment.uuid
            ))),
        })
        .collect()
}

/// Why the reader derives no coverage for the registered segment `index` on
/// this snapshot, or `None` when it derives coverage (or identity) for it.
/// Maintenance that rewrites a segment (remap) decides its eligibility from
/// this before touching any file.
pub(crate) async fn segment_coverage_reason(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> lance_core::Result<Option<MissingCoverageReason>> {
    let stored = super::loading::load_all_indices(dataset).await?;
    let Some(fri) = stored
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(None);
    };
    if fri.index_version != 1 {
        return Ok(None);
    }
    let mapping = open_tagged_mapping_for_current_scope(dataset, fri).await?;
    let plan = fri_query_plan(dataset, fri, &stored, &mapping, &[index]).await?;
    Ok(match plan.segments.get(&index.uuid) {
        Some(SegmentRemappingPlan::MissingCoverage(reason)) => Some(*reason),
        // FTS retains empty query coverage for tokenizer settings. Maintenance
        // must still skip remapping a segment that contributes no rows.
        Some(SegmentRemappingPlan::Translate { coverage, .. }) if coverage.is_empty() => {
            Some(MissingCoverageReason::NoDerivedCoverage)
        }
        Some(_) => None,
        None => Some(MissingCoverageReason::NoDerivedCoverage),
    })
}

/// What an optimize pass that merges committed segments may commit for them
/// under a tagged history.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum MergeClaim {
    /// The live fragments the selected segments answer for (their derived
    /// coverage, without the unindexed fragments): the merged file is written
    /// for exactly these plus the unindexed fragments.
    Admitted(RoaringBitmap),
    /// The selected set cannot be merged as a whole; its segments stay as
    /// they are.
    Declined,
}

/// Whether optimize may merge the committed segments `selected` of index
/// `index_name` with the `unindexed` fragments into one segment whose bitmap
/// is the live coverage its file is written for.
///
/// Coverage is the one the snapshot's [`FriQueryPlan`] derives per segment of
/// the logical index. The set is admitted only if:
/// (i) every selected segment is registered in the plan; one it derives
///     coverage (or identity) for has a stored bitmap, one the reader
///     derives nothing for (withdrawn, superseded, or missing contributors)
///     contributes no coverage and is replaced as before, and one this build
///     cannot translate or interpret declines the set (the merge entry point
///     has already opened every old segment, so such a segment fails there
///     first);
/// (ii) no unselected segment of the index derives coverage of a fragment a
///      selected segment covers, so merging neither takes coverage from nor
///      leaves a hole for a segment that stays;
/// (iii) no unindexed fragment is covered by a selected segment.
/// An unverifiable segment of the index declines too: its coverage, and so
/// (ii), is unknown. The decision is for the whole set: members are never
/// dropped or added to make it pass.
///
/// `None` on a table without a tagged history, where the merge commits what
/// it did before.
pub(crate) async fn tagged_merge_claim(
    dataset: &Dataset,
    index_name: &str,
    selected: &[Uuid],
    unindexed: &RoaringBitmap,
) -> lance_core::Result<Option<MergeClaim>> {
    let stored = super::loading::load_all_indices(dataset).await?;
    let Some(fri) = stored
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME)
        .filter(|entry| entry.index_version != 0)
    else {
        return Ok(None);
    };
    if fri.index_version != 1 {
        return Err(Error::not_supported(format!(
            "FRI index_version {} is unsupported. Please upgrade to a newer version",
            fri.index_version
        )));
    }
    let mapping = open_tagged_mapping_for_current_scope(dataset, fri).await?;
    let members: Vec<_> = stored
        .iter()
        .filter(|entry| entry.name == index_name)
        .collect();
    let plan = fri_query_plan(dataset, fri, &stored, &mapping, &members).await?;
    let live = dataset.load_fragment_bitmap().await?;
    let mut claim = RoaringBitmap::new();
    let mut retained = RoaringBitmap::new();
    let mut found = 0;
    for entry in members {
        let is_selected = selected.contains(&entry.uuid);
        let mut dormant = false;
        let coverage = match plan.segments.get(&entry.uuid) {
            Some(SegmentRemappingPlan::Identity) => {
                entry.effective_fragment_bitmap(&live).map(|mut coverage| {
                    if let Some(removed) = plan.fts_withdrawals.get(&entry.uuid) {
                        coverage -= removed;
                    }
                    if let Some(removed) = plan.zone_withdrawals.get(&entry.uuid) {
                        coverage -= removed;
                    }
                    coverage
                })
            }
            Some(SegmentRemappingPlan::Translate { coverage, .. }) => Some(coverage.clone()),
            Some(SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable)) => {
                return Ok(Some(MergeClaim::Declined));
            }
            Some(SegmentRemappingPlan::MissingCoverage(
                MissingCoverageReason::Withdrawn | MissingCoverageReason::NoDerivedCoverage,
            )) => {
                dormant = true;
                None
            }
            Some(SegmentRemappingPlan::V0Merge(_)) => {
                return Err(Error::internal(
                    "Found a v0 merge plan in tagged merge coverage",
                ));
            }
            Some(SegmentRemappingPlan::MissingCoverage(_)) => None,
            None => None,
        };
        match (is_selected, coverage) {
            (true, Some(coverage)) if entry.fragment_bitmap.is_some() => {
                found += 1;
                claim |= coverage;
            }
            // An empty translation: the merge reads nothing from it and
            // replaces it.
            (true, None) if dormant => found += 1,
            (true, _) => return Ok(Some(MergeClaim::Declined)),
            (false, Some(coverage)) => retained |= coverage,
            // The reader derives nothing for it, so it covers nothing.
            (false, None) => {}
        }
    }
    let admitted =
        found == selected.len() && claim.is_disjoint(&retained) && claim.is_disjoint(unindexed);
    Ok(Some(if admitted {
        MergeClaim::Admitted(claim)
    } else {
        MergeClaim::Declined
    }))
}

/// Why the reader derives no coverage for `source`, from what it can see of
/// the segment without opening its files.
async fn missing_coverage_reason(
    dataset: &Dataset,
    mapping: &super::frag_reuse_reader::FragmentReuseIndex,
    source: &IndexMetadata,
) -> lance_core::Result<MissingCoverageReason> {
    if mapping.has_unsupported_transitions() {
        return Ok(MissingCoverageReason::Unsupported);
    }
    match &source.fragment_bitmap {
        Some(bitmap) if bitmap.is_empty() => return Ok(MissingCoverageReason::Withdrawn),
        None => return Ok(MissingCoverageReason::Unsupported),
        Some(_) => {}
    }
    if source.index_details.is_none() {
        return Ok(MissingCoverageReason::Corrupt);
    }
    // A probe that cannot reach the format marker says nothing about the
    // segment's format, and the snapshot plan this reason goes into is built
    // for every segment: failing here would fail every query on the table.
    // Report it as unverifiable for THIS plan, so a later snapshot
    // reclassifies once the store answers again.
    Ok(
        match super::frag_reuse_reader::segment_supports_batch_remapping(dataset, source).await {
            Ok(Some(true)) => MissingCoverageReason::NoDerivedCoverage,
            Ok(Some(false)) => MissingCoverageReason::Unsupported,
            Ok(None) => MissingCoverageReason::Corrupt,
            Err(error) => {
                log::warn!(
                    "index {} (segment {}): could not read its format marker ({error}); \
                     reporting its coverage as unverifiable for this snapshot",
                    source.name,
                    source.uuid,
                );
                MissingCoverageReason::Unverifiable
            }
        },
    )
}

/// Translation plans for merge inputs, keyed by segment UUID. Tagged plans
/// can also describe staged segments that the manifest does not list.
pub(crate) type StagedRemappingPlans = HashMap<Uuid, SegmentRemappingPlan>;

/// Plan `segments` as ONE group with the reader's own algorithm, for segments
/// the snapshot plan cannot know about (a staged build being merged).
///
/// Every step is the one `fri_query_plan` runs per committed group
/// (`may_need_translation`, `segment_plans`, `translation_fingerprint`), so a
/// staged segment translates as it would once committed, except for the
/// ownership only a manifest bitmap establishes: its
/// provenance is its stored bitmap, its siblings for direct coverage and
/// exclusions are the other staged segments, and a destination the group only
/// partly covers is simply absent from its coverage (the caller shrinks what it
/// claims; nothing is claimed that the group cannot serve). A source the
/// manifest does not list whose derived coverage lies within its declared
/// live coverage is marked as keeping live addresses. `None` on a table
/// without a tagged history, where the snapshot lookup applies.
pub(crate) async fn plan_staged_segments(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> lance_core::Result<Option<StagedRemappingPlans>> {
    dataset
        .without_foreground_cache_admission(Box::pin(plan_staged_segments_inner(dataset, segments)))
        .await
}

async fn plan_staged_segments_inner(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> lance_core::Result<Option<StagedRemappingPlans>> {
    let Some(mapping) = open_tagged_history(dataset).await? else {
        return Ok(None);
    };
    let provenance: Vec<RoaringBitmap> = segments
        .iter()
        .map(|segment| {
            segment.fragment_bitmap.clone().ok_or_else(|| {
                Error::invalid_input(format!(
                    "CreateIndex: segment {} is missing fragment coverage",
                    segment.uuid
                ))
            })
        })
        .collect::<lance_core::Result<_>>()?;
    let parts = mapping.segment_plans(&provenance);
    let stored = super::loading::load_all_indices(dataset).await?;
    // Every listed uuid, with its manifest bitmap if one is listed; the last
    // listed bitmap wins and an entry without one never clears it.
    let mut manifest_bitmaps: HashMap<Uuid, Option<&RoaringBitmap>> = HashMap::new();
    for entry in stored.iter() {
        let slot = manifest_bitmaps.entry(entry.uuid).or_default();
        if let Some(bitmap) = entry.fragment_bitmap.as_ref() {
            *slot = Some(bitmap);
        }
    }
    let mut plans = HashMap::with_capacity(segments.len());
    for (segment, parts) in segments.iter().zip(parts) {
        let plan = if !mapping.may_need_translation(segment.fragment_bitmap.as_ref()) {
            SegmentRemappingPlan::Identity
        } else {
            // A committed source owns what its manifest bitmap says, whichever
            // bitmap the caller holds. A staged source keeps admitting every
            // resolved row: its admission is not decided here.
            let ownership = manifest_bitmaps
                .get(&segment.uuid)
                .copied()
                .flatten()
                .map(|stored| mapping.segment_ownership(stored));
            let fingerprint = mapping.translation_fingerprint_with_ownership(
                &parts.coverage,
                &parts.excluded,
                ownership.as_ref(),
                &parts.path,
            );
            // The planner can derive a destination from declared sources; a
            // source that did not itself declare the live fragment is not
            // vouched for by its file.
            let keeps_live_addresses = !manifest_bitmaps.contains_key(&segment.uuid)
                && segment.fragment_bitmap.as_ref().is_some_and(|declared| {
                    parts
                        .coverage
                        .is_subset(&(declared & mapping.live_fragments()))
                });
            SegmentRemappingPlan::Translate {
                coverage: parts.coverage,
                excluded_fragments: parts.excluded,
                ownership,
                fingerprint: plan_fingerprint(fingerprint, keeps_live_addresses),
                keeps_live_addresses,
            }
        };
        plans.insert(segment.uuid, plan);
    }
    Ok(Some(plans))
}

/// The tagged history of this snapshot, for planning segment groups the
/// manifest does not list; `None` on a table without one.
async fn open_tagged_history(
    dataset: &Dataset,
) -> lance_core::Result<Option<Arc<super::frag_reuse_reader::FragmentReuseIndex>>> {
    let Some(fri) = tagged_history_entry(dataset).await? else {
        return Ok(None);
    };
    let mapping = open_tagged_mapping_for_current_scope(dataset, &fri).await?;
    Ok(Some(mapping))
}

/// The tagged-history entry of this snapshot, read from the index listing
/// alone; `None` on a table without one. Refuses a history this build cannot
/// interpret.
async fn tagged_history_entry(dataset: &Dataset) -> lance_core::Result<Option<IndexMetadata>> {
    let stored = super::loading::load_all_indices(dataset).await?;
    let Some(fri) = stored
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME)
        .filter(|entry| entry.index_version != 0)
    else {
        return Ok(None);
    };
    if fri.index_version != 1 {
        return Err(Error::not_supported(format!(
            "FRI index_version {} is unsupported. Please upgrade to a newer version",
            fri.index_version
        )));
    }
    lance_index::scalar::check_batch_remapping_entry()?;
    Ok(Some(fri.clone()))
}

/// A tagged history whose mapping is opened only once a decision needs it.
pub(crate) struct TaggedHistory {
    entry: IndexMetadata,
    planner: Option<CompositionPlanner>,
}

impl TaggedHistory {
    /// `None` on a table without a tagged history.
    pub(crate) async fn find(dataset: &Dataset) -> lance_core::Result<Option<Self>> {
        Ok(tagged_history_entry(dataset).await?.map(|entry| Self {
            entry,
            planner: None,
        }))
    }

    /// The planner over this history, opening the mapping on first use.
    pub(crate) async fn planner(
        &mut self,
        dataset: &Dataset,
    ) -> lance_core::Result<&mut CompositionPlanner> {
        let planner = match self.planner.take() {
            Some(planner) => planner,
            None => CompositionPlanner {
                mapping: open_tagged_mapping_for_current_scope(dataset, &self.entry).await?,
                classified: HashSet::new(),
                exclusions: HashMap::new(),
                read_errors: HashMap::new(),
            },
        };
        Ok(self.planner.insert(planner))
    }

    /// [`CompositionPlanner::take_read_error`] when the mapping is open; an
    /// unopened mapping recorded no read error.
    pub(crate) fn take_read_error(&mut self, uuid: &Uuid) -> Option<Error> {
        self.planner
            .as_mut()
            .and_then(|planner| planner.take_read_error(uuid))
    }
}

/// Derives what one logical index would cover on this snapshot if it consisted
/// of a given set of segments, committed or not: the composition a commit is
/// about to publish, before it is in any manifest.
///
/// Uses the reader's own rules: the membership filter of the listing
/// (`coverage_membership`) and the coverage backtrack (`segment_plans`), so a
/// composition covers here exactly what it covers once committed.
pub(crate) struct CompositionPlanner {
    mapping: Arc<super::frag_reuse_reader::FragmentReuseIndex>,
    /// Every segment passed to [`Self::classify`]; only exclusions are
    /// recorded, so an unclassified segment would otherwise pass as a member.
    classified: HashSet<Uuid>,
    /// Why the reader leaves a classified segment out of its group's coverage.
    exclusions: HashMap<Uuid, CoverageExclusion>,
    /// The failed read behind each `Unverifiable` exclusion, kept apart from
    /// the structural reasons so a refusal it causes reports the failure.
    read_errors: HashMap<Uuid, Error>,
}

impl CompositionPlanner {
    /// Decide once, for every segment in `segments`, whether the reader lets
    /// it take part in coverage.
    pub(crate) async fn classify(&mut self, dataset: &Dataset, segments: &[&IndexMetadata]) {
        for segment in segments {
            self.classified.insert(segment.uuid);
            match super::frag_reuse_reader::coverage_membership(dataset, &self.mapping, segment)
                .await
            {
                CoverageMembership::Member => {}
                CoverageMembership::ExcludedNoBatchRemapper => {
                    self.exclusions
                        .insert(segment.uuid, CoverageExclusion::NoBatchRemapper);
                }
                CoverageMembership::ExcludedUnsupportedHistory => {
                    self.exclusions
                        .insert(segment.uuid, CoverageExclusion::UnsupportedHistory);
                }
                CoverageMembership::Excluded(reason) => {
                    self.exclusions
                        .insert(segment.uuid, CoverageExclusion::Segment(reason));
                }
                CoverageMembership::Unverifiable(error) => {
                    log::warn!(
                        "index {} (segment {}): could not read its format marker ({error}); \
                         its coverage cannot be established for this commit",
                        segment.name,
                        segment.uuid,
                    );
                    self.exclusions.insert(
                        segment.uuid,
                        CoverageExclusion::Segment(MissingCoverageReason::Unverifiable),
                    );
                    self.read_errors.insert(segment.uuid, error);
                }
            }
        }
    }

    /// Why the reader leaves `segment` out of coverage, or `None` when it
    /// takes part. Only meaningful for a segment passed to [`Self::classify`].
    pub(crate) fn exclusion(&self, segment: &IndexMetadata) -> Option<MissingCoverageReason> {
        self.coverage_exclusion(segment)
            .map(CoverageExclusion::reason)
    }

    /// [`Self::exclusion`], telling the missing batch remapper of the type and
    /// an uninterpretable history apart from a reason specific to `segment`.
    pub(crate) fn coverage_exclusion(&self, segment: &IndexMetadata) -> Option<CoverageExclusion> {
        debug_assert!(
            self.classified.contains(&segment.uuid),
            "segment {} was not classified",
            segment.uuid
        );
        self.exclusions.get(&segment.uuid).copied()
    }

    /// The failed read that left the segment `uuid` out of coverage, if a
    /// read failure rather than a structural exclusion did.
    pub(crate) fn take_read_error(&mut self, uuid: &Uuid) -> Option<Error> {
        self.read_errors.remove(uuid)
    }

    /// The fragments of `stored` the history can still relate to the live
    /// fragments; see `FragmentReuseIndex::traceable_fragments`.
    pub(crate) fn traceable_fragments(&self, stored: &RoaringBitmap) -> RoaringBitmap {
        self.mapping.traceable_fragments(stored)
    }

    /// The live fragments each of `segments` answers for when they are the
    /// whole logical index, in order; empty for a segment the reader leaves
    /// out. Every segment must have been passed to [`Self::classify`].
    pub(crate) fn coverage(&self, segments: &[&IndexMetadata]) -> Vec<RoaringBitmap> {
        debug_assert!(
            segments
                .iter()
                .all(|segment| self.classified.contains(&segment.uuid)),
            "coverage of a segment that was not classified"
        );
        let members: Vec<usize> = (0..segments.len())
            .filter(|&position| !self.exclusions.contains_key(&segments[position].uuid))
            .collect();
        let provenance: Vec<RoaringBitmap> = members
            .iter()
            .map(|&position| {
                segments[position]
                    .fragment_bitmap
                    .clone()
                    .unwrap_or_default()
            })
            .collect();
        let mut coverage = vec![RoaringBitmap::new(); segments.len()];
        for (&position, parts) in members.iter().zip(self.mapping.segment_plans(&provenance)) {
            coverage[position] = parts.coverage;
        }
        coverage
    }
}

/// Resolve the FRI remapper shared by scalar and vector index loading, with
/// its cache identity: [`v0_cache_identity`] for `index_version = 0`, or the
/// entry UUID for tagged history.
pub(crate) async fn open_row_id_remapping(
    dataset: &Dataset,
    index: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    open_row_id_remapping_with_plan(dataset, index, None, OpenPurpose::Query, metrics).await
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SnapshotListingKey {
    version: u64,
    store_prefix: String,
    base: String,
    e_tag: Option<String>,
}

impl SnapshotListingKey {
    pub(crate) fn for_dataset(dataset: &Dataset) -> Self {
        Self {
            version: dataset.manifest.version,
            store_prefix: dataset.table_state.storage.store_prefix.clone(),
            base: dataset.table_state.base.to_string(),
            e_tag: dataset.table_state.manifest_location.e_tag.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TaggedMappingKey {
    uuid: Uuid,
    index_version: i32,
    store_prefix: String,
    directory: String,
    manifest_version: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SnapshotPlanKey {
    snapshot: SnapshotListingKey,
    fri_uuid: Uuid,
    /// `fri_query_plan` loads `fts_withdrawals` only for selected plain-address
    /// FTS indices on stable-row-ID tables; key by logical FTS index name so
    /// vector/scalar and distinct FTS indices never share incompatible plans.
    fts_index_name: Option<String>,
}

fn local_row_map_cache_bytes() -> usize {
    use lance_table::system_index::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BYTES;
    if crate::index::vector::builder::constrained_vector_batch_bytes().is_some() {
        2 * ROW_MAP_CACHE_CHUNK_BYTES
    } else {
        5 * ROW_MAP_CACHE_CHUNK_BYTES
    }
}

fn single_flight_cell<K: Eq + std::hash::Hash, V>(
    map: &std::sync::Mutex<HashMap<K, Arc<tokio::sync::OnceCell<V>>>>,
    key: K,
) -> Arc<tokio::sync::OnceCell<V>> {
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(key)
        .or_insert_with(|| Arc::new(tokio::sync::OnceCell::new()))
        .clone()
}

type StoredListingCell = Arc<tokio::sync::OnceCell<Arc<Vec<IndexMetadata>>>>;
type V0HistoryEntry = (Arc<CompactFragReuseIndex>, Arc<V0HistoryDigests>);
type V0HistoryCell = Arc<tokio::sync::OnceCell<V0HistoryEntry>>;
type TaggedMappingCell =
    Arc<tokio::sync::OnceCell<Arc<super::frag_reuse_reader::FragmentReuseIndex>>>;
type SnapshotPlanCell = Arc<tokio::sync::OnceCell<Arc<FriQueryPlan>>>;

/// Per-decision / per-operation shared FRI lookup cache used by maintenance
/// operations and vector compatibility checks so retained segments reuse a
/// single snapshot `stored` listing, a single v0 FRI history & digest table,
/// a single isolated v1 `FragmentReuseIndex` (with a bounded 8/20 MiB
/// operation-local row-map chunk cache), and at most one `FriQueryPlan` per
/// snapshot without admitting entries into foreground caches.
#[derive(Default)]
pub(crate) struct CompatibilityFriSession {
    stored_listings: std::sync::Mutex<HashMap<SnapshotListingKey, StoredListingCell>>,
    v0_histories: std::sync::Mutex<HashMap<Uuid, V0HistoryCell>>,
    tagged_mappings: std::sync::Mutex<HashMap<TaggedMappingKey, TaggedMappingCell>>,
    snapshot_plans: std::sync::Mutex<HashMap<SnapshotPlanKey, SnapshotPlanCell>>,
    local_row_map_cache: std::sync::OnceLock<Arc<LanceCache>>,
}

impl CompatibilityFriSession {
    pub(crate) fn local_row_map_cache(&self) -> Arc<LanceCache> {
        self.local_row_map_cache
            .get_or_init(|| Arc::new(LanceCache::with_capacity(local_row_map_cache_bytes())))
            .clone()
    }

    pub(crate) async fn stored_listing<F, Fut>(
        &self,
        dataset: &Dataset,
        loader: F,
    ) -> lance_core::Result<Arc<Vec<IndexMetadata>>>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = lance_core::Result<Arc<Vec<IndexMetadata>>>>,
    {
        let cell = single_flight_cell(
            &self.stored_listings,
            SnapshotListingKey::for_dataset(dataset),
        );
        cell.get_or_try_init(loader).await.cloned()
    }

    pub(super) fn stored<'a>(
        &'a self,
        dataset: &'a Dataset,
    ) -> futures::future::BoxFuture<'a, lance_core::Result<Arc<Vec<IndexMetadata>>>> {
        Box::pin(async move {
            self.stored_listing(dataset, || {
                super::loading::load_all_indices_uncached_for_session(dataset, self)
            })
            .await
        })
    }

    pub(super) fn v0_history<'a>(
        &'a self,
        dataset: &'a Dataset,
        fri: &'a IndexMetadata,
        metrics: &'a dyn MetricsCollector,
    ) -> futures::future::BoxFuture<'a, lance_core::Result<V0HistoryEntry>> {
        Box::pin(async move {
            let identity = v0_cache_identity(dataset, fri);
            let cell = single_flight_cell(&self.v0_histories, identity);
            cell.get_or_try_init(|| async {
                let legacy = if let Some(cached) = dataset
                    .index_cache
                    .get_resident_with_key(&crate::session::index_caches::FragReuseIndexKey {
                        uuid: &identity,
                    })
                    .await
                {
                    cached
                } else {
                    let details = load_frag_reuse_index_details(dataset, fri).await?;
                    let index = open_frag_reuse_index(fri.uuid, details.as_ref()).await?;
                    tracing::info!(
                        target: lance_core::utils::tracing::TRACE_IO_EVENTS,
                        index_uuid=%fri.uuid,
                        r#type=lance_core::utils::tracing::IO_TYPE_OPEN_FRAG_REUSE
                    );
                    metrics.record_index_load();
                    Arc::new(index)
                };
                let digests = if let Some(cached) = dataset
                    .index_cache
                    .get_resident_with_key(&V0HistoryDigestsKey { history: &identity })
                    .await
                {
                    cached
                } else {
                    Arc::new(V0HistoryDigests::new(&legacy.details))
                };
                Ok((legacy, digests))
            })
            .await
            .cloned()
        })
    }

    pub(crate) fn tagged_mapping<'a>(
        &'a self,
        dataset: &'a Dataset,
        fri: &'a IndexMetadata,
    ) -> futures::future::BoxFuture<
        'a,
        lance_core::Result<Arc<super::frag_reuse_reader::FragmentReuseIndex>>,
    > {
        Box::pin(async move {
            let store = dataset.storage_for_index(fri).await?;
            let directory = dataset.indice_files_dir(fri)?.to_string();
            let key = TaggedMappingKey {
                uuid: fri.uuid,
                index_version: fri.index_version,
                store_prefix: store.store_prefix.clone(),
                directory,
                manifest_version: dataset.manifest.version,
            };
            let cell = single_flight_cell(&self.tagged_mappings, key);
            cell.get_or_try_init(|| async {
                super::frag_reuse_reader::FragmentReuseIndex::open_with_admission(
                    dataset,
                    fri,
                    false,
                    Some(self.local_row_map_cache()),
                )
                .await
            })
            .await
            .cloned()
        })
    }

    async fn snapshot_plan(
        &self,
        dataset: &Dataset,
        fri: &IndexMetadata,
        stored: &[IndexMetadata],
        mapping: &Arc<super::frag_reuse_reader::FragmentReuseIndex>,
        index: &IndexMetadata,
    ) -> lance_core::Result<Arc<FriQueryPlan>> {
        let key = SnapshotPlanKey {
            snapshot: SnapshotListingKey::for_dataset(dataset),
            fri_uuid: fri.uuid,
            fts_index_name: (dataset.manifest.uses_stable_row_ids()
                && super::provenance::is_plain_address_fts(index))
            .then(|| index.name.clone()),
        };
        let cell = single_flight_cell(&self.snapshot_plans, key.clone());
        let plan = cell
            .get_or_try_init(|| async {
                #[cfg(test)]
                let _ = COMPAT_FRI_PLAN_BUILDS
                    .try_with(|count| count.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
                fri_query_plan(dataset, fri, stored, mapping, &[index]).await
            })
            .await?
            .clone();
        // Match `fri_query_plan_for_listing`: never freeze a plan containing
        // an `Unverifiable` segment across calls in the same operation scope.
        if plan.segments.values().any(|segment| {
            matches!(
                segment,
                SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable)
            )
        }) {
            let mut guard = self
                .snapshot_plans
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard
                .get(&key)
                .is_some_and(|existing| Arc::ptr_eq(existing, &cell))
            {
                guard.remove(&key);
            }
        }
        Ok(plan)
    }
}

/// Operation-scoped maintenance state carried in a crate-private task-local
/// while [`Dataset::run_without_foreground_cache_admission`] is active.
#[derive(Default)]
pub(crate) struct MaintenanceOperationScope {
    pub(crate) fri_session: CompatibilityFriSession,
    /// Ephemeral operation-local data-file metadata cache shared across
    /// multi-chunk maintenance vector fetches (`take_vectors_stream` and
    /// `select_vectors`) so repeated `TakeBuilder` calls reuse fragment
    /// footers/metadata indices without admitting into foreground caches.
    local_metadata_cache: std::sync::OnceLock<crate::session::caches::GlobalMetadataCache>,
}

impl MaintenanceOperationScope {
    pub(crate) fn local_metadata_cache(
        &self,
        dataset: &Dataset,
    ) -> Arc<crate::session::caches::DSMetadataCache> {
        let global = self.local_metadata_cache.get_or_init(|| {
            let cap = if lance_core::memory::constrained_cgroup_limit_bytes(
                lance_core::memory::cgroup_memory_limit_bytes(),
            )
            .is_some()
            {
                4 * 1024 * 1024
            } else {
                8 * 1024 * 1024
            };
            let local_session =
                crate::session::Session::new(0, cap, dataset.session.store_registry());
            local_session.metadata_cache().clone()
        });
        Arc::new(global.for_dataset(&dataset.table_state.uri))
    }
}

pub(crate) fn dataset_with_maintenance_metadata_cache(dataset: &Dataset) -> Dataset {
    let Some(scope) = active_maintenance_scope() else {
        return dataset.clone();
    };
    let mut cloned = dataset.clone();
    cloned.table_state.metadata_cache = scope.local_metadata_cache(dataset);
    cloned
}

tokio::task_local! {
    static MAINTENANCE_SCOPE: Arc<MaintenanceOperationScope>;
}

pub(crate) fn active_maintenance_scope() -> Option<Arc<MaintenanceOperationScope>> {
    MAINTENANCE_SCOPE.try_with(Arc::clone).ok()
}

pub(crate) fn is_maintenance_non_admitting() -> bool {
    MAINTENANCE_SCOPE.try_with(|_| ()).is_ok()
}

pub(crate) fn with_maintenance_scope<'a, T: 'a>(
    operation: futures::future::BoxFuture<'a, T>,
) -> futures::future::BoxFuture<'a, T> {
    Box::pin(async move {
        let scope = active_maintenance_scope()
            .unwrap_or_else(|| Arc::new(MaintenanceOperationScope::default()));
        MAINTENANCE_SCOPE.scope(scope, operation).await
    })
}

pub(crate) fn run_without_foreground_cache_admission<'a, T: 'a>(
    index_cache: LanceCache,
    metadata_cache: LanceCache,
    operation: futures::future::BoxFuture<'a, T>,
) -> futures::future::BoxFuture<'a, T> {
    with_maintenance_scope(Box::pin(async move {
        index_cache
            .without_admission(metadata_cache.without_admission(operation))
            .await
    }))
}

pub(crate) async fn open_tagged_mapping_non_admitting(
    dataset: &Dataset,
    fri: &IndexMetadata,
    session: Option<&CompatibilityFriSession>,
) -> lance_core::Result<Arc<super::frag_reuse_reader::FragmentReuseIndex>> {
    let active_scope = active_maintenance_scope();
    let effective_session = active_scope.as_deref().map(|s| &s.fri_session).or(session);
    if let Some(session) = effective_session {
        session.tagged_mapping(dataset, fri).await
    } else {
        super::frag_reuse_reader::FragmentReuseIndex::open_with_admission(
            dataset,
            fri,
            false,
            Some(Arc::new(LanceCache::with_capacity(
                local_row_map_cache_bytes(),
            ))),
        )
        .await
    }
}

async fn open_tagged_mapping_for_current_scope(
    dataset: &Dataset,
    fri: &IndexMetadata,
) -> lance_core::Result<Arc<super::frag_reuse_reader::FragmentReuseIndex>> {
    if let Some(scope) = active_maintenance_scope() {
        scope.fri_session.tagged_mapping(dataset, fri).await
    } else {
        super::frag_reuse_reader::FragmentReuseIndex::open(dataset, fri).await
    }
}

/// Open the legacy v0 fragment reuse index for maintenance helpers without
/// admitting entries into foreground `index_cache` or `metadata_cache`.
pub(crate) async fn open_frag_reuse_index_without_admission(
    dataset: &Dataset,
) -> lance_core::Result<Option<Arc<CompactFragReuseIndex>>> {
    use crate::index::DatasetIndexInternalExt;
    dataset
        .without_foreground_cache_admission(Box::pin(
            dataset.open_frag_reuse_index(&lance_index::metrics::NoOpMetricsCollector),
        ))
        .await
}

#[cfg(test)]
tokio::task_local! {
    static COMPAT_FRI_PLAN_BUILDS: Arc<std::sync::atomic::AtomicUsize>;
    static FRI_QUERY_PLAN_BUILDS: Arc<std::sync::atomic::AtomicUsize>;
    static V0_FRI_CONSTRUCTIONS: Arc<std::sync::atomic::AtomicUsize>;
}

#[cfg(test)]
pub(crate) async fn with_v0_fri_constructions<F, T>(fut: F) -> (T, usize)
where
    F: std::future::Future<Output = T>,
{
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let output = V0_FRI_CONSTRUCTIONS.scope(count.clone(), fut).await;
    (output, count.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
pub(crate) async fn with_compatibility_fri_plan_builds<F, T>(fut: F) -> (T, usize)
where
    F: std::future::Future<Output = T>,
{
    let builds = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let output = COMPAT_FRI_PLAN_BUILDS.scope(builds.clone(), fut).await;
    (output, builds.load(std::sync::atomic::Ordering::Relaxed))
}

/// Counts every uncached `fri_query_plan` construction (both via
/// [`CompatibilityFriSession`] and direct unshared calls) within `fut`.
#[cfg(test)]
pub(crate) async fn with_fri_query_plan_builds<F, T>(fut: F) -> (T, usize)
where
    F: std::future::Future<Output = T>,
{
    let builds = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let output = FRI_QUERY_PLAN_BUILDS.scope(builds.clone(), fut).await;
    (output, builds.load(std::sync::atomic::Ordering::Relaxed))
}

/// [`open_row_id_remapping`] for a segment whose plan the caller supplies
/// (a staged segment planned by its merge); `None` looks the segment
/// up in the snapshot plan, which only knows committed segments.
pub(super) async fn open_row_id_remapping_with_plan(
    dataset: &Dataset,
    index: &IndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
    metrics: &dyn MetricsCollector,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    // The cheap cached stored listing decides the generation; the filtered
    // listing (whose tagged post-processing recomputes coverage) is only
    // consulted inside the once-per-snapshot plan build.
    let stored = super::loading::load_all_indices(dataset).await?;
    let admit_to_cache = purpose != OpenPurpose::Maintenance && !is_maintenance_non_admitting();
    open_row_id_remapping_from_metadata_with_session(
        dataset,
        index,
        &stored,
        staged,
        purpose,
        metrics,
        None,
        admit_to_cache,
    )
    .await
}

/// [`open_row_id_remapping_with_plan`] backed by a per-decision
/// [`CompatibilityFriSession`] so compatibility checks across many retained
/// segments reuse one snapshot listing and one [`FriQueryPlan`] across both
/// Tier 1 and Tier 2 without polluting `dataset.index_cache`.
pub(crate) async fn open_row_id_remapping_with_session(
    dataset: &Dataset,
    index: &IndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
    metrics: &dyn MetricsCollector,
    session: Option<&CompatibilityFriSession>,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    let admit_to_cache = purpose != OpenPurpose::Maintenance && !is_maintenance_non_admitting();
    open_row_id_remapping_with_session_and_admission(
        dataset,
        index,
        staged,
        purpose,
        metrics,
        session,
        admit_to_cache,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_row_id_remapping_with_session_and_admission(
    dataset: &Dataset,
    index: &IndexMetadata,
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
    metrics: &dyn MetricsCollector,
    session: Option<&CompatibilityFriSession>,
    admit_to_cache: bool,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    let active_scope = active_maintenance_scope();
    let effective_session = active_scope.as_deref().map(|s| &s.fri_session).or(session);
    match effective_session {
        Some(session) => {
            let stored = session.stored(dataset).await?;
            Box::pin(open_row_id_remapping_from_metadata_with_session(
                dataset,
                index,
                &stored,
                staged,
                purpose,
                metrics,
                Some(session),
                admit_to_cache,
            ))
            .await
        }
        None if !admit_to_cache => {
            // Use a short-lived local session to share the cold v0 FRI
            // external `details.binpb` load between stored listing derivation
            // and remapper construction without admitting to foreground caches
            // or creating a CompatibilityFriSession snapshot plan for v1 FRI.
            let local_v0 = CompatibilityFriSession::default();
            let stored = local_v0.stored(dataset).await?;
            let is_v0 = stored
                .iter()
                .any(|entry| entry.name == FRAG_REUSE_INDEX_NAME && entry.index_version == 0);
            Box::pin(open_row_id_remapping_from_metadata_with_session(
                dataset,
                index,
                &stored,
                staged,
                purpose,
                metrics,
                is_v0.then_some(&local_v0),
                false,
            ))
            .await
        }
        None => {
            let stored = super::loading::load_all_indices(dataset).await?;
            Box::pin(open_row_id_remapping_from_metadata_with_session(
                dataset,
                index,
                &stored,
                staged,
                purpose,
                metrics,
                None,
                admit_to_cache,
            ))
            .await
        }
    }
}

/// Resolve the remapper using the unfiltered index listing for this snapshot.
pub(super) async fn open_row_id_remapping_from_metadata(
    dataset: &Dataset,
    index: &IndexMetadata,
    stored: &[IndexMetadata],
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
    metrics: &dyn MetricsCollector,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    let admit_to_cache = purpose != OpenPurpose::Maintenance && !is_maintenance_non_admitting();
    open_row_id_remapping_from_metadata_with_session(
        dataset,
        index,
        stored,
        staged,
        purpose,
        metrics,
        None,
        admit_to_cache,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn open_row_id_remapping_from_metadata_with_session(
    dataset: &Dataset,
    index: &IndexMetadata,
    stored: &[IndexMetadata],
    staged: Option<&SegmentRemappingPlan>,
    purpose: OpenPurpose,
    metrics: &dyn MetricsCollector,
    session: Option<&CompatibilityFriSession>,
    admit_to_cache: bool,
) -> lance_core::Result<Option<(Uuid, ResolvedRemapping)>> {
    let Some(fri) = stored
        .iter()
        .find(|entry| entry.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(None);
    };
    super::frag_reuse_with_stable_row_ids::ensure_frag_reuse_applies(
        &dataset.manifest,
        stored,
        index,
    )?;
    // Prefer any active MaintenanceOperationScope session over ad-hoc per-phase
    // CompatibilityFriSession instances so listing, prefix validation, descriptor
    // probes, and full source opens share one v0 history, v1 tagged mapping, and
    // snapshot plan across the entire maintenance operation.
    let active_scope = active_maintenance_scope();
    let effective_session = active_scope.as_deref().map(|s| &s.fri_session).or(session);
    let admit = admit_to_cache
        && purpose != OpenPurpose::Maintenance
        && active_scope.is_none()
        && session.is_none();
    if fri.index_version == 0 {
        let history = v0_cache_identity(dataset, fri);
        let (legacy, digests) = if let Some(session) = effective_session {
            session.v0_history(dataset, fri, metrics).await?
        } else {
            let legacy = super::loading::open_v0_fri(dataset, fri, metrics).await?;
            // A cleared v0 history leaves its manifest entry in place. Bloom
            // queries can use the physical summaries directly and keep the
            // existing plain cache namespace when there is no remapping.
            if purpose == OpenPurpose::Query
                && staged.is_none()
                && index.fragment_bitmap.is_some()
                && legacy.details.versions.is_empty()
                && legacy.is_empty()
                && index.index_details.as_ref().is_some_and(|details| {
                    IndexDetailsType::from_url(&details.type_url)
                        == Some(IndexDetailsType::BloomFilter)
                })
            {
                return Ok(None);
            }
            let digests = dataset
                .index_cache
                .get_or_insert_with_key(V0HistoryDigestsKey { history: &history }, || async {
                    Ok(V0HistoryDigests::new(&legacy.details))
                })
                .await?;
            (legacy, digests)
        };
        if let Some(SegmentRemappingPlan::V0Merge(physical)) = staged {
            return Ok(Some((
                history,
                super::frag_reuse_remapping::restrict_v0_merge_source(
                    history,
                    Arc::new(CompactFragReuseIndexHandle(legacy)),
                    physical,
                ),
            )));
        }
        let cache_id = v0_segment_cache_id(history, &legacy.details, &digests, index);
        return Ok(Some((
            history,
            ResolvedRemapping::V0 {
                remapper: Arc::new(CompactFragReuseIndexHandle(legacy)),
                cache_id,
            },
        )));
    }
    if fri.index_version != 1 {
        return Err(Error::not_supported(format!(
            "FRI index_version {} is unsupported. Please upgrade to a newer version",
            fri.index_version
        )));
    }
    // Everything below is v1-only code: legacy-only scopes must never get here.
    lance_index::scalar::check_batch_remapping_entry()?;
    let mapping = if admit {
        super::frag_reuse_reader::FragmentReuseIndex::open(dataset, fri).await?
    } else {
        open_tagged_mapping_non_admitting(dataset, fri, effective_session).await?
    };
    let snapshot_plan;
    let plan = match staged {
        Some(plan) => plan,
        None => {
            snapshot_plan = match effective_session {
                Some(session) => {
                    session
                        .snapshot_plan(dataset, fri, stored, &mapping, index)
                        .await?
                }
                None => fri_query_plan(dataset, fri, stored, &mapping, &[index]).await?,
            };
            match snapshot_plan.segments.get(&index.uuid) {
                Some(plan) => plan,
                // A registered segment the reader left out of the plan: it
                // derives no coverage, so it is out of the listing too. What
                // that means depends on who asks (below).
                None if stored.iter().any(|entry| entry.uuid == index.uuid) => &PLAN_MISS,
                None => {
                    return Err(Error::not_supported(format!(
                        "FRI remapping requires committed segment metadata for {}; a staged \
                         segment must be opened with its own plan",
                        index.uuid
                    )));
                }
            }
        }
    };
    match plan {
        SegmentRemappingPlan::V0Merge(_) => Err(Error::internal(
            "Found a v0 merge plan under tagged fragment reuse",
        )),
        SegmentRemappingPlan::Identity => Ok(Some((fri.uuid, ResolvedRemapping::V1Identity))),
        // No derivable coverage (withdrawn or unresolvable). A query must not
        // open such a segment: the listing excludes it, so no scan was
        // scheduled for its rows, and an empty answer would silently drop
        // them. Maintenance reads it as an empty segment (every stored row
        // translates to nothing) and replaces it.
        SegmentRemappingPlan::MissingCoverage(reason) if purpose == OpenPurpose::Query => {
            Err(Error::not_supported(format!(
                "FRI query coverage is unavailable for segment {} ({reason}): the reader \
                 excludes it from the index listing on this snapshot; open it through the \
                 listing, not by uuid",
                index.uuid
            )))
        }
        SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unsupported) => {
            Err(Error::not_supported(format!(
                "segment {} cannot be translated by this build under the tagged fragment reuse \
                 history; leave it for a rebuild or a newer version of Lance",
                index.uuid
            )))
        }
        SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Unverifiable) => {
            Err(Error::not_supported(format!(
                "segment {}'s format marker could not be read, so whether this build can \
                 translate it is unknown; retry once the store answers",
                index.uuid
            )))
        }
        SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Corrupt) => {
            Err(Error::index(format!(
                "segment {} has metadata this build cannot interpret; the index must be \
                 rebuilt",
                index.uuid
            )))
        }
        SegmentRemappingPlan::MissingCoverage(
            MissingCoverageReason::Withdrawn | MissingCoverageReason::NoDerivedCoverage,
        ) => {
            let empty = RoaringBitmap::new();
            let fingerprint = mapping.translation_fingerprint(&empty, &empty, &[]);
            Ok(Some((
                fri.uuid,
                ResolvedRemapping::V1Translate {
                    remapper: Arc::new(super::frag_reuse_remapping::QueryRowIdRemapper::new(
                        mapping,
                        RoaringBitmap::new(),
                        RoaringBitmap::new(),
                        None,
                        false,
                    )),
                    fingerprint,
                },
            )))
        }
        SegmentRemappingPlan::Translate {
            coverage,
            excluded_fragments,
            ownership,
            fingerprint,
            keeps_live_addresses,
        } => Ok(Some((
            fri.uuid,
            ResolvedRemapping::V1Translate {
                remapper: Arc::new(super::frag_reuse_remapping::QueryRowIdRemapper::new(
                    mapping,
                    coverage.clone(),
                    excluded_fragments.clone(),
                    ownership.clone(),
                    *keeps_live_addresses,
                )),
                fingerprint: *fingerprint,
            },
        ))),
    }
}

/// Load the version-zero fragment reuse history referenced by an index entry.
pub async fn load_frag_reuse_index_details(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> lance_core::Result<Arc<FragReuseIndexDetails>> {
    table_fri::load_frag_reuse_index_details(&dataset.table_view().to_table(), index).await
}

/// open fragment reuse index based on its metadata details
pub(crate) async fn open_frag_reuse_index(
    uuid: Uuid,
    details: &FragReuseIndexDetails,
) -> lance_core::Result<CompactFragReuseIndex> {
    #[cfg(test)]
    let _ = V0_FRI_CONSTRUCTIONS
        .try_with(|count| count.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    CompactFragReuseIndex::try_new(uuid, details.clone())
}

#[cfg(test)]
pub(crate) async fn build_new_frag_reuse_index(
    dataset: &Dataset,
    frag_reuse_groups: Vec<FragReuseGroup>,
    new_fragment_bitmap: RoaringBitmap,
    dataset_version: u64,
) -> lance_core::Result<IndexMetadata> {
    table_fri::build_new_frag_reuse_index(
        &dataset.table_view().to_table(),
        frag_reuse_groups,
        new_fragment_bitmap,
        dataset_version,
    )
    .await
}

#[cfg(test)]
pub(crate) async fn build_frag_reuse_index_metadata(
    dataset: &Dataset,
    index_meta: Option<&IndexMetadata>,
    details: FragReuseIndexDetails,
    fragment_bitmap: RoaringBitmap,
) -> lance_core::Result<IndexMetadata> {
    table_fri::build_frag_reuse_index_metadata(
        &dataset.table_view().to_table(),
        index_meta,
        details,
        fragment_bitmap,
    )
    .await
}

pub(crate) async fn decode_frag_reuse_ledger(
    dataset: &Dataset,
    entry: &IndexMetadata,
) -> lance_core::Result<lance_table::system_index::frag_reuse::ledger::FragReuseLedger> {
    table_fri::decode_frag_reuse_ledger(&dataset.table_view().to_table(), entry).await
}

pub(crate) async fn load_raw_frag_reuse_content(
    dataset: &Dataset,
    entry: &IndexMetadata,
) -> lance_core::Result<Vec<u8>> {
    table_fri::load_raw_frag_reuse_content(&dataset.table_view().to_table(), entry).await
}

/// Build the complete tagged history a rewrite on this snapshot proposes.
/// Existing records retain their original bytes. The commit binds the added
/// transitions to the rewrite groups and assembles them against the landing
/// snapshot on each attempt.
pub async fn frag_reuse_entry_appending(
    dataset: &Dataset,
    transitions: Vec<pb_fri::Transition>,
) -> lance_core::Result<IndexMetadata> {
    table_fri::frag_reuse_entry_appending(&dataset.table_view().to_table(), transitions).await
}

#[cfg(test)]
pub(crate) async fn load_frag_reuse_records(
    dataset: &Dataset,
    entry: &IndexMetadata,
) -> lance_core::Result<InlineContent> {
    table_fri::load_frag_reuse_records(&dataset.table_view().to_table(), entry).await
}

#[cfg(test)]
async fn build_frag_reuse_rewrite_entry(
    dataset: &Dataset,
    transitions: &[pb_fri::Transition],
    groups: &[RewriteGroup],
) -> lance_core::Result<(IndexMetadata, Option<u64>)> {
    let hook = crate::io::commit::LanceCommitHook::new(dataset.session.clone());
    table_fri::build_frag_reuse_rewrite_entry(
        &dataset.table_view().to_table(),
        transitions,
        groups,
        Some(&hook),
    )
    .await
}

#[cfg(test)]
pub(crate) async fn undeferrable_rewrite_segments(
    dataset: &Dataset,
    rewritten: &RoaringBitmap,
) -> lance_core::Result<Vec<Uuid>> {
    let hook = crate::io::commit::LanceCommitHook::new(dataset.session.clone());
    table_fri::undeferrable_rewrite_segments(
        &dataset.table_view().to_table(),
        rewritten,
        Some(&hook),
    )
    .await
}

#[cfg(test)]
pub(crate) async fn undeferrable_segments_covering<'a>(
    dataset: &Dataset,
    segments: impl Iterator<Item = &'a IndexMetadata>,
    fragments: &RoaringBitmap,
    lineage: Option<&lance_table::system_index::frag_reuse::lineage::TaggedLineage>,
    live: &RoaringBitmap,
) -> lance_core::Result<Vec<Uuid>> {
    let hook = crate::io::commit::LanceCommitHook::new(dataset.session.clone());
    table_fri::undeferrable_segments_covering(
        &dataset.table_view().to_table(),
        segments,
        fragments,
        lineage,
        live,
        Some(&hook),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::scanner::{MetadataRequest, TrackTotalHits};
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::frag_reuse_reader::tests as reader_tests;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::details::{derive_vector_index_type, vector_index_details_default};
    use crate::session::Session;
    use crate::session::index_caches::IndexMetadataKey;
    use crate::utils::test::DatagenExt;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, record_batch};
    use lance_datagen::Dimension;
    use lance_index::INDEX_AUXILIARY_FILE_NAME;
    use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams};
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_io::storage::Storage;
    use lance_linalg::distance::MetricType;
    use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    use lance_table::format::Fragment;
    use lance_table::format::Manifest;
    use lance_table::format::pb::fragment_reuse_index_details::{
        FragmentDigest, StablePartition, Transition, transition,
    };
    use lance_table::system_index::frag_reuse::FRAG_REUSE_DETAILS_FILE_NAME;
    use lance_table::system_index::frag_reuse::FragDigest;
    use lance_table::system_index::frag_reuse::ledger::{FragReuseLedger, Mapping};
    use lance_table::system_index::frag_reuse::metadata::is_tagged;
    use lance_table::transaction::{Operation, Transaction};
    use roaring::RoaringTreemap;
    use std::collections::HashSet;

    #[test]
    fn plan_fingerprint_separates_keeps_live_addresses() {
        let translation = [7u8; 32];
        assert_eq!(plan_fingerprint(translation, false), translation);
        assert_ne!(plan_fingerprint(translation, true), translation);
    }

    /// The complete entry a rewrite appending `transitions` carries, built
    /// against `dataset` (the version the rewrite reads).
    async fn entry_appending(dataset: &Dataset, transitions: Vec<Transition>) -> IndexMetadata {
        frag_reuse_entry_appending(dataset, transitions)
            .await
            .unwrap()
    }

    /// [`entry_appending`] without the builder's validation: the current
    /// content plus `transitions`, as a caller assembling the entry by hand
    /// would produce it, so the commit path's own checks are what refuse it.
    async fn hand_built_entry(dataset: &Dataset, transitions: Vec<Transition>) -> IndexMetadata {
        let stored = crate::index::loading::load_all_indices(dataset)
            .await
            .unwrap();
        let existing = stored.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME);
        let (mut content, mut bitmap) = match existing {
            None => (Vec::new(), RoaringBitmap::new()),
            Some(entry) => (
                load_raw_frag_reuse_content(dataset, entry).await.unwrap(),
                entry.fragment_bitmap.clone().unwrap_or_default(),
            ),
        };
        for transition in &transitions {
            content.extend_from_slice(&encode_length_delimited_field(
                2,
                &transition.encode_to_vec(),
            ));
            for digest in transition
                .sources
                .iter()
                .chain(transition.destinations.iter())
            {
                bitmap.insert(digest.id as u32);
            }
        }
        IndexMetadata {
            uuid: Uuid::new_v4(),
            name: FRAG_REUSE_INDEX_NAME.to_string(),
            fields: vec![],
            covering_fields: vec![],
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(bitmap),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: encode_length_delimited_field(1, &content),
            })),
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    async fn sorted_values(dataset: &Dataset) -> Vec<i32> {
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let mut values: Vec<i32> = batch["i"]
            .as_primitive::<Int32Type>()
            .iter()
            .map(|value| value.unwrap())
            .collect();
        values.sort_unstable();
        values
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

    fn stored_fri(indices: &[IndexMetadata]) -> IndexMetadata {
        indices
            .iter()
            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .cloned()
            .unwrap()
    }

    async fn decode_entry(dataset: &Dataset, entry: &IndexMetadata) -> FragReuseLedger {
        decode_frag_reuse_ledger(dataset, entry).await.unwrap()
    }

    /// The commit path reads a rewrite's entry as what it adds relative to
    /// the entry at the read version. Records the base holds must all be
    /// there unchanged: a rewrite appends history, it never retires or
    /// rewrites a recorded transition or compaction version.
    #[test]
    fn records_added_since_is_add_only() {
        let digest = |id: u64| FragmentDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        };
        let transition = |sources: &[u64], destinations: &[u64], map_id: &str| Transition {
            sources: sources.iter().copied().map(digest).collect(),
            destinations: destinations.iter().copied().map(digest).collect(),
            mapping: Some(transition::Mapping::StablePartition(StablePartition {
                map_id: map_id.to_string(),
                map_size_bytes: 1,
                base_id: None,
            })),
        };
        let version = |dataset_version: u64| pb_fri::Version {
            dataset_version,
            groups: vec![pb_fri::Group {
                changed_row_addrs: vec![],
                old_fragments: vec![digest(100)],
                new_fragments: vec![digest(110)],
            }],
        };
        let t1 = transition(&[0, 1], &[10, 11], "a");
        let t2 = transition(&[2, 3], &[12, 13], "b");
        let base = InlineContent {
            legacy_versions: vec![version(3)],
            transitions: vec![t1.clone()],
        };

        // Appending: only the new records come back.
        let added = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![version(3), version(5)],
                transitions: vec![t1.clone(), t2.clone()],
            },
        )
        .unwrap();
        assert_eq!(added.transitions, vec![t2.clone()]);
        assert_eq!(added.legacy_versions, vec![version(5)]);

        // Nothing added is fine here (the assembly refuses it later).
        assert_eq!(
            records_added_since(&base, &base).unwrap(),
            AddedRecords::default()
        );

        // Dropping a recorded transition or version is refused.
        let error = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![version(3)],
                transitions: vec![t2],
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("drops the recorded transition"),
            "{error}"
        );
        let error = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![],
                transitions: vec![t1.clone()],
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("drops the recorded compaction version"),
            "{error}"
        );

        // Same identity, different content is refused.
        let mut t1_changed = t1.clone();
        t1_changed.mapping = Some(transition::Mapping::StablePartition(StablePartition {
            map_id: "a".to_string(),
            map_size_bytes: 2,
            base_id: None,
        }));
        let error = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![version(3)],
                transitions: vec![t1_changed],
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("changes the recorded transition"),
            "{error}"
        );
        let mut version_changed = version(3);
        version_changed.groups.clear();
        let error = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![version_changed],
                transitions: vec![t1.clone()],
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("changes the recorded compaction version"),
            "{error}"
        );

        // A record listed twice cannot be diffed.
        let error = records_added_since(
            &base,
            &InlineContent {
                legacy_versions: vec![version(3)],
                transitions: vec![t1.clone(), t1],
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("more than once"), "{error}");
    }

    /// A rewrite whose entry was built against an older snapshot than its
    /// read version drops the transition recorded in between. The commit
    /// refuses it instead of splicing the recorded history away: retiring
    /// history is the reuse index cleanup's job.
    #[tokio::test]
    async fn rewrite_entry_dropping_a_recorded_transition_is_refused() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 40).await;
        let untagged = dataset.clone();
        let dataset = tag_fragment_zero(dataset).await;
        let entry = stored_fri(
            &crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap(),
        );
        assert_eq!(decode_entry(&dataset, &entry).await.transitions().len(), 1);

        // A second partition of F1, whose entry is built against the
        // untagged snapshot: it holds the new transition only.
        let old_fragments: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| f.id == 1)
            .cloned()
            .collect();
        let (transition, destinations) = reader_tests::prepare_partition(&dataset, &[1], 20).await;
        let stale_entry = entry_appending(&untagged, vec![transition]).await;
        assert_eq!(
            load_frag_reuse_records(&dataset, &stale_entry)
                .await
                .unwrap()
                .transitions
                .len(),
            1
        );
        let read_version = dataset.manifest.version;
        // Presented as the complete entry at the read version (a caller
        // that built it there but left a recorded transition out).
        let stale_entry = IndexMetadata {
            dataset_version: read_version,
            ..stale_entry
        };
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(stale_entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("drops the recorded transition"),
            "{error}"
        );
        // Nothing landed: the history and the fragments are as they were.
        let after = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        assert_eq!(stored_fri(&after).uuid, entry.uuid);
        assert_eq!(dataset.manifest.version, read_version);
    }

    /// The same transition identity with different content (here a
    /// different row-map size) is not "the same record": the commit refuses
    /// to splice a modified transition other indices translate through.
    #[tokio::test]
    async fn rewrite_entry_changing_a_recorded_transition_is_refused() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 40).await;
        let dataset = tag_fragment_zero(dataset).await;
        let entry = stored_fri(
            &crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap(),
        );
        let mut records = load_frag_reuse_records(&dataset, &entry).await.unwrap();
        let Some(transition::Mapping::StablePartition(mapping)) =
            records.transitions[0].mapping.as_mut()
        else {
            unreachable!()
        };
        mapping.map_size_bytes += 1;
        let read_version = dataset.manifest.version;
        let modified = IndexMetadata {
            uuid: Uuid::new_v4(),
            dataset_version: read_version,
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: encode_length_delimited_field(1, &records.encode_to_vec()),
            })),
            ..entry.clone()
        };
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(modified),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("changes the recorded transition"),
            "{error}"
        );
        let after = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        assert_eq!(stored_fri(&after).uuid, entry.uuid);
    }

    /// One atomic Rewrite carries the whole recluster: fragments swapped, the
    /// tagged entry installed, provenance bitmaps untouched, reads identical.
    #[tokio::test]
    async fn stable_partition_rewrite_commits_atomically() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 20).await;
        let before = sorted_values(&dataset).await;
        assert_eq!(before, (0..8).collect::<Vec<_>>());

        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let read_version = dataset.manifest.version;
        let intent = entry_appending(&dataset, vec![transition.clone()]).await;
        let intent_uuid = intent.uuid;
        let frag_reuse_index = Some(intent);
        let committed = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: old_fragments.clone(),
                        new_fragments: destinations.clone(),
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap();
        let mut dataset = committed;

        // The table became tagged in the same commit.
        let flag = FLAG_FRAGMENT_REUSE_INDEX;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        assert_eq!(dataset.manifest.writer_feature_flags & flag, flag);
        let live_ids: Vec<u64> = dataset.fragments().iter().map(|frag| frag.id).collect();
        assert_eq!(live_ids, vec![10, 11]);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert!(is_tagged(&entry));
        assert_eq!(entry.index_version, 1);
        assert_ne!(
            entry.uuid, intent_uuid,
            "the caller's entry is intent; the commit installs what it assembled"
        );
        assert_eq!(
            entry.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0u32, 1, 10, 11])
        );
        // The scalar index keeps its retired source ids as provenance; the
        // tagged reader depends on the stored bitmaps staying untouched.
        let scalar = stored.iter().find(|idx| idx.name == "i_idx").unwrap();
        assert_eq!(
            scalar.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0u32, 1])
        );
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 1);

        // Reads are row-identical, unfiltered and through the translated
        // index -- asserted on the returned VALUES, not just counts, so a
        // wrong-but-live translation cannot pass.
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
        assert_eq!(filtered_values(&dataset, "i >= 4").await, vec![4, 5, 6, 7]);

        // A second stable-partition rewrite passes the tagged gate and
        // appends onto the v1 entry, preserving its bytes verbatim.
        let first_content = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
        reserve_fragments(&mut dataset, 20).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut transition, mut destinations) = reader_tests::prepare(&dataset).await;
        for (i, fragment) in destinations.iter_mut().enumerate() {
            fragment.id = 20 + i as u64;
            transition.destinations[i].id = 20 + i as u64;
        }
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();
        let live_ids: Vec<u64> = dataset.fragments().iter().map(|frag| frag.id).collect();
        assert_eq!(live_ids, vec![20, 21]);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        let second_content = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
        assert!(second_content.starts_with(&first_content));
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 2);
        let scalar = stored.iter().find(|idx| idx.name == "i_idx").unwrap();
        assert_eq!(
            scalar.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0u32, 1])
        );
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(
            dataset.count_rows(Some("i = 3".to_string())).await.unwrap(),
            1
        );
    }

    /// A frag-reuse-bearing rewrite whose commit lands but reports a conflict
    /// must be recognized as our own commit. The frag reuse payload is
    /// intentionally not serialized, so commit-outcome verification has to
    /// compare durable forms; comparing the in-memory transaction would
    /// misclassify the landed commit as foreign, retry against ourselves, and
    /// delete the landed commit's transaction file as "stale".
    #[tokio::test]
    async fn tagged_rewrite_recognizes_ambiguous_commit_as_own() {
        use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};
        use lance_datagen::{BatchCount, RowCount};

        let handler = Arc::new(AmbiguousCommitHandler::default());
        let data = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1));
        let mut dataset = Dataset::write(
            data,
            "memory://frag-reuse-ambiguous-own-commit",
            Some(WriteParams {
                max_rows_per_file: 4,
                commit_handler: Some(handler.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["i"],
                lance_index::IndexType::BTree,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let before = sorted_values(&dataset).await;
        assert_eq!(before, (0..8).collect::<Vec<_>>());

        reserve_fragments(&mut dataset, 20).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let read_version = dataset.manifest.version;

        // The commit lands, but the store reports a conflict.
        handler.fail_next_rewrite(AmbiguousFailure::LandAndConflict);
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .expect("verification must recognize the landed rewrite as our own commit");

        // Exactly the landed version: no spurious retry commit.
        assert_eq!(dataset.manifest.version, read_version + 1);
        let flag = FLAG_FRAGMENT_REUSE_INDEX;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert!(is_tagged(&entry));
        assert_eq!(sorted_values(&dataset).await, before);

        // The landed manifest references its transaction file; it must not
        // have been deleted by the (spurious) conflict cleanup.
        let transaction_file = dataset
            .manifest
            .transaction_file
            .as_deref()
            .expect("the landed manifest records its transaction file");
        let path = dataset
            .table_state
            .base
            .clone()
            .join(crate::dataset::TRANSACTIONS_DIR)
            .join(transaction_file);
        assert!(dataset.table_state.storage.exists(&path).await.unwrap());
    }

    /// A 0 -> 1 lift reinterprets the committed v0 bytes without re-encoding
    /// them: the assembled content starts with the exact previous wire form.
    #[tokio::test]
    async fn lift_preserves_v0_content_bytes() {
        let mut dataset = reader_tests::fixture().await;

        // A committed v0 entry with one legacy compaction (100 -> 110).
        let mut addrs = RoaringTreemap::new();
        for offset in 0..4u64 {
            addrs.insert((100 << 32) + offset);
        }
        let mut changed_row_addrs = Vec::new();
        addrs.serialize_into(&mut changed_row_addrs).unwrap();
        let digest = |id: u64| FragDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        };
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![digest(100)],
                    new_frags: vec![digest(110)],
                }],
            }],
        };
        let v0_entry = build_frag_reuse_index_metadata(
            &dataset,
            None,
            details.clone(),
            RoaringBitmap::from_iter([110u32]),
        )
        .await
        .unwrap();
        assert_eq!(v0_entry.index_version, 0);
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![v0_entry],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let v0_entry = stored_fri(&stored);
        let v0_content = load_raw_frag_reuse_content(&dataset, &v0_entry)
            .await
            .unwrap();
        assert_eq!(v0_content, InlineContent::from(&details).encode_to_vec());

        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let rewrite_intent = vec![transition.clone()];
        let groups = vec![RewriteGroup {
            old_fragments,
            new_fragments: destinations,
        }];
        let (entry, base_entry_version) =
            build_frag_reuse_rewrite_entry(&dataset, &rewrite_intent, &groups)
                .await
                .unwrap();
        assert_eq!(base_entry_version, Some(v0_entry.dataset_version));
        assert_eq!(entry.index_version, 1);
        let lifted = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
        assert!(lifted.starts_with(&v0_content));
        assert_eq!(
            &lifted[v0_content.len()..],
            encode_length_delimited_field(2, &transition.encode_to_vec()).as_slice()
        );
        assert_eq!(
            entry.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0u32, 1, 10, 11, 110])
        );
    }

    #[tokio::test]
    async fn binding_mismatch_rejected() {
        let dataset = reader_tests::fixture().await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let groups = |old: Vec<Fragment>, new: Vec<Fragment>| {
            vec![RewriteGroup {
                old_fragments: old,
                new_fragments: new,
            }]
        };
        let sp = |transitions: Vec<Transition>| transitions;

        // A group straddling covered and uncovered sources.
        let mut with_extra = old_fragments.clone();
        let mut foreign = Fragment::new(99);
        foreign.physical_rows = Some(4);
        with_extra.push(foreign);
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &sp(vec![transition.clone()]),
            &groups(with_extra, destinations.clone()),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("mixes"), "{error}");

        // No group covered by the transition's sources.
        let error = build_frag_reuse_rewrite_entry(&dataset, &sp(vec![transition.clone()]), &[])
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("covered by their sources"),
            "{error}"
        );

        // A source digest that disagrees with its fragment.
        let mut tampered = transition.clone();
        tampered.sources[0].physical_rows += 1;
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &sp(vec![tampered]),
            &groups(old_fragments.clone(), destinations.clone()),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("source digest"), "{error}");

        // Destinations out of order relative to the row map's label space.
        let mut reversed = destinations.clone();
        reversed.reverse();
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &sp(vec![transition.clone()]),
            &groups(old_fragments, reversed),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("destination digest"), "{error}");
    }

    #[tokio::test]
    async fn conservation_violation_rejected() {
        let dataset = reader_tests::fixture().await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut transition, mut destinations) = reader_tests::prepare(&dataset).await;
        // Drop the second destination consistently from the digests and the
        // group: the binding holds, but half the live rows have no home.
        transition.destinations.truncate(1);
        destinations.truncate(1);
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &[transition],
            &[RewriteGroup {
                old_fragments,
                new_fragments: destinations,
            }],
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("does not conserve rows"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn ledger_invalid_assembly_rejected() {
        let dataset = reader_tests::fixture().await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut transition, destinations) = reader_tests::prepare(&dataset).await;
        // The binding never opens the mapping; the ledger validation does.
        let Some(transition::Mapping::StablePartition(mapping)) = &mut transition.mapping else {
            unreachable!()
        };
        mapping.map_id = "not-a-uuid".to_string();
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &[transition],
            &[RewriteGroup {
                old_fragments,
                new_fragments: destinations,
            }],
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("map_id"), "{error}");
    }

    #[tokio::test]
    async fn oversized_assembly_spills_to_external_file() {
        let dataset = reader_tests::fixture().await;
        // Enough synthetic transitions to exceed the 200KB inline threshold.
        // The binding only checks transitions against their groups, so the
        // fragments need not exist in the dataset.
        let mut transitions = Vec::new();
        let mut groups = Vec::new();
        for i in 0..4000u64 {
            let fragment = |id: u64| {
                let mut fragment = Fragment::new(id);
                fragment.physical_rows = Some(4);
                fragment
            };
            let digest = |id: u64| FragmentDigest {
                id,
                physical_rows: 4,
                num_deleted_rows: 0,
            };
            transitions.push(Transition {
                sources: vec![digest(1_000 + i)],
                destinations: vec![digest(100_000 + i)],
                mapping: Some(transition::Mapping::StablePartition(StablePartition {
                    map_id: Uuid::new_v4().to_string(),
                    map_size_bytes: 1,
                    base_id: None,
                })),
            });
            groups.push(RewriteGroup {
                old_fragments: vec![fragment(1_000 + i)],
                new_fragments: vec![fragment(100_000 + i)],
            });
        }
        let expected: Vec<u8> = transitions
            .iter()
            .flat_map(|transition| encode_length_delimited_field(2, &transition.encode_to_vec()))
            .collect();
        assert!(expected.len() > 204800);

        let (entry, base_entry_version) =
            build_frag_reuse_rewrite_entry(&dataset, &transitions, &groups)
                .await
                .unwrap();
        assert_eq!(base_entry_version, None);
        // The details reference an external file whose bytes are the content.
        let details = entry.index_details.as_ref().unwrap();
        let proto = FragmentReuseIndexDetails::decode(details.value.as_slice()).unwrap();
        let Some(Content::External(external)) = proto.content else {
            panic!("expected external content, got {proto:?}");
        };
        assert_eq!(external.path, FRAG_REUSE_DETAILS_FILE_NAME);
        assert_eq!(external.size, expected.len() as u64);
        assert_eq!(
            load_raw_frag_reuse_content(&dataset, &entry).await.unwrap(),
            expected
        );
    }

    /// Task-chain end to end: a deferred compaction after the atomic
    /// stable-partition commit appends an ordered-compaction transition to
    /// the tagged entry (not a legacy version), and index queries translate
    /// through the two-hop chain (stable partition, then compaction).
    #[tokio::test]
    async fn deferred_compaction_chains_onto_stable_partition() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 20).await;
        let before = sorted_values(&dataset).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let mut dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let sp_entry = stored_fri(&stored);
        let sp_content = load_raw_frag_reuse_content(&dataset, &sp_entry)
            .await
            .unwrap();

        let metrics = crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(metrics.fragments_added, 1);

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        assert!(is_tagged(&entry));
        // Appended, not re-encoded: the stable-partition record is intact
        // byte for byte and the compaction rides a transition, not a legacy
        // version.
        let content = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
        assert!(content.starts_with(&sp_content));
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 2);
        assert!(matches!(
            ledger.transitions()[0].mapping(),
            Mapping::StablePartition(_)
        ));
        assert!(matches!(
            ledger.transitions()[1].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        // Lineage: the compaction consumed the stable partition's
        // destinations.
        assert!(ledger.consumer(10).is_some());
        assert!(ledger.consumer(11).is_some());
        assert!(ledger.consumer(0).is_some());
        // Index provenance is still the original coverage.
        let scalar = stored.iter().find(|idx| idx.name == "i_idx").unwrap();
        assert_eq!(
            scalar.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0u32, 1])
        );

        // Reads translate through both hops -- asserted on the returned
        // VALUES, not just counts, so a wrong-but-live translation cannot
        // pass.
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
        assert_eq!(filtered_values(&dataset, "i >= 4").await, vec![4, 5, 6, 7]);
    }

    #[rstest::rstest]
    #[case::ordered_with_append(false, true)]
    #[case::partition_with_append(true, true)]
    #[case::ordered_without_append(false, false)]
    #[case::partition_without_append(true, false)]
    #[tokio::test]
    async fn inverted_search_after_chained_tagged_rewrite(
        #[case] is_final_partition: bool,
        #[case] has_unindexed_append: bool,
    ) {
        let batch = record_batch!(
            ("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
            (
                "text",
                Utf8,
                [
                    Some("running"),
                    None,
                    Some("walking"),
                    Some("running"),
                    None,
                    Some("walking"),
                    Some("running"),
                    Some("walking")
                ]
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 4);
        let mut expected = vec![0, 3, 6];

        for round in 0..2 {
            if round == 0 || is_final_partition {
                reserve_fragments(&mut dataset, 20).await;
                let old_fragments = dataset.fragments().as_ref().clone();
                let source_ids = old_fragments
                    .iter()
                    .map(|fragment| fragment.id)
                    .collect::<Vec<_>>();
                let (transition, destinations) =
                    reader_tests::prepare_partition(&dataset, &source_ids, 10 + round * 20).await;
                let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
                let read_version = dataset.manifest.version;
                dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
                    .unwrap();
            }
            if round == 0 {
                dataset
                    .create_index(
                        &["text"],
                        lance_index::IndexType::Inverted,
                        Some("text_idx".into()),
                        &InvertedIndexParams::default().stem(true),
                        false,
                    )
                    .await
                    .unwrap();
            }
            if round == 0 || !is_final_partition {
                crate::dataset::optimize::compact_files(
                    &mut dataset,
                    crate::dataset::optimize::CompactionOptions {
                        target_rows_per_fragment: 100,
                        defer_index_remap: true,
                        ..Default::default()
                    },
                    None,
                )
                .await
                .unwrap();
            }

            // "run" matches "running" only with the index's nondefault stemmer,
            // including when every row must be searched without the index.
            let mut scan = dataset.scan();
            scan.full_text_search(FullTextSearchQuery::new("run".into()))
                .unwrap();
            let hits = scan.try_into_batch().await.unwrap();
            let mut values = hits["i"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            assert_eq!(values, expected);
            let listing = dataset
                .derived_index_listing(Some("text_idx"))
                .await
                .unwrap();
            let segment = listing
                .indices
                .iter()
                .find(|index| index.name == "text_idx")
                .unwrap();
            assert!(!listing.empty_segments.contains(&segment.uuid));
            if round == 1 && has_unindexed_append {
                assert!(segment.fragment_bitmap.as_ref().unwrap().is_empty());
            } else {
                assert_eq!(
                    segment.fragment_bitmap.as_ref().unwrap(),
                    dataset.fragment_bitmap().as_ref()
                );
            }

            if round == 0 && has_unindexed_append {
                let appended = record_batch!(
                    ("i", Int32, [8, 9]),
                    ("text", Utf8, [Some("running"), None])
                )
                .unwrap();
                dataset
                    .append(
                        RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                        None,
                    )
                    .await
                    .unwrap();
                expected.push(8);
            }
        }
    }

    #[rstest::rstest]
    #[case::implicit(false)]
    #[case::explicit(true)]
    #[tokio::test]
    async fn inverted_search_after_tagged_column_replacement(#[case] has_explicit_column: bool) {
        let batch = record_batch!(
            ("i", Int32, [0, 1, 2, 3]),
            ("text", Utf8, ["walking", "walking", "walking", "walking"])
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        reserve_fragments(&mut dataset, 20).await;
        let old_fragments = dataset.fragments().as_ref().clone();
        let source_ids = old_fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>();
        let (transition, destinations) =
            reader_tests::prepare_partition(&dataset, &source_ids, 10).await;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let read_version = dataset.manifest.version;
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();
        dataset
            .create_index(
                &["text"],
                lance_index::IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default().stem(true),
                false,
            )
            .await
            .unwrap();

        let mut baseline = dataset.scan();
        baseline
            .full_text_search(FullTextSearchQuery::new("walk".into()))
            .unwrap();
        assert_eq!(baseline.try_into_batch().await.unwrap().num_rows(), 4);

        let schema = dataset.schema().clone();
        let mut replacements = Vec::with_capacity(dataset.fragments().len());
        for fragment in dataset.get_fragments() {
            let before = fragment.scan().try_into_batch().await.unwrap();
            let values = record_batch!(
                (
                    "i",
                    Int32,
                    before["i"].as_primitive::<Int32Type>().values().to_vec()
                ),
                ("text", Utf8, vec!["running"; before.num_rows()])
            )
            .unwrap();
            replacements.push(
                fragment
                    .write_columns(futures::stream::iter([Ok(values)]), &schema)
                    .await
                    .unwrap(),
            );
        }
        let read_version = dataset.manifest.version;
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::DataReplacement {
                    replacements,
                    data_change: true,
                },
                None,
            ))
            .await
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        assert!(
            stored
                .iter()
                .find(|index| index.name == "text_idx")
                .unwrap()
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .is_empty()
        );
        assert!(
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .all(|index| index.name != "text_idx")
        );
        for (query, expected) in [("run", vec![0, 1, 2, 3]), ("walk", vec![])] {
            let mut scan = dataset.scan();
            let mut query_spec = FullTextSearchQuery::new(query.into());
            if has_explicit_column {
                query_spec = query_spec.with_column("text".into()).unwrap();
            }
            scan.full_text_search(query_spec).unwrap();
            let hits = scan.try_into_batch().await.unwrap();
            let mut values = hits["i"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            assert_eq!(values, expected, "query {query:?}");
            let metadata = scan
                .try_into_stream_with_metadata(
                    MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
                )
                .await
                .unwrap()
                .finish()
                .await
                .unwrap();
            assert_eq!(metadata.total_hits.unwrap().value, expected.len() as u64);
        }
    }

    async fn filtered_values(dataset: &Dataset, predicate: &str) -> Vec<i32> {
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let mut values: Vec<i32> = batch["i"]
            .as_primitive::<Int32Type>()
            .iter()
            .map(|value| value.unwrap())
            .collect();
        values.sort_unstable();
        values
    }

    /// A tagged `frag_reuse_index` is intent, never spliced as it is: the
    /// commit path works out what it adds relative to the read version's
    /// entry and assembles from that. An entry that adds nothing (here an
    /// empty tagged entry on an untagged table) is refused rather than
    /// installed.
    #[tokio::test]
    async fn tagged_entry_adding_nothing_is_refused() {
        let mut dataset = reader_tests::fixture().await;
        let entry = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: FRAG_REUSE_INDEX_NAME.to_string(),
            fields: vec![],
            covering_fields: vec![],
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0u32, 1])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: encode_length_delimited_field(1, &[]),
            })),
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let error = dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::Rewrite {
                        groups: vec![],
                        rewritten_indices: vec![],
                        frag_reuse_index: Some(entry),
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("carries no transitions"),
            "{error}"
        );
    }

    /// The spec excludes tagged histories on stable-row-id tables; a
    /// hand-built rewrite carrying transition intent is refused at assembly,
    /// before anything is written or committed.
    #[tokio::test]
    async fn frag_reuse_rewrite_rejected_on_stable_row_id_dataset() {
        let dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                crate::utils::test::FragmentCount::from(2),
                crate::utils::test::FragmentRowCount::from(4),
                Some(crate::dataset::WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: 4,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert!(dataset.manifest.uses_stable_row_ids());
        // The builder refuses up front.
        let error = frag_reuse_entry_appending(&dataset, vec![])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("stable-row-id"), "{error}");
        // And so does the commit path for an entry built around it.
        let entry = hand_built_entry(&dataset, vec![]).await;
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("stable-row-id"), "{error}");
    }

    /// FIX 1: the assembly's ledger decode uses reader semantics, which skip
    /// transitions with unknown mappings; the writer must refuse to maintain
    /// such a history instead of silently carrying it forward.
    #[tokio::test]
    async fn unknown_mapping_in_history_rejects_rewrite() {
        let mut dataset = reader_tests::fixture().await;
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        // A transition carrying a field this writer does not know: the
        // reader-side decode skips it and flags the history unsupported.
        let mut unknown_raw = transition.encode_to_vec();
        unknown_raw.extend_from_slice(&reader_tests::field(9, b"future-mapping-payload"));
        let content = reader_tests::field(2, &unknown_raw);
        reader_tests::install(&mut dataset, content, destinations, false).await;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        reserve_fragments(&mut dataset, 30).await;
        let version = dataset.latest_version_id().await.unwrap();
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let source_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
        let (new_transition, new_destinations) =
            reader_tests::prepare_partition(&dataset, &source_ids, 20).await;
        // The builder refuses to extend such a history.
        let error = frag_reuse_entry_appending(&dataset, vec![new_transition.clone()])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("cannot maintain"), "{error}");
        // And the commit path refuses an entry assembled around it.
        let entry = hand_built_entry(&dataset, vec![new_transition]).await;
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: new_destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("cannot maintain"), "{error}");
        // Nothing was committed.
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    /// FIX 2: a shallow clone's index metadata is base-stamped and its
    /// external `details.binpb` lives in the SOURCE dataset; the first
    /// rewrite on the clone must resolve it through the entry's base and
    /// carry the lifted legacy content verbatim.
    #[tokio::test]
    async fn shallow_clone_resolves_external_details_from_source_base() {
        // On disk: base-path resolution must reach the SOURCE dataset's
        // store, which in-memory fixtures cannot demonstrate.
        let source_dir = lance_core::utils::tempfile::TempStrDir::default();
        let target_dir = lance_core::utils::tempfile::TempStrDir::default();
        let target_uri = format!("{}/clone", target_dir.as_str());
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                source_dir.as_str(),
                crate::utils::test::FragmentCount::from(2),
                crate::utils::test::FragmentRowCount::from(4),
            )
            .await
            .unwrap();
        // A v0 entry whose details spill to an external file (>200KB).
        let digest = |id: u64| FragDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        };
        let mut versions = Vec::new();
        for i in 0..3500u64 {
            let old_id = 1_000 + i;
            let mut addrs = RoaringTreemap::new();
            for offset in 0..4u64 {
                addrs.insert((old_id << 32) + offset);
            }
            let mut serialized = Vec::new();
            addrs.serialize_into(&mut serialized).unwrap();
            versions.push(FragReuseVersion {
                dataset_version: i + 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs: serialized,
                    old_frags: vec![digest(old_id)],
                    new_frags: vec![digest(100_000 + i)],
                }],
            });
        }
        let details = FragReuseIndexDetails { versions };
        let bitmap: RoaringBitmap = (0..3500u32).map(|i| 100_000 + i).collect();
        let entry = build_frag_reuse_index_metadata(&dataset, None, details, bitmap)
            .await
            .unwrap();
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![entry],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let source_entry = stored_fri(&stored);
        let source_content = load_raw_frag_reuse_content(&dataset, &source_entry)
            .await
            .unwrap();
        assert!(source_content.len() > 204800);

        let version = dataset.manifest.version;
        let mut clone = dataset
            .shallow_clone(target_uri.as_str(), version, None)
            .await
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&clone)
            .await
            .unwrap();
        let cloned_entry = stored_fri(&stored);
        assert!(cloned_entry.base_id.is_some());
        // A v0 entry is carried exactly as before relocation existed: same
        // uuid and details bytes, base-stamped to the source, never lifted.
        assert_eq!(cloned_entry.index_version, 0);
        assert_eq!(cloned_entry.uuid, source_entry.uuid);
        assert_eq!(cloned_entry.index_details, source_entry.index_details);
        assert_eq!(cloned_entry.base_id, Some(0));

        // First rewrite on the clone: assembly must read the source's
        // external details through the entry's base.
        reserve_fragments(&mut clone, 30).await;
        let read_version = clone.manifest.version;
        let old_fragments: Vec<Fragment> = clone.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&clone).await;
        // The complete entry is built from the clone at its read version:
        // the lift reads the source's external details through the entry's
        // base.
        let frag_reuse_index = Some(entry_appending(&clone, vec![transition]).await);
        let clone = crate::dataset::write::CommitBuilder::new(Arc::new(clone))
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
            .unwrap();

        let stored = crate::index::loading::load_all_indices(&clone)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        // The assembled entry carries the source's legacy content verbatim.
        let content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
        assert!(content.starts_with(&source_content));
        let ledger = decode_entry(&clone, &entry).await;
        assert_eq!(ledger.transitions().len(), 3501);
    }

    /// Round-4 addendum: every stable-partition transition must own its row
    /// map. A caller bug reusing an existing map_id would let maintenance of
    /// one transition destroy the map another live transition references, so
    /// the assembly rejects the duplicate by name and nothing commits.
    #[tokio::test]
    async fn duplicate_row_map_id_rejected() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let Some(transition::Mapping::StablePartition(first_mapping)) = &transition.mapping else {
            unreachable!()
        };
        let first_map_id = first_mapping.map_id.clone();
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let mut dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();

        reserve_fragments(&mut dataset, 30).await;
        let version = dataset.latest_version_id().await.unwrap();
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut reused, new_destinations) =
            reader_tests::prepare_partition(&dataset, &[10, 11], 40).await;
        let Some(transition::Mapping::StablePartition(mapping)) = &mut reused.mapping else {
            unreachable!()
        };
        mapping.map_id = first_map_id.clone();
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: new_destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry_appending(&dataset, vec![reused]).await),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains(&first_map_id), "{error}");
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    /// Deferred compaction of fragments no index covers and no lineage reaches
    /// still appends a transition on a tagged table (an index build in flight
    /// may cover them), and trim releases it since no committed index needs it.
    #[tokio::test]
    async fn uncovered_deferred_compaction_appends_a_trimmable_transition() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 20).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();

        // Two two-row fragments outside every bitmap: with a target of four
        // rows they are the only compaction candidates.
        let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from_iter_values(100..102))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();
        let mut dataset = InsertBuilder::new(Arc::new(dataset.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![
                RecordBatch::try_new(
                    schema,
                    vec![Arc::new(Int32Array::from_iter_values(102..104))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry_before = stored_fri(&stored);
        let before = sorted_values(&dataset).await;

        let metrics = crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(metrics.fragments_added, 1);

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_ne!(entry.uuid, entry_before.uuid);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 2);
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
        assert_eq!(
            filtered_values(&dataset, "i >= 100").await,
            (100..104).collect::<Vec<_>>()
        );

        // Trim releases the uncovered transition and keeps the covered one.
        let ledger_before = decode_entry(&dataset, &entry_before).await;
        crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let trimmed = decode_entry(&dataset, &stored_fri(&stored)).await;
        assert_eq!(
            format!("{:?}", trimmed.transitions()),
            format!("{:?}", ledger_before.transitions())
        );
        assert_eq!(sorted_values(&dataset).await, before);
    }

    /// Round 5 item 7: detached commits skip the rebase pipeline, so nothing
    /// would assemble or validate transition intent, and a detached manifest
    /// is outside the version chain where an appended history has meaning.
    /// Both intent-carrying and tagged-entry-carrying rewrites are refused.
    #[tokio::test]
    async fn detached_commit_rejects_transition_intent_and_tagged_entries() {
        let dataset = reader_tests::fixture().await;
        let version = dataset.manifest.version;
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .with_detached(true)
            .execute(Transaction::new(
                version,
                Operation::Rewrite {
                    groups: vec![],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry_appending(&dataset, vec![]).await),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("Detached commits"), "{error}");

        let entry = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: FRAG_REUSE_INDEX_NAME.to_string(),
            fields: vec![],
            covering_fields: vec![],
            dataset_version: version,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0u32, 1])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: encode_length_delimited_field(1, &[]),
            })),
            index_version: 1,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .with_detached(true)
            .execute(Transaction::new(
                version,
                Operation::Rewrite {
                    groups: vec![],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("Detached commits"), "{error}");
    }

    /// Round 5 item 9: a destination fragment carrying a deletion file is
    /// rejected by the binding even when its digest claims zero deletions.
    #[tokio::test]
    async fn destination_with_deletion_file_rejected() {
        let dataset = reader_tests::fixture().await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, mut destinations) = reader_tests::prepare(&dataset).await;
        destinations[0].deletion_file = Some(lance_table::format::DeletionFile {
            read_version: 1,
            id: 1,
            file_type: lance_table::format::DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });
        let error = build_frag_reuse_rewrite_entry(
            &dataset,
            &[transition],
            &[RewriteGroup {
                old_fragments,
                new_fragments: destinations,
            }],
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("carries a deletion file"),
            "{error}"
        );
    }

    /// Round 6 item 1: the commit path renumbers destination id 0
    /// (`fragments_with_ids` treats it as unassigned), which would strand
    /// the recorded destination id; assembly must reject it up front.
    #[tokio::test]
    async fn unassigned_destination_id_rejected_at_commit() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut transition, mut destinations) = reader_tests::prepare(&dataset).await;
        destinations[0].id = 0;
        transition.destinations[0].id = 0;
        let read_version = dataset.manifest.version;
        let entry = hand_built_entry(&dataset, vec![transition]).await;
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("unassigned"), "{error}");
        assert_eq!(dataset.latest_version_id().await.unwrap(), read_version);
    }

    /// Round 6 item 1: a destination id colliding with a fragment that is
    /// live in the manifest (here one of the rewrite's own sources) is
    /// rejected; destinations must use freshly reserved ids.
    #[tokio::test]
    async fn live_destination_id_rejected_at_commit() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (mut transition, mut destinations) = reader_tests::prepare(&dataset).await;
        destinations[0].id = 1;
        transition.destinations[0].id = 1;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(hand_built_entry(&dataset, vec![transition]).await);
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("already live"), "{error}");
    }

    async fn indexed_three_fragment_dataset() -> Dataset {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(
                crate::utils::test::FragmentCount::from(3),
                crate::utils::test::FragmentRowCount::from(4),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["i"],
                lance_index::IndexType::Scalar,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    /// Tag the table by rewriting fragment 0 only, leaving 1 and 2 as
    /// indexed compaction candidates.
    async fn tag_fragment_zero(mut dataset: Dataset) -> Dataset {
        reserve_fragments(&mut dataset, 40).await;
        let old_fragments: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| f.id == 0)
            .cloned()
            .collect();
        let (transition, destinations) = reader_tests::prepare_partition(&dataset, &[0], 10).await;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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

    /// Round 6 item 2: a source fragment with a deletion file whose count
    /// was never materialized in the manifest. The digests and the rewrite
    /// group must be built from the same normalized metadata, so the commit
    /// succeeds and conservation uses the real deleted count.
    #[tokio::test]
    async fn deferred_compaction_materializes_missing_deletion_counts() {
        let mut dataset = indexed_three_fragment_dataset().await;
        dataset.delete("i = 5").await.unwrap();
        // Strip the materialized count, as a legacy writer may leave it.
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        let deletion = fragments
            .iter_mut()
            .find(|f| f.id == 1)
            .unwrap()
            .deletion_file
            .as_mut()
            .unwrap();
        assert!(deletion.num_deleted_rows.is_some());
        deletion.num_deleted_rows = None;
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;
        assert!(
            dataset
                .fragments()
                .iter()
                .find(|f| f.id == 1)
                .unwrap()
                .deletion_file
                .as_ref()
                .unwrap()
                .num_deleted_rows
                .is_none()
        );

        let mut dataset = tag_fragment_zero(dataset).await;

        // Deferred compaction over everything, including the fragment with
        // the unmaterialized deletion count.
        let metrics = crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 4);
        assert_eq!(metrics.fragments_added, 2);

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 3);
        assert!(ledger.consumer(1).is_some());
        // Conservation held with the real deleted count: 12 rows minus one.
        assert_eq!(dataset.count_rows(None).await.unwrap(), 11);
        assert_eq!(filtered_values(&dataset, "i = 5").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 4").await, vec![4]);
    }

    /// Round 6 item 2: heavy deletions (three of four rows) flow through
    /// the same normalized digests; conservation and translation stay
    /// correct. A source with EVERY row deleted cannot be produced through
    /// the public API (the delete path drops fully-deleted fragments from
    /// the manifest); `normalize_source_fragments` keeping such a fragment
    /// is covered by a unit test next to it in `optimize`.
    #[tokio::test]
    async fn deferred_compaction_consumes_heavily_deleted_source() {
        let mut dataset = indexed_three_fragment_dataset().await;
        dataset.delete("i >= 9").await.unwrap();
        let mut dataset = tag_fragment_zero(dataset).await;

        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        let ledger = decode_entry(&dataset, &entry).await;
        assert!(ledger.consumer(2).is_some());
        assert_eq!(dataset.count_rows(None).await.unwrap(), 9);
        assert_eq!(filtered_values(&dataset, "i = 8").await, vec![8]);
        assert_eq!(filtered_values(&dataset, "i >= 9").await, Vec::<i32>::new());
    }

    /// A legacy vector index whose details cannot be inferred yet must not pin
    /// the uninferred entry in the tagged listing: once its files are readable
    /// again, `load_indices` serves the inferred details.
    #[tokio::test]
    async fn tagged_listing_is_not_cached_before_inference_succeeds() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(8)),
            )
            .into_dataset(
                test_dir.as_str(),
                crate::utils::test::FragmentCount::from(2),
                crate::utils::test::FragmentRowCount::from(64),
            )
            .await
            .unwrap();
        reserve_fragments(&mut dataset, 20).await;
        let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
        let mut dataset = shallow_clone::commit_stable_partition(dataset, &source_ids, 10).await;
        dataset
            .create_index(
                &["vec"],
                lance_index::IndexType::Vector,
                Some("vec_idx".into()),
                &VectorIndexParams::with_ivf_sq_params(
                    MetricType::Cosine,
                    IvfBuildParams::new(2),
                    SQBuildParams::default(),
                ),
                false,
            )
            .await
            .unwrap();

        let vec_idx = |listing: &[IndexMetadata]| {
            listing
                .iter()
                .find(|idx| idx.name == "vec_idx")
                .cloned()
                .unwrap()
        };
        let mut legacy = dataset.load_indices().await.unwrap().as_ref().clone();
        // Inference reads the quantizer from the auxiliary file; hiding it fails
        // inference without failing the listing.
        let aux_file = std::path::Path::new(test_dir.as_str())
            .join("_indices")
            .join(vec_idx(&legacy).uuid.to_string())
            .join(INDEX_AUXILIARY_FILE_NAME);
        let hidden = aux_file.with_extension("hidden");
        std::fs::rename(&aux_file, &hidden).unwrap();

        // Store the index without vector details, as one built before they were
        // recorded is. Inference fails, so the commit cannot migrate it.
        for idx in legacy.iter_mut().filter(|idx| idx.name == "vec_idx") {
            idx.index_details = Some(Arc::new(vector_index_details_default()));
        }
        let raw_key = IndexMetadataKey {
            version: dataset.manifest.version,
            store_identity: &dataset.table_state.storage.store_prefix,
            e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
        };
        dataset
            .index_cache
            .insert_with_key(&raw_key, Arc::new(legacy))
            .await;
        dataset.delete("false").await.unwrap();

        let dataset = crate::dataset::builder::DatasetBuilder::from_uri(test_dir.as_str())
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let listing = dataset.load_indices().await.unwrap();
        assert!(
            vec_idx(&listing).index_details.unwrap().value.is_empty(),
            "inference must fail while the auxiliary file is unreadable"
        );

        std::fs::rename(&hidden, &aux_file).unwrap();
        let listing = dataset.load_indices().await.unwrap();
        assert_eq!(
            derive_vector_index_type(&vec_idx(&listing).index_details.unwrap()),
            "IVF_SQ",
            "the tagged listing pinned the uninferred details"
        );
        assert!(Arc::ptr_eq(
            &listing,
            &dataset.load_indices().await.unwrap()
        ));
    }

    /// Shallow-cloning tagged histories. All fixtures are on-disk: base-path
    /// resolution must reach the SOURCE dataset's store, which `memory://`
    /// fixtures cannot demonstrate (each URI is its own store).
    mod shallow_clone {
        use super::*;
        use futures::TryStreamExt;
        use lance_table::io::commit::{
            CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
            RenameCommitHandler,
        };

        /// An on-disk two-fragment dataset with a committed scalar index.
        pub(super) async fn disk_fixture(uri: &str) -> Dataset {
            let mut dataset = lance_datagen::gen_batch()
                .col("i", lance_datagen::array::step::<Int32Type>())
                .into_dataset(
                    uri,
                    crate::utils::test::FragmentCount::from(2),
                    crate::utils::test::FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["i"],
                    lance_index::IndexType::Scalar,
                    Some("i_idx".into()),
                    &lance_index::scalar::ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
            dataset
        }

        /// Commit one stable-partition rewrite over `source_ids`, writing its
        /// row map into the dataset's own `_fri/`.
        pub(super) async fn commit_stable_partition(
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
            let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
            crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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

        /// The `_fri/<map_id>/` directories under the dataset's own base.
        pub(super) async fn list_fri_map_dirs(dataset: &Dataset) -> Vec<String> {
            let prefix = dataset.table_state.base.clone().join("_fri");
            let mut ids = HashSet::new();
            let mut stream = dataset.table_state.storage.list(Some(&prefix));
            loop {
                match stream.try_next().await {
                    Ok(Some(meta)) => {
                        let relative = meta
                            .location
                            .as_ref()
                            .strip_prefix(prefix.as_ref())
                            .unwrap()
                            .trim_start_matches('/');
                        ids.insert(relative.split('/').next().unwrap().to_string());
                    }
                    Ok(None) => break,
                    Err(lance_io::storage::Error::NotFound { .. }) => break,
                    Err(e) => panic!("{e}"),
                }
            }
            let mut ids: Vec<String> = ids.into_iter().collect();
            ids.sort();
            ids
        }

        /// The stable-partition `base_id`s of the entry's transitions, in
        /// lineage order.
        pub(super) fn stable_partition_bases(ledger: &FragReuseLedger) -> Vec<Option<u32>> {
            ledger
                .transitions()
                .iter()
                .filter_map(|transition| match transition.mapping() {
                    Mapping::StablePartition(partition) => Some(partition.base_id),
                    _ => None,
                })
                .collect()
        }

        /// Commit a v0 entry big enough (>200KB) that its lifted tagged form
        /// spills details to an external file. Returns the v0 content bytes.
        pub(super) async fn commit_big_v0_entry(dataset: &mut Dataset) -> Vec<u8> {
            let digest = |id: u64| FragDigest {
                id,
                physical_rows: 4,
                num_deleted_rows: 0,
            };
            let mut versions = Vec::new();
            for i in 0..3500u64 {
                let old_id = 1_000 + i;
                let mut addrs = RoaringTreemap::new();
                for offset in 0..4u64 {
                    addrs.insert((old_id << 32) + offset);
                }
                let mut serialized = Vec::new();
                addrs.serialize_into(&mut serialized).unwrap();
                versions.push(FragReuseVersion {
                    dataset_version: i + 1,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: serialized,
                        old_frags: vec![digest(old_id)],
                        new_frags: vec![digest(100_000 + i)],
                    }],
                });
            }
            let details = FragReuseIndexDetails { versions };
            let bitmap: RoaringBitmap = (0..3500u32).map(|i| 100_000 + i).collect();
            let entry = build_frag_reuse_index_metadata(dataset, None, details, bitmap)
                .await
                .unwrap();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![entry],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(dataset)
                .await
                .unwrap();
            load_raw_frag_reuse_content(dataset, &stored_fri(&stored))
                .await
                .unwrap()
        }

        /// Delegates everything except latest-location resolution, which
        /// fails with a non-NotFound error for base paths ending in
        /// `fail_suffix`. Shared by the shallow- and deep-clone preflight
        /// tests.
        #[derive(Debug)]
        pub(super) struct FailingResolver {
            pub(super) inner: RenameCommitHandler,
            pub(super) fail_suffix: &'static str,
        }

        #[lance_derive::async_trait]
        impl CommitHandler for FailingResolver {
            async fn resolve_latest_location(
                &self,
                base_path: &Path,
                storage: &Storage,
            ) -> lance_core::Result<ManifestLocation> {
                if base_path.as_ref().ends_with(self.fail_suffix) {
                    return Err(Error::io("injected resolver outage"));
                }
                self.inner.resolve_latest_location(base_path, storage).await
            }

            async fn commit(
                &self,
                manifest: &mut Manifest,
                indices: Option<Vec<IndexMetadata>>,
                base_path: &Path,
                storage: &Storage,
                manifest_writer: ManifestWriter,
                naming_scheme: ManifestNamingScheme,
                transaction: Option<lance_table::format::Transaction>,
            ) -> std::result::Result<ManifestLocation, CommitError> {
                self.inner
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await
            }
        }

        /// Test 1: cloning a tagged table relocates the row-map references
        /// into the clone's base mapping instead of rejecting. Queries on the
        /// clone translate through row maps read from the SOURCE's `_fri/`.
        #[rstest::rstest]
        #[case::inline(false)]
        #[case::external(true)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_relocates_row_map_references(#[case] external: bool) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let v0_content = if external {
                commit_big_v0_entry(&mut dataset).await
            } else {
                Vec::new()
            };
            reserve_fragments(&mut dataset, 20).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let stored = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap();
            let source_entry = stored_fri(&stored);
            assert_eq!(source_entry.index_version, 1);
            let source_content = load_raw_frag_reuse_content(&dataset, &source_entry)
                .await
                .unwrap();
            assert_eq!(source_content.len() > 204800, external);

            let version = dataset.manifest.version;
            let clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();

            // The relocated entry lives in the clone under a fresh uuid; the
            // rest of its metadata is carried over.
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert!(is_tagged(&entry));
            assert_ne!(entry.uuid, source_entry.uuid);
            assert_eq!(entry.base_id, None);
            assert_eq!(entry.index_version, 1);
            assert_eq!(entry.fragment_bitmap, source_entry.fragment_bitmap);
            assert_eq!(entry.dataset_version, source_entry.dataset_version);
            let proto = FragmentReuseIndexDetails::decode(
                entry.index_details.as_ref().unwrap().value.as_slice(),
            )
            .unwrap();
            if external {
                // Spilled to the CLONE's own `_indices/<new uuid>/`.
                assert!(matches!(proto.content, Some(Content::External(_))));
            } else {
                assert!(matches!(proto.content, Some(Content::Inline(_))));
            }

            // The source's own base got the clone's freshly assigned id;
            // records without base references are carried verbatim.
            let clone_content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
            assert!(clone_content.starts_with(&v0_content));
            assert_ne!(clone_content, source_content);
            let ledger = decode_entry(&clone, &entry).await;
            assert_eq!(ledger.transitions().len(), if external { 3501 } else { 1 });
            assert_eq!(stable_partition_bases(&ledger), vec![Some(0)]);
            assert!(clone.manifest.base_paths[&0].is_dataset_root);

            // The row-map files were NOT copied: the clone has no `_fri/` of
            // its own and reads the source's.
            assert!(list_fri_map_dirs(&clone).await.is_empty());
            assert_eq!(list_fri_map_dirs(&dataset).await.len(), 1);
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
            assert_eq!(filtered_values(&clone, "i >= 4").await, vec![4, 5, 6, 7]);
            // The source is untouched and still answers identically.
            assert_eq!(sorted_values(&dataset).await, before);
            assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
        }

        /// Test 2: a new stable-partition rewrite on the CLONE appends onto
        /// the relocated entry, mixing a source-base mapping with a
        /// clone-base one; both translation hops resolve correctly.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn stable_partition_on_clone_mixes_bases() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 40).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let source_map_dirs = list_fri_map_dirs(&dataset).await;

            let version = dataset.manifest.version;
            let mut clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let relocated_content = load_raw_frag_reuse_content(&clone, &stored_fri(&stored))
                .await
                .unwrap();

            reserve_fragments(&mut clone, 40).await;
            let clone = commit_stable_partition(clone, &[10, 11], 20).await;

            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert_eq!(entry.base_id, None);
            // Appended onto the relocated entry, its bytes verbatim.
            let content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
            assert!(content.starts_with(&relocated_content));
            let ledger = decode_entry(&clone, &entry).await;
            assert_eq!(ledger.transitions().len(), 2);
            assert_eq!(stable_partition_bases(&ledger), vec![Some(0), None]);

            // The new row map lives in the clone's own `_fri/`; the first
            // hop's map is still only in the source's.
            let clone_map_dirs = list_fri_map_dirs(&clone).await;
            assert_eq!(clone_map_dirs.len(), 1);
            assert!(!source_map_dirs.contains(&clone_map_dirs[0]));
            assert_eq!(list_fri_map_dirs(&dataset).await, source_map_dirs);

            // Queries translate through both hops (source-base then
            // clone-base row map).
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
            assert_eq!(filtered_values(&clone, "i >= 4").await, vec![4, 5, 6, 7]);
        }

        /// Test 3: clone of a clone. The first hop's mapping keeps its
        /// carried-over base id, the second hop's own-base mapping gets the
        /// freshly assigned one.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn chained_clone_remaps_both_hops() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone1_uri = format!("{}/clone1", clone_dir.as_str());
            let clone2_uri = format!("{}/clone2", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 40).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;

            let version = dataset.manifest.version;
            let mut clone1 = dataset
                .shallow_clone(clone1_uri.as_str(), version, None)
                .await
                .unwrap();
            reserve_fragments(&mut clone1, 40).await;
            let mut clone1 = commit_stable_partition(clone1, &[10, 11], 20).await;

            let version = clone1.manifest.version;
            let clone2 = clone1
                .shallow_clone(clone2_uri.as_str(), version, None)
                .await
                .unwrap();

            // Both hops' bases are present under their expected ids.
            assert_eq!(clone2.manifest.base_paths.len(), 2);
            assert!(
                clone2.manifest.base_paths[&0]
                    .path
                    .ends_with(source_dir.as_str())
            );
            assert!(clone2.manifest.base_paths[&1].path.ends_with("clone1"));

            let stored = crate::index::loading::load_all_indices(&clone2)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert_eq!(entry.base_id, None);
            let ledger = decode_entry(&clone2, &entry).await;
            assert_eq!(stable_partition_bases(&ledger), vec![Some(0), Some(1)]);

            // Nothing was copied; both row maps are read from their homes.
            assert!(list_fri_map_dirs(&clone2).await.is_empty());
            assert_eq!(sorted_values(&clone2).await, before);
            assert_eq!(filtered_values(&clone2, "i = 3").await, vec![3]);
            assert_eq!(filtered_values(&clone2, "i >= 4").await, vec![4, 5, 6, 7]);
        }

        /// Test 4a: trim on the clone splices retained records verbatim, so a
        /// retained source-base mapping keeps its stamped base id while a
        /// drained record is dropped.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn trim_on_clone_preserves_relocated_bases() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;

            // A v0 legacy version over synthetic fragments: after the clone
            // it is trimmable (disjoint from every index) while the
            // stable-partition transition is still pinned by `i_idx`.
            let mut addrs = RoaringTreemap::new();
            for offset in 0..4u64 {
                addrs.insert((100 << 32) + offset);
            }
            let mut changed_row_addrs = Vec::new();
            addrs.serialize_into(&mut changed_row_addrs).unwrap();
            let digest = |id: u64| FragDigest {
                id,
                physical_rows: 4,
                num_deleted_rows: 0,
            };
            let details = FragReuseIndexDetails {
                versions: vec![FragReuseVersion {
                    dataset_version: 1,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs,
                        old_frags: vec![digest(100)],
                        new_frags: vec![digest(110)],
                    }],
                }],
            };
            let v0_entry = build_frag_reuse_index_metadata(
                &dataset,
                None,
                details,
                RoaringBitmap::from_iter([110u32]),
            )
            .await
            .unwrap();
            dataset
                .apply_commit(
                    Transaction::new(
                        dataset.manifest.version,
                        Operation::CreateIndex {
                            new_indices: vec![v0_entry],
                            removed_indices: vec![],
                        },
                        None,
                    ),
                    &Default::default(),
                    &Default::default(),
                )
                .await
                .unwrap();

            reserve_fragments(&mut dataset, 20).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;

            let version = dataset.manifest.version;
            let mut clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let pre_trim_entry = stored_fri(&stored);
            let pre_trim_content = load_raw_frag_reuse_content(&clone, &pre_trim_entry)
                .await
                .unwrap();

            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut clone)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert_ne!(entry.uuid, pre_trim_entry.uuid);
            let trimmed_content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
            // The legacy version is gone; the retained transition is the
            // exact byte suffix of the relocated entry, base stamp included.
            assert!(pre_trim_content.ends_with(&trimmed_content));
            assert!(trimmed_content.len() < pre_trim_content.len());
            let ledger = decode_entry(&clone, &entry).await;
            assert_eq!(ledger.transitions().len(), 1);
            assert_eq!(stable_partition_bases(&ledger), vec![Some(0)]);
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
        }

        /// Test 4b: the clone's `_fri/` garbage collection enumerates only
        /// its own directory, so draining and cleaning the clone never
        /// deletes the source's row-map files.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_fri_gc_spares_source_row_maps() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 40).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let source_map_dirs = list_fri_map_dirs(&dataset).await;
            assert_eq!(source_map_dirs.len(), 1);

            let version = dataset.manifest.version;
            let mut clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();
            reserve_fragments(&mut clone, 40).await;
            let mut clone = commit_stable_partition(clone, &[10, 11], 20).await;
            assert_eq!(list_fri_map_dirs(&clone).await.len(), 1);

            // Drain: rebuild the index over the final destinations, trim the
            // entry away entirely.
            clone
                .create_index(
                    &["i"],
                    lance_index::IndexType::Scalar,
                    Some("i_idx".into()),
                    &lance_index::scalar::ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut clone)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            assert!(!stored.iter().any(|idx| idx.name == FRAG_REUSE_INDEX_NAME));

            // Expire every old clone version and collect aggressively.
            crate::dataset::cleanup::cleanup_old_versions(
                &clone,
                crate::dataset::cleanup::CleanupPolicyBuilder::default()
                    .before_timestamp(
                        chrono::Utc::now() + chrono::TimeDelta::try_seconds(10).unwrap(),
                    )
                    .delete_unverified(true)
                    .error_if_tagged_old_versions(false)
                    .build(),
            )
            .await
            .unwrap();

            // The clone's own released map is collected; the source's map is
            // outside the clone's `_fri/` and survives untouched.
            assert!(list_fri_map_dirs(&clone).await.is_empty());
            assert_eq!(list_fri_map_dirs(&dataset).await, source_map_dirs);
            assert_eq!(sorted_values(&dataset).await, before);
            assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
            assert_eq!(sorted_values(&clone).await, before);
        }

        /// Test 5: a history this writer cannot fully interpret is not
        /// relocated: the clone is rejected whether the opacity sits inside a
        /// transition (unknown mapping fields) or beside the known records
        /// (unknown envelope field).
        #[rstest::rstest]
        #[case::unknown_transition_field(false)]
        #[case::unknown_envelope_record(true)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_rejects_uninterpretable_history(#[case] envelope: bool) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let (transition, destinations) = reader_tests::prepare(&dataset).await;
            let content = if envelope {
                let mut content = reader_tests::field(2, &transition.encode_to_vec());
                content.extend(reader_tests::field(3, b"future record"));
                content
            } else {
                let mut raw = transition.encode_to_vec();
                raw.extend(reader_tests::field(9, b"future mapping payload"));
                reader_tests::field(2, &raw)
            };
            reader_tests::install(&mut dataset, content, destinations, false).await;
            let indices = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .as_ref()
                .clone();
            reader_tests::persist_fixture(&mut dataset, indices).await;

            let version = dataset.manifest.version;
            let error = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(
                error.to_string().to_lowercase().contains("upgrade"),
                "{error}"
            );
            // Nothing was created at the target.
            assert!(Dataset::open(clone_uri.as_str()).await.is_err());
            assert_eq!(dataset.manifest.version, version);
        }

        /// The `_indices/<uuid>/` directories under the dataset's own base.
        async fn list_index_dirs(dataset: &Dataset) -> Vec<String> {
            let prefix = dataset
                .table_state
                .base
                .clone()
                .join(crate::dataset::INDICES_DIR);
            let mut ids = HashSet::new();
            let mut stream = dataset.table_state.storage.list(Some(&prefix));
            loop {
                match stream.try_next().await {
                    Ok(Some(meta)) => {
                        let relative = meta
                            .location
                            .as_ref()
                            .strip_prefix(prefix.as_ref())
                            .unwrap()
                            .trim_start_matches('/');
                        ids.insert(relative.split('/').next().unwrap().to_string());
                    }
                    Ok(None) => break,
                    Err(lance_io::storage::Error::NotFound { .. }) => break,
                    Err(e) => panic!("{e}"),
                }
            }
            let mut ids: Vec<String> = ids.into_iter().collect();
            ids.sort();
            ids
        }

        /// Owner-required regression: the PARENT's cleanup must not delete
        /// `_fri/` row maps a branch still translates through.
        ///
        /// 1. Tagged source (stable-partition mapping), `create_branch` a
        ///    child (the branch carries a relocated entry stamped to the
        ///    parent base).
        /// 2. The source rebuilds its index and trims its FRI history away.
        /// 3. The source's cleanup expires the older versions.
        /// 4. The child's indexed queries still succeed, opening the
        ///    source's row map. Retaining the branch-point manifest alone is
        ///    not enough: the map ids must be collected into the referenced
        ///    set explicitly.
        ///
        /// The control case runs the same drain without a branch: nothing
        /// references the map and cleanup collects it.
        #[rstest::rstest]
        #[case::branch_pins_the_map(true)]
        #[case::no_branch_releases_the_map(false)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn parent_cleanup_spares_row_maps_a_branch_translates_through(
            #[case] with_branch: bool,
        ) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let mut parent = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut parent, 20).await;
            let before = sorted_values(&parent).await;
            let source_ids: Vec<u64> = parent.fragments().iter().map(|f| f.id).collect();
            let mut parent = commit_stable_partition(parent, &source_ids, 10).await;
            let map_dirs = list_fri_map_dirs(&parent).await;
            assert_eq!(map_dirs.len(), 1);

            let child_uri = if with_branch {
                let version = parent.manifest.version;
                let child = parent.create_branch("child", version, None).await.unwrap();
                // The branch's relocated entry reads the parent's row map in
                // place, through the base stamped at branch creation.
                let stored = crate::index::loading::load_all_indices(&child)
                    .await
                    .unwrap();
                let entry = stored_fri(&stored);
                assert_eq!(entry.base_id, None);
                let ledger = decode_entry(&child, &entry).await;
                assert_eq!(stable_partition_bases(&ledger), vec![Some(0)]);
                Some(child.uri().to_string())
            } else {
                None
            };

            // The parent drains: index rebuilt over the destinations, tagged
            // history trimmed away entirely.
            parent
                .create_index(
                    &["i"],
                    lance_index::IndexType::Scalar,
                    Some("i_idx".into()),
                    &lance_index::scalar::ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut parent)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&parent)
                .await
                .unwrap();
            assert!(!stored.iter().any(|idx| idx.name == FRAG_REUSE_INDEX_NAME));

            // Expire every old parent version.
            crate::dataset::cleanup::cleanup_old_versions(
                &parent,
                crate::dataset::cleanup::CleanupPolicyBuilder::default()
                    .before_timestamp(
                        chrono::Utc::now() + chrono::TimeDelta::try_seconds(10).unwrap(),
                    )
                    .delete_unverified(true)
                    .error_if_tagged_old_versions(false)
                    .build(),
            )
            .await
            .unwrap();

            if let Some(child_uri) = child_uri {
                // The branch pins the row map, and the child (opened fresh,
                // no warm caches) still translates through it.
                assert_eq!(list_fri_map_dirs(&parent).await, map_dirs);
                let child = Dataset::open(child_uri.as_str()).await.unwrap();
                assert_eq!(sorted_values(&child).await, before);
                assert_eq!(filtered_values(&child, "i = 3").await, vec![3]);
                assert_eq!(filtered_values(&child, "i >= 4").await, vec![4, 5, 6, 7]);
            } else {
                // Control: nothing references the map; the same cleanup
                // collects it.
                assert!(list_fri_map_dirs(&parent).await.is_empty());
            }
        }

        /// The relocation must not silently strip nested unknown fields:
        /// `base_id` is patched at the wire level, so extensions inside the
        /// stable-partition submessage or a fragment digest (exactly the
        /// shape `base_id` itself was added in) survive byte-identically.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_preserves_unknown_nested_wire_fields() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let before = sorted_values(&dataset).await;
            let (transition, destinations) = reader_tests::prepare(&dataset).await;

            // Re-encode the transition by hand, planting unknown subfields
            // inside the first source digest and the stable-partition
            // submessage.
            let Some(transition::Mapping::StablePartition(partition)) = &transition.mapping else {
                unreachable!()
            };
            let mut partition_bytes = partition.encode_to_vec();
            partition_bytes.extend(reader_tests::field(9, b"stable-partition-extension"));
            let build_transition = |partition_bytes: &[u8]| {
                let mut raw = Vec::new();
                for (position, digest) in transition.sources.iter().enumerate() {
                    let mut digest_bytes = digest.encode_to_vec();
                    if position == 0 {
                        digest_bytes.extend(reader_tests::field(9, b"digest-extension"));
                    }
                    raw.extend(reader_tests::field(1, &digest_bytes));
                }
                for digest in transition.destinations.iter() {
                    raw.extend(reader_tests::field(2, &digest.encode_to_vec()));
                }
                raw.extend(reader_tests::field(4, partition_bytes));
                reader_tests::field(2, &raw)
            };
            let content = build_transition(&partition_bytes);
            reader_tests::install(&mut dataset, content, destinations, false).await;
            let indices = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .as_ref()
                .clone();
            reader_tests::persist_fixture(&mut dataset, indices).await;

            let version = dataset.manifest.version;
            let clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();

            // Byte-exact expectation: everything identical except the
            // stable-partition submessage gains `base_id = 0` (field 3,
            // varint) appended after its preserved unknown field.
            let mut expected_partition = partition_bytes.clone();
            expected_partition.extend([0x18, 0x00]);
            let expected = build_transition(&expected_partition);
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            let clone_content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
            assert_eq!(clone_content, expected);

            // The relocated history still resolves and translates.
            let ledger = decode_entry(&clone, &entry).await;
            assert_eq!(stable_partition_bases(&ledger), vec![Some(0)]);
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
        }

        /// Parity with `deep_clone`: shallow-cloning onto a URI where a
        /// dataset already lives fails before anything is written there, so
        /// a tagged clone cannot pollute a live dataset's `_indices/` with
        /// staged details.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_onto_existing_dataset_rejected() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let target_dir = lance_core::utils::tempfile::TempStrDir::default();
            let target_uri = format!("{}/occupied", target_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            // External details: without the pre-check, the relocation would
            // stage a spilled details file into the occupied target.
            commit_big_v0_entry(&mut dataset).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;

            let occupied = lance_datagen::gen_batch()
                .col("j", lance_datagen::array::step::<Int32Type>())
                .into_dataset(
                    target_uri.as_str(),
                    crate::utils::test::FragmentCount::from(1),
                    crate::utils::test::FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            let occupied_version = occupied.manifest.version;
            assert!(list_index_dirs(&occupied).await.is_empty());

            let version = dataset.manifest.version;
            let error = dataset
                .shallow_clone(target_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, Error::DatasetAlreadyExists { .. }),
                "{error}"
            );
            // Nothing was staged in the occupied dataset.
            assert!(list_index_dirs(&occupied).await.is_empty());
            let reopened = Dataset::open(target_uri.as_str()).await.unwrap();
            assert_eq!(reopened.manifest.version, occupied_version);
        }

        /// The target preflight only lets a definitive "no dataset here"
        /// resolution permit the clone: any other resolver failure (storage,
        /// auth, corrupt listing) aborts before anything is written, instead
        /// of treating an uninspectable target as absent.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn clone_preflight_propagates_resolver_errors() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/flaky-target", clone_dir.as_str());
            // Build the tagged source normally, then reopen it with the
            // failing resolver installed as its commit handler.
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let version = dataset.manifest.version;
            drop(dataset);
            let mut dataset =
                crate::dataset::builder::DatasetBuilder::from_uri(source_dir.as_str())
                    .with_read_params(crate::dataset::ReadParams {
                        commit_handler: Some(Arc::new(FailingResolver {
                            inner: RenameCommitHandler,
                            fail_suffix: "flaky-target",
                        })),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap();

            let error = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error}");
            assert!(
                error.to_string().contains("injected resolver outage"),
                "{error}"
            );
            // The clone did not proceed: nothing was written to the target.
            assert!(!std::path::Path::new(clone_uri.as_str()).exists());
        }

        /// A clone commit that conclusively fails must delete the details
        /// file it staged in the target, alongside its transaction file.
        /// Driven through the internal commit path: the public
        /// `shallow_clone` rejects an occupied target before staging, so the
        /// racing case is simulated by committing the same clone twice.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn failed_clone_commit_cleans_staged_details() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/clone", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            commit_big_v0_entry(&mut dataset).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;

            let version = dataset.manifest.version;
            let clone = dataset
                .shallow_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();
            // Exactly the relocated entry's spilled details dir.
            let staged = list_index_dirs(&clone).await;
            assert_eq!(staged.len(), 1);

            let transaction = Transaction::new(
                version,
                Operation::Clone {
                    is_shallow: true,
                    ref_name: None,
                    ref_version: version,
                    ref_path: dataset.uri().to_string(),
                    branch_name: None,
                },
                None,
            );
            let error = crate::io::commit::commit_new_dataset(
                &dataset.table_state.storage,
                None,
                &dataset.table_state.commit_handler,
                &clone.table_state.base,
                clone.uri(),
                &transaction,
                &Default::default(),
                clone.table_state.manifest_location.naming_scheme,
                dataset.table_state.metadata_cache.as_ref(),
                dataset.session.clone(),
                false,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(error, Error::DatasetAlreadyExists { .. }),
                "{error}"
            );
            // The retry's staged details file was deleted again; only the
            // committed clone's remains.
            assert_eq!(list_index_dirs(&clone).await, staged);
        }
    }

    mod deep_clone {
        use super::shallow_clone::{
            FailingResolver, commit_big_v0_entry, commit_stable_partition, disk_fixture,
            list_fri_map_dirs, stable_partition_bases,
        };
        use super::*;

        /// A tagged source whose single row map lives at `_fri/<map_id>/`:
        /// the dataset, the map directory and the mapping file's path.
        async fn tagged_source(uri: &str) -> (Dataset, Path, Path) {
            let mut dataset = disk_fixture(uri).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let map_dirs = list_fri_map_dirs(&dataset).await;
            assert_eq!(map_dirs.len(), 1);
            let map_dir = dataset
                .table_state
                .base
                .clone()
                .join("_fri")
                .join(map_dirs[0].as_str());
            let mapping = map_dir
                .clone()
                .join(lance_index::frag_reuse::stable_partition::MAPPING_FILE);
            (dataset, map_dir, mapping)
        }

        /// The copy is validated before anything is written: a referenced
        /// row map whose mapping file is missing fails the clone, not the
        /// clone's first translating query.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_rejects_missing_mapping_file() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/deep", clone_dir.as_str());
            let (mut dataset, map_dir, mapping) = tagged_source(source_dir.as_str()).await;
            // The directory still lists a file, so only the mapping file's
            // own presence can catch this.
            dataset
                .table_state
                .storage
                .put(&map_dir.join("stray.bin"), b"x")
                .await
                .unwrap();
            dataset.table_state.storage.delete(&mapping).await.unwrap();

            let version = dataset.manifest.version;
            let error = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("has no"), "{error}");
            assert!(
                !std::path::Path::new(&clone_uri).exists(),
                "nothing may be written before the history is validated"
            );
        }

        /// A mapping file whose size differs from the one the history
        /// records is refused the same way.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_rejects_mapping_file_size_mismatch() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/deep", clone_dir.as_str());
            let (mut dataset, _, mapping) = tagged_source(source_dir.as_str()).await;
            let bytes = dataset
                .table_state
                .storage
                .open(&mapping)
                .await
                .unwrap()
                .get_all()
                .await
                .unwrap();
            dataset
                .table_state
                .storage
                .put(&mapping, &bytes[..bytes.len() - 1])
                .await
                .unwrap();

            let version = dataset.manifest.version;
            let error = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("the history records"), "{error}");
            assert!(!std::path::Path::new(&clone_uri).exists());
        }

        /// Test 1: deep-cloning a tagged table copies its row maps into the
        /// clone's own `_fri/` and rewrites the entry with local references,
        /// so the clone is truly independent of the source.
        #[rstest::rstest]
        #[case::inline(false)]
        #[case::external(true)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_copies_row_maps_and_is_independent(#[case] external: bool) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/deep", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let v0_content = if external {
                commit_big_v0_entry(&mut dataset).await
            } else {
                Vec::new()
            };
            reserve_fragments(&mut dataset, 20).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let stored = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap();
            let source_entry = stored_fri(&stored);
            assert_eq!(source_entry.index_version, 1);
            let source_content = load_raw_frag_reuse_content(&dataset, &source_entry)
                .await
                .unwrap();
            assert_eq!(source_content.len() > 204800, external);
            let source_map_dirs = list_fri_map_dirs(&dataset).await;
            assert_eq!(source_map_dirs.len(), 1);

            let version = dataset.manifest.version;
            let clone = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();

            // The entry lives in the clone under a fresh uuid with no base
            // stamp; the history's references were already unset (they
            // pointed at the source's own base), so its bytes carry over
            // unchanged.
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert!(is_tagged(&entry));
            assert_eq!(entry.index_version, 1);
            assert_ne!(entry.uuid, source_entry.uuid);
            assert_eq!(entry.base_id, None);
            assert!(clone.manifest.base_paths.is_empty());
            let proto = FragmentReuseIndexDetails::decode(
                entry.index_details.as_ref().unwrap().value.as_slice(),
            )
            .unwrap();
            if external {
                // Spilled to the CLONE's own `_indices/<new uuid>/`.
                assert!(matches!(proto.content, Some(Content::External(_))));
            } else {
                assert!(matches!(proto.content, Some(Content::Inline(_))));
            }
            let clone_content = load_raw_frag_reuse_content(&clone, &entry).await.unwrap();
            assert!(clone_content.starts_with(&v0_content));
            assert_eq!(clone_content, source_content);

            // The row map was copied into the clone's own `_fri/` under the
            // same map id, and every reference resolves locally.
            assert_eq!(list_fri_map_dirs(&clone).await, source_map_dirs);
            let ledger = decode_entry(&clone, &entry).await;
            assert_eq!(stable_partition_bases(&ledger), vec![None]);

            // Queries translate through the copied mapping, and the clone is
            // independent: with the source deleted it still answers.
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
            drop(dataset);
            drop(clone);
            std::fs::remove_dir_all(source_dir.as_str()).unwrap();
            let clone = Dataset::open(clone_uri.as_str()).await.unwrap();
            assert_eq!(sorted_values(&clone).await, before);
            assert_eq!(filtered_values(&clone, "i = 3").await, vec![3]);
            assert_eq!(filtered_values(&clone, "i >= 4").await, vec![4, 5, 6, 7]);
        }

        /// Test 2: deep clone of a shallow clone materializes the row maps
        /// living in ancestor bases into the deep clone's own tree and
        /// unsets every stable-partition base reference.
        #[rstest::rstest]
        #[case::local(false)]
        #[case::distinct_authorities(true)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_of_shallow_clone_materializes_parent_row_maps(
            #[case] has_distinct_stores: bool,
        ) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let (source_uri, shallow_uri) = if has_distinct_stores {
                let id = Uuid::new_v4();
                (
                    format!("shared-memory://fri-source-{id}/table"),
                    format!("shared-memory://fri-shallow-{id}/table"),
                )
            } else {
                (
                    source_dir.as_str().to_owned(),
                    format!("{}/shallow", clone_dir.as_str()),
                )
            };
            let deep_uri = format!("{}/deep", clone_dir.as_str());
            let mut dataset = disk_fixture(&source_uri).await;
            reserve_fragments(&mut dataset, 40).await;
            let before = sorted_values(&dataset).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let source_map_dirs = list_fri_map_dirs(&dataset).await;
            assert_eq!(source_map_dirs.len(), 1);

            let version = dataset.manifest.version;
            let mut shallow = dataset
                .shallow_clone(shallow_uri.as_str(), version, None)
                .await
                .unwrap();
            reserve_fragments(&mut shallow, 40).await;
            let mut shallow = commit_stable_partition(shallow, &[10, 11], 20).await;
            let shallow_map_dirs = list_fri_map_dirs(&shallow).await;
            assert_eq!(shallow_map_dirs.len(), 1);

            let version = shallow.manifest.version;
            let deep = shallow
                .deep_clone(deep_uri.as_str(), version, None)
                .await
                .unwrap();

            // Both hops' maps now live in the deep clone's own `_fri/`, and
            // nothing references a base anymore.
            let mut expected: Vec<String> = source_map_dirs
                .iter()
                .chain(shallow_map_dirs.iter())
                .cloned()
                .collect();
            expected.sort();
            assert_eq!(list_fri_map_dirs(&deep).await, expected);
            assert!(deep.manifest.base_paths.is_empty());
            let stored = crate::index::loading::load_all_indices(&deep)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert_eq!(entry.base_id, None);
            let ledger = decode_entry(&deep, &entry).await;
            assert_eq!(stable_partition_bases(&ledger), vec![None, None]);

            // Fully independent of both ancestors.
            for ancestor in [dataset, shallow] {
                ancestor
                    .table_state
                    .storage
                    .remove_dir_all(ancestor.table_state.base.clone())
                    .await
                    .unwrap();
            }
            drop(deep);
            let deep = Dataset::open(deep_uri.as_str()).await.unwrap();
            assert_eq!(sorted_values(&deep).await, before);
            assert_eq!(filtered_values(&deep, "i = 3").await, vec![3]);
            assert_eq!(filtered_values(&deep, "i >= 4").await, vec![4, 5, 6, 7]);
        }

        /// Test 3: a history this writer cannot fully interpret is refused
        /// before anything is copied: an unknown record may reference row
        /// maps this writer cannot enumerate, and copying an incomplete set
        /// would fabricate a silently broken "independent" table. Same
        /// rejection as shallow clone's, whether the opacity sits inside a
        /// transition or beside the known records.
        #[rstest::rstest]
        #[case::unknown_transition_field(false)]
        #[case::unknown_envelope_record(true)]
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_rejects_uninterpretable_history(#[case] envelope: bool) {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/deep", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let (transition, destinations) = reader_tests::prepare(&dataset).await;
            let content = if envelope {
                let mut content = reader_tests::field(2, &transition.encode_to_vec());
                content.extend(reader_tests::field(3, b"future record"));
                content
            } else {
                let mut raw = transition.encode_to_vec();
                raw.extend(reader_tests::field(9, b"future mapping payload"));
                reader_tests::field(2, &raw)
            };
            reader_tests::install(&mut dataset, content, destinations, false).await;
            let indices = crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .as_ref()
                .clone();
            reader_tests::persist_fixture(&mut dataset, indices).await;

            let version = dataset.manifest.version;
            let error = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(
                error.to_string().to_lowercase().contains("upgrade"),
                "{error}"
            );
            // Nothing was written at the target.
            assert!(!std::path::Path::new(clone_uri.as_str()).exists());
            assert_eq!(dataset.manifest.version, version);
        }

        /// Test 4: a v0 history is untouched by deep clone: the entry (uuid
        /// included) and its details bytes carry over verbatim, and no
        /// `_fri/` directory appears in the clone.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_keeps_v0_entry_byte_identical() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/deep", clone_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            let v0_content = commit_big_v0_entry(&mut dataset).await;
            let before = sorted_values(&dataset).await;
            // The persisted form (the manifest round-trip truncates
            // `created_at`), which is what byte-identical carry-over yields.
            let stored = lance_table::io::manifest::read_manifest_indexes(
                &dataset.table_state.storage,
                &dataset.table_state.manifest_location,
                &dataset.manifest,
            )
            .await
            .unwrap();
            let source_entry = stored_fri(&stored);
            assert_eq!(source_entry.index_version, 0);

            let version = dataset.manifest.version;
            let clone = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap();
            let stored = crate::index::loading::load_all_indices(&clone)
                .await
                .unwrap();
            let entry = stored_fri(&stored);
            assert_eq!(entry, source_entry);
            assert_eq!(
                load_raw_frag_reuse_content(&clone, &entry).await.unwrap(),
                v0_content
            );
            assert!(list_fri_map_dirs(&clone).await.is_empty());
            assert_eq!(sorted_values(&clone).await, before);
        }

        /// Test 5: deep-cloning onto an occupied target is rejected before
        /// anything is copied there, and the occupied dataset is untouched.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_onto_existing_dataset_rejected() {
            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let target_dir = lance_core::utils::tempfile::TempStrDir::default();
            let target_uri = format!("{}/occupied", target_dir.as_str());
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let mut dataset = commit_stable_partition(dataset, &source_ids, 10).await;

            let occupied = lance_datagen::gen_batch()
                .col("j", lance_datagen::array::step::<Int32Type>())
                .into_dataset(
                    target_uri.as_str(),
                    crate::utils::test::FragmentCount::from(1),
                    crate::utils::test::FragmentRowCount::from(4),
                )
                .await
                .unwrap();
            let occupied_version = occupied.manifest.version;

            let version = dataset.manifest.version;
            let error = dataset
                .deep_clone(target_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, Error::DatasetAlreadyExists { .. }),
                "{error}"
            );
            // The occupied dataset is untouched.
            let reopened = Dataset::open(target_uri.as_str()).await.unwrap();
            assert_eq!(reopened.manifest.version, occupied_version);
        }

        /// Test 6 (mirror of the shallow-clone test): the target preflight
        /// only lets a definitive "no dataset here" resolution permit the
        /// clone: any other resolver failure (storage, auth, corrupt
        /// listing) aborts before anything is copied, instead of treating an
        /// uninspectable target as absent.
        #[tokio::test]
        #[serial_test::serial(frag_reuse_maintenance)]
        async fn deep_clone_preflight_propagates_resolver_errors() {
            use lance_table::io::commit::RenameCommitHandler;

            let source_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_dir = lance_core::utils::tempfile::TempStrDir::default();
            let clone_uri = format!("{}/flaky-target", clone_dir.as_str());
            // Build the tagged source normally, then reopen it with the
            // failing resolver installed as its commit handler.
            let mut dataset = disk_fixture(source_dir.as_str()).await;
            reserve_fragments(&mut dataset, 20).await;
            let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
            let dataset = commit_stable_partition(dataset, &source_ids, 10).await;
            let version = dataset.manifest.version;
            drop(dataset);
            let mut dataset =
                crate::dataset::builder::DatasetBuilder::from_uri(source_dir.as_str())
                    .with_read_params(crate::dataset::ReadParams {
                        commit_handler: Some(Arc::new(FailingResolver {
                            inner: RenameCommitHandler,
                            fail_suffix: "flaky-target",
                        })),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap();

            let error = dataset
                .deep_clone(clone_uri.as_str(), version, None)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error}");
            assert!(
                error.to_string().contains("injected resolver outage"),
                "{error}"
            );
            // The clone did not proceed: nothing was written to the target.
            assert!(!std::path::Path::new(clone_uri.as_str()).exists());
        }
    }

    /// Round 8 (a): a stable-partition rewrite over a source carrying data
    /// overlay files is refused. Materialization would bake the overlaid
    /// values into the destination while indices keep translated coverage
    /// over the old addresses, and the destination carries no overlay for
    /// the runtime staleness guard to see.
    #[tokio::test]
    async fn overlaid_source_rejects_stable_partition_rewrite() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        // Attach an overlay to source fragment 0 by manifest surgery: how
        // the overlay got there is irrelevant to the rule under test.
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        // Match the source data files' version so the manifest does not mix
        // V1 and V2 files (rejected on checkout); the overlay's file version
        // is irrelevant to the rule under test.
        let overlay_version = fragments[0].files[0].file_version().unwrap();
        fragments[0]
            .overlays
            .push(lance_table::format::overlay::DataOverlayFile {
                data_file: lance_table::format::DataFile::new(
                    "overlay-0.lance",
                    vec![0],
                    vec![0],
                    overlay_version,
                    None,
                    None,
                ),
                coverage: lance_table::format::overlay::OverlayCoverage::dense(
                    RoaringBitmap::from_iter([0u32]),
                ),
                committed_version: dataset.manifest.version,
            });
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let version = dataset.latest_version_id().await.unwrap();
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(entry_appending(&dataset, vec![transition]).await),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("overlay"), "{error}");
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    /// Round 8 (b): deferred compaction on a tagged table refuses a source
    /// carrying data overlay files instead of recording a transition. The
    /// task is hand-built the way a distributed driver would replay one.
    #[tokio::test]
    async fn overlaid_source_rejects_tagged_compaction() {
        let dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(
                crate::utils::test::FragmentCount::from(2),
                crate::utils::test::FragmentRowCount::from(4),
            )
            .await
            .unwrap();
        let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from_iter_values(100..104))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();
        let appended_id = dataset.fragments().last().unwrap().id;
        dataset
            .create_index(
                &["i"],
                lance_index::IndexType::Scalar,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        // Overlay on the appended fragment, attached before tagging (a
        // tagged table cannot accept new overlays through the gate).
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        let overlay_version = fragments
            .iter()
            .find(|f| f.id == appended_id)
            .unwrap()
            .files[0]
            .file_version()
            .unwrap();
        fragments
            .iter_mut()
            .find(|f| f.id == appended_id)
            .unwrap()
            .overlays
            .push(lance_table::format::overlay::DataOverlayFile {
                data_file: lance_table::format::DataFile::new(
                    "overlay-f.lance",
                    vec![0],
                    vec![0],
                    overlay_version,
                    None,
                    None,
                ),
                coverage: lance_table::format::overlay::OverlayCoverage::dense(
                    RoaringBitmap::from_iter([0u32]),
                ),
                committed_version: dataset.manifest.version,
            });
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        // Tag through a rewrite of the clean fragments 0 and 1.
        reserve_fragments(&mut dataset, 40).await;
        let old_fragments: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| f.id < 2)
            .cloned()
            .collect();
        let (transition, sp_destinations) =
            reader_tests::prepare_partition(&dataset, &[0, 1], 10).await;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let mut dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: sp_destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap();

        // A replayed deferred-compaction task over the overlaid fragment.
        let overlaid = dataset
            .fragments()
            .iter()
            .find(|f| f.id == appended_id)
            .unwrap()
            .clone();
        assert!(!overlaid.overlays.is_empty());
        let txn = InsertBuilder::new(Arc::new(dataset.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute_uncommitted(vec![
                RecordBatch::try_new(
                    schema,
                    vec![Arc::new(Int32Array::from_iter_values(100..104))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();
        let Operation::Append {
            fragments: new_fragments,
        } = txn.operation
        else {
            unreachable!()
        };
        let mut row_addrs = RoaringTreemap::new();
        for offset in 0..4u64 {
            row_addrs.insert((appended_id << 32) + offset);
        }
        let mut serialized = Vec::new();
        row_addrs.serialize_into(&mut serialized).unwrap();
        let task = crate::dataset::optimize::RewriteResult {
            metrics: Default::default(),
            new_fragments,
            read_version: dataset.manifest.version,
            original_fragments: vec![overlaid],
            row_addrs: Some(serialized),
            repacked_files: None,
        };
        let fragments_before: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
        let error = crate::dataset::optimize::commit_compaction(
            &mut dataset,
            vec![task],
            Arc::new(crate::dataset::optimize::IgnoreRemap::default()),
            &crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("overlay"), "{error}");
        // No rewrite landed: the fragment list is untouched (only the
        // internal id reservation may have advanced the version).
        let fragments_after: Vec<u64> = dataset
            .checkout_version(dataset.latest_version_id().await.unwrap())
            .await
            .unwrap()
            .fragments()
            .iter()
            .map(|f| f.id)
            .collect();
        assert_eq!(fragments_after, fragments_before);
    }

    /// Post-scan-deletion folding harness: fixture, reserved ids, a prepared
    /// transition, then an optional delta delete AFTER the row map was
    /// built. `old_fragments` carries the CURRENT metadata, as the folding
    /// regime requires.
    struct FoldingHarness {
        dataset: Dataset,
        read_version: u64,
        old_fragments: Vec<Fragment>,
        destinations: Vec<Fragment>,
        transition: Transition,
    }

    async fn folding_harness(delta_delete: Option<&str>) -> FoldingHarness {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        if let Some(predicate) = delta_delete {
            dataset.delete(predicate).await.unwrap();
        }
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        FoldingHarness {
            read_version: dataset.manifest.version,
            dataset,
            old_fragments,
            destinations,
            transition,
        }
    }

    /// The job folds delta rows: writes a destination deletion vector for
    /// the given offsets, leaving the digest at its scan-time zero.
    async fn fold_destination(harness: &mut FoldingHarness, destination: usize, offsets: &[u32]) {
        let deletion_vector: lance_core::utils::deletion::DeletionVector =
            offsets.iter().copied().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &harness.dataset.table_state.base,
            harness.destinations[destination].id,
            harness.read_version,
            &deletion_vector,
            &harness.dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        harness.destinations[destination].deletion_file = Some(file);
    }

    async fn commit_fold(harness: FoldingHarness) -> lance_core::Result<Dataset> {
        let frag_reuse_index =
            Some(entry_appending(&harness.dataset, vec![harness.transition]).await);
        crate::dataset::write::CommitBuilder::new(Arc::new(harness.dataset))
            .execute(Transaction::new(
                harness.read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: harness.old_fragments,
                        new_fragments: harness.destinations,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
    }

    /// Round 10 (1): the genuine concurrency sequence. The job snapshots
    /// at V and builds its row map; a concurrent delete commits V+1; the
    /// job's commit from V is rejected by the conflict resolver; the job
    /// refolds the delta into destination deletion vectors (the recompute
    /// that lives job-side) and re-commits from V+1, passing exact
    /// accounting. Scans and translated index queries both exclude the
    /// folded rows; the ledger digests keep the scan-time counts.
    #[tokio::test]
    async fn folded_delta_deletions_commit_and_read_correctly() {
        // Fixture values 0..8; fragment 0 holds 0..4. Parity partition:
        // destination 0 takes evens, destination 1 takes odds, in scan
        // order. Deleting values 1 and 2 after the scan translates to
        // destination 1 offset 0 and destination 0 offset 1.
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let job_read_version = dataset.manifest.version;
        let scan_time_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        // The job's complete entry is built from its own snapshot.
        let job_entry = entry_appending(&dataset, vec![transition.clone()]).await;
        dataset.delete("i = 1 OR i = 2").await.unwrap();

        // Committing from the job's snapshot is a conflict: the delete
        // touched a rewritten fragment.
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                job_read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: scan_time_fragments,
                        new_fragments: destinations.clone(),
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(job_entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );

        // Job-side retry: fold the delta and re-commit from the current
        // version.
        let mut harness = FoldingHarness {
            read_version: dataset.manifest.version,
            old_fragments: dataset.fragments().iter().cloned().collect(),
            destinations,
            transition,
            dataset,
        };
        fold_destination(&mut harness, 1, &[0]).await;
        fold_destination(&mut harness, 0, &[1]).await;
        let dataset = commit_fold(harness).await.unwrap();

        assert_eq!(sorted_values(&dataset).await, vec![0, 3, 4, 5, 6, 7]);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        assert_eq!(filtered_values(&dataset, "i = 1").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 2").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
        assert_eq!(filtered_values(&dataset, "i >= 4").await, vec![4, 5, 6, 7]);

        // Digest semantics unchanged: scan-time counts, zero-deletion
        // destinations, same row map.
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 1);
        let recorded = &ledger.transitions()[0];
        assert!(recorded.sources().iter().all(|d| d.num_deleted_rows == 0));
        assert!(
            recorded
                .destinations()
                .iter()
                .all(|d| d.num_deleted_rows == 0)
        );
    }

    /// Round 10 (2): no delta means regime A, and regime A still rejects a
    /// destination carrying a deletion vector exactly as before.
    #[tokio::test]
    async fn regime_a_still_rejects_destination_deletion_files() {
        let mut harness = folding_harness(None).await;
        fold_destination(&mut harness, 0, &[0]).await;
        let version = harness.read_version;
        let dataset = harness.dataset.clone();
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("carries a deletion file"),
            "{error}"
        );
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    /// Round 10 (3): folding only one of the two delta rows breaks the
    /// cardinality equation.
    #[tokio::test]
    async fn folded_count_mismatch_rejected() {
        let mut harness = folding_harness(Some("i = 1 OR i = 2")).await;
        fold_destination(&mut harness, 1, &[0]).await;
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("hold 1 rows but the sources gained 2"),
            "{error}"
        );
    }

    /// Round 10 (4): right cardinality, one wrong offset -- one row wrongly
    /// dead plus one row resurrected -- breaks the set equation.
    #[tokio::test]
    async fn folded_wrong_position_rejected() {
        let mut harness = folding_harness(Some("i = 1 OR i = 2")).await;
        fold_destination(&mut harness, 1, &[0]).await;
        // Value 2 translates to destination 0 offset 1; offset 2 is wrong.
        fold_destination(&mut harness, 0, &[2]).await;
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("translated positions"),
            "{error}"
        );
    }

    /// A destination deletion file whose metadata count lies about the
    /// file's cardinality is rejected even when the folded positions
    /// themselves are correct: the count is consumed downstream without
    /// re-reading the file.
    #[tokio::test]
    async fn folded_lying_destination_count_rejected() {
        let mut harness = folding_harness(Some("i = 1 OR i = 2")).await;
        fold_destination(&mut harness, 1, &[0]).await;
        fold_destination(&mut harness, 0, &[1]).await;
        // The positions are exactly right; only the recorded count lies.
        harness.destinations[0]
            .deletion_file
            .as_mut()
            .unwrap()
            .num_deleted_rows = Some(5);
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("records 5 deleted rows"),
            "{error}"
        );
    }

    /// Round 10 (5a): a current deletion vector smaller than the scan-time
    /// digest is corrupt (deletion vectors cannot shrink).
    #[tokio::test]
    async fn shrunken_source_deletion_vector_rejected() {
        let mut dataset = reader_tests::fixture().await;
        dataset.delete("i = 0 OR i = 1").await.unwrap();
        reserve_fragments(&mut dataset, 30).await;
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        assert_eq!(transition.sources[0].num_deleted_rows, 2);
        // Corruption stand-in: replace the source deletion vector with a
        // smaller one.
        let deletion_vector: lance_core::utils::deletion::DeletionVector =
            [0u32].into_iter().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &dataset.table_state.base,
            0,
            dataset.manifest.version,
            &deletion_vector,
            &dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        fragments[0].deletion_file = Some(file);
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        let harness = FoldingHarness {
            read_version: dataset.latest_version_id().await.unwrap(),
            old_fragments: dataset.fragments().iter().cloned().collect(),
            destinations,
            transition,
            dataset,
        };
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("cannot shrink"), "{error}");
    }

    /// Round 10 (5b): the null-label accounting is an exact equality. A
    /// current deletion vector that gained rows but lost a scan-time
    /// deletion has fewer null-labeled rows than the digest records, even
    /// though its total makes the delta look positive; the same equality is
    /// what forbids a delta row from ever carrying a null label.
    #[tokio::test]
    async fn scan_time_deletion_accounting_rejected() {
        let mut dataset = reader_tests::fixture().await;
        // Scan-time deletion: value 0 (fragment 0, offset 0) is a null
        // label in the row map and counts 1 in the digest.
        dataset.delete("i = 0").await.unwrap();
        reserve_fragments(&mut dataset, 30).await;
        let (transition, mut destinations) = reader_tests::prepare(&dataset).await;
        assert_eq!(transition.sources[0].num_deleted_rows, 1);
        // Corrupted current vector: drops the scan-time offset 0, adds
        // offsets 1 and 2 (count 2, delta +1, so regime B engages).
        let deletion_vector: lance_core::utils::deletion::DeletionVector =
            [1u32, 2].into_iter().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &dataset.table_state.base,
            0,
            dataset.manifest.version,
            &deletion_vector,
            &dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        fragments[0].deletion_file = Some(file);
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        let read_version = dataset.latest_version_id().await.unwrap();
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        // Fold something plausible for the +1 delta so the accounting
        // equation, not the cardinality one, is what fires.
        let deletion_vector: lance_core::utils::deletion::DeletionVector =
            [0u32].into_iter().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &dataset.table_state.base,
            destinations[1].id,
            read_version,
            &deletion_vector,
            &dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        destinations[1].deletion_file = Some(file);

        let harness = FoldingHarness {
            read_version,
            old_fragments,
            destinations,
            transition,
            dataset,
        };
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("scan-time deletion accounting"),
            "{error}"
        );
    }

    /// Copy the live rows of `source_ids` into one new fragment carrying
    /// `dest_id`, and build the ordered-compaction transition a tagged
    /// compaction would record for it (survivor bitmap over the sources'
    /// live addresses, digests as of NOW).
    async fn oc_job(dataset: &Dataset, source_ids: &[u64], dest_id: u64) -> (Transition, Fragment) {
        let source_fragments: Vec<Fragment> = source_ids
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
            scan.with_fragments(source_fragments.clone());
            scan.try_into_batch().await.unwrap()
        };
        let txn = InsertBuilder::new(Arc::new(dataset.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute_uncommitted(vec![batch])
            .await
            .unwrap();
        let Operation::Append { mut fragments } = txn.operation else {
            unreachable!()
        };
        assert_eq!(fragments.len(), 1);
        fragments[0].id = dest_id;
        let destination = fragments.pop().unwrap();

        let mut survivors = RoaringTreemap::new();
        let mut sources = Vec::new();
        for frag in &source_fragments {
            let deleted: Option<RoaringBitmap> = dataset
                .get_fragment(frag.id as usize)
                .unwrap()
                .get_deletion_vector()
                .await
                .unwrap()
                .map(|v| v.iter().collect());
            let physical = frag.physical_rows.unwrap() as u64;
            for offset in 0..physical {
                if !deleted.as_ref().is_some_and(|d| d.contains(offset as u32)) {
                    survivors.insert((frag.id << 32) | offset);
                }
            }
            sources.push(FragmentDigest {
                id: frag.id,
                physical_rows: physical,
                num_deleted_rows: deleted.as_ref().map_or(0, |d| d.len()),
            });
        }
        let mut changed_row_addrs = Vec::new();
        survivors.serialize_into(&mut changed_row_addrs).unwrap();
        let transition = Transition {
            sources,
            destinations: vec![FragmentDigest {
                id: destination.id,
                physical_rows: destination.physical_rows.unwrap() as u64,
                num_deleted_rows: 0,
            }],
            mapping: Some(transition::Mapping::OrderedCompaction(
                lance_table::format::pb::fragment_reuse_index_details::OrderedCompaction {
                    changed_row_addrs,
                },
            )),
        };
        (transition, destination)
    }

    async fn write_dv(
        dataset: &Dataset,
        fragment: &mut Fragment,
        read_version: u64,
        offsets: &[u32],
    ) {
        let deletion_vector: lance_core::utils::deletion::DeletionVector =
            offsets.iter().copied().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &dataset.table_state.base,
            fragment.id,
            read_version,
            &deletion_vector,
            &dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        fragment.deletion_file = Some(file);
    }

    /// Round 10b (1): ordered-compaction folding through the genuine
    /// concurrency sequence. The compaction copies its sources at V, a
    /// concurrent delete commits V+1, the commit from V is rejected by the
    /// conflict resolver, and the job folds the delta into the destination
    /// deletion vector at its compaction-translated offsets and re-commits
    /// from V+1 -- exact accounting with no extra validation IO.
    #[tokio::test]
    async fn oc_folded_delta_deletions_commit_and_read_correctly() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let job_read_version = dataset.manifest.version;
        let scan_time_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        // Values 0..8 in fragments 0 and 1; the compaction output preserves
        // scan order, so value v lands at destination offset v.
        let (transition, mut destination) = oc_job(&dataset, &[0, 1], 20).await;
        // The job's complete entry is built from its own snapshot.
        let job_entry = entry_appending(&dataset, vec![transition.clone()]).await;
        dataset.delete("i = 1 OR i = 6").await.unwrap();

        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(Transaction::new(
                job_read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: scan_time_fragments,
                        new_fragments: vec![destination.clone()],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(job_entry),
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );

        let read_version = dataset.manifest.version;
        write_dv(&dataset, &mut destination, read_version, &[1, 6]).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: vec![destination],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap();

        assert_eq!(sorted_values(&dataset).await, vec![0, 2, 3, 4, 5, 7]);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        assert_eq!(filtered_values(&dataset, "i = 1").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 6").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 5").await, vec![5]);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 1);
        assert!(matches!(
            ledger.transitions()[0].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        assert!(
            ledger.transitions()[0]
                .sources()
                .iter()
                .all(|d| d.num_deleted_rows == 0)
        );
    }

    /// Round 10b (2): no delta on an ordered-compaction rewrite keeps
    /// regime A, and the destination deletion vector stays rejected.
    #[tokio::test]
    async fn oc_regime_a_still_rejects_destination_deletion_files() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let (transition, mut destination) = oc_job(&dataset, &[0, 1], 20).await;
        let read_version = dataset.manifest.version;
        write_dv(&dataset, &mut destination, read_version, &[0]).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: vec![destination],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("carries a deletion file"),
            "{error}"
        );
    }

    /// Round 10b (3): the rewrite-time accounting equation for ordered
    /// compaction -- deleted offsets absent from the survivor bitmap must
    /// exactly match the digest count. A corrupted current vector that
    /// dropped a rewrite-time deletion breaks it.
    #[tokio::test]
    async fn oc_scan_time_deletion_accounting_rejected() {
        let mut dataset = reader_tests::fixture().await;
        // A rewrite-time deletion: value 0 is absent from the survivor
        // bitmap and counts 1 in the digest.
        dataset.delete("i = 0").await.unwrap();
        reserve_fragments(&mut dataset, 30).await;
        let (transition, mut destination) = oc_job(&dataset, &[0, 1], 20).await;
        assert_eq!(transition.sources[0].num_deleted_rows, 1);
        // Corrupted current vector: drops offset 0, adds offsets 1 and 2
        // (count 2, delta +1, regime B engages).
        let mut fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        let base_version = dataset.manifest.version;
        {
            let frag = &mut fragments[0];
            let deletion_vector: lance_core::utils::deletion::DeletionVector =
                [1u32, 2].into_iter().collect();
            let file = lance_table::io::deletion::write_deletion_file(
                &dataset.table_state.base,
                frag.id,
                base_version,
                &deletion_vector,
                &dataset.table_state.storage,
                0,
            )
            .await
            .unwrap()
            .unwrap();
            frag.deletion_file = Some(file);
        }
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(fragments);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        reader_tests::persist_fixture(&mut dataset, indices).await;

        let read_version = dataset.latest_version_id().await.unwrap();
        write_dv(&dataset, &mut destination, read_version, &[1]).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: vec![destination],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("scan-time deletion accounting"),
            "{error}"
        );
    }

    /// Round 10b (4): right cardinality, wrong destination offset under an
    /// ordered-compaction fold breaks the set equation.
    #[tokio::test]
    async fn oc_folded_wrong_position_rejected() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let (transition, mut destination) = oc_job(&dataset, &[0, 1], 20).await;
        dataset.delete("i = 1 OR i = 6").await.unwrap();
        let read_version = dataset.manifest.version;
        // Value 6 translates to destination offset 6; offset 5 is wrong.
        write_dv(&dataset, &mut destination, read_version, &[1, 5]).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let error = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments: vec![destination],
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("translated positions"),
            "{error}"
        );
    }

    /// Round 10b (5): a mixed rewrite -- one stable-partition group and one
    /// ordered-compaction group in the same commit, both folding -- is
    /// validated independently per transition and both records land.
    #[tokio::test]
    async fn mixed_sp_and_oc_folding_validate_independently() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        // Stable partition over fragment 0 (values 0..4, parity split:
        // destination 10 evens, destination 11 odds).
        let (sp_transition, sp_destinations) =
            reader_tests::prepare_partition(&dataset, &[0], 10).await;
        // Ordered compaction over fragment 1 (values 4..8, scan order:
        // value v at destination offset v - 4).
        let (oc_transition, mut oc_destination) = oc_job(&dataset, &[1], 21).await;

        dataset.delete("i = 1 OR i = 6").await.unwrap();
        let read_version = dataset.manifest.version;
        // Value 1: stable-partition label odd, first odd row -> destination
        // 11 offset 0. Value 6: compaction offset 2.
        let mut sp_destinations = sp_destinations;
        write_dv(&dataset, &mut sp_destinations[1], read_version, &[0]).await;
        write_dv(&dataset, &mut oc_destination, read_version, &[2]).await;

        let sp_old: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| f.id == 0)
            .cloned()
            .collect();
        let oc_old: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|f| f.id == 1)
            .cloned()
            .collect();
        let frag_reuse_index =
            Some(entry_appending(&dataset, vec![sp_transition, oc_transition]).await);
        let dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![
                        RewriteGroup {
                            old_fragments: sp_old,
                            new_fragments: sp_destinations,
                        },
                        RewriteGroup {
                            old_fragments: oc_old,
                            new_fragments: vec![oc_destination],
                        },
                    ],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ))
            .await
            .unwrap();

        assert_eq!(sorted_values(&dataset).await, vec![0, 2, 3, 4, 5, 7]);
        assert_eq!(filtered_values(&dataset, "i = 1").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 6").await, Vec::<i32>::new());
        assert_eq!(filtered_values(&dataset, "i = 7").await, vec![7]);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 2);
        let (sp_count, oc_count) = ledger
            .transitions()
            .iter()
            .fold((0, 0), |(sp, oc), t| match t.mapping() {
                Mapping::StablePartition(_) => (sp + 1, oc),
                Mapping::OrderedCompaction(_) => (sp, oc + 1),
            });
        assert_eq!((sp_count, oc_count), (1, 1));
    }

    /// Round 10b P1 regression: the source deletion state is read from the
    /// manifest, never from the job-supplied group. A crafted group whose
    /// deletion vector swaps the deleted offset (digest {}, manifest {1},
    /// group {2}) with a destination vector folded for the wrong row keeps
    /// every count equal; only manifest authority catches the position lie
    /// (row 1 resurrected, row 2 wrongly dead).
    #[tokio::test]
    async fn job_supplied_source_deletion_state_cannot_resurrect_rows() {
        let mut harness = folding_harness(Some("i = 1")).await;
        // Forge the group copy of fragment 0: same count, different offset.
        let forged: lance_core::utils::deletion::DeletionVector = [2u32].into_iter().collect();
        let file = lance_table::io::deletion::write_deletion_file(
            &harness.dataset.table_state.base,
            0,
            harness.read_version,
            &forged,
            &harness.dataset.table_state.storage,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        let slot = harness
            .old_fragments
            .iter()
            .position(|f| f.id == 0)
            .unwrap();
        harness.old_fragments[slot].deletion_file = Some(file);
        // Fold as if value 2 were the delta: destination 0 offset 1.
        fold_destination(&mut harness, 0, &[1]).await;
        let error = commit_fold(harness).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("translated positions"),
            "{error}"
        );
    }

    /// Sticky v1: after a tagged history is fully drained and its entry
    /// trimmed away (simulated -- trim is future work), the next deferred
    /// compaction must restart the history in the tagged format, keyed on
    /// the sticky feature flag, never back at v0.
    #[tokio::test]
    async fn drained_tagged_table_restarts_history_tagged() {
        let mut dataset = reader_tests::fixture().await;
        reserve_fragments(&mut dataset, 30).await;
        let old_fragments: Vec<Fragment> = dataset.fragments().iter().cloned().collect();
        let (transition, destinations) = reader_tests::prepare(&dataset).await;
        let read_version = dataset.manifest.version;
        let frag_reuse_index = Some(entry_appending(&dataset, vec![transition]).await);
        let mut dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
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
            .unwrap();

        // Simulated drained trim: the entry is gone, the sticky flag stays.
        let indices: Vec<IndexMetadata> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
            .cloned()
            .collect();
        reader_tests::persist_fixture(&mut dataset, indices).await;
        let flag = FLAG_FRAGMENT_REUSE_INDEX;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);

        // Re-cover the live fragments so the compaction records reuse.
        dataset
            .create_index(
                &["i"],
                lance_index::IndexType::Scalar,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let before = sorted_values(&dataset).await;
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 1);
        assert!(matches!(
            ledger.transitions()[0].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        assert!(ledger.consumer(10).is_some());
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(filtered_values(&dataset, "i = 3").await, vec![3]);
    }

    /// Sticky v1, entry-present arm: with the flag set and a legacy v0
    /// entry still in the manifest, the flag -- not the entry's own
    /// index_version -- decides the record form, so a deferred compaction
    /// must upgrade: the resulting entry is tagged, carries the legacy
    /// content lifted byte-verbatim, and records the compaction as an
    /// ordered-compaction transition appended after it.
    #[tokio::test]
    async fn flag_with_existing_v0_entry_compaction_upgrades() {
        let mut dataset = indexed_three_fragment_dataset().await;

        // A committed v0 entry with one legacy compaction (100 -> 110),
        // fictional fragments so the live indexed ones stay compaction
        // candidates.
        let mut addrs = RoaringTreemap::new();
        for offset in 0..4u64 {
            addrs.insert((100 << 32) + offset);
        }
        let mut changed_row_addrs = Vec::new();
        addrs.serialize_into(&mut changed_row_addrs).unwrap();
        let digest = |id: u64| FragDigest {
            id,
            physical_rows: 4,
            num_deleted_rows: 0,
        };
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![digest(100)],
                    new_frags: vec![digest(110)],
                }],
            }],
        };
        let v0_entry = build_frag_reuse_index_metadata(
            &dataset,
            None,
            details,
            RoaringBitmap::from_iter([110u32]),
        )
        .await
        .unwrap();
        assert_eq!(v0_entry.index_version, 0);
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![v0_entry],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();

        // Stamp the sticky flag next to the v0 entry: the concurrency
        // remnant under test, where an upgrade elsewhere tagged the table
        // while this legacy entry survived.
        let indices: Vec<IndexMetadata> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        {
            let manifest = Arc::make_mut(&mut dataset.manifest);
            manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        }
        reader_tests::persist_fixture(&mut dataset, indices).await;
        let flag = FLAG_FRAGMENT_REUSE_INDEX;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let v0_entry = stored_fri(&stored);
        assert_eq!(v0_entry.index_version, 0);
        let v0_content = load_raw_frag_reuse_content(&dataset, &v0_entry)
            .await
            .unwrap();

        let before = sorted_values(&dataset).await;
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        assert!(is_tagged(&entry));
        // The legacy content is lifted byte-verbatim ...
        let lifted = load_raw_frag_reuse_content(&dataset, &entry).await.unwrap();
        assert!(lifted.starts_with(&v0_content));
        // ... and the compaction rides after it: the lifted legacy group
        // plus the new ordered-compaction transition.
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 2);
        assert!(matches!(
            ledger.transitions()[0].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        assert!(matches!(
            ledger.transitions()[1].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        assert_eq!(
            ledger.transitions()[1]
                .sources()
                .iter()
                .map(|digest| digest.id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(sorted_values(&dataset).await, before);
    }

    /// P1 regression: a v0 rewrite intent prepared against a v0 table must
    /// land as tagged transitions when it retries after the table was
    /// upgraded to the tagged format AND the drained entry was trimmed
    /// away. The entry is gone at retry time, but the sticky flag remains
    /// the final authority, so the retry converts the intent instead of
    /// silently downgrading the table back to v0 snapshot replacement.
    #[tokio::test]
    async fn stale_v0_writer_lands_v1_after_upgrade_and_trim() {
        let mut dataset = indexed_three_fragment_dataset().await;
        reserve_fragments(&mut dataset, 40).await;
        let before = sorted_values(&dataset).await;
        assert_eq!(before, (0..12).collect::<Vec<_>>());

        // Writer A prepares a v0 compaction of fragments 1 and 2 at this
        // version: real destination files, a v0 ReplaceEntry intent.
        let read_version = dataset.manifest.version;
        let old_fragments: Vec<Fragment> = dataset
            .fragments()
            .iter()
            .filter(|frag| frag.id == 1 || frag.id == 2)
            .cloned()
            .collect();
        let compacted = {
            let mut scan = dataset.scan();
            scan.with_fragments(old_fragments.clone());
            scan.try_into_batch().await.unwrap()
        };
        let append = InsertBuilder::new(Arc::new(dataset.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute_uncommitted(vec![compacted])
            .await
            .unwrap();
        let Operation::Append { fragments } = append.operation else {
            unreachable!()
        };
        let mut destinations = fragments;
        assert_eq!(destinations.len(), 1);
        destinations[0].id = 30;
        let mut addrs = RoaringTreemap::new();
        for frag_id in [1u64, 2] {
            for offset in 0..4u64 {
                addrs.insert((frag_id << 32) + offset);
            }
        }
        let mut changed_row_addrs = Vec::new();
        addrs.serialize_into(&mut changed_row_addrs).unwrap();
        let digest = |id: u64, physical_rows: usize| FragDigest {
            id,
            physical_rows,
            num_deleted_rows: 0,
        };
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: read_version,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![digest(1, 4), digest(2, 4)],
                    new_frags: vec![digest(30, 8)],
                }],
            }],
        };
        let v0_entry = build_frag_reuse_index_metadata(
            &dataset,
            None,
            details,
            RoaringBitmap::from_iter([30u32]),
        )
        .await
        .unwrap();
        assert_eq!(v0_entry.index_version, 0);
        let stale_transaction = Transaction::new(
            read_version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments,
                    new_fragments: destinations,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(v0_entry),
            },
            None,
        );

        // Concurrently the table is upgraded to the tagged format by a
        // stable-partition rewrite of fragment 0 ...
        let mut dataset = tag_fragment_zero(dataset).await;
        let flag = FLAG_FRAGMENT_REUSE_INDEX;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);

        // ... and the drained entry is trimmed away (simulated -- trim is
        // future work): the entry is gone, the sticky flag stays. Store a
        // no-op transaction for the synthetic trim's catch-up record.
        let indices: Vec<IndexMetadata> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
            .cloned()
            .collect();
        let trim = Transaction::new(
            dataset.manifest.version,
            Operation::ReserveFragments { num_fragments: 0 },
            None,
        );
        let trim = lance_table::format::pb::Transaction::try_from(&trim)
            .unwrap()
            .into();
        reader_tests::persist_fixture_with_transaction(&mut dataset, indices, Some(trim)).await;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        assert!(
            crate::index::loading::load_all_indices(&dataset)
                .await
                .unwrap()
                .iter()
                .all(|idx| idx.name != FRAG_REUSE_INDEX_NAME)
        );

        // Fresh coverage over the surviving fragments, as after a real
        // (fully drained) trim.
        dataset
            .create_index(
                &["i"],
                lance_index::IndexType::Scalar,
                Some("i_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        // Writer A retries: the intent still says ReplaceEntry(v0), the
        // current entry is None, only the flag says tagged. The commit
        // must land tagged transitions, never a v0 entry.
        dataset
            .apply_commit(stale_transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 1);
        assert!(is_tagged(&entry));
        let ledger = decode_entry(&dataset, &entry).await;
        assert_eq!(ledger.transitions().len(), 1);
        assert!(matches!(
            ledger.transitions()[0].mapping(),
            Mapping::OrderedCompaction(_)
        ));
        assert_eq!(
            ledger.transitions()[0]
                .sources()
                .iter()
                .map(|digest| digest.id)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(ledger.transitions()[0].destinations()[0].id, 30);
        // Reads stay row-identical through the upgrade, the trim and the
        // converted commit.
        assert_eq!(sorted_values(&dataset).await, before);
        assert_eq!(filtered_values(&dataset, "i = 7").await, vec![7]);
    }

    /// Guard: a table that never was tagged (no flag, no entry) keeps
    /// creating the v0 legacy entry byte-identically.
    #[tokio::test]
    async fn untagged_table_still_creates_v0_entry() {
        let mut dataset = indexed_three_fragment_dataset().await;
        assert_eq!(
            dataset.manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX,
            0
        );
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let stored = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        let entry = stored_fri(&stored);
        assert_eq!(entry.index_version, 0);
        assert_eq!(
            dataset.manifest.reader_feature_flags & FLAG_FRAGMENT_REUSE_INDEX,
            0
        );
    }
}
