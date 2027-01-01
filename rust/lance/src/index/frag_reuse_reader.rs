// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compose mapping readers along fragment lineage to reach live fragments.

use super::frag_reuse_with_stable_row_ids::{JsonTargetSupport, inspect_json_target};
use super::lifecycle::DerivedIndexListing;
use crate::Dataset;
use crate::index::frag_reuse::MissingCoverageReason;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_table::format::{IndexDetailsType, IndexMetadata};
use lance_table::system_index::frag_reuse::ledger::FragReuseLedger;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

mod cache;
mod replay;
pub(crate) use cache::{CachedMapping, open_mapping};

#[cfg(test)]
tokio::task_local! {
    static LEGACY_READER_ONLY: ();
}

#[cfg(test)]
fn check_reader_path() -> Result<()> {
    if LEGACY_READER_ONLY.try_with(|_| ()).is_ok() {
        return Err(Error::internal("V1 operation entered the new FRI reader"));
    }
    Ok(())
}

/// Filter and rewrite the index listing for querying under a tagged history.
///
/// The returned coverage bitmaps are snapshot-derived query inputs and must
/// never be persisted back to a manifest: stored segment metadata keeps its
/// original provenance.
///
#[cfg(test)]
pub(super) async fn load_indices(
    dataset: &Dataset,
    fri: &IndexMetadata,
    indices: &[IndexMetadata],
) -> Result<DerivedIndexListing> {
    load_indices_with_admission(dataset, fri, indices, true).await
}

pub(super) async fn load_indices_with_admission(
    dataset: &Dataset,
    fri: &IndexMetadata,
    indices: &[IndexMetadata],
    admit_to_cache: bool,
) -> Result<DerivedIndexListing> {
    let mapping = if admit_to_cache {
        FragmentReuseIndex::open(dataset, fri).await?
    } else {
        super::frag_reuse::open_tagged_mapping_non_admitting(dataset, fri, None).await?
    };
    let mut groups: HashMap<&str, Vec<(usize, &IndexMetadata)>> = HashMap::new();
    let mut result = vec![None; indices.len()];
    for (position, index) in indices.iter().enumerate() {
        if !super::segment::index_is_usable(index) {
            continue;
        }
        // System indices are table-level metadata; the user-index coverage
        // filter below does not apply to them. MemWAL in particular carries
        // `fragment_bitmap: None`, so passing it through the coverage grouping
        // would silently drop it and every `load_index_by_name` caller would
        // then see an initialized dataset as uninitialized. Pass every system
        // index through untouched, not just FRI by name. (`is_system_index`
        // matches a fixed name set, so a new system index type must be added to
        // that classifier to be recognized here.)
        if lance_table::system_index::is_system_index(index) {
            result[position] = Some(index.clone());
        } else {
            groups
                .entry(&index.name)
                .or_default()
                .push((position, index));
        }
    }
    let mut unverifiable = BTreeSet::new();
    let mut empty_segments = HashSet::new();
    for members in groups.into_values() {
        let mut supported = Vec::with_capacity(members.len());
        for (position, index) in members {
            match coverage_membership(dataset, &mapping, index).await {
                CoverageMembership::Member => supported.push((position, index)),
                CoverageMembership::ExcludedNoBatchRemapper
                | CoverageMembership::ExcludedUnsupportedHistory
                | CoverageMembership::Excluded(_) => {}
                // Planning every query on the table must not fail for an
                // unreadable marker. Treat the segment as unknown for THIS
                // call only (no coverage, scan fallback) and mark the listing
                // for re-derivation, so the next call reclassifies once the
                // store answers again.
                CoverageMembership::Unverifiable(error) => {
                    log::warn!(
                        "index {} (segment {}): could not read its format marker ({error}); \
                         excluding it from coverage for this query, its fragments are \
                         scanned until the read succeeds",
                        index.name,
                        index.uuid,
                    );
                    unverifiable.insert(index.name.clone());
                }
            }
        }
        // Only usable segments may establish coverage. A destination needs all
        // contributing sources; every retained contributing segment must be queried.
        let provenance: Vec<_> = supported
            .iter()
            .map(|(_, index)| {
                index.fragment_bitmap.clone().ok_or_else(|| {
                    Error::internal(format!(
                        "query segment {} has no fragment coverage",
                        index.uuid
                    ))
                })
            })
            .collect::<Result<_>>()?;
        for ((position, index), coverage) in supported
            .into_iter()
            .zip(mapping.segment_coverage(&provenance))
        {
            // FTS and MinHash need index settings (tokenizer / hashing params)
            // when stored provenance yields no live coverage so queries can fall
            // back to flat search. A stored empty bitmap instead denotes
            // withdrawn coverage, whose stale postings/signatures must stay
            // excluded from queries.
            let needs_empty_coverage_definition =
                (super::segment::segment_has_inverted_details(index)
                    || super::segment::segment_has_minhashlsh_details(index))
                    && index
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(|bitmap| !bitmap.is_empty());
            if coverage.is_empty() && !needs_empty_coverage_definition {
                empty_segments.insert(index.uuid);
                continue;
            }
            let mut index = index.clone();
            index.fragment_bitmap = Some(coverage);
            result[position] = Some(index);
        }
    }
    Ok(DerivedIndexListing {
        indices: Arc::new(result.into_iter().flatten().collect()),
        unverifiable,
        empty_segments,
    })
}

impl FragmentReuseIndex {
    /// Whether the history carries transitions this build cannot interpret.
    pub(crate) fn has_unsupported_transitions(&self) -> bool {
        self.ledger.has_unsupported_transitions()
    }
}

/// Whether the tagged reader lets a user-index segment establish coverage for
/// its logical index. None of the exclusions is a verdict that the segment
/// covers nothing: each says this build cannot vouch for its translation.
pub(super) enum CoverageMembership {
    Member,
    /// `Unsupported` because its stored addresses need translation and its
    /// index type has no batch remapper in this build, whatever its files.
    ExcludedNoBatchRemapper,
    /// `Unsupported` because the history carries transitions this build
    /// cannot interpret, so no user-index segment can be translated.
    ExcludedUnsupportedHistory,
    /// A reason specific to this segment: this build cannot translate its
    /// files (`Unsupported`), or its details cannot be interpreted
    /// (`Corrupt`).
    Excluded(MissingCoverageReason),
    /// Its format marker could not be read, so whether it can be translated
    /// is unknown.
    Unverifiable(Error),
}

/// The membership rule [`load_indices_with_admission`] applies to every user-index segment,
/// shared with callers that plan a composition the manifest does not list.
pub(super) async fn coverage_membership(
    dataset: &Dataset,
    mapping: &FragmentReuseIndex,
    index: &IndexMetadata,
) -> CoverageMembership {
    // A dropped unknown transition loses the record of which fragments it
    // touched, so no user-index segment's stored addresses can be proven
    // translatable (supporting the remap plugin is necessary but not
    // sufficient when the mapping itself is gone). Exclude every such segment
    // rather than grant coverage a translator cannot honor, which would drop
    // rows silently. `may_need_translation` reports true in this state as
    // well, so this is the same decision made without consulting the plugin
    // registry per segment.
    if !super::segment::index_is_usable(index) {
        return CoverageMembership::Excluded(MissingCoverageReason::Unsupported);
    }
    if mapping.ledger.has_unsupported_transitions() {
        return CoverageMembership::ExcludedUnsupportedHistory;
    }
    if !mapping.may_need_translation(index.fragment_bitmap.as_ref()) {
        return CoverageMembership::Member;
    }
    match segment_supports_batch_remapping(dataset, index).await {
        Ok(Some(true)) if index.fragment_bitmap.is_some() => CoverageMembership::Member,
        Ok(Some(false)) if batch_remapping_is_decided_by_type(index) => {
            CoverageMembership::ExcludedNoBatchRemapper
        }
        Ok(Some(_)) => CoverageMembership::Excluded(MissingCoverageReason::Unsupported),
        Ok(None) => CoverageMembership::Excluded(MissingCoverageReason::Corrupt),
        Err(error) => CoverageMembership::Unverifiable(error),
    }
}

/// Whether [`segment_supports_batch_remapping`] answers for `index`'s type
/// rather than for its own files/target details: vector, inverted, and JSON
/// segments are decided per segment, the other scalar types by their plugin.
fn batch_remapping_is_decided_by_type(index: &IndexMetadata) -> bool {
    index.index_details.as_ref().is_some_and(|details| {
        !super::segment::segment_has_vector_details(index)
            && !is_inverted_details_type(&details.type_url)
            && IndexDetailsType::from_url(&details.type_url) != Some(IndexDetailsType::Json)
    })
}

/// Whether this build can translate `index`'s stored addresses in batches:
/// `Some(true)` when its type has a batch remapper, `Some(false)` when it
/// does not, `None` when its details are missing or cannot be interpreted.
pub(crate) async fn segment_supports_batch_remapping(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<Option<bool>> {
    let Some(details) = index.index_details.as_ref() else {
        return Ok(None);
    };
    if super::segment::segment_has_vector_details(index) {
        return Ok(Some(
            super::frag_reuse_remapping::vector_supports_batch_remapping(dataset, index).await?,
        ));
    }
    if is_inverted_details_type(&details.type_url) {
        return Ok(Some(
            super::frag_reuse_remapping::inverted_supports_batch_remapping(dataset, index).await?,
        ));
    }
    if IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json) {
        return Ok(match inspect_json_target(details) {
            JsonTargetSupport::Corrupt(_) => None,
            JsonTargetSupport::Unsupported(_) => Some(false),
            JsonTargetSupport::Supported {
                target_supports_batch,
                ..
            } => Some(target_supports_batch),
        });
    }
    Ok(super::scalar::SCALAR_INDEX_PLUGIN_REGISTRY
        .get_plugin_by_details(details)
        .ok()
        .map(|plugin| plugin.supports_batch_row_id_remapping()))
}

/// One segment's derived query-time inputs from the coverage backtrack.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SegmentPlanParts {
    /// Live fragments this segment answers for in the current snapshot.
    pub coverage: RoaringBitmap,
    /// Fragments directly covered by other selected group members; translated
    /// paths entering them belong to those siblings.
    pub excluded: RoaringBitmap,
    /// Positions (in ledger order) of the transitions this segment's rows
    /// pass through on their way to `coverage`: every transition whose
    /// resolved contributors include this segment.
    pub path: Vec<usize>,
}

/// Resolve each segment's query coverage, sibling exclusions, and translation
/// path from a decoded FRI ledger and snapshot live-fragment bitmap without
/// opening mapping payloads.
///
/// Coverage: each live fragment backtracks to the nearest available index
/// coverage ("direct coverage wins"). A transition requires complete source
/// coverage; failure for one destination does not discard another
/// destination's coverage. Every contributing segment is retained.
///
/// Exclusions: the fragments directly covered by other group members, derived
/// from the same `direct` map the backtrack builds. This is deliberately an
/// over-approximation of each segment's true sibling contention: fragments
/// that are not on a path this segment translates are never checked per-hop,
/// so extra members are inert. Do not "optimize" this to exact per-path sets.
///
/// Evaluates only the retained transitions in `ledger`; callers that require
/// completeness across dropped unknown transitions must check
/// [`FragReuseLedger::has_unsupported_transitions`] themselves.
#[doc(hidden)]
pub fn segment_plans_for_ledger(
    ledger: &FragReuseLedger,
    live_fragments: &RoaringBitmap,
    provenance: &[RoaringBitmap],
) -> Vec<SegmentPlanParts> {
    let mut direct: HashMap<u32, Vec<usize>> = HashMap::new();
    for (segment, bitmap) in provenance.iter().enumerate() {
        for fragment in bitmap {
            direct.entry(fragment).or_default().push(segment);
        }
    }
    // Direct coverage takes precedence: a fragment resolves to its direct
    // segments when present and to its producing transition otherwise. The
    // transition resolution is shared by all of that transition's
    // destinations; None records incomplete source coverage.
    let mut transitions: HashMap<usize, Option<Vec<usize>>> = HashMap::new();
    let mut coverage = vec![RoaringBitmap::new(); provenance.len()];
    let mut pending = Vec::new();
    for destination in live_fragments.iter() {
        let producer = match (direct.get(&destination), ledger.producer(destination)) {
            (Some(segments), _) => {
                for &segment in segments {
                    coverage[segment].insert(destination);
                }
                continue;
            }
            (None, Some(producer)) => producer,
            (None, None) => continue,
        };
        pending.push((producer, false));
        while let Some((index, expanded)) = pending.pop() {
            if transitions.contains_key(&index) {
                continue;
            }
            let sources = ledger.transitions()[index].sources();
            if !expanded {
                pending.push((index, true));
                pending.extend(sources.iter().filter_map(|source| {
                    let source = source.id as u32;
                    (!direct.contains_key(&source))
                        .then(|| ledger.producer(source))
                        .flatten()
                        .map(|producer| (producer, false))
                }));
                continue;
            }
            let mut segments = Vec::new();
            let complete = sources.iter().all(|source| {
                let source = source.id as u32;
                let contributors = direct.get(&source).or_else(|| {
                    ledger
                        .producer(source)
                        .and_then(|producer| transitions.get(&producer))
                        .and_then(|resolution| resolution.as_ref())
                });
                match contributors {
                    Some(contributors) => {
                        segments.extend_from_slice(contributors);
                        true
                    }
                    None => false,
                }
            });
            let resolution = complete.then(|| {
                segments.sort_unstable();
                segments.dedup();
                segments
            });
            transitions.insert(index, resolution);
        }
        if let Some(Some(segments)) = transitions.get(&producer) {
            for &segment in segments {
                coverage[segment].insert(destination);
            }
        }
    }
    let group_direct: RoaringBitmap = direct.keys().copied().collect();
    // Invert the resolutions: a transition whose contributors include a
    // segment is on that segment's translation path.
    let mut paths = vec![Vec::new(); provenance.len()];
    for (&index, resolution) in &transitions {
        for &segment in resolution.iter().flatten() {
            paths[segment].push(index);
        }
    }
    provenance
        .iter()
        .zip(coverage)
        .zip(paths)
        .map(|((own, coverage), mut path)| {
            path.sort_unstable();
            SegmentPlanParts {
                coverage,
                excluded: &group_direct - own,
                path,
            }
        })
        .collect()
}

/// Which stored rows a committed segment may translate: those starting in its
/// stored bitmap or in a descendant of it, or passing through it on the way.
/// Writers that merge segments store translated addresses under the union of
/// the sources' stored bitmaps, so a row may start at a descendant.
///
/// Descendant membership admits a row stored at a descendant fragment without
/// proving it originated from this segment's own source; it exists to keep
/// segments written by merges of earlier versions readable.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SegmentOwnership {
    /// The segment's stored bitmap in the manifest.
    pub(crate) stored: RoaringBitmap,
    /// Every fragment reachable from `stored` through retained transitions.
    pub(crate) descendants: RoaringBitmap,
}

/// A validated FRI graph whose mapping payloads are opened only when needed.
pub struct FragmentReuseIndex {
    ledger: Arc<FragReuseLedger>,
    live_fragments: Arc<RoaringBitmap>,
    readers: Vec<Arc<CachedMapping>>,
}

impl FragmentReuseIndex {
    /// Open the history for this dataset snapshot without reading mapping labels.
    pub async fn open(dataset: &Dataset, index: &IndexMetadata) -> Result<Arc<Self>> {
        Self::open_with_admission(dataset, index, true, None).await
    }

    pub(crate) async fn open_with_admission(
        dataset: &Dataset,
        index: &IndexMetadata,
        admit_to_cache: bool,
        local_block_cache: Option<Arc<lance_core::cache::LanceCache>>,
    ) -> Result<Arc<Self>> {
        #[cfg(test)]
        check_reader_path()?;
        let ledger = if admit_to_cache {
            cache::open_ledger(dataset, index).await?
        } else {
            dataset
                .index_cache
                .without_admission(cache::open_ledger(dataset, index))
                .await?
        };
        if ledger.has_unsupported_transitions() {
            log::debug!(
                "FRI {} has unsupported mappings; only paths reaching live fragments can provide query coverage",
                index.uuid
            );
        }
        let mut readers = Vec::with_capacity(ledger.transitions().len());
        for transition in ledger.transitions() {
            readers.push(
                cache::open_mapping_with_admission(
                    dataset,
                    transition,
                    admit_to_cache,
                    local_block_cache.clone(),
                )
                .await?,
            );
        }
        let live_fragments = match dataset.load_fragment_bitmap().await? {
            Cow::Borrowed(borrowed)
                if std::ptr::eq(borrowed, dataset.table_state.fragment_bitmap.as_ref()) =>
            {
                Arc::clone(&dataset.table_state.fragment_bitmap)
            }
            bitmap => Arc::new(bitmap.into_owned()),
        };
        Ok(Arc::new(Self {
            ledger,
            live_fragments,
            readers,
        }))
    }

    /// The live fragments of the snapshot this history was opened for.
    pub(super) fn live_fragments(&self) -> &RoaringBitmap {
        &self.live_fragments
    }

    /// Retired transition source fragments recorded with zero live rows.
    pub(super) fn empty_source_fragments(&self) -> RoaringBitmap {
        self.ledger
            .transitions()
            .iter()
            .flat_map(|transition| transition.sources())
            .filter(|source| source.physical_rows <= source.num_deleted_rows)
            .map(|source| source.id as u32)
            .collect()
    }

    /// Project stored fragment IDs forward through lifted legacy v0 compactions,
    /// whose destination IDs may already appear in a segment's manifest bitmap.
    pub(super) fn extend_lifted_legacy_destinations(&self, valid: &mut RoaringBitmap) {
        for t in self.ledger.transitions() {
            if t.legacy_dataset_version().is_some()
                && !t.sources().is_empty()
                && t.sources().iter().all(|s| valid.contains(s.id as u32))
            {
                valid.extend(t.destinations().iter().map(|d| d.id as u32));
            }
        }
    }

    /// Whether segment metadata could require translation. V1 may have projected
    /// coverage to destinations without changing addresses stored in the index.
    /// Identity requires live-only coverage disjoint from supported lineage.
    /// Dead fragments may belong to an omitted unknown mapping; those must not
    /// get an identity remapper merely because they are absent from the graph.
    ///
    /// Returning `true` means only "the stored addresses cannot be confirmed
    /// usable as-is", not "translation will succeed". A dropped unknown
    /// transition leaves no record of which fragments it touched, so once the
    /// ledger has any unsupported transition we cannot prove any segment was
    /// untouched by it: no segment may take the identity fast path. This is
    /// conservative (segments that could have been identity are forced off it,
    /// so more fragments fall back to scanning), traded for correctness. When
    /// the ledger is fully supported this returns to the exact per-segment
    /// decision below.
    pub fn may_need_translation(&self, provenance: Option<&RoaringBitmap>) -> bool {
        if self.ledger.has_unsupported_transitions() {
            return true;
        }
        provenance.is_none_or(|bitmap| {
            !bitmap.is_subset(self.live_fragments.as_ref())
                || bitmap
                    .iter()
                    .any(|fragment| self.ledger.contains_fragment(fragment))
        })
    }

    /// The fragments of `stored` a reader can still relate to the live
    /// fragments: those that are live or take part in a retained transition.
    /// Any other was deleted outright off the history, and no reader translates
    /// it. While the history carries transitions this build cannot interpret,
    /// a fragment the retained ledger does not name may belong to a dropped
    /// one, so all of `stored` is returned.
    pub(crate) fn traceable_fragments(&self, stored: &RoaringBitmap) -> RoaringBitmap {
        if self.ledger.has_unsupported_transitions() {
            return stored.clone();
        }
        stored
            .iter()
            .filter(|&fragment| {
                self.live_fragments.contains(fragment) || self.ledger.contains_fragment(fragment)
            })
            .collect()
    }

    /// Resolve each live fragment backwards to the nearest available index coverage.
    /// A mapping requires complete source coverage; failure for one destination does
    /// not discard another destination's coverage. Every contributing segment is retained.
    pub fn segment_coverage(&self, provenance: &[RoaringBitmap]) -> Vec<RoaringBitmap> {
        self.segment_plans(provenance)
            .into_iter()
            .map(|plan| plan.coverage)
            .collect()
    }

    /// Resolve each segment's query coverage and sibling exclusions in one pass,
    /// so "direct coverage wins" is owned by one algorithm.
    ///
    /// Delegates directly to [`segment_plans_for_ledger`] with this reader's
    /// ledger and live-fragment snapshot.
    pub fn segment_plans(&self, provenance: &[RoaringBitmap]) -> Vec<SegmentPlanParts> {
        segment_plans_for_ledger(&self.ledger, &self.live_fragments, provenance)
    }

    /// The ownership of a committed segment whose manifest bitmap is `stored`.
    pub(crate) fn segment_ownership(&self, stored: &RoaringBitmap) -> SegmentOwnership {
        SegmentOwnership {
            stored: stored.clone(),
            descendants: self.reachable(stored, true),
        }
    }

    /// Every fragment reached from `fragments` through retained transitions,
    /// following them to their destinations (`forward`) or to their sources.
    /// Each transition is expanded once, so the walk is linear in the ledger.
    fn reachable(&self, fragments: &RoaringBitmap, forward: bool) -> RoaringBitmap {
        self.reachable_with_visits(fragments, forward).0
    }

    /// [`Self::reachable`] and the number of endpoint digests it visited.
    fn reachable_with_visits(
        &self,
        fragments: &RoaringBitmap,
        forward: bool,
    ) -> (RoaringBitmap, usize) {
        let transitions = self.ledger.transitions();
        // Every endpoint on one side of a transition leads to the same
        // transition, so it is expanded only the first time it is reached.
        let mut expanded = vec![false; transitions.len()];
        let mut reached = RoaringBitmap::new();
        let mut visits = 0;
        let mut pending: Vec<u32> = fragments.iter().collect();
        while let Some(fragment) = pending.pop() {
            let index = if forward {
                self.ledger.consumer(fragment)
            } else {
                self.ledger.producer(fragment)
            };
            let Some(index) = index else {
                continue;
            };
            if std::mem::replace(&mut expanded[index], true) {
                continue;
            }
            let next = if forward {
                transitions[index].destinations()
            } else {
                transitions[index].sources()
            };
            for digest in next {
                visits += 1;
                let id = digest.id as u32;
                if reached.insert(id) {
                    pending.push(id);
                }
            }
        }
        (reached, visits)
    }

    /// The translation identity of one segment: a hash of everything that
    /// decides its translated output, so cached objects that embed translated
    /// addresses can be keyed by it and go cold only when that state changes.
    ///
    /// `remap_row_ids_excluding` is a function of the mappings on the
    /// segment's path, the liveness of the fragments along it, `excluded`
    /// and `coverage`. The hash therefore covers `coverage` (live fragments
    /// only, so a fragment dropped from the manifest changes it), `excluded`
    /// restricted to the destinations of the path (sibling churn elsewhere in
    /// the group cannot change this segment's output), the fingerprints of
    /// the path transitions in ledger order (a trimmed or replaced transition
    /// on the path changes it; one elsewhere does not) and whether the ledger
    /// dropped unsupported transitions. The FRI entry's UUID is deliberately
    /// not part of it: every rewrite and trim mints a new one, even for
    /// transitions this segment never touches.
    pub fn translation_fingerprint(
        &self,
        coverage: &RoaringBitmap,
        excluded: &RoaringBitmap,
        path: &[usize],
    ) -> [u8; 32] {
        self.translation_fingerprint_with_ownership(coverage, excluded, None, path)
    }

    /// [`Self::translation_fingerprint`] of a segment translated under
    /// `ownership`. Ownership is hashed with its descendants, and `excluded`
    /// also hashed on `coverage` and its ancestors: an owned row starting in
    /// `excluded` is dropped, which changes the output only for a start from
    /// which `coverage` is reachable. Without ownership the identity is
    /// unchanged from before ownership existed.
    pub(crate) fn translation_fingerprint_with_ownership(
        &self,
        coverage: &RoaringBitmap,
        excluded: &RoaringBitmap,
        ownership: Option<&SegmentOwnership>,
        path: &[usize],
    ) -> [u8; 32] {
        let transitions = self.ledger.transitions();
        let mut relevant: RoaringBitmap = path
            .iter()
            .flat_map(|&index| transitions[index].destinations())
            .map(|destination| destination.id as u32)
            .collect();
        let tag: &[u8] = if ownership.is_some() {
            relevant |= coverage | &self.reachable(coverage, false);
            b"fri-translation/2"
        } else {
            b"fri-translation/1"
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(tag);
        hasher.update(&[u8::from(self.ledger.has_unsupported_transitions())]);
        hasher.update(b"coverage");
        // The serialized form is canonical for a given set; the hasher
        // implements `io::Write`, so nothing is buffered.
        coverage
            .serialize_into(&mut hasher)
            .expect("hashing a bitmap cannot fail");
        hasher.update(b"excluded");
        (excluded & relevant)
            .serialize_into(&mut hasher)
            .expect("hashing a bitmap cannot fail");
        if let Some(ownership) = ownership {
            hasher.update(b"ownership");
            for bitmap in [&ownership.stored, &ownership.descendants] {
                bitmap
                    .serialize_into(&mut hasher)
                    .expect("hashing a bitmap cannot fail");
            }
        }
        hasher.update(b"path");
        for &index in path {
            hasher.update(transitions[index].fingerprint());
        }
        *hasher.finalize().as_bytes()
    }

    /// Remap physical row IDs through supported lineage, stopping at live fragments.
    /// Missing or deleted paths produce `None`. Input order and duplicates are preserved.
    pub async fn remap_row_ids(self: &Arc<Self>, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        self.remap_row_ids_excluding(row_ids, &RoaringBitmap::new(), None)
            .await
    }

    /// Drop paths that enter fragments supplied by other selected index segments.
    /// Check after each mapping, not only at live destinations: branches may reconverge.
    ///
    /// Without `ownership` starting addresses are not excluded, because legacy
    /// metadata can already describe projected coverage rather than the
    /// original addresses stored in an index. With it, a row is kept only if
    /// its start lies in the stored bitmap or its descendants, or some hop
    /// output lies in the stored bitmap (projected legacy metadata). A row
    /// whose start is in the stored bitmap or its descendants and in
    /// `excluded_fragments` is dropped (a sibling's direct coverage wins at
    /// the start as on every hop); any other start may still reach a
    /// projected stored bitmap, which the per-hop exclusion guards.
    pub(super) async fn remap_row_ids_excluding(
        self: &Arc<Self>,
        row_ids: &[u64],
        excluded_fragments: &RoaringBitmap,
        ownership: Option<&SegmentOwnership>,
    ) -> Result<Vec<Option<u64>>> {
        let fragment = |row_id: u64| RowAddress::from(row_id).fragment_id();
        let mut result = Vec::with_capacity(row_ids.len());
        for batch in row_ids.chunks(64 * 1024) {
            let mut output: Vec<_> = batch.iter().copied().map(Some).collect();
            let mut owned: Vec<bool> = batch
                .iter()
                .map(|&row_id| {
                    ownership.is_none_or(|ownership| {
                        ownership.stored.contains(fragment(row_id))
                            || ownership.descendants.contains(fragment(row_id))
                    })
                })
                .collect();
            let mut pending: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (position, address) in output.iter_mut().enumerate() {
                let current = RowAddress::from(batch[position]);
                if ownership.is_some()
                    && owned[position]
                    && excluded_fragments.contains(current.fragment_id())
                {
                    *address = None;
                    continue;
                }
                if self.live_fragments.contains(current.fragment_id()) {
                    continue;
                }
                if let Some(consumer) = self.ledger.consumer(current.fragment_id()) {
                    pending.entry(consumer).or_default().push(position);
                } else {
                    *address = None;
                }
            }
            while let Some((index, positions)) = pending.pop_first() {
                let rows: Vec<_> = positions
                    .iter()
                    .map(|&position| {
                        output[position].ok_or_else(|| {
                            Error::internal("deleted address queued for FRI translation")
                        })
                    })
                    .collect::<Result<_>>()?;
                let rows = self.readers[index].remap_row_ids(&rows).await?;
                if rows.len() != positions.len() {
                    return Err(Error::internal(
                        "mapping reader changed translation batch length",
                    ));
                }
                for (position, address) in positions.into_iter().zip(rows) {
                    let address = address.filter(|row_id| {
                        !excluded_fragments.contains(RowAddress::from(*row_id).fragment_id())
                    });
                    output[position] = address;
                    if let Some(current) = address {
                        owned[position] |= ownership
                            .is_some_and(|ownership| ownership.stored.contains(fragment(current)));
                        let current = RowAddress::from(current);
                        if self.live_fragments.contains(current.fragment_id()) {
                            continue;
                        }
                        if let Some(consumer) = self.ledger.consumer(current.fragment_id()) {
                            pending.entry(consumer).or_default().push(position);
                        } else {
                            output[position] = None;
                        }
                    }
                }
            }
            for (address, owned) in output.iter_mut().zip(owned) {
                if !owned {
                    *address = None;
                }
            }
            result.extend(output);
        }
        Ok(result)
    }
}

fn corrupt(message: impl Into<String>) -> Error {
    Error::corrupt_file_named("FRI query", message)
}

async fn load_ledger(dataset: &Dataset, index: &IndexMetadata) -> Result<FragReuseLedger> {
    #[cfg(test)]
    check_reader_path()?;
    let details = index
        .index_details
        .as_ref()
        .ok_or_else(|| corrupt("missing FRI details"))?;
    FragReuseLedger::decode(index.index_version, details, |file| async move {
        let end = file
            .offset
            .checked_add(file.size)
            .ok_or_else(|| corrupt("external FRI range overflow"))?;
        let path = dataset
            .indice_files_dir(index)?
            .join(index.uuid.to_string())
            .join(file.path.as_str());
        dataset
            .storage_for_index(index)
            .await?
            .open(&path)
            .await?
            .get_range_u64(file.offset..end)
            .await
            .map_err(Error::from)
    })
    .await
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
    use crate::session::index_caches::IndexMetadataKey;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use arrow_array::types::Int32Type;
    use arrow_array::{RecordBatch, RecordBatchIterator, UInt32Array, cast::AsArray};
    use lance_core::cache::LanceCache;
    use lance_core::utils::fragment_reuse::OrderedCompactionMapping;
    use lance_index::IndexType;
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::frag_reuse::row_map::{RowMapWriter, SourceRows};
    use lance_index::frag_reuse::stable_partition::MAPPING_FILE;
    use lance_index::scalar::IndexStore;
    use lance_index::scalar::ScalarIndexParams;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_table::format::pb::fragment_reuse_index_details::{
        FragmentDigest, InlineContent, StablePartition, Transition, transition,
    };
    use lance_table::format::{Fragment, pb};
    use lance_table::system_index::frag_reuse::ledger::Mapping;
    use lance_table::transaction::{Operation, Transaction};
    use prost::Message;
    use prost::encoding::WireType;
    use tokio::io::AsyncWriteExt;
    use uuid::Uuid;
    pub async fn fixture() -> Dataset {
        fixture_with_index(IndexType::BTree).await
    }

    pub async fn fixture_with_index(index_type: IndexType) -> Dataset {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
            .await
            .unwrap();
        if index_type != IndexType::BTree {
            dataset
                .create_index(
                    &["i"],
                    index_type,
                    Some("i_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            return dataset;
        }
        let batch = dataset
            .scan()
            .with_row_address()
            .project_with_transform(&[("value", "i")])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let params = ScalarIndexParams::default();
        let index = crate::index::create::CreateIndexBuilder::new(
            &mut dataset,
            &["i"],
            IndexType::BTree,
            &params,
        )
        .name("i_idx".into())
        .preprocessed_data(Box::new(reader))
        .execute_uncommitted()
        .await
        .unwrap();
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![index],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        dataset
    }

    pub async fn prepare(dataset: &Dataset) -> (Transition, Vec<Fragment>) {
        let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
        prepare_partition(dataset, &source_ids, 10).await
    }

    /// [`prepare`] over a subset of fragments: scans `source_ids` in order,
    /// alternates their rows across two uncommitted destinations numbered
    /// from `dest_base_id`, and writes the row map for that partition.
    pub async fn prepare_partition(
        dataset: &Dataset,
        source_ids: &[u64],
        dest_base_id: u64,
    ) -> (Transition, Vec<Fragment>) {
        prepare_partition_with_block_rows(dataset, source_ids, dest_base_id, 3).await
    }

    /// [`prepare_partition`] with the row map's block size chosen by the
    /// caller, for tests that need several blocks per cache chunk.
    pub async fn prepare_partition_with_block_rows(
        dataset: &Dataset,
        source_ids: &[u64],
        dest_base_id: u64,
        block_rows: u32,
    ) -> (Transition, Vec<Fragment>) {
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
        // The detection fixtures name this column `id`.
        let values = batch
            .column_by_name("i")
            .or_else(|| batch.column_by_name("id"))
            .unwrap()
            .as_primitive::<Int32Type>();
        let labels: Vec<_> = values.iter().map(|v| (v.unwrap() % 2) as u16).collect();
        let mut destinations = Vec::new();
        for label in 0..2 {
            let positions = UInt32Array::from(
                labels
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &l)| (l == label).then_some(i as u32))
                    .collect::<Vec<_>>(),
            );
            let batch = RecordBatch::try_new(
                batch.schema(),
                batch
                    .columns()
                    .iter()
                    .map(|column| arrow::compute::take(column, &positions, None).unwrap())
                    .collect(),
            )
            .unwrap();
            let transaction = InsertBuilder::new(Arc::new(dataset.clone()))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                })
                .execute_uncommitted(vec![batch])
                .await
                .unwrap();
            let Operation::Append { fragments } = transaction.operation else {
                unreachable!()
            };
            destinations.extend(fragments);
        }
        for (i, fragment) in destinations.iter_mut().enumerate() {
            fragment.id = dest_base_id + i as u64;
        }
        let mut source_rows = Vec::new();
        let mut sources = Vec::new();
        for fragment in source_fragments.iter() {
            let deleted: Option<RoaringBitmap> = dataset
                .get_fragment(fragment.id as usize)
                .unwrap()
                .get_deletion_vector()
                .await
                .unwrap()
                .map(|v| v.iter().collect());
            let rows = fragment.physical_rows.unwrap() as u64;
            sources.push(FragmentDigest {
                id: fragment.id,
                physical_rows: rows,
                num_deleted_rows: deleted.as_ref().map_or(0, |d| d.len()),
            });
            source_rows.push(SourceRows {
                physical_rows: rows,
                deleted,
            });
        }
        let id = Uuid::new_v4();
        let store = LanceIndexStore::with_format_version(
            dataset.table_state.storage.clone(),
            dataset
                .table_state
                .base
                .clone()
                .join("_fri")
                .join(id.to_string()),
            Arc::new(LanceCache::with_capacity(1024 * 1024)),
            lance_file::version::ConcreteFileVersion::V2_1,
        );
        let writer = store
            .new_index_file(MAPPING_FILE, RowMapWriter::schema())
            .await
            .unwrap();
        let mut writer =
            RowMapWriter::try_new_with_block_rows(writer, source_rows, 2, block_rows).unwrap();
        writer.append_labels(&labels).await.unwrap();
        let (file, _) = writer.finish().await.unwrap();
        let transition = Transition {
            sources,
            destinations: destinations
                .iter()
                .map(|f| FragmentDigest {
                    id: f.id,
                    physical_rows: f.physical_rows.unwrap() as u64,
                    num_deleted_rows: 0,
                })
                .collect(),
            mapping: Some(transition::Mapping::StablePartition(StablePartition {
                map_id: id.to_string(),
                map_size_bytes: file.size_bytes,
                base_id: None,
            })),
        };
        (transition, destinations)
    }

    pub fn field(tag: u32, bytes: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        prost::encoding::encode_key(tag, WireType::LengthDelimited, &mut output);
        prost::encoding::encode_varint(bytes.len() as u64, &mut output);
        output.extend_from_slice(bytes);
        output
    }

    // Assemble a reader snapshot directly. Publishing rewrites and their FRI
    // deltas atomically belongs to the writer PR, not this test helper.
    pub async fn install(
        dataset: &mut Dataset,
        content: Vec<u8>,
        destinations: Vec<Fragment>,
        external: bool,
    ) -> IndexMetadata {
        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        let uuid = Uuid::new_v4();
        let details = if external {
            let path = dataset
                .indices_dir()
                .join(uuid.to_string())
                .join("details.binpb");
            let mut writer = dataset.table_state.storage.create(&path).await.unwrap();
            writer.write_all(&content).await.unwrap();
            writer.shutdown().await.unwrap();
            field(
                2,
                &pb::ExternalFile {
                    path: "details.binpb".into(),
                    offset: 0,
                    size: content.len() as u64,
                }
                .encode_to_vec(),
            )
        } else {
            field(1, &content)
        };
        let fri = IndexMetadata {
            uuid,
            fields: vec![],
            covering_fields: vec![],
            name: FRAG_REUSE_INDEX_NAME.into(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(destinations.iter().map(|f| f.id as u32).collect()),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: details,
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
        indices.push(fri.clone());
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.fragments = destinations.into();
        let location = dataset.manifest_location().clone();
        dataset
            .table_state
            .set_manifest(&mut dataset.manifest, Arc::new(manifest), location);
        dataset.index_cache.clear().await;
        let key = IndexMetadataKey {
            version: dataset.manifest.version,
            store_identity: &dataset.table_state.storage.store_prefix,
            e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
        };
        dataset
            .index_cache
            .insert_with_key(&key, Arc::new(indices))
            .await;
        fri
    }

    // Maintenance and clone reopen the manifest instead of using the query cache.
    // Persist the assembled fixture without requiring the future rewrite writer.
    pub async fn persist_fixture(dataset: &mut Dataset, indices: Vec<IndexMetadata>) {
        persist_fixture_with_transaction(dataset, indices, None).await;
    }

    pub async fn persist_fixture_with_transaction(
        dataset: &mut Dataset,
        indices: Vec<IndexMetadata>,
        transaction: Option<lance_table::format::Transaction>,
    ) {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.update_max_fragment_id();
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        let location = crate::dataset::write_manifest_file(
            &dataset.table_state.storage,
            dataset.table_state.commit_handler.as_ref(),
            &dataset.table_state.base,
            &mut manifest,
            Some(indices),
            &lance_table::format::ManifestBuildConfig::default(),
            dataset.table_state.manifest_location.naming_scheme,
            transaction,
            false,
        )
        .await
        .unwrap();
        *dataset = dataset.checkout_version(location.version).await.unwrap();
    }

    #[tokio::test]
    async fn future_index_version_rejects_filtered_reads_with_upgrade() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let mut fri = install(&mut dataset, content, destinations, false).await;
        fri.index_version = 2;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .map(|index| {
                if index.uuid == fri.uuid {
                    fri.clone()
                } else {
                    index.clone()
                }
            })
            .collect::<Vec<_>>();
        persist_fixture(&mut dataset, indices).await;
        let error = dataset.count_rows(Some("i = 2".into())).await.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Please upgrade"));
    }

    // Deferred compaction is no longer in this list: on a tagged table it
    // appends an ordered-compaction transition to the tagged entry (see the
    // chained end-to-end test in `crate::index::frag_reuse`). Cleanup is no
    // longer in this list either: tagged trim is implemented (see
    // `crate::dataset::index::frag_reuse::tests::tagged_trim`), and on this
    // fixture it is a retaining no-op. Shallow clone is no longer in this
    // list: it relocates the entry's row-map references, and deep clone is
    // not either: it copies the row maps and localizes their references (see
    // the clone tests in `crate::index::frag_reuse`).
    #[rstest::rstest]
    #[case::eager_compaction("eager")]
    #[case::statistics("statistics")]
    #[tokio::test]
    async fn unsupported_maintenance_preserves_snapshot(#[case] operation: &str) {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        persist_fixture(&mut dataset, indices).await;
        let version = dataset.manifest.version;
        let error = match operation {
            "eager" => crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 100,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap_err(),
            "statistics" => dataset
                .index_statistics(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap_err(),
            _ => unreachable!(),
        };
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(
            error.to_string().to_lowercase().contains("upgrade"),
            "{error}"
        );
        assert_eq!(dataset.manifest.version, version);
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap();
        assert_eq!(
            indices.iter().find(|index| index.uuid == fri.uuid),
            Some(&fri)
        );
        assert_eq!(dataset.count_rows(Some("i = 2".into())).await.unwrap(), 1);
    }

    #[rstest::rstest]
    #[case::inline(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn restore_preserves_snapshot_and_mapping_references(#[case] external: bool) {
        let mut dataset = fixture().await;
        let legacy = dataset.clone();
        let (transition, destinations) = prepare(&dataset).await;
        let source = u64::from(RowAddress::new_from_parts(
            transition.sources[0].id as u32,
            0,
        ));
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, external).await;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        persist_fixture(&mut dataset, indices).await;
        let tagged = dataset.clone();
        let expected_mapping = FragmentReuseIndex::open(&tagged, &fri)
            .await
            .unwrap()
            .remap_row_ids(&[source])
            .await
            .unwrap();
        let mut latest = tagged.manifest.version;
        // Restore old data, then restore tagged data from the now-legacy latest snapshot.
        for mut target in [legacy, tagged] {
            let fragments = target.manifest.fragments.clone();
            let expected_indices = lance_table::io::manifest::read_manifest_indexes(
                &target.table_state.storage,
                &target.table_state.manifest_location,
                &target.manifest,
            )
            .await
            .unwrap();
            target.restore().await.unwrap();
            latest += 1;
            assert_eq!(target.manifest.version, latest);
            assert_eq!(target.manifest.fragments, fragments);
            let restored_indices = lance_table::io::manifest::read_manifest_indexes(
                &target.table_state.storage,
                &target.table_state.manifest_location,
                &target.manifest,
            )
            .await
            .unwrap();
            assert_eq!(restored_indices, expected_indices);
            let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
            assert_ne!(target.manifest.reader_feature_flags & flag, 0);
            assert_ne!(target.manifest.writer_feature_flags & flag, 0);
            assert_eq!(target.count_rows(None).await.unwrap(), 8);
            for value in 0..8 {
                assert_eq!(
                    target
                        .count_rows(Some(format!("i = {value}")))
                        .await
                        .unwrap(),
                    1
                );
            }
            if let Some(restored_fri) = restored_indices.iter().find(|index| index.uuid == fri.uuid)
            {
                assert_eq!(
                    FragmentReuseIndex::open(&target, restored_fri)
                        .await
                        .unwrap()
                        .remap_row_ids(&[source])
                        .await
                        .unwrap(),
                    expected_mapping
                );
            }
        }
    }

    #[tokio::test]
    async fn manifest_publication_rejects_tagged_history_without_flags() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        install(&mut dataset, content, destinations, false).await;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        let mut manifest = dataset.manifest.as_ref().clone();
        let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.reader_feature_flags &= !flag;
        manifest.writer_feature_flags &= !flag;
        let error = crate::dataset::write_manifest_file(
            &dataset.table_state.storage,
            dataset.table_state.commit_handler.as_ref(),
            &dataset.table_state.base,
            &mut manifest,
            Some(indices),
            &Default::default(),
            dataset.table_state.manifest_location.naming_scheme,
            None,
            false,
        )
        .await
        .unwrap_err();
        let error = Error::from(error);
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("tagged FRI metadata requires both"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn split_provenance_requires_all_sources_and_excludes_direct_coverage() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        let source_a = RoaringBitmap::from_iter([0]);
        let source_b = RoaringBitmap::from_iter([1]);
        assert_eq!(
            mapping.segment_coverage(std::slice::from_ref(&source_a)),
            vec![RoaringBitmap::new()]
        );
        assert_eq!(
            mapping.segment_coverage(&[source_a.clone(), source_b.clone()]),
            vec![RoaringBitmap::from_iter([10, 11]); 2]
        );
        assert_eq!(
            mapping.segment_coverage(&[source_a, source_b, RoaringBitmap::from_iter([10])]),
            vec![
                RoaringBitmap::from_iter([11]),
                RoaringBitmap::from_iter([11]),
                RoaringBitmap::from_iter([10])
            ]
        );
    }

    #[tokio::test]
    async fn public_reader_translates_while_unintegrated_indices_scan() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let sources: RoaringBitmap = transition.sources.iter().map(|f| f.id as u32).collect();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let reader = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        assert_eq!(
            reader.segment_coverage(&[sources]),
            vec![[10, 11].into_iter().collect()]
        );
        let result = reader
            .remap_row_ids(&[
                u64::from(RowAddress::new_from_parts(0, 0)),
                u64::from(RowAddress::new_from_parts(10, 0)),
            ])
            .await
            .unwrap();
        assert!(result[0].is_some_and(|a| {
            dataset
                .fragment_bitmap()
                .contains(RowAddress::from(a).fragment_id())
        }));
        assert_eq!(
            result[1],
            Some(u64::from(RowAddress::new_from_parts(10, 0)))
        );
        assert!(
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .any(|i| i.name == "i_idx")
        );
        assert_eq!(dataset.count_rows(Some("i = 2".into())).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn legacy_compaction_does_not_open_the_new_reader() {
        LEGACY_READER_ONLY
            .scope((), async {
                let mut dataset = fixture().await;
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
                let indices = crate::index::loading::load_all_indices(&dataset)
                    .await
                    .unwrap();
                let fri = indices
                    .iter()
                    .find(|i| i.name == FRAG_REUSE_INDEX_NAME)
                    .unwrap();
                assert_eq!(fri.index_version, 0);
                assert_eq!(
                    dataset.manifest.reader_feature_flags
                        & lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX,
                    0
                );
                assert_eq!(
                    dataset.manifest.writer_feature_flags
                        & lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX,
                    0
                );
                assert_eq!(dataset.count_rows(Some("i = 2".into())).await.unwrap(), 1);
                assert!(
                    dataset
                        .open_frag_reuse_index(&lance_index::metrics::NoOpMetricsCollector)
                        .await
                        .unwrap()
                        .is_some()
                );
            })
            .await;
    }

    #[tokio::test]
    async fn snapshots_share_history_without_sharing_live_fragments() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        persist_fixture(&mut dataset, indices).await;
        let (first, concurrent) = futures::try_join!(
            FragmentReuseIndex::open(&dataset, &fri),
            FragmentReuseIndex::open(&dataset, &fri),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&first.ledger, &concurrent.ledger));
        assert!(Arc::ptr_eq(&first.readers[0], &concurrent.readers[0]));
        let before = dataset.index_cache.size_bytes().await;
        let source = u64::from(RowAddress::new_from_parts(0, 0));
        let expected = first.remap_row_ids(&[source]).await.unwrap();
        assert!(
            dataset.index_cache.size_bytes().await > before,
            "lazy counts must be charged to the cache"
        );
        let previous = dataset.clone();
        let batch = dataset
            .scan()
            .limit(Some(1), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
        let current = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        assert!(Arc::ptr_eq(&first.ledger, &current.ledger));
        assert!(Arc::ptr_eq(&first.readers[0], &current.readers[0]));
        assert!(Arc::ptr_eq(
            &first.live_fragments,
            previous.fragment_bitmap()
        ));
        assert!(Arc::ptr_eq(
            &current.live_fragments,
            dataset.fragment_bitmap()
        ));
        let added = (dataset.fragment_bitmap().as_ref() - previous.fragment_bitmap().as_ref())
            .min()
            .unwrap();
        let added = u64::from(RowAddress::new_from_parts(added, 0));
        assert_eq!(first.remap_row_ids(&[added]).await.unwrap(), vec![None]);
        assert_eq!(
            current.remap_row_ids(&[added]).await.unwrap(),
            vec![Some(added)]
        );
        assert_eq!(current.remap_row_ids(&[source]).await.unwrap(), expected);
    }

    #[rstest::rstest]
    #[case::same_mappings(false)]
    #[case::pruned_history(true)]
    #[tokio::test]
    async fn new_ledger_reuses_retained_mappings(#[case] prune: bool) {
        let mut dataset = fixture().await;
        let (partition, destinations) = prepare(&dataset).await;
        let mut changed_row_addrs = Vec::new();
        roaring::RoaringTreemap::from_iter(
            (0..4).map(|row| u64::from(RowAddress::new_from_parts(900, row))),
        )
        .serialize_into(&mut changed_row_addrs)
        .unwrap();
        let ordered = Transition {
            sources: vec![FragmentDigest {
                id: 900,
                physical_rows: 4,
                num_deleted_rows: 0,
            }],
            destinations: vec![FragmentDigest {
                id: 0,
                physical_rows: 4,
                num_deleted_rows: 0,
            }],
            mapping: Some(transition::Mapping::OrderedCompaction(
                pb::fragment_reuse_index_details::OrderedCompaction { changed_row_addrs },
            )),
        };
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![ordered.clone(), partition.clone()],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let first = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        let old_address = u64::from(RowAddress::new_from_parts(900, 0));
        let expected = first.remap_row_ids(&[old_address]).await.unwrap();
        assert!(expected[0].is_some());

        let mut replacement = fri.clone();
        replacement.uuid = Uuid::new_v4();
        let retained = if prune {
            vec![partition]
        } else {
            vec![ordered, partition]
        };
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: retained,
        }
        .encode_to_vec();
        replacement.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(1, &content),
        }));
        let mut indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        *indices.iter_mut().find(|i| i.uuid == fri.uuid).unwrap() = replacement.clone();
        // Model a committed pruned ledger; implementing cleanup is the writer PR's job.
        persist_fixture(&mut dataset, indices).await;
        let current = FragmentReuseIndex::open(&dataset, &replacement)
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&first.ledger, &current.ledger));
        let retained_partition = usize::from(!prune);
        assert!(Arc::ptr_eq(
            &first.readers[1],
            &current.readers[retained_partition]
        ));
        if !prune {
            assert!(Arc::ptr_eq(&first.readers[0], &current.readers[0]));
        }
        assert_eq!(
            current.remap_row_ids(&[old_address]).await.unwrap(),
            if prune { vec![None] } else { expected.clone() }
        );
        assert_eq!(first.remap_row_ids(&[old_address]).await.unwrap(), expected);
    }

    #[tokio::test]
    async fn mapping_cache_isolates_layout_and_storage_binding() {
        let mut dataset = fixture().await;
        let (mut partition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![partition.clone()],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let first = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        let mut rebound = dataset.clone();
        rebound.table_state.storage = Arc::new(dataset.table_state.storage.as_ref().clone());
        let second = FragmentReuseIndex::open(&rebound, &fri).await.unwrap();
        assert!(Arc::ptr_eq(&first.ledger, &second.ledger));
        assert!(!Arc::ptr_eq(&first.readers[0], &second.readers[0]));
        let source = u64::from(RowAddress::new_from_parts(0, 0));
        let original = first.remap_row_ids(&[source]).await.unwrap();
        assert_eq!(second.remap_row_ids(&[source]).await.unwrap(), original);

        partition.sources.reverse();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![partition],
        }
        .encode_to_vec();
        let mut changed = fri.clone();
        changed.uuid = Uuid::new_v4();
        changed.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(1, &content),
        }));
        let changed = FragmentReuseIndex::open(&dataset, &changed).await.unwrap();
        assert!(!Arc::ptr_eq(&first.readers[0], &changed.readers[0]));
        assert_ne!(changed.remap_row_ids(&[source]).await.unwrap(), original);
        assert_eq!(first.remap_row_ids(&[source]).await.unwrap(), original);
    }

    #[tokio::test]
    async fn historical_version_zero_reuses_legacy_reader_after_append() {
        LEGACY_READER_ONLY
            .scope((), async {
                let dir = crate::utils::test::copy_test_data_to_tmp(
                    "fri_straddle_pre_6610/fri_straddle_dataset",
                )
                .unwrap();
                let uri = dir.std_path().to_str().unwrap();
                let mut dataset = Dataset::open(uri).await.unwrap();
                let metrics = lance_index::metrics::NoOpMetricsCollector;
                let original = dataset
                    .open_frag_reuse_index(&metrics)
                    .await
                    .unwrap()
                    .unwrap();
                let cached = dataset
                    .open_frag_reuse_index(&metrics)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(Arc::ptr_eq(&original, &cached));
                let old_snapshot = dataset.clone();
                let old_rows = dataset.count_rows(None).await.unwrap();
                let batch = dataset
                    .scan()
                    .limit(Some(1), None)
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
                dataset
                    .append(
                        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await
                    .unwrap();
                let current = dataset
                    .open_frag_reuse_index(&metrics)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(Arc::ptr_eq(&original, &current));
                let reopened = Dataset::open(uri).await.unwrap();
                for snapshot in [&old_snapshot, &dataset, &reopened] {
                    let indices = snapshot.load_indices().await.unwrap();
                    let fri = indices
                        .iter()
                        .find(|i| i.name == FRAG_REUSE_INDEX_NAME)
                        .unwrap();
                    assert_eq!(fri.index_version, 0);
                    assert_eq!(
                        snapshot.manifest.reader_feature_flags
                            & lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX,
                        0
                    );
                    assert_eq!(
                        snapshot.manifest.writer_feature_flags
                            & lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX,
                        0
                    );
                    assert!(
                        snapshot
                            .open_frag_reuse_index(&metrics)
                            .await
                            .unwrap()
                            .is_some()
                    );
                }
                assert_eq!(old_snapshot.count_rows(None).await.unwrap(), old_rows);
                assert_eq!(reopened.count_rows(None).await.unwrap(), old_rows + 1);
            })
            .await;
    }

    #[rstest::rstest]
    #[case::inline(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn unknown_mapping_falls_back_to_scan(#[case] external: bool) {
        let mut dataset = fixture().await;
        let (mut transition, destinations) = prepare(&dataset).await;
        transition.mapping = None;
        let mut raw = transition.encode_to_vec();
        raw.extend(field(17, b"future mapping"));
        let fri = install(&mut dataset, field(2, &raw), destinations, external).await;
        let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        assert!(mapping.ledger.has_unsupported_transitions());
        assert!(mapping.may_need_translation(Some(&RoaringBitmap::from_iter([0, 1]))));
        assert!(mapping.ledger.transitions().is_empty());

        let mut scan = dataset.scan();
        scan.filter("i = 2").unwrap();
        assert!(
            !scan
                .explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndexQuery")
        );
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
    }

    // A dropped unknown transition leaves no record of which fragments it
    // touched, so a segment whose bitmap is entirely live and absent from the
    // (now empty) retained graph would otherwise be granted identity and return
    // its pre-transition addresses. Deny identity to every segment while any
    // unsupported transition is present. Without the guard in
    // `may_need_translation`, the live-destination bitmap below is a subset of
    // live fragments and disjoint from the retained ledger, so this asserts
    // false (identity) and the test fails.
    #[tokio::test]
    async fn dropped_unknown_transition_denies_identity_to_live_segment() {
        let mut dataset = fixture().await;
        let (mut transition, destinations) = prepare(&dataset).await;
        transition.mapping = None;
        let mut raw = transition.encode_to_vec();
        raw.extend(field(17, b"future mapping"));
        // Destinations become the live fragments (ids 10, 11) after install.
        let live_destinations: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
        let fri = install(&mut dataset, field(2, &raw), destinations, false).await;
        let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        assert!(mapping.ledger.has_unsupported_transitions());
        assert!(mapping.ledger.transitions().is_empty());
        // The bitmap IS a subset of live fragments and disjoint from the empty
        // retained ledger: identity would be granted but for the guard.
        assert!(live_destinations.is_subset(mapping.live_fragments.as_ref()));
        assert!(
            live_destinations
                .iter()
                .all(|f| !mapping.ledger.contains_fragment(f))
        );
        assert!(
            mapping.may_need_translation(Some(&live_destinations)),
            "a dropped unknown transition must deny identity to every segment"
        );
    }

    // MemWAL and other system indices carry `fragment_bitmap: None` by design.
    // The coverage rewrite must pass every system index through untouched, not
    // just FRI by name: otherwise MemWAL falls into the coverage groups,
    // `may_need_translation(None)` drops it, and every `load_index_by_name`
    // caller sees an initialized dataset as uninitialized. A non-system user
    // index with no coverage must still be dropped, proving the gate is
    // system-vs-user, not "None passes through".
    #[tokio::test]
    async fn tagged_history_keeps_mem_wal_system_index_visible() {
        use lance_table::system_index::mem_wal::{MEM_WAL_INDEX_NAME, new_mem_wal_index_meta};
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;

        let mem_wal = new_mem_wal_index_meta(dataset.manifest.version, Default::default()).unwrap();
        let mut orphan_user_index = mem_wal.clone();
        orphan_user_index.name = "user_index_without_coverage".into();
        orphan_user_index.fragment_bitmap = None;

        let indices = vec![fri.clone(), mem_wal.clone(), orphan_user_index.clone()];
        let derived = load_indices(&dataset, &fri, &indices).await.unwrap();
        assert!(
            derived.unverifiable.is_empty(),
            "every marker is readable in this fixture"
        );
        assert!(derived.empty_segments.is_empty());
        let listing = derived.indices;

        assert!(
            listing.iter().any(|i| i.name == MEM_WAL_INDEX_NAME),
            "tagged FRI must not hide the MemWAL system index"
        );
        assert!(listing.iter().any(|i| i.name == FRAG_REUSE_INDEX_NAME));
        assert!(
            !listing
                .iter()
                .any(|i| i.name == "user_index_without_coverage"),
            "a non-system index with no coverage must still be dropped"
        );
    }

    // The coverage-rewritten listing is cached per snapshot identity, so a second
    // load_indices at the same snapshot returns the identical Arc instead of
    // re-running segment_coverage and the per-index bitmap rewrites.
    #[tokio::test]
    async fn derived_listing_is_cached_per_snapshot() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        install(&mut dataset, content, destinations, false).await;

        let first = dataset.load_indices().await.unwrap();
        let second = dataset.load_indices().await.unwrap();
        assert!(
            Arc::ptr_eq(&first, &second),
            "derived listing must be served from cache on the second call"
        );
    }

    // Bookkeeping lookups read the FRI entry off the raw manifest listing, so
    // they never drive the coverage rewrite. `frag_reuse_index_uuid` returns the
    // installed FRI uuid without opening the mapping.
    #[tokio::test]
    async fn frag_reuse_index_uuid_uses_bookkeeping_path() {
        let mut dataset = fixture().await;
        let (transition, destinations) = prepare(&dataset).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        assert_eq!(dataset.frag_reuse_index_uuid().await, Some(fri.uuid));
    }

    // Boundary: a metadata-only bookkeeping lookup must not parse the mapping, so
    // it survives a corrupt ledger; but a caller that actually uses the mapping
    // (the query reader) still surfaces the corruption rather than swallowing it.
    #[tokio::test]
    async fn corrupt_ledger_spares_bookkeeping_but_not_the_reader() {
        let mut dataset = fixture().await;
        let (_transition, destinations) = prepare(&dataset).await;
        // Undecodable ledger bytes: the raw listing still names the FRI, but the
        // query reader cannot decode the transitions.
        let content = field(2, b"not a valid transition stream");
        let fri = install(&mut dataset, content, destinations, false).await;

        // Bookkeeping path (raw manifest listing) still resolves the uuid.
        assert_eq!(dataset.frag_reuse_index_uuid().await, Some(fri.uuid));

        // Query path decodes the ledger and must report the corruption.
        assert!(FragmentReuseIndex::open(&dataset, &fri).await.is_err());
    }

    #[tokio::test]
    async fn unrelated_fm_index_loads_with_tagged_history() {
        let batch = arrow_array::record_batch!(("text", Utf8, ["alpha", "beta"])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Fm,
                Some("text_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let transition = Transition {
            sources: vec![FragmentDigest {
                id: 900,
                physical_rows: 1,
                num_deleted_rows: 0,
            }],
            destinations: vec![FragmentDigest {
                id: 901,
                physical_rows: 1,
                num_deleted_rows: 0,
            }],
            mapping: Some(transition::Mapping::StablePartition(StablePartition {
                map_id: Uuid::new_v4().to_string(),
                map_size_bytes: 100,
                base_id: None,
            })),
        };
        let fragments = dataset.manifest.fragments.as_ref().clone();
        let fri = install(
            &mut dataset,
            InlineContent {
                legacy_versions: vec![],
                transitions: vec![transition],
            }
            .encode_to_vec(),
            fragments,
            false,
        )
        .await;
        let index = dataset
            .load_index_by_name("text_idx")
            .await
            .unwrap()
            .unwrap();
        crate::index::scalar::open_scalar_index(
            &dataset,
            "text",
            &index,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert_eq!(
            dataset
                .count_rows(Some("contains(text, 'alpha')".into()))
                .await
                .unwrap(),
            1
        );
        let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();

        let current = u64::from(RowAddress::new_from_parts(0, 0));
        assert_eq!(
            mapping
                .remap_row_ids(&[current, u64::from(RowAddress::new_from_parts(999, 0))])
                .await
                .unwrap(),
            vec![Some(current), None]
        );
        let error = dataset
            .index_statistics(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
    }

    // A,B -> C,D -> E,F. Each destination contains one row. Coverage is
    // conservative for each mapping and requires both source fragments.
    async fn chain_reader() -> FragmentReuseIndex {
        let ledger = ordered_ledger(&[
            (&[(0, 1), (1, 1)], &[(2, 1), (3, 1)], &[(0, 0), (1, 0)]),
            (&[(2, 1), (3, 1)], &[(4, 1), (5, 1)], &[(2, 0), (3, 0)]),
        ]);
        FragmentReuseIndex {
            ledger: Arc::new(ledger),
            live_fragments: Arc::new(RoaringBitmap::from_iter([4, 5])),
            // Coverage must never load mapping payloads.
            readers: vec![],
        }
    }

    #[rstest::rstest]
    #[case::nearest_coverage(vec![vec![0], vec![1], vec![2, 3]], vec![vec![], vec![], vec![4, 5]])]
    #[case::mixed_depths(vec![vec![0], vec![1], vec![2]], vec![vec![4, 5], vec![4, 5], vec![4, 5]])]
    #[case::independent_destination(vec![vec![0], vec![4]], vec![vec![], vec![4]])]
    #[case::direct_and_derived(vec![vec![0], vec![1], vec![4]], vec![vec![5], vec![5], vec![4]])]
    #[tokio::test]
    async fn coverage_resolves_each_destination_independently(
        #[case] provenance: Vec<Vec<u32>>,
        #[case] expected: Vec<Vec<u32>>,
    ) {
        let reader = chain_reader().await;
        let bitmaps = |values: Vec<Vec<u32>>| {
            values
                .into_iter()
                .map(RoaringBitmap::from_iter)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            reader.segment_coverage(&bitmaps(provenance)),
            bitmaps(expected)
        );
    }

    /// Live {4, 5}; the history names 0 to 5. Fragment 9 is neither: it was
    /// deleted outright and is left out.
    #[tokio::test]
    async fn an_off_history_deleted_fragment_is_not_traceable() {
        let reader = chain_reader().await;
        assert_eq!(
            reader.traceable_fragments(&RoaringBitmap::from_iter([0, 4, 9])),
            RoaringBitmap::from_iter([0, 4])
        );
        assert!(
            reader
                .traceable_fragments(&RoaringBitmap::from_iter([9]))
                .is_empty()
        );
    }

    /// [`chain_reader`]'s history with {0, 1} -> {2, 3} recorded as a legacy
    /// version and lifted, then the tagged {2, 3} -> {4, 5}; live {4, 5}. The
    /// retired sources of the lifted record are traceable like any other;
    /// fragment 9 is not.
    #[tokio::test]
    async fn a_retired_source_of_a_lifted_record_is_traceable() {
        let digest = |id: u32| FragmentDigest {
            id: u64::from(id),
            physical_rows: 1,
            num_deleted_rows: 0,
        };
        let changed_row_addrs = |sources: &[u32]| {
            let mut bytes = Vec::new();
            roaring::RoaringTreemap::from_iter(
                sources
                    .iter()
                    .map(|&source| u64::from(RowAddress::new_from_parts(source, 0))),
            )
            .serialize_into(&mut bytes)
            .unwrap();
            bytes
        };
        let details = prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(
                1,
                &InlineContent {
                    legacy_versions: vec![pb::fragment_reuse_index_details::Version {
                        dataset_version: 1,
                        groups: vec![pb::fragment_reuse_index_details::Group {
                            changed_row_addrs: changed_row_addrs(&[0, 1]),
                            old_fragments: vec![digest(0), digest(1)],
                            new_fragments: vec![digest(2), digest(3)],
                        }],
                    }],
                    transitions: vec![Transition {
                        sources: vec![digest(2), digest(3)],
                        destinations: vec![digest(4), digest(5)],
                        mapping: Some(transition::Mapping::OrderedCompaction(
                            pb::fragment_reuse_index_details::OrderedCompaction {
                                changed_row_addrs: changed_row_addrs(&[2, 3]),
                            },
                        )),
                    }],
                }
                .encode_to_vec(),
            ),
        };
        let ledger = FragReuseLedger::decode(1, &details, |_| async { panic!("inline history") })
            .await
            .unwrap();
        assert!(!ledger.has_unsupported_transitions());
        let reader = FragmentReuseIndex {
            ledger: Arc::new(ledger),
            live_fragments: Arc::new(RoaringBitmap::from_iter([4, 5])),
            readers: vec![],
        };
        assert_eq!(
            reader.traceable_fragments(&RoaringBitmap::from_iter([0, 1, 4, 9])),
            RoaringBitmap::from_iter([0, 1, 4])
        );
        // Lifted legacy v0 ({0, 1} -> {2, 3}) composed with tagged ({2, 3} -> {4, 5}).
        let provenance = [
            RoaringBitmap::from_iter([0]),
            RoaringBitmap::from_iter([1]),
            RoaringBitmap::from_iter([4]),
        ];
        let plans = segment_plans_for_ledger(&reader.ledger, &reader.live_fragments, &provenance);
        assert_eq!(plans, reader.segment_plans(&provenance));
        assert_eq!(plans[0].coverage, RoaringBitmap::from_iter([5]));
        assert_eq!(plans[1].coverage, RoaringBitmap::from_iter([5]));
        assert_eq!(plans[2].coverage, RoaringBitmap::from_iter([4]));
        assert_eq!(plans[0].path, vec![0, 1]);
        assert_eq!(plans[1].path, vec![0, 1]);
        assert!(plans[2].path.is_empty());
    }

    type OwnedCompactionStep = (Vec<(u32, u64)>, Vec<(u32, u64)>, Vec<(u32, u32)>);

    #[rstest::rstest]
    #[case::intermediate_takeover_and_overlapping_direct(
        vec![
            (vec![(1, 1)], vec![(10, 1)], vec![(1, 0)]),
            (vec![(10, 1), (2, 1)], vec![(20, 2)], vec![(10, 0), (2, 0)]),
        ],
        vec![20],
        vec![vec![1], vec![10], vec![10], vec![2]],
        vec![vec![], vec![20], vec![20], vec![20]],
        vec![vec![2, 10], vec![1, 2], vec![1, 2], vec![1, 10]],
        vec![vec![], vec![1], vec![1], vec![1]],
    )]
    #[case::incomplete_source_rejects_transition(
        vec![
            (vec![(1, 1)], vec![(10, 1)], vec![(1, 0)]),
            (vec![(10, 1), (2, 1)], vec![(20, 2)], vec![(10, 0), (2, 0)]),
        ],
        vec![20],
        vec![vec![1], vec![10], vec![10]],
        vec![vec![], vec![], vec![]],
        vec![vec![10], vec![1], vec![1]],
        vec![vec![], vec![], vec![]],
    )]
    #[case::multi_hop_direct_destination_and_empty_segment(
        vec![
            (vec![(0, 1), (1, 1)], vec![(2, 1), (3, 1)], vec![(0, 0), (1, 0)]),
            (vec![(2, 1), (3, 1)], vec![(4, 1), (5, 1)], vec![(2, 0), (3, 0)]),
        ],
        vec![4, 5],
        vec![vec![0], vec![1], vec![4], vec![]],
        vec![vec![5], vec![5], vec![4], vec![]],
        vec![vec![1, 4], vec![0, 4], vec![0, 1], vec![0, 1, 4]],
        vec![vec![0, 1], vec![0, 1], vec![], vec![]],
    )]
    #[case::empty_live_fragments_preserves_exclusions(
        vec![(vec![(0, 1), (1, 1)], vec![(2, 1), (3, 1)], vec![(0, 0), (1, 0)])],
        vec![],
        vec![vec![0], vec![1]],
        vec![vec![], vec![]],
        vec![vec![1], vec![0]],
        vec![vec![], vec![]],
    )]
    #[case::empty_provenance(
        vec![(vec![(0, 1), (1, 1)], vec![(2, 1), (3, 1)], vec![(0, 0), (1, 0)])],
        vec![2, 3],
        vec![],
        vec![],
        vec![],
        vec![],
    )]
    #[case::off_history_live_and_partial_chain(
        vec![
            (vec![(0, 1), (1, 1)], vec![(2, 1), (3, 1)], vec![(0, 0), (1, 0)]),
            (vec![(2, 1), (3, 1)], vec![(4, 1), (5, 1)], vec![(2, 0), (3, 0)]),
        ],
        vec![4, 5, 99],
        vec![vec![0], vec![2, 99]],
        vec![vec![], vec![99]],
        vec![vec![2, 99], vec![0]],
        vec![vec![], vec![]],
    )]
    fn segment_plans_for_ledger_matches_independent_expectations(
        #[case] steps: Vec<OwnedCompactionStep>,
        #[case] live: Vec<u32>,
        #[case] provenance: Vec<Vec<u32>>,
        #[case] expected_coverage: Vec<Vec<u32>>,
        #[case] expected_excluded: Vec<Vec<u32>>,
        #[case] expected_path: Vec<Vec<usize>>,
    ) {
        let step_slices: Vec<CompactionStep<'_>> = steps
            .iter()
            .map(|(s, d, k)| (s.as_slice(), d.as_slice(), k.as_slice()))
            .collect();
        let ledger = Arc::new(ordered_ledger(&step_slices));
        let live_fragments = Arc::new(RoaringBitmap::from_iter(live));
        let provenance: Vec<RoaringBitmap> = provenance
            .into_iter()
            .map(RoaringBitmap::from_iter)
            .collect();

        let expected: Vec<SegmentPlanParts> = expected_coverage
            .into_iter()
            .zip(expected_excluded)
            .zip(expected_path)
            .map(|((coverage, excluded), path)| SegmentPlanParts {
                coverage: RoaringBitmap::from_iter(coverage),
                excluded: RoaringBitmap::from_iter(excluded),
                path,
            })
            .collect();

        let actual = segment_plans_for_ledger(&ledger, &live_fragments, &provenance);
        assert_eq!(actual, expected);

        let reader = FragmentReuseIndex {
            ledger,
            live_fragments,
            readers: vec![],
        };
        assert_eq!(actual, reader.segment_plans(&provenance));
        assert_eq!(
            actual
                .iter()
                .map(|plan| plan.coverage.clone())
                .collect::<Vec<_>>(),
            reader.segment_coverage(&provenance)
        );
    }

    #[tokio::test]
    async fn segment_plans_excludes_the_sibling_direct_union() {
        let reader = chain_reader().await;
        // Segments X, Y, Z with mixed direct and derived coverage.
        let provenance = vec![
            RoaringBitmap::from_iter([0]),
            RoaringBitmap::from_iter([1]),
            RoaringBitmap::from_iter([4]),
        ];
        let plans = reader.segment_plans(&provenance);
        // The thin wrapper and the combined pass agree on coverage.
        assert_eq!(
            reader.segment_coverage(&provenance),
            plans
                .iter()
                .map(|plan| plan.coverage.clone())
                .collect::<Vec<_>>()
        );
        // Exclusions equal the old sibling-union formula: everything any group
        // member covers directly, minus the segment's own provenance.
        let group: RoaringBitmap = provenance.iter().flatten().collect();
        for (plan, own) in plans.iter().zip(&provenance) {
            assert_eq!(plan.excluded, &group - own);
        }
        assert_eq!(plans[0].excluded, RoaringBitmap::from_iter([1, 4]));
        assert_eq!(plans[1].excluded, RoaringBitmap::from_iter([0, 4]));
        assert_eq!(plans[2].excluded, RoaringBitmap::from_iter([0, 1]));
        // X and Y reach F5 through both transitions; Z covers F4 directly and
        // passes through none.
        assert_eq!(plans[0].path, vec![0, 1]);
        assert_eq!(plans[1].path, vec![0, 1]);
        assert!(plans[2].path.is_empty());

        // The translation identity follows exactly the inputs of the
        // translated output: coverage, the exclusions on the path's
        // destinations, and the path itself.
        let fingerprint = |plan: &SegmentPlanParts| {
            reader.translation_fingerprint(&plan.coverage, &plan.excluded, &plan.path)
        };
        let base = fingerprint(&plans[0]);
        assert_eq!(base, fingerprint(&plans[0]), "deterministic");
        // X and Y share coverage, path and on-path exclusions ({4}), so they
        // share an identity; their own content is told apart by the index
        // UUID namespace layered on top.
        assert_eq!(base, fingerprint(&plans[1]));
        assert_ne!(base, fingerprint(&plans[2]), "a direct segment differs");
        assert_ne!(
            base,
            reader.translation_fingerprint(
                &RoaringBitmap::new(),
                &plans[0].excluded,
                &plans[0].path
            ),
            "coverage is part of the identity"
        );
        assert_ne!(
            base,
            reader.translation_fingerprint(
                &plans[0].coverage,
                &plans[0].excluded,
                &plans[0].path[..1]
            ),
            "a transition dropped from the path changes the identity"
        );
        // Exclusions outside the path's destinations {2, 3, 4, 5} are inert:
        // sibling churn elsewhere in the group cannot change X's output.
        let mut off_path = plans[0].excluded.clone();
        off_path.insert(99);
        assert_eq!(
            base,
            reader.translation_fingerprint(&plans[0].coverage, &off_path, &plans[0].path),
            "an exclusion off the path leaves the identity unchanged"
        );
        let mut on_path = plans[0].excluded.clone();
        on_path.insert(5);
        assert_ne!(
            base,
            reader.translation_fingerprint(&plans[0].coverage, &on_path, &plans[0].path),
            "an exclusion on a path destination changes the identity"
        );
    }

    #[rstest::rstest]
    #[case::complete(false)]
    #[case::unknown_middle_mapping(true)]
    #[tokio::test]
    async fn mixed_chain_keeps_independent_direct_coverage(#[case] unknown_middle: bool) {
        let digest = |id| FragmentDigest {
            id,
            physical_rows: 2,
            num_deleted_rows: 0,
        };
        let ordered = |source, destination| {
            let bitmap = roaring::RoaringTreemap::from_iter([
                u64::from(RowAddress::new_from_parts(source, 0)),
                u64::from(RowAddress::new_from_parts(source, 1)),
            ]);
            let mut changed_row_addrs = Vec::new();
            bitmap.serialize_into(&mut changed_row_addrs).unwrap();
            Transition {
                sources: vec![digest(u64::from(source))],
                destinations: vec![digest(destination)],
                mapping: Some(transition::Mapping::OrderedCompaction(
                    pb::fragment_reuse_index_details::OrderedCompaction { changed_row_addrs },
                )),
            }
        };
        let mut content = Vec::new();
        for mut transition in [ordered(2, 3), ordered(0, 1), ordered(1, 2)] {
            let is_unknown = unknown_middle && transition.sources[0].id == 1;
            if is_unknown {
                transition.mapping = None;
            }
            let mut raw = transition.encode_to_vec();
            if is_unknown {
                raw.extend(field(17, b"future mapping"));
            }
            content.extend(field(2, &raw));
        }
        let details = prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(1, &content),
        };
        let ledger = FragReuseLedger::decode(1, &details, |_| async { panic!("inline content") })
            .await
            .unwrap();
        let mapping = Arc::new(FragmentReuseIndex {
            live_fragments: Arc::new(RoaringBitmap::from_iter([3, 9])),
            readers: ledger
                .transitions()
                .iter()
                .map(|t| {
                    let Mapping::OrderedCompaction(remap) = t.mapping() else {
                        unreachable!()
                    };
                    CachedMapping::uncached(Arc::new(OrderedCompactionMapping::new(remap.clone())))
                })
                .collect(),
            ledger: Arc::new(ledger),
        });
        let inputs = [0, 1, 2, 3, 9].map(|f| u64::from(RowAddress::new_from_parts(f, 1)));
        assert_eq!(
            mapping
                .remap_row_ids_excluding(&inputs, &RoaringBitmap::from_iter([2]), None)
                .await
                .unwrap(),
            vec![
                None,
                None,
                Some(u64::from(RowAddress::new_from_parts(3, 1))),
                Some(inputs[3]),
                Some(inputs[4])
            ],
        );
        assert_eq!(
            mapping.remap_row_ids(&inputs).await.unwrap(),
            vec![
                (!unknown_middle).then_some(u64::from(RowAddress::new_from_parts(3, 1))),
                (!unknown_middle).then_some(u64::from(RowAddress::new_from_parts(3, 1))),
                Some(u64::from(RowAddress::new_from_parts(3, 1))),
                Some(inputs[3]),
                Some(inputs[4])
            ]
        );
        assert_eq!(
            mapping
                .segment_coverage(&[RoaringBitmap::from_iter([0]), RoaringBitmap::from_iter([2])])
                .into_iter()
                .map(|coverage| coverage & mapping.live_fragments.as_ref())
                .collect::<Vec<_>>(),
            vec![RoaringBitmap::new(), RoaringBitmap::from_iter([3])]
        );
    }

    #[tokio::test]
    async fn ownership_is_part_of_the_translation_identity() {
        let reader = chain_reader().await;
        let provenance = vec![
            RoaringBitmap::from_iter([0]),
            RoaringBitmap::from_iter([1]),
            RoaringBitmap::from_iter([4]),
        ];
        let plans = reader.segment_plans(&provenance);
        let ownership: Vec<_> = provenance
            .iter()
            .map(|stored| reader.segment_ownership(stored))
            .collect();
        // F0 and F1 are rewritten into F2 and F3, then into F4 and F5; F4 is
        // never rewritten.
        for ownership in &ownership[..2] {
            assert_eq!(
                ownership.descendants,
                RoaringBitmap::from_iter([2, 3, 4, 5])
            );
        }
        assert!(ownership[2].descendants.is_empty());

        let fingerprint = |plan: &SegmentPlanParts,
                           excluded: &RoaringBitmap,
                           ownership: Option<&SegmentOwnership>| {
            reader.translation_fingerprint_with_ownership(
                &plan.coverage,
                excluded,
                ownership,
                &plan.path,
            )
        };
        let x = &plans[0];
        let base = fingerprint(x, &x.excluded, Some(&ownership[0]));
        assert_eq!(base, fingerprint(x, &x.excluded, Some(&ownership[0])));
        assert_eq!(
            fingerprint(x, &x.excluded, None),
            reader.translation_fingerprint(&x.coverage, &x.excluded, &x.path),
            "the public identity is the one without ownership"
        );
        assert_ne!(
            base,
            fingerprint(x, &x.excluded, None),
            "admitting every resolved row differs from owning"
        );
        assert_ne!(
            base,
            fingerprint(x, &x.excluded, Some(&ownership[1])),
            "a different stored bitmap changes the identity"
        );
        assert_ne!(
            base,
            fingerprint(
                x,
                &x.excluded,
                Some(&reader.segment_ownership(&RoaringBitmap::from_iter([0, 99])))
            ),
            "a wider stored bitmap changes the identity"
        );
        // F1 is an ancestor of X's coverage: excluding it at the start
        // matters only under ownership.
        let mut on_source = x.excluded.clone();
        on_source.remove(1);
        assert_ne!(base, fingerprint(x, &on_source, Some(&ownership[0])));
        assert_eq!(
            fingerprint(x, &x.excluded, None),
            fingerprint(x, &on_source, None)
        );
        let mut off_path = x.excluded.clone();
        off_path.insert(99);
        assert_eq!(
            base,
            fingerprint(x, &off_path, Some(&ownership[0])),
            "an exclusion that cannot reach the coverage leaves the identity unchanged"
        );
    }

    /// `(sources, destinations, kept)` of one ordered-compaction transition.
    type CompactionStep<'a> = (&'a [(u32, u64)], &'a [(u32, u64)], &'a [(u32, u32)]);

    /// An inline ordered-compaction ledger decoded without I/O. Each transition
    /// is `(sources, destinations, kept)`: fragments as `(id, physical_rows)`
    /// and the surviving source rows as `(fragment, offset)`; a source row not
    /// kept was deleted.
    fn ordered_ledger(transitions: &[CompactionStep<'_>]) -> FragReuseLedger {
        let transitions = transitions
            .iter()
            .map(|&(sources, destinations, kept)| {
                let mut changed_row_addrs = Vec::new();
                roaring::RoaringTreemap::from_iter(kept.iter().map(|&(fragment, offset)| {
                    u64::from(RowAddress::new_from_parts(fragment, offset))
                }))
                .serialize_into(&mut changed_row_addrs)
                .unwrap();
                let source = |&(id, physical_rows): &(u32, u64)| FragmentDigest {
                    id: u64::from(id),
                    physical_rows,
                    num_deleted_rows: physical_rows
                        - kept.iter().filter(|(fragment, _)| *fragment == id).count() as u64,
                };
                let destination = |&(id, physical_rows): &(u32, u64)| FragmentDigest {
                    id: u64::from(id),
                    physical_rows,
                    num_deleted_rows: 0,
                };
                Transition {
                    sources: sources.iter().map(source).collect(),
                    destinations: destinations.iter().map(destination).collect(),
                    mapping: Some(transition::Mapping::OrderedCompaction(
                        pb::fragment_reuse_index_details::OrderedCompaction { changed_row_addrs },
                    )),
                }
            })
            .collect();
        let details = prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(
                1,
                &InlineContent {
                    legacy_versions: vec![],
                    transitions,
                }
                .encode_to_vec(),
            ),
        };
        FragReuseLedger::decode_inline(1, &details)
            .unwrap()
            .expect("inline history")
    }

    /// An inline ordered-compaction history with loaded mapping readers.
    async fn ordered_reader(
        transitions: &[CompactionStep<'_>],
        live: &[u32],
    ) -> Arc<FragmentReuseIndex> {
        let ledger = ordered_ledger(transitions);
        Arc::new(FragmentReuseIndex {
            live_fragments: Arc::new(live.iter().copied().collect()),
            readers: ledger
                .transitions()
                .iter()
                .map(|t| {
                    let Mapping::OrderedCompaction(remap) = t.mapping() else {
                        unreachable!()
                    };
                    CachedMapping::uncached(Arc::new(OrderedCompactionMapping::new(remap.clone())))
                })
                .collect(),
            ledger: Arc::new(ledger),
        })
    }

    fn addr(fragment: u32, offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(fragment, offset))
    }

    #[tokio::test]
    async fn replay_traces_survivors_to_the_nearest_indexed_source() {
        // F10 holds A0 A1 B0 B1. Deleting A1 before the next rewrite means
        // F20's second row came from B, not from F10's second physical offset.
        let mapping = ordered_reader(
            &[
                (
                    &[(0, 2), (1, 2)],
                    &[(10, 4)],
                    &[(0, 0), (0, 1), (1, 0), (1, 1)],
                ),
                (&[(10, 4)], &[(20, 3)], &[(10, 0), (10, 2), (10, 3)]),
            ],
            &[20],
        )
        .await;
        let offsets = RoaringBitmap::from_iter([0, 1, 2]);
        for (selected, siblings, expected) in [
            (vec![0], vec![1], vec![0]),
            (vec![1], vec![0], vec![1, 2]),
            (vec![10], vec![0, 1], vec![0, 1, 2]),
            (vec![0, 1], vec![10], vec![]),
        ] {
            assert_eq!(
                mapping
                    .selected_source_offsets(
                        20,
                        &offsets,
                        &RoaringBitmap::from_iter(selected),
                        &RoaringBitmap::from_iter(siblings),
                    )
                    .await
                    .unwrap(),
                RoaringBitmap::from_iter(expected)
            );
        }
        // An overlapping legacy claim on F1 is ambiguous only for rows that
        // actually came from F1. Do not reject a proven F0 row beside them.
        let selected = RoaringBitmap::from_iter([0, 1]);
        let siblings = RoaringBitmap::from_iter([1]);
        let first = RoaringBitmap::from_iter([0]);
        assert_eq!(
            mapping
                .selected_source_offsets(20, &first, &selected, &siblings)
                .await
                .unwrap(),
            first
        );
        let error = mapping
            .selected_source_offsets(20, &offsets, &selected, &siblings)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("both claim direct coverage"));
    }

    /// Translate `inputs` as committed segment `segment` of the group
    /// `provenance`, before the final coverage filter.
    async fn translate_as(
        mapping: &Arc<FragmentReuseIndex>,
        provenance: &[RoaringBitmap],
        segment: usize,
        inputs: &[u64],
    ) -> Vec<Option<u64>> {
        let plan = &mapping.segment_plans(provenance)[segment];
        let ownership = mapping.segment_ownership(&provenance[segment]);
        mapping
            .remap_row_ids_excluding(inputs, &plan.excluded, Some(&ownership))
            .await
            .unwrap()
    }

    /// `translate_as` without ownership: the admission before it existed.
    async fn translate_unowned(
        mapping: &Arc<FragmentReuseIndex>,
        provenance: &[RoaringBitmap],
        segment: usize,
        inputs: &[u64],
    ) -> Vec<Option<u64>> {
        let plan = &mapping.segment_plans(provenance)[segment];
        mapping
            .remap_row_ids_excluding(inputs, &plan.excluded, None)
            .await
            .unwrap()
    }

    // {0,1} -> 25 and {10,11} -> 24; F0 holds two rows, the second deleted.
    async fn merge_reader() -> Arc<FragmentReuseIndex> {
        ordered_reader(
            &[
                (&[(0, 2), (1, 1)], &[(25, 2)], &[(0, 0), (1, 0)]),
                (&[(10, 1), (11, 1)], &[(24, 2)], &[(10, 0), (11, 0)]),
            ],
            &[24, 25],
        )
        .await
    }

    /// `returns_fragment_unchanged` lets a caller skip translation for a
    /// fragment. If the translation rule changes, this test must fail unless
    /// that permission changes with it.
    #[tokio::test]
    async fn query_remapper_returns_permitted_fragment_unchanged() {
        use crate::index::frag_reuse_remapping::QueryRowIdRemapper;
        use lance_index::scalar::BatchRowIdRemapper;

        // {0, 1} -> {10, 11}, retained.
        let mapping = ordered_reader(
            &[(&[(0, 1), (1, 1)], &[(10, 1), (11, 1)], &[(0, 0), (1, 0)])],
            &[10, 11],
        )
        .await;
        let remapper = |coverage: &[u32], ownership: Option<SegmentOwnership>, keeps: bool| {
            QueryRowIdRemapper::new(
                mapping.clone(),
                RoaringBitmap::from_iter(coverage.iter().copied()),
                RoaringBitmap::from_iter([11]),
                ownership,
                keeps,
            )
        };

        let permitted = remapper(&[10], None, true);
        assert!(permitted.returns_fragment_unchanged(10));
        let inputs = [addr(10, 0), addr(10, 1 << 16), addr(10, u32::MAX - 1)];
        let outputs = permitted.remap_row_ids(&inputs).await.unwrap();
        assert_eq!(
            outputs,
            inputs.iter().copied().map(Some).collect::<Vec<_>>()
        );

        assert!(!remapper(&[10], None, false).returns_fragment_unchanged(10));
        let ownership = mapping.segment_ownership(&RoaringBitmap::from_iter([10]));
        assert!(!remapper(&[10], Some(ownership), true).returns_fragment_unchanged(10));
        assert!(!remapper(&[0, 10], None, true).returns_fragment_unchanged(0));
        assert!(!remapper(&[10], None, true).returns_fragment_unchanged(11));
    }

    #[tokio::test]
    async fn a_withdrawn_start_joined_with_an_owned_fragment_is_dropped() {
        // A was built over {10, 11} and narrowed to {11} when F10 was
        // rewritten in place and re-indexed by B; {10, 11} -> 20 then joins
        // them.
        let mapping = ordered_reader(
            &[(&[(10, 1), (11, 1)], &[(20, 2)], &[(10, 0), (11, 0)])],
            &[20],
        )
        .await;
        let provenance = [
            RoaringBitmap::from_iter([11]),
            RoaringBitmap::from_iter([10]),
        ];
        let plans = mapping.segment_plans(&provenance);
        assert!(plans[0].coverage.contains(20));
        assert!(plans[1].coverage.contains(20));
        let a = translate_as(&mapping, &provenance, 0, &[addr(10, 0), addr(11, 0)]).await;
        let b = translate_as(&mapping, &provenance, 1, &[addr(10, 0)]).await;
        assert_eq!(a, vec![None, Some(addr(20, 1))]);
        assert_eq!(b, vec![Some(addr(20, 0))]);
        let mut served: Vec<_> = a.into_iter().chain(b).flatten().collect();
        served.sort_unstable();
        assert_eq!(
            served,
            vec![addr(20, 0), addr(20, 1)],
            "each row exactly once"
        );
        // Without ownership A's stale row lands beside B's.
        assert_eq!(
            translate_unowned(&mapping, &provenance, 0, &[addr(10, 0), addr(11, 0)]).await,
            vec![Some(addr(20, 0)), Some(addr(20, 1))]
        );
    }

    #[tokio::test]
    async fn projected_owner_with_source_sibling_keeps_its_rows() {
        // {0, 1} -> {10, 11}. A names the projected {10} while its file still
        // holds source addresses; B names {0, 1}.
        let mapping = ordered_reader(
            &[(&[(0, 1), (1, 1)], &[(10, 1), (11, 1)], &[(0, 0), (1, 0)])],
            &[10, 11],
        )
        .await;
        let provenance = [
            RoaringBitmap::from_iter([10]),
            RoaringBitmap::from_iter([0, 1]),
        ];
        let plans = mapping.segment_plans(&provenance);
        assert_eq!(plans[0].coverage, RoaringBitmap::from_iter([10]));
        assert_eq!(plans[1].coverage, RoaringBitmap::from_iter([11]));
        let inputs = [addr(0, 0), addr(1, 0)];
        let baseline = translate_unowned(&mapping, &provenance, 0, &inputs).await;
        assert_eq!(baseline[0], Some(addr(10, 0)));
        let current = translate_as(&mapping, &provenance, 0, &inputs).await;
        assert_eq!(
            current[0],
            Some(addr(10, 0)),
            "valid projected owner's row is lost"
        );
    }

    #[tokio::test]
    async fn translated_rows_need_ownership_on_their_path() {
        let mapping = merge_reader().await;
        // S owns {1, 10, 11}; the sibling owns {0}. Both cover F25.
        let provenance = [
            RoaringBitmap::from_iter([1, 10, 11]),
            RoaringBitmap::from_iter([0]),
        ];
        let inputs = [
            addr(0, 0),
            addr(1, 0),
            addr(10, 0),
            addr(11, 0),
            addr(25, 0),
        ];
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![
                None,
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
                Some(addr(25, 0)),
            ],
            "S's row in the sibling's F0 is dropped at its start; a row S stores at F25 \
             is admitted because F25 descends from S's stored bitmap, which keeps merged \
             segments written by earlier versions readable and does not prove the row \
             originated from S"
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 1, &inputs[..1]).await,
            vec![Some(addr(25, 0))]
        );
        // The unrestricted remap still follows every path.
        assert_eq!(
            mapping.remap_row_ids(&inputs).await.unwrap(),
            vec![
                Some(addr(25, 0)),
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
                Some(addr(25, 0)),
            ]
        );
    }

    #[tokio::test]
    async fn ownership_is_checked_across_a_chain() {
        // {0} -> 20, then {20, 1} -> 25. Y owns {0}; S owns {1}.
        let mapping = ordered_reader(
            &[
                (&[(0, 1)], &[(20, 1)], &[(0, 0)]),
                (&[(20, 1), (1, 1)], &[(25, 2)], &[(20, 0), (1, 0)]),
            ],
            &[25],
        )
        .await;
        let provenance = [RoaringBitmap::from_iter([1]), RoaringBitmap::from_iter([0])];
        let inputs = [addr(0, 0), addr(1, 0)];
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![None, Some(addr(25, 1))]
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 1, &inputs[..1]).await,
            vec![Some(addr(25, 0))]
        );
    }

    #[tokio::test]
    async fn projected_ownership_admits_rows_by_their_final_fragment() {
        let mapping = merge_reader().await;
        // Legacy projected metadata: the bitmap names the destinations while
        // the stored addresses are still the sources'.
        let provenance = [RoaringBitmap::from_iter([24, 25])];
        let inputs = [addr(0, 0), addr(1, 0), addr(10, 0), addr(11, 0)];
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![
                Some(addr(25, 0)),
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
            ]
        );
    }

    #[tokio::test]
    async fn split_destinations_admit_only_owned_landings() {
        // {0, 1} -> {2, 3}: F0's first two rows land in F2, its third in F3.
        let split: CompactionStep<'_> = (
            &[(0, 3), (1, 1)],
            &[(2, 2), (3, 2)],
            &[(0, 0), (0, 1), (0, 2), (1, 0)],
        );
        let provenance = [RoaringBitmap::from_iter([2]), RoaringBitmap::from_iter([3])];
        let inputs = [addr(0, 0), addr(0, 2)];
        let mapping = ordered_reader(&[split], &[2, 3]).await;
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![Some(addr(2, 0)), None]
        );
        // A further {2, 3} -> 25 keeps the verdict made at the split.
        let mapping = ordered_reader(
            &[
                split,
                (
                    &[(2, 2), (3, 2)],
                    &[(25, 4)],
                    &[(2, 0), (2, 1), (3, 0), (3, 1)],
                ),
            ],
            &[25],
        )
        .await;
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![Some(addr(25, 0)), None]
        );
        // Without the sibling in the group nothing is excluded; ownership
        // alone drops the path through F3.
        assert_eq!(
            translate_as(&mapping, &provenance[..1], 0, &inputs).await,
            vec![Some(addr(25, 0)), None]
        );
    }

    #[tokio::test]
    async fn ownership_never_restores_a_deleted_row() {
        let mapping = merge_reader().await;
        let provenance = [RoaringBitmap::from_iter([0, 99])];
        // F0's second row was deleted; F99 has no live path.
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &[addr(0, 1), addr(99, 0)]).await,
            vec![None, None]
        );
    }

    /// Layout written by merges of earlier versions: stored bitmap {0, 12},
    /// rows already at the live addresses {10, 11, 12} after 0 -> {10, 11}.
    const SPLIT_ZERO: CompactionStep<'static> = (&[(0, 2)], &[(10, 1), (11, 1)], &[(0, 0), (0, 1)]);
    const MERGE_TEN_ELEVEN: CompactionStep<'static> =
        (&[(10, 1), (11, 1)], &[(20, 2)], &[(10, 0), (11, 0)]);

    #[tokio::test]
    async fn merged_segments_admit_rows_at_descendants_of_their_bitmap() {
        let provenance = [RoaringBitmap::from_iter([0, 12])];
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        let mapping = ordered_reader(&[SPLIT_ZERO], &[10, 11, 12]).await;
        assert_eq!(
            mapping.segment_plans(&provenance)[0].coverage,
            RoaringBitmap::from_iter([10, 11, 12])
        );
        assert_eq!(
            mapping.segment_ownership(&provenance[0]).descendants,
            RoaringBitmap::from_iter([10, 11])
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            inputs.map(Some).to_vec()
        );
        // A later {10, 11} -> 20 keeps every row.
        let mapping = ordered_reader(&[SPLIT_ZERO, MERGE_TEN_ELEVEN], &[12, 20]).await;
        assert_eq!(
            mapping.segment_plans(&provenance)[0].coverage,
            RoaringBitmap::from_iter([12, 20])
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![Some(addr(20, 0)), Some(addr(20, 1)), Some(addr(12, 0))]
        );
    }

    #[tokio::test]
    async fn rows_already_merged_at_a_descendant_stay_admitted() {
        // Known limitation: in a layout written by a merge of an earlier version, the reader
        // cannot tell a withdrawn-origin entry at F24 from a legitimate one; recovery is a rebuild.
        let mapping = ordered_reader(
            &[
                (&[(2, 1), (3, 1)], &[(10, 1), (11, 1)], &[(2, 0), (3, 0)]),
                (&[(0, 1), (1, 1)], &[(24, 2)], &[(0, 0), (1, 0)]),
            ],
            &[10, 11, 24],
        )
        .await;
        let provenance = [RoaringBitmap::from_iter([0, 1, 10, 11])];
        let inputs = [addr(10, 0), addr(11, 0), addr(24, 0), addr(24, 1)];
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            inputs.map(Some).to_vec()
        );
    }

    #[tokio::test]
    async fn a_sibling_on_a_descendant_takes_the_start() {
        // D is built directly on F10, then {10, 11} -> 20.
        let mapping = ordered_reader(&[SPLIT_ZERO, MERGE_TEN_ELEVEN], &[12, 20]).await;
        let provenance = [
            RoaringBitmap::from_iter([0, 12]),
            RoaringBitmap::from_iter([10]),
        ];
        let plans = mapping.segment_plans(&provenance);
        assert_eq!(plans[0].coverage, RoaringBitmap::from_iter([12, 20]));
        assert_eq!(plans[1].coverage, RoaringBitmap::from_iter([20]));
        assert_eq!(
            mapping.segment_ownership(&provenance[0]).descendants,
            RoaringBitmap::from_iter([10, 11, 20])
        );
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![None, Some(addr(20, 1)), Some(addr(12, 0))]
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 1, &inputs[..1]).await,
            vec![Some(addr(20, 0))]
        );
    }

    #[tokio::test]
    async fn descendants_and_start_exclusion_follow_a_chain() {
        // ... then {20, 12} -> 30.
        let mapping = ordered_reader(
            &[
                SPLIT_ZERO,
                MERGE_TEN_ELEVEN,
                (
                    &[(20, 2), (12, 1)],
                    &[(30, 3)],
                    &[(20, 0), (20, 1), (12, 0)],
                ),
            ],
            &[30],
        )
        .await;
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        let alone = [RoaringBitmap::from_iter([0, 12])];
        assert_eq!(
            translate_as(&mapping, &alone, 0, &inputs).await,
            vec![Some(addr(30, 0)), Some(addr(30, 1)), Some(addr(30, 2))]
        );
        // D built directly on F11 before the two compactions.
        let provenance = [
            RoaringBitmap::from_iter([0, 12]),
            RoaringBitmap::from_iter([11]),
        ];
        assert!(mapping.segment_plans(&provenance)[0].coverage.contains(30));
        assert_eq!(
            translate_as(&mapping, &provenance, 0, &inputs).await,
            vec![Some(addr(30, 0)), None, Some(addr(30, 2))]
        );
        assert_eq!(
            translate_as(&mapping, &provenance, 1, &inputs[1..2]).await,
            vec![Some(addr(30, 1))]
        );
    }

    /// `(start, forward, reached)` of one walk.
    type Walk<'a> = (&'a [u32], bool, &'a [u32]);
    /// `(name, history, live fragments, walks)` of one ledger shape.
    type Shape<'a> = (&'a str, &'a [CompactionStep<'a>], &'a [u32], &'a [Walk<'a>]);

    #[tokio::test]
    async fn reachable_follows_every_transition_on_the_path() {
        let cases: [Shape<'_>; 4] = [
            (
                "chain",
                &[
                    (&[(0, 1)], &[(1, 1)], &[(0, 0)]),
                    (&[(1, 1)], &[(2, 1)], &[(1, 0)]),
                ],
                &[2],
                &[
                    (&[0], true, &[1, 2]),
                    (&[0, 1], true, &[1, 2]),
                    (&[2], true, &[]),
                    (&[2], false, &[0, 1]),
                    (&[0], false, &[]),
                ],
            ),
            (
                "split",
                &[(&[(0, 2)], &[(1, 1), (2, 1)], &[(0, 0), (0, 1)])],
                &[1, 2],
                &[
                    (&[0], true, &[1, 2]),
                    (&[1], false, &[0]),
                    (&[1, 2], false, &[0]),
                ],
            ),
            (
                "join",
                &[(&[(0, 1), (1, 1)], &[(2, 2)], &[(0, 0), (1, 0)])],
                &[2],
                &[
                    (&[0], true, &[2]),
                    (&[0, 1], true, &[2]),
                    (&[2], false, &[0, 1]),
                ],
            ),
            (
                "diamond",
                &[
                    (&[(0, 2)], &[(1, 1), (2, 1)], &[(0, 0), (0, 1)]),
                    (&[(1, 1), (2, 1)], &[(3, 2)], &[(1, 0), (2, 0)]),
                ],
                &[3],
                &[
                    (&[0], true, &[1, 2, 3]),
                    (&[1], true, &[3]),
                    (&[1, 2], true, &[3]),
                    (&[3], false, &[0, 1, 2]),
                    (&[1], false, &[0]),
                ],
            ),
        ];
        for (shape, steps, live, walks) in cases {
            let mapping = ordered_reader(steps, live).await;
            for &(start, forward, expected) in walks {
                assert_eq!(
                    mapping.reachable(&start.iter().copied().collect(), forward),
                    expected.iter().copied().collect::<RoaringBitmap>(),
                    "{shape}: from {start:?}, forward: {forward}"
                );
            }
        }
    }

    #[tokio::test]
    async fn reachable_expands_a_wide_transition_once() {
        const WIDTH: u32 = 2_000;
        let sources: Vec<(u32, u64)> = (0..WIDTH).map(|id| (id, 1)).collect();
        let destinations: Vec<(u32, u64)> = (WIDTH..2 * WIDTH).map(|id| (id, 1)).collect();
        let kept: Vec<(u32, u32)> = (0..WIDTH).map(|id| (id, 0)).collect();
        let mapping = ordered_reader(
            &[(sources.as_slice(), destinations.as_slice(), kept.as_slice())],
            &[],
        )
        .await;
        let source_ids: RoaringBitmap = (0..WIDTH).collect();
        let destination_ids: RoaringBitmap = (WIDTH..2 * WIDTH).collect();
        let bound = 2 * WIDTH as usize;
        for (start, forward, expected) in [
            (&source_ids, true, &destination_ids),
            (&destination_ids, false, &source_ids),
        ] {
            let (reached, visits) = mapping.reachable_with_visits(start, forward);
            assert_eq!(&reached, expected, "forward: {forward}");
            assert!(
                visits <= bound,
                "forward: {forward}: {visits} digest visits exceed {bound}"
            );
            assert_eq!(
                visits, WIDTH as usize,
                "forward: {forward}: the transition is expanded once"
            );
        }
    }

    #[tokio::test]
    async fn segments_owning_every_start_translate_as_before() {
        let mapping = merge_reader().await;
        let provenance = [
            RoaringBitmap::from_iter([0, 1]),
            RoaringBitmap::from_iter([10, 11]),
        ];
        for (segment, inputs) in [
            (0, vec![addr(0, 0), addr(0, 1), addr(1, 0)]),
            (1, vec![addr(10, 0), addr(11, 0)]),
        ] {
            assert_eq!(
                translate_as(&mapping, &provenance, segment, &inputs).await,
                translate_unowned(&mapping, &provenance, segment, &inputs).await
            );
        }
        assert_eq!(
            translate_as(
                &mapping,
                &provenance,
                0,
                &[addr(0, 0), addr(0, 1), addr(1, 0)]
            )
            .await,
            vec![Some(addr(25, 0)), None, Some(addr(25, 1))]
        );
    }

    #[tokio::test]
    async fn corrupt_counts_are_errors_instead_of_scan_fallback() {
        let mut dataset = fixture().await;
        let (mut transition, destinations) = prepare(&dataset).await;
        transition.destinations[0].physical_rows -= 1;
        transition.destinations[1].physical_rows += 1;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let fri = install(&mut dataset, content, destinations, false).await;
        let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
        let error = mapping
            .remap_row_ids(&[u64::from(RowAddress::new_from_parts(0, 0))])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(error.to_string().contains("row-map total differs"));
    }

    #[rstest::rstest]
    #[case::inline(false)]
    #[case::external(true)]
    #[tokio::test]
    async fn append_carries_future_fri_without_interpreting_it(#[case] external: bool) {
        let mut dataset = fixture().await;
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let mut transition = Transition {
            sources: vec![FragmentDigest {
                id: 900,
                physical_rows: 1,
                num_deleted_rows: 0,
            }],
            destinations: vec![FragmentDigest {
                id: 901,
                physical_rows: 1,
                num_deleted_rows: 0,
            }],
            mapping: None,
        }
        .encode_to_vec();
        transition.extend(field(17, b"opaque future mapping reference"));
        let content = field(2, &transition);
        let uuid = Uuid::new_v4();
        let details_path = dataset
            .indices_dir()
            .join(uuid.to_string())
            .join("details.binpb");
        let details = if external {
            let mut writer = dataset
                .table_state
                .storage
                .create(&details_path)
                .await
                .unwrap();
            writer.write_all(&content).await.unwrap();
            writer.shutdown().await.unwrap();
            field(
                2,
                &pb::ExternalFile {
                    path: "details.binpb".into(),
                    offset: 0,
                    size: content.len() as u64,
                }
                .encode_to_vec(),
            )
        } else {
            field(1, &content)
        };
        let fri = IndexMetadata {
            uuid,
            fields: vec![],
            covering_fields: vec![],
            name: FRAG_REUSE_INDEX_NAME.into(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(RoaringBitmap::from_iter([901])),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                value: details,
            })),
            index_version: 2,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        // Installed by writing the manifest directly: the commit chokepoint
        // (correctly) refuses a hand-built tagged entry, and no writer of this
        // version can produce an index_version-2 entry.
        let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        indices.push(fri.clone());
        {
            let manifest = Arc::make_mut(&mut dataset.manifest);
            manifest.reader_feature_flags |= flag;
            manifest.writer_feature_flags |= flag;
        }
        persist_fixture(&mut dataset, indices).await;
        let version = dataset.manifest.version;
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        assert_eq!(dataset.manifest.writer_feature_flags & flag, flag);
        let error = dataset
            .apply_commit(
                Transaction::new(
                    version,
                    Operation::Rewrite {
                        groups: vec![],
                        rewritten_indices: vec![],
                        frag_reuse_index: None,
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("Tagged FRI"));
        // Shallow clone would have to relocate references inside content it
        // cannot interpret; the version gate rejects it before any decode.
        let error = dataset
            .shallow_clone("memory://fri-shallow", version, None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("index_version 2"), "{error}");
        // Deep clone would have to enumerate row maps referenced by content
        // it cannot interpret; the same version gate rejects it too.
        let error = dataset
            .deep_clone("memory://fri-deep", version, None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("index_version 2"), "{error}");
        let error = crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().to_lowercase().contains("upgrade"));
        assert_eq!(dataset.manifest.version, version);

        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert_eq!(dataset.manifest.version, version + 1);
        assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
        assert_eq!(dataset.manifest.writer_feature_flags & flag, flag);

        let indices = lance_table::io::manifest::read_manifest_indexes(
            &dataset.table_state.storage,
            &dataset.table_state.manifest_location,
            &dataset.manifest,
        )
        .await
        .unwrap();
        assert_eq!(indices.iter().find(|index| index.uuid == uuid), Some(&fri));
        if external {
            let bytes = dataset
                .table_state
                .storage
                .open(&details_path)
                .await
                .unwrap()
                .get_range_u64(0..content.len() as u64)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), content);
        }
    }
    #[tokio::test]
    async fn v0_writer_metadata_is_never_tagged() {
        use lance_table::system_index::frag_reuse::FragReuseIndexDetails;
        use lance_table::system_index::frag_reuse::metadata::is_tagged;

        let dataset = fixture().await;
        let details = FragReuseIndexDetails { versions: vec![] };
        let meta = crate::index::frag_reuse::build_frag_reuse_index_metadata(
            &dataset,
            None,
            details,
            RoaringBitmap::new(),
        )
        .await
        .unwrap();
        assert_eq!(meta.index_version, 0);
        assert!(!is_tagged(&meta));

        // Carrying an existing v0 entry forward preserves version 0.
        let details = FragReuseIndexDetails { versions: vec![] };
        let carried = crate::index::frag_reuse::build_frag_reuse_index_metadata(
            &dataset,
            Some(&meta),
            details,
            RoaringBitmap::new(),
        )
        .await
        .unwrap();
        assert_eq!(carried.index_version, 0);
        assert!(!is_tagged(&carried));
    }

    #[tokio::test]
    async fn stable_partition_maintenance_isolates_foreground_and_reuses_local_row_map_cache() {
        use crate::dataset::ReadParams;
        use crate::dataset::builder::DatasetBuilder;
        use crate::index::append::vector_retention_tests::{ReadLog, ReadLogWrapper};
        use crate::index::frag_reuse::open_tagged_mapping_non_admitting;
        use crate::session::Session;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BYTES;
        use lance_io::storage::StorageParams;

        // Build a durable on-disk dataset (not memory://) and persist the
        // assembled StablePartition FRI manifest via `persist_fixture` so
        // reopening through a fresh logged storage backend reads the real files.
        let dir = TempStrDir::default();
        let uri = dir.as_str().to_string();
        let mut setup = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset(&uri, FragmentCount::from(2), FragmentRowCount::from(4))
            .await
            .unwrap();
        let (transition, destinations) = prepare(&setup).await;
        let fri = install(
            &mut setup,
            InlineContent {
                legacy_versions: vec![],
                transitions: vec![transition],
            }
            .encode_to_vec(),
            destinations,
            false,
        )
        .await;
        let indices = setup.load_indices().await.unwrap().as_ref().clone();
        persist_fixture(&mut setup, indices).await;
        drop(setup);

        let log = Arc::new(ReadLog::default());
        let cap = 4 * ROW_MAP_CACHE_CHUNK_BYTES;
        let session = Session::new(cap, 256 * 1024, Arc::default());
        let ds = DatasetBuilder::from_uri(&uri)
            .with_read_params(ReadParams {
                session: Some(Arc::new(session)),
                store_params: Some(StorageParams {
                    backend_wrappers: vec![Arc::new(ReadLogWrapper(log.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let probe_addr = u64::from(RowAddress::new_from_parts(0, 0));

        // 1. Cold foreground: non-admitting open + repeated post-opener remap_row_ids
        //    must admit ZERO entries to foreground caches AND reuse its strongly-retained
        //    local_row_map_cache (origin reads on mapping.lance == 0 on 2nd call).
        let idx_before = ds.index_cache.size().await;
        let meta_before = ds.table_state.metadata_cache.as_ref().size().await;
        let cold_maint = ds
            .without_foreground_cache_admission(Box::pin(open_tagged_mapping_non_admitting(
                &ds, &fri, None,
            )))
            .await
            .unwrap();
        assert_eq!(ds.index_cache.size().await, idx_before);
        assert_eq!(
            ds.table_state.metadata_cache.as_ref().size().await,
            meta_before
        );

        log.clear();
        let first_res = cold_maint.remap_row_ids(&[probe_addr]).await.unwrap();
        let (first_gets, _) = log.file_gets(MAPPING_FILE);
        assert!(
            first_gets >= 1,
            "first post-opener remap must read {MAPPING_FILE} from origin"
        );
        assert_eq!(ds.index_cache.size().await, idx_before);
        assert_eq!(
            ds.table_state.metadata_cache.as_ref().size().await,
            meta_before
        );

        log.clear();
        let second_res = cold_maint.remap_row_ids(&[probe_addr]).await.unwrap();
        let (second_gets, _) = log.file_gets(MAPPING_FILE);
        assert_eq!(second_res, first_res);
        assert_eq!(
            second_gets, 0,
            "repeated post-opener remap must hit strongly-retained local_row_map_cache (origin_reads == 0 on repeat)"
        );
        assert_eq!(ds.index_cache.size().await, idx_before);
        assert_eq!(
            ds.table_state.metadata_cache.as_ref().size().await,
            meta_before
        );
        drop(cold_maint);

        // 2. Warm foreground: open foreground CachedMapping + warm its label chunk,
        //    then verify maintenance does NOT reuse the foreground CachedMapping and
        //    adds zero foreground cache entries.
        let fg = FragmentReuseIndex::open(&ds, &fri).await.unwrap();
        let fg_res = fg.remap_row_ids(&[probe_addr]).await.unwrap();
        assert_eq!(fg_res, first_res);
        let idx_warm = ds.index_cache.size().await;
        let meta_warm = ds.table_state.metadata_cache.as_ref().size().await;
        assert!(
            idx_warm > idx_before,
            "foreground open must populate index_cache"
        );

        let maint = ds
            .without_foreground_cache_admission(Box::pin(open_tagged_mapping_non_admitting(
                &ds, &fri, None,
            )))
            .await
            .unwrap();
        assert_eq!(fg.readers.len(), 1);
        assert_eq!(maint.readers.len(), 1);
        assert!(
            !Arc::ptr_eq(&maint.readers[0], &fg.readers[0]),
            "maintenance StablePartitionMapping must never reuse foreground CachedMapping"
        );

        log.clear();
        let m1 = maint.remap_row_ids(&[probe_addr]).await.unwrap();
        let (m1_gets, _) = log.file_gets(MAPPING_FILE);
        assert_eq!(m1, fg_res);
        assert!(m1_gets >= 1);
        log.clear();
        let m2 = maint.remap_row_ids(&[probe_addr]).await.unwrap();
        let (m2_gets, _) = log.file_gets(MAPPING_FILE);
        assert_eq!(m2, fg_res);
        assert_eq!(m2_gets, 0);
        assert_eq!(ds.index_cache.size().await, idx_warm);
        assert_eq!(
            ds.table_state.metadata_cache.as_ref().size().await,
            meta_warm
        );
    }
}

#[cfg(test)]
#[path = "frag_reuse_reader_tests.rs"]
mod consumer_tests;
