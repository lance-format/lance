// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which fragments of a snapshot to look in for a row ID.
//!
//! A request looks only in the fragments whose row-ID ranges contain a requested ID. Where more
//! than [`GROUP_OVERLAP_THRESHOLD`] fragments overlap, that is still many lookups, so those
//! fragments share one deletion-free [`MergedSourceGroup`]. Snapshots share the group too: deletes
//! only filter its answers, and new fragments are looked up next to it until they overlap too much
//! themselves. No group is built if the cache is too small for it or most of its rows are deleted.
//!
//! [`GROUP_OVERLAP_THRESHOLD`]: lance_table::rowids::merged_group::GROUP_OVERLAP_THRESHOLD

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, CacheNamespace, InternalCacheKey, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_table::format::{Fragment, ROW_ID_FIELD_ID};
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::merged_group::{GroupPlan, MergedSourceGroup};
use lance_table::rowids::prepared::{RowIdBatch, RowIdMatches};
use lance_table::rowids::range_map::{FragmentRanges, RowIdRangeMap};

use super::cache::{
    deletion_identity, load_deletions, precompute_inline_digests, sequence_identity,
    validate_deletion_base_id,
};
use super::read_row_id_sequence_from_context;
use super::resolve::{
    INLINE_PREPARE_BYTES, cache_ranges, known_ranges, resolve_fragments, single_inline_range,
};
use crate::TableView;

/// Which fragments one snapshot has to look in for a row ID, cached under `(version, e_tag)`.
#[derive(Debug)]
pub(super) struct SnapshotRowIdRoute {
    group: Option<Arc<RoutedGroup>>,
    /// Positions in the manifest of the fragments outside the group.
    ungrouped: RowIdRangeMap,
}

/// A route with what one request needs besides it.
struct ActiveRoute {
    route: Arc<SnapshotRowIdRoute>,
    /// The route's group, kept alive for this request.
    group: Option<(Arc<RoutedGroup>, Arc<MergedSourceGroup>)>,
    /// Positions of fragments whose ranges are not known, so any of them could hold an ID. The
    /// route is cached only when there are none.
    unread: Vec<usize>,
}

/// Names a [`MergedSourceGroup`] without keeping it alive, so that the cache can evict it.
#[derive(Debug)]
struct RoutedGroup {
    key: InternalCacheKey,
    /// Fragments of the group that have a deletion file in this snapshot, by fragment ID, with
    /// their position in the manifest.
    deletions: HashMap<u32, (usize, InternalCacheKey)>,
}

impl DeepSizeOf for SnapshotRowIdRoute {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.ungrouped.deep_size_of_children(context)
            + self.group.as_ref().map_or(0, |group| {
                group.deletions.capacity() * std::mem::size_of::<(u32, (usize, InternalCacheKey))>()
            })
    }
}

/// Shared deletion-free lookup merged across a high-overlap set of immutable
/// fragment row-ID sources.
#[derive(Clone, Copy, Debug)]
pub(super) struct MergedRowIdGroupKey {
    pub group: InternalCacheKey,
}

impl CacheKey for MergedRowIdGroupKey {
    type ValueType = MergedSourceGroup;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("row_id_merged_group")
    }

    fn type_name() -> &'static str {
        "MergedRowIdGroup"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.merged-row-id-group", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.group.as_bytes());
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SnapshotRowIdRouteKey<'a> {
    pub version: u64,
    pub e_tag: &'a str,
}

impl CacheKey for SnapshotRowIdRouteKey<'_> {
    type ValueType = SnapshotRowIdRoute;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "row_id_snapshot_route/{}/{}",
            self.version, self.e_tag
        ))
    }

    fn type_name() -> &'static str {
        "SnapshotRowIdRoute"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.snapshot-row-id-route", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_str(self.e_tag);
    }
}

/// Resolve `row_ids` in the fragments that could hold them.
pub(super) async fn resolve_with_route(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Vec<Option<RowAddress>>> {
    let active = match cached_route(view).await {
        Some(cached) => cached,
        None => build_route(view).await?,
    };
    resolve_on_route(view, &active, row_ids).await
}

/// Like [`resolve_with_route`], but only if the route and its group are already cached.
///
/// Always applies deletions.
pub(super) async fn try_resolve_with_cached_route(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    match cached_route(view).await {
        Some(active) => resolve_on_route(view, &active, row_ids).await.map(Some),
        None => Ok(None),
    }
}

type GroupEntry = (InternalCacheKey, Arc<MergedSourceGroup>);
/// Identifies each fragment's row IDs, or `None` for a [`single_inline_range`]. Such a fragment is
/// never merged or cached, so it is not worth hashing.
type SourceKeys = [Option<InternalCacheKey>];

/// `None` if there is no route yet, or its group was evicted.
async fn cached_route(view: TableView<'_>) -> Option<ActiveRoute> {
    let (cache, e_tag) = view
        .state
        .row_visibility_cache(view.manifest, &view.state.index_cache);
    let route = cache
        .get_with_key(&SnapshotRowIdRouteKey {
            version: view.manifest.version,
            e_tag: e_tag.unwrap_or_default(),
        })
        .await?;
    let group = match &route.group {
        Some(routed) => {
            let key = MergedRowIdGroupKey { group: routed.key };
            let group = view.state.index_cache.get_with_key(&key).await?;
            Some((routed.clone(), group))
        }
        None => None,
    };
    Some(ActiveRoute {
        route,
        group,
        unread: Vec::new(),
    })
}

/// Decide which fragments to merge, and map the rest by the row IDs they hold.
///
/// Reads row IDs only to decide on a merge and to build it. The lookup that follows reads the
/// `unread` fragments anyway, and that caches their ranges for the next route.
async fn build_route(view: TableView<'_>) -> Result<ActiveRoute> {
    let fragments = view.load_all_fragments().await?;
    for fragment in fragments.iter() {
        // A request visits few fragments, so check here that all of them are valid.
        let _ = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
        validate_deletion_base_id(view, fragment)?;
    }
    let keys = compute_source_keys(view, &fragments).await?;
    let mut ranges = all_known_ranges(view, &fragments, &keys).await?;
    let all_ranges_known = ranges.iter().all(Option::is_some);

    let live = view
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(view.state.index_cache.namespace())?;
    let mut group = find_reusable_group_from_live(view, live, &keys, |group| {
        all_ranges_known && !ungrouped_ranges(&ranges, &keys, group).crowded().is_empty()
    })
    .await?;
    let mut ungrouped = ungrouped_ranges(&ranges, &keys, &group);
    if all_ranges_known {
        // Commits add fragments outside a reused group. Once those overlap too much, or if
        // there is no group, merge everything that overlaps.
        if !ungrouped.crowded().is_empty()
            && let Some(built) = merge_crowded(view, &fragments, &keys, &ranges).await?
        {
            group = Some(built);
            ungrouped = ungrouped_ranges(&ranges, &keys, &group);
        }
    } else if group.is_none() {
        // Learning every range means reading every fragment, so decide from a sample.
        group = merge_if_sample_is_crowded(view, &fragments, &keys).await?;
        // Looking for a group read some fragments, even if it did not find enough overlap.
        ranges = all_known_ranges(view, &fragments, &keys).await?;
        ungrouped = ungrouped_ranges(&ranges, &keys, &group);
    }

    let unread: Vec<usize> = (0..fragments.len())
        .filter(|&idx| ranges[idx].is_none() && !is_grouped(&group, &keys[idx]))
        .collect();
    let group = match group {
        Some((key, group)) => {
            let deletions = group_deletions(view, &fragments, &keys, &group)?;
            Some((Arc::new(RoutedGroup { key, deletions }), group))
        }
        None => None,
    };
    let route = Arc::new(SnapshotRowIdRoute {
        group: group.as_ref().map(|(routed, _)| routed.clone()),
        ungrouped,
    });
    if unread.is_empty() {
        let (cache, e_tag) = view
            .state
            .row_visibility_cache(view.manifest, &view.state.index_cache);
        let key = SnapshotRowIdRouteKey {
            version: view.manifest.version,
            e_tag: e_tag.unwrap_or_default(),
        };
        cache.insert_with_key(&key, route.clone()).await;
    }
    Ok(ActiveRoute {
        route,
        group,
        unread,
    })
}

fn is_grouped(group: &Option<GroupEntry>, source: &Option<InternalCacheKey>) -> bool {
    let (Some((_, group)), Some(source)) = (group, source) else {
        return false;
    };
    group
        .sources()
        .binary_search_by_key(source.as_bytes(), |source| *source.as_bytes())
        .is_ok()
}

/// The known ranges of fragments outside `group`.
fn ungrouped_ranges(
    ranges: &[Option<Arc<FragmentRanges>>],
    keys: &SourceKeys,
    group: &Option<GroupEntry>,
) -> RowIdRangeMap {
    RowIdRangeMap::new(
        (0..)
            .zip(ranges.iter().zip(keys))
            .filter(|(_, (_, source))| !is_grouped(group, source))
            .filter_map(|(idx, (ranges, _))| Some((idx, ranges.as_deref()?))),
    )
}

/// The ranges of each fragment, or `None` for one whose row IDs have to be read.
async fn all_known_ranges(
    view: TableView<'_>,
    fragments: &[Fragment],
    keys: &SourceKeys,
) -> Result<Vec<Option<Arc<FragmentRanges>>>> {
    let mut ranges = Vec::with_capacity(fragments.len());
    for (fragment, &source) in fragments.iter().zip(keys) {
        ranges.push(known_ranges(view, fragment, source).await?);
    }
    Ok(ranges)
}

async fn compute_source_keys(
    view: TableView<'_>,
    fragments: &[Fragment],
) -> Result<Vec<Option<InternalCacheKey>>> {
    let needs_key = |fragment: &Fragment| single_inline_range(fragment).is_none();
    let keyed = fragments.iter().filter(|fragment| needs_key(fragment));
    precompute_inline_digests(keyed, INLINE_PREPARE_BYTES).await?;
    fragments
        .iter()
        .map(|fragment| {
            needs_key(fragment)
                .then(|| sequence_identity(view, fragment))
                .transpose()
        })
        .collect()
}

/// The largest cached group whose fragments are all in this snapshot, preferring one that
/// leaves no crowded fragments outside it. That can be a smaller one, if it was merged later.
async fn find_reusable_group_from_live(
    view: TableView<'_>,
    mut live: Vec<GroupEntry>,
    source_keys: &SourceKeys,
    leaves_crowded: impl Fn(&Option<GroupEntry>) -> bool,
) -> Result<Option<GroupEntry>> {
    if live.is_empty() {
        return Ok(None);
    }
    let snapshot_set: HashSet<InternalCacheKey> = source_keys.iter().copied().flatten().collect();
    live.sort_unstable_by_key(|(_, group)| Reverse(group.sources().len()));
    let mut largest = None;
    for (key, candidate) in live {
        if !candidate
            .sources()
            .iter()
            .all(|source| snapshot_set.contains(source))
        {
            continue;
        }
        // Only reuse groups still resident in index_cache so evicted allocations
        // are never kept alive by the registry.
        let resident = view
            .state
            .index_cache
            .get_with_key(&MergedRowIdGroupKey { group: key })
            .await
            .map(|resident| (key, resident));
        if resident.is_some() && !leaves_crowded(&resident) {
            return Ok(resident);
        }
        largest = largest.or(resident);
    }
    Ok(largest)
}

fn group_deletions(
    view: TableView<'_>,
    fragments: &[Fragment],
    source_keys: &SourceKeys,
    group: &MergedSourceGroup,
) -> Result<HashMap<u32, (usize, InternalCacheKey)>> {
    let covered: HashSet<&InternalCacheKey> = group.sources().iter().collect();
    let mut deletions = HashMap::new();
    for (idx, (fragment, source)) in fragments.iter().zip(source_keys).enumerate() {
        if source
            .as_ref()
            .is_some_and(|source| covered.contains(source))
            && let Some(deletion) = deletion_identity(view, fragment, true)?
        {
            let fragment_id = u32::try_from(fragment.id).map_err(|_| {
                Error::invalid_input(format!("fragment id {} exceeds u32", fragment.id))
            })?;
            deletions.insert(fragment_id, (idx, deletion));
        }
    }
    Ok(deletions)
}

/// `None` if there is no cache to keep a group in.
fn max_group_bytes(view: TableView<'_>) -> Option<usize> {
    let capacity = view.state.index_cache.capacity_bytes()?;
    Some(capacity.saturating_mul(3) / 4).filter(|&bytes| bytes > 0)
}

/// Merge every fragment that overlaps too many others, given the ranges of all fragments.
async fn merge_crowded(
    view: TableView<'_>,
    fragments: &[Fragment],
    keys: &SourceKeys,
    ranges: &[Option<Arc<FragmentRanges>>],
) -> Result<Option<GroupEntry>> {
    let Some(max_bytes) = max_group_bytes(view) else {
        return Ok(None);
    };
    let crowded = ungrouped_ranges(ranges, keys, &None).crowded();
    let crowded = crowded.into_iter().map(|idx| idx as usize).collect();
    match GroupPlan::for_fragments(fragments, crowded, view.manifest.next_row_id, max_bytes) {
        Some(plan) => get_or_build_group(view, fragments, keys, plan, HashMap::new()).await,
        None => Ok(None),
    }
}

/// Merge every fragment that qualifies, if a sample of them overlaps too much. For when not all
/// ranges are known.
async fn merge_if_sample_is_crowded(
    view: TableView<'_>,
    fragments: &[Fragment],
    keys: &SourceKeys,
) -> Result<Option<GroupEntry>> {
    let Some(plan) = max_group_bytes(view)
        .and_then(|max_bytes| GroupPlan::new(fragments, view.manifest.next_row_id, max_bytes))
    else {
        return Ok(None);
    };
    let sample = load_sequences(view, fragments, keys, plan.sample())
        .try_collect::<HashMap<usize, Arc<RowIdSequence>>>()
        .await?;
    let ranges: Vec<_> = sample
        .values()
        .map(|sequence| FragmentRanges::new(sequence))
        .collect();
    if !plan.is_sample_crowded(&ranges) {
        return Ok(None);
    }
    get_or_build_group(view, fragments, keys, plan, sample).await
}

/// `sample` holds sequences that were already read, by position in the manifest.
async fn get_or_build_group(
    view: TableView<'_>,
    fragments: &[Fragment],
    keys: &SourceKeys,
    plan: GroupPlan,
    sample: HashMap<usize, Arc<RowIdSequence>>,
) -> Result<Option<GroupEntry>> {
    let mut sorted_sources: Vec<InternalCacheKey> = plan
        .candidates()
        .iter()
        .filter_map(|&idx| keys[idx])
        .collect();
    sorted_sources.sort_unstable_by_key(|k| *k.as_bytes());
    sorted_sources.dedup();
    if sorted_sources.len() != plan.candidates().len() {
        // Identical source repeated in manifest: let per-fragment path validate.
        return Ok(None);
    }
    let group_key = group_identity(&sorted_sources);
    let registry = view.state.session.row_id_fragment_registry();
    let namespace = view.state.index_cache.namespace();
    let build_lock = registry.for_group(namespace, group_key)?;
    let mut slot = build_lock.lock().await;
    if let Some(resident) = view
        .state
        .index_cache
        .get_with_key(&MergedRowIdGroupKey { group: group_key })
        .await
    {
        *slot = Some(Arc::downgrade(&resident));
        return Ok(Some((group_key, resident)));
    }

    let group = Arc::new(build_group(view, fragments, keys, plan, sample, sorted_sources).await?);
    view.state
        .index_cache
        .insert_with_key(&MergedRowIdGroupKey { group: group_key }, group.clone())
        .await;
    // Only register if the cache actually retained the entry.
    if view
        .state
        .index_cache
        .get_with_key(&MergedRowIdGroupKey { group: group_key })
        .await
        .is_some()
    {
        registry.register_group(namespace, group_key, &group)?;
        *slot = Some(Arc::downgrade(&group));
    }
    Ok(Some((group_key, group)))
}

/// Read each fragment's row IDs, keeping their ranges in the metadata cache.
/// Yields manifest positions in completion order.
fn load_sequences<'a>(
    view: TableView<'a>,
    fragments: &'a [Fragment],
    source_keys: &'a SourceKeys,
    indices: Vec<usize>,
) -> impl Stream<Item = Result<(usize, Arc<RowIdSequence>)>> + 'a {
    futures::stream::iter(indices)
        .map(move |idx| async move {
            let fragment = &fragments[idx];
            let sequence =
                Arc::new(read_row_id_sequence_from_context(&view.read_context(), fragment).await?);
            let ranges = Arc::new(FragmentRanges::new(&sequence));
            if let Some(source) = source_keys[idx] {
                cache_ranges(view, source, ranges).await;
            }
            Ok((idx, sequence))
        })
        .buffer_unordered(view.state.storage.io_parallelism())
}

async fn build_group(
    view: TableView<'_>,
    fragments: &[Fragment],
    source_keys: &SourceKeys,
    plan: GroupPlan,
    sample: HashMap<usize, Arc<RowIdSequence>>,
    sources: Vec<InternalCacheKey>,
) -> Result<MergedSourceGroup> {
    let fragment_id = |idx: usize| fragments[idx].id;
    let remaining = plan
        .candidates()
        .iter()
        .copied()
        .filter(|idx| !sample.contains_key(idx))
        .collect();
    let sampled = sample
        .into_iter()
        .map(|(idx, sequence)| (fragment_id(idx), sequence))
        .collect();
    let mut builder = spawn_cpu(move || {
        let mut builder = plan.builder();
        builder.add(sampled)?;
        Ok::<_, Error>(builder)
    })
    .await?;

    // Merge in batches to bound how many decoded sequences are held.
    let batch_size = view.state.storage.io_parallelism().clamp(1, 32);
    let mut batches =
        load_sequences(view, fragments, source_keys, remaining).try_chunks(batch_size);
    while let Some(batch) = batches.try_next().await.map_err(|error| error.1)? {
        let batch = batch
            .into_iter()
            .map(|(idx, sequence)| (fragment_id(idx), sequence))
            .collect();
        builder = spawn_cpu(move || {
            builder.add(batch)?;
            Ok::<_, Error>(builder)
        })
        .await?;
    }
    drop(batches);
    spawn_cpu(move || builder.finish(sources)).await
}

async fn resolve_on_route(
    view: TableView<'_>,
    active: &ActiveRoute,
    row_ids: &[u64],
) -> Result<Vec<Option<RowAddress>>> {
    let next_row_id = view.manifest.next_row_id;
    let ungrouped = &active.route.ungrouped;
    let is_only_group = ungrouped.is_empty() && active.unread.is_empty();

    // Nothing but a group without deletions: no need to sort `row_ids`.
    if let Some((routed, group)) = &active.group
        && is_only_group
        && routed.deletions.is_empty()
    {
        let addresses = group.get_many_undeleted(row_ids, next_row_id)?;
        tracing::debug!(
            event = "row_id_fragment_resolution",
            total_fragments = view.count_fragments(),
            grouped_fragments = group.sources().len(),
            candidate_fragments = 0usize,
            cached_fragments = 0usize,
            loaded_fragments = 0usize,
            prepared_fragments = 0usize,
            excluded_fragments = 0usize,
            preparation_parallelism = 1usize,
            requested_ids = row_ids.len(),
            unique_requested_ids = row_ids.len(),
            "resolved row ids with shared source group"
        );
        return Ok(addresses);
    }

    let batch = RowIdBatch::new(row_ids, next_row_id);
    let mut matches = RowIdMatches::new(&batch);
    let fragments = view.load_all_fragments().await?;
    if let Some((routed, group)) = &active.group {
        let probe = group.probe(&batch);
        let hit: HashSet<u32> = probe
            .fragment_ids()
            .filter(|id| routed.deletions.contains_key(id))
            .collect();
        let deletions: HashMap<u32, Arc<DeletionVector>> = futures::stream::iter(hit)
            .map(|fragment_id| {
                let (idx, deletion) = routed.deletions[&fragment_id];
                let fragments = &fragments;
                async move {
                    let deleted = load_deletions(view, &fragments[idx], deletion).await?;
                    Ok::<_, Error>((fragment_id, deleted))
                }
            })
            .buffer_unordered(view.state.storage.io_parallelism())
            .try_collect()
            .await?;
        probe.record_live(&mut matches, |address| {
            deletions
                .get(&address.fragment_id())
                .is_none_or(|deleted| !deleted.contains(address.row_offset()))
        })?;
    }

    let found = ungrouped.find(batch.ids());
    let candidates: Vec<&Fragment> = found
        .into_iter()
        .map(|idx| idx as usize)
        .chain(active.unread.iter().copied())
        .map(|idx| &fragments[idx])
        .collect();
    let candidate_fragments = candidates.len();
    let (cached_fragments, loaded_fragments, prepared_fragments, excluded_fragments, parallelism) =
        resolve_fragments(view, candidates, batch.ids(), &mut matches).await?;
    tracing::debug!(
        event = "row_id_fragment_resolution",
        total_fragments = fragments.len(),
        grouped_fragments = active
            .group
            .as_ref()
            .map_or(0, |(_, group)| group.sources().len()),
        candidate_fragments,
        cached_fragments,
        loaded_fragments,
        prepared_fragments,
        excluded_fragments,
        preparation_parallelism = parallelism,
        requested_ids = row_ids.len(),
        unique_requested_ids = batch.ids().len(),
        "resolved row ids by fragment"
    );
    Ok(matches.finish())
}

fn group_identity(sorted_sources: &[InternalCacheKey]) -> InternalCacheKey {
    let mut builder = KeyBuilder::new(
        CacheNamespace::root(),
        MergedRowIdGroupKey::type_name(),
        MergedRowIdGroupKey::schema(),
    );
    builder.write_u64(sorted_sources.len() as u64);
    for source in sorted_sources {
        builder.write_fixed_bytes(source.as_bytes());
    }
    builder.finish()
}

#[cfg(test)]
mod tests;
