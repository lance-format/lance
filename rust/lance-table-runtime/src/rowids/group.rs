// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared source-merged row-ID lookup for high-overlap fragment sets.
//!
//! When more than [`GROUP_OVERLAP_THRESHOLD`] non-range fragments overlap in
//! row-ID space, per-fragment warm probing becomes O(F) per request. Building a
//! single deletion-free [`MergedSourceGroup`] over those immutable fragment
//! sources restores O(1) warm resolution while sharing the group across
//! snapshots (deletes and incremental appends only filter deletions or probe
//! the small uncovered delta). Cache capacity and live-density gates preserve
//! pruned per-fragment lookups under tight memory pressure.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, CacheNamespace, InternalCacheKey, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_table::format::Fragment;
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::merged_group::{
    GROUP_OVERLAP_THRESHOLD, GroupPlan, MergedSourceGroup, overlap_justifies_group,
};
use lance_table::rowids::prepared::{FragmentSpan, RowIdBatch, RowIdMatches};

use super::cache::{
    deletion_identity, load_deletions, precompute_inline_digests, sequence_identity,
};
use super::read_row_id_sequence_from_context;
use super::resolve::{INLINE_PREPARE_BYTES, cache_span, resolve_fragments};
use crate::TableView;

/// Lightweight per-snapshot routing table cached under `(version, e_tag)`.
///
/// Holds only a [`Weak`] reference to the heavy [`MergedSourceGroup`] so cache
/// eviction is never bypassed.
#[derive(Debug)]
pub(super) struct SnapshotRowIdRoute {
    group_key: InternalCacheKey,
    #[allow(dead_code)]
    group: Weak<MergedSourceGroup>,
    /// Covered fragments that have a deletion file in this snapshot, keyed by
    /// `fragment.id as u32` -> `(manifest_fragment_index, deletion_identity)`.
    group_deletions: HashMap<u32, (usize, InternalCacheKey)>,
    /// Indices into the snapshot's loaded fragment list not covered by `group`.
    uncovered_indices: Vec<usize>,
}

impl DeepSizeOf for SnapshotRowIdRoute {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.group_deletions.capacity() * std::mem::size_of::<(u32, (usize, InternalCacheKey))>()
            + self.uncovered_indices.capacity() * std::mem::size_of::<usize>()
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

/// Lightweight per-snapshot route pointing weakly to a cached
/// [`MergedSourceGroup`] plus snapshot deletion
/// metadata and uncovered delta fragments.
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
        CacheKeySchema::new("lance.dataset.snapshot-row-id-route", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_str(self.e_tag);
    }
}

/// Attempt to resolve `row_ids` via a cached or newly built [`MergedSourceGroup`].
///
/// Returns `Ok(Some(addresses))` when a group handled the request, or `Ok(None)`
/// when this snapshot should use the per-fragment cache path.
pub(super) async fn try_resolve_with_group(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    let (route_cache, e_tag) = view
        .state
        .row_visibility_cache(view.manifest, &view.state.index_cache);
    let route_key = SnapshotRowIdRouteKey {
        version: view.manifest.version,
        e_tag: e_tag.unwrap_or_default(),
    };
    if let Some(route) = route_cache.get_with_key(&route_key).await
        && let Some(group) = view
            .state
            .index_cache
            .get_with_key(&MergedRowIdGroupKey {
                group: route.group_key,
            })
            .await
    {
        return resolve_with_route(view, None, &route, &group, row_ids)
            .await
            .map(Some);
    }

    let fragments = view.load_all_fragments().await?;
    if fragments.len() <= GROUP_OVERLAP_THRESHOLD {
        return Ok(None);
    }

    // Step 1: Reuse an already-resident group whose sources are a subset of this
    // snapshot (e.g. after deletions or small incremental appends). Avoid hashing
    // large inline sequences when no live group exists and the budget rejects build.
    let live = view
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(view.state.index_cache.namespace())?;
    let mut source_keys: Option<Vec<InternalCacheKey>> = None;
    if !live.is_empty() {
        let keys = compute_source_keys(view, &fragments).await?;
        if let Some((group_key, group)) = find_reusable_group_from_live(view, live, &keys).await? {
            let route = Arc::new(build_snapshot_route(
                view, &fragments, &keys, group_key, &group,
            )?);
            route_cache.insert_with_key(&route_key, route.clone()).await;
            return resolve_with_route(view, Some(&fragments), &route, &group, row_ids)
                .await
                .map(Some);
        }
        source_keys = Some(keys);
    }

    // Step 2: Check whether this snapshot qualifies for building a new shared group.
    let Some((group_key, group)) = maybe_build_group(view, &fragments, &mut source_keys).await?
    else {
        return Ok(None);
    };
    let keys = source_keys
        .as_deref()
        .ok_or_else(|| Error::internal("group build completed without source keys"))?;
    let route = Arc::new(build_snapshot_route(
        view, &fragments, keys, group_key, &group,
    )?);
    route_cache.insert_with_key(&route_key, route.clone()).await;
    resolve_with_route(view, Some(&fragments), &route, &group, row_ids)
        .await
        .map(Some)
}

/// Resolve `row_ids` via an already-cached [`MergedSourceGroup`] route for this
/// snapshot without admitting a new group.
///
/// Only valid for `with_deletions == true` callers because [`MergedSourceGroup`]
/// always filters tombstones.
pub(super) async fn try_resolve_cached_group(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    let (route_cache, e_tag) = view
        .state
        .row_visibility_cache(view.manifest, &view.state.index_cache);
    let route_key = SnapshotRowIdRouteKey {
        version: view.manifest.version,
        e_tag: e_tag.unwrap_or_default(),
    };
    if let Some(route) = route_cache.get_with_key(&route_key).await
        && let Some(group) = view
            .state
            .index_cache
            .get_with_key(&MergedRowIdGroupKey {
                group: route.group_key,
            })
            .await
    {
        return resolve_with_route(view, None, &route, &group, row_ids)
            .await
            .map(Some);
    }
    Ok(None)
}

async fn compute_source_keys(
    view: TableView<'_>,
    fragments: &[Fragment],
) -> Result<Vec<InternalCacheKey>> {
    precompute_inline_digests(fragments.iter(), INLINE_PREPARE_BYTES).await?;
    let mut source_keys = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        source_keys.push(sequence_identity(view, fragment)?);
    }
    Ok(source_keys)
}

async fn find_reusable_group_from_live(
    view: TableView<'_>,
    live: Vec<(InternalCacheKey, Arc<MergedSourceGroup>)>,
    source_keys: &[InternalCacheKey],
) -> Result<Option<(InternalCacheKey, Arc<MergedSourceGroup>)>> {
    let snapshot_set: HashSet<InternalCacheKey> = source_keys.iter().copied().collect();
    let mut best: Option<(InternalCacheKey, Arc<MergedSourceGroup>)> = None;
    for (group_key, candidate) in live {
        if candidate.sources().len() <= GROUP_OVERLAP_THRESHOLD
            || candidate.sources().len() > snapshot_set.len()
        {
            continue;
        }
        if best
            .as_ref()
            .is_some_and(|(_, current)| current.sources().len() >= candidate.sources().len())
        {
            continue;
        }
        if !candidate
            .sources()
            .iter()
            .all(|source| snapshot_set.contains(source))
        {
            continue;
        }
        // Only reuse groups still resident in index_cache so evicted allocations
        // are never kept alive by the registry.
        if let Some(resident) = view
            .state
            .index_cache
            .get_with_key(&MergedRowIdGroupKey { group: group_key })
            .await
        {
            best = Some((group_key, resident));
        }
    }
    Ok(best)
}

fn build_snapshot_route(
    view: TableView<'_>,
    fragments: &[Fragment],
    source_keys: &[InternalCacheKey],
    group_key: InternalCacheKey,
    group: &Arc<MergedSourceGroup>,
) -> Result<SnapshotRowIdRoute> {
    let covered: HashSet<InternalCacheKey> = group.sources().iter().copied().collect();
    let mut group_deletions = HashMap::new();
    let mut uncovered_indices = Vec::new();
    for (idx, (fragment, source)) in fragments.iter().zip(source_keys).enumerate() {
        if covered.contains(source) {
            if let Some(del_key) = deletion_identity(view, fragment, true)? {
                let frag_id = u32::try_from(fragment.id).map_err(|_| {
                    Error::invalid_input(format!("fragment id {} exceeds u32", fragment.id))
                })?;
                group_deletions.insert(frag_id, (idx, del_key));
            }
        } else {
            uncovered_indices.push(idx);
        }
    }
    Ok(SnapshotRowIdRoute {
        group_key,
        group: Arc::downgrade(group),
        group_deletions,
        uncovered_indices,
    })
}

async fn maybe_build_group(
    view: TableView<'_>,
    fragments: &[Fragment],
    source_keys: &mut Option<Vec<InternalCacheKey>>,
) -> Result<Option<(InternalCacheKey, Arc<MergedSourceGroup>)>> {
    let Some(cache_capacity) = view.state.index_cache.capacity_bytes() else {
        return Ok(None);
    };
    if cache_capacity == 0 {
        return Ok(None);
    }
    let max_group_bytes = cache_capacity.saturating_mul(3) / 4;
    if max_group_bytes == 0 {
        return Ok(None);
    }

    let Some(plan) = GroupPlan::new(fragments, view.manifest.next_row_id, max_group_bytes) else {
        return Ok(None);
    };

    let keys = match source_keys {
        Some(keys) => keys.as_slice(),
        None => {
            let computed = compute_source_keys(view, fragments).await?;
            source_keys.insert(computed).as_slice()
        }
    };

    // Verify high span overlap on a sample before allocating the merged table.
    // Keep the sampled sequences to avoid reading them twice.
    let sample = load_sequences(view, fragments, keys, plan.sample())
        .try_collect::<HashMap<usize, Arc<RowIdSequence>>>()
        .await?;
    let sample_spans: Vec<_> = sample
        .values()
        .map(|sequence| FragmentSpan(sequence.row_id_range()))
        .collect();
    if !overlap_justifies_group(&sample_spans) {
        return Ok(None);
    }

    let mut sorted_sources: Vec<InternalCacheKey> =
        plan.candidates().iter().map(|&idx| keys[idx]).collect();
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

/// Read each fragment's row IDs, keeping their bounds in the metadata cache.
/// Yields manifest positions in completion order.
fn load_sequences<'a>(
    view: TableView<'a>,
    fragments: &'a [Fragment],
    source_keys: &'a [InternalCacheKey],
    indices: Vec<usize>,
) -> impl Stream<Item = Result<(usize, Arc<RowIdSequence>)>> + 'a {
    futures::stream::iter(indices)
        .map(move |idx| async move {
            let fragment = &fragments[idx];
            let sequence =
                Arc::new(read_row_id_sequence_from_context(&view.read_context(), fragment).await?);
            let span = FragmentSpan(sequence.row_id_range());
            cache_span(view, source_keys[idx], &span).await;
            Ok((idx, sequence))
        })
        .buffer_unordered(view.state.storage.io_parallelism())
}

async fn build_group(
    view: TableView<'_>,
    fragments: &[Fragment],
    source_keys: &[InternalCacheKey],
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

async fn resolve_with_route(
    view: TableView<'_>,
    fragments: Option<&[Fragment]>,
    route: &SnapshotRowIdRoute,
    group: &MergedSourceGroup,
    row_ids: &[u64],
) -> Result<Vec<Option<RowAddress>>> {
    let next_row_id = view.manifest.next_row_id;

    // Fast path: every fragment is covered by the group and none have deletions.
    // Avoids sorting `row_ids` or allocating deletion maps.
    if route.group_deletions.is_empty() && route.uncovered_indices.is_empty() {
        let result = group.get_many_undeleted(row_ids, next_row_id)?;
        tracing::debug!(
            event = "row_id_fragment_resolution",
            total_fragments = fragments.map_or_else(|| view.count_fragments(), <[Fragment]>::len),
            grouped_fragments = group.sources().len(),
            cached_fragments = 0usize,
            loaded_fragments = 0usize,
            prepared_fragments = 0usize,
            excluded_fragments = 0usize,
            preparation_parallelism = 1usize,
            requested_ids = row_ids.len(),
            unique_requested_ids = row_ids.len(),
            fragment_batch_calls = 1usize,
            "resolved row ids with shared source group"
        );
        return Ok(result);
    }

    // General path: group hits + snapshot deletion filtering + uncovered delta fragments.
    let batch = RowIdBatch::new(row_ids, next_row_id);
    let probe = group.probe(&batch);

    let needed_del_frags: HashSet<u32> = probe
        .fragment_ids()
        .filter(|id| route.group_deletions.contains_key(id))
        .collect();

    let loaded_all_fragments = if fragments.is_none()
        && (!needed_del_frags.is_empty() || !route.uncovered_indices.is_empty())
    {
        Some(view.load_all_fragments().await?)
    } else {
        None
    };
    let resolved_fragments =
        fragments.or_else(|| loaded_all_fragments.as_deref().map(Vec::as_slice));

    // Load deletion vectors only for hit fragments that actually have deletions.
    let loaded_deletions: HashMap<u32, Arc<DeletionVector>> = if needed_del_frags.is_empty() {
        HashMap::new()
    } else {
        let fragments = resolved_fragments.expect("loaded when deletion fragments are needed");
        futures::stream::iter(needed_del_frags)
            .map(|frag_id| {
                let (frag_idx, del_key) = route.group_deletions[&frag_id];
                async move {
                    let dv = load_deletions(view, &fragments[frag_idx], del_key).await?;
                    Ok::<_, Error>((frag_id, dv))
                }
            })
            .buffer_unordered(view.state.storage.io_parallelism())
            .try_collect()
            .await?
    };

    let is_visible = |addr: RowAddress| -> bool {
        loaded_deletions
            .get(&addr.fragment_id())
            .is_none_or(|dv| !dv.contains(addr.row_offset()))
    };

    let mut matches = RowIdMatches::new(&batch);
    probe.record_live(&mut matches, is_visible)?;

    let (cached_fragments, loaded_fragments, prepared_fragments, excluded_fragments, parallelism) =
        if route.uncovered_indices.is_empty() {
            (0, 0, 0, 0, 1)
        } else {
            let fragments =
                resolved_fragments.expect("loaded when uncovered fragments are present");
            let uncovered: Vec<&Fragment> = route
                .uncovered_indices
                .iter()
                .map(|&idx| &fragments[idx])
                .collect();
            resolve_fragments(view, &uncovered, batch.ids(), &mut matches).await?
        };

    tracing::debug!(
        event = "row_id_fragment_resolution",
        total_fragments =
            resolved_fragments.map_or_else(|| view.count_fragments(), <[Fragment]>::len),
        grouped_fragments = group.sources().len(),
        cached_fragments,
        loaded_fragments,
        prepared_fragments,
        excluded_fragments,
        preparation_parallelism = parallelism,
        requested_ids = row_ids.len(),
        unique_requested_ids = batch.ids().len(),
        fragment_batch_calls = 1 + cached_fragments + prepared_fragments,
        "resolved row ids with shared source group"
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
