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

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use futures::{Stream, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheNamespace, InternalCacheKey, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_table::format::Fragment;
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::merged_group::{
    GROUP_OVERLAP_THRESHOLD, GroupPlan, MergedSourceGroup, overlap_justifies_group,
};
use lance_table::rowids::prepared::{FragmentSpan, RowIdBatch, RowIdMatches};
use lance_table_runtime::rowids::cache::{
    deletion_identity, load_deletions, precompute_inline_digests, sequence_identity,
};

use crate::session::index_caches::{MergedRowIdGroupKey, SnapshotRowIdRouteKey};
use crate::{Dataset, Error, Result};

use super::read_row_id_sequence;
use super::resolve::{INLINE_PREPARE_BYTES, cache_span, resolve_fragments};

/// Lightweight per-snapshot routing table cached under `(version, e_tag)`.
///
/// Holds only a [`Weak`] reference to the heavy [`MergedSourceGroup`] so cache
/// eviction is never bypassed.
#[derive(Debug)]
pub struct SnapshotRowIdRoute {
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

/// Attempt to resolve `row_ids` via a cached or newly built [`MergedSourceGroup`].
///
/// Returns `Ok(Some(addresses))` when a group handled the request, or `Ok(None)`
/// when this snapshot should use the per-fragment cache path.
pub(super) async fn try_resolve_with_group(
    dataset: &Dataset,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    let (route_cache, e_tag) = dataset
        .table_state
        .row_visibility_cache(&dataset.manifest, &dataset.index_cache);
    let route_key = SnapshotRowIdRouteKey {
        version: dataset.manifest.version,
        e_tag: e_tag.unwrap_or_default(),
    };
    if let Some(route) = route_cache.get_with_key(&route_key).await
        && let Some(group) = dataset
            .index_cache
            .get_with_key(&MergedRowIdGroupKey {
                group: route.group_key,
            })
            .await
    {
        return resolve_with_route(dataset, None, &route, &group, row_ids)
            .await
            .map(Some);
    }

    let fragments = dataset.table_view().load_all_fragments().await?;
    if fragments.len() <= GROUP_OVERLAP_THRESHOLD {
        return Ok(None);
    }

    // Step 1: Reuse an already-resident group whose sources are a subset of this
    // snapshot (e.g. after deletions or small incremental appends). Avoid hashing
    // large inline sequences when no live group exists and the budget rejects build.
    let live = dataset
        .session
        .table_session
        .row_id_fragment_registry()
        .live_groups(dataset.index_cache.namespace())?;
    let mut source_keys: Option<Vec<InternalCacheKey>> = None;
    if !live.is_empty() {
        let keys = compute_source_keys(dataset, &fragments).await?;
        if let Some((group_key, group)) =
            find_reusable_group_from_live(dataset, live, &keys).await?
        {
            let route = Arc::new(build_snapshot_route(
                dataset, &fragments, &keys, group_key, &group,
            )?);
            route_cache.insert_with_key(&route_key, route.clone()).await;
            return resolve_with_route(dataset, Some(&fragments), &route, &group, row_ids)
                .await
                .map(Some);
        }
        source_keys = Some(keys);
    }

    // Step 2: Check whether this snapshot qualifies for building a new shared group.
    let Some((group_key, group)) = maybe_build_group(dataset, &fragments, &mut source_keys).await?
    else {
        return Ok(None);
    };
    let keys = source_keys
        .as_deref()
        .ok_or_else(|| Error::internal("group build completed without source keys"))?;
    let route = Arc::new(build_snapshot_route(
        dataset, &fragments, keys, group_key, &group,
    )?);
    route_cache.insert_with_key(&route_key, route.clone()).await;
    resolve_with_route(dataset, Some(&fragments), &route, &group, row_ids)
        .await
        .map(Some)
}

/// Resolve `row_ids` via an already-cached [`MergedSourceGroup`] route for this
/// snapshot without admitting a new group.
///
/// Only valid for `with_deletions == true` callers because [`MergedSourceGroup`]
/// always filters tombstones.
pub(super) async fn try_resolve_cached_group(
    dataset: &Dataset,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    let (route_cache, e_tag) = dataset
        .table_state
        .row_visibility_cache(&dataset.manifest, &dataset.index_cache);
    let route_key = SnapshotRowIdRouteKey {
        version: dataset.manifest.version,
        e_tag: e_tag.unwrap_or_default(),
    };
    if let Some(route) = route_cache.get_with_key(&route_key).await
        && let Some(group) = dataset
            .index_cache
            .get_with_key(&MergedRowIdGroupKey {
                group: route.group_key,
            })
            .await
    {
        return resolve_with_route(dataset, None, &route, &group, row_ids)
            .await
            .map(Some);
    }
    Ok(None)
}

async fn compute_source_keys(
    dataset: &Dataset,
    fragments: &[Fragment],
) -> Result<Vec<InternalCacheKey>> {
    precompute_inline_digests(fragments.iter(), INLINE_PREPARE_BYTES).await?;
    let mut source_keys = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        source_keys.push(sequence_identity(dataset.table_view(), fragment)?);
    }
    Ok(source_keys)
}

async fn find_reusable_group_from_live(
    dataset: &Dataset,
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
        if let Some(resident) = dataset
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
    dataset: &Dataset,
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
            if let Some(del_key) = deletion_identity(dataset.table_view(), fragment, true)? {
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
    dataset: &Dataset,
    fragments: &[Fragment],
    source_keys: &mut Option<Vec<InternalCacheKey>>,
) -> Result<Option<(InternalCacheKey, Arc<MergedSourceGroup>)>> {
    let Some(cache_capacity) = dataset.index_cache.capacity_bytes() else {
        return Ok(None);
    };
    if cache_capacity == 0 {
        return Ok(None);
    }
    let max_group_bytes = cache_capacity.saturating_mul(3) / 4;
    if max_group_bytes == 0 {
        return Ok(None);
    }

    let Some(plan) = GroupPlan::new(fragments, dataset.manifest.next_row_id, max_group_bytes)
    else {
        return Ok(None);
    };

    let keys = match source_keys {
        Some(keys) => keys.as_slice(),
        None => {
            let computed = compute_source_keys(dataset, fragments).await?;
            source_keys.insert(computed).as_slice()
        }
    };

    // Verify high span overlap on a sample before allocating the merged table.
    // Keep the sampled sequences to avoid reading them twice.
    let sample = load_sequences(dataset, fragments, keys, plan.sample())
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
    let registry = dataset.session.table_session.row_id_fragment_registry();
    let namespace = dataset.index_cache.namespace();
    let build_lock = registry.for_group(namespace, group_key)?;
    let mut slot = build_lock.lock().await;
    if let Some(resident) = dataset
        .index_cache
        .get_with_key(&MergedRowIdGroupKey { group: group_key })
        .await
    {
        *slot = Some(Arc::downgrade(&resident));
        return Ok(Some((group_key, resident)));
    }

    let group =
        Arc::new(build_group(dataset, fragments, keys, plan, sample, sorted_sources).await?);
    dataset
        .index_cache
        .insert_with_key(&MergedRowIdGroupKey { group: group_key }, group.clone())
        .await;
    // Only register if the cache actually retained the entry.
    if dataset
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
    dataset: &'a Dataset,
    fragments: &'a [Fragment],
    source_keys: &'a [InternalCacheKey],
    indices: Vec<usize>,
) -> impl Stream<Item = Result<(usize, Arc<RowIdSequence>)>> + 'a {
    futures::stream::iter(indices)
        .map(move |idx| async move {
            let fragment = &fragments[idx];
            let sequence = Arc::new(read_row_id_sequence(dataset, fragment).await?);
            let span = FragmentSpan(sequence.row_id_range());
            cache_span(dataset, source_keys[idx], &span).await;
            Ok((idx, sequence))
        })
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
}

async fn build_group(
    dataset: &Dataset,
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
    let batch_size = dataset.table_state.storage.io_parallelism().clamp(1, 32);
    let mut batches =
        load_sequences(dataset, fragments, source_keys, remaining).try_chunks(batch_size);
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
    dataset: &Dataset,
    fragments: Option<&[Fragment]>,
    route: &SnapshotRowIdRoute,
    group: &MergedSourceGroup,
    row_ids: &[u64],
) -> Result<Vec<Option<RowAddress>>> {
    let next_row_id = dataset.manifest.next_row_id;

    // Fast path: every fragment is covered by the group and none have deletions.
    // Avoids sorting `row_ids` or allocating deletion maps.
    if route.group_deletions.is_empty() && route.uncovered_indices.is_empty() {
        let result = group.get_many_undeleted(row_ids, next_row_id)?;
        tracing::debug!(
            event = "row_id_fragment_resolution",
            total_fragments =
                fragments.map_or_else(|| dataset.count_fragments(), <[Fragment]>::len),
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
        Some(dataset.table_view().load_all_fragments().await?)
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
                    let dv =
                        load_deletions(dataset.table_view(), &fragments[frag_idx], del_key).await?;
                    Ok::<_, Error>((frag_id, dv))
                }
            })
            .buffer_unordered(dataset.table_state.storage.io_parallelism())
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
            resolve_fragments(dataset, &uncovered, batch.ids(), &mut matches).await?
        };

    tracing::debug!(
        event = "row_id_fragment_resolution",
        total_fragments =
            resolved_fragments.map_or_else(|| dataset.count_fragments(), <[Fragment]>::len),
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
mod tests {
    use arrow_array::types::UInt64Type;
    use arrow_array::{RecordBatchIterator, UInt64Array, cast::AsArray};
    use arrow_schema::{DataType, Field, Schema};
    use lance_table::format::RowIdMeta;
    use lance_table::rowids::merged_group::GroupBuilder;
    use lance_table::rowids::version::RowDatasetVersionSequence;
    use lance_table::transaction::{Operation, Transaction};

    use super::*;
    use crate::dataset::rowids::{
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY,
        get_row_id_index, place_row_lineage, resolve_row_ids,
    };
    use crate::dataset::write::CommitBuilder;
    use crate::dataset::{UpdateBuilder, WriteParams};
    use crate::session::Session;

    async fn overlapping_spilled_dataset(
        num_frags: usize,
        rows_per_frag: usize,
        overlapping: bool,
    ) -> Dataset {
        let total = num_frags * rows_per_frag;
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::UInt64, false),
            Field::new("val", DataType::UInt64, false),
        ]));
        let id_at = move |f: usize, off: usize| -> u64 {
            if overlapping {
                // Bijective scatter across all fragments (stride coprime to power-of-2 total)
                let global = f * rows_per_frag + off;
                ((global * 37 + 13) % total) as u64
            } else {
                (f * rows_per_frag + off) as u64
            }
        };
        let batch_schema = schema.clone();
        let batches = (0..num_frags).map(move |f| {
            let ids: Vec<u64> = (0..rows_per_frag).map(|o| id_at(f, o)).collect();
            let vals: Vec<u64> = ids.iter().map(|id| id * 3 + 1).collect();
            arrow_array::RecordBatch::try_new(
                batch_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from(ids)),
                    Arc::new(UInt64Array::from(vals)),
                ],
            )
        });
        let uri = format!("memory://group_test_{}_{}", num_frags, overlapping);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(batches, schema),
            &uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: rows_per_frag,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
        let mut fragments = dataset.manifest().fragments.as_ref().clone();
        for (f, frag) in fragments.iter_mut().enumerate() {
            let lineage = RowLineage {
                row_ids: RowIdSequence::try_from_iter((0..rows_per_frag).map(|o| id_at(f, o)))
                    .unwrap(),
                created_at: RowDatasetVersionSequence::from_uniform_row_count(
                    rows_per_frag as u64,
                    1,
                ),
                last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(
                    rows_per_frag as u64,
                    1,
                ),
            };
            place_row_lineage(&dataset, &lineage)
                .await
                .unwrap()
                .apply(frag);
        }
        let tx = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(tx)
            .await
            .unwrap()
    }

    fn with_fresh_session(mut ds: Dataset, index_cap: usize) -> Dataset {
        let session = Arc::new(Session::new(
            index_cap,
            16 * 1024 * 1024,
            ds.session().store_registry(),
        ));
        ds.index_cache = Arc::new(session.index_cache.for_dataset(&ds.table_state.uri));
        ds.table_state.metadata_cache =
            Arc::new(session.metadata_cache().for_dataset(&ds.table_state.uri));
        ds.table_state.set_session(session.table_session.clone());
        ds.session = session;
        ds
    }

    #[test]
    fn group_registry_respects_cache_identity() {
        let session = Session::default();
        let first = session.with_cache_identity(Some("first"));
        let second = session.with_cache_identity(Some("second"));
        let first_namespace = first.index_cache.for_dataset("memory://").namespace();
        let second_namespace = second.index_cache.for_dataset("memory://").namespace();

        let sources = vec![InternalCacheKey::from_bytes([0; 16])];
        let key = group_identity(&sources);
        let group = Arc::new(GroupBuilder::sparse(0).finish(sources).unwrap());
        let first_registry = first.table_session.row_id_fragment_registry();
        let second_registry = second.table_session.row_id_fragment_registry();
        let first_build = first_registry.for_group(first_namespace, key).unwrap();
        let second_build = second_registry.for_group(second_namespace, key).unwrap();
        assert!(!Arc::ptr_eq(&first_build, &second_build));

        first_registry
            .register_group(first_namespace, key, &group)
            .unwrap();
        let live = first_registry.live_groups(first_namespace).unwrap();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].0, key);
        assert!(Arc::ptr_eq(&live[0].1, &group));
        assert!(
            second_registry
                .live_groups(second_namespace)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn dense_group_reuses_across_updates_deletes_and_timetravel() {
        // 80 fragments > GROUP_OVERLAP_THRESHOLD (64), 32 rows each -> 2560 rows.
        let ds0 = with_fresh_session(overlapping_spilled_dataset(80, 32, true).await, 32 << 20);
        let oracle0 = get_row_id_index(&ds0).await.unwrap().unwrap();
        let query: Vec<u64> = vec![0, 5, 5, 42, 1024, 2559, 999_999];

        // Cold build + warm route hit on ds0
        let first = resolve_row_ids(&ds0, &query, true).await.unwrap().unwrap();
        let warm = resolve_row_ids(&ds0, &query, true).await.unwrap().unwrap();
        let expected0 = oracle0.get_many(&query).unwrap();
        assert_eq!(first, expected0);
        assert_eq!(warm, expected0);

        // Confirm a MergedSourceGroup is registered and resident
        let groups_v0 = ds0
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds0.index_cache.namespace())
            .unwrap();
        assert_eq!(groups_v0.len(), 1);
        let group_ptr = Arc::as_ptr(&groups_v0[0].1);

        // Update row 42 and delete row 5 on a new snapshot sharing the same session
        let updated = UpdateBuilder::new(Arc::new(ds0.clone()))
            .update_where("key = 42")
            .unwrap()
            .set("val", "99999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let mut ds1 = updated.as_ref().clone();
        ds1.delete("key = 5").await.unwrap();
        let oracle1 = get_row_id_index(&ds1).await.unwrap().unwrap();

        let res1 = resolve_row_ids(&ds1, &query, true).await.unwrap().unwrap();
        let res1_warm = resolve_row_ids(&ds1, &query, true).await.unwrap().unwrap();
        let expected1 = oracle1.get_many(&query).unwrap();
        assert_eq!(res1, expected1);
        assert_eq!(res1_warm, expected1);
        assert_eq!(res1[1], None); // deleted row 5
        assert_eq!(res1[2], None); // duplicate deleted row 5
        assert_ne!(res1[3], expected0[3]); // updated row 42 moved to new fragment

        // Still only ONE MergedSourceGroup shared across ds0 and ds1!
        let groups_v1 = ds1
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds1.index_cache.namespace())
            .unwrap();
        assert_eq!(groups_v1.len(), 1);
        assert_eq!(Arc::as_ptr(&groups_v1[0].1), group_ptr);

        // Time-travel back to ds0 still returns original addresses for rows 5 & 42
        let back0 = resolve_row_ids(&ds0, &query, true).await.unwrap().unwrap();
        assert_eq!(back0, expected0);
    }

    #[tokio::test]
    async fn disjoint_spilled_fragments_do_not_build_merged_group() {
        let ds = with_fresh_session(overlapping_spilled_dataset(80, 32, false).await, 32 << 20);
        let oracle = get_row_id_index(&ds).await.unwrap().unwrap();
        let query = vec![0, 500, 2559, 9999];
        let actual = resolve_row_ids(&ds, &query, true).await.unwrap().unwrap();
        assert_eq!(actual, oracle.get_many(&query).unwrap());
        let groups = ds
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds.index_cache.namespace())
            .unwrap();
        assert!(
            groups.is_empty(),
            "disjoint fragments should stay per-fragment"
        );
    }

    #[tokio::test]
    async fn small_cache_or_heavy_deletions_skips_merged_group() {
        let mut ds = overlapping_spilled_dataset(80, 32, true).await;
        ds.delete("key % 10 < 8").await.unwrap(); // 80% deleted -> <50% live
        let ds = with_fresh_session(ds, 32 << 20);
        let oracle = get_row_id_index(&ds).await.unwrap().unwrap();
        let query = vec![8, 9, 18, 19, 0, 1];
        let actual = resolve_row_ids(&ds, &query, true).await.unwrap().unwrap();
        assert_eq!(actual, oracle.get_many(&query).unwrap());
        let groups = ds
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds.index_cache.namespace())
            .unwrap();
        assert!(
            groups.is_empty(),
            "heavily deleted cold snapshot should use pruned per-fragment path"
        );
    }

    #[tokio::test]
    async fn eviction_does_not_retain_merged_group_via_route() {
        let ds = with_fresh_session(overlapping_spilled_dataset(80, 32, true).await, 32 << 20);
        let _ = resolve_row_ids(&ds, &[0, 42], true).await.unwrap().unwrap();
        let groups = ds
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds.index_cache.namespace())
            .unwrap();
        assert_eq!(groups.len(), 1);
        let weak = Arc::downgrade(&groups[0].1);
        drop(groups);

        ds.index_cache.clear().await;
        assert_eq!(
            weak.strong_count(),
            0,
            "clearing index_cache must release MergedSourceGroup"
        );
        // Subsequent query transparently rebuilds and returns exact results.
        let batch = ds
            .take_rows(
                &[0, 42],
                crate::dataset::ProjectionRequest::from(ds.schema().clone()),
            )
            .await
            .unwrap();
        let keys = batch["key"].as_primitive::<UInt64Type>();
        assert_eq!(keys.values().as_ref(), &[0, 42]);
    }

    #[tokio::test]
    async fn wide_disjoint_multi_range_inline_fragments_are_excluded_from_group() {
        // 65 fragments, each with 17 non-folding Range segments (4,096 rows each,
        // spaced 262,144 > FOLD_GAP apart) interleaved across fragments.
        // Stock `read_row_ids` preserves all 17 segments as `U64Segment::Range`,
        // so all 65 fragments must stay excluded from group admission even in a
        // 64 MiB cache where a dense group (~34.5 MiB) would otherwise fit.
        let num_frags = 65usize;
        let segs_per_frag = 17usize;
        let seg_len = 4096u64;
        // 65 * 4096 = 266_240, so stride 524_288 keeps all 65 fragments' IDs
        // mutually disjoint while spacing each fragment's 17 segments by > FOLD_GAP.
        let stride = 524_288u64; // > FOLD_GAP (65_536) and > num_frags * seg_len
        let rows_per_frag = segs_per_frag * seg_len as usize;

        let mut ds = overlapping_spilled_dataset(num_frags, 1, false).await;
        let mut fragments = ds.manifest().fragments.as_ref().clone();
        let mut max_id = 0u64;
        for (f, frag) in fragments.iter_mut().enumerate() {
            let mut seq = RowIdSequence::new();
            for s in 0..segs_per_frag {
                let start = (s as u64) * stride + (f as u64) * seg_len;
                let end = start + seg_len;
                max_id = max_id.max(end);
                seq.extend(RowIdSequence::from(start..end));
            }
            let encoded = lance_table::rowids::write_row_ids(&seq);
            let inline = lance_table::format::InlineRowIds::from(encoded);
            assert!(
                inline.is_range_only(),
                "17 wide disjoint Range segments must classify as range-only"
            );
            frag.row_id_meta = Some(RowIdMeta::Inline(inline));
            frag.physical_rows = Some(rows_per_frag);
        }
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(fragments);
        Arc::make_mut(&mut ds.manifest).next_row_id = max_id;
        let ds = with_fresh_session(ds, 64 << 20);

        let query = vec![0, seg_len, stride, stride + 64 * seg_len + 123, max_id - 1];
        let actual = resolve_row_ids(&ds, &query, true).await.unwrap().unwrap();
        assert_eq!(
            actual,
            vec![
                Some(RowAddress::new_from_parts(0, 0)),
                Some(RowAddress::new_from_parts(1, 0)),
                Some(RowAddress::new_from_parts(0, seg_len as u32)),
                Some(RowAddress::new_from_parts(64, (seg_len + 123) as u32)),
                Some(RowAddress::new_from_parts(64, (rows_per_frag - 1) as u32)),
            ]
        );
        let groups = ds
            .session()
            .table_session
            .row_id_fragment_registry()
            .live_groups(ds.index_cache.namespace())
            .unwrap();
        assert!(
            groups.is_empty(),
            "wide disjoint Range-only fragments must not trigger MergedSourceGroup admission"
        );
    }
}
