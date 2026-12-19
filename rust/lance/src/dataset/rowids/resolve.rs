// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve requested IDs while preserving complete-index lookup semantics.

use std::ops::{Range, RangeInclusive};
use std::sync::{Arc, Weak};

use futures::{StreamExt, TryStreamExt};
use lance_core::cache::InternalCacheKey;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_table::format::{Fragment, ROW_ID_FIELD_ID, RowIdMeta};
use lance_table::rowids::{
    FragmentRowIdIndex, InlineRangeWireIndex, RowIdIndex, is_first_segment_wire_range,
    lookup_inline_row_ids, parse_single_inline_range, segment::U64Segment,
};
use lance_table_runtime::rowids::{
    INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS, cached_inline_row_id_spans, try_resolve_point_take_row_id,
};
use roaring::RoaringBitmap;

use crate::session::index_caches::{
    PreparedRowIdFragmentKey, RowIdFragmentAliasKey, RowIdFragmentSpanKey, RowIdIndexKey,
};
use crate::{Dataset, Error, Result};

use super::cache::{
    deletion_identity, load_deletions, precompute_inline_digests, sequence_identity,
    validate_deletion_base_id,
};
use super::{get_row_id_index_with, read_row_id_sequence};

/// Small encoded inline sources need no CPU-pool dispatch to prepare a lookup.
pub(super) const INLINE_PREPARE_BYTES: usize = 16 * 1024;
/// Bound decoded source rows while allowing small fragments to retain remote
/// I/O concurrency. This schedules work; it is not an RSS limit.
const PREPARE_ROW_BUDGET: usize = 192 * 1024 * 1024;
/// A cached empty span proves the immutable source has no IDs. The metadata
/// entry holds no sequence, deletion vector or prepared lookup allocation.
#[derive(Debug)]
pub struct FragmentSpan(pub(super) Option<RangeInclusive<u64>>);

impl DeepSizeOf for FragmentSpan {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

/// Cache-owned lookup representation for one fragment.
#[derive(Debug)]
enum PreparedLookup {
    Index(Arc<RowIdIndex>),
    /// Compact zero-pin wire block directory over large pure-`Range` inline
    /// sequences. Borrows the caller's `InlineRowIds` bytes at query time so
    /// cached entries never retain manifest buffers.
    InlineWire(Arc<InlineRangeWireIndex>),
}

impl DeepSizeOf for PreparedLookup {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        match self {
            Self::Index(index) => index.deep_size_of_children(context),
            Self::InlineWire(wire) => wire.deep_size_of_children(context),
        }
    }
}

/// One cache-owned fragment lookup. Active callers keep the same allocation
/// alive through eviction; preparation registries retain only weak references.
#[derive(Debug)]
pub struct PreparedFragment {
    lookup: Option<PreparedLookup>,
    span: Option<RangeInclusive<u64>>,
    /// Deletions already applied to the lookup, not necessarily the current snapshot.
    deletion: Option<InternalCacheKey>,
    source_rows: u64,
    is_range_only: bool,
    /// Physical offsets retained by a pruned lookup. This proves whether a later
    /// snapshot can reuse it without retaining the original row-ID sequence.
    retained: Option<RoaringBitmap>,
}

/// A validated view does not retain or charge a second copy of its mapping.
#[derive(Debug)]
pub struct FragmentAlias(Weak<PreparedFragment>);

impl DeepSizeOf for FragmentAlias {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

impl DeepSizeOf for PreparedFragment {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.lookup.deep_size_of_children(context)
            + self
                .retained
                .as_ref()
                .map_or(0, RoaringBitmap::serialized_size)
    }
}

impl PreparedFragment {
    #[cfg(test)]
    fn index(&self) -> Option<&Arc<RowIdIndex>> {
        match &self.lookup {
            Some(PreparedLookup::Index(index)) => Some(index),
            _ => None,
        }
    }

    #[cfg(test)]
    fn inline_wire(&self) -> Option<&Arc<InlineRangeWireIndex>> {
        match &self.lookup {
            Some(PreparedLookup::InlineWire(wire)) => Some(wire),
            _ => None,
        }
    }
    fn should_rebuild(&self, deleted_rows: usize) -> bool {
        let retained = self
            .retained
            .as_ref()
            .map_or(self.source_rows, RoaringBitmap::len);
        let live = self.source_rows.saturating_sub(deleted_rows as u64);
        // Reclaim at least half the remaining entries before paying another
        // source read/build. Range lookups are already compact without pruning.
        !self.is_range_only && live < retained && live <= retained / 2
    }

    fn usable_without_validation(
        &self,
        fragment: &Fragment,
        deletion: Option<InternalCacheKey>,
    ) -> bool {
        if self.deletion == deletion {
            return true;
        }
        self.deletion.is_none()
            && (self.is_range_only
                || fragment
                    .deletion_file
                    .as_ref()
                    .and_then(|file| file.num_deleted_rows)
                    .is_some_and(|count| !self.should_rebuild(count)))
    }

    fn covers_snapshot(&self, deleted: &DeletionVector) -> bool {
        let Some(retained) = &self.retained else {
            return true;
        };
        let removed = self.source_rows - retained.len();
        if removed == 0 {
            return true;
        }
        let outside_retained = match deleted {
            DeletionVector::NoDeletions => 0,
            DeletionVector::Set(set) => set
                .iter()
                .filter(|offset| {
                    u64::from(**offset) < self.source_rows && !retained.contains(**offset)
                })
                .count() as u64,
            DeletionVector::Bitmap(bitmap) => {
                // Retained offsets are in the source domain; ignore any invalid
                // out-of-domain deletions rather than using them as reuse proof.
                let Some(last) = self
                    .source_rows
                    .checked_sub(1)
                    .and_then(|n| u32::try_from(n).ok())
                else {
                    return false;
                };
                bitmap.range_cardinality(..=last) - bitmap.intersection_len(retained)
            }
        };
        outside_retained == removed
    }
}

/// Maximum requested row-ID count handled by [`try_resolve_inline_take_row_ids`]
/// before delegating to the cached per-fragment / full-index path.
const INLINE_DIRECT_TAKE_MAX_IDS: usize = 256;

/// Fast low-allocation resolution for small `Dataset::take_rows` batches over
/// bounded inline fragments, preserving every `Dataset` metadata error boundary,
/// `next_row_id` upper bound, base-path-qualified deletion cache key, and warm
/// index/group reuse.
///
/// Returns `Ok(None)` when the snapshot or request should fall back to
/// [`resolve_row_ids`].
pub(super) async fn try_resolve_inline_take_row_ids(
    dataset: &Dataset,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if row_ids.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if !with_deletions {
        // Preserve baseline's `ignore_deletions` error boundary: pure single-range
        // single-ID lookups use `Table`'s fast path, while bitmap/overlapping
        // snapshots delegate to `resolve_row_ids` -> `get_row_id_index_with`.
        return if let [row_id] = *row_ids {
            let table = dataset.table_view().to_table();
            try_resolve_point_take_row_id(&table, row_id, false)
                .await
                .map(|opt| opt.map(|addr| vec![addr]))
        } else {
            Ok(None)
        };
    }
    if row_ids.len() > INLINE_DIRECT_TAKE_MAX_IDS {
        return Ok(None);
    }
    // Preserve `resolve_row_ids`'s exclusive `next_row_id` upper-bound
    // short-circuit before touching caches or validating fragments.
    if row_ids.iter().all(|id| *id >= dataset.manifest.next_row_id) {
        return Ok(Some(vec![None; row_ids.len()]));
    }

    // Step 1: Prefer an already-resident full RowIdIndex matching `with_deletions`,
    // applying the same `next_row_id` upper-bound filter as the cold path.
    let (scoped_cache, e_tag) = dataset
        .table_state
        .row_visibility_cache(&dataset.manifest, &dataset.index_cache);
    if let Some(index) = scoped_cache
        .get_with_key(&RowIdIndexKey {
            version: dataset.manifest.version,
            with_deletions: true,
            e_tag,
        })
        .await
    {
        let next_row_id = dataset.manifest.next_row_id;
        if row_ids.iter().all(|&id| id < next_row_id) {
            return Ok(Some(index.get_many(row_ids)?));
        }
        let mut result = vec![None; row_ids.len()];
        let in_bounds: Vec<(usize, u64)> = row_ids
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, id)| id < next_row_id)
            .collect();
        let in_bounds_ids: Vec<u64> = in_bounds.iter().map(|&(_, id)| id).collect();
        let resolved = index.get_many(&in_bounds_ids)?;
        for ((pos, _), addr) in in_bounds.into_iter().zip(resolved) {
            result[pos] = addr;
        }
        return Ok(Some(result));
    }

    // Step 2: Reuse an already-cached view-scoped `MergedSourceGroup` route.
    if let Some(addresses) = super::group::try_resolve_cached_group(dataset, row_ids).await? {
        return Ok(Some(addresses));
    }

    // Step 3: Preserve `Dataset`'s per-fragment metadata validation on every
    // fragment (uncached so shared-session manifest views with distinct
    // `base_paths` never bypass validation).
    for fragment in dataset.manifest.fragments.iter() {
        let _ = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
        validate_deletion_base_id(dataset, fragment)?;
    }

    // Step 4: Load cached declared-bound spans for eligible inline snapshots.
    let table = dataset.table_view().to_table();
    let spans = cached_inline_row_id_spans(&table, &dataset.index_cache).await?;
    let Some(spans) = spans.as_ref() else {
        return Ok(None);
    };

    // Single-ID fast path avoids sorting/deduping allocations.
    if let [row_id] = *row_ids {
        let lower = spans.partition_point(|span| span.prefix_end < row_id);
        let upper = spans.partition_point(|span| span.start <= row_id);
        let mut matching_indices = Vec::new();
        for (idx, span) in spans.iter().enumerate().take(upper).skip(lower) {
            if span.end >= row_id {
                matching_indices.push(idx);
                if matching_indices.len() > INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS {
                    return Ok(None);
                }
            }
        }
        let mut lookups = Vec::with_capacity(matching_indices.len());
        for idx in matching_indices {
            let span = &spans[idx];
            let fragment = &dataset.manifest.fragments[span.slot];
            let offset = if let Some(start) = span.single_range_start {
                Some((row_id - start) as u32)
            } else {
                let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
                    return Ok(None);
                };
                let Some(offsets) = lookup_inline_row_ids(data, &[row_id], span.is_monotonic)
                else {
                    return Ok(None);
                };
                offsets[0]
            };
            let deletion = deletion_identity(dataset, fragment, true)?;
            let address = offset.map(|off| RowAddress::new_from_parts(fragment.id as u32, off));
            lookups.push(async move {
                let deleted = match deletion {
                    Some(identity) => Some(load_deletions(dataset, fragment, identity).await?),
                    None => None,
                };
                let Some(address) = address else {
                    return Ok(None);
                };
                if deleted
                    .as_ref()
                    .is_some_and(|dv| dv.contains(address.row_offset()))
                {
                    return Ok(None);
                }
                Ok::<_, Error>(Some(address))
            });
        }
        let mut live = None;
        let mut candidates = futures::stream::iter(lookups)
            .buffer_unordered(dataset.table_state.object_store.io_parallelism());
        while let Some(candidate) = candidates.try_next().await? {
            if let Some(address) = candidate
                && live.replace(address).is_some()
            {
                return Err(Error::internal(format!(
                    "row id index corrupt: stable row id {row_id} is live in multiple fragments"
                )));
            }
        }
        return Ok(Some(vec![live]));
    }

    // Small-batch path (`with_deletions == true`, `2..=INLINE_DIRECT_TAKE_MAX_IDS`).
    let mut sorted: Vec<(u64, usize)> = row_ids
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, id)| *id < dataset.manifest.next_row_id)
        .map(|(position, id)| (id, position))
        .collect();
    if sorted.is_empty() {
        return Ok(Some(vec![None; row_ids.len()]));
    }
    sorted.sort_unstable_by_key(|&(id, _)| id);
    let mut unique_ids: Vec<u64> = sorted.iter().map(|&(id, _)| id).collect();
    unique_ids.dedup();

    // Route each unique ID to its overlapping spans while enforcing the per-ID
    // candidate cap so high-overlap tables still build `MergedSourceGroup`.
    let mut per_span: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (u_idx, &id) in unique_ids.iter().enumerate() {
        let lower = spans.partition_point(|span| span.prefix_end < id);
        let upper = spans.partition_point(|span| span.start <= id);
        let mut match_count = 0usize;
        for (span_idx, span) in spans.iter().enumerate().take(upper).skip(lower) {
            if span.end >= id {
                match_count += 1;
                if match_count > INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS {
                    return Ok(None);
                }
                per_span.entry(span_idx).or_default().push(u_idx);
            }
        }
    }

    let mut lookups = Vec::with_capacity(per_span.len());
    for (span_idx, u_indices) in per_span {
        let span = &spans[span_idx];
        let fragment = &dataset.manifest.fragments[span.slot];
        let frag_id = fragment.id as u32;
        let offsets: Vec<Option<u32>> = if let Some(start) = span.single_range_start {
            u_indices
                .iter()
                .map(|&u_idx| Some((unique_ids[u_idx] - start) as u32))
                .collect()
        } else {
            let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
                return Ok(None);
            };
            let query_ids: Vec<u64> = u_indices.iter().map(|&u_idx| unique_ids[u_idx]).collect();
            let Some(offsets) = lookup_inline_row_ids(data, &query_ids, span.is_monotonic) else {
                return Ok(None);
            };
            offsets
        };
        let deletion = deletion_identity(dataset, fragment, true)?;
        lookups.push(async move {
            let deleted = match deletion {
                Some(identity) => Some(load_deletions(dataset, fragment, identity).await?),
                None => None,
            };
            let matches: Vec<(usize, Option<RowAddress>)> = u_indices
                .into_iter()
                .zip(offsets)
                .map(|(u_idx, off)| {
                    let addr = off.and_then(|offset| {
                        if deleted.as_ref().is_some_and(|dv| dv.contains(offset)) {
                            None
                        } else {
                            Some(RowAddress::new_from_parts(frag_id, offset))
                        }
                    });
                    (u_idx, addr)
                })
                .collect();
            Ok::<_, Error>(matches)
        });
    }

    let mut found = vec![None; unique_ids.len()];
    let mut loads = futures::stream::iter(lookups)
        .buffer_unordered(dataset.table_state.object_store.io_parallelism());
    while let Some(matches) = loads.try_next().await? {
        for (u_idx, address) in matches {
            if let Some(address) = address
                && found[u_idx].replace(address).is_some()
            {
                let row_id = unique_ids[u_idx];
                return Err(Error::internal(format!(
                    "row id index corrupt: stable row id {row_id} is live in multiple fragments"
                )));
            }
        }
    }

    let mut result = vec![None; row_ids.len()];
    let mut unique_position = 0;
    for (id, original_position) in sorted {
        if unique_ids[unique_position] != id {
            unique_position += 1;
        }
        result[original_position] = found[unique_position];
    }
    Ok(Some(result))
}

/// Map stable row IDs to physical row addresses, preserving input order and
/// duplicates. Return `None` when stable row IDs are disabled; otherwise each
/// unknown ID maps to `None`, as do deleted IDs when `with_deletions` is true.
/// Fragment lookups share immutable source mappings across snapshots and apply
/// the requested snapshot's deletions. Ignoring deletions uses the complete-index
/// path instead. Fragment cache identities include the source content and do not
/// require a manifest e-tag.
pub async fn resolve_row_ids(
    dataset: &Dataset,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    // Allocation uses an exclusive high-water mark, preserved by clone/restore.
    // It cannot route lower IDs or prove that a partially searched ID is absent.
    if row_ids.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if with_deletions && row_ids.iter().all(|id| *id >= dataset.manifest.next_row_id) {
        return Ok(Some(vec![None; row_ids.len()]));
    }
    if !with_deletions {
        return get_row_id_index_with(dataset, with_deletions)
            .await?
            .map(|index| index.get_many(row_ids))
            .transpose();
    }
    if let Some(addresses) = super::group::try_resolve_with_group(dataset, row_ids).await? {
        return Ok(Some(addresses));
    }
    // Sort once for fragment-bound slicing, but retain every original position.
    // Only the exclusive allocation bound can discard IDs without inspecting
    // candidate sources; a match never ends the search for another live copy.
    let mut sorted: Vec<_> = row_ids
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, id)| *id < dataset.manifest.next_row_id)
        .map(|(position, id)| (id, position))
        .collect();
    sorted.sort_unstable_by_key(|&(id, _)| id);
    let mut unique_ids: Vec<_> = sorted.iter().map(|&(id, _)| id).collect();
    unique_ids.dedup();
    let mut found = vec![None; unique_ids.len()];
    let fragments: Vec<&Fragment> = dataset.manifest.fragments.iter().collect();
    let (cached_fragments, loaded_fragments, prepared_fragments, excluded_fragments, parallelism) =
        resolve_fragments(dataset, &fragments, &unique_ids, &mut found).await?;
    tracing::debug!(
        event = "row_id_fragment_resolution",
        total_fragments = dataset.manifest.fragments.len(),
        cached_fragments,
        loaded_fragments,
        prepared_fragments,
        excluded_fragments,
        preparation_parallelism = parallelism,
        requested_ids = row_ids.len(),
        unique_requested_ids = unique_ids.len(),
        fragment_batch_calls = cached_fragments + prepared_fragments,
        "resolved row ids with fragment-only cache"
    );
    let mut result = vec![None; row_ids.len()];
    let mut unique_position = 0;
    for (id, original_position) in sorted {
        if unique_ids[unique_position] != id {
            unique_position += 1;
        }
        result[original_position] = found[unique_position];
    }
    Ok(Some(result))
}

/// Resolve sorted deduplicated `unique_ids` against `fragments`, accumulating
/// live matches into `found` and rejecting duplicate live IDs across fragments.
pub(super) async fn resolve_fragments(
    dataset: &Dataset,
    fragments: &[&Fragment],
    unique_ids: &[u64],
    found: &mut [Option<RowAddress>],
) -> Result<(usize, usize, usize, usize, usize)> {
    let mut misses = Vec::with_capacity(fragments.len());
    let mut cached_fragments = 0;
    let mut excluded_fragments = 0;
    let mut resident = Vec::new();
    let mut single_range_hits = Vec::new();
    let mut general_fragments = Vec::with_capacity(fragments.len());

    // Fast path for compact single-Range inline fragments: validate metadata
    // invariants without I/O, exclude disjoint fragments immediately, and
    // resolve hits by arithmetic without touching caches or registries.
    for &fragment in fragments {
        if let Some(RowIdMeta::Inline(inline)) = &fragment.row_id_meta
            && let Some(range) = parse_single_inline_range(inline)
            && let Ok(fragment_id) = u32::try_from(fragment.id)
        {
            // Preserve duplicate-carrier and unknown-base_id validation errors
            // even on span-exterior misses (matching `sequence_identity` +
            // `deletion_identity` on the general path).
            let _ = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
            validate_deletion_base_id(dataset, fragment)?;
            if range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            let span = Some(range.start..=(range.end - 1));
            let q_range = candidate_range(&span, unique_ids);
            if q_range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            let deletion = deletion_identity(dataset, fragment, true)?;
            single_range_hits.push((fragment, fragment_id, range.start, deletion, q_range));
            cached_fragments += 1;
            continue;
        }
        general_fragments.push(fragment);
    }

    // Parallelize cold BLAKE3 hashing for large unhashed inline fragments.
    precompute_inline_digests(general_fragments.iter().copied(), INLINE_PREPARE_BYTES).await?;

    // Consume every hit before admitting misses: a scan under cache pressure
    // must not evict a useful resident entry before this request has queried it.
    for fragment in general_fragments {
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(dataset, fragment)?,
            deletion: deletion_identity(dataset, fragment, true)?,
        };
        let mut range = 0..unique_ids.len();
        if let Some(cached) = cached_fragment(dataset, fragment, &key).await {
            range = candidate_range(&cached.span, unique_ids);
            if range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            resident.push((fragment, key.deletion, cached, range));
            cached_fragments += 1;
            continue;
        }
        let span_key = RowIdFragmentSpanKey { source: key.source };
        if let Some(span) = dataset
            .table_state
            .metadata_cache
            .get_with_key(&span_key)
            .await
        {
            range = candidate_range(&span.0, unique_ids);
            if range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
        }
        misses.push((fragment, key, range));
    }

    // Resolve single-Range hits (with deletion filtering when present).
    if !single_range_hits.is_empty() {
        let mut range_queries = Vec::with_capacity(single_range_hits.len());
        for (fragment, fragment_id, start, deletion, range) in single_range_hits {
            let ids = unique_ids;
            range_queries.push(async move {
                let deleted = match deletion {
                    Some(identity) => Some(load_deletions(dataset, fragment, identity).await?),
                    None => None,
                };
                let addresses = ids[range.clone()]
                    .iter()
                    .map(|&id| {
                        let offset = (id - start) as u32;
                        if deleted.as_ref().is_some_and(|dv| dv.contains(offset)) {
                            None
                        } else {
                            Some(RowAddress::new_from_parts(fragment_id, offset))
                        }
                    })
                    .collect();
                Ok::<_, Error>((range, addresses))
            });
        }
        let mut range_loads = futures::stream::iter(range_queries)
            .buffer_unordered(dataset.table_state.object_store.io_parallelism());
        while let Some((range, addresses)) = range_loads.try_next().await? {
            record_matches(
                &unique_ids[range.clone()],
                &mut found[range.clone()],
                addresses,
            )?;
        }
    }

    // Consume every resident hit before admitting any source miss.
    let mut resident_queries = Vec::with_capacity(resident.len());
    for (fragment, deletion, prepared, range) in resident {
        let ids = unique_ids;
        resident_queries.push(async move {
            let addresses =
                lookup_fragment(dataset, fragment, deletion, &prepared, &ids[range.clone()])
                    .await?;
            Ok::<_, Error>((range, addresses))
        });
    }
    let mut resident_loads = futures::stream::iter(resident_queries)
        .buffer_unordered(dataset.table_state.object_store.io_parallelism());
    while let Some((range, addresses)) = resident_loads.try_next().await? {
        record_matches(
            &unique_ids[range.clone()],
            &mut found[range.clone()],
            addresses,
        )?;
    }
    let parallelism = preparation_parallelism(
        dataset,
        misses.iter().map(|(fragment, _, _)| fragment.physical_rows),
    );
    let mut loads = Vec::with_capacity(misses.len());
    for (fragment, key, range) in misses {
        let ids = unique_ids;
        loads.push(async move {
            let prepared = prepare_shared(dataset, fragment, &key, &ids[range]).await?;
            // A newly read source can narrow the candidate slice further than
            // the metadata available when the request was first scheduled.
            let range = candidate_range(&prepared.span, ids);
            let addresses = lookup_fragment(
                dataset,
                fragment,
                key.deletion,
                &prepared,
                &ids[range.clone()],
            )
            .await?;
            Ok::<_, Error>((prepared, range, addresses))
        });
    }
    let mut loads = futures::stream::iter(loads).buffer_unordered(parallelism);
    let mut loaded_fragments = 0;
    let mut prepared_fragments = 0;
    while let Some((prepared, range, addresses)) = loads.try_next().await? {
        loaded_fragments += 1;
        if prepared.lookup.is_some() {
            record_matches(&unique_ids[range.clone()], &mut found[range], addresses)?;
            prepared_fragments += 1;
        }
    }
    Ok((
        cached_fragments,
        loaded_fragments,
        prepared_fragments,
        excluded_fragments,
        parallelism,
    ))
}

/// Min/max bounds are inclusive and can only exclude candidates, including
/// for unsorted or holed sources. Partitioning avoids overflowing an upper ID.
fn candidate_range(span: &Option<RangeInclusive<u64>>, ids: &[u64]) -> Range<usize> {
    let Some(span) = span else {
        return 0..0;
    };
    let start = ids.partition_point(|id| *id < *span.start());
    let end = ids.partition_point(|id| *id <= *span.end());
    start..end
}

fn preparation_parallelism(dataset: &Dataset, rows: impl Iterator<Item = Option<usize>>) -> usize {
    let largest = rows
        .map(|rows| rows.unwrap_or(PREPARE_ROW_BUDGET))
        .max()
        .unwrap_or(PREPARE_ROW_BUDGET)
        .max(1);
    (PREPARE_ROW_BUDGET / largest)
        .max(1)
        .min(dataset.table_state.object_store.io_parallelism())
}

async fn prepare_shared(
    dataset: &Dataset,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
    row_ids: &[u64],
) -> Result<Arc<PreparedFragment>> {
    let source_key = PreparedRowIdFragmentKey {
        source: key.source,
        deletion: None,
    };
    let registry = &dataset.session.row_id_fragment_registry;
    let namespace = dataset.index_cache.namespace();
    let build = registry.for_fragment(namespace, &source_key)?;
    let mut slot = build.lock().await;
    if let Some(active) = slot.as_ref()
        && active.usable_without_validation(fragment, key.deletion)
        && (active.lookup.is_some() || candidate_range(&active.span, row_ids).is_empty())
    {
        return Ok(active.clone());
    }
    if let Some(cached) = cached_fragment(dataset, fragment, key).await {
        *slot = Some(cached.clone());
        return Ok(cached);
    }
    let previous = match slot.as_ref() {
        Some(active) if active.lookup.is_some() => Some(active.clone()),
        _ => match dataset
            .index_cache
            .get_with_key(&RowIdFragmentAliasKey(source_key))
            .await
            .and_then(|alias| alias.0.upgrade())
        {
            Some(previous) => Some(previous),
            None => dataset.index_cache.get_with_key(&source_key).await,
        },
    };
    let mut deletions = None;
    let mut reusable = None;
    if let Some(previous) = previous
        && !fragment
            .deletion_file
            .as_ref()
            .and_then(|file| file.num_deleted_rows)
            .is_some_and(|count| previous.should_rebuild(count))
    {
        let deleted = match key.deletion {
            Some(identity) => load_deletions(dataset, fragment, identity).await?,
            None => Arc::new(DeletionVector::default()),
        };
        if previous.lookup.is_some()
            && previous.covers_snapshot(&deleted)
            && !previous.should_rebuild(deleted.len())
        {
            reusable = Some(previous);
        }
        deletions = Some(deleted);
    }
    let active = match reusable {
        Some(prepared) => prepared,
        None => Arc::new(prepare_fragment(dataset, fragment, key, row_ids, deletions).await?),
    };
    if active.lookup.is_some() {
        // One charged entry owns each distinct mapping. Latest-source and
        // validated-snapshot aliases are weak, so sharing never multiplies its
        // cache weight or keeps an evicted mapping alive.
        let prepared_key = PreparedRowIdFragmentKey {
            source: key.source,
            deletion: active.deletion,
        };
        dataset
            .index_cache
            .insert_with_key(&prepared_key, active.clone())
            .await;
        dataset
            .index_cache
            .insert_with_key(
                &RowIdFragmentAliasKey(source_key),
                Arc::new(FragmentAlias(Arc::downgrade(&active))),
            )
            .await;
        if key.deletion != active.deletion {
            dataset
                .index_cache
                .insert_with_key(
                    &RowIdFragmentAliasKey(*key),
                    Arc::new(FragmentAlias(Arc::downgrade(&active))),
                )
                .await;
        }
    }
    registry.prepared(namespace, &source_key, &active)?;
    *slot = Some(active.clone());
    Ok(active)
}

async fn cached_fragment(
    dataset: &Dataset,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
) -> Option<Arc<PreparedFragment>> {
    let source_key = PreparedRowIdFragmentKey {
        source: key.source,
        deletion: None,
    };
    if let Some(prepared) = dataset.index_cache.get_with_key(key).await {
        return Some(prepared);
    }
    if key.deletion.is_some()
        && let Some(prepared) = dataset
            .index_cache
            .get_with_key(&RowIdFragmentAliasKey(*key))
            .await
            .and_then(|alias| alias.0.upgrade())
    {
        return Some(prepared);
    }
    if let Some(prepared) = dataset
        .index_cache
        .get_with_key(&RowIdFragmentAliasKey(source_key))
        .await
        .and_then(|alias| alias.0.upgrade())
        && prepared.usable_without_validation(fragment, key.deletion)
    {
        return Some(prepared);
    }
    // An older snapshot can still use the resident full source map. The same
    // threshold check prevents it from bypassing a needed deletion rebuild.
    dataset
        .index_cache
        .get_with_key(&source_key)
        .await
        .filter(|prepared| prepared.usable_without_validation(fragment, key.deletion))
}

async fn lookup_fragment(
    dataset: &Dataset,
    fragment: &Fragment,
    deletion: Option<InternalCacheKey>,
    prepared: &PreparedFragment,
    row_ids: &[u64],
) -> Result<Vec<Option<RowAddress>>> {
    let Some(lookup) = &prepared.lookup else {
        return Ok(Vec::new());
    };
    match lookup {
        PreparedLookup::Index(index) => {
            if prepared.deletion != deletion
                && let Some(deletion) = deletion
            {
                let deleted = load_deletions(dataset, fragment, deletion).await?;
                // The filter runs inside the probe, before duplicate validation. An old
                // deleted copy and a new live copy may occur in different source segments.
                return index.get_many_with_filter(row_ids, |address| {
                    !deleted.contains(address.row_offset())
                });
            }
            index.get_many(row_ids)
        }
        PreparedLookup::InlineWire(wire_index) => {
            let Some(RowIdMeta::Inline(inline)) = &fragment.row_id_meta else {
                return Err(Error::internal(format!(
                    "fragment {} inline wire lookup missing inline row id metadata",
                    fragment.id
                )));
            };
            if prepared.deletion != deletion
                && let Some(deletion) = deletion
            {
                // Always load deletions when the fragment span overlaps `row_ids`,
                // preserving missing-deletion-file error boundaries identically to
                // the `RowIdIndex` path.
                let deleted = load_deletions(dataset, fragment, deletion).await?;
                return wire_index.lookup_sorted_unique_with_filter(
                    inline,
                    fragment.id as u32,
                    row_ids,
                    |address| !deleted.contains(address.row_offset()),
                );
            }
            wire_index
                .lookup_sorted_unique_with_filter(inline, fragment.id as u32, row_ids, |_| true)
        }
    }
}

async fn prepare_fragment(
    dataset: &Dataset,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
    row_ids: &[u64],
    mut deleted: Option<Arc<DeletionVector>>,
) -> Result<PreparedFragment> {
    // Large pure-Range inline fragments use a compact zero-pin wire block
    // directory instead of decoding millions of Range segments into a heavy
    // materialized `RowIdIndex`. Any non-Range, oversized, scrambled, or
    // duplicate-bearing sequence returns `Ok(None)` and falls through to stock.
    if let Some(RowIdMeta::Inline(inline)) = &fragment.row_id_meta
        && inline.len() > INLINE_PREPARE_BYTES
        && is_first_segment_wire_range(inline)
    {
        let inline_clone = inline.clone();
        if let Some(wire_index) =
            spawn_cpu(move || InlineRangeWireIndex::try_build(&inline_clone)).await?
        {
            let span = wire_index.span();
            let source_rows = wire_index.total_rows();
            dataset
                .table_state
                .metadata_cache
                .insert_with_key(
                    &RowIdFragmentSpanKey { source: key.source },
                    Arc::new(FragmentSpan(span.clone())),
                )
                .await;
            if candidate_range(&span, row_ids).is_empty() {
                return Ok(PreparedFragment {
                    lookup: None,
                    span,
                    deletion: None,
                    source_rows,
                    is_range_only: true,
                    retained: None,
                });
            }
            return Ok(PreparedFragment {
                lookup: Some(PreparedLookup::InlineWire(Arc::new(wire_index))),
                span,
                deletion: None,
                source_rows,
                is_range_only: true,
                retained: None,
            });
        }
    }

    let sequence = Arc::new(read_row_id_sequence(dataset, fragment).await?);
    let span = sequence.row_id_range();
    let source_rows = sequence.len();
    let is_range_only = sequence
        .segments()
        .iter()
        .all(|segment| matches!(segment, U64Segment::Range(_)));
    dataset
        .table_state
        .metadata_cache
        .insert_with_key(
            &RowIdFragmentSpanKey { source: key.source },
            Arc::new(FragmentSpan(span.clone())),
        )
        .await;
    if candidate_range(&span, row_ids).is_empty() {
        return Ok(PreparedFragment {
            lookup: None,
            span,
            deletion: None,
            source_rows,
            is_range_only,
            retained: None,
        });
    }
    let is_small_inline = matches!(&fragment.row_id_meta,
        Some(RowIdMeta::Inline(bytes)) if bytes.len() <= INLINE_PREPARE_BYTES);
    let build = |deletion_vector| {
        let source = FragmentRowIdIndex {
            fragment_id: fragment.id as u32,
            row_id_sequence: sequence.clone(),
            deletion_vector,
        };
        async move {
            let prepare = move || RowIdIndex::new(&[source]);
            if is_small_inline {
                prepare()
            } else {
                spawn_cpu(prepare).await
            }
        }
    };
    if !is_range_only
        && deleted.is_none()
        && let Some(identity) = key.deletion
    {
        deleted = Some(load_deletions(dataset, fragment, identity).await?);
    }
    let deletion = key.deletion.filter(|_| {
        !is_range_only
            && deleted
                .as_ref()
                .is_some_and(|deleted| deleted.len() as u64 >= source_rows.div_ceil(2))
    });
    let pruned = match (deletion, &deleted) {
        (Some(_), Some(deleted)) => deleted.clone(),
        _ => Arc::new(DeletionVector::default()),
    };
    // Writers move updated rows into a new fragment; they do not append a
    // second copy to an existing fragment's sequence. Do not hide corrupt
    // source mappings or CPU-pool errors by retrying with snapshot deletions.
    let index = build(pruned.clone()).await?;
    let retained = if deletion.is_some() {
        let mut retained = RoaringBitmap::new();
        if let Some(last) = source_rows.checked_sub(1) {
            let last = u32::try_from(last).map_err(|_| {
                Error::corrupt_file_named(
                    &fragment.id.to_string(),
                    "row-ID source exceeds the physical offset domain".to_owned(),
                )
            })?;
            retained.insert_range(..=last);
        }
        match pruned.as_ref() {
            DeletionVector::Bitmap(bitmap) => retained -= bitmap,
            DeletionVector::Set(set) => {
                for &offset in set {
                    retained.remove(offset);
                }
            }
            DeletionVector::NoDeletions => {}
        }
        Some(retained)
    } else {
        None
    };
    Ok(PreparedFragment {
        lookup: Some(PreparedLookup::Index(Arc::new(index))),
        span,
        deletion,
        source_rows,
        is_range_only,
        retained,
    })
}

fn record_matches(
    row_ids: &[u64],
    found: &mut [Option<RowAddress>],
    addresses: Vec<Option<RowAddress>>,
) -> Result<()> {
    debug_assert_eq!(row_ids.len(), found.len(), "candidate output slice length");
    debug_assert_eq!(
        row_ids.len(),
        addresses.len(),
        "fragment lookup result length"
    );
    for ((row_id, found), address) in row_ids.iter().zip(found).zip(addresses) {
        if let Some(address) = address
            && found.replace(address).is_some()
        {
            return Err(Error::internal(format!(
                "row id index corrupt: stable row id {row_id} is live in multiple fragments"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt64Type};
    use lance_core::cache::CacheKey;
    use lance_table::rowids::RowIdSequence;
    use lance_table::rowids::version::RowDatasetVersionSequence;
    use lance_table::transaction::{Operation, Transaction};
    use rstest::rstest;

    use super::*;
    use crate::dataset::rowids::{
        RowLineage, get_row_id_index, place_row_lineage, row_ids_to_row_addrs,
    };
    use crate::dataset::write::CommitBuilder;
    use crate::dataset::{DatasetRuntimeConfig, ProjectionRequest, WriteParams};
    use crate::session::Session;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    async fn scan_address(dataset: &Dataset, value: i32) -> RowAddress {
        let mut scan = dataset.scan();
        scan.with_row_address()
            .filter(&format!("i = {value}"))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), 1);
        RowAddress::from(
            batch[lance_core::ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .value(0),
        )
    }

    fn cold_dataset(mut dataset: Dataset, capacity: usize, metadata_capacity: usize) -> Dataset {
        let session = Arc::new(Session::new(
            capacity,
            metadata_capacity,
            dataset.session().store_registry(),
        ));
        dataset.index_cache = Arc::new(session.index_cache.for_dataset(&dataset.table_state.uri));
        dataset.table_state.metadata_cache = Arc::new(
            session
                .metadata_cache()
                .for_dataset(&dataset.table_state.uri),
        );
        dataset
            .table_state
            .set_session(session.table_session.clone());
        dataset.session = session;
        dataset
    }

    async fn shuffled_dataset(spilled: bool, overlapping: bool) -> Dataset {
        let mut dataset = super::super::cache::tests::dataset(false).await;
        if spilled {
            dataset
                .update_config([
                    (super::super::SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                    (super::super::INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
                ])
                .await
                .unwrap();
        }
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        for (number, fragment) in fragments.iter_mut().enumerate() {
            let lineage = RowLineage {
                row_ids: RowIdSequence::try_from_iter((0..10).map(|offset| {
                    if overlapping {
                        ((number * 10 + offset) as u64 * 7) % 40
                    } else {
                        (number * 10 + (offset * 3) % 10) as u64
                    }
                }))
                .unwrap(),
                created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
                last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
            };
            place_row_lineage(&dataset, &lineage)
                .await
                .unwrap()
                .apply(fragment);
        }
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap()
    }

    async fn large_shuffled_dataset() -> Dataset {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(1),
                FragmentRowCount::from(4096),
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: 4096,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset
            .update_config([
                (super::super::SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (super::super::INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
        let lineage = RowLineage {
            row_ids: RowIdSequence::try_from_iter((0..4096).map(|i| (i * 2053) % 4096)).unwrap(),
            created_at: RowDatasetVersionSequence::from_uniform_row_count(4096, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(4096, 1),
        };
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        place_row_lineage(&dataset, &lineage)
            .await
            .unwrap()
            .apply(&mut fragments[0]);
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        dataset
    }

    #[tokio::test]
    async fn warm_deleted_fragment_rebuilds_and_reuses_the_smaller_lookup() {
        let mut dataset = cold_dataset(large_shuffled_dataset().await, 1 << 20, 0);
        let old = dataset.clone();
        let fragment_id = dataset.manifest.fragments[0].id as u32;
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, &dataset.manifest.fragments[0]).unwrap(),
            deletion: None,
        };
        let ids = [0, 80, 2053, 4096, 0];
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            [Some(0), Some(16), Some(1), None, Some(0)]
                .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
        );
        let initial = dataset.index_cache.get_with_key(&key).await.unwrap();
        let initial_bytes = initial.index().unwrap().deep_size_of();
        dataset.delete("i = 3").await.unwrap();
        resolve_row_ids(&dataset, &ids, true).await.unwrap();
        let lightly_deleted = dataset.clone();
        dataset.delete("i % 16 != 0").await.unwrap();
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            [Some(0), Some(16), None, None, Some(0)]
                .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
        );
        let pruned_key = PreparedRowIdFragmentKey {
            deletion: deletion_identity(&dataset, &dataset.manifest.fragments[0], true).unwrap(),
            ..key
        };
        let compacted = dataset.index_cache.get_with_key(&pruned_key).await.unwrap();
        assert!(
            compacted.index().unwrap().deep_size_of() * 4 < initial_bytes,
            "a resident lookup must release most deleted mappings"
        );
        let first_deleted = dataset.clone();
        dataset.delete("i = 16").await.unwrap();
        let fragment = &dataset.manifest.fragments[0];
        load_deletions(
            &dataset,
            fragment,
            deletion_identity(&dataset, fragment, true)
                .unwrap()
                .unwrap(),
        )
        .await
        .unwrap();
        let charged_before = dataset.index_cache.size_bytes().await;
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            [Some(0), None, None, None, Some(0)]
                .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "one more deletion must not reread the source after a major rebuild"
        );
        let next = cached_fragment(
            &dataset,
            fragment,
            &PreparedRowIdFragmentKey {
                deletion: deletion_identity(&dataset, fragment, true).unwrap(),
                ..key
            },
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(
            compacted.index().unwrap(),
            next.index().unwrap()
        ));
        let alias_charge = dataset.index_cache.size_bytes().await - charged_before;
        assert!(
            alias_charge < 256,
            "snapshot aliases must not charge the shared mapping twice"
        );
        dataset.delete("i % 32 != 0").await.unwrap();
        let fragment = &dataset.manifest.fragments[0];
        let final_key = PreparedRowIdFragmentKey {
            deletion: deletion_identity(&dataset, fragment, true).unwrap(),
            ..key
        };
        resolve_row_ids(&dataset, &[0, 160], true).await.unwrap();
        let final_map = dataset.index_cache.get_with_key(&final_key).await.unwrap();
        assert!(!Arc::ptr_eq(&compacted, &final_map));
        assert_eq!(final_map.retained.as_ref().unwrap().len(), 128);
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&lightly_deleted, &[2053], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(fragment_id, 1))]
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "an older snapshot must reuse a compatible resident source mapping"
        );
        assert_eq!(
            resolve_row_ids(&first_deleted, &[80], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(fragment_id, 16))]
        );
        assert_eq!(
            resolve_row_ids(&old, &[2053], true).await.unwrap().unwrap(),
            vec![Some(RowAddress::new_from_parts(fragment_id, 1))]
        );
        let reclaimed = Arc::downgrade(&final_map);
        drop(final_map);
        dataset.index_cache.clear().await;
        assert!(
            reclaimed.upgrade().is_none(),
            "weak aliases must not retain evicted mappings"
        );
    }

    #[tokio::test]
    async fn cold_deleted_fragment_fits_the_live_mapping_budget() {
        let mut dataset = large_shuffled_dataset().await;
        dataset.delete("i % 16 != 0").await.unwrap();
        let fragment = dataset.manifest.fragments[0].id as u32;
        let dataset = cold_dataset(dataset, 4096, 0);
        let ids = [0, 80, 4096, 2053, 0];
        let expected = [
            Some(RowAddress::new_from_parts(fragment, 0)),
            Some(RowAddress::new_from_parts(fragment, 16)),
            None,
            None,
            Some(RowAddress::new_from_parts(fragment, 0)),
        ];
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        let before = dataset.table_state.object_store.io_stats_snapshot();
        for _ in 0..3 {
            assert_eq!(
                resolve_row_ids(&dataset, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                expected
            );
        }
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "a cold deleted fragment must retain its live lookup in the small cache"
        );
        assert!(dataset.index_cache.size_bytes().await <= 4096);
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spilled(true)]
    #[tokio::test]
    async fn pruned_lookup_does_not_hide_rows_after_restore(#[case] spilled: bool) {
        let mut dataset = cold_dataset(shuffled_dataset(spilled, true).await, 1 << 20, 0);
        let mut restored = dataset.clone();
        resolve_row_ids(&dataset, &[0, 7, 17, 27, 37], true)
            .await
            .unwrap();
        dataset.delete("i % 10 != 0").await.unwrap();
        assert_eq!(
            resolve_row_ids(&dataset, &[0, 7, 17, 27, 37], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                Some(RowAddress::new_from_parts(0, 0)),
                None,
                None,
                None,
                None
            ]
        );
        restored.restore().await.unwrap();
        restored.delete("i % 10 != 1").await.unwrap();
        let ids = [7, 37, 27, 17, 7, 0, u64::MAX];
        let expected = [Some(0), Some(1), Some(2), Some(3), Some(0), None, None]
            .map(|fragment| fragment.map(|fragment| RowAddress::new_from_parts(fragment, 1)));
        for _ in 0..2 {
            let (before, after) = tokio::join!(
                resolve_row_ids(&dataset, &ids, true),
                resolve_row_ids(&restored, &ids, true)
            );
            assert_eq!(after.unwrap().unwrap(), expected);
            assert_eq!(
                before.unwrap().unwrap(),
                [
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(RowAddress::new_from_parts(0, 0)),
                    None
                ]
            );
        }
        let batch = restored
            .take_rows(
                &ids,
                ProjectionRequest::from_columns(["i"], restored.schema()),
            )
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[1, 11, 21, 31, 1]
        );
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spilled(true)]
    #[tokio::test]
    async fn distinct_ids_and_batches_reuse_fragment_lookups(#[case] spilled: bool) {
        let dataset = cold_dataset(shuffled_dataset(spilled, false).await, 1 << 20, 1 << 20);
        let expected_7 = scan_address(&dataset, 9).await;
        let expected_31 = scan_address(&dataset, 37).await;
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &[7], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_7)]
        );
        let after = dataset.table_state.object_store.io_stats_snapshot();
        if spilled {
            assert!(after.read_bytes > before.read_bytes);
        }
        let first_key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, &dataset.manifest.fragments[0]).unwrap(),
            deletion: None,
        };
        let first = dataset.index_cache.get_with_key(&first_key).await.unwrap();
        assert_eq!(
            resolve_row_ids(&dataset, &[4], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(
                dataset.manifest.fragments[0].id as u32,
                8
            ))]
        );
        assert!(Arc::ptr_eq(
            &first,
            &dataset.index_cache.get_with_key(&first_key).await.unwrap()
        ));
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            after.read_bytes
        );
        assert_eq!(
            resolve_row_ids(&dataset, &[31], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_31)]
        );
        assert!(
            dataset
                .index_cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: dataset.manifest.version,
                    with_deletions: true,
                    e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
                })
                .await
                .is_none()
        );
        let batch = dataset
            .take_rows(
                &[31, 7, 31],
                ProjectionRequest::from_columns(["i"], dataset.schema()),
            )
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[37, 9, 37]
        );
        assert!(
            dataset
                .index_cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: dataset.manifest.version,
                    with_deletions: true,
                    e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
                })
                .await
                .is_none(),
            "a batch must reuse fragment lookups without forcing a complete map"
        );
    }

    #[rstest]
    #[case::two(2)]
    #[case::lane(32)]
    #[case::large(1000)]
    #[tokio::test]
    async fn batches_preserve_physical_addresses_order_and_missing(
        #[case] count: usize,
        #[values(false, true)] spilled: bool,
        #[values(false, true)] overlapping: bool,
    ) {
        let dataset = cold_dataset(
            shuffled_dataset(spilled, overlapping).await,
            1 << 20,
            1 << 20,
        );
        let ids: Vec<_> = (0..count)
            .map(|position| (position * 17 % 41) as u64)
            .collect();
        // Invert the fixture's mathematical permutation, independently of the
        // reverse index and without a scan that could warm its metadata.
        let expected: Vec<_> = ids
            .iter()
            .map(|&id| {
                if id >= 40 {
                    return None;
                }
                let physical = if overlapping {
                    (id * 23) % 40
                } else {
                    (id / 10) * 10 + (id % 10 * 7) % 10
                };
                Some(RowAddress::new_from_parts(
                    dataset.manifest.fragments[physical as usize / 10].id as u32,
                    physical as u32 % 10,
                ))
            })
            .collect();
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        // Repeated batches reuse the prepared fragment working set.
        // Subsequent requests must reuse either that view or fragment state.
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
        let batch = dataset
            .take_rows(
                &ids,
                ProjectionRequest::from_columns(["i"], dataset.schema()),
            )
            .await
            .unwrap();
        let physical: Vec<_> = expected
            .into_iter()
            .flatten()
            .map(|address| address.fragment_id() as i32 * 10 + address.row_offset() as i32)
            .collect();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            physical
        );
    }

    #[rstest]
    #[case::between_representations(false)]
    #[case::admission_boundary(true)]
    #[tokio::test]
    async fn fragment_working_set_serves_batches_below_complete_index_capacity(
        #[case] admission_boundary: bool,
    ) {
        const ROWS: usize = 1024;
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(4),
                FragmentRowCount::from(ROWS as u32),
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: ROWS,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset
            .update_config([
                (super::super::SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (super::super::INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        for (number, fragment) in fragments.iter_mut().enumerate() {
            let lineage = RowLineage {
                row_ids: RowIdSequence::try_from_iter(
                    (0..ROWS).map(|offset| (offset * 4 + number) as u64),
                )
                .unwrap(),
                created_at: RowDatasetVersionSequence::from_uniform_row_count(ROWS as u64, 1),
                last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(ROWS as u64, 1),
            };
            place_row_lineage(&dataset, &lineage)
                .await
                .unwrap()
                .apply(fragment);
        }
        let transaction = Transaction::new_from_version(
            dataset.manifest.version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        let ids = [7, 17, 31, 1000];
        let expected = ids.map(|id| {
            Some(RowAddress::new_from_parts(
                dataset.manifest.fragments[id as usize % 4].id as u32,
                id as u32 / 4,
            ))
        });
        let whole = cold_dataset(dataset.clone(), 1 << 20, 1 << 20);
        let complete = get_row_id_index(&whole).await.unwrap().unwrap();
        let full_bytes = whole.index_cache.size_bytes().await;
        assert!(full_bytes > 0);
        drop(complete);
        let fragments = cold_dataset(dataset.clone(), 1 << 20, 1 << 20);
        assert_eq!(
            resolve_row_ids(&fragments, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        let fragment_bytes = fragments.index_cache.size_bytes().await;
        // Sorted per-fragment IDs have contiguous physical offsets. Their
        // dense union needs interleaved addresses, so its representation grows.
        assert!(
            fragment_bytes < full_bytes,
            "fixture must have a larger complete view"
        );
        let budget = if admission_boundary {
            full_bytes - 1
        } else {
            (fragment_bytes + full_bytes) / 2
        };
        let dataset = cold_dataset(dataset, budget, 1 << 20);
        for _ in 0..4 {
            assert_eq!(
                resolve_row_ids(&dataset, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                expected
            );
        }
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "a complete view that cannot enter the cache must not cause repeated source reconstruction"
        );
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spilled(true)]
    #[tokio::test]
    async fn repeated_overlapping_batch_keeps_fragment_only_working_set(
        #[case] spilled: bool,
        #[values(true, false)] has_etag: bool,
    ) {
        let mut dataset = cold_dataset(shuffled_dataset(spilled, true).await, 1 << 20, 1 << 20);
        if !has_etag {
            dataset.table_state.manifest_location.e_tag = None;
        }
        let ids = [7, 17, 31, 7, u64::MAX];
        let expected = ids.map(|id| {
            (id < 40).then(|| {
                let physical = id * 23 % 40;
                RowAddress::new_from_parts(
                    dataset.manifest.fragments[physical as usize / 10].id as u32,
                    physical as u32 % 10,
                )
            })
        });
        for _ in 0..2 {
            assert_eq!(
                resolve_row_ids(&dataset, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                expected
            );
        }
        let (cache, e_tag) = dataset
            .table_state
            .row_visibility_cache(&dataset.manifest, &dataset.index_cache);
        assert!(
            cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: dataset.manifest.version,
                    with_deletions: true,
                    e_tag,
                })
                .await
                .is_none()
        );
        let before = dataset.table_state.object_store.io_stats_snapshot();
        let results =
            futures::future::join_all((0..4).map(|_| resolve_row_ids(&dataset, &ids, true))).await;
        for result in results {
            assert_eq!(result.unwrap().unwrap(), expected);
        }
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spilled(true)]
    #[tokio::test]
    async fn cold_same_fragment_batch_prepares_only_its_candidate(#[case] spilled: bool) {
        let dataset = cold_dataset(shuffled_dataset(spilled, false).await, 1 << 20, 1 << 20);
        let ids = [7, 4, 7, 9, u64::MAX, 2];
        let fragment_id = dataset.manifest.fragments[0].id as u32;
        let expected = [Some(9), Some(8), Some(9), Some(3), None, Some(4)]
            .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)));
        assert_eq!(
            resolve_row_ids(&dataset, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        for (position, fragment) in dataset.manifest.fragments.iter().enumerate() {
            let key = PreparedRowIdFragmentKey {
                source: sequence_identity(&dataset, fragment).unwrap(),
                deletion: None,
            };
            assert_eq!(
                dataset.index_cache.get_with_key(&key).await.is_some(),
                position == 0
            );
        }
        assert!(
            dataset
                .index_cache
                .get_with_key(&crate::session::index_caches::RowIdIndexKey {
                    version: dataset.manifest.version,
                    with_deletions: true,
                    e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
                })
                .await
                .is_none()
        );
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &[9, 4, 2], true)
                .await
                .unwrap()
                .unwrap(),
            vec![expected[3], expected[1], expected[5]]
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
    }

    #[tokio::test]
    async fn bounds_survive_lookup_eviction_without_retaining_prepared_state() {
        let dataset = cold_dataset(shuffled_dataset(true, false).await, 1 << 20, 1 << 20);
        let expected = RowAddress::new_from_parts(dataset.manifest.fragments[0].id as u32, 9);
        assert_eq!(
            resolve_row_ids(&dataset, &[7], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected)]
        );
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, &dataset.manifest.fragments[0]).unwrap(),
            deletion: None,
        };
        let cached = dataset.index_cache.get_with_key(&key).await.unwrap();
        let view = Arc::downgrade(cached.index().unwrap());
        assert!(view.upgrade().is_some());
        drop(cached);
        let mut spans = Vec::new();
        for fragment in dataset.manifest.fragments.iter() {
            let span_key = RowIdFragmentSpanKey {
                source: sequence_identity(&dataset, fragment).unwrap(),
            };
            spans.push((
                span_key,
                dataset
                    .table_state
                    .metadata_cache
                    .get_with_key(&span_key)
                    .await
                    .unwrap(),
            ));
        }
        // Measure the next fragment with no cached file footers, then retain
        // only bounds. Small spilled arrays can otherwise hide in footers.
        let uncached = cold_dataset(dataset.clone(), 0, 0);
        let before = dataset.table_state.object_store.io_stats_snapshot();
        read_row_id_sequence(&uncached, &dataset.manifest.fragments[3])
            .await
            .unwrap();
        let source_bytes = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_bytes
            - before.read_bytes;
        assert!(source_bytes > 0);
        dataset.table_state.metadata_cache.clear().await;
        for (key, span) in spans {
            dataset
                .table_state
                .metadata_cache
                .insert_with_key(&key, span)
                .await;
        }
        dataset.index_cache.clear().await;
        assert!(view.upgrade().is_none());
        let before = dataset.table_state.object_store.io_stats_snapshot();
        // ID31 is in another fragment; immutable bounds rule out fragment0
        // even after its prepared lookup has been reclaimed.
        let result = resolve_row_ids(&dataset, &[31, 34, 31], true)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            result,
            [7, 8, 7].map(|offset| Some(RowAddress::new_from_parts(
                dataset.manifest.fragments[3].id as u32,
                offset
            )))
        );
        assert!(dataset.index_cache.get_with_key(&key).await.is_none());
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes
                - before.read_bytes,
            source_bytes
        );
    }

    #[tokio::test]
    async fn resident_candidates_avoid_additional_reads_under_pressure() {
        let dataset = shuffled_dataset(true, true).await;
        let fragment = &dataset.manifest.fragments[3];
        let sequence = Arc::new(read_row_id_sequence(&dataset, fragment).await.unwrap());
        let span = sequence.row_id_range();
        let source = FragmentRowIdIndex {
            fragment_id: fragment.id as u32,
            row_id_sequence: sequence,
            deletion_vector: Arc::new(DeletionVector::default()),
        };
        let index = RowIdIndex::new(&[source]).unwrap();
        let index = Arc::new(index);
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, fragment).unwrap(),
            deletion: deletion_identity(&dataset, fragment, true).unwrap(),
        };
        let prepared = Arc::new(PreparedFragment {
            lookup: Some(PreparedLookup::Index(index)),
            span,
            deletion: key.deletion,
            source_rows: 10,
            is_range_only: false,
            retained: None,
        });
        // Measure the real cache charge, including the current entry overhead.
        let sizing_session = Session::new(1 << 20, 0, dataset.session().store_registry());
        let sizing_cache = sizing_session
            .index_cache
            .for_dataset(&dataset.table_state.uri);
        sizing_cache.insert_with_key(&key, prepared.clone()).await;
        assert!(sizing_cache.get_with_key(&key).await.is_some());
        let weight = sizing_cache.size_bytes().await;
        drop(sizing_cache);
        drop(sizing_session);
        // QuickCache also limits entry admission to about 97% of a shard.
        // This budget admits either unit while still excluding both together.
        let capacity = weight * 3 / 2;
        let dataset = cold_dataset(dataset, capacity, 0);
        let expected_7 = scan_address(&dataset, 1).await;
        let expected_31 = scan_address(&dataset, 33).await;
        // Measure the three source misses independently of the resolver. The
        // zero-capacity metadata cache keeps this the same physical read path.
        let before = dataset.table_state.object_store.io_stats_snapshot();
        for fragment in &dataset.manifest.fragments[..3] {
            read_row_id_sequence(&dataset, fragment).await.unwrap();
        }
        let source_bytes = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_bytes
            - before.read_bytes;
        assert!(source_bytes > 0);
        dataset.index_cache.insert_with_key(&key, prepared).await;
        assert!(dataset.index_cache.get_with_key(&key).await.is_some());
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &[31, 7, 31], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_31), Some(expected_7), Some(expected_31)]
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes
                - before.read_bytes,
            source_bytes
        );
        assert!(dataset.index_cache.size_bytes().await <= capacity);
        let occupancy = dataset
            .index_cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Approximate)
            .await
            .by_type
            .unwrap()
            .occupancy
            .unwrap();
        let lookup_entries = occupancy
            .types
            .iter()
            .find(|entry| entry.type_name == PreparedRowIdFragmentKey::stable_type_id())
            .map_or(0, |entry| entry.num_entries);
        assert!(lookup_entries < dataset.manifest.fragments.len() as u64);
        // A later request must rebuild only what is absent, while preserving
        // answers even if this budget cannot retain both fragment lookups.
        assert_eq!(
            resolve_row_ids(&dataset, &[7], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_7)]
        );
        assert!(dataset.index_cache.size_bytes().await <= capacity);
        let occupancy = dataset
            .index_cache
            .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Approximate)
            .await
            .by_type
            .unwrap()
            .occupancy
            .unwrap();
        let lookup_entries = occupancy
            .types
            .iter()
            .find(|entry| entry.type_name == PreparedRowIdFragmentKey::stable_type_id())
            .map_or(0, |entry| entry.num_entries);
        assert!(lookup_entries < dataset.manifest.fragments.len() as u64);
    }

    #[rstest]
    #[case::duplicate_live(false)]
    #[case::deleted_old_copy(true)]
    #[tokio::test]
    async fn all_fragment_candidates_validate_live_copies(#[case] deleted_old: bool) {
        let mut dataset = super::super::cache::tests::dataset(false).await;
        let expected = scan_address(&dataset, 17).await;
        if deleted_old {
            dataset.delete("i = 7").await.unwrap();
        }
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        let lineage = RowLineage {
            row_ids: RowIdSequence::from(0..10),
            created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
        };
        place_row_lineage(&dataset, &lineage)
            .await
            .unwrap()
            .apply(&mut fragments[1]);
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        dataset = cold_dataset(dataset, 1 << 20, 1 << 20);
        let result = resolve_row_ids(&dataset, &[7, 17, 7, u64::MAX], true).await;
        if deleted_old {
            assert_eq!(
                result.unwrap().unwrap(),
                vec![Some(expected), None, Some(expected), None]
            );
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Internal { .. }));
            assert!(error.to_string().contains("live in multiple fragments"));
        }
    }

    #[tokio::test]
    async fn fragment_answers_follow_deletions_and_old_snapshots() {
        let old = cold_dataset(
            super::super::cache::tests::dataset(true).await,
            1 << 20,
            1 << 20,
        );
        let expected_7 = scan_address(&old, 7).await;
        let expected_31 = scan_address(&old, 31).await;
        assert_eq!(
            resolve_row_ids(&old, &[7], true).await.unwrap().unwrap(),
            vec![Some(expected_7)]
        );
        // Write through another session so the old reader's resident fragment
        // states survive. Rebind the new snapshot to that shared read session.
        let mut current = cold_dataset(old.clone(), 1 << 20, 1 << 20);
        current.delete("i = 7").await.unwrap();
        current.index_cache = old.index_cache.clone();
        current.table_state.metadata_cache = old.table_state.metadata_cache.clone();
        current.session = old.session();
        assert!(7 < current.manifest.next_row_id);
        assert_eq!(
            resolve_row_ids(&current, &[7, 31, 7, u64::MAX], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, Some(expected_31), None, None]
        );
        let before = current.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&current, &[31], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_31)]
        );
        let after_distinct = current.table_state.object_store.io_stats_snapshot();
        assert_eq!(after_distinct.read_bytes, before.read_bytes);
        assert_eq!(
            resolve_row_ids(&current, &[31], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected_31)]
        );
        assert_eq!(
            resolve_row_ids(&old, &[7], true).await.unwrap().unwrap(),
            vec![Some(expected_7)]
        );
        assert_eq!(
            current
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            after_distinct.read_bytes
        );
        let batch = current
            .take_rows(
                &[7, 31, 7],
                ProjectionRequest::from_columns(["i"], current.schema()),
            )
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[31]
        );
    }

    #[tokio::test]
    async fn concurrent_distinct_requests_share_preparation_and_release_evicted_lookups() {
        let dataset = cold_dataset(shuffled_dataset(true, true).await, 1 << 20, 1 << 20);
        let expected_7 = scan_address(&dataset, 1).await;
        let expected_31 = scan_address(&dataset, 33).await;
        let before = dataset.table_state.object_store.io_stats_snapshot();
        for fragment in dataset.manifest.fragments.iter() {
            read_row_id_sequence(&dataset, fragment).await.unwrap();
        }
        let source_bytes = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_bytes
            - before.read_bytes;
        let before = dataset.table_state.object_store.io_stats_snapshot();
        let (first, other) = tokio::join!(
            resolve_row_ids(&dataset, &[7], true),
            resolve_row_ids(&dataset, &[31], true)
        );
        assert_eq!(first.unwrap().unwrap(), vec![Some(expected_7)]);
        assert_eq!(other.unwrap().unwrap(), vec![Some(expected_31)]);
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes
                - before.read_bytes,
            source_bytes
        );
        let fragment = dataset
            .manifest
            .fragments
            .iter()
            .find(|fragment| fragment.id == u64::from(expected_7.fragment_id()))
            .unwrap();
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, fragment).unwrap(),
            deletion: deletion_identity(&dataset, fragment, true).unwrap(),
        };
        let cached = dataset.index_cache.get_with_key(&key).await.unwrap();
        let held = cached.clone();
        let weak = Arc::downgrade(held.index().unwrap());
        let complete = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert_eq!(
            complete.get_many(&[7, 31]).unwrap(),
            vec![Some(expected_7), Some(expected_31)]
        );
        assert_eq!(held.index().unwrap().get(7).unwrap(), Some(expected_7));
        dataset.index_cache.clear().await;
        drop(cached);
        assert!(
            weak.upgrade().is_some(),
            "active readers survive cache eviction"
        );
        drop(held);
        assert!(
            weak.upgrade().is_none(),
            "the preparation registry must not retain an evicted lookup"
        );
        assert!(dataset.index_cache.size_bytes().await <= 1 << 20);
    }

    #[tokio::test]
    async fn resident_queries_do_not_wait_for_unrelated_builds() {
        let dataset = cold_dataset(shuffled_dataset(true, false).await, 1 << 20, 1 << 20);
        let expected = RowAddress::new_from_parts(dataset.manifest.fragments[0].id as u32, 9);
        assert_eq!(
            resolve_row_ids(&dataset, &[7], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(expected)]
        );
        let registry = &dataset.session.row_id_fragment_registry;
        let fragment = &dataset.manifest.fragments[3];
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, fragment).unwrap(),
            deletion: deletion_identity(&dataset, fragment, true).unwrap(),
        };
        let cold = registry
            .for_fragment(dataset.index_cache.namespace(), &key)
            .unwrap();
        let _cold_guard = cold.lock().await;
        let pending = resolve_row_ids(&dataset, &[31], true);
        tokio::pin!(pending);
        tokio::select! {
            result = &mut pending => panic!("cold query unexpectedly completed: {result:?}"),
            _ = tokio::task::yield_now() => {}
        }
        let before = dataset.table_state.object_store.io_stats_snapshot();
        let result = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            resolve_row_ids(&dataset, &[7], true),
        )
        .await
        .expect("resident query must not wait for unrelated builds")
        .unwrap()
        .unwrap();
        assert_eq!(result, vec![Some(expected)]);
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
    }

    #[tokio::test]
    async fn oversized_preparation_is_shared_only_by_active_callers() {
        let dataset = cold_dataset(shuffled_dataset(true, false).await, 0, 0);
        let fragment = &dataset.manifest.fragments[0];
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&dataset, fragment).unwrap(),
            deletion: deletion_identity(&dataset, fragment, true).unwrap(),
        };
        let held = prepare_shared(&dataset, fragment, &key, &[7])
            .await
            .unwrap();
        // Expired unrelated builds trigger registry cleanup. The completed
        // lookup still held by this reader must remain shareable without a cache.
        for id in 0_u128..512 {
            let unrelated = PreparedRowIdFragmentKey {
                source: InternalCacheKey::from_bytes(id.to_le_bytes()),
                deletion: None,
            };
            drop(
                dataset
                    .session
                    .row_id_fragment_registry
                    .for_fragment(dataset.index_cache.namespace(), &unrelated)
                    .unwrap(),
            );
        }
        let before = dataset.table_state.object_store.io_stats_snapshot();
        let other = prepare_shared(&dataset, fragment, &key, &[7])
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&held, &other));
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
        let weak = Arc::downgrade(&held);
        drop(other);
        drop(held);
        assert!(weak.upgrade().is_none());
        assert_eq!(dataset.index_cache.size_bytes().await, 0);
    }

    #[tokio::test]
    async fn active_fragment_preparation_respects_cache_identity() {
        // Disable admission so sharing requires the active preparation registry.
        let dataset = cold_dataset(super::super::cache::tests::dataset(false).await, 0, 0);
        let session = dataset.session();
        let prepare = async |session| {
            let dataset = dataset
                .reconfigure(DatasetRuntimeConfig {
                    session: Some(Arc::new(session)),
                    ..Default::default()
                })
                .await
                .unwrap();
            let fragment = &dataset.manifest.fragments[0];
            let key = PreparedRowIdFragmentKey {
                source: sequence_identity(&dataset, fragment).unwrap(),
                deletion: None,
            };
            let prepared = prepare_shared(&dataset, fragment, &key, &[0])
                .await
                .unwrap();
            assert!(prepared.lookup.is_some());
            prepared
        };

        let known = prepare(session.with_cache_identity(Some("first"))).await;
        let same = prepare(session.with_cache_identity(Some("first"))).await;
        let other = prepare(session.with_cache_identity(Some("second"))).await;
        assert!(Arc::ptr_eq(&known, &same));
        assert!(!Arc::ptr_eq(&known, &other));

        let unknown = session.with_cache_identity(None);
        let another_unknown = session.with_cache_identity(None);
        let active = prepare(unknown.clone()).await;
        let clone = prepare(unknown.clone()).await;
        let independent = prepare(another_unknown.clone()).await;
        assert!(Arc::ptr_eq(&active, &clone));
        assert!(!Arc::ptr_eq(&active, &independent));

        let nested = prepare(unknown.with_cache_identity(Some("first"))).await;
        let other_nested = prepare(another_unknown.with_cache_identity(Some("first"))).await;
        assert!(!Arc::ptr_eq(&nested, &known));
        assert!(!Arc::ptr_eq(&nested, &active));
        assert!(!Arc::ptr_eq(&nested, &other_nested));
    }

    #[tokio::test]
    async fn concurrent_deletion_modes_preserve_their_public_contracts() {
        let mut dataset = super::super::cache::tests::dataset(true).await;
        let expected = scan_address(&dataset, 7).await;
        dataset.delete("i = 7").await.unwrap();
        let dataset = cold_dataset(dataset, 1 << 20, 1 << 20);
        let (live, physical) = tokio::join!(
            resolve_row_ids(&dataset, &[7], true),
            get_row_id_index_with(&dataset, false)
        );
        assert_eq!(live.unwrap().unwrap(), vec![None]);
        assert_eq!(physical.unwrap().unwrap().get(7).unwrap(), Some(expected));
        assert_eq!(
            resolve_row_ids(&dataset, &[7], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None]
        );
    }

    #[tokio::test]
    async fn allocation_bound_rejects_only_out_of_range_requests_without_io() {
        let dataset = super::super::cache::tests::dataset(true).await;
        let bound = dataset.manifest.next_row_id;
        let before = dataset.table_state.object_store.io_stats_snapshot();
        for ids in [vec![bound, bound], vec![bound, u64::MAX], vec![]] {
            assert_eq!(
                resolve_row_ids(&dataset, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                vec![None; ids.len()]
            );
        }
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_iops,
            before.read_iops
        );
        let expected = scan_address(&dataset, 7).await;
        assert_eq!(
            resolve_row_ids(&dataset, &[bound, 7, bound], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, Some(expected), None]
        );
    }

    #[rstest]
    #[case::visible_rows(true)]
    #[case::ignore_deletions(false)]
    #[tokio::test]
    async fn duplicate_ids_in_one_array_do_not_trigger_a_deletion_retry(
        #[case] with_deletions: bool,
    ) {
        let mut dataset = super::super::cache::tests::dataset(false).await;
        dataset.delete("i = 0").await.unwrap();
        // An update writes its replacement into another fragment. This invalid
        // array repeats an ID inside one fragment; hiding the first copy with
        // a deletion must not turn a source-build error into a successful retry.
        let mut fragments = dataset.manifest.fragments.as_ref().clone();
        // Keep a descending pair so the infallible constructor preserves the
        // invalid duplicates in an Array instead of choosing a range encoding.
        let row_ids = [0, 0, 3, 2, 4, 5, 6, 7, 8, 9];
        let sequence = RowIdSequence::from(row_ids.as_slice());
        assert!(matches!(sequence.segments(), [U64Segment::Array(_)]));
        let lineage = RowLineage {
            row_ids: sequence,
            created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
        };
        place_row_lineage(&dataset, &lineage)
            .await
            .unwrap()
            .apply(&mut fragments[0]);
        let transaction = Transaction::new_from_version(
            dataset.version().version,
            Operation::Merge {
                fragments,
                schema: dataset.schema().clone(),
                preserves_nullability: true,
            },
        );
        let dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        let stored = read_row_id_sequence(&dataset, &dataset.manifest.fragments[0])
            .await
            .unwrap();
        assert_eq!(stored.iter().collect::<Vec<_>>(), row_ids);
        let error = resolve_row_ids(&dataset, &[0], with_deletions)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(
            error
                .to_string()
                .contains("stable row id 0 has multiple physical positions")
        );
    }

    #[rstest]
    #[case::shared("i % 10 = 1")]
    #[case::pruned("i % 10 != 0")]
    #[tokio::test]
    async fn preparation_reuses_cached_deletions(#[case] predicate: &str) {
        let mut dataset = shuffled_dataset(false, true).await;
        dataset.delete(predicate).await.unwrap();
        let dataset = cold_dataset(dataset, 1 << 20, 0);
        for fragment in dataset.manifest.fragments.iter() {
            if let Some(identity) = deletion_identity(&dataset, fragment, true).unwrap() {
                load_deletions(&dataset, fragment, identity).await.unwrap();
            }
        }
        let before = dataset.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &[0], true)
                .await
                .unwrap()
                .unwrap(),
            [Some(RowAddress::new_from_parts(0, 0))]
        );
        assert_eq!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "preparing inline mappings must reuse the already cached deletion vectors"
        );
    }

    #[tokio::test]
    async fn stable_id_resolution_shares_external_deletion_vector_with_fragment_reads() {
        let mut written = super::super::cache::tests::dataset(false).await;
        written.delete("i = 1 OR i = 11").await.unwrap();
        let dataset = cold_dataset(written.clone(), 1 << 20, 1 << 20);
        let fragment = dataset.get_fragment(0).unwrap();
        let metadata = fragment.metadata();
        assert!(metadata.deletion_file.as_ref().unwrap().inline.is_none());

        let store = &dataset.table_state.object_store;
        let before = store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&dataset, &[2, 1, 40], true)
                .await
                .unwrap()
                .unwrap(),
            [Some(RowAddress::new_from_parts(0, 2)), None, None]
        );
        let resolved = store.io_stats_snapshot();
        assert_eq!(resolved.read_iops - before.read_iops, 1);

        let identity = deletion_identity(&dataset, metadata, true)
            .unwrap()
            .unwrap();
        let from_resolver = load_deletions(&dataset, metadata, identity).await.unwrap();
        let from_fragment = fragment.get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(store.io_stats_snapshot().read_iops, resolved.read_iops);
        assert!(Arc::ptr_eq(&from_resolver, &from_fragment));

        let dataset = cold_dataset(written, 1 << 20, 1 << 20);
        let fragment = dataset.get_fragment(0).unwrap();
        let metadata = fragment.metadata();
        let identity = deletion_identity(&dataset, metadata, true)
            .unwrap()
            .unwrap();
        let store = &dataset.table_state.object_store;
        let before = store.io_stats_snapshot();
        let (from_resolver, from_fragment) = tokio::try_join!(
            load_deletions(&dataset, metadata, identity),
            fragment.get_deletion_vector(),
        )
        .unwrap();
        assert_eq!(store.io_stats_snapshot().read_iops - before.read_iops, 1);
        assert!(Arc::ptr_eq(&from_resolver, &from_fragment.unwrap()));
    }

    #[rstest]
    #[case::inline(false)]
    #[case::spilled(true)]
    #[tokio::test]
    async fn shuffled_fragments_reuse_unchanged_sources_after_append_and_delete(
        #[case] spilled: bool,
    ) {
        let mut current = cold_dataset(shuffled_dataset(spilled, true).await, 1 << 20, 1 << 20);
        let old = current.clone();
        let ids = [9, 23, 9, u64::MAX];
        let expected = [
            Some(RowAddress::new_from_parts(0, 7)),
            Some(RowAddress::new_from_parts(0, 9)),
            Some(RowAddress::new_from_parts(0, 7)),
            None,
        ];
        assert_eq!(
            resolve_row_ids(&old, &ids, true).await.unwrap().unwrap(),
            expected
        );
        let batch = arrow_array::record_batch!(("i", Int32, [40, 41])).unwrap();
        current
            .append(
                arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
        let before = current.table_state.object_store.io_stats_snapshot();
        assert_eq!(
            resolve_row_ids(&current, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            current
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes,
            "append must preserve prepared shuffled fragment lookups"
        );
        let batch = current
            .take_rows(
                &[9, 23, 9, 40],
                ProjectionRequest::from_columns(["i"], current.schema()),
            )
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[7, 9, 7, 40]
        );
        current.delete("i = 7").await.unwrap();
        let changed = current
            .manifest
            .fragments
            .iter()
            .find(|f| f.deletion_file.is_some())
            .unwrap();
        let before = current.table_state.object_store.io_stats_snapshot();
        let file = changed.deletion_file.as_ref().unwrap();
        lance_table::io::deletion::read_deletion_file(
            changed.id,
            file,
            &current.table_view().dataset_dir_for_deletion(file).unwrap(),
            current.object_store(file.base_id).await.unwrap().as_ref(),
        )
        .await
        .unwrap();
        let deletion_bytes = current
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_bytes
            - before.read_bytes;
        let before = current.table_state.object_store.io_stats_snapshot();
        let deleted = [None, expected[1], None, None];
        assert_eq!(
            resolve_row_ids(&current, &ids, true)
                .await
                .unwrap()
                .unwrap(),
            deleted
        );
        assert_eq!(
            current
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes
                - before.read_bytes,
            deletion_bytes,
            "a deletion must read only visibility, never the unchanged row-ID source"
        );
        let before = current.table_state.object_store.io_stats_snapshot();
        for _ in 0..3 {
            assert_eq!(
                resolve_row_ids(&old, &ids, true).await.unwrap().unwrap(),
                expected
            );
            assert_eq!(
                resolve_row_ids(&current, &ids, true)
                    .await
                    .unwrap()
                    .unwrap(),
                deleted
            );
        }
        assert_eq!(
            current
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_bytes,
            before.read_bytes
        );
    }

    fn encode_inline_ranges(ranges: &[Range<u64>]) -> lance_table::format::InlineRowIds {
        use prost::Message;
        let pb_seq = lance_table::format::pb::RowIdSequence {
            segments: ranges
                .iter()
                .map(|r| lance_table::format::pb::U64Segment {
                    segment: Some(lance_table::format::pb::u64_segment::Segment::Range(
                        lance_table::format::pb::u64_segment::Range {
                            start: r.start,
                            end: r.end,
                        },
                    )),
                })
                .collect(),
        };
        lance_table::format::InlineRowIds::from(pb_seq.encode_to_vec())
    }

    fn inline_deletion_file(
        deleted_offsets: impl IntoIterator<Item = u32>,
    ) -> lance_table::format::DeletionFile {
        let bitmap: RoaringBitmap = deleted_offsets.into_iter().collect();
        let num_deleted = bitmap.len() as usize;
        let mut encoded = Vec::new();
        bitmap.serialize_into(&mut encoded).unwrap();
        lance_table::format::DeletionFile {
            read_version: 1,
            id: 77,
            file_type: lance_table::format::DeletionFileType::Bitmap,
            num_deleted_rows: Some(num_deleted),
            base_id: None,
            path: None,
            inline: Some(encoded.into()),
        }
    }

    #[tokio::test]
    async fn inline_wire_intra_fragment_duplicate_preserves_stock_pruning_semantics() {
        // 4,096 even IDs + trailing duplicate ID 42 (~40 KiB > INLINE_PREPARE_BYTES)
        let mut ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        ranges.push(42..43);
        let inline = encode_inline_ranges(&ranges);
        assert!(inline.len() > INLINE_PREPARE_BYTES);

        let base = super::super::cache::tests::dataset(false).await;
        let make_ds = |deletion: Option<lance_table::format::DeletionFile>| {
            let mut ds = cold_dataset(base.clone(), 4 << 20, 4 << 20);
            let mut frag = ds.manifest.fragments[0].clone();
            frag.row_id_meta = Some(RowIdMeta::Inline(inline.clone()));
            frag.physical_rows = Some(4097);
            frag.deletion_file = deletion;
            Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![frag]);
            Arc::make_mut(&mut ds.manifest).next_row_id = 10_000;
            ds
        };

        // Case A: 0 deletions -> querying unrelated ID 2 still errors at build time.
        let ds_none = make_ds(None);
        let err = resolve_row_ids(&ds_none, &[2], true).await.unwrap_err();
        assert!(
            matches!(err, Error::Internal { .. }) && err.to_string().contains("multiple"),
            "expected duplicate physical position error, got {err:?}"
        );

        // Case B: single deletion on duplicate copy (< 50% pruning threshold) -> still errors.
        let ds_one = make_ds(Some(inline_deletion_file([4096])));
        let err = resolve_row_ids(&ds_one, &[2, 42], true).await.unwrap_err();
        assert!(
            matches!(err, Error::Internal { .. }) && err.to_string().contains("multiple"),
            "below pruning threshold must keep unpruned duplicate error, got {err:?}"
        );

        // Case C: offsets 2048..=4096 deleted (2,049 / 4,097 >= 50%) -> stock prunes first,
        // removing trailing duplicate 42, so querying 2 and 42 succeeds.
        let ds_pruned = make_ds(Some(inline_deletion_file(2048..=4096)));
        assert_eq!(
            resolve_row_ids(&ds_pruned, &[2, 42], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                Some(RowAddress::new_from_parts(0, 1)),
                Some(RowAddress::new_from_parts(0, 21)),
            ]
        );
    }

    #[tokio::test]
    async fn inline_wire_cross_fragment_update_vs_live_duplicate() {
        let ranges0: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let ranges1: Vec<Range<u64>> = (0..4096u64)
            .map(|i| {
                let id = if i == 100 { 42 } else { 20_000 + i * 2 };
                id..id + 1
            })
            .collect();
        let inline0 = encode_inline_ranges(&ranges0);
        let inline1 = encode_inline_ranges(&ranges1);
        assert!(inline0.len() > INLINE_PREPARE_BYTES && inline1.len() > INLINE_PREPARE_BYTES);

        let base = super::super::cache::tests::dataset(false).await;
        let build_ds = |delete_old: bool| {
            let mut ds = cold_dataset(base.clone(), 4 << 20, 4 << 20);
            let mut f0 = ds.manifest.fragments[0].clone();
            f0.id = 0;
            f0.row_id_meta = Some(RowIdMeta::Inline(inline0.clone()));
            f0.physical_rows = Some(4096);
            f0.deletion_file = delete_old.then(|| inline_deletion_file([21]));
            let mut f1 = ds.manifest.fragments[1].clone();
            f1.id = 1;
            f1.row_id_meta = Some(RowIdMeta::Inline(inline1.clone()));
            f1.physical_rows = Some(4096);
            f1.deletion_file = None;
            Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0, f1]);
            Arc::make_mut(&mut ds.manifest).next_row_id = 40_000;
            ds
        };

        // Valid cross-fragment update: old copy deleted in f0, live copy in f1 at offset 100.
        let valid = build_ds(true);
        assert_eq!(
            resolve_row_ids(&valid, &[2, 42], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                Some(RowAddress::new_from_parts(0, 1)),
                Some(RowAddress::new_from_parts(1, 100)),
            ]
        );
        // Confirm both fragments actually used InlineRangeWireIndex.
        for frag in valid.manifest.fragments.iter() {
            let key = PreparedRowIdFragmentKey {
                source: sequence_identity(&valid, frag).unwrap(),
                deletion: None,
            };
            let cached = valid.index_cache.get_with_key(&key).await.unwrap();
            assert!(cached.inline_wire().is_some());
        }

        // Corrupt cross-fragment duplicate: both copies live -> Error::Internal.
        let dup = build_ds(false);
        let err = row_ids_to_row_addrs(&dup, &[42, 42]).await.unwrap_err();
        assert!(
            matches!(err, Error::Internal { .. }) && err.to_string().contains("multiple"),
            "expected public lookup to reject two live copies, got {err:?}"
        );
        let err = resolve_row_ids(&dup, &[42], true).await.unwrap_err();
        assert!(
            matches!(err, Error::Internal { .. })
                && err.to_string().contains("live in multiple fragments"),
            "expected cross-fragment duplicate error, got {err:?}"
        );
    }

    #[tokio::test]
    async fn deletion_error_boundary_and_single_range_metadata_validation() {
        // 1. Large inline wire index with missing external deletion file:
        //    - span-interior hole (3) errors
        //    - exact hit (42) errors
        //    - span-exterior miss (9_999) succeeds once span is known
        let ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let inline = encode_inline_ranges(&ranges);
        let base = super::super::cache::tests::dataset(false).await;
        let missing_del = lance_table::format::DeletionFile {
            read_version: 1,
            id: 999,
            file_type: lance_table::format::DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        };
        let mut ds = cold_dataset(base.clone(), 4 << 20, 4 << 20);
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(inline.clone()));
        f0.physical_rows = Some(4096);
        f0.deletion_file = Some(missing_del.clone());
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 20_000;

        // Span-exterior miss (9_999 > 8_190): succeeds without reading missing deletion file.
        assert_eq!(
            resolve_row_ids(&ds, &[9_999], true).await.unwrap().unwrap(),
            vec![None]
        );
        // Span-interior hole (3 in 0..=8190): must load deletion file and error.
        assert!(resolve_row_ids(&ds, &[3], true).await.is_err());
        // Exact hit (42): must load deletion file and error.
        assert!(resolve_row_ids(&ds, &[42], true).await.is_err());

        // 2. Single-Range fast path: valid base + missing deletion object on span-exterior miss
        //    succeeds without I/O; unknown base_id returns InvalidInput even on span-exterior miss.
        let mut ds_valid_base = cold_dataset(base.clone(), 4 << 20, 4 << 20);
        let mut sf = ds_valid_base.manifest.fragments[0].clone();
        sf.id = 0;
        sf.row_id_meta = Some(RowIdMeta::Inline(encode_inline_ranges(&[0..10])));
        sf.physical_rows = Some(10);
        sf.deletion_file = Some(missing_del.clone());
        Arc::make_mut(&mut ds_valid_base.manifest).fragments = Arc::new(vec![sf.clone()]);
        Arc::make_mut(&mut ds_valid_base.manifest).next_row_id = 100;
        assert_eq!(
            row_ids_to_row_addrs(&ds_valid_base, &[50; 256])
                .await
                .unwrap(),
            [None; 256]
        );
        // The bulk fallback reads all deletion metadata when building the complete index.
        assert!(
            row_ids_to_row_addrs(&ds_valid_base, &[50; 257])
                .await
                .is_err()
        );
        let err = row_ids_to_row_addrs(&ds_valid_base, &[5])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("_deletions"), "{err:?}");
        assert_eq!(
            resolve_row_ids(&ds_valid_base, &[50], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None]
        );

        let mut ds_bad_base = ds_valid_base.clone();
        let mut bad_del = missing_del;
        bad_del.base_id = Some(404);
        let mut bad_sf = sf.clone();
        bad_sf.deletion_file = Some(bad_del);
        Arc::make_mut(&mut ds_bad_base.manifest).fragments = Arc::new(vec![bad_sf]);
        let err = resolve_row_ids(&ds_bad_base, &[50], true)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("base_id 404"),
            "unknown base_id on single-Range span-exterior miss must fail, got {err:?}"
        );

        // 3. Single-Range fast path with corrupt duplicate ROW_ID_FIELD_ID lineage carrier files
        //    must still fail on span-exterior miss.
        let mut ds_bad_carrier = ds_valid_base.clone();
        let mut dup_sf = sf;
        dup_sf.deletion_file = None;
        let mut carrier1 = dup_sf.files[0].clone();
        carrier1.fields = Arc::from([ROW_ID_FIELD_ID]);
        carrier1.column_indices = Arc::from([0]);
        let mut carrier2 = carrier1.clone();
        carrier2.path = "dup_carrier.lance".to_owned();
        dup_sf.files = vec![carrier1, carrier2];
        Arc::make_mut(&mut ds_bad_carrier.manifest).fragments = Arc::new(vec![dup_sf]);
        assert!(resolve_row_ids(&ds_bad_carrier, &[50], true).await.is_err());
    }

    #[tokio::test]
    async fn inline_wire_cache_entry_holds_no_manifest_or_bytes_reference() {
        let ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let inline = encode_inline_ranges(&ranges);
        assert!(inline.len() > INLINE_PREPARE_BYTES);

        let base = super::super::cache::tests::dataset(false).await;
        // metadata_cache = 0 ensures the manifest is not retained by metadata cache.
        let mut ds = cold_dataset(base, 4 << 20, 0);
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(inline));
        f0.physical_rows = Some(4096);
        f0.deletion_file = None;
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 10_000;

        let index_cache = ds.index_cache.clone();
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&ds, &ds.manifest.fragments[0]).unwrap(),
            deletion: None,
        };
        assert_eq!(
            resolve_row_ids(&ds, &[42], true).await.unwrap().unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 21))]
        );
        let cached = index_cache.get_with_key(&key).await.unwrap();
        assert!(cached.inline_wire().is_some());
        // Dropping Dataset releases the Arc<Manifest> even while PreparedFragment stays cached.
        let manifest_weak = Arc::downgrade(&ds.manifest);
        drop(ds);
        assert!(
            manifest_weak.upgrade().is_none(),
            "cached InlineRangeWireIndex must not retain Manifest or InlineRowIds bytes"
        );
        assert!(cached.deep_size_of() > 0);
    }

    #[tokio::test]
    async fn inline_wire_accepts_non_minimal_field_key_above_prepare_threshold() {
        let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let canonical = encode_inline_ranges(&ranges);
        assert!(canonical.len() > INLINE_PREPARE_BYTES);
        assert_eq!(canonical[0], 0x0a);
        let mut padded = Vec::with_capacity(canonical.len() + 1);
        padded.extend_from_slice(&[0x8a, 0x00]);
        padded.extend_from_slice(&canonical[1..]);

        let expected_seq = lance_table::rowids::read_row_ids(&padded).unwrap();
        assert_eq!(expected_seq.len(), 4_096);

        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 0);
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(padded.into()));
        f0.physical_rows = Some(4_096);
        f0.deletion_file = None;
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 10_000;

        let ids = [0u64, 2, 42, 4_096, 8_190, 8_191];
        let got = resolve_row_ids(&ds, &ids, true).await.unwrap().unwrap();
        assert_eq!(
            got,
            vec![
                Some(RowAddress::new_from_parts(0, 0)),
                Some(RowAddress::new_from_parts(0, 1)),
                Some(RowAddress::new_from_parts(0, 21)),
                Some(RowAddress::new_from_parts(0, 2048)),
                Some(RowAddress::new_from_parts(0, 4095)),
                None,
            ]
        );
    }

    #[tokio::test]
    async fn dataset_inline_take_matches_oracle_on_bitmap_and_sorted_array_batches() {
        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);

        // Fragment 0: RangeWithBitmap over 0..1000 with 10% deleted + 1% updated (90, 190, ...).
        let mut seq0 = RowIdSequence::from(0..1000);
        let dels0: Vec<u32> = (0..1000u32)
            .filter(|i| i % 100 < 10 || i % 100 == 90)
            .collect();
        seq0.mask(dels0).unwrap();
        // Fragment 1: SortedArray of the 10 updated row IDs spanning 90..990.
        let seq1 = RowIdSequence::try_from_iter((0..10u64).map(|k| k * 100 + 90)).unwrap();

        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&seq0).into(),
        ));
        f0.physical_rows = Some(seq0.len() as usize);
        f0.deletion_file = None;

        let mut f1 = ds.manifest.fragments[1].clone();
        f1.id = 1;
        f1.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&seq1).into(),
        ));
        f1.physical_rows = Some(seq1.len() as usize);
        f1.deletion_file = None;

        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0, f1]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 2000;

        let oracle_ds = cold_dataset(ds.clone(), 4 << 20, 4 << 20);
        let oracle = get_row_id_index_with(&oracle_ds, true)
            .await
            .unwrap()
            .unwrap();

        // Single-row cold takes (bitmap hit, bitmap hole, updated SortedArray hit, missing).
        for id in [0u64, 10, 90, 555, 990, 1500] {
            let got = try_resolve_inline_take_row_ids(&ds, &[id], true)
                .await
                .unwrap()
                .expect("compact inline bitmap + sorted-array snapshot must hit wire fast path");
            assert_eq!(got, vec![oracle.get(id).unwrap()], "id={id}");
        }

        // 100-row batch with out-of-order IDs, duplicates, holes, and missing IDs.
        let batch_ids: Vec<u64> = (0..100u64)
            .rev()
            .map(|i| if i % 10 == 0 { 90 } else { i * 11 })
            .collect();
        let got = try_resolve_inline_take_row_ids(&ds, &batch_ids, true)
            .await
            .unwrap()
            .expect("100-row batch must hit wire fast path");
        assert_eq!(got, oracle.get_many(&batch_ids).unwrap());
    }

    #[tokio::test]
    async fn dataset_inline_take_preserves_metadata_errors_and_manifest_view_isolation() {
        let mut base = super::super::cache::tests::dataset(false).await;
        let table_dir = tempfile::tempdir().unwrap();
        let base = base
            .deep_clone(table_dir.path().to_str().unwrap(), base.version_id(), None)
            .await
            .unwrap();
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);

        let mut seq0 = RowIdSequence::from(0..100);
        // Interior holes keep declared bounds 0..=99 while omitting id 5.
        seq0.mask([5, 15, 25]).unwrap();
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&seq0).into(),
        ));
        f0.physical_rows = Some(97);
        f0.deletion_file = Some(lance_table::format::DeletionFile {
            read_version: 1,
            id: 777,
            file_type: lance_table::format::DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: Some(404),
            path: None,
            inline: None,
        });
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0.clone()]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 500;

        // Out-of-bounds IDs (>= next_row_id) must short-circuit before fragment
        // metadata validation, matching `resolve_row_ids`.
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[500, 501], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, None]
        );

        // Unknown base_id must still error even on an in-bounds span-exterior miss.
        let err = super::super::resolve_take_row_ids(&ds, &[250], true)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("base_id 404"),
            "unexpected error: {err:?}"
        );

        // Missing deletion file must error on span-interior bitmap hole (id=5 in 0..=99).
        let mut ds_missing_del = cold_dataset(ds.clone(), 4 << 20, 4 << 20);
        let mut f0_missing = f0.clone();
        f0_missing.deletion_file.as_mut().unwrap().base_id = None;
        Arc::make_mut(&mut ds_missing_del.manifest).fragments = Arc::new(vec![f0_missing]);
        assert!(
            super::super::resolve_take_row_ids(&ds_missing_del, &[5], true)
                .await
                .is_err()
        );

        // Duplicate ROW_ID_FIELD_ID carrier must still error on span-exterior miss.
        let mut ds_dup_carrier = cold_dataset(ds.clone(), 4 << 20, 4 << 20);
        let mut f0_dup = f0;
        f0_dup.deletion_file = None;
        let mut c1 = f0_dup.files[0].clone();
        c1.fields = Arc::from([ROW_ID_FIELD_ID]);
        c1.column_indices = Arc::from([0]);
        let mut c2 = c1.clone();
        c2.path = "dup_carrier.lance".to_owned();
        f0_dup.files = vec![c1, c2];
        Arc::make_mut(&mut ds_dup_carrier.manifest).fragments = Arc::new(vec![f0_dup]);
        assert!(
            super::super::resolve_take_row_ids(&ds_dup_carrier, &[250], true)
                .await
                .is_err()
        );

        // Shared-session manifest views with different base_paths must use distinct deletion vectors.
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let store_local = lance_io::object_store::ObjectStore::local();
        let path_a = object_store::path::Path::from_absolute_path(dir_a.path()).unwrap();
        let path_b = object_store::path::Path::from_absolute_path(dir_b.path()).unwrap();
        let del_a = lance_table::io::deletion::write_deletion_file(
            &path_a,
            0,
            1,
            &DeletionVector::from_iter([0u32]), // deletes row_id 0
            &store_local,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        let del_b = lance_table::io::deletion::write_deletion_file(
            &path_b,
            0,
            1,
            &DeletionVector::from_iter([1u32]), // deletes row_id 1
            &store_local,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        // Give both directories the identical deletion filename (`del_a.id`)
        // with distinct deletion bitmaps.
        std::fs::rename(
            dir_b
                .path()
                .join(lance_table::io::deletion::relative_deletion_file_path(
                    0, &del_b,
                )),
            dir_b
                .path()
                .join(lance_table::io::deletion::relative_deletion_file_path(
                    0, &del_a,
                )),
        )
        .unwrap();

        let mut view_a = cold_dataset(ds_missing_del.clone(), 4 << 20, 4 << 20);
        let mut f_a = view_a.manifest.fragments[0].clone();
        f_a.deletion_file = Some(lance_table::format::DeletionFile {
            base_id: Some(1),
            ..del_a
        });
        Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(vec![f_a]);
        Arc::make_mut(&mut view_a.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                dir_a.path().to_str().unwrap().to_owned(),
                None,
                true,
            ),
        );

        // View B shares the exact same session, index_cache, version, and e_tag,
        // differing only in `base_paths[1]`.
        let mut view_b = view_a.clone();
        Arc::make_mut(&mut view_b.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                dir_b.path().to_str().unwrap().to_owned(),
                None,
                true,
            ),
        );

        assert_eq!(
            super::super::resolve_take_row_ids(&view_a, &[0, 500, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, None, Some(RowAddress::new_from_parts(0, 1))]
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&view_b, &[0, 500, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 0)), None, None]
        );

        // Pre-warming full `RowIdIndex` on both views in the shared session must
        // keep their `base_paths`-qualified deletion vectors isolated too.
        let _ = get_row_id_index(&view_a).await.unwrap().unwrap();
        let _ = get_row_id_index(&view_b).await.unwrap().unwrap();
        assert_eq!(
            super::super::resolve_take_row_ids(&view_a, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, Some(RowAddress::new_from_parts(0, 1))]
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&view_b, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 0)), None]
        );
    }

    #[tokio::test]
    async fn dataset_ignore_deletions_uses_declared_bitmap_bounds_for_overlap() {
        use prost::Message;
        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);
        // Fragment 0 declares RangeWithBitmap 10..13 with endpoint hole at 10 (contains 11, 12).
        let seq0_bytes = lance_table::format::pb::RowIdSequence {
            segments: vec![lance_table::format::pb::U64Segment {
                segment: Some(
                    lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                        lance_table::format::pb::u64_segment::RangeWithBitmap {
                            start: 10,
                            end: 13,
                            bitmap: vec![0b0000_0110],
                        },
                    ),
                ),
            }],
        }
        .encode_to_vec();
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(seq0_bytes.into()));
        f0.physical_rows = Some(2);
        f0.deletion_file = Some(inline_deletion_file([0u32])); // deletes offset 0 (row_id 11)

        let mut f1 = ds.manifest.fragments[0].clone();
        f1.id = 1;
        f1.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&RowIdSequence::from(10..11)).into(),
        ));
        f1.physical_rows = Some(1);
        f1.deletion_file = None;

        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0, f1]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 100;

        // Declared bounds (10..=12 vs 10..=10) overlap at 10, so `with_deletions = false`
        // must still filter deleted row_id 11 in fragment 0, matching `resolve_row_ids`.
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[11], false)
                .await
                .unwrap()
                .unwrap(),
            vec![None]
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[12], false)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 1))]
        );
    }

    #[tokio::test]
    async fn dataset_warm_tail_point_take_above_segment_cap_uses_inline_wire_index() {
        // 4,096 ascending Range segments (> INLINE_WIRE_LOOKUP_MAX_SEGMENTS = 512)
        // must fall back to `resolve_row_ids` and populate `InlineRangeWireIndex`.
        let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
        let inline = encode_inline_ranges(&ranges);
        assert!(inline.len() > INLINE_PREPARE_BYTES);

        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(inline));
        f0.physical_rows = Some(4_096);
        f0.deletion_file = None;
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 10_000;

        let tail_id = 4_095 * 2;
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[tail_id], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 4_095))]
        );
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(&ds, &ds.manifest.fragments[0]).unwrap(),
            deletion: None,
        };
        let cached = ds.index_cache.get_with_key(&key).await.unwrap();
        assert!(
            cached.inline_wire().is_some(),
            "fragments above INLINE_WIRE_LOOKUP_MAX_SEGMENTS must use InlineRangeWireIndex"
        );
    }

    #[tokio::test]
    async fn dataset_warm_merged_group_preserves_ignore_deletions_and_view_isolation() {
        use crate::session::index_caches::SnapshotRowIdRouteKey;
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema as ArrowSchema};

        // Build 66 fragments (> GROUP_OVERLAP_THRESHOLD = 64):
        // - Fragments 0..65 overlap in ID space (interleaved SortedArray) to trigger MergedSourceGroup.
        // - Fragment 65 is a disjoint Range(100_000..100_010) with row offset 0 (row_id 100_000) deleted.
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10))],
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.path().to_str().unwrap(),
            Some(crate::dataset::WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let store_local = lance_io::object_store::ObjectStore::local();
        let path_a = object_store::path::Path::from_absolute_path(dir_a.path()).unwrap();
        let path_b = object_store::path::Path::from_absolute_path(dir_b.path()).unwrap();
        let del_a = lance_table::io::deletion::write_deletion_file(
            &path_a,
            65,
            1,
            &DeletionVector::from_iter([0u32]), // deletes row_id 100_000 in view A
            &store_local,
            7,
        )
        .await
        .unwrap()
        .unwrap();
        let del_b = lance_table::io::deletion::write_deletion_file(
            &path_b,
            65,
            1,
            &DeletionVector::from_iter([1u32]), // deletes row_id 100_001 in view B
            &store_local,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        std::fs::rename(
            dir_b
                .path()
                .join(lance_table::io::deletion::relative_deletion_file_path(
                    65, &del_b,
                )),
            dir_b
                .path()
                .join(lance_table::io::deletion::relative_deletion_file_path(
                    65, &del_a,
                )),
        )
        .unwrap();

        let template = ds.manifest.fragments[0].clone();
        let mut fragments = Vec::with_capacity(66);
        for f in 0..66usize {
            let mut frag = template.clone();
            frag.id = f as u64;
            if f < 65 {
                let ids: Vec<u64> = (0..8u64).map(|o| o * 65 + f as u64).collect();
                let seq = RowIdSequence::try_from_iter(ids).unwrap();
                frag.row_id_meta = Some(RowIdMeta::Inline(
                    lance_table::rowids::write_row_ids(&seq).into(),
                ));
                frag.physical_rows = Some(8);
                frag.deletion_file = None;
            } else {
                let seq = RowIdSequence::from(100_000..100_010);
                frag.row_id_meta = Some(RowIdMeta::Inline(
                    lance_table::rowids::write_row_ids(&seq).into(),
                ));
                frag.physical_rows = Some(10);
                frag.deletion_file = Some(lance_table::format::DeletionFile {
                    base_id: Some(1),
                    ..del_a.clone()
                });
            }
            fragments.push(frag);
        }
        let mut view_a = cold_dataset(ds, 16 << 20, 16 << 20);
        Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(fragments);
        Arc::make_mut(&mut view_a.manifest).next_row_id = 200_000;
        Arc::make_mut(&mut view_a.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                dir_a.path().to_str().unwrap().to_owned(),
                None,
                true,
            ),
        );

        // Warm the MergedSourceGroup route on view_a.
        assert_eq!(
            resolve_row_ids(&view_a, &[0, 100_000, 100_001], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                Some(RowAddress::new_from_parts(0, 0)),
                None,
                Some(RowAddress::new_from_parts(65, 1)),
            ]
        );

        // Assert the SnapshotRowIdRoute is resident in view_a's row_visibility_cache.
        let (route_cache_a, e_tag_a) = view_a
            .table_state
            .row_visibility_cache(&view_a.manifest, &view_a.index_cache);
        assert!(
            route_cache_a
                .get_with_key(&SnapshotRowIdRouteKey {
                    version: view_a.manifest.version,
                    e_tag: e_tag_a.unwrap_or_default(),
                })
                .await
                .is_some(),
            "MergedSourceGroup route must be resident before checking warm take guards"
        );

        // Guard 1: `ignore_deletions` (`with_deletions = false`) point take on
        // disjoint fragment 65 must NOT reuse the deletion-filtering group and
        // must return the physical address of deleted row 100_000.
        assert_eq!(
            super::super::resolve_take_row_ids(&view_a, &[100_000], false)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(65, 0))]
        );

        // Guard 2: A second manifest view sharing `(version, e_tag)` and session
        // with different `base_paths[1]` must NOT reuse view_a's route/deletions.
        let mut view_b = view_a.clone();
        Arc::make_mut(&mut view_b.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                dir_b.path().to_str().unwrap().to_owned(),
                None,
                true,
            ),
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&view_b, &[100_000, 100_001], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(65, 0)), None]
        );
    }

    #[tokio::test]
    async fn dataset_cross_bucket_manifest_views_isolate_base_object_stores() {
        #[derive(Debug)]
        struct MultiBucketMemoryProvider {
            buckets: std::collections::HashMap<String, lance_io::object_store::ObjectStore>,
        }

        #[lance_derive::async_trait]
        impl lance_io::object_store::ObjectStoreProvider for MultiBucketMemoryProvider {
            async fn new_store(
                &self,
                base_path: url::Url,
                _params: &lance_io::object_store::ObjectStoreParams,
            ) -> Result<lance_io::object_store::ObjectStore> {
                let host = base_path.host_str().unwrap_or_default();
                self.buckets
                    .get(host)
                    .cloned()
                    .ok_or_else(|| Error::invalid_input(format!("unknown mock bucket {host}")))
            }

            fn calculate_object_store_prefix(
                &self,
                url: &url::Url,
                _storage_options: Option<&std::collections::HashMap<String, String>>,
            ) -> Result<String> {
                Ok(format!("mockbucket${}", url.host_str().unwrap_or_default()))
            }
        }

        let store_a = lance_io::object_store::ObjectStore::memory();
        let store_b = lance_io::object_store::ObjectStore::memory();
        let root = object_store::path::Path::from("root");

        let del_a = lance_table::io::deletion::write_deletion_file(
            &root,
            0,
            1,
            &DeletionVector::from_iter([0u32]), // deletes offset 0 in bucket-a
            &store_a,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        let del_b = lance_table::io::deletion::write_deletion_file(
            &root,
            0,
            1,
            &DeletionVector::from_iter([1u32]), // deletes offset 1 in bucket-b
            &store_b,
            0,
        )
        .await
        .unwrap()
        .unwrap();
        // Store bucket-b's deletion vector at the exact same object key as bucket-a.
        let src_b = lance_table::io::deletion::deletion_file_path(&root, 0, &del_b);
        let dst_b = lance_table::io::deletion::deletion_file_path(&root, 0, &del_a);
        store_b.copy(&src_b, &dst_b).await.unwrap();

        let base = super::super::cache::tests::dataset(false).await;
        let registry = Arc::new(lance_io::object_store::ObjectStoreRegistry::default());
        registry.insert(
            "mockbucket",
            Arc::new(MultiBucketMemoryProvider {
                buckets: [
                    ("bucket-a".to_owned(), store_a),
                    ("bucket-b".to_owned(), store_b),
                ]
                .into_iter()
                .collect(),
            }),
        );
        let session = Arc::new(Session::new(4 << 20, 4 << 20, registry));
        let mut view_a = base;
        view_a.index_cache = Arc::new(session.index_cache.for_dataset(&view_a.table_state.uri));
        view_a.table_state.metadata_cache = Arc::new(
            session
                .metadata_cache()
                .for_dataset(&view_a.table_state.uri),
        );
        view_a
            .table_state
            .set_session(session.table_session.clone());
        view_a.session = session;
        view_a.table_state.base_store_params = Some(Arc::new(std::collections::HashMap::from([
            ("mockbucket://bucket-a/root".to_owned(), Default::default()),
            ("mockbucket://bucket-b/root".to_owned(), Default::default()),
        ])));

        let mut seq0 = RowIdSequence::from(0..10);
        seq0.mask([5]).unwrap(); // RangeWithHoles so Dataset wire path exercises deletions
        let mut f0 = view_a.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&seq0).into(),
        ));
        f0.physical_rows = Some(9);
        f0.deletion_file = Some(lance_table::format::DeletionFile {
            base_id: Some(1),
            ..del_a
        });
        Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(vec![f0]);
        Arc::make_mut(&mut view_a.manifest).next_row_id = 100;
        Arc::make_mut(&mut view_a.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                "mockbucket://bucket-a/root".to_owned(),
                None,
                true,
            ),
        );

        // Clone shares TableState::base_object_stores, metadata_cache, and session.
        let mut view_b = view_a.clone();
        Arc::make_mut(&mut view_b.manifest).base_paths.insert(
            1,
            lance_table::format::BasePath::new(
                1,
                "mockbucket://bucket-b/root".to_owned(),
                None,
                true,
            ),
        );

        // Cold reads on both views must resolve distinct bucket stores.
        assert_eq!(
            super::super::resolve_take_row_ids(&view_a, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, Some(RowAddress::new_from_parts(0, 1))]
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&view_b, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 0)), None]
        );

        // Pre-warming full RowIdIndex on both views must also stay isolated.
        let _ = get_row_id_index(&view_a).await.unwrap().unwrap();
        let _ = get_row_id_index(&view_b).await.unwrap().unwrap();
        assert_eq!(
            super::super::resolve_take_row_ids(&view_a, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![None, Some(RowAddress::new_from_parts(0, 1))]
        );
        assert_eq!(
            super::super::resolve_take_row_ids(&view_b, &[0, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 0)), None]
        );
    }

    #[tokio::test]
    async fn dataset_warm_row_id_index_honors_next_row_id_upper_bound() {
        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);
        let mut f0 = ds.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&RowIdSequence::from(0..3)).into(),
        ));
        f0.physical_rows = Some(3);
        f0.deletion_file = None;
        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0]);
        // Exclusive upper bound is 2, even though the fragment contains 0..3.
        Arc::make_mut(&mut ds.manifest).next_row_id = 2;

        // Cold path filters id 2 out while preserving order.
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[2, 0, 2, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                None,
                Some(RowAddress::new_from_parts(0, 0)),
                None,
                Some(RowAddress::new_from_parts(0, 1)),
            ]
        );

        // Pre-warmed full RowIdIndex must return the exact same result.
        let _ = get_row_id_index(&ds).await.unwrap().unwrap();
        assert_eq!(
            super::super::resolve_take_row_ids(&ds, &[2, 0, 2, 1], true)
                .await
                .unwrap()
                .unwrap(),
            vec![
                None,
                Some(RowAddress::new_from_parts(0, 0)),
                None,
                Some(RowAddress::new_from_parts(0, 1)),
            ]
        );
    }

    #[tokio::test]
    async fn dataset_ignore_deletions_bitmap_snapshot_preserves_overlapping_missing_deletion_error()
    {
        use prost::Message;
        let base = super::super::cache::tests::dataset(false).await;
        let mut ds = cold_dataset(base, 4 << 20, 4 << 20);
        let bitmap_bytes = lance_table::format::pb::RowIdSequence {
            segments: vec![lance_table::format::pb::U64Segment {
                segment: Some(
                    lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                        lance_table::format::pb::u64_segment::RangeWithBitmap {
                            start: 0,
                            end: 4,
                            bitmap: vec![0b0000_1101], // IDs 0, 2, 3
                        },
                    ),
                ),
            }],
        }
        .encode_to_vec();

        let template = ds.manifest.fragments[0].clone();
        let mut f0 = template.clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(bitmap_bytes.into()));
        f0.physical_rows = Some(3);
        f0.deletion_file = None;

        // Fragment 1 overlaps fragment 0's span and has a missing deletion file.
        let mut f1 = template.clone();
        f1.id = 1;
        f1.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&RowIdSequence::from(1..2)).into(),
        ));
        f1.physical_rows = Some(1);
        f1.deletion_file = Some(lance_table::format::DeletionFile {
            read_version: 1,
            id: 999,
            file_type: lance_table::format::DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        });

        // Fragment 2 is disjoint from fragments 0 and 1.
        let mut f2 = template;
        f2.id = 2;
        f2.row_id_meta = Some(RowIdMeta::Inline(
            lance_table::rowids::write_row_ids(&RowIdSequence::from(100..104)).into(),
        ));
        f2.physical_rows = Some(4);
        f2.deletion_file = None;

        Arc::make_mut(&mut ds.manifest).fragments = Arc::new(vec![f0, f1, f2]);
        Arc::make_mut(&mut ds.manifest).next_row_id = 200;

        // Matches baseline `get_row_id_index_with(ds, false)`: querying disjoint id 100
        // on a bitmap snapshot still loads deletion files for overlapping fragments 0 & 1
        // and surfaces fragment 1's missing deletion file error.
        assert!(
            super::super::resolve_take_row_ids(&ds, &[100], false)
                .await
                .is_err()
        );
    }
}
