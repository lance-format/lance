// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve requested IDs while preserving complete-index lookup semantics.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

use futures::{StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, InternalCacheKey, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_table::format::{Fragment, ROW_ID_FIELD_ID, RowIdMeta};
use lance_table::rowids::prepared::{
    FragmentRowIdSource, PreparedFragment, RowIdBatch, RowIdMatches, SortedRowIds,
    duplicate_live_row_id,
};
use lance_table::rowids::range_map::FragmentRanges;
use lance_table::rowids::{
    is_first_segment_wire_range, lookup_inline_row_ids, parse_single_inline_range,
};

use super::cache::{
    PreparedRowIdFragmentKey, deletion_identity, load_deletions, precompute_inline_digests,
    sequence_identity, validate_deletion_base_id,
};
use super::take::{
    INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS, cached_inline_row_id_spans, try_resolve_point_take_row_id,
};
use super::{get_row_id_index_with_cache, read_row_id_sequence_from_context};
use crate::TableView;
use crate::caches::RowIdIndexKey;

/// Small encoded inline sources need no CPU-pool dispatch to prepare a lookup.
pub(super) const INLINE_PREPARE_BYTES: usize = 16 * 1024;
/// Bound decoded source rows while allowing small fragments to retain remote
/// I/O concurrency. This schedules work; it is not an RSS limit.
const PREPARE_ROW_BUDGET: usize = 192 * 1024 * 1024;
/// A validated view does not retain or charge a second copy of its mapping.
#[derive(Debug)]
pub(super) struct FragmentAlias(Weak<PreparedFragment>);

impl DeepSizeOf for FragmentAlias {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

/// Raw row-ID ranges, independent of deletion visibility and prepared graphs.
#[derive(Clone, Copy, Debug)]
struct RowIdFragmentSpanKey {
    source: InternalCacheKey,
}

impl CacheKey for RowIdFragmentSpanKey {
    type ValueType = FragmentRanges;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("row_id_fragment_span")
    }

    fn type_name() -> &'static str {
        "RowIdFragmentSpan"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-id-fragment-span", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_fixed_bytes(self.source.as_bytes());
    }
}

/// Weak latest-source or validated-snapshot view of a charged fragment mapping.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowIdFragmentAliasKey(pub PreparedRowIdFragmentKey);

impl CacheKey for RowIdFragmentAliasKey {
    type ValueType = FragmentAlias;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("row_id_fragment_alias")
    }

    fn type_name() -> &'static str {
        "RowIdFragmentAlias"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.row-id-fragment-alias", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        self.0.write_key(builder);
    }
}

/// Maximum requested row-ID count handled by [`try_resolve_inline_take_row_ids`]
/// before delegating to the cached per-fragment / full-index path.
const INLINE_DIRECT_TAKE_MAX_IDS: usize = 256;

/// How a take finds rows that neither a cached index nor inline row IDs locate.
///
/// A take that applies deletions uses an already-cached complete index whichever is
/// chosen. Both give the same addresses for a valid table. They differ in what they load
/// and cache, and so in which corruption outside the requested rows they report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowIdLookup {
    /// Index every live row ID of the snapshot. Repeated takes of one snapshot
    /// are fast, but each new version builds a new index.
    CompleteIndex,
    /// Look only in fragments that could hold a requested ID, or in one merged
    /// group where many overlap. The first take also reads the row IDs of every
    /// fragment, and a take after a commit reads only those of new fragments.
    Fragments,
}

/// The live address of each requested ID, or `None` for one with no live row.
///
/// Returns `Ok(None)` when the table has no stable row IDs, where an ID already
/// is an address. Without deletions, a deleted row that no live copy replaces
/// also resolves, and `lookup` has no effect.
pub async fn resolve_take_row_ids(
    view: TableView<'_>,
    row_ids: &[u64],
    with_deletions: bool,
    lookup: RowIdLookup,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if !view.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    if row_ids.is_empty() {
        return Ok(Some(Vec::new()));
    }
    // One ID over plain inline ranges needs no index, however many ranges overlap.
    // `Fragments` with deletions skips this shortcut, which would not report
    // invalid metadata in other fragments.
    if (lookup == RowIdLookup::CompleteIndex || !with_deletions)
        && let [row_id] = *row_ids
        && let Some(address) = try_resolve_point_take_row_id(view, row_id, with_deletions).await?
    {
        return Ok(Some(vec![address]));
    }
    if with_deletions && let Some(addresses) = try_resolve_with_cached_index(view, row_ids).await? {
        return Ok(Some(addresses));
    }
    if with_deletions
        && let Some(addresses) = try_resolve_inline_take_row_ids(view, row_ids).await?
    {
        return Ok(Some(addresses));
    }
    match lookup {
        RowIdLookup::CompleteIndex => {
            resolve_with_complete_index(view, row_ids, with_deletions).await
        }
        RowIdLookup::Fragments => resolve_row_ids(view, row_ids, with_deletions).await,
    }
}

async fn resolve_with_complete_index(
    view: TableView<'_>,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    get_row_id_index_with_cache(&view.to_table(), with_deletions, &view.state.index_cache)
        .await?
        .map(|index| index.get_many(row_ids))
        .transpose()
}

/// Fail unless every requested ID resolved, naming the first ones that did not.
pub fn require_all_row_ids(row_ids: &[u64], resolved: &[Option<RowAddress>]) -> Result<()> {
    let missing = row_ids
        .iter()
        .zip(resolved)
        .filter(|(_, address)| address.is_none())
        .map(|(&id, _)| id)
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "{} of {} requested row IDs are deleted or unknown; first missing: {:?}",
        missing.len(),
        row_ids.len(),
        &missing[..missing.len().min(10)]
    )))
}

/// Resolve from a complete index that applies deletions, if one is already cached
/// for this snapshot. IDs from `next_row_id` up have no row, as in [`resolve_row_ids`].
async fn try_resolve_with_cached_index(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    let (scoped_cache, e_tag) = view
        .state
        .row_visibility_cache(view.manifest, &view.state.index_cache);
    if let Some(index) = scoped_cache
        .get_with_key(&RowIdIndexKey {
            version: view.manifest.version,
            with_deletions: true,
            e_tag,
        })
        .await
    {
        let next_row_id = view.manifest.next_row_id;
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
    Ok(None)
}

/// Fast low-allocation resolution of a small batch from a cached route or bounded
/// inline fragments. It validates the same metadata and applies the same `next_row_id` bound as
/// [`resolve_row_ids`].
///
/// Returns `Ok(None)` when the caller should use its [`RowIdLookup`].
async fn try_resolve_inline_take_row_ids(
    view: TableView<'_>,
    row_ids: &[u64],
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if row_ids.len() > INLINE_DIRECT_TAKE_MAX_IDS {
        return Ok(None);
    }
    // As in `resolve_row_ids`, IDs that were never allocated need no route or
    // fragment validation.
    if row_ids.iter().all(|id| *id >= view.manifest.next_row_id) {
        return Ok(Some(vec![None; row_ids.len()]));
    }

    // Step 1: Reuse an already-cached view-scoped route.
    if let Some(addresses) = super::group::try_resolve_with_cached_route(view, row_ids).await? {
        return Ok(Some(addresses));
    }

    // Step 2: Validate the metadata of every fragment (uncached so
    // shared-session manifest views with distinct `base_paths` never bypass
    // validation).
    let fragments = view.load_all_fragments().await?;
    for fragment in fragments.iter() {
        let _ = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
        validate_deletion_base_id(view, fragment)?;
    }

    // Step 3: Load cached declared-bound spans for eligible inline snapshots.
    let spans = cached_inline_row_id_spans(view).await?;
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
            let fragment = &fragments[span.slot];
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
            let deletion = deletion_identity(view, fragment, true)?;
            let address = offset.map(|off| RowAddress::new_from_parts(fragment.id as u32, off));
            lookups.push(async move {
                let deleted = match deletion {
                    Some(identity) => Some(load_deletions(view, fragment, identity).await?),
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
        let mut candidates =
            futures::stream::iter(lookups).buffer_unordered(view.state.storage.io_parallelism());
        while let Some(candidate) = candidates.try_next().await? {
            if let Some(address) = candidate
                && live.replace(address).is_some()
            {
                return Err(duplicate_live_row_id(row_id));
            }
        }
        return Ok(Some(vec![live]));
    }

    // Small-batch path (`2..=INLINE_DIRECT_TAKE_MAX_IDS` IDs).
    let batch = RowIdBatch::new(row_ids, view.manifest.next_row_id);
    let unique_ids = batch.ids();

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
        let fragment = &fragments[span.slot];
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
        let deletion = deletion_identity(view, fragment, true)?;
        lookups.push(async move {
            let deleted = match deletion {
                Some(identity) => Some(load_deletions(view, fragment, identity).await?),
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

    let mut matches = RowIdMatches::new(&batch);
    let mut loads =
        futures::stream::iter(lookups).buffer_unordered(view.state.storage.io_parallelism());
    while let Some(addresses) = loads.try_next().await? {
        for (u_idx, address) in addresses {
            if let Some(address) = address {
                matches.record(u_idx, address)?;
            }
        }
    }
    Ok(Some(matches.finish()))
}

/// Map stable row IDs to physical row addresses, preserving input order and
/// duplicates. Return `None` when stable row IDs are disabled; otherwise each
/// unknown ID maps to `None`, as do deleted IDs when `with_deletions` is true.
/// Fragment lookups share immutable source mappings across snapshots and apply
/// the requested snapshot's deletions. Ignoring deletions uses the complete-index
/// path instead. Fragment cache identities include the source content and do not
/// require a manifest e-tag.
pub async fn resolve_row_ids(
    view: TableView<'_>,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if !view.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    // Allocation uses an exclusive high-water mark, preserved by clone/restore.
    // It cannot route lower IDs or prove that a partially searched ID is absent.
    if row_ids.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if with_deletions && row_ids.iter().all(|id| *id >= view.manifest.next_row_id) {
        return Ok(Some(vec![None; row_ids.len()]));
    }
    if !with_deletions {
        return resolve_with_complete_index(view, row_ids, with_deletions).await;
    }
    super::group::resolve_with_route(view, row_ids)
        .await
        .map(Some)
}

/// The live address of each requested ID among `fragments`, or `None` for one that is not live
/// in any of them.
///
/// `fragments` need not be the view's own: each is read with the row IDs and deletions its
/// descriptor names. Fragments outside the list are not read, and a copy of a row in one of
/// them is not reported as a duplicate. A fragment listed twice counts once, as last described.
pub async fn resolve_row_ids_in_fragments(
    view: TableView<'_>,
    row_ids: &[u64],
    fragments: &[Fragment],
) -> Result<Vec<Option<RowAddress>>> {
    // `next_row_id` bounds the IDs of the view's own fragments, not of these.
    let batch = RowIdBatch::new(row_ids, u64::MAX);
    let mut matches = RowIdMatches::new(&batch);
    if !batch.ids().is_empty() {
        let by_id: BTreeMap<u64, &Fragment> = fragments.iter().map(|f| (f.id, f)).collect();
        let candidates = by_id.into_values().collect();
        resolve_fragments(view, candidates, batch.ids(), &mut matches).await?;
    }
    Ok(matches.finish())
}

/// Resolve sorted deduplicated `unique_ids` against `candidates`, accumulating
/// live matches into `matches` and rejecting duplicate live IDs across fragments.
pub(super) async fn resolve_fragments(
    view: TableView<'_>,
    candidates: Vec<&Fragment>,
    unique_ids: SortedRowIds<'_>,
    matches: &mut RowIdMatches<'_>,
) -> Result<(usize, usize, usize, usize, usize)> {
    let mut misses = Vec::with_capacity(candidates.len());
    let mut cached_fragments = 0;
    let mut excluded_fragments = 0;
    let mut resident = Vec::new();
    let mut single_range_hits = Vec::new();
    let mut general_fragments = Vec::with_capacity(candidates.len());

    // Fast path for compact single-Range inline fragments: validate metadata
    // invariants without I/O, exclude disjoint fragments immediately, and
    // resolve hits by arithmetic without touching caches or registries.
    for fragment in candidates {
        if let Some(range) = single_inline_range(fragment)
            && let Ok(fragment_id) = u32::try_from(fragment.id)
        {
            // Preserve duplicate-carrier and unknown-base_id validation errors
            // even on span-exterior misses (as on the general path).
            let _ = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
            validate_deletion_base_id(view, fragment)?;
            if range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            let q_range = unique_ids.within(range.start..=range.end - 1);
            if q_range.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            let deletion = deletion_identity(view, fragment, true)?;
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
        // Skip a fragment by its cached ranges before hashing its deletions, but
        // still report an unknown base ID.
        let source = sequence_identity(view, fragment)?;
        validate_deletion_base_id(view, fragment)?;
        if let Some(ranges) = cached_ranges(view, source).await
            && ranges.candidates(unique_ids).is_empty()
        {
            excluded_fragments += 1;
            continue;
        }
        let key = PreparedRowIdFragmentKey {
            source,
            deletion: deletion_identity(view, fragment, true)?,
        };
        if let Some(cached) = cached_fragment(view, fragment, &key).await {
            let positions = cached.ranges().candidates(unique_ids);
            if positions.is_empty() {
                excluded_fragments += 1;
                continue;
            }
            resident.push((fragment, key.deletion, cached, positions));
            cached_fragments += 1;
            continue;
        }
        misses.push((fragment, key));
    }

    // Resolve single-Range hits (with deletion filtering when present).
    if !single_range_hits.is_empty() {
        let mut range_queries = Vec::with_capacity(single_range_hits.len());
        for (fragment, fragment_id, start, deletion, range) in single_range_hits {
            let ids = unique_ids;
            range_queries.push(async move {
                let deleted = match deletion {
                    Some(identity) => Some(load_deletions(view, fragment, identity).await?),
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
            .buffer_unordered(view.state.storage.io_parallelism());
        while let Some((range, addresses)) = range_loads.try_next().await? {
            matches.record_range(range, addresses)?;
        }
    }

    // Consume every resident hit before admitting any source miss.
    let mut resident_queries = Vec::with_capacity(resident.len());
    for (fragment, deletion, prepared, positions) in resident {
        let ids = unique_ids;
        resident_queries.push(async move {
            lookup_fragment(view, fragment, deletion, &prepared, ids, positions).await
        });
    }
    let mut resident_loads = futures::stream::iter(resident_queries)
        .buffer_unordered(view.state.storage.io_parallelism());
    while let Some(answers) = resident_loads.try_next().await? {
        for (positions, addresses) in answers {
            matches.record_range(positions, addresses)?;
        }
    }
    let parallelism = preparation_parallelism(
        view,
        misses.iter().map(|(fragment, _)| fragment.physical_rows),
    );
    let mut loads = Vec::with_capacity(misses.len());
    for (fragment, key) in misses {
        let ids = unique_ids;
        loads.push(async move {
            let prepared = prepare_shared(view, fragment, &key, ids).await?;
            let positions = prepared.ranges().candidates(ids);
            let answers =
                lookup_fragment(view, fragment, key.deletion, &prepared, ids, positions).await?;
            Ok::<_, Error>((prepared, answers))
        });
    }
    let mut loads = futures::stream::iter(loads).buffer_unordered(parallelism);
    let mut loaded_fragments = 0;
    let mut prepared_fragments = 0;
    while let Some((prepared, answers)) = loads.try_next().await? {
        loaded_fragments += 1;
        prepared_fragments += usize::from(prepared.has_lookup());
        for (positions, addresses) in answers {
            matches.record_range(positions, addresses)?;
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

fn preparation_parallelism(
    view: TableView<'_>,
    rows: impl Iterator<Item = Option<usize>>,
) -> usize {
    let largest = rows
        .map(|rows| rows.unwrap_or(PREPARE_ROW_BUDGET))
        .max()
        .unwrap_or(PREPARE_ROW_BUDGET)
        .max(1);
    (PREPARE_ROW_BUDGET / largest)
        .max(1)
        .min(view.state.storage.io_parallelism())
}

async fn prepare_shared(
    view: TableView<'_>,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
    row_ids: SortedRowIds<'_>,
) -> Result<Arc<PreparedFragment>> {
    let source_key = PreparedRowIdFragmentKey {
        source: key.source,
        deletion: None,
    };
    let registry = view.state.session.row_id_fragment_registry();
    let namespace = view.state.index_cache.namespace();
    let build = registry.for_fragment(namespace, &source_key)?;
    let mut slot = build.lock().await;
    if let Some(active) = slot.as_ref()
        && active.usable_without_validation(key.deletion, deleted_row_count(fragment))
        && (active.has_lookup() || active.ranges().candidates(row_ids).is_empty())
    {
        return Ok(active.clone());
    }
    if let Some(cached) = cached_fragment(view, fragment, key).await {
        *slot = Some(cached.clone());
        return Ok(cached);
    }
    let previous = match slot.as_ref() {
        Some(active) if active.has_lookup() => Some(active.clone()),
        _ => match view
            .state
            .index_cache
            .get_with_key(&RowIdFragmentAliasKey(source_key))
            .await
            .and_then(|alias| alias.0.upgrade())
        {
            Some(previous) => Some(previous),
            None => view.state.index_cache.get_with_key(&source_key).await,
        },
    };
    let mut deletions = None;
    let mut reusable = None;
    if let Some(previous) = previous
        && !deleted_row_count(fragment).is_some_and(|count| previous.should_rebuild(count))
    {
        let deleted = match key.deletion {
            Some(identity) => load_deletions(view, fragment, identity).await?,
            None => Arc::new(DeletionVector::default()),
        };
        if previous.has_lookup()
            && previous.covers_snapshot(&deleted)
            && !previous.should_rebuild(deleted.len())
        {
            reusable = Some(previous);
        }
        deletions = Some(deleted);
    }
    let active = match reusable {
        Some(prepared) => prepared,
        None => Arc::new(prepare_fragment(view, fragment, key, row_ids, deletions).await?),
    };
    if active.has_lookup() {
        // One charged entry owns each distinct mapping. Latest-source and
        // validated-snapshot aliases are weak, so sharing never multiplies its
        // cache weight or keeps an evicted mapping alive.
        let prepared_key = PreparedRowIdFragmentKey {
            source: key.source,
            deletion: active.deletion(),
        };
        view.state
            .index_cache
            .insert_with_key(&prepared_key, active.clone())
            .await;
        view.state
            .index_cache
            .insert_with_key(
                &RowIdFragmentAliasKey(source_key),
                Arc::new(FragmentAlias(Arc::downgrade(&active))),
            )
            .await;
        if key.deletion != active.deletion() {
            view.state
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

/// Deleted rows as recorded in the manifest, without reading the deletion file.
fn deleted_row_count(fragment: &Fragment) -> Option<usize> {
    fragment.deletion_file.as_ref()?.num_deleted_rows
}

async fn cached_fragment(
    view: TableView<'_>,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
) -> Option<Arc<PreparedFragment>> {
    let source_key = PreparedRowIdFragmentKey {
        source: key.source,
        deletion: None,
    };
    if let Some(prepared) = view.state.index_cache.get_with_key(key).await {
        return Some(prepared);
    }
    if key.deletion.is_some()
        && let Some(prepared) = view
            .state
            .index_cache
            .get_with_key(&RowIdFragmentAliasKey(*key))
            .await
            .and_then(|alias| alias.0.upgrade())
    {
        return Some(prepared);
    }
    if let Some(prepared) = view
        .state
        .index_cache
        .get_with_key(&RowIdFragmentAliasKey(source_key))
        .await
        .and_then(|alias| alias.0.upgrade())
        && prepared.usable_without_validation(key.deletion, deleted_row_count(fragment))
    {
        return Some(prepared);
    }
    // An older snapshot can still use the resident full source map. The same
    // threshold check prevents it from bypassing a needed deletion rebuild.
    view.state
        .index_cache
        .get_with_key(&source_key)
        .await
        .filter(|prepared| {
            prepared.usable_without_validation(key.deletion, deleted_row_count(fragment))
        })
}

/// Look up `row_ids` at each of `positions`, returning the answers with their positions.
async fn lookup_fragment(
    view: TableView<'_>,
    fragment: &Fragment,
    deletion: Option<InternalCacheKey>,
    prepared: &PreparedFragment,
    row_ids: SortedRowIds<'_>,
    positions: Vec<Range<usize>>,
) -> Result<Vec<(Range<usize>, Vec<Option<RowAddress>>)>> {
    if !prepared.has_lookup() {
        return Ok(Vec::new());
    }
    // Load deletions whenever the fragment could hold a requested ID, so that a
    // missing deletion file is reported whether or not a row matches.
    let deleted = match deletion {
        Some(identity) if prepared.deletion() != deletion => {
            Some(load_deletions(view, fragment, identity).await?)
        }
        _ => None,
    };
    let inline = match &fragment.row_id_meta {
        Some(RowIdMeta::Inline(inline)) => Some(inline),
        _ => None,
    };
    positions
        .into_iter()
        .map(|range| {
            let row_ids = row_ids.slice(range.clone());
            let addresses = prepared.get_many(fragment.id, inline, row_ids, deleted.as_deref())?;
            Ok((range, addresses))
        })
        .collect()
}

async fn prepare_fragment(
    view: TableView<'_>,
    fragment: &Fragment,
    key: &PreparedRowIdFragmentKey,
    row_ids: SortedRowIds<'_>,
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
        if let Some(prepared) =
            spawn_cpu(move || PreparedFragment::try_from_inline_ranges(&inline_clone)).await?
        {
            cache_ranges(view, key.source, prepared.ranges().clone()).await;
            if prepared.ranges().candidates(row_ids).is_empty() {
                return Ok(prepared.without_lookup());
            }
            return Ok(prepared);
        }
    }

    let sequence =
        Arc::new(read_row_id_sequence_from_context(&view.read_context(), fragment).await?);
    let source = FragmentRowIdSource::new(fragment.id as u32, sequence);
    cache_ranges(view, key.source, source.ranges().clone()).await;
    if source.ranges().candidates(row_ids).is_empty() {
        return Ok(source.without_lookup());
    }
    if source.can_prune()
        && deleted.is_none()
        && let Some(identity) = key.deletion
    {
        deleted = Some(load_deletions(view, fragment, identity).await?);
    }
    let deletions = key.deletion.zip(deleted);
    let is_small_inline = matches!(&fragment.row_id_meta,
        Some(RowIdMeta::Inline(bytes)) if bytes.len() <= INLINE_PREPARE_BYTES);
    if is_small_inline {
        source.prepare(deletions)
    } else {
        spawn_cpu(move || source.prepare(deletions)).await
    }
}

/// The row IDs of a fragment whose manifest entry holds them as one range.
pub(super) fn single_inline_range(fragment: &Fragment) -> Option<Range<u64>> {
    match &fragment.row_id_meta {
        Some(RowIdMeta::Inline(inline)) => parse_single_inline_range(inline),
        _ => None,
    }
}

/// The ranges of a fragment, or `None` if [`resolve_fragments`] would have to read its row IDs.
///
/// `source` is `None` for a [`single_inline_range`], which is in no cache.
pub(super) async fn known_ranges(
    view: TableView<'_>,
    fragment: &Fragment,
    source: Option<InternalCacheKey>,
) -> Result<Option<Arc<FragmentRanges>>> {
    let Some(source) = source else {
        return Ok(single_inline_range(fragment).map(|range| {
            let bounds = (!range.is_empty()).then(|| range.start..=range.end - 1);
            Arc::new(FragmentRanges::from_range_only_bounds(bounds))
        }));
    };
    if let Some(ranges) = cached_ranges(view, source).await {
        return Ok(Some(ranges));
    }
    let deletion = deletion_identity(view, fragment, true)?;
    let key = PreparedRowIdFragmentKey { source, deletion };
    let prepared = cached_fragment(view, fragment, &key).await;
    Ok(prepared.map(|prepared| prepared.ranges().clone()))
}

async fn cached_ranges(
    view: TableView<'_>,
    source: InternalCacheKey,
) -> Option<Arc<FragmentRanges>> {
    let key = RowIdFragmentSpanKey { source };
    view.state.metadata_cache.get_with_key(&key).await
}

pub(super) async fn cache_ranges(
    view: TableView<'_>,
    source: InternalCacheKey,
    ranges: Arc<FragmentRanges>,
) {
    view.state
        .metadata_cache
        .insert_with_key(&RowIdFragmentSpanKey { source }, ranges)
        .await;
}

#[cfg(test)]
mod tests;
