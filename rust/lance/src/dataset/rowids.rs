// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

pub(crate) mod bitmap_builder;
pub(crate) mod cache;
pub(crate) mod group;
pub(crate) mod resolve;
mod spill;
#[cfg(test)]
mod validate;

use super::Dataset;
use crate::{Error, Result};
use futures::{Stream, StreamExt, TryFutureExt, TryStreamExt};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::spawn_cpu;
use lance_select::{
    MaskDomain, NullableRowAddrMask, NullableRowAddrSet, RowAddrMask, RowAddrSelection,
    RowAddrTreeMap,
};
use lance_table::{
    format::{Fragment, RowDatasetVersionSequence, RowIdMeta},
    rowids::{
        RowIdIndex, RowIdSequence, read_row_ids, segment::U64Segment, version::SpilledRowLineage,
    },
};
use std::sync::{Arc, OnceLock};

pub use lance_table_runtime::rowids::RowVersionKind;
pub(crate) use spill::place_carried_row_lineage;
pub use spill::{
    DEFAULT_INLINE_ROW_LINEAGE_MAX_BYTES, INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY,
    PlacedRowLineage, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY, inline_row_lineage_max_bytes,
    place_row_lineage,
};
#[cfg(test)]
pub(crate) use spill::{RowLineagePlan, RowLineageSpill, plan_row_lineage_spill};

/// Load a row id sequence from the given dataset and fragment.
pub async fn load_row_id_sequence(
    dataset: &Dataset,
    fragment: &Fragment,
) -> Result<Arc<RowIdSequence>> {
    lance_table_runtime::rowids::load_row_id_sequence_from_context(
        &dataset.table_view().read_context(),
        fragment,
    )
    .await
}

/// Decode the row id sequence of `fragment`, bypassing every cache.
async fn read_row_id_sequence(dataset: &Dataset, fragment: &Fragment) -> Result<RowIdSequence> {
    match &fragment.row_id_meta {
        None => Err(Error::internal("Missing row id meta")),
        Some(RowIdMeta::Inline(data)) => read_row_ids(data),
        Some(RowIdMeta::Column) => read_spilled_row_ids(dataset, fragment).await,
    }
}

/// Load one of the fragment's per-row version sequences, wherever it is stored.
///
/// Requires stable row ids. When version metadata is absent, readers use version 1.
pub async fn load_row_version_sequence(
    dataset: &Dataset,
    fragment: &Fragment,
    kind: RowVersionKind,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    lance_table_runtime::rowids::load_row_version_sequence_from_context(
        &dataset.table_view().read_context(),
        fragment,
        kind,
    )
    .await
}

/// Read spilled row lineage before building a manifest that needs it.
pub async fn load_spilled_row_lineage<'a>(
    dataset: &Dataset,
    fragments: impl IntoIterator<Item = &'a Fragment>,
) -> Result<Arc<SpilledRowLineage>> {
    lance_table_runtime::rowids::load_spilled_row_lineage(
        &dataset.table_view().to_table(),
        fragments,
    )
    .await
}

/// Read the fragment's row ID sequence from its carrier data file.
pub async fn read_spilled_row_ids(dataset: &Dataset, fragment: &Fragment) -> Result<RowIdSequence> {
    lance_table_runtime::rowids::read_spilled_row_ids_from_context(
        &dataset.table_view().read_context(),
        fragment,
    )
    .await
}

/// Read the version sequence stored under the given reserved field id.
pub async fn read_spilled_versions(
    dataset: &Dataset,
    fragment: &Fragment,
    field_id: i32,
) -> Result<RowDatasetVersionSequence> {
    lance_table_runtime::rowids::read_spilled_versions_from_context(
        &dataset.table_view().read_context(),
        fragment,
        field_id,
    )
    .await
}

pub(super) async fn validate_stable_row_ids(dataset: &Dataset) -> Result<()> {
    lance_table_runtime::rowids::validate_stable_row_ids(&dataset.table_view().to_table()).await
}

/// Load row id sequences from the given dataset and fragments.
///
/// Returned as a stream of (fragment_id, sequence) pairs. These are not
/// guaranteed to be in the same order as the input fragments.
pub fn load_row_id_sequences<'a>(
    dataset: &'a Dataset,
    fragments: &'a [Fragment],
) -> impl Stream<Item = Result<(u32, Arc<RowIdSequence>)>> + 'a {
    let read_ctx = Arc::new(dataset.table_view().read_context());
    futures::stream::iter(fragments)
        .map(move |fragment| {
            let read_ctx = read_ctx.clone();
            async move {
                lance_table_runtime::rowids::load_row_id_sequence_from_context(&read_ctx, fragment)
                    .map_ok(move |seq| (fragment.id as u32, seq))
                    .await
            }
        })
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
}

pub async fn get_row_id_index(dataset: &Dataset) -> Result<Option<Arc<RowIdIndex>>> {
    get_row_id_index_with(dataset, true).await
}

pub(crate) use resolve::resolve_row_ids;

/// The row id index, built with or without the deletion vectors.
///
/// Without them the index maps a deleted row id to its address instead of
/// `None`, but reads no deletion file: on a table with many fragments that is
/// one request per fragment saved for a caller that already knows its ids are
/// live.
pub(crate) async fn get_row_id_index_with(
    dataset: &Dataset,
    with_deletions: bool,
) -> Result<Option<Arc<RowIdIndex>>> {
    lance_table_runtime::rowids::get_row_id_index_with_cache(
        &dataset.table_view().to_table(),
        with_deletions,
        &dataset.index_cache,
    )
    .await
}

pub(super) async fn resolve_take_row_ids(
    dataset: &Dataset,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    if let Some(addresses) =
        resolve::try_resolve_inline_take_row_ids(dataset, row_ids, with_deletions).await?
    {
        return Ok(Some(addresses));
    }
    resolve_row_ids(dataset, row_ids, with_deletions).await
}
/// The [`RowIdIndex`] a row-id -> row-address translation needs, or `None` when
/// the dataset has no stable row ids and an id already *is* an address, so there
/// is nothing to translate.
///
/// [`get_row_id_index`] returns `None` for exactly that one case, so a stable-row-id
/// dataset without an index is a broken invariant rather than a case for the caller
/// to guess at — guessing is how a block-list mask ends up inverted into "allow
/// nothing". Use this for callers that require a complete synchronous lookup;
/// mask translations use [`resolve_row_ids`] to avoid eagerly building one.
pub(crate) async fn row_id_index_for_translation(
    dataset: &Dataset,
) -> Result<Option<Arc<RowIdIndex>>> {
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    get_row_id_index(dataset).await?.map(Some).ok_or_else(|| {
        Error::internal("dataset uses stable row ids but has no row id index to translate with")
    })
}

/// Map a set of physical row addresses to their stable row ids
///
/// A fragment's [`RowIdSequence`] holds one id per physical row in offset order;
/// deletions are tracked by the deletion vector and do not compact the sequence,
/// so a physical offset indexes the sequence directly (see [`RowIdIndex`], which
/// maps ids to `start_address + position` and filters deletions separately).
/// Addresses that no longer have a live counterpart are dropped, which is correct:
/// those rows are not part of the answer. That covers both a deleted row and a
/// whole fragment that a maintenance operation replaced — an address-domain index
/// is not remapped by compaction or `update` (neither the zone map nor the bloom
/// filter index supports remap), so its results outlive the fragments they address.
/// The replacement fragments are absent from the index's fragment bitmap, so the
/// scanner routes them to a full scan and no match is lost.
/// Work threshold (selected offsets or full-fragment rows) above which
/// [`translate_addr_treemap_to_row_ids`] offloads CPU work via [`spawn_cpu`].
const TRANSLATE_SPAWN_CPU_MIN_ROWS: u64 = 4096;

/// Maximum number of fragments whose decoded [`RowIdSequence`] and
/// [`DeletionVector`] are held in memory simultaneously during
/// [`translate_addr_treemap_to_row_ids`].
const MAX_TRANSLATE_BATCH_FRAGMENTS: usize = 32;

struct LoadedFragmentTranslation {
    fragment_id: u32,
    selection: RowAddrSelection,
    sequence: Arc<RowIdSequence>,
    deletion_vector: Option<Arc<DeletionVector>>,
}

fn translate_single_zero_based_range(
    fragment_id: u32,
    offsets: &roaring::RoaringBitmap,
    sequence: &RowIdSequence,
    dv: Option<&DeletionVector>,
) -> Result<RowAddrTreeMap> {
    let live = bitmap_builder::remove_deletions_from_offsets(offsets, dv);
    if live.is_empty() {
        return Ok(RowAddrTreeMap::new());
    }
    let seq_len = sequence.len();
    if let Some(max_off) = live.max()
        && u64::from(max_off) >= seq_len
    {
        let first_oob = live.range((seq_len as u32)..).next().unwrap_or(max_off);
        return Err(Error::internal(format!(
            "fragment_id={fragment_id} row-id sequence has no entry at \
             physical_offset={first_oob} (sequence len={seq_len})"
        )));
    }
    let mut out = RowAddrTreeMap::new();
    out.insert_bitmap(0, live.into_owned());
    Ok(out)
}

fn translate_loaded_fragment_into(
    builder: &mut bitmap_builder::RowIdMapBuilder,
    scratch: &mut Vec<u8>,
    fragment_id: u32,
    selection: &RowAddrSelection,
    sequence: &RowIdSequence,
    deletion_vector: Option<&DeletionVector>,
) -> Result<()> {
    match selection {
        RowAddrSelection::Full => {
            builder.add_full_sequence_excluding_deletions(sequence, deletion_vector, scratch);
        }
        RowAddrSelection::Partial(offsets) => {
            let live = bitmap_builder::remove_deletions_from_offsets(offsets, deletion_vector);
            if live.is_empty() {
                return Ok(());
            }
            let min_off = u64::from(live.min().expect("live is non-empty"));
            let max_off = u64::from(live.max().expect("live is non-empty"));
            let segments = sequence.segments();

            // Sparse selection fast path: avoid serializing `live` into
            // `PortableRoaring` or iterating non-overlapping segments when only
            // a few offsets are selected (or far fewer offsets than segments).
            // OOB validation is folded into this single pass so trailing
            // segments (and their `RangeWithBitmap::len()` popcounts) are never
            // scanned when all selected offsets fall in earlier segments.
            if live.len() <= 256 || live.len().saturating_mul(4) < segments.len() as u64 {
                let mut seg_idx = 0usize;
                let mut seg_start = 0u64;
                // Cache `seg_end` per segment so `U64Segment::len()` (which runs
                // `bitmap.count_zeros()` on `RangeWithBitmap`) is called at most
                // once per visited segment rather than once per selected offset.
                let mut seg_end = segments.first().map_or(0, |s| s.len() as u64);
                let mut cursor: Option<(usize, lance_table::rowids::segment::SegmentCursor<'_>)> =
                    None;
                for phys_off in live.iter() {
                    let off_u64 = u64::from(phys_off);
                    while seg_idx < segments.len() && off_u64 >= seg_end {
                        seg_start = seg_end;
                        seg_idx += 1;
                        if let Some(next_seg) = segments.get(seg_idx) {
                            seg_end += next_seg.len() as u64;
                        }
                    }
                    let segment = segments.get(seg_idx).ok_or_else(|| {
                        Error::internal(format!(
                            "fragment_id={fragment_id} row-id sequence has no entry at \
                             physical_offset={phys_off} (sequence len={seg_end})"
                        ))
                    })?;
                    let local_idx = (off_u64 - seg_start) as usize;
                    let id = match segment {
                        U64Segment::Range(range) => range.start + (off_u64 - seg_start),
                        U64Segment::Ranges { range, runs } => {
                            let rel = u32::try_from(local_idx)
                                .ok()
                                .and_then(|pos| runs.offset_at(pos))
                                .ok_or_else(|| {
                                    Error::internal(format!(
                                        "fragment_id={fragment_id} row-id sequence has no entry at \
                                         physical_offset={phys_off} (sequence len={})",
                                        sequence.len()
                                    ))
                                })?;
                            range.start + u64::from(rel)
                        }
                        other => {
                            let seg_cursor = match &mut cursor {
                                Some((cached_idx, c)) if *cached_idx == seg_idx => c,
                                slot => &mut slot.insert((seg_idx, other.cursor())).1,
                            };
                            seg_cursor.get(local_idx).ok_or_else(|| {
                                Error::internal(format!(
                                    "fragment_id={fragment_id} row-id sequence has no entry at \
                                     physical_offset={phys_off} (sequence len={})",
                                    sequence.len()
                                ))
                            })?
                        }
                    };
                    builder.push_id(id);
                }
                return Ok(());
            }

            // Serialize `live` at most once per fragment before the segment pass,
            // only when at least one segment can use `add_shifted_portable_from`
            // (`Range` or `Ranges`). Checking the enum discriminant alone avoids
            // scanning `RangeWithBitmap::len()` more than once per segment.
            let needs_portable = segments
                .iter()
                .any(|s| matches!(s, U64Segment::Range(_) | U64Segment::Ranges { .. }));
            let portable = needs_portable
                .then(|| bitmap_builder::PortableRoaring::parse(live.as_ref(), scratch));
            let mut seg_start: u64 = 0;
            let mut container_cursor: usize = 0;

            for segment in segments {
                if seg_start > max_off {
                    break;
                }
                let seg_len = segment.len() as u64;
                if seg_len == 0 {
                    continue;
                }
                let seg_end = seg_start + seg_len;
                if seg_end <= min_off {
                    seg_start = seg_end;
                    continue;
                }
                match segment {
                    U64Segment::Range(range) => {
                        if let Some(portable_ref) = portable.as_ref() {
                            builder.add_shifted_portable_from(
                                portable_ref,
                                live.as_ref(),
                                seg_start,
                                seg_end,
                                range.start,
                                &mut container_cursor,
                            );
                        }
                    }
                    U64Segment::Ranges { range, runs } => {
                        let lo_u32 = seg_start as u32;
                        let hi_u32 = (seg_end - 1).min(max_off) as u32;
                        let live_in_seg = live.range_cardinality(lo_u32..=hi_u32);
                        if live_in_seg == 0 {
                            // No selected offsets fall in this segment.
                        } else if live_in_seg <= runs.num_runs() as u64 || portable.is_none() {
                            for phys_off in live.range(lo_u32..=hi_u32) {
                                let local_pos = (u64::from(phys_off) - seg_start) as u32;
                                let rel = runs.offset_at(local_pos).ok_or_else(|| {
                                    Error::internal(format!(
                                        "fragment_id={fragment_id} row-id sequence has no entry at \
                                         physical_offset={phys_off} (sequence len={})",
                                        sequence.len()
                                    ))
                                })?;
                                builder.push_id(range.start + u64::from(rel));
                            }
                        } else if let Some(portable_ref) = portable.as_ref() {
                            let mut run_pos = seg_start;
                            for present in runs.present_ranges() {
                                let run_len = u64::from(present.end - present.start);
                                let run_end = run_pos + run_len;
                                if run_end <= min_off {
                                    run_pos = run_end;
                                    continue;
                                }
                                if run_pos > max_off {
                                    break;
                                }
                                builder.add_shifted_portable_from(
                                    portable_ref,
                                    live.as_ref(),
                                    run_pos,
                                    run_end,
                                    range.start + u64::from(present.start),
                                    &mut container_cursor,
                                );
                                run_pos = run_end;
                            }
                        }
                    }
                    other => {
                        let lo_u32 = seg_start as u32;
                        let hi_u32 = (seg_end - 1).min(max_off) as u32;
                        let mut cursor = other.cursor();
                        for phys_off in live.range(lo_u32..=hi_u32) {
                            let local_idx = (u64::from(phys_off) - seg_start) as usize;
                            let id = cursor.get(local_idx).ok_or_else(|| {
                                Error::internal(format!(
                                    "fragment_id={fragment_id} row-id sequence has no entry at \
                                     physical_offset={phys_off} (sequence len={})",
                                    sequence.len()
                                ))
                            })?;
                            builder.push_id(id);
                        }
                    }
                }
                seg_start = seg_end;
            }
            // If the loop completed without breaking on `seg_start > max_off`,
            // `seg_start` is the exact total sequence length. Report the first
            // out-of-bounds live offset with the exact sequence length.
            if max_off >= seg_start {
                let first_oob = live
                    .range((seg_start as u32)..)
                    .next()
                    .unwrap_or(max_off as u32);
                return Err(Error::internal(format!(
                    "fragment_id={fragment_id} row-id sequence has no entry at \
                     physical_offset={first_oob} (sequence len={seg_start})"
                )));
            }
        }
    }
    Ok(())
}

type LoadedFragmentFutureResult = Result<(Arc<RowIdSequence>, Option<Arc<DeletionVector>>)>;

async fn translate_addr_treemap_with_loader<F, Fut>(
    addrs: &RowAddrTreeMap,
    max_batch_fragments: usize,
    load_fragment: F,
) -> Result<RowAddrTreeMap>
where
    F: Fn(u32) -> Option<Fut>,
    Fut: std::future::Future<Output = LoadedFragmentFutureResult>,
{
    let batch_limit = max_batch_fragments.max(1);
    let mut iter = addrs.iter().peekable();
    let mut builder = bitmap_builder::RowIdMapBuilder::new();
    let mut scratch = Vec::new();
    let mut is_first_batch = true;
    let mut offloaded_any = false;

    loop {
        // Bound in-flight fragment futures and avoid upfront cloning of all
        // `RowAddrSelection`s across the entire map. Keep borrowed selections
        // outside the `Stream` combinator so the returned future stays `Send`.
        let mut wave_meta: Vec<(u32, &RowAddrSelection)> = Vec::with_capacity(batch_limit);
        let mut wave_futs: Vec<(usize, Fut)> = Vec::with_capacity(batch_limit);
        while wave_meta.len() < batch_limit {
            let Some((&fragment_id, selection)) = iter.next() else {
                break;
            };
            if let Some(fut) = load_fragment(fragment_id) {
                let idx = wave_meta.len();
                wave_meta.push((fragment_id, selection));
                wave_futs.push((idx, fut));
            }
        }
        if wave_meta.is_empty() {
            break;
        }
        let is_last_batch = iter.peek().is_none();
        let is_only_fragment = is_first_batch && wave_meta.len() == 1 && is_last_batch;
        is_first_batch = false;

        let mut loaded: Vec<(usize, Arc<RowIdSequence>, Option<Arc<DeletionVector>>)> =
            futures::stream::iter(wave_futs)
                .map(|(idx, fut)| async move {
                    let (sequence, deletion_vector) = fut.await?;
                    Result::Ok((idx, sequence, deletion_vector))
                })
                .buffer_unordered(batch_limit)
                .try_collect()
                .await?;

        // Preserve deterministic fragment order within each bounded batch (for
        // error reporting and ascending sparse container pushes).
        loaded.sort_unstable_by_key(|(idx, _, _)| *idx);

        // Fast path: single-fragment, single contiguous `Range(0..len)` partial
        // selection needs zero bit-shifting once deletions are removed and bounds
        // verified.
        if is_only_fragment
            && let [(idx, sequence, dv)] = loaded.as_slice()
            && let (fragment_id, RowAddrSelection::Partial(offsets)) = wave_meta[*idx]
            && let [U64Segment::Range(range)] = sequence.segments()
            && range.start == 0
        {
            if offsets.len() > TRANSLATE_SPAWN_CPU_MIN_ROWS {
                let offsets = offsets.clone();
                let sequence = sequence.clone();
                let dv = dv.clone();
                return spawn_cpu(move || {
                    translate_single_zero_based_range(
                        fragment_id,
                        &offsets,
                        sequence.as_ref(),
                        dv.as_deref(),
                    )
                })
                .await;
            }
            return translate_single_zero_based_range(
                fragment_id,
                offsets,
                sequence.as_ref(),
                dv.as_deref(),
            );
        }

        let estimated_work: u64 = loaded
            .iter()
            .map(|(idx, sequence, _)| match wave_meta[*idx].1 {
                RowAddrSelection::Full => sequence.len(),
                RowAddrSelection::Partial(offsets) => offsets.len(),
            })
            .fold(0u64, u64::saturating_add);

        if estimated_work > TRANSLATE_SPAWN_CPU_MIN_ROWS {
            offloaded_any = true;
            // Clone ONLY this bounded wave's selections when moving to `spawn_cpu`.
            let owned_batch: Vec<LoadedFragmentTranslation> = loaded
                .into_iter()
                .map(|(idx, sequence, deletion_vector)| {
                    let (fragment_id, selection) = wave_meta[idx];
                    LoadedFragmentTranslation {
                        fragment_id,
                        selection: selection.clone(),
                        sequence,
                        deletion_vector,
                    }
                })
                .collect();
            if is_last_batch {
                return spawn_cpu(move || {
                    for item in owned_batch {
                        translate_loaded_fragment_into(
                            &mut builder,
                            &mut scratch,
                            item.fragment_id,
                            &item.selection,
                            item.sequence.as_ref(),
                            item.deletion_vector.as_deref(),
                        )?;
                    }
                    Result::Ok(builder.finish(&mut scratch))
                })
                .await;
            }
            let (returned_builder, returned_scratch) = spawn_cpu(move || {
                for item in owned_batch {
                    translate_loaded_fragment_into(
                        &mut builder,
                        &mut scratch,
                        item.fragment_id,
                        &item.selection,
                        item.sequence.as_ref(),
                        item.deletion_vector.as_deref(),
                    )?;
                }
                Result::Ok((builder, scratch))
            })
            .await?;
            builder = returned_builder;
            scratch = returned_scratch;
        } else {
            // Inline path: zero selection clones; each fragment's `Arc<RowIdSequence>`
            // and `DeletionVector` are dropped immediately after translation.
            for (idx, sequence, deletion_vector) in loaded {
                let (fragment_id, selection) = wave_meta[idx];
                translate_loaded_fragment_into(
                    &mut builder,
                    &mut scratch,
                    fragment_id,
                    selection,
                    sequence.as_ref(),
                    deletion_vector.as_deref(),
                )?;
            }
        }
    }

    if offloaded_any {
        spawn_cpu(move || Result::Ok(builder.finish(&mut scratch))).await
    } else {
        Ok(builder.finish(&mut scratch))
    }
}

pub(crate) async fn translate_addr_treemap_to_row_ids(
    dataset: &Dataset,
    addrs: &RowAddrTreeMap,
) -> Result<RowAddrTreeMap> {
    let max_batch_fragments = dataset
        .table_state
        .storage
        .io_parallelism()
        .clamp(1, MAX_TRANSLATE_BATCH_FRAGMENTS);
    translate_addr_treemap_with_loader(addrs, max_batch_fragments, |fragment_id| {
        dataset
            .get_fragment(fragment_id as usize)
            .map(|file_fragment| async move {
                let sequence_fut = load_row_id_sequence(dataset, file_fragment.metadata());
                let deletion_fut = file_fragment.get_deletion_vector();
                let (sequence, deletion_vector) = tokio::join!(sequence_fut, deletion_fut);
                Ok((sequence?, deletion_vector?))
            })
    })
    .await
}

/// Translate stable row ids into their current physical row addresses using
/// cache-owned fragment lookups instead of a whole-dataset [`RowIdIndex`].
/// This reverses [`translate_addr_treemap_to_row_ids`] to bring a
/// row-id-domain scalar-index result into row-address domain (see
/// `ScalarIndexLoader::row_id_result_to_row_addrs`).
///
/// An id with no live address (deleted, or superseded by compaction) is
/// silently dropped, mirroring the "no live counterpart -> not part of the
/// answer" contract of [`translate_addr_treemap_to_row_ids`]. `ids` must not
/// contain a `RowAddrSelection::Full` marker — that is an address-domain-only
/// shortcut ("this whole physical fragment matches") that no row-id-domain
/// index ever produces, since a row-id-domain index has no notion of
/// physical fragment layout to begin with.
pub(crate) async fn translate_row_id_treemap_to_row_addrs(
    dataset: &Dataset,
    ids: &RowAddrTreeMap,
) -> Result<RowAddrTreeMap> {
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(ids.clone());
    }
    let Some(id_iter) = ids.row_addrs() else {
        return Err(Error::internal(
            "a row-id-domain mask used a 'whole fragment' marker; no row-id-domain index \
             produces one",
        ));
    };
    let ids: Vec<u64> = id_iter.map(u64::from).collect();
    let addrs = resolve_row_ids(dataset, &ids, true).await?.ok_or_else(|| {
        Error::internal("dataset uses stable row ids but resolver returned no mapping")
    })?;
    Ok(RowAddrTreeMap::from_iter(
        addrs.into_iter().flatten().map(u64::from),
    ))
}

async fn translate_row_id_set_to_row_addrs(
    dataset: &Dataset,
    set: NullableRowAddrSet,
) -> Result<NullableRowAddrSet> {
    let (selected, nulls) = set.into_parts();
    Ok(NullableRowAddrSet::new(
        translate_row_id_treemap_to_row_addrs(dataset, &selected).await?,
        translate_row_id_treemap_to_row_addrs(dataset, &nulls).await?,
    ))
}

/// Translate a row-id-domain [`NullableRowAddrMask`] into the row-address
/// domain. Unlike the address -> row-id direction, both `AllowList` and
/// `BlockList` are supported here: either way, only the ids actually listed
/// in the mask need a lookup, never the full id universe (see
/// [`translate_row_id_treemap_to_row_addrs`]).
pub(crate) async fn translate_row_id_mask_to_row_addrs(
    dataset: &Dataset,
    mask: NullableRowAddrMask,
) -> Result<NullableRowAddrMask> {
    match mask {
        NullableRowAddrMask::AllowList(set) => Ok(NullableRowAddrMask::AllowList(
            translate_row_id_set_to_row_addrs(dataset, set).await?,
        )),
        NullableRowAddrMask::BlockList(set) => Ok(NullableRowAddrMask::BlockList(
            translate_row_id_set_to_row_addrs(dataset, set).await?,
        )),
    }
}

/// Translate a plain (post-`drop_nulls`) mask from the other domain into
/// `target`.
///
/// Only the rows the mask names are looked up, and its polarity is kept. A
/// named row with no live counterpart in `target` (deleted, or a row id that
/// never existed) is dropped. Callers skip this when the mask is already in
/// `target` or the dataset has no stable row ids, where the domains coincide.
pub(crate) async fn translate_mask_to_domain(
    dataset: &Dataset,
    mask: &RowAddrMask,
    target: MaskDomain,
) -> Result<RowAddrMask> {
    let (rows, is_allow_list) = match mask {
        RowAddrMask::AllowList(rows) => (rows, true),
        RowAddrMask::BlockList(rows) => (rows, false),
    };
    let rows = match target {
        MaskDomain::RowAddress => translate_row_id_treemap_to_row_addrs(dataset, rows).await?,
        MaskDomain::RowId => translate_addr_treemap_to_row_ids(dataset, rows).await?,
    };
    Ok(if is_allow_list {
        RowAddrMask::AllowList(rows)
    } else {
        RowAddrMask::BlockList(rows)
    })
}

/// A row mask together with the domain its entries are in.
///
/// Stable row ids and physical row addresses share one container
/// ([`RowAddrMask`]) and are different numbers for the same row, so combining
/// two masks from different domains silently selects unrelated rows. Carrying
/// the domain beside the mask lets the code that combines them translate only
/// where the domains really differ, instead of assuming a convention.
#[derive(Debug, Clone)]
pub(crate) struct DomainMask {
    pub mask: Arc<RowAddrMask>,
    pub domain: MaskDomain,
}

impl DomainMask {
    pub(crate) fn row_ids(mask: Arc<RowAddrMask>) -> Self {
        Self {
            mask,
            domain: MaskDomain::RowId,
        }
    }

    pub(crate) fn row_addrs(mask: Arc<RowAddrMask>) -> Self {
        Self {
            mask,
            domain: MaskDomain::RowAddress,
        }
    }

    /// The mask expressed in `target`, translated only if it has to be.
    ///
    /// Without stable row ids a row id is its address, so the mask is returned
    /// as it is whatever it was tagged. Otherwise it goes through
    /// [`translate_mask_to_domain`].
    pub(crate) async fn into_domain(
        self,
        dataset: &Dataset,
        target: MaskDomain,
    ) -> Result<Arc<RowAddrMask>> {
        if self.domain == target || !dataset.manifest.uses_stable_row_ids() {
            return Ok(self.mask);
        }
        Ok(Arc::new(
            translate_mask_to_domain(dataset, &self.mask, target).await?,
        ))
    }
}

/// Resolve row addresses to row ids, positionally: `addr = (fragment << 32) | offset`
/// looks up `offset` in the fragment's [`RowIdSequence`]. The inverse companion of
/// [`get_row_id_index`].
///
/// Returns one entry per input address, in order. Addresses that no longer
/// resolve — a missing fragment, an out-of-range offset, or a `None` input —
/// yield `None`. On datasets without stable row ids, addresses are the row
/// ids, so the input is returned unchanged.
pub async fn row_addrs_to_row_ids(
    dataset: &Dataset,
    addrs: impl IntoIterator<Item = Option<u64>>,
) -> Result<Vec<Option<u64>>> {
    let addrs: Vec<Option<u64>> = addrs.into_iter().collect();
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(addrs);
    }

    let mut entries_by_fragment: std::collections::HashMap<u32, Vec<(u32, usize)>> =
        std::collections::HashMap::new();
    for (position, addr) in addrs.iter().enumerate() {
        if let Some(addr) = addr {
            let row_addr = RowAddress::from(*addr);
            entries_by_fragment
                .entry(row_addr.fragment_id())
                .or_default()
                .push((row_addr.row_offset(), position));
        }
    }

    let mut ids: Vec<Option<u64>> = vec![None; addrs.len()];
    for (fragment_id, mut entries) in entries_by_fragment {
        let Some(fragment) = dataset.get_fragment(fragment_id as usize) else {
            continue;
        };
        let sequence = load_row_id_sequence(dataset, fragment.metadata()).await?;
        entries.sort_unstable_by_key(|&(offset, _)| offset);
        let segments = sequence.segments();
        let mut seg_idx = 0usize;
        let mut seg_start = 0u64;
        // Cache `seg_end` per segment so `U64Segment::len()` (which runs
        // `bitmap.count_zeros()` on `RangeWithBitmap`) is called at most once
        // per segment across the entire sorted pass.
        let mut seg_end = segments.first().map_or(0, |s| s.len() as u64);
        let mut cursor: Option<(usize, lance_table::rowids::segment::SegmentCursor<'_>)> = None;
        let mut last_resolved: Option<(u32, Option<u64>)> = None;
        for (offset, position) in entries {
            if let Some((last_off, last_id)) = last_resolved
                && last_off == offset
            {
                ids[position] = last_id;
                continue;
            }
            let off_u64 = u64::from(offset);
            while seg_idx < segments.len() && off_u64 >= seg_end {
                seg_start = seg_end;
                seg_idx += 1;
                if let Some(next_seg) = segments.get(seg_idx) {
                    seg_end += next_seg.len() as u64;
                }
            }
            let resolved = match segments.get(seg_idx) {
                None => None,
                Some(U64Segment::Range(range)) => Some(range.start + (off_u64 - seg_start)),
                Some(U64Segment::Ranges { range, runs }) => u32::try_from(off_u64 - seg_start)
                    .ok()
                    .and_then(|pos| runs.offset_at(pos))
                    .map(|rel| range.start + u64::from(rel)),
                Some(other) => {
                    let local_idx = (off_u64 - seg_start) as usize;
                    let seg_cursor = match &mut cursor {
                        Some((cached_idx, c)) if *cached_idx == seg_idx => c,
                        slot => &mut slot.insert((seg_idx, other.cursor())).1,
                    };
                    seg_cursor.get(local_idx)
                }
            };
            ids[position] = resolved;
            last_resolved = Some((offset, resolved));
        }
    }
    Ok(ids)
}

/// Resolve row ids to their current row addresses, in input order.
///
/// Repeated row ids produce repeated results.
///
/// A row address is `(fragment_id << 32) | offset`. With stable row ids, ids
/// that are unknown or deleted yield `None`. Without stable row ids, row ids
/// are row addresses, so each id is returned unchanged.
///
/// With stable row ids, this may read row-id metadata and deletion vectors from
/// the dataset and returns an error if either read fails.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::rowids::row_ids_to_row_addrs;
/// # async fn test(dataset: &Dataset) -> Result<()> {
/// let addrs = row_ids_to_row_addrs(dataset, &[3, 21]).await?;
/// let fragment_ids: Vec<u64> = addrs.into_iter().flatten().map(|addr| addr >> 32).collect();
/// # Ok(())
/// # }
/// ```
pub async fn row_ids_to_row_addrs(dataset: &Dataset, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
    if row_ids.is_empty() {
        return Ok(Vec::new());
    }
    if !dataset.manifest.uses_stable_row_ids() {
        return Ok(row_ids.iter().copied().map(Some).collect());
    }
    let addresses = if let Some(addresses) =
        resolve::try_resolve_inline_take_row_ids(dataset, row_ids, true).await?
    {
        addresses
    } else {
        // Keep the complete-index cache for requests outside the bounded probe.
        let index = get_row_id_index(dataset).await?.ok_or_else(|| {
            Error::internal("dataset uses stable row ids but has no row id index")
        })?;
        index.get_many(row_ids)?
    };
    Ok(addresses
        .into_iter()
        .map(|addr| addr.map(u64::from))
        .collect())
}

/// Lookup state for the live stable row IDs of one physical fragment.
pub(crate) struct FragmentRowIdLookup {
    sequence: Arc<RowIdSequence>,
    deletion_vector: Option<Arc<DeletionVector>>,
    segment_ends: OnceLock<Vec<u64>>,
}

impl FragmentRowIdLookup {
    const LINEAR_SEGMENT_LIMIT: usize = 8;

    pub(crate) fn new(
        sequence: Arc<RowIdSequence>,
        deletion_vector: Option<Arc<DeletionVector>>,
    ) -> Self {
        Self {
            sequence,
            deletion_vector,
            segment_ends: OnceLock::new(),
        }
    }

    pub(crate) fn segment_index_bytes(&self) -> usize {
        let count = self.sequence.segments().len();
        if count > Self::LINEAR_SEGMENT_LIMIT {
            count * size_of::<u64>()
        } else {
            0
        }
    }

    fn segment_ends(&self) -> &[u64] {
        self.segment_ends.get_or_init(|| {
            let segments = self.sequence.segments();
            let mut ends = Vec::with_capacity(segments.len());
            let mut end = 0u64;
            for segment in segments {
                end += segment.len() as u64;
                ends.push(end);
            }
            ends
        })
    }

    pub(crate) fn get(&self, offset: u32) -> Option<u64> {
        if self
            .deletion_vector
            .as_ref()
            .is_some_and(|deletions| deletions.contains(offset))
        {
            return None;
        }
        let segments = self.sequence.segments();
        if segments.len() <= Self::LINEAR_SEGMENT_LIMIT {
            return self.sequence.get(offset as usize);
        }
        let ends = self.segment_ends();
        let offset = u64::from(offset);
        let segment_index = ends.partition_point(|&end| end <= offset);
        let segment = segments.get(segment_index)?;
        let start = if segment_index == 0 {
            0
        } else {
            ends[segment_index - 1]
        };
        segment.get((offset - start) as usize)
    }
}

/// The translation from a stored physical row address to its row id, as
/// [`live_row_addr_to_row_id_lookup`] builds it.
pub(crate) type RowAddrToRowId = dyn Fn(u64) -> Option<u64> + Send + Sync;

/// Builds a synchronous lookup, for the rows of `fragment_ids`, that a caller
/// can use one address at a time (e.g. inside a scoring loop) instead of as a
/// batch. This function itself is still async: it awaits loading every
/// fragment's row id sequence and deletion vector up front, so the returned
/// closure never has to.
///
/// The returned lookup yields `None` for an address in a fragment outside
/// `fragment_ids` or no longer in the dataset, past the end of its fragment,
/// or at a deleted physical slot. Requires stable row ids.
pub(crate) async fn live_row_addr_to_row_id_lookup(
    dataset: &Dataset,
    fragment_ids: impl IntoIterator<Item = u32>,
) -> Result<impl Fn(u64) -> Option<u64> + Send + Sync + 'static> {
    // Loaded concurrently (bounded by io_parallelism): on a dataset with many
    // fragments, loading each one's row id sequence and deletion vector in
    // turn serializes IO that has no reason to wait on the last one.
    let to_load: Vec<_> = fragment_ids
        .into_iter()
        .filter_map(|fragment_id| {
            dataset
                .get_fragment(fragment_id as usize)
                .map(|fragment| (fragment_id, fragment))
        })
        .collect();
    let loaded: Vec<_> = futures::stream::iter(to_load)
        .map(|(fragment_id, fragment)| async move {
            let sequence = load_row_id_sequence(dataset, fragment.metadata()).await?;
            let deletion_vector = fragment.get_deletion_vector().await?;
            Result::Ok((fragment_id, sequence, deletion_vector))
        })
        .buffer_unordered(dataset.table_state.storage.io_parallelism())
        .try_collect()
        .await?;
    let fragments: std::collections::HashMap<_, _> = loaded
        .into_iter()
        .map(|(id, sequence, deletions)| (id, FragmentRowIdLookup::new(sequence, deletions)))
        .collect();
    Ok(move |addr| {
        let address = RowAddress::from(addr);
        fragments
            .get(&address.fragment_id())?
            .get(address.row_offset())
    })
}

#[cfg(test)]
mod test {
    use crate::session::index_caches::RowIdIndexKey;
    use lance_table::format::RowIdMeta;
    use lance_table::rowids::{read_row_ids, segment::U64Segment};

    use rstest::rstest;
    use std::ops::Range;

    use crate::dataset::{
        ProjectionRequest, ReadParams, UpdateBuilder, WriteMode, WriteParams,
        builder::DatasetBuilder,
    };

    use super::*;

    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::DatasetIndexExt;
    use crate::index::visibility::IndexVisibility;
    use crate::session::Session;
    use crate::utils::test::{DatagenExt, FailingProxyStore, FragmentCount, FragmentRowCount};
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, UInt64Array};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use futures::Future;
    use lance_core::datatypes::Schema;
    use lance_core::{ROW_ADDR, ROW_ID, utils::address::RowAddress};
    use lance_datagen::Dimension;
    use lance_index::{IndexType, scalar::ScalarIndexParams};
    use lance_io::storage::StorageParams;
    use std::collections::HashMap;
    use std::collections::HashSet;

    fn sequence_batch(values: Range<i32>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(values))]).unwrap()
    }

    #[tokio::test]
    async fn test_empty_dataset_rowids() {
        let schema = sequence_batch(0..0).schema();
        let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema.clone());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();

        assert!(dataset.manifest.uses_stable_row_ids());

        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(0).unwrap().is_none());

        assert_eq!(dataset.manifest().next_row_id, 0);
    }

    #[tokio::test]
    async fn test_must_set_on_creation() {
        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let tmp_path = &tmp_dir;

        let batch = sequence_batch(0..10);
        let reader =
            RecordBatchIterator::new(vec![batch.clone()].into_iter().map(Ok), batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, tmp_path, Some(write_params))
            .await
            .unwrap();
        assert!(!dataset.manifest().uses_stable_row_ids());

        // Trying to append without stable row ids should pass (a warning is emitted) but should not
        // affect the stable_row_ids setting.
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            mode: WriteMode::Append,
            ..Default::default()
        };
        let reader =
            RecordBatchIterator::new(vec![batch.clone()].into_iter().map(Ok), batch.schema());
        let dataset = Dataset::write(reader, tmp_path, Some(write_params))
            .await
            .unwrap();
        assert!(!dataset.manifest().uses_stable_row_ids());
    }

    #[tokio::test]
    async fn test_new_row_ids() {
        let num_rows = 25u64;
        let batch = sequence_batch(0..num_rows as i32);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();

        let index = get_row_id_index(&dataset).await.unwrap().unwrap();

        let found_addresses = (0..num_rows)
            .map(|i| index.get(i).unwrap().unwrap())
            .collect::<Vec<_>>();
        let expected_addresses = (0..num_rows)
            .map(|i| {
                let fragment_id = i / 10;
                RowAddress::new_from_parts(fragment_id as u32, (i % 10) as u32)
            })
            .collect::<Vec<_>>();
        assert_eq!(found_addresses, expected_addresses);

        assert_eq!(dataset.manifest().next_row_id, num_rows);
    }

    #[tokio::test]
    async fn test_row_id_index_owns_the_sequences_it_caches() {
        let batch = sequence_batch(0..30);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        let session = dataset.session();

        // Building the index adds one cache entry: the index, which holds its
        // sequences itself rather than reading them through their own entries.
        let metadata_before = session.metadata_cache_stats().await;
        let index_before = session.index_cache_stats().await;
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert_eq!(
            session.index_cache_stats().await.num_entries,
            index_before.num_entries + 1
        );
        assert!(
            session.index_cache_stats().await.size_bytes - index_before.size_bytes
                >= lance_core::deepsize::DeepSizeOf::deep_size_of(index.as_ref())
        );
        let metadata_after = session.metadata_cache_stats().await;
        assert_eq!(metadata_after.num_entries, metadata_before.num_entries);
        assert_eq!(metadata_after.size_bytes, metadata_before.size_bytes);
        let again = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&index, &again));

        // A sequence lookup keeps its own content-keyed entry.
        let fragment = &dataset.manifest.fragments[1];
        let sequence = load_row_id_sequence(&dataset, fragment).await.unwrap();
        assert_eq!(
            sequence.iter().collect::<Vec<_>>(),
            (10..20).collect::<Vec<_>>()
        );
        assert_eq!(
            session.metadata_cache_stats().await.num_entries,
            metadata_before.num_entries + 1
        );
    }

    #[rstest::rstest]
    #[case::metadata_disabled(4096, 0, true)]
    #[case::index_disabled(0, 1 << 20, false)]
    #[case::index_too_small(1, 1 << 20, false)]
    #[tokio::test]
    async fn test_row_id_index_cache_budget(
        #[case] index_capacity: usize,
        #[case] metadata_capacity: usize,
        #[case] is_cached: bool,
    ) {
        let session = Arc::new(Session::new(
            index_capacity,
            metadata_capacity,
            Default::default(),
        ));
        let batch = sequence_batch(0..30);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 10,
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let metadata_before = session.metadata_cache_stats().await;
        let entries_before = session.index_cache_stats().await.num_entries;
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert_eq!(
            index.get(21).unwrap(),
            Some(RowAddress::new_from_parts(2, 1))
        );
        let weak = Arc::downgrade(&index);
        drop(index);
        assert_eq!(weak.upgrade().is_some(), is_cached);
        assert_eq!(
            session.index_cache_stats().await.num_entries,
            entries_before + usize::from(is_cached)
        );
        assert_eq!(
            session.metadata_cache_stats().await.size_bytes,
            metadata_before.size_bytes
        );

        let reloaded = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert_eq!(
            reloaded.get(21).unwrap(),
            Some(RowAddress::new_from_parts(2, 1))
        );
        assert!(reloaded.get(30).unwrap().is_none());
    }

    #[tokio::test]
    async fn test_row_id_index_eviction_and_reload() {
        let session = Arc::new(Session::new(4096, 4096, Default::default()));
        let batch = sequence_batch(0..30);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 10,
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let metadata_before = session.metadata_cache_stats().await;
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        let weak = Arc::downgrade(&index);
        drop(index);
        assert!(weak.upgrade().is_some());

        // QuickCache resists scans of small cold entries. Compete with other
        // loaded indices of the same size, without touching this one's recency.
        let table = dataset.table_view().to_table();
        let no_cache = lance_core::cache::LanceCache::no_cache();
        for version in 100..132 {
            let competing_index =
                lance_table_runtime::rowids::get_row_id_index_with_cache(&table, true, &no_cache)
                    .await
                    .unwrap()
                    .unwrap();
            let key = RowIdIndexKey {
                version,
                with_deletions: true,
                e_tag: Some("pressure"),
            };
            dataset
                .index_cache
                .insert_with_key(&key, competing_index)
                .await;
            assert!(dataset.index_cache.get_with_key(&key).await.is_some());
        }
        assert!(weak.upgrade().is_none());
        let reloaded = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert_eq!(
            reloaded.get(21).unwrap(),
            Some(RowAddress::new_from_parts(2, 1))
        );
        assert!(reloaded.get(30).unwrap().is_none());
        assert!(session.index_cache_stats().await.size_bytes <= 4096);
        assert_eq!(
            session.metadata_cache_stats().await.size_bytes,
            metadata_before.size_bytes
        );
    }

    #[tokio::test]
    async fn test_row_id_index_without_e_tag_is_cached() {
        let batch = sequence_batch(0..10);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        dataset.table_state.manifest_location.e_tag = None;
        let first = get_row_id_index(&dataset).await.unwrap().unwrap();
        let second = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(
            second.get(9).unwrap(),
            Some(RowAddress::new_from_parts(0, 9))
        );
    }

    #[tokio::test]
    async fn test_row_id_index_reuses_warm_spilled_sequences_after_delete() -> Result<()> {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let batch = sequence_batch(0..48);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await?;
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await?;
        compact(&mut dataset, 16).await;

        // A cold index build should leave the sequence cache empty.
        let mut dataset = Dataset::open(dir.as_str()).await?;
        let store = dataset.storage(None).await?;
        let before = get_row_id_index(&dataset).await?.unwrap();
        let fragments = &dataset.manifest().fragments;
        assert_eq!(fragments.len(), 3);
        for fragment in fragments.iter() {
            assert!(matches!(fragment.row_id_meta, Some(RowIdMeta::Column)));
            store.io_stats_incremental();
            load_row_id_sequence(&dataset, fragment).await?;
            assert!(store.io_stats_incremental().read_iops > 0);
        }

        dataset.delete("id = 1").await?;
        for fragment in dataset.get_fragments() {
            fragment.get_deletion_vector().await?;
        }
        // Only the deletion vector changed. Rebuild the index for this snapshot
        // without rereading the cached row IDs or reusing stale visibility.
        store.io_stats_incremental();
        let after = get_row_id_index(&dataset).await?.unwrap();
        let reads = store.io_stats_incremental();
        assert!(before.get(1)?.is_some());
        assert_eq!(after.get(1)?, None);
        for id in [2, 17, 40] {
            assert!(before.get(id)?.is_some());
            assert_eq!(after.get(id)?, before.get(id)?);
        }
        assert_eq!(reads.read_iops, 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_visibility_retries_spilled_row_id_read() {
        let batch = sequence_batch(0..8);
        let directory = lance_core::utils::tempfile::TempStrDir::default();
        let test_uri = directory.as_str();
        let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
        let uri = format!("file-object-store://{path_prefix}{test_uri}");
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([
                ("lance.row_lineage.spill", "true"),
                ("lance.row_lineage.inline_max_bytes", "0"),
            ])
            .await
            .unwrap();
        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id >= 4")
            .unwrap()
            .set("id", "id + 100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let mut dataset = dataset.as_ref().clone();
        let fragment_id = dataset.fragments().last().unwrap().id as u32;
        assert!(matches!(
            dataset.fragments().last().unwrap().row_id_meta,
            Some(RowIdMeta::Column)
        ));
        dataset.delete("id = 104 OR id = 106").await.unwrap();
        drop(dataset);
        let failing = Arc::new(FailingProxyStore::new());
        let dataset = DatasetBuilder::from_uri(&uri)
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![failing.clone()],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let store = dataset.storage(None).await.unwrap();
        let visibility = IndexVisibility::from_physical_rows(
            Arc::new(dataset),
            HashMap::from([(fragment_id, [1, 2, 3].into_iter().collect())]),
        );
        failing.fail_when("get_opts", "data/", "injected row-id sequence failure");
        let error = visibility.result_rows().await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }));
        assert!(
            error
                .to_string()
                .contains("injected row-id sequence failure")
        );
        failing.clear_fail_when("get_opts", "data/");
        store.io_stats_incremental();
        let rows = visibility.result_rows().await.unwrap();
        assert_eq!(rows, &RowAddrTreeMap::from_iter([5, 7]));
        assert!(store.io_stats_incremental().read_iops > 0);
        visibility.block_mask().await.unwrap();
        assert!(std::ptr::eq(rows, visibility.result_rows().await.unwrap()));
        assert_eq!(store.io_stats_incremental().read_iops, 0);
    }

    #[tokio::test]
    async fn test_row_id_index_propagates_deletion_vector_read_error() {
        let batch = sequence_batch(0..10);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let test_uri = temp_dir.as_str();
        let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
        let routed_uri = format!("file-object-store://{path_prefix}{test_uri}");
        let mut dataset = Dataset::write(
            reader,
            &routed_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id = 3").await.unwrap();
        drop(dataset);

        let failing_store = Arc::new(FailingProxyStore::new());
        failing_store.fail_when(
            "get_opts",
            "_deletions",
            "injected deletion-vector read failure",
        );
        let dataset = DatasetBuilder::from_uri(&routed_uri)
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![failing_store.clone()],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let error = get_row_id_index(&dataset).await.unwrap_err();
        assert!(matches!(&error, Error::IO { .. }));
        assert!(
            error
                .to_string()
                .contains("injected deletion-vector read failure")
        );

        let visibility = IndexVisibility::from_physical_rows(
            Arc::new(dataset.clone()),
            HashMap::from([(0, [4].into_iter().collect())]),
        );
        let error = visibility.block_mask().await.unwrap_err();
        assert!(matches!(&error, Error::IO { .. }));
        assert!(
            error
                .to_string()
                .contains("injected deletion-vector read failure")
        );

        failing_store.clear_fail_when("get_opts", "_deletions");
        assert_eq!(
            visibility.result_rows().await.unwrap(),
            &RowAddrTreeMap::from_iter([4])
        );
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(2).unwrap().is_some());
        assert!(index.get(3).unwrap().is_none());
    }

    #[tokio::test]
    async fn test_row_addrs_to_row_ids() {
        let num_rows = 25u64;
        let batch = sequence_batch(0..num_rows as i32);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();

        // Sequential assignment: row n lives at (n / 10, n % 10) with id n
        let addr = |frag: u64, offset: u64| Some((frag << 32) | offset);
        let addrs = vec![
            addr(2, 1),   // id 21
            addr(0, 3),   // id 3
            None,         // null stays null
            addr(0, 3),   // duplicates allowed
            addr(9, 0),   // missing fragment
            addr(1, 100), // out-of-range offset
        ];
        let ids = row_addrs_to_row_ids(&dataset, addrs).await.unwrap();
        assert_eq!(ids, vec![Some(21), Some(3), None, Some(3), None, None]);

        // Without stable row ids, addresses are the ids: input passes through
        let batch = sequence_batch(0..num_rows as i32);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let plain = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let addrs = vec![addr(1, 2), None];
        let ids = row_addrs_to_row_ids(&plain, addrs.clone()).await.unwrap();
        assert_eq!(ids, addrs);
    }

    #[rstest]
    #[case::small(5)]
    #[case::inline_limit(256)]
    #[case::bulk(257)]
    #[tokio::test]
    async fn test_row_ids_to_row_addrs(#[case] count: usize) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let batch = sequence_batch(0..25);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, dir.as_str(), Some(write_params))
            .await
            .unwrap();
        let original = dataset.clone();
        // Rewriting row 3 gives it a new address in a new fragment but keeps its id.
        UpdateBuilder::new(Arc::new(dataset.clone()))
            .update_where("id = 3")
            .unwrap()
            .set("id", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        dataset.checkout_latest().await.unwrap();
        dataset.delete("id = 21").await.unwrap();

        let addr = |frag, offset| Some(u64::from(RowAddress::new_from_parts(frag, offset)));
        let ids: Vec<_> = [12, 3, 21, 999, 12]
            .into_iter()
            .cycle()
            .take(count)
            .collect();
        let expected: Vec<_> = [addr(1, 2), addr(3, 0), None, None, addr(1, 2)]
            .into_iter()
            .cycle()
            .take(count)
            .collect();
        let addrs = row_ids_to_row_addrs(&dataset, &ids).await.unwrap();
        assert_eq!(addrs, expected);
        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(
            row_ids_to_row_addrs(&reopened, &ids).await.unwrap(),
            expected
        );
        assert_eq!(
            row_ids_to_row_addrs(&original, &ids[..5]).await.unwrap(),
            [addr(1, 2), addr(0, 3), addr(2, 1), None, addr(1, 2)]
        );
        assert!(
            row_ids_to_row_addrs(&dataset, &[])
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            row_addrs_to_row_ids(&dataset, addrs[..5].to_vec())
                .await
                .unwrap(),
            [Some(12), Some(3), None, None, Some(12)]
        );

        // Without stable row ids, ids are the addresses: input passes through
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let plain = Dataset::write(reader, "memory://", None).await.unwrap();
        let ids = [(1u64 << 32) | 2, 999];
        assert_eq!(
            row_ids_to_row_addrs(&plain, &ids).await.unwrap(),
            vec![Some(ids[0]), Some(ids[1])]
        );
    }

    #[tokio::test]
    async fn test_row_ids_overwrite() {
        // Validate we don't re-use after overwriting
        let num_rows = 10u64;
        let batch = sequence_batch(0..num_rows as i32);

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let tmp_path = &temp_dir;
        let dataset = Dataset::write(reader, tmp_path, Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.manifest().next_row_id, num_rows);

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, tmp_path, Some(write_params))
            .await
            .unwrap();

        // Overwriting should NOT reset the row id counter.
        assert_eq!(dataset.manifest().next_row_id, 2 * num_rows);
        // Nor the fragment id counter: ids are a high water mark, so the
        // overwritten fragment cannot alias the one it replaced.
        assert_eq!(dataset.manifest.fragments[0].id, 1);

        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(0).unwrap().is_none());
        assert!(index.get(num_rows).unwrap().is_some());
    }

    /// Fragment ids are a high water mark within one dataset, but a dataset
    /// dropped and recreated at the same URI restarts them at 0 while sharing the
    /// cache namespace of its predecessor (see #7645). The two generations must
    /// still be told apart.
    #[rstest]
    #[tokio::test]
    async fn test_row_ids_recreate_at_same_uri(#[values(false, true)] has_e_tag: bool) {
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let tmp_path = &temp_dir;
        // Shared so the cache stays warm across the drop, as it would for a host
        // that keeps one session open for the lifetime of the process.
        let session = Arc::new(Session::default());
        let write = |rows: Range<i32>| {
            let batch = sequence_batch(rows);
            let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
            let params = WriteParams {
                enable_stable_row_ids: true,
                session: Some(session.clone()),
                ..Default::default()
            };
            async move {
                Dataset::write(reader, tmp_path, Some(params))
                    .await
                    .unwrap()
            }
        };

        let mut dataset = write(0..100).await;
        if !has_e_tag {
            dataset.table_state.manifest_location.e_tag = None;
        }
        let sequence = load_row_id_sequence(&dataset, &dataset.manifest.fragments[0])
            .await
            .unwrap();
        assert_eq!(sequence.len(), 100);
        // Keep this generation's index warm to check that a recreated dataset
        // at the same URI and version cannot reuse it.
        get_row_id_index(&dataset).await.unwrap().unwrap();

        // Reloading the unchanged fragment must still hit: keying on contents has
        // to leave the sequence cacheable, not just make it distinguishable.
        let hits_before = session.metadata_cache_stats().await.hits;
        load_row_id_sequence(&dataset, &dataset.manifest.fragments[0])
            .await
            .unwrap();
        assert_eq!(session.metadata_cache_stats().await.hits, hits_before + 1);

        drop(dataset);
        std::fs::remove_dir_all(tmp_path.as_str()).unwrap();

        // Shorter than the dataset it replaces, so a stale hit is observable: an
        // equal-length sequence would be byte-identical and harmless.
        let mut dataset = write(0..60).await;
        if !has_e_tag {
            dataset.table_state.manifest_location.e_tag = None;
        }
        assert_eq!(dataset.manifest.fragments[0].id, 0);

        let sequence = load_row_id_sequence(&dataset, &dataset.manifest.fragments[0])
            .await
            .unwrap();
        assert_eq!(
            sequence.iter().collect::<Vec<_>>(),
            (0..60).collect::<Vec<_>>()
        );

        // The same goes for the index: row id 60 exists only in the dropped
        // generation, whose index is still in the session cache.
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(60).unwrap().is_none());
        assert_eq!(
            index.get(59).unwrap(),
            Some(RowAddress::new_from_parts(0, 59))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_row_id_index_after_manifest_replacement(#[values(false, true)] has_e_tag: bool) {
        let batch = sequence_batch(0..4);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, "memory://", Some(params))
            .await
            .unwrap();
        dataset.delete("id = 1").await.unwrap();
        // Pin an ETag in that arm even if the test store omits one.
        dataset.table_state.manifest_location.e_tag = has_e_tag.then(|| "published".to_string());
        let original = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(original.get(1).unwrap().is_none());

        let mut physical_view = dataset.clone();
        let manifest = Arc::make_mut(&mut physical_view.manifest);
        assert!(
            Arc::make_mut(&mut manifest.fragments)[0]
                .deletion_file
                .take()
                .is_some()
        );
        assert_eq!(physical_view.manifest.version, dataset.manifest.version);

        let physical = get_row_id_index(&physical_view).await.unwrap().unwrap();
        assert_eq!(
            physical.get(1).unwrap(),
            Some(RowAddress::new_from_parts(0, 1))
        );
        let physical_again = get_row_id_index(&physical_view).await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&physical, &physical_again));
        let original_again = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&original, &original_again));
        assert!(original_again.get(1).unwrap().is_none());
    }

    #[tokio::test]
    async fn test_compaction_after_recreate() {
        // Compaction rechunks the row id sequences of the fragments it merges, so
        // a sequence cached for a dropped dataset does not just misreport ids, it
        // writes ids the fragments do not hold back into the manifest.
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let tmp_path = &temp_dir;
        let session = Arc::new(Session::default());
        let params = WriteParams {
            enable_stable_row_ids: true,
            session: Some(session.clone()),
            ..Default::default()
        };

        let write = |rows: Range<i32>, mode: WriteMode| {
            let batch = sequence_batch(rows);
            let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
            let params = WriteParams {
                mode,
                ..params.clone()
            };
            async move {
                Dataset::write(reader, tmp_path, Some(params))
                    .await
                    .unwrap()
            }
        };

        let dataset = write(0..100, WriteMode::Create).await;
        load_row_id_sequence(&dataset, &dataset.manifest.fragments[0])
            .await
            .unwrap();

        drop(dataset);
        std::fs::remove_dir_all(tmp_path.as_str()).unwrap();

        // The recreated dataset holds 60 rows in fragment 0, not the 100 cached
        // above, and a second fragment so compaction has something to merge.
        write(0..60, WriteMode::Create).await;
        let mut dataset = write(0..100, WriteMode::Append).await;

        compact(&mut dataset, 1024).await;

        assert_eq!(dataset.count_rows(None).await.unwrap(), 160);
        let mut scan = dataset.scan();
        scan.with_row_id();
        let batch = scan.try_into_batch().await.unwrap();
        let row_ids = batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        // A stale 100-long sequence would rechunk 0..100 onto the 60 rows of
        // fragment 0 and shift everything after it.
        assert_eq!(row_ids, (0..160).collect::<HashSet<_>>());
    }

    #[tokio::test]
    async fn test_row_ids_append() {
        // Validate we handle row ids well when appending concurrently.
        fn write_batch(uri: &str, start: i32) -> impl Future<Output = Result<()>> + '_ {
            let batch = sequence_batch(start..(start + 10));
            let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
            let write_params = WriteParams {
                enable_stable_row_ids: true,
                mode: WriteMode::Append,
                ..Default::default()
            };
            async move {
                let _ = Dataset::write(reader, uri, Some(write_params)).await?;
                Ok(())
            }
        }

        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let tmp_path = &temp_dir;
        let mut start = 0;
        // Just do one first to create the dataset.
        write_batch(tmp_path, start).await.unwrap();
        start += 10;
        // Now do the rest concurrently.
        let futures = (0..5)
            .map(|offset| write_batch(tmp_path, start + offset * 10))
            .collect::<Vec<_>>();
        futures::future::try_join_all(futures).await.unwrap();

        let dataset = DatasetBuilder::from_uri(tmp_path).load().await.unwrap();

        assert_eq!(dataset.manifest().next_row_id, 60);

        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(0).unwrap().is_some());
        assert!(index.get(60).unwrap().is_none());
    }

    #[tokio::test]
    async fn test_scan_row_ids() {
        // Write dataset with multiple files -> _rowid != _rowaddr
        // Scan with and without each.;
        let batch = sequence_batch(0..6);

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        for with_row_id in [true, false] {
            for with_row_address in &[true, false] {
                for projection in &[vec![], vec!["id"]] {
                    if !with_row_id && !with_row_address && projection.is_empty() {
                        continue;
                    }

                    let mut scan = dataset.scan();
                    if with_row_id {
                        scan.with_row_id();
                    }
                    if *with_row_address {
                        scan.with_row_address();
                    }
                    let scan = scan.project(projection).unwrap();
                    let result = scan.try_into_batch().await.unwrap();

                    if with_row_id {
                        let row_ids = result[ROW_ID]
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap();
                        let expected = vec![0, 1, 2, 3, 4, 5].into();
                        assert_eq!(row_ids, &expected);
                    }

                    if *with_row_address {
                        let row_addrs = result[ROW_ADDR]
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .unwrap();
                        let expected =
                            vec![0, 1, 1 << 32, (1 << 32) + 1, 2 << 32, (2 << 32) + 1].into();
                        assert_eq!(row_addrs, &expected);
                    }

                    if !projection.is_empty() {
                        let ids = result["id"].as_any().downcast_ref::<Int32Array>().unwrap();
                        let expected = vec![0, 1, 2, 3, 4, 5].into();
                        assert_eq!(ids, &expected);
                    }
                }
            }
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_delete_with_row_ids(#[values(true, false)] with_scalar_index: bool) {
        let batch = sequence_batch(0..6);

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        if with_scalar_index {
            dataset
                .create_index(
                    &["id"],
                    IndexType::Scalar,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }

        dataset.delete("id = 3 or id = 4").await.unwrap();

        let mut scan = dataset.scan();
        scan.with_row_id().with_row_address();
        let result = scan.try_into_batch().await.unwrap();

        let row_ids = result[ROW_ID]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let expected = vec![0, 1, 2, 5].into();
        assert_eq!(row_ids, &expected);

        let row_addrs = result[ROW_ADDR]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let expected = vec![0, 1, 1 << 32, (2 << 32) + 1].into();
        assert_eq!(row_addrs, &expected);
    }

    #[tokio::test]
    async fn test_row_ids_update() {
        // With stable row ids an update remaps the row's id onto the rewritten
        // row's address; it does not mint a new id.
        let num_rows = 5u64;
        let batch = sequence_batch(0..num_rows as i32);

        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(dataset.manifest().next_row_id, num_rows);

        let update_result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 3")
            .unwrap()
            .set("id", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        let dataset = update_result.new_dataset;
        let index = get_row_id_index(&dataset).await.unwrap().unwrap();
        assert!(index.get(0).unwrap().is_some());
        // the updated row ids mapping to new address
        assert_eq!(
            index.get(3).unwrap(),
            Some(RowAddress::new_from_parts(1, 0))
        );
        // there is no new row id
        assert_eq!(index.get(5).unwrap(), None);
    }

    /// 100 sequential rows across 4 fragments with every third row deleted.
    async fn deleted_thirds_dataset(enable_stable_row_ids: bool) -> Dataset {
        let batch = sequence_batch(0..100);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids,
            max_rows_per_file: 25,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        dataset.delete("id % 3 = 0").await.unwrap();
        dataset
    }

    #[rstest::rstest]
    #[case::interleaved((0..100).collect(), (0..100).filter(|id| id % 3 != 0).collect())]
    #[case::all_deleted(vec![0, 3, 9], vec![])]
    #[case::all_live(vec![1, 2, 50, 98], vec![1, 2, 50, 98])]
    #[tokio::test]
    async fn test_filter_deleted_ids_with_stable_row_ids(
        #[case] ids: Vec<u64>,
        #[case] expected: Vec<u64>,
    ) {
        // Regression test for https://github.com/lance-format/lance/issues/7701:
        // filter_deleted_ids must return exactly the live ids, in order.
        // Sequential inserts, so stable row id == id column value.
        let dataset = deleted_thirds_dataset(true).await;
        assert_eq!(dataset.filter_deleted_ids(&ids).await.unwrap(), expected);
    }

    #[tokio::test]
    async fn test_filter_deleted_ids_without_stable_row_ids() {
        // Non-stable: ids are row addresses; only deleted rows drop out.
        let dataset = deleted_thirds_dataset(false).await;

        // Row addresses: fragment (id / 25) << 32 | offset (id % 25).
        let addr = |id: u64| (id / 25) << 32 | (id % 25);
        let ids = (0..100).map(addr).collect::<Vec<u64>>();
        let expected = (0..100)
            .filter(|id| id % 3 != 0)
            .map(addr)
            .collect::<Vec<u64>>();
        assert_eq!(dataset.filter_deleted_ids(&ids).await.unwrap(), expected);
    }

    fn build_rowid_to_i_map(row_ids: &UInt64Array, i_array: &Int32Array) -> HashMap<u64, i32> {
        row_ids
            .values()
            .iter()
            .zip(i_array.values().iter())
            .map(|(&row_id, &i)| (row_id, i))
            .collect()
    }

    async fn scan_rowid_map(dataset: &Dataset) -> HashMap<u64, i32> {
        let mut scan = dataset.scan();
        scan.with_row_id();
        scan.scan_in_order(true);
        let result = scan.try_into_batch().await.unwrap();
        let i = result["i"].as_any().downcast_ref::<Int32Array>().unwrap();
        let row_ids = result[ROW_ID]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        build_rowid_to_i_map(row_ids, i)
    }

    pub(super) async fn compact(dataset: &mut Dataset, target_rows: usize) {
        let options = CompactionOptions {
            target_rows_per_fragment: target_rows,
            ..Default::default()
        };
        let _ = compact_files(dataset, options, None).await.unwrap();
    }

    pub(super) async fn delete(dataset: &mut Dataset, expr: &str) {
        dataset.delete(expr).await.unwrap();
    }

    #[tokio::test]
    async fn test_range_segments_are_opt_in() {
        use lance_table::format::pb;
        use lance_table::transaction::RANGE_SEGMENTS_CONFIG_KEY;
        use prost::Message;

        /// Wire-level segment kinds of every fragment, and whether the decoded
        /// form folded any of them into a compact `Ranges` segment.
        fn segment_shapes(dataset: &Dataset) -> (Vec<&'static str>, bool, usize) {
            let mut kinds = Vec::new();
            let mut folded = false;
            let mut bytes = 0;
            for fragment in dataset.manifest.fragments.iter() {
                let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
                    panic!("expected inline row ids, got {:?}", fragment.row_id_meta);
                };
                bytes += data.len();
                let wire = pb::RowIdSequence::decode(&data[..]).unwrap();
                kinds.extend(wire.segments.iter().map(|segment| match segment.segment {
                    Some(pb::u64_segment::Segment::Range(_)) => "range",
                    Some(pb::u64_segment::Segment::RangeWithBitmap(_)) => "bitmap",
                    _ => "other",
                }));
                folded |= read_row_ids(&data[..])
                    .unwrap()
                    .segments()
                    .iter()
                    .any(|segment| matches!(segment, U64Segment::Ranges { .. }));
            }
            (kinds, folded, bytes)
        }

        // Deleting a contiguous block inside every fragment leaves each row id
        // sequence as a range with one long run of holes, which `delete`
        // encodes as a bitmap segment; compaction carries those segments over.
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(4),
                FragmentRowCount::from(500),
                Some(WriteParams {
                    max_rows_per_file: 500,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        delete(&mut dataset, "i % 500 >= 100 and i % 500 < 400").await;
        compact(&mut dataset, 5000).await;
        let map_before = scan_rowid_map(&dataset).await;
        assert_eq!(map_before.len(), 800);

        // Without the opt-in the bitmaps stay.
        let (kinds, folded, bytes_before) = segment_shapes(&dataset);
        assert!(kinds.contains(&"bitmap") && !folded, "{kinds:?}");

        // Opting in re-encodes every eligible fragment in the same commit: on
        // the wire only plain `Range` segments, folded back when decoded.
        dataset
            .update_config([(RANGE_SEGMENTS_CONFIG_KEY, "true")])
            .await
            .unwrap();
        let (kinds, folded, bytes_after) = segment_shapes(&dataset);
        assert!(kinds.iter().all(|kind| *kind == "range"), "{kinds:?}");
        assert!(
            bytes_after < bytes_before,
            "{bytes_after} >= {bytes_before}"
        );
        assert!(
            folded,
            "fragments with 300 contiguous holes each should fold into Ranges"
        );
        assert_eq!(
            dataset.manifest().reader_feature_flags,
            lance_table::feature_flags::FLAG_STABLE_ROW_IDS,
            "the wire format did not change, so no new reader flag"
        );

        // Reads see the same row ids; a take by row id resolves through the
        // compact segments.
        let map_after = scan_rowid_map(&dataset).await;
        assert_eq!(map_before, map_after);
        let mut sample: Vec<u64> = map_before.keys().copied().collect();
        sample.sort_unstable();
        let sample: Vec<u64> = sample.into_iter().step_by(97).collect();
        let taken = dataset
            .take_rows(
                &sample,
                ProjectionRequest::from_columns(["i"], dataset.schema()),
            )
            .await
            .unwrap();
        assert_eq!(taken.num_rows(), sample.len());
        let index = get_row_id_index(&Arc::new(dataset.clone()))
            .await
            .unwrap()
            .unwrap();
        for row_id in &sample {
            assert!(index.get(*row_id).unwrap().is_some(), "row id {row_id}");
        }

        // Later commits keep re-encoding only what changed, and the manifest
        // re-read from storage folds the same way.
        delete(&mut dataset, "i = 10").await;
        let reopened = dataset
            .checkout_version(dataset.manifest().version)
            .await
            .unwrap();
        let (kinds, folded, _) = segment_shapes(&reopened);
        assert!(
            kinds.iter().all(|kind| *kind == "range") && folded,
            "{kinds:?}"
        );
        assert_eq!(scan_rowid_map(&reopened).await.len(), 799);
    }

    #[tokio::test]
    async fn test_stable_row_id_after_multiple_deletion_and_compaction() {
        async fn delete(dataset: &mut Dataset, expr: &str) {
            dataset.delete(expr).await.unwrap();
        }

        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(128)),
            )
            .col(
                "category",
                lance_datagen::array::cycle::<Int32Type>(vec![1, 2, 3]),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(6),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: true,
                    enable_v2_manifest_paths: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        // first delete and compact
        delete(&mut dataset, "i = 2 or i = 3 or i = 5").await;
        let map_before = scan_rowid_map(&dataset).await;
        compact(&mut dataset, 20).await;
        let map_after = scan_rowid_map(&dataset).await;

        // verify row id
        assert_eq!(
            map_before.keys().collect::<HashSet<_>>(),
            map_after.keys().collect::<HashSet<_>>()
        );
        for row_id in map_before.keys() {
            assert_eq!(map_before[row_id], map_after[row_id]);
        }

        // second delete
        delete(&mut dataset, "i = 9").await;
        let mut scan = dataset.scan();
        let result = scan
            .filter("i >= 0")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = result["i"].as_any().downcast_ref::<Int32Array>().unwrap();
        let id_set = ids.values().iter().copied().collect::<HashSet<_>>();
        let expected: Vec<i32> = (0..60)
            .filter(|&i| i != 2 && i != 3 && i != 5 && i != 9)
            .collect();
        assert_eq!(id_set, expected.iter().copied().collect::<HashSet<_>>());

        // get the row_id where i == 15
        let mut scan = dataset.scan();
        scan.with_row_id();
        scan.scan_in_order(true);
        let result = scan
            .filter("i == 15")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let row_id_vec = result[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();

        // third delete and compact
        delete(&mut dataset, "i = 15 or i = 25").await;
        let map_before = scan_rowid_map(&dataset).await;
        compact(&mut dataset, 30).await;
        let map_after = scan_rowid_map(&dataset).await;

        assert_eq!(
            map_before.keys().collect::<HashSet<_>>(),
            map_after.keys().collect::<HashSet<_>>()
        );
        for row_id in map_before.keys() {
            assert_eq!(map_before[row_id], map_after[row_id]);
        }

        // verify the rowid represent i == 15 has been deleted
        let result = dataset
            .take_rows(&row_id_vec, Schema::try_from(dataset.schema()).unwrap())
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 0);
    }

    #[tokio::test]
    async fn test_stable_row_id_after_deletion_update_and_compaction() {
        // gen dataset
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "i",
                lance_datagen::array::step::<arrow_array::types::Int32Type>(),
            )
            .col(
                "category",
                lance_datagen::array::cycle::<Int32Type>(vec![1, 2, 3]),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(6),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: true,
                    enable_v2_manifest_paths: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        // delete some rows
        delete(&mut dataset, "i = 2 or i = 3 or i = 5").await;
        let map_before = scan_rowid_map(&dataset).await;

        // update some rows
        let updated_dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("i >= 15")
            .unwrap()
            .set("category", "999")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        // compact the dataset
        let mut dataset = Arc::try_unwrap(updated_dataset).expect("no other Arc references");
        compact(&mut dataset, 20).await;
        let map_after = scan_rowid_map(&dataset).await;

        // verify row id
        assert_eq!(
            map_before.keys().collect::<HashSet<_>>(),
            map_after.keys().collect::<HashSet<_>>()
        );
        for row_id in map_before.keys() {
            assert_eq!(map_before[row_id], map_after[row_id]);
        }

        // verify category filed
        let mut scan = dataset.scan();
        scan.with_row_id();
        scan.scan_in_order(true);
        let result = scan.try_into_batch().await.unwrap();
        let i = result["i"].as_any().downcast_ref::<Int32Array>().unwrap();
        let category = result["category"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for idx in 0..i.len() {
            if i.value(idx) >= 15 {
                assert_eq!(category.value(idx), 999);
            }
        }
    }

    #[tokio::test]
    async fn test_translate_addr_treemap_empty_oob_bitmap_and_update_semantics() {
        use lance_select::RowSetOps;
        use roaring::RoaringBitmap;

        // Create a stable-row-id dataset large enough to trigger both DeletionVector::Set
        // and DeletionVector::Bitmap (> 5,000 deletions) and spawn_cpu (> 4,096 rows).
        let num_rows = 12_000i32;
        let batch = sequence_batch(0..num_rows);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 12_000,
            ..Default::default()
        };
        let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
            .await
            .unwrap();
        // Delete 6,000 even rows -> promotes DeletionVector to Bitmap (> 5,000 threshold).
        dataset.delete("id % 2 = 0").await.unwrap();

        // 1. Fast path `r.start == 0`: selecting ONLY deleted rows must return an
        //    empty RowAddrTreeMap (`is_empty() == true`), never an empty Partial bitmap.
        let mut only_deleted = RowAddrTreeMap::new();
        only_deleted.insert_bitmap(0, RoaringBitmap::from_iter((0..100u32).step_by(2)));
        let translated_empty = translate_addr_treemap_to_row_ids(&dataset, &only_deleted)
            .await
            .unwrap();
        assert!(translated_empty.is_empty());
        assert_eq!(translated_empty.len(), Some(0));

        // 2. Fast path `r.start == 0`: undeleted OOB offset must report Error::internal
        //    naming the first out-of-bounds offset.
        let mut oob = RowAddrTreeMap::new();
        oob.insert_bitmap(0, RoaringBitmap::from_iter([1u32, 12_000, 12_005]));
        let err = translate_addr_treemap_to_row_ids(&dataset, &oob)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("physical_offset=12000"),
            "unexpected error: {err}"
        );

        // 3. Large Bitmap deletion vector + spawn_cpu (> 4096 offsets).
        let mut all_partial = RowAddrTreeMap::new();
        all_partial.insert_bitmap(0, RoaringBitmap::from_iter(0..12_000u32));
        let translated_partial = translate_addr_treemap_to_row_ids(&dataset, &all_partial)
            .await
            .unwrap();
        let expected_odd: RowAddrTreeMap = (0..12_000u64).filter(|x| x % 2 == 1).collect();
        assert_eq!(translated_partial, expected_odd);

        // 4. Full fragment marker with Bitmap deletions.
        let mut full = RowAddrTreeMap::new();
        full.insert_fragment(0);
        let translated_full = translate_addr_treemap_to_row_ids(&dataset, &full)
            .await
            .unwrap();
        assert_eq!(translated_full, expected_odd);

        // 5. Update rows -> same stable row IDs exist as deleted in frag 0 and live in frag 1.
        let updated = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id IN (1, 3, 5, 7, 9)")
            .unwrap()
            .set("id", "id + 100000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let mut both_frags = RowAddrTreeMap::new();
        for frag in updated.get_fragments() {
            both_frags.insert_fragment(frag.id() as u32);
        }
        let translated_updated = translate_addr_treemap_to_row_ids(&updated, &both_frags)
            .await
            .unwrap();
        assert_eq!(translated_updated, expected_odd);
    }

    #[tokio::test]
    async fn test_translate_addr_treemap_bounds_concurrent_live_sequences() {
        use roaring::RoaringBitmap;
        use std::sync::{Mutex, Weak};

        // 24 fragments with sparse 1-row hits each, batch cap = 4.
        // Verifies prior batches drop their `Arc<RowIdSequence>` before later
        // batches load, for both inline sparse hits and `spawn_cpu` batches.
        let num_fragments = 24u32;
        let max_batch_fragments = 4usize;

        for (case_name, hits_per_fragment) in
            [("sparse_inline", 1u32), ("spawn_cpu_batch", 1500u32)]
        {
            let mut addrs = RowAddrTreeMap::new();
            let mut expected = RowAddrTreeMap::new();
            for frag_id in 0..num_fragments {
                let base_id = u64::from(frag_id) * 10_000;
                let mut bm = RoaringBitmap::new();
                for off in 0..hits_per_fragment {
                    let phys_off = off * 2 + 1;
                    bm.insert(phys_off);
                    expected.insert(base_id + u64::from(phys_off));
                }
                addrs.insert_bitmap(frag_id, bm);
            }

            let tracked: Arc<Mutex<Vec<Weak<RowIdSequence>>>> = Arc::new(Mutex::new(Vec::new()));
            let peak_live: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));

            let actual = translate_addr_treemap_with_loader(&addrs, max_batch_fragments, |fid| {
                let tracked = tracked.clone();
                let peak_live = peak_live.clone();
                Some(async move {
                    let base_id = u64::from(fid) * 10_000;
                    let seq = Arc::new(RowIdSequence::from(base_id..base_id + 10_000));
                    {
                        let mut guard = tracked.lock().unwrap();
                        guard.push(Arc::downgrade(&seq));
                        let live_now = guard.iter().filter(|w| w.strong_count() > 0).count();
                        let mut peak = peak_live.lock().unwrap();
                        if live_now > *peak {
                            *peak = live_now;
                        }
                    }
                    tokio::task::yield_now().await;
                    Ok((seq, None))
                })
            })
            .await
            .unwrap();

            assert_eq!(actual, expected, "case={case_name}");
            let observed_peak = *peak_live.lock().unwrap();
            assert!(
                observed_peak <= max_batch_fragments,
                "case={case_name}: peak simultaneously live sequences {observed_peak} exceeded batch cap {max_batch_fragments}"
            );
            let remaining_live = tracked
                .lock()
                .unwrap()
                .iter()
                .filter(|w| w.strong_count() > 0)
                .count();
            assert_eq!(
                remaining_live, 0,
                "case={case_name}: sequences still alive after translation finished"
            );
        }
    }

    #[tokio::test]
    async fn test_translate_fragmented_ranges_and_all_segments() {
        use lance_table::rowids::{segment::U64Segment, write_row_ids};

        // Build a single sequence containing all 6 `U64Segment` variants,
        // including a `Ranges` segment (folded on wire decode) with multiple
        // runs and multiple small `Range` segments packed inside the same
        // 65,536-row Roaring container and crossing the 65,536 boundary.
        let mut raw_seq = RowIdSequence::from(10_000..10_100);
        raw_seq.extend(RowIdSequence::from(20_000..20_100));
        // Consecutive ascending disjoint Range segments fold into `U64Segment::Ranges`
        // when round-tripped through `write_row_ids` / `read_row_ids`.
        for (start, end) in [
            (30_000u64, 30_010u64),
            (30_020, 30_050),
            (30_080, 30_200),
            (30_250, 30_600),
            (30_700, 30_900),
            (30_950, 31_000),
        ] {
            raw_seq.extend(RowIdSequence::from(start..end));
        }
        // Round-trip the prefix through wire decode to materialize a real `U64Segment::Ranges`.
        let mut seq = read_row_ids(&write_row_ids(&raw_seq)).unwrap();
        assert!(
            seq.segments()
                .iter()
                .any(|s| matches!(s, U64Segment::Ranges { .. })),
            "wire decode should fold ascending disjoint Range runs into U64Segment::Ranges"
        );
        // Append RangeWithHoles, RangeWithBitmap, SortedArray, Array, plus 20
        // non-ascending Range segments spanning past the 65,536 container boundary.
        let holes_vals: Vec<u64> = (40_000..40_200).filter(|x| x % 50 != 7).collect();
        assert!(matches!(
            U64Segment::from_slice(&holes_vals),
            U64Segment::RangeWithHoles { .. }
        ));
        seq.extend(RowIdSequence::try_from_iter(holes_vals).unwrap());

        let bmp_vals: Vec<u64> = (50_000..50_500).filter(|x| x % 3 != 1).collect();
        assert!(matches!(
            U64Segment::from_slice(&bmp_vals),
            U64Segment::RangeWithBitmap { .. }
        ));
        seq.extend(RowIdSequence::try_from_iter(bmp_vals).unwrap());

        let sorted_arr_vals = vec![60_001u64, 100_000, 150_000, 190_000];
        assert!(matches!(
            U64Segment::from_slice(&sorted_arr_vals),
            U64Segment::SortedArray(_)
        ));
        seq.extend(RowIdSequence::try_from_iter(sorted_arr_vals).unwrap());

        let unsorted_vals = vec![270_050u64, 270_010, 270_099, 270_005];
        assert!(matches!(
            U64Segment::from_slice(&unsorted_vals),
            U64Segment::Array(_)
        ));
        seq.extend(RowIdSequence::try_from_iter(unsorted_vals).unwrap());

        for i in 0..20u64 {
            let base = 500_000 - i * 5_000;
            seq.extend(RowIdSequence::from(base..(base + 4_000)));
        }
        let seq = Arc::new(seq);
        let total = seq.len() as u32;

        // Scattered deletions across variants.
        let mut dv_bm = roaring::RoaringBitmap::new();
        for off in (0..total).step_by(17) {
            dv_bm.insert(off);
        }
        let dv = Arc::new(DeletionVector::Bitmap(dv_bm.clone()));

        let naive_expected = |sel: &RowAddrSelection| -> RowAddrTreeMap {
            let mut expected = RowAddrTreeMap::new();
            match sel {
                RowAddrSelection::Full => {
                    for off in 0..total {
                        if !dv_bm.contains(off) {
                            expected.insert(seq.get(off as usize).unwrap());
                        }
                    }
                }
                RowAddrSelection::Partial(bm) => {
                    for off in bm.iter() {
                        if !dv_bm.contains(off) {
                            expected.insert(seq.get(off as usize).unwrap());
                        }
                    }
                }
            }
            expected
        };

        // 1. Full selection (tests `add_full_sequence_excluding_deletions` on `Ranges`).
        let mut full_addrs = RowAddrTreeMap::new();
        full_addrs.insert_fragment(0);
        let full_got = translate_addr_treemap_with_loader(&full_addrs, 1, |_| {
            let seq = seq.clone();
            let dv = Some(dv.clone());
            Some(async move { Ok((seq, dv)) })
        })
        .await
        .unwrap();
        assert_eq!(full_got, naive_expected(&RowAddrSelection::Full));

        // 2. Sparse selection (<= 256 rows across all 6 variants).
        let mut sparse_bm = roaring::RoaringBitmap::new();
        let mut seg_off = 0u32;
        for seg in seq.segments() {
            let len = seg.len() as u32;
            if len > 0 {
                sparse_bm.insert(seg_off);
                sparse_bm.insert(seg_off + len / 2);
                sparse_bm.insert(seg_off + len - 1);
            }
            seg_off += len;
        }
        for boundary in [65_535u32, 65_536, total - 1] {
            if boundary < total {
                sparse_bm.insert(boundary);
            }
        }
        assert!(sparse_bm.len() <= 256);
        let mut sparse_addrs = RowAddrTreeMap::new();
        sparse_addrs.insert_bitmap(0, sparse_bm.clone());
        let sparse_got = translate_addr_treemap_with_loader(&sparse_addrs, 1, |_| {
            let seq = seq.clone();
            let dv = Some(dv.clone());
            Some(async move { Ok((seq, dv)) })
        })
        .await
        .unwrap();
        assert_eq!(
            sparse_got,
            naive_expected(&RowAddrSelection::Partial(sparse_bm))
        );

        // 3. Dense selection (> 256 rows, hitting both `Ranges` dense path and
        // multi-container `Range` segments with shared `container_cursor`).
        let dense_bm: roaring::RoaringBitmap = (0..total).step_by(2).collect();
        let mut dense_addrs = RowAddrTreeMap::new();
        dense_addrs.insert_bitmap(0, dense_bm.clone());
        let dense_got = translate_addr_treemap_with_loader(&dense_addrs, 1, |_| {
            let seq = seq.clone();
            let dv = Some(dv.clone());
            Some(async move { Ok((seq, dv)) })
        })
        .await
        .unwrap();
        assert_eq!(
            dense_got,
            naive_expected(&RowAddrSelection::Partial(dense_bm))
        );

        // 4. Out-of-bounds live offset still reports exact `first_oob`.
        let mut oob_bm = roaring::RoaringBitmap::new();
        oob_bm.insert(5);
        oob_bm.insert(total + 3);
        let mut oob_addrs = RowAddrTreeMap::new();
        oob_addrs.insert_bitmap(0, oob_bm);
        let err = translate_addr_treemap_with_loader(&oob_addrs, 1, |_| {
            let seq = seq.clone();
            Some(async move { Ok((seq, None)) })
        })
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("physical_offset={}", total + 3)),
            "unexpected OOB error: {err}"
        );
    }

    #[tokio::test]
    async fn test_row_addrs_to_row_ids_vs_live_lookup_deleted_and_fragmented() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_dataset_with_params(
                dir.as_str(),
                FragmentCount::from(12),
                FragmentRowCount::from(20),
                Some(WriteParams {
                    max_rows_per_file: 20,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // Fragment the row-id sequence by deleting rows from every fragment and compacting.
        dataset.delete("i % 5 = 0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 500,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        // Delete one live row in the compacted fragment without compacting again
        // so the physical slot stays in the fragment's RowIdSequence + DeletionVector.
        let frag = dataset.fragments()[0].clone();
        let frag_id = frag.id as u32;
        let seq = load_row_id_sequence(&dataset, &frag).await.unwrap();
        let seq_len = seq.len() as u32;
        dataset.delete("i = 2").await.unwrap();

        let deleted_offset = {
            let dv = dataset
                .get_fragment(frag_id as usize)
                .unwrap()
                .get_deletion_vector()
                .await
                .unwrap()
                .unwrap();
            (*dv).clone().into_iter().next().unwrap()
        };
        let live_offset = if deleted_offset == 0 { 1 } else { 0 };
        let mid_offset = seq_len / 2;
        let tail_offset = seq_len - 1;
        let deleted_addr = u64::from(RowAddress::new_from_parts(frag_id, deleted_offset));
        let live_addr = u64::from(RowAddress::new_from_parts(frag_id, live_offset));
        let mid_addr = u64::from(RowAddress::new_from_parts(frag_id, mid_offset));
        let tail_addr = u64::from(RowAddress::new_from_parts(frag_id, tail_offset));
        let oob_addr = u64::from(RowAddress::new_from_parts(frag_id, seq_len + 10));
        let oob_addr_exact = u64::from(RowAddress::new_from_parts(frag_id, seq_len));
        let missing_frag_addr = u64::from(RowAddress::new_from_parts(9999, 0));

        // 1. Positional `row_addrs_to_row_ids`: returns `Some(id)` for deleted
        // slots, preserves out-of-order positions and duplicates across segments,
        // and yields `None` for None/OOB/missing.
        let queried = vec![
            Some(tail_addr),
            Some(deleted_addr),
            None,
            Some(mid_addr),
            Some(live_addr),
            Some(oob_addr),
            Some(tail_addr),
            Some(oob_addr_exact),
            Some(live_addr),
            Some(mid_addr),
            Some(missing_frag_addr),
        ];
        let got_positional = row_addrs_to_row_ids(&dataset, queried).await.unwrap();
        assert_eq!(
            got_positional,
            vec![
                seq.get(tail_offset as usize),
                seq.get(deleted_offset as usize),
                None,
                seq.get(mid_offset as usize),
                seq.get(live_offset as usize),
                None,
                seq.get(tail_offset as usize),
                None,
                seq.get(live_offset as usize),
                seq.get(mid_offset as usize),
                None,
            ]
        );
        assert!(
            got_positional[1].is_some(),
            "row_addrs_to_row_ids must remain positional for deleted slots"
        );

        // 2. Live-only `live_row_addr_to_row_id_lookup`: returns `None` for
        // deleted slots, `Some(id)` for live slots, `None` for OOB/unscoped.
        let live_lookup = live_row_addr_to_row_id_lookup(&dataset, [frag_id])
            .await
            .unwrap();
        assert_eq!(live_lookup(deleted_addr), None);
        assert_eq!(live_lookup(live_addr), seq.get(live_offset as usize));
        assert_eq!(live_lookup(mid_addr), seq.get(mid_offset as usize));
        assert_eq!(live_lookup(tail_addr), seq.get(tail_offset as usize));
        assert_eq!(live_lookup(oob_addr), None);
        assert_eq!(live_lookup(oob_addr_exact), None);
        assert_eq!(live_lookup(missing_frag_addr), None);
    }

    #[tokio::test]
    async fn test_translate_sparse_256_in_single_large_bitmap_segment() {
        use lance_table::rowids::segment::U64Segment;

        // Build a single large RangeWithBitmap segment (~66K live rows).
        let vals: Vec<u64> = (10_000..110_000u64).filter(|x| x % 3 != 1).collect();
        let seg = U64Segment::from_slice(&vals);
        assert!(matches!(seg, U64Segment::RangeWithBitmap { .. }));
        let seq = Arc::new(RowIdSequence::try_from_iter(vals).unwrap());
        assert_eq!(seq.segments().len(), 1);
        let total = seq.len() as u32;

        // Select exactly 256 offsets spread across the single RangeWithBitmap
        // segment (hits the `live.len() <= 256` sparse path with cached `seg_end`).
        let stride = (total / 256).max(1);
        let sparse_bm: roaring::RoaringBitmap = (0..256u32).map(|i| i * stride).collect();
        assert_eq!(sparse_bm.len(), 256);

        let mut addrs = RowAddrTreeMap::new();
        addrs.insert_bitmap(0, sparse_bm.clone());
        let got = translate_addr_treemap_with_loader(&addrs, 1, |_| {
            let seq = seq.clone();
            Some(async move { Ok((seq, None)) })
        })
        .await
        .unwrap();

        let mut expected = RowAddrTreeMap::new();
        for off in sparse_bm.iter() {
            expected.insert(seq.get(off as usize).unwrap());
        }
        assert_eq!(got, expected);

        // Verify folded single-pass OOB reporting preserves the exact first OOB
        // offset and sequence length in both sparse (<= 256) and dense (> 256)
        // paths, as well as empty sequences.
        let mut sparse_oob_bm: roaring::RoaringBitmap = (0..254u32).map(|i| i * stride).collect();
        sparse_oob_bm.insert(total + 5);
        sparse_oob_bm.insert(total + 99);
        assert_eq!(sparse_oob_bm.len(), 256);
        let mut sparse_oob = RowAddrTreeMap::new();
        sparse_oob.insert_bitmap(7, sparse_oob_bm);
        let err = translate_addr_treemap_with_loader(&sparse_oob, 1, |_| {
            let seq = seq.clone();
            Some(async move { Ok((seq, None)) })
        })
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(&format!("physical_offset={}", total + 5))
                && err.contains(&format!("sequence len={total}")),
            "unexpected sparse OOB error: {err}"
        );

        let mut dense_oob_bm: roaring::RoaringBitmap = (0..300u32).collect();
        dense_oob_bm.insert(total);
        dense_oob_bm.insert(total + 42);
        let mut dense_oob = RowAddrTreeMap::new();
        dense_oob.insert_bitmap(7, dense_oob_bm);
        let err = translate_addr_treemap_with_loader(&dense_oob, 1, |_| {
            let seq = seq.clone();
            Some(async move { Ok((seq, None)) })
        })
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(&format!("physical_offset={total}"))
                && err.contains(&format!("sequence len={total}")),
            "unexpected dense OOB error: {err}"
        );

        let empty_seq = Arc::new(RowIdSequence::new());
        let mut empty_oob = RowAddrTreeMap::new();
        empty_oob.insert_bitmap(7, [3u32, 9].into_iter().collect());
        let err = translate_addr_treemap_with_loader(&empty_oob, 1, |_| {
            let seq = empty_seq.clone();
            Some(async move { Ok((seq, None)) })
        })
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("physical_offset=3") && err.contains("sequence len=0"),
            "unexpected empty-sequence OOB error: {err}"
        );
    }
}
