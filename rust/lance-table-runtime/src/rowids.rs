// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read, validate and resolve stable row IDs, and read per-row dataset versions.

mod cache;
mod capture;
mod group;
#[doc(hidden)]
pub mod resolve;
mod spill;
mod take;
#[cfg(test)]
mod test_tables;
mod validate;

use std::sync::Arc;

use futures::{FutureExt, StreamExt, TryFutureExt, TryStreamExt};
use lance_core::cache::LanceCache;
use lance_core::datatypes::FieldId;
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use lance_io::scheduler::ScanScheduler;
use lance_table::format::{
    Fragment, InlineRowIds, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionMeta, RowDatasetVersionSequence,
    RowIdMeta,
};
use lance_table::rowids::version::{LoadedRowLineage, SpilledRowLineage};
use lance_table::rowids::{FragmentRowIdIndex, RowIdIndex, RowIdSequence, read_row_ids};

use crate::Table;
use crate::caches::{
    DSMetadataCache, ResolvedRowIdSequenceKey, RowIdIndexKey, RowIdSequenceKey,
    RowVersionSequenceKey,
};
use crate::fragment::FragmentReadContext;
use crate::io::deletion::read_table_deletion_file;

pub(crate) use cache::RowIdFragmentRegistry;
#[doc(hidden)]
pub use capture::{CapturedRowIds, capture_unordered_rowids, make_rowid_capture_stream};
#[doc(hidden)]
pub use spill::lineage_field;
pub(crate) use spill::open_spilled_column;
#[doc(hidden)]
pub use spill::write::{
    CarriedRowLineage, DEFAULT_INLINE_ROW_LINEAGE_MAX_BYTES,
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, PlacedRowLineage, RowLineage, RowLineagePlan,
    RowLineageSpill, SPILL_ROW_LINEAGE_CONFIG_KEY, inline_row_lineage_max_bytes,
    place_carried_row_lineage, place_row_lineage, plan_row_lineage_spill,
};
pub use spill::{
    read_spilled_row_ids, read_spilled_row_ids_from_context, read_spilled_versions,
    read_spilled_versions_from_context,
};
pub(crate) use take::resolve_take_row_ids;
#[doc(hidden)]
pub use take::{
    INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS, InlineRowIdSpanEntry, cached_inline_row_id_spans,
    try_resolve_point_take_row_id,
};
pub use validate::validate_stable_row_ids;

fn row_id_sequence_key<'a>(
    ctx: &'a FragmentReadContext,
    fragment: &'a Fragment,
) -> Result<ResolvedRowIdSequenceKey<'a>> {
    let Some(row_id_meta) = &fragment.row_id_meta else {
        return Err(Error::internal("Missing row id meta"));
    };
    let lineage_file = fragment.row_lineage_file(ROW_ID_FIELD_ID)?;
    let base = match (row_id_meta, lineage_file.and_then(|file| file.base_id)) {
        (RowIdMeta::Column, Some(id)) => Some(
            ctx.base_paths()
                .get(&id)
                .ok_or_else(|| Error::invalid_input(format!("base_path id {id} not found")))?,
        ),
        _ => None,
    };
    Ok(ResolvedRowIdSequenceKey {
        sequence: RowIdSequenceKey {
            fragment_id: fragment.id,
            row_id_meta,
            lineage_file,
        },
        base,
        physical_rows: fragment.physical_rows,
    })
}

/// Load a row id sequence from the fragment's metadata and commit-free [`FragmentReadContext`].
pub async fn load_row_id_sequence_from_context(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
) -> Result<Arc<RowIdSequence>> {
    load_row_id_sequence_from_context_with_scheduler(ctx, fragment, None).await
}

async fn load_row_id_sequence_from_context_with_scheduler(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<Arc<RowIdSequence>> {
    let key = row_id_sequence_key(ctx, fragment)?;
    if let RowIdMeta::Inline(ids) = key.sequence.row_id_meta {
        return load_inline_row_ids(&ctx.storage().metadata_cache, fragment.id, ids).await;
    }
    ctx.storage()
        .metadata_cache
        .get_or_insert_with_key(key, || {
            read_row_id_sequence_from_context_with_scheduler(ctx, fragment, scheduler)
        })
        .await
}

/// Load a row id sequence from the fragment's metadata and table files,
/// reusing `scheduler` on cache miss when the sequence is spilled.
pub(crate) async fn load_row_id_sequence_with_scheduler(
    table: &Table,
    fragment: &Fragment,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<Arc<RowIdSequence>> {
    load_row_id_sequence_from_context_with_scheduler(&table.read_context(), fragment, scheduler)
        .await
}

/// Load a row id sequence from the fragment's metadata and table files.
pub async fn load_row_id_sequence(
    table: &Table,
    fragment: &Fragment,
) -> Result<Arc<RowIdSequence>> {
    load_row_id_sequence_from_context(&table.read_context(), fragment).await
}

pub(crate) async fn load_inline_row_ids(
    cache: &DSMetadataCache,
    fragment_id: u64,
    ids: &InlineRowIds,
) -> Result<Arc<RowIdSequence>> {
    let key = RowIdSequenceKey {
        fragment_id,
        row_id_meta: &RowIdMeta::Inline(ids.clone()),
        lineage_file: None,
    };
    cache
        .get_or_insert_with_key(key, || async { read_row_ids(ids) })
        .await
}

/// Decode the row id sequence of `fragment`, bypassing every cache.
async fn read_row_id_sequence_from_context(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
) -> Result<RowIdSequence> {
    read_row_id_sequence_from_context_with_scheduler(ctx, fragment, None).await
}

async fn read_row_id_sequence_from_context_with_scheduler(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<RowIdSequence> {
    match &fragment.row_id_meta {
        None => Err(Error::internal("Missing row id meta")),
        Some(RowIdMeta::Inline(data)) => read_row_ids(data),
        Some(RowIdMeta::Column) => {
            spill::read_spilled_column(ctx, fragment, ROW_ID_FIELD_ID, scheduler)
                .boxed()
                .await
                .map(spill::DecodedLineage::into_row_ids)
        }
    }
}

/// An index owns its sequences so each cache pays for its own allocations.
/// Copy a warm spilled sequence to save a file read. On a miss, decode directly
/// so building an index does not also populate the sequence cache.
async fn read_row_id_sequence_for_index(
    table: &Table,
    fragment: &Fragment,
) -> Result<RowIdSequence> {
    let ctx = table.read_context();
    if matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
        && let Some(sequence) = ctx
            .storage()
            .metadata_cache
            .get_with_key(&row_id_sequence_key(&ctx, fragment)?)
            .await
    {
        return Ok((*sequence).clone());
    }
    read_row_id_sequence_from_context(&ctx, fragment).await
}

/// Which of a fragment's two per-row version sequences is meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowVersionKind {
    /// The dataset version each row first appeared at.
    CreatedAt,
    /// The dataset version each row was last written at.
    LastUpdatedAt,
}

impl RowVersionKind {
    fn meta(self, fragment: &Fragment) -> Option<&RowDatasetVersionMeta> {
        match self {
            Self::CreatedAt => fragment.created_at_version_meta.as_ref(),
            Self::LastUpdatedAt => fragment.last_updated_at_version_meta.as_ref(),
        }
    }

    /// The reserved field id of the hidden column a spilled sequence lives in.
    pub fn field_id(self) -> FieldId {
        match self {
            Self::CreatedAt => ROW_CREATED_AT_VERSION_FIELD_ID,
            Self::LastUpdatedAt => ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
        }
    }
}

fn spilled_version_sequence_key<'a>(
    ctx: &FragmentReadContext,
    fragment: &'a Fragment,
    kind: RowVersionKind,
) -> Result<RowVersionSequenceKey<'a>> {
    let data_file = fragment.row_lineage_file(kind.field_id())?.ok_or_else(|| {
        Error::corrupt_file(
            ctx.storage().base.clone(),
            format!(
                "fragment {} marks its {kind:?} versions as spilled but none of its \
                 data files carries field {}",
                fragment.id,
                kind.field_id()
            ),
        )
    })?;
    Ok(RowVersionSequenceKey {
        fragment_id: fragment.id,
        field_id: kind.field_id(),
        data_file,
    })
}

/// The cached whole sequence of a spilled system column, when already resident.
#[derive(Clone, Debug)]
pub(crate) enum SpilledColumnValues {
    RowIds(Arc<RowIdSequence>),
    Versions(Arc<RowDatasetVersionSequence>),
}

pub(crate) async fn cached_spilled_column(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    field_id: FieldId,
) -> Result<Option<SpilledColumnValues>> {
    let cache = &ctx.storage().metadata_cache;
    if field_id == ROW_ID_FIELD_ID {
        return Ok(cache
            .get_with_key(&row_id_sequence_key(ctx, fragment)?)
            .await
            .map(SpilledColumnValues::RowIds));
    }
    let kind = spilled_version_kind(field_id)?;
    Ok(cache
        .get_with_key(&spilled_version_sequence_key(ctx, fragment, kind)?)
        .await
        .map(SpilledColumnValues::Versions))
}

pub(crate) async fn load_whole_spilled_column(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    field_id: FieldId,
) -> Result<SpilledColumnValues> {
    if field_id == ROW_ID_FIELD_ID {
        return load_row_id_sequence_from_context(ctx, fragment)
            .await
            .map(SpilledColumnValues::RowIds);
    }
    let kind = spilled_version_kind(field_id)?;
    load_row_version_sequence_from_context(ctx, fragment, kind)
        .await?
        .map(SpilledColumnValues::Versions)
        .ok_or_else(|| {
            Error::internal(format!(
                "fragment {} has no versions for spilled lineage column {field_id}",
                fragment.id
            ))
        })
}

fn spilled_version_kind(field_id: FieldId) -> Result<RowVersionKind> {
    match field_id {
        ROW_CREATED_AT_VERSION_FIELD_ID => Ok(RowVersionKind::CreatedAt),
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID => Ok(RowVersionKind::LastUpdatedAt),
        _ => Err(Error::internal(format!(
            "unknown spilled lineage column {field_id}"
        ))),
    }
}

/// Load one of `fragment`'s per-row version sequences using a commit-free
/// [`FragmentReadContext`].
pub async fn load_row_version_sequence_from_context(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    kind: RowVersionKind,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    load_row_version_sequence_from_context_with_scheduler(ctx, fragment, kind, None).await
}

async fn load_row_version_sequence_from_context_with_scheduler(
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    kind: RowVersionKind,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    if !ctx.uses_stable_row_ids() {
        return Err(Error::invalid_input(format!(
            "row version tracking requires stable row ids, version {} does not use them",
            ctx.version()
        )));
    }
    let Some(meta) = kind.meta(fragment) else {
        return Ok(None);
    };
    match meta {
        RowDatasetVersionMeta::Column => {
            let key = spilled_version_sequence_key(ctx, fragment, kind)?;
            ctx.storage()
                .metadata_cache
                .get_or_insert_with_key(key, || async {
                    let versions =
                        spill::read_spilled_column(ctx, fragment, kind.field_id(), scheduler)
                            .boxed()
                            .await?;
                    Ok(RowDatasetVersionSequence::from_versions(
                        &versions.into_raw(),
                    ))
                })
                .await
                .map(Some)
        }
        RowDatasetVersionMeta::Inline(_) => meta
            .load_sequence()
            .map(|sequence| Some(Arc::new(sequence))),
    }
}

/// Load one of `fragment`'s per-row version sequences, reusing `scheduler` on
/// cache miss when the sequence is spilled.
pub(crate) async fn load_row_version_sequence_with_scheduler(
    table: &Table,
    fragment: &Fragment,
    kind: RowVersionKind,
    scheduler: Option<Arc<ScanScheduler>>,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    load_row_version_sequence_from_context_with_scheduler(
        &table.read_context(),
        fragment,
        kind,
        scheduler,
    )
    .await
}

/// Load one of `fragment`'s per-row version sequences, wherever it is stored.
///
/// Requires stable row ids on the table.
///
/// `None` when the fragment carries no such metadata, which readers treat as
/// every row being at version 1. A sequence spilled to a data file is cached
/// per fragment and file; an inline one is decoded from the manifest bytes.
pub async fn load_row_version_sequence(
    table: &Table,
    fragment: &Fragment,
    kind: RowVersionKind,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    load_row_version_sequence_from_context(&table.read_context(), fragment, kind).await
}

/// Read ahead every lineage sequence of `fragments` that lives outside the
/// manifest, for a commit that will need to consult them.
///
/// Building a manifest is synchronous and cannot read a data file. Callers
/// hand the result over in `ManifestBuildConfig::spilled_row_lineage`.
/// Only spilled sequences are loaded.
#[doc(hidden)]
pub async fn load_spilled_row_lineage<'a>(
    table: &Table,
    fragments: impl IntoIterator<Item = &'a Fragment>,
) -> Result<Arc<SpilledRowLineage>> {
    // A `for` loop rather than `map`: a closure returning a future that borrows
    // its argument trips the higher-ranked lifetime check on the outer future.
    let mut loads = Vec::new();
    for fragment in fragments {
        if fragment.has_spilled_row_lineage() {
            loads.push(load_fragment_spilled_lineage(table, fragment));
        }
    }
    let loaded: SpilledRowLineage = futures::stream::iter(loads)
        .buffer_unordered(table.state.storage.io_parallelism())
        .try_collect()
        .await?;
    Ok(Arc::new(loaded))
}

/// The spilled sequences of one fragment, for [`load_spilled_row_lineage`].
async fn load_fragment_spilled_lineage(
    table: &Table,
    fragment: &Fragment,
) -> Result<(u64, LoadedRowLineage)> {
    let row_ids = match &fragment.row_id_meta {
        Some(RowIdMeta::Column) => Some(load_row_id_sequence(table, fragment).await?),
        _ => None,
    };
    let mut versions = [None, None];
    for (slot, kind) in versions
        .iter_mut()
        .zip([RowVersionKind::CreatedAt, RowVersionKind::LastUpdatedAt])
    {
        if let Some(RowDatasetVersionMeta::Column) = kind.meta(fragment) {
            *slot = load_row_version_sequence(table, fragment, kind).await?;
        }
    }
    let [created_at, last_updated_at] = versions;
    Ok((
        fragment.id,
        LoadedRowLineage {
            row_ids,
            created_at,
            last_updated_at,
        },
    ))
}

/// Load the stable row id index for this snapshot, if it uses stable row ids.
pub async fn get_row_id_index(table: &Table) -> Result<Option<Arc<RowIdIndex>>> {
    let cache = table
        .state
        .session
        .index_cache()
        .with_key_prefix(table.uri());
    get_row_id_index_with_cache(table, true, &cache).await
}

/// The row id index, built with or without the deletion vectors.
///
/// Without them the index maps a deleted row id to its address instead of
/// `None`, but reads no deletion file: on a table with many fragments that is
/// one request per fragment saved for a caller that already knows its ids are
/// live.
#[doc(hidden)]
pub async fn get_row_id_index_with_cache(
    table: &Table,
    with_deletions: bool,
    cache: &LanceCache,
) -> Result<Option<Arc<RowIdIndex>>> {
    if !table.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    let (cache, e_tag) = table.state.row_visibility_cache(&table.manifest, cache);
    let key = RowIdIndexKey {
        version: table.manifest.version,
        with_deletions,
        e_tag,
    };
    let index = cache
        .get_or_insert_with_key(key, || load_row_id_index(table, with_deletions))
        .await?;
    Ok(Some(index))
}

/// The index is keyed by manifest generation. Only sequences identified by
/// fragment content can be reused across versions; visibility is rebuilt.
async fn load_row_id_index(table: &Table, with_deletions: bool) -> Result<RowIdIndex> {
    load_row_id_index_for_fragments(table, &table.manifest.fragments, with_deletions).await
}

/// Build a row id index covering only `fragments`, not the whole table.
///
/// A caller that already knows the row ids it will look up were all read from
/// a known, small set of fragments -- compaction rewriting a handful of
/// fragments out of a much larger table, for instance -- gets no benefit from
/// [`get_row_id_index`]'s whole-dataset index and pays for reading every other
/// fragment's row id sequence and deletion vector for nothing. This builds an
/// index scoped to just those fragments instead.
async fn load_row_id_index_for_fragments(
    table: &Table,
    fragments: &[Fragment],
    with_deletions: bool,
) -> Result<RowIdIndex> {
    // A `for` loop rather than `map`: a closure returning a future that borrows
    // its argument trips the higher-ranked lifetime check on the outer future.
    let mut loads = Vec::with_capacity(fragments.len());
    for fragment in fragments.iter() {
        loads.push(read_row_id_sequence_for_index(table, fragment).map_ok(Arc::new));
    }
    let sequences: Vec<Arc<RowIdSequence>> = futures::stream::iter(loads)
        .buffered(table.state.storage.io_parallelism())
        .try_collect()
        .await?;

    // Without deletions the index must still tell the copies of a row apart:
    // an update keeps the old copy under a deletion vector and writes the id
    // again elsewhere. Only fragments whose id spans overlap can hold such
    // copies, so only they need their deletion vector.
    let needs_deletions = if with_deletions {
        vec![true; fragments.len()]
    } else {
        overlapping_id_spans(&sequences)
    };

    let mut loads = Vec::with_capacity(fragments.len());
    for ((fragment, row_id_sequence), needs_deletions) in
        fragments.iter().zip(sequences).zip(needs_deletions)
    {
        loads.push(async move {
            let deletion_vector = match &fragment.deletion_file {
                Some(deletion_file) if needs_deletions => {
                    read_table_deletion_file(table, fragment.id, deletion_file).await?
                }
                _ => Arc::new(DeletionVector::default()),
            };
            Ok::<_, Error>(FragmentRowIdIndex {
                fragment_id: fragment.id as u32,
                row_id_sequence,
                deletion_vector,
            })
        });
    }
    let fragment_indices: Vec<FragmentRowIdIndex> = futures::stream::iter(loads)
        .buffer_unordered(table.state.storage.io_parallelism())
        .try_collect()
        .await?;
    RowIdIndex::new(&fragment_indices)
}

/// For each sequence, whether its span of ids (lowest to highest) intersects
/// another sequence's span. An empty sequence overlaps nothing.
fn overlapping_id_spans(sequences: &[Arc<RowIdSequence>]) -> Vec<bool> {
    let mut spans: Vec<(u64, u64, usize)> = sequences
        .iter()
        .enumerate()
        .filter_map(|(index, sequence)| {
            let span = sequence.row_id_range()?;
            Some((*span.start(), *span.end(), index))
        })
        .collect();
    spans.sort_unstable();
    let mut overlapping = vec![false; sequences.len()];
    let mut reach: Option<(u64, usize)> = None;
    for &(start, end, index) in &spans {
        if let Some((reach_end, reach_index)) = reach
            && start <= reach_end
        {
            overlapping[index] = true;
            overlapping[reach_index] = true;
        }
        if reach.is_none_or(|(reach_end, _)| end > reach_end) {
            reach = Some((end, index));
        }
    }
    overlapping
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Containment, a chain of pairwise overlaps, a disjoint span and an empty
    /// sequence; the sweep must mark exactly the spans that touch another.
    #[test]
    fn test_overlapping_id_spans() {
        let seq = |ids: Vec<u64>| Arc::new(RowIdSequence::try_from_iter(ids).unwrap());
        let contained = vec![
            seq((0..=100).collect()),
            seq(vec![1, 2]),
            seq(vec![50, 60]),
            seq(vec![200, 201]),
            seq(vec![]),
        ];
        assert_eq!(
            overlapping_id_spans(&contained),
            vec![true, true, true, false, false]
        );
        // The last span overlaps only the middle one, not the one that set the
        // reach first.
        let chain = vec![seq(vec![0, 10]), seq(vec![20, 30]), seq(vec![5, 25])];
        assert_eq!(overlapping_id_spans(&chain), vec![true, true, true]);
        let disjoint = vec![seq(vec![0, 10]), seq(vec![11, 20]), seq(vec![21])];
        assert_eq!(overlapping_id_spans(&disjoint), vec![false, false, false]);
    }
}
