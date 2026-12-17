// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::Result;
use lance_table::feature_flags::FLAG_SPILLED_ROW_LINEAGE;
use lance_table::format::overlay::OverlayCoverage;
use lance_table::format::{Fragment, RowDatasetVersionMeta, RowIdMeta};
use lance_table::rowids::read_row_ids;
use lance_table::rowids::version::SpilledRowLineage;
use lance_table::transaction::{
    DataOverlayGroup, FragmentColumnRewrite, Operation, UpdateMode, has_writer_placed_lineage,
};

use crate::rowids::{
    RowVersionKind, load_row_id_sequence_from_context, load_row_version_sequence_from_context,
};
use crate::{Table, TableView};

pub(super) fn overlay_group_has_rows(group: &DataOverlayGroup) -> bool {
    group
        .overlays
        .iter()
        .any(|overlay| match &overlay.coverage {
            OverlayCoverage::Shared(offsets) => !offsets.is_empty(),
            OverlayCoverage::PerField(offsets) => offsets.iter().any(|bitmap| !bitmap.is_empty()),
        })
}

/// The named operations that consult existing spilled sequences do so against
/// the parent of this attempt. Its fragment metadata also identifies the files
/// to use if a retry changes the target or its lineage placement.
pub(super) async fn load_attempt_lineage(
    table: &Table,
    operation: &Operation,
) -> Result<Option<Arc<SpilledRowLineage>>> {
    if table.manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE == 0
        || !table.manifest.uses_stable_row_ids()
    {
        return Ok(None);
    }
    let mut spilled = SpilledRowLineage::new();
    let targets = match operation {
        Operation::Update {
            removed_fragment_ids,
            updated_fragments,
            new_fragments,
            update_mode,
            updated_fragment_offsets,
            ..
        } => {
            let has_carried_ids = new_fragments.iter().any(|fragment| {
                matches!(fragment.row_id_meta, Some(RowIdMeta::Inline(_)))
                    && !has_writer_placed_lineage(fragment)
            });
            let offsets_to_stamp = updated_fragment_offsets.as_ref().filter(|offsets| {
                matches!(update_mode, Some(UpdateMode::RewriteColumns)) && !offsets.0.is_empty()
            });
            if !has_carried_ids && offsets_to_stamp.is_none() {
                return Ok(None);
            }
            let updated: HashSet<_> = updated_fragments
                .iter()
                .map(|fragment| fragment.id)
                .collect();
            let removed: HashSet<_> = removed_fragment_ids.iter().copied().collect();
            if has_carried_ids {
                load_update_sources(
                    table.view(),
                    new_fragments,
                    &updated,
                    &removed,
                    &mut spilled,
                )
                .await?;
            }

            if let Some(offsets) = offsets_to_stamp {
                offsets
                    .0
                    .iter()
                    .filter_map(|(&id, bitmap)| {
                        (!bitmap.is_empty() && updated.contains(&id) && !removed.contains(&id))
                            .then_some(id)
                    })
                    .collect()
            } else {
                HashSet::new()
            }
        }
        Operation::DataOverlay { groups } => groups
            .iter()
            .filter(|group| overlay_group_has_rows(group))
            .map(|group| group.fragment_id)
            .collect(),
        _ => return Ok(None),
    };

    if !targets.is_empty() {
        load_versions(
            table.view(),
            table.manifest.fragments.iter().filter(|f| {
                targets.contains(&f.id)
                    && matches!(
                        f.last_updated_at_version_meta,
                        Some(RowDatasetVersionMeta::Column)
                    )
            }),
            RowVersionKind::LastUpdatedAt,
            &mut spilled,
        )
        .await?;
    }
    Ok(Some(Arc::new(spilled)))
}

/// Load spilled `LastUpdatedAt` row-version metadata for partial column rewrites
/// touching committed fragments not in `skip_fragment_ids`.
pub async fn load_last_updated_at_lineage_for_rewrites(
    view: TableView<'_>,
    rewrites: &[FragmentColumnRewrite],
    skip_fragment_ids: &HashSet<u64>,
) -> Result<SpilledRowLineage> {
    let target_ids: HashSet<u64> = rewrites
        .iter()
        .filter(|rewrite| {
            !skip_fragment_ids.contains(&rewrite.fragment_id)
                && !rewrite.full_coverage
                && !rewrite.updated_row_offsets.is_empty()
        })
        .map(|rewrite| rewrite.fragment_id)
        .collect();
    load_last_updated_at_lineage(view, &target_ids).await
}

/// Load spilled `LastUpdatedAt` row-version metadata for committed fragments
/// whose column values are partially rewritten in place.
async fn load_last_updated_at_lineage(
    view: TableView<'_>,
    fragment_ids: &HashSet<u64>,
) -> Result<SpilledRowLineage> {
    if fragment_ids.is_empty()
        || view.manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE == 0
        || !view.manifest.uses_stable_row_ids()
    {
        return Ok(SpilledRowLineage::new());
    }
    let mut spilled = SpilledRowLineage::new();
    load_versions(
        view,
        view.manifest.fragments.iter().filter(|f| {
            fragment_ids.contains(&f.id)
                && matches!(
                    f.last_updated_at_version_meta,
                    Some(RowDatasetVersionMeta::Column)
                )
        }),
        RowVersionKind::LastUpdatedAt,
        &mut spilled,
    )
    .await?;
    Ok(spilled)
}

async fn load_update_sources(
    view: TableView<'_>,
    new_fragments: &[Fragment],
    updated: &HashSet<u64>,
    removed: &HashSet<u64>,
    spilled: &mut SpilledRowLineage,
) -> Result<()> {
    let mut needed = HashSet::new();
    for fragment in new_fragments {
        if !has_writer_placed_lineage(fragment)
            && let Some(RowIdMeta::Inline(bytes)) = &fragment.row_id_meta
        {
            needed.extend(read_row_ids(bytes)?.iter());
        }
    }
    let fragments = view.manifest.fragments.as_slice();
    if needed.is_empty()
        || !fragments.iter().any(|fragment| {
            matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
                || matches!(
                    fragment.created_at_version_meta,
                    Some(RowDatasetVersionMeta::Column)
                )
        })
    {
        return Ok(());
    }

    let is_touched =
        |fragment: &Fragment| updated.contains(&fragment.id) || removed.contains(&fragment.id);
    let no_deletions = fragments
        .iter()
        .all(|fragment| fragment.deletion_file.is_none());
    let candidates = if no_deletions {
        // Every physical row is live and stable IDs are unique. If these
        // candidates cover the requested IDs, no other fragment can win.
        fragments
            .iter()
            .filter(|fragment| is_touched(fragment))
            .collect()
    } else {
        // A tombstoned earlier copy wins. Try the prefix we can inspect
        // without opening any unrelated spilled row-ID carriers.
        let first_unknown = fragments
            .iter()
            .filter(|fragment| {
                matches!(fragment.row_id_meta, Some(RowIdMeta::Column)) && !is_touched(fragment)
            })
            .map(|fragment| fragment.id)
            .min();
        fragments
            .iter()
            .filter(|fragment| first_unknown.is_none_or(|id| fragment.id < id))
            .collect()
    };
    let mut candidates: Vec<&Fragment> = candidates;
    candidates.sort_by_key(|fragment| fragment.id);
    load_row_ids(view, candidates.iter().copied(), spilled).await?;
    let (complete, mut sources) = find_sources(candidates, &needed, spilled);
    if !complete {
        // An externally built Update need not name its source fragments.
        // Missing IDs can only be treated as new after the full lookup.
        load_row_ids(view, fragments.iter(), spilled).await?;
        let mut ordered: Vec<_> = fragments.iter().collect();
        ordered.sort_by_key(|fragment| fragment.id);
        (_, sources) = find_sources(ordered, &needed, spilled);
    }
    load_versions(
        view,
        sources.into_iter().filter(|fragment| {
            matches!(
                fragment.created_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            )
        }),
        RowVersionKind::CreatedAt,
        spilled,
    )
    .await
}

/// Find the first physical match for each needed ID in fragment ID order.
/// The caller supplies only candidates whose row IDs are available.
fn find_sources<'a>(
    fragments: Vec<&'a Fragment>,
    needed: &HashSet<u64>,
    spilled: &SpilledRowLineage,
) -> (bool, Vec<&'a Fragment>) {
    let mut remaining = needed.clone();
    let min_id = remaining.iter().min().copied().unwrap_or_default();
    let max_id = remaining.iter().max().copied().unwrap_or_default();
    let mut sources = Vec::new();
    for fragment in fragments {
        let row_ids = match &fragment.row_id_meta {
            Some(RowIdMeta::Inline(bytes)) => read_row_ids(bytes).ok().map(Cow::Owned),
            Some(RowIdMeta::Column) => spilled
                .get(&fragment.id)
                .and_then(|lineage| lineage.row_ids.as_deref())
                .map(Cow::Borrowed),
            None => None,
        };
        let Some(row_ids) = row_ids else {
            continue;
        };
        if row_ids
            .row_id_range()
            .is_none_or(|range| *range.end() < min_id || *range.start() > max_id)
        {
            continue;
        }

        let before = remaining.len();
        for id in row_ids.iter() {
            remaining.remove(&id);
            if remaining.is_empty() {
                break;
            }
        }
        if remaining.len() < before {
            sources.push(fragment);
        }
        if remaining.is_empty() {
            return (true, sources);
        }
    }
    (false, sources)
}

async fn load_row_ids<'a>(
    view: TableView<'_>,
    fragments: impl IntoIterator<Item = &'a Fragment>,
    spilled: &mut SpilledRowLineage,
) -> Result<()> {
    let ctx = view.read_context();
    let mut loads = Vec::new();
    for fragment in fragments {
        if matches!(fragment.row_id_meta, Some(RowIdMeta::Column))
            && !spilled.contains_key(&fragment.id)
        {
            let ctx = &ctx;
            loads.push(async move {
                Ok::<_, lance_core::Error>((
                    fragment.id,
                    load_row_id_sequence_from_context(ctx, fragment).await?,
                ))
            });
        }
    }
    let mut loads = stream::iter(loads).buffer_unordered(view.state.object_store.io_parallelism());
    while let Some((id, row_ids)) = loads.try_next().await? {
        spilled.entry(id).or_default().row_ids = Some(row_ids);
    }
    Ok(())
}

async fn load_versions<'a>(
    view: TableView<'_>,
    fragments: impl IntoIterator<Item = &'a Fragment>,
    kind: RowVersionKind,
    spilled: &mut SpilledRowLineage,
) -> Result<()> {
    let ctx = view.read_context();
    let mut loads = Vec::new();
    for fragment in fragments {
        let ctx = &ctx;
        loads.push(async move {
            Ok::<_, lance_core::Error>((
                fragment.id,
                load_row_version_sequence_from_context(ctx, fragment, kind).await?,
            ))
        });
    }
    let mut loads = stream::iter(loads).buffer_unordered(view.state.object_store.io_parallelism());
    while let Some((id, versions)) = loads.try_next().await? {
        let lineage = spilled.entry(id).or_default();
        match kind {
            RowVersionKind::CreatedAt => lineage.created_at = versions,
            RowVersionKind::LastUpdatedAt => lineage.last_updated_at = versions,
        }
    }
    Ok(())
}
