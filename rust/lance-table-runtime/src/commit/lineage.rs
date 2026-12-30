// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::Result;
use lance_table::feature_flags::Feature;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{Fragment, RowDatasetVersionMeta, RowIdMeta};
use lance_table::rowids::read_row_ids;
use lance_table::rowids::version::SpilledRowLineage;
use lance_table::transaction::action::{Action, SelectedRows};
use lance_table::transaction::{
    DataOverlayGroup, FragmentColumnRewrite, Operation, UpdateMode, has_writer_placed_lineage,
};

use crate::rowids::{
    RowVersionKind, load_row_id_sequence_from_context, load_row_version_sequence_from_context,
};
use crate::{Table, TableView};

fn overlays_have_rows(overlays: &[DataOverlayFile]) -> bool {
    overlays.iter().any(|overlay| match &overlay.coverage {
        OverlayCoverage::Shared(offsets) => !offsets.is_empty(),
        OverlayCoverage::PerField(offsets) => offsets.iter().any(|bitmap| !bitmap.is_empty()),
    })
}

pub(super) fn overlay_group_has_rows(group: &DataOverlayGroup) -> bool {
    overlays_have_rows(&group.overlays)
}

/// The named operations that consult existing spilled sequences do so against
/// the parent of this attempt. Its fragment metadata also identifies the files
/// to use if a retry changes the target or its lineage placement.
pub(super) async fn load_attempt_lineage(
    table: &Table,
    operation: &Operation,
) -> Result<Option<Arc<SpilledRowLineage>>> {
    if !table
        .manifest
        .feature_set()
        .contains(Feature::SpilledRowLineage)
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
        Operation::CompositeOperation(composite) => {
            let mut targets = HashSet::new();
            for action in composite.iter_actions() {
                match action {
                    Action::RefreshRowVersionMetadata(refresh) => {
                        for selection in refresh.rows() {
                            if matches!(selection.rows, SelectedRows::Offsets(_)) {
                                targets.insert(u64::from(selection.fragment_id));
                            }
                        }
                    }
                    Action::AddOverlays(add_overlays) => {
                        if let Some(fragment_id) = add_overlays.fragment().committed()
                            && overlays_have_rows(add_overlays.overlays())
                        {
                            targets.insert(fragment_id);
                        }
                    }
                    _ => {}
                }
            }
            if targets.is_empty() {
                return Ok(None);
            }
            targets
        }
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

/// Load spilled row IDs and `CreatedAt` versions needed when rewritten fragments
/// carry inline row IDs from committed fragments.
pub async fn load_rewrite_row_lineage(
    view: TableView<'_>,
    updated_fragments: &[Fragment],
    updated_fragment_ids: &HashSet<u64>,
    removed_fragment_ids: &HashSet<u64>,
) -> Result<SpilledRowLineage> {
    if !view
        .manifest
        .feature_set()
        .contains(Feature::SpilledRowLineage)
        || !view.manifest.uses_stable_row_ids()
    {
        return Ok(SpilledRowLineage::new());
    }
    let has_carried_ids = updated_fragments.iter().any(|fragment| {
        matches!(fragment.row_id_meta, Some(RowIdMeta::Inline(_)))
            && !has_writer_placed_lineage(fragment)
    });
    if !has_carried_ids {
        return Ok(SpilledRowLineage::new());
    }
    let mut spilled = SpilledRowLineage::new();
    load_update_sources(
        view,
        updated_fragments,
        updated_fragment_ids,
        removed_fragment_ids,
        &mut spilled,
    )
    .await?;
    Ok(spilled)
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
        || !view
            .manifest
            .feature_set()
            .contains(Feature::SpilledRowLineage)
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
    let mut loads = stream::iter(loads).buffer_unordered(view.state.storage.io_parallelism());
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
    let mut loads = stream::iter(loads).buffer_unordered(view.state.storage.io_parallelism());
    while let Some((id, versions)) = loads.try_next().await? {
        let lineage = spilled.entry(id).or_default();
        match kind {
            RowVersionKind::CreatedAt => lineage.created_at = versions,
            RowVersionKind::LastUpdatedAt => lineage.last_updated_at = versions,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit::CommitBuilder;
    use crate::rowids::{
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY,
        place_row_lineage,
    };
    use crate::{InsertBuilder, WriteParams};
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_table::feature_flags::FeatureChange;
    use lance_table::format::{
        ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID, ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
        RowDatasetVersionSequence,
    };
    use lance_table::rowids::RowIdSequence;
    use lance_table::transaction::Transaction;
    use lance_table::transaction::action::{
        AddDataFile, AddFragment, AddFragmentParts, CompositeOperation, FieldRef, Ref,
        RefreshRowVersionMetadata, RowSelection, UserStep,
    };
    use roaring::RoaringBitmap;

    #[tokio::test]
    async fn composite_operation_preloads_spilled_last_updated_at_for_partial_refresh() {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();

        let table = InsertBuilder::new("memory://lineage-composite-test")
            .with_params(&WriteParams {
                enable_stable_row_ids: true,
                features: FeatureChange::enabling([Feature::SpilledRowLineage]),
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();

        let mut spill_cfg_table = table.clone();
        let mut config = Arc::unwrap_or_clone(Arc::new(spill_cfg_table.manifest.config.clone()));
        config.insert(SPILL_ROW_LINEAGE_CONFIG_KEY.into(), "true".into());
        config.insert(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.into(), "0".into());
        let manifest = Arc::make_mut(&mut spill_cfg_table.manifest);
        manifest.config = config;
        manifest.enable_features(&[Feature::SpilledRowLineage]);

        let placed = place_row_lineage(
            &spill_cfg_table,
            &RowLineage {
                row_ids: RowIdSequence::from(0..3),
                created_at: RowDatasetVersionSequence::from_versions(&[1, 1, 1]),
                last_updated_at: RowDatasetVersionSequence::from_versions(&[1, 1, 1]),
            },
        )
        .await
        .unwrap();
        assert_eq!(placed.last_updated_at, RowDatasetVersionMeta::Column);

        let lineage_file = placed.file.clone().unwrap();
        let base_frag = &table.manifest.fragments[0];
        let add_actions = vec![
            Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                id: Ref::Local(0),
                physical_rows: 3,
                row_id_meta: Some(placed.row_ids),
                last_updated_at_version_meta: Some(placed.last_updated_at),
                created_at_version_meta: Some(placed.created_at),
                clustering_id: None,
                metadata: Default::default(),
                data_change: true,
            })),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    lance_table::format::DataFile {
                        fields: Arc::from([]),
                        base_id: None,
                        ..base_frag.files[0].clone()
                    },
                    vec![FieldRef::Committed(0)],
                    None,
                    true,
                )
                .unwrap(),
            ),
            Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Local(0),
                    lance_table::format::DataFile {
                        fields: Arc::from([]),
                        base_id: None,
                        ..lineage_file
                    },
                    vec![
                        FieldRef::Committed(ROW_ID_FIELD_ID),
                        FieldRef::Committed(ROW_CREATED_AT_VERSION_FIELD_ID),
                        FieldRef::Committed(ROW_LAST_UPDATED_AT_VERSION_FIELD_ID),
                    ],
                    None,
                    true,
                )
                .unwrap(),
            ),
        ];
        // Build a table carrying fragment 1 with spilled RowDatasetVersionMeta::Column.
        let step1_tx = Transaction::new(
            table.version_id(),
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "add_spilled",
                add_actions,
            )])),
            None,
        );
        let spilled_table = CommitBuilder::new(Arc::new(table))
            .with_experimental_composite_operations(true)
            .execute(step1_tx)
            .await
            .unwrap();
        let target_frag = spilled_table.manifest.fragments.last().unwrap();
        assert_eq!(
            target_frag.last_updated_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        );
        let target_id = u32::try_from(target_frag.id).unwrap();

        let mut offsets = RoaringBitmap::new();
        offsets.insert(1);
        let refresh_tx = Transaction::new(
            spilled_table.version_id(),
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "partial_refresh",
                vec![Action::RefreshRowVersionMetadata(
                    RefreshRowVersionMetadata::try_new(vec![RowSelection {
                        fragment_id: target_id,
                        rows: SelectedRows::Offsets(offsets),
                    }])
                    .unwrap(),
                )],
            )])),
            None,
        );
        let refreshed_table = CommitBuilder::new(Arc::new(spilled_table))
            .with_experimental_composite_operations(true)
            .execute(refresh_tx)
            .await
            .unwrap();

        let refreshed_frag = refreshed_table
            .manifest
            .fragment_by_id(u64::from(target_id))
            .unwrap();
        let seq = refreshed_frag
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(seq.version_at(0), Some(1));
        assert_eq!(seq.version_at(1), Some(refreshed_table.version_id()));
        assert_eq!(seq.version_at(2), Some(1));
    }
}
