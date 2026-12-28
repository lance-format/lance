// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Re-attaching the overlays a rewrite folds while an older index still
//! serves the rewritten rows.
//!
//! A rewrite folds every overlay into the new base data. An index segment
//! built before one of those overlays keeps covering the rewritten rows: they
//! are remapped, or translated through the fragment reuse index. On a table
//! without stable row ids the rewrite therefore also writes each such overlay
//! onto the new fragment, holding the folded values at the rows' new offsets
//! under its original `committed_version`. Readers then correct exactly the
//! rows they corrected before the rewrite. Once the index catches up the
//! overlay is redundant, and the next rewrite folds it for good.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::overlay::sort_overlays_newest_last;
use lance_table::format::overlay::staleness::overlay_fields_to_carry;
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use lance_table::system_index::is_system_index;
use roaring::RoaringBitmap;

use super::CompactionHooks;
use crate::commit::load_all_indices;
use crate::{FileFragment, FragReadConfig, Table};

/// Per overlay version to re-attach, the physical offsets of each top-level
/// column it carries.
pub(super) type CarryPlan = BTreeMap<u64, BTreeMap<i32, RoaringBitmap>>;

/// A carried column on one new fragment: its new offsets, ascending, and the
/// values for them in runs.
type StagedColumn = (Vec<u32>, Vec<ArrayRef>);

/// Carried columns keyed by (new fragment position, overlay version, column).
type StagedColumns = BTreeMap<(usize, u64, i32), StagedColumn>;

/// The user index segments that decide what a rewrite of `fragments` carries,
/// or `None` when it carries nothing.
pub(super) async fn carry_segments(
    table: &Table,
    fragments: &[Fragment],
    hooks: &CompactionHooks<'_>,
) -> Result<Option<Vec<IndexMetadata>>> {
    // Stable row ids follow rows through a rewrite under their own rules, and
    // the legacy file format cannot hold an overlay.
    if table.manifest.uses_stable_row_ids()
        || table.manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1
        || fragments
            .iter()
            .all(|fragment| fragment.overlays.is_empty())
    {
        return Ok(None);
    }
    let segments = load_all_indices(table, hooks.commit_index.as_deref())
        .await?
        .iter()
        // Zone maps and bloom filters do not remap, so they never catch up
        // in place and a carried overlay would never become foldable.
        .filter(|index| {
            !is_system_index(index)
                && !index
                    .index_details
                    .as_deref()
                    .and_then(IndexDetailsType::backing_type)
                    .is_some_and(|kind| {
                        matches!(
                            kind,
                            IndexDetailsType::ZoneMap | IndexDetailsType::BloomFilter
                        )
                    })
        })
        .cloned()
        .collect::<Vec<_>>();
    Ok((!segments.is_empty()).then_some(segments))
}

/// Per fragment, how many overlays a rewrite of it would re-attach.
pub(super) async fn overlays_kept_by_rewrite(
    table: &Table,
    hooks: &CompactionHooks<'_>,
) -> Result<HashMap<u64, usize>> {
    let fragments = table.manifest.fragments.as_slice();
    let Some(segments) = carry_segments(table, fragments, hooks).await? else {
        return Ok(HashMap::new());
    };
    Ok(fragments
        .iter()
        .filter(|fragment| !fragment.overlays.is_empty())
        .filter_map(|fragment| {
            let kept = carry_plan(table, fragment, &segments).len();
            (kept > 0).then_some((fragment.id, kept))
        })
        .collect())
}

/// What a rewrite of `fragment` re-attaches: an overlay field is carried with
/// the whole top-level column holding it, since that is what an overlay stages.
pub(super) fn carry_plan(
    table: &Table,
    fragment: &Fragment,
    segments: &[IndexMetadata],
) -> CarryPlan {
    let schema = table.schema();
    let segments = segments.iter().collect::<Vec<_>>();
    let mut plan = CarryPlan::new();
    for (overlay, fields) in overlay_fields_to_carry(fragment, &segments, schema) {
        for field_id in fields {
            let Some(top) = schema
                .field_ancestry_by_id(field_id)
                .and_then(|path| path.first().copied())
            else {
                continue;
            };
            // An overlay cannot stage a blob column; the commit then withdraws
            // the fragment from the stale index, as it does without carrying.
            if schema
                .project_by_ids(&[top.id], true)
                .fields_pre_order()
                .any(|field| field.is_blob() || field.is_blob_v2())
            {
                continue;
            }
            let Some(position) = overlay
                .data_file
                .fields
                .iter()
                .position(|&id| id == field_id)
            else {
                continue;
            };
            let Ok(coverage) = overlay.coverage_for_field(position) else {
                continue;
            };
            *plan
                .entry(overlay.committed_version)
                .or_default()
                .entry(top.id)
                .or_default() |= coverage.as_ref();
        }
    }
    plan
}

/// Re-attach to `new_fragments` the overlays of `sources` that an older index
/// segment still needs.
///
/// `new_fragments` hold the live rows of `sources`, in task order and without
/// deletions, so a source row's new position is its rank among those rows.
pub(super) async fn carry_overlays(
    table: &Table,
    sources: &[Fragment],
    new_fragments: &mut [Fragment],
    segments: &[IndexMetadata],
) -> Result<()> {
    let table_arc = Arc::new(table.clone());
    let mut destination_ends = Vec::with_capacity(new_fragments.len());
    let mut written = 0u64;
    for fragment in new_fragments.iter() {
        written += fragment.physical_rows.ok_or_else(|| {
            Error::internal(format!(
                "rewritten fragment {} records no physical row count",
                fragment.id
            ))
        })? as u64;
        destination_ends.push(written);
    }

    // (destination, version, column) -> new offsets and their values, ascending.
    let mut staged = StagedColumns::new();
    let mut live_before = 0u64;
    for source in sources {
        let physical_rows = source.physical_rows.ok_or_else(|| {
            Error::internal(format!(
                "compacted fragment {} records no physical row count",
                source.id
            ))
        })? as u64;
        let source_fragment = FileFragment::new(table_arc.clone(), source.clone());
        let deleted = source_fragment
            .get_deletion_vector()
            .await?
            .map(|deletions| RoaringBitmap::from(deletions.as_ref()))
            .unwrap_or_default();
        let plan = carry_plan(table, source, segments);
        let mut rows = RoaringBitmap::new();
        for columns in plan.values() {
            for offsets in columns.values() {
                rows |= offsets;
            }
        }
        rows -= &deleted;
        if !rows.is_empty() {
            let column_ids = plan
                .values()
                .flat_map(|columns| columns.keys().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            let projection = table.schema().project_by_ids(&column_ids, true);
            let offsets = rows.iter().collect::<Vec<_>>();
            // The fragment reader applies the overlays, so these are the values
            // the rewrite folded into the new base.
            let values = source_fragment
                .take_rows(&offsets, &projection, FragReadConfig::default())
                .await?;
            if values.num_rows() != offsets.len() {
                return Err(Error::internal(format!(
                    "reading {} carried rows of fragment {} returned {} rows",
                    offsets.len(),
                    source.id,
                    values.num_rows()
                )));
            }
            for (&version, columns) in &plan {
                for (&column_id, covered) in columns {
                    let live = covered - &deleted;
                    if live.is_empty() {
                        continue;
                    }
                    let name = &projection
                        .fields
                        .iter()
                        .find(|field| field.id == column_id)
                        .ok_or_else(|| {
                            Error::internal(format!("carried column {column_id} is not projected"))
                        })?
                        .name;
                    let column = values.column_by_name(name).ok_or_else(|| {
                        Error::internal(format!("carried column '{name}' was not read"))
                    })?;
                    let mut destination = 0usize;
                    let mut run: Option<(usize, Vec<u32>, Vec<u32>)> = None;
                    for offset in live.iter() {
                        let position = live_before + offset as u64 - deleted.rank(offset);
                        while destination < destination_ends.len()
                            && position >= destination_ends[destination]
                        {
                            destination += 1;
                        }
                        if destination == destination_ends.len() {
                            return Err(Error::internal(format!(
                                "row {offset} of fragment {} lands past the {written} rewritten rows",
                                source.id
                            )));
                        }
                        let start = destination
                            .checked_sub(1)
                            .map_or(0, |previous| destination_ends[previous]);
                        let new_offset = u32::try_from(position - start).map_err(|_| {
                            Error::internal("rewritten fragment offset exceeds u32")
                        })?;
                        if run.as_ref().is_some_and(|(at, _, _)| *at != destination) {
                            flush_run(&mut staged, run.take(), version, column_id, column)?;
                        }
                        let (_, new_offsets, read_positions) =
                            run.get_or_insert_with(|| (destination, Vec::new(), Vec::new()));
                        new_offsets.push(new_offset);
                        read_positions.push((rows.rank(offset) - 1) as u32);
                    }
                    flush_run(&mut staged, run, version, column_id, column)?;
                }
            }
        }
        live_before += physical_rows - deleted.len();
    }
    if live_before != written {
        return Err(Error::internal(format!(
            "the compacted fragments hold {live_before} live rows but {written} were rewritten"
        )));
    }

    let mut by_overlay: BTreeMap<(usize, u64), Vec<(i32, StagedColumn)>> = BTreeMap::new();
    for ((destination, version, column_id), column) in staged {
        by_overlay
            .entry((destination, version))
            .or_default()
            .push((column_id, column));
    }
    for ((destination, version), columns) in by_overlay {
        let fragment = &new_fragments[destination];
        let fragment_id = u32::try_from(fragment.id)
            .map_err(|_| Error::internal("rewritten fragment id exceeds u32"))?;
        let column_ids = columns.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        let schema = table.schema().project_by_ids(&column_ids, true);
        let mut writer = FileFragment::new(table_arc.clone(), fragment.clone())
            .write_overlay(&schema)
            .await
            .map_err(Error::from)?;
        for (column_id, (offsets, values)) in columns {
            let field = schema
                .fields
                .iter()
                .find(|field| field.id == column_id)
                .ok_or_else(|| Error::internal(format!("carried column {column_id} is missing")))?;
            let values = arrow_select::concat::concat(
                &values
                    .iter()
                    .map(|array| array.as_ref())
                    .collect::<Vec<_>>(),
            )?;
            let addresses = UInt64Array::from_iter_values(
                offsets
                    .iter()
                    .map(|&offset| u64::from(RowAddress::new_from_parts(fragment_id, offset))),
            );
            let batch = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![
                    ArrowField::new(ROW_ADDR, DataType::UInt64, false),
                    ArrowField::new(&field.name, values.data_type().clone(), true),
                ])),
                vec![Arc::new(addresses), values],
            )?;
            if let Err(error) = writer.write_batch(&batch).await {
                writer.abort().await;
                return Err(error.into());
            }
        }
        let Some(group) = writer.finish().await.map_err(Error::from)? else {
            continue;
        };
        let fragment = &mut new_fragments[destination];
        for mut overlay in group.overlays {
            overlay.committed_version = version;
            fragment.overlays.push(overlay);
        }
        sort_overlays_newest_last(&mut fragment.overlays);
    }
    Ok(())
}

fn flush_run(
    staged: &mut StagedColumns,
    run: Option<(usize, Vec<u32>, Vec<u32>)>,
    version: u64,
    column_id: i32,
    column: &ArrayRef,
) -> Result<()> {
    let Some((destination, new_offsets, read_positions)) = run else {
        return Ok(());
    };
    let values =
        arrow_select::take::take(column.as_ref(), &UInt32Array::from(read_positions), None)?;
    let entry = staged.entry((destination, version, column_id)).or_default();
    entry.0.extend(new_offsets);
    entry.1.push(values);
    Ok(())
}
