// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Writing sparse data overlays and resolving them on read.
//!
//! An overlay supplies replacement values for some `(row, field)` cells without
//! rewriting the base data. Resolving a read means, for each row we return,
//! deciding whether its value comes from the base column or from an overlay.
//!
//! Three coordinate spaces show up throughout this module; keeping them straight
//! is most of the work:
//!
//! - `offset_in_frag`: a row's physical position in the fragment (0-based over all
//!   physical rows, ignoring deletions). This is how a cell is addressed on disk
//!   and in an overlay's coverage bitmap.
//! - `offset_in_batch`: a row's position within the batch we are currently
//!   assembling (0-based). The output column is indexed by this.
//! - `offset_in_overlay`: the position of a value in an overlay's value column.
//!   An overlay stores its values densely — one per covered cell, in ascending
//!   `offset_in_frag` order — so a covered cell's value is found by counting how
//!   many covered cells come before it. (That count is what a roaring bitmap calls
//!   the cell's "rank".)
//!
//! For a given field, the overlays covering it are consulted newest to oldest: the
//! first overlay that covers a row wins, and its value is read at that row's
//! `offset_in_overlay`. A row that no overlay covers keeps its base value.
//!
//! The rows to resolve are passed in as a list of `offset_in_frag` (one per output
//! row), so a single code path serves both scans (a contiguous range of offsets)
//! and `take` (arbitrary offsets).
//!
//! Deletions win over overlays, but nothing here handles that: the merge runs on
//! physical rows *before* deletions are applied, so an overlay value computed for a
//! deleted row is simply dropped along with the row. This matches the spec with no
//! special casing.

mod selection;
mod window;
mod writer;

pub use selection::{OverlayBatchSelection, OverlayReadSelection};
pub(crate) use window::{BatchWindows, OverlayWindows, WindowPlanner};
pub use writer::{OverlayWriter, WriteOverlayError};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZero;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::{Array, ArrayRef, RecordBatch, StructArray};
use arrow_buffer::{NullBuffer, NullBufferBuilder};
use arrow_schema::Fields;
use arrow_select::interleave::interleave;
use futures::StreamExt;
use lance_core::datatypes::{Field, Schema};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result};
use lance_file::reader::ReadEstimates;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use lance_table::format::{DataFile, Fragment};
use lance_table::utils::stream::ReadBatchFut;

use crate::fragment::{FileFragment, FragReadConfig, FragmentReadContext, GenericFileReader};
use crate::read_budget::DecodedColumnWidths;

/// The plan for merging one field's overlays into one batch: which source (base or
/// a particular overlay) supplies each output row, and which overlay values must be
/// fetched to do it.
///
/// Built by [`route_overlays`] from the coverage bitmaps alone — before any value
/// column is read — so the caller can fetch only the overlay values it will
/// actually use (its `offsets_in_overlay`) rather than whole columns, then build the
/// merged column with [`assemble_overlay_column`].
struct OverlayRouting {
    /// One `(source, position)` pair per output row, ready to hand to `interleave`.
    /// Source `0` is the base column, with `position` = the row's `offset_in_batch`;
    /// source `k + 1` is overlay `k`'s fetched values, with `position` = the row's
    /// index into those fetched values.
    indices: Vec<(usize, usize)>,
    /// Per overlay (newest-first): the sorted, deduplicated `offset_in_overlay`
    /// values this batch needs from that overlay — i.e. exactly which entries of its
    /// value column to fetch.
    offsets_in_overlay: Vec<Vec<u32>>,
    /// Whether any row is covered by an overlay at all (false ⇒ every row falls
    /// through to the base column, so the base is already the answer and no overlay
    /// values need to be read).
    any_overlay: bool,
}

/// For each row in `offsets_in_frag`, decide whether its value comes from the base
/// column or from an overlay — and if from an overlay, at which `offset_in_overlay`.
///
/// Only the coverage bitmaps are consulted (newest-first), so this runs before any
/// value column is read and reports exactly which overlay values the caller must
/// fetch.
///
/// A scan asks for a contiguous, ascending range of offsets, which enables a faster
/// bitmap-driven path ([`route_contiguous`]); `take` asks for arbitrary offsets and
/// uses the general path ([`route_arbitrary`]). Both produce identical routing.
fn route_overlays(
    offsets_in_frag: &[u32],
    coverages_newest_first: &[&RoaringBitmap],
) -> OverlayRouting {
    match contiguous_frag_start(offsets_in_frag) {
        Some(frag_start) => {
            route_contiguous(frag_start, offsets_in_frag.len(), coverages_newest_first)
        }
        None => route_arbitrary(offsets_in_frag, coverages_newest_first),
    }
}

/// If `offsets_in_frag` is a contiguous ascending run `[start, start + 1, ...]`,
/// return `start`; otherwise `None` (including when empty).
fn contiguous_frag_start(offsets_in_frag: &[u32]) -> Option<u32> {
    let start = *offsets_in_frag.first()?;
    offsets_in_frag
        .iter()
        .enumerate()
        .all(|(i, &offset)| offset as u64 == start as u64 + i as u64)
        .then_some(start)
}

/// Fast path for a scan, where the batch is a contiguous run of offsets starting at
/// `frag_start`. Because the offsets are contiguous, a row's `offset_in_batch` is
/// just `offset_in_frag - frag_start`, so a coverage's set bits map straight to
/// output rows — no need to test each row against each coverage.
///
/// For each coverage we intersect it with the batch's offset range. Roaring does
/// this a block at a time, so a coverage that does not overlap the batch (e.g. a
/// scan batch past the last cell this overlay touches) is skipped cheaply without
/// inspecting individual bits.
///
/// Borrow a bounded coverage iterator instead of allocating a batch bitmap and
/// an intersection bitmap for every overlay. Its cells appear in ascending order,
/// so their `offset_in_overlay` values are consecutive: the first in-batch cell sits at
/// `offset_in_overlay = <cells this coverage has before the batch>` (a single
/// `rank` lookup), and each following cell is one more. Coverages are applied
/// newest-first, and the first overlay to claim a row wins.
fn route_contiguous(
    frag_start: u32,
    len: usize,
    coverages_newest_first: &[&RoaringBitmap],
) -> OverlayRouting {
    let mut offsets_in_overlay: Vec<Vec<u32>> = vec![Vec::new(); coverages_newest_first.len()];
    // Source zero is an unclaimed base row. Update the final interleave routing
    // directly so a second row-sized table does not overlap its allocation.
    let mut indices: Vec<(usize, usize)> = (0..len).map(|row| (0, row)).collect();
    let mut any_overlay = false;
    let range_end = (frag_start as u64 + len as u64).min(u32::MAX as u64) as u32;
    for (k, coverage) in coverages_newest_first.iter().enumerate() {
        let mut covered_in_batch = coverage.range(frag_start..range_end).peekable();
        if covered_in_batch.peek().is_none() {
            continue;
        }
        // offset_in_overlay of this coverage's first in-batch cell = the number of
        // its cells that lie before the batch.
        let first_offset_in_overlay = if frag_start == 0 {
            0
        } else {
            coverage.rank(frag_start - 1) as u32
        };
        for (nth_in_batch, offset_in_frag) in covered_in_batch.enumerate() {
            let offset_in_batch = (offset_in_frag - frag_start) as usize;
            if indices[offset_in_batch].0 == 0 {
                indices[offset_in_batch] = (k + 1, offsets_in_overlay[k].len());
                offsets_in_overlay[k].push(first_offset_in_overlay + nth_in_batch as u32);
                any_overlay = true;
            }
        }
    }

    OverlayRouting {
        indices,
        offsets_in_overlay,
        any_overlay,
    }
}

/// General path for arbitrary offsets (e.g. `take`): test each row's
/// `offset_in_frag` against the coverages newest-first. `take` batches are small,
/// so this `O(rows * overlays)` probing is not a concern.
fn route_arbitrary(
    offsets_in_frag: &[u32],
    coverages_newest_first: &[&RoaringBitmap],
) -> OverlayRouting {
    // Per overlay: the distinct offset_in_overlay values this batch needs, sorted.
    let mut offset_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); coverages_newest_first.len()];
    // Per output row: the (overlay, offset_in_overlay) that supplies it, if any.
    let mut routed_per_row: Vec<Option<(usize, u32)>> = Vec::with_capacity(offsets_in_frag.len());
    for &offset_in_frag in offsets_in_frag {
        let mut routed = None;
        for (k, coverage) in coverages_newest_first.iter().enumerate() {
            if coverage.contains(offset_in_frag) {
                // offset_in_overlay = number of covered cells before this one.
                let offset_in_overlay = coverage.rank(offset_in_frag) as u32 - 1;
                offset_sets[k].insert(offset_in_overlay);
                routed = Some((k, offset_in_overlay));
                break;
            }
        }
        routed_per_row.push(routed);
    }

    let offsets_in_overlay: Vec<Vec<u32>> = offset_sets
        .iter()
        .map(|offsets| offsets.iter().copied().collect())
        .collect();
    // For each overlay, map an offset_in_overlay to its position in the fetched
    // (sorted, deduplicated) value list.
    let fetch_positions: Vec<HashMap<u32, usize>> = offsets_in_overlay
        .iter()
        .map(|offsets| {
            offsets
                .iter()
                .enumerate()
                .map(|(pos, &o)| (o, pos))
                .collect()
        })
        .collect();

    let mut any_overlay = false;
    let indices = routed_per_row
        .into_iter()
        .enumerate()
        .map(|(offset_in_batch, routed)| match routed {
            None => (0, offset_in_batch),
            Some((k, offset_in_overlay)) => {
                any_overlay = true;
                (k + 1, fetch_positions[k][&offset_in_overlay])
            }
        })
        .collect();

    OverlayRouting {
        indices,
        offsets_in_overlay,
        any_overlay,
    }
}

/// Build the merged column from `base` and the overlay values fetched for the
/// `offset_in_overlay` values [`route_overlays`] asked for.
///
/// `fetched_newest_first[k]` holds overlay `k`'s values for `routing`'s
/// `offsets_in_overlay[k]`, in that order. The result has the same length and
/// type as `base`. A covered row whose overlay value is NULL resolves **to** NULL
/// (distinct from a fall-through, which keeps the base value).
fn assemble_overlay_column(
    base: &ArrayRef,
    routing: &OverlayRouting,
    fetched_newest_first: &[ArrayRef],
) -> Result<ArrayRef> {
    if !routing.any_overlay {
        return Ok(base.clone());
    }
    if fetched_newest_first.len() != routing.offsets_in_overlay.len() {
        return Err(Error::invalid_input(format!(
            "overlay assembly got {} value columns but routing expects {}",
            fetched_newest_first.len(),
            routing.offsets_in_overlay.len()
        )));
    }
    for (k, values) in fetched_newest_first.iter().enumerate() {
        if values.len() != routing.offsets_in_overlay[k].len() {
            return Err(Error::invalid_input(format!(
                "overlay value column {} has {} values but {} were requested",
                k,
                values.len(),
                routing.offsets_in_overlay[k].len()
            )));
        }
    }

    let mut sources: Vec<&dyn Array> = Vec::with_capacity(fetched_newest_first.len() + 1);
    sources.push(base.as_ref());
    for values in fetched_newest_first {
        sources.push(values.as_ref());
    }
    interleave(&sources, &routing.indices).map_err(Error::from)
}

/// One overlay's contribution to one relevant atomic field, with its file reader opened.
#[derive(Debug, Clone)]
struct LoadedAtomicFieldOverlay {
    /// Index of this overlay in the planner's newest-first file list. Lower is newer.
    file: usize,
    /// The `offset_in_frag` cells this overlay covers for the atomic field.
    coverage: Arc<RoaringBitmap>,
    /// Reader over the overlay data file, projected to the covered atomic fields; shared
    /// across the atomic fields that the same file covers.
    reader: Arc<dyn GenericFileReader>,
    /// Size of the overlay data file, if known.
    file_size: Option<NonZero<u64>>,
}

/// The overlays that apply to a single relevant atomic field — either a projected
/// value or an unprojected descendant that can supply projected struct validity.
/// An atomic field is a primitive leaf or a whole list/map field; structs are
/// recursed through. Ordered newest-first, with readers opened and pruned to a
/// specific read. Produced by [`resolve_overlays`] and consumed by
/// [`merge_overlay_batch`].
#[derive(Debug, Clone)]
pub struct LoadedAtomicField {
    /// The top-level output column the atomic field lives in (its name locates the batch
    /// column; its field tree drives the descend/splice into that column).
    top_field: Arc<Field>,
    /// Child field ids from `top_field` down to the atomic field (empty when the atomic
    /// field *is* the top-level column). Drives descending to, and splicing back, the
    /// atomic field.
    ancestor_ids: Vec<i32>,
    /// Paths from `top_field` to each struct ancestor of the atomic field. The
    /// fetched array carries these ancestors' validity alongside the leaf value.
    struct_ancestor_ids: Vec<Vec<i32>>,
    /// Projection of exactly the atomic field (its ancestor path pruned to the atomic
    /// field subtree), used to fetch the atomic field's values from the overlay file.
    fetch_projection: Arc<Schema>,
    /// Whether this atomic field is part of the output projection. Unprojected
    /// descendants are still loaded when they can supply a projected struct
    /// ancestor's validity, but their values are not merged into the output.
    is_value_projected: bool,
    /// Whether the base read omitted this top-level column because overlays
    /// supply every selected row (see [`fields_served_by_overlays`]).
    base_skipped: bool,
    overlays_newest_first: Vec<LoadedAtomicFieldOverlay>,
}

struct FetchedAtomicField {
    top_level: ArrayRef,
    value: ArrayRef,
}

struct StructValidityCandidates {
    top_field: Arc<Field>,
    ancestor_ids: Vec<i32>,
    /// Per output row, the newest overlay file and the validity it supplies.
    rows: Vec<Option<(usize, bool)>>,
}

type StructValidityMap = BTreeMap<(i32, Vec<i32>), StructValidityCandidates>;

/// One overlay file that may contribute to a read, before it is opened. Opened
/// lazily by [`resolve_overlays`], and only if the read actually touches it.
#[derive(Debug, Clone)]
struct PlannedOverlayFile {
    data_file: DataFile,
    /// The covered relevant atomic fields to project when the file is opened, so a
    /// single reader serves every value or validity contribution from the file.
    open_projection: Arc<Schema>,
    /// Reuse successful opens when the budget sizes successive units of the
    /// same fragment. This reader has no per-unit recorder or buffered body.
    estimate_reader: OnceCell<Option<Arc<dyn GenericFileReader>>>,
}

impl PlannedOverlayFile {
    fn reader_with_stats(
        reader: &Arc<dyn GenericFileReader>,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Arc<dyn GenericFileReader> {
        match io_stats {
            Some(stats) => Arc::from(reader.with_io_stats(stats)),
            None => reader.clone(),
        }
    }
}

/// One overlay's contribution to one relevant atomic field, before the file is opened.
#[derive(Debug, Clone)]
struct PlannedAtomicFieldOverlay {
    /// Index into [`OverlayReadPlanner::files`] of the file that supplies the value.
    file: usize,
    coverage: Arc<RoaringBitmap>,
}

/// The overlays that apply to a single relevant atomic field, ordered newest-first,
/// before any file is opened.
#[derive(Debug, Clone)]
struct PlannedAtomicField {
    top_field: Arc<Field>,
    ancestor_ids: Vec<i32>,
    struct_ancestor_ids: Vec<Vec<i32>>,
    fetch_projection: Arc<Schema>,
    is_value_projected: bool,
    overlays_newest_first: Vec<PlannedAtomicFieldOverlay>,
    /// Union of the overlays' coverages, built on first use by a read that no
    /// single overlay covers.
    coverage_union: OnceLock<RoaringBitmap>,
}

struct EnumeratedAtomicField<'a> {
    field: &'a Field,
    ancestor_ids: Vec<i32>,
    struct_ancestor_ids: Vec<Vec<i32>>,
}

/// A fragment's overlay-resolution plan for a projection, derived from coverage
/// metadata alone — no file opened, no IO. [`resolve_overlays`] turns it into opened
/// [`LoadedAtomicField`]s for one specific read, opening only the files whose cells
/// the read's rows actually touch.
#[derive(Debug, Clone)]
pub struct OverlayReadPlanner {
    files: Vec<PlannedOverlayFile>,
    atomic_fields: Vec<PlannedAtomicField>,
}

impl OverlayReadPlanner {
    /// True when no overlay affects any projected value or struct validity.
    pub fn is_empty(&self) -> bool {
        self.atomic_fields.is_empty()
    }
}

/// Plan `fragment`'s overlay resolution for a projection from coverage metadata
/// alone. No files are opened here (see [`resolve_overlays`]) — this only reads the
/// already-parsed coverage bitmaps, so it is cheap enough to run on every open.
///
/// Overlays are stored oldest-first (sorted newest-last on load, see
/// `sort_overlays_newest_last`), so walking them in reverse gives newest-first
/// precedence.
///
/// Resolution is per *atomic field* — a per-row field that an overlay replaces as a unit: a
/// primitive leaf, or a whole list/map field. Structs are internal nodes, so each
/// leaf of a struct is its own atomic field and can be overlaid independently of its
/// siblings. An overlay is written against the leaf ids it stores (the V2_1
/// structural encoding records only leaves), so an overlay contributes to a projected
/// atomic field when any id in its `data_file.fields` falls in that atomic field's leaf
/// set. At merge time the atomic field's value is fetched and spliced into its output
/// column, so an overlay on a sub-field never disturbs the column's other leaves. The
/// fetched struct spine is retained so validity at every struct ancestor is resolved
/// from the newest overlay covering any descendant field. Each contributing overlay
/// *file* appears once in `files`, shared by every atomic field it covers.
pub fn plan_overlays(fragment: &FileFragment, projection: &Schema) -> Result<OverlayReadPlanner> {
    plan_overlays_for_schema(fragment.schema(), fragment.metadata(), projection)
}

/// Plan `fragment`'s overlay resolution for a projection from schema and coverage metadata
/// alone, without constructing a [`Table`](crate::Table) or [`FileFragment`].
pub fn plan_overlays_for_schema(
    full_schema: &Schema,
    fragment: &Fragment,
    projection: &Schema,
) -> Result<OverlayReadPlanner> {
    let overlays = &fragment.overlays;
    debug_assert!(
        overlays
            .windows(2)
            .all(|w| w[0].committed_version <= w[1].committed_version),
        "overlays must be sorted newest-last (see sort_overlays_newest_last)"
    );

    // The relevant atomic fields, and a leaf-id -> atomic-field-index map so an
    // overlay's stored leaf ids resolve to the atomic field they belong to in O(1).
    // Besides projected values, this includes unprojected descendants of projected
    // struct ancestors because any of their overlays can supply those ancestors'
    // shared validity.
    struct AtomicFieldInfo<'a> {
        top_field: &'a Field,
        ancestor_ids: Vec<i32>,
        struct_ancestor_ids: Vec<Vec<i32>>,
        atomic_field_id: i32,
        is_value_projected: bool,
    }
    let mut atomic_field_infos: Vec<AtomicFieldInfo> = Vec::new();
    let mut leaf_to_atomic_field: HashMap<i32, usize> = HashMap::new();
    for projected_top in &projection.fields {
        let Some(full_top) = full_schema.field_by_id(projected_top.id) else {
            // Synthetic/system fields cannot be targeted by data overlays.
            continue;
        };
        let projected_atomic_fields = enumerate_atomic_fields(projected_top);
        let projected_atomic_ids: BTreeSet<i32> = projected_atomic_fields
            .iter()
            .map(|atomic_field| atomic_field.field.id)
            .collect();
        let projected_struct_ancestor_ids: BTreeSet<Vec<i32>> = projected_atomic_fields
            .iter()
            .flat_map(|atomic_field| atomic_field.struct_ancestor_ids.iter().cloned())
            .collect();

        for atomic_field in enumerate_atomic_fields(full_top) {
            let is_value_projected = projected_atomic_ids.contains(&atomic_field.field.id);
            let struct_ancestor_ids: Vec<Vec<i32>> = atomic_field
                .struct_ancestor_ids
                .into_iter()
                .filter(|path| projected_struct_ancestor_ids.contains(path))
                .collect();
            if !is_value_projected && struct_ancestor_ids.is_empty() {
                continue;
            }
            let idx = atomic_field_infos.len();
            let mut value_leaf_ids = Vec::new();
            collect_leaf_ids(atomic_field.field, &mut value_leaf_ids);
            for leaf in value_leaf_ids {
                leaf_to_atomic_field.insert(leaf, idx);
            }
            atomic_field_infos.push(AtomicFieldInfo {
                top_field: projected_top,
                ancestor_ids: atomic_field.ancestor_ids,
                struct_ancestor_ids,
                atomic_field_id: atomic_field.field.id,
                is_value_projected,
            });
        }
    }

    // A Blob is stored under one field ID. Its logical children and the
    // requested descriptor children differ, so read the same view as the base.
    let overlay_projection = |ids: &[i32]| {
        let mut schema = full_schema.project_by_ids(ids, true);
        for field in projection
            .fields_pre_order()
            .filter(|field| field.is_blob_v2())
        {
            if let Some(blob) = schema.field_by_id_mut(field.id) {
                *blob = field.clone();
            }
        }
        Arc::new(schema)
    };

    // Walk overlays newest-first. For each overlay, find the atomic fields it covers and push
    // (newest-first, for free) into their per-atomic field overlay lists.
    let mut files = Vec::new();
    let mut atomic_field_overlays: Vec<Vec<PlannedAtomicFieldOverlay>> =
        vec![Vec::new(); atomic_field_infos.len()];
    for overlay in overlays.iter().rev() {
        // atomic field index -> the `data_file.fields` position whose coverage to read. An
        // overlay writes one value per row per atomic field, so its leaves share a coverage;
        // the first leaf of each atomic field to appear wins.
        let mut covered: HashMap<usize, usize> = HashMap::new();
        for (field_pos, &field_id) in overlay.data_file.fields.iter().enumerate() {
            if let Some(&atomic_field_idx) = leaf_to_atomic_field.get(&field_id) {
                covered.entry(atomic_field_idx).or_insert(field_pos);
            }
        }
        if covered.is_empty() {
            continue;
        }
        let file = files.len();
        let covered_ids: Vec<i32> = covered
            .keys()
            .map(|&i| atomic_field_infos[i].atomic_field_id)
            .collect();
        files.push(PlannedOverlayFile {
            data_file: overlay.data_file.clone(),
            open_projection: overlay_projection(&covered_ids),
            estimate_reader: OnceCell::new(),
        });
        for (atomic_field_idx, field_pos) in covered {
            atomic_field_overlays[atomic_field_idx].push(PlannedAtomicFieldOverlay {
                file,
                coverage: overlay.coverage_for_field(field_pos)?,
            });
        }
    }

    // Emit one PlannedAtomicField per relevant atomic field that has overlays, in
    // atomic field order.
    let mut atomic_fields = Vec::new();
    for (idx, info) in atomic_field_infos.iter().enumerate() {
        let overlays_newest_first = std::mem::take(&mut atomic_field_overlays[idx]);
        if overlays_newest_first.is_empty() {
            continue;
        }
        atomic_fields.push(PlannedAtomicField {
            top_field: Arc::new(info.top_field.clone()),
            ancestor_ids: info.ancestor_ids.clone(),
            struct_ancestor_ids: info.struct_ancestor_ids.clone(),
            fetch_projection: overlay_projection(&[info.atomic_field_id]),
            is_value_projected: info.is_value_projected,
            overlays_newest_first,
            coverage_union: OnceLock::new(),
        });
    }
    Ok(OverlayReadPlanner {
        files,
        atomic_fields,
    })
}

/// The per-row atomic fields of a projected top-level field, each with the child-id path from
/// the top-level field down to it. Structs are recursed through; a primitive leaf or a
/// whole list/map field is an atomic field (values are one-per-row). A top-level primitive or
/// list yields a single atomic field with an empty path.
fn enumerate_atomic_fields(top: &Field) -> Vec<EnumeratedAtomicField<'_>> {
    fn recurse<'a>(
        field: &'a Field,
        path: &mut Vec<i32>,
        struct_ancestor_ids: &mut Vec<Vec<i32>>,
        out: &mut Vec<EnumeratedAtomicField<'a>>,
    ) {
        if field.logical_type.is_struct() && !field.is_blob_v2() {
            struct_ancestor_ids.push(path.clone());
            for child in &field.children {
                path.push(child.id);
                recurse(child, path, struct_ancestor_ids, out);
                path.pop();
            }
            struct_ancestor_ids.pop();
        } else {
            out.push(EnumeratedAtomicField {
                field,
                ancestor_ids: path.clone(),
                struct_ancestor_ids: struct_ancestor_ids.clone(),
            });
        }
    }
    let mut out = Vec::new();
    let mut path = Vec::new();
    let mut struct_ancestor_ids = Vec::new();
    recurse(top, &mut path, &mut struct_ancestor_ids, &mut out);
    out
}

/// Collect the leaf field ids in `field`'s subtree — the ids an overlay stores for
/// this atomic field (its own id if primitive; its item leaves if a list/map).
fn collect_leaf_ids(field: &Field, out: &mut Vec<i32>) {
    if field.children.is_empty() || field.is_blob_v2() {
        out.push(field.id);
    } else {
        for child in &field.children {
            collect_leaf_ids(child, out);
        }
    }
}

/// Follow a path of child field ids from `field` down through nested structs, taking
/// the corresponding child array at each step. Returns the array at the end of the
/// path (the whole `array` when `ancestor_ids` is empty).
fn descend_by_ids(array: &ArrayRef, field: &Field, ancestor_ids: &[i32]) -> Result<ArrayRef> {
    let mut arr = array.clone();
    let mut fld = field;
    for &id in ancestor_ids {
        let child_pos = fld
            .children
            .iter()
            .position(|c| c.id == id)
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "overlay descend: field id {id} not found under '{}'",
                    fld.name
                ))
            })?;
        let structs = arr.as_any().downcast_ref::<StructArray>().ok_or_else(|| {
            Error::invalid_input(format!(
                "overlay descend: expected a struct at '{}'",
                fld.name
            ))
        })?;
        arr = structs.column(child_pos).clone();
        fld = &fld.children[child_pos];
    }
    Ok(arr)
}

/// Rebuild `array` with the array at `ancestor_ids` replaced by `new_atomic_field`, cloning
/// the struct spine along the path and preserving each struct's null buffer and other
/// children. With an empty path this is just `new_atomic_field` (whole-column replacement).
///
/// Each rebuilt level's null buffer is extended to mask its non-nullable children's
/// nulls: the child just spliced in may be null on rows the base struct considered
/// valid (an overlay's struct null is pushed into the children it stages), and arrow
/// rejects a struct whose non-nullable child holds an unmasked null. Masking only
/// adds nulls on rows where such a child is null, so the overlay-resolved validity
/// applied afterwards by [`apply_struct_validities`] still decides the final
/// per-row validity.
fn splice_by_ids(
    array: &ArrayRef,
    field: &Field,
    ancestor_ids: &[i32],
    new_atomic_field: ArrayRef,
) -> Result<ArrayRef> {
    let Some((&id, rest)) = ancestor_ids.split_first() else {
        return Ok(new_atomic_field);
    };
    let child_pos = field
        .children
        .iter()
        .position(|c| c.id == id)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "overlay splice: field id {id} not found under '{}'",
                field.name
            ))
        })?;
    let structs = array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "overlay splice: expected a struct at '{}'",
                field.name
            ))
        })?;
    let len = structs.len();
    let (fields, mut children, nulls) = structs.clone().into_parts();
    children[child_pos] = splice_by_ids(
        &children[child_pos],
        &field.children[child_pos],
        rest,
        new_atomic_field,
    )?;
    let nulls = mask_non_nullable_children(&fields, &children, nulls);
    Ok(Arc::new(StructArray::try_new_with_length(
        fields, children, nulls, len,
    )?))
}

/// Extend a struct's own nulls to also mask every non-nullable child's nulls, so
/// the rebuilt struct is valid Arrow even while some children still carry base
/// values whose nulls reflect the base struct validity rather than the merged one.
fn mask_non_nullable_children(
    fields: &Fields,
    children: &[ArrayRef],
    nulls: Option<NullBuffer>,
) -> Option<NullBuffer> {
    let mut nulls = nulls;
    for (field, child) in fields.iter().zip(children) {
        if !field.is_nullable()
            && let Some(child_nulls) = child.nulls()
        {
            nulls = NullBuffer::union(nulls.as_ref(), Some(child_nulls));
        }
    }
    nulls
}

/// Replace only the validity of the struct at `ancestor_ids`, preserving its
/// children and the rest of the top-level column.
fn replace_struct_nulls_by_ids(
    array: &ArrayRef,
    field: &Field,
    ancestor_ids: &[i32],
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let target = descend_by_ids(array, field, ancestor_ids)?;
    let structs = target
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "overlay validity replacement expected a struct under '{}'",
                field.name
            ))
        })?;
    let len = structs.len();
    let (fields, children, _) = structs.clone().into_parts();
    let replacement: ArrayRef = Arc::new(StructArray::try_new_with_length(
        fields, children, nulls, len,
    )?);
    splice_by_ids(array, field, ancestor_ids, replacement)
}

/// Record the struct validity carried alongside one atomic field's fetched values.
/// A struct ancestor may receive candidates from several independently overlaid
/// children, so the planner's global file order selects the newest one per row.
fn collect_struct_validity_candidates(
    plan: &LoadedAtomicField,
    routing: &OverlayRouting,
    fetched: &[FetchedAtomicField],
    struct_validities: &mut StructValidityMap,
) -> Result<()> {
    for ancestor_ids in &plan.struct_ancestor_ids {
        let candidates = struct_validities
            .entry((plan.top_field.id, ancestor_ids.clone()))
            .or_insert_with(|| StructValidityCandidates {
                top_field: plan.top_field.clone(),
                ancestor_ids: ancestor_ids.clone(),
                rows: vec![None; routing.indices.len()],
            });
        if candidates.rows.len() != routing.indices.len() {
            return Err(Error::invalid_input(format!(
                "overlay validity routing for '{}' has {} rows, expected {}",
                plan.top_field.name,
                routing.indices.len(),
                candidates.rows.len()
            )));
        }
        let fetched_structs = fetched
            .iter()
            .map(|fetched| {
                descend_by_ids(
                    &fetched.top_level,
                    &plan.fetch_projection.fields[0],
                    ancestor_ids,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for (offset_in_batch, &(source, position)) in routing.indices.iter().enumerate() {
            let Some(overlay_pos) = source.checked_sub(1) else {
                continue;
            };
            let overlay = plan.overlays_newest_first.get(overlay_pos).ok_or_else(|| {
                Error::invalid_input(format!(
                    "overlay routing selected source {source}, but field '{}' has {} overlays",
                    plan.top_field.name,
                    plan.overlays_newest_first.len()
                ))
            })?;
            let current_file = candidates.rows[offset_in_batch].map(|(file, _)| file);
            if current_file.is_none_or(|file| overlay.file < file) {
                let fetched_struct = fetched_structs
                    .get(overlay_pos)
                    .and_then(|array| array.as_any().downcast_ref::<StructArray>())
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "overlay validity source expected a struct under '{}'",
                            plan.top_field.name
                        ))
                    })?;
                if position >= fetched_struct.len() {
                    return Err(Error::invalid_input(format!(
                        "overlay validity source for '{}' has {} rows, but routing selected row {}",
                        plan.top_field.name,
                        fetched_struct.len(),
                        position
                    )));
                }
                candidates.rows[offset_in_batch] =
                    Some((overlay.file, fetched_struct.is_valid(position)));
            }
        }
    }
    Ok(())
}

/// Rebuild every affected struct ancestor with its resolved per-row validity.
fn apply_struct_validities(
    schema: &arrow_schema::Schema,
    columns: &mut [ArrayRef],
    struct_validities: StructValidityMap,
) -> Result<()> {
    // Restore deeper structs first. Rebuilding a struct makes arrow check that every
    // required child has no null the parent does not mask, and a nested struct still
    // carrying its base validity can fail that check until its own candidate is
    // applied, so an ancestor must be rebuilt only after its descendants are final.
    let mut candidates = struct_validities.into_values().collect::<Vec<_>>();
    candidates.sort_by_key(|candidates| std::cmp::Reverse(candidates.ancestor_ids.len()));
    for candidates in candidates {
        let Some(idx) = schema.index_of(&candidates.top_field.name).ok() else {
            continue;
        };
        let target = descend_by_ids(
            &columns[idx],
            &candidates.top_field,
            &candidates.ancestor_ids,
        )?;
        let structs = target
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "overlay validity target expected a struct under '{}'",
                    candidates.top_field.name
                ))
            })?;
        if structs.len() != candidates.rows.len() {
            return Err(Error::invalid_input(format!(
                "overlay validity target '{}' has {} rows, expected {}",
                candidates.top_field.name,
                structs.len(),
                candidates.rows.len()
            )));
        }
        let mut nulls = NullBufferBuilder::new(candidates.rows.len());
        for (offset_in_batch, candidate) in candidates.rows.into_iter().enumerate() {
            nulls.append(candidate.map_or_else(
                || structs.is_valid(offset_in_batch),
                |(_, is_valid)| is_valid,
            ));
        }
        columns[idx] = replace_struct_nulls_by_ids(
            &columns[idx],
            &candidates.top_field,
            &candidates.ancestor_ids,
            nulls.finish(),
        )?;
    }
    Ok(())
}

/// Open the overlay readers a specific read needs and return the per-field plans to
/// merge, pruned to that read.
///
/// `selection` describes the read without expanding range rows. An overlay whose coverage is
/// disjoint from those rows contributes nothing, so it is dropped and its file is
/// never opened — a `take` that misses an overlay's cells pays no IO for it. Each
/// surviving file is opened once, concurrently, projected to the covered fields; the
/// value bytes are still not read here (the per-batch [`merge_overlay_batch`] fetches
/// only the values it needs).
pub async fn resolve_overlays(
    planner: &OverlayReadPlanner,
    selection: &OverlayReadSelection,
    fragment: &FileFragment,
    read_config: &FragReadConfig,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<Vec<LoadedAtomicField>> {
    resolve_overlays_with_context(
        planner,
        selection,
        fragment.read_context(),
        fragment.metadata(),
        read_config,
        io_stats,
    )
    .await
}

/// Like [`resolve_overlays`], opening overlay files through a commit-free
/// [`FragmentReadContext`] and [`Fragment`] metadata without [`Table`](crate::Table)
/// or [`FileFragment`].
pub async fn resolve_overlays_with_context(
    planner: &OverlayReadPlanner,
    selection: &OverlayReadSelection,
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    read_config: &FragReadConfig,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
) -> Result<Vec<LoadedAtomicField>> {
    // A file is opened only if some atomic field it covers has cells among the requested rows.
    // This is the row-selection pruning: overlays outside the read are skipped.
    let mut file_needed = vec![false; planner.files.len()];
    for atomic_field in &planner.atomic_fields {
        for overlay in &atomic_field.overlays_newest_first {
            if selection.intersects(&overlay.coverage) {
                file_needed[overlay.file] = true;
            }
        }
    }

    // Open each needed file once, concurrently. The reader is shared (via `Arc`) by
    // every atomic field that file covers.
    //
    // The readers use the read's config, so in a scan their requests rank with
    // the fragment's own (its reader priority), and within it by the rows each
    // overlay read has scheduled, from 0. The reads are issued only when a
    // consumer polls a batch task, so they cannot clog the back-pressure queue
    // ahead of work the read has not committed to. Reads of several batches at
    // once (see `OverlayWindows`) skip back-pressure instead, bounded by size.
    let opened: Vec<Option<Arc<dyn GenericFileReader>>> =
        futures::future::try_join_all(planner.files.iter().enumerate().map(|(i, file)| {
            let needed = file_needed[i];
            let io_stats = io_stats.clone();
            async move {
                if !needed {
                    return Ok::<_, Error>(None);
                }
                if let Some(opened) = file.estimate_reader.get() {
                    return Ok(opened
                        .as_ref()
                        .map(|reader| PlannedOverlayFile::reader_with_stats(reader, io_stats)));
                }
                Ok(ctx
                    .open_reader(
                        fragment,
                        &file.data_file,
                        Some(&file.open_projection),
                        read_config,
                        io_stats,
                    )
                    .await?
                    .map(Arc::from))
            }
        }))
        .await?;

    let mut plans = Vec::new();
    for atomic_field in &planner.atomic_fields {
        let mut overlays_newest_first = Vec::new();
        for overlay in &atomic_field.overlays_newest_first {
            let Some(reader) = &opened[overlay.file] else {
                continue; // pruned: coverage disjoint from the read
            };
            overlays_newest_first.push(LoadedAtomicFieldOverlay {
                file: overlay.file,
                coverage: overlay.coverage.clone(),
                reader: reader.clone(),
                file_size: planner.files[overlay.file].data_file.file_size_bytes.get(),
            });
        }
        if !overlays_newest_first.is_empty() {
            plans.push(LoadedAtomicField {
                top_field: atomic_field.top_field.clone(),
                ancestor_ids: atomic_field.ancestor_ids.clone(),
                struct_ancestor_ids: atomic_field.struct_ancestor_ids.clone(),
                fetch_projection: atomic_field.fetch_projection.clone(),
                is_value_projected: atomic_field.is_value_projected,
                base_skipped: false,
                overlays_newest_first,
            });
        }
    }
    Ok(plans)
}

/// The ids of the top-level projected fields whose base values a read never uses:
/// overlays cover every selected row, so routing sends no row to the base column.
///
/// Only a top-level primitive or list/map field qualifies. A struct column's shared
/// validity can still come from the base, and a Blob column reads descriptors
/// rather than values, so both keep their base read.
pub(crate) fn fields_served_by_overlays(
    planner: &OverlayReadPlanner,
    selection: &OverlayReadSelection,
) -> Vec<i32> {
    if selection.num_rows() == 0 {
        return Vec::new();
    }
    planner
        .atomic_fields
        .iter()
        .filter(|plan| {
            plan.is_value_projected
                && plan.ancestor_ids.is_empty()
                && plan.struct_ancestor_ids.is_empty()
                && !plan.top_field.is_blob()
                && !plan.top_field.is_blob_v2()
                && plan.fetch_projection.fields[0].data_type() == plan.top_field.data_type()
        })
        .filter(|plan| match plan.overlays_newest_first.as_slice() {
            [] => false,
            [only] => selection.is_subset_of(&only.coverage),
            overlays => {
                overlays
                    .iter()
                    .any(|overlay| selection.is_subset_of(&overlay.coverage))
                    || selection.is_subset_of(plan.coverage_union.get_or_init(|| {
                        overlays
                            .iter()
                            .fold(RoaringBitmap::new(), |union, overlay| {
                                union | overlay.coverage.as_ref()
                            })
                    }))
            }
        })
        .map(|plan| plan.top_field.id)
        .collect()
}

/// Record that the base read omitted `field_ids`, so [`merge_overlay_batch`]
/// builds those columns from overlay values alone.
pub(crate) fn mark_base_skipped(plans: &mut [LoadedAtomicField], field_ids: &[i32]) -> Result<()> {
    for &field_id in field_ids {
        let plan = plans
            .iter_mut()
            .find(|plan| plan.ancestor_ids.is_empty() && plan.top_field.id == field_id)
            .ok_or_else(|| {
                Error::internal(format!(
                    "no overlay plan for field {field_id}, whose base read was skipped"
                ))
            })?;
        plan.base_skipped = true;
    }
    Ok(())
}

/// Estimate the encoded and decoded overlay values read alongside the base data.
/// Ranking the ends of each range maps it to a dense range in the overlay file
/// without enumerating the selected rows. Include possibly shadowed values so
/// budgeting need not build per-row routing before the read is admitted.
pub(crate) async fn estimate_overlay_reads_with_context(
    planner: &OverlayReadPlanner,
    ranges: &[Range<u64>],
    ctx: &FragmentReadContext,
    fragment: &Fragment,
    read_config: &FragReadConfig,
    io_stats: Option<&Arc<dyn IoStatsRecorder>>,
    widths: Option<&DecodedColumnWidths>,
) -> Result<ReadEstimates> {
    let estimates = futures::future::try_join_all(planner.atomic_fields.iter().flat_map(|plan| {
        plan.overlays_newest_first
            .iter()
            .map(move |overlay| async move {
                let rank_before = |offset: u64| {
                    offset
                        .checked_sub(1)
                        .map_or(0, |previous| overlay.coverage.rank(previous as u32))
                };
                let overlay_ranges = ranges
                    .iter()
                    .map(|range| rank_before(range.start)..rank_before(range.end))
                    .filter(|range| !range.is_empty())
                    .collect::<Vec<_>>();
                if overlay_ranges.is_empty() {
                    return Ok(ReadEstimates::default());
                }
                let file = &planner.files[overlay.file];
                let reader = file
                    .estimate_reader
                    .get_or_try_init(|| async {
                        ctx.open_overlay_reader_for_estimate(
                            fragment,
                            &file.data_file,
                            &file.open_projection,
                            read_config,
                            io_stats.cloned(),
                        )
                        .await
                        .map(|reader| reader.map(Arc::from))
                    })
                    .await?;
                let Some(reader) = reader else {
                    return Ok(ReadEstimates::default());
                };
                PlannedOverlayFile::reader_with_stats(reader, io_stats.cloned())
                    .estimate_read_with_decoded_widths(
                        overlay_ranges.into(),
                        plan.fetch_projection.clone(),
                        widths,
                    )
                    .await
            })
    }))
    .await?;
    estimates
        .into_iter()
        .try_fold(ReadEstimates::default(), ReadEstimates::try_add)
}

/// Resolve overlays for one base batch: route each relevant atomic field against the
/// batch's compact physical selection, fetch only the overlay values the batch needs
/// (concurrently with the base read), and collect projected struct validity. For a
/// projected value, assemble the merged atomic field and splice it into its output
/// column. Atomic fields with no covered rows, and columns with no plan, pass through.
pub async fn merge_overlay_batch(
    base: ReadBatchFut,
    selection: &OverlayBatchSelection,
    plans: &[LoadedAtomicField],
) -> Result<RecordBatch> {
    merge_overlay_batch_in_windows(base, selection, plans, None).await
}

/// [`merge_overlay_batch`], taking the values of the fields `windows` serves
/// from the windows covering the batch instead of reading them for it alone.
pub(crate) async fn merge_overlay_batch_in_windows(
    base: ReadBatchFut,
    selection: &OverlayBatchSelection,
    plans: &[LoadedAtomicField],
    windows: Option<&BatchWindows>,
) -> Result<RecordBatch> {
    let atomic_field_work =
        futures::future::try_join_all(plans.iter().enumerate().map(|(index, plan)| async move {
            let coverages: Vec<&RoaringBitmap> = plan
                .overlays_newest_first
                .iter()
                .map(|overlay| overlay.coverage.as_ref())
                .collect();
            let routing = match selection {
                OverlayBatchSelection::Range(range) => {
                    route_contiguous(range.start, (range.end - range.start) as usize, &coverages)
                }
                OverlayBatchSelection::Indices(indices) => {
                    route_overlays(indices.values(), &coverages)
                }
            };
            if !routing.any_overlay {
                return Ok::<_, Error>((plan, None));
            }
            let columns = match windows {
                Some(windows) if windows.serves(index) => {
                    windows.values(index, &routing.offsets_in_overlay).await?
                }
                _ => {
                    futures::future::try_join_all(
                        plan.overlays_newest_first
                            .iter()
                            .zip(&routing.offsets_in_overlay)
                            .map(|(overlay, offsets_in_overlay)| {
                                fetch_overlay_values(
                                    overlay.reader.as_ref(),
                                    plan.fetch_projection.clone(),
                                    offsets_in_overlay,
                                    false,
                                )
                            }),
                    )
                    .await?
                }
            };
            // Retain the pruned top-level column because it carries every struct
            // ancestor's validity alongside the atomic field value.
            let atomic_field = &plan.fetch_projection.fields[0];
            let fetched = columns
                .into_iter()
                .map(|column| {
                    let value = descend_by_ids(&column, atomic_field, &plan.ancestor_ids)?;
                    Ok::<_, Error>(FetchedAtomicField {
                        top_level: column,
                        value,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((plan, Some((routing, fetched))))
        }));

    // The base read and every overlay value read proceed concurrently.
    let (batch, resolved) = futures::future::try_join(base, atomic_field_work).await?;

    let num_rows = batch.num_rows();
    let mut fields = batch.schema().fields().to_vec();
    let mut columns = batch.columns().to_vec();
    let mut struct_validities = StructValidityMap::new();
    for (plan, work) in resolved {
        let idx = match fields.iter().position(|f| f.name() == &plan.top_field.name) {
            Some(idx) => idx,
            None if plan.base_skipped => {
                // Overlays supply every row of this column, so the base read
                // left it out. Routing never selects the placeholder's rows.
                fields.push(Arc::new(arrow_schema::Field::from(plan.top_field.as_ref())));
                columns.push(arrow_array::new_null_array(
                    &plan.top_field.data_type(),
                    num_rows,
                ));
                if work.is_none() && num_rows > 0 {
                    return Err(Error::internal(format!(
                        "overlays were expected to cover every selected row of column {}",
                        plan.top_field.name
                    )));
                }
                fields.len() - 1
            }
            // The plan's column is not in this batch's projection; skip it.
            None => continue,
        };
        let Some((routing, fetched)) = work else {
            continue;
        };
        if plan.base_skipped && routing.indices.iter().any(|(source, _)| *source == 0) {
            return Err(Error::internal(format!(
                "column {} routed a row to its skipped base read",
                plan.top_field.name
            )));
        }
        collect_struct_validity_candidates(plan, &routing, &fetched, &mut struct_validities)?;
        if !plan.is_value_projected {
            continue;
        }
        let base_atomic_field = descend_by_ids(&columns[idx], &plan.top_field, &plan.ancestor_ids)?;
        let fetched_values: Vec<ArrayRef> = fetched
            .iter()
            .map(|fetched| fetched.value.clone())
            .collect();
        let merged_atomic_field =
            assemble_overlay_column(&base_atomic_field, &routing, &fetched_values)?;
        columns[idx] = splice_by_ids(
            &columns[idx],
            &plan.top_field,
            &plan.ancestor_ids,
            merged_atomic_field,
        )?;
    }

    // Child values resolve independently, but a struct cell has one shared
    // validity, selected from the newest overlay contributing any descendant.
    // The splices above mask each rebuilt level's non-nullable children, which
    // may over-null rows the base considered valid; this resolves the final
    // per-row validity from the overlays' own struct validity.
    let schema = Arc::new(arrow_schema::Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    apply_struct_validities(schema.as_ref(), &mut columns, struct_validities)?;
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &arrow_array::RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}

/// Fetch one overlay's values at the given `offsets_in_overlay` (sorted, unique):
/// the corresponding entries of its value column, as the top-level column pruned to
/// `projection`. Returns `offsets_in_overlay.len()` rows in the same order; empty
/// input reads nothing and returns an empty column. With `spawn_decode` the values
/// are decoded on a spawned task rather than by the task that polls this future.
async fn fetch_overlay_values(
    reader: &dyn GenericFileReader,
    projection: Arc<Schema>,
    offsets_in_overlay: &[u32],
    spawn_decode: bool,
) -> Result<ArrayRef> {
    if offsets_in_overlay.is_empty() {
        return Ok(arrow_array::new_empty_array(
            &projection.fields[0].data_type(),
        ));
    }
    let mut tasks = reader
        .take_all_tasks(
            offsets_in_overlay,
            offsets_in_overlay.len() as u32,
            projection,
            None,
        )
        .await?;
    let mut chunks: Vec<ArrayRef> = Vec::new();
    while let Some(task) = tasks.next().await {
        let batch = if spawn_decode {
            lance_core::utils::tokio::spawn(task.task)
                .await
                .map_err(|err| Error::wrapped(err.into()))??
        } else {
            task.task.await?
        };
        chunks.push(batch.column(0).clone());
    }
    let chunk_refs: Vec<&dyn arrow_array::Array> = chunks.iter().map(|a| a.as_ref()).collect();
    Ok(arrow_select::concat::concat(&chunk_refs)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, StringArray, UInt32Array};
    use std::sync::Arc;

    fn i32_array(values: impl IntoIterator<Item = Option<i32>>) -> ArrayRef {
        Arc::new(Int32Array::from_iter(values))
    }

    fn bitmap(offsets: impl IntoIterator<Item = u32>) -> RoaringBitmap {
        RoaringBitmap::from_iter(offsets)
    }

    /// Physical offsets for a contiguous range `[start, start + len)`.
    fn offsets(start: u32, len: usize) -> Vec<u32> {
        (start..start + len as u32).collect()
    }

    /// Drive the production flow purely in memory: route against the coverage
    /// bitmaps, then fetch just the requested `offset_in_overlay` entries from each
    /// overlay's *full* value column (exactly what the value-pushdown `take` does on
    /// disk), then assemble. `overlays_newest_first` holds each overlay's
    /// `(coverage, full value column indexed by offset_in_overlay)`.
    fn resolve(
        base: &ArrayRef,
        offsets: &[u32],
        overlays_newest_first: &[(RoaringBitmap, ArrayRef)],
    ) -> ArrayRef {
        let coverages: Vec<&RoaringBitmap> = overlays_newest_first.iter().map(|(c, _)| c).collect();
        let routing = route_overlays(offsets, &coverages);
        let fetched: Vec<ArrayRef> = overlays_newest_first
            .iter()
            .zip(&routing.offsets_in_overlay)
            .map(|((_, full), offsets_in_overlay)| {
                let indices = UInt32Array::from(offsets_in_overlay.clone());
                arrow_select::take::take(full.as_ref(), &indices, None).unwrap()
            })
            .collect();
        assemble_overlay_column(base, &routing, &fetched).unwrap()
    }

    fn assert_i32_eq(actual: &ArrayRef, expected: impl IntoIterator<Item = Option<i32>>) {
        let actual = actual.as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(actual, &Int32Array::from_iter(expected));
    }

    #[test]
    fn test_no_overlays_returns_base() {
        let base = i32_array([Some(1), Some(2), Some(3)]);
        let resolved = resolve(&base, &offsets(0, 3), &[]);
        assert_i32_eq(&resolved, [Some(1), Some(2), Some(3)]);
    }

    #[test]
    fn test_single_overlay_value_offset() {
        // Base ages [30, 25, 40, 22]; overlay sets offset_in_frag 1 -> 26, whose
        // value sits at offset_in_overlay 0.
        let base = i32_array([Some(30), Some(25), Some(40), Some(22)]);
        let overlay = (bitmap([1]), i32_array([Some(26)]));
        let resolved = resolve(&base, &offsets(0, 4), &[overlay]);
        assert_i32_eq(&resolved, [Some(30), Some(26), Some(40), Some(22)]);
    }

    #[test]
    fn test_value_offsets_multiple_cells() {
        // Coverage {0, 2, 3} -> values at offset_in_overlay 0, 1, 2.
        let base = i32_array([Some(10), Some(11), Some(12), Some(13)]);
        let overlay = (
            bitmap([0, 2, 3]),
            i32_array([Some(100), Some(120), Some(130)]),
        );
        let resolved = resolve(&base, &offsets(0, 4), &[overlay]);
        assert_i32_eq(&resolved, [Some(100), Some(11), Some(120), Some(130)]);
    }

    #[test]
    fn test_newest_overlay_wins() {
        // Two overlays both cover offset_in_frag 1; the newest (first in the slice)
        // wins.
        let base = i32_array([Some(0), Some(1), Some(2)]);
        let newest = (bitmap([1]), i32_array([Some(999)]));
        let older = (bitmap([1, 2]), i32_array([Some(111), Some(222)]));
        let resolved = resolve(&base, &offsets(0, 3), &[newest, older]);
        // offset 1 -> newest (999); offset 2 -> only older covers it (222).
        assert_i32_eq(&resolved, [Some(0), Some(999), Some(222)]);
    }

    #[test]
    fn test_null_override_vs_fall_through() {
        // A covered offset with a NULL value overrides the cell to NULL; an
        // absent offset falls through to the base.
        let base = i32_array([Some(1), Some(2), Some(3)]);
        let overlay = (bitmap([0]), i32_array([None]));
        let resolved = resolve(&base, &offsets(0, 3), &[overlay]);
        assert_i32_eq(&resolved, [None, Some(2), Some(3)]);
    }

    #[test]
    fn test_physical_start_offset() {
        // The batch covers physical rows [10, 13); the overlay covers offset 11.
        let base = i32_array([Some(0), Some(0), Some(0)]);
        let overlay = (bitmap([11]), i32_array([Some(7)]));
        let resolved = resolve(&base, &offsets(10, 3), &[overlay]);
        assert_i32_eq(&resolved, [Some(0), Some(7), Some(0)]);
    }

    #[test]
    fn test_string_column_merge() {
        let base: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        let overlay = (
            bitmap([0, 2]),
            Arc::new(StringArray::from(vec!["A", "C"])) as ArrayRef,
        );
        let resolved = resolve(&base, &offsets(0, 3), &[overlay]);
        let expected: ArrayRef = Arc::new(StringArray::from(vec!["A", "b", "C"]));
        assert_eq!(&resolved, &expected);
    }

    #[test]
    fn test_non_contiguous_offsets() {
        // `take` supplies arbitrary, non-contiguous offsets_in_frag. The base rows
        // correspond to offsets 5, 1, 8 (in that order); the overlay covers offsets
        // {1, 8}, whose values sit at offset_in_overlay 0, 1.
        let base = i32_array([Some(50), Some(10), Some(80)]);
        let overlay = (bitmap([1, 8]), i32_array([Some(11), Some(88)]));
        let resolved = resolve(&base, &[5, 1, 8], &[overlay]);
        // offset 5 uncovered -> base 50; offset 1 -> offset_in_overlay 0 (11);
        // offset 8 -> offset_in_overlay 1 (88).
        assert_i32_eq(&resolved, [Some(50), Some(11), Some(88)]);
    }

    #[test]
    fn test_routing_dedups_repeated_offsets() {
        // A `take` may request the same offset twice; both rows must route to the
        // same overlay value, and that value is fetched only once.
        let coverage = bitmap([2, 5]);
        let routing = route_overlays(&[5, 2, 5], &[&coverage]);
        // offset_in_frag 5 is offset_in_overlay 1, offset_in_frag 2 is
        // offset_in_overlay 0: distinct values {0, 1}, sorted.
        assert_eq!(routing.offsets_in_overlay, vec![vec![0, 1]]);
        let full = i32_array([Some(20), Some(50)]); // values at offset_in_overlay 0, 1
        let fetched = vec![
            arrow_select::take::take(
                full.as_ref(),
                &UInt32Array::from(routing.offsets_in_overlay[0].clone()),
                None,
            )
            .unwrap(),
        ];
        let base = i32_array([Some(0), Some(0), Some(0)]);
        let resolved = assemble_overlay_column(&base, &routing, &fetched).unwrap();
        assert_i32_eq(&resolved, [Some(50), Some(20), Some(50)]);
    }

    #[test]
    fn test_assemble_value_count_mismatch_errors() {
        let coverage = bitmap([0, 1]);
        let routing = route_overlays(&[0, 1], &[&coverage]);
        let base = i32_array([Some(1), Some(2)]);
        // One value supplied for two requested offsets is a caller bug.
        let fetched = vec![i32_array([Some(9)])];
        assert!(assemble_overlay_column(&base, &routing, &fetched).is_err());
    }

    #[rstest::rstest]
    #[case::low(0)]
    #[case::container_boundary(65_520)]
    #[case::fragment_end(u32::MAX - 128)]
    fn test_contiguous_fast_path_matches_general(#[case] origin: u32) {
        // The contiguous fast path must produce byte-for-byte identical routing to
        // the general offset-major path for any contiguous batch. Fuzz a range of
        // fragment starts, lengths, overlay counts, and coverage densities —
        // including bits outside the batch range — and compare both paths.
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for _ in 0..500 {
            let frag_start = origin + next() % 64;
            let len = (next() % 49) as usize;
            let num_overlays = (next() % 5) as usize;
            let coverages: Vec<RoaringBitmap> = (0..num_overlays)
                .map(|_| {
                    let density = next() % 101;
                    let mut b = RoaringBitmap::new();
                    for off in frag_start.saturating_sub(3)..frag_start + len as u32 + 3 {
                        if next() % 100 < density {
                            b.insert(off);
                        }
                    }
                    b
                })
                .collect();
            let refs: Vec<&RoaringBitmap> = coverages.iter().collect();
            let contiguous_offsets: Vec<u32> = (frag_start..frag_start + len as u32).collect();

            let fast = route_contiguous(frag_start, len, &refs);
            let general = route_arbitrary(&contiguous_offsets, &refs);
            assert_eq!(fast.indices, general.indices, "indices differ");
            assert_eq!(
                fast.offsets_in_overlay, general.offsets_in_overlay,
                "offsets_in_overlay differ"
            );
            assert_eq!(fast.any_overlay, general.any_overlay, "any_overlay differs");
        }
    }

    #[rstest::rstest]
    #[case::dense_container(8192)]
    #[case::container_boundary(65_520)]
    #[case::last_container(u32::MAX - 8192)]
    fn test_contiguous_routing_with_dense_and_sparse_coverage(
        #[case] origin: u32,
        #[values(false, true)] optimize_runs: bool,
    ) {
        let lower = origin - 4096;
        let upper = origin + 4096;
        let mut coverages = vec![
            (lower..upper).step_by(97).collect::<RoaringBitmap>(),
            (lower + 11..upper - 13).collect(),
            (lower..upper).collect(),
        ];
        if optimize_runs {
            for coverage in &mut coverages {
                coverage.optimize();
            }
        }
        let refs = coverages.iter().collect::<Vec<_>>();
        // Empty, clipped and whole-container selections exercise borrowed iterator
        // boundaries; the independent offset-major path checks rank and precedence.
        for range in [origin..origin, origin..origin + 129, lower..upper] {
            let offsets = range.clone().collect::<Vec<_>>();
            let fast = route_contiguous(range.start, offsets.len(), &refs);
            let general = route_arbitrary(&offsets, &refs);
            assert_eq!(fast.indices, general.indices);
            assert_eq!(fast.offsets_in_overlay, general.offsets_in_overlay);
            assert_eq!(fast.any_overlay, general.any_overlay);
        }
    }

    /// `outer { middle { a, b } }` for exercising the descend/splice helpers.
    fn nested_struct() -> (Schema, ArrayRef) {
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
        let mid = Fields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        let outer_fields =
            Fields::from(vec![ArrowField::new("middle", DataType::Struct(mid), true)]);
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "outer",
            DataType::Struct(outer_fields),
            true,
        )]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.set_field_id(None);
        let middle = StructArray::from(vec![
            (
                Arc::new(ArrowField::new("a", DataType::Int32, true)),
                i32_array([Some(1), Some(2), Some(3)]),
            ),
            (
                Arc::new(ArrowField::new("b", DataType::Int32, true)),
                i32_array([Some(10), Some(20), Some(30)]),
            ),
        ]);
        let outer: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(ArrowField::new("middle", middle.data_type().clone(), true)),
            Arc::new(middle) as ArrayRef,
        )]));
        (schema, outer)
    }

    #[test]
    fn test_descend_and_splice_roundtrip() {
        let (schema, outer_arr) = nested_struct();
        let outer_field = &schema.fields[0];
        let middle_id = outer_field.children[0].id;
        let a_id = outer_field.children[0].children[0].id;
        let path = [middle_id, a_id];

        // Descend to the deep leaf `outer.middle.a`.
        let a = descend_by_ids(&outer_arr, outer_field, &path).unwrap();
        assert_i32_eq(&a, [Some(1), Some(2), Some(3)]);

        // Splice a replacement in; only `a` changes, `b` is preserved.
        let spliced = splice_by_ids(
            &outer_arr,
            outer_field,
            &path,
            i32_array([Some(7), Some(8), Some(9)]),
        )
        .unwrap();
        let middle = spliced
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap()
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap()
            .clone();
        assert_i32_eq(&middle.column(0).clone(), [Some(7), Some(8), Some(9)]);
        assert_i32_eq(&middle.column(1).clone(), [Some(10), Some(20), Some(30)]);
    }

    #[test]
    fn test_splice_preserves_struct_nulls() {
        use arrow_buffer::NullBuffer;
        let (schema, base) = nested_struct();
        let outer_field = &schema.fields[0];
        // Rebuild `outer` with a null at row 1 (a null struct value).
        let base = base.as_any().downcast_ref::<StructArray>().unwrap();
        let (fields, children, _) = base.clone().into_parts();
        let outer_arr: ArrayRef = Arc::new(
            StructArray::try_new(
                fields,
                children,
                Some(NullBuffer::from(vec![true, false, true])),
            )
            .unwrap(),
        );
        let path = [
            outer_field.children[0].id,
            outer_field.children[0].children[0].id,
        ];
        let spliced = splice_by_ids(
            &outer_arr,
            outer_field,
            &path,
            i32_array([Some(7), Some(8), Some(9)]),
        )
        .unwrap();
        let spliced = spliced.as_any().downcast_ref::<StructArray>().unwrap();
        // The outer struct's null buffer survives the splice.
        assert!(!spliced.is_null(0));
        assert!(spliced.is_null(1));
        assert!(!spliced.is_null(2));
    }
}
