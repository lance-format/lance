// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical-address staging capture and touched-fragment lineage resolution for
//! V2 stable-row-ID [`super::UpdateBuilder`] executions.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, mpsc};

use arrow_array::{Array, RecordBatch, UInt64Array};
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_table::format::{RowDatasetVersionRun, RowDatasetVersionSequence};
use lance_table::rowids::segment::{SegmentCursor, U64Segment};
use lance_table::rowids::{RowIdSequence, write_row_ids};
use roaring::{RoaringBitmap, RoaringTreemap};

use crate::Dataset;
use crate::dataset::rowids::{RowVersionKind, load_row_id_sequence, load_row_version_sequence};

/// Minimum contiguous `Range` slice length emitted directly into a
/// [`RowIdSequence`] without buffering into `pending`.
const DIRECT_RANGE_MIN_LEN: usize = 8 * 1024;

/// Maximum buffered row IDs flushed at once through `flush_pending_row_ids`,
/// matching Lance's default 8,192-row batch size so moderate-density chunks
/// keep hole spans within `u16` offsets.
const PENDING_ROW_ID_FLUSH_LEN: usize = 8 * 1024;

/// Minimum contiguous run length that flushes `pending` on an order reversal
/// so out-of-order multi-row ranges stay compact `Range` segments instead of
/// turning `pending` into an unsorted `Array`.
const OUT_OF_ORDER_FLUSH_MIN_RUN_LEN: usize = 8;

/// Gap threshold (in missing row IDs) used to split a sorted `pending` flush
/// into proximity pieces when comparing exact wire encodings. Splitting at
/// gaps > 128 avoids forcing a compact gapped cluster and a distant contiguous
/// run into one huge bitmap or hundreds of small `Range` segments.
const PIECE_SPLIT_GAP: u64 = 128;

/// A contiguous inclusive run of physical row offsets within one fragment,
/// preserved in exact stream emission order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FragmentOffsetRun {
    pub(super) fragment_id: u32,
    pub(super) start: u32,
    pub(super) end_inclusive: u32,
}

impl FragmentOffsetRun {
    fn len(self) -> u64 {
        u64::from(self.end_inclusive) - u64::from(self.start) + 1
    }
}

/// Physical row addresses captured from the matched update scan in exact
/// written-row order.
#[derive(Debug, Default)]
pub(super) struct CapturedRowAddrs {
    runs: Vec<FragmentOffsetRun>,
    row_count: u64,
}

impl CapturedRowAddrs {
    pub(super) fn capture(&mut self, addrs: &[u64]) {
        for &raw in addrs {
            let addr = RowAddress::from(raw);
            let fragment_id = addr.fragment_id();
            let offset = addr.row_offset();
            if let Some(last) = self.runs.last_mut()
                && last.fragment_id == fragment_id
                && last.end_inclusive.checked_add(1) == Some(offset)
            {
                last.end_inclusive = offset;
            } else {
                self.runs.push(FragmentOffsetRun {
                    fragment_id,
                    start: offset,
                    end_inclusive: offset,
                });
            }
        }
        self.row_count += addrs.len() as u64;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    pub(super) fn row_count(&self) -> u64 {
        self.row_count
    }

    /// Build the deletion set and the sorted distinct touched fragment IDs.
    ///
    /// Accepts runs in any order (sorted, reversed, or interleaved across
    /// fragments).
    pub(super) fn to_treemap_and_fragment_ids(&self) -> (RoaringTreemap, Vec<u64>) {
        let mut by_fragment: BTreeMap<u32, RoaringBitmap> = BTreeMap::new();
        for run in &self.runs {
            by_fragment
                .entry(run.fragment_id)
                .or_default()
                .insert_range(run.start..=run.end_inclusive);
        }
        let touched_fragment_ids = by_fragment
            .keys()
            .map(|&fragment_id| u64::from(fragment_id))
            .collect();
        let treemap = RoaringTreemap::from_bitmaps(by_fragment);
        (treemap, touched_fragment_ids)
    }
}

/// Validate the three-way invariant between captured physical addresses,
/// distinct deletion targets, and newly written rows, returning the deletion
/// treemap and sorted distinct touched fragment IDs.
pub(super) fn resolve_captured_row_addrs(
    captured_addrs: &CapturedRowAddrs,
    num_updated_rows: u64,
) -> Result<(RoaringTreemap, Vec<u64>)> {
    if captured_addrs.is_empty() && num_updated_rows == 0 {
        return Ok((RoaringTreemap::new(), Vec::new()));
    }
    let (row_addrs, touched_fragment_ids) = captured_addrs.to_treemap_and_fragment_ids();
    if captured_addrs.row_count() != row_addrs.len() || row_addrs.len() != num_updated_rows {
        return Err(Error::internal(format!(
            "Update row count mismatch: captured {} row addresses ({} distinct) \
             but wrote {} updated rows",
            captured_addrs.row_count(),
            row_addrs.len(),
            num_updated_rows
        )));
    }
    Ok((row_addrs, touched_fragment_ids))
}

fn extract_row_addrs(
    captured: &mut CapturedRowAddrs,
    batch: RecordBatch,
    row_addr_idx: usize,
    data_projection: Option<&[usize]>,
) -> Result<RecordBatch> {
    let column = batch.column(row_addr_idx);
    let array = column
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            Error::internal(format!(
                "Update scan '{ROW_ADDR}' column had unexpected type {}",
                column.data_type()
            ))
        })?;
    if array.null_count() > 0 {
        return Err(Error::internal(format!(
            "Update scan '{ROW_ADDR}' column contained {} null values",
            array.null_count()
        )));
    }
    captured.capture(array.values());
    match data_projection {
        Some(indices) => Ok(batch.project(indices)?),
        None => Ok(batch),
    }
}

/// Capture physical `_rowaddr` values from `target` in exact emission order.
///
/// When `keep_row_addr` is `false`, `_rowaddr` is removed from each yielded
/// batch; when `true` (e.g. for `BlobV2BatchRewritePlan`), `_rowaddr` remains
/// in the output stream.
pub(super) fn make_rowaddr_capture_stream(
    mut target: SendableRecordBatchStream,
    keep_row_addr: bool,
) -> Result<(SendableRecordBatchStream, mpsc::Receiver<CapturedRowAddrs>)> {
    let schema = target.schema();
    let (row_addr_idx, _) = schema.column_with_name(ROW_ADDR).ok_or_else(|| {
        Error::internal(format!(
            "Update scan stream is missing required '{ROW_ADDR}' column"
        ))
    })?;

    let (output_schema, data_cols) = if keep_row_addr {
        (schema, None)
    } else {
        let cols = (0..schema.fields.len())
            .filter(|&idx| idx != row_addr_idx)
            .collect::<Vec<_>>();
        let projected = Arc::new(schema.project(&cols)?);
        (projected, Some(cols))
    };

    let mut captured = CapturedRowAddrs::default();
    let (tx, rx) = mpsc::channel();

    let stream = futures::stream::poll_fn(move |cx| match target.poll_next_unpin(cx) {
        std::task::Poll::Ready(Some(Ok(batch))) => {
            let res = extract_row_addrs(&mut captured, batch, row_addr_idx, data_cols.as_deref());
            std::task::Poll::Ready(Some(res))
        }
        std::task::Poll::Ready(Some(Err(err))) => std::task::Poll::Ready(Some(Err(err))),
        std::task::Poll::Ready(None) => {
            let out = std::mem::take(&mut captured);
            let _ = tx.send(out);
            std::task::Poll::Ready(None)
        }
        std::task::Poll::Pending => std::task::Poll::Pending,
    });

    Ok((
        Box::pin(RecordBatchStreamAdapter::new(output_schema, stream)),
        rx,
    ))
}

#[derive(Debug)]
pub(super) struct LoadedFragmentLineage {
    pub(super) row_ids: Arc<RowIdSequence>,
    pub(super) created_at: Option<Arc<RowDatasetVersionSequence>>,
}

/// Load row IDs (and optional created-at versions) only for the fragments
/// actually matched by the update scan, using the existing metadata-cached
/// loaders so concurrent cold loads coalesce and cache keys stay unchanged.
pub(super) async fn load_touched_fragment_lineage(
    dataset: &Dataset,
    touched_fragment_ids: &[u64],
    include_created_at: bool,
) -> Result<HashMap<u32, LoadedFragmentLineage>> {
    let mut fragments = Vec::with_capacity(touched_fragment_ids.len());
    for &fragment_id in touched_fragment_ids {
        let fragment = dataset
            .manifest
            .find_present_fragment(fragment_id)
            .ok_or_else(|| {
                Error::internal(format!(
                    "Update scan matched fragment {fragment_id}, which is absent from dataset version {}",
                    dataset.manifest.version
                ))
            })?;
        let fragment_id_u32 = u32::try_from(fragment_id).map_err(|_| {
            Error::internal(format!(
                "Matched fragment id {fragment_id} does not fit in u32"
            ))
        })?;
        fragments.push((fragment_id_u32, fragment));
    }

    let io_parallelism = dataset.table_state.object_store.io_parallelism();
    // A `for` loop rather than `.map(...)`: a closure returning an async block
    // that borrows `&Fragment` trips the higher-ranked lifetime check on the
    // outer `Send` future.
    let mut loads = Vec::with_capacity(fragments.len());
    for (fragment_id, fragment) in fragments {
        loads.push(async move {
            let (row_ids, created_at) = if include_created_at {
                tokio::try_join!(
                    load_row_id_sequence(dataset, fragment),
                    load_row_version_sequence(dataset, fragment, RowVersionKind::CreatedAt),
                )?
            } else {
                (load_row_id_sequence(dataset, fragment).await?, None)
            };
            Ok::<_, Error>((
                fragment_id,
                LoadedFragmentLineage {
                    row_ids,
                    created_at,
                },
            ))
        });
    }
    let loaded: HashMap<u32, LoadedFragmentLineage> = futures::stream::iter(loads)
        .buffer_unordered(io_parallelism)
        .try_collect()
        .await?;

    Ok(loaded)
}

/// Prefix-indexed view of one fragment's [`RowIdSequence`] supporting O(log S)
/// arbitrary-order seeks and cached per-segment cursors for forward runs.
struct IndexedRowIdSequence<'a> {
    segments: Vec<(&'a U64Segment, usize, SegmentCursor<'a>)>,
    starts: Vec<usize>,
    total_len: usize,
}

impl<'a> IndexedRowIdSequence<'a> {
    fn new(sequence: &'a RowIdSequence) -> Self {
        let mut segments = Vec::new();
        let mut starts = Vec::new();
        let mut offset = 0usize;
        for segment in sequence.segments() {
            let len = segment.len();
            if len == 0 {
                continue;
            }
            starts.push(offset);
            segments.push((segment, len, segment.cursor()));
            offset += len;
        }
        Self {
            segments,
            starts,
            total_len: offset,
        }
    }

    fn gather_run(
        &mut self,
        fragment_id: u32,
        run: FragmentOffsetRun,
        out: &mut RowIdSequence,
        pending: &mut Vec<u64>,
        pending_is_sorted: &mut bool,
        seen_row_ids: &mut RoaringTreemap,
    ) -> Result<()> {
        let start = run.start as usize;
        let end_exclusive = (run.end_inclusive as usize).checked_add(1).ok_or_else(|| {
            Error::internal(format!(
                "Row offset {} overflows usize in fragment {fragment_id}",
                run.end_inclusive
            ))
        })?;
        if end_exclusive > self.total_len {
            return Err(Error::internal(format!(
                "Captured row offset range {}..={} exceeds row ID sequence length {} in fragment {fragment_id}",
                run.start, run.end_inclusive, self.total_len
            )));
        }

        let mut seg_idx = self.starts.partition_point(|&s| s <= start) - 1;
        let mut pos = start;
        while pos < end_exclusive {
            let seg_start = self.starts[seg_idx];
            let (segment, seg_len, cursor) = &mut self.segments[seg_idx];
            let local_start = pos - seg_start;
            let take = (end_exclusive - pos).min(*seg_len - local_start);
            let local_end = local_start + take;

            if let U64Segment::Range(range) = *segment {
                let r_start = range.start + local_start as u64;
                let r_end = r_start + take as u64;
                if seen_row_ids.insert_range(r_start..r_end) != take as u64 {
                    return Err(Error::internal(format!(
                        "Duplicate live stable row ID in range {r_start}..{r_end} while staging update (fragment {fragment_id})"
                    )));
                }
                if take >= DIRECT_RANGE_MIN_LEN {
                    flush_pending_row_ids(out, pending, pending_is_sorted);
                    out.extend(RowIdSequence::from(r_start..r_end));
                } else {
                    if let Some(&prev) = pending.last() {
                        if !*pending_is_sorted {
                            if take >= OUT_OF_ORDER_FLUSH_MIN_RUN_LEN {
                                flush_pending_row_ids(out, pending, pending_is_sorted);
                            }
                        } else if r_start <= prev {
                            if pending.len() >= OUT_OF_ORDER_FLUSH_MIN_RUN_LEN
                                || take >= OUT_OF_ORDER_FLUSH_MIN_RUN_LEN
                            {
                                flush_pending_row_ids(out, pending, pending_is_sorted);
                            } else {
                                *pending_is_sorted = false;
                            }
                        }
                    }
                    pending.extend(r_start..r_end);
                    if pending.len() >= PENDING_ROW_ID_FLUSH_LEN {
                        flush_pending_row_ids(out, pending, pending_is_sorted);
                    }
                }
            } else {
                for local_idx in local_start..local_end {
                    let row_id = cursor.get(local_idx).ok_or_else(|| {
                        Error::internal(format!(
                            "Row ID missing at physical offset {} in fragment {fragment_id}",
                            seg_start + local_idx
                        ))
                    })?;
                    if !seen_row_ids.insert(row_id) {
                        return Err(Error::internal(format!(
                            "Duplicate live stable row ID {row_id} encountered while staging update (fragment {fragment_id})"
                        )));
                    }
                    if let Some(&prev) = pending.last()
                        && *pending_is_sorted
                        && row_id <= prev
                    {
                        if pending.len() >= OUT_OF_ORDER_FLUSH_MIN_RUN_LEN {
                            flush_pending_row_ids(out, pending, pending_is_sorted);
                        } else {
                            *pending_is_sorted = false;
                        }
                    }
                    pending.push(row_id);
                    if pending.len() >= PENDING_ROW_ID_FLUSH_LEN {
                        flush_pending_row_ids(out, pending, pending_is_sorted);
                    }
                }
            }

            pos += take;
            seg_idx += 1;
        }
        Ok(())
    }
}

/// Encode a sorted slice (with `*slice.last() < u64::MAX`) as whichever exact
/// wire encoding is smaller: a single `U64Segment::from_slice` segment or one
/// `U64Segment::Range` per maximal contiguous run.
fn encode_sorted_piece(slice: &[u64]) -> RowIdSequence {
    let single_seq = RowIdSequence::from(slice);
    if matches!(
        single_seq.segments(),
        [U64Segment::Range(_)] | [U64Segment::Array(_)]
    ) {
        return single_seq;
    }

    let num_runs = slice.windows(2).filter(|w| w[1] != w[0] + 1).count() + 1;
    // Quick lower-bound filter: a `Range` costs ~14-16 bytes on the wire,
    // while a `SortedArray` / bitmap costs <= 8 bytes per row ID.
    if num_runs * 12 < slice.len() * 8 {
        let mut runs_seq = RowIdSequence::new();
        let mut run_start = slice[0];
        let mut prev = run_start;
        for &id in &slice[1..] {
            if id != prev + 1 {
                runs_seq.extend(RowIdSequence::from(run_start..(prev + 1)));
                run_start = id;
            }
            prev = id;
        }
        runs_seq.extend(RowIdSequence::from(run_start..(prev + 1)));
        if write_row_ids(&runs_seq).len() < write_row_ids(&single_seq).len() {
            return runs_seq;
        }
    }

    single_seq
}

/// Flush buffered row IDs into `out` using whichever exact wire encoding is
/// smallest among:
/// 1. a single `U64Segment::from_slice` segment (`RangeWithHoles` /
///    `RangeWithBitmap` / `SortedArray`),
/// 2. one `U64Segment::Range` per maximal contiguous run, and
/// 3. splitting at gaps > `PIECE_SPLIT_GAP` and encoding each piece with the
///    smaller of (1) and (2).
///
/// This guarantees optimal inline wire size across uniform closely spaced runs
/// (64-of-65), medium-stride runs (128-of-256), wide-gap runs (4,096-of-16,384),
/// mixed gapped + distant contiguous runs, and sparse isolated rows (1-of-10,000).
fn flush_pending_row_ids(
    out: &mut RowIdSequence,
    pending: &mut Vec<u64>,
    pending_is_sorted: &mut bool,
) {
    if pending.is_empty() {
        *pending_is_sorted = true;
        return;
    }

    let single_seq = RowIdSequence::from(pending.as_slice());
    let can_optimize_sorted = !matches!(
        single_seq.segments(),
        [U64Segment::Range(_)] | [U64Segment::Array(_)]
    ) && pending.last().is_some_and(|&last| last < u64::MAX);

    if !can_optimize_sorted {
        out.extend(single_seq);
        pending.clear();
        *pending_is_sorted = true;
        return;
    }

    let mut best = encode_sorted_piece(pending.as_slice());
    let best_len = write_row_ids(&best).len();

    // Candidate 3: split at gaps > PIECE_SPLIT_GAP when pieces average >= 8 rows.
    let num_pieces = pending
        .windows(2)
        .filter(|w| w[1] - w[0] - 1 > PIECE_SPLIT_GAP)
        .count()
        + 1;
    if num_pieces > 1 && num_pieces * 8 <= pending.len() {
        let mut split_seq = RowIdSequence::new();
        let mut start = 0usize;
        for idx in 1..pending.len() {
            if pending[idx] - pending[idx - 1] - 1 > PIECE_SPLIT_GAP {
                split_seq.extend(encode_sorted_piece(&pending[start..idx]));
                start = idx;
            }
        }
        split_seq.extend(encode_sorted_piece(&pending[start..]));
        if write_row_ids(&split_seq).len() < best_len {
            best = split_seq;
        }
    }

    out.extend(best);
    pending.clear();
    *pending_is_sorted = true;
}

/// Prefix-indexed view of one fragment's [`RowDatasetVersionSequence`]
/// supporting O(log R) seeks in any order and direct RLE run emission.
struct IndexedVersionSequence {
    runs: Vec<(usize, u64)>,
    starts: Vec<usize>,
    total_len: usize,
}

impl IndexedVersionSequence {
    fn new(sequence: &RowDatasetVersionSequence) -> Self {
        let mut runs = Vec::new();
        let mut starts = Vec::new();
        let mut offset = 0usize;
        for run in &sequence.runs {
            let len = run.len();
            if len == 0 {
                continue;
            }
            starts.push(offset);
            runs.push((len, run.version()));
            offset += len;
        }
        Self {
            runs,
            starts,
            total_len: offset,
        }
    }

    fn gather_run(
        &self,
        fragment_id: u32,
        run: FragmentOffsetRun,
        out: &mut RowDatasetVersionSequence,
        out_offset: &mut u64,
    ) -> Result<()> {
        let start = run.start as usize;
        let end_exclusive = (run.end_inclusive as usize).checked_add(1).ok_or_else(|| {
            Error::internal(format!(
                "Row offset {} overflows usize in fragment {fragment_id}",
                run.end_inclusive
            ))
        })?;
        if end_exclusive > self.total_len {
            return Err(Error::internal(format!(
                "Captured row offset range {}..={} exceeds created-at version sequence length {} in fragment {fragment_id}",
                run.start, run.end_inclusive, self.total_len
            )));
        }

        let mut run_idx = self.starts.partition_point(|&s| s <= start) - 1;
        let mut pos = start;
        while pos < end_exclusive {
            let run_start = self.starts[run_idx];
            let (run_len, version) = self.runs[run_idx];
            let local_start = pos - run_start;
            let take = (end_exclusive - pos).min(run_len - local_start);
            push_coalesced_version(out, out_offset, take as u64, version);
            pos += take;
            run_idx += 1;
        }
        Ok(())
    }
}

fn push_coalesced_version(
    sequence: &mut RowDatasetVersionSequence,
    out_offset: &mut u64,
    rows: u64,
    version: u64,
) {
    if rows == 0 {
        return;
    }
    let start = *out_offset;
    let end = start + rows;
    *out_offset = end;
    if let Some(RowDatasetVersionRun {
        span: U64Segment::Range(span),
        version: last_version,
    }) = sequence.runs.last_mut()
        && *last_version == version
        && span.end == start
    {
        span.end = end;
        return;
    }
    sequence.runs.push(RowDatasetVersionRun {
        span: U64Segment::Range(start..end),
        version,
    });
}

/// Materialize carried row IDs (and optional created-at versions) in exact
/// captured write order from the per-fragment loaded lineage.
pub(super) fn gather_carried_lineage(
    captured: &CapturedRowAddrs,
    loaded: &HashMap<u32, LoadedFragmentLineage>,
    include_created_at: bool,
) -> Result<(RowIdSequence, Option<RowDatasetVersionSequence>)> {
    let mut row_id_views: HashMap<u32, IndexedRowIdSequence<'_>> =
        HashMap::with_capacity(loaded.len());
    let mut created_at_views: HashMap<u32, Option<IndexedVersionSequence>> = if include_created_at {
        HashMap::with_capacity(loaded.len())
    } else {
        HashMap::new()
    };

    for (&fragment_id, lineage) in loaded {
        row_id_views.insert(fragment_id, IndexedRowIdSequence::new(&lineage.row_ids));
        if include_created_at {
            created_at_views.insert(
                fragment_id,
                lineage
                    .created_at
                    .as_deref()
                    .map(IndexedVersionSequence::new),
            );
        }
    }

    let mut row_ids = RowIdSequence::new();
    let mut pending_row_ids = Vec::new();
    let mut pending_is_sorted = true;
    let mut seen_row_ids = RoaringTreemap::new();
    let mut created_at = include_created_at.then(RowDatasetVersionSequence::new);
    let mut created_at_offset = 0u64;

    for &run in &captured.runs {
        let row_id_view = row_id_views.get_mut(&run.fragment_id).ok_or_else(|| {
            Error::internal(format!(
                "Missing loaded row ID sequence for matched fragment {}",
                run.fragment_id
            ))
        })?;
        row_id_view.gather_run(
            run.fragment_id,
            run,
            &mut row_ids,
            &mut pending_row_ids,
            &mut pending_is_sorted,
            &mut seen_row_ids,
        )?;

        if let Some(created_at_seq) = created_at.as_mut() {
            let version_view = created_at_views.get(&run.fragment_id).ok_or_else(|| {
                Error::internal(format!(
                    "Missing loaded created-at metadata for matched fragment {}",
                    run.fragment_id
                ))
            })?;
            match version_view {
                Some(indexed) => {
                    indexed.gather_run(
                        run.fragment_id,
                        run,
                        created_at_seq,
                        &mut created_at_offset,
                    )?;
                }
                // Fragments without explicit created-at metadata default every
                // row to version 1, matching `apply_row_id_and_deletes`.
                None => {
                    push_coalesced_version(created_at_seq, &mut created_at_offset, run.len(), 1);
                }
            }
        }
    }

    flush_pending_row_ids(&mut row_ids, &mut pending_row_ids, &mut pending_is_sorted);
    Ok((row_ids, created_at))
}

#[cfg(test)]
#[path = "staging_tests.rs"]
mod staging_tests;
