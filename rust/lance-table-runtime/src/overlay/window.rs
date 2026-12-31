// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read the overlay values of several consecutive batches of a scan at once.
//!
//! A scan pulls its batches one at a time, so reading each batch's overlay
//! values on its own costs one read per batch and overlay. Here the rows of a
//! read are split into windows that grow from one batch to
//! [`MAX_WINDOW_BATCHES`], each fetching its winning cells of every overlay in
//! one read when the first of its batches is polled. Each batch still routes
//! its own rows and takes its cells as a slice of its windows' values, so it
//! assembles exactly what the per-batch read would.
//!
//! Routing a window costs work per range of the read and overlay, so only a
//! read whose ranges average [`MIN_WINDOW_ROWS_PER_RANGE`] rows is read per
//! window. A read of short ranges, such as the rows a filter rechecks, keeps the
//! per-batch reads, whose routing costs work per row instead.
//!
//! A window holds at most [`window_bytes`] of decoded values, or one batch's,
//! and is freed when the last batch using it has merged. The batches of a read
//! in flight hold their own values plus those of at most two windows: with `N`
//! overlays read, at most `2 * min(max(8 MiB, N * 1 MiB), io_buffer / 4)` more,
//! unless a single batch's values are larger. For values of variable width the
//! sizes are estimated from each overlay's file size.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef};
use arrow_schema::DataType;
use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use lance_core::error::CloneableError;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use super::{LoadedAtomicField, OverlayReadSelection, fetch_overlay_values};
use crate::fragment::GenericFileReader;
use crate::read_budget::UNMEASURED_DECODED_PER_RAW;

/// The batches of the largest window. The first window is one batch, so a read
/// that stops after it reads what a per-batch read does; each next one doubles.
const MAX_WINDOW_BATCHES: usize = 64;
/// The decoded values a window may hold, whatever the number of overlays.
const MIN_WINDOW_BYTES: u64 = 8 << 20;
/// The decoded values a window may hold per overlay it reads, so that each
/// overlay's read stays near this size however many overlays a fragment has.
const WINDOW_BYTES_PER_OVERLAY: u64 = 1 << 20;
/// Decoded bytes assumed per cell of a variable-width overlay of unknown size.
const UNKNOWN_CELL_BYTES: u64 = 1024;
/// The rows a read's ranges must average for its overlay values to be read per
/// window: a scan has one range per fragment, and 1% of rows deleted at random
/// leaves ranges of about 100 rows, while a filter's recheck of overlaid rows
/// reads ranges of a few rows.
const MIN_WINDOW_ROWS_PER_RANGE: usize = 64;

/// The decoded values a window may hold when it reads `overlays` overlays,
/// at most a quarter of an I/O buffer of `io_buffer_bytes` (0: unbounded).
fn window_bytes(overlays: usize, io_buffer_bytes: u64) -> u64 {
    let bytes = MIN_WINDOW_BYTES.max(WINDOW_BYTES_PER_OVERLAY.saturating_mul(overlays as u64));
    if io_buffer_bytes == 0 {
        bytes
    } else {
        bytes.min(io_buffer_bytes / 4)
    }
}

/// Bytes per value of a type whose values all have the same size.
fn fixed_width(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Null => Some(0),
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(width) => Some(*width as u64),
        DataType::FixedSizeList(child, len) => Some(*len as u64 * fixed_width(child.data_type())?),
        DataType::Struct(children) => children
            .iter()
            .map(|child| fixed_width(child.data_type()))
            .sum(),
        other => other.primitive_width().map(|width| width as u64),
    }
}

/// Whether arrays of this type can share buffers with the array they were
/// copied from: a batch built from such a window slice would keep the whole
/// window alive.
fn shares_buffers(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View
        | DataType::BinaryView
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Dictionary(_, _) => true,
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _) => shares_buffers(child.data_type()),
        DataType::Struct(children) => children
            .iter()
            .any(|child| shares_buffers(child.data_type())),
        _ => false,
    }
}

struct WindowedOverlay {
    /// The overlay's reader with byte back-pressure bypassed: a window's reads
    /// are bounded by its cap, and must not wait for buffer bytes that batches
    /// of the same window, not yet polled, hold for their base pages.
    reader: Arc<dyn GenericFileReader>,
    cell_bytes: u64,
}

struct WindowedField {
    /// Index of the field's plan in the read's plans.
    plan: usize,
    /// One per overlay of the plan, newest first.
    overlays: Vec<WindowedOverlay>,
}

/// One overlay's winning cells in a window: their ascending offsets in the
/// overlay, and the fetched top-level column with one row per offset.
struct WindowCells {
    offsets_in_overlay: Vec<u32>,
    values: ArrayRef,
}

/// The values a window fetched, per windowed field, per overlay newest first.
struct WindowValues {
    fields: Vec<Vec<WindowCells>>,
}

type SharedWindow =
    Shared<BoxFuture<'static, std::result::Result<Arc<WindowValues>, CloneableError>>>;

/// The overlay fields of one fragment read whose values are read per window.
pub struct OverlayWindows {
    selection: Arc<OverlayReadSelection>,
    plans: Arc<Vec<LoadedAtomicField>>,
    fields: Vec<WindowedField>,
    /// Per plan, its index in `fields` if it is read per window.
    field_of_plan: Vec<Option<usize>>,
    max_bytes: u64,
}

impl OverlayWindows {
    /// Windows for a read of ascending rows in ranges of at least
    /// [`MIN_WINDOW_ROWS_PER_RANGE`] rows on average, or `None` when no field
    /// can be read per window: a `take`, a read of short ranges, overlays whose
    /// readers cannot bypass back-pressure, or values that would share their
    /// window's buffers.
    pub(crate) fn try_new(
        selection: Arc<OverlayReadSelection>,
        plans: Arc<Vec<LoadedAtomicField>>,
    ) -> Option<Self> {
        if !selection.is_ascending()
            || selection.num_rows()
                < selection
                    .num_ranges()
                    .saturating_mul(MIN_WINDOW_ROWS_PER_RANGE)
        {
            return None;
        }
        let mut fields = Vec::new();
        let mut field_of_plan = vec![None; plans.len()];
        let mut io_buffer_bytes = 0_u64;
        for (index, plan) in plans.iter().enumerate() {
            let data_type = plan.fetch_projection.fields[0].data_type();
            if shares_buffers(&data_type) {
                continue;
            }
            let width = fixed_width(&data_type);
            let overlays = plan
                .overlays_newest_first
                .iter()
                .map(|overlay| {
                    let (reader, buffer) = overlay.reader.with_bypass_backpressure()?;
                    if buffer > 0 {
                        io_buffer_bytes = if io_buffer_bytes == 0 {
                            buffer
                        } else {
                            io_buffer_bytes.min(buffer)
                        };
                    }
                    let cell_bytes = width.unwrap_or_else(|| {
                        match (overlay.file_size, overlay.coverage.len()) {
                            (Some(size), cells) if cells > 0 => {
                                (size.get() as f64 / cells as f64 * UNMEASURED_DECODED_PER_RAW)
                                    as u64
                            }
                            _ => UNKNOWN_CELL_BYTES,
                        }
                    });
                    Some(WindowedOverlay {
                        reader: Arc::from(reader),
                        cell_bytes,
                    })
                })
                .collect::<Option<Vec<_>>>();
            if let Some(overlays) = overlays {
                field_of_plan[index] = Some(fields.len());
                fields.push(WindowedField {
                    plan: index,
                    overlays,
                });
            }
        }
        if fields.is_empty() {
            return None;
        }
        let overlays = fields.iter().map(|field| field.overlays.len()).sum();
        Some(Self {
            selection,
            plans,
            fields,
            field_of_plan,
            max_bytes: window_bytes(overlays, io_buffer_bytes),
        })
    }

    /// Decoded bytes of every overlay cell of the windowed fields among the
    /// selected rows `rows`, counting cells a newer overlay shadows.
    fn bytes(&self, rows: Range<usize>) -> u64 {
        let ranges = self.selection.frag_ranges(rows);
        self.fields
            .iter()
            .flat_map(|field| {
                self.plans[field.plan]
                    .overlays_newest_first
                    .iter()
                    .zip(&field.overlays)
            })
            .map(|(overlay, windowed)| {
                let cells: u64 = ranges
                    .iter()
                    .map(|range| overlay.coverage.range_cardinality(range.clone()))
                    .sum();
                cells.saturating_mul(windowed.cell_bytes)
            })
            .fold(0, u64::saturating_add)
    }

    /// The fetch of selected rows `rows`, started when first polled.
    fn fetch(self: &Arc<Self>, rows: Range<usize>) -> SharedWindow {
        let windows = self.clone();
        async move {
            windows
                .read(rows)
                .await
                .map(Arc::new)
                .map_err(CloneableError::new)
        }
        .boxed()
        .shared()
    }

    async fn read(&self, rows: Range<usize>) -> Result<WindowValues> {
        let ranges = self.selection.frag_ranges(rows);
        let fields = futures::future::try_join_all(self.fields.iter().map(|field| {
            let plan = &self.plans[field.plan];
            let coverages = plan
                .overlays_newest_first
                .iter()
                .map(|overlay| overlay.coverage.as_ref())
                .collect::<Vec<_>>();
            let winners = route_window(&ranges, &coverages);
            futures::future::try_join_all(field.overlays.iter().zip(winners).map(
                |(overlay, offsets_in_overlay)| async move {
                    let values = fetch_overlay_values(
                        overlay.reader.as_ref(),
                        plan.fetch_projection.clone(),
                        &offsets_in_overlay,
                    )
                    .await?;
                    Ok::<_, Error>(WindowCells {
                        offsets_in_overlay,
                        values,
                    })
                },
            ))
        }))
        .await?;
        Ok(WindowValues { fields })
    }
}

/// Per overlay (newest first), the ascending offsets in the overlay of the
/// cells that win among `ranges` (ascending and disjoint): those no newer
/// overlay covers. A batch's routing asks for a contiguous run of these.
fn route_window(ranges: &[Range<u32>], coverages_newest_first: &[&RoaringBitmap]) -> Vec<Vec<u32>> {
    let mut claimed = RoaringBitmap::new();
    let mut winners = Vec::with_capacity(coverages_newest_first.len());
    for (k, coverage) in coverages_newest_first.iter().enumerate() {
        let mut offsets = Vec::new();
        for range in ranges {
            let first_offset_in_overlay = range
                .start
                .checked_sub(1)
                .map_or(0, |before| coverage.rank(before) as u32);
            for (nth, offset_in_frag) in coverage.range(range.clone()).enumerate() {
                if !claimed.contains(offset_in_frag) {
                    offsets.push(first_offset_in_overlay + nth as u32);
                }
            }
            if k + 1 < coverages_newest_first.len() {
                claimed.extend(coverage.range(range.clone()));
            }
        }
        winners.push(offsets);
    }
    winners
}

/// Splits a read's rows into windows as its batches are created, in order.
pub struct WindowPlanner {
    windows: Arc<OverlayWindows>,
    /// Rows of the read's largest batch so far: no window is capped below it.
    batch_rows: usize,
    /// Rows of the next window before its byte cap.
    next_rows: usize,
    next_start: usize,
    /// Windows whose rows extend past the batches created so far, with their
    /// end. The planner keeps them so that a later batch shares their fetch.
    open: VecDeque<(usize, SharedWindow)>,
}

impl WindowPlanner {
    pub(crate) fn new(windows: OverlayWindows) -> Self {
        Self {
            windows: Arc::new(windows),
            batch_rows: 0,
            next_rows: 0,
            next_start: 0,
            open: VecDeque::new(),
        }
    }

    /// The windows covering the selected rows `rows` of the next batch, which
    /// must start where the previous batch ended.
    pub(crate) fn batch(&mut self, rows: Range<usize>) -> BatchWindows {
        let mut covering = Vec::new();
        if !rows.is_empty() {
            // Batches sized by bytes can start small and grow: a window covers at
            // least the batch that opens it.
            self.batch_rows = self.batch_rows.max(rows.len());
            self.next_rows = self.next_rows.max(rows.len());
            while self.next_start < rows.end {
                let start = self.next_start;
                let remaining = self.windows.selection.num_rows() - start;
                let mut len = self.next_rows.min(remaining);
                while len > self.batch_rows
                    && self.windows.bytes(start..start + len) > self.windows.max_bytes
                {
                    len = (len / 2).max(self.batch_rows);
                }
                self.open
                    .push_back((start + len, self.windows.fetch(start..start + len)));
                self.next_start = start + len;
                self.next_rows = (self.next_rows * 2).min(self.batch_rows * MAX_WINDOW_BATCHES);
            }
            covering = self.open.iter().map(|(_, window)| window.clone()).collect();
            while self.open.front().is_some_and(|(end, _)| *end <= rows.end) {
                self.open.pop_front();
            }
        }
        BatchWindows {
            windows: self.windows.clone(),
            covering,
        }
    }
}

/// The windows one batch takes its overlay values from, in row order.
pub struct BatchWindows {
    windows: Arc<OverlayWindows>,
    covering: Vec<SharedWindow>,
}

impl BatchWindows {
    pub(super) fn serves(&self, plan: usize) -> bool {
        self.windows.field_of_plan[plan].is_some()
    }

    /// Per overlay of `plan` (newest first), the values at `offsets_in_overlay`,
    /// sliced from this batch's windows.
    pub(super) async fn values(
        &self,
        plan: usize,
        offsets_in_overlay: &[Vec<u32>],
    ) -> Result<Vec<ArrayRef>> {
        let field = self.windows.field_of_plan[plan].ok_or_else(|| {
            Error::internal(format!("overlay field {plan} is not read per window"))
        })?;
        let windows = futures::future::try_join_all(self.covering.iter().cloned())
            .await
            .map_err(CloneableError::into_inner)?;
        let data_type = self.windows.plans[plan].fetch_projection.fields[0].data_type();
        offsets_in_overlay
            .iter()
            .enumerate()
            .map(|(k, offsets)| {
                slice_window_values(
                    windows.iter().map(|window| &window.fields[field][k]),
                    offsets,
                    &data_type,
                )
            })
            .collect()
    }
}

/// The values at `offsets` (ascending), each a winning cell of one of
/// `windows` (in row order).
fn slice_window_values<'a>(
    windows: impl Iterator<Item = &'a WindowCells>,
    offsets: &[u32],
    data_type: &DataType,
) -> Result<ArrayRef> {
    let mut pieces = Vec::new();
    let mut rest = offsets;
    for window in windows {
        let (Some(&first), Some(&last)) = (rest.first(), window.offsets_in_overlay.last()) else {
            continue;
        };
        let len = rest.partition_point(|offset| *offset <= last);
        if len == 0 {
            continue;
        }
        let begin = window
            .offsets_in_overlay
            .partition_point(|offset| *offset < first);
        if window.offsets_in_overlay.get(begin..begin + len) != Some(&rest[..len]) {
            return Err(Error::internal(format!(
                "overlay cells {:?} are not a run of their window's cells",
                &rest[..len]
            )));
        }
        pieces.push(window.values.slice(begin, len));
        rest = &rest[len..];
    }
    if !rest.is_empty() {
        return Err(Error::internal(format!(
            "{} overlay cells are outside their batch's windows",
            rest.len()
        )));
    }
    match pieces.as_slice() {
        [] => Ok(arrow_array::new_empty_array(data_type)),
        [piece] => Ok(piece.clone()),
        pieces => {
            let pieces = pieces
                .iter()
                .map(|piece| piece.as_ref())
                .collect::<Vec<&dyn Array>>();
            Ok(arrow_select::concat::concat(&pieces)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Int32Array, UInt32Array};
    use arrow_schema::{DataType, Field, Fields};
    use lance_io::ReadBatchParams;
    use rstest::rstest;

    use super::*;
    use crate::overlay::{OverlayBatchSelection, route_overlays};

    #[rstest]
    #[case::no_overlays(0, 0, 8 << 20)]
    #[case::few_overlays(4, 0, 8 << 20)]
    #[case::many_overlays(64, 0, 64 << 20)]
    #[case::large_buffer(64, 2 << 30, 64 << 20)]
    #[case::buffer_bound(64, 64 << 20, 16 << 20)]
    #[case::small_buffer(1, 1 << 20, 256 << 10)]
    fn window_bytes_grow_with_overlays_up_to_a_quarter_of_the_buffer(
        #[case] overlays: usize,
        #[case] io_buffer_bytes: u64,
        #[case] expected: u64,
    ) {
        assert_eq!(window_bytes(overlays, io_buffer_bytes), expected);
    }

    #[test]
    fn values_that_share_buffers_are_read_per_batch() {
        let item = |data_type| Arc::new(Field::new("item", data_type, true));
        let embedding = DataType::FixedSizeList(item(DataType::Float32), 384);
        assert_eq!(fixed_width(&embedding), Some(1_536));
        let pair = DataType::Struct(Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Float64, true),
        ]));
        assert_eq!(fixed_width(&pair), Some(12));
        assert_eq!(fixed_width(&DataType::Utf8), None);

        for shared in [
            DataType::Utf8View,
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DataType::List(item(DataType::BinaryView)),
            DataType::Struct(Fields::from(vec![Field::new(
                "s",
                DataType::Utf8View,
                true,
            )])),
        ] {
            assert!(shares_buffers(&shared), "{shared}");
        }
        for copied in [
            DataType::Utf8,
            DataType::List(item(DataType::Utf8)),
            embedding,
            pair,
        ] {
            assert!(!shares_buffers(&copied), "{copied}");
        }
    }

    fn offsets(selection: OverlayBatchSelection) -> Vec<u32> {
        match selection {
            OverlayBatchSelection::Range(range) => range.collect(),
            OverlayBatchSelection::Indices(indices) => indices.values().to_vec(),
        }
    }

    /// The cells of a window, with each value equal to its offset in the overlay.
    fn window(
        selection: &OverlayReadSelection,
        rows: Range<usize>,
        coverages: &[&RoaringBitmap],
    ) -> Vec<WindowCells> {
        route_window(&selection.frag_ranges(rows), coverages)
            .into_iter()
            .map(|offsets_in_overlay| WindowCells {
                values: Arc::new(UInt32Array::from(offsets_in_overlay.clone())),
                offsets_in_overlay,
            })
            .collect()
    }

    /// Each batch routed on its own asks for a run of its windows' winning
    /// cells, including a batch that spans two windows.
    #[rstest]
    #[case::range(ReadBatchParams::Range(0..500))]
    #[case::ranges(ReadBatchParams::Ranges(vec![3..40, 40..41, 97..300, 450..500].into()))]
    fn batches_slice_the_winning_cells_of_their_windows(
        #[case] params: ReadBatchParams,
        #[values(1, 7, 64)] batch_rows: usize,
    ) {
        let coverages = (0..4_u32)
            .map(|k| {
                (0..500_u32)
                    .filter(|row| (row.wrapping_mul(2_654_435_761) >> (k + 3)) % (k + 2) == 0)
                    .collect::<RoaringBitmap>()
            })
            .collect::<Vec<_>>();
        let coverages = coverages.iter().collect::<Vec<_>>();
        let selection = OverlayReadSelection::new(&params, 500).unwrap();
        assert!(selection.is_ascending());
        let num_rows = selection.num_rows();
        // Windows split off the batch boundaries, so some batch spans both.
        let split = num_rows / 3 + 1;
        let windows = [
            window(&selection, 0..split, &coverages),
            window(&selection, split..num_rows, &coverages),
        ];
        let all = window(&selection, 0..num_rows, &coverages);

        let mut batch_winners = vec![Vec::new(); coverages.len()];
        for start in (0..num_rows).step_by(batch_rows) {
            let len = batch_rows.min(num_rows - start);
            let batch_offsets = offsets(selection.batch(start, len).unwrap());
            let frag_offsets = selection
                .frag_ranges(start..start + len)
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            assert_eq!(frag_offsets, batch_offsets);
            let routing = route_overlays(&batch_offsets, &coverages);
            for (k, offsets_in_overlay) in routing.offsets_in_overlay.iter().enumerate() {
                let values = slice_window_values(
                    windows.iter().map(|window| &window[k]),
                    offsets_in_overlay,
                    &DataType::UInt32,
                )
                .unwrap();
                assert_eq!(
                    values
                        .as_any()
                        .downcast_ref::<UInt32Array>()
                        .unwrap()
                        .values(),
                    offsets_in_overlay.as_slice()
                );
                batch_winners[k].extend_from_slice(offsets_in_overlay);
            }
        }
        for (k, cells) in all.iter().enumerate() {
            assert_eq!(batch_winners[k], cells.offsets_in_overlay);
        }
    }

    #[test]
    fn a_window_covers_at_least_the_batch_that_opens_it() {
        let selection =
            OverlayReadSelection::new(&ReadBatchParams::Range(0..100_000), 100_000).unwrap();
        let mut planner = WindowPlanner::new(OverlayWindows {
            selection: Arc::new(selection),
            plans: Arc::new(Vec::new()),
            fields: Vec::new(),
            field_of_plan: Vec::new(),
            max_bytes: 0,
        });
        let mut start = 0;
        for len in [16, 8_192, 8_192, 8_192, 100] {
            let batch = planner.batch(start..start + len);
            assert!(
                batch.covering.len() <= 2,
                "batch {start}..{} spans {} windows",
                start + len,
                batch.covering.len()
            );
            start += len;
        }
    }

    #[test]
    fn cells_outside_their_windows_are_an_error() {
        let cells = WindowCells {
            offsets_in_overlay: vec![2, 4, 6],
            values: Arc::new(Int32Array::from(vec![20, 40, 60])),
        };
        let sliced = slice_window_values([&cells].into_iter(), &[4, 6], &DataType::Int32).unwrap();
        assert_eq!(
            sliced
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values(),
            &[40, 60]
        );
        for offsets in [&[3, 4][..], &[6, 7][..]] {
            let err =
                slice_window_values([&cells].into_iter(), offsets, &DataType::Int32).unwrap_err();
            assert!(matches!(err, Error::Internal { .. }), "{err}");
        }
    }
}
