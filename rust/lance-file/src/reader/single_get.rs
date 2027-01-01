// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Internal single-GET contiguous range reader for exact page-aligned Lance
//! structural files (zero disk format changes, zero new public API).

use std::ops::Range;
use std::sync::Arc;

use arrow_schema::DataType;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, PageEncoding, PageInfo};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_encoding::{EncodingsIo, SubmittedIoRequest};

/// Default maximum gap bytes tolerated when coalescing a partition's aligned
/// single-page column buffers into one Range GET.
pub(super) const SINGLE_GET_MAX_WASTE_BYTES: u64 = 64 * 1024;

/// Hard upper bound on a single-GET span so skewed partitions still stream in chunks.
pub(super) const SINGLE_GET_HARD_MAX_SPAN_BYTES: u64 = 16 * 1024 * 1024;

const MAX_LAYOUT_PARTITIONS: usize = 65_536;
const MAX_LAYOUT_BUFFERS_PER_PARTITION: usize = 64;
const MAX_LAYOUT_BUFFERS: usize = 1 << 20;

/// Compute the maximum span a single-GET may cover for the current reader
/// options and scheduler capabilities.
pub(super) fn max_span_bytes(
    supports_whole_page_reads: bool,
    read_chunk_size: u64,
    max_iop_size: Option<u64>,
) -> u64 {
    let default_max_iop = *lance_io::storage::DEFAULT_MAX_IOP_SIZE;
    if supports_whole_page_reads {
        // Whole-page backends raise effective read chunks to at least
        // max_iop_size, so the backend I/O limit (bounded by the single-GET
        // hard span cap) is the only limiting factor here.
        max_iop_size
            .unwrap_or(default_max_iop)
            .min(SINGLE_GET_HARD_MAX_SPAN_BYTES)
    } else {
        default_max_iop
            .min(read_chunk_size)
            .min(SINGLE_GET_HARD_MAX_SPAN_BYTES)
    }
}

/// Enabled by default; set `LANCE_FILE_SINGLE_GET_RANGE=0` to disable.
pub(super) fn single_get_range_enabled() -> bool {
    single_get_range_enabled_value(std::env::var("LANCE_FILE_SINGLE_GET_RANGE").ok().as_deref())
}

pub(super) fn single_get_range_enabled_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => !matches!(
            value.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        None => true,
    }
}

/// Returns true only when every projected top-level field maps 1:1 to a single
/// physical column whose page row counts are in top-level row units (flat
/// non-nested non-blob types or single-level `FixedSizeList` of a flat
/// non-nested child). Nested types such as `Struct`, `List`, `Map`, `Union`,
/// `FixedSizeList<Struct, N>`, and blob fields return `false` and fall back to
/// the normal reader.
pub(super) fn is_supported_single_get_schema(
    projected_schema: &Schema,
    column_indices: &[u32],
) -> bool {
    if projected_schema.fields.is_empty() || projected_schema.fields.len() != column_indices.len() {
        return false;
    }
    projected_schema.fields.iter().all(|field| {
        if field.is_blob() {
            return false;
        }
        let dt = field.data_type();
        if !dt.is_nested() {
            true
        } else if let DataType::FixedSizeList(inner, _) = dt {
            !inner.data_type().is_nested()
        } else {
            false
        }
    })
}

/// Returns true if a page's encoding is eligible for exact single-GET range
/// reads: v2.1/v2.2 structural `MiniBlockLayout`, `FullZipLayout`, and
/// `ConstantLayout` (including inline constant and all-null pages), plus v2.3
/// `Planar` pages. Rejects `Legacy`, `BlobLayout`, and structural pages missing
/// a layout.
pub(super) fn page_is_single_get_eligible(page: &PageInfo) -> bool {
    match &page.encoding {
        PageEncoding::Structural(layout) => matches!(
            layout.layout,
            Some(Layout::MiniBlockLayout(_) | Layout::FullZipLayout(_) | Layout::ConstantLayout(_))
        ),
        PageEncoding::Planar(_) => true,
        PageEncoding::Legacy(_) => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SingleGetSpan {
    /// Every matched page in the projection has zero on-disk buffer bytes
    /// (for example, inline `ConstantLayout` or all-null pages), so reading the
    /// partition requires 0 storage GETs without issuing a single-GET request.
    ZeroIo,
    /// Non-empty on-disk buffers coalesce into one contiguous byte span within
    /// `max_span_bytes` and `max_waste_bytes`.
    Range(Range<u64>),
    /// Span exceeds `max_span_bytes`, non-buffer gap waste exceeds
    /// `max_waste_bytes`, or range bounds are invalid.
    Ineligible,
}

/// Classifies non-empty `(start, end)` buffer intervals against `max_span_bytes`
/// and `max_waste_bytes`.
pub(super) fn classify_buffers_span(
    ranges: &mut [(u64, u64)],
    max_span_bytes: u64,
    max_waste_bytes: u64,
) -> SingleGetSpan {
    if ranges.is_empty() {
        return SingleGetSpan::ZeroIo;
    }
    if max_span_bytes == 0 {
        return SingleGetSpan::Ineligible;
    }

    ranges.sort_unstable();
    let min_start = ranges[0].0;
    let mut max_end = ranges[0].1;
    let mut unique_useful_bytes = 0u64;
    let mut cur_start = ranges[0].0;
    let mut cur_end = ranges[0].1;
    if cur_end < cur_start {
        return SingleGetSpan::Ineligible;
    }
    for &(start, end) in ranges.iter().skip(1) {
        if end < start {
            return SingleGetSpan::Ineligible;
        }
        if end > max_end {
            max_end = end;
        }
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            unique_useful_bytes += cur_end - cur_start;
            cur_start = start;
            cur_end = end;
        }
    }
    unique_useful_bytes += cur_end - cur_start;

    let Some(span) = max_end.checked_sub(min_start) else {
        return SingleGetSpan::Ineligible;
    };
    if span == 0 || span > max_span_bytes {
        return SingleGetSpan::Ineligible;
    }
    let Some(waste) = span.checked_sub(unique_useful_bytes) else {
        return SingleGetSpan::Ineligible;
    };
    if waste > max_waste_bytes {
        return SingleGetSpan::Ineligible;
    }
    SingleGetSpan::Range(min_start..max_end)
}

/// Partition-level single-GET coalescing and small-column physical fragmentation
/// summary returned by [`crate::reader::FileReader::single_get_partition_layout_stats`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleGetPartitionLayoutStats {
    /// Non-empty partitions examined across the file.
    pub nonempty_partitions: usize,
    /// Non-empty partitions where the full projection and every requested
    /// sub-projection satisfy single-GET coalescing (or require zero I/O).
    pub coalesceable_partitions: usize,
    /// Non-empty partitions that have at least one non-zero-byte on-disk
    /// buffer in `run_columns`.
    pub small_disk_partitions: usize,
    /// Discontiguous on-disk byte runs across `run_columns` separated by gaps
    /// strictly greater than `run_gap`.
    pub small_column_runs: usize,
}

/// Evaluates partition-level single-GET eligibility and `run_columns` physical
/// fragmentation over file metadata using the exact same page eligibility,
/// Pass-1 exact-single-page rule, and interval span classification as
/// [`SingleGetIndex`].
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_partition_layout(
    schema: &Schema,
    column_infos: &[Arc<ColumnInfo>],
    file_num_rows: u64,
    file_size: u64,
    partition_offsets: &[usize],
    partition_lengths: &[u32],
    sub_projections: &[&[usize]],
    run_columns: &[usize],
    run_gap: u64,
    max_span_bytes: u64,
    max_waste_bytes: u64,
) -> Option<SingleGetPartitionLayoutStats> {
    let num_cols = column_infos.len();
    if partition_offsets.len() != partition_lengths.len()
        || partition_lengths.len() > MAX_LAYOUT_PARTITIONS
        || num_cols == 0
        || max_span_bytes == 0
    {
        return None;
    }

    let all_col_indices: Vec<u32> = (0..num_cols)
        .map(|i| u32::try_from(i).ok())
        .collect::<Option<_>>()?;
    if !is_supported_single_get_schema(schema, &all_col_indices) {
        return None;
    }
    if column_infos.iter().enumerate().any(|(i, c)| {
        c.index as usize != i || c.buffer_offsets_and_sizes.iter().any(|&(_, size)| size > 0)
    }) {
        return None;
    }

    let mut is_run_col = vec![false; num_cols];
    for &col_id in run_columns {
        *is_run_col.get_mut(col_id)? = true;
    }

    let mut sub_proj_masks = Vec::with_capacity(sub_projections.len());
    for sub_proj in sub_projections {
        if sub_proj.is_empty() {
            return None;
        }
        let mut mask = vec![false; num_cols];
        for &col_id in *sub_proj {
            *mask.get_mut(col_id)? = true;
        }
        sub_proj_masks.push(mask);
    }

    let mut cursors = vec![0usize; num_cols];
    let mut buffers: Vec<(u64, u64, usize)> = Vec::with_capacity(MAX_LAYOUT_BUFFERS_PER_PARTITION);
    let mut span_buf: Vec<(u64, u64)> = Vec::with_capacity(MAX_LAYOUT_BUFFERS_PER_PARTITION);
    let mut remaining = MAX_LAYOUT_BUFFERS;
    let mut next_row = 0usize;
    let mut file_end = 0u64;
    let mut small_end: Option<u64> = None;
    let mut small_column_runs = 0usize;
    let mut small_disk_partitions = 0usize;
    let mut nonempty_partitions = 0usize;
    let mut coalesceable_partitions = 0usize;
    let mut col_exact_page = vec![false; num_cols];

    for (&offset, &length) in partition_offsets.iter().zip(partition_lengths) {
        let end = offset.checked_add(length as usize)?;
        if offset != next_row || end as u64 > file_num_rows {
            return None;
        }
        next_row = end;
        if length == 0 {
            continue;
        }
        nonempty_partitions += 1;
        buffers.clear();
        col_exact_page.fill(false);

        for (id, info) in column_infos.iter().enumerate() {
            let mut left = u64::from(length);
            let mut col_pages = 0usize;
            while left != 0 {
                let page = info.page_infos.get(cursors[id])?;
                if page.num_rows == 0 || page.num_rows > left || !page_is_single_get_eligible(page)
                {
                    return None;
                }
                let raw_bufs = page.buffer_offsets_and_sizes.len();
                if raw_bufs > remaining {
                    return None;
                }
                left -= page.num_rows;
                col_pages += 1;
                cursors[id] += 1;
                remaining -= raw_bufs;

                for &(start, bytes) in page.buffer_offsets_and_sizes.iter() {
                    if bytes == 0 {
                        continue;
                    }
                    if buffers.len() >= MAX_LAYOUT_BUFFERS_PER_PARTITION {
                        return None;
                    }
                    let buf_end = start.checked_add(bytes)?;
                    if buf_end > file_size {
                        return None;
                    }
                    buffers.push((start, buf_end, id));
                }
            }
            if col_pages == 1 {
                col_exact_page[id] = true;
            }
        }

        buffers.sort_unstable_by_key(|&(start, end, _)| (start, end));
        let mut part_has_small_disk = false;
        for &(start, end, col_id) in &buffers {
            if start < file_end {
                return None;
            }
            file_end = end;
            if is_run_col[col_id] {
                part_has_small_disk = true;
                if small_end.is_none_or(|last| start - last > run_gap) {
                    small_column_runs += 1;
                }
                small_end = Some(end);
            }
        }
        if part_has_small_disk {
            small_disk_partitions += 1;
        }

        let whole_has_exact = col_exact_page.iter().any(|&exact| exact);
        let mut part_coalesceable = whole_has_exact && {
            span_buf.clear();
            span_buf.extend(buffers.iter().map(|&(s, e, _)| (s, e)));
            !matches!(
                classify_buffers_span(&mut span_buf, max_span_bytes, max_waste_bytes),
                SingleGetSpan::Ineligible
            )
        };

        if part_coalesceable {
            for mask in &sub_proj_masks {
                let sub_has_exact = mask
                    .iter()
                    .enumerate()
                    .any(|(col_id, &in_proj)| in_proj && col_exact_page[col_id]);
                if !sub_has_exact {
                    part_coalesceable = false;
                    break;
                }
                span_buf.clear();
                span_buf.extend(
                    buffers
                        .iter()
                        .filter(|&&(_, _, col_id)| mask[col_id])
                        .map(|&(s, e, _)| (s, e)),
                );
                if matches!(
                    classify_buffers_span(&mut span_buf, max_span_bytes, max_waste_bytes),
                    SingleGetSpan::Ineligible
                ) {
                    part_coalesceable = false;
                    break;
                }
            }
        }

        if part_coalesceable {
            coalesceable_partitions += 1;
        }
    }

    if next_row as u64 != file_num_rows
        || !column_infos
            .iter()
            .zip(cursors)
            .all(|(c, n)| c.page_infos.len() == n)
    {
        return None;
    }

    Some(SingleGetPartitionLayoutStats {
        nonempty_partitions,
        coalesceable_partitions,
        small_disk_partitions,
        small_column_runs,
    })
}

#[derive(Debug)]
struct IndexedColumnPages {
    /// Sorted start row of each page in this column.
    page_starts: Vec<u64>,
    /// End row (`start + num_rows`) of each page.
    page_ends: Vec<u64>,
    /// Buffer `(offset, size)` pairs for each page.
    page_buffers: Vec<Arc<[(u64, u64)]>>,
}

/// Precomputed per-`CachedProjectionPlan` index enabling `O(cols * log(pages))`
/// page lookup + `O(B log B)` buffer-range sorting for exact single-page range
/// reads. Built once when a projection plan is created and reused across all
/// reads against that plan.
#[derive(Debug)]
pub(super) struct SingleGetIndex {
    file_num_rows: u64,
    columns: Vec<IndexedColumnPages>,
}

impl SingleGetIndex {
    /// Validates eligibility once per projection plan and builds sorted page
    /// offsets for each projected column. Returns `None` if the projection or
    /// any projected column is ineligible (nested schema, column-wide buffers,
    /// `BlobLayout` pages, or `sum(page.num_rows) != file_num_rows`).
    pub(super) fn try_build(
        projected_schema: &Schema,
        column_infos: &[Arc<ColumnInfo>],
        column_indices: &[u32],
        file_num_rows: u64,
    ) -> Option<Self> {
        if file_num_rows == 0 || !is_supported_single_get_schema(projected_schema, column_indices) {
            return None;
        }

        let mut columns = Vec::with_capacity(column_indices.len());
        for &col_idx in column_indices {
            let col = column_infos.get(col_idx as usize)?;
            if col
                .buffer_offsets_and_sizes
                .iter()
                .any(|&(_, size)| size > 0)
            {
                return None;
            }

            let num_pages = col.page_infos.len();
            let mut page_starts = Vec::with_capacity(num_pages);
            let mut page_ends = Vec::with_capacity(num_pages);
            let mut page_buffers = Vec::with_capacity(num_pages);

            let mut row = 0u64;
            for page in col.page_infos.iter() {
                if !page_is_single_get_eligible(page) {
                    return None;
                }
                let page_end = row.checked_add(page.num_rows)?;
                page_starts.push(row);
                page_ends.push(page_end);
                page_buffers.push(page.buffer_offsets_and_sizes.clone());
                row = page_end;
            }

            // Reject any column whose pages count multiplied child rows instead
            // of top-level file rows.
            if row != file_num_rows {
                return None;
            }

            columns.push(IndexedColumnPages {
                page_starts,
                page_ends,
                page_buffers,
            });
        }

        Some(Self {
            file_num_rows,
            columns,
        })
    }

    /// Plans a single contiguous byte span covering `row_range` if and only if:
    /// 1. Every projected column has one or more contiguous pages partitioning
    ///    `row_range.start..row_range.end` exactly (no straddling page boundaries),
    /// 2. **At least one** projected column matches `row_range` in a **single** page
    ///    (for example, `_rowid` in a colocated `IVF_SQ` / `IVF_FLAT` partition whose
    ///    wide vector column auto-flushed into multiple pages — or any general
    ///    structural file with that narrow/wide page shape; multi-partition scans
    ///    where every column spans multiple pages are rejected in Pass 1),
    /// 3. Total byte span is `<= max_span_bytes` (`8 MiB` under
    ///    `FileReaderOptions::default()`) and non-buffer gap waste is `<= max_waste_bytes`.
    ///
    /// Pass 1 runs one binary search per column (`O(cols * log(pages))`) and immediately
    /// rejects `RangeFull` / multi-partition spans without scanning pages. Pass 2 walks
    /// contiguous matched pages per column and exits early if the running physical span
    /// exceeds `max_span_bytes`.
    pub(super) fn plan_span(
        &self,
        row_range: Range<u64>,
        max_span_bytes: u64,
        max_waste_bytes: u64,
    ) -> Option<Range<u64>> {
        if row_range.start >= row_range.end
            || row_range.end > self.file_num_rows
            || max_span_bytes == 0
        {
            return None;
        }

        // Pass 1 (O(cols * log(pages))): verify every column starts cleanly at
        // `row_range.start` and at least one column covers `row_range` in 1 exact page.
        let mut start_indices: Vec<usize> = Vec::with_capacity(self.columns.len());
        let mut has_exact_single_page = false;
        for col in &self.columns {
            let page_idx = col.page_starts.binary_search(&row_range.start).ok()?;
            if col.page_ends[page_idx] > row_range.end {
                return None;
            }
            if col.page_ends[page_idx] == row_range.end {
                has_exact_single_page = true;
            }
            start_indices.push(page_idx);
        }
        if !has_exact_single_page {
            return None;
        }

        // Pass 2: collect all buffers from contiguous aligned pages covering `row_range`,
        // failing fast as soon as the running physical span exceeds `max_span_bytes`.
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(self.columns.len() * 2);
        let mut running_min_start = u64::MAX;
        let mut running_max_end = 0u64;
        for (col, start_idx) in self.columns.iter().zip(start_indices) {
            let mut page_idx = start_idx;
            let mut expected_start = row_range.start;
            loop {
                if page_idx >= col.page_starts.len() || col.page_starts[page_idx] != expected_start
                {
                    return None;
                }
                let page_end = col.page_ends[page_idx];
                if page_end <= expected_start || page_end > row_range.end {
                    return None;
                }
                for &(offset, size) in col.page_buffers[page_idx].iter() {
                    if size == 0 {
                        continue;
                    }
                    let end = offset.checked_add(size)?;
                    running_min_start = running_min_start.min(offset);
                    running_max_end = running_max_end.max(end);
                    if running_max_end.saturating_sub(running_min_start) > max_span_bytes {
                        return None;
                    }
                    ranges.push((offset, end));
                }
                expected_start = page_end;
                if expected_start == row_range.end {
                    break;
                }
                page_idx += 1;
            }
        }

        match classify_buffers_span(&mut ranges, max_span_bytes, max_waste_bytes) {
            SingleGetSpan::Range(span) => Some(span),
            SingleGetSpan::ZeroIo | SingleGetSpan::Ineligible => None,
        }
    }
}

/// In-memory zero-I/O `EncodingsIo` serving sub-ranges from a single already
/// fetched contiguous file slice `[base_offset, base_offset + data.len())`.
///
/// Sub-ranges strictly smaller than the fetched span are detached via
/// `Bytes::copy_from_slice` so small long-lived cached buffers (such as FullZip
/// repetition indexes stored in `LanceCache`) never pin the full multi-column
/// single-GET allocation.
#[derive(Debug)]
pub(super) struct SliceEncodingsIo {
    base_offset: u64,
    data: Bytes,
    stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
}

impl SliceEncodingsIo {
    pub(super) fn new(
        base_offset: u64,
        data: Bytes,
        stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
    ) -> Self {
        Self {
            base_offset,
            data,
            stats,
        }
    }

    fn slice_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let span_end = self
            .base_offset
            .checked_add(self.data.len() as u64)
            .ok_or_else(|| Error::internal("SliceEncodingsIo base_offset overflow".to_string()))?;
        let mut out = Vec::with_capacity(ranges.len());
        for range in ranges {
            if range.start > range.end {
                return Err(Error::invalid_input(format!(
                    "Invalid read range {}..{}: start is after end",
                    range.start, range.end
                )));
            }
            if range.start == range.end {
                out.push(Bytes::new());
                continue;
            }
            if range.start < self.base_offset || range.end > span_end {
                return Err(Error::internal(format!(
                    "SliceEncodingsIo range {:?} outside fetched span {}..{}",
                    range, self.base_offset, span_end
                )));
            }
            let rel_start = (range.start - self.base_offset) as usize;
            let rel_end = (range.end - self.base_offset) as usize;
            if rel_start == 0 && rel_end == self.data.len() {
                out.push(self.data.clone());
            } else {
                out.push(Bytes::copy_from_slice(&self.data[rel_start..rel_end]));
            }
        }
        Ok(out)
    }
}

impl EncodingsIo for SliceEncodingsIo {
    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        self.stats.clone()
    }

    fn submit_request_or_sync(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> SubmittedIoRequest {
        SubmittedIoRequest::Ready(self.slice_ranges(&ranges), None)
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        futures::future::ready(self.slice_ranges(&ranges)).boxed()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use arrow_array::{
        ArrayRef, FixedSizeListArray, Int32Array, RecordBatch, StringArray, StructArray,
        UInt64Array,
    };
    use arrow_schema::{Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStdDir;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_encoding::format::metadata::{MiniBlockLayout, PageLayout};
    use lance_encoding::format::pb;
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Path as ObjPath;
    use lance_io::storage::Storage;
    use lance_io::utils::CachedFileSize;

    use crate::reader::{FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection};
    use crate::version::ConcreteFileVersion;
    use crate::writer::FileWriterOptions;

    pub static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn make_flat_schema(num_cols: usize) -> Schema {
        let fields: Vec<ArrowField> = (0..num_cols)
            .map(|i| ArrowField::new(format!("c{i}"), DataType::UInt64, false))
            .collect();
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn make_page(num_rows: u64, buffers: &[(u64, u64)]) -> lance_encoding::decoder::PageInfo {
        lance_encoding::decoder::PageInfo {
            num_rows,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::MiniBlockLayout(MiniBlockLayout::default())),
            })),
            buffer_offsets_and_sizes: Arc::from(buffers.to_vec()),
            priority: 0,
        }
    }

    fn make_col(index: u32, pages: Vec<lance_encoding::decoder::PageInfo>) -> Arc<ColumnInfo> {
        Arc::new(ColumnInfo::new(
            index,
            Arc::from(pages),
            Vec::new(),
            pb::ColumnEncoding::default(),
        ))
    }

    struct DropTrackedBytes {
        inner: Bytes,
        dropped: Arc<AtomicBool>,
    }

    impl AsRef<[u8]> for DropTrackedBytes {
        fn as_ref(&self) -> &[u8] {
            self.inner.as_ref()
        }
    }

    impl Drop for DropTrackedBytes {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct TrackingEncodingsIo {
        inner: Arc<dyn EncodingsIo>,
        submissions: Arc<AtomicUsize>,
        dropped_flags: Arc<std::sync::Mutex<Vec<Arc<AtomicBool>>>>,
    }

    impl EncodingsIo for TrackingEncodingsIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            self.submissions.fetch_add(1, Ordering::SeqCst);
            let fut = self.inner.submit_request(ranges, priority);
            let dropped_flags = self.dropped_flags.clone();
            async move {
                let bufs = fut.await?;
                let mut wrapped = Vec::with_capacity(bufs.len());
                let mut flags = dropped_flags.lock().unwrap();
                for b in bufs {
                    let flag = Arc::new(AtomicBool::new(false));
                    flags.push(flag.clone());
                    wrapped.push(Bytes::from_owner(DropTrackedBytes {
                        inner: b,
                        dropped: flag,
                    }));
                }
                Ok(wrapped)
            }
            .boxed()
        }
    }

    #[test]
    fn test_single_get_index_exact_colocated() {
        let schema = make_flat_schema(2);
        let cols = vec![
            make_col(
                0,
                vec![make_page(100, &[(0, 800)]), make_page(100, &[(4096, 800)])],
            ),
            make_col(
                1,
                vec![
                    make_page(100, &[(832, 3200)]),
                    make_page(100, &[(4928, 3200)]),
                ],
            ),
        ];
        let index = SingleGetIndex::try_build(&schema, &cols, &[0, 1], 200).unwrap();
        // Partition 0 (rows 0..100): exact single-page match, 32 B gap -> 0..4032.
        assert_eq!(
            index.plan_span(0..100, 16 * 1024 * 1024, 64 * 1024),
            Some(0..4032)
        );
        // Partition 1 (rows 100..200): exact single-page match -> 4096..8128.
        assert_eq!(
            index.plan_span(100..200, 16 * 1024 * 1024, 64 * 1024),
            Some(4096..8128)
        );
        // Multi-page span (0..200) must be rejected under strict single-page-per-column rule.
        assert_eq!(index.plan_span(0..200, 16 * 1024 * 1024, 64 * 1024), None);
    }

    #[test]
    fn test_single_get_index_rejects_multi_partition_page() {
        let schema = make_flat_schema(2);
        let cols = vec![
            make_col(0, vec![make_page(500, &[(0, 4000)])]),
            make_col(1, vec![make_page(500, &[(4096, 64000)])]),
        ];
        let index = SingleGetIndex::try_build(&schema, &cols, &[0, 1], 500).unwrap();
        assert_eq!(index.plan_span(100..200, 16 * 1024 * 1024, 64 * 1024), None);
    }

    #[test]
    fn test_single_get_index_respects_max_span_and_gap() {
        let schema2 = make_flat_schema(2);
        let schema1 = make_flat_schema(1);
        let cols = vec![
            make_col(0, vec![make_page(100, &[(0, 800)])]),
            make_col(1, vec![make_page(100, &[(100_000, 3200)])]),
        ];
        let idx2 = SingleGetIndex::try_build(&schema2, &cols, &[0, 1], 100).unwrap();
        assert_eq!(idx2.plan_span(0..100, 16 * 1024 * 1024, 64 * 1024), None);

        let big = vec![make_col(0, vec![make_page(100, &[(0, 2000)])])];
        let idx1 = SingleGetIndex::try_build(&schema1, &big, &[0], 100).unwrap();
        assert_eq!(idx1.plan_span(0..100, 1024, 64 * 1024), None);
    }

    #[test]
    fn test_slice_encodings_io_detaches_subranges_and_bounds() {
        let dropped = Arc::new(AtomicBool::new(false));
        let tracked = Bytes::from_owner(DropTrackedBytes {
            inner: Bytes::from_static(b"abcdefghij"),
            dropped: dropped.clone(),
        });
        let io = SliceEncodingsIo::new(100, tracked, None);
        assert!(!io.supports_whole_page_reads());
        assert_eq!(io.max_iop_size(), None);
        let res = io.slice_ranges(&[102..105, 105..105, 108..110]).unwrap();
        assert_eq!(res[0], Bytes::from_static(b"cde"));
        assert_eq!(res[1], Bytes::new());
        assert_eq!(res[2], Bytes::from_static(b"ij"));
        assert!(io.slice_ranges(&[99..102]).is_err());
        assert!(io.slice_ranges(&[105..111]).is_err());

        // Dropping SliceEncodingsIo must release the large parent allocation even
        // while the sliced sub-range `res` buffers stay alive.
        drop(io);
        assert!(
            dropped.load(Ordering::SeqCst),
            "detached subranges must not pin SliceEncodingsIo's parent allocation"
        );
        assert_eq!(res[0], Bytes::from_static(b"cde"));
    }

    /// Gate 2 regression: v2.2 `FixedSizeList<Struct, 2>` with two 64-top-level-row
    /// (128-child-row) pages must be declined by single-GET and decode all 128
    /// top-level rows cleanly.
    #[tokio::test]
    async fn test_fixed_size_list_struct_two_pages_falls_back_cleanly() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("fsl_struct_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(Storage::local());

        let struct_fields = ArrowFields::from(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]);
        let item_field = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields.clone()),
            false,
        ));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "fsl_struct",
            DataType::FixedSizeList(item_field.clone(), 2),
            false,
        )]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_batch = |start: i32, num_rows: usize| -> RecordBatch {
            let child_len = num_rows * 2;
            let a_vals: Vec<i32> = (0..child_len).map(|i| start + i as i32).collect();
            let b_vals: Vec<i32> = (0..child_len).map(|i| (start + i as i32) * 10).collect();
            let struct_arr = StructArray::new(
                struct_fields.clone(),
                vec![
                    Arc::new(Int32Array::from(a_vals)) as ArrayRef,
                    Arc::new(Int32Array::from(b_vals)) as ArrayRef,
                ],
                None,
            );
            let fsl = FixedSizeListArray::try_new(
                item_field.clone(),
                2,
                Arc::new(struct_arr) as ArrayRef,
                None,
            )
            .unwrap();
            RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(fsl) as ArrayRef]).unwrap()
        };

        let b0 = make_batch(0, 64);
        let b1 = make_batch(128, 64);

        let writer_io = store.create(&obj_path).await.unwrap();
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            writer_io,
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        writer.write_batch(&b0).await.unwrap();
        writer.write_batch(&b1).await.unwrap();
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let meta = reader.metadata();
        assert_eq!(meta.num_rows, 128);
        assert!(
            meta.column_metadatas
                .iter()
                .all(|cm| cm.pages.len() == 2 && cm.pages.iter().all(|p| p.length == 128))
        );
        let col_indices: Vec<u32> = (0..meta.column_metadatas.len() as u32).collect();
        assert!(!is_supported_single_get_schema(&lance_schema, &col_indices));

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        let stream = reader
            .read_stream(
                ReadBatchParams::Range(0..128),
                128,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
        let expected = arrow_select::concat::concat_batches(&arrow_schema, &[b0, b1]).unwrap();
        assert_eq!(got, expected);
    }

    /// Gate 1 r3 Mandatory Item #2: read a colocated v2.2 file with a flat
    /// variable-width FullZip `Utf8` column through `FileReader` + live
    /// `LanceCache`, assert 1 single-GET submission, drop batches & stream, and
    /// prove via drop observer that the large multi-column allocation HAS been
    /// freed while the FullZip repetition-index cache entry REMAINS LIVE in
    /// `LanceCache`.
    #[tokio::test]
    async fn test_fullzip_cache_does_not_pin_single_get_allocation() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("fullzip_utf8_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(Storage::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt64, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Large (~4 KiB) strings trigger FullZipLayout with a cached repetition index.
        let make_part = |base: u64, rows: usize| -> RecordBatch {
            let ids = UInt64Array::from_iter_values(base..base + rows as u64);
            let texts: Vec<String> = (0..rows)
                .map(|i| format!("row-{}-{}", base + i as u64, "x".repeat(4096)))
                .collect();
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(ids) as ArrayRef,
                    Arc::new(StringArray::from(texts)) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let p0 = make_part(0, 32);
        let p1 = make_part(32, 32);
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p0).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p1).await.unwrap();
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let file_cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let reader_options = FileReaderOptions {
            decoder_config: lance_encoding::decoder::DecoderConfig {
                cache_repetition_index: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &file_cache,
            reader_options,
        )
        .await
        .unwrap();

        // Verify the `text` column actually uses FullZipLayout with a repetition index!
        let text_col_info = &reader.metadata().column_infos[1];
        assert_eq!(text_col_info.page_infos.len(), 2);
        assert!(
            matches!(
                &text_col_info.page_infos[0].encoding,
                PageEncoding::Structural(layout)
                    if matches!(layout.layout, Some(Layout::FullZipLayout(_)))
            ),
            "expected text column page 0 to use FullZipLayout, got {:?}",
            text_col_info.page_infos[0].encoding
        );

        // Replace core.scheduler with our drop-tracking wrapper after open.
        let submissions = Arc::new(AtomicUsize::new(0));
        let dropped_flags = Arc::new(std::sync::Mutex::new(Vec::<Arc<AtomicBool>>::new()));
        let tracked = Arc::new(TrackingEncodingsIo {
            inner: reader.core.scheduler.clone(),
            submissions: submissions.clone(),
            dropped_flags: dropped_flags.clone(),
        });
        reader.core.scheduler = tracked;

        // Clear any open-time metadata entries so we observe the FullZip cache insert cleanly.
        file_cache.clear().await;
        assert_eq!(file_cache.size().await, 0);
        let rep_index_key = lance_encoding::encodings::logical::primitive::PageDataCacheKey {
            column_index: 1,
            page_index: 0,
            view: lance_encoding::encodings::logical::primitive::PageCacheView::Native,
            target_data_type_tag: format!("{:?}", DataType::Utf8).into(),
        };
        assert!(
            reader
                .core
                .cache
                .get_with_key(&rep_index_key)
                .await
                .is_none(),
            "repetition-index cache entry must not exist before read"
        );

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        {
            let stream = reader
                .read_stream(
                    ReadBatchParams::Range(0..32),
                    32,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
            let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
            assert_eq!(got, p0);
            // Drop `batches` and `stream` at end of scope.
        }
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        // Single-GET must have issued exactly 1 submission for the whole 2-column partition.
        assert_eq!(
            submissions.load(Ordering::SeqCst),
            1,
            "expected exactly 1 single-GET submission for colocated FullZip partition"
        );
        // The exact FullZip repetition-index `PageDataCacheKey` entry for the `text` column
        // page 0 MUST have been populated and MUST stay live after stream & batches drop.
        let cached_rep_index = reader.core.cache.get_with_key(&rep_index_key).await;
        assert!(
            cached_rep_index.is_some(),
            "expected FullZip repetition-index PageDataCacheKey entry for text col page 0 to remain live"
        );
        // Meanwhile, the large multi-column allocation fetched by the single GET MUST be dropped
        // even while `cached_rep_index` and `reader` stay alive!
        let flags = dropped_flags.lock().unwrap();
        assert_eq!(flags.len(), 1);
        assert!(
            flags[0].load(Ordering::SeqCst),
            "multi-column single-GET allocation was still pinned after stream & batches dropped"
        );
        drop(cached_rep_index);
    }

    /// Gate 1 r1/r2 `#12141` verification: non-first-column projections work
    /// identically across both full metadata and indexed on-demand metadata
    /// (`FileMetadataIndex`), covering both direct and task decode paths, and
    /// v2.0 files fall back cleanly.
    #[tokio::test]
    async fn test_non_first_column_projection_full_and_indexed_metadata() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("proj_remap_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(Storage::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("c0", DataType::UInt64, false),
            ArrowField::new("c1", DataType::Int32, false),
            ArrowField::new("c2", DataType::UInt64, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_part = |base: u64, rows: usize| -> RecordBatch {
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(base..base + rows as u64)) as ArrayRef,
                    Arc::new(Int32Array::from_iter_values(
                        (0..rows).map(|i| (base as i32 + i as i32) * 3),
                    )) as ArrayRef,
                    Arc::new(UInt64Array::from_iter_values(
                        (0..rows).map(|i| (base + i as u64) * 100),
                    )) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let p0 = make_part(0, 64);
        let p1 = make_part(64, 64);
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p0).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p1).await.unwrap();
        writer.finish().await.unwrap();

        // Project ONLY non-first column `c2` (physical column index 2).
        let proj_schema = lance_schema.project(&["c2"]).unwrap();
        let proj = ReaderProjection {
            schema: Arc::new(proj_schema.clone()),
            column_indices: vec![2],
        };
        assert_eq!(proj.column_indices, vec![2]);

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

        // 1. Full metadata FileReader (both direct decode batch_size=64 and task decode batch_size=16).
        let full_reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        for batch_size in [64u32, 16u32] {
            let st = full_reader
                .read_stream_projected(
                    ReadBatchParams::Range(64..128),
                    batch_size,
                    2,
                    proj.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let got = arrow_select::concat::concat_batches(
                &Arc::new(ArrowSchema::from(&proj_schema)),
                &st.try_collect::<Vec<_>>().await.unwrap(),
            )
            .unwrap();
            let got_c2 = got
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let expected: Vec<u64> = (64..128).map(|i| i * 100).collect();
            assert_eq!(got_c2.values().as_ref(), expected.as_slice());
        }

        // 2. Indexed on-demand metadata reader (`ProjectedFileReader::try_open`).
        let indexed_reader = ProjectedFileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            Some(proj.clone()),
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(indexed_reader.metadata_index().is_some());
        for batch_size in [64u32, 16u32] {
            let st = indexed_reader
                .core
                .read_stream_for_projection(
                    ReadBatchParams::Range(0..64),
                    batch_size,
                    2,
                    None,
                    FilterExpression::no_filter(),
                    crate::reader::StreamMode::Default,
                )
                .await
                .unwrap();
            let got = arrow_select::concat::concat_batches(
                &Arc::new(ArrowSchema::from(&proj_schema)),
                &st.try_collect::<Vec<_>>().await.unwrap(),
            )
            .unwrap();
            let got_c2 = got
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let expected: Vec<u64> = (0..64).map(|i| i * 100).collect();
            assert_eq!(got_c2.values().as_ref(), expected.as_slice());
        }

        // 3. v2.0 legacy file safely declines single-GET and decodes cleanly.
        let v20_path = ObjPath::from(dir.join("legacy_v20.lance").to_str().unwrap());
        let mut v20_writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_0,
            store.create(&v20_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        v20_writer.write_batch(&p0).await.unwrap();
        v20_writer.finish().await.unwrap();
        let v20_size = store.size(&v20_path).await.unwrap();
        let v20_reader = FileReader::try_open(
            scheduler
                .open_file(&v20_path, &CachedFileSize::new(v20_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let v20_batches: Vec<RecordBatch> = v20_reader
            .read_stream(
                ReadBatchParams::Range(0..64),
                64,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&arrow_schema, &v20_batches).unwrap(),
            p0
        );
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }
    }

    #[test]
    fn test_single_get_index_rejects_blob_column_buffer_and_struct() {
        let flat_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::UInt64,
            false,
        )]))
        .unwrap();

        // 1. BlobLayout page must be rejected.
        let blob_page = lance_encoding::decoder::PageInfo {
            num_rows: 64,
            priority: 0,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::BlobLayout(Box::default())),
            })),
            buffer_offsets_and_sizes: Arc::from([(0u64, 512u64)]),
        };
        let blob_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([blob_page]),
            vec![],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&flat_schema, &[blob_col], &[0], 64).is_none());

        // 2. Column-wide non-empty buffer must be rejected.
        let col_buf_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([make_page(64, &[(1024, 512)])]),
            vec![(0, 128)],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&flat_schema, &[col_buf_col], &[0], 64).is_none());

        // 3. Nested Struct (including packed struct) must be rejected.
        let struct_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("x", DataType::UInt64, false),
                ArrowField::new("y", DataType::UInt64, false),
            ])),
            false,
        )]))
        .unwrap();
        let plain_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([make_page(64, &[(0, 512)])]),
            vec![],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&struct_schema, &[plain_col], &[0], 64).is_none());
    }

    /// Gate 1 / Gate 2 near-cap footer verification: write an 8-column RQ-shaped
    /// colocated V2_2 file right at the `MAX_COLOCATED_AUX_PAGES = 65_536` cap
    /// (`8_192` partitions x `8` columns = `65_536` pages), verify exact page
    /// count, bounded `file_metadata_size_bytes`, and 1-IOP single-GET read at
    /// the midpoint.
    #[tokio::test]
    async fn test_near_cap_65536_colocated_footer_and_page_count() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("near_cap_65536.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(Storage::local());

        // 8 storage columns mirroring IVF_RQ's auxiliary.idx layout.
        let fields: Vec<ArrowField> = (0..8)
            .map(|i| ArrowField::new(format!("col_{i}"), DataType::UInt64, false))
            .collect();
        let arrow_schema = Arc::new(ArrowSchema::new(fields));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let num_partitions = 8_192usize;
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();

        for p in 0..num_partitions {
            let base = (p as u64) * 32;
            let cols: Vec<ArrayRef> = (0..8u64)
                .map(|c| Arc::new(UInt64Array::from(vec![base + c, base + c + 1000])) as ArrayRef)
                .collect();
            let batch = RecordBatch::try_new(arrow_schema.clone(), cols).unwrap();
            writer.prepare_for_flush();
            writer.write_batch_deferred(&batch, 4).await.unwrap();
        }
        writer.write_pending().await.unwrap();
        let write_result = writer.finish_with_metadata_size().await.unwrap();

        let meta_bytes = write_result.metadata_size_bytes().get();
        assert_eq!(write_result.summary().num_rows, (num_partitions as u64) * 2);
        // At 65,536 pages (the default-on cap), footer metadata must stay bounded (< 16 MiB).
        assert!(
            meta_bytes > 0 && meta_bytes < 16 * 1024 * 1024,
            "unexpected near-cap metadata_size_bytes={meta_bytes}"
        );

        let file_size = store.size(&obj_path).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let reader = FileReader::try_open(
            sched
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let total_pages: usize = reader
            .metadata()
            .column_metadatas
            .iter()
            .map(|cm| cm.pages.len())
            .sum();
        assert_eq!(total_pages, 65_536);

        let _ = store.io_stats_incremental();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                ReadBatchParams::Range(8190..8192),
                2,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let stats = store.io_stats_incremental();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        assert_eq!(stats.read_iops, 1);
        assert_eq!(batches.len(), 1);
        let col0 = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(col0.values().as_ref(), &[4095 * 32, 4095 * 32 + 1000]);
    }

    #[test]
    fn test_single_get_index_multi_page_wide_column_and_fast_reject() {
        let schema = make_flat_schema(2);

        // Generic narrow-1-page (`0..200`) + wide-2-page (`0..100`, `100..200`) contiguous
        // shape: accepted as a single Range GET when within span & waste bounds.
        let cols_contiguous = vec![
            make_col(0, vec![make_page(200, &[(0, 1_600)])]),
            make_col(
                1,
                vec![
                    make_page(100, &[(1_664, 409_600)]),
                    make_page(100, &[(411_264, 409_600)]),
                ],
            ),
        ];
        let idx = SingleGetIndex::try_build(&schema, &cols_contiguous, &[0, 1], 200).unwrap();
        assert_eq!(
            idx.plan_span(0..200, 8 * 1024 * 1024, 64 * 1024),
            Some(0..820_864)
        );
        // Sub-range matching only col 1's first page fails because col 0 straddles `0..200`.
        assert_eq!(idx.plan_span(0..100, 8 * 1024 * 1024, 64 * 1024), None);

        // Gapped multi-page (`waste > 64 KiB`) must be rejected.
        let cols_gapped = vec![
            make_col(0, vec![make_page(200, &[(0, 1_600)])]),
            make_col(
                1,
                vec![
                    make_page(100, &[(1_664, 409_600)]),
                    make_page(100, &[(600_000, 409_600)]),
                ],
            ),
        ];
        let idx_gapped = SingleGetIndex::try_build(&schema, &cols_gapped, &[0, 1], 200).unwrap();
        assert_eq!(
            idx_gapped.plan_span(0..200, 8 * 1024 * 1024, 64 * 1024),
            None
        );

        // 9 MiB multi-page span: rejected under default 8 MiB read_chunk_size cap,
        // accepted when caller explicitly raises cap to 16 MiB.
        let four_half_mib = 4_718_592u64; // 4.5 MiB per page -> 9 MiB total
        let cols_9mib = vec![
            make_col(0, vec![make_page(200, &[(0, 1_600)])]),
            make_col(
                1,
                vec![
                    make_page(100, &[(1_664, four_half_mib)]),
                    make_page(100, &[(1_664 + four_half_mib, four_half_mib)]),
                ],
            ),
        ];
        let idx_9mib = SingleGetIndex::try_build(&schema, &cols_9mib, &[0, 1], 200).unwrap();
        assert_eq!(idx_9mib.plan_span(0..200, 8 * 1024 * 1024, 64 * 1024), None);
        assert_eq!(
            idx_9mib.plan_span(0..200, 16 * 1024 * 1024, 64 * 1024),
            Some(0..(1_664 + 2 * four_half_mib))
        );

        // Multi-partition `0..200` where ALL columns have 2 pages -> rejected in Pass 1!
        let cols_multi_part = vec![
            make_col(
                0,
                vec![make_page(100, &[(0, 800)]), make_page(100, &[(4_096, 800)])],
            ),
            make_col(
                1,
                vec![
                    make_page(100, &[(832, 3_200)]),
                    make_page(100, &[(4_928, 3_200)]),
                ],
            ),
        ];
        let idx_mp = SingleGetIndex::try_build(&schema, &cols_multi_part, &[0, 1], 200).unwrap();
        assert_eq!(idx_mp.plan_span(0..200, 16 * 1024 * 1024, 64 * 1024), None);
    }

    #[derive(Debug)]
    struct RangeRecordingIo {
        inner: Arc<dyn EncodingsIo>,
        submitted: Arc<std::sync::Mutex<Vec<Vec<Range<u64>>>>>,
    }

    impl EncodingsIo for RangeRecordingIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            self.submitted.lock().unwrap().push(ranges.clone());
            self.inner.submit_request(ranges, priority)
        }
    }

    fn expected_partition_span(reader: &FileReader, row_range: Range<u64>) -> Range<u64> {
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for col in &reader.metadata().column_infos {
            let mut row = 0u64;
            for page in col.page_infos.iter() {
                let page_end = row + page.num_rows;
                if row >= row_range.start && page_end <= row_range.end {
                    for &(off, sz) in page.buffer_offsets_and_sizes.iter() {
                        if sz > 0 {
                            min_start = min_start.min(off);
                            max_end = max_end.max(off + sz);
                        }
                    }
                }
                row = page_end;
            }
        }
        assert!(min_start < max_end, "expected non-empty byte span");
        min_start..max_end
    }

    /// Verify real v2.2 & v2.3 files where `_rowid` is 1 page and the wide vector
    /// column spans >= 2 contiguous pages (`< 8 MiB` total, with actual v2.3
    /// ByteStreamSplit + LZ4 compression verified on page metadata) execute in
    /// strictly 1 post-open data submission matching the exact byte span under
    /// `FileReaderOptions::default()`, and that a `~9 MiB` multi-page span cleanly
    /// falls back under the default 8 MiB cap while hitting 1 GET at 16 MiB.
    #[tokio::test]
    async fn test_v22_and_v23_multipage_wide_vector_single_get_and_9mib_default_fallback() {
        use arrow_array::Float32Array;
        use arrow_array::types::{ArrowPrimitiveType, Float16Type};
        use lance_encoding::format::metadata::compressive_encoding::Compression;
        use lance_encoding::format::pb23;

        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let store = Arc::new(Storage::local());
        let dim = 1024usize;
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("_rowid", DataType::UInt64, false),
            ArrowField::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, false)),
                    dim as i32,
                ),
                false,
            ),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Generate widened-f16 float vectors so Lance v2.3 triggers ByteStreamSplit + LZ4!
        let make_batch = |base_row: u64, rows: usize| -> RecordBatch {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ base_row.wrapping_mul(0x517c_c1b7);
            let mut vals = Vec::with_capacity(rows * dim);
            for _ in 0..(rows * dim) {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = (state >> 40) as f32 / (1 << 24) as f32 - 0.5;
                vals.push(
                    <Float16Type as ArrowPrimitiveType>::Native::from_f32(unit * 0.2).to_f32(),
                );
            }
            let fsl = FixedSizeListArray::try_new(
                Arc::new(ArrowField::new("item", DataType::Float32, false)),
                dim as i32,
                Arc::new(Float32Array::from(vals)),
                None,
            )
            .unwrap();
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(
                        base_row..base_row + rows as u64,
                    )) as ArrayRef,
                    Arc::new(fsl) as ArrayRef,
                ],
            )
            .unwrap()
        };

        // Part 1: v2.2 & v2.3 `< 8 MiB` multi-page wide vector column + 1-page `_rowid`.
        for version in [ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3] {
            let path = dir.join(format!("multipage_{version}.lance"));
            let obj_path = ObjPath::from(path.to_str().unwrap());
            let mut writer = crate::versions::create_writer(
                version,
                store.create(&obj_path).await.unwrap(),
                lance_schema.clone(),
                FileWriterOptions {
                    // 128 KiB per-column cache: 64 × 1024-d f32 = 256 KiB flushes per batch,
                    // while 192 × 8 B `_rowid` = 1.5 KiB stays 1 page until prepare_for_flush().
                    data_cache_bytes: Some(128 * 1024),
                    ..Default::default()
                },
            )
            .unwrap();

            // Partition 0: 3 × 64 = 192 rows (colocated at end of 3rd batch).
            writer.write_batch(&make_batch(0, 64)).await.unwrap();
            writer.write_batch(&make_batch(64, 64)).await.unwrap();
            writer.prepare_for_flush();
            writer.write_batch(&make_batch(128, 64)).await.unwrap();
            // Partition 1: 64 rows.
            writer.prepare_for_flush();
            writer.write_batch(&make_batch(192, 64)).await.unwrap();
            writer.finish().await.unwrap();

            let file_size = store.size(&obj_path).await.unwrap();
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let mut reader = FileReader::try_open(
                sched
                    .open_file(&obj_path, &CachedFileSize::new(file_size))
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            // Verify on-disk metadata: `_rowid` has 1 exact page [0..192] for partition 0,
            // and `vector` has >= 2 pages summing to [0..192] with total span < 8 MiB!
            let rowid_pages: Vec<u64> = reader.metadata().column_infos[0]
                .page_infos
                .iter()
                .map(|p| p.num_rows)
                .collect();
            let vec_pages: Vec<u64> = reader.metadata().column_infos[1]
                .page_infos
                .iter()
                .map(|p| p.num_rows)
                .collect();
            assert_eq!(rowid_pages, vec![192, 64], "version={version}");
            assert!(
                vec_pages.len() >= 3 && vec_pages[..vec_pages.len() - 1].iter().sum::<u64>() == 192,
                "version={version}: expected >= 2 vector pages for partition 0, got {vec_pages:?}"
            );

            // On v2.3, explicitly verify the vector pages actually used v2.3 compression
            // (ByteStreamSplit + LZ4 or ShiftedBitpacking, not uncompressed Flat).
            if version == ConcreteFileVersion::V2_3 {
                let first_vec_page = &reader.metadata().column_infos[1].page_infos[0];
                let PageEncoding::Planar(layout) = &first_vec_page.encoding else {
                    panic!(
                        "v2.3 expected planar encoding, got {:?}",
                        first_vec_page.encoding
                    );
                };
                let mut enc = match layout.values.as_ref().unwrap().codec.as_ref() {
                    Some(pb23::value_plane::Codec::Chunked(v)) => v.compression.as_ref().unwrap(),
                    Some(pb23::value_plane::Codec::Zipped(v)) => v.compression.as_ref().unwrap(),
                    other => panic!("unexpected v2.3 value plane: {other:?}"),
                };
                while let Some(Compression::FixedSizeList(list)) = &enc.compression {
                    enc = list.values.as_deref().unwrap();
                }
                match enc.compression.as_ref().unwrap() {
                    Compression::General(g) => {
                        assert!(
                            matches!(
                                g.values.as_deref().and_then(|v| v.compression.as_ref()),
                                Some(Compression::ByteStreamSplit(_))
                            ),
                            "v2.3 vector page must use ByteStreamSplit, got {:?}",
                            g.values
                        );
                        assert_eq!(
                            g.compression.as_ref().unwrap().scheme(),
                            lance_encoding::format::metadata::CompressionScheme::Lz4
                        );
                    }
                    Compression::ShiftedBitpacking(s) => {
                        assert!(
                            s.compressed_bits_per_value < s.uncompressed_bits_per_value,
                            "v2.3 ShiftedBitpacking must compress values, got {s:?}"
                        );
                    }
                    other => {
                        panic!("v2.3 expected General(BSS+LZ4) or ShiftedBitpacking, got {other:?}")
                    }
                }
            }

            let expected_span = expected_partition_span(&reader, 0..192);
            assert!(
                expected_span.end - expected_span.start < 8 * 1024 * 1024,
                "expected < 8 MiB span, got {:?}",
                expected_span
            );

            // Attach post-open range recorder.
            let submitted = Arc::new(std::sync::Mutex::new(Vec::<Vec<Range<u64>>>::new()));
            reader.core.scheduler = Arc::new(RangeRecordingIo {
                inner: reader.core.scheduler.clone(),
                submitted: submitted.clone(),
            });

            // Baseline (single-GET disabled)
            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "0");
            }
            let base: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::Range(0..192),
                    192,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();

            // Single-GET enabled under FileReaderOptions::default() (8 MiB cap)
            submitted.lock().unwrap().clear();
            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
            }
            let sg: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::Range(0..192),
                    192,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
            }

            let recorded = submitted.lock().unwrap().clone();
            assert_eq!(
                recorded,
                vec![vec![expected_span.clone()]],
                "version={version}: expected strictly 1 post-open data GET covering exact span"
            );
            let base_cat =
                arrow_select::concat::concat_batches(base[0].schema_ref(), &base).unwrap();
            let sg_cat = arrow_select::concat::concat_batches(sg[0].schema_ref(), &sg).unwrap();
            assert_eq!(base_cat, sg_cat, "version={version}: parity mismatch");
        }

        // Part 2: ~9 MiB single-partition span (`2,304 × 1024-d f32` = 9.0 MiB vector + 18 KiB rowid).
        // Must cleanly FALL BACK under `FileReaderOptions::default()` (8 MiB cap), and hit 1 GET
        // when caller configures `read_chunk_size = 16 MiB`.
        let path_9m = dir.join("multipage_9mib_v22.lance");
        let obj_9m = ObjPath::from(path_9m.to_str().unwrap());
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_9m).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(3 * 1024 * 1024),
                ..Default::default()
            },
        )
        .unwrap();
        // 3 × 768 = 2,304 rows (each batch is 3.0 MiB vector -> 3 vector pages, 1 `_rowid` page).
        writer.write_batch(&make_batch(0, 768)).await.unwrap();
        writer.write_batch(&make_batch(768, 768)).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&make_batch(1536, 768)).await.unwrap();
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_9m).await.unwrap();
        for (label, read_chunk_size, expect_single_get) in [
            ("default_8mib_fallback", 8 * 1024 * 1024u64, false),
            ("raised_16mib_hit", 16 * 1024 * 1024u64, true),
        ] {
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let mut reader = FileReader::try_open(
                sched
                    .open_file(&obj_9m, &CachedFileSize::new(file_size))
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions {
                    read_chunk_size,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            assert_eq!(reader.metadata().column_infos[0].page_infos.len(), 1);
            assert!(reader.metadata().column_infos[1].page_infos.len() >= 2);
            let span_9m = expected_partition_span(&reader, 0..2304);
            assert!(
                span_9m.end - span_9m.start > 8 * 1024 * 1024
                    && span_9m.end - span_9m.start < 16 * 1024 * 1024,
                "expected ~9 MiB span, got {:?}",
                span_9m
            );

            let submitted = Arc::new(std::sync::Mutex::new(Vec::<Vec<Range<u64>>>::new()));
            reader.core.scheduler = Arc::new(RangeRecordingIo {
                inner: reader.core.scheduler.clone(),
                submitted: submitted.clone(),
            });

            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "0");
            }
            let base: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::Range(0..2304),
                    2304,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();

            submitted.lock().unwrap().clear();
            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
            }
            let sg: Vec<RecordBatch> = reader
                .read_stream(
                    ReadBatchParams::Range(0..2304),
                    2304,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            // SAFETY: Serialized via ENV_LOCK in this test module.
            unsafe {
                std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
            }

            let recorded = submitted.lock().unwrap().clone();
            if expect_single_get {
                assert_eq!(
                    recorded,
                    vec![vec![span_9m.clone()]],
                    "{label}: expected strictly 1 single-GET submission"
                );
            } else {
                assert_ne!(
                    recorded,
                    vec![vec![span_9m.clone()]],
                    "{label}: 9 MiB span must fall back under default 8 MiB read_chunk_size"
                );
            }
            let base_cat =
                arrow_select::concat::concat_batches(base[0].schema_ref(), &base).unwrap();
            let sg_cat = arrow_select::concat::concat_batches(sg[0].schema_ref(), &sg).unwrap();
            assert_eq!(base_cat, sg_cat, "{label}: parity mismatch");
        }
    }

    #[test]
    fn test_max_span_bytes_whole_page_and_non_whole_page() {
        let default_chunk = crate::reader::DEFAULT_READ_CHUNK_SIZE;
        let max_iop = 64 * 1024 * 1024u64;
        // On whole-page backends the effective read chunk is raised to at least
        // max_iop_size, so max_span is bounded by max_iop_size and the hard cap.
        for (iop, expected) in [
            (64 * 1024 * 1024u64, SINGLE_GET_HARD_MAX_SPAN_BYTES),
            (12 * 1024 * 1024u64, 12 * 1024 * 1024u64),
            (4 * 1024 * 1024u64, 4 * 1024 * 1024u64),
        ] {
            assert_eq!(max_span_bytes(true, default_chunk, Some(iop)), expected);
            assert_eq!(max_span_bytes(true, 4 * 1024 * 1024, Some(iop)), expected);
            assert_eq!(max_span_bytes(true, 128 * 1024 * 1024, Some(iop)), expected);
        }
        assert_eq!(
            max_span_bytes(false, default_chunk, Some(max_iop)),
            default_chunk
        );
        assert_eq!(
            max_span_bytes(false, 4 * 1024 * 1024, Some(max_iop)),
            4 * 1024 * 1024
        );

        // 12 MiB span fits under the 16 MiB hard cap; 32 MiB does not.
        let schema = make_flat_schema(1);
        let twelve_mib = 12 * 1024 * 1024u64;
        let cols_12 = vec![make_col(0, vec![make_page(100, &[(0, twelve_mib)])])];
        let idx_12 = SingleGetIndex::try_build(&schema, &cols_12, &[0], 100).unwrap();
        let max_span = max_span_bytes(true, default_chunk, Some(max_iop));
        assert_eq!(
            idx_12.plan_span(0..100, max_span, 64 * 1024),
            Some(0..twelve_mib)
        );
        let thirty_two = 32 * 1024 * 1024u64;
        let cols_32 = vec![make_col(0, vec![make_page(100, &[(0, thirty_two)])])];
        let idx_32 = SingleGetIndex::try_build(&schema, &cols_32, &[0], 100).unwrap();
        assert_eq!(idx_32.plan_span(0..100, max_span, 64 * 1024), None);
    }

    #[test]
    fn test_single_get_range_enabled_value_parsing() {
        for enabled in [None, Some("1"), Some("true"), Some("yes"), Some("on")] {
            assert!(
                single_get_range_enabled_value(enabled),
                "expected enabled for {enabled:?}"
            );
        }
        for disabled in ["0", "false", "FALSE", "no", "NO", "off", "OFF", " 0 "] {
            assert!(
                !single_get_range_enabled_value(Some(disabled)),
                "expected disabled for {disabled:?}"
            );
        }
    }

    #[test]
    fn test_page_is_single_get_eligible_and_schema_blob_rejection() {
        use lance_encoding::format::metadata::{ConstantLayout, FullZipLayout};

        let mk = |encoding: PageEncoding, buffers: &[(u64, u64)]| PageInfo {
            num_rows: 1,
            encoding,
            buffer_offsets_and_sizes: Arc::from(buffers.to_vec()),
            priority: 0,
        };

        assert!(page_is_single_get_eligible(&mk(
            PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::MiniBlockLayout(MiniBlockLayout::default())),
            })),
            &[(0, 64)],
        )));
        assert!(page_is_single_get_eligible(&mk(
            PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::FullZipLayout(FullZipLayout::default())),
            })),
            &[(0, 64)],
        )));
        // Inline 0-buffer ConstantLayout, external 1-buffer, 2-buffer rep/def, 3-buffer, all-null.
        for bufs in [
            &[][..],
            &[(0, 8)][..],
            &[(0, 4), (4, 4)][..],
            &[(0, 4), (4, 4), (8, 8)][..],
        ] {
            assert!(page_is_single_get_eligible(&mk(
                PageEncoding::Structural(Box::new(PageLayout {
                    layout: Some(Layout::ConstantLayout(ConstantLayout::default())),
                })),
                bufs,
            )));
        }
        assert!(page_is_single_get_eligible(&mk(
            PageEncoding::Planar(Box::default()),
            &[],
        )));

        // Reject BlobLayout, Structural(None), Legacy.
        assert!(!page_is_single_get_eligible(&mk(
            PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::BlobLayout(Box::default())),
            })),
            &[(0, 64)],
        )));
        assert!(!page_is_single_get_eligible(&mk(
            PageEncoding::Structural(Box::new(PageLayout { layout: None })),
            &[(0, 64)],
        )));
        assert!(!page_is_single_get_eligible(&mk(
            PageEncoding::Legacy(Default::default()),
            &[(0, 64)],
        )));

        // Schema with Blob v1 metadata must be rejected even on flat LargeBinary.
        let mut blob_meta = std::collections::HashMap::new();
        blob_meta.insert(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string());
        let blob_field = ArrowField::new("b", DataType::LargeBinary, true).with_metadata(blob_meta);
        let blob_schema = Schema::try_from(&ArrowSchema::new(vec![blob_field])).unwrap();
        assert!(blob_schema.fields[0].is_blob());
        assert!(!is_supported_single_get_schema(&blob_schema, &[0]));
    }

    #[test]
    fn test_classify_buffers_span_zero_io_range_and_ineligible() {
        assert_eq!(
            classify_buffers_span(&mut [], 8 << 20, 64 << 10),
            SingleGetSpan::ZeroIo
        );
        assert_eq!(
            classify_buffers_span(&mut [(100, 200), (200, 300)], 8 << 20, 64 << 10),
            SingleGetSpan::Range(100..300)
        );
        // Overlapping intervals do not double-count useful bytes.
        assert_eq!(
            classify_buffers_span(&mut [(100, 250), (200, 300)], 8 << 20, 0),
            SingleGetSpan::Range(100..300)
        );
        // Gap > max_waste_bytes -> Ineligible.
        assert_eq!(
            classify_buffers_span(&mut [(0, 100), (100_000, 100_100)], 8 << 20, 64 << 10),
            SingleGetSpan::Ineligible
        );
        // Span > max_span_bytes -> Ineligible.
        assert_eq!(
            classify_buffers_span(&mut [(0, 2000)], 1024, 64 << 10),
            SingleGetSpan::Ineligible
        );
        // Inverted interval -> Ineligible.
        assert_eq!(
            classify_buffers_span(&mut [(200, 100)], 8 << 20, 64 << 10),
            SingleGetSpan::Ineligible
        );
    }

    #[test]
    fn test_evaluate_partition_layout_constant_pages_fragmentation_and_bounds() {
        use lance_encoding::format::metadata::{ConstantLayout, FullZipLayout};

        let make_fz_page = |num_rows: u64, offset: u64, bytes: u64| PageInfo {
            num_rows,
            priority: 0,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::FullZipLayout(FullZipLayout::default())),
            })),
            buffer_offsets_and_sizes: Arc::new([(offset, bytes)]),
        };
        let make_const_page = |num_rows: u64, buffers: &[(u64, u64)]| PageInfo {
            num_rows,
            priority: 0,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::ConstantLayout(ConstantLayout::default())),
            })),
            buffer_offsets_and_sizes: Arc::from(buffers.to_vec()),
        };
        let col_fz = |id: u32, pages: &[(u64, u64, u64)]| {
            make_col(
                id,
                pages
                    .iter()
                    .map(|&(r, off, sz)| make_fz_page(r, off, sz))
                    .collect(),
            )
        };

        let schema = make_flat_schema(4);
        let plane0: &[usize] = &[0, 1];
        let plane1: &[usize] = &[2, 3];
        let small_cols: &[usize] = &[1, 3];
        let max_span = crate::reader::DEFAULT_READ_CHUNK_SIZE;
        let max_waste = SINGLE_GET_MAX_WASTE_BYTES;
        let unit = 1u64 << 16;

        // 1) Two fragmented multi-row partitions separated by an empty partition (0 rows)
        //    and a 1-row inline ConstantLayout singleton partition (0 disk buffers on small cols).
        let offsets = [0usize, 4096, 4096, 4097];
        let lengths = [4096u32, 0, 1, 4096];
        let total_rows = 8193u64;
        // Partition 0: [0..11u], Partition 2 (singleton): code0 at 11u..11u+64, code1 at 11u+64..11u+256,
        // small cols 1 & 3 are inline ConstantLayout with empty buffers!
        // Partition 3: [12u..23u].
        let mut infos = vec![
            make_col(
                0,
                vec![
                    make_fz_page(4096, 0, unit),
                    make_fz_page(1, 11 * unit, 64),
                    make_fz_page(4096, 12 * unit, unit),
                ],
            ),
            make_col(
                1,
                vec![
                    make_fz_page(4096, unit, unit),
                    make_const_page(1, &[]),
                    make_fz_page(4096, 13 * unit, unit),
                ],
            ),
            make_col(
                2,
                vec![
                    make_fz_page(4096, 2 * unit, 8 * unit),
                    make_fz_page(1, 11 * unit + 64, 192),
                    make_fz_page(4096, 14 * unit, 8 * unit),
                ],
            ),
            make_col(
                3,
                vec![
                    make_fz_page(4096, 10 * unit, unit),
                    make_const_page(1, &[]),
                    make_fz_page(4096, 22 * unit, unit),
                ],
            ),
        ];
        let stats = evaluate_partition_layout(
            &schema,
            &infos,
            total_rows,
            32 * unit,
            &offsets,
            &lengths,
            &[plane0, plane1],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(
            stats,
            SingleGetPartitionLayoutStats {
                nonempty_partitions: 3,
                coalesceable_partitions: 3,
                small_disk_partitions: 2,
                small_column_runs: 4,
            }
        );

        // 2) All-constant 0-buffer partition (ZeroIo) across every column in a partition:
        //    counts as coalesceable without incrementing small_disk_partitions.
        let zero_io_infos = vec![
            make_col(0, vec![make_const_page(1, &[]), make_const_page(1, &[])]),
            make_col(1, vec![make_const_page(1, &[]), make_const_page(1, &[])]),
            make_col(2, vec![make_const_page(1, &[]), make_const_page(1, &[])]),
            make_col(3, vec![make_const_page(1, &[]), make_const_page(1, &[])]),
        ];
        let zero_stats = evaluate_partition_layout(
            &schema,
            &zero_io_infos,
            2,
            0,
            &[0, 1],
            &[1, 1],
            &[plane0, plane1],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(
            zero_stats,
            SingleGetPartitionLayoutStats {
                nonempty_partitions: 2,
                coalesceable_partitions: 2,
                small_disk_partitions: 0,
                small_column_runs: 0,
            }
        );

        // 3) ConstantLayout with 1/2/3 buffers (including zero-byte rep buffer `(0, 0)`).
        let mixed_const_infos = vec![
            make_col(
                0,
                vec![
                    make_fz_page(4096, 0, unit),
                    make_const_page(1, &[(0, 0), (11 * unit, 64)]),
                ],
            ),
            make_col(
                1,
                vec![
                    make_fz_page(4096, unit, unit),
                    make_const_page(1, &[(0, 0), (11 * unit + 64, 16), (11 * unit + 80, 16)]),
                ],
            ),
            make_col(
                2,
                vec![
                    make_fz_page(4096, 2 * unit, 8 * unit),
                    make_const_page(1, &[(11 * unit + 96, 128)]),
                ],
            ),
            make_col(
                3,
                vec![
                    make_fz_page(4096, 10 * unit, unit),
                    make_const_page(1, &[(0, 0)]),
                ],
            ),
        ];
        let mixed_stats = evaluate_partition_layout(
            &schema,
            &mixed_const_infos,
            4097,
            32 * unit,
            &[0, 4096],
            &[4096, 1],
            &[plane0, plane1],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(mixed_stats.coalesceable_partitions, 2);
        assert_eq!(mixed_stats.small_disk_partitions, 2);

        // 3b) Low-dim DEEP-like 96d gap regression: ex_code = 262,080 B (< 256 KiB legacy
        //     CLOUD_GAP), yet wider than S3 block_size (64 KiB) -> small columns stay
        //     fragmented across all 4 partitions for both whole-partition and two-plane checks.
        let (sign_b, small0_b, ex_b, small1_b) = (49_140u64, 81_900u64, 262_080u64, 32_760u64);
        let deep_stride = sign_b + small0_b + ex_b + small1_b;
        let deep_infos: Vec<_> = [
            (0u64, sign_b),
            (sign_b, small0_b),
            (sign_b + small0_b, ex_b),
            (sign_b + small0_b + ex_b, small1_b),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (rel, sz))| {
            let pages: Vec<_> = (0..4u64)
                .map(|p| (4095, p * deep_stride + rel, sz))
                .collect();
            col_fz(i as u32, &pages)
        })
        .collect();
        let deep_offsets = [0usize, 4095, 8190, 12_285];
        let deep_lengths = [4095u32; 4];
        for subs in [&[plane0][..], &[plane0, plane1][..]] {
            let deep_stats = evaluate_partition_layout(
                &schema,
                &deep_infos,
                4 * 4095,
                4 * deep_stride,
                &deep_offsets,
                &deep_lengths,
                subs,
                small_cols,
                64 * 1024,
                max_span,
                max_waste,
            )
            .unwrap();
            assert_eq!(deep_stats.nonempty_partitions, 4);
            assert_eq!(deep_stats.coalesceable_partitions, 4);
            assert_eq!(deep_stats.small_disk_partitions, 4);
            // `sign_b` (49,140 B <= 64 KiB) merges adjacent `small1(p)` and `small0(p+1)`,
            // while `ex_b` (262,080 B > 64 KiB) separates `small0(p)` and `small1(p)` -> 5 runs.
            assert_eq!(deep_stats.small_column_runs, 5);
        }
        // Under a wider gap (>= ex_b), those small-column ranges collapse into 1 run.
        let deep_wide_gap = evaluate_partition_layout(
            &schema,
            &deep_infos,
            4 * 4095,
            4 * deep_stride,
            &deep_offsets,
            &deep_lengths,
            &[plane0, plane1],
            small_cols,
            ex_b,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(deep_wide_gap.small_column_runs, 1);

        // 4) Negative controls: wide gap collapses runs, sign spanning ex breaks plane 0,
        //    column-major crossing partitions returns None, bad bounds/overlap/truncation return None.
        let wide_gap = evaluate_partition_layout(
            &schema,
            &infos,
            total_rows,
            32 * unit,
            &offsets,
            &lengths,
            &[plane0, plane1],
            small_cols,
            16 * unit,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(wide_gap.small_column_runs, 1);

        let sign_spans_ex = vec![
            col_fz(0, &[(4096, 0, unit), (4096, 11 * unit, unit)]),
            col_fz(1, &[(4096, 9 * unit, unit), (4096, 20 * unit, unit)]),
            col_fz(2, &[(4096, unit, 8 * unit), (4096, 12 * unit, 8 * unit)]),
            col_fz(3, &[(4096, 10 * unit, unit), (4096, 21 * unit, unit)]),
        ];
        let bad_plane0 = evaluate_partition_layout(
            &schema,
            &sign_spans_ex,
            8192,
            32 * unit,
            &[0, 4096],
            &[4096, 4096],
            &[plane0, plane1],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(bad_plane0.coalesceable_partitions, 0);

        let col_major = vec![
            col_fz(0, &[(8192, 0, 2 * unit)]),
            col_fz(1, &[(8192, 2 * unit, 2 * unit)]),
            col_fz(2, &[(8192, 4 * unit, 16 * unit)]),
            col_fz(3, &[(8192, 20 * unit, 2 * unit)]),
        ];
        assert!(
            evaluate_partition_layout(
                &schema,
                &col_major,
                8192,
                32 * unit,
                &[0, 4096],
                &[4096, 4096],
                &[plane0, plane1],
                small_cols,
                4096,
                max_span,
                max_waste,
            )
            .is_none()
        );

        // Strict monotonic `start < file_end`, overflow, and truncation must return None.
        for bad_col2 in [
            col_fz(2, &[(8193, 2 * unit, 8 * unit)]),
            col_fz(2, &[(4096, u64::MAX, 1)]),
            col_fz(
                2,
                &[
                    (4096, unit, 8 * unit),
                    (1, 11 * unit + 64, 192),
                    (4096, 14 * unit, 8 * unit),
                ],
            ),
            col_fz(2, &[(4096, 2 * unit, 8 * unit)]),
        ] {
            infos[2] = bad_col2;
            assert!(
                evaluate_partition_layout(
                    &schema,
                    &infos,
                    total_rows,
                    32 * unit,
                    &offsets,
                    &lengths,
                    &[plane0, plane1],
                    small_cols,
                    4096,
                    max_span,
                    max_waste,
                )
                .is_none()
            );
        }

        // 5) Pass-1 exact single-page parity & plane 1 split handling.
        let plane1_no_exact = vec![
            col_fz(0, &[(4096, 0, 2 * unit), (4096, 12 * unit, 2 * unit)]),
            col_fz(
                1,
                &[(4096, 2 * unit, 2 * unit), (4096, 14 * unit, 2 * unit)],
            ),
            col_fz(
                2,
                &[
                    (2048, 4 * unit, 3 * unit),
                    (2048, 7 * unit, 3 * unit),
                    (4096, 16 * unit, 6 * unit),
                ],
            ),
            col_fz(
                3,
                &[
                    (2048, 10 * unit, unit),
                    (2048, 11 * unit, unit),
                    (4096, 22 * unit, 2 * unit),
                ],
            ),
        ];
        let with_p1 = evaluate_partition_layout(
            &schema,
            &plane1_no_exact,
            8192,
            32 * unit,
            &[0, 4096],
            &[4096, 4096],
            &[plane0, plane1],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(with_p1.coalesceable_partitions, 1);
        let p0_only = evaluate_partition_layout(
            &schema,
            &plane1_no_exact,
            8192,
            32 * unit,
            &[0, 4096],
            &[4096, 4096],
            &[plane0],
            small_cols,
            4096,
            max_span,
            max_waste,
        )
        .unwrap();
        assert_eq!(p0_only.coalesceable_partitions, 2);

        // 6) MAX_LAYOUT_BUFFERS_PER_PARTITION (64 allowed, 65 rejected).
        let schema1 = make_flat_schema(1);
        let bufs_64: Vec<(u64, u64)> = (0..64u64).map(|i| (i * 16, 16)).collect();
        let bufs_65: Vec<(u64, u64)> = (0..65u64).map(|i| (i * 16, 16)).collect();
        let ok_64 = vec![make_col(0, vec![make_page(10, &bufs_64)])];
        let bad_65 = vec![make_col(0, vec![make_page(10, &bufs_65)])];
        assert!(
            evaluate_partition_layout(
                &schema1,
                &ok_64,
                10,
                2048,
                &[0],
                &[10],
                &[&[0]],
                &[0],
                64,
                max_span,
                max_waste,
            )
            .is_some()
        );
        assert!(
            evaluate_partition_layout(
                &schema1,
                &bad_65,
                10,
                2048,
                &[0],
                &[10],
                &[&[0]],
                &[0],
                64,
                max_span,
                max_waste,
            )
            .is_none()
        );
    }

    /// Real v2.2 & v2.3 (`Planar`) files with a 1-row constant partition between
    /// two multi-row partitions verify that `single_get_partition_layout_stats`
    /// accepts both `ConstantLayout` (v2.2) and `Planar` (v2.3) pages, and that
    /// reading every partition issues `<= 1` post-open storage submission.
    #[tokio::test]
    async fn test_v22_constant_and_v23_planar_partition_layout_stats_and_reads() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let store = Arc::new(Storage::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("_rowid", DataType::UInt64, false),
            ArrowField::new("factor", DataType::Float32, false),
            ArrowField::new(
                "code",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::UInt8, true)),
                    64,
                ),
                false,
            ),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_part = |base: u64, rows: usize| -> RecordBatch {
            let ids = UInt64Array::from_iter_values(base..base + rows as u64);
            let factors = arrow_array::Float32Array::from_iter_values(
                (0..rows).map(|i| (base as f32) + (i as f32) * 0.25),
            );
            let bytes: Vec<u8> = (0..rows * 64)
                .map(|i| ((base as usize + i) & 0xff) as u8)
                .collect();
            let code = FixedSizeListArray::try_new(
                Arc::new(ArrowField::new("item", DataType::UInt8, true)),
                64,
                Arc::new(arrow_array::UInt8Array::from(bytes)),
                None,
            )
            .unwrap();
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(ids) as ArrayRef,
                    Arc::new(factors) as ArrayRef,
                    Arc::new(code) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let p0 = make_part(0, 64);
        let p1 = make_part(64, 1); // 1-row singleton -> ConstantLayout on v2.2!
        let p2 = make_part(65, 64);

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        for version in [ConcreteFileVersion::V2_2, ConcreteFileVersion::V2_3] {
            let path = dir.join(format!("const_part_{version}.lance"));
            let obj_path = ObjPath::from(path.to_str().unwrap());
            let mut writer = crate::versions::create_writer(
                version,
                store.create(&obj_path).await.unwrap(),
                lance_schema.clone(),
                FileWriterOptions::default(),
            )
            .unwrap();
            for batch in [&p0, &p1, &p2] {
                writer.prepare_for_flush();
                writer.write_batch(batch).await.unwrap();
            }
            writer.finish().await.unwrap();

            let file_size = store.size(&obj_path).await.unwrap();
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let mut reader = FileReader::try_open(
                sched
                    .open_file(&obj_path, &CachedFileSize::new(file_size))
                    .await
                    .unwrap(),
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();

            if version == ConcreteFileVersion::V2_2 {
                let p1_rowid = &reader.metadata().column_infos[0].page_infos[1];
                assert!(
                    matches!(
                        &p1_rowid.encoding,
                        PageEncoding::Structural(l) if matches!(l.layout, Some(Layout::ConstantLayout(_)))
                    ),
                    "v2.2 1-row _rowid page must use ConstantLayout, got {:?}",
                    p1_rowid.encoding
                );
                assert!(
                    p1_rowid.buffer_offsets_and_sizes.is_empty(),
                    "v2.2 1-row _rowid ConstantLayout must inline with 0 disk buffers"
                );
            } else {
                assert!(matches!(
                    reader.metadata().column_infos[0].page_infos[1].encoding,
                    PageEncoding::Planar(_)
                ));
            }

            let stats = reader
                .single_get_partition_layout_stats(
                    &[0, 64, 65],
                    &[64, 1, 64],
                    &[&[0, 1, 2]],
                    &[0, 1],
                    64,
                )
                .unwrap_or_else(|| panic!("version={version}: expected Some layout stats"));
            assert_eq!(stats.nonempty_partitions, 3, "version={version}");
            assert_eq!(stats.coalesceable_partitions, 3, "version={version}");

            let submitted = Arc::new(std::sync::Mutex::new(Vec::<Vec<Range<u64>>>::new()));
            reader.core.scheduler = Arc::new(RangeRecordingIo {
                inner: reader.core.scheduler.clone(),
                submitted: submitted.clone(),
            });

            for (range, expected) in [(0..64usize, &p0), (64..65usize, &p1), (65..129usize, &p2)] {
                submitted.lock().unwrap().clear();
                let batches: Vec<RecordBatch> = reader
                    .read_stream(
                        ReadBatchParams::Range(range.clone()),
                        64,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
                assert_eq!(&got, expected, "version={version} range={range:?}");
                let reqs = submitted.lock().unwrap().len();
                assert!(
                    reqs <= 1,
                    "version={version} range={range:?}: expected <= 1 GET, got {reqs}"
                );
            }
        }
    }

    /// Separate test for an actual payload-budgeted v2.2 `FileReader`
    /// (`has_payload_read_budget() == true`): verifies `single_get_partition_layout_stats`
    /// returns `None` (staying synchronized with `reader.rs:3452` single-GET bypass)
    /// while budgeted reads of 1-row `ConstantLayout` and multi-row partitions decode
    /// bit-exact data cleanly.
    #[tokio::test]
    async fn test_payload_budgeted_v22_reader_declines_single_get_and_decodes_constant_pages() {
        use lance_io::scheduler::PayloadReadBudget;

        #[derive(Debug)]
        struct UnlimitedTestBudget;

        impl PayloadReadBudget for UnlimitedTestBudget {
            fn reserve(&self, _bytes: u64) -> Result<Box<dyn Send + Sync>> {
                Ok(Box::new(()))
            }
        }

        let _guard = ENV_LOCK.lock().await;
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        let dir = TempStdDir::default();
        let path = dir.join("budgeted_const_v22.lance");
        let obj_path = ObjPath::from(path.to_str().unwrap());
        let store = Arc::new(Storage::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("_rowid", DataType::UInt64, false),
            ArrowField::new("factor", DataType::Float32, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_part = |base: u64, rows: usize| -> RecordBatch {
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(base..base + rows as u64)) as ArrayRef,
                    Arc::new(arrow_array::Float32Array::from_iter_values(
                        (0..rows).map(|i| (base + i as u64) as f32),
                    )) as ArrayRef,
                ],
            )
            .unwrap()
        };
        let p0 = make_part(0, 32);
        let p1 = make_part(32, 1);
        let p2 = make_part(33, 32);

        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        for batch in [&p0, &p1, &p2] {
            writer.prepare_for_flush();
            writer.write_batch(batch).await.unwrap();
        }
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_path).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let budget: Arc<dyn PayloadReadBudget> = Arc::new(UnlimitedTestBudget);

        let budgeted_reader = FileReader::try_open(
            sched
                .open_file_with_payload_read_budget(
                    &obj_path,
                    0,
                    &CachedFileSize::new(file_size),
                    budget,
                )
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        assert!(budgeted_reader.core.scheduler.has_payload_read_budget());
        assert_eq!(
            budgeted_reader.single_get_partition_layout_stats(
                &[0, 32, 33],
                &[32, 1, 32],
                &[&[0, 1]],
                &[0, 1],
                64,
            ),
            None,
            "payload-budgeted FileReader bypasses single-GET at reader.rs:3452 and must return None"
        );

        // Verify admitted budgeted reads of both ConstantLayout singleton and multi-row partitions succeed.
        let projection = ReaderProjection {
            schema: budgeted_reader.schema().clone(),
            column_indices: vec![0, 1],
        };
        for (range, expected) in [(0..32usize, &p0), (32..33usize, &p1), (33..65usize, &p2)] {
            let admitted = budgeted_reader
                .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
                .await
                .unwrap()
                .unwrap();
            let batches: Vec<RecordBatch> = admitted
                .read_stream_projected(
                    ReadBatchParams::Ranges(Arc::from([range.start as u64..range.end as u64])),
                    32,
                    1,
                    projection.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
            assert_eq!(&got, expected);
        }

        // Control: same file opened without a payload read budget returns Some(stats).
        let unbudgeted_reader = FileReader::try_open(
            sched
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(!unbudgeted_reader.core.scheduler.has_payload_read_budget());
        let stats = unbudgeted_reader
            .single_get_partition_layout_stats(&[0, 32, 33], &[32, 1, 32], &[&[0, 1]], &[0, 1], 64)
            .unwrap();
        assert_eq!(stats.nonempty_partitions, 3);
        assert_eq!(stats.coalesceable_partitions, 3);
    }
}
