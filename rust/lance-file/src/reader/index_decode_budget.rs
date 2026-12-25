// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    ops::Range,
    sync::{Arc, atomic::AtomicBool},
};

use arrow_schema::DataType;
use bytes::Bytes;
use futures::{FutureExt, future::BoxFuture};
use lance_core::{
    Error, Result, cache::LanceCache, utils::io_stats::IoStatsRecorder,
    utils::request_planner::RequestPlanner,
};
use lance_encoding::{
    EncodingsIo, SubmittedIoRequest,
    decoder::{
        PageEncoding, PageInfo, bounded_page_decode_bytes, bounded_page_ranges_decode_bytes,
    },
    encodings::logical::primitive::{FullZipScheduler, MiniBlockBuffers},
    format::metadata::{
        CompressiveEncoding, RepDefLayer, compressive_encoding::Compression,
        full_zip_layout::Details, page_layout::Layout,
    },
};

use super::{AdmittedFlatReadScope, FileReader, ReaderProjection, StructuralPageSchedulerPool};
use crate::version::ConcreteFileVersion;

#[derive(Default)]
struct PrefetchedBuffers {
    entries: Vec<(Range<u64>, Bytes)>,
    holds: Vec<Arc<dyn EncodingsIo>>,
}

impl PrefetchedBuffers {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn contains(&self, target: &Range<u64>) -> bool {
        target.is_empty()
            || self
                .entries
                .iter()
                .any(|(stored, _)| target.start >= stored.start && target.end <= stored.end)
    }

    fn slice(&self, target: Range<u64>) -> Result<Bytes> {
        if target.is_empty() {
            return Ok(Bytes::new());
        }
        for (stored, bytes) in &self.entries {
            if target.start >= stored.start && target.end <= stored.end {
                let start = (target.start - stored.start) as usize;
                let end = (target.end - stored.start) as usize;
                return Ok(bytes.slice(start..end));
            }
        }
        Err(Error::internal(format!(
            "admitted index inspection requested unprefetched byte range {target:?}"
        )))
    }

    fn into_io(self, inner: Arc<dyn EncodingsIo>) -> Arc<dyn EncodingsIo> {
        Arc::new(PrefetchedRangesIo {
            inner,
            entries: self.entries.into(),
            holds: self.holds.into(),
        })
    }
}

#[derive(Clone)]
struct PrefetchedRangesIo {
    inner: Arc<dyn EncodingsIo>,
    entries: Arc<[(Range<u64>, Bytes)]>,
    holds: Arc<[Arc<dyn EncodingsIo>]>,
}

impl std::fmt::Debug for PrefetchedRangesIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchedRangesIo")
            .field("inner", &self.inner)
            .field("prefetched_ranges", &self.entries.len())
            .finish()
    }
}

impl PrefetchedRangesIo {
    fn slice_cached(&self, target: &Range<u64>) -> Option<Bytes> {
        if target.is_empty() {
            return Some(Bytes::new());
        }
        for (stored, bytes) in self.entries.iter() {
            if target.start >= stored.start && target.end <= stored.end {
                let start = (target.start - stored.start) as usize;
                let end = (target.end - stored.start) as usize;
                return Some(bytes.slice(start..end));
            }
        }
        None
    }

    fn rewrap(&self, inner: Arc<dyn EncodingsIo>) -> Arc<dyn EncodingsIo> {
        Arc::new(Self {
            inner,
            entries: self.entries.clone(),
            holds: self.holds.clone(),
        })
    }
}

impl EncodingsIo for PrefetchedRangesIo {
    fn has_payload_read_budget(&self) -> bool {
        self.inner.has_payload_read_budget()
    }

    fn supports_whole_page_reads(&self) -> bool {
        self.inner.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        self.inner.max_iop_size()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        Some(Arc::new((
            self.inner.decode_reservation(),
            self.holds.clone(),
        )))
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(self
            .inner
            .with_decode_budget(bytes)?
            .map(|inner| self.rewrap(inner)))
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.inner.scoped_io_stats()
    }

    fn submit_request_or_sync(&self, ranges: Vec<Range<u64>>, priority: u64) -> SubmittedIoRequest {
        for range in &ranges {
            if range.start > range.end {
                return SubmittedIoRequest::Ready(
                    Err(Error::invalid_input(format!(
                        "Invalid read range {}..{}: start is after end",
                        range.start, range.end
                    ))),
                    None,
                );
            }
        }
        let mut resolved = Vec::with_capacity(ranges.len());
        for range in &ranges {
            let Some(bytes) = self.slice_cached(range) else {
                return SubmittedIoRequest::Pending(self.submit_request(ranges, priority));
            };
            resolved.push(bytes);
        }
        SubmittedIoRequest::Ready(Ok(resolved), self.decode_reservation())
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let mut results = vec![Bytes::new(); ranges.len()];
        let mut miss_indices = Vec::new();
        let mut miss_ranges = Vec::new();
        for (idx, range) in ranges.into_iter().enumerate() {
            if range.start > range.end {
                return std::future::ready(Err(Error::invalid_input(format!(
                    "Invalid read range {}..{}: start is after end",
                    range.start, range.end
                ))))
                .boxed();
            }
            if let Some(bytes) = self.slice_cached(&range) {
                results[idx] = bytes;
            } else {
                miss_indices.push(idx);
                miss_ranges.push(range);
            }
        }
        if miss_ranges.is_empty() {
            return std::future::ready(Ok(results)).boxed();
        }
        let inner = self.inner.clone();
        async move {
            let fetched = inner.submit_request(miss_ranges, priority).await?;
            for (idx, bytes) in miss_indices.into_iter().zip(fetched) {
                results[idx] = bytes;
            }
            Ok(results)
        }
        .boxed()
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        self.inner
            .with_bypass_backpressure()
            .map(|inner| self.rewrap(inner))
    }

    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn EncodingsIo>> {
        self.inner
            .with_io_stats(stats)
            .map(|inner| self.rewrap(inner))
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        self.inner
            .with_coalesce_gap(gap)
            .map(|inner| self.rewrap(inner))
    }

    fn with_request_planner(&self, planner: Arc<RequestPlanner>) -> Option<Arc<dyn EncodingsIo>> {
        self.inner
            .with_request_planner(planner)
            .map(|inner| self.rewrap(inner))
    }

    fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn EncodingsIo>> {
        self.inner
            .with_cloud_burst_coalescing()
            .map(|inner| self.rewrap(inner))
    }

    fn io_buffer_size(&self) -> Option<u64> {
        self.inner.io_buffer_size()
    }

    fn max_single_prefetch_size(&self) -> Option<u64> {
        self.inner.max_single_prefetch_size()
    }

    fn coalesce_gap(&self) -> u64 {
        self.inner.coalesce_gap()
    }
}

impl FileReader {
    /// Admit supported scalar, binary, or one-level list index pages before decoding.
    #[doc(hidden)]
    pub async fn admit_flat_index_ranges(
        &self,
        ranges: &[Range<usize>],
        projection: &ReaderProjection,
    ) -> Result<Option<Self>> {
        if !self.core.scheduler.has_payload_read_budget()
            || self.core.scheduler.decode_reservation().is_some()
            || self.core.admitted_flat_scope.is_some()
        {
            return Ok(None);
        }
        if matches!(
            self.version(),
            ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
        ) {
            return Err(unsupported_layout());
        }
        let fields = &projection.schema.fields;
        if fields.len() != projection.column_indices.len() {
            return Err(unsupported_layout());
        }
        let total_rows = ranges
            .iter()
            .try_fold(0u32, |total, range| {
                let len = range.end.checked_sub(range.start)?;
                total.checked_add(u32::try_from(len).ok()?)
            })
            .ok_or_else(unsupported_layout)?;
        // Scattered reads may hold both sorted-range representations,
        // permutation arrays and the final Arrow take indices at once.
        let per_range = (3 * std::mem::size_of::<usize>()
            + 2 * std::mem::size_of::<u32>()
            + 2 * std::mem::size_of::<Range<u64>>()) as u64;
        let max_range_count = ranges.len().max(1);
        let mut workspace = (max_range_count as u64)
            .checked_mul(per_range)
            .and_then(|bytes| {
                bytes.checked_add(u64::from(total_rows) * std::mem::size_of::<u32>() as u64)
            })
            .ok_or_else(unsupported_layout)?;
        let last_row = ranges
            .iter()
            .map(|range| range.end as u64)
            .max()
            .unwrap_or(0);
        // Admit temporary range-coalescing and per-page slice vectors before allocating them.
        let range_prep_bytes = (ranges.len() as u64)
            .checked_mul(3 * std::mem::size_of::<Range<u64>>() as u64)
            .and_then(|bytes| bytes.checked_add(256))
            .ok_or_else(unsupported_layout)?;
        let range_prep_hold = self
            .core
            .scheduler
            .with_decode_budget(range_prep_bytes)?
            .ok_or_else(unsupported_layout)?;
        let mut coalesced_ranges: Vec<Range<u64>> = ranges
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| r.start as u64..r.end as u64)
            .collect();
        coalesced_ranges.sort_by_key(|r| r.start);
        let mut disjoint_ranges: Vec<Range<u64>> = Vec::with_capacity(coalesced_ranges.len());
        for next in coalesced_ranges {
            if let Some(prev) = disjoint_ranges.last_mut()
                && prev.end >= next.start
            {
                prev.end = prev.end.max(next.end);
            } else {
                disjoint_ranges.push(next);
            }
        }

        let mut prefetched = PrefetchedBuffers::default();
        for (field, &physical) in fields.iter().zip(&projection.column_indices) {
            let (leaf, list) = match (field.logical_type.as_str(), field.children.as_slice()) {
                ("list" | "large_list", [leaf]) if leaf.children.is_empty() => (leaf, true),
                (_, []) => (field, false),
                _ => return Err(unsupported_layout()),
            };
            let data_type = match leaf.logical_type.as_str() {
                "uint32" => DataType::UInt32,
                "uint64" => DataType::UInt64,
                "float" => DataType::Float32,
                "binary" => DataType::Binary,
                "large_binary" => DataType::LargeBinary,
                _ => return Err(unsupported_layout()),
            };
            let column = self
                .metadata
                .column_infos
                .get(physical as usize)
                .ok_or_else(|| Error::invalid_input("flat index projection does not exist"))?;
            let mut start = 0u64;
            for page in column.page_infos.iter() {
                let end = start
                    .checked_add(page.num_rows)
                    .ok_or_else(unsupported_layout)?;
                let page_ranges: Vec<Range<u64>> = disjoint_ranges
                    .iter()
                    .filter_map(|range| {
                        let lo = range.start.max(start);
                        let hi = range.end.min(end);
                        (lo < hi).then(|| (lo - start)..(hi - start))
                    })
                    .collect();
                if !page_ranges.is_empty() {
                    let page_selected_rows = ranges.iter().fold(0u64, |sum, range| {
                        let lo = (range.start as u64).max(start);
                        let hi = (range.end as u64).min(end);
                        sum.saturating_add(hi.saturating_sub(lo))
                    });
                    let bytes = if list {
                        list_page_workspace(page, &data_type)?
                    } else if let Some(plain_bytes) = try_plain_page_workspace(page, &data_type)? {
                        plain_bytes
                    } else {
                        self.admit_compressed_flat_page(
                            page,
                            &data_type,
                            &page_ranges,
                            page_selected_rows,
                            &mut prefetched,
                        )
                        .await?
                    };
                    workspace = workspace
                        .checked_add(bytes)
                        .ok_or_else(unsupported_layout)?;
                }
                start = end;
                if start >= last_row {
                    break;
                }
            }
            if start < last_row {
                return Err(Error::invalid_input("flat index read exceeds the column"));
            }
        }
        let scope_bytes = (std::mem::size_of::<AdmittedFlatReadScope>() as u64)
            .checked_add(
                (disjoint_ranges.len() as u64)
                    .checked_mul(std::mem::size_of::<Range<u64>>() as u64)
                    .ok_or_else(unsupported_layout)?,
            )
            .and_then(|bytes| {
                bytes.checked_add(
                    (projection.column_indices.len() as u64)
                        .checked_mul(std::mem::size_of::<u32>() as u64)?,
                )
            })
            .ok_or_else(unsupported_layout)?;
        workspace = workspace
            .checked_add(scope_bytes)
            .ok_or_else(unsupported_layout)?;
        let mut reader = self
            .with_decode_budget(workspace)?
            .ok_or_else(unsupported_layout)?;
        let scope = Arc::new(AdmittedFlatReadScope {
            projection: projection.clone(),
            disjoint_ranges: disjoint_ranges.into_boxed_slice(),
            max_selected_rows: u64::from(total_rows),
            max_range_count,
            consumed: AtomicBool::new(false),
        });
        drop(range_prep_hold);
        let no_cache = Arc::new(LanceCache::no_cache());
        reader.core.cache = no_cache.clone();
        reader.core.options.decoder_config.cache_repetition_index = false;
        reader.core.page_pool = Arc::new(StructuralPageSchedulerPool::new_with_file_scoped_cache(
            no_cache,
        ));
        if !prefetched.is_empty() {
            let scheduler = prefetched.into_io(reader.core.scheduler.clone());
            reader = reader.with_scheduler(scheduler);
        }
        reader.core.admitted_flat_scope = Some(scope);
        Ok(Some(reader))
    }

    async fn prefetch_admitted_ranges(
        &self,
        prefetched: &mut PrefetchedBuffers,
        ranges: &[Range<u64>],
        priority: u64,
    ) -> Result<()> {
        if ranges.is_empty() || ranges.iter().all(|r| prefetched.contains(r)) {
            return Ok(());
        }
        let vec_bytes = (ranges.len() as u64)
            .checked_mul(4 * std::mem::size_of::<(Range<u64>, Bytes)>() as u64)
            .and_then(|bytes| bytes.checked_add(256))
            .ok_or_else(unsupported_layout)?;
        let vec_hold = self
            .core
            .scheduler
            .with_decode_budget(vec_bytes)?
            .ok_or_else(unsupported_layout)?;
        let mut needed: Vec<Range<u64>> = ranges
            .iter()
            .filter(|r| !prefetched.contains(r))
            .cloned()
            .collect();
        if needed.is_empty() {
            return Ok(());
        }
        needed.sort_by_key(|r| r.start);
        let mut to_fetch: Vec<Range<u64>> = Vec::with_capacity(needed.len());
        for next in needed {
            if let Some(prev) = to_fetch.last_mut()
                && prev.end >= next.start
            {
                prev.end = prev.end.max(next.end);
            } else {
                to_fetch.push(next);
            }
        }
        let total_bytes = to_fetch
            .iter()
            .try_fold(0u64, |acc, r| acc.checked_add(r.end - r.start))
            .ok_or_else(unsupported_layout)?;
        let hold = self
            .core
            .scheduler
            .with_decode_budget(total_bytes)?
            .ok_or_else(unsupported_layout)?;
        let buffers = self
            .core
            .scheduler
            .submit_request(to_fetch.clone(), priority)
            .await?;
        if buffers.len() != to_fetch.len() {
            return Err(Error::internal(
                "admitted index range read returned mismatched buffer count",
            ));
        }
        prefetched
            .entries
            .try_reserve(to_fetch.len())
            .map_err(|_| unsupported_layout())?;
        prefetched
            .holds
            .try_reserve(2)
            .map_err(|_| unsupported_layout())?;
        for (range, bytes) in to_fetch.into_iter().zip(buffers) {
            if bytes.len() as u64 != range.end - range.start {
                return Err(Error::corrupt_file_named(
                    "index_page",
                    "short read during admitted index inspection",
                ));
            }
            prefetched.entries.push((range, bytes));
        }
        prefetched.holds.push(vec_hold);
        prefetched.holds.push(hold);
        Ok(())
    }

    async fn admit_compressed_flat_page(
        &self,
        page: &PageInfo,
        data_type: &DataType,
        page_ranges: &[Range<u64>],
        page_selected_rows: u64,
        prefetched: &mut PrefetchedBuffers,
    ) -> Result<u64> {
        let PageEncoding::Structural(layout) = &page.encoding else {
            return Err(unsupported_layout());
        };
        let width = data_type.primitive_width();
        let bits = width.map(|w| w as u64 * 8);
        let all_valid = |layers: &[i32]| layers == [RepDefLayer::RepdefAllValidItem as i32];
        match &layout.layout {
            Some(Layout::MiniBlockLayout(layout))
                if layout.num_items == page.num_rows
                    && layout.rep_compression.is_none()
                    && layout.def_compression.is_none()
                    && layout.repetition_index_depth == 0
                    && all_valid(&layout.layers) =>
            {
                let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
                if buffers.num_chunks() > page.num_rows {
                    return Err(unsupported_layout());
                }
                let is_general_values = matches!(
                    layout
                        .value_compression
                        .as_ref()
                        .and_then(|codec| codec.compression.as_ref()),
                    Some(Compression::General(_))
                );
                let is_dict_plain_indices = layout.dictionary.is_some()
                    && layout
                        .value_compression
                        .as_ref()
                        .is_some_and(|codec| miniblock_values(codec, Some(32), layout.num_buffers));
                if !is_general_values && !is_dict_plain_indices {
                    return Err(unsupported_layout());
                }
                if is_general_values {
                    let (meta_start, meta_size) = buffers.chunk_metadata;
                    let meta_end = meta_start
                        .checked_add(meta_size)
                        .ok_or_else(unsupported_layout)?;
                    let mut init_ranges = [meta_start..meta_end, 0..0];
                    let mut init_len = 1usize;
                    let dict_size = if let Some((d_start, d_size)) = buffers.dictionary {
                        let d_end = d_start.checked_add(d_size).ok_or_else(unsupported_layout)?;
                        init_ranges[1] = d_start..d_end;
                        init_len = 2;
                        d_size
                    } else {
                        0
                    };
                    self.prefetch_admitted_ranges(
                        prefetched,
                        &init_ranges[..init_len],
                        page.priority,
                    )
                    .await?;
                    let meta_bytes = prefetched.slice(meta_start..meta_end)?;
                    let sizing_bytes = buffers
                        .touched_data_ranges_workspace()
                        .ok_or_else(unsupported_layout)?;
                    let sizing_hold = self
                        .core
                        .scheduler
                        .with_decode_budget(sizing_bytes)?
                        .ok_or_else(unsupported_layout)?;
                    let data_ranges =
                        buffers.touched_data_ranges(layout, meta_bytes, page_ranges)?;
                    self.prefetch_admitted_ranges(prefetched, &data_ranges, page.priority)
                        .await?;
                    let data_bytes = data_ranges
                        .iter()
                        .try_fold(0u64, |sum, r| sum.checked_add(r.end - r.start))
                        .ok_or_else(unsupported_layout)?;
                    drop((data_ranges, sizing_hold));
                    let encoded = meta_size
                        .checked_add(dict_size)
                        .and_then(|sum| sum.checked_add(data_bytes))
                        .ok_or_else(unsupported_layout)?;
                    let codec_workspace =
                        chunk_workspace(buffers.num_chunks()).ok_or_else(unsupported_layout)?;
                    let (scratch, output) = self.measure_page_with_budget(
                        data_type,
                        page,
                        page_ranges,
                        encoded,
                        prefetched,
                    )?;
                    scratch
                        .checked_add(output)
                        .and_then(|bytes| bytes.checked_add(codec_workspace))
                        .ok_or_else(unsupported_layout)
                } else {
                    let (dict_start, dict_size) =
                        buffers.dictionary.ok_or_else(unsupported_layout)?;
                    let dict_end = dict_start
                        .checked_add(dict_size)
                        .ok_or_else(unsupported_layout)?;
                    self.prefetch_admitted_ranges(
                        prefetched,
                        std::slice::from_ref(&(dict_start..dict_end)),
                        page.priority,
                    )
                    .await?;
                    let encoded = page
                        .buffer_offsets_and_sizes
                        .iter()
                        .try_fold(0u64, |total, &(_, size)| {
                            total.checked_add(size).ok_or_else(unsupported_layout)
                        })?;
                    let index_workspace = page
                        .num_rows
                        .checked_mul(std::mem::size_of::<u32>() as u64)
                        .and_then(|bytes| bytes.checked_add(chunk_workspace(buffers.num_chunks())?))
                        .ok_or_else(unsupported_layout)?;
                    let bounded_rows = page_selected_rows.min(page.num_rows).max(1);
                    let (scratch, output) = self.measure_page_with_budget(
                        data_type,
                        page,
                        std::slice::from_ref(&(0..bounded_rows)),
                        encoded,
                        prefetched,
                    )?;
                    scratch
                        .checked_add(output)
                        .and_then(|bytes| bytes.checked_add(index_workspace))
                        .ok_or_else(unsupported_layout)
                }
            }
            Some(Layout::FullZipLayout(layout))
                if layout.bits_rep == 0
                    && layout.bits_def == 0
                    && match (&layout.details, bits) {
                        (Some(Details::BitsPerValue(actual)), Some(bits)) => {
                            u64::from(*actual) == bits
                        }
                        (Some(Details::BitsPerOffset(32 | 64)), None) => true,
                        _ => false,
                    }
                    && u64::from(layout.num_items) == page.num_rows
                    && all_valid(&layout.layers)
                    && matches!(
                        layout
                            .value_compression
                            .as_ref()
                            .and_then(|codec| codec.compression.as_ref()),
                        Some(Compression::General(_))
                    ) =>
            {
                let fz_sizing_bytes = (page_ranges.len() as u64)
                    .checked_mul(4 * std::mem::size_of::<Range<u64>>() as u64)
                    .and_then(|bytes| bytes.checked_add(512))
                    .ok_or_else(unsupported_layout)?;
                let fz_sizing_hold = self
                    .core
                    .scheduler
                    .with_decode_budget(fz_sizing_bytes)?
                    .ok_or_else(unsupported_layout)?;
                let encoded = if let Some(rep_ranges) = FullZipScheduler::rep_index_prefetch_ranges(
                    &page.buffer_offsets_and_sizes,
                    page.num_rows,
                    page_ranges,
                )? {
                    self.prefetch_admitted_ranges(prefetched, &rep_ranges, page.priority)
                        .await?;
                    let val_ranges = FullZipScheduler::value_prefetch_ranges(
                        &page.buffer_offsets_and_sizes,
                        page.num_rows,
                        page_ranges,
                        |r| prefetched.slice(r),
                    )?;
                    self.prefetch_admitted_ranges(prefetched, &val_ranges, page.priority)
                        .await?;
                    rep_ranges
                        .iter()
                        .chain(val_ranges.iter())
                        .try_fold(0u64, |sum, r| sum.checked_add(r.end - r.start))
                        .ok_or_else(unsupported_layout)?
                } else {
                    let &(start, size) = page
                        .buffer_offsets_and_sizes
                        .first()
                        .ok_or_else(unsupported_layout)?;
                    let end = start.checked_add(size).ok_or_else(unsupported_layout)?;
                    self.prefetch_admitted_ranges(
                        prefetched,
                        std::slice::from_ref(&(start..end)),
                        page.priority,
                    )
                    .await?;
                    size
                };
                drop(fz_sizing_hold);
                let (scratch, output) = self.measure_page_with_budget(
                    data_type,
                    page,
                    page_ranges,
                    encoded,
                    prefetched,
                )?;
                let decode_range_workspace = (page_ranges.len() as u64)
                    .checked_mul(512)
                    .and_then(|bytes| bytes.checked_add(1024))
                    .ok_or_else(unsupported_layout)?;
                scratch
                    .checked_add(output)
                    .and_then(|bytes| bytes.checked_add(decode_range_workspace))
                    .ok_or_else(unsupported_layout)
            }
            _ => Err(unsupported_layout()),
        }
    }

    fn measure_page_with_budget(
        &self,
        data_type: &DataType,
        page: &PageInfo,
        page_ranges: &[Range<u64>],
        encoded: u64,
        prefetched: &PrefetchedBuffers,
    ) -> Result<(u64, u64)> {
        let row_bytes = data_type.primitive_width().map_or(24, |w| w as u64 + 1);
        let base_workspace = page
            .num_rows
            .saturating_mul(row_bytes)
            .saturating_mul(3)
            .saturating_add(page.num_rows.saturating_mul(24))
            .saturating_add(encoded.saturating_mul(2));
        let mut prev_trial = 0u64;
        let mut trial = base_workspace.max(1);
        loop {
            match self.core.scheduler.with_decode_budget(trial) {
                Ok(Some(guard)) => {
                    let measured = bounded_page_ranges_decode_bytes(
                        data_type,
                        page,
                        page_ranges,
                        encoded,
                        trial,
                        |range| prefetched.slice(range),
                        || Ok(()),
                    );
                    drop(guard);
                    match measured {
                        Ok(bounds) => return Ok(bounds),
                        Err(err)
                            if is_inspection_budget_error(&err, trial) && trial < u64::MAX / 4 =>
                        {
                            prev_trial = trial;
                            trial = trial.saturating_mul(4);
                        }
                        Err(err) => return Err(err),
                    }
                }
                Ok(None) => return Err(unsupported_layout()),
                Err(pool_err) => {
                    if prev_trial == 0 {
                        return Err(pool_err);
                    }
                    let mut low = prev_trial;
                    let mut high = trial;
                    for _ in 0..10 {
                        let mid = low + (high - low) / 2;
                        if mid <= low {
                            break;
                        }
                        match self.core.scheduler.with_decode_budget(mid) {
                            Ok(Some(guard)) => {
                                drop(guard);
                                low = mid;
                            }
                            _ => high = mid,
                        }
                    }
                    let Some(guard) = self.core.scheduler.with_decode_budget(low)? else {
                        return Err(unsupported_layout());
                    };
                    let measured = bounded_page_ranges_decode_bytes(
                        data_type,
                        page,
                        page_ranges,
                        encoded,
                        low,
                        |range| prefetched.slice(range),
                        || Ok(()),
                    );
                    drop(guard);
                    return match measured {
                        Ok(bounds) => Ok(bounds),
                        Err(err) if is_inspection_budget_error(&err, low) => Err(pool_err),
                        Err(err) => Err(err),
                    };
                }
            }
        }
    }
}

pub(super) fn is_inspection_budget_error(err: &Error, trial: u64) -> bool {
    let Error::Backpressure { message, .. } = err else {
        return false;
    };
    if message.contains(" bytes available") {
        return true;
    }
    if trial < (130 << 20) && message.contains("Zstd") && message.contains("window") {
        return true;
    }
    false
}

fn try_plain_page_workspace(page: &PageInfo, data_type: &DataType) -> Result<Option<u64>> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return Err(unsupported_layout());
    };
    let width = data_type.primitive_width();
    let bits = width.map(|width| width as u64 * 8);
    let all_valid = |layers: &[i32]| layers == [RepDefLayer::RepdefAllValidItem as i32];
    let codec_workspace = match &layout.layout {
        Some(Layout::MiniBlockLayout(layout))
            if layout.num_items == page.num_rows
                && layout.rep_compression.is_none()
                && layout.def_compression.is_none()
                && layout.dictionary.is_none()
                && layout.repetition_index_depth == 0
                && all_valid(&layout.layers)
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| miniblock_values(codec, bits, layout.num_buffers)) =>
        {
            let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
            if buffers.num_chunks() > page.num_rows {
                return Err(unsupported_layout());
            }
            // Plain RLE expands into one fixed-width value per advertised
            // item. Its run values and u8 lengths are views of the input.
            let inflated = if layout.num_buffers == 2 {
                page.num_rows.checked_mul(width.unwrap_or_default() as u64)
            } else {
                Some(0)
            };
            chunk_workspace(buffers.num_chunks())
                .and_then(|bytes| bytes.checked_add(inflated?))
                .ok_or_else(unsupported_layout)?
        }
        Some(Layout::FullZipLayout(layout))
            if layout.bits_rep == 0
                && layout.bits_def == 0
                && match (&layout.details, bits) {
                    (Some(Details::BitsPerValue(actual)), Some(bits)) => u64::from(*actual) == bits,
                    (Some(Details::BitsPerOffset(32 | 64)), None) => true,
                    _ => false,
                }
                && u64::from(layout.num_items) == page.num_rows
                && all_valid(&layout.layers)
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| plain_codec(codec, bits)) =>
        {
            0
        }
        Some(Layout::ConstantLayout(layout))
            if layout.num_rep_values == 0
                && layout.num_def_values == 0
                && all_valid(&layout.layers)
                && match width {
                    Some(width) => layout
                        .inline_value
                        .as_ref()
                        .is_some_and(|value| value.len() == width),
                    None => {
                        layout.inline_value.is_none() && page.buffer_offsets_and_sizes.len() == 1
                    }
                } =>
        {
            0
        }
        _ => return Ok(None),
    };

    let encoded = page
        .buffer_offsets_and_sizes
        .iter()
        .try_fold(0u64, |total, &(_, size)| {
            total.checked_add(size).ok_or_else(unsupported_layout)
        })?;
    // The existing page bound can size these codecs without fetching
    // payload. Size the entire page because codec
    // initialization is not proportional to the selected row count.
    let (scratch, output) = bounded_page_decode_bytes(
        data_type,
        page,
        0..page.num_rows,
        encoded,
        u64::MAX,
        |_| Err(unsupported_layout()),
        || Ok(()),
    )?;
    let total = scratch
        .checked_add(output)
        .and_then(|bytes| bytes.checked_add(codec_workspace))
        .ok_or_else(unsupported_layout)?;
    Ok(Some(total))
}

fn list_page_workspace(page: &PageInfo, data_type: &DataType) -> Result<u64> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return Err(unsupported_layout());
    };
    let width = data_type.primitive_width().map(|bytes| bytes as u64);
    let encoded = page
        .buffer_offsets_and_sizes
        .iter()
        .try_fold(0u64, |total, &(_, size)| {
            total.checked_add(size).ok_or_else(unsupported_layout)
        })?;
    let (events, chunks, values_bytes) = match layout.layout.as_ref() {
        Some(Layout::MiniBlockLayout(layout))
            if layout.dictionary.is_none()
                && layout.repetition_index_depth <= 1
                && layout.num_buffers <= 2
                && layout.rep_compression.as_ref().is_none_or(plain_levels)
                && layout.def_compression.as_ref().is_none_or(plain_levels)
                && layout.value_compression.as_ref().is_some_and(|codec| {
                    miniblock_values(codec, width.map(|width| width * 8), layout.num_buffers)
                }) =>
        {
            let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
            if buffers.num_chunks() > layout.num_items {
                return Err(unsupported_layout());
            }
            (layout.num_items, buffers.num_chunks(), encoded)
        }
        Some(Layout::FullZipLayout(layout))
            if layout.bits_rep <= 16
                && layout.bits_def <= 16
                && layout.num_visible_items <= layout.num_items
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| plain_codec(codec, width.map(|width| width * 8))) =>
        {
            (u64::from(layout.num_items), 1, encoded)
        }
        Some(Layout::ConstantLayout(layout))
            if layout.rep_compression.as_ref().is_none_or(plain_levels)
                && layout.def_compression.as_ref().is_none_or(plain_levels) =>
        {
            let events = page
                .num_rows
                .max(layout.num_rep_values)
                .max(layout.num_def_values);
            // The decoder can repeat an out-of-line variable-width scalar for
            // every visible leaf. Charging the whole page for each value
            // also covers the encoded scalar buffers and their offsets.
            let values = width
                .map_or_else(
                    || encoded.checked_mul(events),
                    |width| width.checked_mul(events),
                )
                .ok_or_else(unsupported_layout)?;
            (events, 1, values)
        }
        _ => return Err(unsupported_layout()),
    };
    // The list decoder keeps repetition/definition arrays, child offsets,
    // validity and decoded values while materializing Arrow output. Count
    // the entire physical page, including overlapping decode, split, and
    // assembled buffers. Binary child values use 64-bit offsets.
    let leaf_width = width.unwrap_or(8);
    let value_buffers = events
        .checked_mul(leaf_width + 1)
        .and_then(|bytes| bytes.checked_add(values_bytes))
        .and_then(|bytes| bytes.checked_mul(6));
    let levels = events.checked_mul(6 * (2 * std::mem::size_of::<u16>() as u64 + 8));
    let list_offsets = page
        .num_rows
        .checked_add(1)
        .and_then(|len| len.checked_mul(6 * 9));
    let chunk_index = chunk_workspace(chunks);
    [
        value_buffers,
        levels,
        list_offsets,
        chunk_index,
        encoded.checked_mul(2),
    ]
    .into_iter()
    .try_fold(0u64, |total, bytes| total.checked_add(bytes?))
    .ok_or_else(unsupported_layout)
}

fn plain_levels(codec: &CompressiveEncoding) -> bool {
    plain_codec(codec, Some(16)) || plain_rle(codec, 16)
}

fn miniblock_values(codec: &CompressiveEncoding, bits: Option<u64>, buffers: u64) -> bool {
    (buffers == 1 && plain_codec(codec, bits))
        || (buffers == 2 && bits.is_some_and(|bits| plain_rle(codec, bits)))
}

fn plain_rle(codec: &CompressiveEncoding, bits: u64) -> bool {
    let Some(Compression::Rle(rle)) = &codec.compression else {
        return false;
    };
    let flat = |codec: Option<&CompressiveEncoding>, bits| {
        matches!(codec.and_then(|codec| codec.compression.as_ref()),
            Some(Compression::Flat(flat)) if flat.bits_per_value == bits)
    };
    flat(rle.values.as_deref(), bits) && flat(rle.run_lengths.as_deref(), 8)
}

fn chunk_workspace(chunks: u64) -> Option<u64> {
    // Range and item descriptors, chunk instructions and per-buffer views can
    // coexist while a mini-block is scheduled and decoded.
    chunks.checked_mul(12 * std::mem::size_of::<u64>() as u64)
}

fn plain_codec(codec: &CompressiveEncoding, bits: Option<u64>) -> bool {
    match (&codec.compression, bits) {
        (Some(Compression::Flat(flat)), Some(bits)) => flat.bits_per_value == bits,
        (Some(Compression::InlineBitpacking(packed)), Some(bits)) => {
            packed.uncompressed_bits_per_value == bits
        }
        (Some(Compression::OutOfLineBitpacking(packed)), Some(bits)) => {
            packed.uncompressed_bits_per_value == bits
                && packed
                    .compressed_bits_per_value
                    .is_some_and(|width| width <= bits)
        }
        (Some(Compression::Constant(value)), Some(bits)) => value
            .value
            .as_ref()
            .is_some_and(|value| value.len() as u64 == bits / 8),
        (Some(Compression::Variable(variable)), None) => matches!(
            variable.offsets.as_deref().and_then(|codec| codec.compression.as_ref()),
            Some(Compression::Flat(flat)) if matches!(flat.bits_per_value, 32 | 64)
        ),
        _ => false,
    }
}

fn unsupported_layout() -> Error {
    Error::backpressure("cannot size the flat index page before decoding")
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
    };

    use arrow_array::{
        Array, ArrayRef, LargeBinaryArray, RecordBatch, RecordBatchIterator, UInt32Array,
        cast::AsArray, types::UInt32Type,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance_encoding::{
        constants::{
            COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
            STRUCTURAL_ENCODING_MINIBLOCK,
        },
        decoder::{DecoderPlugins, FilterExpression},
    };
    use lance_io::{
        ReadBatchParams,
        scheduler::{PayloadReadBudget, ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };

    use super::*;
    use crate::{
        reader::FileReaderOptions,
        testing::{FsFixture, write_lance_file},
        writer::FileWriterOptions,
    };

    #[derive(Debug)]
    struct CountingBudget {
        limit: u64,
        used: Arc<AtomicU64>,
    }

    struct BudgetLease {
        bytes: u64,
        used: Arc<AtomicU64>,
    }

    impl Drop for BudgetLease {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::SeqCst);
        }
    }

    impl CountingBudget {
        fn new(limit: u64) -> Arc<Self> {
            Arc::new(Self {
                limit,
                used: Arc::new(AtomicU64::new(0)),
            })
        }

        fn used(&self) -> u64 {
            self.used.load(Ordering::SeqCst)
        }
    }

    impl PayloadReadBudget for CountingBudget {
        fn reserve(&self, bytes: u64) -> Result<Box<dyn Send + Sync>> {
            let mut cur = self.used.load(Ordering::SeqCst);
            loop {
                let next = cur
                    .checked_add(bytes)
                    .filter(|&next| next <= self.limit)
                    .ok_or_else(|| Error::backpressure("test payload budget exhausted"))?;
                match self
                    .used
                    .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
                {
                    Ok(_) => {
                        return Ok(Box::new(BudgetLease {
                            bytes,
                            used: self.used.clone(),
                        }));
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    #[tokio::test]
    async fn admits_dictionary_encoded_miniblock_uint32_index_page() {
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_num_tokens",
            DataType::UInt32,
            false,
        )]));
        // Low cardinality (16 distinct values across 8192 rows) triggers V2.2
        // MiniBlock dictionary encoding with LZ4 dictionary compression.
        let values: Vec<u32> = (0..8192_u32).map(|i| 100 + (i % 16) * 7).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let budget = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected structural page");
        };
        let Some(Layout::MiniBlockLayout(mb)) = &layout.layout else {
            panic!("expected miniblock page");
        };
        assert!(mb.dictionary.is_some(), "expected dictionary encoding");

        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[100..220], &projection)
            .await
            .unwrap()
            .unwrap();
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Range(100..220),
                120,
                1,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        let col = batches[0].column(0).as_primitive::<UInt32Type>();
        assert_eq!(col.values(), &values[100..220]);
        drop(reader);
        drop(admitted);
        assert!(
            budget.used() > 0,
            "batch must retain decode reservation until drop"
        );
        drop(batches);
        assert_eq!(budget.used(), 0);

        // Verify tight budget opens metadata (~64 KiB) but refuses 8192-row decode before decoding.
        let tight = CountingBudget::new(128 * 1024);
        let tight_file = scan
            .open_file_with_payload_read_budget(&fs.tmp_path, 0, &CachedFileSize::unknown(), tight)
            .await
            .unwrap();
        let tight_reader = FileReader::try_open(
            tight_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(
            tight_reader
                .admit_flat_index_ranges(&[0..8192], &projection)
                .await
                .unwrap_err()
                .is_backpressure()
        );
    }

    #[tokio::test]
    async fn admits_zstd_fullzip_large_binary_scattered_ranges_without_full_page_read() {
        let fs = FsFixture::default();
        let mut meta = HashMap::new();
        meta.insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_FULLZIP.to_owned(),
        );
        meta.insert(COMPRESSION_META_KEY.to_owned(), "zstd".to_owned());
        let schema = Arc::new(Schema::new(vec![
            Field::new("_compressed_position", DataType::LargeBinary, false).with_metadata(meta),
        ]));
        let payloads: Vec<Vec<u8>> = (0..64_u64)
            .map(|row| {
                let mut state = row.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                (0..16 * 1024)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from_iter_values(&payloads)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let budget = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected structural page");
        };
        assert!(matches!(layout.layout, Some(Layout::FullZipLayout(_))));

        let before = scan.stats();
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[5..6, 42..43], &projection)
            .await
            .unwrap()
            .unwrap();
        let sorted_ranges: Arc<[Range<u64>]> = Arc::from([5..6, 42..43]);
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Ranges(sorted_ranges),
                2,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let after = scan.stats();
        // Ensure we read only the two selected rows' slices rather than all 64 rows.
        let full_data_bytes = page.buffer_offsets_and_sizes[0].1;
        assert!(
            after.bytes_read - before.bytes_read < full_data_bytes / 4,
            "expected selective range read, read {} of {} bytes",
            after.bytes_read - before.bytes_read,
            full_data_bytes
        );
        let col = batches[0].column(0).as_binary::<i64>();
        assert_eq!(col.value(0), payloads[5].as_slice());
        assert_eq!(col.value(1), payloads[42].as_slice());
        drop((reader, admitted, batches));
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn refuses_general_miniblock_sizing_scratch_when_budget_covers_metadata_only() {
        let fs = FsFixture::default();
        let mut meta = HashMap::new();
        meta.insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_owned(),
        );
        meta.insert(COMPRESSION_META_KEY.to_owned(), "zstd".to_owned());
        let schema = Arc::new(Schema::new(vec![
            Field::new("_compressed_position", DataType::LargeBinary, false).with_metadata(meta),
        ]));
        let payloads: Vec<Vec<u8>> = (0..2_048_u64)
            .map(|row| {
                let mut state = row.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                (0..128)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from_iter_values(&payloads)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let inspect_budget = CountingBudget::new(16 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let inspect_file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                inspect_budget.clone(),
            )
            .await
            .unwrap();
        let inspect_reader = FileReader::try_open(
            inspect_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let open_retained = inspect_budget.used();
        let page = &inspect_reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected structural page");
        };
        let Some(Layout::MiniBlockLayout(mb)) = &layout.layout else {
            panic!("expected miniblock page");
        };
        assert!(matches!(
            mb.value_compression
                .as_ref()
                .and_then(|c| c.compression.as_ref()),
            Some(Compression::General(_))
        ));
        let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, mb).unwrap();
        assert!(buffers.num_chunks() > 1, "expected multi-chunk miniblock");
        let meta_size = buffers.chunk_metadata.1;
        let sizing_bytes = buffers.touched_data_ranges_workspace().unwrap();
        let projection = ReaderProjection {
            schema: inspect_reader.schema().clone(),
            column_indices: vec![0],
        };
        drop(inspect_reader);
        assert_eq!(inspect_budget.used(), 0);

        // 1. Scattered range preparation itself must be refused before allocating range vectors.
        let zero_cap = open_retained + 64 * 1024;
        let zero_headroom = CountingBudget::new(zero_cap);
        let zero_file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                zero_headroom.clone(),
            )
            .await
            .unwrap();
        let zero_reader = FileReader::try_open(
            zero_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let zero_sponge = zero_headroom
            .reserve((zero_cap - zero_headroom.used()) - 64)
            .unwrap();
        let scattered: Vec<Range<usize>> = (0..128).map(|i| (i * 4)..(i * 4 + 1)).collect();
        let before_zero = scan.stats();
        assert!(
            zero_reader
                .admit_flat_index_ranges(&scattered, &projection)
                .await
                .unwrap_err()
                .is_backpressure()
        );
        assert_eq!(scan.stats().iops - before_zero.iops, 0);
        drop((zero_sponge, zero_reader));
        assert_eq!(zero_headroom.used(), 0);

        // 2. Allow file open, 2-range prep scratch, and chunk_metadata prefetch,
        //    but disallow the chunk-index sizing scratch (`sizing_bytes`).
        let ranges = [0..4, 1_500..1_504];
        let range_prep = (ranges.len() as u64) * 3 * std::mem::size_of::<Range<u64>>() as u64 + 256;
        let (init_count, dict_bytes) = match buffers.dictionary {
            Some((_, d_size)) => (2u64, d_size),
            None => (1u64, 0u64),
        };
        let init_vec = init_count * 4 * std::mem::size_of::<(Range<u64>, Bytes)>() as u64 + 256;
        let init_payload = meta_size + dict_bytes;
        // `prefetch_admitted_ranges` holds `init_payload` while `submit_admitted_request`
        // reserves `3 * init_payload` (`2 * physical + logical`), totaling `4 * init_payload`
        // with zero headroom left for `sizing_bytes`.
        let metadata_phase_peak = range_prep + init_vec + 4 * init_payload;
        assert!(sizing_bytes > 0);
        let metadata_only_limit = open_retained + metadata_phase_peak;
        let meta_only_budget = CountingBudget::new(metadata_only_limit + 64 * 1024);
        let meta_file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                meta_only_budget.clone(),
            )
            .await
            .unwrap();
        let meta_reader = FileReader::try_open(
            meta_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let current_free = (metadata_only_limit + 64 * 1024) - meta_only_budget.used();
        let pin_sponge = meta_only_budget
            .reserve(current_free - metadata_phase_peak)
            .unwrap();
        let before_meta = scan.stats();
        assert!(
            meta_reader
                .admit_flat_index_ranges(&ranges, &projection)
                .await
                .unwrap_err()
                .is_backpressure()
        );
        let after_meta = scan.stats();
        // Raw chunk_metadata (and optional dict) was prefetched, and rejection occurred before any chunk_data read.
        assert_eq!(after_meta.bytes_read - before_meta.bytes_read, init_payload);
        drop((pin_sponge, meta_reader));
        assert_eq!(meta_only_budget.used(), 0);
    }

    #[tokio::test]
    async fn admits_and_bounds_fullzip_alternating_singleton_ranges() {
        let fs = FsFixture::default();
        let mut meta = HashMap::new();
        meta.insert(
            STRUCTURAL_ENCODING_META_KEY.to_owned(),
            STRUCTURAL_ENCODING_FULLZIP.to_owned(),
        );
        meta.insert(COMPRESSION_META_KEY.to_owned(), "zstd".to_owned());
        let schema = Arc::new(Schema::new(vec![
            Field::new("payload", DataType::LargeBinary, false).with_metadata(meta),
        ]));
        let payloads: Vec<Vec<u8>> = (0..512_u64)
            .map(|row| {
                let mut state = row.wrapping_mul(0x517C_C1B7_2722_0A95).wrapping_add(1);
                (0..96)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from_iter_values(&payloads)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let alternating: Vec<Range<usize>> = (0..256).map(|i| (i * 2)..(i * 2 + 1)).collect();

        // 1. Refuse before any data read when budget lacks scattered-range sizing workspace.
        let tight = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let tight_file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                tight.clone(),
            )
            .await
            .unwrap();
        let tight_reader = FileReader::try_open(
            tight_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let projection = ReaderProjection {
            schema: tight_reader.schema().clone(),
            column_indices: vec![0],
        };
        let range_prep =
            (alternating.len() as u64) * 3 * std::mem::size_of::<Range<u64>>() as u64 + 256;
        // Leave enough for `range_prep`, not enough for `fz_sizing_bytes` (`64 * 256 + 512`).
        let sponge = tight
            .reserve((8 << 20) - tight.used() - range_prep - 128)
            .unwrap();
        let before_refuse = scan.stats();
        assert!(
            tight_reader
                .admit_flat_index_ranges(&alternating, &projection)
                .await
                .unwrap_err()
                .is_backpressure()
        );
        assert_eq!(scan.stats().iops - before_refuse.iops, 0);
        drop((sponge, tight_reader));
        assert_eq!(tight.used(), 0);

        // 2. Succeed with exact values and clean release under sufficient budget.
        let ample = CountingBudget::new(16 << 20);
        let ample_file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                ample.clone(),
            )
            .await
            .unwrap();
        let ample_reader = FileReader::try_open(
            ample_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let admitted = ample_reader
            .admit_flat_index_ranges(&alternating, &projection)
            .await
            .unwrap()
            .expect("admitted reader");
        let sorted_u64: Vec<Range<u64>> = alternating
            .iter()
            .map(|r| (r.start as u64)..(r.end as u64))
            .collect();
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Ranges(sorted_u64.into()),
                256,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let col = batches[0].column(0).as_binary::<i64>();
        assert_eq!(col.len(), 256);
        for i in 0..256 {
            assert_eq!(col.value(i), payloads[i * 2].as_slice());
        }
        drop((batches, admitted, ample_reader));
        assert_eq!(ample.used(), 0);
    }

    #[tokio::test]
    async fn admits_scattered_ranges_across_multiple_pages() {
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_num_tokens",
            DataType::UInt32,
            false,
        )]));
        let batch0 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..512_u32)) as ArrayRef],
        )
        .unwrap();
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(512..1024_u32)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch0), Ok(batch1)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions {
                data_cache_bytes: Some(1024),
                ..Default::default()
            },
        )
        .await;

        let budget = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(
            reader.metadata().column_infos[0].page_infos.len() >= 2,
            "expected multi-page column"
        );
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let ranges = [2..4, 600..603];
        let admitted = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap()
            .expect("admitted multi-page reader");
        let ranges_u64: Vec<Range<u64>> = ranges
            .iter()
            .map(|r| (r.start as u64)..(r.end as u64))
            .collect();
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Ranges(ranges_u64.into()),
                16,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let values: Vec<u32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<UInt32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(values, vec![2, 3, 600, 601, 602]);
        drop((batches, admitted, reader));
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn opens_admitted_file_with_extension_field_and_non_utf8_metadata() {
        use byteorder::{ByteOrder, LittleEndian, WriteBytesExt};
        use lance_arrow::ARROW_EXT_NAME_KEY;
        use prost::Message;

        let fs = FsFixture::default();
        let mut field_meta = HashMap::new();
        field_meta.insert(
            ARROW_EXT_NAME_KEY.to_owned(),
            "lance.test.ext_u32".to_owned(),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::UInt32, false).with_metadata(field_meta),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..128_u32)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        // Patch raw non-UTF-8 byte values into both Schema.metadata and Field.metadata.
        let orig = fs.storage.read_one_all(&fs.tmp_path).await.unwrap();
        let footer = FileReader::decode_footer(&orig).unwrap();
        let gbo_slice = orig.slice(
            footer.global_buff_offsets_start as usize..(orig.len() - crate::reader::FOOTER_LEN),
        );
        let mut gbo = FileReader::do_decode_gbo_table(&gbo_slice, &footer).unwrap();
        let old_schema_pos = gbo[0].position as usize;
        let old_schema_end = old_schema_pos + gbo[0].size as usize;
        let mut descriptor =
            crate::format::pb::FileDescriptor::decode(&orig[old_schema_pos..old_schema_end])
                .unwrap();
        let pb_schema = descriptor.schema.as_mut().unwrap();
        assert_eq!(pb_schema.fields[0].extension_name, "lance.test.ext_u32");
        pb_schema
            .metadata
            .insert("raw_schema".to_owned(), vec![0xff, 0xfe, 0x80]);
        pb_schema.fields[0]
            .metadata
            .insert("raw_field".to_owned(), vec![0xc0, 0xaf]);
        let new_schema_bytes = descriptor.encode_to_vec();
        let delta = new_schema_bytes.len() as i64 - gbo[0].size as i64;
        let shift = |pos: u64| (pos as i64 + delta) as u64;
        gbo[0].size = new_schema_bytes.len() as u64;
        for buf in gbo.iter_mut().skip(1) {
            buf.position = shift(buf.position);
        }

        let mut patched = Vec::new();
        patched.extend_from_slice(&orig[..old_schema_pos]);
        patched.extend_from_slice(&new_schema_bytes);
        patched.extend_from_slice(&orig[old_schema_end..footer.column_meta_offsets_start as usize]);
        let old_cmo = &orig
            [footer.column_meta_offsets_start as usize..footer.global_buff_offsets_start as usize];
        for entry in old_cmo.as_chunks::<16>().0 {
            let pos = LittleEndian::read_u64(&entry[..8]);
            let len = LittleEndian::read_u64(&entry[8..]);
            patched.write_u64::<LittleEndian>(shift(pos)).unwrap();
            patched.write_u64::<LittleEndian>(len).unwrap();
        }
        let new_gbo_start = patched.len() as u64;
        for buf in &gbo {
            patched.write_u64::<LittleEndian>(buf.position).unwrap();
            patched.write_u64::<LittleEndian>(buf.size).unwrap();
        }
        patched
            .write_u64::<LittleEndian>(shift(footer.column_meta_start))
            .unwrap();
        patched
            .write_u64::<LittleEndian>(shift(footer.column_meta_offsets_start))
            .unwrap();
        patched.write_u64::<LittleEndian>(new_gbo_start).unwrap();
        patched
            .write_u32::<LittleEndian>(footer.num_global_buffers)
            .unwrap();
        patched
            .write_u32::<LittleEndian>(footer.num_columns)
            .unwrap();
        patched
            .write_u16::<LittleEndian>(footer.major_version)
            .unwrap();
        patched
            .write_u16::<LittleEndian>(footer.minor_version)
            .unwrap();
        patched.extend_from_slice(crate::format::MAGIC);

        let patched_path = lance_core::utils::tempfile::TempObjFile::default();
        fs.storage.put(&patched_path, &patched).await.unwrap();

        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let ordinary_file = scan
            .open_file(&patched_path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let ordinary_reader = FileReader::try_open(
            ordinary_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let budget = CountingBudget::new(8 << 20);
        let budgeted_file = scan
            .open_file_with_payload_read_budget(
                &patched_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let budgeted_reader = FileReader::try_open(
            budgeted_file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(budgeted_reader.schema(), ordinary_reader.schema());
        assert_eq!(
            budgeted_reader.schema().metadata,
            ordinary_reader.schema().metadata
        );
        assert_eq!(
            budgeted_reader.schema().fields[0].extension_name(),
            Some("lance.test.ext_u32")
        );

        let projection = ReaderProjection {
            schema: budgeted_reader.schema().clone(),
            column_indices: vec![0],
        };
        assert!(
            ordinary_reader
                .admit_flat_index_ranges(&[10..20], &projection)
                .await
                .unwrap()
                .is_none(),
            "unbudgeted reader must return Ok(None)"
        );
        let admitted = budgeted_reader
            .admit_flat_index_ranges(&[10..20], &projection)
            .await
            .unwrap()
            .expect("admitted reader");
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Range(10..20),
                16,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let values = batches[0].column(0).as_primitive::<UInt32Type>().values();
        assert_eq!(values, &(10..20_u32).collect::<Vec<_>>()[..]);
        drop((batches, admitted, budgeted_reader, ordinary_reader));
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn enforces_admitted_projection_ranges_and_single_consumption() {
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("col_a", DataType::UInt32, false),
            Field::new("col_b", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(0..512_u32)) as ArrayRef,
                Arc::new(UInt32Array::from_iter_values(1000..1512_u32)) as ArrayRef,
            ],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let budget = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let proj_a = ReaderProjection {
            schema: Arc::new(reader.schema().project(&["col_a"]).unwrap()),
            column_indices: vec![0],
        };
        let proj_b = ReaderProjection {
            schema: Arc::new(reader.schema().project(&["col_b"]).unwrap()),
            column_indices: vec![1],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[100..160, 160..220], &proj_a)
            .await
            .unwrap()
            .expect("admitted reader");

        assert!(admitted.with_decode_budget(1024).unwrap().is_none());
        assert!(
            admitted
                .admit_flat_index_ranges(&[100..220], &proj_a)
                .await
                .unwrap()
                .is_none()
        );

        let before = scan.stats();
        // Mismatched column projection and full-schema base projection must be rejected.
        assert!(
            admitted
                .read_stream_projected(
                    ReadBatchParams::Range(100..220),
                    120,
                    1,
                    proj_b,
                    FilterExpression::no_filter(),
                )
                .await
                .err()
                .expect("wrong projection")
                .is_backpressure()
        );
        assert!(
            admitted
                .read_stream(
                    ReadBatchParams::Range(100..220),
                    120,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .err()
                .expect("base projection mismatch")
                .is_backpressure()
        );
        // Out-of-bounds ranges, excess range count, excess duplicate rows, Indices, and ByteViews must fail.
        for bad_params in [
            ReadBatchParams::Range(99..220),
            ReadBatchParams::Range(100..221),
            ReadBatchParams::RangeFull,
            ReadBatchParams::Ranges(Arc::from([100..110, 120..130, 140..150])),
            ReadBatchParams::Ranges(Arc::from([100..220, 100..220])),
            ReadBatchParams::Indices(UInt32Array::from(vec![100, 101])),
        ] {
            assert!(
                admitted
                    .read_stream_projected(
                        bad_params,
                        120,
                        1,
                        proj_a.clone(),
                        FilterExpression::no_filter(),
                    )
                    .await
                    .err()
                    .expect("unadmitted params")
                    .is_backpressure()
            );
        }
        assert!(
            admitted
                .read_stream_with_byte_views(
                    ReadBatchParams::Range(100..220),
                    120,
                    1,
                    Some(proj_a.clone()),
                    FilterExpression::no_filter(),
                )
                .await
                .err()
                .expect("byte views")
                .is_backpressure()
        );
        assert!(
            admitted
                .read_stream_projected_blocking(
                    ReadBatchParams::Range(0..512),
                    120,
                    Some(proj_a.clone()),
                    FilterExpression::no_filter(),
                )
                .err()
                .expect("blocking wider range")
                .is_backpressure()
        );
        assert_eq!(scan.stats().iops - before.iops, 0);

        // The admitted coalesced read succeeds once, and any second read on the reader or a clone fails.
        let cloned = admitted.clone();
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Range(100..220),
                120,
                1,
                proj_a.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches[0].column(0).as_primitive::<UInt32Type>().values(),
            &(100..220_u32).collect::<Vec<_>>()[..]
        );
        assert!(
            cloned
                .read_stream_projected(
                    ReadBatchParams::Range(100..220),
                    120,
                    1,
                    proj_a,
                    FilterExpression::no_filter(),
                )
                .await
                .err()
                .expect("second read must fail")
                .is_backpressure()
        );
        drop((batches, cloned, admitted, reader));
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn releases_admitted_flat_reservation_when_stream_cancelled_mid_read() {
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "tokens",
            DataType::UInt32,
            false,
        )]));
        let batch0 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..512_u32)) as ArrayRef],
        )
        .unwrap();
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(512..1024_u32)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch0), Ok(batch1)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions {
                data_cache_bytes: Some(1024),
                ..Default::default()
            },
        )
        .await;

        let budget = CountingBudget::new(8 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[0..1024], &projection)
            .await
            .unwrap()
            .expect("admitted reader");
        let mut stream = admitted
            .read_stream_projected(
                ReadBatchParams::Range(0..1024),
                64,
                2,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let first = stream.try_next().await.unwrap().expect("first batch");
        assert_eq!(first.num_rows(), 64);
        // Cancel the multi-batch stream and drop the readers while keeping `first` alive.
        drop((stream, admitted, reader));
        assert!(
            budget.used() > 0,
            "live batch must hold reservation after stream drop"
        );
        drop(first);
        for _ in 0..50 {
            if budget.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn cancels_admitted_large_dictionary_file_read_through_scheduler_context_and_request_batch()
     {
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "dict_payload",
            DataType::LargeBinary,
            false,
        )]));
        // 512 distinct incompressible 64-byte payloads across 16,384 rows produce a
        // V2.2 MiniBlock dictionary page whose compressed dictionary exceeds 16 KiB
        // (`ASYNC_DICTIONARY_DECODE_MIN_BYTES`), forcing `MiniBlockScheduler::init_from_buffers`
        // onto `spawn_cpu` via `FileReader` -> `SchedulerContext` -> `RequestBatch`.
        let dict_entries: Vec<Vec<u8>> = (0..512_u64)
            .map(|entry| {
                let mut state = entry.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(17);
                (0..64)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&[u8]> = (0..16_384_usize)
            .map(|i| dict_entries[i % dict_entries.len()].as_slice())
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from(rows)) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let budget = CountingBudget::new(32 << 20);
        let scan = ScanScheduler::new(
            fs.storage.clone(),
            SchedulerConfig::max_bandwidth(&fs.storage),
        );
        let file = scan
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected structural page");
        };
        let Some(Layout::MiniBlockLayout(mb)) = &layout.layout else {
            panic!("expected miniblock page");
        };
        let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, mb).unwrap();
        let (_, dict_bytes) = buffers.dictionary.expect("expected dictionary buffer");
        assert!(
            dict_bytes >= 16 * 1024,
            "expected >= 16 KiB compressed dictionary for spawn_cpu path, got {dict_bytes}"
        );

        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[100..220], &projection)
            .await
            .unwrap()
            .expect("admitted reader");

        // Verify `SchedulerContext` / `RequestBatch` constructed over the admitted `FileReader`
        // scheduler preserves all three reservation-aware capabilities (`has_payload_read_budget`,
        // `decode_reservation`, and `with_decode_budget`) and keeps the `CountingBudget` charge
        // alive even after the `FileReader` handles drop.
        let ctx = lance_encoding::decoder::SchedulerContext::new(
            admitted.core.scheduler.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        assert!(ctx.io().has_payload_read_budget());
        let batch_reservation = ctx
            .io()
            .decode_reservation()
            .expect("RequestBatch must propagate FileReader decode_reservation");
        let rebudgeted = ctx
            .io()
            .with_decode_budget(1024)
            .unwrap()
            .expect("RequestBatch must propagate with_decode_budget");
        assert!(rebudgeted.has_payload_read_budget());
        drop(rebudgeted);

        // Start the `FileReader` read through `ReusableStructuralScheduler` -> `SchedulerContext`
        // -> `RequestBatch` -> `MiniBlockScheduler` (`spawn_cpu` dictionary decode) and cancel it.
        {
            let mut fut = Box::pin(admitted.read_stream_projected(
                ReadBatchParams::Range(100..220),
                32,
                2,
                projection,
                FilterExpression::no_filter(),
            ));
            let waker = futures::task::noop_waker();
            let mut cx = std::task::Context::from_waker(&waker);
            let _ = fut.as_mut().poll(&mut cx);
        }
        drop((ctx, admitted, reader));
        assert!(
            budget.used() > 0,
            "RequestBatch decode_reservation must keep FileReader reservation charged until released"
        );
        drop(batch_reservation);
        for _ in 0..50 {
            if budget.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn prefetched_ranges_io_forwards_whole_page_capabilities() {
        #[derive(Debug)]
        struct StubIo;

        impl EncodingsIo for StubIo {
            fn has_payload_read_budget(&self) -> bool {
                true
            }

            fn supports_whole_page_reads(&self) -> bool {
                true
            }

            fn max_iop_size(&self) -> Option<u64> {
                Some(64 * 1024 * 1024)
            }

            fn submit_request(
                &self,
                _: Vec<Range<u64>>,
                _: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                Box::pin(async { unreachable!() })
            }
        }

        let io: Arc<dyn EncodingsIo> = Arc::new(PrefetchedRangesIo {
            inner: Arc::new(StubIo),
            entries: Arc::from([]),
            holds: Arc::from([]),
        });
        assert!(io.has_payload_read_budget());
        assert!(io.supports_whole_page_reads());
        assert_eq!(io.max_iop_size(), Some(64 * 1024 * 1024));
    }
}
