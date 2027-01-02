// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, Weak, atomic::AtomicBool},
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
        BatchDecodeReservation, BatchDecodeWorkspace, PageDecodeSizing, PageEncoding, PageInfo,
        batch_decode_workspace, bounded_page_ranges_decode_bytes,
        bounded_page_ranges_decode_bytes_with_sizing, can_inspect_dictionary_keys,
    },
    encodings::logical::primitive::{FullZipScheduler, MiniBlockBuffers},
    format::metadata::{
        CompressiveEncoding, RepDefLayer, compressive_encoding::Compression,
        full_zip_layout::Details, page_layout::Layout,
    },
};

use super::{AdmittedFlatReadScope, FileReader, ReaderProjection, StructuralPageSchedulerPool};
use crate::version::ConcreteFileVersion;

enum PageInspectionError {
    Budget(Error),
    InvalidPage(Error),
}

#[derive(Default)]
struct PageSizingPolicy {
    force_selected_keys: bool,
    used_largest_entry: bool,
    force_selected_plain_miniblocks: bool,
    used_whole_page_plain_miniblock: bool,
}

impl PageSizingPolicy {
    fn can_retry_narrower(&self) -> bool {
        self.used_largest_entry || self.used_whole_page_plain_miniblock
    }
}

impl From<PageInspectionError> for Error {
    fn from(error: PageInspectionError) -> Self {
        match error {
            PageInspectionError::Budget(error) | PageInspectionError::InvalidPage(error) => error,
        }
    }
}

pub(super) struct CachedAdmittedRange {
    bytes: Bytes,
    _hold: Arc<dyn EncodingsIo>,
}

type InflightRangeCell = tokio::sync::OnceCell<CachedAdmittedRange>;
type InflightRangeMap = HashMap<(u64, u64), Weak<InflightRangeCell>>;

/// Per-reader in-flight single-flight cache of admitted prefetched metadata
/// ranges (`chunk_metadata`). Stores only `Weak` pointers so all
/// `PayloadReadBudget` reservations release immediately when the last
/// overlapping admitted reader (and its returned batches) drops.
#[derive(Default, Clone)]
pub(super) struct AdmittedInflightRangeCache {
    inflight: Arc<Mutex<InflightRangeMap>>,
}

impl std::fmt::Debug for AdmittedInflightRangeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmittedInflightRangeCache").finish()
    }
}

#[derive(Default)]
struct PrefetchedBuffers {
    entries: Vec<(Range<u64>, Bytes)>,
    holds: Vec<Arc<dyn EncodingsIo>>,
    shared_holds: Vec<Arc<dyn Send + Sync>>,
}

impl PrefetchedBuffers {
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

    fn into_io(
        self,
        inner: Arc<dyn EncodingsIo>,
        batch_workspace: BatchDecodeWorkspace,
    ) -> Arc<dyn EncodingsIo> {
        Arc::new(PrefetchedRangesIo {
            inner,
            entries: self.entries.into(),
            holds: self.holds.into(),
            shared_holds: self.shared_holds.into(),
            batch_workspace,
        })
    }
}

#[derive(Clone)]
struct PrefetchedRangesIo {
    inner: Arc<dyn EncodingsIo>,
    entries: Arc<[(Range<u64>, Bytes)]>,
    holds: Arc<[Arc<dyn EncodingsIo>]>,
    shared_holds: Arc<[Arc<dyn Send + Sync>]>,
    batch_workspace: BatchDecodeWorkspace,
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
            shared_holds: self.shared_holds.clone(),
            batch_workspace: self.batch_workspace,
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
        if self.holds.is_empty() && self.shared_holds.is_empty() {
            return self.inner.decode_reservation();
        }
        Some(Arc::new((
            self.inner.decode_reservation(),
            self.holds.clone(),
            self.shared_holds.clone(),
        )))
    }

    fn reserve_payload_workspace(&self, bytes: u64) -> Result<Option<Arc<dyn Send + Sync>>> {
        self.inner.reserve_payload_workspace(bytes)
    }

    fn reserve_decode_batch(&self, inputs: usize) -> Result<BatchDecodeReservation> {
        self.batch_workspace.reserve(self, inputs)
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
        if self.entries.is_empty() {
            return self.inner.submit_request_or_sync(ranges, priority);
        }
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
        if self.entries.is_empty() {
            return self.inner.submit_request(ranges, priority);
        }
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
    /// Admit supported scalar, binary, string, or one-level list pages before decoding.
    ///
    /// The projection and ranges describe one read. The read uses sorted,
    /// non-overlapping ranges within the admitted rows. The shared reservation
    /// covers page workspace and row-proportional output. Each batch reserves
    /// its own fixed overhead before decode. Returned Arrow buffers keep both
    /// reservations alive. Pages with unknown workspace return a backpressure
    /// error before scheduling a decode.
    #[doc(hidden)]
    pub async fn admit_flat_index_ranges(
        &self,
        ranges: &[Range<usize>],
        projection: &ReaderProjection,
    ) -> Result<Option<Self>> {
        if !self.core.scheduler.has_payload_read_budget()
            || self.core.scheduler.decode_reservation().is_some()
            || self.core.admitted_flat_scope().is_some()
        {
            return Ok(None);
        }
        if matches!(
            self.version(),
            ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
        ) {
            return Err(unsupported_layout());
        }
        if let Some(reader) = self
            .admit_flat_index_ranges_once(ranges, projection, PageSizingPolicy::default())
            .await?
        {
            return Ok(Some(reader));
        }
        // The first pass has released all its temporary reservations.
        self.admit_flat_index_ranges_once(
            ranges,
            projection,
            PageSizingPolicy {
                force_selected_keys: true,
                used_largest_entry: false,
                force_selected_plain_miniblocks: true,
                used_whole_page_plain_miniblock: false,
            },
        )
        .await
    }

    // None asks the caller to retry a refused aggregate with tighter selected-page sizing.
    async fn admit_flat_index_ranges_once(
        &self,
        ranges: &[Range<usize>],
        projection: &ReaderProjection,
        mut policy: PageSizingPolicy,
    ) -> Result<Option<Self>> {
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

        let batch_workspace = batch_decode_workspace(fields.iter().map(|field| field.data_type()))?;
        let min_batch_bytes = batch_workspace
            .scratch
            .checked_add(batch_workspace.retained)
            .ok_or_else(unsupported_layout)?;
        let mut touched_pages = 0u64;
        let mut touched_encoded_sum = 0u64;
        let mut prefetched = PrefetchedBuffers::default();
        for (field, &physical) in fields.iter().zip(&projection.column_indices) {
            let (leaf, list) = match (field.logical_type.as_str(), field.children.as_slice()) {
                ("list" | "large_list", [leaf]) if leaf.children.is_empty() => (leaf, true),
                (_, []) => (field, false),
                _ => {
                    return Err(Error::backpressure(format!(
                        "cannot size flat index projection for field '{}' of type {}",
                        field.name,
                        field.logical_type.as_str(),
                    )));
                }
            };
            let data_type = match (leaf.logical_type.as_str(), list) {
                ("uint32", _) => DataType::UInt32,
                ("uint64", _) => DataType::UInt64,
                ("float", _) => DataType::Float32,
                ("binary", _) => DataType::Binary,
                ("large_binary", _) => DataType::LargeBinary,
                ("int8", false) => DataType::Int8,
                ("int16", false) => DataType::Int16,
                ("int32", false) => DataType::Int32,
                ("int64", false) => DataType::Int64,
                ("uint8", false) => DataType::UInt8,
                ("uint16", false) => DataType::UInt16,
                ("double", false) => DataType::Float64,
                ("string", false) => DataType::Utf8,
                ("large_string", false) => DataType::LargeUtf8,
                _ => {
                    return Err(Error::backpressure(format!(
                        "cannot size flat index projection for leaf '{}' of type {}",
                        leaf.name,
                        leaf.logical_type.as_str(),
                    )));
                }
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
                    touched_pages = touched_pages
                        .checked_add(1)
                        .ok_or_else(unsupported_layout)?;
                    let page_encoded = page
                        .buffer_offsets_and_sizes
                        .iter()
                        .try_fold(0u64, |total, &(_, size)| {
                            total.checked_add(size).ok_or_else(unsupported_layout)
                        })?;
                    touched_encoded_sum = touched_encoded_sum
                        .checked_add(page_encoded)
                        .ok_or_else(unsupported_layout)?;
                    let page_selected_rows = ranges.iter().fold(0u64, |sum, range| {
                        let lo = (range.start as u64).max(start);
                        let hi = (range.end as u64).min(end);
                        sum.saturating_add(hi.saturating_sub(lo))
                    });
                    let is_selected_plain_miniblock = !list
                        && is_selected_plain_fixed_miniblock_page(page, &data_type, &page_ranges);
                    // On large plain fixed-width mini-block pages (> 1 MiB encoded),
                    // sparse selections (< 50% of page rows) go directly to
                    // selected-chunk sizing instead of reserving the whole page
                    // (avoiding hundreds of MiB of transient pool reservations per
                    // concurrent read while reusing prefetched `chunk_metadata`
                    // with zero extra I/O).
                    const SPARSE_DIRECT_MINIBLOCK_PAGE_BYTES: u64 = 1024 * 1024;
                    let direct_selected_miniblock = is_selected_plain_miniblock
                        && (policy.force_selected_plain_miniblocks
                            || (page_encoded > SPARSE_DIRECT_MINIBLOCK_PAGE_BYTES
                                && page_selected_rows.saturating_mul(2) < page.num_rows));
                    let bytes = if list {
                        list_page_workspace(page, &data_type)?
                    } else if direct_selected_miniblock {
                        self.admit_selected_plain_miniblock_page(
                            page,
                            &data_type,
                            &page_ranges,
                            page_selected_rows,
                            min_batch_bytes,
                            &mut prefetched,
                        )
                        .await?
                    } else if let Some(plain_bytes) =
                        try_plain_page_workspace(page, &data_type, &page_ranges)?
                    {
                        policy.used_whole_page_plain_miniblock |= is_selected_plain_miniblock;
                        plain_bytes
                    } else {
                        self.admit_compressed_flat_page(
                            page,
                            &data_type,
                            &page_ranges,
                            page_selected_rows,
                            &mut prefetched,
                            &mut policy,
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
        // When Pass 1 used the whole-page plain mini-block overestimate, verify
        // that downstream batch-assembly and worst-case intra-page physical I/O
        // reservations (`2 * physical + logical <= 3 * encoded`) ALSO fit
        // alongside `workspace`. Otherwise drop immediately to Pass 2 so larger
        // pools never suffer a budget-inversion failure after Pass-1 admission.
        if policy.used_whole_page_plain_miniblock {
            let max_batches = touched_pages.max(1);
            let batch_headroom = batch_workspace
                .scratch
                .checked_mul(max_batches.saturating_mul(2))
                .and_then(|bytes| {
                    bytes.checked_add(
                        batch_workspace
                            .retained
                            .checked_mul(max_batches.saturating_add(1))?,
                    )
                })
                .ok_or_else(unsupported_layout)?;
            let io_headroom = touched_encoded_sum
                .checked_mul(3)
                .ok_or_else(unsupported_layout)?;
            let probe_bytes = workspace
                .checked_add(batch_headroom)
                .and_then(|bytes| bytes.checked_add(io_headroom))
                .ok_or_else(unsupported_layout)?;
            match self.with_decode_budget(probe_bytes) {
                Ok(Some(probe)) => drop(probe),
                Ok(None) => return Err(unsupported_layout()),
                Err(_) => return Ok(None),
            }
        }
        let mut reader = match self.with_decode_budget(workspace) {
            Ok(Some(reader)) => reader,
            Ok(None) => return Err(unsupported_layout()),
            Err(_) if policy.can_retry_narrower() => return Ok(None),
            Err(error) => return Err(error),
        };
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
        let scheduler = prefetched.into_io(reader.core.scheduler.clone(), batch_workspace);
        reader = reader.with_scheduler(scheduler);
        reader.core.set_admitted_flat_scope(scope);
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

    /// Prefetch a single immutable metadata range (`chunk_metadata`), sharing
    /// the admitted buffer single-flight across overlapping concurrent reads
    /// on the same `FileReader` while releasing its `PayloadReadBudget` hold
    /// immediately once the last overlapping admitted reader drops.
    async fn prefetch_shared_admitted_range(
        &self,
        prefetched: &mut PrefetchedBuffers,
        range: Range<u64>,
        priority: u64,
    ) -> Result<()> {
        if range.is_empty() || prefetched.contains(&range) {
            return Ok(());
        }
        let vec_bytes = (4 * std::mem::size_of::<(Range<u64>, Bytes)>()
            + std::mem::size_of::<Arc<dyn Send + Sync>>()
            + 256) as u64;
        let vec_hold = self
            .core
            .scheduler
            .with_decode_budget(vec_bytes)?
            .ok_or_else(unsupported_layout)?;

        let key = (range.start, range.end);
        let cell = {
            let mut map = self
                .core
                .admitted_inflight_ranges()
                .inflight
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            map.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
                existing
            } else {
                let cell = Arc::new(tokio::sync::OnceCell::new());
                map.insert(key, Arc::downgrade(&cell));
                cell
            }
        };

        let cached = cell
            .get_or_try_init(|| async {
                let len = range.end - range.start;
                let hold = self
                    .core
                    .scheduler
                    .with_decode_budget(len)?
                    .ok_or_else(unsupported_layout)?;
                let mut buffers = self
                    .core
                    .scheduler
                    .submit_request(vec![range.clone()], priority)
                    .await?;
                if buffers.len() != 1 {
                    return Err(Error::internal(
                        "admitted index range read returned mismatched buffer count",
                    ));
                }
                let bytes = buffers.pop().ok_or_else(|| {
                    Error::internal("admitted index range read returned empty buffer vec")
                })?;
                if bytes.len() as u64 != len {
                    return Err(Error::corrupt_file_named(
                        "index_page",
                        "short read during admitted index inspection",
                    ));
                }
                Ok::<_, Error>(CachedAdmittedRange { bytes, _hold: hold })
            })
            .await?;

        prefetched
            .entries
            .try_reserve(1)
            .map_err(|_| unsupported_layout())?;
        prefetched
            .holds
            .try_reserve(1)
            .map_err(|_| unsupported_layout())?;
        prefetched
            .shared_holds
            .try_reserve(1)
            .map_err(|_| unsupported_layout())?;
        prefetched.entries.push((range, cached.bytes.clone()));
        prefetched.holds.push(vec_hold);
        prefetched.shared_holds.push(cell as Arc<dyn Send + Sync>);
        Ok(())
    }

    /// Tighten plain fixed-width mini-block admission when the zero-I/O
    /// whole-page bound (plus downstream I/O and batch headroom) did not fit
    /// the caller's pool. Prefetches only the page's chunk metadata (reused by
    /// `MiniBlockScheduler::initialize`) and delegates touched-chunk + codec
    /// scratch sizing directly to `lance-encoding`'s
    /// `bounded_page_ranges_decode_bytes`.
    async fn admit_selected_plain_miniblock_page(
        &self,
        page: &PageInfo,
        data_type: &DataType,
        page_ranges: &[Range<u64>],
        page_selected_rows: u64,
        min_batch_bytes: u64,
        prefetched: &mut PrefetchedBuffers,
    ) -> Result<u64> {
        let PageEncoding::Structural(layout) = &page.encoding else {
            return Err(unsupported_layout());
        };
        let Some(Layout::MiniBlockLayout(layout)) = &layout.layout else {
            return Err(unsupported_layout());
        };
        let width = data_type.primitive_width().ok_or_else(unsupported_layout)? as u64;
        let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, layout)?;
        if buffers.num_chunks() > page.num_rows {
            return Err(unsupported_layout());
        }
        // Refuse before issuing chunk-metadata I/O when even a zero-I/O lower
        // bound (batch handoff + selected output + staging) exceeds the budget.
        let min_floor = page_selected_rows
            .checked_add(1)
            .and_then(|rows| rows.checked_mul((width + 1) * 3))
            .and_then(|bytes| bytes.checked_add(min_batch_bytes))
            .ok_or_else(unsupported_layout)?;
        let probe = self
            .core
            .scheduler
            .with_decode_budget(min_floor)?
            .ok_or_else(unsupported_layout)?;
        drop(probe);

        let (meta_start, meta_size) = buffers.chunk_metadata;
        let meta_end = meta_start
            .checked_add(meta_size)
            .ok_or_else(unsupported_layout)?;
        self.prefetch_shared_admitted_range(prefetched, meta_start..meta_end, page.priority)
            .await?;
        let (scratch, output) = self.measure_page_with_budget(
            data_type,
            page,
            page_ranges,
            0,
            prefetched,
            PageDecodeSizing::Conservative,
            true,
        )?;
        scratch.checked_add(output).ok_or_else(unsupported_layout)
    }

    async fn admit_compressed_flat_page(
        &self,
        page: &PageInfo,
        data_type: &DataType,
        page_ranges: &[Range<u64>],
        page_selected_rows: u64,
        prefetched: &mut PrefetchedBuffers,
        dictionary_sizing: &mut PageSizingPolicy,
    ) -> Result<u64> {
        let PageEncoding::Structural(layout) = &page.encoding else {
            return Err(unsupported_layout());
        };
        let width = data_type.primitive_width();
        let bits = width.map(|w| w as u64 * 8);
        match &layout.layout {
            Some(Layout::MiniBlockLayout(layout))
                if layout.num_items == page.num_rows
                    && layout.rep_compression.is_none()
                    && layout.def_compression.as_ref().is_none_or(plain_levels)
                    && layout.repetition_index_depth == 0
                    && flat_item_layer(&layout.layers) =>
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
                let can_refine = width.is_none() && can_inspect_dictionary_keys(layout);
                if is_dict_plain_indices && !(can_refine && dictionary_sizing.force_selected_keys) {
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
                    match self.measure_page_with_budget(
                        data_type,
                        page,
                        std::slice::from_ref(&(0..bounded_rows)),
                        encoded,
                        prefetched,
                        PageDecodeSizing::Conservative,
                        false,
                    ) {
                        Ok((scratch, output)) => {
                            dictionary_sizing.used_largest_entry |= can_refine;
                            return scratch
                                .checked_add(output)
                                .and_then(|bytes| bytes.checked_add(index_workspace))
                                .ok_or_else(unsupported_layout);
                        }
                        // Inspect keys only when the largest-value bound does
                        // not fit. Small dictionaries can defer chunk I/O to decode.
                        Err(PageInspectionError::Budget(_)) if can_refine => {}
                        Err(error) => return Err(error.into()),
                    }
                }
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
                self.prefetch_admitted_ranges(prefetched, &init_ranges[..init_len], page.priority)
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
                let data_ranges = buffers.touched_data_ranges(layout, meta_bytes, page_ranges)?;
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
                let measure = |sizing| {
                    self.measure_page_with_budget(
                        data_type,
                        page,
                        page_ranges,
                        encoded,
                        prefetched,
                        sizing,
                        false,
                    )
                };
                let (scratch, output) = if can_refine
                    && (!is_general_values || dictionary_sizing.force_selected_keys)
                {
                    measure(PageDecodeSizing::DictionaryKeys)?
                } else {
                    match measure(PageDecodeSizing::Conservative) {
                        Ok(bound) => {
                            dictionary_sizing.used_largest_entry |= can_refine;
                            bound
                        }
                        Err(PageInspectionError::Budget(_)) if can_refine => {
                            measure(PageDecodeSizing::DictionaryKeys)?
                        }
                        Err(error) => return Err(error.into()),
                    }
                };
                scratch
                    .checked_add(output)
                    .and_then(|bytes| bytes.checked_add(codec_workspace))
                    .ok_or_else(unsupported_layout)
            }
            Some(Layout::FullZipLayout(layout))
                if layout.bits_rep == 0
                    && layout.bits_def <= 1
                    && bits.is_none()
                    && matches!(layout.details, Some(Details::BitsPerOffset(32 | 64)))
                    && u64::from(layout.num_items) == page.num_rows
                    && flat_item_layer(&layout.layers)
                    && layout.value_compression.as_ref().is_some_and(|codec| {
                        matches!(codec.compression, Some(Compression::General(_)))
                            || (matches!(codec.compression, Some(Compression::Fsst(_)))
                                && flat_value_codec_workspace(Some(codec), None, 1).is_some())
                    }) =>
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
                    if layout.value_compression.as_ref().is_some_and(|codec| {
                        matches!(codec.compression, Some(Compression::Fsst(_)))
                    }) {
                        PageDecodeSizing::FullZipFsstFrames
                    } else {
                        PageDecodeSizing::Conservative
                    },
                    false,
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
            _ => Err(Error::backpressure(format!(
                "cannot size the flat index page for {data_type} with {} rows before decoding",
                page.num_rows,
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn measure_page_with_budget(
        &self,
        data_type: &DataType,
        page: &PageInfo,
        page_ranges: &[Range<u64>],
        encoded: u64,
        prefetched: &PrefetchedBuffers,
        sizing: PageDecodeSizing,
        selected_rows_only: bool,
    ) -> std::result::Result<(u64, u64), PageInspectionError> {
        let measure = |trial| {
            bounded_page_ranges_decode_bytes_with_sizing(
                data_type,
                page,
                page_ranges,
                encoded,
                (trial, sizing),
                |range| prefetched.slice(range),
                || Ok(()),
            )
        };
        let row_bytes = data_type.primitive_width().map_or(24, |w| w as u64 + 1);
        let rows = if selected_rows_only || sizing == PageDecodeSizing::FullZipFsstFrames {
            page_ranges
                .iter()
                .map(|range| range.end - range.start)
                .sum()
        } else {
            page.num_rows
        };
        let base_workspace = rows
            .saturating_mul(row_bytes)
            .saturating_mul(3)
            .saturating_add(rows.saturating_mul(24))
            .saturating_add(encoded.saturating_mul(2));
        let mut prev_trial = 0u64;
        let mut trial = base_workspace.max(1);
        loop {
            match self.core.scheduler.with_decode_budget(trial) {
                Ok(Some(guard)) => {
                    let measured = measure(trial);
                    drop(guard);
                    match measured {
                        Ok(bounds) => return Ok(bounds),
                        Err(err)
                            if is_inspection_budget_error(&err, trial) && trial < u64::MAX / 4 =>
                        {
                            prev_trial = trial;
                            trial = trial.saturating_mul(4);
                        }
                        Err(err) => return Err(PageInspectionError::InvalidPage(err)),
                    }
                }
                Ok(None) => return Err(PageInspectionError::InvalidPage(unsupported_layout())),
                Err(pool_err) => {
                    if prev_trial == 0 {
                        return Err(PageInspectionError::Budget(pool_err));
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
                    let Some(guard) = self
                        .core
                        .scheduler
                        .with_decode_budget(low)
                        .map_err(PageInspectionError::Budget)?
                    else {
                        return Err(PageInspectionError::InvalidPage(unsupported_layout()));
                    };
                    let measured = measure(low);
                    drop(guard);
                    return match measured {
                        Ok(bounds) => Ok(bounds),
                        Err(err) if is_inspection_budget_error(&err, low) => {
                            Err(PageInspectionError::Budget(pool_err))
                        }
                        Err(err) => Err(PageInspectionError::InvalidPage(err)),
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

fn is_selected_plain_fixed_miniblock_page(
    page: &PageInfo,
    data_type: &DataType,
    page_ranges: &[Range<u64>],
) -> bool {
    if page_ranges == [0..page.num_rows] {
        return false;
    }
    let Some(width) = data_type.primitive_width() else {
        return false;
    };
    let bits = width as u64 * 8;
    let PageEncoding::Structural(layout) = &page.encoding else {
        return false;
    };
    matches!(
        &layout.layout,
        Some(Layout::MiniBlockLayout(layout))
            if layout.num_items == page.num_rows
                && layout.num_buffers == 1
                && layout.rep_compression.is_none()
                && layout.def_compression.as_ref().is_none_or(plain_levels)
                && layout.dictionary.is_none()
                && layout.repetition_index_depth == 0
                && flat_item_layer(&layout.layers)
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| plain_codec(codec, Some(bits)))
    )
}

fn try_plain_page_workspace(
    page: &PageInfo,
    data_type: &DataType,
    page_ranges: &[Range<u64>],
) -> Result<Option<u64>> {
    let PageEncoding::Structural(layout) = &page.encoding else {
        return Err(unsupported_layout());
    };
    let width = data_type.primitive_width();
    let bits = width.map(|width| width as u64 * 8);
    let codec_workspace = match &layout.layout {
        Some(Layout::MiniBlockLayout(layout))
            if layout.num_items == page.num_rows
                && layout.rep_compression.is_none()
                && layout.def_compression.as_ref().is_none_or(plain_levels)
                && layout.dictionary.is_none()
                && layout.repetition_index_depth == 0
                && flat_item_layer(&layout.layers) =>
        {
            let Some(codec_bytes) = flat_value_codec_workspace(
                layout.value_compression.as_ref(),
                bits,
                layout.num_buffers,
            ) else {
                return Ok(None);
            };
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
                .and_then(|bytes| bytes.checked_add(codec_bytes))
                .ok_or_else(unsupported_layout)?
        }
        Some(Layout::FullZipLayout(layout))
            if layout.bits_rep == 0
                && layout.bits_def <= 1
                && match (&layout.details, bits) {
                    (Some(Details::BitsPerValue(actual)), Some(bits)) => u64::from(*actual) == bits,
                    (Some(Details::BitsPerOffset(32 | 64)), None) => true,
                    _ => false,
                }
                && u64::from(layout.num_items) == page.num_rows
                && flat_item_layer(&layout.layers) =>
        {
            if page.buffer_offsets_and_sizes.len() > 1
                && page_ranges != [0..page.num_rows]
                && layout
                    .value_compression
                    .as_ref()
                    .is_some_and(|codec| matches!(codec.compression, Some(Compression::Fsst(_))))
            {
                return Ok(None);
            }
            let Some(codec_bytes) =
                flat_value_codec_workspace(layout.value_compression.as_ref(), bits, 1)
            else {
                return Ok(None);
            };
            codec_bytes
        }
        // A simple all-null leaf has no payload or levels. Arrow still
        // materializes its validity and fixed-width values or string offsets.
        Some(Layout::ConstantLayout(layout))
            if layout.layers == [RepDefLayer::RepdefNullableItem as i32]
                && layout.inline_value.is_none()
                && page.buffer_offsets_and_sizes.is_empty()
                && layout.num_rep_values == 0
                && layout.num_def_values == 0
                && layout.rep_compression.is_none()
                && layout.def_compression.is_none() =>
        {
            0
        }
        Some(Layout::ConstantLayout(layout))
            if layout.layers == [RepDefLayer::RepdefNullableItem as i32]
                && layout.num_rep_values == 0
                && layout.num_def_values == 0
                && layout.rep_compression.is_none()
                && layout.def_compression.is_none() =>
        {
            let invalid = |message| Error::corrupt_file_named("constant page", message);
            // A variable scalar stores one buffer count, two buffer lengths,
            // and at least two offsets for its single value.
            let min_scalar_bytes =
                if matches!(data_type, DataType::LargeUtf8 | DataType::LargeBinary) {
                    28
                } else {
                    20
                };
            let level_buffers = match (
                width,
                layout.inline_value.as_ref(),
                page.buffer_offsets_and_sizes.as_ref(),
            ) {
                (Some(width), Some(value), levels) if value.len() == width => levels,
                (None, None, [(scalar_start, scalar_bytes), levels @ ..])
                    if *scalar_bytes >= min_scalar_bytes
                        && scalar_start.checked_add(*scalar_bytes).is_some() =>
                {
                    levels
                }
                _ => return Err(invalid("invalid scalar descriptor for nullable constant")),
            };
            let &[(rep_start, rep_bytes), (def_start, def_bytes)] = level_buffers else {
                return Err(invalid(
                    "expected repetition and definition buffer descriptors",
                ));
            };
            // The writer leaves both level counts at zero for raw buffers.
            if rep_bytes != 0
                || rep_start.checked_add(rep_bytes).is_none()
                || page.num_rows.checked_mul(std::mem::size_of::<u16>() as u64) != Some(def_bytes)
                || def_start.checked_add(def_bytes).is_none()
            {
                return Err(invalid(
                    "invalid repetition or definition buffer for nullable scalar",
                ));
            }
            // The shared bound covers the initialized buffers and the selected
            // output, including copies of the levels and temporary take indices.
            0
        }
        Some(Layout::ConstantLayout(layout))
            if layout.num_rep_values == 0
                && layout.num_def_values == 0
                && layout.layers == [RepDefLayer::RepdefAllValidItem as i32]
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
    // Constant initialization loads the scalar and levels once.
    // Reserve its repeated output for the selected rows.
    let full_page = 0..page.num_rows;
    let output_ranges = if matches!(layout.layout, Some(Layout::ConstantLayout(_))) {
        page_ranges
    } else {
        std::slice::from_ref(&full_page)
    };
    let (scratch, output) = bounded_page_ranges_decode_bytes(
        data_type,
        page,
        output_ranges,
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

fn flat_item_layer(layers: &[i32]) -> bool {
    layers == [RepDefLayer::RepdefAllValidItem as i32]
        || layers == [RepDefLayer::RepdefNullableItem as i32]
}

fn plain_levels(codec: &CompressiveEncoding) -> bool {
    plain_codec(codec, Some(16)) || plain_rle(codec, 16)
}

fn miniblock_values(codec: &CompressiveEncoding, bits: Option<u64>, buffers: u64) -> bool {
    (buffers == 1 && plain_codec(codec, bits))
        || (buffers == 2 && bits.is_some_and(|bits| plain_rle(codec, bits)))
}

fn flat_value_codec_workspace(
    codec: Option<&CompressiveEncoding>,
    bits: Option<u64>,
    buffers: u64,
) -> Option<u64> {
    let codec = codec?;
    if miniblock_values(codec, bits, buffers) {
        return Some(0);
    }
    let (Some(Compression::Fsst(fsst)), None, 1) = (&codec.compression, bits, buffers) else {
        return None;
    };
    // The page bound already allows eight output bytes per encoded FSST byte.
    // Also cover the parsed symbol and length tables kept by the scheduler.
    fsst.values
        .as_deref()
        .filter(|inner| plain_codec(inner, None))
        .map(|_| 4096)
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
        io::{Seek, SeekFrom, Write},
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
    };

    use arrow_array::{
        Array, ArrayRef, Int64Array, LargeBinaryArray, LargeStringArray, ListArray, RecordBatch,
        RecordBatchIterator, StringArray, UInt32Array, cast::AsArray, new_null_array,
        types::UInt32Type,
    };
    use arrow_schema::{ArrowError, DataType, Field, Schema};
    use futures::{StreamExt, TryStreamExt};
    use lance_encoding::{
        constants::{
            COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
            STRUCTURAL_ENCODING_MINIBLOCK,
        },
        decoder::{DecoderPlugins, FilterExpression},
        format::metadata::CompressionScheme as MetadataCompressionScheme,
    };
    use lance_io::{
        ReadBatchParams,
        local::path_to_filesystem,
        read_budget::{QueryId, ReadMemoryBudget},
        scheduler::{PayloadReadBudget, ScanScheduler, SchedulerConfig},
        utils::CachedFileSize,
    };
    use rstest::rstest;

    use super::*;
    use crate::{
        reader::FileReaderOptions,
        testing::{FsFixture, open_lance_file, write_lance_file},
        version::LanceFileVersion,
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
                    .ok_or_else(|| {
                        Error::backpressure(format!(
                            "test payload budget exhausted: requested {bytes} bytes, {} bytes available",
                            self.limit - cur,
                        ))
                    })?;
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

    #[rstest]
    #[case::nullable_integer(DataType::Int64, STRUCTURAL_ENCODING_MINIBLOCK, None, false)]
    #[case::all_null_string(DataType::Utf8, STRUCTURAL_ENCODING_MINIBLOCK, None, true)]
    #[case::plain_string(DataType::Utf8, STRUCTURAL_ENCODING_FULLZIP, Some("none"), false)]
    #[case::fsst_string(DataType::Utf8, STRUCTURAL_ENCODING_FULLZIP, Some("fsst"), false)]
    #[case::fsst_miniblock_string(DataType::Utf8, STRUCTURAL_ENCODING_MINIBLOCK, None, false)]
    #[case::compressed_large_string(
        DataType::LargeUtf8,
        STRUCTURAL_ENCODING_FULLZIP,
        Some("zstd"),
        false
    )]
    #[tokio::test]
    async fn admits_projected_scalar_training_keys(
        #[case] data_type: DataType,
        #[case] layout: &str,
        #[case] compression: Option<&str>,
        #[case] all_null: bool,
    ) {
        let fs = FsFixture::default();
        let mut metadata = HashMap::from([(STRUCTURAL_ENCODING_META_KEY.into(), layout.into())]);
        if let Some(compression) = compression {
            metadata.insert(COMPRESSION_META_KEY.into(), compression.into());
        }
        let keys: ArrayRef = if all_null {
            new_null_array(&data_type, 512)
        } else if data_type == DataType::Int64 {
            Arc::new(Int64Array::from_iter(
                (0..512).map(|row| (row % 7 != 0).then_some(row * 1237 - 50_000)),
            ))
        } else {
            let strings = (0..512)
                .map(|row| (row % 7 != 0).then(|| format!("key-{row}-{}", "é".repeat(row % 93))));
            if data_type == DataType::Utf8 {
                Arc::new(StringArray::from_iter(strings))
            } else {
                Arc::new(LargeStringArray::from_iter(strings))
            }
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("other", DataType::UInt32, false),
            Field::new("key", data_type, true).with_metadata(metadata),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(0..512)),
                keys.clone(),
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

        let hard = CountingBudget::new(8 << 20);
        let file = fs
            .scheduler
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                hard.clone(),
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
            schema: Arc::new(reader.schema().project(&["key"]).unwrap()),
            column_indices: vec![1],
        };
        let ranges = [5..11, 40..49];
        let admitted = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap()
            .unwrap();
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Ranges(Arc::from([5..11, 40..49])),
                6,
                1,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let actual = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
        let expected =
            arrow_select::concat::concat(&[keys.slice(5, 6).as_ref(), keys.slice(40, 9).as_ref()])
                .unwrap();
        assert_eq!(actual["key"].as_ref(), expected.as_ref());

        let slice = batches[0]["key"].slice(1, 2);
        drop((admitted, batches, actual));
        let with_slice = hard.used();
        drop(slice);
        assert!(
            hard.used() < with_slice,
            "the slice owns the decode reservation"
        );

        // The soft read policy lets an oversized first unit make progress.
        // Filling the hard pool still prevents its decode from being admitted.
        let soft = Arc::new(ReadMemoryBudget::new(512));
        let estimate = soft
            .reader(QueryId::unique())
            .admission()
            .reserve(1024)
            .await;
        assert!(soft.stats().overdrawn_bytes > 0);
        let hold = hard.reserve(hard.limit - hard.used() - 1024).unwrap();
        let before = fs.scheduler.stats();
        let error = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Backpressure { .. }));
        assert!(
            error.to_string().contains("test payload budget exhausted"),
            "{error}"
        );
        assert_eq!(fs.scheduler.stats().bytes_read, before.bytes_read);
        drop((hold, reader, estimate));
        assert_eq!(hard.used(), 0);
        assert_eq!(soft.reserved_bytes(), 0);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum NullableKeys {
        InlineConstant,
        BufferedConstant,
        Dictionary,
        CompressedDictionary,
        FullZipFsst,
    }

    const NULL_PREFIX_ROWS: usize = 8192;

    async fn write_batch_reservation_fixture(fs: &FsFixture, keys: NullableKeys) -> ArrayRef {
        let rows = NULL_PREFIX_ROWS + 1024;
        let values: ArrayRef = match keys {
            NullableKeys::InlineConstant => Arc::new(Int64Array::from_iter(
                (0..rows).map(|row| (row >= NULL_PREFIX_ROWS).then_some(-100)),
            )),
            NullableKeys::BufferedConstant => Arc::new(StringArray::from_iter(
                (0..rows).map(|row| (row >= NULL_PREFIX_ROWS).then_some("constant")),
            )),
            NullableKeys::FullZipFsst => {
                let suffix = "compressible string data ".repeat(24);
                Arc::new(StringArray::from_iter((0..rows).map(|row| {
                    (row >= NULL_PREFIX_ROWS).then(|| format!("{row}-{suffix}"))
                })))
            }
            _ => panic!("expected nullable constant or FSST"),
        };
        let schema = Arc::new(Schema::new(vec![Field::new(
            "key",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values.clone()]).unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            fs,
            LanceFileVersion::default().resolve(),
            FileWriterOptions::default(),
        )
        .await;
        values
    }

    async fn open_batch_reservation_fixture(
        fs: &FsFixture,
        budget: Arc<CountingBudget>,
        options: FileReaderOptions,
    ) -> FileReader {
        let file = fs
            .scheduler
            .open_file_with_payload_read_budget(&fs.tmp_path, 0, &CachedFileSize::unknown(), budget)
            .await
            .unwrap();
        FileReader::try_open(file, None, Arc::default(), &LanceCache::no_cache(), options)
            .await
            .unwrap()
    }

    #[rstest]
    #[case::fsst(NullableKeys::FullZipFsst, 2)]
    #[case::inline_constant(NullableKeys::InlineConstant, 2)]
    #[case::buffered_constant(NullableKeys::BufferedConstant, 4)]
    #[tokio::test]
    async fn flat_batch_reservations_follow_retained_arrays(
        #[case] keys: NullableKeys,
        #[case] review_mib: u64,
    ) {
        let fs = FsFixture::default();
        let values = write_batch_reservation_fixture(&fs, keys).await;
        let range = 0..NULL_PREFIX_ROWS;
        let ordinary = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
        let page = &ordinary.metadata().column_infos[0].page_infos[0];
        assert_eq!(page.num_rows, values.len() as u64);
        let PageEncoding::Structural(layout) = &page.encoding else {
            panic!("expected structural page");
        };
        match (&layout.layout, keys) {
            (Some(Layout::ConstantLayout(constant)), NullableKeys::InlineConstant) => {
                assert!(constant.inline_value.is_some());
                assert_eq!(page.buffer_offsets_and_sizes.len(), 2);
            }
            (Some(Layout::ConstantLayout(constant)), NullableKeys::BufferedConstant) => {
                assert!(constant.inline_value.is_none());
                assert_eq!(page.buffer_offsets_and_sizes.len(), 3);
            }
            (Some(Layout::FullZipLayout(zip)), NullableKeys::FullZipFsst) => {
                assert_eq!(page.buffer_offsets_and_sizes.len(), 2);
                assert!(matches!(
                    zip.value_compression.as_ref().unwrap().compression,
                    Some(Compression::Fsst(_))
                ));
            }
            _ => panic!("unexpected batch reservation fixture layout {layout:?}"),
        }
        let projection = ReaderProjection {
            schema: ordinary.schema().clone(),
            column_indices: vec![0],
        };
        let mut ordinary_output = ordinary
            .read_stream_projected(
                ReadBatchParams::Range(range.clone()),
                NULL_PREFIX_ROWS as u32,
                1,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let ordinary_batch = ordinary_output.try_next().await.unwrap().unwrap();
        assert_eq!(
            ordinary_batch["key"].as_ref(),
            values.slice(0, NULL_PREFIX_ROWS).as_ref()
        );
        assert!(ordinary_output.try_next().await.unwrap().is_none());
        let batch_bytes = batch_decode_workspace([values.data_type().clone()])
            .unwrap()
            .retained;

        let completion_mib = match keys {
            NullableKeys::FullZipFsst => 12,
            _ => 64,
        };
        for (limit, batch_size, retain, should_refuse) in [
            (review_mib, NULL_PREFIX_ROWS as u32, true, false),
            (review_mib, 1, true, true),
            (completion_mib, 1, true, false),
            (review_mib, 1, false, false),
        ] {
            let budget = CountingBudget::new(limit << 20);
            let reader =
                open_batch_reservation_fixture(&fs, budget.clone(), FileReaderOptions::default())
                    .await;
            let admitted = reader
                .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
                .await
                .unwrap()
                .unwrap();
            let read_bytes = budget.used();
            let mut stream = admitted
                .read_stream_projected(
                    ReadBatchParams::Range(range.clone()),
                    batch_size,
                    1,
                    projection.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let mut retained = Vec::with_capacity(NULL_PREFIX_ROWS);
            let mut rows = 0;
            let refused = loop {
                match stream.try_next().await {
                    Ok(Some(batch)) => {
                        assert_eq!(batch.num_rows(), batch_size as usize);
                        let array = &batch["key"];
                        // The ordinary result is the all-null prefix of this mixed-null page.
                        assert_eq!(array.data_type(), ordinary_batch["key"].data_type());
                        assert_eq!(array.null_count(), array.len());
                        rows += array.len();
                        assert!(
                            budget.used() >= read_bytes + (retained.len() as u64 + 1) * batch_bytes
                        );
                        if retain {
                            retained.push(array.clone());
                        }
                    }
                    Ok(None) => break false,
                    Err(error) => {
                        assert!(matches!(error, Error::Backpressure { .. }));
                        assert!(
                            error.to_string().contains("test payload budget exhausted"),
                            "{error}"
                        );
                        break true;
                    }
                }
            };
            assert_eq!(refused, should_refuse);
            if should_refuse {
                assert!((1..NULL_PREFIX_ROWS).contains(&rows));
            } else {
                assert_eq!(rows, NULL_PREFIX_ROWS);
            }
            let held_slice = retained.first().map(|array| array.slice(0, 1));
            drop((stream, admitted, reader));
            let before_clear = budget.used();
            let released_batches = retained.len().saturating_sub(1) as u64;
            retained.clear();
            if let Some(slice) = held_slice {
                assert_eq!(before_clear - budget.used(), released_batches * batch_bytes);
                assert!(
                    budget.used() > batch_bytes,
                    "slice must keep both reservations"
                );
                assert!(slice.is_null(0));
                drop(slice);
            }
            assert_eq!(budget.used(), 0);
        }
    }

    #[rstest]
    #[case::inline(false)]
    #[case::blocking(true)]
    #[tokio::test]
    async fn flat_batch_reservation_applies_to_inline_and_blocking_drains(
        #[case] is_blocking: bool,
    ) {
        let fs = FsFixture::default();
        let values = write_batch_reservation_fixture(&fs, NullableKeys::InlineConstant).await;
        let budget = CountingBudget::new(2 << 20);
        let reader = open_batch_reservation_fixture(
            &fs,
            budget.clone(),
            FileReaderOptions {
                decoder_config: lance_encoding::decoder::DecoderConfig {
                    inline_scheduling: Some(true),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await;
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let start = NULL_PREFIX_ROWS - 1;
        let range = start..start + 2;
        let admitted = reader
            .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
            .await
            .unwrap()
            .unwrap();
        let params = ReadBatchParams::Range(range);
        let batch_bytes = batch_decode_workspace([values.data_type().clone()])
            .unwrap()
            .retained;
        // Deny the next reservation after the first output has been returned.
        let (first, error) = if is_blocking {
            let budget = budget.clone();
            tokio::task::spawn_blocking(move || {
                let mut stream = admitted
                    .read_stream_projected_blocking(
                        params,
                        1,
                        Some(projection),
                        FilterExpression::no_filter(),
                    )
                    .unwrap();
                let first = stream.next().unwrap().unwrap();
                let hold = budget.reserve(budget.limit - budget.used()).unwrap();
                let ArrowError::ExternalError(error) = stream.next().unwrap().unwrap_err() else {
                    panic!("expected Lance backpressure error");
                };
                assert!(stream.next().is_none());
                drop(hold);
                (first, *error.downcast::<Error>().unwrap())
            })
            .await
            .unwrap()
        } else {
            let mut stream = admitted
                .read_stream_projected_with_inline_decode(
                    params,
                    1,
                    1,
                    projection,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let first = stream.try_next().await.unwrap().unwrap();
            let hold = budget.reserve(budget.limit - budget.used()).unwrap();
            let error = stream.try_next().await.unwrap_err();
            assert!(stream.try_next().await.unwrap().is_none());
            drop(hold);
            drop((stream, admitted));
            (first, error)
        };
        assert!(matches!(error, Error::Backpressure { .. }));
        assert!(
            error.to_string().contains("test payload budget exhausted"),
            "{error}"
        );
        assert_eq!(first["key"].as_ref(), values.slice(start, 1).as_ref());
        let slice = first["key"].slice(0, 1);
        drop((first, reader));
        assert!(budget.used() > batch_bytes);
        drop(slice);
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn flat_batch_reservation_precedes_dispatch_for_byte_limited_tasks() {
        let fs = FsFixture::default();
        let values = write_batch_reservation_fixture(&fs, NullableKeys::BufferedConstant).await;
        let budget = CountingBudget::new(4 << 20);
        let reader = open_batch_reservation_fixture(
            &fs,
            budget.clone(),
            FileReaderOptions {
                batch_size_bytes: Some(1),
                ..Default::default()
            },
        )
        .await;
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let start = NULL_PREFIX_ROWS - 1;
        let range = start..start + 4;
        let admitted = reader
            .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
            .await
            .unwrap()
            .unwrap();
        let read_bytes = budget.used();
        let mut tasks = admitted
            .read_tasks(
                ReadBatchParams::Range(range),
                4,
                Some(projection),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let workspace = batch_decode_workspace([values.data_type().clone()]).unwrap();
        let pending_bytes = workspace.scratch + workspace.retained;
        let first = tasks.next().await.unwrap();
        let one_task = budget.used();
        assert!(one_task >= read_bytes + pending_bytes);
        let second = tasks.next().await.unwrap();
        assert_eq!(first.num_rows, 1);
        assert_eq!(second.num_rows, 1);
        // Pulling the next task completes the first width probe and releases
        // its scratch even though the caller has yet to await its result.
        let two_tasks = one_task + pending_bytes - workspace.scratch;
        assert_eq!(budget.used(), two_tasks);
        let pending = tasks.next().await.unwrap();
        assert_eq!(pending.num_rows, 1);
        assert_eq!(budget.used(), two_tasks + pending_bytes);

        let hold = budget
            .reserve(budget.limit - budget.used() - pending_bytes + 1)
            .unwrap();
        let before_refusal = budget.used();
        let refused = tasks.next().await.unwrap();
        assert_eq!(
            refused.num_rows, 0,
            "a refused batch must not produce a decode task"
        );
        let error = refused.task.await.unwrap_err();
        assert!(matches!(error, Error::Backpressure { .. }));
        assert!(
            error.to_string().contains("test payload budget exhausted"),
            "{error}"
        );
        assert!(tasks.next().await.is_none());
        assert_eq!(budget.used(), before_refusal);
        drop(hold);
        // Dropping a task before polling its future releases that task's lease.
        drop(pending);
        assert_eq!(budget.used(), two_tasks);
        let first = first.task.await.unwrap();
        assert_eq!(budget.used(), two_tasks);
        assert_eq!(first["key"].as_ref(), values.slice(start, 1).as_ref());
        let second = second.task.await.unwrap();
        // The last decode task also releases its page input buffers.
        assert_eq!(budget.used(), read_bytes + 2 * workspace.retained);
        assert_eq!(second["key"].as_ref(), values.slice(start + 1, 1).as_ref());
        let before_drop = budget.used();
        drop(first);
        assert_eq!(budget.used(), before_drop - workspace.retained);
        let slice = second["key"].slice(0, 1);
        drop((second, tasks, admitted, reader));
        assert_eq!(budget.used(), before_drop - workspace.retained);
        drop(slice);
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn flat_batch_assembly_reserves_before_copying() {
        let fs = FsFixture::default();
        let values = write_batch_reservation_fixture(&fs, NullableKeys::InlineConstant).await;
        let budget = CountingBudget::new(2 << 20);
        let reader =
            open_batch_reservation_fixture(&fs, budget.clone(), FileReaderOptions::default()).await;
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let admitted = reader
            .admit_flat_index_ranges(&[0..2], &projection)
            .await
            .unwrap()
            .unwrap();
        let workspace = batch_decode_workspace([values.data_type().clone()]).unwrap();
        let read_bytes = budget.used();
        let assembly_bytes = 2 * workspace.scratch + workspace.retained;
        let hold = budget
            .reserve(budget.limit - read_bytes - assembly_bytes + 1)
            .unwrap();
        let before_refusal = budget.used();
        let mut copied = false;
        let err = admitted
            .assemble_decode_batch(2, || {
                copied = true;
                unreachable!("Arrow assembly requires both leases");
            })
            .unwrap_err();
        assert!(!copied);
        assert!(matches!(err, Error::Backpressure { .. }));
        assert!(err.to_string().contains("test payload budget exhausted"));
        assert_eq!(budget.used(), before_refusal);
        drop(hold);

        let batch = admitted
            .assemble_decode_batch(2, || {
                assert_eq!(budget.used(), read_bytes + assembly_bytes);
                Ok(RecordBatch::try_new(
                    Arc::new(projection.schema.as_ref().into()),
                    vec![values.slice(0, 2)],
                )?)
            })
            .unwrap();
        assert_eq!(budget.used(), read_bytes + workspace.retained);
        drop((admitted, reader, batch));
        assert_eq!(budget.used(), 0);
    }

    #[tokio::test]
    async fn flat_batch_reservation_follows_an_empty_list_child() {
        let fs = FsFixture::default();
        let values = ListArray::from_iter_primitive::<UInt32Type, _, _>([
            Some(vec![]),
            Some(vec![Some(5), None]),
            Some(vec![None]),
            None,
            Some(vec![Some(7)]),
        ]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "key",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values.clone())]).unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            LanceFileVersion::default().resolve(),
            FileWriterOptions::default(),
        )
        .await;
        let budget = CountingBudget::new(2 << 20);
        let reader =
            open_batch_reservation_fixture(&fs, budget.clone(), FileReaderOptions::default()).await;
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let range = 0..values.len();
        let admitted = reader
            .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
            .await
            .unwrap()
            .unwrap();
        let before = budget.used();
        let mut batches = admitted
            .read_stream_projected(
                ReadBatchParams::Range(range),
                1,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let first = batches.try_next().await.unwrap().unwrap();
        let child = first["key"].as_list::<i32>().values().clone();
        assert!(child.is_empty());
        for row in 1..values.len() {
            let batch = batches.try_next().await.unwrap().unwrap();
            assert_eq!(batch["key"].as_ref(), &values.slice(row, 1) as &dyn Array);
        }
        assert!(batches.try_next().await.unwrap().is_none());
        drop((first, batches, admitted, reader));
        assert!(
            budget.used()
                >= before
                    + batch_decode_workspace([values.data_type().clone()])
                        .unwrap()
                        .retained
        );
        drop(child);
        assert_eq!(budget.used(), 0);
    }

    #[rstest]
    #[case::inline_constant(NullableKeys::InlineConstant, [10..33, 263..292], 1, 8)]
    #[case::buffered_constant(NullableKeys::BufferedConstant, [10..33, 263..292], 1, 32)]
    #[case::dictionary_with_largest(NullableKeys::Dictionary, [10..33, 263..292], 1, 8)]
    #[case::dictionary_without_largest(NullableKeys::Dictionary, [10..32, 263..292], 1, 8)]
    #[case::aggregate_8_mib(NullableKeys::Dictionary, [10..32, 263..292], 2, 8)]
    #[case::aggregate_24_mib(NullableKeys::Dictionary, [10..32, 263..292], 2, 24)]
    #[case::lz4_with_largest(NullableKeys::CompressedDictionary, [10..33, 263..292], 1, 8)]
    #[case::lz4_without_largest(NullableKeys::CompressedDictionary, [10..32, 263..292], 1, 8)]
    #[case::sparse_fsst_with_null(NullableKeys::FullZipFsst, [5..6, 32..33], 1, 2)]
    #[case::sparse_fsst_with_two_values(NullableKeys::FullZipFsst, [32..33, 1809..1810], 1, 2)]
    #[tokio::test]
    async fn admits_default_writer_nullable_keys(
        #[case] keys: NullableKeys,
        #[case] ranges: [Range<usize>; 2],
        #[case] columns: usize,
        #[case] budget_mib: u64,
    ) {
        let fs = FsFixture::default();
        let is_constant = matches!(
            keys,
            NullableKeys::InlineConstant | NullableKeys::BufferedConstant
        );
        let is_compressed_dict = keys == NullableKeys::CompressedDictionary;
        let is_fsst = keys == NullableKeys::FullZipFsst;
        let values: ArrayRef = match keys {
            NullableKeys::InlineConstant => Arc::new(Int64Array::from_iter(
                (0..8192).map(|row| (row % 256 >= 16).then_some(-100)),
            )),
            NullableKeys::BufferedConstant => Arc::new(StringArray::from_iter(
                (0..8192).map(|row| (row % 256 >= 16).then_some("buffered constant")),
            )),
            NullableKeys::FullZipFsst => {
                let suffix = "compressible string data ".repeat(120);
                Arc::new(StringArray::from_iter(
                    (0..2048).map(|row| (row % 256 >= 16).then(|| format!("{row}-{suffix}"))),
                ))
            }
            NullableKeys::Dictionary | NullableKeys::CompressedDictionary => {
                let large = "large value ".repeat(11_000);
                let (rows, large_stride) = if is_compressed_dict {
                    (16_384, 1024)
                } else {
                    (8192, 512)
                };
                Arc::new(StringArray::from_iter((0..rows).map(|row| {
                    (row % 256 >= 16).then(|| {
                        if row % large_stride == 32 {
                            large.as_str()
                        } else if (is_compressed_dict && row % 3 == 0)
                            || matches!(row % large_stride, 33..=36)
                        {
                            "rare"
                        } else {
                            "common"
                        }
                    })
                })))
            }
        };
        let schema = Arc::new(Schema::new(
            (0..columns)
                .map(|column| {
                    let field =
                        Field::new(format!("key_{column}"), values.data_type().clone(), true);
                    if is_compressed_dict {
                        field.with_metadata(HashMap::from([(
                            COMPRESSION_META_KEY.into(),
                            "lz4".into(),
                        )]))
                    } else {
                        field
                    }
                })
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), vec![values.clone(); columns]).unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            LanceFileVersion::default().resolve(),
            FileWriterOptions::default(),
        )
        .await;

        let ordinary = open_lance_file(&fs, Arc::default(), FileReaderOptions::default()).await;
        for column in ordinary.metadata().column_infos.iter() {
            let page = &column.page_infos[0];
            let PageEncoding::Structural(layout) = &page.encoding else {
                panic!("expected structural page");
            };
            match (&layout.layout, keys) {
                (
                    Some(Layout::ConstantLayout(layout)),
                    NullableKeys::InlineConstant | NullableKeys::BufferedConstant,
                ) => {
                    let is_inline = keys == NullableKeys::InlineConstant;
                    assert_eq!(layout.inline_value.is_some(), is_inline);
                    let buffers = &page.buffer_offsets_and_sizes;
                    assert_eq!(buffers.len(), if is_inline { 2 } else { 3 });
                    let (def_start, def_bytes) = buffers[buffers.len() - 1];
                    assert_eq!(def_bytes, 2 * page.num_rows);
                    for bad_def in [(def_start, def_bytes - 2), (u64::MAX, def_bytes)] {
                        let mut invalid_buffers = buffers.to_vec();
                        *invalid_buffers.last_mut().unwrap() = bad_def;
                        let invalid = PageInfo {
                            num_rows: page.num_rows,
                            priority: page.priority,
                            encoding: page.encoding.clone(),
                            buffer_offsets_and_sizes: invalid_buffers.into(),
                        };
                        let error = try_plain_page_workspace(
                            &invalid,
                            values.data_type(),
                            &[10..33, 263..292],
                        )
                        .unwrap_err();
                        assert!(matches!(error, Error::CorruptFile { .. }));
                        assert!(error.to_string().contains("definition buffer"), "{error}");
                    }
                }
                (
                    Some(Layout::MiniBlockLayout(layout)),
                    NullableKeys::Dictionary | NullableKeys::CompressedDictionary,
                ) => {
                    assert!(plain_rle(layout.def_compression.as_ref().unwrap(), 16));
                    assert!(can_inspect_dictionary_keys(layout), "{layout:?}");
                    let indices = layout.value_compression.as_ref().unwrap();
                    if is_compressed_dict {
                        let Some(Compression::General(general)) = &indices.compression else {
                            panic!("expected LZ4-compressed indices, got {indices:?}");
                        };
                        assert_eq!(
                            general.compression.as_ref().unwrap().scheme(),
                            MetadataCompressionScheme::Lz4
                        );
                        assert!(matches!(
                            general.values.as_ref().unwrap().compression,
                            Some(Compression::ByteStreamSplit(_))
                        ));
                    } else {
                        assert!(plain_rle(indices, 32));
                    }
                    let Some(Compression::General(dictionary)) =
                        &layout.dictionary.as_ref().unwrap().compression
                    else {
                        panic!("expected LZ4-compressed dictionary values");
                    };
                    assert_eq!(
                        dictionary.compression.as_ref().unwrap().scheme(),
                        MetadataCompressionScheme::Lz4
                    );
                    assert!(plain_codec(dictionary.values.as_deref().unwrap(), None));
                }
                (Some(Layout::FullZipLayout(layout)), NullableKeys::FullZipFsst) => {
                    assert_eq!(page.buffer_offsets_and_sizes.len(), 2);
                    assert!(matches!(
                        layout.value_compression.as_ref().unwrap().compression,
                        Some(Compression::Fsst(_))
                    ));
                    assert_eq!(layout.layers, [RepDefLayer::RepdefNullableItem as i32]);
                }
                _ => panic!("unexpected nullable key layout: {layout:?}"),
            }
        }

        let projection = ReaderProjection {
            schema: ordinary.schema().clone(),
            column_indices: (0..columns as u32).collect(),
        };
        let params = ReadBatchParams::Ranges(Arc::new(
            ranges
                .clone()
                .map(|range| range.start as u64..range.end as u64),
        ));
        let selected = ranges
            .clone()
            .map(|range| values.slice(range.start, range.len()));
        let expected =
            arrow_select::concat::concat(&selected.each_ref().map(AsRef::as_ref)).unwrap();
        let batch_size = if is_fsst { 1 } else { 17 };
        let ordinary_batches: Vec<_> = ordinary
            .read_stream_projected(
                params.clone(),
                batch_size,
                1,
                projection.clone(),
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(ordinary_batches.len() > 1);
        let ordinary_batch =
            arrow_select::concat::concat_batches(&ordinary_batches[0].schema(), &ordinary_batches)
                .unwrap();
        for column in ordinary_batch.columns() {
            assert_eq!(column.as_ref(), expected.as_ref());
        }

        let budget = CountingBudget::new(budget_mib << 20);
        let file = fs
            .scheduler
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
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let post_open = budget.used();
        let bytes_to_hold = budget.limit - post_open - if is_fsst { 1024 } else { 64 << 10 };
        let hold = budget.reserve(bytes_to_hold).unwrap();
        let bytes_read = fs.scheduler.stats().bytes_read;
        let error = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Backpressure { .. }));
        assert!(
            error.to_string().contains("test payload budget exhausted"),
            "{error}"
        );
        if is_constant {
            assert_eq!(fs.scheduler.stats().bytes_read, bytes_read);
        }
        assert_eq!(budget.used(), post_open + bytes_to_hold);
        drop(hold);
        assert_eq!(budget.used(), post_open);
        let before = fs.scheduler.stats().bytes_read;
        let admitted = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap()
            .unwrap();
        let batches: Vec<_> = admitted
            .read_stream_projected(
                params,
                batch_size,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        if is_fsst {
            let page = &reader.metadata().column_infos[0].page_infos[0];
            assert!(fs.scheduler.stats().bytes_read - before < page.buffer_offsets_and_sizes[0].1);
        }
        assert_eq!(batches, ordinary_batches);
        let slice = batches[0]["key_0"].slice(0, 1);
        drop((reader, admitted, batches));
        assert!(budget.used() > post_open);
        assert_eq!(slice.as_ref(), expected.slice(0, 1).as_ref());
        drop(slice);
        assert_eq!(budget.used(), 0);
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
                projection.clone(),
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
        drop((admitted, batches));

        // Make the first value's length prefix exceed its indexed byte range.
        // Preflight must report corrupt framing and release the temporary reads.
        let open_bytes = budget.used();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(path_to_filesystem(&fs.tmp_path).unwrap())
            .unwrap();
        file.seek(SeekFrom::Start(page.buffer_offsets_and_sizes[0].0))
            .unwrap();
        file.write_all(&[0xff; 8]).unwrap();
        drop(file);
        let error = reader
            .admit_flat_index_ranges(&[0..1], &projection)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }));
        assert!(
            error.to_string().contains("invalid flat page framing"),
            "{error}"
        );
        assert_eq!(budget.used(), open_bytes);
        drop(reader);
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
        for ranges in [[100..125, 110..130], [160..180, 100..120]] {
            let error = admitted
                .read_stream_projected(
                    ReadBatchParams::Ranges(Arc::from(ranges)),
                    120,
                    1,
                    proj_a.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .err()
                .expect("overlapping or unsorted read");
            assert!(matches!(error, Error::Backpressure { .. }));
            assert!(error.to_string().contains("sorted, non-overlapping ranges"));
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
        let before = budget.used();
        let batch_overhead = ctx.io().reserve_decode_batch(1).unwrap();
        assert!(budget.used() > before);
        drop(batch_overhead);
        assert_eq!(budget.used(), before);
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
            shared_holds: Arc::from([]),
            batch_workspace: batch_decode_workspace([DataType::Int32]).unwrap(),
        });
        assert!(io.has_payload_read_budget());
        assert!(io.supports_whole_page_reads());
        assert_eq!(io.max_iop_size(), Some(64 * 1024 * 1024));
    }

    #[tokio::test]
    async fn admits_sparse_plain_miniblock_read_under_tight_budget_via_selected_chunks() {
        use arrow_array::UInt64Array;

        const N: usize = 262_144;
        let fs = FsFixture::default();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_rowaddr",
            DataType::UInt64,
            false,
        )]));
        let values: Vec<u64> = (0..N as u64).map(|i| (1u64 << 32) + i * 3 + 7).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        // Whole-page Pass-1 bound for a 262,144-row UInt64 page is > 15 MiB;
        // Pass-2 selected-chunk sizing must admit sparse reads within 128 KiB.
        let tight = CountingBudget::new(128 << 10);
        let file = fs
            .scheduler
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                tight.clone(),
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
        let page = &reader.metadata().column_infos[0].page_infos[0];
        assert!(
            try_plain_page_workspace(page, &DataType::UInt64, &[7..8])
                .unwrap()
                .unwrap()
                > (1 << 20),
            "Pass-1 whole-page bound must exceed 1 MiB so Pass-2 selected-chunk path is exercised"
        );

        let ranges = [7..8, 100_000..100_004];
        let admitted = reader
            .admit_flat_index_ranges(&ranges, &projection)
            .await
            .unwrap()
            .expect("Pass-2 selected-chunk admission must succeed within 128 KiB");
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Ranges(Arc::from([7..8, 100_000..100_004])),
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
        let actual = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
        let actual_vals = actual
            .column(0)
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values();
        let expected: Vec<u64> = [7usize, 100_000, 100_001, 100_002, 100_003]
            .into_iter()
            .map(|i| values[i])
            .collect();
        assert_eq!(actual_vals, expected.as_slice());

        drop((actual, batches, admitted, reader));
        for _ in 0..50 {
            if tight.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(tight.used(), 0);
    }

    #[tokio::test]
    async fn refuses_dictionary_encoded_u64_page_exceeding_tight_budget() {
        use arrow_array::UInt64Array;

        // 65,536 distinct 64-bit values repeated 8x (524,288 rows) produces a
        // V2.2 dictionary-encoded UInt64 MiniBlock page whose dictionary alone
        // is 512 KiB (> 320 KiB tight budget).
        const DISTINCT: usize = 65_536;
        const REPEATS: usize = 8;
        const N: usize = DISTINCT * REPEATS;
        let fs = FsFixture::default();
        let mut meta = HashMap::new();
        meta.insert(
            STRUCTURAL_ENCODING_META_KEY.to_string(),
            STRUCTURAL_ENCODING_MINIBLOCK.to_string(),
        );
        let field = Field::new("_rowaddr", DataType::UInt64, false).with_metadata(meta);
        let schema = Arc::new(Schema::new(vec![field]));
        let values: Vec<u64> = (0..N)
            .map(|i| {
                let k = (i % DISTINCT) as u64;
                k.wrapping_mul(0x9E37_79B9_7F4A_7C15) | (1u64 << 63)
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let open_with_budget = |limit: u64| {
            let fs_path = fs.tmp_path.clone();
            let scheduler = fs.scheduler.clone();
            async move {
                let budget = CountingBudget::new(limit);
                let file = scheduler
                    .open_file_with_payload_read_budget(
                        &fs_path,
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
                (budget, reader)
            }
        };

        // Tight 320 KiB budget MUST refuse before decoding the 512 KiB dictionary.
        let (tight, reader) = open_with_budget(320 << 10).await;
        let page = &reader.metadata().column_infos[0].page_infos[0];
        assert!(
            matches!(
                &page.encoding,
                PageEncoding::Structural(enc)
                    if matches!(&enc.layout, Some(Layout::MiniBlockLayout(mb)) if mb.dictionary.is_some())
            ),
            "fixture must physically dictionary-encode the UInt64 column"
        );
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };
        let err = reader
            .admit_flat_index_ranges(&[7..8], &projection)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("test payload budget exhausted"),
            "expected tight budget refusal on 512 KiB dictionary page, got: {err}"
        );
        drop(reader);
        for _ in 0..50 {
            if tight.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(tight.used(), 0);

        // Ample 64 MiB budget MUST admit and decode exact singleton values.
        let (ample, reader) = open_with_budget(64 << 20).await;
        let admitted = reader
            .admit_flat_index_ranges(&[7..8], &projection)
            .await
            .unwrap()
            .expect("ample budget must admit dictionary-encoded UInt64 page");
        let batches: Vec<RecordBatch> = admitted
            .read_stream_projected(
                ReadBatchParams::Range(7..8),
                1,
                1,
                projection,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0]
                .column(0)
                .as_primitive::<arrow_array::types::UInt64Type>()
                .value(0),
            values[7]
        );
        drop((batches, admitted, reader));
        for _ in 0..50 {
            if ample.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(ample.used(), 0);
    }

    #[tokio::test]
    async fn partial_tail_inline_bitpacked_chunk_charges_simd_scratch_across_32_33_boundary() {
        use arrow_array::UInt64Array;

        let fs = FsFixture::default();
        // 2 full 1,024-row chunks + 1 partial tail chunk of exactly 33 rows.
        const TAIL_START: usize = 2048;
        const N: usize = TAIL_START + 33;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_rowaddr",
            DataType::UInt64,
            false,
        )]));
        let values: Vec<u64> = (0..N as u64).map(|i| i * 7 + 11).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let open_with_budget = |limit: u64| {
            let fs_path = fs.tmp_path.clone();
            let scheduler = fs.scheduler.clone();
            async move {
                let budget = CountingBudget::new(limit);
                let file = scheduler
                    .open_file_with_payload_read_budget(
                        &fs_path,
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
                (budget, reader)
            }
        };

        let (probe_budget, probe_reader) = open_with_budget(16 << 20).await;
        let page = &probe_reader.metadata().column_infos[0].page_infos[0];
        let PageEncoding::Structural(enc) = &page.encoding else {
            panic!("expected structural page");
        };
        let Some(Layout::MiniBlockLayout(mb)) = &enc.layout else {
            panic!("expected MiniBlockLayout");
        };
        assert!(
            matches!(
                mb.value_compression
                    .as_ref()
                    .and_then(|c| c.compression.as_ref()),
                Some(Compression::InlineBitpacking(_))
            ),
            "fixture must physically inline-bitpack the UInt64 page"
        );
        let buffers = MiniBlockBuffers::try_new(&page.buffer_offsets_and_sizes, mb).unwrap();
        assert_eq!(buffers.num_chunks(), 3);
        let (meta_start, meta_size) = buffers.chunk_metadata;
        let meta_bytes = probe_reader
            .core
            .scheduler
            .submit_request(vec![meta_start..meta_start + meta_size], 0)
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let (temp_32, out_32) = bounded_page_ranges_decode_bytes(
            &DataType::UInt64,
            page,
            &[TAIL_START as u64..(TAIL_START + 32) as u64],
            meta_size,
            u64::MAX,
            |r| {
                assert_eq!(r, meta_start..meta_start + meta_size);
                Ok(meta_bytes.clone())
            },
            || Ok(()),
        )
        .unwrap();
        let (temp_33, out_33) = bounded_page_ranges_decode_bytes(
            &DataType::UInt64,
            page,
            &[TAIL_START as u64..(TAIL_START + 33) as u64],
            meta_size,
            u64::MAX,
            |r| {
                assert_eq!(r, meta_start..meta_start + meta_size);
                Ok(meta_bytes.clone())
            },
            || Ok(()),
        )
        .unwrap();
        let total_32 = temp_32 + out_32;
        let total_33 = temp_33 + out_33;
        // Crossing 32 -> 33 triggers `InlineBitpacking`'s 1024-element SIMD
        // scratch (`1024 * 8 = 8,192 B`) even though the tail chunk only holds
        // 33 logical values!
        assert!(
            total_33 >= total_32 + 7_500,
            "33-row tail selection ({total_33} B) must charge full 1024-element SIMD scratch over 32-row sparse unpack ({total_32} B)"
        );
        drop((meta_bytes, probe_reader));
        for _ in 0..50 {
            if probe_budget.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(probe_budget.used(), 0);

        // Verify BOTH (1) admission boundary strictly between `total_32` and
        // `total_33` (32 rows admit, 33 rows refuse before decode) AND (2)
        // end-to-end decode boundary (`total_32 + 10 KiB`: 32 rows fully decode
        // while 33 rows refuse, and 64 KiB decodes all 33 rows identically!).
        const BASE_LIMIT: u64 = 64 << 10;
        let between_admit = total_32 + 2_048;
        assert!(between_admit < total_33);
        let between_decode = total_32 + 10_240;
        let projection = |r: &FileReader| ReaderProjection {
            schema: r.schema().clone(),
            column_indices: vec![0],
        };

        // (1a) Admission-only boundary: 32 rows admit, 33 rows refuse before decode.
        let (b32_adm, r32_adm) = open_with_budget(BASE_LIMIT).await;
        let pin32_adm = b32_adm
            .reserve(BASE_LIMIT - b32_adm.used() - between_admit)
            .unwrap();
        let p32_adm = projection(&r32_adm);
        let adm32_only = r32_adm
            .admit_flat_index_ranges(&[TAIL_START..TAIL_START + 32], &p32_adm)
            .await
            .unwrap()
            .expect("32-row sparse unpack must admit under between_admit budget");
        drop((adm32_only, pin32_adm, r32_adm));
        for _ in 0..50 {
            if b32_adm.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(b32_adm.used(), 0);

        let (b33_tight, r33_tight) = open_with_budget(BASE_LIMIT).await;
        let pin33 = b33_tight
            .reserve(BASE_LIMIT - b33_tight.used() - between_admit)
            .unwrap();
        let p33_tight = projection(&r33_tight);
        let err33 = r33_tight
            .admit_flat_index_ranges(&[TAIL_START..TAIL_START + 33], &p33_tight)
            .await
            .unwrap_err();
        assert!(
            err33.to_string().contains("test payload budget exhausted"),
            "33-row tail selection must refuse before decode when 8 KiB SIMD scratch does not fit, got: {err33}"
        );
        drop((pin33, r33_tight));
        for _ in 0..50 {
            if b33_tight.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(b33_tight.used(), 0);

        // (1b) End-to-end decode boundary: 32 rows decode cleanly under
        // `between_decode` while 33 rows refuse due to the +8 KiB SIMD scratch.
        let (b32, r32) = open_with_budget(BASE_LIMIT).await;
        let pin32 = b32
            .reserve(BASE_LIMIT - b32.used() - between_decode)
            .unwrap();
        let p32 = projection(&r32);
        let adm32 = r32
            .admit_flat_index_ranges(&[TAIL_START..TAIL_START + 32], &p32)
            .await
            .unwrap()
            .expect("32-row sparse unpack should admit under between_decode budget");
        let got32: Vec<RecordBatch> = adm32
            .read_stream_projected(
                ReadBatchParams::Range(TAIL_START..TAIL_START + 32),
                32,
                1,
                p32,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            got32[0]
                .column(0)
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values(),
            &values[TAIL_START..TAIL_START + 32]
        );
        drop((got32, adm32, pin32, r32));
        for _ in 0..50 {
            if b32.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(b32.used(), 0);

        let (b33_dec, r33_dec) = open_with_budget(BASE_LIMIT).await;
        let pin33_dec = b33_dec
            .reserve(BASE_LIMIT - b33_dec.used() - between_decode)
            .unwrap();
        let p33_dec = projection(&r33_dec);
        let res33 = async {
            let adm = r33_dec
                .admit_flat_index_ranges(&[TAIL_START..TAIL_START + 33], &p33_dec)
                .await?
                .expect("finite budget");
            adm.read_stream_projected(
                ReadBatchParams::Range(TAIL_START..TAIL_START + 33),
                33,
                1,
                p33_dec,
                FilterExpression::no_filter(),
            )
            .await?
            .try_collect::<Vec<RecordBatch>>()
            .await
        }
        .await;
        let err33_dec = res33.unwrap_err();
        assert!(
            err33_dec
                .to_string()
                .contains("test payload budget exhausted"),
            "33-row decode must refuse under between_decode budget, got: {err33_dec}"
        );
        drop((pin33_dec, r33_dec));
        for _ in 0..50 {
            if b33_dec.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(b33_dec.used(), 0);

        // (2) Ample budget admits and decodes all 33 tail rows identically.
        let (b33_ok, r33_ok) = open_with_budget(BASE_LIMIT).await;
        let p33_ok = projection(&r33_ok);
        let adm33 = r33_ok
            .admit_flat_index_ranges(&[TAIL_START..TAIL_START + 33], &p33_ok)
            .await
            .unwrap()
            .expect("33-row tail selection must admit once 8 KiB SIMD scratch fits");
        let got33: Vec<RecordBatch> = adm33
            .read_stream_projected(
                ReadBatchParams::Range(TAIL_START..TAIL_START + 33),
                33,
                1,
                p33_ok,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            got33[0]
                .column(0)
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values(),
            &values[TAIL_START..TAIL_START + 33]
        );
        drop((got33, adm33, r33_ok));
        for _ in 0..50 {
            if b33_ok.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(b33_ok.used(), 0);
    }

    #[tokio::test]
    async fn selected_plain_miniblock_admission_is_monotonic_across_whole_page_boundary() {
        use arrow_array::UInt64Array;

        let fs = FsFixture::default();
        // 16 chunks (16,384 rows): whole-page workspace is ~950 KiB while
        // selected singleton workspace is ~20 KiB and encoded page is ~40 KiB.
        const N: usize = 16_384;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_rowaddr",
            DataType::UInt64,
            false,
        )]));
        let values: Vec<u64> = (0..N as u64).map(|i| i * 3 + 17).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let try_singleton = |limit: u64| {
            let fs_path = fs.tmp_path.clone();
            let scheduler = fs.scheduler.clone();
            let expected = values[7_000];
            async move {
                let budget = CountingBudget::new(limit);
                let file = scheduler
                    .open_file_with_payload_read_budget(
                        &fs_path,
                        0,
                        &CachedFileSize::unknown(),
                        budget.clone(),
                    )
                    .await?;
                let reader = FileReader::try_open(
                    file,
                    None,
                    Arc::<DecoderPlugins>::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await?;
                let projection = ReaderProjection {
                    schema: reader.schema().clone(),
                    column_indices: vec![0],
                };
                let admitted = reader
                    .admit_flat_index_ranges(&[7_000..7_001], &projection)
                    .await?
                    .expect("finite budget must return admitted reader");
                let batches: Vec<RecordBatch> = admitted
                    .read_stream_projected(
                        ReadBatchParams::Range(7_000..7_001),
                        1,
                        1,
                        projection,
                        FilterExpression::no_filter(),
                    )
                    .await?
                    .try_collect()
                    .await?;
                assert_eq!(
                    batches[0]
                        .column(0)
                        .as_primitive::<arrow_array::types::UInt64Type>()
                        .value(0),
                    expected
                );
                drop((batches, admitted, reader));
                for _ in 0..50 {
                    if budget.used() == 0 {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                assert_eq!(budget.used(), 0);
                Ok::<(), Error>(())
            }
        };

        // Measure the exact whole-page Pass-1 workspace + open overhead so the
        // sweep explicitly crosses the Pass-1 -> Pass-2 transition cliff.
        let (whole_ws, open_used) = {
            let budget = CountingBudget::new(64 << 20);
            let file = fs
                .scheduler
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
            let open_used = budget.used();
            let page = &reader.metadata().column_infos[0].page_infos[0];
            let whole = try_plain_page_workspace(page, &DataType::UInt64, &[7_000..7_001])
                .unwrap()
                .unwrap();
            drop(reader);
            (whole, open_used)
        };

        // Sweep from tight selected budget right across `open_used + whole_ws`
        // (where a naive Pass-1 check would succeed and starve physical I/O!).
        let mut limits = vec![
            64 << 10,
            128 << 10,
            256 << 10,
            open_used + whole_ws - (8 << 10),
            open_used + whole_ws,
            open_used + whole_ws + 512,
            open_used + whole_ws + (4 << 10),
            open_used + whole_ws + (16 << 10),
            open_used + whole_ws + (64 << 10),
            open_used + whole_ws + (256 << 10),
            4 << 20,
        ];
        limits.sort_unstable();
        limits.dedup();
        let mut succeeded_at: Option<u64> = None;
        for limit in limits {
            match try_singleton(limit).await {
                Ok(()) => {
                    succeeded_at.get_or_insert(limit);
                }
                Err(err) => {
                    assert!(
                        succeeded_at.is_none(),
                        "budget inversion detected: read succeeded at {} B but failed at larger limit {} B with: {err}",
                        succeeded_at.unwrap(),
                        limit
                    );
                }
            }
        }
        assert!(
            succeeded_at.is_some_and(|p| p <= 128 << 10),
            "singleton plain miniblock read must succeed at <= 128 KiB, first succeeded at: {succeeded_at:?}"
        );
    }

    #[tokio::test]
    async fn concurrent_sparse_selected_plain_miniblock_reads_share_chunk_metadata_single_flight_and_release_cleanly()
     {
        use arrow_array::UInt64Array;

        let fs = FsFixture::default();
        // 300,000 high-entropy u64 values produce a single > 1 MiB encoded V2.2
        // plain fixed-width mini-block page, exercising direct selected-chunk
        // admission (no whole-page Pass-1 pool spike) and single-flight
        // `chunk_metadata` sharing across overlapping concurrent reads.
        const N: usize = 300_000;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "row_id",
            DataType::UInt64,
            false,
        )]));
        let values: Vec<u64> = (0..N as u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i >> 7))
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt64Array::from(values.clone())) as ArrayRef],
        )
        .unwrap();
        write_lance_file(
            RecordBatchIterator::new([Ok(batch)], schema),
            &fs,
            ConcreteFileVersion::V2_2,
            FileWriterOptions::default(),
        )
        .await;

        let budget = CountingBudget::new(64 << 20);
        let file = fs
            .scheduler
            .open_file_with_payload_read_budget(
                &fs.tmp_path,
                0,
                &CachedFileSize::unknown(),
                budget.clone(),
            )
            .await
            .unwrap();
        let reader = Arc::new(
            FileReader::try_open(
                file,
                None,
                Arc::<DecoderPlugins>::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap(),
        );
        let open_used = budget.used();
        let page = &reader.metadata().column_infos[0].page_infos[0];
        let page_encoded: u64 = page
            .buffer_offsets_and_sizes
            .iter()
            .map(|&(_, sz)| sz)
            .sum();
        assert!(
            page_encoded > 1024 * 1024,
            "fixture page must exceed 1 MiB encoded to exercise direct sparse selection (got {page_encoded})"
        );
        let whole_ws = try_plain_page_workspace(page, &DataType::UInt64, &[0..256])
            .unwrap()
            .unwrap();
        let projection = ReaderProjection {
            schema: reader.schema().clone(),
            column_indices: vec![0],
        };

        // Hold all 8 admitted readers simultaneously so `admitted_inflight_ranges`
        // shares the single `chunk_metadata` buffer across all 8 readers.
        let targets: Vec<Range<usize>> = (0..8)
            .map(|i| {
                let start = i * 32_768;
                start..start + 256
            })
            .collect();
        let _ = fs.storage.io_stats_incremental();
        let admitted_readers = futures::future::try_join_all(targets.iter().map(|range| {
            let reader = Arc::clone(&reader);
            let projection = projection.clone();
            let range = range.clone();
            async move {
                reader
                    .admit_flat_index_ranges(std::slice::from_ref(&range), &projection)
                    .await
                    .map(|opt| opt.expect("finite budget must admit sparse chunk"))
            }
        }))
        .await
        .unwrap();
        let meta_io = fs.storage.io_stats_incremental();
        assert_eq!(
            meta_io.read_iops, 1,
            "8 overlapping sparse admissions must share 1 single-flight chunk_metadata read, got {} IOPs",
            meta_io.read_iops
        );
        assert!(
            budget.used() < open_used + whole_ws,
            "8 concurrent sparse admissions must not spike to whole-page bound (used={}, open+whole={})",
            budget.used(),
            open_used + whole_ws
        );

        // Decode all 8 chunks and verify bit-exact values.
        for (admitted, range) in admitted_readers.into_iter().zip(&targets) {
            let batches: Vec<RecordBatch> = admitted
                .read_stream_projected(
                    ReadBatchParams::Range(range.clone()),
                    256,
                    1,
                    projection.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let col = batches[0]
                .column(0)
                .as_primitive::<arrow_array::types::UInt64Type>();
            assert_eq!(col.values().as_ref(), &values[range.clone()]);
        }

        // Once all 8 admitted readers and batches drop, Weak cache entries drop
        // immediately and pool usage returns to exact `open_used`.
        for _ in 0..50 {
            if budget.used() == open_used {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            budget.used(),
            open_used,
            "dropping all overlapping admitted readers must release shared chunk_metadata hold cleanly"
        );
        drop(reader);
        for _ in 0..50 {
            if budget.used() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(budget.used(), 0);
    }
}
