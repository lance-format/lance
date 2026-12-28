// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use core::panic;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, Weak};

use arrow_array::ArrayRef;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, NullBuffer, ScalarBuffer, bit_util};
use futures::TryFutureExt;

use futures::{FutureExt, future::BoxFuture};

use crate::array_encoding::logical::primitive::PrimitiveFieldDecoder;
use crate::array_encoding::v20_budget::{
    LivePayloadGuard, V20AdmissionController, V20PageCacheGuard, V20PageCacheHandles,
    V20PageController, coalesce_physical_ranges,
};
use crate::buffer::LanceBuffer;
use crate::data::{
    BlockInfo, DataBlock, FixedWidthDataBlock, NullableDataBlock, VariableWidthBlock,
};
use crate::decoder::LogicalPageDecoder;
use crate::encoder::{ArrayEncoder, EncodedArray};
use crate::encodings::physical::block::{
    BufferCompressor, CompressionConfig, GeneralBufferCompressor,
};
use crate::format::ProtobufUtils;
use crate::{
    EncodingsIo,
    decoder::{PageScheduler, PrimitivePageDecoder},
};

use arrow_array::{PrimitiveArray, UInt64Array};
use arrow_schema::DataType;
use lance_core::{Error, Result};

fn oversized_binary_batch_error(num_rows: u64, num_bytes: u64) -> Error {
    Error::not_supported(format!(
        "Could not create array with more than 2GiB of string/binary data in a single batch \
         ({} rows would require {} bytes). Please reduce the batch_size, set \
         LANCE_DEFAULT_BATCH_SIZE to a smaller value, or convert the column to \
         large_string/large_binary.",
        num_rows, num_bytes
    ))
}

fn oversized_large_binary_batch_error(num_rows: u64, num_bytes: u64) -> Error {
    Error::not_supported(format!(
        "Could not create large_string/large_binary array in a single batch because {} rows \
         would require {} bytes, which exceeds i64::MAX. Please reduce the batch_size or set \
         LANCE_DEFAULT_BATCH_SIZE to a smaller value.",
        num_rows, num_bytes
    ))
}

struct IndicesNormalizer {
    indices: Vec<u64>,
    validity: BooleanBufferBuilder,
    null_adjustment: u64,
}

impl IndicesNormalizer {
    fn new(num_rows: u64, null_adjustment: u64) -> Self {
        let mut indices = Vec::with_capacity(num_rows as usize);
        indices.push(0);
        Self {
            indices,
            validity: BooleanBufferBuilder::new(num_rows as usize),
            null_adjustment,
        }
    }

    fn normalize(&self, val: u64) -> (bool, u64) {
        if val >= self.null_adjustment {
            (false, val - self.null_adjustment)
        } else {
            (true, val)
        }
    }

    fn extend(&mut self, new_indices: &PrimitiveArray<UInt64Type>, is_start: bool) -> Result<()> {
        let mut last = *self.indices.last().unwrap();
        if is_start {
            let (is_valid, val) = self.normalize(new_indices.value(0));
            self.indices.push(val);
            self.validity.append(is_valid);
            last += val;
        }
        let mut prev = self.normalize(*new_indices.values().first().unwrap()).1;
        for (i, w) in new_indices.values().windows(2).enumerate() {
            let (is_valid, val) = self.normalize(w[1]);
            let next = match val.checked_sub(prev) {
                Some(delta) => delta + last,
                None => {
                    return Err(lance_core::Error::invalid_input(format!(
                        "corrupt binary page: normalized offset {} is less than previous offset {} \
                             at index {}, null_adjustment={}, raw values were [{}, {}]. \
                             This usually indicates the file data has been corrupted.",
                        val, prev, i, self.null_adjustment, w[0], w[1]
                    )));
                }
            };
            self.indices.push(next);
            self.validity.append(is_valid);
            prev = val;
            last = next;
        }
        Ok(())
    }

    fn into_parts(mut self) -> (Vec<u64>, BooleanBuffer) {
        (self.indices, self.validity.finish())
    }
}

#[derive(Debug)]
pub struct BinaryPageScheduler {
    indices_scheduler: Arc<dyn PageScheduler>,
    bytes_scheduler: Arc<dyn PageScheduler>,
    offsets_type: DataType,
    null_adjustment: u64,
    page_caches: V20PageCacheHandles,
}

impl BinaryPageScheduler {
    pub fn new(
        indices_scheduler: Arc<dyn PageScheduler>,
        bytes_scheduler: Arc<dyn PageScheduler>,
        offsets_type: DataType,
        null_adjustment: u64,
    ) -> Self {
        Self {
            indices_scheduler,
            bytes_scheduler,
            offsets_type,
            null_adjustment,
            page_caches: V20PageCacheHandles::default(),
        }
    }

    pub(crate) fn with_page_caches(mut self, page_caches: V20PageCacheHandles) -> Self {
        self.page_caches = page_caches;
        self
    }

    fn decode_indices(decoder: Arc<dyn PrimitivePageDecoder>, num_rows: u64) -> Result<ArrayRef> {
        let mut primitive_wrapper =
            PrimitiveFieldDecoder::new_from_data(decoder, DataType::UInt64, num_rows, false);
        let drained_task = primitive_wrapper.drain(num_rows)?;
        let indices_decode_task = drained_task.task;
        indices_decode_task.decode().map(|(arr, _)| arr)
    }

    /// Deferred V2.0 scheduling path used when `batch_size_bytes` admission is active.
    ///
    /// Lazily loads a bounded sliding window of row offsets, validity, and physical byte
    /// ranges (preserving nonzero start and disjoint sparse selections) in Phase 1 — never
    /// spawning eager whole-page offset tasks up front across all projected columns/pages —
    /// and Phase 3 lazily schedules only the coalesced physical byte ranges for the admitted
    /// `[skip .. skip + safe_rows)` prefix.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn schedule_ranges_deferred(
        &self,
        ranges: &[std::ops::Range<u64>],
        offsets_io: &Arc<dyn EncodingsIo>,
        payload_io: Arc<dyn EncodingsIo>,
        top_level_row: u64,
        path: Vec<u32>,
        admission: Arc<V20AdmissionController>,
        expansion_factor: u64,
    ) -> Box<dyn PrimitivePageDecoder> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        let state = Arc::new(DeferredBinaryPageState {
            num_rows,
            ranges: ranges.to_vec(),
            indices_scheduler: self.indices_scheduler.clone(),
            offsets_io: offsets_io.clone(),
            null_adjustment: self.null_adjustment,
            offsets_type: self.offsets_type.clone(),
            bytes_scheduler: self.bytes_scheduler.clone(),
            payload_io,
            top_level_row,
            admission: Arc::downgrade(&admission),
            expansion_factor: expansion_factor.max(1),
            offset_window_init: tokio::sync::Mutex::new(()),
            offset_window: Mutex::new(None),
            chunks: Mutex::new(BTreeMap::new()),
            page_caches: V20PageCacheGuard::new(self.page_caches.clone()),
        });
        admission.register_page(path, state.clone());
        Box::new(DeferredBinaryPageDecoder { state })
    }
}

/// Slices logical row interval `[start_row .. end_row)` out of physical `ranges`.
fn slice_logical_ranges(
    ranges: &[std::ops::Range<u64>],
    start_row: u64,
    end_row: u64,
) -> Vec<std::ops::Range<u64>> {
    if start_row >= end_row {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut logical_pos = 0u64;
    for r in ranges {
        let len = r.end - r.start;
        let r_logical_end = logical_pos + len;
        if r_logical_end > start_row && logical_pos < end_row {
            let ov_start = start_row.max(logical_pos);
            let ov_end = end_row.min(r_logical_end);
            let phys_start = r.start + (ov_start - logical_pos);
            let phys_end = r.start + (ov_end - logical_pos);
            out.push(phys_start..phys_end);
        }
        logical_pos = r_logical_end;
        if logical_pos >= end_row {
            break;
        }
    }
    out
}

struct DeferredBinaryOffsetsWindow {
    start_row: u64,
    end_row: u64,
    decoded_indices: UInt64Array,
    validity: BooleanBuffer,
    phys_ranges: Vec<(u64, u64)>,
}

struct LoadedBinaryChunk {
    start_row: u64,
    end_row: u64,
    base_byte_offset: u64,
    offsets: Arc<DeferredBinaryOffsetsWindow>,
    bytes_decoder: Option<Arc<dyn PrimitivePageDecoder>>,
    remaining_rows: u64,
    guard: Arc<LivePayloadGuard>,
}

struct DeferredBinaryPageState {
    num_rows: u64,
    ranges: Vec<std::ops::Range<u64>>,
    indices_scheduler: Arc<dyn PageScheduler>,
    offsets_io: Arc<dyn EncodingsIo>,
    null_adjustment: u64,
    offsets_type: DataType,
    bytes_scheduler: Arc<dyn PageScheduler>,
    payload_io: Arc<dyn EncodingsIo>,
    top_level_row: u64,
    admission: Weak<V20AdmissionController>,
    expansion_factor: u64,
    offset_window_init: tokio::sync::Mutex<()>,
    offset_window: Mutex<Option<Arc<DeferredBinaryOffsetsWindow>>>,
    chunks: Mutex<BTreeMap<u64, LoadedBinaryChunk>>,
    page_caches: V20PageCacheGuard,
}

impl std::fmt::Debug for DeferredBinaryPageState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredBinaryPageState")
            .field("num_rows", &self.num_rows)
            .field("offsets_type", &self.offsets_type)
            .field("expansion_factor", &self.expansion_factor)
            .finish()
    }
}

impl DeferredBinaryPageState {
    fn bytes_per_offset(&self) -> u64 {
        match self.offsets_type {
            DataType::Int32 => 4,
            DataType::Int64 => 8,
            _ => 8,
        }
    }

    fn get_window_covering(
        &self,
        start_row: u64,
        end_row: u64,
    ) -> Result<Arc<DeferredBinaryOffsetsWindow>> {
        let win = self.offset_window.lock().unwrap().clone().ok_or_else(|| {
            Error::internal("V2.0 deferred binary page accessed before offsets were loaded")
        })?;
        if start_row < win.start_row || end_row > win.end_row {
            return Err(Error::internal(format!(
                "V2.0 deferred binary page requested rows {start_row}..{end_row} outside loaded offset window {}..{}",
                win.start_row, win.end_row
            )));
        }
        Ok(win)
    }
}

impl V20PageController for DeferredBinaryPageState {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn ensure_offsets_loaded(&self, rows_to_skip: u64, min_rows: u64) -> BoxFuture<'_, Result<()>> {
        async move {
            if rows_to_skip >= self.num_rows {
                return Ok(());
            }
            let min_end = rows_to_skip
                .saturating_add(min_rows.max(1))
                .min(self.num_rows);
            if let Some(win) = self.offset_window.lock().unwrap().as_ref()
                && win.start_row <= rows_to_skip
                && min_end <= win.end_row
            {
                return Ok(());
            }

            let _init_guard = self.offset_window_init.lock().await;
            if let Some(win) = self.offset_window.lock().unwrap().as_ref()
                && win.start_row <= rows_to_skip
                && min_end <= win.end_row
            {
                return Ok(());
            }

            // Free any previous window's offset/range arrays BEFORE loading the next window.
            *self.offset_window.lock().unwrap() = None;

            let (default_window_rows, pool_budget) =
                if let Some(admission) = self.admission.upgrade() {
                    let cfg = admission.config();
                    let active_cols = admission.active_column_count().max(1) as u64;
                    // Each row in `DeferredBinaryOffsetsWindow` holds ~24 B (8 B normalized
                    // offset + 16 B physical range) plus ~8 B transient raw index during
                    // decode (~32 B/row). Use a bounded metadata budget (at least 256 KiB
                    // total across all active columns when memory permits) so tiny
                    // `batch_size_bytes` hints don't fragment remote offset reads into
                    // dozens of tiny sequential GETs, while bounding aggregate metadata.
                    let meta_floor = if active_cols <= 4 {
                        1024 * 1024
                    } else {
                        256 * 1024
                    };
                    let meta_budget = if cfg.pool_budget < u64::MAX {
                        cfg.batch_budget
                            .max(meta_floor)
                            .min(cfg.pool_budget / 16)
                    } else {
                        cfg.batch_budget.max(meta_floor)
                    };
                    let rows = (meta_budget / (32 * active_cols)).clamp(256, 32_768);
                    (rows, cfg.pool_budget)
                } else {
                    (32_768, u64::MAX)
                };

            let want_rows = default_window_rows.max(min_rows.max(1));
            let window_end = rows_to_skip.saturating_add(want_rows).min(self.num_rows);
            let window_rows = window_end - rows_to_skip;

            // If an indivisible single nested list row demands more child items than fit in
            // half the explicit memory pool as metadata alone, reject cleanly before reading.
            if min_rows > default_window_rows
                && pool_budget < u64::MAX
                && window_rows.saturating_mul(24) > pool_budget / 2
            {
                return Err(Error::not_supported(format!(
                    "V2.0 binary offset metadata for indivisible {window_rows} items (~{} bytes) \
                     exceeds memory budget {} bytes",
                    window_rows.saturating_mul(24),
                    pool_budget
                )));
            }

            let sub_ranges = slice_logical_ranges(&self.ranges, rows_to_skip, window_end);
            let indices_ranges: Vec<std::ops::Range<u64>> = sub_ranges
                .iter()
                .map(|range| {
                    if range.start != 0 {
                        (range.start - 1)..range.end
                    } else {
                        0..range.end
                    }
                })
                .collect();
            let indices_num_rows: u64 = indices_ranges.iter().map(|r| r.end - r.start).sum();

            let indices_decoder = Arc::from(
                self.indices_scheduler
                    .schedule_ranges(&indices_ranges, &self.offsets_io, self.top_level_row)
                    .await?,
            );
            let indices = BinaryPageScheduler::decode_indices(indices_decoder, indices_num_rows)?;
            let decoded_indices = indices.as_primitive::<UInt64Type>();

            let mut indices_builder = IndicesNormalizer::new(window_rows, self.null_adjustment);
            let mut phys_ranges = Vec::with_capacity(window_rows as usize);
            let mut curr_offset_index = 0usize;

            for curr_row_range in &sub_ranges {
                let row_start = curr_row_range.start;
                let curr_range_len = (curr_row_range.end - row_start) as usize;

                let curr_indices = if row_start == 0 {
                    let slice = decoded_indices.slice(0, curr_range_len);
                    curr_offset_index = curr_range_len;
                    slice
                } else {
                    let slice = decoded_indices.slice(curr_offset_index, curr_range_len + 1);
                    curr_offset_index += curr_range_len + 1;
                    slice
                };

                let values = curr_indices.values();
                if row_start == 0 {
                    let first_end = indices_builder.normalize(values[0]).1;
                    phys_ranges.push((0, first_end));
                    let mut prev = first_end;
                    for &raw in &values[1..] {
                        let end = indices_builder.normalize(raw).1;
                        if end < prev {
                            return Err(Error::invalid_input(format!(
                                "corrupt binary page: normalized offset {end} is less than previous offset {prev}"
                            )));
                        }
                        phys_ranges.push((prev, end));
                        prev = end;
                    }
                } else {
                    let mut prev = indices_builder.normalize(values[0]).1;
                    for &raw in &values[1..] {
                        let end = indices_builder.normalize(raw).1;
                        if end < prev {
                            return Err(Error::invalid_input(format!(
                                "corrupt binary page: normalized offset {end} is less than previous offset {prev}"
                            )));
                        }
                        phys_ranges.push((prev, end));
                        prev = end;
                    }
                }

                indices_builder.extend(&curr_indices, row_start == 0)?;
            }

            let (indices, validity) = indices_builder.into_parts();
            let decoded_indices = UInt64Array::from(indices);
            debug_assert_eq!(phys_ranges.len(), window_rows as usize);
            *self.offset_window.lock().unwrap() = Some(Arc::new(DeferredBinaryOffsetsWindow {
                start_row: rows_to_skip,
                end_row: window_end,
                decoded_indices,
                validity,
                phys_ranges,
            }));
            Ok(())
        }
        .boxed()
    }

    fn loaded_chunk_rows_from(&self, rows_to_skip: u64) -> Option<u64> {
        let chunk_rem = {
            let chunks = self.chunks.lock().unwrap();
            chunks
                .range(..=rows_to_skip)
                .next_back()
                .and_then(|(_, chunk)| {
                    (rows_to_skip >= chunk.start_row && rows_to_skip < chunk.end_row)
                        .then_some(chunk.end_row - rows_to_skip)
                })
        };
        let window_rem = {
            let win = self.offset_window.lock().unwrap();
            win.as_ref().and_then(|w| {
                (rows_to_skip >= w.start_row && rows_to_skip < w.end_row)
                    .then_some(w.end_row - rows_to_skip)
            })
        };
        match (chunk_rem, window_rem) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn has_loaded_chunk_at(&self, rows_to_skip: u64) -> bool {
        let chunks = self.chunks.lock().unwrap();
        chunks
            .range(..=rows_to_skip)
            .next_back()
            .is_some_and(|(_, chunk)| {
                rows_to_skip >= chunk.start_row && rows_to_skip < chunk.end_row
            })
    }

    fn loaded_metadata_rows_from(&self, rows_to_skip: u64) -> u64 {
        let win = self.offset_window.lock().unwrap();
        win.as_ref()
            .and_then(|w| {
                (rows_to_skip >= w.start_row && rows_to_skip < w.end_row)
                    .then_some(w.end_row - rows_to_skip)
            })
            .unwrap_or(0)
    }

    fn prefix_decoded_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        let end_row = rows_to_skip + num_rows;
        let win = self.get_window_covering(rows_to_skip, end_row)?;
        let rel_start = (rows_to_skip - win.start_row) as usize;
        let rel_end = (end_row - win.start_row) as usize;
        let start = win.decoded_indices.value(rel_start);
        let end = win.decoded_indices.value(rel_end);
        let raw_payload = end.saturating_sub(start);
        let payload = raw_payload.saturating_mul(self.expansion_factor);
        let overhead = (num_rows + 1)
            .saturating_mul(self.bytes_per_offset())
            .saturating_add(num_rows.div_ceil(8));
        Ok(payload.saturating_add(overhead))
    }

    fn load_payload_prefix(&self, rows_to_skip: u64, num_rows: u64) -> BoxFuture<'_, Result<()>> {
        async move {
            if num_rows == 0 {
                return Ok(());
            }
            let end_row = rows_to_skip + num_rows;
            {
                let chunks = self.chunks.lock().unwrap();
                if let Some((_, existing)) = chunks.range(..=rows_to_skip).next_back()
                    && existing.start_row <= rows_to_skip
                    && end_row <= existing.end_row
                {
                    return Ok(());
                }
            }
            let win = self.get_window_covering(rows_to_skip, end_row)?;
            let rel_start = (rows_to_skip - win.start_row) as usize;
            let rel_end = (end_row - win.start_row) as usize;
            let base_byte_offset = win.decoded_indices.value(rel_start);
            let end_byte_offset = win.decoded_indices.value(rel_end);
            let payload_bytes = end_byte_offset.saturating_sub(base_byte_offset);
            let coalesced = coalesce_physical_ranges(&win.phys_ranges[rel_start..rel_end]);

            // For uncompressed buffers under an explicit memory pool, reserve the payload
            // capacity BEFORE submitting payload I/O so mixed retained + binary projections
            // cannot exceed `pool_budget`. Compressed buffers enforce transient codec pool
            // admission inside `ValuePageScheduler`, then charge their live slice below.
            let pre_guard = if self.page_caches.is_empty()
                && let Some(adm) = self.admission.upgrade()
                && adm.config().pool_budget < u64::MAX
            {
                Some(adm.reserve_live_payload(payload_bytes).await?)
            } else {
                None
            };

            let bytes_decoder = if coalesced.is_empty() {
                None
            } else {
                let decoder = self
                    .bytes_scheduler
                    .schedule_ranges(&coalesced, &self.payload_io, self.top_level_row)
                    .await?;
                Some(Arc::from(decoder))
            };
            // For top-level pages (`!is_child_window`), once the final selected row in
            // this page has been fetched, no subsequent batch can reuse its decompression
            // cache (LZ4 buffer or Zstd cursor). Child-window pages are released in
            // `load_payload_for_range` / `clear_except` so a physical page spanning
            // multiple sliding `List` child windows stays warm across window boundaries.
            let is_child_window = self
                .admission
                .upgrade()
                .is_some_and(|a| a.is_child_window());
            if !is_child_window && end_row >= self.num_rows {
                self.release_page_caches();
            }

            let guard = if let Some(g) = pre_guard {
                Arc::new(g)
            } else if let Some(adm) = self.admission.upgrade()
                && adm.config().pool_budget < u64::MAX
            {
                Arc::new(adm.reserve_live_payload(payload_bytes).await?)
            } else {
                Arc::new(LivePayloadGuard::new(&self.admission, payload_bytes))
            };
            let _dropped = {
                let mut chunks = self.chunks.lock().unwrap();
                let mut dropped = Vec::new();
                if let Some((&prev_key, prev)) = chunks.range_mut(..rows_to_skip).next_back()
                    && prev.end_row > rows_to_skip
                {
                    let abandoned = prev.end_row - rows_to_skip;
                    prev.end_row = rows_to_skip;
                    prev.remaining_rows = prev.remaining_rows.saturating_sub(abandoned);
                    if prev.remaining_rows == 0
                        && let Some(c) = chunks.remove(&prev_key)
                    {
                        dropped.push(c.guard);
                    }
                }
                if let Some(prev) = chunks.insert(
                    rows_to_skip,
                    LoadedBinaryChunk {
                        start_row: rows_to_skip,
                        end_row,
                        base_byte_offset,
                        offsets: win,
                        bytes_decoder,
                        remaining_rows: num_rows,
                        guard,
                    },
                ) {
                    dropped.push(prev.guard);
                }
                dropped
            };
            Ok(())
        }
        .boxed()
    }

    fn page_cache_handles(&self) -> V20PageCacheHandles {
        self.page_caches.handles()
    }

    fn release_page_caches(&self) {
        self.page_caches.release_all();
    }

    fn release_page_caches_except(&self, keep: &V20PageCacheHandles) {
        self.page_caches.release_except(keep);
    }
}

struct DeferredBinaryPageDecoder {
    state: Arc<DeferredBinaryPageState>,
}

impl PrimitivePageDecoder for DeferredBinaryPageDecoder {
    fn variable_width_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
        if num_rows == 0 {
            return Ok(Some(0));
        }
        let end_row = rows_to_skip + num_rows;
        let win = self.state.get_window_covering(rows_to_skip, end_row)?;
        let rel_start = (rows_to_skip - win.start_row) as usize;
        let rel_end = (end_row - win.start_row) as usize;
        let value_bytes = win.decoded_indices.value(rel_end) - win.decoded_indices.value(rel_start);
        Ok(Some(value_bytes))
    }

    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        let end_row = rows_to_skip + num_rows;

        let (base_byte_offset, offsets, bytes_decoder, _active_guard, _removed_guard) = {
            let mut chunks = self.state.chunks.lock().unwrap();
            let chunk_key = chunks
                .range(..=rows_to_skip)
                .next_back()
                .and_then(|(&k, c)| {
                    (c.start_row <= rows_to_skip && end_row <= c.end_row).then_some(k)
                })
                .ok_or_else(|| {
                    Error::internal(format!(
                        "V2.0 deferred binary page missing loaded chunk for rows {rows_to_skip}..{end_row}"
                    ))
                })?;
            let chunk = chunks.get_mut(&chunk_key).unwrap();
            let base = chunk.base_byte_offset;
            let offsets = chunk.offsets.clone();
            let decoder = chunk.bytes_decoder.clone();
            let active_guard = chunk.guard.clone();
            chunk.remaining_rows = chunk.remaining_rows.saturating_sub(num_rows);
            let removed = if chunk.remaining_rows == 0 {
                chunks.remove(&chunk_key).map(|c| c.guard)
            } else {
                None
            };
            (base, offsets, decoder, active_guard, removed)
        };

        let rel_skip = rows_to_skip - offsets.start_row;
        decode_binary_block(
            &offsets.decoded_indices,
            &self.state.offsets_type,
            &offsets.validity,
            bytes_decoder.as_deref(),
            base_byte_offset,
            rel_skip,
            num_rows,
        )
    }
}

struct IndirectData {
    decoded_indices: UInt64Array,
    offsets_type: DataType,
    validity: BooleanBuffer,
    bytes_decoder_fut: BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>>,
}

impl PageScheduler for BinaryPageScheduler {
    fn schedule_ranges(
        &self,
        ranges: &[std::ops::Range<u64>],
        scheduler: &Arc<dyn EncodingsIo>,
        top_level_row: u64,
    ) -> BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>> {
        // ranges corresponds to row ranges that the user wants to fetch.
        // if user wants row range a..b
        // Case 1: if a != 0, we need indices a-1..b to decode
        // Case 2: if a = 0, we need indices 0..b to decode
        let indices_ranges = ranges
            .iter()
            .map(|range| {
                if range.start != 0 {
                    (range.start - 1)..range.end
                } else {
                    0..range.end
                }
            })
            .collect::<Vec<std::ops::Range<u64>>>();

        // We schedule all the indices for decoding together
        // This is more efficient compared to scheduling them one by one (reduces speed significantly for random access)
        let indices_page_decoder =
            self.indices_scheduler
                .schedule_ranges(&indices_ranges, scheduler, top_level_row);

        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        let indices_num_rows = indices_ranges.iter().map(|r| r.end - r.start).sum::<u64>();

        let ranges = ranges.to_vec();
        let copy_scheduler = scheduler.clone();
        let copy_bytes_scheduler = self.bytes_scheduler.clone();
        let null_adjustment = self.null_adjustment;
        let offsets_type = self.offsets_type.clone();

        lance_core::utils::tokio::spawn(async move {
            // For the following data:
            // "abcd", "hello", "abcd", "apple", "hello", "abcd"
            //   4,        9,     13,      18,      23,     27
            // e.g. want to scan rows 0, 2, 4
            // i.e. offsets are 4 | 9, 13 | 18, 23
            // Normalization is required for decoding later on
            // Normalize each part: 0, 4 | 0, 4 | 0, 5
            // Remove leading zeros except first one: 0, 4 | 4 | 5
            // Cumulative sum: 0, 4 | 8 | 13
            // These are the normalized offsets stored in decoded_indices
            // Rest of the workflow is continued later in BinaryPageDecoder
            let indices_decoder = Arc::from(indices_page_decoder.await?);
            let indices = Self::decode_indices(indices_decoder, indices_num_rows)?;
            let decoded_indices = indices.as_primitive::<UInt64Type>();

            let mut indices_builder = IndicesNormalizer::new(num_rows, null_adjustment);
            let mut bytes_ranges = Vec::new();
            let mut curr_offset_index = 0;

            for curr_row_range in ranges.iter() {
                let row_start = curr_row_range.start;
                let curr_range_len = (curr_row_range.end - row_start) as usize;

                let curr_indices;

                if row_start == 0 {
                    curr_indices = decoded_indices.slice(0, curr_range_len);
                    curr_offset_index = curr_range_len;
                } else {
                    curr_indices = decoded_indices.slice(curr_offset_index, curr_range_len + 1);
                    curr_offset_index += curr_range_len + 1;
                }

                let first = if row_start == 0 {
                    0
                } else {
                    indices_builder
                        .normalize(*curr_indices.values().first().unwrap())
                        .1
                };
                let last = indices_builder
                    .normalize(*curr_indices.values().last().unwrap())
                    .1;

                if first != last {
                    bytes_ranges.push(first..last);
                }

                indices_builder.extend(&curr_indices, row_start == 0)?;
            }

            let (indices, validity) = indices_builder.into_parts();
            let decoded_indices = UInt64Array::from(indices);

            // In the indirect task we schedule the bytes, but we do not await them.  We don't want to
            // await the bytes until the decoder is ready for them so that we don't release the backpressure
            // too early
            let bytes_decoder_fut =
                copy_bytes_scheduler.schedule_ranges(&bytes_ranges, &copy_scheduler, top_level_row);

            Ok(IndirectData {
                decoded_indices,
                validity,
                offsets_type,
                bytes_decoder_fut,
            })
        })
        // Propagate join panic
        .map(|join_handle| join_handle.unwrap())
        .and_then(|indirect_data| {
            async move {
                // Later, this will be called once the decoder actually starts polling.  At that point
                // we await the bytes (releasing the backpressure)
                let bytes_decoder = indirect_data.bytes_decoder_fut.await?;
                Ok(Box::new(BinaryPageDecoder {
                    decoded_indices: indirect_data.decoded_indices,
                    offsets_type: indirect_data.offsets_type,
                    validity: indirect_data.validity,
                    bytes_decoder,
                }) as Box<dyn PrimitivePageDecoder>)
            }
        })
        .boxed()
    }
}

struct BinaryPageDecoder {
    decoded_indices: UInt64Array,
    offsets_type: DataType,
    validity: BooleanBuffer,
    bytes_decoder: Box<dyn PrimitivePageDecoder>,
}

impl PrimitivePageDecoder for BinaryPageDecoder {
    fn variable_width_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
        if num_rows == 0 {
            return Ok(Some(0));
        }
        // `decoded_indices` holds one cumulative byte offset per row plus a final
        // sentinel, so the value bytes for the requested rows are the difference
        // between the bounding entries.  Only value bytes count: Arrow's i32
        // limit constrains the final offset value, not the offset buffer size.
        let value_bytes = self
            .decoded_indices
            .value((rows_to_skip + num_rows) as usize)
            - self.decoded_indices.value(rows_to_skip as usize);
        Ok(Some(value_bytes))
    }

    // Continuing the example from BinaryPageScheduler
    // Suppose batch_size = 2. Then first, rows_to_skip=0, num_rows=2
    // Need to scan 2 rows
    // First row will be 4-0=4 bytes, second also 8-4=4 bytes.
    // Allocate 8 bytes capacity.
    // Next rows_to_skip=2, num_rows=1
    // Skip 8 bytes. Allocate 5 bytes capacity.
    //
    // The normalized offsets are [0, 4, 8, 13]
    // We only need [8, 13] to decode in this case.
    // These need to be normalized in order to build the string later
    // So return [0, 5]
    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        decode_binary_block(
            &self.decoded_indices,
            &self.offsets_type,
            &self.validity,
            Some(self.bytes_decoder.as_ref()),
            0,
            rows_to_skip,
            num_rows,
        )
    }
}

/// Copies the validity bits of `target_validity` into a packed byte vector of
/// length `ceil(target_validity.len(), 8)`, masking any unused trailing bits in
/// the final byte.
fn copy_validity_bytes(target_validity: &BooleanBuffer) -> Vec<u8> {
    let num_rows = target_validity.len();
    let num_validity_bytes = arrow_buffer::bit_util::ceil(num_rows, 8);
    let mut validity_buffer = Vec::with_capacity(num_validity_bytes);

    let bit_offset = target_validity.offset() % 8;
    if bit_offset == 0 {
        let byte_offset = target_validity.offset() / 8;
        let src = target_validity.inner().as_slice();
        validity_buffer.extend_from_slice(&src[byte_offset..byte_offset + num_validity_bytes]);
        let rem_bits = num_rows % 8;
        if rem_bits != 0
            && let Some(last) = validity_buffer.last_mut()
        {
            *last &= (1_u8 << rem_bits) - 1;
        }
    } else {
        let chunks = target_validity.bit_chunks();
        for chunk in chunks.iter() {
            validity_buffer.extend_from_slice(&chunk.to_le_bytes());
        }
        let rem_bytes = arrow_buffer::bit_util::ceil(chunks.remainder_len(), 8);
        if rem_bytes > 0 {
            let rem = chunks.remainder_bits().to_le_bytes();
            validity_buffer.extend_from_slice(&rem[..rem_bytes]);
        }
    }

    validity_buffer
}

fn decode_binary_block(
    decoded_indices: &UInt64Array,
    offsets_type: &DataType,
    validity: &BooleanBuffer,
    bytes_decoder: Option<&dyn PrimitivePageDecoder>,
    base_byte_offset: u64,
    rows_to_skip: u64,
    num_rows: u64,
) -> Result<DataBlock> {
    // STEP 1: validity buffer
    let target_validity = validity.slice(rows_to_skip as usize, num_rows as usize);
    let has_nulls = target_validity.count_set_bits() < target_validity.len();

    let validity_buffer = has_nulls.then(|| copy_validity_bytes(&target_validity));

    // STEP 2: offsets buffer
    let bytes_per_offset = match offsets_type {
        DataType::Int32 => 4,
        DataType::Int64 => 8,
        _ => panic!("Unsupported offsets type"),
    };

    let target_offsets = decoded_indices.slice(rows_to_skip as usize, (num_rows + 1) as usize);
    let target_vec = target_offsets.values();
    let start = target_vec[0];
    let end = *target_vec.last().unwrap();
    let num_bytes = end - start;
    let offsets_buffer = match bytes_per_offset {
        4 => {
            if num_bytes > i32::MAX as u64 {
                return Err(oversized_binary_batch_error(num_rows, num_bytes));
            }
            ScalarBuffer::from_iter(target_vec.iter().map(|&offset| (offset - start) as i32))
                .into_inner()
        }
        8 => {
            if num_bytes > i64::MAX as u64 {
                return Err(oversized_large_binary_batch_error(num_rows, num_bytes));
            }
            ScalarBuffer::from_iter(target_vec.iter().map(|&offset| (offset - start) as i64))
                .into_inner()
        }
        _ => panic!("Unsupported offsets type"),
    };

    let data = if num_bytes == 0 {
        LanceBuffer::empty()
    } else {
        let local_bytes_to_skip = start - base_byte_offset;
        let decoder = bytes_decoder.ok_or_else(|| {
            Error::internal("Missing bytes decoder for non-empty binary batch".to_string())
        })?;
        let bytes = decoder.decode(local_bytes_to_skip, num_bytes)?;
        let bytes = bytes.as_fixed_width().unwrap();
        debug_assert_eq!(bytes.bits_per_value, 8);
        bytes.data
    };

    let string_data = DataBlock::VariableWidth(VariableWidthBlock {
        bits_per_offset: bytes_per_offset * 8,
        data,
        num_values: num_rows,
        offsets: LanceBuffer::from(offsets_buffer),
        block_info: BlockInfo::new(),
    });
    if let Some(validity) = validity_buffer {
        Ok(DataBlock::Nullable(NullableDataBlock {
            data: Box::new(string_data),
            nulls: LanceBuffer::from(validity),
            block_info: BlockInfo::new(),
        }))
    } else {
        Ok(string_data)
    }
}

#[derive(Debug)]
pub struct BinaryEncoder {
    indices_encoder: Box<dyn ArrayEncoder>,
    compression_config: Option<CompressionConfig>,
    buffer_compressor: Option<Box<dyn BufferCompressor>>,
}

impl BinaryEncoder {
    pub fn try_new(
        indices_encoder: Box<dyn ArrayEncoder>,
        compression_config: Option<CompressionConfig>,
    ) -> Result<Self> {
        let buffer_compressor = compression_config
            .map(GeneralBufferCompressor::get_compressor)
            .transpose()?;
        Ok(Self {
            indices_encoder,
            compression_config,
            buffer_compressor,
        })
    }

    // In 2.1 we will materialize nulls higher up (in the primitive encoder).  Unfortunately,
    // in 2.0 we actually need to write the offsets.
    fn all_null_variable_width(data_type: &DataType, num_values: u64) -> VariableWidthBlock {
        if matches!(data_type, DataType::Binary | DataType::Utf8) {
            VariableWidthBlock {
                bits_per_offset: 32,
                data: LanceBuffer::empty(),
                num_values,
                offsets: LanceBuffer::reinterpret_vec(vec![0_u32; num_values as usize + 1]),
                block_info: BlockInfo::new(),
            }
        } else {
            VariableWidthBlock {
                bits_per_offset: 64,
                data: LanceBuffer::empty(),
                num_values,
                offsets: LanceBuffer::reinterpret_vec(vec![0_u64; num_values as usize + 1]),
                block_info: BlockInfo::new(),
            }
        }
    }
}

// Creates indices arrays from string arrays
// Strings are a vector of arrays corresponding to each record batch
// Zero offset is removed from the start of the offsets array
// The indices array is computed across all arrays in the vector
fn get_indices_from_string_arrays(
    offsets: LanceBuffer,
    bits_per_offset: u8,
    nulls: Option<LanceBuffer>,
    num_rows: usize,
) -> (DataBlock, u64) {
    let mut indices = Vec::with_capacity(num_rows);
    let mut last_offset = 0_u64;
    if bits_per_offset == 32 {
        let offsets = offsets.borrow_to_typed_slice::<i32>();
        indices.extend(offsets.as_ref().windows(2).map(|w| {
            let strlen = (w[1] - w[0]) as u64;
            last_offset += strlen;
            last_offset
        }));
    } else if bits_per_offset == 64 {
        let offsets = offsets.borrow_to_typed_slice::<i64>();
        indices.extend(offsets.as_ref().windows(2).map(|w| {
            let strlen = (w[1] - w[0]) as u64;
            last_offset += strlen;
            last_offset
        }));
    }

    if indices.is_empty() {
        return (
            DataBlock::FixedWidth(FixedWidthDataBlock {
                bits_per_value: 64,
                data: LanceBuffer::empty(),
                num_values: 0,
                block_info: BlockInfo::new(),
            }),
            0,
        );
    }

    let last_offset = *indices.last().expect("Indices array is empty");
    // 8 exabytes in a single array seems unlikely but...just in case
    assert!(
        last_offset < u64::MAX / 2,
        "Indices array with strings up to 2^63 is too large for this encoding"
    );
    let null_adjustment: u64 = *indices.last().expect("Indices array is empty") + 1;

    if let Some(nulls) = nulls {
        let nulls = NullBuffer::new(BooleanBuffer::new(nulls.into_buffer(), 0, num_rows));
        indices
            .iter_mut()
            .zip(nulls.iter())
            .for_each(|(index, is_valid)| {
                if !is_valid {
                    *index += null_adjustment;
                }
            });
    }
    let indices = DataBlock::FixedWidth(FixedWidthDataBlock {
        bits_per_value: 64,
        data: LanceBuffer::reinterpret_vec(indices),
        num_values: num_rows as u64,
        block_info: BlockInfo::new(),
    });
    (indices, null_adjustment)
}

impl ArrayEncoder for BinaryEncoder {
    fn encode(
        &self,
        data: DataBlock,
        data_type: &DataType,
        buffer_index: &mut u32,
    ) -> Result<EncodedArray> {
        let (mut data, nulls) = match data {
            DataBlock::Nullable(nullable) => {
                let data = nullable.data.as_variable_width().unwrap();
                (data, Some(nullable.nulls))
            }
            DataBlock::VariableWidth(variable) => (variable, None),
            DataBlock::AllNull(all_null) => {
                let data = Self::all_null_variable_width(data_type, all_null.num_values);
                let validity =
                    LanceBuffer::all_unset(bit_util::ceil(all_null.num_values as usize, 8));
                (data, Some(validity))
            }
            _ => panic!("Expected variable width data block but got {}", data.name()),
        };

        let (indices, null_adjustment) = get_indices_from_string_arrays(
            data.offsets,
            data.bits_per_offset,
            nulls,
            data.num_values as usize,
        );
        let encoded_indices =
            self.indices_encoder
                .encode(indices, &DataType::UInt64, buffer_index)?;

        let encoded_indices_data = encoded_indices.data.as_fixed_width().unwrap();

        assert!(encoded_indices_data.bits_per_value <= 64);

        if let Some(buffer_compressor) = &self.buffer_compressor {
            let mut compressed_data = Vec::with_capacity(data.data.len());
            buffer_compressor.compress(&data.data, &mut compressed_data)?;
            data.data = LanceBuffer::from(compressed_data);
        }

        let data = DataBlock::VariableWidth(VariableWidthBlock {
            bits_per_offset: encoded_indices_data.bits_per_value as u8,
            offsets: encoded_indices_data.data,
            data: data.data,
            num_values: data.num_values,
            block_info: BlockInfo::new(),
        });

        let bytes_buffer_index = *buffer_index;
        *buffer_index += 1;

        let bytes_encoding = ProtobufUtils::flat_encoding(
            /*bits_per_value=*/ 8,
            bytes_buffer_index,
            self.compression_config,
        );

        let encoding =
            ProtobufUtils::binary(encoded_indices.encoding, bytes_encoding, null_adjustment);

        Ok(EncodedArray { data, encoding })
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::StringArray;

    use super::*;

    #[derive(Debug)]
    struct EmptyBytesDecoder;

    impl PrimitivePageDecoder for EmptyBytesDecoder {
        fn decode(&self, _rows_to_skip: u64, _num_rows: u64) -> Result<DataBlock> {
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                bits_per_value: 8,
                data: LanceBuffer::empty(),
                num_values: 0,
                block_info: BlockInfo::new(),
            }))
        }
    }

    #[derive(Debug)]
    struct BytesDecoder {
        bytes: Vec<u8>,
    }

    impl PrimitivePageDecoder for BytesDecoder {
        fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
            let start = rows_to_skip as usize;
            let end = start + num_rows as usize;
            Ok(DataBlock::FixedWidth(FixedWidthDataBlock {
                bits_per_value: 8,
                data: LanceBuffer::from(self.bytes[start..end].to_vec()),
                num_values: num_rows,
                block_info: BlockInfo::new(),
            }))
        }
    }

    #[test]
    fn test_encode_indices_adjusts_nulls() {
        // Null entries in string arrays should be adjusted
        let string_array = Arc::new(StringArray::from(vec![
            None,
            Some("foo"),
            Some("foo"),
            None,
            None,
            None,
        ])) as ArrayRef;
        let string_data = DataBlock::from(string_array).as_nullable().unwrap();
        let nulls = string_data.nulls;
        let string_data = string_data.data.as_variable_width().unwrap();

        let (indices, null_adjustment) = get_indices_from_string_arrays(
            string_data.offsets,
            string_data.bits_per_offset,
            Some(nulls),
            string_data.num_values as usize,
        );

        let indices = indices.as_fixed_width().unwrap();
        assert_eq!(indices.bits_per_value, 64);
        assert_eq!(
            indices.data,
            LanceBuffer::reinterpret_vec(vec![7_u64, 3, 6, 13, 13, 13])
        );
        assert_eq!(null_adjustment, 7);
    }

    #[test]
    fn test_binary_overflow_error_is_actionable() {
        let num_rows = 1;
        let start = 100_u64;
        let end = start + i32::MAX as u64 + 1;
        let decoded_indices = UInt64Array::from(vec![start, end]);
        let decoder = BinaryPageDecoder {
            decoded_indices,
            validity: BooleanBuffer::from_iter([true]),
            offsets_type: DataType::Int32,
            bytes_decoder: Box::new(EmptyBytesDecoder),
        };

        let error = decoder.decode(0, num_rows).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        let message = error.to_string();
        assert!(message.contains("more than 2GiB of string/binary data"));
        assert!(message.contains("batch_size"));
        assert!(message.contains("LANCE_DEFAULT_BATCH_SIZE"));
        assert!(message.contains("large_string/large_binary"));
    }

    #[test]
    fn test_large_binary_overflow_error_is_actionable() {
        let num_rows = 1;
        let start = 100_u64;
        let end = start + i64::MAX as u64 + 1;
        let decoded_indices = UInt64Array::from(vec![start, end]);
        let decoder = BinaryPageDecoder {
            decoded_indices,
            validity: BooleanBuffer::from_iter([true]),
            offsets_type: DataType::Int64,
            bytes_decoder: Box::new(EmptyBytesDecoder),
        };

        let error = decoder.decode(0, num_rows).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        let message = error.to_string();
        assert!(message.contains("large_string/large_binary"));
        assert!(message.contains("exceeds i64::MAX"));
        assert!(message.contains("batch_size"));
        assert!(message.contains("LANCE_DEFAULT_BATCH_SIZE"));
    }

    #[test]
    fn test_large_binary_decode_success_path() {
        let decoded_indices = UInt64Array::from(vec![100_u64, 102, 105]);
        let mut bytes = vec![0_u8; 100];
        bytes.extend_from_slice(b"abcde");
        let decoder = BinaryPageDecoder {
            decoded_indices,
            validity: BooleanBuffer::from_iter([true, true]),
            offsets_type: DataType::Int64,
            bytes_decoder: Box::new(BytesDecoder { bytes }),
        };

        let data = decoder.decode(0, 2).unwrap();
        let variable = data.as_variable_width().unwrap();
        assert_eq!(variable.bits_per_offset, 64);
        assert_eq!(variable.data.as_ref(), b"abcde");
        assert_eq!(
            variable.offsets.borrow_to_typed_slice::<i64>().as_ref(),
            &[0_i64, 2, 5]
        );
    }

    #[derive(Debug)]
    struct NeverDecodedStub;

    impl PrimitivePageDecoder for NeverDecodedStub {
        fn decode(&self, _rows_to_skip: u64, _num_rows: u64) -> Result<DataBlock> {
            unreachable!("byte accounting must not decode any values")
        }
    }

    /// A real physical binary page over strings of the given byte lengths.
    fn binary_page(value_lens: &[u64]) -> BinaryPageDecoder {
        let mut indices = vec![0u64];
        for len in value_lens {
            indices.push(indices.last().unwrap() + len);
        }
        BinaryPageDecoder {
            decoded_indices: UInt64Array::from(indices),
            offsets_type: DataType::Int32,
            validity: BooleanBuffer::new_set(value_lens.len()),
            bytes_decoder: Box::new(NeverDecodedStub),
        }
    }

    /// Variable-width value bytes of `n` rows starting at `skip` (what the
    /// output array's i32 offsets index into).
    fn expected_bytes(value_lens: &[u64], skip: usize, n: usize) -> u64 {
        value_lens[skip..skip + n].iter().sum::<u64>()
    }

    #[test]
    fn test_unknown_size_pages_split_at_page_boundaries() {
        use crate::array_encoding::logical::primitive::PrimitiveFieldDecoder;
        use crate::array_encoding::logical::r#struct::SimpleStructDecoder;
        use crate::decoder::{DecoderReady, I32_OFFSET_BYTE_BUDGET, LogicalPageDecoder};
        use arrow_schema::{Field as ArrowField, Fields};
        use std::collections::VecDeque;

        /// A variable-width page that cannot report sizes (default
        /// `variable_width_bytes` returns `None`).
        #[derive(Debug)]
        struct UnknownSizeStub;

        impl PrimitivePageDecoder for UnknownSizeStub {
            fn decode(&self, _rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
                Ok(DataBlock::VariableWidth(VariableWidthBlock {
                    bits_per_offset: 32,
                    data: LanceBuffer::empty(),
                    offsets: LanceBuffer::reinterpret_vec(vec![0_i32; num_rows as usize + 1]),
                    num_values: num_rows,
                    block_info: BlockInfo::new(),
                }))
            }
        }

        let fields = Fields::from(vec![ArrowField::new("value", DataType::Utf8, false)]);
        let mut root = SimpleStructDecoder::new(fields, 6);
        for _ in 0..2 {
            root.accept_child(DecoderReady {
                decoder: Box::new(PrimitiveFieldDecoder::new_from_data(
                    Arc::new(UnknownSizeStub),
                    DataType::Utf8,
                    3,
                    false,
                )),
                path: VecDeque::from([0]),
            })
            .unwrap();
        }

        // Each page's size is unknown, so pages must not stack in one batch:
        // the batch takes the first page alone and stops at its boundary.
        let limit = root.max_rows_to_drain(6, I32_OFFSET_BYTE_BUDGET).unwrap();
        assert_eq!(limit.rows, 3);
    }

    #[test]
    fn test_physical_binary_page_reports_variable_width_bytes() {
        let page = binary_page(&[4, 4, 5]);
        assert_eq!(
            page.variable_width_bytes(0, 3).unwrap(),
            Some(expected_bytes(&[4, 4, 5], 0, 3))
        );
        assert_eq!(
            page.variable_width_bytes(1, 2).unwrap(),
            Some(expected_bytes(&[4, 4, 5], 1, 2))
        );
        assert_eq!(page.variable_width_bytes(0, 0).unwrap(), Some(0));
    }

    #[test]
    fn test_primitive_field_decoder_truncates_to_byte_budget() {
        use crate::array_encoding::logical::primitive::PrimitiveFieldDecoder;
        use crate::decoder::LogicalPageDecoder;

        let lens = [4u64, 4, 5];
        let decoder = PrimitiveFieldDecoder::new_from_data(
            Arc::new(binary_page(&lens)),
            DataType::Utf8,
            3,
            false,
        );
        let full = expected_bytes(&lens, 0, 3);

        let limit = decoder.max_rows_to_drain(3, full).unwrap();
        assert_eq!((limit.rows, limit.bytes), (3, full));

        // One byte short of the full request: only two rows fit.
        let limit = decoder.max_rows_to_drain(3, full - 1).unwrap();
        assert_eq!((limit.rows, limit.bytes), (2, expected_bytes(&lens, 0, 2)));

        // Nothing fits: zero rows, so the stream root can raise an error.
        let limit = decoder.max_rows_to_drain(3, 0).unwrap();
        assert_eq!(limit.rows, 0);
    }

    #[test]
    fn test_physical_binary_pages_accumulate_budget_across_pages() {
        use crate::array_encoding::logical::primitive::PrimitiveFieldDecoder;
        use crate::array_encoding::logical::r#struct::SimpleStructDecoder;
        use crate::decoder::{DecoderReady, LogicalPageDecoder};
        use arrow_schema::{Field as ArrowField, Fields};
        use std::collections::VecDeque;

        let lens = [4u64, 4, 5];
        let page_bytes = expected_bytes(&lens, 0, 3);
        let fields = Fields::from(vec![ArrowField::new("value", DataType::Utf8, false)]);
        let mut root = SimpleStructDecoder::new(fields, 6);
        for _ in 0..2 {
            root.accept_child(DecoderReady {
                decoder: Box::new(PrimitiveFieldDecoder::new_from_data(
                    Arc::new(binary_page(&lens)),
                    DataType::Utf8,
                    3,
                    false,
                )),
                path: VecDeque::from([0]),
            })
            .unwrap();
        }

        // Both pages fit: the batch spans the page boundary.
        let limit = root.max_rows_to_drain(6, page_bytes * 2).unwrap();
        assert_eq!((limit.rows, limit.bytes), (6, page_bytes * 2));

        // Page 1 plus the first two rows of page 2 fit.
        let second_page_prefix = expected_bytes(&lens, 0, 2);
        let limit = root
            .max_rows_to_drain(6, page_bytes + second_page_prefix)
            .unwrap();
        assert_eq!(
            (limit.rows, limit.bytes),
            (5, page_bytes + second_page_prefix)
        );

        // Budget for page 1 only: the batch stops at the page boundary.
        let limit = root.max_rows_to_drain(6, page_bytes).unwrap();
        assert_eq!((limit.rows, limit.bytes), (3, page_bytes));
    }

    #[test]
    fn test_copy_validity_bytes_matches_from_iter() {
        let total_rows = 1200;
        let num_bytes = arrow_buffer::bit_util::ceil(total_rows, 8);
        let mut raw = Vec::with_capacity(num_bytes);
        let mut state: u32 = 0xDEAD_BEEF;
        for _ in 0..num_bytes {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            raw.push((state >> 24) as u8);
        }
        let full = BooleanBuffer::new(raw.into(), 0, total_rows);

        for base_offset in [0, 3, 8, 11] {
            let base = full.slice(base_offset, total_rows - base_offset);
            for skip in [0, 1, 3, 7, 8, 9, 15, 16, 63, 64, 65] {
                for num_rows in [0, 1, 7, 8, 9, 63, 64, 65, 1000] {
                    let sliced = base.slice(skip, num_rows);
                    let actual = copy_validity_bytes(&sliced);
                    let expected = BooleanBuffer::from_iter(sliced.iter());
                    assert_eq!(
                        actual.as_slice(),
                        expected.inner().as_slice(),
                        "byte mismatch for base_offset={base_offset}, skip={skip}, num_rows={num_rows}"
                    );
                    assert_eq!(actual.len(), arrow_buffer::bit_util::ceil(num_rows, 8));
                    let actual_bools = BooleanBuffer::new(actual.into(), 0, num_rows);
                    assert_eq!(
                        actual_bools, expected,
                        "bit mismatch for base_offset={base_offset}, skip={skip}, num_rows={num_rows}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_decode_binary_block_nullable_with_skip() {
        let total_rows = 100;
        let mut offsets = vec![0_u64];
        let mut bytes = Vec::new();
        let mut validity_bools = Vec::with_capacity(total_rows);
        for i in 0..total_rows {
            let is_valid = i % 3 != 0;
            validity_bools.push(is_valid);
            if is_valid {
                let val = format!("v{i}");
                bytes.extend_from_slice(val.as_bytes());
            }
            offsets.push(bytes.len() as u64);
        }
        let decoded_indices = UInt64Array::from(offsets);
        let full_validity = BooleanBuffer::from_iter(validity_bools);

        for base_offset in [0_usize, 5] {
            let sliced_validity = full_validity.slice(base_offset, total_rows - base_offset);
            let base_indices = decoded_indices.slice(base_offset, total_rows - base_offset + 1);
            for (skip, num_rows) in [(0_u64, 13_u64), (3, 19), (8, 17), (15, 25), (16, 16)] {
                let decoder = BytesDecoder {
                    bytes: bytes.clone(),
                };
                let block = decode_binary_block(
                    &base_indices,
                    &DataType::Int32,
                    &sliced_validity,
                    Some(&decoder),
                    0,
                    skip,
                    num_rows,
                )
                .unwrap();
                let nullable = block.as_nullable().unwrap();
                let expected = BooleanBuffer::from_iter(
                    sliced_validity
                        .slice(skip as usize, num_rows as usize)
                        .iter(),
                );
                assert_eq!(
                    nullable.nulls.as_ref(),
                    expected.inner().as_slice(),
                    "validity mismatch for base_offset={base_offset}, skip={skip}, num_rows={num_rows}"
                );
                let var = nullable.data.as_variable_width().unwrap();
                assert_eq!(var.num_values, num_rows);
            }
        }
    }
}
