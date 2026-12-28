// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::BTreeMap,
    fmt::Debug,
    ops::Range,
    sync::{Arc, Mutex, Weak},
    vec,
};

use arrow_array::{AnyDictionaryArray, Array, ArrayRef, cast::AsArray, make_array};
use arrow_buffer::bit_util;
use arrow_data::ArrayData;
use arrow_schema::DataType;
use futures::{FutureExt, future::BoxFuture};
use log::trace;

use crate::array_encoding::physical::{
    V20PhysicalScheduler, decoder_from_array_encoding_with_budget, fsst::FsstPageDecoder,
};
use crate::array_encoding::v20_budget::{
    EagerFixedPageController, LivePayloadGuard, V20AdmissionController, V20BudgetConfig,
    V20CodecMemoryPool, V20PageCacheGuard, V20PageCacheHandles, V20PageController,
    fixed_width_bytes_per_row, slice_row_ranges,
};
use crate::data::{DataBlock, dictionary_batch_limit};
use crate::decoder::{ColumnBuffers, PageBuffers};
use crate::decoder::{
    DrainLimit, FieldScheduler, I32_OFFSET_BYTE_BUDGET, LogicalPageDecoder, SchedulingJob,
    has_i32_offsets,
};
use crate::encoder::ArrayEncodingStrategy;
use crate::utils::accumulation::AccumulationQueue;
use lance_core::{Error, Result, datatypes::Field};

use crate::{
    EncodingsIo,
    decoder::{
        DecodeArrayTask, FilterExpression, MessageType, NextDecodeTask, PageEncoding, PageInfo,
        PageScheduler, PrimitivePageDecoder, PriorityRange, ScheduledScanLine, SchedulerContext,
    },
    encoder::{
        EncodeTask, EncodedColumn, EncodedPage, EncodingOptions, FieldEncoder, OutOfLineBuffers,
    },
    repdef::RepDefBuilder,
};

#[derive(Debug)]
struct PrimitivePage {
    scheduler: V20PhysicalScheduler,
    num_rows: u64,
    page_index: u32,
}

/// A field scheduler for primitive fields
///
/// This maps to exactly one column and it assumes that the top-level
/// encoding of each page is "basic".  The basic encoding decodes into an
/// optional buffer of validity and a fixed-width buffer of values
/// which is exactly what we need to create a primitive array.
///
/// Note: we consider booleans and fixed-size-lists of primitive types to be
/// primitive types.  This is slightly different than arrow-rs's definition
#[derive(Debug)]
pub struct PrimitiveFieldScheduler {
    data_type: DataType,
    page_schedulers: Vec<PrimitivePage>,
    num_rows: u64,
    should_validate: bool,
    column_index: u32,
}

impl PrimitiveFieldScheduler {
    #[allow(dead_code)]
    pub fn new(
        column_index: u32,
        data_type: DataType,
        pages: Arc<[PageInfo]>,
        buffers: ColumnBuffers,
        should_validate: bool,
    ) -> Self {
        Self::new_with_budget(
            column_index,
            data_type,
            pages,
            buffers,
            should_validate,
            None,
            None,
        )
    }

    pub(crate) fn new_with_budget(
        column_index: u32,
        data_type: DataType,
        pages: Arc<[PageInfo]>,
        buffers: ColumnBuffers,
        should_validate: bool,
        v20_budget: Option<V20BudgetConfig>,
        codec_pool: Option<&Arc<V20CodecMemoryPool>>,
    ) -> Self {
        let page_schedulers = pages
            .iter()
            .enumerate()
            // Buggy versions of Lance could sometimes create empty pages
            .filter(|(page_index, page)| {
                log::trace!("Skipping empty page with index {}", page_index);
                page.num_rows > 0
            })
            .map(|(page_index, page)| {
                let page_buffers = PageBuffers {
                    column_buffers: buffers,
                    positions_and_sizes: &page.buffer_offsets_and_sizes,
                };
                let scheduler = decoder_from_array_encoding_with_budget(
                    page.encoding.as_legacy(),
                    &page_buffers,
                    &data_type,
                    v20_budget,
                    codec_pool,
                );
                PrimitivePage {
                    scheduler,
                    num_rows: page.num_rows,
                    page_index: page_index as u32,
                }
            })
            .collect::<Vec<_>>();
        let num_rows = page_schedulers.iter().map(|p| p.num_rows).sum();
        Self {
            data_type,
            page_schedulers,
            num_rows,
            should_validate,
            column_index,
        }
    }
}

#[derive(Debug)]
struct PrimitiveFieldSchedulingJob<'a> {
    scheduler: &'a PrimitiveFieldScheduler,
    ranges: Vec<Range<u64>>,
    page_idx: usize,
    range_idx: usize,
    range_offset: u64,
    global_row_offset: u64,
}

impl<'a> PrimitiveFieldSchedulingJob<'a> {
    pub fn new(scheduler: &'a PrimitiveFieldScheduler, ranges: Vec<Range<u64>>) -> Self {
        Self {
            scheduler,
            ranges,
            page_idx: 0,
            range_idx: 0,
            range_offset: 0,
            global_row_offset: 0,
        }
    }
}

impl SchedulingJob for PrimitiveFieldSchedulingJob<'_> {
    fn schedule_next(
        &mut self,
        context: &mut SchedulerContext,
        priority: &dyn PriorityRange,
    ) -> Result<ScheduledScanLine> {
        debug_assert!(self.range_idx < self.ranges.len());
        // Get our current range
        let mut range = self.ranges[self.range_idx].clone();
        range.start += self.range_offset;

        let mut cur_page = &self.scheduler.page_schedulers[self.page_idx];
        trace!(
            "Current range is {:?} and current page has {} rows",
            range, cur_page.num_rows
        );
        // Skip entire pages until we have some overlap with our next range
        while cur_page.num_rows + self.global_row_offset <= range.start {
            self.global_row_offset += cur_page.num_rows;
            self.page_idx += 1;
            trace!("Skipping entire page of {} rows", cur_page.num_rows);
            cur_page = &self.scheduler.page_schedulers[self.page_idx];
        }

        // Now the cur_page has overlap with range.  Continue looping through ranges
        // until we find a range that exceeds the current page

        let mut ranges_in_page = Vec::new();
        while cur_page.num_rows + self.global_row_offset > range.start {
            range.start = range.start.max(self.global_row_offset);
            let start_in_page = range.start - self.global_row_offset;
            let end_in_page = start_in_page + (range.end - range.start);
            let end_in_page = end_in_page.min(cur_page.num_rows);
            let last_in_range = (end_in_page + self.global_row_offset) >= range.end;

            ranges_in_page.push(start_in_page..end_in_page);
            if last_in_range {
                self.range_idx += 1;
                if self.range_idx == self.ranges.len() {
                    break;
                }
                range = self.ranges[self.range_idx].clone();
            } else {
                break;
            }
        }

        let num_rows_in_next = ranges_in_page.iter().map(|r| r.end - r.start).sum();
        trace!(
            "Scheduling {} rows across {} ranges from page with {} rows (priority={}, column_index={}, page_index={})",
            num_rows_in_next,
            ranges_in_page.len(),
            cur_page.num_rows,
            priority.current_priority(),
            self.scheduler.column_index,
            cur_page.page_index,
        );

        self.global_row_offset += cur_page.num_rows;
        self.page_idx += 1;

        let (unloaded_physical_decoder, physical_decoder) = if let Some(admission) =
            context.v20_admission()
        {
            let path: Vec<u32> = context.current_path().into_iter().collect();
            let payload_io = context.raw_io();
            match &cur_page.scheduler {
                V20PhysicalScheduler::Binary(binary) => {
                    let deferred = binary.schedule_ranges_deferred(
                        &ranges_in_page,
                        context.io(),
                        payload_io,
                        priority.current_priority(),
                        path,
                        admission,
                        1,
                    );
                    (None, Some(Arc::from(deferred)))
                }
                V20PhysicalScheduler::FsstBinary {
                    binary,
                    decompressor,
                } => {
                    let inner = binary.schedule_ranges_deferred(
                        &ranges_in_page,
                        context.io(),
                        payload_io,
                        priority.current_priority(),
                        path,
                        admission,
                        8,
                    );
                    let fsst = Box::new(FsstPageDecoder::new(inner, decompressor.clone()))
                        as Box<dyn PrimitivePageDecoder>;
                    (None, Some(Arc::from(fsst)))
                }
                V20PhysicalScheduler::Other {
                    scheduler: other,
                    page_caches,
                    retained_bytes_lower_bound,
                    compressed_buffers,
                    has_dictionary,
                    fixed_byte_width,
                } => {
                    const EAGER_FIXED_PAGE_THRESHOLD_BYTES: u64 = 64 * 1024;
                    let fixed_bpr = if *has_dictionary {
                        None
                    } else {
                        fixed_width_bytes_per_row(&self.scheduler.data_type)
                    };
                    if let Some(bpr) = fixed_bpr {
                        let cfg = admission.config();
                        let active_cols = admission.active_column_count().max(1) as u64;
                        let defer_threshold = if cfg.pool_budget < u64::MAX {
                            EAGER_FIXED_PAGE_THRESHOLD_BYTES
                                .min(cfg.pool_budget / (32 * active_cols))
                        } else {
                            EAGER_FIXED_PAGE_THRESHOLD_BYTES.min((2 * 1024 * 1024) / active_cols)
                        };
                        let has_compressed_caches = !page_caches.is_empty();
                        if has_compressed_caches
                            || ranges_in_page.len() > 1
                            || bpr.saturating_mul(num_rows_in_next) > defer_threshold
                        {
                            let state = Arc::new(DeferredFixedWidthPageState {
                                num_rows: num_rows_in_next,
                                bytes_per_row: bpr,
                                variable_byte_width: None,
                                ranges_in_page,
                                scheduler: other.clone(),
                                payload_io,
                                top_level_row: priority.current_priority(),
                                admission: Arc::downgrade(&admission),
                                chunks: Mutex::new(BTreeMap::new()),
                                page_caches: V20PageCacheGuard::new(page_caches.clone()),
                            });
                            admission.register_page(path, state.clone());
                            let deferred: Box<dyn PrimitivePageDecoder> =
                                Box::new(DeferredFixedWidthPageDecoder { state });
                            (None, Some(Arc::from(deferred)))
                        } else {
                            admission.register_page(
                                path,
                                Arc::new(EagerFixedPageController::new(
                                    num_rows_in_next,
                                    bpr,
                                    page_caches.clone(),
                                )),
                            );
                            let page_io: Arc<dyn EncodingsIo> = Arc::new(context.late_read_guard());
                            let physical_decoder = other.schedule_ranges(
                                &ranges_in_page,
                                &page_io,
                                priority.current_priority(),
                            );
                            (Some(physical_decoder), None)
                        }
                    } else if !*has_dictionary && let Some(byte_width) = *fixed_byte_width {
                        // FixedSizeBinary physical encoding for Utf8/Binary columns supports
                        // exact row-range slicing without eagerly reading the full page.
                        let bytes_per_offset = match self.scheduler.data_type {
                            DataType::LargeBinary | DataType::LargeUtf8 => 8u64,
                            _ => 4u64,
                        };
                        let state = Arc::new(DeferredFixedWidthPageState {
                            num_rows: num_rows_in_next,
                            bytes_per_row: byte_width.saturating_add(bytes_per_offset),
                            variable_byte_width: Some(byte_width),
                            ranges_in_page,
                            scheduler: other.clone(),
                            payload_io,
                            top_level_row: priority.current_priority(),
                            admission: Arc::downgrade(&admission),
                            chunks: Mutex::new(BTreeMap::new()),
                            page_caches: V20PageCacheGuard::new(page_caches.clone()),
                        });
                        admission.register_page(path, state.clone());
                        let deferred: Box<dyn PrimitivePageDecoder> =
                            Box::new(DeferredFixedWidthPageDecoder { state });
                        (None, Some(Arc::from(deferred)))
                    } else {
                        // Eagerly-retained physical encodings (notably V2.0 Dictionary pages,
                        // whose `DictionaryPageScheduler` materializes all dictionary items up
                        // front): defer `schedule_ranges` until Phase 1 so `ensure_offsets_loaded`
                        // checks and reserves `retained_bytes_lower_bound` against the shared
                        // memory pool BEFORE submitting any payload I/O.
                        let state = Arc::new(DeferredVariableOtherPageState {
                            num_rows: num_rows_in_next,
                            retained_bytes: *retained_bytes_lower_bound,
                            is_direct_dictionary: matches!(
                                self.scheduler.data_type,
                                DataType::Dictionary(_, _)
                            ),
                            compressed_buffers: compressed_buffers.clone(),
                            resolved_retained_bytes: std::sync::atomic::AtomicU64::new(0),
                            ranges_in_page,
                            scheduler: other.clone(),
                            payload_io,
                            top_level_row: priority.current_priority(),
                            admission: Arc::downgrade(&admission),
                            load_lock: tokio::sync::Mutex::new(()),
                            decoder_ready: Mutex::new(None),
                            page_caches: V20PageCacheGuard::new(page_caches.clone()),
                        });
                        admission.register_page(path, state.clone());
                        let deferred: Box<dyn PrimitivePageDecoder> =
                            Box::new(DeferredVariableOtherPageDecoder { state });
                        (None, Some(Arc::from(deferred)))
                    }
                }
            }
        } else {
            // A page that queues a read once its first reads arrive (a string
            // page's bytes) keeps this I/O until then, which holds back the late
            // reads of its scheduling step.
            let page_io: Arc<dyn EncodingsIo> = Arc::new(context.late_read_guard());
            let physical_decoder = cur_page.scheduler.schedule_ranges(
                &ranges_in_page,
                &page_io,
                priority.current_priority(),
            );
            (Some(physical_decoder), None)
        };

        let logical_decoder = PrimitiveFieldDecoder {
            data_type: self.scheduler.data_type.clone(),
            column_index: self.scheduler.column_index,
            unloaded_physical_decoder,
            physical_decoder,
            rows_drained: 0,
            num_rows: num_rows_in_next,
            should_validate: self.scheduler.should_validate,
            page_index: cur_page.page_index,
        };

        let decoder = Box::new(logical_decoder);
        #[allow(deprecated)]
        let decoder_ready = context.locate_decoder(decoder);
        Ok(ScheduledScanLine {
            decoders: vec![MessageType::DecoderReady(decoder_ready)],
            rows_scheduled: num_rows_in_next,
        })
    }

    fn num_rows(&self) -> u64 {
        self.ranges.iter().map(|r| r.end - r.start).sum()
    }
}

impl FieldScheduler for PrimitiveFieldScheduler {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[std::ops::Range<u64>],
        // TODO: Could potentially use filter to simplify decode, something of a micro-optimization probably
        _filter: &FilterExpression,
    ) -> Result<Box<dyn SchedulingJob + 'a>> {
        Ok(Box::new(PrimitiveFieldSchedulingJob::new(
            self,
            ranges.to_vec(),
        )))
    }

    fn initialize<'a>(
        &'a self,
        _filter: &'a FilterExpression,
        _context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        // 2.0 schedulers do not need to initialize
        std::future::ready(Ok(())).boxed()
    }
}

pub struct PrimitiveFieldDecoder {
    data_type: DataType,
    unloaded_physical_decoder: Option<BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>>>,
    physical_decoder: Option<Arc<dyn PrimitivePageDecoder>>,
    should_validate: bool,
    num_rows: u64,
    rows_drained: u64,
    column_index: u32,
    page_index: u32,
}

impl PrimitiveFieldDecoder {
    pub fn new_from_data(
        physical_decoder: Arc<dyn PrimitivePageDecoder>,
        data_type: DataType,
        num_rows: u64,
        should_validate: bool,
    ) -> Self {
        Self {
            data_type,
            unloaded_physical_decoder: None,
            physical_decoder: Some(physical_decoder),
            should_validate,
            num_rows,
            rows_drained: 0,
            column_index: u32::MAX,
            page_index: u32::MAX,
        }
    }
}

impl Debug for PrimitiveFieldDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrimitiveFieldDecoder")
            .field("data_type", &self.data_type)
            .field("num_rows", &self.num_rows)
            .field("rows_drained", &self.rows_drained)
            .finish()
    }
}

struct PrimitiveFieldDecodeTask {
    rows_to_skip: u64,
    rows_to_take: u64,
    should_validate: bool,
    physical_decoder: Arc<dyn PrimitivePageDecoder>,
    data_type: DataType,
}

/// The values of a decoded dictionary without the null values the writer appended.
///
/// To avoid storing index validity, the writer points null rows at a null dictionary value,
/// appending one if the dictionary has none. Once the indices carry those nulls again, the
/// trailing null values are no longer referenced. Arrow allows null dictionary values, but
/// pandas cannot turn them into categories, so drop them.
fn drop_null_dictionary_values(dict: &dyn AnyDictionaryArray) -> Result<ArrayData> {
    let values = dict.values();
    let mut len = values.len();
    while len > 0 && values.is_null(len - 1) {
        len -= 1;
    }
    Ok(values.slice(0, len).to_data())
}

impl DecodeArrayTask for PrimitiveFieldDecodeTask {
    fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
        let block = self
            .physical_decoder
            .decode(self.rows_to_skip, self.rows_to_take)?;

        let array = make_array(block.into_arrow(self.data_type.clone(), self.should_validate)?);

        // This is a bit of a hack to work around https://github.com/apache/arrow-rs/issues/6302
        //
        // We change from nulls-in-dictionary (storage format) to nulls-in-indices (arrow-rs preferred
        // format)
        //
        // The calculation of logical_nulls is not free and would be good to avoid in the future
        if let DataType::Dictionary(_, _) = self.data_type {
            let dict = array.as_any_dictionary();
            if let Some(nulls) = array.logical_nulls() {
                let new_indices = dict.keys().to_data();
                let new_array = make_array(
                    new_indices
                        .into_builder()
                        .nulls(Some(nulls))
                        .add_child_data(drop_null_dictionary_values(dict)?)
                        .data_type(dict.data_type().clone())
                        .build()?,
                );
                return Ok((new_array, 0));
            }
        }
        // data_size is only tracked in the v2.1 structural decode path; the v2.0 array
        // v2.0 path does not need it so we return 0.
        Ok((array, 0))
    }
}

impl LogicalPageDecoder for PrimitiveFieldDecoder {
    // TODO: In the future, at some point, we may consider partially waiting for primitive pages by
    // breaking up large I/O into smaller I/O as a way to accelerate the "time-to-first-decode"
    fn wait_for_loaded(&mut self, loaded_need: u64) -> BoxFuture<'_, Result<()>> {
        log::trace!(
            "primitive wait for more than {} rows on column {} and page {} (page has {} rows)",
            loaded_need,
            self.column_index,
            self.page_index,
            self.num_rows
        );
        async move {
            if let Some(unloaded) = self.unloaded_physical_decoder.take() {
                let physical_decoder = unloaded.await?;
                self.physical_decoder = Some(Arc::from(physical_decoder));
            }
            Ok(())
        }
        .boxed()
    }

    fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        if self.physical_decoder.as_ref().is_none() {
            return Err(lance_core::Error::internal(format!(
                "drain was called on primitive field decoder for data type {} on column {} but the decoder was never awaited",
                self.data_type, self.column_index
            )));
        }

        let rows_to_skip = self.rows_drained;
        let rows_to_take = num_rows;

        self.rows_drained += rows_to_take;

        let task = Box::new(PrimitiveFieldDecodeTask {
            rows_to_skip,
            rows_to_take,
            should_validate: self.should_validate,
            physical_decoder: self.physical_decoder.as_ref().unwrap().clone(),
            data_type: self.data_type.clone(),
        });

        Ok(NextDecodeTask {
            task,
            num_rows: rows_to_take,
        })
    }

    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        if num_rows == 0 {
            return Ok(DrainLimit {
                rows: num_rows,
                bytes: 0,
                dictionary_rows: None,
            });
        }

        let needs_dictionary_limit = matches!(self.data_type, DataType::Dictionary(_, _));
        let needs_i32_limit = has_i32_offsets(&self.data_type);
        if !needs_dictionary_limit && !needs_i32_limit {
            return Ok(DrainLimit {
                rows: num_rows,
                bytes: 0,
                dictionary_rows: None,
            });
        }

        let Some(physical_decoder) = self.physical_decoder.as_ref() else {
            return Err(lance_core::Error::internal(format!(
                "max_rows_to_drain was called on primitive field decoder for data type {} on column {} but the decoder was never awaited",
                self.data_type, self.column_index
            )));
        };

        let dictionary_rows = if needs_dictionary_limit {
            physical_decoder
                .dictionary_len()
                .and_then(|dictionary_len| dictionary_batch_limit(&self.data_type, dictionary_len))
        } else {
            None
        };
        let requested_rows = dictionary_rows
            .map(|dictionary_rows| num_rows.min(dictionary_rows))
            .unwrap_or(num_rows);
        if !needs_i32_limit {
            return Ok(DrainLimit {
                rows: requested_rows,
                bytes: 0,
                dictionary_rows,
            });
        }

        match physical_decoder.variable_width_bytes(self.rows_drained, requested_rows)? {
            Some(bytes) if bytes <= byte_budget => Ok(DrainLimit {
                rows: requested_rows,
                bytes,
                dictionary_rows,
            }),
            Some(_) => {
                // Largest prefix of the request that still fits the budget.
                // `variable_width_bytes` is monotonically non-decreasing in the row
                // count; zero rows always fit.
                let mut fits = 0u64;
                let mut too_big = requested_rows;
                while fits + 1 < too_big {
                    let mid = fits + (too_big - fits) / 2;
                    let mid_bytes = physical_decoder
                        .variable_width_bytes(self.rows_drained, mid)?
                        .unwrap_or(0);
                    if mid_bytes <= byte_budget {
                        fits = mid;
                    } else {
                        too_big = mid;
                    }
                }
                let bytes = physical_decoder
                    .variable_width_bytes(self.rows_drained, fits)?
                    .unwrap_or(0);
                Ok(DrainLimit {
                    rows: fits,
                    bytes,
                    dictionary_rows,
                })
            }
            // The encoding cannot report sizes.  Only accept this page's rows when
            // the batch has accumulated no variable-width bytes yet (the budget is
            // still whole), and charge the entire budget so nothing stacks after
            // them; otherwise contribute nothing so the batch ends before them.
            None if byte_budget >= I32_OFFSET_BYTE_BUDGET => Ok(DrainLimit {
                rows: requested_rows,
                bytes: byte_budget,
                dictionary_rows,
            }),
            None => Ok(DrainLimit {
                rows: 0,
                bytes: 0,
                dictionary_rows,
            }),
        }
    }

    fn rows_loaded(&self) -> u64 {
        if self.unloaded_physical_decoder.is_some() {
            0
        } else {
            self.num_rows
        }
    }

    fn rows_drained(&self) -> u64 {
        if self.unloaded_physical_decoder.is_some() {
            0
        } else {
            self.rows_drained
        }
    }

    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }
}

struct LoadedFixedChunk {
    start_row: u64,
    end_row: u64,
    decoder: Arc<dyn PrimitivePageDecoder>,
    remaining_rows: u64,
    guard: Arc<LivePayloadGuard>,
}

struct DeferredFixedWidthPageState {
    num_rows: u64,
    bytes_per_row: u64,
    /// When set, this page uses `pb::FixedSizeBinary` for a variable-width `Utf8`/`Binary`
    /// column and `variable_width_bytes` reports `num_rows * byte_width`.
    variable_byte_width: Option<u64>,
    ranges_in_page: Vec<Range<u64>>,
    scheduler: Arc<dyn PageScheduler>,
    payload_io: Arc<dyn EncodingsIo>,
    top_level_row: u64,
    admission: Weak<V20AdmissionController>,
    chunks: Mutex<BTreeMap<u64, LoadedFixedChunk>>,
    page_caches: V20PageCacheGuard,
}

impl std::fmt::Debug for DeferredFixedWidthPageState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredFixedWidthPageState")
            .field("num_rows", &self.num_rows)
            .field("bytes_per_row", &self.bytes_per_row)
            .finish()
    }
}

impl V20PageController for DeferredFixedWidthPageState {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn ensure_offsets_loaded(
        &self,
        _rows_to_skip: u64,
        _min_rows: u64,
    ) -> BoxFuture<'_, Result<()>> {
        std::future::ready(Ok(())).boxed()
    }

    fn loaded_chunk_rows_from(&self, rows_to_skip: u64) -> Option<u64> {
        let chunks = self.chunks.lock().unwrap();
        chunks
            .range(..=rows_to_skip)
            .next_back()
            .and_then(|(_, chunk)| {
                (rows_to_skip >= chunk.start_row && rows_to_skip < chunk.end_row)
                    .then_some(chunk.end_row - rows_to_skip)
            })
    }

    fn has_loaded_chunk_at(&self, rows_to_skip: u64) -> bool {
        self.loaded_chunk_rows_from(rows_to_skip).is_some()
    }

    fn prefix_decoded_bytes(&self, _rows_to_skip: u64, num_rows: u64) -> Result<u64> {
        Ok(num_rows
            .saturating_mul(self.bytes_per_row)
            .saturating_add(num_rows.div_ceil(8)))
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
            let is_child_window = self
                .admission
                .upgrade()
                .is_some_and(|a| a.is_child_window());
            // Speculative fixed-width readahead is used only on uncapped plain scans
            // (`pool_budget == u64::MAX`); under an explicit memory pool, read strictly
            // the admitted `num_rows` so readahead cannot exceed remaining pool headroom
            // alongside a sibling wide column.
            let fetch_rows = if !is_child_window
                && self.page_caches.is_empty()
                && self.ranges_in_page.len() == 1
                && let Some(adm) = self.admission.upgrade()
                && adm.config().pool_budget == u64::MAX
                && self.bytes_per_row > 0
                && self.bytes_per_row <= 256
            {
                let cfg = adm.config();
                let active_cols = adm.active_column_count().max(1) as u64;
                let readahead_bytes = cfg
                    .batch_budget
                    .clamp(64 * 1024, 256 * 1024)
                    .min((2 * 1024 * 1024) / active_cols);
                (readahead_bytes / self.bytes_per_row)
                    .max(num_rows)
                    .min(self.num_rows.saturating_sub(rows_to_skip))
            } else {
                num_rows
            };
            let fetch_end = rows_to_skip + fetch_rows;
            let bytes = fetch_rows.saturating_mul(self.bytes_per_row);
            let pre_guard = if self.page_caches.is_empty()
                && let Some(adm) = self.admission.upgrade()
                && adm.config().pool_budget < u64::MAX
            {
                Some(adm.reserve_live_payload(bytes).await?)
            } else {
                None
            };
            let sub_ranges = slice_row_ranges(&self.ranges_in_page, rows_to_skip, fetch_rows);
            let decoder = self
                .scheduler
                .schedule_ranges(&sub_ranges, &self.payload_io, self.top_level_row)
                .await?;
            if !is_child_window && fetch_end >= self.num_rows {
                self.release_page_caches();
            }
            let guard = if let Some(g) = pre_guard {
                Arc::new(g)
            } else if let Some(adm) = self.admission.upgrade()
                && adm.config().pool_budget < u64::MAX
            {
                Arc::new(adm.reserve_live_payload(bytes).await?)
            } else {
                Arc::new(LivePayloadGuard::new(&self.admission, bytes))
            };
            let _dropped = {
                let mut chunks = self.chunks.lock().unwrap();
                // If an earlier readahead chunk extended past `rows_to_skip`, trim its
                // unconsumed tail so chunks remain strictly disjoint and its remaining
                // row count drops to zero as soon as its already-drained tasks finish.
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
                    LoadedFixedChunk {
                        start_row: rows_to_skip,
                        end_row: fetch_end,
                        decoder: Arc::from(decoder),
                        remaining_rows: fetch_rows,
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

struct DeferredFixedWidthPageDecoder {
    state: Arc<DeferredFixedWidthPageState>,
}

struct LoadedVariableOtherDecoder {
    decoder: Arc<dyn PrimitivePageDecoder>,
    remaining_rows: u64,
    guard: Arc<LivePayloadGuard>,
}

struct DeferredVariableOtherPageState {
    num_rows: u64,
    retained_bytes: u64,
    /// True when the logical output type is `DataType::Dictionary(_, _)`, whose decoded
    /// output shares the already-retained dictionary values zero-copy.
    is_direct_dictionary: bool,
    compressed_buffers: Vec<(
        crate::encodings::physical::block::CompressionScheme,
        u64,
        u64,
    )>,
    /// Cached resolved retained bytes (0 means not yet resolved).
    resolved_retained_bytes: std::sync::atomic::AtomicU64,
    ranges_in_page: Vec<Range<u64>>,
    scheduler: Arc<dyn PageScheduler>,
    payload_io: Arc<dyn EncodingsIo>,
    top_level_row: u64,
    admission: Weak<V20AdmissionController>,
    load_lock: tokio::sync::Mutex<()>,
    decoder_ready: Mutex<Option<LoadedVariableOtherDecoder>>,
    page_caches: V20PageCacheGuard,
}

impl std::fmt::Debug for DeferredVariableOtherPageState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredVariableOtherPageState")
            .field("num_rows", &self.num_rows)
            .field("retained_bytes", &self.retained_bytes)
            .finish()
    }
}

impl DeferredVariableOtherPageState {
    fn get_decoder(&self) -> Result<Arc<dyn PrimitivePageDecoder>> {
        self.decoder_ready
            .lock()
            .unwrap()
            .as_ref()
            .map(|loaded| loaded.decoder.clone())
            .ok_or_else(|| {
                Error::internal("V2.0 deferred variable page accessed before decoder was ready")
            })
    }

    async fn resolve_retained_bytes_inner(&self) -> Result<u64> {
        let cached = self
            .resolved_retained_bytes
            .load(std::sync::atomic::Ordering::Acquire);
        if cached > 0 || self.compressed_buffers.is_empty() {
            return Ok(cached.max(self.retained_bytes));
        }
        let mut total = self.retained_bytes;
        for &(scheme, offset, size) in &self.compressed_buffers {
            let uncompressed =
                crate::array_encoding::v20_budget::peek_compressed_uncompressed_bytes(
                    &self.payload_io,
                    scheme,
                    offset,
                    size,
                    self.top_level_row,
                )
                .await?;
            total = total.saturating_add(uncompressed.saturating_sub(size));
        }
        self.resolved_retained_bytes
            .store(total.max(1), std::sync::atomic::Ordering::Release);
        Ok(total)
    }
}

impl V20PageController for DeferredVariableOtherPageState {
    fn num_rows(&self) -> u64 {
        self.num_rows
    }

    fn eager_retained_bytes(&self) -> u64 {
        self.resolved_retained_bytes
            .load(std::sync::atomic::Ordering::Acquire)
            .max(self.retained_bytes)
    }

    fn resolve_eager_retained_bytes(&self) -> BoxFuture<'_, Result<u64>> {
        async move { self.resolve_retained_bytes_inner().await }.boxed()
    }

    fn ensure_offsets_loaded(
        &self,
        _rows_to_skip: u64,
        _min_rows: u64,
    ) -> BoxFuture<'_, Result<()>> {
        async move {
            if self.decoder_ready.lock().unwrap().is_some() {
                return Ok(());
            }
            let _lock = self.load_lock.lock().await;
            if self.decoder_ready.lock().unwrap().is_some() {
                return Ok(());
            }
            let effective_retained = if self
                .admission
                .upgrade()
                .is_some_and(|a| a.config().pool_budget < u64::MAX)
            {
                self.resolve_retained_bytes_inner().await?
            } else {
                self.retained_bytes
            };
            // For uncompressed eagerly-retained pages (standard V2.0 dictionaries), reserve
            // the full retained footprint BEFORE submitting any payload I/O. For compressed
            // buffers, `ValuePageScheduler` already enforces transient codec pool admission
            // during `schedule_ranges`; check `effective_retained <= pool_budget` up front
            // and upgrade the live reservation to `effective_retained` immediately once
            // decompression completes (avoiding double-counting transient + retained memory
            // while still enforcing the exact decoded retained cap across all columns).
            let guard = if self.compressed_buffers.is_empty() {
                let g = if let Some(adm) = self.admission.upgrade() {
                    adm.reserve_live_payload(effective_retained).await?
                } else {
                    LivePayloadGuard::new(&self.admission, effective_retained)
                };
                let decoder = self
                    .scheduler
                    .schedule_ranges(&self.ranges_in_page, &self.payload_io, self.top_level_row)
                    .await?;
                *self.decoder_ready.lock().unwrap() = Some(LoadedVariableOtherDecoder {
                    decoder: Arc::from(decoder),
                    remaining_rows: self.num_rows,
                    guard: Arc::new(g),
                });
                return Ok(());
            } else {
                if let Some(adm) = self.admission.upgrade()
                    && adm.config().pool_budget < u64::MAX
                    && effective_retained > adm.config().pool_budget
                {
                    return Err(Error::not_supported(format!(
                        "V2.0 compressed dictionary page requires {effective_retained} retained \
                         bytes which exceeds shared memory budget {} bytes",
                        adm.config().pool_budget
                    )));
                }
                let decoder = self
                    .scheduler
                    .schedule_ranges(&self.ranges_in_page, &self.payload_io, self.top_level_row)
                    .await?;
                // Drop transient decompression caches before reserving the decoded retained
                // dictionary footprint so LZ4/Zstd caches do not stack with `decoded_dict`.
                self.release_page_caches();
                let g = if let Some(adm) = self.admission.upgrade() {
                    adm.reserve_live_payload(effective_retained).await?
                } else {
                    LivePayloadGuard::new(&self.admission, effective_retained)
                };
                (decoder, g)
            };
            *self.decoder_ready.lock().unwrap() = Some(LoadedVariableOtherDecoder {
                decoder: Arc::from(guard.0),
                remaining_rows: self.num_rows,
                guard: Arc::new(guard.1),
            });
            Ok(())
        }
        .boxed()
    }

    fn prefix_decoded_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<u64> {
        if num_rows == 0 {
            return Ok(0);
        }
        if self.is_direct_dictionary {
            // Output shares `decoded_dict` zero-copy (already charged in `eager_retained_bytes`);
            // only the per-batch dictionary index buffer + validity bitmap are newly allocated.
            return Ok(num_rows
                .saturating_mul(8)
                .saturating_add(num_rows.div_ceil(8)));
        }
        let decoder = self.get_decoder()?;
        let payload = match decoder.variable_width_bytes(rows_to_skip, num_rows)? {
            Some(bytes) => bytes,
            None => num_rows.saturating_mul(1024),
        };
        let overhead = (num_rows + 1)
            .saturating_mul(8)
            .saturating_add(num_rows.div_ceil(8));
        Ok(payload.saturating_add(overhead))
    }

    fn load_payload_prefix(&self, _rows_to_skip: u64, _num_rows: u64) -> BoxFuture<'_, Result<()>> {
        std::future::ready(Ok(())).boxed()
    }

    fn loaded_metadata_rows_from(&self, rows_to_skip: u64) -> u64 {
        if self.decoder_ready.lock().unwrap().is_some() {
            self.num_rows.saturating_sub(rows_to_skip)
        } else {
            0
        }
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

struct DeferredVariableOtherPageDecoder {
    state: Arc<DeferredVariableOtherPageState>,
}

impl PrimitivePageDecoder for DeferredVariableOtherPageDecoder {
    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        // Clone `Arc<LivePayloadGuard>` into every in-flight decode call so the memory
        // charge remains active until BOTH `remaining_rows == 0` AND every concurrent
        // slice holding a clone of `decoder` has finished executing.
        let (decoder, _active_guard, _removed_guard, release_caches) = {
            let mut slot = self.state.decoder_ready.lock().unwrap();
            let loaded = slot.as_mut().ok_or_else(|| {
                Error::internal("V2.0 deferred variable page accessed before decoder was ready")
            })?;
            let decoder = loaded.decoder.clone();
            let active_guard = loaded.guard.clone();
            loaded.remaining_rows = loaded.remaining_rows.saturating_sub(num_rows);
            if loaded.remaining_rows == 0 {
                let removed = slot.take().map(|l| l.guard);
                (decoder, active_guard, removed, true)
            } else {
                (decoder, active_guard, None, false)
            }
        };
        let block = decoder.decode(rows_to_skip, num_rows)?;
        if release_caches {
            self.state.release_page_caches();
        }
        Ok(block)
    }

    fn dictionary_len(&self) -> Option<u64> {
        self.state
            .decoder_ready
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|l| l.decoder.dictionary_len())
    }

    fn variable_width_bytes(&self, rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
        self.state
            .get_decoder()?
            .variable_width_bytes(rows_to_skip, num_rows)
    }
}

impl PrimitivePageDecoder for DeferredFixedWidthPageDecoder {
    fn variable_width_bytes(&self, _rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
        Ok(self
            .state
            .variable_byte_width
            .map(|width| num_rows.saturating_mul(width)))
    }

    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock> {
        let end_row = rows_to_skip + num_rows;
        let (start_row, decoder, _active_guard, _removed_guard) = {
            let mut chunks = self.state.chunks.lock().unwrap();
            let chunk_key = chunks
                .range(..=rows_to_skip)
                .next_back()
                .and_then(|(&k, c)| {
                    (c.start_row <= rows_to_skip && end_row <= c.end_row).then_some(k)
                })
                .ok_or_else(|| {
                    Error::internal(format!(
                        "V2.0 deferred fixed-width page missing loaded chunk for rows {rows_to_skip}..{end_row}"
                    ))
                })?;
            let chunk = chunks.get_mut(&chunk_key).unwrap();
            let start = chunk.start_row;
            let decoder = chunk.decoder.clone();
            let active_guard = chunk.guard.clone();
            chunk.remaining_rows = chunk.remaining_rows.saturating_sub(num_rows);
            // Release the chunk map entry once every drained slice has started, while
            // every in-flight decode holds `active_guard` until `decoder.decode` finishes.
            let removed = if chunk.remaining_rows == 0 {
                chunks.remove(&chunk_key).map(|c| c.guard)
            } else {
                None
            };
            (start, decoder, active_guard, removed)
        };
        decoder.decode(rows_to_skip - start_row, num_rows)
    }
}

pub struct PrimitiveFieldEncoder {
    accumulation_queue: AccumulationQueue,
    flush_next: bool,
    array_encoding_strategy: Arc<dyn ArrayEncodingStrategy>,
    column_index: u32,
    field: Field,
    max_page_bytes: u64,
}

impl PrimitiveFieldEncoder {
    pub fn try_new(
        options: &EncodingOptions,
        array_encoding_strategy: Arc<dyn ArrayEncodingStrategy>,
        column_index: u32,
        field: Field,
    ) -> Result<Self> {
        Ok(Self {
            accumulation_queue: AccumulationQueue::new(
                options.cache_bytes_per_column,
                column_index,
                options.keep_original_array,
            ),
            flush_next: false,
            column_index,
            max_page_bytes: options.max_page_bytes,
            array_encoding_strategy,
            field,
        })
    }

    fn create_encode_task(&mut self, arrays: Vec<ArrayRef>) -> Result<EncodeTask> {
        let encoder = self
            .array_encoding_strategy
            .create_array_encoder(&arrays, &self.field)?;
        let column_idx = self.column_index;
        let data_type = self.field.data_type();

        Ok(lance_core::utils::tokio::spawn(async move {
            let num_values = arrays.iter().map(|arr| arr.len() as u64).sum();
            let data = DataBlock::from_arrays(&arrays, num_values);
            let mut buffer_index = 0;
            let array = encoder.encode(data, &data_type, &mut buffer_index)?;
            let (data, description) = array.into_buffers();
            Ok(EncodedPage {
                data,
                description: PageEncoding::Legacy(description),
                num_rows: num_values,
                column_idx,
                row_number: 0, // v2.0 encoders do not use
            })
        })
        .map(|res_res| {
            res_res.unwrap_or_else(|err| {
                Err(Error::internal(format!(
                    "Encoding task failed with error: {:?}",
                    err
                )))
            })
        })
        .boxed())
    }

    // Creates an encode task, consuming all buffered data
    fn do_flush(&mut self, arrays: Vec<ArrayRef>) -> Result<Vec<EncodeTask>> {
        DataBlock::validate_arrays(&arrays, &self.field.name)?;
        if arrays.len() == 1 {
            let array = arrays.into_iter().next().unwrap();
            let size_bytes = array.get_buffer_memory_size();
            let num_parts = bit_util::ceil(size_bytes, self.max_page_bytes as usize);
            // Can't slice it finer than 1 page per row
            let num_parts = num_parts.min(array.len());
            if num_parts <= 1 {
                // One part and it fits in a page
                Ok(vec![self.create_encode_task(vec![array])?])
            } else {
                // One part and it needs to be sliced into multiple pages

                // This isn't perfect (items in the array might not all have the same size)
                // but it's a reasonable stab for now)
                let mut tasks = Vec::with_capacity(num_parts);
                let mut offset = 0;
                let part_size = bit_util::ceil(array.len(), num_parts);
                for _ in 0..num_parts {
                    let avail = array.len() - offset;
                    if avail == 0 {
                        break;
                    }
                    let chunk_size = avail.min(part_size);
                    let part = array.slice(offset, chunk_size);
                    let task = self.create_encode_task(vec![part])?;
                    tasks.push(task);
                    offset += chunk_size;
                }
                Ok(tasks)
            }
        } else {
            // Multiple parts that (presumably) all fit in a page
            //
            // TODO: Could check here if there are any jumbo parts in the mix that need splitting
            Ok(vec![self.create_encode_task(arrays)?])
        }
    }
}

impl FieldEncoder for PrimitiveFieldEncoder {
    // Buffers data, if there is enough to write a page then we create an encode task
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        _external_buffers: &mut OutOfLineBuffers,
        _repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let pages = if self.flush_next {
            self.flush_next = false;
            self.accumulation_queue
                .insert_for_page_boundary(array, row_number, num_rows)
        } else {
            self.accumulation_queue
                .insert_with_pages(array, row_number, num_rows)
        };
        let mut tasks = Vec::new();
        for page in pages {
            tasks.extend(self.do_flush(page.arrays)?);
        }
        Ok(tasks)
    }

    fn prepare_for_flush(&mut self) {
        self.flush_next = true;
    }

    // If there is any data left in the buffer then create an encode task from it
    fn flush(&mut self, _external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        if let Some(arrays) = self.accumulation_queue.flush() {
            Ok(self.do_flush(arrays.0)?)
        } else {
            Ok(vec![])
        }
    }

    fn num_columns(&self) -> u32 {
        1
    }

    fn finish(
        &mut self,
        _external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<crate::encoder::EncodedColumn>>> {
        std::future::ready(Ok(vec![EncodedColumn::default()])).boxed()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::DataType;
    use lance_core::Result;

    use super::{DataBlock, PrimitiveFieldDecoder};
    use crate::decoder::{
        DrainLimit, I32_OFFSET_BYTE_BUDGET, LogicalPageDecoder, PrimitivePageDecoder,
    };

    #[derive(Debug)]
    struct PlanningPageDecoder {
        dictionary_len: Option<u64>,
        bytes_per_row: u64,
    }

    impl PrimitivePageDecoder for PlanningPageDecoder {
        fn dictionary_len(&self) -> Option<u64> {
            self.dictionary_len
        }

        fn decode(&self, _rows_to_skip: u64, _num_rows: u64) -> Result<DataBlock> {
            Ok(DataBlock::Empty())
        }

        fn variable_width_bytes(&self, _rows_to_skip: u64, num_rows: u64) -> Result<Option<u64>> {
            Ok(Some(num_rows * self.bytes_per_row))
        }
    }

    fn dictionary_decoder(value_type: DataType, dictionary_len: u64) -> PrimitiveFieldDecoder {
        PrimitiveFieldDecoder::new_from_data(
            Arc::new(PlanningPageDecoder {
                dictionary_len: Some(dictionary_len),
                bytes_per_row: 1,
            }),
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value_type)),
            300,
            false,
        )
    }

    #[test]
    fn test_dictionary_capacity_limits_rows_independently_of_i32_bytes() {
        let decoder = dictionary_decoder(DataType::Int32, 129);
        let limit = decoder
            .max_rows_to_drain(300, I32_OFFSET_BYTE_BUDGET)
            .unwrap();

        assert_eq!(
            limit,
            DrainLimit {
                rows: 128,
                bytes: 0,
                dictionary_rows: Some(128),
            }
        );
    }

    #[test]
    fn test_dictionary_and_i32_limits_keep_independent_dimensions() {
        let decoder = dictionary_decoder(DataType::Utf8, 129);

        let limit = decoder.max_rows_to_drain(300, 100).unwrap();
        assert_eq!(
            limit,
            DrainLimit {
                rows: 100,
                bytes: 100,
                dictionary_rows: Some(128),
            }
        );

        let limit = decoder
            .max_rows_to_drain(300, I32_OFFSET_BYTE_BUDGET)
            .unwrap();
        assert_eq!(
            limit,
            DrainLimit {
                rows: 128,
                bytes: 128,
                dictionary_rows: Some(128),
            }
        );
    }
}
