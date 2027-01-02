// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory streaming and spill partition writers shared by distributed
//! vector index merging and fresh/remap IVF partition writes.

use std::sync::Arc;

use arrow::buffer::ScalarBuffer;
use arrow::compute::concat_batches;
use arrow_array::builder::NullBufferBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array};
use arrow_schema::Schema as ArrowSchema;
use futures::{Stream, StreamExt};
use lance_arrow::{DataTypeExt, FixedSizeListArrayExt, RecordBatchExt};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_file::writer::FileWriter;
use lance_io::spill::{LocalSpillStore, Spill, SpillStore};
use lance_io::traits::{Reader as SpillReader, Writer as SpillWriter};
use tokio::io::AsyncWriteExt;

use crate::vector::PQ_CODE_COLUMN;
use crate::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RABIT_EX_CODE_COLUMN,
    has_rabit_ex_code_columns, load_blocked_ex_codes, pack_codes, unpack_codes,
    validate_rq_rotated_dim,
};
use crate::vector::bq::transform::{
    ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
};
use crate::vector::bq::{rabit_binary_code_bytes, validate_rq_num_bits};
use crate::vector::v3::shuffler::memory::{
    MemoryPoolBroker, MemoryPoolLease, vector_memory_pool_spill_metrics,
};

/// Default decoded-byte budget for one partition window during merge.
pub(crate) const DEFAULT_MERGE_WINDOW_BYTES: usize = 256 * 1024 * 1024;
/// Minimum decoded-byte budget for one partition window under tight cgroups.
pub(crate) const MIN_MERGE_WINDOW_BYTES: usize = 4 * 1024 * 1024;
/// Maximum rows per read/write chunk during merge.
#[doc(hidden)]
pub const DEFAULT_MERGE_READ_BATCH_ROWS: u32 = 10_240;
/// FastScan block size in rows for RaBitQ `pack_codes` / `unpack_codes`.
#[doc(hidden)]
pub const RQ_PACK_BLOCK_ROWS: usize = 32;

const MIN_CHUNK_TARGET_BYTES: usize = 1024 * 1024;
const MAX_CHUNK_TARGET_BYTES: usize = 8 * 1024 * 1024;
const MIN_SPILL_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_SPILL_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const VARIABLE_WIDTH_ROW_FALLBACK_BYTES: usize = 64;

/// Compute the decoded-byte budget for a merge partition window from an
/// optional cgroup memory limit.
#[doc(hidden)]
pub fn merge_window_byte_budget_for_limit(memory_limit: Option<u64>) -> usize {
    match memory_limit {
        Some(limit) => (limit / 8).clamp(
            MIN_MERGE_WINDOW_BYTES as u64,
            DEFAULT_MERGE_WINDOW_BYTES as u64,
        ) as usize,
        None => DEFAULT_MERGE_WINDOW_BYTES,
    }
}

/// Compute the target chunk size in bytes for streaming reads/writes inside a
/// partition budget.
#[doc(hidden)]
pub fn merge_chunk_target_bytes(window_budget_bytes: usize) -> usize {
    (window_budget_bytes / 8).clamp(MIN_CHUNK_TARGET_BYTES, MAX_CHUNK_TARGET_BYTES)
}

/// Compute the in-memory chunk size for out-of-core PQ spill transposition.
#[doc(hidden)]
pub fn pq_spill_chunk_bytes(window_budget_bytes: usize) -> usize {
    (window_budget_bytes / 4).clamp(MIN_SPILL_CHUNK_BYTES, MAX_SPILL_CHUNK_BYTES)
}

fn estimate_field_row_bytes(data_type: &arrow_schema::DataType) -> usize {
    match data_type {
        arrow_schema::DataType::Boolean => 1,
        dt => dt
            .byte_width_opt()
            .unwrap_or(VARIABLE_WIDTH_ROW_FALLBACK_BYTES),
    }
}

/// Conservatively estimate decoded bytes per row for an Arrow schema.
#[doc(hidden)]
pub fn estimate_schema_row_bytes(schema: &ArrowSchema) -> usize {
    let mut row_bytes = 0usize;
    for field in schema.fields() {
        let value_bytes = estimate_field_row_bytes(field.data_type());
        row_bytes = row_bytes.saturating_add(value_bytes);
        if field.is_nullable() {
            row_bytes = row_bytes.saturating_add(1);
        }
    }
    row_bytes.max(1)
}

/// Derive a byte-bounded batch row count from physical row width, capped at
/// `max_rows`. When `align_multiple > 1` (e.g. `32` for RaBitQ FastScan blocks),
/// the returned row count is always a positive multiple of `align_multiple`.
#[doc(hidden)]
pub fn byte_bounded_batch_rows(
    row_bytes: usize,
    chunk_target_bytes: usize,
    max_rows: u32,
    align_multiple: usize,
) -> u32 {
    let max_rows = max_rows.max(1) as usize;
    let raw = (chunk_target_bytes / row_bytes.max(1)).min(max_rows);
    let rows = if align_multiple > 1 {
        let aligned = (raw / align_multiple) * align_multiple;
        aligned.max(align_multiple)
    } else {
        raw.max(1)
    };
    u32::try_from(rows).unwrap_or(u32::MAX)
}

/// Align `batch` columns by field name to `target_schema`.
///
/// Mixed-version RQ5 shards can carry the same logical columns in different
/// physical positions (e.g. `load_blocked_ex_codes` appends the converted
/// blocked ex-code column to the end, while new shards place it before the
/// ex-factor columns). Arrow's `concat_batches` matches columns by position, so
/// callers must project by field name before concatenating or writing.
pub(crate) fn align_batch_to_schema(
    batch: &RecordBatch,
    target_schema: &Arc<ArrowSchema>,
) -> Result<RecordBatch> {
    let batch_schema = batch.schema();
    if batch_schema.as_ref() == target_schema.as_ref() {
        return Ok(batch.clone());
    }

    let mut cols = Vec::with_capacity(target_schema.fields().len());
    for field in target_schema.fields() {
        let col = batch.column_by_name(field.name()).ok_or_else(|| {
            Error::index(format!(
                "Required column '{}' missing from partition batch with schema {}",
                field.name(),
                batch_schema
            ))
        })?;
        let col = match (col.data_type(), field.data_type()) {
            (
                arrow_schema::DataType::FixedSizeList(src_item, src_w),
                arrow_schema::DataType::FixedSizeList(dst_item, dst_w),
            ) if src_w == dst_w
                && src_item.data_type() == dst_item.data_type()
                && src_item != dst_item =>
            {
                let fsl = col.as_fixed_size_list();
                Arc::new(FixedSizeListArray::try_new(
                    dst_item.clone(),
                    *dst_w,
                    fsl.values().clone(),
                    fsl.nulls().cloned(),
                )?) as arrow_array::ArrayRef
            }
            _ => col.clone(),
        };
        cols.push(col);
    }
    Ok(RecordBatch::try_new(target_schema.clone(), cols)?)
}

/// Return a zero-offset `FixedSizeListArray<UInt8>` view of `fsl`'s active rows
/// without copying underlying value bytes.
///
/// `pack_codes` and `unpack_codes` inspect `codes.values().len()`, which is the
/// full parent child array when `fsl` was produced by `RecordBatch::slice`.
/// Re-wrapping the sliced child primitive array keeps both length and start
/// offset exact at zero copy cost.
fn zero_offset_u8_fsl(fsl: &FixedSizeListArray) -> Result<FixedSizeListArray> {
    let width = usize::try_from(fsl.value_length()).map_err(|_| {
        Error::index(format!(
            "Invalid FixedSizeList value_length: {}",
            fsl.value_length()
        ))
    })?;
    let child = fsl
        .values()
        .as_primitive_opt::<UInt8Type>()
        .ok_or_else(|| Error::index("Expected UInt8 FixedSizeList values".to_string()))?;
    let start = fsl
        .offset()
        .checked_mul(width)
        .ok_or_else(|| Error::index("FixedSizeList byte offset overflow".to_string()))?;
    let len = fsl
        .len()
        .checked_mul(width)
        .ok_or_else(|| Error::index("FixedSizeList byte length overflow".to_string()))?;
    if fsl.offset() == 0 && child.len() == len {
        return Ok(fsl.clone());
    }
    let sliced = child.slice(start, len);
    Ok(FixedSizeListArray::try_new_from_values(
        sliced,
        fsl.value_length(),
    )?)
}

/// Return the active byte slice for a `FixedSizeListArray<UInt8>`, honoring
/// both the outer `FixedSizeListArray` offset and child primitive offset.
fn fsl_u8_values_slice(fsl: &FixedSizeListArray) -> Result<&[u8]> {
    let width = usize::try_from(fsl.value_length()).map_err(|_| {
        Error::index(format!(
            "Invalid FixedSizeList value_length: {}",
            fsl.value_length()
        ))
    })?;
    let values = fsl
        .values()
        .as_primitive_opt::<UInt8Type>()
        .ok_or_else(|| Error::index("Expected UInt8 FixedSizeList values".to_string()))?
        .values();
    let start = fsl
        .offset()
        .checked_mul(width)
        .ok_or_else(|| Error::index("FixedSizeList byte offset overflow".to_string()))?;
    let len = fsl
        .len()
        .checked_mul(width)
        .ok_or_else(|| Error::index("FixedSizeList byte length overflow".to_string()))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::index("FixedSizeList byte range overflow".to_string()))?;
    values.get(start..end).ok_or_else(|| {
        Error::index(format!(
            "FixedSizeList byte slice {start}..{end} out of bounds for len {}",
            values.len()
        ))
    })
}

fn pack_rq_batch(mut batch: RecordBatch) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let rq_col = batch.column_by_name(RABIT_CODE_COLUMN).ok_or_else(|| {
        Error::index(format!(
            "RQ column {} missing in partition batch",
            RABIT_CODE_COLUMN
        ))
    })?;
    let rq_fsl = rq_col.as_fixed_size_list_opt().ok_or_else(|| {
        Error::index(format!(
            "RQ column {} is not a FixedSizeList, got {}",
            RABIT_CODE_COLUMN,
            rq_col.data_type()
        ))
    })?;
    let rq_fsl = zero_offset_u8_fsl(rq_fsl)?;
    let packed_codes = pack_codes(&rq_fsl);
    batch = batch.replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(packed_codes))?;
    Ok(batch)
}

fn unpack_rq_batch(mut batch: RecordBatch) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let rq_col = batch.column_by_name(RABIT_CODE_COLUMN).ok_or_else(|| {
        Error::index(format!(
            "RQ column {} missing in packed partition batch",
            RABIT_CODE_COLUMN
        ))
    })?;
    let rq_fsl = rq_col.as_fixed_size_list_opt().ok_or_else(|| {
        Error::index(format!(
            "RQ column {} is not a FixedSizeList, got {}",
            RABIT_CODE_COLUMN,
            rq_col.data_type()
        ))
    })?;
    let rq_fsl = zero_offset_u8_fsl(rq_fsl)?;
    let unpacked_codes = unpack_codes(&rq_fsl);
    batch = batch.replace_column_by_name(RABIT_CODE_COLUMN, Arc::new(unpacked_codes))?;
    Ok(batch)
}

/// Streams row-major RaBitQ batches into a `FileWriter`, packing independent
/// 32-row FastScan blocks on the fly and retaining at most `< 32` compacted tail
/// rows across batch/shard boundaries.
///
/// The emitted bytes are bit-for-bit identical to concatenating the full
/// partition and calling `pack_codes` once, while holding O(`chunk_rows`)
/// memory regardless of partition skew.
/// Pure-metadata upper bound on the Arrow buffer bytes of a compacted
/// `slice_rows`-row slice of `batch` (including 64-byte SIMD buffer alignment
/// and optional validity bitmaps). Used to reserve pool headroom BEFORE
/// allocating any deep copy.
fn compacted_slice_upper_bound_bytes(
    batch: &RecordBatch,
    slice_rows: usize,
    estimated_row_bytes: usize,
) -> usize {
    if slice_rows == 0 {
        return 0;
    }
    let mut total = 0usize;
    for (field, col) in batch.schema().fields().iter().zip(batch.columns()) {
        let col_row_bytes = estimate_field_row_bytes(field.data_type());
        let data_bytes = slice_rows
            .saturating_mul(col_row_bytes)
            .next_multiple_of(64)
            .max(64);
        let meta_bytes = match field.data_type() {
            arrow_schema::DataType::FixedSizeList(..) => 256,
            _ => 128,
        };
        total = total.saturating_add(data_bytes).saturating_add(meta_bytes);
        if col.null_count() > 0 {
            let null_bytes = slice_rows.div_ceil(8).next_multiple_of(64).max(64);
            total = total.saturating_add(null_bytes);
        }
    }
    let floor = slice_rows.saturating_mul(estimated_row_bytes.max(1));
    total.max(floor)
}

/// Compact a batch slice that is about to be retained across `push_batch` calls
/// if its backing Arrow buffers exceed `max_retained_bytes` (or are much larger
/// than its logical size when unbounded).
fn compact_retained_slice_if_oversized(
    batch: RecordBatch,
    estimated_row_bytes: usize,
    max_retained_bytes: Option<usize>,
) -> Result<RecordBatch> {
    let limit = max_retained_bytes.unwrap_or_else(|| {
        batch
            .num_rows()
            .saturating_mul(estimated_row_bytes.max(1))
            .saturating_mul(2)
            .max(4096)
    });
    if batch.get_array_memory_size() > limit {
        return Ok(lance_arrow::deepcopy::deep_copy_batch_sliced(&batch)?);
    }
    Ok(batch)
}

fn maybe_trim_glibc_after_streaming_flush() {
    if lance_core::memory::constrained_cgroup_limit_bytes(
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
    .is_some()
    {
        lance_core::memory::trim_glibc_heap();
    }
}

/// Normalize and validate one row-major RaBitQ batch against `target_schema`.
///
/// Mirrors `RabitQuantizationStorage::try_from_batch` validation:
/// - rejects binary code byte-width mismatches;
/// - for `num_bits > 1`, converts legacy sequential `__ex_codes` to
///   `__blocked_ex_codes` and requires ex-factor columns;
/// - for `num_bits == 1`, rejects unexpected ex-code / ex-factor columns
///   (instead of silently projecting them away);
/// - projects columns by field name to `target_schema`.
#[doc(hidden)]
pub fn normalize_rq_batch_to_schema(
    batch: RecordBatch,
    target_schema: &Arc<ArrowSchema>,
    rotated_dim: usize,
    num_bits: u8,
) -> Result<RecordBatch> {
    validate_rq_num_bits(num_bits)?;
    validate_rq_rotated_dim(rotated_dim)?;
    if rotated_dim == 0 {
        return Err(Error::invalid_input(
            "RabitQ vector dimension must be non-zero".to_string(),
        ));
    }
    let expected_code_bytes = rabit_binary_code_bytes(rotated_dim);
    let codes = batch
        .column_by_name(RABIT_CODE_COLUMN)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "RabitQ batch missing required {} column",
                RABIT_CODE_COLUMN
            ))
        })?
        .as_fixed_size_list_opt()
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "RabitQ column {} must be FixedSizeList",
                RABIT_CODE_COLUMN
            ))
        })?;
    if codes.value_length() as usize != expected_code_bytes {
        return Err(Error::invalid_input(format!(
            "RabitQ code byte width mismatch: column {} has {} bytes, metadata rotated_dim={} requires {} bytes",
            RABIT_CODE_COLUMN,
            codes.value_length(),
            rotated_dim,
            expected_code_bytes
        )));
    }

    let is_legacy_expanded = num_bits > 1
        && rotated_dim.is_multiple_of(num_bits as usize)
        && !has_rabit_ex_code_columns(target_schema);
    let batch = if num_bits > 1 && !is_legacy_expanded {
        let (normalized, _) = load_blocked_ex_codes(batch, rotated_dim, num_bits)?;
        if normalized.column_by_name(EX_ADD_FACTORS_COLUMN).is_none() {
            return Err(Error::invalid_input(format!(
                "RabitQ num_bits={} requires {} column",
                num_bits, EX_ADD_FACTORS_COLUMN
            )));
        }
        if normalized.column_by_name(EX_SCALE_FACTORS_COLUMN).is_none() {
            return Err(Error::invalid_input(format!(
                "RabitQ num_bits={} requires {} column",
                num_bits, EX_SCALE_FACTORS_COLUMN
            )));
        }
        normalized
    } else if is_legacy_expanded {
        batch
    } else if target_schema
        .column_with_name(ERROR_FACTORS_COLUMN)
        .is_some()
    {
        if batch.column_by_name(EX_ADD_FACTORS_COLUMN).is_some()
            || batch.column_by_name(EX_SCALE_FACTORS_COLUMN).is_some()
            || batch.column_by_name(RABIT_EX_CODE_COLUMN).is_some()
            || batch.column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN).is_some()
        {
            return Err(Error::invalid_input(
                "RabitQ num_bits=1 raw-query indexes must not contain ex-code columns".to_string(),
            ));
        }
        batch
    } else if batch.column_by_name(RABIT_EX_CODE_COLUMN).is_some()
        || batch.column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN).is_some()
    {
        return Err(Error::invalid_input(format!(
            "RabitQ num_bits={} does not support ex-code columns",
            num_bits
        )));
    } else {
        batch
    };
    align_batch_to_schema(&batch, target_schema)
}

#[doc(hidden)]
pub struct StreamingRqPartitionWriter {
    target_schema: Arc<ArrowSchema>,
    estimated_row_bytes: usize,
    rotated_dim: usize,
    num_bits: u8,
    chunk_rows: usize,
    colocate_partition_pages: bool,
    pending: Vec<RecordBatch>,
    pending_rows: usize,
    pending_lease: Option<MemoryPoolLease>,
    written_rows: usize,
}

impl StreamingRqPartitionWriter {
    pub fn new(
        target_schema: Arc<ArrowSchema>,
        rotated_dim: usize,
        num_bits: u8,
        chunk_rows: usize,
    ) -> Self {
        let aligned_chunk_rows = (chunk_rows / RQ_PACK_BLOCK_ROWS).max(1) * RQ_PACK_BLOCK_ROWS;
        let estimated_row_bytes = estimate_schema_row_bytes(&target_schema);
        Self {
            target_schema,
            estimated_row_bytes,
            rotated_dim,
            num_bits,
            chunk_rows: aligned_chunk_rows,
            colocate_partition_pages: false,
            pending: Vec::new(),
            pending_rows: 0,
            pending_lease: None,
            written_rows: 0,
        }
    }

    /// When enabled, ensures `finish()` marks the partition's final non-empty
    /// `write_batch` with `FileWriter::prepare_for_flush()` so the following
    /// partition starts on a clean page boundary.
    pub fn with_colocate_partition_pages(mut self, colocate: bool) -> Self {
        self.colocate_partition_pages = colocate;
        self
    }

    /// Bind this streaming RQ writer to a shared [`MemoryPoolBroker`] so
    /// pending row-major buffers + pack/concat workspace (`2 * pending_bytes`)
    /// flush on `try_grow -> Err`.
    #[doc(hidden)]
    pub fn with_memory_broker(mut self, broker: Arc<MemoryPoolBroker>) -> Self {
        self.pending_lease = Some(broker.empty_lease());
        self
    }

    pub(crate) fn pending_backed_bytes(&self) -> usize {
        self.pending
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum()
    }

    fn flushable_rows(&self) -> usize {
        let aligned_rows = (self.pending_rows / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;
        if self.colocate_partition_pages {
            if self.pending_rows > aligned_rows {
                aligned_rows
            } else {
                aligned_rows.saturating_sub(RQ_PACK_BLOCK_ROWS)
            }
        } else {
            aligned_rows
        }
    }

    fn sync_pending_lease_down(&mut self) {
        let target = self.pending_backed_bytes().saturating_mul(2);
        if let Some(lease) = self.pending_lease.as_mut()
            && target < lease.total_bytes()
        {
            lease.shrink(lease.total_bytes() - target);
        }
    }

    pub async fn push_batch(&mut self, writer: &mut FileWriter, batch: RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let batch = normalize_rq_batch_to_schema(
            batch,
            &self.target_schema,
            self.rotated_dim,
            self.num_bits,
        )?;

        // When colocating partition pages, retain at least one 32-row block
        // until `finish()` so the final non-empty write can call
        // `writer.prepare_for_flush()` even when total rows is an exact
        // multiple of `chunk_rows`.
        let flush_trigger = if self.colocate_partition_pages {
            self.chunk_rows + RQ_PACK_BLOCK_ROWS
        } else {
            self.chunk_rows
        };

        // Slice oversized incoming batches so peak concat workspace stays
        // bounded to `chunk_rows` and `MemoryPool::try_grow`.
        let mut offset = 0usize;
        let total = batch.num_rows();
        while offset < total {
            let room = flush_trigger.saturating_sub(self.pending_rows).max(1);
            let mut take = (total - offset).min(room);

            let (slice, will_flush) = if self.pending_lease.is_some() {
                let (take, will_flush, est_slice_bytes) = loop {
                    let will_flush = self.pending_rows + take >= flush_trigger;
                    let compact_bound =
                        compacted_slice_upper_bound_bytes(&batch, take, self.estimated_row_bytes);
                    let est_slice_bytes = batch.get_array_memory_size().min(compact_bound);
                    let target_lease = self
                        .pending_backed_bytes()
                        .saturating_add(est_slice_bytes)
                        .saturating_mul(2);
                    let grow_res = self
                        .pending_lease
                        .as_mut()
                        .expect("checked is_some")
                        .try_resize(target_lease);
                    match grow_res {
                        Ok(()) => break (take, will_flush, est_slice_bytes),
                        Err(err) => {
                            if self.flushable_rows() > 0 {
                                vector_memory_pool_spill_metrics()
                                    .rq_writer_try_grow_err_flushes
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.flush_aligned_blocks(writer).await?;
                                let new_room =
                                    flush_trigger.saturating_sub(self.pending_rows).max(1);
                                take = take.min(new_room);
                                continue;
                            }
                            if take > 1 {
                                take = (take / 2).max(1);
                                continue;
                            }
                            // Colocated exact-32-row corner: when `pending_rows >= 32`
                            // and `offset < total` guarantees at least 1 more incoming
                            // row in this batch, flush all aligned 32-row blocks now
                            // (`keep_tail_row = false`) so the lease frees before we
                            // reserve and push the incoming row(s) without unbacked debt.
                            if self.colocate_partition_pages
                                && self.pending_rows >= RQ_PACK_BLOCK_ROWS
                                && offset < total
                            {
                                vector_memory_pool_spill_metrics()
                                    .rq_writer_try_grow_err_flushes
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.flush_aligned_blocks_inner(writer, false).await?;
                                let new_room =
                                    flush_trigger.saturating_sub(self.pending_rows).max(1);
                                take = take.min(new_room);
                                continue;
                            }
                            return Err(err);
                        }
                    }
                };
                // Reservation succeeded before any slice compaction allocation.
                let mut candidate = if offset == 0 && take == total {
                    batch.clone()
                } else {
                    batch.slice(offset, take)
                };
                if !will_flush {
                    candidate = compact_retained_slice_if_oversized(
                        candidate,
                        self.estimated_row_bytes,
                        Some(est_slice_bytes),
                    )?;
                }
                (candidate, will_flush)
            } else {
                let mut candidate = if offset == 0 && take == total {
                    batch.clone()
                } else {
                    batch.slice(offset, take)
                };
                let will_flush = self.pending_rows + candidate.num_rows() >= flush_trigger;
                if !will_flush {
                    candidate = compact_retained_slice_if_oversized(
                        candidate,
                        self.estimated_row_bytes,
                        None,
                    )?;
                }
                (candidate, will_flush)
            };

            offset += slice.num_rows();
            self.pending_rows += slice.num_rows();
            self.pending.push(slice);

            if will_flush {
                self.flush_aligned_blocks(writer).await?;
            } else {
                self.sync_pending_lease_down();
            }
        }
        Ok(())
    }

    async fn flush_aligned_blocks(&mut self, writer: &mut FileWriter) -> Result<()> {
        self.flush_aligned_blocks_inner(writer, self.colocate_partition_pages)
            .await
    }

    async fn flush_aligned_blocks_inner(
        &mut self,
        writer: &mut FileWriter,
        keep_tail_row: bool,
    ) -> Result<()> {
        let max_flushable = if keep_tail_row {
            self.flushable_rows()
        } else {
            (self.pending_rows / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS
        };
        if max_flushable == 0 {
            return Ok(());
        }

        // Explicitly scope `batches` so its backing memory drops BEFORE
        // `pack_rq_batch` allocates packed outputs, keeping peak within `2 * B`.
        let combined = {
            let batches = std::mem::take(&mut self.pending);
            self.pending_rows = 0;
            if batches.len() == 1 {
                batches.into_iter().next().unwrap()
            } else {
                concat_batches(&self.target_schema, batches.iter())?
            }
        };
        let total = combined.num_rows();
        let aligned = (total / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;
        let flush_len = if keep_tail_row && aligned == total {
            aligned.saturating_sub(RQ_PACK_BLOCK_ROWS)
        } else {
            aligned
        };
        let rem = total - flush_len;

        for start in (0..flush_len).step_by(self.chunk_rows) {
            let len = self.chunk_rows.min(flush_len - start);
            let slice = if start == 0 && len == total {
                combined.clone()
            } else {
                combined.slice(start, len)
            };
            let packed = pack_rq_batch(slice)?;
            writer.write_batch(&packed).await?;
            self.written_rows = self
                .written_rows
                .checked_add(len)
                .ok_or_else(|| Error::index("RQ partition row count overflow".to_string()))?;
        }

        if rem > 0 {
            // Compact the tail (<= 32 rows) so it does not keep the parent buffer alive.
            let tail = combined.slice(flush_len, rem);
            let compact_tail = lance_arrow::deepcopy::deep_copy_batch_sliced(&tail)?;
            self.pending_rows = compact_tail.num_rows();
            self.pending.push(compact_tail);
        }
        drop(combined);
        self.sync_pending_lease_down();
        maybe_trim_glibc_after_streaming_flush();
        Ok(())
    }

    /// Pack and write any remaining rows (including the final `< 32`-row tail),
    /// returning the exact total number of rows written.
    pub async fn finish(mut self, writer: &mut FileWriter) -> Result<usize> {
        if self.pending_rows == 0 {
            if let Some(lease) = self.pending_lease.as_mut() {
                lease.free();
            }
            return Ok(self.written_rows);
        }
        // Explicitly drop `batches` before `pack_rq_batch` so peak stays <= `2 * B`.
        let combined = {
            let batches = std::mem::take(&mut self.pending);
            self.pending_rows = 0;
            if batches.len() == 1 {
                batches.into_iter().next().unwrap()
            } else {
                concat_batches(&self.target_schema, batches.iter())?
            }
        };
        let total = combined.num_rows();
        let aligned = (total / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;

        // Emit any full 32-row blocks in `chunk_rows` slices, then emit the
        // single final `< 32`-row tail once (or the whole batch if <= chunk_rows).
        if total <= self.chunk_rows {
            let packed = pack_rq_batch(combined)?;
            if self.colocate_partition_pages {
                writer.prepare_for_flush();
            }
            writer.write_batch(&packed).await?;
            self.written_rows = self
                .written_rows
                .checked_add(total)
                .ok_or_else(|| Error::index("RQ partition row count overflow".to_string()))?;
            if let Some(lease) = self.pending_lease.as_mut() {
                lease.free();
            }
            return Ok(self.written_rows);
        }

        let rem = total - aligned;
        for start in (0..aligned).step_by(self.chunk_rows) {
            let len = self.chunk_rows.min(aligned - start);
            let packed = pack_rq_batch(combined.slice(start, len))?;
            if self.colocate_partition_pages && rem == 0 && start + len == aligned {
                writer.prepare_for_flush();
            }
            writer.write_batch(&packed).await?;
            self.written_rows = self
                .written_rows
                .checked_add(len)
                .ok_or_else(|| Error::index("RQ partition row count overflow".to_string()))?;
        }
        if rem > 0 {
            let packed = pack_rq_batch(combined.slice(aligned, rem))?;
            if self.colocate_partition_pages {
                writer.prepare_for_flush();
            }
            writer.write_batch(&packed).await?;
            self.written_rows = self
                .written_rows
                .checked_add(rem)
                .ok_or_else(|| Error::index("RQ partition row count overflow".to_string()))?;
        }
        drop(combined);
        if let Some(lease) = self.pending_lease.as_mut() {
            lease.free();
        }
        Ok(self.written_rows)
    }
}

/// Unpacks a stream of already-packed RaBitQ batches in 32-row-aligned chunks
/// so Lance file page boundaries never split a 32-row FastScan block.
#[doc(hidden)]
pub struct PackedRqStreamUnpacker {
    chunk_rows: usize,
    schema: Option<Arc<ArrowSchema>>,
    estimated_row_bytes: usize,
    pending: Vec<RecordBatch>,
    pending_rows: usize,
    pending_lease: Option<MemoryPoolLease>,
}

impl PackedRqStreamUnpacker {
    pub fn new(chunk_rows: usize) -> Self {
        let aligned = (chunk_rows / RQ_PACK_BLOCK_ROWS).max(1) * RQ_PACK_BLOCK_ROWS;
        Self {
            chunk_rows: aligned,
            schema: None,
            estimated_row_bytes: 1,
            pending: Vec::new(),
            pending_rows: 0,
            pending_lease: None,
        }
    }

    /// Bind retained slices and concat/unpack workspace (`2 * pending_bytes`)
    /// to a shared [`MemoryPoolBroker`] with RAII cleanup on EOF/error/Drop.
    #[doc(hidden)]
    pub fn with_memory_broker(mut self, broker: Arc<MemoryPoolBroker>) -> Self {
        self.pending_lease = Some(broker.empty_lease());
        self
    }

    fn pending_backed_bytes(&self) -> usize {
        self.pending
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum()
    }

    fn sync_pending_lease_down(&mut self) {
        let target = self.pending_backed_bytes().saturating_mul(2);
        if let Some(lease) = self.pending_lease.as_mut()
            && target < lease.total_bytes()
        {
            lease.shrink(lease.total_bytes() - target);
        }
    }

    fn flush_aligned_into(
        &mut self,
        schema: &Arc<ArrowSchema>,
        ready: &mut Vec<RecordBatch>,
    ) -> Result<()> {
        if self.pending_rows < RQ_PACK_BLOCK_ROWS {
            return Ok(());
        }
        // Explicitly drop `batches` before `unpack_rq_batch` so peak <= `2 * B`.
        let combined = {
            let batches = std::mem::take(&mut self.pending);
            self.pending_rows = 0;
            if batches.len() == 1 {
                batches.into_iter().next().unwrap()
            } else {
                concat_batches(schema, batches.iter())?
            }
        };
        let combined_rows = combined.num_rows();
        let aligned = (combined_rows / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;
        let rem = combined_rows - aligned;
        if aligned > 0 {
            let prefix = if aligned == combined_rows {
                combined.clone()
            } else {
                combined.slice(0, aligned)
            };
            ready.push(unpack_rq_batch(prefix)?);
        }
        if rem > 0 {
            let tail = combined.slice(aligned, rem);
            let compact_tail = lance_arrow::deepcopy::deep_copy_batch_sliced(&tail)?;
            self.pending_rows = compact_tail.num_rows();
            self.pending.push(compact_tail);
        }
        drop(combined);
        self.sync_pending_lease_down();
        maybe_trim_glibc_after_streaming_flush();
        Ok(())
    }

    /// Push one raw packed batch and return any complete 32-row-aligned
    /// unpacked row-major chunks ready for remapping / filtering.
    pub fn push_batch(&mut self, batch: RecordBatch) -> Result<Vec<RecordBatch>> {
        if batch.num_rows() == 0 {
            return Ok(Vec::new());
        }
        let schema = self
            .schema
            .get_or_insert_with(|| {
                let s = batch.schema();
                self.estimated_row_bytes = estimate_schema_row_bytes(&s);
                s
            })
            .clone();
        let batch = align_batch_to_schema(&batch, &schema)?;

        let mut ready = Vec::new();
        let mut offset = 0usize;
        let total = batch.num_rows();
        while offset < total {
            let room = self.chunk_rows.saturating_sub(self.pending_rows).max(1);
            let mut take = (total - offset).min(room);

            let (slice, will_flush) = if self.pending_lease.is_some() {
                let (take, will_flush, est_slice_bytes) = loop {
                    let will_flush = self.pending_rows + take >= self.chunk_rows;
                    let compact_bound =
                        compacted_slice_upper_bound_bytes(&batch, take, self.estimated_row_bytes);
                    let est_slice_bytes = batch.get_array_memory_size().min(compact_bound);
                    let target_lease = self
                        .pending_backed_bytes()
                        .saturating_add(est_slice_bytes)
                        .saturating_mul(2);
                    let grow_res = self
                        .pending_lease
                        .as_mut()
                        .expect("checked is_some")
                        .try_resize(target_lease);
                    match grow_res {
                        Ok(()) => break (take, will_flush, est_slice_bytes),
                        Err(err) => {
                            if self.pending_rows >= RQ_PACK_BLOCK_ROWS {
                                self.flush_aligned_into(&schema, &mut ready)?;
                                let new_room =
                                    self.chunk_rows.saturating_sub(self.pending_rows).max(1);
                                take = take.min(new_room);
                                continue;
                            }
                            if take > 1 {
                                take = (take / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                    }
                };
                // Reservation succeeded before any slice compaction allocation.
                let mut candidate = if offset == 0 && take == total {
                    batch.clone()
                } else {
                    batch.slice(offset, take)
                };
                if !will_flush {
                    candidate = compact_retained_slice_if_oversized(
                        candidate,
                        self.estimated_row_bytes,
                        Some(est_slice_bytes),
                    )?;
                }
                (candidate, will_flush)
            } else {
                let mut candidate = if offset == 0 && take == total {
                    batch.clone()
                } else {
                    batch.slice(offset, take)
                };
                let will_flush = self.pending_rows + candidate.num_rows() >= self.chunk_rows;
                if !will_flush {
                    candidate = compact_retained_slice_if_oversized(
                        candidate,
                        self.estimated_row_bytes,
                        None,
                    )?;
                }
                (candidate, will_flush)
            };

            offset += slice.num_rows();
            self.pending_rows += slice.num_rows();
            self.pending.push(slice);

            if will_flush {
                self.flush_aligned_into(&schema, &mut ready)?;
            } else {
                self.sync_pending_lease_down();
            }
        }
        Ok(ready)
    }

    /// Unpack the final `< 32`-row tail (or any remaining buffered rows) at EOF.
    pub fn finish(mut self) -> Result<Option<RecordBatch>> {
        if self.pending_rows == 0 {
            if let Some(lease) = self.pending_lease.as_mut() {
                lease.free();
            }
            return Ok(None);
        }
        let schema = self
            .schema
            .ok_or_else(|| Error::internal("PackedRqStreamUnpacker missing schema".to_string()))?;
        let combined = {
            let batches = std::mem::take(&mut self.pending);
            self.pending_rows = 0;
            if batches.len() == 1 {
                batches.into_iter().next().unwrap()
            } else {
                concat_batches(&schema, batches.iter())?
            }
        };
        let unpacked = unpack_rq_batch(combined)?;
        if let Some(lease) = self.pending_lease.as_mut() {
            lease.free();
        }
        Ok(Some(unpacked))
    }
}

/// The identity column of a PQ partition batch and its field, under whichever
/// name the batch carries: `_rowaddr` when it is bound for a row-address-domain
/// auxiliary file, `_rowid` otherwise. The transposed output keeps the field,
/// so the name the caller chose is the name written.
fn pq_identity_column(batch: &RecordBatch) -> Result<(arrow_schema::FieldRef, &UInt64Array)> {
    let (index, field) = [ROW_ADDR, ROW_ID]
        .into_iter()
        .find_map(|name| batch.schema_ref().column_with_name(name).map(|(i, _)| i))
        .map(|index| (index, batch.schema_ref().fields()[index].clone()))
        .ok_or_else(|| {
            Error::index(format!(
                "Identity column {ROW_ADDR} or {ROW_ID} missing in PQ partition batch"
            ))
        })?;
    let ids = batch
        .column(index)
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| {
            Error::index(format!(
                "Identity column {} is not UInt64 in PQ partition batch",
                field.name()
            ))
        })?;
    Ok((field, ids))
}

/// Transpose row-major PQ batches in memory in a single copy (avoiding
/// `concat_batches` + `transpose` double-copy) and write byte-bounded chunks to
/// `writer`. Returns the exact number of rows written.
///
/// Uses the physical `PQ_CODE_COLUMN` `FixedSizeList::value_length()` so both
/// 8-bit (`num_sub_vectors`) and 4-bit (`num_sub_vectors / 2`) PQ layouts are
/// handled identically.
pub(crate) async fn write_pq_batches_in_memory(
    writer: &mut FileWriter,
    batches: Vec<RecordBatch>,
    write_batch_rows: usize,
) -> Result<usize> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows == 0 {
        return Ok(0);
    }

    let first_non_empty = batches
        .iter()
        .find(|b| b.num_rows() > 0)
        .expect("total_rows > 0 guarantees a non-empty batch");
    let pq_col = first_non_empty
        .column_by_name(PQ_CODE_COLUMN)
        .ok_or_else(|| {
            Error::index(format!(
                "PQ column {} missing in partition batch",
                PQ_CODE_COLUMN
            ))
        })?;
    let pq_fsl = pq_col.as_fixed_size_list_opt().ok_or_else(|| {
        Error::index(format!(
            "PQ column {} is not a FixedSizeList, got {}",
            PQ_CODE_COLUMN,
            pq_col.data_type()
        ))
    })?;
    let code_byte_width = usize::try_from(pq_fsl.value_length())
        .map_err(|_| Error::index(format!("Invalid PQ code width: {}", pq_fsl.value_length())))?;
    let (row_id_field, _) = pq_identity_column(first_non_empty)?;
    let pq_field = first_non_empty
        .schema()
        .field_with_name(PQ_CODE_COLUMN)
        .map_err(|_| {
            Error::index(format!(
                "PQ column {PQ_CODE_COLUMN} missing in PQ partition batch"
            ))
        })?
        .clone();
    let out_schema = Arc::new(ArrowSchema::new(vec![
        row_id_field.as_ref().clone(),
        pq_field,
    ]));

    let total_code_bytes = total_rows
        .checked_mul(code_byte_width)
        .ok_or_else(|| Error::index("PQ transposed buffer size overflow".to_string()))?;
    let mut row_ids = Vec::with_capacity(total_rows);
    let mut row_id_nulls = NullBufferBuilder::new(total_rows);
    let mut has_row_id_nulls = false;
    let mut transposed = vec![0u8; total_code_bytes];

    let mut global_row = 0usize;
    for batch in batches {
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let (_, ids) = pq_identity_column(&batch)?;
        row_ids.extend_from_slice(ids.values());
        if ids.null_count() == 0 {
            row_id_nulls.append_n_non_nulls(n);
        } else {
            has_row_id_nulls = true;
            for i in 0..n {
                row_id_nulls.append(ids.is_valid(i));
            }
        }

        let pq_col = batch.column_by_name(PQ_CODE_COLUMN).ok_or_else(|| {
            Error::index(format!("PQ column {PQ_CODE_COLUMN} missing in PQ batch"))
        })?;
        let pq_fsl = pq_col.as_fixed_size_list_opt().ok_or_else(|| {
            Error::index(format!(
                "PQ column {PQ_CODE_COLUMN} is not FixedSizeList, got {}",
                pq_col.data_type()
            ))
        })?;
        if pq_fsl.value_length() as usize != code_byte_width {
            return Err(Error::index(format!(
                "PQ code byte width mismatch: expected {}, got {}",
                code_byte_width,
                pq_fsl.value_length()
            )));
        }
        let src = fsl_u8_values_slice(pq_fsl)?;
        for (local_row, row_codes) in src.chunks_exact(code_byte_width).enumerate() {
            let row_idx = global_row + local_row;
            for (sub, &byte) in row_codes.iter().enumerate() {
                transposed[sub * total_rows + row_idx] = byte;
            }
        }
        global_row += n;
    }

    let out_schema = if has_row_id_nulls && !out_schema.field(0).is_nullable() {
        Arc::new(ArrowSchema::new(vec![
            out_schema.field(0).clone().with_nullable(true),
            out_schema.field(1).clone(),
        ]))
    } else {
        out_schema
    };
    let row_ids_arr = Arc::new(UInt64Array::new(
        ScalarBuffer::from(row_ids),
        row_id_nulls.finish(),
    ));
    let transposed_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
        UInt8Array::from(transposed),
        code_byte_width as i32,
    )?);
    let full_batch = RecordBatch::try_new(out_schema, vec![row_ids_arr, transposed_fsl])?;

    let step = write_batch_rows.max(1);
    for offset in (0..total_rows).step_by(step) {
        let len = step.min(total_rows - offset);
        let slice = full_batch.slice(offset, len);
        writer.write_batch(&slice).await?;
    }
    Ok(total_rows)
}

const ROW_ID_SPILL_RECORD_BYTES: usize = 1 + std::mem::size_of::<u64>();

struct SpilledPqChunk {
    file_offset: u64,
    start_row: usize,
    num_rows: usize,
}

/// Out-of-core 2-FD PQ partition transposer for oversized skewed partitions.
///
/// Pass 1 streams row-major PQ batches, appends `_rowid` to `row_ids.spill`,
/// and spills chunk-transposed `[code_byte_width, chunk_rows]` blocks to
/// `pq_codes.spill`. Pass 2 reads `_rowid` sequentially and stitches the exact
/// flat column-major `[code_byte_width, total_rows]` byte stream in
/// `write_batch_rows` chunks.
///
const ROW_ID_SPILL_BUF_BYTES: usize = 256 * 1024;

/// Buffered sequential reader over a [`SpillReader`], reading in chunks up to
/// 256 KiB (staying under `LocalSpillStore`'s 512 KiB `RWF_NOWAIT` threshold),
/// optionally bounded by a [`MemoryPoolBroker`].
struct BufferedSpillSeqReader {
    reader: Box<dyn SpillReader>,
    file_len: u64,
    file_pos: u64,
    buf: bytes::Bytes,
    buf_pos: usize,
    buf_lease: Option<MemoryPoolLease>,
}

impl BufferedSpillSeqReader {
    fn new(reader: Box<dyn SpillReader>, file_len: u64) -> Self {
        Self {
            reader,
            file_len,
            file_pos: 0,
            buf: bytes::Bytes::new(),
            buf_pos: 0,
            buf_lease: None,
        }
    }

    fn new_with_broker(
        reader: Box<dyn SpillReader>,
        file_len: u64,
        broker: Arc<MemoryPoolBroker>,
    ) -> Self {
        Self {
            reader,
            file_len,
            file_pos: 0,
            buf: bytes::Bytes::new(),
            buf_pos: 0,
            buf_lease: Some(broker.empty_lease()),
        }
    }

    fn buffered_remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.buf_pos)
    }

    /// Pool headroom required so `read_exact_with_headroom` cannot starve after
    /// the caller acquires a Pass-2 block lease.
    ///
    /// When `rows > 1`, prefers enough headroom to fetch the block's unbuffered
    /// row-ID bytes (capped at `ROW_ID_SPILL_BUF_BYTES`) so halving avoids
    /// 1-byte syscall thrashing; at `rows == 1`, falls back to the 1-byte
    /// minimum fetch floor.
    fn fetch_headroom_bytes(&self, needed_bytes: usize, can_halve: bool) -> usize {
        if self.buf_lease.is_none() || needed_bytes <= self.buffered_remaining() {
            return 0;
        }
        let deficit = needed_bytes - self.buffered_remaining();
        if can_halve {
            deficit.clamp(1, ROW_ID_SPILL_BUF_BYTES)
        } else {
            1
        }
    }

    async fn read_exact_with_headroom(
        &mut self,
        mut dst: &mut [u8],
        mut reserved_fetch: Option<MemoryPoolLease>,
    ) -> Result<()> {
        while !dst.is_empty() {
            if self.buf_pos < self.buf.len() {
                let avail = self.buf.len() - self.buf_pos;
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + take]);
                self.buf_pos += take;
                dst = &mut dst[take..];
                if self.buf_pos == self.buf.len() {
                    self.buf = bytes::Bytes::new();
                    self.buf_pos = 0;
                    if let Some(lease) = self.buf_lease.as_mut() {
                        lease.free();
                    }
                }
                continue;
            }
            if self.file_pos >= self.file_len {
                return Err(Error::io(format!(
                    "short read from PQ row-id spill: expected {} more bytes at offset {}",
                    dst.len(),
                    self.file_pos
                )));
            }
            // Drop the exhausted buffer and release its pool lease BEFORE
            // reserving and fetching the replacement chunk.
            self.buf = bytes::Bytes::new();
            self.buf_pos = 0;
            if let Some(lease) = self.buf_lease.as_mut() {
                lease.free();
            }

            let remaining = self.file_len - self.file_pos;
            let fetch_len = if let Some(lease) = self.buf_lease.as_mut() {
                let max_fetch = remaining.min(ROW_ID_SPILL_BUF_BYTES as u64) as usize;
                // Take any pre-reserved fetch headroom atomically so concurrent
                // contenders cannot steal the reader's minimum forward-progress budget.
                if let Some(mut pre) = reserved_fetch.take()
                    && pre.reserved_bytes() > 0
                {
                    if pre.reserved_bytes() > max_fetch {
                        let excess = pre.reserved_bytes() - max_fetch;
                        pre.shrink(excess);
                    }
                    *lease = pre;
                }
                let guaranteed = lease.reserved_bytes();
                let mut target = match lease.broker().available_budget_hint() {
                    Some(avail) => max_fetch.min(guaranteed.saturating_add(avail).max(1)),
                    None => max_fetch,
                }
                .max(guaranteed)
                .max(1);
                loop {
                    if target <= lease.reserved_bytes() {
                        break lease.reserved_bytes() as u64;
                    }
                    let extra = target - lease.reserved_bytes();
                    match lease.try_grow(extra) {
                        Ok(()) => break target as u64,
                        Err(err) => {
                            if lease.reserved_bytes() >= 1 {
                                break lease.reserved_bytes() as u64;
                            }
                            if target <= 1 {
                                return Err(err);
                            }
                            target = (target / 2).max(1);
                        }
                    }
                }
            } else {
                remaining.min(ROW_ID_SPILL_BUF_BYTES as u64)
            };

            let range_end = self.file_pos + fetch_len;
            let chunk = self
                .reader
                .get_range_u64(self.file_pos..range_end)
                .await
                .map_err(|e| Error::io_source(Box::new(e)))?;
            if chunk.len() as u64 != fetch_len {
                return Err(Error::io(format!(
                    "short read from PQ row-id spill: expected {fetch_len} bytes, got {}",
                    chunk.len()
                )));
            }
            self.file_pos = range_end;
            self.buf = chunk;
            self.buf_pos = 0;
        }
        Ok(())
    }
}

/// Jointly reserve Pass-2 block workspace AND row-ID reader fetch headroom
/// from `broker`, halving `rows` until both fit cleanly without starving
/// `BufferedSpillSeqReader::read_exact_with_headroom`.
fn acquire_pass2_block_and_fetch_leases(
    broker: &Arc<MemoryPoolBroker>,
    row_ids_reader: &BufferedSpillSeqReader,
    initial_rows: usize,
    per_row_pass2_bytes: usize,
    record_untransposer_shrink: bool,
) -> Result<(usize, MemoryPoolLease, Option<MemoryPoolLease>)> {
    let mut rows = initial_rows.max(1);
    loop {
        let need_block = rows.saturating_mul(per_row_pass2_bytes);
        let needed_row_id_bytes = rows.saturating_mul(ROW_ID_SPILL_RECORD_BYTES);
        let fetch_headroom = row_ids_reader.fetch_headroom_bytes(needed_row_id_bytes, rows > 1);
        let total_need = need_block.saturating_add(fetch_headroom);
        match broker.try_acquire(total_need) {
            Ok(mut joint) => {
                let fetch_lease = (fetch_headroom > 0).then(|| joint.split(fetch_headroom));
                return Ok((rows, joint, fetch_lease));
            }
            Err(err) => {
                if rows <= 1 {
                    return Err(err);
                }
                if record_untransposer_shrink {
                    vector_memory_pool_spill_metrics()
                        .pq_untransposer_try_grow_err_shrinks
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                rows = (rows / 2).max(1);
            }
        }
    }
}

fn decode_spilled_row_ids(
    row_id_bytes: &[u8],
    batch_rows: usize,
    has_row_id_nulls: bool,
) -> Arc<UInt64Array> {
    let mut row_ids = Vec::with_capacity(batch_rows);
    let mut row_id_nulls = has_row_id_nulls.then(|| NullBufferBuilder::new(batch_rows));
    for chunk in row_id_bytes.as_chunks::<ROW_ID_SPILL_RECORD_BYTES>().0 {
        if let Some(nulls) = row_id_nulls.as_mut() {
            nulls.append(chunk[0] != 0);
        }
        let id_bytes: [u8; 8] = chunk[1..].try_into().expect("8-byte row_id slice");
        row_ids.push(u64::from_le_bytes(id_bytes));
    }
    Arc::new(UInt64Array::new(
        ScalarBuffer::from(row_ids),
        row_id_nulls.and_then(|mut b| b.finish()),
    ))
}

/// Shared pool-bounded row-ID spill buffer used by both
/// [`SpillPqPartitionTransposer`] and [`SpillPqPartitionUntransposer`].
struct SpillRowIdBuffer {
    writer: Option<Box<dyn SpillWriter>>,
    spill: Option<Box<dyn Spill>>,
    buf: Vec<u8>,
    lease: Option<MemoryPoolLease>,
    bytes_written: u64,
    has_nulls: bool,
    record_untransposer_flush_metric: bool,
}

impl SpillRowIdBuffer {
    fn new(lease: Option<MemoryPoolLease>, record_untransposer_flush_metric: bool) -> Self {
        Self {
            writer: None,
            spill: None,
            buf: Vec::new(),
            lease,
            bytes_written: 0,
            has_nulls: false,
            record_untransposer_flush_metric,
        }
    }

    fn set_lease(&mut self, lease: MemoryPoolLease) {
        self.lease = Some(lease);
    }

    fn has_reclaimable_memory(&self) -> bool {
        !self.buf.is_empty()
            || self.buf.capacity() > 0
            || self.lease.as_ref().is_some_and(|l| l.reserved_bytes() > 0)
    }

    async fn ensure_spill(&mut self, spill_store: &Arc<dyn SpillStore>) -> Result<()> {
        if self.writer.is_none() {
            let (writer, spill) = spill_store.new_spill().await?;
            self.writer = Some(writer);
            self.spill = Some(spill);
        }
        Ok(())
    }

    async fn flush(&mut self, release_capacity: bool) -> Result<()> {
        if !self.buf.is_empty() {
            let writer = self
                .writer
                .as_mut()
                .ok_or_else(|| Error::internal("PQ row_ids spill writer missing"))?;
            writer.write_all(&self.buf).await?;
            self.bytes_written = self
                .bytes_written
                .checked_add(self.buf.len() as u64)
                .ok_or_else(|| Error::index("PQ row-id spill offset overflow".to_string()))?;
            self.buf.clear();
        }
        if release_capacity {
            self.buf = Vec::new();
            if let Some(lease) = self.lease.as_mut() {
                lease.free();
            }
        }
        Ok(())
    }

    async fn push_ids(&mut self, ids: &UInt64Array) -> Result<()> {
        let batch_has_nulls = ids.null_count() > 0;
        if batch_has_nulls {
            self.has_nulls = true;
        }
        for (i, &row_id) in ids.values().iter().enumerate() {
            let mut record = [0u8; ROW_ID_SPILL_RECORD_BYTES];
            record[0] = u8::from(!batch_has_nulls || ids.is_valid(i));
            record[1..].copy_from_slice(&row_id.to_le_bytes());
            if self.lease.is_some() {
                let target = self.buf.len().saturating_add(ROW_ID_SPILL_RECORD_BYTES);
                if target > self.buf.capacity() {
                    let next_cap = target
                        .max(self.buf.capacity().saturating_mul(2))
                        .min(ROW_ID_SPILL_BUF_BYTES)
                        .max(target);
                    if self
                        .lease
                        .as_mut()
                        .expect("checked is_some")
                        .try_resize(next_cap)
                        .is_err()
                    {
                        if !self.buf.is_empty() {
                            if self.record_untransposer_flush_metric {
                                vector_memory_pool_spill_metrics()
                                    .pq_untransposer_try_grow_err_flushes
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            self.flush(true).await?;
                        }
                        if self
                            .lease
                            .as_mut()
                            .expect("checked is_some")
                            .try_resize(ROW_ID_SPILL_RECORD_BYTES)
                            .is_err()
                        {
                            // Write single record directly to spill when pool
                            // cannot even buffer 9 bytes.
                            let writer = self.writer.as_mut().ok_or_else(|| {
                                Error::internal("PQ row_ids spill writer missing")
                            })?;
                            writer.write_all(&record).await?;
                            self.bytes_written = self
                                .bytes_written
                                .checked_add(ROW_ID_SPILL_RECORD_BYTES as u64)
                                .ok_or_else(|| {
                                    Error::index("PQ row-id spill offset overflow".to_string())
                                })?;
                            continue;
                        }
                    }
                }
            }
            self.buf.extend_from_slice(&record);
            if self.buf.len() >= ROW_ID_SPILL_BUF_BYTES {
                self.flush(self.lease.is_some()).await?;
            }
        }
        Ok(())
    }

    async fn finish_writer(&mut self) -> Result<()> {
        self.flush(true).await?;
        if let Some(mut writer) = self.writer.take() {
            SpillWriter::shutdown(writer.as_mut()).await?;
            drop(writer);
        }
        Ok(())
    }

    async fn open_reader(
        &mut self,
        broker: Option<&Arc<MemoryPoolBroker>>,
    ) -> Result<BufferedSpillSeqReader> {
        let spill = self
            .spill
            .as_ref()
            .ok_or_else(|| Error::internal("PQ row_ids spill missing"))?;
        Ok(match broker {
            Some(broker) => BufferedSpillSeqReader::new_with_broker(
                spill.reader().await?,
                self.bytes_written,
                broker.clone(),
            ),
            None => BufferedSpillSeqReader::new(spill.reader().await?, self.bytes_written),
        })
    }
}

/// Output bytes on disk are bit-for-bit identical to full-partition
/// `concat_batches` + `transpose`, using O(1) spill handles (2) and
/// O(`max_chunk_bytes`) memory, with automatic RAII cleanup via `SpillStore`.
#[doc(hidden)]
pub struct SpillPqPartitionTransposer {
    spill_store: Arc<dyn SpillStore>,
    broker: Option<Arc<MemoryPoolBroker>>,
    chunk_lease: Option<MemoryPoolLease>,
    spilled_chunks_lease: Option<MemoryPoolLease>,
    row_ids: SpillRowIdBuffer,
    pq_codes_writer: Option<Box<dyn SpillWriter>>,
    pq_codes_spill: Option<Box<dyn Spill>>,
    code_byte_width: Option<usize>,
    out_schema: Option<Arc<ArrowSchema>>,
    chunk_buffer: Vec<u8>,
    chunk_rows: usize,
    max_chunk_bytes: usize,
    spilled_chunks: Vec<SpilledPqChunk>,
    next_spill_offset: u64,
    total_rows: usize,
    write_batch_rows: usize,
    colocate_partition_pages: bool,
    finalized: bool,
}

impl SpillPqPartitionTransposer {
    pub fn try_new(max_chunk_bytes: usize, write_batch_rows: usize) -> Result<Self> {
        let store: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new()?);
        Self::try_new_with_spill_store(max_chunk_bytes, write_batch_rows, store)
    }

    pub fn try_new_with_spill_store(
        max_chunk_bytes: usize,
        write_batch_rows: usize,
        spill_store: Arc<dyn SpillStore>,
    ) -> Result<Self> {
        Ok(Self {
            spill_store,
            broker: None,
            chunk_lease: None,
            spilled_chunks_lease: None,
            row_ids: SpillRowIdBuffer::new(None, false),
            pq_codes_writer: None,
            pq_codes_spill: None,
            code_byte_width: None,
            out_schema: None,
            chunk_buffer: Vec::new(),
            chunk_rows: 0,
            max_chunk_bytes: max_chunk_bytes.max(1),
            spilled_chunks: Vec::new(),
            next_spill_offset: 0,
            total_rows: 0,
            write_batch_rows: write_batch_rows.max(1),
            colocate_partition_pages: false,
            finalized: false,
        })
    }

    /// When enabled, marks the partition's final non-empty `write_batch` with
    /// `FileWriter::prepare_for_flush()` so the following partition starts on a
    /// clean page boundary.
    pub fn with_colocate_partition_pages(mut self, colocate: bool) -> Self {
        self.colocate_partition_pages = colocate;
        self
    }

    /// Bind Pass-1 buffers and Pass-2 output/reader buffers to a shared
    /// [`MemoryPoolBroker`] so `try_grow -> Err` triggers reactive chunk
    /// flushes and batch-size shrinking.
    #[doc(hidden)]
    pub fn with_memory_broker(mut self, broker: Arc<MemoryPoolBroker>) -> Self {
        self.chunk_lease = Some(broker.empty_lease());
        self.row_ids.set_lease(broker.empty_lease());
        self.spilled_chunks_lease = Some(broker.empty_lease());
        self.broker = Some(broker);
        self
    }

    #[cfg(test)]
    pub(crate) fn spilled_chunk_count(&self) -> usize {
        self.spilled_chunks.len()
    }

    async fn ensure_spills(&mut self) -> Result<()> {
        self.row_ids.ensure_spill(&self.spill_store).await?;
        if self.pq_codes_writer.is_none() {
            let (writer, spill) = self.spill_store.new_spill().await?;
            self.pq_codes_writer = Some(writer);
            self.pq_codes_spill = Some(spill);
        }
        Ok(())
    }

    pub async fn push_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.finalized {
            return Err(Error::internal(
                "SpillPqPartitionTransposer already finalized",
            ));
        }
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }

        let (row_id_field, ids) = pq_identity_column(batch)?;
        let pq_col = batch.column_by_name(PQ_CODE_COLUMN).ok_or_else(|| {
            Error::index(format!("PQ column {PQ_CODE_COLUMN} missing in PQ batch"))
        })?;
        let pq_fsl = pq_col.as_fixed_size_list_opt().ok_or_else(|| {
            Error::index(format!(
                "PQ column {PQ_CODE_COLUMN} is not FixedSizeList, got {}",
                pq_col.data_type()
            ))
        })?;
        let width = usize::try_from(pq_fsl.value_length()).map_err(|_| {
            Error::index(format!(
                "Invalid PQ code byte width: {}",
                pq_fsl.value_length()
            ))
        })?;
        if width == 0 {
            return Err(Error::index(
                "PQ code byte width must be greater than zero".to_string(),
            ));
        }
        match self.code_byte_width {
            Some(expected) if expected != width => {
                return Err(Error::index(format!(
                    "PQ code byte width mismatch: expected {expected}, got {width}"
                )));
            }
            None => {
                self.code_byte_width = Some(width);
                let pq_field = batch
                    .schema()
                    .field_with_name(PQ_CODE_COLUMN)
                    .map_err(|_| Error::index(format!("Column {PQ_CODE_COLUMN} missing")))?
                    .clone();
                self.out_schema = Some(Arc::new(ArrowSchema::new(vec![
                    row_id_field.as_ref().clone(),
                    pq_field,
                ])));
            }
            Some(_) => {}
        }

        let src = fsl_u8_values_slice(pq_fsl)?;
        self.ensure_spills().await?;
        self.row_ids.push_ids(ids).await?;

        let max_rows_per_chunk = (self.max_chunk_bytes / width).max(1);

        let mut offset_rows = 0usize;
        while offset_rows < num_rows {
            let room = max_rows_per_chunk.saturating_sub(self.chunk_rows).max(1);
            let mut take = (num_rows - offset_rows).min(room);

            if self.chunk_lease.is_some() {
                loop {
                    let new_len = (self.chunk_rows + take).saturating_mul(width);
                    let target_cap = self.chunk_buffer.capacity().max(new_len);
                    // Reserve `chunk_buffer.capacity() + new_len` upfront so both
                    // `chunk_buffer` and the temporary `transposed` buffer in
                    // `flush_chunk()` fit simultaneously under the pool ceiling.
                    let target_bytes = target_cap.saturating_add(new_len);
                    match self
                        .chunk_lease
                        .as_mut()
                        .expect("checked is_some")
                        .try_resize(target_bytes)
                    {
                        Ok(()) => {
                            if new_len > self.chunk_buffer.capacity() {
                                let additional = new_len - self.chunk_buffer.len();
                                self.chunk_buffer
                                    .try_reserve_exact(additional)
                                    .map_err(|e| {
                                        Error::index(format!(
                                            "PQ chunk buffer allocation failed ({new_len} B): {e}"
                                        ))
                                    })?;
                                let actual_bytes =
                                    self.chunk_buffer.capacity().saturating_add(new_len);
                                if actual_bytes > target_bytes
                                    && let Err(err) = self
                                        .chunk_lease
                                        .as_mut()
                                        .expect("checked is_some")
                                        .try_resize(actual_bytes)
                                {
                                    if self.chunk_rows > 0 {
                                        vector_memory_pool_spill_metrics()
                                            .pq_transposer_try_grow_err_flushes
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        self.flush_chunk().await?;
                                        let new_room = max_rows_per_chunk
                                            .saturating_sub(self.chunk_rows)
                                            .max(1);
                                        take = take.min(new_room);
                                        continue;
                                    }
                                    self.chunk_buffer = Vec::new();
                                    self.chunk_lease.as_mut().expect("checked is_some").free();
                                    if self.row_ids.has_reclaimable_memory() {
                                        vector_memory_pool_spill_metrics()
                                            .pq_transposer_try_grow_err_flushes
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        self.row_ids.flush(true).await?;
                                        continue;
                                    }
                                    if take > 1 {
                                        take = (take / 2).max(1);
                                        continue;
                                    }
                                    return Err(err);
                                }
                            }
                            break;
                        }
                        Err(err) => {
                            if self.chunk_rows > 0 {
                                vector_memory_pool_spill_metrics()
                                    .pq_transposer_try_grow_err_flushes
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.flush_chunk().await?;
                                let new_room =
                                    max_rows_per_chunk.saturating_sub(self.chunk_rows).max(1);
                                take = take.min(new_room);
                                continue;
                            }
                            if self.row_ids.has_reclaimable_memory() {
                                vector_memory_pool_spill_metrics()
                                    .pq_transposer_try_grow_err_flushes
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.row_ids.flush(true).await?;
                                continue;
                            }
                            if take > 1 {
                                take = (take / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                    }
                }
            }

            let byte_start = offset_rows * width;
            let byte_end = (offset_rows + take) * width;
            self.chunk_buffer
                .extend_from_slice(&src[byte_start..byte_end]);
            self.chunk_rows += take;
            self.total_rows = self
                .total_rows
                .checked_add(take)
                .ok_or_else(|| Error::index("PQ partition row count overflow".to_string()))?;
            offset_rows += take;

            if self.chunk_rows >= max_rows_per_chunk {
                self.flush_chunk().await?;
            }
        }
        Ok(())
    }

    async fn flush_chunk(&mut self) -> Result<()> {
        if self.chunk_rows == 0 {
            return Ok(());
        }
        let width = self
            .code_byte_width
            .ok_or_else(|| Error::internal("Missing PQ code width during spill flush"))?;
        let chunk_rows = self.chunk_rows;
        let start_row = self.total_rows - chunk_rows;
        let total_bytes = chunk_rows
            .checked_mul(width)
            .ok_or_else(|| Error::index("PQ spill chunk size overflow".to_string()))?;

        let mut transposed = vec![0u8; total_bytes];
        crate::vector::pq::storage::transpose_u8_into(
            &self.chunk_buffer,
            &mut transposed,
            chunk_rows,
            width,
        );
        let writer = self
            .pq_codes_writer
            .as_mut()
            .ok_or_else(|| Error::internal("SpillPqPartitionTransposer pq_codes writer missing"))?;
        writer.write_all(&transposed).await?;
        drop(transposed);
        // Release `chunk_buffer` + `chunk_lease` FIRST so reclaimed workspace
        // headroom is immediately available for the small `SpilledPqChunk`
        // descriptor reservation below.
        if let Some(lease) = self.chunk_lease.as_mut() {
            self.chunk_buffer = Vec::new();
            lease.free();
        } else {
            self.chunk_buffer.clear();
        }
        self.chunk_rows = 0;

        // Reserve metadata growth capacity BEFORE allocating or pushing into
        // `spilled_chunks` (strict pre-allocation accounting, zero unbacked debt).
        // If pool headroom is still tight, flush reclaimable `row_ids` buffer
        // before retrying.
        if self.spilled_chunks.len() == self.spilled_chunks.capacity()
            && let Some(lease) = self.spilled_chunks_lease.as_mut()
        {
            let cur_cap = self.spilled_chunks.capacity();
            let next_cap = if cur_cap == 0 {
                4
            } else {
                cur_cap.saturating_mul(2)
            };
            let next_bytes = next_cap.saturating_mul(std::mem::size_of::<SpilledPqChunk>());
            let exact_cap = self.spilled_chunks.len().saturating_add(1);
            let exact_bytes = exact_cap.saturating_mul(std::mem::size_of::<SpilledPqChunk>());

            if lease.try_resize(next_bytes).is_ok() {
                self.spilled_chunks
                    .try_reserve_exact(next_cap - self.spilled_chunks.len())
                    .map_err(|e| {
                        Error::index(format!("PQ spill metadata allocation failed: {e}"))
                    })?;
            } else {
                if lease.try_resize(exact_bytes).is_err() {
                    // Reclaim buffered row IDs before failing descriptor growth.
                    self.row_ids.flush(true).await?;
                    lease.try_resize(exact_bytes)?;
                }
                self.spilled_chunks.try_reserve_exact(1).map_err(|e| {
                    Error::index(format!("PQ spill metadata allocation failed: {e}"))
                })?;
            }
            let actual_bytes = self
                .spilled_chunks
                .capacity()
                .saturating_mul(std::mem::size_of::<SpilledPqChunk>());
            if actual_bytes < lease.reserved_bytes() {
                lease.shrink(lease.reserved_bytes() - actual_bytes);
            } else if actual_bytes > lease.reserved_bytes()
                && lease
                    .try_grow(actual_bytes - lease.reserved_bytes())
                    .is_err()
            {
                self.row_ids.flush(true).await?;
                lease.try_grow(actual_bytes - lease.reserved_bytes())?;
            }
        }

        self.spilled_chunks.push(SpilledPqChunk {
            file_offset: self.next_spill_offset,
            start_row,
            num_rows: chunk_rows,
        });
        self.next_spill_offset = self
            .next_spill_offset
            .checked_add(total_bytes as u64)
            .ok_or_else(|| Error::index("PQ spill file offset overflow".to_string()))?;
        maybe_trim_glibc_after_streaming_flush();
        Ok(())
    }

    async fn read_transposed_range(
        pq_codes_reader: &dyn SpillReader,
        spilled_chunks: &[SpilledPqChunk],
        total_rows: usize,
        flat_byte_start: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let mut written = 0usize;
        let mut flat_pos = flat_byte_start;
        while written < out.len() {
            let sub = flat_pos / total_rows;
            let row_in_sub = flat_pos % total_rows;
            let take_in_sub = (total_rows - row_in_sub).min(out.len() - written);

            let mut chunk_idx =
                spilled_chunks.partition_point(|c| c.start_row + c.num_rows <= row_in_sub);
            let mut cur_row = row_in_sub;
            let end_row = row_in_sub + take_in_sub;
            while cur_row < end_row {
                let chunk = &spilled_chunks[chunk_idx];
                let local_start = cur_row - chunk.start_row;
                let local_len = (chunk.num_rows - local_start).min(end_row - cur_row);
                let file_pos = chunk.file_offset + (sub * chunk.num_rows + local_start) as u64;
                let range_end = file_pos + local_len as u64;
                let bytes = pq_codes_reader
                    .get_range_u64(file_pos..range_end)
                    .await
                    .map_err(|e| Error::io_source(Box::new(e)))?;
                if bytes.len() != local_len {
                    return Err(Error::io(format!(
                        "short read from PQ code spill: expected {local_len} bytes, got {}",
                        bytes.len()
                    )));
                }
                out[written..written + local_len].copy_from_slice(&bytes);
                written += local_len;
                cur_row += local_len;
                chunk_idx += 1;
            }
            flat_pos += take_in_sub;
        }
        Ok(())
    }

    /// Finalize spilling, stream bit-for-bit transposed batches into `writer`,
    /// and return the exact total number of written rows.
    pub async fn finish(mut self, writer: &mut FileWriter) -> Result<usize> {
        self.finalized = true;
        if self.total_rows == 0 {
            return Ok(0);
        }
        self.flush_chunk().await?;

        // Release Pass-1 buffers and leases before Pass-2 allocations.
        self.chunk_buffer = Vec::new();
        if let Some(lease) = self.chunk_lease.as_mut() {
            lease.free();
        }

        // Shut down and drop writers BEFORE opening readers (Spill write-before-read).
        self.row_ids.finish_writer().await?;
        if let Some(mut pq_codes_writer) = self.pq_codes_writer.take() {
            SpillWriter::shutdown(pq_codes_writer.as_mut()).await?;
            drop(pq_codes_writer);
        }

        let width = self
            .code_byte_width
            .ok_or_else(|| Error::internal("Missing PQ code width during spill finish"))?;
        let out_schema = self
            .out_schema
            .clone()
            .ok_or_else(|| Error::internal("Missing PQ output schema during spill finish"))?;
        let out_schema = if self.row_ids.has_nulls && !out_schema.field(0).is_nullable() {
            Arc::new(ArrowSchema::new(vec![
                out_schema.field(0).clone().with_nullable(true),
                out_schema.field(1).clone(),
            ]))
        } else {
            out_schema
        };
        let total_rows = self.total_rows;

        let pq_codes_spill = self
            .pq_codes_spill
            .as_ref()
            .ok_or_else(|| Error::internal("SpillPqPartitionTransposer pq_codes spill missing"))?;

        // Open both readers once before the Pass-2 loop.
        let mut row_ids_reader = self.row_ids.open_reader(self.broker.as_ref()).await?;
        let pq_codes_reader = pq_codes_spill.reader().await?;

        let mut remaining_rows = total_rows;
        let mut flat_byte_pos = 0usize;
        let mut row_id_bytes = Vec::new();
        let per_row_pass2_bytes = ROW_ID_SPILL_RECORD_BYTES
            .saturating_add(std::mem::size_of::<u64>())
            .saturating_add(width);

        while remaining_rows > 0 {
            let initial_rows = self.write_batch_rows.min(remaining_rows);
            let (batch_rows, _batch_lease, fetch_lease) = if let Some(broker) = &self.broker {
                let (rows, lease, fetch) = acquire_pass2_block_and_fetch_leases(
                    broker,
                    &row_ids_reader,
                    initial_rows,
                    per_row_pass2_bytes,
                    false,
                )?;
                (rows, Some(lease), fetch)
            } else {
                (initial_rows, None, None)
            };

            let is_final_batch = batch_rows == remaining_rows;
            let needed_row_id_bytes = batch_rows * ROW_ID_SPILL_RECORD_BYTES;
            if row_id_bytes.capacity() > needed_row_id_bytes.saturating_mul(2) {
                row_id_bytes = Vec::new();
            }
            row_id_bytes.resize(needed_row_id_bytes, 0);
            row_ids_reader
                .read_exact_with_headroom(&mut row_id_bytes, fetch_lease)
                .await?;
            let row_ids_arr =
                decode_spilled_row_ids(&row_id_bytes, batch_rows, self.row_ids.has_nulls);

            let out_bytes_len = batch_rows
                .checked_mul(width)
                .ok_or_else(|| Error::index("PQ spill output batch size overflow".to_string()))?;
            let mut out_codes = vec![0u8; out_bytes_len];
            Self::read_transposed_range(
                pq_codes_reader.as_ref(),
                &self.spilled_chunks,
                total_rows,
                flat_byte_pos,
                &mut out_codes,
            )
            .await?;

            let codes_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                UInt8Array::from(out_codes),
                width as i32,
            )?);
            let batch = RecordBatch::try_new(out_schema.clone(), vec![row_ids_arr, codes_fsl])?;
            if self.colocate_partition_pages && is_final_batch {
                writer.prepare_for_flush();
            }
            writer.write_batch(&batch).await?;

            flat_byte_pos += out_bytes_len;
            remaining_rows -= batch_rows;
        }

        Ok(total_rows)
    }
}

/// Bounded-memory two-pass inverse transposition of a column-major (`transposed=true`)
/// PQ partition through `SpillStore`.
///
/// Pass 1 (`from_stream` / `new_with_broker` + `push_batch` + `finish_pass1`)
/// streams the source partition batches into two temporary spills (`row_ids`
/// and raw column-major `pq_codes`). Pass 2 (`next_block`) reconstructs
/// row-major blocks of at most `max_chunk_bytes` bytes (shrinking dynamically
/// on `MemoryPool::try_grow -> Err`), optionally filtering each block by
/// `row_filter` (skipping `pq_codes` reads for fully filtered-out blocks).
/// Both spills are dropped and reclaimed when this struct is dropped.
#[doc(hidden)]
pub struct SpillPqPartitionUntransposer {
    spill_store: Arc<dyn SpillStore>,
    broker: Option<Arc<MemoryPoolBroker>>,
    max_chunk_bytes: usize,
    row_ids: SpillRowIdBuffer,
    pq_codes_writer: Option<Box<dyn SpillWriter>>,
    pq_codes_bytes_written: u64,
    pass1_finished: bool,
    row_ids_reader: Option<BufferedSpillSeqReader>,
    pq_codes_reader: Option<Box<dyn SpillReader>>,
    _pq_codes_spill: Option<Box<dyn Spill>>,
    out_schema: Option<Arc<ArrowSchema>>,
    code_byte_width: usize,
    total_rows: usize,
    block_rows: usize,
    row_start: usize,
    row_id_bytes: Vec<u8>,
}

impl SpillPqPartitionUntransposer {
    /// Construct an incremental Pass-1 untransposer backed by `spill_store`
    /// and optionally governed by `broker`. Call [`Self::push_batch`] across
    /// one or more sequential subranges, then [`Self::finish_pass1`], then
    /// drain Pass 2 with [`Self::next_block`] or [`Self::next_block_leased`].
    #[doc(hidden)]
    pub fn new_with_broker(
        spill_store: Arc<dyn SpillStore>,
        max_chunk_bytes: usize,
        broker: Option<Arc<MemoryPoolBroker>>,
    ) -> Self {
        let row_ids_lease = broker.as_ref().map(|b| b.empty_lease());
        Self {
            spill_store,
            broker,
            max_chunk_bytes: max_chunk_bytes.max(1),
            row_ids: SpillRowIdBuffer::new(row_ids_lease, true),
            pq_codes_writer: None,
            pq_codes_bytes_written: 0,
            pass1_finished: false,
            row_ids_reader: None,
            pq_codes_reader: None,
            _pq_codes_spill: None,
            out_schema: None,
            code_byte_width: 0,
            total_rows: 0,
            block_rows: 1,
            row_start: 0,
            row_id_bytes: Vec::new(),
        }
    }

    /// Append one batch of raw column-major PQ rows during Pass 1.
    #[doc(hidden)]
    pub async fn push_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.pass1_finished {
            return Err(Error::internal(
                "SpillPqPartitionUntransposer Pass 1 already finalized",
            ));
        }
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let (row_id_field, ids) = pq_identity_column(batch)?;
        let pq_col = batch.column_by_name(PQ_CODE_COLUMN).ok_or_else(|| {
            Error::index(format!(
                "PQ column {PQ_CODE_COLUMN} missing in transposed shard"
            ))
        })?;
        let pq_fsl = pq_col.as_fixed_size_list_opt().ok_or_else(|| {
            Error::index(format!(
                "PQ column {PQ_CODE_COLUMN} is not a FixedSizeList in transposed shard, got {}",
                pq_col.data_type()
            ))
        })?;
        let width = usize::try_from(pq_fsl.value_length()).map_err(|_| {
            Error::index(format!(
                "Invalid PQ code byte width in transposed shard: {}",
                pq_fsl.value_length()
            ))
        })?;
        if width == 0 {
            return Err(Error::index(
                "PQ code byte width must be greater than zero".to_string(),
            ));
        }
        if self.code_byte_width == 0 {
            self.code_byte_width = width;
            let pq_field = batch
                .schema()
                .field_with_name(PQ_CODE_COLUMN)
                .map_err(|_| Error::index(format!("Column {PQ_CODE_COLUMN} missing")))?
                .clone();
            self.out_schema = Some(Arc::new(ArrowSchema::new(vec![
                row_id_field.as_ref().clone(),
                pq_field,
            ])));
        } else if self.code_byte_width != width {
            return Err(Error::index(format!(
                "PQ code byte width mismatch in transposed shard: expected {}, got {width}",
                self.code_byte_width
            )));
        }

        let src = fsl_u8_values_slice(pq_fsl)?;
        self.row_ids.ensure_spill(&self.spill_store).await?;
        if self.pq_codes_writer.is_none() {
            let (w, s) = self.spill_store.new_spill().await?;
            self.pq_codes_writer = Some(w);
            self._pq_codes_spill = Some(s);
        }
        self.row_ids.push_ids(ids).await?;

        let pq_w = self
            .pq_codes_writer
            .as_mut()
            .expect("pq_codes writer initialized");
        pq_w.write_all(src).await?;
        self.pq_codes_bytes_written = self
            .pq_codes_bytes_written
            .checked_add(src.len() as u64)
            .ok_or_else(|| Error::index("PQ code spill offset overflow".to_string()))?;
        self.total_rows = self
            .total_rows
            .checked_add(num_rows)
            .ok_or_else(|| Error::index("PQ partition row count overflow".to_string()))?;
        Ok(())
    }

    /// Finalize Pass 1, flush and drop spill writers, and open Pass-2 readers.
    #[doc(hidden)]
    pub async fn finish_pass1(&mut self) -> Result<()> {
        if self.pass1_finished {
            return Ok(());
        }
        self.pass1_finished = true;
        if self.total_rows == 0 {
            self.row_ids.flush(true).await?;
            return Ok(());
        }

        // Shut down and drop both writers BEFORE opening readers.
        self.row_ids.finish_writer().await?;
        if let Some(mut w) = self.pq_codes_writer.take() {
            SpillWriter::shutdown(w.as_mut()).await?;
            drop(w);
        }

        let width = self.code_byte_width;
        if width == 0 {
            return Err(Error::internal("Missing PQ code width during untranspose"));
        }
        let expected_code_bytes = (self.total_rows as u64)
            .checked_mul(width as u64)
            .ok_or_else(|| Error::index("PQ untranspose byte count overflow".to_string()))?;
        if self.pq_codes_bytes_written != expected_code_bytes {
            return Err(Error::io(format!(
                "transposed PQ spill size mismatch: expected {expected_code_bytes} bytes, got {}",
                self.pq_codes_bytes_written
            )));
        }

        let out_schema = self
            .out_schema
            .take()
            .ok_or_else(|| Error::internal("Missing PQ schema during untranspose"))?;
        let out_schema = if self.row_ids.has_nulls && !out_schema.field(0).is_nullable() {
            Arc::new(ArrowSchema::new(vec![
                out_schema.field(0).clone().with_nullable(true),
                out_schema.field(1).clone(),
            ]))
        } else {
            out_schema
        };
        self.out_schema = Some(out_schema);

        let pq_codes_spill = self
            ._pq_codes_spill
            .as_ref()
            .expect("pq_codes spill initialized for non-empty partition");
        let row_ids_reader = self.row_ids.open_reader(self.broker.as_ref()).await?;
        let pq_codes_reader = pq_codes_spill.reader().await?;
        self.row_ids_reader = Some(row_ids_reader);
        self.pq_codes_reader = Some(pq_codes_reader);
        self.block_rows = (self.max_chunk_bytes.max(1) / width).max(1);
        Ok(())
    }

    pub async fn from_stream<S>(
        stream: S,
        spill_store: Arc<dyn SpillStore>,
        max_chunk_bytes: usize,
    ) -> Result<Self>
    where
        S: Stream<Item = Result<RecordBatch>> + Unpin,
    {
        Self::from_stream_with_broker(stream, spill_store, max_chunk_bytes, None).await
    }

    #[doc(hidden)]
    pub async fn from_stream_with_broker<S>(
        mut stream: S,
        spill_store: Arc<dyn SpillStore>,
        max_chunk_bytes: usize,
        broker: Option<Arc<MemoryPoolBroker>>,
    ) -> Result<Self>
    where
        S: Stream<Item = Result<RecordBatch>> + Unpin,
    {
        let mut untransposer = Self::new_with_broker(spill_store, max_chunk_bytes, broker);
        while let Some(batch) = stream.next().await {
            let batch = batch?;
            untransposer.push_batch(&batch).await?;
        }
        untransposer.finish_pass1().await?;
        Ok(untransposer)
    }

    pub async fn next_block(
        &mut self,
        row_filter: Option<&crate::scalar::OldIndexDataFilter>,
    ) -> Result<Option<RecordBatch>> {
        Ok(self
            .next_block_leased(row_filter)
            .await?
            .map(|(batch, _lease)| batch))
    }

    /// Return the next untransposed row-major block along with the pool lease
    /// covering its live backing memory so callers keep the output batch
    /// accounted in the shared broker until dropped.
    #[doc(hidden)]
    pub async fn next_block_leased(
        &mut self,
        row_filter: Option<&crate::scalar::OldIndexDataFilter>,
    ) -> Result<Option<(RecordBatch, Option<MemoryPoolLease>)>> {
        if !self.pass1_finished {
            return Err(Error::internal(
                "SpillPqPartitionUntransposer::next_block called before finish_pass1",
            ));
        }
        let width = self.code_byte_width;
        let per_row_pass2_bytes = ROW_ID_SPILL_RECORD_BYTES
            .saturating_add(std::mem::size_of::<u64>())
            .saturating_add(width)
            .saturating_add(1);

        while self.row_start < self.total_rows {
            let initial_rows = (self.total_rows - self.row_start).min(self.block_rows);
            let (cur_rows, mut block_lease, fetch_lease) = if let Some(broker) = &self.broker {
                let row_ids_reader = self
                    .row_ids_reader
                    .as_ref()
                    .ok_or_else(|| Error::internal("untransposer row_ids reader missing"))?;
                let (rows, lease, fetch) = acquire_pass2_block_and_fetch_leases(
                    broker,
                    row_ids_reader,
                    initial_rows,
                    per_row_pass2_bytes,
                    true,
                )?;
                (rows, Some(lease), fetch)
            } else {
                (initial_rows, None, None)
            };

            let row_ids_reader = self
                .row_ids_reader
                .as_mut()
                .ok_or_else(|| Error::internal("untransposer row_ids reader missing"))?;
            let needed_row_id_bytes = cur_rows * ROW_ID_SPILL_RECORD_BYTES;
            if self.row_id_bytes.capacity() > needed_row_id_bytes.saturating_mul(2) {
                self.row_id_bytes = Vec::new();
            }
            self.row_id_bytes.resize(needed_row_id_bytes, 0);
            row_ids_reader
                .read_exact_with_headroom(&mut self.row_id_bytes, fetch_lease)
                .await?;
            let row_ids_arr =
                decode_spilled_row_ids(&self.row_id_bytes, cur_rows, self.row_ids.has_nulls);
            if self.broker.is_some() {
                // Release scratch capacity before returning the leased output batch.
                self.row_id_bytes = Vec::new();
            }

            let keep = row_filter.map(|filter| filter.filter_row_ids(row_ids_arr.as_ref()));
            if keep.as_ref().is_some_and(|k| k.true_count() == 0) {
                self.row_start += cur_rows;
                continue;
            }

            let pq_codes_reader = self
                .pq_codes_reader
                .as_ref()
                .ok_or_else(|| Error::internal("untransposer pq_codes reader missing"))?;
            let mut row_major = vec![0u8; cur_rows * width];
            for sub in 0..width {
                let src_start = (sub as u64)
                    .checked_mul(self.total_rows as u64)
                    .and_then(|v| v.checked_add(self.row_start as u64))
                    .ok_or_else(|| Error::index("PQ untranspose offset overflow".to_string()))?;
                let src_end = src_start + cur_rows as u64;
                let col_bytes = pq_codes_reader
                    .get_range_u64(src_start..src_end)
                    .await
                    .map_err(|e| Error::io_source(Box::new(e)))?;
                if col_bytes.len() != cur_rows {
                    return Err(Error::io(format!(
                        "short read from transposed PQ spill: expected {cur_rows} bytes, got {}",
                        col_bytes.len()
                    )));
                }
                for (r, &byte) in col_bytes.iter().enumerate() {
                    row_major[r * width + sub] = byte;
                }
            }

            let codes_fsl = Arc::new(FixedSizeListArray::try_new_from_values(
                UInt8Array::from(row_major),
                width as i32,
            )?);
            let out_schema = self
                .out_schema
                .as_ref()
                .ok_or_else(|| Error::internal("untransposer schema missing"))?;
            let batch = RecordBatch::try_new(out_schema.clone(), vec![row_ids_arr, codes_fsl])?;
            self.row_start += cur_rows;
            let batch = if let Some(keep) = keep {
                arrow::compute::filter_record_batch(&batch, &keep)?
            } else {
                batch
            };
            if batch.num_rows() > 0 {
                if let Some(lease) = block_lease.as_mut() {
                    let out_bytes = batch.get_array_memory_size();
                    if lease.total_bytes() > out_bytes {
                        lease.shrink(lease.total_bytes() - out_bytes);
                    }
                }
                return Ok(Some((batch, block_lease)));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::bq::storage::{
        RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_EX_CODE_COLUMN, rabit_binary_code_field,
        rabit_ex_code_field,
    };
    use crate::vector::bq::transform::{
        ADD_FACTORS_FIELD, ERROR_FACTORS_FIELD, EX_ADD_FACTORS_FIELD, EX_SCALE_FACTORS_FIELD,
        SCALE_FACTORS_FIELD,
    };
    use crate::vector::bq::{rabit_binary_code_bytes, rabit_ex_code_bytes};
    use crate::vector::pq::storage::transpose;
    use arrow_array::Float32Array;
    use arrow_schema::{DataType, Field};
    use futures::TryStreamExt;
    use lance_core::ROW_ID_FIELD;
    use lance_core::cache::LanceCache;
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_file::version::ConcreteFileVersion;
    use lance_file::versions;
    use lance_file::writer::FileWriterOptions;
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Path;
    use lance_io::storage::Storage;
    use lance_io::utils::CachedFileSize;

    fn make_pq_batch(row_ids: &[u64], code_width: usize, seed_offset: u8) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width as i32,
                ),
                true,
            ),
        ]));
        let mut codes = Vec::with_capacity(row_ids.len() * code_width);
        for (r, &id) in row_ids.iter().enumerate() {
            for s in 0..code_width {
                codes.push(
                    ((id as usize * 31 + r * 7 + s * 13 + seed_offset as usize) & 0xFF) as u8,
                );
            }
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
                .unwrap();
        RecordBatch::try_new(
            schema,
            vec![Arc::new(UInt64Array::from(row_ids.to_vec())), Arc::new(fsl)],
        )
        .unwrap()
    }

    fn make_rq5_batch(row_ids: &[u64], rotated_dim: usize, legacy_sequential: bool) -> RecordBatch {
        let num_bits: u8 = 5;
        let ex_bits: u8 = num_bits - 1;
        let bin_bytes = rabit_binary_code_bytes(rotated_dim);
        let n = row_ids.len();

        let mut bin_vals = Vec::with_capacity(n * bin_bytes);
        let mut add_f = Vec::with_capacity(n);
        let mut scale_f = Vec::with_capacity(n);
        let mut err_f = Vec::with_capacity(n);
        let mut ex_add_f = Vec::with_capacity(n);
        let mut ex_scale_f = Vec::with_capacity(n);

        for &id in row_ids {
            for b in 0..bin_bytes {
                bin_vals.push(((id as usize * 17 + b * 5 + 3) & 0xFF) as u8);
            }
            add_f.push(id as f32 * 0.25);
            scale_f.push(1.0 + (id % 11) as f32 * 0.1);
            err_f.push((id % 7) as f32 * 0.05);
            ex_add_f.push(id as f32 * 0.5);
            ex_scale_f.push(2.0 + (id % 13) as f32 * 0.2);
        }

        let bin_fsl =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(bin_vals), bin_bytes as i32)
                .unwrap();

        if legacy_sequential {
            let seq_bytes = rabit_ex_code_bytes(rotated_dim, ex_bits).unwrap();
            let mut seq_vals = Vec::with_capacity(n * seq_bytes);
            for &id in row_ids {
                for b in 0..seq_bytes {
                    seq_vals.push(((id as usize * 29 + b * 11 + 7) & 0xFF) as u8);
                }
            }
            let seq_fsl = FixedSizeListArray::try_new_from_values(
                UInt8Array::from(seq_vals),
                seq_bytes as i32,
            )
            .unwrap();
            let seq_field = Field::new(
                RABIT_EX_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    seq_bytes as i32,
                ),
                true,
            );
            let schema = Arc::new(ArrowSchema::new(vec![
                (*ROW_ID_FIELD).clone(),
                rabit_binary_code_field(rotated_dim),
                ADD_FACTORS_FIELD.clone(),
                SCALE_FACTORS_FIELD.clone(),
                ERROR_FACTORS_FIELD.clone(),
                seq_field,
                EX_ADD_FACTORS_FIELD.clone(),
                EX_SCALE_FACTORS_FIELD.clone(),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt64Array::from(row_ids.to_vec())),
                    Arc::new(bin_fsl),
                    Arc::new(Float32Array::from(add_f)),
                    Arc::new(Float32Array::from(scale_f)),
                    Arc::new(Float32Array::from(err_f)),
                    Arc::new(seq_fsl),
                    Arc::new(Float32Array::from(ex_add_f)),
                    Arc::new(Float32Array::from(ex_scale_f)),
                ],
            )
            .unwrap()
        } else {
            let ex_field = rabit_ex_code_field(rotated_dim, num_bits).unwrap().unwrap();
            let blocked_bytes = match ex_field.data_type() {
                DataType::FixedSizeList(_, w) => *w as usize,
                _ => unreachable!(),
            };
            let mut blocked_vals = Vec::with_capacity(n * blocked_bytes);
            for &id in row_ids {
                for b in 0..blocked_bytes {
                    blocked_vals.push(((id as usize * 41 + b * 3 + 9) & 0xFF) as u8);
                }
            }
            let blocked_fsl = FixedSizeListArray::try_new_from_values(
                UInt8Array::from(blocked_vals),
                blocked_bytes as i32,
            )
            .unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![
                (*ROW_ID_FIELD).clone(),
                rabit_binary_code_field(rotated_dim),
                ADD_FACTORS_FIELD.clone(),
                SCALE_FACTORS_FIELD.clone(),
                ERROR_FACTORS_FIELD.clone(),
                ex_field,
                EX_ADD_FACTORS_FIELD.clone(),
                EX_SCALE_FACTORS_FIELD.clone(),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt64Array::from(row_ids.to_vec())),
                    Arc::new(bin_fsl),
                    Arc::new(Float32Array::from(add_f)),
                    Arc::new(Float32Array::from(scale_f)),
                    Arc::new(Float32Array::from(err_f)),
                    Arc::new(blocked_fsl),
                    Arc::new(Float32Array::from(ex_add_f)),
                    Arc::new(Float32Array::from(ex_scale_f)),
                ],
            )
            .unwrap()
        }
    }

    async fn read_all_batches(store: &Arc<Storage>, path: &Path) -> RecordBatch {
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
        let reader = FileReader::try_open(
            sched
                .open_file(path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let schema: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                ReadBatchParams::RangeFull,
                1024,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        if batches.is_empty() {
            RecordBatch::new_empty(schema)
        } else {
            concat_batches(&schema, batches.iter()).unwrap()
        }
    }

    #[test]
    fn test_byte_bounded_batch_rows_wide_rq5_and_pq() {
        // 8,192-dim RQ5: 1024 B binary + 4096 B ex-code + 28 B factors/rowid = 5148 B/row.
        // At 384 MiB cgroup -> window 48 MiB -> chunk target 6 MiB -> must be << 10,240 and multiple of 32.
        let window_384m = merge_window_byte_budget_for_limit(Some(384 * 1024 * 1024));
        assert_eq!(window_384m, 48 * 1024 * 1024);
        let chunk_384m = merge_chunk_target_bytes(window_384m);
        assert_eq!(chunk_384m, 6 * 1024 * 1024);

        let rq_rows = byte_bounded_batch_rows(5148, chunk_384m, DEFAULT_MERGE_READ_BATCH_ROWS, 32);
        assert_eq!(rq_rows % 32, 0);
        assert!(rq_rows > 0 && (rq_rows as usize) * 5148 <= chunk_384m);
        assert!(
            rq_rows < 2000,
            "wide RQ5 must not request 10,240 rows: got {rq_rows}"
        );

        // Narrow PQ (40 B/row) caps at DEFAULT_MERGE_READ_BATCH_ROWS.
        let pq_rows = byte_bounded_batch_rows(40, chunk_384m, DEFAULT_MERGE_READ_BATCH_ROWS, 1);
        assert_eq!(pq_rows, DEFAULT_MERGE_READ_BATCH_ROWS);

        // Extremely wide row still returns at least one 32-row block for RQ.
        let huge_rows =
            byte_bounded_batch_rows(1024 * 1024, chunk_384m, DEFAULT_MERGE_READ_BATCH_ROWS, 32);
        assert_eq!(huge_rows, 32);
    }

    #[tokio::test]
    async fn test_streaming_rq_matches_full_pack_across_boundary_sizes() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let rotated_dim = 64usize;

        for total_rows in [0usize, 1, 31, 32, 33, 63, 64, 65, 97, 160] {
            let row_ids: Vec<u64> = (0..total_rows as u64).map(|i| 1000 + i).collect();
            let full = make_rq5_batch(&row_ids, rotated_dim, false);
            let target_schema = full.schema();

            let path = Path::from(dir.as_ref()).join(format!("rq_stream_{total_rows}.lance"));
            let mut writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&path).await.unwrap(),
                LanceSchema::try_from(target_schema.as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();

            // Use small 32-row streaming chunks and uneven sliced input batches.
            let mut streamer =
                StreamingRqPartitionWriter::new(target_schema.clone(), rotated_dim, 5, 32);
            let split_sizes = [7usize, 13, 29, 1, 19, 37, 54];
            let mut offset = 0usize;
            let mut split_idx = 0usize;
            while offset < total_rows {
                let len = split_sizes[split_idx % split_sizes.len()].min(total_rows - offset);
                streamer
                    .push_batch(&mut writer, full.slice(offset, len))
                    .await
                    .unwrap();
                offset += len;
                split_idx += 1;
            }
            let written = streamer.finish(&mut writer).await.unwrap();
            assert_eq!(written, total_rows);
            writer.finish().await.unwrap();

            let actual = read_all_batches(&store, &path).await;
            assert_eq!(actual.num_rows(), total_rows);
            if total_rows > 0 {
                let expected = pack_rq_batch(full).unwrap();
                assert_eq!(actual.schema(), expected.schema());
                for col_idx in 0..expected.num_columns() {
                    assert_eq!(
                        actual.column(col_idx).as_ref(),
                        expected.column(col_idx).as_ref(),
                        "mismatch in column {} for total_rows={total_rows}",
                        expected.schema().field(col_idx).name()
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn test_streaming_rq_mixed_version_column_order_both_shard_orders() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let rotated_dim = 64usize;

        // 19 rows from legacy sequential shard + 25 rows from new blocked shard = 44 rows:
        // rows 0..19 (legacy) and 19..32 (new) share the SAME 32-row FastScan block!
        let legacy_ids: Vec<u64> = (0..19).collect();
        let new_ids: Vec<u64> = (100..125).collect();
        let legacy_batch = make_rq5_batch(&legacy_ids, rotated_dim, true);
        let new_batch = make_rq5_batch(&new_ids, rotated_dim, false);
        let target_schema = new_batch.schema();

        // Confirm load_blocked_ex_codes actually places RABIT_BLOCKED_EX_CODE_COLUMN at the end
        // (differing from target_schema where it precedes EX_ADD_FACTORS / EX_SCALE_FACTORS).
        let normalized_legacy = load_blocked_ex_codes(legacy_batch.clone(), rotated_dim, 5)
            .unwrap()
            .0;
        assert_ne!(
            normalized_legacy
                .schema()
                .index_of(RABIT_BLOCKED_EX_CODE_COLUMN)
                .unwrap(),
            target_schema
                .index_of(RABIT_BLOCKED_EX_CODE_COLUMN)
                .unwrap(),
        );

        for (tag, first, second) in [
            ("legacy_first", legacy_batch.clone(), new_batch.clone()),
            ("new_first", new_batch.clone(), legacy_batch.clone()),
        ] {
            let path = Path::from(dir.as_ref()).join(format!("rq_mixed_{tag}.lance"));
            let mut writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&path).await.unwrap(),
                LanceSchema::try_from(target_schema.as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();

            let mut streamer =
                StreamingRqPartitionWriter::new(target_schema.clone(), rotated_dim, 5, 32);
            streamer
                .push_batch(&mut writer, first.clone())
                .await
                .unwrap();
            streamer
                .push_batch(&mut writer, second.clone())
                .await
                .unwrap();
            let written = streamer.finish(&mut writer).await.unwrap();
            assert_eq!(written, 44);
            writer.finish().await.unwrap();

            let actual = read_all_batches(&store, &path).await;
            let unpacked = unpack_rq_batch(actual).unwrap();

            // Build reference by normalizing + name-aligning in the same order.
            let norm_first = align_batch_to_schema(
                &load_blocked_ex_codes(first, rotated_dim, 5).unwrap().0,
                &target_schema,
            )
            .unwrap();
            let norm_second = align_batch_to_schema(
                &load_blocked_ex_codes(second, rotated_dim, 5).unwrap().0,
                &target_schema,
            )
            .unwrap();
            let expected = concat_batches(&target_schema, [&norm_first, &norm_second]).unwrap();

            assert_eq!(unpacked.num_rows(), expected.num_rows());
            for col_idx in 0..expected.num_columns() {
                assert_eq!(
                    unpacked.column(col_idx).as_ref(),
                    expected.column(col_idx).as_ref(),
                    "column {} mismatch for order {tag}",
                    target_schema.field(col_idx).name()
                );
            }
        }
    }

    #[test]
    fn test_storage_builder_rq_mixed_version_column_order_both_shard_orders() {
        use crate::vector::bq::RQRotationType;
        use crate::vector::bq::builder::RabitQuantizer;
        use crate::vector::storage::{StorageBuilder, VectorStore};
        use arrow_array::types::Float32Type;
        use lance_linalg::distance::DistanceType;

        let rotated_dim = 64usize;
        let legacy_ids: Vec<u64> = (0..19).collect();
        let new_ids: Vec<u64> = (100..125).collect();
        let legacy_batch = make_rq5_batch(&legacy_ids, rotated_dim, true);
        let new_batch = make_rq5_batch(&new_ids, rotated_dim, false);
        let converted_legacy = load_blocked_ex_codes(legacy_batch.clone(), rotated_dim, 5)
            .unwrap()
            .0;
        let target_schema = new_batch.schema();

        let quantizer = RabitQuantizer::new_with_rotation::<Float32Type>(
            5,
            rotated_dim as i32,
            RQRotationType::Fast,
        );
        let builder =
            StorageBuilder::new("vector".to_string(), DistanceType::L2, quantizer, None).unwrap();

        for (tag, first, second) in [
            ("legacy_first", legacy_batch.clone(), new_batch.clone()),
            ("new_first", new_batch.clone(), legacy_batch),
            (
                "converted_legacy_first",
                converted_legacy.clone(),
                new_batch.clone(),
            ),
            ("new_then_converted_legacy", new_batch, converted_legacy),
        ] {
            let norm_first =
                normalize_rq_batch_to_schema(first.clone(), &target_schema, rotated_dim, 5)
                    .unwrap();
            let norm_second =
                normalize_rq_batch_to_schema(second.clone(), &target_schema, rotated_dim, 5)
                    .unwrap();
            let expected = concat_batches(&target_schema, [&norm_first, &norm_second]).unwrap();

            let storage = builder.build(vec![first, second]).unwrap();
            let out_batches: Vec<RecordBatch> = storage.to_batches().unwrap().collect();
            let actual = concat_batches(&target_schema, out_batches.iter()).unwrap();
            let unpacked = unpack_rq_batch(actual).unwrap();

            assert_eq!(unpacked.num_rows(), expected.num_rows());
            for col_idx in 0..expected.num_columns() {
                assert_eq!(
                    unpacked.column(col_idx).as_ref(),
                    expected.column(col_idx).as_ref(),
                    "column {} mismatch for order {tag}",
                    target_schema.field(col_idx).name()
                );
            }
        }
    }

    #[tokio::test]
    async fn test_streaming_rq_wide_8192_dim_byte_bounded() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let rotated_dim = 8192usize;
        let row_ids: Vec<u64> = (0..70).collect();
        let full = make_rq5_batch(&row_ids, rotated_dim, false);
        let target_schema = full.schema();

        let row_bytes = estimate_schema_row_bytes(&target_schema);
        assert!(row_bytes >= 5120);
        let chunk_rows = byte_bounded_batch_rows(
            row_bytes,
            merge_chunk_target_bytes(merge_window_byte_budget_for_limit(Some(384 * 1024 * 1024))),
            DEFAULT_MERGE_READ_BATCH_ROWS,
            RQ_PACK_BLOCK_ROWS,
        );
        assert!(chunk_rows < 2000 && chunk_rows.is_multiple_of(32));

        let path = Path::from(dir.as_ref()).join("rq_wide_8192.lance");
        let mut writer = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&path).await.unwrap(),
            LanceSchema::try_from(target_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        let mut streamer =
            StreamingRqPartitionWriter::new(target_schema.clone(), rotated_dim, 5, 32);
        streamer
            .push_batch(&mut writer, full.slice(0, 25))
            .await
            .unwrap();
        streamer
            .push_batch(&mut writer, full.slice(25, 45))
            .await
            .unwrap();
        assert_eq!(streamer.finish(&mut writer).await.unwrap(), 70);
        writer.finish().await.unwrap();

        let actual = read_all_batches(&store, &path).await;
        let expected = pack_rq_batch(full).unwrap();
        for col_idx in 0..expected.num_columns() {
            assert_eq!(
                actual.column(col_idx).as_ref(),
                expected.column(col_idx).as_ref()
            );
        }
    }

    #[tokio::test]
    async fn test_spill_pq_transposer_8bit_and_4bit_multi_chunk_matches_transpose() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());

        // Test both 8-bit PQ (width = num_sub_vectors = 16) and 4-bit PQ (width = num_sub_vectors / 2 = 8).
        for (tag, code_width, total_rows) in [("pq8", 16usize, 257usize), ("pq4", 8usize, 193usize)]
        {
            let row_ids: Vec<u64> = (0..total_rows as u64).map(|i| 500 + i * 3).collect();
            let full = make_pq_batch(&row_ids, code_width, 5);

            // Reference: full transpose
            let full_codes = full[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>();
            let expected_transposed = transpose(full_codes, total_rows, code_width);

            // Spill transposer with tiny chunk bytes (256 B) to force >= 6 spilled chunks
            // and uneven write_batch_rows (23) + sliced non-zero-offset inputs.
            let spill_store = Arc::new(LocalSpillStore::new().unwrap());
            let mut transposer =
                SpillPqPartitionTransposer::try_new_with_spill_store(256, 23, spill_store.clone())
                    .unwrap();

            let splits = [11usize, 37, 5, 41, 29, 17];
            let mut offset = 0usize;
            let mut idx = 0usize;
            while offset < total_rows {
                let len = splits[idx % splits.len()].min(total_rows - offset);
                transposer
                    .push_batch(&full.slice(offset, len))
                    .await
                    .unwrap();
                offset += len;
                idx += 1;
            }
            assert!(
                transposer.spilled_chunk_count() >= 3,
                "{tag}: expected multi-chunk spill, got {}",
                transposer.spilled_chunk_count()
            );

            let path = Path::from(dir.as_ref()).join(format!("pq_spill_{tag}.lance"));
            let mut writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&path).await.unwrap(),
                LanceSchema::try_from(full.schema().as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            let written = transposer.finish(&mut writer).await.unwrap();
            assert_eq!(written, total_rows);
            writer.finish().await.unwrap();

            // Verify RAII SpillStore cleanup after finish drops transposer.
            let usage = spill_store.metrics().snapshot();
            assert_eq!(usage.files_created, 2, "{tag}: expected 2 spill files");
            assert!(usage.bytes_written > 0);
            assert!(usage.bytes_read > 0);
            assert_eq!(usage.live_files, 0, "{tag}: spill files must be reclaimed");
            assert_eq!(
                usage.charged_bytes, 0,
                "{tag}: charged quota must be reclaimed"
            );

            let actual = read_all_batches(&store, &path).await;
            assert_eq!(actual.num_rows(), total_rows);
            assert_eq!(
                actual[ROW_ID].as_primitive::<UInt64Type>().values(),
                row_ids.as_slice()
            );
            assert_eq!(
                actual[PQ_CODE_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<UInt8Type>()
                    .values(),
                expected_transposed.values(),
                "{tag}: spilled transposed PQ codes differ from reference transpose"
            );

            // Also verify single-copy in-memory writer on sliced batches matches bit-for-bit.
            let mem_path = Path::from(dir.as_ref()).join(format!("pq_mem_{tag}.lance"));
            let mut mem_writer = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&mem_path).await.unwrap(),
                LanceSchema::try_from(full.schema().as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            let sliced_batches = vec![
                full.slice(0, 17),
                full.slice(17, 63),
                full.slice(80, total_rows - 80),
            ];
            let mem_written = write_pq_batches_in_memory(&mut mem_writer, sliced_batches, 29)
                .await
                .unwrap();
            assert_eq!(mem_written, total_rows);
            mem_writer.finish().await.unwrap();

            let mem_actual = read_all_batches(&store, &mem_path).await;
            assert_eq!(
                mem_actual[ROW_ID].as_primitive::<UInt64Type>().values(),
                row_ids.as_slice()
            );
            assert_eq!(
                mem_actual[PQ_CODE_COLUMN]
                    .as_fixed_size_list()
                    .values()
                    .as_primitive::<UInt8Type>()
                    .values(),
                expected_transposed.values(),
            );
        }
    }

    #[test]
    fn test_packed_rq_stream_unpacker_page_boundary_splits() {
        let rotated_dim = 64usize;
        let row_ids: Vec<u64> = (0..100).collect();
        let original = make_rq5_batch(&row_ids, rotated_dim, false);
        let packed = pack_rq_batch(original.clone()).unwrap();

        // Split packed stream across non-32-row page boundaries (13, 19, 17, 51).
        let mut unpacker = PackedRqStreamUnpacker::new(32);
        let mut out = Vec::new();
        for (start, len) in [(0, 13), (13, 19), (32, 17), (49, 51)] {
            out.extend(unpacker.push_batch(packed.slice(start, len)).unwrap());
        }
        if let Some(tail) = unpacker.finish().unwrap() {
            out.push(tail);
        }
        let recovered = concat_batches(&original.schema(), out.iter()).unwrap();
        assert_eq!(recovered.num_rows(), original.num_rows());
        for col_idx in 0..original.num_columns() {
            assert_eq!(
                recovered.column(col_idx).as_ref(),
                original.column(col_idx).as_ref()
            );
        }
    }

    #[tokio::test]
    async fn test_streaming_rq_compacts_retained_parent_slices() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let rotated_dim = 512usize;
        let num_bits = 5u8;
        let parent_rows = 2048usize; // ~680 KiB per distinct parent batch
        let num_slices = 64usize; // 64 distinct parents would retain >40 MiB if uncompacted

        let template = make_rq5_batch(&[0], rotated_dim, false);
        let schema = template.schema();
        let out_path = Path::from(dir.as_ref()).join("rq5_compact_slices.lance");
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            LanceSchema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        // chunk_rows = 128 > num_slices (64), so no flush occurs until finish().
        let mut writer =
            StreamingRqPartitionWriter::new(schema.clone(), rotated_dim, num_bits, 128);
        let mut all_expected = Vec::with_capacity(num_slices);
        let mut max_pending_backed_bytes = 0usize;
        for i in 0..num_slices {
            let start_id = (i * parent_rows) as u64;
            let ids: Vec<u64> = (start_id..start_id + parent_rows as u64).collect();
            let parent = make_rq5_batch(&ids, rotated_dim, false);
            assert!(
                parent.get_array_memory_size() > 512 * 1024,
                "parent batch should exceed 512 KiB, got {}",
                parent.get_array_memory_size()
            );
            let one_row = parent.slice(parent_rows / 2, 1);
            all_expected.push(lance_arrow::deepcopy::deep_copy_batch_sliced(&one_row).unwrap());
            writer.push_batch(&mut fw, one_row).await.unwrap();
            max_pending_backed_bytes = max_pending_backed_bytes.max(writer.pending_backed_bytes());
        }
        // Without slice compaction, 64 one-row slices would pin >40 MiB of parent buffers.
        // With compaction, total backed bytes across all 64 retained rows stays well under 128 KiB.
        assert!(
            max_pending_backed_bytes < 128 * 1024,
            "retained slices pinned parent buffers: peak pending_backed_bytes = {max_pending_backed_bytes}"
        );

        let written = writer.finish(&mut fw).await.unwrap();
        assert_eq!(written, num_slices);
        fw.finish().await.unwrap();

        let expected =
            pack_rq_batch(concat_batches(&schema, all_expected.iter()).unwrap()).unwrap();
        let actual = read_all_batches(&store, &out_path).await;
        assert_eq!(actual.num_rows(), expected.num_rows());
        for col_idx in 0..expected.num_columns() {
            assert_eq!(
                actual.column(col_idx).as_ref(),
                expected.column(col_idx).as_ref()
            );
        }
    }

    #[tokio::test]
    async fn test_streaming_rq_colocation_and_legacy_ex_code_normalization() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let rotated_dim = 64usize;
        let num_bits = 5u8;

        let target_schema = make_rq5_batch(&[0], rotated_dim, false).schema();
        // Verify normalize_rq_batch_to_schema upgrades legacy sequential `__ex_codes`
        // (matching untransposed RQ5 fresh build with precomputed shuffle data).
        let legacy_batch = make_rq5_batch(&[10, 11, 12], rotated_dim, true);
        assert!(legacy_batch.column_by_name(RABIT_EX_CODE_COLUMN).is_some());
        assert!(
            legacy_batch
                .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_none()
        );
        let normalized =
            normalize_rq_batch_to_schema(legacy_batch, &target_schema, rotated_dim, num_bits)
                .unwrap();
        assert_eq!(normalized.schema().as_ref(), target_schema.as_ref());
        assert!(
            normalized
                .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_some()
        );

        // Verify colocation page boundaries for BOTH an exact chunk_rows multiple (64)
        // and a non-multiple (77), each followed by a small 5-row partition.
        for streamed_rows in [64usize, 77usize] {
            let out_path = Path::from(dir.as_ref()).join(format!("coloc_{streamed_rows}.lance"));
            let mut fw = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&out_path).await.unwrap(),
                LanceSchema::try_from(target_schema.as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();

            let p0_ids: Vec<u64> = (0..streamed_rows as u64).collect();
            let p0_batch = make_rq5_batch(&p0_ids, rotated_dim, false);
            let mut w =
                StreamingRqPartitionWriter::new(target_schema.clone(), rotated_dim, num_bits, 32)
                    .with_colocate_partition_pages(true);
            w.push_batch(&mut fw, p0_batch.slice(0, 40)).await.unwrap();
            w.push_batch(&mut fw, p0_batch.slice(40, streamed_rows - 40))
                .await
                .unwrap();
            assert_eq!(w.finish(&mut fw).await.unwrap(), streamed_rows);

            // Follow immediately with a small ordinary 5-row partition.
            let p1_ids: Vec<u64> = (1000..1005).collect();
            let p1_packed = pack_rq_batch(make_rq5_batch(&p1_ids, rotated_dim, false)).unwrap();
            fw.prepare_for_flush();
            fw.write_batch(&p1_packed).await.unwrap();
            fw.finish().await.unwrap();

            // Every column's final page must hold ONLY the 5-row following partition
            // (proving the preceding streamed partition flushed on its exact boundary).
            let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
            let reader = FileReader::try_open(
                sched
                    .open_file(&out_path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            for col_meta in &reader.metadata().column_metadatas {
                let last_page = col_meta.pages.last().expect("column must have pages");
                assert_eq!(
                    last_page.length, 5,
                    "small partition page was merged with streamed partition tail (streamed_rows={streamed_rows})"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_pq_in_memory_and_spill_preserve_null_row_ids() {
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let code_width = 8usize;

        let schema = Arc::new(ArrowSchema::new(vec![
            (*ROW_ID_FIELD).clone(),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    code_width as i32,
                ),
                true,
            ),
        ]));

        // Include null `_rowid` slots whose underlying buffer values are `0` so
        // dropping the validity bitmap would silently turn them into valid row address 0.
        let make_nullable_batch = |vals: &[Option<u64>], seed: u8| -> RecordBatch {
            let mut raw = Vec::with_capacity(vals.len());
            let mut nulls = NullBufferBuilder::new(vals.len());
            let mut codes = Vec::with_capacity(vals.len() * code_width);
            for (r, opt) in vals.iter().enumerate() {
                match opt {
                    Some(id) => {
                        raw.push(*id);
                        nulls.append_non_null();
                    }
                    None => {
                        raw.push(0);
                        nulls.append_null();
                    }
                }
                for s in 0..code_width {
                    codes.push(((r * 17 + s * 11 + seed as usize) & 0xFF) as u8);
                }
            }
            let ids = UInt64Array::new(ScalarBuffer::from(raw), nulls.finish());
            let fsl =
                FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), code_width as i32)
                    .unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap()
        };

        let expected_vals: Vec<Option<u64>> = vec![
            Some(10),
            None,
            Some(20),
            None,
            Some(30),
            Some(40),
            None,
            Some(50),
            None,
            Some(60),
        ];
        let b1 = make_nullable_batch(&expected_vals[..4], 1);
        let b2 = make_nullable_batch(&expected_vals[4..7], 2);
        let b3 = make_nullable_batch(&expected_vals[7..], 3);

        // Reference: concat + transpose preserving `_rowid` validity.
        let combined = concat_batches(&schema, &[b1.clone(), b2.clone(), b3.clone()]).unwrap();
        let ref_codes = transpose(
            combined[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>(),
            combined.num_rows(),
            code_width,
        );

        let read_file = |path: Path| {
            let store = store.clone();
            async move {
                let sched =
                    ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
                let reader = FileReader::try_open(
                    sched
                        .open_file(&path, &CachedFileSize::unknown())
                        .await
                        .unwrap(),
                    None,
                    Arc::default(),
                    &LanceCache::no_cache(),
                    FileReaderOptions::default(),
                )
                .await
                .unwrap();
                let file_schema: Arc<ArrowSchema> = Arc::new(reader.schema().as_ref().into());
                let batches: Vec<RecordBatch> = reader
                    .read_stream(
                        ReadBatchParams::RangeFull,
                        1024,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                concat_batches(&file_schema, batches.iter()).unwrap()
            }
        };

        // 1. In-memory path.
        let mem_path = Path::from(dir.as_ref()).join("pq_null_mem.lance");
        let mut fw_mem = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&mem_path).await.unwrap(),
            LanceSchema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        assert_eq!(
            write_pq_batches_in_memory(&mut fw_mem, vec![b1.clone(), b2.clone(), b3.clone()], 3)
                .await
                .unwrap(),
            expected_vals.len()
        );
        fw_mem.finish().await.unwrap();

        // 2. Spill path (tiny max_chunk_bytes forces multiple spill chunks).
        let spill_path = Path::from(dir.as_ref()).join("pq_null_spill.lance");
        let mut fw_spill = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&spill_path).await.unwrap(),
            LanceSchema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let mut transposer = SpillPqPartitionTransposer::try_new(24, 3).unwrap();
        transposer.push_batch(&b1).await.unwrap();
        transposer.push_batch(&b2).await.unwrap();
        transposer.push_batch(&b3).await.unwrap();
        assert_eq!(
            transposer.finish(&mut fw_spill).await.unwrap(),
            expected_vals.len()
        );
        fw_spill.finish().await.unwrap();

        for (label, batch) in [
            ("in-memory", read_file(mem_path).await),
            ("spill", read_file(spill_path).await),
        ] {
            let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.len(), expected_vals.len(), "{label}: row count");
            assert_eq!(ids.null_count(), 4, "{label}: null count");
            for (i, expected) in expected_vals.iter().enumerate() {
                match expected {
                    Some(v) => {
                        assert!(ids.is_valid(i), "{label}: row {i} should be valid");
                        assert_eq!(ids.value(i), *v, "{label}: row {i} value mismatch");
                    }
                    None => {
                        assert!(ids.is_null(i), "{label}: row {i} should remain null");
                    }
                }
            }
            let codes = batch[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>();
            assert_eq!(codes.values(), ref_codes.values(), "{label}: PQ codes");
        }
    }

    #[tokio::test]
    async fn test_spill_pq_transposer_zero_rows_and_disk_cap_cleanup() {
        let storage = Arc::new(Storage::memory());
        let pq_width = 4usize;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, true),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    pq_width as i32,
                ),
                true,
            ),
        ]));
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();

        // 1) Zero rows -> 0 spill files allocated.
        let store = Arc::new(LocalSpillStore::new().unwrap());
        let metrics = store.metrics();
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            storage
                .create(&Path::from("zero_rows_pq.lance"))
                .await
                .unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        let transposer =
            SpillPqPartitionTransposer::try_new_with_spill_store(64, 8, store).unwrap();
        assert_eq!(transposer.finish(&mut fw).await.unwrap(), 0);
        assert_eq!(metrics.snapshot().files_created, 0);
        assert_eq!(metrics.snapshot().live_files, 0);

        // 2) Zero-byte disk cap -> DiskCapExceeded on chunk flush + 0 live files / 0 charged bytes.
        let capped = Arc::new(LocalSpillStore::with_cap(0).unwrap());
        let capped_metrics = capped.metrics();
        let mut transposer =
            SpillPqPartitionTransposer::try_new_with_spill_store(64, 8, capped).unwrap();
        // 20 rows * 4 bytes = 80 bytes > 64-byte chunk budget -> flushes PQ chunk during push_batch.
        let row_ids = Arc::new(UInt64Array::from_iter_values(0..20u64));
        let codes = Arc::new(
            FixedSizeListArray::try_new_from_values(
                UInt8Array::from((0..80u8).collect::<Vec<_>>()),
                pq_width as i32,
            )
            .unwrap(),
        );
        let batch = RecordBatch::try_new(schema, vec![row_ids, codes]).unwrap();
        let err = transposer.push_batch(&batch).await.unwrap_err();
        assert!(
            matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }),
            "expected DiskCapExceeded, got: {err:?}"
        );
        drop(transposer);
        assert_eq!(capped_metrics.snapshot().live_files, 0);
        assert_eq!(capped_metrics.snapshot().charged_bytes, 0);
    }

    #[tokio::test]
    async fn test_spill_pq_untransposer_parity_filter_and_disk_cap() {
        let pq_width = 5usize;
        let total_rows = 47usize;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, true),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    pq_width as i32,
                ),
                true,
            ),
        ]));
        let row_ids_vec: Vec<Option<u64>> = (0..total_rows)
            .map(|i| {
                if i == 7 || i == 31 {
                    None
                } else {
                    Some(1000 + i as u64)
                }
            })
            .collect();
        let row_major_codes: Vec<u8> = (0..total_rows * pq_width)
            .map(|i| ((i * 19 + 3) % 251) as u8)
            .collect();
        let row_major = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(row_ids_vec.clone())),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(row_major_codes.clone()),
                        pq_width as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        // Column-major transpose of PQ codes: byte [subvec * total_rows + row] = row_major[row * pq_width + subvec].
        let mut transposed_codes = vec![0u8; total_rows * pq_width];
        for r in 0..total_rows {
            for sv in 0..pq_width {
                transposed_codes[sv * total_rows + r] = row_major_codes[r * pq_width + sv];
            }
        }
        let transposed = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(row_ids_vec.clone())),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(transposed_codes),
                        pq_width as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let oracle = row_major;

        // Slice transposed batch into uneven chunks so subvector boundaries straddle batches.
        let chunk_sizes = [3usize, 11, 5, 13, 8, 7];
        assert_eq!(chunk_sizes.iter().sum::<usize>(), total_rows);
        let mut chunks = Vec::new();
        let mut offset = 0usize;
        for sz in chunk_sizes {
            chunks.push(transposed.slice(offset, sz));
            offset += sz;
        }

        // Filter drops an entire block (rows 10..20) AND noncontiguous individual rows.
        let keep_ids = lance_select::RowAddrTreeMap::from_iter(
            (0..total_rows)
                .filter(|&i| !(10..20).contains(&i) && i % 3 != 1)
                .filter_map(|i| row_ids_vec[i]),
        );
        let filter = crate::scalar::OldIndexDataFilter::RowIds(keep_ids);

        let store = Arc::new(LocalSpillStore::new().unwrap());
        let metrics = store.metrics();
        // Force small block size (40 bytes / 5 = 8 rows per block) so multiple blocks & skipped blocks run.
        let stream = Box::pin(futures::stream::iter(chunks.iter().cloned().map(Ok)));
        let mut untransposer = SpillPqPartitionUntransposer::from_stream(stream, store, 40)
            .await
            .unwrap();
        assert_eq!(metrics.snapshot().files_created, 2);

        let mut actual_ids = Vec::new();
        let mut actual_codes = Vec::new();
        while let Some(block) = untransposer.next_block(Some(&filter)).await.unwrap() {
            let ids = block[ROW_ID].as_primitive::<UInt64Type>();
            let codes = block[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>();
            for r in 0..block.num_rows() {
                actual_ids.push(if ids.is_null(r) {
                    None
                } else {
                    Some(ids.value(r))
                });
                actual_codes.extend_from_slice(&codes.values()[r * pq_width..(r + 1) * pq_width]);
            }
        }
        drop(untransposer);
        assert_eq!(metrics.snapshot().live_files, 0);
        assert_eq!(metrics.snapshot().charged_bytes, 0);

        // Compare against in-memory filter on row-major oracle.
        let oracle_ids = oracle[ROW_ID].as_primitive::<UInt64Type>();
        let keep_mask = filter.filter_row_ids(oracle_ids);
        let mut expected_ids = Vec::new();
        let mut expected_codes = Vec::new();
        for r in 0..total_rows {
            if keep_mask.value(r) {
                expected_ids.push(row_ids_vec[r]);
                expected_codes
                    .extend_from_slice(&row_major_codes[r * pq_width..(r + 1) * pq_width]);
            }
        }
        assert_eq!(actual_ids, expected_ids);
        assert_eq!(actual_codes, expected_codes);

        // DiskCapExceeded on untransposer stream ingestion cleans up immediately.
        let capped = Arc::new(LocalSpillStore::with_cap(0).unwrap());
        let capped_metrics = capped.metrics();
        let stream = Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)));
        let Err(err) = SpillPqPartitionUntransposer::from_stream(stream, capped, 40).await else {
            panic!("expected DiskCapExceeded");
        };
        assert!(matches!(err, Error::DiskCapExceeded { cap_bytes: 0, .. }));
        assert_eq!(capped_metrics.snapshot().live_files, 0);
        assert_eq!(capped_metrics.snapshot().charged_bytes, 0);
    }

    #[tokio::test]
    async fn test_pq_transposer_and_untransposer_memory_pool_spill_and_shrink() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{
            MemoryPoolBroker, NoGrowMemoryPool, VectorMemoryPoolSpillMetrics,
        };

        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let code_width = 32usize;
        let total_rows = 3000usize;
        let row_ids: Vec<u64> = (0..total_rows as u64).collect();
        let oracle = make_pq_batch(&row_ids, code_width, 7);

        // 1. SpillPqPartitionTransposer under a tight MemoryPool (24 KiB):
        //    forces reactive Pass-1 flushes via `try_grow -> Err` and bounded
        //    Pass-2 BufferedSpillSeqReader + output batch sizing.
        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let pool = NoGrowMemoryPool::new(24 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_pq_transposer");

        let out_path = Path::from(dir.as_ref()).join("pq_pool_transposed.lance");
        let lance_schema = LanceSchema::try_from(oracle.schema().as_ref()).unwrap();
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();

        let spill_store = Arc::new(LocalSpillStore::new().unwrap());
        let mut transposer = SpillPqPartitionTransposer::try_new_with_spill_store(
            16 * 1024 * 1024, // huge configured chunk so pool pressure drives flush!
            4096,
            Arc::clone(&spill_store) as Arc<dyn SpillStore>,
        )
        .unwrap()
        .with_memory_broker(Arc::clone(&broker));

        for start in (0..total_rows).step_by(256) {
            let len = (total_rows - start).min(256);
            transposer
                .push_batch(&oracle.slice(start, len))
                .await
                .unwrap();
        }
        let written = transposer.finish(&mut fw).await.unwrap();
        assert_eq!(written, total_rows);
        fw.finish().await.unwrap();

        let after_t = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after_t.pq_transposer_try_grow_err_flushes > before.pq_transposer_try_grow_err_flushes,
            "expected PQ transposer try_grow->Err flushes: before={before:?}, after={after_t:?}"
        );
        assert!(pool.peak_reserved() <= 24 * 1024);
        assert_eq!(pool.reserved(), 0);

        // Read back the transposed file into chunks to feed SpillPqPartitionUntransposer.
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let reader = FileReader::try_open(
            sched
                .open_file(&out_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let transposed_batches: Vec<RecordBatch> = reader
            .read_stream(
                lance_io::ReadBatchParams::RangeFull,
                512,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // 2. SpillPqPartitionUntransposer incremental Pass-1 + Pass-2 under an
        //    even tighter MemoryPool (12 KiB): forces BOTH Pass-1 row_ids_buf
        //    flush AND Pass-2 output block shrink!
        let before_u = VectorMemoryPoolSpillMetrics::global().snapshot();
        let upool = NoGrowMemoryPool::new(12 * 1024);
        let upool_dyn: Arc<dyn MemoryPool> = upool.clone();
        let ubroker = MemoryPoolBroker::new(Arc::clone(&upool_dyn), "test_pq_untransposer");

        let mut untransposer = SpillPqPartitionUntransposer::new_with_broker(
            Arc::clone(&spill_store) as Arc<dyn SpillStore>,
            1024 * 1024, // large max_chunk_bytes so Pass-2 must shrink under 12 KiB pool!
            Some(Arc::clone(&ubroker)),
        );
        for batch in &transposed_batches {
            untransposer.push_batch(batch).await.unwrap();
        }
        untransposer.finish_pass1().await.unwrap();

        let mut actual_ids = Vec::with_capacity(total_rows);
        let mut actual_codes = Vec::with_capacity(total_rows * code_width);
        let mut saw_leased_block = false;
        while let Some((block, block_lease)) = untransposer.next_block_leased(None).await.unwrap() {
            assert!(
                block_lease.is_some() && upool.reserved() > 0,
                "next_block_leased must hold pool reservation while returned block is live"
            );
            saw_leased_block = true;
            let ids = block[ROW_ID].as_primitive::<UInt64Type>();
            let codes = block[PQ_CODE_COLUMN]
                .as_fixed_size_list()
                .values()
                .as_primitive::<UInt8Type>();
            actual_ids.extend_from_slice(ids.values());
            actual_codes.extend_from_slice(codes.values());
            drop(block);
            drop(block_lease);
        }
        assert!(saw_leased_block);
        drop(untransposer);
        drop(ubroker);

        let after_u = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after_u.pq_untransposer_try_grow_err_flushes
                > before_u.pq_untransposer_try_grow_err_flushes,
            "expected PQ untransposer Pass-1 flushes: before={before_u:?}, after={after_u:?}"
        );
        assert!(
            after_u.pq_untransposer_try_grow_err_shrinks
                > before_u.pq_untransposer_try_grow_err_shrinks,
            "expected PQ untransposer Pass-2 shrinks: before={before_u:?}, after={after_u:?}"
        );
        assert!(upool.peak_reserved() <= 12 * 1024);
        assert_eq!(upool.reserved(), 0);

        let oracle_codes = oracle[PQ_CODE_COLUMN]
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt8Type>();
        assert_eq!(actual_ids, row_ids);
        assert_eq!(actual_codes.as_slice(), oracle_codes.values().as_ref());
    }

    #[tokio::test]
    async fn test_rq_writer_and_unpacker_memory_pool_tight_limit_and_colocated_tail() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{
            MemoryPoolBroker, NoGrowMemoryPool, VectorMemoryPoolSpillMetrics,
        };

        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());

        // Helper for 1-bit 8192-dim RQ batches (1 KiB/row raw binary codes).
        let make_rq1_batch = |row_ids: &[u64], rotated_dim: usize| -> RecordBatch {
            let bin_bytes = rabit_binary_code_bytes(rotated_dim);
            let n = row_ids.len();
            let mut bin_vals = Vec::with_capacity(n * bin_bytes);
            let mut add_f = Vec::with_capacity(n);
            let mut scale_f = Vec::with_capacity(n);
            let mut err_f = Vec::with_capacity(n);
            for &id in row_ids {
                for b in 0..bin_bytes {
                    bin_vals.push(((id as usize * 13 + b * 7 + 1) & 0xFF) as u8);
                }
                add_f.push(id as f32 * 0.125);
                scale_f.push(1.0 + (id % 5) as f32 * 0.25);
                err_f.push((id % 9) as f32 * 0.05);
            }
            let bin_fsl = FixedSizeListArray::try_new_from_values(
                UInt8Array::from(bin_vals),
                bin_bytes as i32,
            )
            .unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![
                (*ROW_ID_FIELD).clone(),
                rabit_binary_code_field(rotated_dim),
                ADD_FACTORS_FIELD.clone(),
                SCALE_FACTORS_FIELD.clone(),
                ERROR_FACTORS_FIELD.clone(),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt64Array::from(row_ids.to_vec())),
                    Arc::new(bin_fsl),
                    Arc::new(Float32Array::from(add_f)),
                    Arc::new(Float32Array::from(scale_f)),
                    Arc::new(Float32Array::from(err_f)),
                ],
            )
            .unwrap()
        };

        // 1. StreamingRqPartitionWriter under tight pool with 8192-dim 1-bit RQ
        //    covering 31-row tail, exact 32-row, 33-row, 63-row, and 160-row
        //    colocated partitions (zero livelock + reactive flush + parity).
        let rotated_dim = 8192usize;
        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        // ~1 KiB/row -> 64 rows = ~64 KiB raw, 2*B = ~128 KiB. Use 140 KiB pool
        // so pushing 160 rows forces reactive try_grow->Err flushes.
        let pool = NoGrowMemoryPool::new(140 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "test_rq_writer");

        for rows in [31usize, 32, 33, 63, 160] {
            let ids: Vec<u64> = (0..rows as u64).collect();
            let batch = make_rq1_batch(&ids, rotated_dim);
            let out_path = Path::from(dir.as_ref()).join(format!("rq1_pool_{rows}.lance"));
            let mut fw = versions::create_writer(
                ConcreteFileVersion::V2_1,
                store.create(&out_path).await.unwrap(),
                LanceSchema::try_from(batch.schema().as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            let mut writer = StreamingRqPartitionWriter::new(batch.schema(), rotated_dim, 1, 256)
                .with_colocate_partition_pages(true)
                .with_memory_broker(Arc::clone(&broker));
            for start in (0..rows).step_by(20) {
                let len = (rows - start).min(20);
                writer
                    .push_batch(&mut fw, batch.slice(start, len))
                    .await
                    .unwrap();
                assert_eq!(
                    broker.unbacked_bytes(),
                    0,
                    "RQ writer must never accumulate unbacked debt (rows={rows}, start={start})"
                );
            }
            assert_eq!(writer.finish(&mut fw).await.unwrap(), rows);
            fw.finish().await.unwrap();
            assert_eq!(
                pool.reserved(),
                0,
                "writer must release lease after finish (rows={rows})"
            );
        }
        let after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert!(
            after.rq_writer_try_grow_err_flushes > before.rq_writer_try_grow_err_flushes,
            "expected RQ writer reactive flushes: before={before:?}, after={after:?}"
        );
        assert!(pool.peak_reserved() <= 140 * 1024);

        // 2. PackedRqStreamUnpacker::with_memory_broker across multi-subrange
        //    5-bit packed RQ batches: bit-for-bit parity + RAII release on EOF
        //    and early drop.
        let rq5_ids: Vec<u64> = (0..113).collect();
        let rq5_raw = make_rq5_batch(&rq5_ids, 64, false);
        let rq5_packed = pack_rq_batch(rq5_raw).unwrap();
        let expected_unpacked = unpack_rq_batch(rq5_packed.clone()).unwrap();

        let upool = NoGrowMemoryPool::new(32 * 1024);
        let upool_dyn: Arc<dyn MemoryPool> = upool.clone();
        let ubroker = MemoryPoolBroker::new(Arc::clone(&upool_dyn), "test_rq_unpacker");

        // Feed fragmented subranges (not 32-row aligned) to force cross-subrange
        // buffering under the broker lease.
        let subranges = vec![
            rq5_packed.slice(0, 17),
            rq5_packed.slice(17, 29),
            rq5_packed.slice(46, 35),
            rq5_packed.slice(81, 32),
        ];
        let mut unpacker = PackedRqStreamUnpacker::new(64).with_memory_broker(Arc::clone(&ubroker));

        let mut unpacked_batches = Vec::new();
        for sub in subranges.clone() {
            unpacked_batches.extend(unpacker.push_batch(sub).unwrap());
        }
        if let Some(tail) = unpacker.finish().unwrap() {
            unpacked_batches.push(tail);
        }
        assert_eq!(upool.reserved(), 0, "unpacker must release lease on EOF");
        assert!(upool.peak_reserved() <= 32 * 1024);
        let concat =
            arrow_select::concat::concat_batches(expected_unpacked.schema_ref(), &unpacked_batches)
                .unwrap();
        assert_eq!(concat, expected_unpacked);

        // Early drop mid-stream must also release all broker leases cleanly.
        {
            let mut early =
                PackedRqStreamUnpacker::new(64).with_memory_broker(Arc::clone(&ubroker));
            let _ = early.push_batch(subranges[0].clone()).unwrap();
            assert!(
                upool.reserved() > 0,
                "retained sub-block must hold pool lease"
            );
            drop(early);
        }
        drop(ubroker);
        assert_eq!(
            upool.reserved(),
            0,
            "unpacker must release lease on early drop"
        );
    }

    #[tokio::test]
    async fn test_pq_pass2_exact_block_boundary_halves_for_fetch_headroom_and_zero_debt() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};

        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let spill_store: Arc<dyn SpillStore> = Arc::new(LocalSpillStore::new().unwrap());

        // Exact boundary from review: 256 rows, 32-byte PQ codes.
        // Untransposer per_row_pass2_bytes = 9 + 8 + 32 + 1 = 50 -> 256 * 50 = 12,800 B.
        // Transposer   per_row_pass2_bytes = 9 + 8 + 32     = 49 -> 256 * 49 = 12,544 B.
        let num_rows = 256usize;
        let width = 32usize;
        let ids: Vec<u64> = (0..num_rows as u64).map(|i| i * 3 + 7).collect();
        let row_major_codes: Vec<u8> = (0..(num_rows * width))
            .map(|i| ((i * 37 + 11) & 0xff) as u8)
            .collect();
        let transposed_codes = {
            let mut out = vec![0u8; num_rows * width];
            for r in 0..num_rows {
                for s in 0..width {
                    out[s * num_rows + r] = row_major_codes[r * width + s];
                }
            }
            out
        };
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    width as i32,
                ),
                false,
            ),
        ]));
        let transposed_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(ids.clone())),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(transposed_codes.clone()),
                        width as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();

        // 1. Untransposer with EXACT 12,800 B free during Pass 2 (and also at
        //    51 B minimum 1-row + 1-byte fetch boundary).
        for free_budget in [12_800usize, 51usize] {
            let pool = NoGrowMemoryPool::new(free_budget);
            let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
            let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "pq_untrans_boundary");
            let mut untrans = SpillPqPartitionUntransposer::new_with_broker(
                spill_store.clone(),
                256 * width,
                Some(Arc::clone(&broker)),
            );
            untrans.push_batch(&transposed_batch).await.unwrap();
            untrans.finish_pass1().await.unwrap();

            let mut got_ids = Vec::new();
            let mut got_codes = Vec::new();
            while let Some((blk, lease)) = untrans.next_block_leased(None).await.unwrap() {
                assert_eq!(broker.unbacked_bytes(), 0);
                got_ids.extend_from_slice(blk[ROW_ID].as_primitive::<UInt64Type>().values());
                got_codes.extend_from_slice(
                    fsl_u8_values_slice(blk[PQ_CODE_COLUMN].as_fixed_size_list()).unwrap(),
                );
                drop(blk);
                drop(lease);
            }
            assert_eq!(got_ids, ids);
            assert_eq!(got_codes, row_major_codes);
            assert!(pool.peak_reserved() <= free_budget);
            drop(untrans);
            drop(broker);
            assert_eq!(pool.reserved(), 0);
        }

        // 2. Transposer Pass 2 with EXACT 256 * 49 = 12,544 B free after Pass 1
        //    chunk metadata (`spilled_chunks`) is accounted in the pool.
        let row_major_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from(ids.clone())),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        UInt8Array::from(row_major_codes.clone()),
                        width as i32,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let meta_4_slots = 4 * std::mem::size_of::<SpilledPqChunk>();
        let exact_trans_pool = NoGrowMemoryPool::new(12_544 + meta_4_slots);
        let exact_trans_pool_dyn: Arc<dyn MemoryPool> = exact_trans_pool.clone();
        let trans_broker =
            MemoryPoolBroker::new(Arc::clone(&exact_trans_pool_dyn), "pq_trans_boundary");
        let out_path = Path::from(dir.as_ref()).join("pq_trans_boundary.lance");
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            LanceSchema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let mut trans = SpillPqPartitionTransposer::try_new_with_spill_store(
            64 * width,
            256,
            spill_store.clone(),
        )
        .unwrap()
        .with_memory_broker(Arc::clone(&trans_broker));
        trans.push_batch(&row_major_batch).await.unwrap();
        assert_eq!(trans_broker.unbacked_bytes(), 0);
        assert_eq!(trans.finish(&mut fw).await.unwrap(), num_rows);
        assert_eq!(trans_broker.unbacked_bytes(), 0);
        fw.finish().await.unwrap();
        assert!(exact_trans_pool.peak_reserved() <= 12_544 + meta_4_slots);
        drop(trans_broker);
        assert_eq!(exact_trans_pool.reserved(), 0);

        // 3. `spilled_chunks` metadata growth must pre-reserve and fail closed
        //    with zero unbacked debt when pool cannot fit metadata growth.
        let meta_tight = NoGrowMemoryPool::new(64);
        let meta_tight_dyn: Arc<dyn MemoryPool> = meta_tight.clone();
        let meta_broker = MemoryPoolBroker::new(Arc::clone(&meta_tight_dyn), "pq_meta_fail");
        let mut trans_fail =
            SpillPqPartitionTransposer::try_new_with_spill_store(16, 16, spill_store.clone())
                .unwrap()
                .with_memory_broker(Arc::clone(&meta_broker));
        let tiny_schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(
                PQ_CODE_COLUMN,
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 1),
                false,
            ),
        ]));
        let tiny_batch = RecordBatch::try_new(
            tiny_schema,
            vec![
                Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3, 4, 5, 6, 7])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![1u8; 8]), 1)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut failed = false;
        for _ in 0..8 {
            if trans_fail.push_batch(&tiny_batch).await.is_err() {
                failed = true;
                break;
            }
            assert_eq!(meta_broker.unbacked_bytes(), 0);
        }
        assert!(
            failed,
            "expected metadata growth to fail closed when pool cannot fit spilled_chunks"
        );
        assert_eq!(meta_broker.unbacked_bytes(), 0);
        drop(trans_fail);
        drop(meta_broker);
        assert_eq!(meta_tight.reserved(), 0);
    }

    #[tokio::test]
    async fn test_rq_writer_and_unpacker_reserve_before_compaction_with_zero_debt() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};

        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());

        // Pool too small even for a single 5-bit RQ row (64-dim => ~60 B + alignment)
        // must fail closed BEFORE attempting slice compaction, with zero debt/leaks.
        let ids: Vec<u64> = (0..128).collect();
        let rq5 = make_rq5_batch(&ids, 64, false);
        let rq5_packed = pack_rq_batch(rq5.clone()).unwrap();

        let tiny_pool = NoGrowMemoryPool::new(64);
        let tiny_pool_dyn: Arc<dyn MemoryPool> = tiny_pool.clone();
        let tiny_broker = MemoryPoolBroker::new(Arc::clone(&tiny_pool_dyn), "rq_pre_reserve");

        let out_path = Path::from(dir.as_ref()).join("rq5_pre_reserve.lance");
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            LanceSchema::try_from(rq5.schema().as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let mut writer = StreamingRqPartitionWriter::new(rq5.schema(), 64, 5, 64)
            .with_memory_broker(Arc::clone(&tiny_broker));
        assert!(writer.push_batch(&mut fw, rq5.slice(0, 17)).await.is_err());
        assert_eq!(tiny_broker.unbacked_bytes(), 0);
        drop(writer);
        assert_eq!(tiny_pool.reserved(), 0);

        let mut unpacker =
            PackedRqStreamUnpacker::new(64).with_memory_broker(Arc::clone(&tiny_broker));
        assert!(unpacker.push_batch(rq5_packed.slice(0, 17)).is_err());
        assert_eq!(tiny_broker.unbacked_bytes(), 0);
        drop(unpacker);
        drop(tiny_broker);
        assert_eq!(tiny_pool.reserved(), 0);

        // Under a tight-but-viable pool, oversized sliced inputs must compact
        // cleanly within reservation with `actual_retained * 2 <= reserved` and
        // `unbacked_bytes == 0`.
        let tight_pool = NoGrowMemoryPool::new(16 * 1024);
        let tight_pool_dyn: Arc<dyn MemoryPool> = tight_pool.clone();
        let tight_broker = MemoryPoolBroker::new(Arc::clone(&tight_pool_dyn), "rq_compact_ok");
        let out_path2 = Path::from(dir.as_ref()).join("rq5_compact_ok.lance");
        let mut fw2 = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path2).await.unwrap(),
            LanceSchema::try_from(rq5.schema().as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let mut writer2 = StreamingRqPartitionWriter::new(rq5.schema(), 64, 5, 64)
            .with_memory_broker(Arc::clone(&tight_broker));
        for start in (0..128).step_by(11) {
            let len = (128 - start).min(11);
            writer2
                .push_batch(&mut fw2, rq5.slice(start, len))
                .await
                .unwrap();
            assert_eq!(tight_broker.unbacked_bytes(), 0);
            if let Some(lease) = writer2.pending_lease.as_ref() {
                assert!(
                    writer2.pending_backed_bytes().saturating_mul(2) <= lease.reserved_bytes(),
                    "actual retained RQ pending bytes ({}) * 2 exceeded reserved ({})",
                    writer2.pending_backed_bytes(),
                    lease.reserved_bytes()
                );
            }
        }
        assert_eq!(writer2.finish(&mut fw2).await.unwrap(), 128);
        fw2.finish().await.unwrap();
        assert!(tight_pool.peak_reserved() <= 16 * 1024);
        drop(tight_broker);
        assert_eq!(tight_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_pq_transposer_220_rows_32b_16kib_pool_reclaims_workspace_for_spill_descriptor() {
        use datafusion_execution::memory_pool::MemoryPool;

        use crate::vector::v3::shuffler::memory::{MemoryPoolBroker, NoGrowMemoryPool};

        // Concrete boundary: 220 rows of 32-byte PQ codes under a 16 KiB pool.
        // `chunk_lease` takes 14,080 B (220 * 32 * 2) and `row_ids` takes
        // 2,304 B (256 * 9), leaving 0 B before `flush_chunk()`. Releasing
        // `chunk_lease` (and reclaiming `row_ids` if needed) before reserving
        // the 24-byte `SpilledPqChunk` descriptor guarantees `finish()` succeeds
        // with `peak <= 16 KiB`, `final == 0`, and `unbacked_bytes == 0`.
        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let pool = NoGrowMemoryPool::new(16 * 1024);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "pq_220_16kib");

        let rows = 220usize;
        let width = 32usize;
        let row_ids: Vec<u64> = (0..rows as u64).collect();
        let batch = make_pq_batch(&row_ids, width, 0);
        let out_path = Path::from(dir.as_ref()).join("pq_220_16kib.lance");
        let mut fw = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path).await.unwrap(),
            LanceSchema::try_from(batch.schema().as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        let mut transposer = SpillPqPartitionTransposer::try_new(64 * 1024, 64)
            .unwrap()
            .with_memory_broker(Arc::clone(&broker));
        transposer.push_batch(&batch).await.unwrap();
        assert_eq!(transposer.finish(&mut fw).await.unwrap(), rows);
        fw.finish().await.unwrap();

        assert!(
            pool.peak_reserved() <= 16 * 1024,
            "peak {} exceeded 16 KiB pool",
            pool.peak_reserved()
        );
        assert_eq!(broker.unbacked_bytes(), 0);
        drop(broker);
        assert_eq!(pool.reserved(), 0);

        // Second boundary: 1,025 rows of 32-byte PQ codes under an 18 KiB pool.
        // `row_ids.push_ids()` doubles its buffer to all 18,432 B (18 KiB),
        // leaving 0 B before `chunk_lease.try_resize` requests even 64 B for 1
        // code row. `push_batch` must flush the spillable `row_ids` buffer and
        // retry instead of returning `ResourcesExhausted`.
        let pool2 = NoGrowMemoryPool::new(18 * 1024);
        let pool2_dyn: Arc<dyn MemoryPool> = pool2.clone();
        let broker2 = MemoryPoolBroker::new(Arc::clone(&pool2_dyn), "pq_1025_18kib");
        let rows2 = 1025usize;
        let row_ids2: Vec<u64> = (0..rows2 as u64).collect();
        let batch2 = make_pq_batch(&row_ids2, width, 1);
        let out_path2 = Path::from(dir.as_ref()).join("pq_1025_18kib.lance");
        let mut fw2 = versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&out_path2).await.unwrap(),
            LanceSchema::try_from(batch2.schema().as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();

        let mut transposer2 = SpillPqPartitionTransposer::try_new(64 * 1024, 64)
            .unwrap()
            .with_memory_broker(Arc::clone(&broker2));
        transposer2.push_batch(&batch2).await.unwrap();
        assert_eq!(transposer2.finish(&mut fw2).await.unwrap(), rows2);
        fw2.finish().await.unwrap();

        assert!(
            pool2.peak_reserved() <= 18 * 1024,
            "peak {} exceeded 18 KiB pool",
            pool2.peak_reserved()
        );
        assert_eq!(broker2.unbacked_bytes(), 0);
        drop(broker2);
        assert_eq!(pool2.reserved(), 0);
    }
}
