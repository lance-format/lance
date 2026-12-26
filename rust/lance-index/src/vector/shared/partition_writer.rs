// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory streaming and spill partition writers shared by distributed
//! vector index merging and fresh/remap IVF partition writes.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use arrow::buffer::ScalarBuffer;
use arrow::compute::concat_batches;
use arrow_array::builder::NullBufferBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array};
use arrow_schema::Schema as ArrowSchema;
use lance_arrow::{DataTypeExt, FixedSizeListArrayExt, RecordBatchExt};
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_file::writer::FileWriter;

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

/// Conservatively estimate decoded bytes per row for an Arrow schema.
#[doc(hidden)]
pub fn estimate_schema_row_bytes(schema: &ArrowSchema) -> usize {
    let mut row_bytes = 0usize;
    for field in schema.fields() {
        let value_bytes = match field.data_type() {
            arrow_schema::DataType::Boolean => 1,
            dt => dt
                .byte_width_opt()
                .unwrap_or(VARIABLE_WIDTH_ROW_FALLBACK_BYTES),
        };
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
/// Compact a batch slice that is about to be retained across `push_batch` calls
/// if its backing Arrow buffers are much larger than the slice's logical byte
/// size (e.g. 1-row `ShuffleReader` slices pinning multi-MiB parent pages).
fn compact_retained_slice_if_oversized(
    batch: RecordBatch,
    estimated_row_bytes: usize,
) -> Result<RecordBatch> {
    let logical_bytes = batch.num_rows().saturating_mul(estimated_row_bytes.max(1));
    if batch.get_array_memory_size() > logical_bytes.saturating_mul(2).max(4096) {
        return Ok(lance_arrow::deepcopy::deep_copy_batch_sliced(&batch)?);
    }
    Ok(batch)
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

    #[cfg(test)]
    pub(crate) fn pending_backed_bytes(&self) -> usize {
        self.pending
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum()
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
        // bounded to `chunk_rows`.
        let mut offset = 0usize;
        let total = batch.num_rows();
        while offset < total {
            let room = flush_trigger.saturating_sub(self.pending_rows).max(1);
            let take = (total - offset).min(room);
            let mut slice = if offset == 0 && take == total {
                batch.clone()
            } else {
                batch.slice(offset, take)
            };
            offset += take;
            let will_flush = self.pending_rows + slice.num_rows() >= flush_trigger;
            if !will_flush {
                slice = compact_retained_slice_if_oversized(slice, self.estimated_row_bytes)?;
            }
            self.pending_rows += slice.num_rows();
            self.pending.push(slice);

            if will_flush {
                self.flush_aligned_blocks(writer).await?;
            }
        }
        Ok(())
    }

    async fn flush_aligned_blocks(&mut self, writer: &mut FileWriter) -> Result<()> {
        let aligned_rows = (self.pending_rows / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;
        let flushable_rows = if self.colocate_partition_pages {
            let rem = self.pending_rows - aligned_rows;
            if rem > 0 {
                aligned_rows
            } else {
                aligned_rows.saturating_sub(RQ_PACK_BLOCK_ROWS)
            }
        } else {
            aligned_rows
        };
        if flushable_rows == 0 {
            return Ok(());
        }

        let batches = std::mem::take(&mut self.pending);
        self.pending_rows = 0;

        let combined = if batches.len() == 1 {
            batches.into_iter().next().unwrap()
        } else {
            concat_batches(&self.target_schema, batches.iter())?
        };
        let total = combined.num_rows();
        let aligned = (total / RQ_PACK_BLOCK_ROWS) * RQ_PACK_BLOCK_ROWS;
        let flush_len = if self.colocate_partition_pages && aligned == total {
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
        Ok(())
    }

    /// Pack and write any remaining rows (including the final `< 32`-row tail),
    /// returning the exact total number of rows written.
    pub async fn finish(mut self, writer: &mut FileWriter) -> Result<usize> {
        if self.pending_rows == 0 {
            return Ok(self.written_rows);
        }
        let batches = std::mem::take(&mut self.pending);
        self.pending_rows = 0;

        let combined = if batches.len() == 1 {
            batches.into_iter().next().unwrap()
        } else {
            concat_batches(&self.target_schema, batches.iter())?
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
        }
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
            let take = (total - offset).min(room);
            let mut slice = if offset == 0 && take == total {
                batch.clone()
            } else {
                batch.slice(offset, take)
            };
            offset += take;
            let will_flush = self.pending_rows + slice.num_rows() >= self.chunk_rows;
            if !will_flush {
                slice = compact_retained_slice_if_oversized(slice, self.estimated_row_bytes)?;
            }
            self.pending_rows += slice.num_rows();
            self.pending.push(slice);

            if will_flush {
                let batches = std::mem::take(&mut self.pending);
                self.pending_rows = 0;
                let combined = if batches.len() == 1 {
                    batches.into_iter().next().unwrap()
                } else {
                    concat_batches(&schema, batches.iter())?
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
            }
        }
        Ok(ready)
    }

    /// Unpack the final `< 32`-row tail (or any remaining buffered rows) at EOF.
    pub fn finish(mut self) -> Result<Option<RecordBatch>> {
        if self.pending_rows == 0 {
            return Ok(None);
        }
        let schema = self
            .schema
            .ok_or_else(|| Error::internal("PackedRqStreamUnpacker missing schema".to_string()))?;
        let batches = std::mem::take(&mut self.pending);
        let combined = if batches.len() == 1 {
            batches.into_iter().next().unwrap()
        } else {
            concat_batches(&schema, batches.iter())?
        };
        Ok(Some(unpack_rq_batch(combined)?))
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
/// Output bytes on disk are bit-for-bit identical to full-partition
/// `concat_batches` + `transpose`, using O(1) file descriptors (2) and
/// O(`max_chunk_bytes`) memory, with automatic RAII cleanup via `TempDir`.
#[doc(hidden)]
pub struct SpillPqPartitionTransposer {
    temp_dir: tempfile::TempDir,
    row_ids_writer: Option<BufWriter<File>>,
    pq_codes_file: File,
    code_byte_width: Option<usize>,
    out_schema: Option<Arc<ArrowSchema>>,
    chunk_buffer: Vec<u8>,
    chunk_rows: usize,
    max_chunk_bytes: usize,
    spilled_chunks: Vec<SpilledPqChunk>,
    next_spill_offset: u64,
    total_rows: usize,
    has_row_id_nulls: bool,
    write_batch_rows: usize,
    colocate_partition_pages: bool,
}

impl SpillPqPartitionTransposer {
    pub fn try_new(max_chunk_bytes: usize, write_batch_rows: usize) -> Result<Self> {
        let temp_dir = tempfile::Builder::new()
            .prefix("lance-pq-merge-spill-")
            .tempdir()?;
        let row_ids_path = temp_dir.path().join("row_ids.spill");
        let pq_codes_path = temp_dir.path().join("pq_codes.spill");
        let row_ids_file = File::create(&row_ids_path)?;
        let pq_codes_file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&pq_codes_path)?;
        Ok(Self {
            temp_dir,
            row_ids_writer: Some(BufWriter::with_capacity(256 * 1024, row_ids_file)),
            pq_codes_file,
            code_byte_width: None,
            out_schema: None,
            chunk_buffer: Vec::new(),
            chunk_rows: 0,
            max_chunk_bytes: max_chunk_bytes.max(1),
            spilled_chunks: Vec::new(),
            next_spill_offset: 0,
            total_rows: 0,
            has_row_id_nulls: false,
            write_batch_rows: write_batch_rows.max(1),
            colocate_partition_pages: false,
        })
    }

    /// When enabled, marks the partition's final non-empty `write_batch` with
    /// `FileWriter::prepare_for_flush()` so the following partition starts on a
    /// clean page boundary.
    pub fn with_colocate_partition_pages(mut self, colocate: bool) -> Self {
        self.colocate_partition_pages = colocate;
        self
    }

    /// Directory holding the spill files (exposed for diagnostics and tests).
    #[cfg(test)]
    pub(crate) fn spill_dir(&self) -> &std::path::Path {
        self.temp_dir.path()
    }

    #[cfg(test)]
    pub(crate) fn spilled_chunk_count(&self) -> usize {
        self.spilled_chunks.len()
    }

    pub fn push_batch(&mut self, batch: &RecordBatch) -> Result<()> {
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

        let row_ids_writer = self
            .row_ids_writer
            .as_mut()
            .ok_or_else(|| Error::internal("SpillPqPartitionTransposer already finalized"))?;
        let batch_has_nulls = ids.null_count() > 0;
        if batch_has_nulls {
            self.has_row_id_nulls = true;
        }
        for (i, &row_id) in ids.values().iter().enumerate() {
            let mut record = [0u8; ROW_ID_SPILL_RECORD_BYTES];
            record[0] = u8::from(!batch_has_nulls || ids.is_valid(i));
            record[1..].copy_from_slice(&row_id.to_le_bytes());
            row_ids_writer.write_all(&record)?;
        }

        let src = fsl_u8_values_slice(pq_fsl)?;
        let max_rows_per_chunk = (self.max_chunk_bytes / width).max(1);

        let mut offset_rows = 0usize;
        while offset_rows < num_rows {
            let room = max_rows_per_chunk.saturating_sub(self.chunk_rows).max(1);
            let take = (num_rows - offset_rows).min(room);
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
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> Result<()> {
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
        for (r, row_codes) in self.chunk_buffer.chunks_exact(width).enumerate() {
            for (sub, &byte) in row_codes.iter().enumerate() {
                transposed[sub * chunk_rows + r] = byte;
            }
        }
        self.pq_codes_file.write_all(&transposed)?;
        self.spilled_chunks.push(SpilledPqChunk {
            file_offset: self.next_spill_offset,
            start_row,
            num_rows: chunk_rows,
        });
        self.next_spill_offset = self
            .next_spill_offset
            .checked_add(total_bytes as u64)
            .ok_or_else(|| Error::index("PQ spill file offset overflow".to_string()))?;
        self.chunk_buffer.clear();
        self.chunk_rows = 0;
        Ok(())
    }

    fn read_transposed_range(
        pq_codes_file: &mut File,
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
                pq_codes_file.seek(SeekFrom::Start(file_pos))?;
                pq_codes_file.read_exact(&mut out[written..written + local_len])?;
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
        if self.total_rows == 0 {
            return Ok(0);
        }
        self.flush_chunk()?;
        // Release chunk buffer before Pass 2 allocations.
        self.chunk_buffer = Vec::new();
        self.chunk_buffer.shrink_to_fit();

        if let Some(mut row_ids_writer) = self.row_ids_writer.take() {
            row_ids_writer.flush()?;
        }
        self.pq_codes_file.flush()?;

        let width = self
            .code_byte_width
            .ok_or_else(|| Error::internal("Missing PQ code width during spill finish"))?;
        let out_schema = self
            .out_schema
            .clone()
            .ok_or_else(|| Error::internal("Missing PQ output schema during spill finish"))?;
        let out_schema = if self.has_row_id_nulls && !out_schema.field(0).is_nullable() {
            Arc::new(ArrowSchema::new(vec![
                out_schema.field(0).clone().with_nullable(true),
                out_schema.field(1).clone(),
            ]))
        } else {
            out_schema
        };
        let total_rows = self.total_rows;
        let row_ids_path = self.temp_dir.path().join("row_ids.spill");
        let mut row_ids_reader = BufReader::with_capacity(256 * 1024, File::open(&row_ids_path)?);

        let mut remaining_rows = total_rows;
        let mut flat_byte_pos = 0usize;
        let mut row_id_bytes = Vec::new();

        while remaining_rows > 0 {
            let batch_rows = self.write_batch_rows.min(remaining_rows);
            let is_final_batch = batch_rows == remaining_rows;
            row_id_bytes.resize(batch_rows * ROW_ID_SPILL_RECORD_BYTES, 0);
            row_ids_reader.read_exact(&mut row_id_bytes)?;
            let mut row_ids = Vec::with_capacity(batch_rows);
            let mut row_id_nulls = self
                .has_row_id_nulls
                .then(|| NullBufferBuilder::new(batch_rows));
            for chunk in row_id_bytes.as_chunks::<ROW_ID_SPILL_RECORD_BYTES>().0 {
                if let Some(nulls) = row_id_nulls.as_mut() {
                    nulls.append(chunk[0] != 0);
                }
                let id_bytes: [u8; 8] = chunk[1..].try_into().expect("8-byte row_id slice");
                row_ids.push(u64::from_le_bytes(id_bytes));
            }

            let out_bytes_len = batch_rows
                .checked_mul(width)
                .ok_or_else(|| Error::index("PQ spill output batch size overflow".to_string()))?;
            let mut out_codes = vec![0u8; out_bytes_len];
            Self::read_transposed_range(
                &mut self.pq_codes_file,
                &self.spilled_chunks,
                total_rows,
                flat_byte_pos,
                &mut out_codes,
            )?;

            let row_ids_arr = Arc::new(UInt64Array::new(
                ScalarBuffer::from(row_ids),
                row_id_nulls.and_then(|mut b| b.finish()),
            ));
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
            let mut transposer = SpillPqPartitionTransposer::try_new(256, 23).unwrap();
            let spill_dir_path = transposer.spill_dir().to_path_buf();
            assert!(spill_dir_path.exists());

            let splits = [11usize, 37, 5, 41, 29, 17];
            let mut offset = 0usize;
            let mut idx = 0usize;
            while offset < total_rows {
                let len = splits[idx % splits.len()].min(total_rows - offset);
                transposer.push_batch(&full.slice(offset, len)).unwrap();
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

            // Verify RAII TempDir cleanup after finish drops transposer.
            assert!(
                !spill_dir_path.exists(),
                "spill TempDir should be removed on finish"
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
        transposer.push_batch(&b1).unwrap();
        transposer.push_batch(&b2).unwrap();
        transposer.push_batch(&b3).unwrap();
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
}
