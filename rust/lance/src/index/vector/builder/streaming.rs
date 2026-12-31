// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded-memory streaming partition writers for oversized `FlatIndex` fresh
//! builds and `FlatIndex + Rabit` remaps (including singleton RQ finalization).

use std::sync::Arc;

use arrow::array::AsArray as _;
use arrow::datatypes::{UInt8Type, UInt64Type};
use arrow_array::{
    Array as _, BooleanArray, FixedSizeListArray, RecordBatch, UInt8Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use futures::future::BoxFuture;
use futures::prelude::stream::TryStreamExt;
use futures::{StreamExt, stream};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::datatypes::Schema;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::{Error, ROW_ID, Result};
use lance_encoding::decoder::FilterExpression;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions as file_versions;
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_index::frag_reuse::{CompactFragReuseIndex, CompactFragReuseIndexHandle};
use lance_index::scalar::{OldIndexDataFilter, RowAddrTranslator, RowIdRemapper};
use lance_index::vector::PQ_CODE_COLUMN;
use lance_index::vector::bq::storage::RabitQuantizationMetadata;
use lance_index::vector::quantizer::{
    Quantization, QuantizationType, Quantizer, QuantizerMetadata,
};
use lance_index::vector::shared::partition_writer::{
    DEFAULT_MERGE_READ_BATCH_ROWS, PackedRqStreamUnpacker, RQ_PACK_BLOCK_ROWS,
    SpillPqPartitionTransposer, SpillPqPartitionUntransposer, StreamingRqPartitionWriter,
    byte_bounded_batch_rows, estimate_schema_row_bytes, merge_chunk_target_bytes,
    merge_window_byte_budget_for_limit, normalize_rq_batch_to_schema, pq_spill_chunk_bytes,
};
use lance_index::vector::v3::shuffler::ShuffleReader;
use lance_index::vector::v3::shuffler::memory::{
    BoundedReadBudget, MemoryPoolBroker, lease_read_chunk_rows,
};
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_index::vector::{LOSS_METADATA_KEY, PART_ID_COLUMN, VectorIndex};
use lance_io::ReadBatchParams;
use lance_io::spill::{LocalSpillStore, SpillStore};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::stream::BatchStream;
use roaring::{RoaringBitmap, RoaringTreemap};

use super::super::v2::IVFIndex;
use super::super::{has_unowned_fragment_rows, remap_for_owned_fragments};
use super::input::OperationSpillScope;
use super::{
    ExistingIndex, check_identity_column, effective_memory_limit_bytes, rename_identity_column,
    take_partition_batches,
};

/// Target decoded bytes per row-subrange passed to `read_range_stream` so
/// `schedule_structural_ranges` cannot eagerly schedule an entire multi-page
/// partition into RAM while avoiding S3 Standard small-range RTT overhead.
const CONSTRAINED_REMAP_SUBRANGE_BYTES: usize = 16 * 1024 * 1024;
const UNCAPPED_REMAP_SUBRANGE_BYTES: usize = 128 * 1024 * 1024;
/// Minimum streaming threshold on uncapped hosts (`>= 2 GiB` or unlimited) so
/// high-vCPU boxes (32+ cores) keep ordinary `<= 16 MiB` partitions on the
/// concurrent path under `SharedDecodedBudget` instead of serializing them.
const UNCAPPED_MIN_REMAP_STREAM_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn remap_subrange_rows(
    memory_limit: Option<u64>,
    row_bytes: usize,
    read_batch_rows: u32,
    readahead: u32,
) -> usize {
    let target_bytes = if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some()
    {
        CONSTRAINED_REMAP_SUBRANGE_BYTES
    } else {
        UNCAPPED_REMAP_SUBRANGE_BYTES
    };
    let min_rows = (read_batch_rows.max(1) as usize)
        .saturating_mul((readahead.max(1) as usize).saturating_add(1))
        .max(1);
    (target_bytes / row_bytes.max(1)).max(min_rows).max(1)
}

/// Byte threshold above which a `FlatIndex` remap partition (`Flat`, `FlatBin`,
/// `Scalar`, or transposed `Rabit`) bypasses concurrent full-partition loading
/// and streams exclusively in bounded subranges.
///
/// Ordinary small partitions stay below this threshold and load concurrently
/// under the shared decoded-byte budget so cold object-store latencies overlap.
pub(super) fn flat_remap_stream_threshold_bytes(
    memory_limit: Option<u64>,
    remap_concurrency: usize,
) -> usize {
    let window_budget = merge_window_byte_budget_for_limit(memory_limit);
    let per_slot = window_budget / remap_concurrency.max(1);
    let effective = if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
        per_slot
    } else {
        per_slot.max(UNCAPPED_MIN_REMAP_STREAM_THRESHOLD_BYTES)
    };
    effective.min(window_budget / 2).max(1)
}

#[cfg(test)]
pub(super) fn flat_rq_remap_stream_threshold_bytes(
    memory_limit: Option<u64>,
    remap_concurrency: usize,
) -> usize {
    flat_remap_stream_threshold_bytes(memory_limit, remap_concurrency)
}

/// Writes one partition directly into `merge_partitions`'s `storage_writer`,
/// returning `(storage_writer, written_rows, accumulated_loss)`.
pub(super) type StreamPartitionWriterFn = Box<
    dyn FnOnce(
            Option<FileWriter>,
            bool,
            FileWriterOptions,
        ) -> BoxFuture<'static, Result<(Option<FileWriter>, usize, f64)>>
        + Send,
>;

fn rq_dimensions_from_quantizer<Q: Quantization>(quantizer: &Q) -> Result<(usize, u8)> {
    let quantizer_enum: Quantizer = quantizer.clone().into();
    match quantizer_enum {
        Quantizer::Rabit(rq) => Ok((rq.metadata_ref().rotated_dim(), rq.metadata_ref().num_bits)),
        other => Err(Error::internal(format!(
            "Expected Rabit quantizer for streaming RQ partition write, got {:?}",
            other.quantization_type()
        ))),
    }
}

fn apply_row_addr_remap_to_batch(
    batch: RecordBatch,
    mapping: &RowAddrRemap,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let row_ids = batch
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::invalid_input(format!("batch missing {ROW_ID} column")))?
        .as_primitive_opt::<UInt64Type>()
        .ok_or_else(|| Error::invalid_input(format!("batch {ROW_ID} column is not UInt64")))?;
    let has_nulls = row_ids.null_count() > 0;
    if mapping.is_empty() && !has_nulls {
        return Ok(batch);
    }

    let num_rows = batch.num_rows();
    let mut kept_positions = Vec::with_capacity(num_rows);
    let mut new_row_ids = Vec::with_capacity(num_rows);
    let mut any_changed = false;
    for (idx, &row_id) in row_ids.values().iter().enumerate() {
        if has_nulls && row_ids.is_null(idx) {
            any_changed = true;
            continue;
        }
        let Some(new_id) = mapping.get(row_id).unwrap_or(Some(row_id)) else {
            any_changed = true;
            continue;
        };
        if new_id != row_id {
            any_changed = true;
        }
        kept_positions.push(idx as u32);
        new_row_ids.push(new_id);
    }

    if !any_changed {
        return Ok(batch);
    }
    if kept_positions.is_empty() {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    let new_row_ids_arr = Arc::new(UInt64Array::from(new_row_ids));
    if kept_positions.len() == num_rows {
        return Ok(batch.replace_column_by_name(ROW_ID, new_row_ids_arr)?);
    }
    let taken = batch.take(&UInt32Array::from(kept_positions))?;
    Ok(taken.replace_column_by_name(ROW_ID, new_row_ids_arr)?)
}

/// Configuration captured for streaming an oversized fresh or merged
/// `FlatIndex` partition directly into `merge_partitions`.
#[derive(Clone)]
pub(super) struct FreshFlatStreamConfig<Q: Quantization> {
    pub store: Storage,
    pub storage_path: Path,
    pub format_version: ConcreteFileVersion,
    pub transpose_codes: bool,
    pub column: String,
    pub quantizer: Q,
    /// The identity field of `storage_schema`. The shuffled batches name
    /// their identity `_rowid` whatever domain it is in; each one is renamed
    /// to this before it is written, as `merge_partitions` does for a
    /// partition that is not streamed.
    pub identity_field: Field,
    pub storage_schema: Arc<ArrowSchema>,
    pub frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    pub memory_budget_bytes: usize,
    /// Operation-level backing-bound spill scope for PQ transpose scratch.
    pub spill_scope: Option<OperationSpillScope>,
    pub spill_store: Option<Arc<dyn SpillStore>>,
}

/// Replayable factory producing quantized (or raw) partition batches for
/// streaming writers and zero-spill multi-pass PQ stripe fallback.
pub(super) type PartitionBatchStreamFactory =
    Arc<dyn Fn() -> BoxFuture<'static, Result<BatchStream>> + Send + Sync>;

fn pq_width_from_quantizer<Q: Quantization>(quantizer: &Q) -> Option<usize> {
    match quantizer.field().data_type() {
        DataType::FixedSizeList(_, width) if *width > 0 => Some(*width as usize),
        _ => None,
    }
}

/// Consume owned PQ window buffers into zero-copy Arrow arrays so sliced
/// output batches share the exact underlying allocations without per-slice
/// `.to_vec()` copies.
fn pq_window_to_arrays(
    row_ids: Vec<u64>,
    valids: Option<Vec<u8>>,
    codes: Vec<u8>,
    width: usize,
) -> Result<(arrow_array::ArrayRef, arrow_array::ArrayRef)> {
    let len = row_ids.len();
    let nulls = valids.map(|bytes| {
        arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::new(
            arrow_buffer::Buffer::from_vec(bytes),
            0,
            len,
        ))
    });
    let ids_arr: arrow_array::ArrayRef = Arc::new(UInt64Array::new(row_ids.into(), nulls));
    let code_fsl = FixedSizeListArray::try_new_from_values(UInt8Array::from(codes), width as i32)?;
    Ok((ids_arr, Arc::new(code_fsl)))
}

/// Zero-spill multi-pass output-window PQ transposer (`0 B` temp disk,
/// `O(stripe_budget_bytes)` RAM, bit-for-bit identical column-major output to
/// `SpillPqPartitionTransposer::finish`). When `broker` is supplied, all
/// in-RAM and stripe scratch buffers are leased against available pool
/// capacity before allocation.
fn update_pq_replay_digest(
    hasher: &mut blake3::Hasher,
    ids: &[u64],
    id_valid: impl Fn(usize) -> bool,
    codes: &[u8],
    width: usize,
) {
    for (r, &id) in ids.iter().enumerate() {
        if id_valid(r) {
            hasher.update(&[1u8]);
            hasher.update(&id.to_le_bytes());
        } else {
            hasher.update(&[0u8; 9]);
        }
        hasher.update(&codes[r * width..(r + 1) * width]);
    }
}

#[allow(clippy::too_many_arguments)]
async fn write_pq_zero_spill_stripes<Q: Quantization + 'static>(
    open_stream: PartitionBatchStreamFactory,
    writer: &mut FileWriter,
    colocate_partition_pages: bool,
    config: &FreshFlatStreamConfig<Q>,
    remapper: Option<&CompactFragReuseIndexHandle>,
    stripe_budget_bytes: usize,
    write_batch_rows: usize,
    broker: Option<&Arc<MemoryPoolBroker>>,
) -> Result<(usize, f64)> {
    write_pq_zero_spill_stripes_inner(
        open_stream,
        writer,
        colocate_partition_pages,
        config,
        remapper,
        stripe_budget_bytes,
        write_batch_rows,
        broker,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn write_pq_zero_spill_stripes_inner<Q: Quantization + 'static>(
    open_stream: PartitionBatchStreamFactory,
    writer: &mut FileWriter,
    colocate_partition_pages: bool,
    config: &FreshFlatStreamConfig<Q>,
    remapper: Option<&CompactFragReuseIndexHandle>,
    stripe_budget_bytes: usize,
    write_batch_rows: usize,
    broker: Option<&Arc<MemoryPoolBroker>>,
    peak_alloc_observer: Option<&std::sync::atomic::AtomicUsize>,
) -> Result<(usize, f64)> {
    let record_peak = |bytes: usize| {
        if let Some(obs) = peak_alloc_observer {
            obs.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let mut stripe_lease = broker.map(|b| b.empty_lease());
    // Pass 0: count exact surviving rows, discover code width / schema / nullability,
    // sum loss once, and buffer `(row_ids, row_major_codes)` in RAM as long as the
    // partition fits within `stripe_budget_bytes` (and available broker capacity),
    // allowing 1-pass zero-spill transposition with zero extra S3 reads for ordinary
    // partitions.
    let mut total_rows = 0usize;
    let mut code_width: Option<usize> = None;
    let mut out_schema: Option<Arc<ArrowSchema>> = None;
    let mut has_row_id_nulls = false;
    let mut total_loss = 0.0f64;
    let mut buffered = true;
    let mut buf_row_ids: Vec<u64> = Vec::new();
    let mut buf_valids: Option<Vec<u8>> = None;
    let mut buf_codes: Vec<u8> = Vec::new();
    let mut pass0_hasher: Option<blake3::Hasher> = None;

    let mut pass0 = open_stream().await?;
    while let Some(raw_batch) = pass0.try_next().await? {
        let (prepared, batch_loss) = prepare_shuffled_stream_batch(config, remapper, raw_batch)?;
        total_loss += batch_loss;
        let Some(batch) = prepared else {
            continue;
        };
        let id_col = batch
            .column_by_name(config.identity_field.name())
            .ok_or_else(|| {
                Error::index(format!(
                    "Identity column {} missing in PQ batch",
                    config.identity_field.name()
                ))
            })?
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| Error::index("PQ identity column is not UInt64".to_string()))?;
        if id_col.null_count() > 0 {
            has_row_id_nulls = true;
        }
        let pq_fsl = batch
            .column_by_name(PQ_CODE_COLUMN)
            .ok_or_else(|| Error::index(format!("PQ column {PQ_CODE_COLUMN} missing")))?
            .as_fixed_size_list_opt()
            .ok_or_else(|| {
                Error::index(format!("PQ column {PQ_CODE_COLUMN} is not FixedSizeList"))
            })?;
        let width = usize::try_from(pq_fsl.value_length())
            .map_err(|_| Error::index(format!("Invalid PQ width {}", pq_fsl.value_length())))?;
        if width == 0 {
            return Err(Error::index("PQ code byte width must be > 0".to_string()));
        }
        match code_width {
            Some(expected) if expected != width => {
                return Err(Error::index(format!(
                    "PQ code byte width mismatch: expected {expected}, got {width}"
                )));
            }
            None => {
                code_width = Some(width);
                let id_field = batch
                    .schema()
                    .field_with_name(config.identity_field.name())?
                    .clone();
                let pq_field = batch.schema().field_with_name(PQ_CODE_COLUMN)?.clone();
                out_schema = Some(Arc::new(ArrowSchema::new(vec![id_field, pq_field])));
            }
            Some(_) => {}
        }
        let next_total = total_rows
            .checked_add(batch.num_rows())
            .ok_or_else(|| Error::index("PQ partition row count overflow".to_string()))?;
        let src_values = pq_fsl
            .values()
            .as_primitive_opt::<UInt8Type>()
            .ok_or_else(|| Error::index("PQ codes must be UInt8".to_string()))?;
        if buffered {
            // Peak RAM of the 1-pass in-memory transpose holds both `buf_codes`
            // and `transposed` (`2 * width`), plus `buf_row_ids` (`8`) and
            // optional `buf_valids` (`1`). Reserve exact bounded capacities so
            // geometric Vec doubling cannot exceed `stripe_budget_bytes`.
            let row_footprint = width.saturating_mul(2).saturating_add(9).max(1);
            let max_buffered_rows = stripe_budget_bytes / row_footprint;
            if next_total <= max_buffered_rows {
                let next_valid_bytes = arrow_buffer::bit_util::ceil(next_total, 8);
                let max_valid_bytes = arrow_buffer::bit_util::ceil(max_buffered_rows, 8);
                let next_code_bytes = next_total.saturating_mul(width);
                let max_code_bytes = max_buffered_rows.saturating_mul(width);

                // Compute prospective capacities and acquire the broker lease
                // BEFORE allocating/growing any Vec so contention rejects
                // before memory is committed.
                let next_row_id_cap = if next_total > buf_row_ids.capacity() {
                    buf_row_ids
                        .capacity()
                        .saturating_mul(2)
                        .max(next_total)
                        .min(max_buffered_rows)
                } else {
                    buf_row_ids.capacity()
                };
                let next_code_cap = if next_code_bytes > buf_codes.capacity() {
                    buf_codes
                        .capacity()
                        .saturating_mul(2)
                        .max(next_code_bytes)
                        .min(max_code_bytes)
                } else {
                    buf_codes.capacity()
                };
                let next_valid_cap = if has_row_id_nulls {
                    match buf_valids.as_ref() {
                        Some(valids) if next_valid_bytes > valids.capacity() => valids
                            .capacity()
                            .saturating_mul(2)
                            .max(next_valid_bytes)
                            .min(max_valid_bytes),
                        Some(valids) => valids.capacity(),
                        None => next_valid_bytes.min(max_valid_bytes),
                    }
                } else {
                    buf_valids.as_ref().map_or(0, Vec::capacity)
                };
                let prospective_peak_bytes = next_row_id_cap
                    .saturating_mul(size_of::<u64>())
                    .saturating_add(next_code_cap)
                    .saturating_add(next_valid_cap)
                    .saturating_add(next_code_bytes);
                let lease_ok = prospective_peak_bytes <= stripe_budget_bytes
                    && stripe_lease
                        .as_mut()
                        .is_none_or(|lease| lease.try_resize(prospective_peak_bytes).is_ok());
                if lease_ok {
                    if has_row_id_nulls && buf_valids.is_none() {
                        let mut valids = Vec::new();
                        valids.reserve_exact(next_valid_cap);
                        valids.resize(arrow_buffer::bit_util::ceil(buf_row_ids.len(), 8), 0);
                        for idx in 0..buf_row_ids.len() {
                            arrow_buffer::bit_util::set_bit(&mut valids, idx);
                        }
                        buf_valids = Some(valids);
                    }
                    if next_row_id_cap > buf_row_ids.capacity() {
                        buf_row_ids.reserve_exact(next_row_id_cap - buf_row_ids.len());
                    }
                    if next_code_cap > buf_codes.capacity() {
                        buf_codes.reserve_exact(next_code_cap - buf_codes.len());
                    }
                    if let Some(valids) = buf_valids.as_mut()
                        && next_valid_cap > valids.capacity()
                    {
                        valids.reserve_exact(next_valid_cap - valids.len());
                    }
                    let actual_peak_bytes = buf_row_ids
                        .capacity()
                        .saturating_mul(size_of::<u64>())
                        .saturating_add(buf_codes.capacity())
                        .saturating_add(buf_valids.as_ref().map_or(0, Vec::capacity))
                        .saturating_add(next_code_bytes);
                    record_peak(actual_peak_bytes);
                    buf_row_ids.extend_from_slice(id_col.values());
                    if let Some(valids) = buf_valids.as_mut() {
                        valids.resize(next_valid_bytes, 0);
                        if id_col.null_count() > 0 {
                            for r in 0..batch.num_rows() {
                                if id_col.is_valid(r) {
                                    arrow_buffer::bit_util::set_bit(valids, total_rows + r);
                                }
                            }
                        } else {
                            for r in 0..batch.num_rows() {
                                arrow_buffer::bit_util::set_bit(valids, total_rows + r);
                            }
                        }
                    }
                    buf_codes.extend_from_slice(src_values.values());
                } else {
                    let mut hasher = blake3::Hasher::new();
                    update_pq_replay_digest(
                        &mut hasher,
                        &buf_row_ids,
                        |r| {
                            buf_valids
                                .as_ref()
                                .is_none_or(|v| arrow_buffer::bit_util::get_bit(v, r))
                        },
                        &buf_codes,
                        width,
                    );
                    pass0_hasher = Some(hasher);
                    buffered = false;
                    buf_row_ids = Vec::new();
                    buf_valids = None;
                    buf_codes = Vec::new();
                    if let Some(lease) = stripe_lease.as_mut() {
                        lease.free();
                    }
                }
            } else {
                let mut hasher = blake3::Hasher::new();
                update_pq_replay_digest(
                    &mut hasher,
                    &buf_row_ids,
                    |r| {
                        buf_valids
                            .as_ref()
                            .is_none_or(|v| arrow_buffer::bit_util::get_bit(v, r))
                    },
                    &buf_codes,
                    width,
                );
                pass0_hasher = Some(hasher);
                buffered = false;
                buf_row_ids = Vec::new();
                buf_valids = None;
                buf_codes = Vec::new();
                if let Some(lease) = stripe_lease.as_mut() {
                    lease.free();
                }
            }
        }
        if let Some(hasher) = pass0_hasher.as_mut() {
            let batch_has_nulls = id_col.null_count() > 0;
            update_pq_replay_digest(
                hasher,
                id_col.values(),
                |r| !batch_has_nulls || id_col.is_valid(r),
                src_values.values(),
                width,
            );
        }
        total_rows = next_total;
    }
    drop(pass0);

    if total_rows == 0 {
        if let Some(lease) = stripe_lease.as_mut() {
            lease.free();
        }
        return Ok((0, total_loss));
    }
    let width = code_width.ok_or_else(|| Error::internal("Missing PQ code width"))?;
    let base_schema = out_schema.ok_or_else(|| Error::internal("Missing PQ output schema"))?;
    let out_schema = if has_row_id_nulls && !base_schema.field(0).is_nullable() {
        Arc::new(ArrowSchema::new(vec![
            base_schema.field(0).clone().with_nullable(true),
            base_schema.field(1).clone(),
        ]))
    } else {
        base_schema
    };

    let write_batch_rows = write_batch_rows.max(1);

    // Single-pass in-RAM fast path: entire partition fit inside `stripe_budget_bytes`,
    // so transpose directly in memory with `0 B` temp disk and `0` extra source scans!
    if buffered {
        record_peak(
            buf_row_ids
                .capacity()
                .saturating_mul(size_of::<u64>())
                .saturating_add(buf_codes.capacity())
                .saturating_add(buf_valids.as_ref().map_or(0, Vec::capacity))
                .saturating_add(total_rows.saturating_mul(width)),
        );
        // Move `stripe_lease` into the CPU transpose task so cancelling this
        // future cannot drop the reservation while the task still owns buffers.
        let transpose_lease = stripe_lease.take();
        let inline_transpose = super::bounded_vector_scan_batch_bytes().is_some();
        let (all_ids, all_codes, transpose_lease) =
            super::run_cpu_bounded(inline_transpose, move || {
                let src = UInt8Array::from(buf_codes);
                let transposed =
                    lance_index::vector::pq::storage::transpose(&src, total_rows, width);
                drop(src);
                let len = buf_row_ids.len();
                let nulls = buf_valids.map(|bytes| {
                    arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::new(
                        arrow_buffer::Buffer::from_vec(bytes),
                        0,
                        len,
                    ))
                });
                let ids_arr: arrow_array::ArrayRef =
                    Arc::new(UInt64Array::new(buf_row_ids.into(), nulls));
                let code_fsl = FixedSizeListArray::try_new_from_values(transposed, width as i32)?;
                Ok::<_, Error>((
                    ids_arr,
                    Arc::new(code_fsl) as arrow_array::ArrayRef,
                    transpose_lease,
                ))
            })
            .await?;
        let mut local_off = 0usize;
        while local_off < total_rows {
            let take = (total_rows - local_off).min(write_batch_rows);
            let is_final_slice = local_off + take == total_rows;
            let out_batch = RecordBatch::try_new(
                Arc::clone(&out_schema),
                vec![
                    all_ids.slice(local_off, take),
                    all_codes.slice(local_off, take),
                ],
            )?;
            if colocate_partition_pages && is_final_slice {
                writer.prepare_for_flush();
            }
            writer.write_batch(&out_batch).await?;
            local_off += take;
        }
        drop(all_ids);
        drop(all_codes);
        drop(transpose_lease);
        return Ok((total_rows, total_loss));
    }

    let expected_replay_digest = pass0_hasher
        .ok_or_else(|| Error::internal("Missing PQ zero-spill pass-0 replay digest"))?
        .finalize();

    let bytes_per_out_row = width.saturating_add(9).max(1);
    let mut out_start = 0usize;
    while out_start < total_rows {
        // Leave headroom for the replay stream's bounded read chunks when a
        // shared `MemoryPoolBroker` is active, and strictly lease the stripe
        // buffers before allocating.
        let avail_budget = broker
            .and_then(|b| b.available_budget_hint())
            .map(|avail| stripe_budget_bytes.min((avail / 2).max(bytes_per_out_row)))
            .unwrap_or(stripe_budget_bytes);
        let remaining_rows = total_rows - out_start;
        let mut win_len = (avail_budget.max(bytes_per_out_row) / bytes_per_out_row)
            .max(1)
            .min(remaining_rows);
        if let Some(lease) = stripe_lease.as_mut() {
            loop {
                let valid_bytes = if has_row_id_nulls {
                    arrow_buffer::bit_util::ceil(win_len, 8)
                } else {
                    0
                };
                let win_bytes = win_len
                    .saturating_mul(width.saturating_add(size_of::<u64>()))
                    .saturating_add(valid_bytes)
                    .max(1);
                match lease.try_resize(win_bytes) {
                    Ok(()) => break,
                    Err(err) => {
                        if win_len > 1 {
                            win_len = (win_len / 2).max(1);
                            continue;
                        }
                        return Err(err);
                    }
                }
            }
        }
        let out_end = out_start + win_len;
        let flat_start = out_start
            .checked_mul(width)
            .ok_or_else(|| Error::index("PQ flat byte offset overflow".to_string()))?;
        let flat_end = out_end
            .checked_mul(width)
            .ok_or_else(|| Error::index("PQ flat byte offset overflow".to_string()))?;
        let sub_min = flat_start / total_rows;
        let sub_max = (flat_end - 1) / total_rows;

        let mut win_codes = vec![0u8; win_len * width];
        let mut win_row_ids = vec![0u64; win_len];
        let mut win_valids =
            has_row_id_nulls.then(|| vec![0u8; arrow_buffer::bit_util::ceil(win_len, 8)]);
        record_peak(
            win_codes
                .capacity()
                .saturating_add(win_row_ids.capacity().saturating_mul(size_of::<u64>()))
                .saturating_add(win_valids.as_ref().map_or(0, Vec::capacity)),
        );

        let mut stream = open_stream().await?;
        let mut stripe_hasher = blake3::Hasher::new();
        let mut global_row = 0usize;
        while let Some(raw_batch) = stream.try_next().await? {
            let (prepared, _) = prepare_shuffled_stream_batch(config, remapper, raw_batch)?;
            let Some(batch) = prepared else {
                continue;
            };
            let batch_rows = batch.num_rows();
            let id_col = batch
                .column_by_name(config.identity_field.name())
                .ok_or_else(|| Error::internal("Missing identity column in PQ stripe pass"))?
                .as_primitive::<UInt64Type>();
            let pq_fsl = batch
                .column_by_name(PQ_CODE_COLUMN)
                .ok_or_else(|| Error::internal("Missing PQ code column in PQ stripe pass"))?
                .as_fixed_size_list();
            let src_values = pq_fsl
                .values()
                .as_primitive_opt::<UInt8Type>()
                .ok_or_else(|| Error::index("PQ codes must be UInt8".to_string()))?;
            let src = src_values.values();
            let batch_has_nulls = id_col.null_count() > 0;
            update_pq_replay_digest(
                &mut stripe_hasher,
                id_col.values(),
                |r| !batch_has_nulls || id_col.is_valid(r),
                src,
                width,
            );

            // 1. Copy row IDs overlapping [out_start..out_end).
            let batch_end = global_row + batch_rows;
            let id_lo = global_row.max(out_start);
            let id_hi = batch_end.min(out_end);
            if id_lo < id_hi {
                let src_start = id_lo - global_row;
                let dst_start = id_lo - out_start;
                let count = id_hi - id_lo;
                win_row_ids[dst_start..dst_start + count]
                    .copy_from_slice(&id_col.values()[src_start..src_start + count]);
                if let Some(valids) = win_valids.as_mut() {
                    if batch_has_nulls {
                        for k in 0..count {
                            if id_col.is_valid(src_start + k) {
                                arrow_buffer::bit_util::set_bit(valids, dst_start + k);
                            }
                        }
                    } else {
                        for k in 0..count {
                            arrow_buffer::bit_util::set_bit(valids, dst_start + k);
                        }
                    }
                }
            }

            // 2. Scatter transposed subvector bytes overlapping [flat_start..flat_end).
            for sub in sub_min..=sub_max {
                let sub_base = sub * total_rows;
                let r_lo = flat_start.saturating_sub(sub_base).max(global_row);
                let r_hi = flat_end.saturating_sub(sub_base).min(batch_end);
                if r_lo < r_hi {
                    let dst_offset = sub_base + r_lo - flat_start;
                    for (k, r) in (r_lo..r_hi).enumerate() {
                        let local_r = r - global_row;
                        win_codes[dst_offset + k] = src[local_r * width + sub];
                    }
                }
            }
            global_row = batch_end;
        }
        if global_row != total_rows {
            return Err(Error::internal(format!(
                "PQ zero-spill stripe replay row count changed: expected {total_rows}, got {global_row}"
            )));
        }
        if stripe_hasher.finalize() != expected_replay_digest {
            return Err(Error::internal(
                "PQ zero-spill stripe replay order or content changed across passes",
            ));
        }

        // Write this output window to `writer` via zero-copy Arrow slices.
        let (all_ids, all_codes) = pq_window_to_arrays(win_row_ids, win_valids, win_codes, width)?;
        let mut local_off = 0usize;
        while local_off < win_len {
            let take = (win_len - local_off).min(write_batch_rows);
            let is_final_slice = out_end == total_rows && local_off + take == win_len;
            let out_batch = RecordBatch::try_new(
                Arc::clone(&out_schema),
                vec![
                    all_ids.slice(local_off, take),
                    all_codes.slice(local_off, take),
                ],
            )?;
            if colocate_partition_pages && is_final_slice {
                writer.prepare_for_flush();
            }
            writer.write_batch(&out_batch).await?;
            local_off += take;
        }
        drop(all_ids);
        drop(all_codes);
        if let Some(lease) = stripe_lease.as_mut() {
            lease.free();
        }
        out_start = out_end;
    }

    Ok((total_rows, total_loss))
}

struct PqZeroSpillParams {
    zero_spill_stripe_budget: usize,
    write_batch_rows: usize,
}

fn pq_zero_spill_params<Q: Quantization>(config: &FreshFlatStreamConfig<Q>) -> PqZeroSpillParams {
    let chunk_target_bytes = merge_chunk_target_bytes(config.memory_budget_bytes);
    let spill_chunk_bytes = pq_spill_chunk_bytes(config.memory_budget_bytes);
    let estimated_row_bytes = estimate_schema_row_bytes(&config.storage_schema);
    let write_batch_rows = byte_bounded_batch_rows(
        estimated_row_bytes,
        chunk_target_bytes,
        DEFAULT_MERGE_READ_BATCH_ROWS,
        1,
    ) as usize;
    // Zero-spill PQ transposition uses RAM only (`0 B` temp disk), so size its
    // in-memory window from `memory_budget_bytes / 2` rather than the small
    // spill-chunk size.
    let zero_spill_stripe_budget = (config.memory_budget_bytes / 2).max(spill_chunk_bytes);
    PqZeroSpillParams {
        zero_spill_stripe_budget,
        write_batch_rows,
    }
}

/// Single source of truth deciding whether a transposed PQ partition write
/// should route proactively to [`write_pq_zero_spill_stripes`] instead of
/// spilling through [`SpillPqPartitionTransposer`].
///
/// `extra_spill_rows` accounts for additional transposed PQ input rows that
/// would also be spilled by `SpillPqPartitionUntransposer` on oversized merges.
fn should_use_pq_zero_spill_stripes<Q: Quantization>(
    config: &FreshFlatStreamConfig<Q>,
    estimated_rows: Option<usize>,
    extra_spill_rows: usize,
    params: &PqZeroSpillParams,
) -> bool {
    if Q::quantization_type() != QuantizationType::Product || !config.transpose_codes {
        return false;
    }
    if estimated_rows == Some(0) {
        return false;
    }
    let spill_chunk_bytes = pq_spill_chunk_bytes(config.memory_budget_bytes);
    let pq_width = pq_width_from_quantizer(&config.quantizer);
    let est_spill_bytes = estimated_rows.zip(pq_width).map(|(rows, width)| {
        (rows.saturating_add(extra_spill_rows) as u64).saturating_mul((width + 9) as u64)
    });
    // Route partitions that fit cleanly inside the 1-pass in-RAM zero-spill
    // transpose window (`buf_codes` + `transposed` + ids) directly to
    // `write_pq_zero_spill_stripes` so ordinary partitions avoid spilling
    // temporary PQ code files to disk.
    let fits_in_memory_stripe = estimated_rows.zip(pq_width).is_some_and(|(rows, width)| {
        let in_ram_bytes = (rows as u64).saturating_mul((width * 2 + 9) as u64);
        in_ram_bytes <= params.zero_spill_stripe_budget as u64
    });
    let exceeds_spill_scope = if let Some(scope) = &config.spill_scope {
        if let Some(bytes) = est_spill_bytes {
            bytes > scope.remaining_bytes()
        } else {
            scope.remaining_bytes() < spill_chunk_bytes as u64
        }
    } else {
        false
    };
    fits_in_memory_stripe || exceeds_spill_scope
}

/// Build a streaming partition writer from any replayable stream factory for a
/// `FlatIndex` partition (fresh or merged), sharing [`FlatPartitionStreamSink`]
/// and the unified PQ zero-spill admission/fallback policy.
pub(super) fn make_flat_stream_writer_from_factory<Q: Quantization + 'static>(
    open_stream: PartitionBatchStreamFactory,
    estimated_rows: Option<usize>,
    config: FreshFlatStreamConfig<Q>,
    broker: Option<Arc<MemoryPoolBroker>>,
) -> StreamPartitionWriterFn {
    Box::new(
        move |mut storage_writer, colocate_partition_pages, writer_options| {
            Box::pin(async move {
                let remapper = config
                    .frag_reuse_index
                    .as_ref()
                    .map(|index| CompactFragReuseIndexHandle(index.clone()));
                let pq_params = pq_zero_spill_params(&config);

                if should_use_pq_zero_spill_stripes(&config, estimated_rows, 0, &pq_params) {
                    let writer = storage_writer.as_mut().ok_or_else(|| {
                        Error::internal("PQ storage writer missing before streaming write")
                    })?;
                    let (written_rows, stripe_loss) = Box::pin(write_pq_zero_spill_stripes(
                        open_stream,
                        writer,
                        colocate_partition_pages,
                        &config,
                        remapper.as_ref(),
                        pq_params.zero_spill_stripe_budget,
                        pq_params.write_batch_rows,
                        broker.as_ref(),
                    ))
                    .await?;
                    return Ok((storage_writer, written_rows, stripe_loss));
                }

                // Keep both the stream and `FlatPartitionStreamSink` strictly
                // scoped inside `attempt` so any mid-ingestion `DiskCapExceeded`
                // drops active read/spill resources before zero-spill stripe
                // replay opens.
                let attempt: Result<(usize, f64)> = async {
                    let mut stream = open_stream().await?;
                    let mut sink = FlatPartitionStreamSink::new(
                        &config,
                        colocate_partition_pages,
                        broker.as_ref(),
                    )?;
                    let mut pass_loss = 0.0f64;
                    while let Some(raw_batch) = stream.try_next().await? {
                        let (prepared, batch_loss) =
                            prepare_shuffled_stream_batch(&config, remapper.as_ref(), raw_batch)?;
                        pass_loss += batch_loss;
                        if let Some(batch) = prepared {
                            sink.push(&mut storage_writer, &writer_options, batch)
                                .await?;
                        }
                    }
                    drop(stream);
                    let written_rows = sink.finish(&mut storage_writer).await?;
                    Ok((written_rows, pass_loss))
                }
                .await;

                match attempt {
                    Ok((written_rows, pass_loss)) => Ok((storage_writer, written_rows, pass_loss)),
                    Err(Error::DiskCapExceeded { cap_bytes, .. })
                        if Q::quantization_type() == QuantizationType::Product
                            && config.transpose_codes =>
                    {
                        if let Some(scope) = &config.spill_scope {
                            scope.record_disk_cap(cap_bytes);
                        }
                        let writer = storage_writer.as_mut().ok_or_else(|| {
                            Error::internal("PQ storage writer missing before streaming fallback")
                        })?;
                        let (written_rows, stripe_loss) = Box::pin(write_pq_zero_spill_stripes(
                            open_stream,
                            writer,
                            colocate_partition_pages,
                            &config,
                            remapper.as_ref(),
                            pq_params.zero_spill_stripe_budget,
                            pq_params.write_batch_rows,
                            broker.as_ref(),
                        ))
                        .await?;
                        Ok((storage_writer, written_rows, stripe_loss))
                    }
                    Err(err) => Err(err),
                }
            })
        },
    )
}

pub(super) fn make_fresh_flat_stream_writer_with_broker<Q: Quantization + 'static>(
    reader: Arc<dyn ShuffleReader>,
    partition_id: usize,
    config: FreshFlatStreamConfig<Q>,
    broker: Option<Arc<MemoryPoolBroker>>,
) -> StreamPartitionWriterFn {
    let estimated_rows = reader.partition_size(partition_id).ok();
    let broker_for_stream = broker.clone();
    let open_stream: PartitionBatchStreamFactory = Arc::new(move || {
        let reader = Arc::clone(&reader);
        let broker = broker_for_stream.clone();
        Box::pin(async move {
            let expected_rows = match estimated_rows {
                Some(rows) => rows,
                None => reader.partition_size(partition_id)?,
            };
            open_validated_shuffle_partition_stream(
                reader.as_ref(),
                partition_id,
                expected_rows,
                broker,
            )
            .await
        })
    });
    make_flat_stream_writer_from_factory(open_stream, estimated_rows, config, broker)
}

/// Normalize one shuffled stream batch for either fresh or incremental
/// streaming partition writes: accumulate `LOSS_METADATA_KEY`, drop
/// `PART_ID_COLUMN`, quantize raw vector columns when pre-quantized codes are
/// absent, apply optional `frag_reuse_index` remapping, and rename `_rowid` to
/// `config.identity_field`.
fn prepare_shuffled_stream_batch<Q: Quantization>(
    config: &FreshFlatStreamConfig<Q>,
    remapper: Option<&CompactFragReuseIndexHandle>,
    batch: RecordBatch,
) -> Result<(Option<RecordBatch>, f64)> {
    let batch_loss = batch
        .metadata()
        .get(LOSS_METADATA_KEY)
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    let mut batch = batch.drop_column(PART_ID_COLUMN)?;
    if batch.num_rows() == 0 {
        return Ok((None, batch_loss));
    }
    let code_column = config.quantizer.column();
    if batch.column_by_name(code_column).is_none() {
        let vectors = batch.column_by_name(&config.column).ok_or_else(|| {
            Error::index(format!(
                "Vector column {} not found in batch",
                config.column
            ))
        })?;
        let codes = config.quantizer.quantize(vectors)?;
        batch = batch.drop_column(&config.column)?.try_with_column(
            arrow_schema::Field::new(code_column, codes.data_type().clone(), true),
            codes,
        )?;
    }
    if let Some(remapper) = remapper {
        let row_id_idx = batch.schema().index_of(ROW_ID)?;
        batch = remapper.remap_row_ids_record_batch(batch, row_id_idx)?;
    }
    let batch = rename_identity_column(batch, &config.identity_field)?;
    if batch.num_rows() == 0 {
        return Ok((None, batch_loss));
    }
    Ok((Some(batch), batch_loss))
}

/// Apply source storage remapping (`V1Translate` / source `frag_reuse_index`),
/// drop `PART_ID_COLUMN`, apply `old_data_filter`, and exclude `reassign_ids`
/// (dropping null `_rowid` slots consistently across all existing-source paths).
async fn filter_existing_row_major_batch<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
    old_data_filter: Option<&OldIndexDataFilter>,
    reassign_ids: &RoaringTreemap,
    chunk: RecordBatch,
) -> Result<RecordBatch> {
    if chunk.num_rows() == 0 {
        return Ok(chunk);
    }
    // 1. Source storage remapping FIRST (including `V1Translate`).
    let chunk = storage.remap_row_major_batch(chunk).await?;
    let mut chunk = chunk.drop_column(PART_ID_COLUMN)?;
    if chunk.num_rows() == 0 {
        return Ok(chunk);
    }

    // 2. Apply `old_data_filter` (coverage) and `!reassign_ids` (split/join).
    if let Some(filter) = old_data_filter {
        let row_ids = chunk
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::invalid_input(format!("old partition is missing {ROW_ID}")))?
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| Error::invalid_input(format!("old partition {ROW_ID} is not UInt64")))?;
        let keep = filter.filter_row_ids(row_ids);
        if keep.true_count() < chunk.num_rows() {
            chunk = arrow::compute::filter_record_batch(&chunk, &keep)?;
        }
    }
    if !reassign_ids.is_empty() && chunk.num_rows() > 0 {
        let row_ids = chunk
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::invalid_input(format!("old partition is missing {ROW_ID}")))?
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| Error::invalid_input(format!("old partition {ROW_ID} is not UInt64")))?;
        let has_nulls = row_ids.null_count() > 0;
        let keep = BooleanArray::from_iter((0..row_ids.len()).map(|i| {
            if has_nulls && row_ids.is_null(i) {
                Some(false)
            } else {
                Some(!reassign_ids.contains(row_ids.value(i)))
            }
        }));
        if keep.true_count() < chunk.num_rows() {
            chunk = arrow::compute::filter_record_batch(&chunk, &keep)?;
        }
    }
    Ok(chunk)
}

/// Normalize one existing-source row-major chunk during streaming incremental
/// merge in exact parity with `take_partition_batches` + `StorageBuilder`.
async fn normalize_existing_merge_chunk<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
    old_data_filter: Option<&OldIndexDataFilter>,
    reassign_ids: &RoaringTreemap,
    build_remapper: Option<&CompactFragReuseIndexHandle>,
    identity_field: &Field,
    chunk: RecordBatch,
) -> Result<RecordBatch> {
    let mut chunk =
        filter_existing_row_major_batch(storage, old_data_filter, reassign_ids, chunk).await?;
    if chunk.num_rows() == 0 {
        return rename_identity_column(chunk, identity_field);
    }

    // 3. Apply build-time `frag_reuse_index` and rename identity column.
    if let Some(remapper) = build_remapper {
        let row_id_idx = chunk.schema().index_of(ROW_ID)?;
        chunk = remapper.remap_row_ids_record_batch(chunk, row_id_idx)?;
    }
    rename_identity_column(chunk, identity_field)
}

/// Shared pool-bounded direct streaming flat-partition sink used by both
/// fresh builds (`make_fresh_flat_stream_writer_with_broker`) and incremental
/// merges (`make_merge_flat_stream_writer`).
///
/// When `colocate_partition_pages` is enabled, flushes any previously retained
/// slice and frees its pool lease *before* reserving via `try_grow` (shrinking
/// down to 1 row on `Err` and failing closed if even 1 row cannot fit) and
/// compacting/retaining the next slice.
struct DirectFlatPartitionSink {
    rq_dims: Option<(usize, u8)>,
    chunk_target_bytes: usize,
    colocate_partition_pages: bool,
    pending_slice: Option<RecordBatch>,
    pending_lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
    written_rows: usize,
    storage_schema: Arc<ArrowSchema>,
    identity_field: Field,
    store: Storage,
    storage_path: Path,
    format_version: ConcreteFileVersion,
}

impl DirectFlatPartitionSink {
    async fn push(
        &mut self,
        storage_writer: &mut Option<FileWriter>,
        writer_options: &FileWriterOptions,
        mut batch: RecordBatch,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if let Some((rotated_dim, num_bits)) = self.rq_dims {
            batch =
                normalize_rq_batch_to_schema(batch, &self.storage_schema, rotated_dim, num_bits)?;
        }
        if storage_writer.is_none() {
            check_identity_column(batch.schema_ref(), &self.identity_field)?;
            let schema: Schema = batch.schema_ref().as_ref().try_into()?;
            *storage_writer = Some(file_versions::create_writer(
                self.format_version,
                self.store.create(&self.storage_path).await?,
                schema,
                writer_options.clone(),
            )?);
        }
        let writer = storage_writer
            .as_mut()
            .expect("storage writer must be initialized before write");
        let batch_row_bytes = estimate_schema_row_bytes(batch.schema_ref());
        let step = byte_bounded_batch_rows(
            batch_row_bytes,
            self.chunk_target_bytes,
            DEFAULT_MERGE_READ_BATCH_ROWS,
            1,
        ) as usize;
        let total_rows = batch.num_rows();
        let mut offset = 0usize;
        while offset < total_rows {
            let mut take = step.min(total_rows - offset);
            if self.colocate_partition_pages {
                // Flush any previously retained slice and release its lease
                // FIRST — we already have `>= 1` incoming row in `batch` to
                // become the new tail slice, so `finish()` will still observe
                // a non-empty final batch for `prepare_for_flush()`.
                if let Some(prev) = self.pending_slice.take() {
                    let prev_rows = prev.num_rows();
                    writer.write_batch(&prev).await?;
                    drop(prev);
                    if let Some(lease) = self.pending_lease.as_mut() {
                        lease.free();
                    }
                    self.written_rows = self
                        .written_rows
                        .checked_add(prev_rows)
                        .ok_or_else(|| Error::index("partition row count overflow".to_string()))?;
                }

                // Reserve the retained/compacted slice strictly via `try_grow`
                // BEFORE allocating any deep copy or retaining the slice.
                let (slice, needs_compact) = if let Some(lease) = self.pending_lease.as_mut() {
                    loop {
                        let candidate = if offset == 0 && take == total_rows {
                            batch.clone()
                        } else {
                            batch.slice(offset, take)
                        };
                        let compact = candidate.get_array_memory_size()
                            > take
                                .saturating_mul(batch_row_bytes)
                                .saturating_mul(2)
                                .max(4096);
                        let need_bytes = if compact {
                            take.saturating_mul(batch_row_bytes).max(1)
                        } else {
                            candidate.get_array_memory_size()
                        };
                        match lease.try_resize(need_bytes) {
                            Ok(()) => break (candidate, compact),
                            Err(err) => {
                                if take > 1 {
                                    take = (take / 2).max(1);
                                    continue;
                                }
                                return Err(err);
                            }
                        }
                    }
                } else {
                    let candidate = if offset == 0 && take == total_rows {
                        batch.clone()
                    } else {
                        batch.slice(offset, take)
                    };
                    let compact = candidate.get_array_memory_size()
                        > take
                            .saturating_mul(batch_row_bytes)
                            .saturating_mul(2)
                            .max(4096);
                    (candidate, compact)
                };

                let compact_slice = if needs_compact {
                    lance_arrow::deepcopy::deep_copy_batch_sliced(&slice)?
                } else {
                    slice
                };
                if let Some(lease) = self.pending_lease.as_mut() {
                    let actual = compact_slice.get_array_memory_size();
                    if lease.total_bytes() > actual {
                        lease.shrink(lease.total_bytes() - actual);
                    }
                }
                self.pending_slice = Some(compact_slice);
            } else {
                let slice = if offset == 0 && take == total_rows {
                    batch.clone()
                } else {
                    batch.slice(offset, take)
                };
                writer.write_batch(&slice).await?;
                self.written_rows = self
                    .written_rows
                    .checked_add(take)
                    .ok_or_else(|| Error::index("partition row count overflow".to_string()))?;
            }
            offset += take;
        }
        Ok(())
    }

    async fn finish(mut self, storage_writer: &mut Option<FileWriter>) -> Result<usize> {
        if let Some(last_slice) = self.pending_slice.take() {
            let writer = storage_writer
                .as_mut()
                .expect("storage writer must be initialized before final write");
            if self.colocate_partition_pages {
                writer.prepare_for_flush();
            }
            let last_rows = last_slice.num_rows();
            writer.write_batch(&last_slice).await?;
            drop(last_slice);
            if let Some(lease) = self.pending_lease.as_mut() {
                lease.free();
            }
            self.written_rows = self
                .written_rows
                .checked_add(last_rows)
                .ok_or_else(|| Error::index("partition row count overflow".to_string()))?;
        }
        Ok(self.written_rows)
    }
}

enum FlatPartitionStreamSink {
    RqPacked(StreamingRqPartitionWriter),
    PqTransposed(Box<SpillPqPartitionTransposer>),
    Direct(Box<DirectFlatPartitionSink>),
}

impl FlatPartitionStreamSink {
    fn new<Q: Quantization>(
        config: &FreshFlatStreamConfig<Q>,
        colocate_partition_pages: bool,
        broker: Option<&Arc<MemoryPoolBroker>>,
    ) -> Result<Self> {
        let quantization_type = Q::quantization_type();
        let chunk_target_bytes = merge_chunk_target_bytes(config.memory_budget_bytes);
        let spill_chunk_bytes = pq_spill_chunk_bytes(config.memory_budget_bytes);
        let estimated_row_bytes = estimate_schema_row_bytes(&config.storage_schema);

        match (quantization_type, config.transpose_codes) {
            (QuantizationType::Rabit, true) => {
                let (rotated_dim, num_bits) = rq_dimensions_from_quantizer(&config.quantizer)?;
                let chunk_rows = byte_bounded_batch_rows(
                    estimated_row_bytes,
                    chunk_target_bytes,
                    DEFAULT_MERGE_READ_BATCH_ROWS,
                    RQ_PACK_BLOCK_ROWS,
                ) as usize;
                let mut rq_writer = StreamingRqPartitionWriter::new(
                    Arc::clone(&config.storage_schema),
                    rotated_dim,
                    num_bits,
                    chunk_rows,
                )
                .with_colocate_partition_pages(colocate_partition_pages);
                if let Some(broker) = broker {
                    rq_writer = rq_writer.with_memory_broker(Arc::clone(broker));
                }
                Ok(Self::RqPacked(rq_writer))
            }
            (QuantizationType::Product, true) => {
                let write_batch_rows = byte_bounded_batch_rows(
                    estimated_row_bytes,
                    chunk_target_bytes,
                    DEFAULT_MERGE_READ_BATCH_ROWS,
                    1,
                ) as usize;
                let effective_spill_store = config
                    .spill_scope
                    .as_ref()
                    .map(|scope| scope.store().clone())
                    .or_else(|| config.spill_store.clone());
                let mut transposer = match effective_spill_store {
                    Some(spill_store) => SpillPqPartitionTransposer::try_new_with_spill_store(
                        spill_chunk_bytes,
                        write_batch_rows,
                        spill_store,
                    )?,
                    None => {
                        SpillPqPartitionTransposer::try_new(spill_chunk_bytes, write_batch_rows)?
                    }
                }
                .with_colocate_partition_pages(colocate_partition_pages);
                if let Some(broker) = broker {
                    transposer = transposer.with_memory_broker(Arc::clone(broker));
                }
                Ok(Self::PqTransposed(Box::new(transposer)))
            }
            _ => {
                let rq_dims = if quantization_type == QuantizationType::Rabit {
                    Some(rq_dimensions_from_quantizer(&config.quantizer)?)
                } else {
                    None
                };
                Ok(Self::Direct(Box::new(DirectFlatPartitionSink {
                    rq_dims,
                    chunk_target_bytes,
                    colocate_partition_pages,
                    pending_slice: None,
                    pending_lease: broker.map(|b| b.empty_lease()),
                    written_rows: 0,
                    storage_schema: Arc::clone(&config.storage_schema),
                    identity_field: config.identity_field.clone(),
                    store: config.store.clone(),
                    storage_path: config.storage_path.clone(),
                    format_version: config.format_version,
                })))
            }
        }
    }

    async fn push(
        &mut self,
        storage_writer: &mut Option<FileWriter>,
        writer_options: &FileWriterOptions,
        batch: RecordBatch,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        match self {
            Self::RqPacked(rq_writer) => {
                let writer = storage_writer.as_mut().ok_or_else(|| {
                    Error::internal("RQ storage writer missing before streaming write")
                })?;
                rq_writer.push_batch(writer, batch).await
            }
            Self::PqTransposed(transposer) => transposer.push_batch(&batch).await,
            Self::Direct(direct) => direct.push(storage_writer, writer_options, batch).await,
        }
    }

    async fn finish(self, storage_writer: &mut Option<FileWriter>) -> Result<usize> {
        match self {
            Self::RqPacked(rq_writer) => {
                let writer = storage_writer.as_mut().ok_or_else(|| {
                    Error::internal("RQ storage writer missing before streaming finish")
                })?;
                rq_writer.finish(writer).await
            }
            Self::PqTransposed(transposer) => {
                let writer = storage_writer.as_mut().ok_or_else(|| {
                    Error::internal("PQ storage writer missing before streaming finish")
                })?;
                transposer.finish(writer).await
            }
            Self::Direct(direct) => direct.finish(storage_writer).await,
        }
    }
}

/// Build an exclusive streaming partition writer for incremental merge of one
/// `FlatIndex` partition (combining all `existing_sources` for `old_partition`
/// plus newly shuffled rows for `partition_id`) under a shared
/// [`MemoryPoolBroker`].
#[allow(clippy::too_many_arguments)]
pub(super) fn make_merge_flat_stream_writer<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    partition_id: usize,
    old_partition: Option<usize>,
    existing_sources: Arc<Vec<ExistingIndex>>,
    reassign_ids: Arc<RoaringTreemap>,
    reader: Arc<dyn ShuffleReader>,
    config: FreshFlatStreamConfig<Q>,
    broker: Arc<MemoryPoolBroker>,
) -> StreamPartitionWriterFn {
    Box::new(
        move |mut storage_writer, colocate_partition_pages, writer_options| {
            Box::pin(async move {
                let quantization_type = Q::quantization_type();
                let build_remapper = config
                    .frag_reuse_index
                    .as_ref()
                    .map(|index| CompactFragReuseIndexHandle(index.clone()));
                let chunk_target_bytes = merge_chunk_target_bytes(config.memory_budget_bytes);
                let spill_chunk_bytes = pq_spill_chunk_bytes(config.memory_budget_bytes);
                let spill_store: Arc<dyn SpillStore> = match config
                    .spill_scope
                    .as_ref()
                    .map(|scope| scope.store().clone())
                    .or_else(|| config.spill_store.clone())
                {
                    Some(store) => store,
                    None => Arc::new(LocalSpillStore::new()?),
                };

                let expected_new_rows = reader.partition_size(partition_id)?;
                let mut expected_existing_rows = 0usize;
                let mut existing_transposed_pq_rows = 0usize;
                if let Some(old_part_id) = old_partition {
                    for source in existing_sources.iter() {
                        if old_part_id >= source.index.ivf_model().num_partitions() {
                            continue;
                        }
                        if let Some(ivf_index) =
                            source.index.as_any().downcast_ref::<IVFIndex<S, Q>>()
                        {
                            let storage = ivf_index.storage();
                            let rows = storage.ivf().row_range(old_part_id).len();
                            expected_existing_rows = expected_existing_rows.saturating_add(rows);
                            if quantization_type == QuantizationType::Product
                                && storage.metadata().is_transposed()
                            {
                                existing_transposed_pq_rows =
                                    existing_transposed_pq_rows.saturating_add(rows);
                            }
                        } else {
                            expected_existing_rows = expected_existing_rows
                                .saturating_add(source.index.partition_size(old_part_id));
                        }
                    }
                }
                let estimated_total_rows = expected_existing_rows.saturating_add(expected_new_rows);
                let pq_params = pq_zero_spill_params(&config);
                let make_merge_open_stream = || -> PartitionBatchStreamFactory {
                    let sources_cb = Arc::clone(&existing_sources);
                    let reassign_cb = Arc::clone(&reassign_ids);
                    let reader_cb = Arc::clone(&reader);
                    let broker_cb = Arc::clone(&broker);
                    Arc::new(move || {
                        let sources = Arc::clone(&sources_cb);
                        let reassign = Arc::clone(&reassign_cb);
                        let reader = Arc::clone(&reader_cb);
                        let broker = Arc::clone(&broker_cb);
                        Box::pin(async move {
                            let existing_stream = match old_partition {
                                Some(old_part_id) => {
                                    existing_sources_logical_stream::<S, Q>(
                                        sources,
                                        old_part_id,
                                        reassign,
                                        None,
                                        Some(Arc::clone(&broker)),
                                    )
                                    .await?
                                }
                                None => stream::empty().boxed(),
                            };
                            let new_stream: BatchStream = if expected_new_rows > 0
                                || reader.partition_size(partition_id)? > 0
                            {
                                open_validated_shuffle_partition_stream(
                                    reader.as_ref(),
                                    partition_id,
                                    expected_new_rows,
                                    Some(broker),
                                )
                                .await?
                            } else {
                                stream::empty().boxed()
                            };
                            Ok(existing_stream.chain(new_stream).boxed())
                        })
                    })
                };

                if should_use_pq_zero_spill_stripes(
                    &config,
                    Some(estimated_total_rows),
                    existing_transposed_pq_rows,
                    &pq_params,
                ) {
                    let writer = storage_writer.as_mut().ok_or_else(|| {
                        Error::internal("PQ storage writer missing before merge streaming write")
                    })?;
                    let (written_rows, loss) = Box::pin(write_pq_zero_spill_stripes(
                        make_merge_open_stream(),
                        writer,
                        colocate_partition_pages,
                        &config,
                        build_remapper.as_ref(),
                        pq_params.zero_spill_stripe_budget,
                        pq_params.write_batch_rows,
                        Some(&broker),
                    ))
                    .await?;
                    return Ok((storage_writer, written_rows, loss));
                }

                let attempt: Result<(usize, f64)> = async {
                    let mut sink = FlatPartitionStreamSink::new(
                        &config,
                        colocate_partition_pages,
                        Some(&broker),
                    )?;

                    let max_subrange_bytes = if broker
                        .finite_limit()
                        .is_some_and(|l| l < 2 * 1024 * 1024 * 1024)
                        || lance_core::memory::constrained_cgroup_limit_bytes(
                            lance_core::memory::cgroup_memory_limit_bytes(),
                        )
                        .is_some()
                    {
                        CONSTRAINED_REMAP_SUBRANGE_BYTES
                    } else {
                        UNCAPPED_REMAP_SUBRANGE_BYTES
                    };

                    // 1. Stream all existing segments for `old_partition`.
                    if let Some(old_part_id) = old_partition {
                        for source in existing_sources.iter() {
                            if old_part_id >= source.index.ivf_model().num_partitions() {
                                continue;
                            }
                            let ivf_index = source
                                .index
                                .as_any()
                                .downcast_ref::<IVFIndex<S, Q>>()
                                .ok_or_else(|| {
                                    Error::invalid_input("existing index is not IVF index")
                                })?;
                            let storage = ivf_index.storage();
                            let range = storage.ivf().row_range(old_part_id);
                            if range.is_empty() {
                                continue;
                            }
                            let old_data_filter = source.old_data_filter().await?;
                            let row_bytes = estimate_schema_row_bytes(&storage.schema());
                            let is_transposed_pq = quantization_type == QuantizationType::Product
                                && storage.metadata().is_transposed();
                            let is_packed_rq = if quantization_type == QuantizationType::Rabit {
                                let meta_json = serde_json::to_string(storage.metadata())?;
                                let rq_meta: RabitQuantizationMetadata =
                                    serde_json::from_str(&meta_json)?;
                                rq_meta.packed
                            } else {
                                false
                            };

                            if is_transposed_pq && !config.transpose_codes {
                                // Non-transposed output does not enter the transposed PQ
                                // `DiskCapExceeded` stripe fallback, so stream transposed PQ
                                // sources directly through the bounded logical reader with
                                // zero temp-disk spill.
                                let mut logical = existing_partition_logical_stream::<S, Q>(
                                    source.clone(),
                                    old_part_id,
                                    Arc::clone(&reassign_ids),
                                    None,
                                    Some(Arc::clone(&broker)),
                                )
                                .await?;
                                while let Some(chunk) = logical.try_next().await? {
                                    let (prepared, _) = prepare_shuffled_stream_batch(
                                        &config,
                                        build_remapper.as_ref(),
                                        chunk,
                                    )?;
                                    if let Some(batch) = prepared {
                                        sink.push(&mut storage_writer, &writer_options, batch)
                                            .await?;
                                    }
                                }
                            } else if is_transposed_pq {
                                let mut untransposer =
                                    SpillPqPartitionUntransposer::new_with_broker(
                                        Arc::clone(&spill_store),
                                        spill_chunk_bytes,
                                        Some(Arc::clone(&broker)),
                                    );
                                let mut sub_start = range.start;
                                while sub_start < range.end {
                                    let remaining = (range.end - sub_start) as u64;
                                    let (sub_rows, _sub_lease) = lease_read_chunk_rows(
                                        &broker,
                                        remaining,
                                        row_bytes,
                                        max_subrange_bytes,
                                    )?;
                                    let sub_end = sub_start
                                        .saturating_add(
                                            usize::try_from(sub_rows).unwrap_or(usize::MAX),
                                        )
                                        .min(range.end);
                                    let batch_rows = byte_bounded_batch_rows(
                                        row_bytes,
                                        chunk_target_bytes,
                                        DEFAULT_MERGE_READ_BATCH_ROWS,
                                        1,
                                    )
                                    .min(u32::try_from(sub_end - sub_start).unwrap_or(u32::MAX))
                                    .max(1);
                                    let mut stream = storage
                                        .read_range_stream(sub_start..sub_end, batch_rows, 1)
                                        .await?;
                                    while let Some(raw_batch) = stream.try_next().await? {
                                        untransposer.push_batch(&raw_batch).await?;
                                    }
                                    drop(stream);
                                    sub_start = sub_end;
                                }
                                untransposer.finish_pass1().await?;
                                // Pass `None` for `row_filter` so `normalize_existing_merge_chunk`
                                // always runs `storage.remap_row_major_batch` BEFORE coverage
                                // filtering (preserving `V1Translate` moved-row semantics).
                                while let Some((chunk, _chunk_lease)) =
                                    untransposer.next_block_leased(None).await?
                                {
                                    let normalized = normalize_existing_merge_chunk(
                                        storage,
                                        old_data_filter,
                                        &reassign_ids,
                                        build_remapper.as_ref(),
                                        &config.identity_field,
                                        chunk,
                                    )
                                    .await?;
                                    sink.push(&mut storage_writer, &writer_options, normalized)
                                        .await?;
                                }
                            } else if is_packed_rq {
                                let unpack_rows = byte_bounded_batch_rows(
                                    row_bytes,
                                    chunk_target_bytes,
                                    DEFAULT_MERGE_READ_BATCH_ROWS,
                                    RQ_PACK_BLOCK_ROWS,
                                ) as usize;
                                let mut unpacker = PackedRqStreamUnpacker::new(unpack_rows)
                                    .with_memory_broker(Arc::clone(&broker));
                                let mut sub_start = range.start;
                                while sub_start < range.end {
                                    let remaining = (range.end - sub_start) as u64;
                                    let (sub_rows, _sub_lease) = lease_read_chunk_rows(
                                        &broker,
                                        remaining,
                                        row_bytes,
                                        max_subrange_bytes,
                                    )?;
                                    let sub_end = sub_start
                                        .saturating_add(
                                            usize::try_from(sub_rows).unwrap_or(usize::MAX),
                                        )
                                        .min(range.end);
                                    let batch_rows = byte_bounded_batch_rows(
                                        row_bytes,
                                        chunk_target_bytes,
                                        DEFAULT_MERGE_READ_BATCH_ROWS,
                                        RQ_PACK_BLOCK_ROWS,
                                    )
                                    .min(u32::try_from(sub_end - sub_start).unwrap_or(u32::MAX))
                                    .max(1);
                                    let mut stream = storage
                                        .read_range_stream(sub_start..sub_end, batch_rows, 1)
                                        .await?;
                                    while let Some(raw_batch) = stream.try_next().await? {
                                        for unpacked_chunk in unpacker.push_batch(raw_batch)? {
                                            let normalized = normalize_existing_merge_chunk(
                                                storage,
                                                old_data_filter,
                                                &reassign_ids,
                                                build_remapper.as_ref(),
                                                &config.identity_field,
                                                unpacked_chunk,
                                            )
                                            .await?;
                                            sink.push(
                                                &mut storage_writer,
                                                &writer_options,
                                                normalized,
                                            )
                                            .await?;
                                        }
                                    }
                                    drop(stream);
                                    sub_start = sub_end;
                                }
                                if let Some(tail_chunk) = unpacker.finish()? {
                                    let normalized = normalize_existing_merge_chunk(
                                        storage,
                                        old_data_filter,
                                        &reassign_ids,
                                        build_remapper.as_ref(),
                                        &config.identity_field,
                                        tail_chunk,
                                    )
                                    .await?;
                                    sink.push(&mut storage_writer, &writer_options, normalized)
                                        .await?;
                                }
                            } else {
                                let mut sub_start = range.start;
                                while sub_start < range.end {
                                    let remaining = (range.end - sub_start) as u64;
                                    let (sub_rows, _sub_lease) = lease_read_chunk_rows(
                                        &broker,
                                        remaining,
                                        row_bytes,
                                        max_subrange_bytes,
                                    )?;
                                    let sub_end = sub_start
                                        .saturating_add(
                                            usize::try_from(sub_rows).unwrap_or(usize::MAX),
                                        )
                                        .min(range.end);
                                    let batch_rows = byte_bounded_batch_rows(
                                        row_bytes,
                                        chunk_target_bytes,
                                        DEFAULT_MERGE_READ_BATCH_ROWS,
                                        1,
                                    )
                                    .min(u32::try_from(sub_end - sub_start).unwrap_or(u32::MAX))
                                    .max(1);
                                    let mut stream = storage
                                        .read_range_stream(sub_start..sub_end, batch_rows, 1)
                                        .await?;
                                    while let Some(raw_batch) = stream.try_next().await? {
                                        let normalized = normalize_existing_merge_chunk(
                                            storage,
                                            old_data_filter,
                                            &reassign_ids,
                                            build_remapper.as_ref(),
                                            &config.identity_field,
                                            raw_batch,
                                        )
                                        .await?;
                                        sink.push(&mut storage_writer, &writer_options, normalized)
                                            .await?;
                                    }
                                    drop(stream);
                                    sub_start = sub_end;
                                }
                            }
                        }
                    }

                    // 2. Stream newly shuffled rows for `partition_id`.
                    let mut loss = 0.0f64;
                    if reader.partition_size(partition_id)? > 0 {
                        let mut stream = reader
                            .read_partition_bounded(
                                partition_id,
                                BoundedReadBudget::Dynamic {
                                    broker: Arc::clone(&broker),
                                },
                            )
                            .await?
                            .ok_or_else(|| {
                                Error::invalid_input(format!("partition {} is empty", partition_id))
                            })?;
                        while let Some(batch) = stream.try_next().await? {
                            let (prepared, batch_loss) = prepare_shuffled_stream_batch(
                                &config,
                                build_remapper.as_ref(),
                                batch,
                            )?;
                            loss += batch_loss;
                            if let Some(batch) = prepared {
                                sink.push(&mut storage_writer, &writer_options, batch)
                                    .await?;
                            }
                        }
                    }

                    let written_rows = sink.finish(&mut storage_writer).await?;
                    Ok((written_rows, loss))
                }
                .await;

                match attempt {
                    Ok((written_rows, loss)) => Ok((storage_writer, written_rows, loss)),
                    Err(Error::DiskCapExceeded { cap_bytes, .. })
                        if quantization_type == QuantizationType::Product
                            && config.transpose_codes =>
                    {
                        if let Some(scope) = &config.spill_scope {
                            scope.record_disk_cap(cap_bytes);
                        }
                        let writer = storage_writer.as_mut().ok_or_else(|| {
                            Error::internal("PQ storage writer missing before merge fallback")
                        })?;
                        let (written_rows, loss) = Box::pin(write_pq_zero_spill_stripes(
                            make_merge_open_stream(),
                            writer,
                            colocate_partition_pages,
                            &config,
                            build_remapper.as_ref(),
                            pq_params.zero_spill_stripe_budget,
                            pq_params.write_batch_rows,
                            Some(&broker),
                        ))
                        .await?;
                        Ok((storage_writer, written_rows, loss))
                    }
                    Err(err) => Err(err),
                }
            })
        },
    )
}

/// Wrap a shuffle partition stream so it verifies that the raw (pre-remapping)
/// row count yielded before EOF matches `expected_rows`, rejecting exhausted or
/// truncated streams on fallback reopen.
fn validate_shuffle_partition_stream(
    stream: BatchStream,
    partition_id: usize,
    expected_rows: usize,
) -> BatchStream {
    stream::try_unfold((stream, 0usize), move |(mut inner, mut seen)| async move {
        match inner.try_next().await? {
            Some(batch) => {
                seen = seen.saturating_add(batch.num_rows());
                Ok(Some((batch, (inner, seen))))
            }
            None => {
                if seen != expected_rows {
                    return Err(Error::invalid_input(format!(
                        "reopened shuffle partition {} yielded {} rows, expected {}",
                        partition_id, seen, expected_rows
                    )));
                }
                Ok(None)
            }
        }
    })
    .boxed()
}

/// Open `partition_id` from `reader` (bounded when `broker` is supplied) and
/// verify both `partition_size(partition_id)` and the raw pre-remapping row
/// count yielded by the stream against `expected_rows`.
async fn open_validated_shuffle_partition_stream(
    reader: &dyn ShuffleReader,
    partition_id: usize,
    expected_rows: usize,
    broker: Option<Arc<MemoryPoolBroker>>,
) -> Result<BatchStream> {
    let current_rows = reader.partition_size(partition_id)?;
    if current_rows != expected_rows {
        return Err(Error::invalid_input(format!(
            "reopened shuffle partition {} reported {} rows, expected {}",
            partition_id, current_rows, expected_rows
        )));
    }
    let maybe_stream = match broker {
        Some(broker) => {
            reader
                .read_partition_bounded(partition_id, BoundedReadBudget::Dynamic { broker })
                .await?
        }
        None => reader.read_partition(partition_id).await?,
    };
    let Some(stream) = maybe_stream else {
        if expected_rows > 0 {
            return Err(Error::invalid_input(format!(
                "partition {} is empty",
                partition_id
            )));
        }
        return Ok(stream::empty().boxed());
    };
    Ok(validate_shuffle_partition_stream(
        stream.boxed(),
        partition_id,
        expected_rows,
    ))
}

/// Build a streaming partition writer for one oversized fresh `FlatIndex`
/// singleton partition, reading via `ShuffleReader::read_partition` instead of
/// materializing the full partition in memory.
#[cfg(test)]
fn make_fresh_flat_stream_writer<Q: Quantization + 'static>(
    reader: Arc<dyn ShuffleReader>,
    partition_id: usize,
    config: FreshFlatStreamConfig<Q>,
) -> StreamPartitionWriterFn {
    make_fresh_flat_stream_writer_with_broker(reader, partition_id, config, None)
}

/// Acquire a broker lease for an existing-source subrange read before reading
/// or reconstructing any data, dynamically shrinking the subrange down to 1 row
/// under pool contention and failing closed when even 1 row cannot fit.
/// When `align > 1` (e.g. `RQ_PACK_BLOCK_ROWS`), multi-block subranges are
/// rounded down to a multiple of `align` so stateful block unpackers flush
/// cleanly without retaining oversized unaligned remainders.
fn acquire_existing_subrange_lease(
    broker: &Arc<MemoryPoolBroker>,
    max_rows: usize,
    bytes_per_row: usize,
    avail_divisor: usize,
    align: usize,
) -> Result<(
    usize,
    lance_index::vector::v3::shuffler::memory::MemoryPoolLease,
)> {
    let row_cost = bytes_per_row.max(1);
    let divisor = avail_divisor.max(1);
    let align = align.max(1);
    let mut rows = max_rows.max(1);
    if let Some(avail) = broker.available_budget_hint() {
        rows = rows.min((avail / divisor / row_cost).max(1));
    }
    if align > 1 && rows >= align {
        rows = (rows / align) * align;
    }
    loop {
        let charge = rows.saturating_mul(row_cost);
        match broker.try_acquire(charge) {
            Ok(lease) => return Ok((rows, lease)),
            Err(err) if rows <= 1 => return Err(err),
            Err(_) => {
                rows = if align > 1 && rows > align {
                    ((rows / 2) / align).max(1) * align
                } else {
                    (rows / 2).max(1)
                };
            }
        }
    }
}

/// Precomputed physical read plan for a logical subrange of an on-disk
/// transposed PQ partition, shared by admission accounting and I/O execution.
struct TransposedPqReadPlan {
    local_range: std::ops::Range<usize>,
    spans: Vec<std::ops::Range<usize>>,
    row_ranges: Vec<std::ops::Range<usize>>,
    span_ranges: Vec<usize>,
    admission_bytes: usize,
}

/// Plan the coalesced physical row ranges and conservative memory admission
/// needed to read and reconstruct `local_start..local_start + range_len` from a
/// transposed PQ partition of length `part_len`.
///
/// Transposed byte spans are rounded to whole physical rows of `code_bytes`
/// bytes each, so even a 1-row logical read across a large partition touches up
/// to `code_bytes` disjoint physical rows (`code_bytes * code_bytes` bytes of
/// decoded codes) before concatenation and row-major reconstruction.
fn plan_transposed_pq_logical_subrange(
    part_len: usize,
    code_bytes: usize,
    other_row_bytes: usize,
    local_start: usize,
    range_len: usize,
) -> TransposedPqReadPlan {
    let range_len = range_len.min(part_len.saturating_sub(local_start));
    let local_range = local_start..local_start.saturating_add(range_len);
    let spans: Vec<std::ops::Range<usize>> = (0..code_bytes)
        .map(|byte| {
            let first = byte.saturating_mul(part_len).saturating_add(local_start);
            first..first.saturating_add(range_len)
        })
        .collect();
    let mut row_ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut span_ranges = Vec::with_capacity(spans.len());
    for span in &spans {
        let rows = span.start / code_bytes..span.end.div_ceil(code_bytes);
        match row_ranges.last_mut() {
            Some(last) if last.end >= rows.start => last.end = last.end.max(rows.end),
            _ => row_ranges.push(rows),
        }
        span_ranges.push(row_ranges.len() - 1);
    }
    let physical_rows: usize = row_ranges.iter().map(|r| r.len()).sum();
    // Conservative upper bound covering:
    // - `other_batches` + concatenated `other_batch`: `2 * range_len * other_row_bytes`
    // - `encoded_batches` + concatenated `encoded`: `2 * physical_rows * code_bytes`
    // - reconstructed `row_major` output buffer: `range_len * code_bytes`
    let other_bytes = range_len.saturating_mul(other_row_bytes);
    let physical_code_bytes = physical_rows.saturating_mul(code_bytes);
    let output_code_bytes = range_len.saturating_mul(code_bytes);
    let admission_bytes = other_bytes
        .saturating_mul(2)
        .saturating_add(physical_code_bytes.saturating_mul(2))
        .saturating_add(output_code_bytes)
        .max(16);
    TransposedPqReadPlan {
        local_range,
        spans,
        row_ranges,
        span_ranges,
        admission_bytes,
    }
}

/// Acquire a broker lease for a transposed PQ logical subrange using the exact
/// coalesced physical row ranges and reconstruction workspace before reading.
fn acquire_transposed_pq_subrange_lease(
    broker: &Arc<MemoryPoolBroker>,
    part_len: usize,
    code_bytes: usize,
    other_row_bytes: usize,
    local_start: usize,
    max_rows: usize,
) -> Result<(
    TransposedPqReadPlan,
    lance_index::vector::v3::shuffler::memory::MemoryPoolLease,
)> {
    let remaining = part_len.saturating_sub(local_start).max(1);
    let mut rows = max_rows.max(1).min(remaining);
    if let Some(avail) = broker.available_budget_hint() {
        let target = avail / 2;
        while rows > 1 {
            let plan = plan_transposed_pq_logical_subrange(
                part_len,
                code_bytes,
                other_row_bytes,
                local_start,
                rows,
            );
            if plan.admission_bytes <= target {
                break;
            }
            rows = (rows / 2).max(1);
        }
    }
    loop {
        let plan = plan_transposed_pq_logical_subrange(
            part_len,
            code_bytes,
            other_row_bytes,
            local_start,
            rows,
        );
        match broker.try_acquire(plan.admission_bytes) {
            Ok(lease) => return Ok((plan, lease)),
            Err(err) if rows <= 1 => return Err(err),
            Err(_) => rows = (rows / 2).max(1),
        }
    }
}

/// Read one logical subrange described by `plan` of an on-disk transposed PQ
/// partition and reconstruct exact row-major `[len, code_bytes]` paired 1-to-1
/// with `_rowid`, mirroring `IvfQuantizationStorage::read_pairwise_codes`.
/// Any `lease` is moved into the CPU reconstruction task and returned alongside
/// the batch so cancellation cannot release admission while buffers remain live.
async fn read_transposed_pq_logical_subrange<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
    partition: std::ops::Range<usize>,
    plan: TransposedPqReadPlan,
    lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
) -> Result<(
    RecordBatch,
    Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
)> {
    let TransposedPqReadPlan {
        local_range,
        spans,
        row_ranges,
        span_ranges,
        ..
    } = plan;
    let range_len = local_range.len();
    let schema = ArrowSchema::from(storage.file_schema().as_ref());
    let code_index = schema.index_of(PQ_CODE_COLUMN)?;
    let code_nullable = schema.field(code_index).is_nullable();
    let code_bytes = match schema.field(code_index).data_type() {
        DataType::FixedSizeList(_, size) if *size > 0 => *size as usize,
        other => {
            return Err(Error::invalid_input(format!(
                "{PQ_CODE_COLUMN} must be a non-empty fixed-size list, got {other}"
            )));
        }
    };
    let other_columns: Vec<&str> = schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .filter(|name| *name != PQ_CODE_COLUMN && *name != PART_ID_COLUMN)
        .collect();
    let other_proj = file_versions::reader_projection_from_column_names(
        storage.reader().metadata().version(),
        storage.file_schema(),
        &other_columns,
    )?;
    let other_schema = Arc::new(ArrowSchema::from(other_proj.schema.as_ref()));
    let other_batches: Vec<RecordBatch> = storage
        .reader()
        .read_stream_projected(
            ReadBatchParams::Range(
                (partition.start + local_range.start)..(partition.start + local_range.end),
            ),
            u32::MAX,
            1,
            other_proj,
            FilterExpression::no_filter(),
        )
        .await?
        .try_collect()
        .await?;
    let other_batch = arrow::compute::concat_batches(&other_schema, &other_batches)?;

    let code_proj = file_versions::reader_projection_from_column_names(
        storage.reader().metadata().version(),
        storage.file_schema(),
        &[PQ_CODE_COLUMN],
    )?;
    let code_schema = Arc::new(ArrowSchema::from(code_proj.schema.as_ref()));
    let encoded_batches: Vec<RecordBatch> = storage
        .reader()
        .read_stream_projected(
            ReadBatchParams::Ranges(
                row_ranges
                    .iter()
                    .map(|rows| {
                        (partition.start + rows.start) as u64..(partition.start + rows.end) as u64
                    })
                    .collect::<Vec<_>>()
                    .into(),
            ),
            u32::MAX,
            1,
            code_proj,
            FilterExpression::no_filter(),
        )
        .await?
        .try_collect()
        .await?;
    let encoded = arrow::compute::concat_batches(&code_schema, &encoded_batches)?;
    let out_code_index = code_index.min(other_batch.num_columns());

    let inline = super::bounded_vector_scan_batch_bytes().is_some();
    super::run_cpu_bounded(inline, move || {
        let codes_fsl = encoded
            .column_by_name(PQ_CODE_COLUMN)
            .and_then(|c| c.as_fixed_size_list_opt())
            .ok_or_else(|| Error::invalid_input(format!("missing {PQ_CODE_COLUMN}")))?;
        let values = codes_fsl
            .values()
            .as_primitive_opt::<UInt8Type>()
            .ok_or_else(|| Error::invalid_input(format!("{PQ_CODE_COLUMN} must hold u8 codes")))?
            .values();
        let mut range_offsets = Vec::with_capacity(row_ranges.len());
        let mut offset = 0usize;
        for rows in &row_ranges {
            range_offsets.push(offset);
            offset += rows.len();
        }
        // Assemble logical row-major [range_len, code_bytes] directly.
        let mut row_major = vec![0u8; range_len * code_bytes];
        for (byte_idx, (span, index)) in spans.into_iter().zip(span_ranges).enumerate() {
            let row = range_offsets[index] + span.start / code_bytes - row_ranges[index].start;
            let first = row * code_bytes + span.start % code_bytes;
            let slice = &values[first..first + range_len];
            for (r, &v) in slice.iter().enumerate() {
                row_major[r * code_bytes + byte_idx] = v;
            }
        }
        let codes = FixedSizeListArray::try_new_from_values(
            UInt8Array::from(row_major),
            code_bytes as i32,
        )?;
        let field = Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), code_nullable);
        let batch = other_batch.try_with_column_at(out_code_index, field, Arc::new(codes))?;
        Ok((batch, lease))
    })
    .await
}

/// Stream one existing source partition's logical row-major `(ROW_ID, code)`
/// batches in bounded subranges without decoding the full partition in memory.
/// When `broker` is supplied, every subrange read and reconstruction buffer is
/// leased against the shared `MemoryPoolBroker` before reading and held until
/// the yielded batch is consumed or the stream is dropped.
///
/// Correctly handles:
/// - Transposed PQ (logical subrange un-transposition before remapping/filtering)
/// - Packed RQ (one stateful `PackedRqStreamUnpacker` across all subranges)
/// - Flat / FlatBin / Scalar / Untransposed PQ / Unpacked RQ (`read_range_stream`)
pub(super) async fn existing_partition_logical_stream<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    source: ExistingIndex,
    old_part_id: usize,
    reassign_ids: Arc<RoaringTreemap>,
    subrange_rows_override: Option<usize>,
    broker: Option<Arc<MemoryPoolBroker>>,
) -> Result<BatchStream> {
    if old_part_id >= source.index.ivf_model().num_partitions() {
        return Ok(stream::empty().boxed());
    }

    if source
        .index
        .as_any()
        .downcast_ref::<IVFIndex<S, Q>>()
        .is_none()
    {
        // Fallback for non-IVFIndex mock implementations in tests.
        let mock_lease = if let Some(broker) = &broker {
            let rows = source.index.partition_size(old_part_id);
            if rows > 0 {
                Some(broker.try_acquire(rows.saturating_mul(64))?)
            } else {
                None
            }
        } else {
            None
        };
        let (mut batches, _) = take_partition_batches(old_part_id, &[source], None).await?;
        if !reassign_ids.is_empty() {
            for batch in &mut batches {
                let ids = batch
                    .column_by_name(ROW_ID)
                    .ok_or_else(|| Error::invalid_input("old partition is missing _rowid"))?
                    .as_primitive::<UInt64Type>();
                let keep = BooleanArray::from_iter(
                    ids.values()
                        .iter()
                        .map(|id| Some(!reassign_ids.contains(*id))),
                );
                *batch = arrow::compute::filter_record_batch(batch, &keep)?;
            }
        }
        let non_empty: std::collections::VecDeque<RecordBatch> =
            batches.into_iter().filter(|b| b.num_rows() > 0).collect();
        return Ok(
            stream::try_unfold((non_empty, mock_lease), |(mut q, lease)| async move {
                match q.pop_front() {
                    Some(b) => Ok(Some((b, (q, lease)))),
                    None => {
                        drop(lease);
                        Ok(None)
                    }
                }
            })
            .boxed(),
        );
    }

    let (
        range,
        transposed_pq_layout,
        is_packed_rq,
        row_bytes,
        read_batch_rows,
        readahead,
        subrange_rows,
    ) = {
        let ivf_index = source
            .index
            .as_any()
            .downcast_ref::<IVFIndex<S, Q>>()
            .expect("checked above");
        let storage = ivf_index.storage();
        if old_part_id >= storage.ivf().num_partitions() {
            return Ok(stream::empty().boxed());
        }
        let range = storage.ivf().row_range(old_part_id);
        if range.is_empty() {
            return Ok(stream::empty().boxed());
        }
        let is_transposed_pq = Q::quantization_type() == QuantizationType::Product
            && storage.metadata().is_transposed();
        let transposed_pq_layout = if is_transposed_pq {
            let file_schema = ArrowSchema::from(storage.file_schema().as_ref());
            let code_field = file_schema.field_with_name(PQ_CODE_COLUMN)?;
            let code_bytes = match code_field.data_type() {
                DataType::FixedSizeList(_, size) if *size > 0 => *size as usize,
                other => {
                    return Err(Error::invalid_input(format!(
                        "{PQ_CODE_COLUMN} must be a non-empty fixed-size list, got {other}"
                    )));
                }
            };
            let other_fields: Vec<arrow_schema::FieldRef> = file_schema
                .fields()
                .iter()
                .filter(|f| f.name() != PQ_CODE_COLUMN && f.name() != PART_ID_COLUMN)
                .cloned()
                .collect();
            let other_schema = ArrowSchema::new(other_fields);
            let other_row_bytes = estimate_schema_row_bytes(&other_schema);
            Some((code_bytes, other_row_bytes))
        } else {
            None
        };
        let is_packed_rq = if Q::quantization_type() == QuantizationType::Rabit {
            let meta_json = serde_json::to_string(storage.metadata())?;
            let rq_meta: RabitQuantizationMetadata = serde_json::from_str(&meta_json)?;
            rq_meta.packed
        } else {
            false
        };
        let memory_limit = effective_memory_limit_bytes();
        let is_tight = memory_limit.is_some_and(|l| l <= 4 * 1024 * 1024 * 1024);
        let window_budget = merge_window_byte_budget_for_limit(memory_limit);
        let chunk_target_bytes = merge_chunk_target_bytes(window_budget);
        let row_bytes = estimate_schema_row_bytes(&storage.schema());
        let align = if is_packed_rq { RQ_PACK_BLOCK_ROWS } else { 1 };
        let read_batch_rows = byte_bounded_batch_rows(
            row_bytes,
            chunk_target_bytes,
            DEFAULT_MERGE_READ_BATCH_ROWS,
            align,
        );
        let readahead = if is_tight || broker.is_some() {
            1u32
        } else {
            2u32
        };
        let subrange_rows = subrange_rows_override
            .unwrap_or_else(|| {
                remap_subrange_rows(memory_limit, row_bytes, read_batch_rows, readahead)
            })
            .max(1);
        (
            range,
            transposed_pq_layout,
            is_packed_rq,
            row_bytes,
            read_batch_rows,
            readahead,
            subrange_rows,
        )
    };

    // Resolve old_data_filter once before streaming any non-empty subranges.
    let _ = source.old_data_filter().await?;

    if let Some((code_bytes, other_row_bytes)) = transposed_pq_layout {
        let part_len = range.len();
        let active_lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease> = None;
        return Ok(stream::try_unfold(
            (source, reassign_ids, 0usize, broker, active_lease),
            move |(source, reassign_ids, local_start, broker, mut active_lease)| {
                let range = range.clone();
                async move {
                    // Consumer finished the prior yielded batch; release its lease
                    // before acquiring the next subrange.
                    drop(active_lease.take());
                    let mut cur = local_start;
                    while cur < part_len {
                        let remaining = part_len - cur;
                        let (plan, step_lease) = if let Some(broker) = &broker {
                            let (plan, lease) = acquire_transposed_pq_subrange_lease(
                                broker,
                                part_len,
                                code_bytes,
                                other_row_bytes,
                                cur,
                                subrange_rows.min(remaining),
                            )?;
                            (plan, Some(lease))
                        } else {
                            let plan = plan_transposed_pq_logical_subrange(
                                part_len,
                                code_bytes,
                                other_row_bytes,
                                cur,
                                subrange_rows.min(remaining),
                            );
                            (plan, None)
                        };
                        let local_end = plan.local_range.end;
                        let (batch, step_lease) = {
                            let ivf_index = source
                                .index
                                .as_any()
                                .downcast_ref::<IVFIndex<S, Q>>()
                                .expect("checked above");
                            let storage = ivf_index.storage();
                            let (raw, step_lease) = read_transposed_pq_logical_subrange(
                                storage,
                                range.clone(),
                                plan,
                                step_lease,
                            )
                            .await?;
                            let filter = source.old_data_filter().await?;
                            let filtered = filter_existing_row_major_batch(
                                storage,
                                filter,
                                &reassign_ids,
                                raw,
                            )
                            .await?;
                            (filtered, step_lease)
                        };
                        cur = local_end;
                        if batch.num_rows() > 0 {
                            return Ok(Some((
                                batch,
                                (source, reassign_ids, cur, broker, step_lease),
                            )));
                        }
                        drop(step_lease);
                    }
                    Ok(None)
                }
            },
        )
        .boxed());
    }

    if is_packed_rq {
        struct PackedRqState {
            source: ExistingIndex,
            reassign_ids: Arc<RoaringTreemap>,
            sub_start: usize,
            active: Option<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>>,
            active_lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
            yielded_lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
            broker: Option<Arc<MemoryPoolBroker>>,
            unpacker: Option<PackedRqStreamUnpacker>,
            pending: std::collections::VecDeque<(
                RecordBatch,
                Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
            )>,
            finished: bool,
        }
        let range_end = range.end;
        let read_bytes_per_row = row_bytes.max(16);
        let unpacker_chunk_rows = if let Some(broker) = &broker {
            broker
                .available_budget_hint()
                .map(|avail| {
                    (avail / 4 / read_bytes_per_row)
                        .max(RQ_PACK_BLOCK_ROWS)
                        .min(read_batch_rows as usize)
                })
                .unwrap_or(read_batch_rows as usize)
        } else {
            read_batch_rows as usize
        };
        let mut unpacker = PackedRqStreamUnpacker::new(unpacker_chunk_rows);
        if let Some(broker) = &broker {
            unpacker = unpacker.with_memory_broker(Arc::clone(broker));
        }
        let state = PackedRqState {
            source,
            reassign_ids,
            sub_start: range.start,
            active: None,
            active_lease: None,
            yielded_lease: None,
            broker,
            unpacker: Some(unpacker),
            pending: std::collections::VecDeque::new(),
            finished: false,
        };
        return Ok(stream::try_unfold(state, move |mut state| async move {
            // Consumer finished the prior yielded batch; release its lease
            // before emitting or reading the next chunk.
            drop(state.yielded_lease.take());
            loop {
                if let Some((chunk, chunk_lease)) = state.pending.pop_front() {
                    let filtered = {
                        let ivf_index = state
                            .source
                            .index
                            .as_any()
                            .downcast_ref::<IVFIndex<S, Q>>()
                            .expect("checked above");
                        let filter = state.source.old_data_filter().await?;
                        filter_existing_row_major_batch(
                            ivf_index.storage(),
                            filter,
                            &state.reassign_ids,
                            chunk,
                        )
                        .await?
                    };
                    if filtered.num_rows() > 0 {
                        state.yielded_lease = chunk_lease;
                        return Ok(Some((filtered, state)));
                    }
                    drop(chunk_lease);
                    continue;
                }
                if state.finished {
                    return Ok(None);
                }
                if state.active.is_none() {
                    drop(state.active_lease.take());
                    if state.sub_start < range_end {
                        let remaining = range_end - state.sub_start;
                        let (step_rows, step_lease) = if let Some(broker) = &state.broker {
                            let (rows, lease) = acquire_existing_subrange_lease(
                                broker,
                                subrange_rows.min(remaining),
                                read_bytes_per_row,
                                4,
                                RQ_PACK_BLOCK_ROWS,
                            )?;
                            (rows, Some(lease))
                        } else {
                            (subrange_rows.min(remaining), None)
                        };
                        let sub_end = state.sub_start.saturating_add(step_rows).min(range_end);
                        let step_batch_rows = read_batch_rows
                            .min(u32::try_from(step_rows).unwrap_or(u32::MAX))
                            .max(1);
                        let sub_stream = {
                            let ivf_index = state
                                .source
                                .index
                                .as_any()
                                .downcast_ref::<IVFIndex<S, Q>>()
                                .expect("checked above");
                            ivf_index
                                .storage()
                                .read_range_stream(
                                    state.sub_start..sub_end,
                                    step_batch_rows,
                                    readahead,
                                )
                                .await?
                        };
                        state.sub_start = sub_end;
                        state.active_lease = step_lease;
                        state.active = Some(sub_stream);
                    } else {
                        state.finished = true;
                        if let Some(unpacker) = state.unpacker.take()
                            && let Some(tail) = unpacker.finish()?
                        {
                            let lease = if let Some(broker) = &state.broker {
                                Some(broker.try_acquire(tail.get_array_memory_size().max(1))?)
                            } else {
                                None
                            };
                            state.pending.push_back((tail, lease));
                        }
                        continue;
                    }
                }
                let next_batch = state.active.as_mut().unwrap().try_next().await?;
                match next_batch {
                    Some(raw_batch) => {
                        if let Some(unpacker) = state.unpacker.as_mut() {
                            for chunk in unpacker.push_batch(raw_batch)? {
                                let lease = if let Some(broker) = &state.broker {
                                    Some(broker.try_acquire(chunk.get_array_memory_size().max(1))?)
                                } else {
                                    None
                                };
                                state.pending.push_back((chunk, lease));
                            }
                        }
                    }
                    None => {
                        state.active = None;
                    }
                }
            }
        })
        .boxed());
    }

    // Flat / FlatBin / Scalar / Untransposed PQ / Unpacked RQ
    struct RowMajorState {
        source: ExistingIndex,
        reassign_ids: Arc<RoaringTreemap>,
        sub_start: usize,
        active: Option<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>>,
        active_lease: Option<lance_index::vector::v3::shuffler::memory::MemoryPoolLease>,
        broker: Option<Arc<MemoryPoolBroker>>,
    }
    let bytes_per_row = row_bytes.saturating_mul(2).max(16);
    let state = RowMajorState {
        source,
        reassign_ids,
        sub_start: range.start,
        active: None,
        active_lease: None,
        broker,
    };
    Ok(stream::try_unfold(state, move |mut state| async move {
        loop {
            if state.active.is_none() {
                drop(state.active_lease.take());
                if state.sub_start >= range.end {
                    return Ok(None);
                }
                let remaining = range.end - state.sub_start;
                let (step_rows, step_lease) = if let Some(broker) = &state.broker {
                    let (rows, lease) = acquire_existing_subrange_lease(
                        broker,
                        subrange_rows.min(remaining),
                        bytes_per_row,
                        2,
                        1,
                    )?;
                    (rows, Some(lease))
                } else {
                    (subrange_rows.min(remaining), None)
                };
                let sub_end = state.sub_start.saturating_add(step_rows).min(range.end);
                let step_batch_rows = read_batch_rows
                    .min(u32::try_from(step_rows).unwrap_or(u32::MAX))
                    .max(1);
                let sub_stream = {
                    let ivf_index = state
                        .source
                        .index
                        .as_any()
                        .downcast_ref::<IVFIndex<S, Q>>()
                        .expect("checked above");
                    ivf_index
                        .storage()
                        .read_range_stream(state.sub_start..sub_end, step_batch_rows, readahead)
                        .await?
                };
                state.sub_start = sub_end;
                state.active_lease = step_lease;
                state.active = Some(sub_stream);
            }
            match state.active.as_mut().unwrap().try_next().await? {
                Some(raw_batch) => {
                    let filtered = {
                        let ivf_index = state
                            .source
                            .index
                            .as_any()
                            .downcast_ref::<IVFIndex<S, Q>>()
                            .expect("checked above");
                        let filter = state.source.old_data_filter().await?;
                        filter_existing_row_major_batch(
                            ivf_index.storage(),
                            filter,
                            &state.reassign_ids,
                            raw_batch,
                        )
                        .await?
                    };
                    if filtered.num_rows() > 0 {
                        return Ok(Some((filtered, state)));
                    }
                }
                None => {
                    state.active = None;
                }
            }
        }
    })
    .boxed())
}

/// Stream all existing sources' logical rows for `old_part_id`, chained in
/// segment order.
pub(super) async fn existing_sources_logical_stream<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    sources: Arc<Vec<ExistingIndex>>,
    old_part_id: usize,
    reassign_ids: Arc<RoaringTreemap>,
    subrange_rows_override: Option<usize>,
    broker: Option<Arc<MemoryPoolBroker>>,
) -> Result<BatchStream> {
    let streams = stream::iter(0..sources.len())
        .then(move |idx| {
            let source = sources[idx].clone();
            let reassign_ids = Arc::clone(&reassign_ids);
            let broker = broker.clone();
            async move {
                existing_partition_logical_stream::<S, Q>(
                    source,
                    old_part_id,
                    reassign_ids,
                    subrange_rows_override,
                    broker,
                )
                .await
            }
        })
        .try_flatten()
        .boxed();
    Ok(streams)
}

/// Configuration captured for streaming an oversized `FlatIndex` (`Flat`,
/// `FlatBin`, or `Scalar`) remap partition directly into `merge_partitions`.
#[derive(Clone)]
pub(super) struct RemapFlatStreamConfig {
    pub store: Storage,
    pub storage_path: Path,
    pub format_version: ConcreteFileVersion,
    pub identity_field: Field,
    #[cfg(test)]
    pub subrange_rows_override: Option<usize>,
}

/// Apply read-time storage remapping (`V1Translate` / `frag_reuse_index`),
/// fragment-domain ownership filtering, outgoing `RowAddrTranslator` mapping,
/// and output identity column renaming to one streamed row-major batch.
async fn remap_stream_chunk<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
    mapping: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
    identity_field: &Field,
    chunk: RecordBatch,
) -> Result<RecordBatch> {
    // 1. Apply the storage's active remapper (`batch_remapper` for `V1Translate`
    //    or `frag_reuse_index`) BEFORE ownership filtering or caller translation.
    let chunk = storage.remap_row_major_batch(chunk).await?;
    if chunk.num_rows() == 0 {
        return rename_identity_column(chunk, identity_field);
    }
    // 2. Apply `owned_fragments` and caller `mapping` (excluding null `_rowid`
    //    slots from address resolution so backing buffer values are never
    //    mistaken for real addresses).
    let chunk = match mapping {
        RowAddrTranslator::Sync(sync_map) => {
            let row_ids_col = chunk
                .column_by_name(ROW_ID)
                .ok_or_else(|| Error::invalid_input(format!("partition missing {ROW_ID} column")))?
                .as_primitive_opt::<UInt64Type>()
                .ok_or_else(|| Error::invalid_input(format!("partition {ROW_ID} is not UInt64")))?;
            let filtered_mapping;
            let effective_mapping = if let Some(owned) = owned_fragments {
                let row_ids: Vec<u64> = if row_ids_col.null_count() == 0 {
                    row_ids_col.values().to_vec()
                } else {
                    (0..row_ids_col.len())
                        .filter(|&i| row_ids_col.is_valid(i))
                        .map(|i| row_ids_col.value(i))
                        .collect()
                };
                if has_unowned_fragment_rows(row_ids.iter().copied(), owned) {
                    filtered_mapping =
                        remap_for_owned_fragments(Arc::clone(sync_map), row_ids, owned);
                    &filtered_mapping
                } else {
                    sync_map.as_ref()
                }
            } else {
                sync_map.as_ref()
            };
            apply_row_addr_remap_to_batch(chunk, effective_mapping)?
        }
        _ => {
            let translator = mapping.as_ref();
            let row_ids_col = chunk
                .column_by_name(ROW_ID)
                .ok_or_else(|| Error::invalid_input(format!("partition missing {ROW_ID} column")))?
                .as_primitive_opt::<UInt64Type>()
                .ok_or_else(|| Error::invalid_input(format!("partition {ROW_ID} is not UInt64")))?;
            let num_rows = chunk.num_rows();
            let has_nulls = row_ids_col.null_count() > 0;
            let mut candidate_positions = Vec::with_capacity(num_rows);
            let mut candidate_addrs = Vec::with_capacity(num_rows);
            let mut any_changed = false;
            for (idx, &row_id) in row_ids_col.values().iter().enumerate() {
                if has_nulls && row_ids_col.is_null(idx) {
                    any_changed = true;
                    continue;
                }
                if let Some(owned) = owned_fragments
                    && !owned.contains(RowAddress::from(row_id).fragment_id())
                {
                    any_changed = true;
                    continue;
                }
                candidate_positions.push(idx as u32);
                candidate_addrs.push(row_id);
            }
            if candidate_addrs.is_empty() {
                let _ = translator.remap_row_addrs(&[]).await?;
                RecordBatch::new_empty(chunk.schema())
            } else {
                let mapped = translator.remap_row_addrs(&candidate_addrs).await?;
                if mapped.len() != candidate_addrs.len() {
                    return Err(Error::internal(format!(
                        "row-address remapper returned {} results for {} vector chunk rows",
                        mapped.len(),
                        candidate_addrs.len()
                    )));
                }
                let mut kept_positions = Vec::with_capacity(candidate_positions.len());
                let mut new_row_ids = Vec::with_capacity(candidate_positions.len());
                for ((pos, old_id), mapped_id) in candidate_positions
                    .into_iter()
                    .zip(candidate_addrs)
                    .zip(mapped)
                {
                    match mapped_id {
                        Some(new_id) => {
                            if new_id != old_id {
                                any_changed = true;
                            }
                            kept_positions.push(pos);
                            new_row_ids.push(new_id);
                        }
                        None => {
                            any_changed = true;
                        }
                    }
                }
                if !any_changed {
                    chunk
                } else if kept_positions.is_empty() {
                    RecordBatch::new_empty(chunk.schema())
                } else {
                    let new_row_ids_arr = Arc::new(UInt64Array::from(new_row_ids));
                    if kept_positions.len() == num_rows {
                        chunk.replace_column_by_name(ROW_ID, new_row_ids_arr)?
                    } else {
                        let taken = chunk.take(&UInt32Array::from(kept_positions))?;
                        taken.replace_column_by_name(ROW_ID, new_row_ids_arr)?
                    }
                }
            }
        }
    };
    rename_identity_column(chunk, identity_field)
}

/// Build a streaming partition writer for remapping one `FlatIndex` (`Flat`,
/// `FlatBin`, or `Scalar`) partition in bounded row subranges without
/// materializing the full partition in memory.
pub(super) fn make_remap_flat_stream_writer<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    existing_index: Arc<dyn VectorIndex>,
    part_id: usize,
    mapping: RowAddrTranslator,
    owned_fragments: Option<Arc<RoaringBitmap>>,
    config: RemapFlatStreamConfig,
) -> StreamPartitionWriterFn {
    Box::new(
        move |mut storage_writer, colocate_partition_pages, writer_options| {
            Box::pin(async move {
                let ivf_index = existing_index
                    .as_any()
                    .downcast_ref::<IVFIndex<S, Q>>()
                    .ok_or_else(|| Error::invalid_input("existing index is not IVF index"))?;
                let storage = ivf_index.storage();
                let range = storage.ivf().row_range(part_id);
                if range.is_empty() {
                    return Ok((storage_writer, 0, 0.0));
                }

                let memory_limit = lance_core::memory::cgroup_memory_limit_bytes();
                let is_constrained =
                    lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some();
                let window_budget = merge_window_byte_budget_for_limit(memory_limit);
                let chunk_target_bytes = merge_chunk_target_bytes(window_budget);
                let row_bytes = estimate_schema_row_bytes(&storage.schema());
                let read_batch_rows = byte_bounded_batch_rows(
                    row_bytes,
                    chunk_target_bytes,
                    DEFAULT_MERGE_READ_BATCH_ROWS,
                    1,
                );
                let readahead = if is_constrained { 1u32 } else { 2u32 };
                #[cfg(test)]
                let subrange_rows = config.subrange_rows_override.unwrap_or_else(|| {
                    remap_subrange_rows(memory_limit, row_bytes, read_batch_rows, readahead)
                });
                #[cfg(not(test))]
                let subrange_rows =
                    remap_subrange_rows(memory_limit, row_bytes, read_batch_rows, readahead);

                let mut written_rows = 0usize;
                let mut pending_slice: Option<RecordBatch> = None;
                let mut sub_start = range.start;
                while sub_start < range.end {
                    let sub_end = sub_start.saturating_add(subrange_rows).min(range.end);
                    let mut stream = storage
                        .read_range_stream(sub_start..sub_end, read_batch_rows, readahead)
                        .await?;
                    while let Some(raw_batch) = stream.try_next().await? {
                        let batch = remap_stream_chunk(
                            storage,
                            &mapping,
                            owned_fragments.as_deref(),
                            &config.identity_field,
                            raw_batch,
                        )
                        .await?;
                        if storage_writer.is_none() {
                            check_identity_column(batch.schema_ref(), &config.identity_field)?;
                            let storage_schema: Schema = batch.schema_ref().as_ref().try_into()?;
                            storage_writer = Some(file_versions::create_writer(
                                config.format_version,
                                config.store.create(&config.storage_path).await?,
                                storage_schema,
                                writer_options.clone(),
                            )?);
                        }
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        let writer = storage_writer
                            .as_mut()
                            .expect("storage writer must be initialized before write");
                        let batch_row_bytes = estimate_schema_row_bytes(batch.schema_ref());
                        let step = byte_bounded_batch_rows(
                            batch_row_bytes,
                            chunk_target_bytes,
                            DEFAULT_MERGE_READ_BATCH_ROWS,
                            1,
                        ) as usize;
                        for offset in (0..batch.num_rows()).step_by(step) {
                            let len = step.min(batch.num_rows() - offset);
                            let slice = if offset == 0 && len == batch.num_rows() {
                                batch.clone()
                            } else {
                                batch.slice(offset, len)
                            };
                            if colocate_partition_pages {
                                if let Some(prev) = pending_slice.replace(slice) {
                                    let prev_rows = prev.num_rows();
                                    writer.write_batch(&prev).await?;
                                    written_rows =
                                        written_rows.checked_add(prev_rows).ok_or_else(|| {
                                            Error::index("partition row count overflow".to_string())
                                        })?;
                                }
                            } else {
                                writer.write_batch(&slice).await?;
                                written_rows = written_rows.checked_add(len).ok_or_else(|| {
                                    Error::index("partition row count overflow".to_string())
                                })?;
                            }
                        }
                    }
                    sub_start = sub_end;
                }

                if let Some(last_slice) = pending_slice.take() {
                    let writer = storage_writer
                        .as_mut()
                        .expect("storage writer must be initialized before final write");
                    if colocate_partition_pages {
                        writer.prepare_for_flush();
                    }
                    let last_rows = last_slice.num_rows();
                    writer.write_batch(&last_slice).await?;
                    written_rows = written_rows
                        .checked_add(last_rows)
                        .ok_or_else(|| Error::index("partition row count overflow".to_string()))?;
                }

                Ok((storage_writer, written_rows, 0.0))
            })
        },
    )
}

/// Build a streaming partition writer for remapping one `FlatIndex + Rabit`
/// partition (including singleton row-major RQ finalization and `V1Translate`
/// deferred-compaction segments) without loading the full partition into RAM.
#[cfg(not(test))]
pub(super) fn make_remap_flat_rq_stream_writer<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    existing_index: Arc<dyn VectorIndex>,
    part_id: usize,
    mapping: RowAddrTranslator,
    owned_fragments: Option<Arc<RoaringBitmap>>,
    identity_field: Field,
    storage_schema: Arc<ArrowSchema>,
) -> StreamPartitionWriterFn {
    make_remap_flat_rq_stream_writer_with_subrange::<S, Q>(
        existing_index,
        part_id,
        mapping,
        owned_fragments,
        identity_field,
        storage_schema,
        None,
    )
}

pub(super) fn make_remap_flat_rq_stream_writer_with_subrange<
    S: IvfSubIndex + 'static,
    Q: Quantization + 'static,
>(
    existing_index: Arc<dyn VectorIndex>,
    part_id: usize,
    mapping: RowAddrTranslator,
    owned_fragments: Option<Arc<RoaringBitmap>>,
    identity_field: Field,
    storage_schema: Arc<ArrowSchema>,
    subrange_rows_override: Option<usize>,
) -> StreamPartitionWriterFn {
    Box::new(
        move |mut storage_writer, colocate_partition_pages, _writer_options| {
            Box::pin(async move {
                let ivf_index = existing_index
                    .as_any()
                    .downcast_ref::<IVFIndex<S, Q>>()
                    .ok_or_else(|| Error::invalid_input("existing index is not IVF index"))?;
                let storage = ivf_index.storage();
                let range = storage.ivf().row_range(part_id);
                if range.is_empty() {
                    return Ok((storage_writer, 0, 0.0));
                }

                let source_meta_json = serde_json::to_string(storage.metadata())?;
                let source_rq_meta: RabitQuantizationMetadata =
                    serde_json::from_str(&source_meta_json)?;

                let memory_limit = lance_core::memory::cgroup_memory_limit_bytes();
                let is_constrained =
                    lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some();
                let window_budget = merge_window_byte_budget_for_limit(memory_limit);
                let chunk_target_bytes = merge_chunk_target_bytes(window_budget);
                let row_bytes = estimate_schema_row_bytes(&storage_schema)
                    .max(estimate_schema_row_bytes(&storage.schema()));
                let read_batch_rows = byte_bounded_batch_rows(
                    row_bytes,
                    chunk_target_bytes,
                    DEFAULT_MERGE_READ_BATCH_ROWS,
                    RQ_PACK_BLOCK_ROWS,
                );
                let readahead = if is_constrained { 1u32 } else { 2u32 };
                let subrange_rows = subrange_rows_override
                    .unwrap_or_else(|| {
                        remap_subrange_rows(memory_limit, row_bytes, read_batch_rows, readahead)
                    })
                    .max(1);

                // Keep one output writer and (for packed inputs) one unpacker
                // alive across all subranges so subrange boundaries may split a
                // 32-row packed block cleanly, finishing once per partition.
                let mut rq_writer = StreamingRqPartitionWriter::new(
                    Arc::clone(&storage_schema),
                    source_rq_meta.rotated_dim(),
                    source_rq_meta.num_bits,
                    read_batch_rows as usize,
                )
                .with_colocate_partition_pages(colocate_partition_pages);

                let writer = storage_writer.as_mut().ok_or_else(|| {
                    Error::internal("RQ storage writer missing before streaming remap")
                })?;

                if source_rq_meta.packed {
                    let mut unpacker = PackedRqStreamUnpacker::new(read_batch_rows as usize);
                    let mut sub_start = range.start;
                    while sub_start < range.end {
                        let sub_end = sub_start.saturating_add(subrange_rows).min(range.end);
                        // Named by the storage's `file_schema`, so the identity is
                        // `_rowid` whatever the source file calls it.
                        let mut stream = storage
                            .read_range_stream(sub_start..sub_end, read_batch_rows, readahead)
                            .await?;
                        while let Some(raw_batch) = stream.try_next().await? {
                            for unpacked_chunk in unpacker.push_batch(raw_batch)? {
                                process_remap_rq_chunk(
                                    storage,
                                    &mapping,
                                    owned_fragments.as_deref(),
                                    &identity_field,
                                    unpacked_chunk,
                                    &mut rq_writer,
                                    writer,
                                )
                                .await?;
                            }
                        }
                        sub_start = sub_end;
                    }
                    if let Some(tail_chunk) = unpacker.finish()? {
                        process_remap_rq_chunk(
                            storage,
                            &mapping,
                            owned_fragments.as_deref(),
                            &identity_field,
                            tail_chunk,
                            &mut rq_writer,
                            writer,
                        )
                        .await?;
                    }
                } else {
                    let mut sub_start = range.start;
                    while sub_start < range.end {
                        let sub_end = sub_start.saturating_add(subrange_rows).min(range.end);
                        let mut stream = storage
                            .read_range_stream(sub_start..sub_end, read_batch_rows, readahead)
                            .await?;
                        while let Some(raw_batch) = stream.try_next().await? {
                            process_remap_rq_chunk(
                                storage,
                                &mapping,
                                owned_fragments.as_deref(),
                                &identity_field,
                                raw_batch,
                                &mut rq_writer,
                                writer,
                            )
                            .await?;
                        }
                        sub_start = sub_end;
                    }
                }

                let written_rows = rq_writer.finish(writer).await?;
                Ok((storage_writer, written_rows, 0.0))
            })
        },
    )
}

async fn process_remap_rq_chunk<Q: Quantization>(
    storage: &lance_index::vector::storage::IvfQuantizationStorage<Q>,
    mapping: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
    identity_field: &Field,
    chunk: RecordBatch,
    rq_writer: &mut StreamingRqPartitionWriter,
    writer: &mut FileWriter,
) -> Result<()> {
    let chunk =
        remap_stream_chunk(storage, mapping, owned_fragments, identity_field, chunk).await?;
    if chunk.num_rows() > 0 {
        rq_writer.push_batch(writer, chunk).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use arrow::buffer::ScalarBuffer;
    use arrow_array::Array;
    use arrow_array::builder::NullBufferBuilder;
    use arrow_array::{
        FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID;
    use lance_core::cache::LanceCache;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_file::reader::{FileReader, FileReaderOptions};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::bq::storage::{
        RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, unpack_codes,
    };
    use lance_index::vector::bq::transform::{
        ADD_FACTORS_COLUMN, ERROR_FACTORS_COLUMN, EX_ADD_FACTORS_COLUMN, EX_SCALE_FACTORS_COLUMN,
        SCALE_FACTORS_COLUMN,
    };
    use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::ivf::storage::IvfModel;
    use lance_index::vector::quantizer::QuantizerStorage;
    use lance_index::vector::storage::VectorStore;
    use lance_index::vector::v3::shuffler::{
        ShufflePartition, ShufflePartitionWindow, ShufflePartitionWindowPlan, ShuffleReader,
    };
    use lance_index::{INDEX_AUXILIARY_FILE_NAME, IndexType};
    use lance_io::ReadBatchParams;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Path;
    use lance_io::stream::{RecordBatchStream, RecordBatchStreamAdapter};
    use lance_io::utils::CachedFileSize;
    use lance_linalg::distance::DistanceType;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::super::{
        FreshPartitionBuildLimits, IvfIndexBuilder, MergeTarget, OversizedPartitionStreamFn,
        build_fresh_partitions_windowed, merge_partitions, pipeline,
    };
    use super::*;
    use crate::Dataset;
    use crate::dataset::transaction::{Operation, RewriteGroup, Transaction};
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};
    use crate::index::vector::VectorIndexParams;
    use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

    struct PanicOnOversizedWindowReader {
        partitions: Vec<RecordBatch>,
        oversized_pid: usize,
        window_calls: AtomicUsize,
        direct_read_called: AtomicBool,
    }

    #[lance_derive::async_trait]
    impl ShuffleReader for PanicOnOversizedWindowReader {
        async fn read_partition(
            &self,
            partition_id: usize,
        ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
            if partition_id == self.oversized_pid {
                self.direct_read_called.store(true, Ordering::SeqCst);
            }
            let batch = self.partitions[partition_id].clone();
            let schema = batch.schema();
            // Emit in 2 chunks to verify multi-batch streaming.
            let mid = batch.num_rows() / 2;
            let chunks = if mid > 0 {
                vec![
                    Ok(batch.slice(0, mid)),
                    Ok(batch.slice(mid, batch.num_rows() - mid)),
                ]
            } else {
                vec![Ok(batch)]
            };
            Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                schema,
                futures::stream::iter(chunks),
            ))))
        }

        fn partition_size(&self, partition_id: usize) -> Result<usize> {
            Ok(self.partitions[partition_id].num_rows())
        }

        fn total_loss(&self) -> Option<f64> {
            None
        }

        fn plan_partition_window(
            &self,
            start_partition_id: usize,
            _max_decoded_bytes: usize,
        ) -> Result<ShufflePartitionWindowPlan> {
            let estimated_decoded_bytes = if start_partition_id == self.oversized_pid {
                // Deliberately exceeds limits.decoded_budget_bytes (1024)
                10_000
            } else {
                64
            };
            Ok(ShufflePartitionWindowPlan {
                partition_range: start_partition_id..start_partition_id + 1,
                estimated_decoded_bytes,
            })
        }

        async fn read_partition_window(
            &self,
            start_partition_id: usize,
            _max_decoded_bytes: usize,
        ) -> Result<ShufflePartitionWindow> {
            assert_ne!(
                start_partition_id, self.oversized_pid,
                "oversized FlatIndex singleton must bypass read_partition_window"
            );
            self.window_calls.fetch_add(1, Ordering::SeqCst);
            let data = self.read_partition(start_partition_id).await?;
            Ok(ShufflePartitionWindow {
                partition_range: start_partition_id..start_partition_id + 1,
                partitions: vec![ShufflePartition {
                    partition_id: start_partition_id,
                    data,
                }],
                materialized_decoded_bytes: Some(64),
            })
        }
    }

    /// `oversized_pid` 0 makes the streamed partition the first one written,
    /// so the auxiliary file's writer is created from a streamed batch rather
    /// than an ordinary one; `row_addr_identity` checks that either way the
    /// file names its identity column for the version it is stamped with.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_oversized_flat_singleton_bypasses_read_partition_window(
        #[values(0, 1)] oversized_pid: usize,
        #[values(false, true)] row_addr_identity: bool,
    ) {
        let dir = TempStrDir::default();
        let store = Storage::local();
        let index_dir = Path::from(dir.as_ref());

        let dim = 4usize;
        let make_part = |base_id: u64, rows: usize| {
            let ids = UInt64Array::from_iter_values(base_id..base_id + rows as u64);
            let vals = Float32Array::from_iter_values((0..rows * dim).map(|i| i as f32 * 0.25));
            let vecs = FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![
                lance_core::ROW_ID_FIELD.as_ref().clone(),
                Field::new(
                    lance_index::vector::flat::storage::FLAT_COLUMN,
                    vecs.data_type().clone(),
                    true,
                ),
            ]));
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(vecs)]).unwrap()
        };

        let sizes: Vec<usize> = (0..3)
            .map(|pid| {
                if pid == oversized_pid {
                    12
                } else {
                    4 - pid % 2
                }
            })
            .collect();
        let reader = Arc::new(PanicOnOversizedWindowReader {
            partitions: (0..3)
                .map(|pid| make_part(100 * pid as u64, sizes[pid]))
                .collect(),
            oversized_pid,
            window_calls: AtomicUsize::new(0),
            direct_read_called: AtomicBool::new(false),
        });

        let quantizer = FlatQuantizer::new(dim, DistanceType::L2);
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 3 * dim]),
            dim as i32,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);

        let limits = FreshPartitionBuildLimits {
            window_bytes: 512,
            decoded_budget_bytes: 1024,
            window_concurrency: 1,
            partition_concurrency: 1,
            max_entries: 2,
        };
        let identity_field =
            pipeline::segment_identity_field::<FlatIndex, FlatQuantizer>(row_addr_identity)
                .unwrap();
        let mut storage_fields = vec![identity_field.clone(), quantizer.field()];
        storage_fields.extend(quantizer.extra_fields());
        let stream_config = FreshFlatStreamConfig {
            spill_scope: None,
            store: store.clone(),
            storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
            format_version: ConcreteFileVersion::V2_1,
            transpose_codes: true,
            column: "vec".to_string(),
            quantizer: quantizer.clone(),
            identity_field: identity_field.clone(),
            storage_schema: Arc::new(ArrowSchema::new(storage_fields)),
            frag_reuse_index: None,
            memory_budget_bytes: limits.decoded_budget_bytes,
            spill_store: None,
        };
        let stream_oversized: OversizedPartitionStreamFn =
            Arc::new(move |r, pid| make_fresh_flat_stream_writer(r, pid, stream_config.clone()));

        let build_stream = build_fresh_partitions_windowed(
            reader.clone(),
            3,
            pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
                DistanceType::L2,
                quantizer.clone(),
                (),
                "vec".to_string(),
                None,
                None,
            ),
            limits,
            Some(stream_oversized),
        )
        .unwrap();

        let layout = pipeline::merge_layout::<FlatIndex, FlatQuantizer>(
            &quantizer,
            Some(&()),
            true,
            row_addr_identity,
        )
        .unwrap();
        let target = MergeTarget {
            store: &store,
            index_dir: &index_dir,
            format_version: ConcreteFileVersion::V2_1,
            distance_type: DistanceType::L2,
            transpose_codes: true,
            progress: Arc::new(lance_index::progress::NoopIndexBuildProgress),
            shuffle_loss: Some(None),
            write_pipeline_depth: 0,
            non_colocated_writer_cache_bytes: None,
        };
        merge_partitions(&ivf, target, layout, build_stream)
            .await
            .unwrap();

        assert!(
            reader.direct_read_called.load(Ordering::SeqCst),
            "oversized singleton should stream via read_partition"
        );
        assert_eq!(reader.window_calls.load(Ordering::SeqCst), 2);

        // Verify merged auxiliary file has all 19 rows in exact partition order.
        let store_arc = Arc::new(store);
        let sched = ScanScheduler::new(
            store_arc.clone(),
            SchedulerConfig::max_bandwidth(&store_arc),
        );
        let fh = sched
            .open_file(
                &index_dir.join(INDEX_AUXILIARY_FILE_NAME),
                &CachedFileSize::unknown(),
            )
            .await
            .unwrap();
        let file_reader = FileReader::try_open(
            fh,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(file_reader.num_rows(), sizes.iter().sum::<usize>() as u64);
        let identity = identity_field.name().as_str();
        assert_eq!(
            file_reader.schema().fields[0].name,
            identity,
            "the auxiliary file must name its identity column for its version"
        );
        let batches: Vec<RecordBatch> = file_reader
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
        let mut row_ids = Vec::new();
        for b in batches {
            row_ids.extend_from_slice(b[identity].as_primitive::<UInt64Type>().values());
        }
        let expected_ids: Vec<u64> = (0..3)
            .flat_map(|pid| 100 * pid as u64..100 * pid as u64 + sizes[pid] as u64)
            .collect();
        assert_eq!(row_ids, expected_ids);
    }

    fn make_rq_vector_batch(start_id: i32, n: usize, dim: usize, seed: u64) -> RecordBatch {
        let mut rng = StdRng::seed_from_u64(seed);
        let ids: Vec<i32> = (start_id..start_id + n as i32).collect();
        let vals: Vec<f32> = (0..n * dim).map(|_| rng.random::<f32>()).collect();
        let vec_arr =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vals), dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vec", vec_arr.data_type().clone(), false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int32Array::from(ids)),
                Arc::new(vec_arr),
            ],
        )
        .unwrap()
    }

    fn make_index_metadata(
        dataset: &Dataset,
        uuid: uuid::Uuid,
    ) -> lance_table::format::IndexMetadata {
        let field_id = dataset.schema().field("vec").unwrap().id;
        let mut frag_bm = roaring::RoaringBitmap::new();
        for f in dataset.fragments().iter() {
            frag_bm.insert(f.id as u32);
        }
        lance_table::format::IndexMetadata {
            uuid,
            name: "vec_rq5".to_string(),
            fields: vec![field_id],
            dataset_version: dataset.version().version,
            fragment_bitmap: Some(frag_bm),
            index_details: None,
            index_version: 2,
            created_at: None,
            base_id: None,
            files: None,
            metadata: Default::default(),
            clustering_id: None,
            covering_fields: vec![],
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    #[derive(Debug, PartialEq)]
    struct RqRowSnapshot {
        binary_code: Vec<u8>,
        blocked_ex_code: Vec<u8>,
        add_factor: u32,
        scale_factor: u32,
        error_factor: u32,
        ex_add_factor: u32,
        ex_scale_factor: u32,
    }

    async fn read_rq5_rows_by_addr(index: &Arc<dyn VectorIndex>) -> HashMap<u64, RqRowSnapshot> {
        let ivf_index = index
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .expect("expected IVFIndex<FlatIndex, RabitQuantizer>");
        let mut out = HashMap::new();
        for part_id in 0..ivf_index.ivf_model().num_partitions() {
            let storage = ivf_index
                .load_partition_storage(part_id, None)
                .await
                .unwrap();
            let packed = storage.metadata().packed;
            for batch in storage.to_batches().unwrap() {
                if batch.num_rows() == 0 {
                    continue;
                }
                let unpacked = if packed {
                    unpack_codes(batch[RABIT_CODE_COLUMN].as_fixed_size_list())
                } else {
                    batch[RABIT_CODE_COLUMN].as_fixed_size_list().clone()
                };
                let bin_w = unpacked.value_length() as usize;
                let bin_vals = unpacked
                    .values()
                    .as_primitive::<arrow_array::types::UInt8Type>()
                    .values();
                let ex_fsl = batch[RABIT_BLOCKED_EX_CODE_COLUMN].as_fixed_size_list();
                let ex_w = ex_fsl.value_length() as usize;
                let ex_vals = ex_fsl
                    .values()
                    .as_primitive::<arrow_array::types::UInt8Type>()
                    .values();

                let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
                let add_f = batch[ADD_FACTORS_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let scale_f = batch[SCALE_FACTORS_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let err_f = batch[ERROR_FACTORS_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let ex_add_f = batch[EX_ADD_FACTORS_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();
                let ex_scale_f = batch[EX_SCALE_FACTORS_COLUMN]
                    .as_primitive::<arrow_array::types::Float32Type>()
                    .values();

                for i in 0..batch.num_rows() {
                    out.insert(
                        row_ids[i],
                        RqRowSnapshot {
                            binary_code: bin_vals[i * bin_w..(i + 1) * bin_w].to_vec(),
                            blocked_ex_code: ex_vals[i * ex_w..(i + 1) * ex_w].to_vec(),
                            add_factor: add_f[i].to_bits(),
                            scale_factor: scale_f[i].to_bits(),
                            error_factor: err_f[i].to_bits(),
                            ex_add_factor: ex_add_f[i].to_bits(),
                            ex_scale_factor: ex_scale_f[i].to_bits(),
                        },
                    );
                }
            }
        }
        out
    }

    /// `row_addr_domain` builds the source segment in the row-address domain
    /// (stable row ids, opted in), so its auxiliary file names its identity
    /// `_rowaddr`, and the streamed remap has to read and write it under that
    /// name.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_remap_flat_rq5_unpacked_singleton_finalization(
        #[values(false, true)] row_addr_domain: bool,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 64usize;
        // 99 rows across 2 partitions -> non-32-multiple row counts.
        let batch = make_rq_vector_batch(0, 99, dim, 4538);
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: row_addr_domain,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if row_addr_domain {
            dataset
                .update_config([(
                    crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                    "true",
                )])
                .await
                .unwrap();
        }
        let index_version = if row_addr_domain {
            lance_index::VECTOR_ROW_ADDR_DOMAIN_VERSION as i32
        } else {
            2
        };

        // Build an UNPACKED row-major RQ5 segment (matching Sophon single-intermediate output).
        let raw_uuid = uuid::Uuid::new_v4();
        let raw_dir = dataset.indices_dir().join(raw_uuid.to_string());
        let ivf_params = IvfBuildParams::new(2);
        let rq_params = RQBuildParams::new(5);
        let mut builder = IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            raw_dir,
            DistanceType::L2,
            Box::new(lance_index::vector::v3::shuffler::IvfShuffler::new(
                dataset.indices_dir().join("tmp_shuf"),
                2,
            )),
            Some(ivf_params),
            Some(rq_params),
            (),
            None,
        )
        .unwrap();
        builder.with_transpose(false);
        builder.build().await.unwrap();

        let mut raw_meta = make_index_metadata(&dataset, raw_uuid);
        raw_meta.index_version = index_version;
        let raw_index = dataset
            .open_vector_index_from_metadata("vec", &raw_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        let expected_rows = read_rq5_rows_by_addr(&raw_index).await;
        assert_eq!(expected_rows.len(), 99);

        // Finalize via exact `finalize_rq_segment` identity remap path, forcing
        // the streaming threshold to 0 and asserting the streaming writer runs
        // for every non-empty storage partition.
        let non_empty_parts = (0..raw_index.ivf_model().num_partitions())
            .filter(|&pid| raw_index.partition_size(pid) > 0)
            .count();
        assert!(non_empty_parts > 0);
        let streamed_count = Arc::new(AtomicUsize::new(0));
        let packed_uuid = uuid::Uuid::new_v4();
        let packed_dir = dataset.indices_dir().join(packed_uuid.to_string());
        IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
            dataset.clone(),
            "vec".to_string(),
            packed_dir,
            raw_index,
        )
        .unwrap()
        .remap_with_stream_threshold(
            RowAddrTranslator::sync(RowAddrRemap::empty()),
            None,
            Some(0),
            Some(Arc::clone(&streamed_count)),
        )
        .await
        .unwrap();
        assert_eq!(
            streamed_count.load(Ordering::SeqCst),
            non_empty_parts,
            "every non-empty partition must enter the streaming RQ remap writer"
        );

        // Reopened under the version its source carried: the open refuses a
        // file whose identity column disagrees with it.
        let mut packed_meta = make_index_metadata(&dataset, packed_uuid);
        packed_meta.index_version = index_version;
        let packed_index = dataset
            .open_vector_index_from_metadata("vec", &packed_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        let packed_ivf = packed_index
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert!(
            packed_ivf.storage().metadata().packed,
            "finalized RQ5 segment must be packed"
        );
        let actual_rows = read_rq5_rows_by_addr(&packed_index).await;
        assert_eq!(actual_rows.len(), 99);
        assert_eq!(actual_rows, expected_rows);
    }

    #[tokio::test]
    async fn test_remap_flat_rq5_v1_translate_moved_and_deleted_with_empty_mapping() {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 64usize;

        // Write 2 fragments (50 rows + 49 rows = 99 rows total, non-32-multiple).
        let b0 = make_rq_vector_batch(0, 50, dim, 101);
        let b1 = make_rq_vector_batch(50, 49, dim, 202);
        let schema = b0.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(b0)], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(b1)], schema), None)
            .await
            .unwrap();

        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(2),
            RQBuildParams::new(5),
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_rq5".into()),
                &params,
                true,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        let idx_meta = indices
            .iter()
            .find(|m| m.name == "vec_rq5")
            .unwrap()
            .clone();

        // Snapshot logical id -> (old_addr, rq_row_snapshot) before deletion/compaction.
        let pre_rows = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let pre_ids = pre_rows["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values();
        let pre_addrs = pre_rows[ROW_ID].as_primitive::<UInt64Type>().values();
        let addr_to_logical: HashMap<u64, i32> = pre_addrs
            .iter()
            .copied()
            .zip(pre_ids.iter().copied())
            .collect();

        let pre_index = dataset
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let pre_snapshots = read_rq5_rows_by_addr(&pre_index).await;
        let logical_to_snapshot: HashMap<i32, RqRowSnapshot> = pre_snapshots
            .into_iter()
            .map(|(addr, snap)| (addr_to_logical[&addr], snap))
            .collect();
        assert_eq!(logical_to_snapshot.len(), 99);

        // Delete 1 row (id = 8) and run tagged deferred compaction (moves rows into new fragments
        // and installs V1Translate batch_remapper with frag_reuse_index cleared).
        dataset.delete("id = 8").await.unwrap();
        let old_fragments = dataset.fragments().clone();
        let frag_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
        let (transition, new_fragments) =
            crate::index::frag_reuse_reader::tests::prepare_partition(&dataset, &frag_ids, 10)
                .await;
        let fri = crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: old_fragments.as_ref().clone(),
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(fri),
            },
            None,
        );
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();

        let post_meta = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|m| m.uuid == idx_meta.uuid)
            .unwrap()
            .clone();
        let resolved = open_row_id_remapping(&dataset, &post_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            matches!(resolved, Some((_, ResolvedRemapping::V1Translate { .. }))),
            "expected V1Translate remapping after tagged deferred compaction"
        );

        // Capture new row addresses after compaction.
        let post_rows = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let post_ids = post_rows["id"]
            .as_primitive::<arrow_array::types::Int32Type>()
            .values();
        let post_addrs = post_rows[ROW_ID].as_primitive::<UInt64Type>().values();
        let post_logical_to_addr: HashMap<i32, u64> = post_ids
            .iter()
            .copied()
            .zip(post_addrs.iter().copied())
            .collect();
        assert_eq!(post_logical_to_addr.len(), 98);
        assert!(!post_logical_to_addr.contains_key(&8));

        // Open the packed RQ5 segment with V1Translate active and remap with an EMPTY caller mapping,
        // forcing the streaming writer (`Some(0)`) and asserting it actually executes to prove
        // V1Translate batch_remapper composition.
        let v1_index = dataset
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let non_empty_parts = (0..v1_index.ivf_model().num_partitions())
            .filter(|&pid| v1_index.partition_size(pid) > 0)
            .count();
        assert!(non_empty_parts > 0);
        let streamed_count = Arc::new(AtomicUsize::new(0));
        let out_uuid = uuid::Uuid::new_v4();
        let out_dir = dataset.indices_dir().join(out_uuid.to_string());
        IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
            dataset.clone(),
            "vec".to_string(),
            out_dir.clone(),
            v1_index,
        )
        .unwrap()
        .remap_with_stream_threshold(
            RowAddrTranslator::sync(RowAddrRemap::empty()),
            None,
            Some(0),
            Some(Arc::clone(&streamed_count)),
        )
        .await
        .unwrap();
        assert_eq!(
            streamed_count.load(Ordering::SeqCst),
            non_empty_parts,
            "every non-empty V1Translate partition must enter the streaming RQ remap writer"
        );

        // Read the raw remapped auxiliary.idx file directly (ZERO V1Translate / FRI layer)
        // to prove persisted row IDs are already translated to post-compaction addresses and
        // deleted row 8 was dropped on write.
        let store = dataset.storage(None).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let aux_path = out_dir.join(INDEX_AUXILIARY_FILE_NAME);
        let aux_reader = FileReader::try_open(
            sched
                .open_file(&aux_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let ivf_idx: u32 = aux_reader
            .metadata()
            .file_schema
            .metadata
            .get(lance_index::vector::ivf::storage::IVF_METADATA_KEY)
            .unwrap()
            .parse()
            .unwrap();
        let ivf_pb = prost::Message::decode(aux_reader.read_global_buffer(ivf_idx).await.unwrap())
            .map(|m: lance_index::pb::Ivf| m)
            .unwrap();
        let mut remapped_rows = HashMap::new();
        let mut offset = 0usize;
        for &len_u32 in &ivf_pb.lengths {
            let len = len_u32 as usize;
            if len == 0 {
                continue;
            }
            let batches: Vec<RecordBatch> = aux_reader
                .read_stream(
                    ReadBatchParams::Range(offset..offset + len),
                    u32::MAX,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let schema = batches[0].schema();
            let batch = arrow::compute::concat_batches(&schema, batches.iter()).unwrap();
            let unpacked = unpack_codes(batch[RABIT_CODE_COLUMN].as_fixed_size_list());
            let bin_w = unpacked.value_length() as usize;
            let bin_vals = unpacked
                .values()
                .as_primitive::<arrow_array::types::UInt8Type>()
                .values();
            let ex_fsl = batch[RABIT_BLOCKED_EX_CODE_COLUMN].as_fixed_size_list();
            let ex_w = ex_fsl.value_length() as usize;
            let ex_vals = ex_fsl
                .values()
                .as_primitive::<arrow_array::types::UInt8Type>()
                .values();
            let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
            let add_f = batch[ADD_FACTORS_COLUMN]
                .as_primitive::<arrow_array::types::Float32Type>()
                .values();
            let scale_f = batch[SCALE_FACTORS_COLUMN]
                .as_primitive::<arrow_array::types::Float32Type>()
                .values();
            let err_f = batch[ERROR_FACTORS_COLUMN]
                .as_primitive::<arrow_array::types::Float32Type>()
                .values();
            let ex_add_f = batch[EX_ADD_FACTORS_COLUMN]
                .as_primitive::<arrow_array::types::Float32Type>()
                .values();
            let ex_scale_f = batch[EX_SCALE_FACTORS_COLUMN]
                .as_primitive::<arrow_array::types::Float32Type>()
                .values();
            for i in 0..batch.num_rows() {
                remapped_rows.insert(
                    row_ids[i],
                    RqRowSnapshot {
                        binary_code: bin_vals[i * bin_w..(i + 1) * bin_w].to_vec(),
                        blocked_ex_code: ex_vals[i * ex_w..(i + 1) * ex_w].to_vec(),
                        add_factor: add_f[i].to_bits(),
                        scale_factor: scale_f[i].to_bits(),
                        error_factor: err_f[i].to_bits(),
                        ex_add_factor: ex_add_f[i].to_bits(),
                        ex_scale_factor: ex_scale_f[i].to_bits(),
                    },
                );
            }
            offset += len;
        }
        assert_eq!(remapped_rows.len(), 98);
        for (logical_id, new_addr) in &post_logical_to_addr {
            let actual = remapped_rows.get(new_addr).unwrap_or_else(|| {
                panic!("moved row id={logical_id} missing at new address {new_addr}")
            });
            assert_eq!(
                actual, &logical_to_snapshot[logical_id],
                "codes/factors corrupted for moved row id={logical_id}"
            );
        }
        // Explicitly confirm the deleted row's old address is absent.
        let deleted_old_addr = pre_addrs
            .iter()
            .copied()
            .zip(pre_ids.iter().copied())
            .find(|&(_, id)| id == 8)
            .unwrap()
            .0;
        assert!(
            !remapped_rows.contains_key(&deleted_old_addr)
                || post_logical_to_addr
                    .values()
                    .any(|&a| a == deleted_old_addr),
            "deleted row 8 must not remain in remapped output"
        );
    }

    #[test]
    fn test_flat_rq_remap_stream_threshold_preserves_small_partition_concurrency() {
        // Uncapped 16-way remap: 256 MiB / 16 = 16 MiB per slot -> ordinary small
        // partitions load concurrently, while skewed >16 MiB partitions stream.
        assert_eq!(
            flat_rq_remap_stream_threshold_bytes(None, 16),
            16 * 1024 * 1024
        );
        // Tight 384 MiB cgroup (concurrency = 1, window = 48 MiB): capped at
        // window / 2 = 24 MiB so oversized skewed partitions stream safely.
        assert_eq!(
            flat_rq_remap_stream_threshold_bytes(Some(384 * 1024 * 1024), 1),
            24 * 1024 * 1024
        );
    }

    #[tokio::test]
    async fn test_fresh_rq1_rejects_precomputed_rq5_ex_codes_both_sides_of_threshold() {
        use lance_index::vector::bq::storage::{
            RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, rabit_binary_code_field,
            rabit_ex_code_field,
        };
        use lance_index::vector::bq::transform::{
            ADD_FACTORS_FIELD, ERROR_FACTORS_FIELD, EX_ADD_FACTORS_FIELD, EX_SCALE_FACTORS_FIELD,
            SCALE_FACTORS_FIELD,
        };
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;

        let dim = 64usize;
        let num_rows = 40usize;
        let bin_bytes = dim / 8;
        let ex_field = rabit_ex_code_field(dim, 5).unwrap().unwrap();
        let ex_bytes = match ex_field.data_type() {
            DataType::FixedSizeList(_, w) => *w as usize,
            _ => unreachable!(),
        };

        // Precomputed RQ5 batch containing `__rq_code` + `__blocked_ex_codes` + ex-factors.
        let rq5_schema = Arc::new(ArrowSchema::new(vec![
            lance_core::ROW_ID_FIELD.as_ref().clone(),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            rabit_binary_code_field(dim),
            ADD_FACTORS_FIELD.clone(),
            SCALE_FACTORS_FIELD.clone(),
            ERROR_FACTORS_FIELD.clone(),
            ex_field,
            EX_ADD_FACTORS_FIELD.clone(),
            EX_SCALE_FACTORS_FIELD.clone(),
        ]));
        let rq5_batch = RecordBatch::try_new(
            rq5_schema,
            vec![
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)),
                Arc::new(UInt32Array::from(vec![0u32; num_rows])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        arrow_array::UInt8Array::from(vec![0u8; num_rows * bin_bytes]),
                        bin_bytes as i32,
                    )
                    .unwrap(),
                ),
                Arc::new(Float32Array::from(vec![0.0f32; num_rows])),
                Arc::new(Float32Array::from(vec![1.0f32; num_rows])),
                Arc::new(Float32Array::from(vec![0.0f32; num_rows])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        arrow_array::UInt8Array::from(vec![0u8; num_rows * ex_bytes]),
                        ex_bytes as i32,
                    )
                    .unwrap(),
                ),
                Arc::new(Float32Array::from(vec![0.0f32; num_rows])),
                Arc::new(Float32Array::from(vec![1.0f32; num_rows])),
            ],
        )
        .unwrap();
        assert!(rq5_batch.column_by_name(RABIT_CODE_COLUMN).is_some());
        assert!(
            rq5_batch
                .column_by_name(RABIT_BLOCKED_EX_CODE_COLUMN)
                .is_some()
        );

        let rq1_quantizer = RabitQuantizer::new::<arrow_array::types::Float32Type>(1, dim as i32);
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);

        // Test BOTH sides of the streaming threshold:
        // - `ordinary_below_threshold`: large decoded_budget_bytes -> ordinary `Built` path
        // - `streamed_above_threshold`: tiny decoded_budget_bytes -> oversized `Streamed` path
        for (label, decoded_budget_bytes, expect_streamed) in [
            ("ordinary_below_threshold", 64 * 1024 * 1024usize, false),
            ("streamed_above_threshold", 64usize, true),
        ] {
            let dir = TempStrDir::default();
            let store = Storage::local();
            let index_dir = Path::from(dir.as_ref()).join(format!("idx_{label}"));
            let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
            let reader: Arc<dyn ShuffleReader> = Arc::from(
                shuffler
                    .shuffle(Box::new(RecordBatchStreamAdapter::new(
                        rq5_batch.schema(),
                        futures::stream::iter(vec![Ok(rq5_batch.clone())]),
                    )))
                    .await
                    .unwrap(),
            );

            let limits = FreshPartitionBuildLimits {
                window_bytes: decoded_budget_bytes,
                decoded_budget_bytes,
                window_concurrency: 1,
                partition_concurrency: 1,
                max_entries: 2,
            };
            let mut storage_fields = vec![lance_core::ROW_ID_FIELD.clone(), rq1_quantizer.field()];
            storage_fields.extend(rq1_quantizer.extra_fields());
            let stream_config = FreshFlatStreamConfig {
                spill_scope: None,
                store: store.clone(),
                storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes: true,
                column: "vec".to_string(),
                quantizer: rq1_quantizer.clone(),
                identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
                storage_schema: Arc::new(ArrowSchema::new(storage_fields)),
                frag_reuse_index: None,
                memory_budget_bytes: limits.decoded_budget_bytes,
                spill_store: None,
            };
            let stream_called = Arc::new(AtomicBool::new(false));
            let stream_called_flag = Arc::clone(&stream_called);
            let stream_oversized: OversizedPartitionStreamFn = Arc::new(move |r, pid| {
                stream_called_flag.store(true, Ordering::SeqCst);
                make_fresh_flat_stream_writer(r, pid, stream_config.clone())
            });

            let build_stream = build_fresh_partitions_windowed(
                reader,
                1,
                pipeline::build_partition_fn::<FlatIndex, RabitQuantizer>(
                    DistanceType::L2,
                    rq1_quantizer.clone(),
                    (),
                    "vec".to_string(),
                    None,
                    None,
                ),
                limits,
                Some(stream_oversized),
            )
            .unwrap();

            let layout = pipeline::merge_layout::<FlatIndex, RabitQuantizer>(
                &rq1_quantizer,
                Some(&()),
                true,
                false,
            )
            .unwrap();
            let target = MergeTarget {
                store: &store,
                index_dir: &index_dir,
                format_version: ConcreteFileVersion::V2_1,
                distance_type: DistanceType::L2,
                transpose_codes: true,
                progress: lance_index::progress::noop_progress(),
                shuffle_loss: Some(None),
                write_pipeline_depth: 0,
                non_colocated_writer_cache_bytes: None,
            };
            let err = merge_partitions(&ivf, target, layout, build_stream)
                .await
                .expect_err(&format!(
                    "{label}: 1-bit RQ build must reject precomputed RQ5 ex-code columns"
                ));
            assert_eq!(
                stream_called.load(Ordering::SeqCst),
                expect_streamed,
                "{label}: unexpected path selection"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("ex-code columns"),
                "{label}: expected ex-code mismatch error, got: {msg}"
            );
        }

        // Also verify a non-multiple-of-8 rotated dimension (dim = 12 with 2-byte
        // precomputed codes) is rejected identically on both sides of the threshold.
        let bad_dim = 12usize;
        let bad_bin_bytes = bad_dim.div_ceil(8); // 2 bytes
        let bad_rq1_quantizer =
            RabitQuantizer::new::<arrow_array::types::Float32Type>(1, bad_dim as i32);
        let bad_centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; bad_dim]),
            bad_dim as i32,
        )
        .unwrap();
        let bad_ivf = IvfModel::new(bad_centroids, None);
        let bad_schema = Arc::new(ArrowSchema::new(vec![
            lance_core::ROW_ID_FIELD.as_ref().clone(),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            rabit_binary_code_field(bad_dim),
            ADD_FACTORS_FIELD.clone(),
            SCALE_FACTORS_FIELD.clone(),
            ERROR_FACTORS_FIELD.clone(),
        ]));
        let bad_batch = RecordBatch::try_new(
            bad_schema,
            vec![
                Arc::new(UInt64Array::from_iter_values(0..num_rows as u64)),
                Arc::new(UInt32Array::from(vec![0u32; num_rows])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        arrow_array::UInt8Array::from(vec![0u8; num_rows * bad_bin_bytes]),
                        bad_bin_bytes as i32,
                    )
                    .unwrap(),
                ),
                Arc::new(Float32Array::from(vec![0.0f32; num_rows])),
                Arc::new(Float32Array::from(vec![1.0f32; num_rows])),
                Arc::new(Float32Array::from(vec![0.0f32; num_rows])),
            ],
        )
        .unwrap();

        for (label, decoded_budget_bytes, expect_streamed) in [
            (
                "dim12_ordinary_below_threshold",
                64 * 1024 * 1024usize,
                false,
            ),
            ("dim12_streamed_above_threshold", 64usize, true),
        ] {
            let dir = TempStrDir::default();
            let store = Storage::local();
            let index_dir = Path::from(dir.as_ref()).join(format!("idx_{label}"));
            let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
            let reader: Arc<dyn ShuffleReader> = Arc::from(
                shuffler
                    .shuffle(Box::new(RecordBatchStreamAdapter::new(
                        bad_batch.schema(),
                        futures::stream::iter(vec![Ok(bad_batch.clone())]),
                    )))
                    .await
                    .unwrap(),
            );
            let limits = FreshPartitionBuildLimits {
                window_bytes: decoded_budget_bytes,
                decoded_budget_bytes,
                window_concurrency: 1,
                partition_concurrency: 1,
                max_entries: 2,
            };
            let mut storage_fields =
                vec![lance_core::ROW_ID_FIELD.clone(), bad_rq1_quantizer.field()];
            storage_fields.extend(bad_rq1_quantizer.extra_fields());
            let stream_config = FreshFlatStreamConfig {
                spill_scope: None,
                store: store.clone(),
                storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes: true,
                column: "vec".to_string(),
                quantizer: bad_rq1_quantizer.clone(),
                identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
                storage_schema: Arc::new(ArrowSchema::new(storage_fields)),
                frag_reuse_index: None,
                memory_budget_bytes: limits.decoded_budget_bytes,
                spill_store: None,
            };
            let stream_called = Arc::new(AtomicBool::new(false));
            let stream_called_flag = Arc::clone(&stream_called);
            let stream_oversized: OversizedPartitionStreamFn = Arc::new(move |r, pid| {
                stream_called_flag.store(true, Ordering::SeqCst);
                make_fresh_flat_stream_writer(r, pid, stream_config.clone())
            });
            let build_stream = build_fresh_partitions_windowed(
                reader,
                1,
                pipeline::build_partition_fn::<FlatIndex, RabitQuantizer>(
                    DistanceType::L2,
                    bad_rq1_quantizer.clone(),
                    (),
                    "vec".to_string(),
                    None,
                    None,
                ),
                limits,
                Some(stream_oversized),
            )
            .unwrap();
            let layout = pipeline::merge_layout::<FlatIndex, RabitQuantizer>(
                &bad_rq1_quantizer,
                Some(&()),
                true,
                false,
            )
            .unwrap();
            let target = MergeTarget {
                store: &store,
                index_dir: &index_dir,
                format_version: ConcreteFileVersion::V2_1,
                distance_type: DistanceType::L2,
                transpose_codes: true,
                progress: lance_index::progress::noop_progress(),
                shuffle_loss: Some(None),
                write_pipeline_depth: 0,
                non_colocated_writer_cache_bytes: None,
            };
            let err = merge_partitions(&bad_ivf, target, layout, build_stream)
                .await
                .expect_err(&format!(
                    "{label}: dim=12 RQ build must be rejected identically"
                ));
            assert_eq!(
                stream_called.load(Ordering::SeqCst),
                expect_streamed,
                "{label}: unexpected path selection"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("divisible by 8"),
                "{label}: expected divisible-by-8 error, got: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn test_remap_rq_null_row_id_batch_boundary_invariance() {
        use lance_index::vector::storage::IvfQuantizationStorage;

        let dir = TempStrDir::default();
        let store = Arc::new(Storage::local());
        let dim = 64usize;
        let quantizer = RabitQuantizer::new::<arrow_array::types::Float32Type>(1, dim as i32);
        let mut rq_meta = quantizer.metadata(None);
        let mut storage_fields = vec![lance_core::ROW_ID_FIELD.clone(), quantizer.field()];
        storage_fields.extend(quantizer.extra_fields());
        let storage_schema = Arc::new(ArrowSchema::new(storage_fields));

        let make_rq1_chunk = |vals: &[Option<u64>]| -> RecordBatch {
            let n = vals.len();
            let mut raw_ids = Vec::with_capacity(n);
            let mut nulls = NullBufferBuilder::new(n);
            for opt in vals {
                match opt {
                    Some(v) => {
                        raw_ids.push(*v);
                        nulls.append_non_null();
                    }
                    None => {
                        // Backing buffer value `0` must never become valid row address 0.
                        raw_ids.push(0);
                        nulls.append_null();
                    }
                }
            }
            let row_ids = Arc::new(UInt64Array::new(
                ScalarBuffer::from(raw_ids),
                nulls.finish(),
            ));
            let code_bytes = dim / 8;
            let codes = Arc::new(
                FixedSizeListArray::try_new_from_values(
                    arrow_array::UInt8Array::from(vec![0x5Au8; n * code_bytes]),
                    code_bytes as i32,
                )
                .unwrap(),
            );
            let mut cols: Vec<arrow_array::ArrayRef> = vec![row_ids, codes];
            for field in storage_schema.fields().iter().skip(2) {
                assert_eq!(field.data_type(), &DataType::Float32);
                cols.push(Arc::new(Float32Array::from(vec![1.0f32; n])));
            }
            RecordBatch::try_new(storage_schema.clone(), cols).unwrap()
        };

        // Write a tiny empty auxiliary file so we can open an `IvfQuantizationStorage`
        // with NO active remapper (the exact path that routes directly to caller mapping).
        let dummy_aux = Path::from(dir.as_ref()).join("dummy_rq_aux.lance");
        let mut dummy_writer = file_versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&dummy_aux).await.unwrap(),
            Schema::try_from(storage_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        use lance_index::vector::quantizer::QuantizerMetadata;
        if let Some(extra) = rq_meta.extra_metadata().unwrap() {
            let extra_pos = dummy_writer.add_global_buffer(extra).await.unwrap();
            rq_meta.set_buffer_index(extra_pos);
        }
        let meta_json = serde_json::to_string(&rq_meta).unwrap();
        dummy_writer.add_schema_metadata(
            lance_index::vector::storage::STORAGE_METADATA_KEY,
            serde_json::to_string(&vec![meta_json]).unwrap(),
        );
        dummy_writer.add_schema_metadata(
            lance_index::vector::DISTANCE_TYPE_KEY,
            DistanceType::L2.to_string(),
        );
        let ivf_proto = lance_index::pb::Ivf::default();
        let pos = dummy_writer
            .add_global_buffer(prost::Message::encode_to_vec(&ivf_proto).into())
            .await
            .unwrap();
        dummy_writer.add_schema_metadata(
            lance_index::vector::ivf::storage::IVF_METADATA_KEY,
            pos.to_string(),
        );
        dummy_writer.finish().await.unwrap();

        let sched = lance_io::scheduler::ScanScheduler::new(
            store.clone(),
            lance_io::scheduler::SchedulerConfig::max_bandwidth(&store),
        );
        let reader = lance_file::reader::FileReader::try_open(
            sched
                .open_file(&dummy_aux, &lance_io::utils::CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            lance_file::reader::FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let storage = IvfQuantizationStorage::<RabitQuantizer>::try_new(reader, None)
            .await
            .unwrap();

        // Caller mapping maps `7 -> 8` AND also maps `0 -> 99` (to verify null slot
        // with backing value 0 is neither materialized as 0 nor remapped to 99).
        let mut map = HashMap::new();
        map.insert(7u64, Some(8u64));
        map.insert(0u64, Some(99u64));
        let translator = RowAddrTranslator::sync(RowAddrRemap::direct(map));

        let run_case = |label: &str, chunks: Vec<RecordBatch>| {
            let store = store.clone();
            let dir_str = dir.as_ref().to_string();
            let storage_schema = storage_schema.clone();
            let storage = &storage;
            let translator = &translator;
            let label = label.to_string();
            async move {
                let out_path = Path::from(dir_str.as_str()).join(format!("out_{label}.lance"));
                let mut fw = file_versions::create_writer(
                    ConcreteFileVersion::V2_1,
                    store.create(&out_path).await.unwrap(),
                    Schema::try_from(storage_schema.as_ref()).unwrap(),
                    FileWriterOptions::default(),
                )
                .unwrap();
                let mut rq_writer =
                    StreamingRqPartitionWriter::new(storage_schema.clone(), dim, 1, 32);
                for chunk in chunks {
                    process_remap_rq_chunk(
                        storage,
                        translator,
                        None,
                        &lance_core::ROW_ID_FIELD,
                        chunk,
                        &mut rq_writer,
                        &mut fw,
                    )
                    .await
                    .unwrap();
                }
                assert_eq!(rq_writer.finish(&mut fw).await.unwrap(), 1, "{label}: rows");
                fw.finish().await.unwrap();

                let sched = lance_io::scheduler::ScanScheduler::new(
                    store.clone(),
                    lance_io::scheduler::SchedulerConfig::max_bandwidth(&store),
                );
                let reader = lance_file::reader::FileReader::try_open(
                    sched
                        .open_file(&out_path, &lance_io::utils::CachedFileSize::unknown())
                        .await
                        .unwrap(),
                    None,
                    Arc::default(),
                    &LanceCache::no_cache(),
                    lance_file::reader::FileReaderOptions::default(),
                )
                .await
                .unwrap();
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
                arrow::compute::concat_batches(&storage_schema, batches.iter()).unwrap()
            }
        };

        let combined_out = run_case("single_batch", vec![make_rq1_chunk(&[None, Some(7)])]).await;
        let split_out = run_case(
            "split_batches",
            vec![make_rq1_chunk(&[None]), make_rq1_chunk(&[Some(7)])],
        )
        .await;

        for (label, out) in [
            ("single_batch", &combined_out),
            ("split_batches", &split_out),
        ] {
            let ids = out[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.len(), 1, "{label}: null row must be dropped");
            assert_eq!(ids.null_count(), 0, "{label}: null_count");
            assert_eq!(ids.value(0), 8, "{label}: surviving row must remap 7 -> 8");
        }
        assert_eq!(
            combined_out[ROW_ID].as_ref(),
            split_out[ROW_ID].as_ref(),
            "single-batch and split-batch RQ streaming remap must produce identical _rowid arrays"
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn test_oversized_flat_partition_zero_preserves_writer_options() {
        struct MultiBatchShuffleReader {
            schema: Arc<ArrowSchema>,
            partitions: Vec<Vec<RecordBatch>>,
        }

        #[lance_derive::async_trait]
        impl ShuffleReader for MultiBatchShuffleReader {
            async fn read_partition(
                &self,
                partition_id: usize,
            ) -> Result<Option<Box<dyn RecordBatchStream + Unpin + 'static>>> {
                let batches = self
                    .partitions
                    .get(partition_id)
                    .cloned()
                    .unwrap_or_default();
                if batches.is_empty() {
                    return Ok(None);
                }
                Ok(Some(Box::new(RecordBatchStreamAdapter::new(
                    self.schema.clone(),
                    futures::stream::iter(batches.into_iter().map(Ok)),
                ))))
            }

            fn plan_partition_window(
                &self,
                start_partition_id: usize,
                _max_decoded_bytes: usize,
            ) -> Result<ShufflePartitionWindowPlan> {
                let estimated_decoded_bytes = if start_partition_id == 0 { 10_000 } else { 64 };
                Ok(ShufflePartitionWindowPlan {
                    partition_range: start_partition_id..start_partition_id + 1,
                    estimated_decoded_bytes,
                })
            }

            async fn read_partition_window(
                &self,
                start_partition_id: usize,
                _max_decoded_bytes: usize,
            ) -> Result<ShufflePartitionWindow> {
                let data = self.read_partition(start_partition_id).await?;
                Ok(ShufflePartitionWindow {
                    partition_range: start_partition_id..start_partition_id + 1,
                    partitions: vec![ShufflePartition {
                        partition_id: start_partition_id,
                        data,
                    }],
                    materialized_decoded_bytes: Some(64),
                })
            }

            fn partition_size(&self, partition_id: usize) -> Result<usize> {
                Ok(self
                    .partitions
                    .get(partition_id)
                    .map(|bs| bs.iter().map(RecordBatch::num_rows).sum())
                    .unwrap_or(0))
            }

            fn total_loss(&self) -> Option<f64> {
                None
            }
        }

        let dir = TempStrDir::default();
        let store = Storage::local();
        let store_arc = Arc::new(store.clone());
        let dim = 32usize;
        let quantizer = FlatQuantizer::new(dim, DistanceType::L2);
        let mut storage_fields = vec![lance_core::ROW_ID_FIELD.clone(), quantizer.field()];
        storage_fields.extend(quantizer.extra_fields());
        let storage_schema = Arc::new(ArrowSchema::new(storage_fields));

        // Partition 0 is oversized (120 rows across 3 distinct batches of ~5 KiB each)
        // and partition 1 is ordinary (4 rows) so streaming initializes `storage_writer`
        // from `None` on partition 0.
        let shuffle_schema = Arc::new(ArrowSchema::new(vec![
            lance_core::ROW_ID_FIELD.clone(),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
        ]));
        let make_shuffle_batch = |part_id: u32, start_id: u64, n: usize| -> RecordBatch {
            let row_ids = UInt64Array::from_iter_values(start_id..start_id + n as u64);
            let part_ids = arrow_array::UInt32Array::from(vec![part_id; n]);
            let vecs = FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![1.0f32; n * dim]),
                dim as i32,
            )
            .unwrap();
            RecordBatch::try_new(
                shuffle_schema.clone(),
                vec![Arc::new(row_ids), Arc::new(part_ids), Arc::new(vecs)],
            )
            .unwrap()
        };

        let reader: Arc<dyn ShuffleReader> = Arc::new(MultiBatchShuffleReader {
            schema: shuffle_schema.clone(),
            partitions: vec![
                vec![
                    make_shuffle_batch(0, 0, 40),
                    make_shuffle_batch(0, 40, 40),
                    make_shuffle_batch(0, 80, 40),
                ],
                vec![make_shuffle_batch(1, 1000, 4)],
            ],
        });

        // 1. Directly verify `make_fresh_flat_stream_writer` honors `writer_options`
        //    when `storage_writer` starts as `None` (oversized partition 0): a 1 KiB
        //    `data_cache_bytes` cap flushes each ~5 KiB batch into its own page,
        //    whereas default (8 MiB/col) buffers all 3 batches into 1 page.
        let mut page_counts = Vec::new();
        for (label, data_cache_bytes) in [("default", None), ("capped_1k", Some(1024u64))] {
            let aux_path = Path::from(dir.as_ref()).join(format!("p0_{label}.lance"));
            let cfg = FreshFlatStreamConfig {
                spill_scope: None,
                store: store.clone(),
                storage_path: aux_path.clone(),
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes: false,
                column: "vec".to_string(),
                quantizer: quantizer.clone(),
                identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
                storage_schema: storage_schema.clone(),
                frag_reuse_index: None,
                memory_budget_bytes: 16 * 1024,
                spill_store: None,
            };
            let writer_fn = make_fresh_flat_stream_writer(reader.clone(), 0, cfg);
            let opts = FileWriterOptions {
                data_cache_bytes,
                ..Default::default()
            };
            let (mut sw, written, _) = writer_fn(None, false, opts).await.unwrap();
            assert_eq!(written, 120, "{label}: partition 0 row count");
            sw.take().unwrap().finish().await.unwrap();

            let sched = ScanScheduler::new(
                store_arc.clone(),
                SchedulerConfig::max_bandwidth(&store_arc),
            );
            let fr = lance_file::reader::FileReader::try_open(
                sched
                    .open_file(&aux_path, &lance_io::utils::CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                lance_file::reader::FileReaderOptions::default(),
            )
            .await
            .unwrap();
            // Column 1 is the `flat` vector column (~5 KiB per 40-row batch).
            page_counts.push(fr.metadata().column_metadatas[1].pages.len());
        }
        assert!(
            page_counts[1] > page_counts[0],
            "oversized partition 0 must honor FileWriterOptions.data_cache_bytes (default pages={}, capped pages={})",
            page_counts[0],
            page_counts[1]
        );

        // 2. End-to-end `merge_partitions` where partition 0 itself is oversized (so
        //    streaming initializes `storage_writer` from `None`) and partition 1 reuses it.
        let index_dir = Path::from(dir.as_ref()).join("p0_oversized_merge");
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 2 * dim]),
            dim as i32,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);
        let limits = FreshPartitionBuildLimits {
            window_bytes: 1024,
            decoded_budget_bytes: 1024,
            window_concurrency: 1,
            partition_concurrency: 1,
            max_entries: 2,
        };
        let stream_config = FreshFlatStreamConfig {
            spill_scope: None,
            store: store.clone(),
            storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
            format_version: ConcreteFileVersion::V2_1,
            transpose_codes: false,
            column: "vec".to_string(),
            quantizer: quantizer.clone(),
            identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
            storage_schema: storage_schema.clone(),
            frag_reuse_index: None,
            memory_budget_bytes: limits.decoded_budget_bytes,
            spill_store: None,
        };
        let streamed_pids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let streamed_pids_cb = Arc::clone(&streamed_pids);
        let stream_oversized: OversizedPartitionStreamFn = Arc::new(move |r, pid| {
            streamed_pids_cb.lock().unwrap().push(pid);
            make_fresh_flat_stream_writer(r, pid, stream_config.clone())
        });
        let build_stream = build_fresh_partitions_windowed(
            reader,
            2,
            pipeline::build_partition_fn::<FlatIndex, FlatQuantizer>(
                DistanceType::L2,
                quantizer.clone(),
                (),
                "vec".to_string(),
                None,
                None,
            ),
            limits,
            Some(stream_oversized),
        )
        .unwrap();
        let layout =
            pipeline::merge_layout::<FlatIndex, FlatQuantizer>(&quantizer, Some(&()), false, false)
                .unwrap();
        let target = MergeTarget {
            store: &store,
            index_dir: &index_dir,
            format_version: ConcreteFileVersion::V2_1,
            distance_type: DistanceType::L2,
            transpose_codes: false,
            progress: lance_index::progress::noop_progress(),
            shuffle_loss: Some(None),
            write_pipeline_depth: 0,
            non_colocated_writer_cache_bytes: None,
        };
        merge_partitions(&ivf, target, layout, build_stream)
            .await
            .unwrap();
        assert_eq!(
            *streamed_pids.lock().unwrap(),
            vec![0usize],
            "partition 0 must take the streaming path while partition 1 stays ordinary"
        );

        // 3. Reusing the exact 3-batch streaming fixture with `colocate_partition_pages = true`
        //    and an 8 KiB `data_cache_bytes` cap (4 KiB per column): partition 0's `_rowid`
        //    (120 × 8 B = 960 B) stays 1 exact page while `flat` (3 × 5 KiB) flushes >= 2
        //    contiguous pages. Cold read of partition 0 must execute in strictly 1 read IOP
        //    covering the exact partition byte span and match single-GET=0 bit-for-bit.
        let reader_coloc: Arc<dyn ShuffleReader> = Arc::new(MultiBatchShuffleReader {
            schema: shuffle_schema.clone(),
            partitions: vec![
                vec![
                    make_shuffle_batch(0, 0, 40),
                    make_shuffle_batch(0, 40, 40),
                    make_shuffle_batch(0, 80, 40),
                ],
                vec![make_shuffle_batch(1, 1000, 4)],
            ],
        });
        let coloc_path = Path::from(dir.as_ref()).join("p0_stream_coloc_multipage.lance");
        let cfg_coloc = FreshFlatStreamConfig {
            spill_scope: None,
            store: store.clone(),
            storage_path: coloc_path.clone(),
            format_version: ConcreteFileVersion::V2_2,
            transpose_codes: false,
            column: "vec".to_string(),
            quantizer: quantizer.clone(),
            identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
            storage_schema: storage_schema.clone(),
            frag_reuse_index: None,
            memory_budget_bytes: 16 * 1024,
            spill_store: None,
        };
        let opts_coloc = FileWriterOptions {
            data_cache_bytes: Some(8192),
            ..Default::default()
        };
        let (sw, w0, _) =
            make_fresh_flat_stream_writer(reader_coloc.clone(), 0, cfg_coloc.clone())(
                None,
                true,
                opts_coloc.clone(),
            )
            .await
            .unwrap();
        assert_eq!(w0, 120);
        let (mut sw, w1, _) =
            make_fresh_flat_stream_writer(reader_coloc, 1, cfg_coloc)(sw, true, opts_coloc)
                .await
                .unwrap();
        assert_eq!(w1, 4);
        sw.take().unwrap().finish().await.unwrap();

        let sched = ScanScheduler::new(
            store_arc.clone(),
            SchedulerConfig::max_bandwidth(&store_arc),
        );
        let fr = lance_file::reader::FileReader::try_open(
            sched
                .open_file(&coloc_path, &lance_io::utils::CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            lance_file::reader::FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let rowid_pages: Vec<u64> = fr.metadata().column_metadatas[0]
            .pages
            .iter()
            .map(|p| p.length)
            .collect();
        let vec_pages: Vec<u64> = fr.metadata().column_metadatas[1]
            .pages
            .iter()
            .map(|p| p.length)
            .collect();
        assert_eq!(
            rowid_pages,
            vec![120, 4],
            "streamed colocated partition 0 must have 1 exact _rowid page"
        );
        assert!(
            vec_pages.len() >= 3 && vec_pages[..vec_pages.len() - 1].iter().sum::<u64>() == 120,
            "streamed colocated partition 0 must have >= 2 wide vector pages, got {vec_pages:?}"
        );
        let mut min_off = u64::MAX;
        let mut max_end = 0u64;
        for cm in &fr.metadata().column_metadatas {
            let mut row = 0u64;
            for p in &cm.pages {
                if row < 120 {
                    for (&off, &sz) in p.buffer_offsets.iter().zip(p.buffer_sizes.iter()) {
                        if sz > 0 {
                            min_off = min_off.min(off);
                            max_end = max_end.max(off + sz);
                        }
                    }
                }
                row += p.length;
            }
        }
        let expected_span_bytes = max_end - min_off;
        // Baseline (single-GET disabled) vs enabled cold read of partition 0 (`0..120`).
        // SAFETY: serialized within this test (no concurrent single_get env mutations in unit test).
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "0");
        }
        let base_batches: Vec<RecordBatch> = fr
            .read_stream(
                lance_io::ReadBatchParams::Range(0..120),
                120,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let _ = store_arc.io_stats_incremental();
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        let sg_batches: Vec<RecordBatch> = fr
            .read_stream(
                lance_io::ReadBatchParams::Range(0..120),
                120,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let io_after = store_arc.io_stats_incremental();
        // SAFETY: Serialized via #[serial_test::serial].
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }
        assert_eq!(
            io_after.read_iops, 1,
            "cold multi-page streamed partition read must execute in strictly 1 read IOP"
        );
        assert_eq!(
            io_after.read_bytes, expected_span_bytes,
            "cold multi-page streamed partition read must fetch exact expected span bytes"
        );
        let base_cat =
            arrow_select::concat::concat_batches(base_batches[0].schema_ref(), &base_batches)
                .unwrap();
        let sg_cat =
            arrow_select::concat::concat_batches(sg_batches[0].schema_ref(), &sg_batches).unwrap();
        assert_eq!(base_cat, sg_cat);
    }

    #[tokio::test]
    async fn test_remap_rq_null_row_id_parity_both_sides_of_threshold_with_frag_reuse() {
        use lance_index::frag_reuse::{
            FragReuseIndex, FragReuseIndexDetails, FragReuseIndexHandle,
        };

        use crate::index::frag_reuse::ResolvedRemapping;
        use crate::index::vector::ivf::v2::IvfOpenContext;

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 64usize;

        // Create a tiny 2-row dataset and build a 1-partition unpacked IVF_RQ1 segment.
        let vec_field = Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        );
        let ds_schema = Arc::new(ArrowSchema::new(vec![vec_field]));
        let vec_data = FixedSizeListArray::try_new_from_values(
            Float32Array::from(
                (0..2 * dim)
                    .map(|i| (i % 13) as f32 * 0.1)
                    .collect::<Vec<_>>(),
            ),
            dim as i32,
        )
        .unwrap();
        let batch = RecordBatch::try_new(ds_schema.clone(), vec![Arc::new(vec_data)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], ds_schema),
            uri,
            None,
        )
        .await
        .unwrap();

        let src_uuid = uuid::Uuid::new_v4();
        let src_dir = dataset.indices_dir().join(src_uuid.to_string());
        let mut builder = IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            src_dir.clone(),
            DistanceType::L2,
            Box::new(lance_index::vector::v3::shuffler::IvfShuffler::new(
                dataset.indices_dir().join("tmp_null_parity_shuf"),
                1,
            )),
            Some(IvfBuildParams::new(1)),
            Some(RQBuildParams::new(1)),
            (),
            None,
        )
        .unwrap();
        builder.with_transpose(false);
        builder.build().await.unwrap();

        // Rewrite `auxiliary.idx` with `_rowid = [null (backing 0), 7]` while preserving
        // its exact schema, metadata, global buffers, and quantized code columns.
        let aux_path = src_dir.clone().join(INDEX_AUXILIARY_FILE_NAME);
        let idx_path = src_dir.join(lance_index::INDEX_FILE_NAME);
        let store = dataset.storage(None).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let orig_reader = FileReader::try_open(
            sched
                .open_file(&aux_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let aux_schema: Arc<ArrowSchema> = Arc::new(orig_reader.schema().as_ref().into());
        let orig_batches: Vec<RecordBatch> = orig_reader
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
        let orig_batch = arrow::compute::concat_batches(&aux_schema, orig_batches.iter()).unwrap();
        assert_eq!(orig_batch.num_rows(), 2);

        let mut nulls = NullBufferBuilder::new(2);
        nulls.append_null();
        nulls.append_non_null();
        let patched_row_ids = Arc::new(UInt64Array::new(
            ScalarBuffer::from(vec![0u64, 7u64]),
            nulls.finish(),
        ));
        let patched_batch = orig_batch
            .replace_column_by_name(ROW_ID, patched_row_ids)
            .unwrap();

        let num_gbufs = orig_reader.metadata().file_buffers.len();
        let mut gbufs = Vec::with_capacity(num_gbufs.saturating_sub(1));
        for i in 1..num_gbufs {
            gbufs.push(orig_reader.read_global_buffer(i as u32).await.unwrap());
        }
        let orig_metadata = orig_reader.schema().metadata.clone();
        drop(orig_reader);

        let mut aux_writer = file_versions::create_writer(
            ConcreteFileVersion::V2_1,
            store.create(&aux_path).await.unwrap(),
            Schema::try_from(aux_schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        for buf in gbufs {
            aux_writer.add_global_buffer(buf).await.unwrap();
        }
        for (k, v) in orig_metadata {
            aux_writer.add_schema_metadata(k, v);
        }
        aux_writer.write_batch(&patched_batch).await.unwrap();
        aux_writer.finish().await.unwrap();

        // Caller mapping: `{0 -> 99, 7 -> 8}`. Both below-threshold ordinary remap and
        // above-threshold streaming remap must preserve `[null, 8]`, both with `fri = None`
        // and with an active `FragReuseIndex` (even when FRI touches row 0 or leaves it as 0).
        let mut caller_map = HashMap::new();
        caller_map.insert(0u64, Some(99u64));
        caller_map.insert(7u64, Some(8u64));

        // Active FRI with an identity/unrelated entry (and `0 -> Some(0)`): previously
        // `FragReuseIndexHandle::remap_row_ids_record_batch` cleared the null bitmap and
        // turned row 0 into valid `0`, which caller mapping then translated to `99`.
        let mut fri_map = HashMap::new();
        fri_map.insert(0u64, Some(0u64));
        fri_map.insert(999u64, Some(1000u64));
        let fri_remapper: Arc<dyn RowIdRemapper> =
            Arc::new(FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
                uuid::Uuid::new_v4(),
                vec![fri_map],
                FragReuseIndexDetails { versions: vec![] },
            ))));

        let mut decoded_row_id_arrays: Vec<(&str, arrow_array::ArrayRef)> = Vec::new();
        for (label, with_fri, threshold, expect_streamed) in [
            ("no_fri_ordinary", false, usize::MAX, 0usize),
            ("no_fri_streamed", false, 0usize, 1usize),
            ("with_fri_ordinary", true, usize::MAX, 0usize),
            ("with_fri_streamed", true, 0usize, 1usize),
        ] {
            let index_reader = FileReader::try_open(
                sched
                    .open_file(&idx_path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let storage_reader = FileReader::try_open(
                sched
                    .open_file(&aux_path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let resolved_fri = with_fri.then(|| ResolvedRemapping::V0 {
                remapper: Arc::clone(&fri_remapper),
                cache_id: None,
            });
            let ivf_idx: Arc<dyn VectorIndex> = Arc::new(
                IVFIndex::<FlatIndex, RabitQuantizer>::try_new_with_readers(
                    store.clone(),
                    dataset.indices_dir(),
                    src_uuid,
                    resolved_fri,
                    &LanceCache::no_cache(),
                    LanceCache::no_cache(),
                    sched.clone(),
                    index_reader,
                    storage_reader,
                    IvfOpenContext::default(),
                )
                .await
                .unwrap(),
            );

            let out_uuid = uuid::Uuid::new_v4();
            let out_dir = dataset.indices_dir().join(out_uuid.to_string());
            let streamed_count = Arc::new(AtomicUsize::new(0));
            IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
                dataset.clone(),
                "vec".to_string(),
                out_dir.clone(),
                ivf_idx,
            )
            .unwrap()
            .remap_with_stream_threshold(
                RowAddrTranslator::sync(RowAddrRemap::direct(caller_map.clone())),
                None,
                Some(threshold),
                Some(Arc::clone(&streamed_count)),
            )
            .await
            .unwrap();
            assert_eq!(
                streamed_count.load(Ordering::SeqCst),
                expect_streamed,
                "{label}: unexpected streaming dispatch count"
            );

            let out_reader = FileReader::try_open(
                sched
                    .open_file(
                        &out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                        &CachedFileSize::unknown(),
                    )
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let out_schema: Arc<ArrowSchema> = Arc::new(out_reader.schema().as_ref().into());
            let out_batches: Vec<RecordBatch> = out_reader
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
            let out_batch =
                arrow::compute::concat_batches(&out_schema, out_batches.iter()).unwrap();
            let ids = out_batch[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.len(), 1, "{label}: null row must be dropped");
            assert_eq!(ids.null_count(), 0, "{label}: null count");
            assert_eq!(ids.value(0), 8, "{label}: surviving row must remap 7 -> 8");
            decoded_row_id_arrays.push((label, out_batch[ROW_ID].clone()));
        }

        let (base_label, base_arr) = &decoded_row_id_arrays[0];
        for (label, arr) in &decoded_row_id_arrays[1..] {
            assert_eq!(
                arr.as_ref(),
                base_arr.as_ref(),
                "{label} diverged from {base_label}"
            );
        }
    }

    #[tokio::test]
    async fn test_fresh_rq_null_row_id_parity_both_sides_and_transpose_modes() {
        use lance_index::frag_reuse::{CompactFragReuseIndex, FragReuseIndexDetails};
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;

        let dim = 64usize;
        let quantizer = RabitQuantizer::new::<arrow_array::types::Float32Type>(1, dim as i32);
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);

        // Precomputed RQ1 shuffle input with `_rowid = [null (backing 0), 7]`.
        let mut nulls = NullBufferBuilder::new(2);
        nulls.append_null();
        nulls.append_non_null();
        let row_ids = Arc::new(UInt64Array::new(
            ScalarBuffer::from(vec![0u64, 7u64]),
            nulls.finish(),
        ));
        let part_ids = Arc::new(arrow_array::UInt32Array::from(vec![0u32, 0u32]));
        let code_bytes = dim / 8;
        let codes = Arc::new(
            FixedSizeListArray::try_new_from_values(
                arrow_array::UInt8Array::from(vec![0x3Cu8; 2 * code_bytes]),
                code_bytes as i32,
            )
            .unwrap(),
        );
        let mut storage_fields = vec![lance_core::ROW_ID_FIELD.clone(), quantizer.field()];
        storage_fields.extend(quantizer.extra_fields());
        let storage_schema = Arc::new(ArrowSchema::new(storage_fields));

        let mut shuffle_fields = vec![
            lance_core::ROW_ID_FIELD.clone(),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            quantizer.field(),
        ];
        shuffle_fields.extend(quantizer.extra_fields());
        let shuffle_schema = Arc::new(ArrowSchema::new(shuffle_fields));
        let mut cols: Vec<arrow_array::ArrayRef> = vec![row_ids, part_ids, codes];
        for field in quantizer.extra_fields() {
            assert_eq!(field.data_type(), &DataType::Float32);
            cols.push(Arc::new(Float32Array::from(vec![1.0f32; 2])));
        }
        let precomputed_batch = RecordBatch::try_new(shuffle_schema, cols).unwrap();

        // Active `CompactFragReuseIndex` that preserves 0 and 7 (plus an unrelated
        // entry). Calling `remap_row_ids_record_batch` directly would turn the null
        // slot into valid row 0.
        let mut fri_map = HashMap::new();
        fri_map.insert(0u64, Some(0u64));
        fri_map.insert(7u64, Some(7u64));
        fri_map.insert(999u64, Some(1000u64));
        let compact_fri = Arc::new(CompactFragReuseIndex::from_row_id_maps(
            uuid::Uuid::new_v4(),
            vec![fri_map],
            FragReuseIndexDetails { versions: vec![] },
        ));

        let mut decoded_outputs: Vec<(&str, arrow_array::ArrayRef)> = Vec::new();
        for (label, transpose_codes, decoded_budget_bytes, expect_streamed) in [
            ("packed_ordinary", true, 64 * 1024 * 1024usize, false),
            ("packed_streamed", true, 16usize, true),
            ("unpacked_ordinary", false, 64 * 1024 * 1024usize, false),
            ("unpacked_streamed", false, 16usize, true),
        ] {
            let dir = TempStrDir::default();
            let store = Storage::local();
            let store_arc = Arc::new(store.clone());
            let index_dir = Path::from(dir.as_ref()).join(format!("idx_{label}"));
            let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
            let reader: Arc<dyn ShuffleReader> = Arc::from(
                shuffler
                    .shuffle(Box::new(RecordBatchStreamAdapter::new(
                        precomputed_batch.schema(),
                        futures::stream::iter(vec![Ok(precomputed_batch.clone())]),
                    )))
                    .await
                    .unwrap(),
            );
            let limits = FreshPartitionBuildLimits {
                window_bytes: decoded_budget_bytes,
                decoded_budget_bytes,
                window_concurrency: 1,
                partition_concurrency: 1,
                max_entries: 2,
            };
            let stream_config = FreshFlatStreamConfig {
                spill_scope: None,
                store: store.clone(),
                storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes,
                column: "vec".to_string(),
                quantizer: quantizer.clone(),
                identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
                storage_schema: storage_schema.clone(),
                frag_reuse_index: Some(Arc::clone(&compact_fri)),
                memory_budget_bytes: limits.decoded_budget_bytes,
                spill_store: None,
            };
            let stream_called = Arc::new(AtomicBool::new(false));
            let stream_called_flag = Arc::clone(&stream_called);
            let stream_oversized: OversizedPartitionStreamFn = Arc::new(move |r, pid| {
                stream_called_flag.store(true, Ordering::SeqCst);
                make_fresh_flat_stream_writer(r, pid, stream_config.clone())
            });
            let build_stream = build_fresh_partitions_windowed(
                reader,
                1,
                pipeline::build_partition_fn::<FlatIndex, RabitQuantizer>(
                    DistanceType::L2,
                    quantizer.clone(),
                    (),
                    "vec".to_string(),
                    Some(Arc::clone(&compact_fri)),
                    None,
                ),
                limits,
                Some(stream_oversized),
            )
            .unwrap();
            let layout = pipeline::merge_layout::<FlatIndex, RabitQuantizer>(
                &quantizer,
                Some(&()),
                transpose_codes,
                false,
            )
            .unwrap();
            let target = MergeTarget {
                store: &store,
                index_dir: &index_dir,
                format_version: ConcreteFileVersion::V2_1,
                distance_type: DistanceType::L2,
                transpose_codes,
                progress: lance_index::progress::noop_progress(),
                shuffle_loss: Some(None),
                write_pipeline_depth: 0,
                non_colocated_writer_cache_bytes: None,
            };
            merge_partitions(&ivf, target, layout, build_stream)
                .await
                .unwrap();
            assert_eq!(
                stream_called.load(Ordering::SeqCst),
                expect_streamed,
                "{label}: unexpected path selection"
            );

            let sched = ScanScheduler::new(
                store_arc.clone(),
                SchedulerConfig::max_bandwidth(&store_arc),
            );
            let out_reader = FileReader::try_open(
                sched
                    .open_file(
                        &index_dir.join(INDEX_AUXILIARY_FILE_NAME),
                        &CachedFileSize::unknown(),
                    )
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let out_schema: Arc<ArrowSchema> = Arc::new(out_reader.schema().as_ref().into());
            let out_batches: Vec<RecordBatch> = out_reader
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
            let out_batch =
                arrow::compute::concat_batches(&out_schema, out_batches.iter()).unwrap();
            let ids = out_batch[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(ids.len(), 1, "{label}: null row must be dropped");
            assert_eq!(ids.null_count(), 0, "{label}: null count");
            assert_eq!(ids.value(0), 7, "{label}: surviving row id mismatch");
            decoded_outputs.push((label, out_batch[ROW_ID].clone()));
        }

        let (base_label, base_arr) = &decoded_outputs[0];
        for (label, arr) in &decoded_outputs[1..] {
            assert_eq!(
                arr.as_ref(),
                base_arr.as_ref(),
                "{label} diverged from {base_label}"
            );
        }
    }

    #[tokio::test]
    async fn test_fresh_pq_flat_sq_null_row_id_parity_preserved_and_deleted_backing_addr() {
        use lance_index::frag_reuse::{CompactFragReuseIndex, FragReuseIndexDetails};
        use lance_index::vector::pq::ProductQuantizer;
        use lance_index::vector::sq::ScalarQuantizer;
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;

        let dim = 16usize;
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; dim]),
            dim as i32,
        )
        .unwrap();
        let ivf = IvfModel::new(centroids, None);

        // Two rows: `_rowid = [null (backing 0), 7]` with distinct payload bytes/floats.
        let mut nulls = NullBufferBuilder::new(2);
        nulls.append_null();
        nulls.append_non_null();
        let row_ids: arrow_array::ArrayRef = Arc::new(UInt64Array::new(
            ScalarBuffer::from(vec![0u64, 7u64]),
            nulls.finish(),
        ));
        let part_ids: arrow_array::ArrayRef =
            Arc::new(arrow_array::UInt32Array::from(vec![0u32; 2]));

        // Test BOTH FRI policies on backing address `0`:
        // 1) `preserve_0`: `0 -> Some(0), 7 -> Some(7)`
        // 2) `delete_0`: `0 -> None, 7 -> Some(7)` (must NOT drop the null row!)
        let make_fri = |delete_zero: bool| -> Arc<CompactFragReuseIndex> {
            let mut map = HashMap::new();
            map.insert(0u64, if delete_zero { None } else { Some(0u64) });
            map.insert(7u64, Some(7u64));
            Arc::new(CompactFragReuseIndex::from_row_id_maps(
                uuid::Uuid::new_v4(),
                vec![map],
                FragReuseIndexDetails { versions: vec![] },
            ))
        };

        #[allow(clippy::too_many_arguments)]
        async fn run_and_decode<Q: Quantization + 'static>(
            ivf: &IvfModel,
            quantizer: &Q,
            precomputed_batch: &RecordBatch,
            fri: &Arc<CompactFragReuseIndex>,
            transpose_codes: bool,
            decoded_budget_bytes: usize,
            expect_streamed: bool,
            label: &str,
        ) -> RecordBatch {
            let dir = TempStrDir::default();
            let store = Storage::local();
            let store_arc = Arc::new(store.clone());
            let index_dir = Path::from(dir.as_ref()).join(format!("idx_{label}"));
            let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
            let reader: Arc<dyn ShuffleReader> = Arc::from(
                shuffler
                    .shuffle(Box::new(RecordBatchStreamAdapter::new(
                        precomputed_batch.schema(),
                        futures::stream::iter(vec![Ok(precomputed_batch.clone())]),
                    )))
                    .await
                    .unwrap(),
            );
            let mut storage_fields = vec![lance_core::ROW_ID_FIELD.clone(), quantizer.field()];
            storage_fields.extend(quantizer.extra_fields());
            let storage_schema = Arc::new(ArrowSchema::new(storage_fields));
            let limits = FreshPartitionBuildLimits {
                window_bytes: decoded_budget_bytes,
                decoded_budget_bytes,
                window_concurrency: 1,
                partition_concurrency: 1,
                max_entries: 2,
            };
            let stream_config = FreshFlatStreamConfig {
                spill_scope: None,
                store: store.clone(),
                storage_path: index_dir.clone().join(INDEX_AUXILIARY_FILE_NAME),
                format_version: ConcreteFileVersion::V2_1,
                transpose_codes,
                column: "vec".to_string(),
                quantizer: quantizer.clone(),
                identity_field: lance_core::ROW_ID_FIELD.as_ref().clone(),
                storage_schema,
                frag_reuse_index: Some(Arc::clone(fri)),
                memory_budget_bytes: limits.decoded_budget_bytes,
                spill_store: None,
            };
            let stream_called = Arc::new(AtomicBool::new(false));
            let stream_called_flag = Arc::clone(&stream_called);
            let stream_oversized: OversizedPartitionStreamFn = Arc::new(move |r, pid| {
                stream_called_flag.store(true, Ordering::SeqCst);
                make_fresh_flat_stream_writer(r, pid, stream_config.clone())
            });
            let build_stream = build_fresh_partitions_windowed(
                reader,
                1,
                pipeline::build_partition_fn::<FlatIndex, Q>(
                    DistanceType::L2,
                    quantizer.clone(),
                    (),
                    "vec".to_string(),
                    Some(Arc::clone(fri)),
                    None,
                ),
                limits,
                Some(stream_oversized),
            )
            .unwrap();
            let layout = pipeline::merge_layout::<FlatIndex, Q>(
                quantizer,
                Some(&()),
                transpose_codes,
                false,
            )
            .unwrap();
            let target = MergeTarget {
                store: &store,
                index_dir: &index_dir,
                format_version: ConcreteFileVersion::V2_1,
                distance_type: DistanceType::L2,
                transpose_codes,
                progress: lance_index::progress::noop_progress(),
                shuffle_loss: Some(None),
                write_pipeline_depth: 0,
                non_colocated_writer_cache_bytes: None,
            };
            merge_partitions(ivf, target, layout, build_stream)
                .await
                .unwrap();
            assert_eq!(
                stream_called.load(Ordering::SeqCst),
                expect_streamed,
                "{label}: unexpected path selection"
            );

            let sched = ScanScheduler::new(
                store_arc.clone(),
                SchedulerConfig::max_bandwidth(&store_arc),
            );
            let out_reader = FileReader::try_open(
                sched
                    .open_file(
                        &index_dir.join(INDEX_AUXILIARY_FILE_NAME),
                        &CachedFileSize::unknown(),
                    )
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let out_schema: Arc<ArrowSchema> = Arc::new(out_reader.schema().as_ref().into());
            let out_batches: Vec<RecordBatch> = out_reader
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
            arrow::compute::concat_batches(&out_schema, out_batches.iter()).unwrap()
        }

        let assert_pair_matches =
            |label: &str, ordinary: &RecordBatch, streamed: &RecordBatch, col: &str| {
                assert_eq!(
                    ordinary.num_rows(),
                    1,
                    "{label}: ordinary must drop null row"
                );
                assert_eq!(
                    streamed.num_rows(),
                    1,
                    "{label}: streamed must drop null row"
                );
                for (side, batch) in [("ordinary", ordinary), ("streamed", streamed)] {
                    let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
                    assert_eq!(ids.null_count(), 0, "{label}/{side}: null count");
                    assert_eq!(ids.value(0), 7, "{label}/{side}: surviving row id mismatch");
                }
                assert_eq!(
                    ordinary[ROW_ID].as_ref(),
                    streamed[ROW_ID].as_ref(),
                    "{label}: _rowid mismatch between ordinary and streamed"
                );
                assert_eq!(
                    ordinary[col].as_ref(),
                    streamed[col].as_ref(),
                    "{label}: payload column `{col}` mismatch between ordinary and streamed"
                );
            };

        // 1. Precomputed PQ (`transpose_codes = true` and `false`).
        let pq_sub_vectors = 4usize;
        let pq_codebook = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0f32; 256 * dim]),
            dim as i32,
        )
        .unwrap();
        let pq = ProductQuantizer::new(pq_sub_vectors, 8, dim, pq_codebook, DistanceType::L2);
        let pq_codes: arrow_array::ArrayRef = Arc::new(
            FixedSizeListArray::try_new_from_values(
                arrow_array::UInt8Array::from(vec![11u8, 22, 33, 44, 55, 66, 77, 88]),
                pq_sub_vectors as i32,
            )
            .unwrap(),
        );
        let pq_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                lance_core::ROW_ID_FIELD.clone(),
                Field::new(PART_ID_COLUMN, DataType::UInt32, false),
                pq.field(),
            ])),
            vec![row_ids.clone(), part_ids.clone(), pq_codes],
        )
        .unwrap();

        // 2. FLAT (`transpose_codes = false`).
        let flat = FlatQuantizer::new(dim, DistanceType::L2);
        let flat_vecs: arrow_array::ArrayRef = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float32Array::from((0..2 * dim).map(|i| i as f32 * 0.5).collect::<Vec<_>>()),
                dim as i32,
            )
            .unwrap(),
        );
        let flat_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                lance_core::ROW_ID_FIELD.clone(),
                Field::new(PART_ID_COLUMN, DataType::UInt32, false),
                flat.field(),
            ])),
            vec![row_ids.clone(), part_ids.clone(), flat_vecs],
        )
        .unwrap();

        // 3. SQ (`transpose_codes = false`).
        let sq = ScalarQuantizer::with_bounds(8, dim, 0.0..10.0);
        let sq_codes: arrow_array::ArrayRef = Arc::new(
            FixedSizeListArray::try_new_from_values(
                arrow_array::UInt8Array::from(
                    (0..2 * dim).map(|i| (i * 3) as u8).collect::<Vec<_>>(),
                ),
                dim as i32,
            )
            .unwrap(),
        );
        let sq_batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                lance_core::ROW_ID_FIELD.clone(),
                Field::new(PART_ID_COLUMN, DataType::UInt32, false),
                sq.field(),
            ])),
            vec![row_ids, part_ids, sq_codes],
        )
        .unwrap();

        for (fri_label, delete_zero) in [("preserve_0", false), ("delete_0", true)] {
            let fri = make_fri(delete_zero);
            for transpose_codes in [true, false] {
                let ord = run_and_decode(
                    &ivf,
                    &pq,
                    &pq_batch,
                    &fri,
                    transpose_codes,
                    64 * 1024 * 1024,
                    false,
                    &format!("pq_{fri_label}_t{transpose_codes}_ord"),
                )
                .await;
                let st = run_and_decode(
                    &ivf,
                    &pq,
                    &pq_batch,
                    &fri,
                    transpose_codes,
                    8,
                    true,
                    &format!("pq_{fri_label}_t{transpose_codes}_st"),
                )
                .await;
                assert_pair_matches(
                    &format!("pq_{fri_label}_t{transpose_codes}"),
                    &ord,
                    &st,
                    pq.column(),
                );
            }

            let flat_ord = run_and_decode(
                &ivf,
                &flat,
                &flat_batch,
                &fri,
                false,
                64 * 1024 * 1024,
                false,
                &format!("flat_{fri_label}_ord"),
            )
            .await;
            let flat_st = run_and_decode(
                &ivf,
                &flat,
                &flat_batch,
                &fri,
                false,
                8,
                true,
                &format!("flat_{fri_label}_st"),
            )
            .await;
            assert_pair_matches(
                &format!("flat_{fri_label}"),
                &flat_ord,
                &flat_st,
                flat.column(),
            );

            let sq_ord = run_and_decode(
                &ivf,
                &sq,
                &sq_batch,
                &fri,
                false,
                64 * 1024 * 1024,
                false,
                &format!("sq_{fri_label}_ord"),
            )
            .await;
            let sq_st = run_and_decode(
                &ivf,
                &sq,
                &sq_batch,
                &fri,
                false,
                8,
                true,
                &format!("sq_{fri_label}_st"),
            )
            .await;
            assert_pair_matches(&format!("sq_{fri_label}"), &sq_ord, &sq_st, sq.column());
        }

        // Verify reopened FLAT top-1 search only returns valid row 7 (even when the
        // query matches the dropped null row's exact vector `[0.0, 0.5, ...]`).
        {
            use lance_index::prefilter::NoFilter;
            use lance_index::vector::flat::storage::FlatFloatStorage;
            use lance_index::vector::v3::subindex::IvfSubIndex;

            let fri_del_zero = make_fri(true);
            let flat_built = run_and_decode(
                &ivf,
                &flat,
                &flat_batch,
                &fri_del_zero,
                false,
                8,
                true,
                "flat_reopen_search",
            )
            .await;
            let flat_storage = FlatFloatStorage::try_from_batch(
                flat_built,
                &flat.metadata(None),
                DistanceType::L2,
                None,
            )
            .unwrap();
            let query: arrow_array::ArrayRef = Arc::new(Float32Array::from(
                (0..dim).map(|i| i as f32 * 0.5).collect::<Vec<_>>(),
            ));
            let hits = FlatIndex::default()
                .search(
                    query,
                    1,
                    lance_index::vector::flat::index::FlatQueryParams::default(),
                    &flat_storage,
                    Arc::new(NoFilter),
                    &NoOpMetricsCollector,
                )
                .unwrap();
            let hit_ids = hits[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(hit_ids.len(), 1);
            assert_eq!(hit_ids.value(0), 7);
        }

        // Verify `IvfQuantizationStorage::partition_row_positions` agrees with
        // `load_partition` on SQ `[null (0), 7, 8]` when FRI deletes 0 and 8.
        {
            use lance_index::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
            use lance_index::vector::storage::IvfQuantizationStorage;

            let dir = TempStrDir::default();
            let store = Storage::local();
            let store_arc = Arc::new(store.clone());
            let index_dir = Path::from(dir.as_ref()).join("sq_positions_parity");
            let mut n3 = NullBufferBuilder::new(3);
            n3.append_null();
            n3.append_non_null();
            n3.append_non_null();
            let ids3: arrow_array::ArrayRef = Arc::new(UInt64Array::new(
                ScalarBuffer::from(vec![0u64, 7u64, 8u64]),
                n3.finish(),
            ));
            let pids3: arrow_array::ArrayRef =
                Arc::new(arrow_array::UInt32Array::from(vec![0u32; 3]));
            let codes3: arrow_array::ArrayRef = Arc::new(
                FixedSizeListArray::try_new_from_values(
                    arrow_array::UInt8Array::from(
                        (0..3 * dim).map(|i| i as u8).collect::<Vec<_>>(),
                    ),
                    dim as i32,
                )
                .unwrap(),
            );
            let sq_batch3 = RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![
                    lance_core::ROW_ID_FIELD.clone(),
                    Field::new(PART_ID_COLUMN, DataType::UInt32, false),
                    sq.field(),
                ])),
                vec![ids3, pids3, codes3],
            )
            .unwrap();
            let shuffler = create_owned_ivf_shuffler(1, ConcreteFileVersion::V2_1, None).unwrap();
            let reader: Arc<dyn ShuffleReader> = Arc::from(
                shuffler
                    .shuffle(Box::new(RecordBatchStreamAdapter::new(
                        sq_batch3.schema(),
                        futures::stream::iter(vec![Ok(sq_batch3)]),
                    )))
                    .await
                    .unwrap(),
            );
            let build_stream = build_fresh_partitions_windowed(
                reader,
                1,
                pipeline::build_partition_fn::<FlatIndex, ScalarQuantizer>(
                    DistanceType::L2,
                    sq.clone(),
                    (),
                    "vec".to_string(),
                    None,
                    None,
                ),
                FreshPartitionBuildLimits::default(),
                None,
            )
            .unwrap();
            let layout =
                pipeline::merge_layout::<FlatIndex, ScalarQuantizer>(&sq, Some(&()), false, false)
                    .unwrap();
            let target = MergeTarget {
                store: &store,
                index_dir: &index_dir,
                format_version: ConcreteFileVersion::V2_1,
                distance_type: DistanceType::L2,
                transpose_codes: false,
                progress: lance_index::progress::noop_progress(),
                shuffle_loss: Some(None),
                write_pipeline_depth: 0,
                non_colocated_writer_cache_bytes: None,
            };
            merge_partitions(&ivf, target, layout, build_stream)
                .await
                .unwrap();

            let mut del_map = HashMap::new();
            del_map.insert(0u64, None);
            del_map.insert(7u64, Some(7u64));
            del_map.insert(8u64, None);
            let fri_handle: Arc<dyn RowIdRemapper> =
                Arc::new(FragReuseIndexHandle(Arc::new(FragReuseIndex::new(
                    uuid::Uuid::new_v4(),
                    vec![del_map],
                    FragReuseIndexDetails { versions: vec![] },
                ))));
            let sched = ScanScheduler::new(
                store_arc.clone(),
                SchedulerConfig::max_bandwidth(&store_arc),
            );
            let fr = FileReader::try_open(
                sched
                    .open_file(
                        &index_dir.join(INDEX_AUXILIARY_FILE_NAME),
                        &CachedFileSize::unknown(),
                    )
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let ivf_sq_storage = IvfQuantizationStorage::<ScalarQuantizer>::try_new_with_remapper(
                fr,
                Some(fri_handle),
            )
            .await
            .unwrap();
            let positions = ivf_sq_storage
                .partition_row_positions(0, None)
                .await
                .unwrap();
            let loaded = ivf_sq_storage.load_partition(0, None).await.unwrap();
            assert_eq!(positions, vec![None, Some(0), None]);
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded.row_ids().copied().collect::<Vec<_>>(), vec![7]);
        }

        // Verify FLAT and SQ `build (no FRI) -> reopen -> empty remap` drops null
        // `_rowid` rather than turning its backing `0` into valid row address `0`.
        {
            use lance_index::vector::flat::storage::FlatFloatStorage;
            use lance_index::vector::sq::storage::ScalarQuantizationStorage;

            let flat_no_fri = FlatFloatStorage::try_from_batch(
                flat_batch.drop_column(PART_ID_COLUMN).unwrap(),
                &flat.metadata(None),
                DistanceType::L2,
                None,
            )
            .unwrap();
            let flat_remapped = flat_no_fri.remap(&RowAddrRemap::empty()).unwrap();
            assert_eq!(flat_remapped.len(), 1);
            assert_eq!(
                flat_remapped.row_ids().copied().collect::<Vec<_>>(),
                vec![7]
            );

            let sq_no_fri = ScalarQuantizationStorage::try_from_batch(
                sq_batch.drop_column(PART_ID_COLUMN).unwrap(),
                &sq.metadata(None),
                DistanceType::L2,
                None,
            )
            .unwrap();
            let sq_remapped = sq_no_fri.remap(&RowAddrRemap::empty()).unwrap();
            assert_eq!(sq_remapped.len(), 1);
            assert_eq!(sq_remapped.row_ids().copied().collect::<Vec<_>>(), vec![7]);
        }
    }

    /// Independent helper that reads every partition's raw `(row_id, payload_bytes)`
    /// directly from an `auxiliary.idx` file without calling `QuantizerStorage::remap`.
    async fn read_raw_aux_partitions(
        store: &Arc<Storage>,
        aux_path: &Path,
        identity_col: &str,
        payload_col: &str,
    ) -> (ArrowSchema, Vec<Vec<(u64, Vec<u8>)>>) {
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
        let reader = FileReader::try_open(
            sched
                .open_file(aux_path, &CachedFileSize::unknown())
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let arrow_schema: ArrowSchema = reader.schema().as_ref().into();
        let ivf_buf_idx: u32 = reader
            .metadata()
            .file_schema
            .metadata
            .get(lance_index::vector::ivf::storage::IVF_METADATA_KEY)
            .unwrap()
            .parse()
            .unwrap();
        let ivf_bytes = reader.read_global_buffer(ivf_buf_idx).await.unwrap();
        let ivf_pb: lance_index::pb::Ivf = prost::Message::decode(ivf_bytes).unwrap();
        let ivf_model = IvfModel::try_from(ivf_pb).unwrap();

        let mut partitions = Vec::with_capacity(ivf_model.num_partitions());
        for pid in 0..ivf_model.num_partitions() {
            let range = ivf_model.row_range(pid);
            let mut rows = Vec::with_capacity(range.len());
            if !range.is_empty() {
                let batches: Vec<RecordBatch> = reader
                    .read_stream(
                        ReadBatchParams::Range(range),
                        1024,
                        1,
                        FilterExpression::no_filter(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                for batch in batches {
                    let ids = batch[identity_col].as_primitive::<UInt64Type>().values();
                    let fsl = batch[payload_col].as_fixed_size_list();
                    let val_len = fsl.value_length() as usize;
                    let elem_size = fsl.value_type().primitive_width().unwrap();
                    let values_data = fsl.values().to_data();
                    let raw_buf = values_data.buffers()[0].as_slice();
                    let value_offset = fsl.values().offset();
                    let row_width = val_len * elem_size;
                    for (i, &id) in ids.iter().enumerate() {
                        let start = (value_offset + i * val_len) * elem_size;
                        rows.push((id, raw_buf[start..start + row_width].to_vec()));
                    }
                }
            }
            partitions.push(rows);
        }
        (arrow_schema, partitions)
    }

    /// Independent raw-data oracle: applies `v1_map`, then `owned_fragments` in
    /// the post-`V1Translate` address domain, then `outgoing_map`, preserving
    /// exact row order and duplicate row IDs (for multivectors).
    fn independent_remap_oracle(
        source_partitions: &[Vec<(u64, Vec<u8>)>],
        v1_map: Option<&HashMap<u64, Option<u64>>>,
        owned_fragments: Option<&RoaringBitmap>,
        outgoing_map: &HashMap<u64, Option<u64>>,
    ) -> Vec<Vec<(u64, Vec<u8>)>> {
        source_partitions
            .iter()
            .map(|part| {
                let mut out = Vec::new();
                for (raw_id, payload) in part {
                    let after_v1 = match v1_map {
                        Some(m) => match m.get(raw_id) {
                            Some(Some(new_id)) => *new_id,
                            Some(None) => continue,
                            None => *raw_id,
                        },
                        None => *raw_id,
                    };
                    if let Some(owned) = owned_fragments {
                        let frag_id = (after_v1 >> 32) as u32;
                        if !owned.contains(frag_id) {
                            continue;
                        }
                    }
                    let final_id = match outgoing_map.get(&after_v1) {
                        Some(Some(new_id)) => *new_id,
                        Some(None) => continue,
                        None => after_v1,
                    };
                    out.push((final_id, payload.clone()));
                }
                out
            })
            .collect()
    }

    #[tokio::test]
    async fn test_remap_flat_and_sq_streaming_parity_against_independent_oracle() {
        use arrow_array::{Float16Array, Float64Array, Int32Array, UInt8Array};
        use half::f16;
        use lance_file::version::LanceFileVersion;
        use lance_index::vector::SQ_CODE_COLUMN;
        use lance_index::vector::flat::index::FlatBinQuantizer;
        use lance_index::vector::flat::storage::{FLAT_COLUMN, FlatBinStorage};
        use lance_index::vector::sq::ScalarQuantizer;
        use lance_index::vector::sq::builder::SQBuildParams;

        #[derive(Clone, Copy, Debug)]
        enum Variant {
            FlatF16,
            FlatF32,
            FlatF64,
            FlatBinU8,
            SqF32,
        }

        let cases = [
            (Variant::FlatF16, LanceFileVersion::V2_3, false),
            (Variant::FlatF32, LanceFileVersion::V2_0, false),
            (Variant::FlatF32, LanceFileVersion::V2_1, true),
            (Variant::FlatF32, LanceFileVersion::V2_2, false),
            (Variant::FlatF32, LanceFileVersion::V2_3, false),
            (Variant::FlatF32, LanceFileVersion::V2_3, true),
            (Variant::FlatF64, LanceFileVersion::V2_3, false),
            (Variant::FlatBinU8, LanceFileVersion::V2_3, false),
            (Variant::SqF32, LanceFileVersion::V2_1, false),
            (Variant::SqF32, LanceFileVersion::V2_3, false),
            (Variant::SqF32, LanceFileVersion::V2_3, true),
        ];

        let mut v1_translate_cases_executed = 0usize;
        for (case_idx, (variant, file_version, row_addr_domain)) in cases.into_iter().enumerate() {
            let dir = TempStrDir::default();
            let uri = dir.as_str();
            let dim = 16usize;
            let make_batch = |start: i32, count: usize, seed: u64| -> RecordBatch {
                let mut rng = StdRng::seed_from_u64(seed);
                let ids = Int32Array::from_iter_values(start..start + count as i32);
                let vec_arr: arrow_array::ArrayRef = match variant {
                    Variant::FlatF16 => {
                        let vals = Float16Array::from_iter_values(
                            (0..count * dim).map(|_| f16::from_f32(rng.random::<f32>() * 4.0)),
                        );
                        Arc::new(FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap())
                    }
                    Variant::FlatF32 | Variant::SqF32 => {
                        let vals = Float32Array::from_iter_values(
                            (0..count * dim).map(|_| rng.random::<f32>() * 4.0),
                        );
                        Arc::new(FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap())
                    }
                    Variant::FlatF64 => {
                        let vals = Float64Array::from_iter_values(
                            (0..count * dim).map(|_| rng.random::<f64>() * 4.0),
                        );
                        Arc::new(FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap())
                    }
                    Variant::FlatBinU8 => {
                        let vals = UInt8Array::from_iter_values(
                            (0..count * dim).map(|_| rng.random::<u8>()),
                        );
                        Arc::new(FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap())
                    }
                };
                let schema = Arc::new(ArrowSchema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("vec", vec_arr.data_type().clone(), false),
                ]));
                RecordBatch::try_new(schema, vec![Arc::new(ids), vec_arr]).unwrap()
            };

            let b0 = make_batch(0, 32, 1000 + case_idx as u64);
            let b1 = make_batch(32, 32, 2000 + case_idx as u64);
            let schema = b0.schema();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(b0)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Overwrite,
                    data_storage_version: Some(file_version),
                    enable_stable_row_ids: row_addr_domain,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new([Ok(b1)], schema),
                    Some(WriteParams {
                        data_storage_version: Some(file_version),
                        enable_stable_row_ids: row_addr_domain,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            if row_addr_domain {
                dataset
                    .update_config([(
                        crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                        "true",
                    )])
                    .await
                    .unwrap();
            }

            let params = match variant {
                Variant::FlatF16 | Variant::FlatF32 | Variant::FlatF64 => {
                    VectorIndexParams::with_ivf_flat_params(
                        DistanceType::L2,
                        IvfBuildParams::new(3),
                    )
                }
                Variant::FlatBinU8 => VectorIndexParams::with_ivf_flat_params(
                    DistanceType::Hamming,
                    IvfBuildParams::new(3),
                ),
                Variant::SqF32 => VectorIndexParams::with_ivf_sq_params(
                    DistanceType::L2,
                    IvfBuildParams::new(3),
                    SQBuildParams::default(),
                ),
            };
            dataset
                .create_index(
                    &["vec"],
                    IndexType::Vector,
                    Some("vec_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();

            let idx_meta = dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .find(|m| m.name == "vec_idx")
                .unwrap()
                .clone();
            let identity_col = if row_addr_domain {
                lance_core::ROW_ADDR
            } else {
                ROW_ID
            };
            let payload_col = match variant {
                Variant::SqF32 => SQ_CODE_COLUMN,
                _ => FLAT_COLUMN,
            };
            let store = dataset.storage(None).await.unwrap();
            let src_aux = dataset
                .indices_dir()
                .join(idx_meta.uuid.to_string())
                .join(INDEX_AUXILIARY_FILE_NAME);
            let (src_schema, src_parts) =
                read_raw_aux_partitions(&store, &src_aux, identity_col, payload_col).await;

            // Construct a rich outgoing remap exercising:
            // - all-deleted first subrange + surviving second subrange in partition 0 (first 7 rows deleted while subrange=5)
            // - all-deleted entire partition 1
            // - interleaved deletes + moves + identity rows in partition 2
            // - partial `owned_fragments` filtering on fragment 0 only for one check
            let mut outgoing = HashMap::new();
            for (idx, (row_id, _)) in src_parts[0].iter().enumerate() {
                if idx < 7 {
                    outgoing.insert(*row_id, None);
                } else if idx % 3 == 0 {
                    outgoing.insert(*row_id, Some((10u64 << 32) | (idx as u64 + 500)));
                }
            }
            for (row_id, _) in &src_parts[1] {
                outgoing.insert(*row_id, None);
            }
            for (idx, (row_id, _)) in src_parts[2].iter().enumerate() {
                if idx % 2 == 0 {
                    outgoing.insert(*row_id, None);
                } else {
                    outgoing.insert(*row_id, Some((11u64 << 32) | (idx as u64 + 900)));
                }
            }
            let mut owned = RoaringBitmap::new();
            owned.insert(0);
            owned.insert(1);

            let expected = independent_remap_oracle(&src_parts, None, Some(&owned), &outgoing);

            let opened = dataset
                .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let non_empty_parts = (0..opened.ivf_model().num_partitions())
                .filter(|&pid| opened.partition_size(pid) > 0)
                .count();
            let streamed_count = Arc::new(AtomicUsize::new(0));
            let out_uuid = uuid::Uuid::new_v4();
            let out_dir = dataset.indices_dir().join(out_uuid.to_string());
            let remap_obj = RowAddrRemap::direct(outgoing.clone());

            match variant {
                Variant::FlatF16 | Variant::FlatF32 | Variant::FlatF64 => {
                    IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        out_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(0),
                        Some(Arc::clone(&streamed_count)),
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
                Variant::FlatBinU8 => {
                    IvfIndexBuilder::<FlatIndex, FlatBinQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        out_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(0),
                        Some(Arc::clone(&streamed_count)),
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
                Variant::SqF32 => {
                    IvfIndexBuilder::<FlatIndex, ScalarQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        out_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(0),
                        Some(Arc::clone(&streamed_count)),
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
            }
            assert_eq!(
                streamed_count.load(Ordering::SeqCst),
                non_empty_parts,
                "case {case_idx} ({variant:?}, {file_version:?}) must stream every non-empty partition"
            );

            let (out_schema, out_parts) = read_raw_aux_partitions(
                &store,
                &out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                identity_col,
                payload_col,
            )
            .await;
            assert_eq!(out_schema.fields(), src_schema.fields());
            assert_eq!(
                out_parts, expected,
                "ordered (row_id, payload) mismatch vs independent oracle for {variant:?} {file_version:?} row_addr_domain={row_addr_domain}"
            );

            // Reopen the remapped segment and verify ANN top-k query parity vs non-streamed remap!
            let non_stream_uuid = uuid::Uuid::new_v4();
            let non_stream_dir = dataset.indices_dir().join(non_stream_uuid.to_string());
            let non_stream_counter = Arc::new(AtomicUsize::new(0));
            match variant {
                Variant::FlatF16 | Variant::FlatF32 | Variant::FlatF64 => {
                    IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        non_stream_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(usize::MAX),
                        Some(Arc::clone(&non_stream_counter)),
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                }
                Variant::FlatBinU8 => {
                    IvfIndexBuilder::<FlatIndex, FlatBinQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        non_stream_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(usize::MAX),
                        Some(Arc::clone(&non_stream_counter)),
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                }
                Variant::SqF32 => {
                    IvfIndexBuilder::<FlatIndex, ScalarQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        non_stream_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(remap_obj.clone()),
                        Some(&owned),
                        Some(usize::MAX),
                        Some(Arc::clone(&non_stream_counter)),
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                }
            }
            assert_eq!(non_stream_counter.load(Ordering::SeqCst), 0);

            let mut out_meta = idx_meta.clone();
            out_meta.uuid = out_uuid;
            out_meta.files = None;
            let mut ref_meta = idx_meta.clone();
            ref_meta.uuid = non_stream_uuid;
            ref_meta.files = None;
            let streamed_idx = dataset
                .open_vector_index_from_metadata("vec", &out_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let ref_idx = dataset
                .open_vector_index_from_metadata("vec", &ref_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let query_key: arrow_array::ArrayRef = match variant {
                Variant::FlatF16 => Arc::new(Float16Array::from_iter_values(
                    (0..dim).map(|i| f16::from_f32((i as f32) * 0.1)),
                )),
                Variant::FlatF32 | Variant::SqF32 => Arc::new(Float32Array::from_iter_values(
                    (0..dim).map(|i| (i as f32) * 0.1),
                )),
                Variant::FlatF64 => Arc::new(Float64Array::from_iter_values(
                    (0..dim).map(|i| (i as f64) * 0.1),
                )),
                Variant::FlatBinU8 => {
                    Arc::new(UInt8Array::from_iter_values((0..dim).map(|i| i as u8)))
                }
            };
            let query = lance_index::vector::Query {
                column: "vec".to_string(),
                key: query_key,
                k: 5,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: 3,
                maximum_nprobes: Some(3),
                search_effort: 0.5,
                ef: None,
                refine_factor: None,
                metric_type: None,
                use_index: true,
                query_parallelism: lance_index::vector::DEFAULT_QUERY_PARALLELISM,
                dist_q_c: 0.0,
                approx_mode: Default::default(),
                segment_ef: Default::default(),
                rq_graph_scoring: Default::default(),
            };
            let pre_filter = Arc::new(lance_index::prefilter::NoFilter);
            let (got_parts, _) = streamed_idx.find_partitions(&query).unwrap();
            let (want_parts, _) = ref_idx.find_partitions(&query).unwrap();
            assert_eq!(got_parts, want_parts);
            for pid in 0..streamed_idx.ivf_model().num_partitions() {
                let got = streamed_idx
                    .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                    .await
                    .unwrap();
                let want = ref_idx
                    .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                    .await
                    .unwrap();
                assert_eq!(
                    got, want,
                    "ANN top-k search mismatch in partition {pid} for {variant:?}"
                );
            }

            // Also verify all-deleted entire index preserves exact schema (e.g. Float16 / FlatBin / SQ)
            // and writes 0 rows cleanly across all partitions.
            let all_del_map: HashMap<u64, Option<u64>> = src_parts
                .iter()
                .flat_map(|p| p.iter().map(|(id, _)| (*id, None)))
                .collect();
            let empty_uuid = uuid::Uuid::new_v4();
            let empty_dir = dataset.indices_dir().join(empty_uuid.to_string());
            let all_del = RowAddrRemap::direct(all_del_map);
            match variant {
                Variant::FlatF16 | Variant::FlatF32 | Variant::FlatF64 => {
                    IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        empty_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(all_del),
                        None,
                        Some(0),
                        None,
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
                Variant::FlatBinU8 => {
                    IvfIndexBuilder::<FlatIndex, FlatBinQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        empty_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(all_del),
                        None,
                        Some(0),
                        None,
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
                Variant::SqF32 => {
                    IvfIndexBuilder::<FlatIndex, ScalarQuantizer>::new_remapper(
                        dataset.clone(),
                        "vec".to_string(),
                        empty_dir.clone(),
                        opened.clone(),
                    )
                    .unwrap()
                    .remap_with_stream_options(
                        RowAddrTranslator::sync(all_del),
                        None,
                        Some(0),
                        None,
                        None,
                        Some(5),
                    )
                    .await
                    .unwrap();
                }
            }
            let (empty_schema, empty_parts) = read_raw_aux_partitions(
                &store,
                &empty_dir.join(INDEX_AUXILIARY_FILE_NAME),
                identity_col,
                payload_col,
            )
            .await;
            assert_eq!(empty_schema.fields(), src_schema.fields());
            assert!(empty_parts.iter().all(|p| p.is_empty()));

            // Verify direct `make_remap_flat_stream_writer` with `colocate_partition_pages = false`
            // on V2.3 FlatF32 and SqF32 (no global env var mutation needed).
            if matches!(variant, Variant::FlatF32 | Variant::SqF32)
                && file_version == LanceFileVersion::V2_3
                && row_addr_domain
            {
                let non_coloc_dir = dataset.indices_dir().join(uuid::Uuid::new_v4().to_string());
                let non_coloc_path = non_coloc_dir.join(INDEX_AUXILIARY_FILE_NAME);
                let id_field = Field::new(identity_col, DataType::UInt64, true);
                let cfg = RemapFlatStreamConfig {
                    store: (*store).clone(),
                    storage_path: non_coloc_path.clone(),
                    format_version: ConcreteFileVersion::V2_3,
                    identity_field: id_field,
                    subrange_rows_override: Some(5),
                };
                let mut writer: Option<FileWriter> = None;
                let mut written_counts = Vec::new();
                for pid in 0..opened.ivf_model().num_partitions() {
                    let f = match variant {
                        Variant::FlatF32 => {
                            make_remap_flat_stream_writer::<FlatIndex, FlatQuantizer>(
                                opened.clone(),
                                pid,
                                RowAddrTranslator::sync(remap_obj.clone()),
                                Some(Arc::new(owned.clone())),
                                cfg.clone(),
                            )
                        }
                        Variant::SqF32 => {
                            make_remap_flat_stream_writer::<FlatIndex, ScalarQuantizer>(
                                opened.clone(),
                                pid,
                                RowAddrTranslator::sync(remap_obj.clone()),
                                Some(Arc::new(owned.clone())),
                                cfg.clone(),
                            )
                        }
                        _ => unreachable!(),
                    };
                    let (w, n, _) = f(
                        writer,
                        false,
                        FileWriterOptions {
                            data_cache_bytes: Some(4096),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                    writer = w;
                    written_counts.push(n);
                }
                let mut writer = writer.unwrap();
                let mut storage_ivf = IvfModel::empty();
                for n in &written_counts {
                    storage_ivf.add_partition(*n as u32);
                }
                let ivf_pb = lance_index::pb::Ivf::try_from(&storage_ivf).unwrap();
                let pos = writer
                    .add_global_buffer(prost::Message::encode_to_vec(&ivf_pb).into())
                    .await
                    .unwrap();
                writer.add_schema_metadata(
                    lance_index::vector::ivf::storage::IVF_METADATA_KEY,
                    pos.to_string(),
                );
                writer.finish().await.unwrap();
                let (_, non_coloc_parts) =
                    read_raw_aux_partitions(&store, &non_coloc_path, identity_col, payload_col)
                        .await;
                assert_eq!(non_coloc_parts, expected);
            }

            // Verify V1Translate deferred compaction + owned_fragments + outgoing remap composition
            // for FlatF32 and SqF32 (ensuring `V1Translate` runs BEFORE `owned_fragments`).
            if matches!(variant, Variant::FlatF32 | Variant::SqF32)
                && file_version == LanceFileVersion::V2_3
                && !row_addr_domain
            {
                v1_translate_cases_executed += 1;
                let pre_scan = dataset
                    .scan()
                    .project(&["id"])
                    .unwrap()
                    .with_row_id()
                    .try_into_batch()
                    .await
                    .unwrap();
                let pre_ids = pre_scan["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values();
                let pre_addrs = pre_scan[ROW_ID].as_primitive::<UInt64Type>().values();
                let old_addr_to_id: HashMap<u64, i32> = pre_addrs
                    .iter()
                    .copied()
                    .zip(pre_ids.iter().copied())
                    .collect();

                dataset.delete("id = 5").await.unwrap();
                let old_fragments = dataset.fragments().clone();
                let frag_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
                let (transition, new_fragments) =
                    crate::index::frag_reuse_reader::tests::prepare_partition(
                        &dataset, &frag_ids, 20,
                    )
                    .await;
                let fri = crate::index::frag_reuse::frag_reuse_entry_appending(
                    &dataset,
                    vec![transition],
                )
                .await
                .unwrap();
                let tx = Transaction::new(
                    dataset.version().version,
                    Operation::Rewrite {
                        groups: vec![RewriteGroup {
                            old_fragments: old_fragments.as_ref().clone(),
                            new_fragments,
                        }],
                        rewritten_indices: vec![],
                        frag_reuse_index: Some(fri),
                    },
                    None,
                );
                let v1_dataset =
                    crate::dataset::write::CommitBuilder::new(Arc::new(dataset.clone()))
                        .execute(tx)
                        .await
                        .unwrap();

                let post_scan = v1_dataset
                    .scan()
                    .project(&["id"])
                    .unwrap()
                    .with_row_id()
                    .try_into_batch()
                    .await
                    .unwrap();
                let post_ids = post_scan["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values();
                let post_addrs = post_scan[ROW_ID].as_primitive::<UInt64Type>().values();
                let id_to_new_addr: HashMap<i32, u64> = post_ids
                    .iter()
                    .copied()
                    .zip(post_addrs.iter().copied())
                    .collect();

                let mut v1_map: HashMap<u64, Option<u64>> = HashMap::new();
                for (old_addr, logical_id) in &old_addr_to_id {
                    v1_map.insert(*old_addr, id_to_new_addr.get(logical_id).copied());
                }
                assert!(
                    v1_map.values().any(|v| v.is_none()),
                    "V1Translate map must include at least one deleted row"
                );
                assert!(
                    v1_map
                        .iter()
                        .any(|(old, new)| matches!(new, Some(n) if n != old)),
                    "V1Translate map must include at least one moved row"
                );
                assert!(
                    v1_dataset.fragments().len() >= 2,
                    "V1Translate test must span >= 2 new fragments so owned_fragments filters rows"
                );

                // Restrict `owned_fragments` to ONLY the first new fragment ID (post-V1Translate!)
                // and also add outgoing moves + deletes on top of post-V1Translate addresses.
                let new_frag_0 = v1_dataset.fragments()[0].id as u32;
                let mut v1_owned = RoaringBitmap::new();
                v1_owned.insert(new_frag_0);
                let mut v1_outgoing = HashMap::new();
                for (idx, &addr) in post_addrs.iter().enumerate() {
                    if (addr >> 32) as u32 == new_frag_0 {
                        if idx % 4 == 0 {
                            v1_outgoing.insert(addr, Some((99u64 << 32) | (idx as u64)));
                        } else if idx % 4 == 1 {
                            v1_outgoing.insert(addr, None);
                        }
                    }
                }
                let expected_v1 = independent_remap_oracle(
                    &src_parts,
                    Some(&v1_map),
                    Some(&v1_owned),
                    &v1_outgoing,
                );
                assert!(
                    expected_v1.iter().any(|p| !p.is_empty()),
                    "V1Translate + owned_fragments test must retain surviving rows"
                );

                let v1_opened = v1_dataset
                    .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                let v1_out_dir = v1_dataset
                    .indices_dir()
                    .join(uuid::Uuid::new_v4().to_string());
                let v1_remap = RowAddrRemap::direct(v1_outgoing);
                match variant {
                    Variant::FlatF32 => {
                        IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                            v1_dataset.clone(),
                            "vec".to_string(),
                            v1_out_dir.clone(),
                            v1_opened,
                        )
                        .unwrap()
                        .remap_with_stream_options(
                            RowAddrTranslator::sync(v1_remap),
                            Some(&v1_owned),
                            Some(0),
                            None,
                            None,
                            Some(5),
                        )
                        .await
                        .unwrap();
                    }
                    Variant::SqF32 => {
                        IvfIndexBuilder::<FlatIndex, ScalarQuantizer>::new_remapper(
                            v1_dataset.clone(),
                            "vec".to_string(),
                            v1_out_dir.clone(),
                            v1_opened,
                        )
                        .unwrap()
                        .remap_with_stream_options(
                            RowAddrTranslator::sync(v1_remap),
                            Some(&v1_owned),
                            Some(0),
                            None,
                            None,
                            Some(5),
                        )
                        .await
                        .unwrap();
                    }
                    _ => unreachable!(),
                }
                let (_, v1_out_parts) = read_raw_aux_partitions(
                    &store,
                    &v1_out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                    ROW_ID,
                    payload_col,
                )
                .await;
                assert_eq!(
                    v1_out_parts, expected_v1,
                    "V1Translate + owned_fragments + outgoing remap mismatch for {variant:?}"
                );
            }
        }
        assert_eq!(
            v1_translate_cases_executed, 2,
            "V1Translate composition branch must execute for both V2.3 FlatF32 and SqF32"
        );

        // Verify null `_rowid` with backing address `0` is dropped by `remap_stream_chunk`
        // rather than mistaken for valid row address `0`.
        {
            let dir = TempStrDir::default();
            let store = Storage::local();
            let store_arc = Arc::new(store.clone());
            let index_dir = Path::from(dir.as_ref());
            let dim = 4usize;
            let mut nb = NullBufferBuilder::new(3);
            nb.append_null();
            nb.append_non_null();
            nb.append_null();
            let ids = UInt64Array::new(ScalarBuffer::from(vec![0u64, 7, 0]), nb.finish());
            let vals = Float32Array::from_iter_values((0..3 * dim).map(|i| i as f32));
            let vecs = FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![
                lance_core::ROW_ID_FIELD.as_ref().clone(),
                Field::new(FLAT_COLUMN, vecs.data_type().clone(), true),
            ]));
            let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(vecs)]).unwrap();
            let aux_path = index_dir.join(INDEX_AUXILIARY_FILE_NAME);
            let mut writer = file_versions::create_writer(
                ConcreteFileVersion::V2_3,
                store.create(&aux_path).await.unwrap(),
                batch.schema_ref().as_ref().try_into().unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap();
            writer.write_batch(&batch).await.unwrap();
            let mut ivf = IvfModel::empty();
            ivf.add_partition(3);
            let ivf_pb = lance_index::pb::Ivf::try_from(&ivf).unwrap();
            let pos = writer
                .add_global_buffer(prost::Message::encode_to_vec(&ivf_pb).into())
                .await
                .unwrap();
            writer.add_schema_metadata(
                lance_index::vector::ivf::storage::IVF_METADATA_KEY,
                pos.to_string(),
            );
            writer.add_schema_metadata(
                lance_index::vector::DISTANCE_TYPE_KEY,
                DistanceType::L2.to_string(),
            );
            let meta_json =
                serde_json::to_string(&lance_index::vector::flat::index::FlatMetadata { dim })
                    .unwrap();
            writer.add_schema_metadata(
                lance_index::vector::storage::STORAGE_METADATA_KEY,
                serde_json::to_string(&vec![meta_json]).unwrap(),
            );
            writer.finish().await.unwrap();

            let sched = ScanScheduler::new(
                store_arc.clone(),
                SchedulerConfig::max_bandwidth(&store_arc),
            );
            let fr = FileReader::try_open(
                sched
                    .open_file(&aux_path, &CachedFileSize::unknown())
                    .await
                    .unwrap(),
                None,
                Arc::default(),
                &LanceCache::no_cache(),
                FileReaderOptions::default(),
            )
            .await
            .unwrap();
            let storage =
                lance_index::vector::storage::IvfQuantizationStorage::<FlatQuantizer>::try_new(
                    fr, None,
                )
                .await
                .unwrap();
            let mut owned = RoaringBitmap::new();
            owned.insert(0);
            let mut map = HashMap::new();
            map.insert(0u64, Some(999u64));
            let out = remap_stream_chunk(
                &storage,
                &RowAddrTranslator::sync(RowAddrRemap::direct(map)),
                Some(&owned),
                &lance_core::ROW_ID_FIELD,
                batch,
            )
            .await
            .unwrap();
            assert_eq!(out.num_rows(), 1);
            assert_eq!(out[ROW_ID].as_primitive::<UInt64Type>().values(), &[7u64]);
            let _ = std::any::TypeId::of::<FlatBinStorage>();
        }
    }

    #[tokio::test]
    async fn test_remap_flat_rq_packed_subrange_splits_32_row_block() {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 64usize;

        // 100 rows across 2 fragments (60 + 40), single partition P=1 so one
        // packed RQ partition has 3 full 32-row blocks + 4 tail rows.
        let b0 = make_rq_vector_batch(0, 60, dim, 5150);
        let b1 = make_rq_vector_batch(60, 40, dim, 6160);
        let schema = b0.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(b0)], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(b1)], schema), None)
            .await
            .unwrap();

        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::new(1),
            RQBuildParams::new(5),
        );
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_rq5".into()),
                &params,
                true,
            )
            .await
            .unwrap();

        let idx_meta = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|m| m.name == "vec_rq5")
            .unwrap()
            .clone();
        let opened = dataset
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let src_ivf = opened
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert!(src_ivf.storage().metadata().packed);
        let src_rows = read_rq5_rows_by_addr(&opened).await;
        assert_eq!(src_rows.len(), 100);

        // Build deletes + moves right on 32-row packed block AND 37-row subrange boundaries!
        let mut all_addrs: Vec<u64> = src_rows.keys().copied().collect();
        all_addrs.sort_unstable();
        let delete_positions = [0usize, 31, 32, 36, 37, 63, 64, 73, 74, 99];
        let mut outgoing = HashMap::new();
        for (pos, &addr) in all_addrs.iter().enumerate() {
            if delete_positions.contains(&pos) {
                outgoing.insert(addr, None);
            } else if pos % 5 == 0 {
                outgoing.insert(addr, Some((8u64 << 32) | (pos as u64 + 1000)));
            }
        }
        // Also test owned_fragments excluding part of the partition (keep frag 0 only vs both).
        let mut owned = RoaringBitmap::new();
        owned.insert(0);
        owned.insert(1);

        let expected: HashMap<u64, RqRowSnapshot> = src_rows
            .into_iter()
            .filter_map(|(addr, snap)| {
                let frag = (addr >> 32) as u32;
                if !owned.contains(frag) {
                    return None;
                }
                match outgoing.get(&addr) {
                    Some(Some(new_addr)) => Some((*new_addr, snap)),
                    Some(None) => None,
                    None => Some((addr, snap)),
                }
            })
            .collect();
        assert_eq!(expected.len(), 90);

        let streamed_uuid = uuid::Uuid::new_v4();
        let streamed_dir = dataset.indices_dir().join(streamed_uuid.to_string());
        let streamed_counter = Arc::new(AtomicUsize::new(0));
        let remap = RowAddrRemap::direct(outgoing);
        IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
            dataset.clone(),
            "vec".to_string(),
            streamed_dir,
            opened.clone(),
        )
        .unwrap()
        .remap_with_stream_options(
            RowAddrTranslator::sync(remap.clone()),
            Some(&owned),
            Some(0),
            Some(Arc::clone(&streamed_counter)),
            None,
            // Splits 32-row packed blocks at rows 37 and 74!
            Some(37),
        )
        .await
        .unwrap();
        assert_eq!(streamed_counter.load(Ordering::SeqCst), 1);

        let ref_uuid = uuid::Uuid::new_v4();
        let ref_dir = dataset.indices_dir().join(ref_uuid.to_string());
        IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new_remapper(
            dataset.clone(),
            "vec".to_string(),
            ref_dir,
            opened,
        )
        .unwrap()
        .remap_with_stream_options(
            RowAddrTranslator::sync(remap),
            Some(&owned),
            Some(usize::MAX),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        let mut streamed_meta = idx_meta.clone();
        streamed_meta.uuid = streamed_uuid;
        streamed_meta.files = None;
        let mut ref_meta = idx_meta;
        ref_meta.uuid = ref_uuid;
        ref_meta.files = None;

        let streamed_idx = dataset
            .open_vector_index_from_metadata("vec", &streamed_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ref_idx = dataset
            .open_vector_index_from_metadata("vec", &ref_meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        let got_streamed = read_rq5_rows_by_addr(&streamed_idx).await;
        let got_ref = read_rq5_rows_by_addr(&ref_idx).await;
        assert_eq!(got_streamed, expected);
        assert_eq!(got_streamed, got_ref);
    }

    #[tokio::test]
    async fn test_remap_partial_ownership_missing_physical_rows_and_multivector() {
        use arrow::buffer::OffsetBuffer;
        use arrow_array::{Int32Array, ListArray};
        use lance_index::vector::flat::storage::FLAT_COLUMN;

        // (a) Partial ownership (80 stored in frag 0 + 20 stored in frag 1,
        // remapped with owned_fragments = {1}) AND (b) missing `physical_rows`.
        {
            let dir = TempStrDir::default();
            let uri = dir.as_str();
            let dim = 16usize;
            let make_batch = |start: i32, count: usize, seed: u64| {
                let mut rng = StdRng::seed_from_u64(seed);
                let ids = Int32Array::from_iter_values(start..start + count as i32);
                let vals =
                    Float32Array::from_iter_values((0..count * dim).map(|_| rng.random::<f32>()));
                let vecs = FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap();
                let schema = Arc::new(ArrowSchema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("vec", vecs.data_type().clone(), false),
                ]));
                RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(vecs)]).unwrap()
            };
            let b0 = make_batch(0, 80, 7001);
            let b1 = make_batch(80, 20, 7002);
            let schema = b0.schema();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(b0)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Overwrite,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .append(RecordBatchIterator::new([Ok(b1)], schema), None)
                .await
                .unwrap();

            let params =
                VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(2));
            dataset
                .create_index(
                    &["vec"],
                    IndexType::Vector,
                    Some("vec_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();

            // Simulate missing `physical_rows` in manifest metadata to prove
            // admission uses `storage.schema()` and `partition_size()` only.
            let mut manifest_without_phys = dataset.manifest.as_ref().clone();
            for frag in Arc::make_mut(&mut manifest_without_phys.fragments) {
                frag.physical_rows = None;
            }
            dataset.manifest = Arc::new(manifest_without_phys);

            let idx_meta = dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .find(|m| m.name == "vec_idx")
                .unwrap()
                .clone();
            let store = dataset.storage(None).await.unwrap();
            let src_aux = dataset
                .indices_dir()
                .join(idx_meta.uuid.to_string())
                .join(INDEX_AUXILIARY_FILE_NAME);
            let (_, src_parts) =
                read_raw_aux_partitions(&store, &src_aux, ROW_ID, FLAT_COLUMN).await;
            assert_eq!(src_parts.iter().map(Vec::len).sum::<usize>(), 100);

            let mut owned = RoaringBitmap::new();
            owned.insert(1);
            let empty_map = HashMap::new();
            let expected = independent_remap_oracle(&src_parts, None, Some(&owned), &empty_map);
            assert_eq!(expected.iter().map(Vec::len).sum::<usize>(), 20);

            let opened = dataset
                .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let out_dir = dataset.indices_dir().join(uuid::Uuid::new_v4().to_string());
            let budget = Arc::new(
                crate::index::vector::bounded_partition_stream::SharedDecodedBudget::new(
                    16 * 1024,
                    1,
                ),
            );
            IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                dataset.clone(),
                "vec".to_string(),
                out_dir.clone(),
                opened,
            )
            .unwrap()
            .remap_with_stream_options(
                RowAddrTranslator::sync(RowAddrRemap::empty()),
                Some(&owned),
                Some(0),
                None,
                Some(budget),
                Some(9),
            )
            .await
            .unwrap();
            let (_, out_parts) = read_raw_aux_partitions(
                &store,
                &out_dir.join(INDEX_AUXILIARY_FILE_NAME),
                ROW_ID,
                FLAT_COLUMN,
            )
            .await;
            assert_eq!(out_parts, expected);
        }

        // (c) Multivector `List<FixedSizeList<Float32>>` `IVF_FLAT` remap:
        // 25 rows x 3 vectors/row = 75 stored sub-vectors; verifies duplicate
        // `_rowid` preservation in exact order and reopened ANN query parity.
        {
            let dir = TempStrDir::default();
            let uri = dir.as_str();
            let dim = 8usize;
            let vecs_per_row = 3usize;
            let make_mv_batch = |start: i32, count: usize, seed: u64| {
                let mut rng = StdRng::seed_from_u64(seed);
                let ids = Int32Array::from_iter_values(start..start + count as i32);
                let total_vecs = count * vecs_per_row;
                let vals = Float32Array::from_iter_values(
                    (0..total_vecs * dim).map(|_| rng.random::<f32>() + 0.1),
                );
                let fsl = FixedSizeListArray::try_new_from_values(vals, dim as i32).unwrap();
                let item_field = Arc::new(Field::new("item", fsl.data_type().clone(), true));
                let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(vecs_per_row, count));
                let list = ListArray::new(item_field, offsets, Arc::new(fsl), None);
                let schema = Arc::new(ArrowSchema::new(vec![
                    Field::new("id", DataType::Int32, false),
                    Field::new("mv", list.data_type().clone(), false),
                ]));
                RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(list)]).unwrap()
            };

            let b0 = make_mv_batch(0, 15, 8001);
            let b1 = make_mv_batch(15, 10, 8002);
            let schema = b0.schema();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(b0)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Overwrite,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .append(RecordBatchIterator::new([Ok(b1)], schema), None)
                .await
                .unwrap();

            let params = VectorIndexParams::with_ivf_flat_params(
                DistanceType::Cosine,
                IvfBuildParams::new(2),
            );
            dataset
                .create_index(
                    &["mv"],
                    IndexType::Vector,
                    Some("mv_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();

            let idx_meta = dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .find(|m| m.name == "mv_idx")
                .unwrap()
                .clone();
            let store = dataset.storage(None).await.unwrap();
            let src_aux = dataset
                .indices_dir()
                .join(idx_meta.uuid.to_string())
                .join(INDEX_AUXILIARY_FILE_NAME);
            let (_, src_parts) =
                read_raw_aux_partitions(&store, &src_aux, ROW_ID, FLAT_COLUMN).await;
            assert_eq!(src_parts.iter().map(Vec::len).sum::<usize>(), 75);

            // Delete some rows and move others; verify every surviving row keeps
            // ALL 3 of its sub-vectors in exact order!
            let mut outgoing = HashMap::new();
            for frag_row in 0..15u64 {
                if frag_row % 3 == 0 {
                    outgoing.insert(frag_row, None);
                } else {
                    outgoing.insert(frag_row, Some((5u64 << 32) | (frag_row + 100)));
                }
            }
            let expected = independent_remap_oracle(&src_parts, None, None, &outgoing);
            // 10 surviving rows in frag 0 + 10 in frag 1 = 20 rows x 3 sub-vectors = 60.
            assert_eq!(expected.iter().map(Vec::len).sum::<usize>(), 60);

            let opened = dataset
                .open_vector_index("mv", &idx_meta.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let streamed_uuid = uuid::Uuid::new_v4();
            let streamed_dir = dataset.indices_dir().join(streamed_uuid.to_string());
            let remap = RowAddrRemap::direct(outgoing);
            IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                dataset.clone(),
                "mv".to_string(),
                streamed_dir.clone(),
                opened.clone(),
            )
            .unwrap()
            .remap_with_stream_options(
                RowAddrTranslator::sync(remap.clone()),
                None,
                Some(0),
                None,
                None,
                Some(7),
            )
            .await
            .unwrap();

            let ref_uuid = uuid::Uuid::new_v4();
            let ref_dir = dataset.indices_dir().join(ref_uuid.to_string());
            IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
                dataset.clone(),
                "mv".to_string(),
                ref_dir,
                opened,
            )
            .unwrap()
            .remap_with_stream_options(
                RowAddrTranslator::sync(remap),
                None,
                Some(usize::MAX),
                None,
                None,
                None,
            )
            .await
            .unwrap();

            let (_, out_parts) = read_raw_aux_partitions(
                &store,
                &streamed_dir.join(INDEX_AUXILIARY_FILE_NAME),
                ROW_ID,
                FLAT_COLUMN,
            )
            .await;
            assert_eq!(out_parts, expected);

            let mut streamed_meta = idx_meta.clone();
            streamed_meta.uuid = streamed_uuid;
            streamed_meta.files = None;
            let mut ref_meta = idx_meta;
            ref_meta.uuid = ref_uuid;
            ref_meta.files = None;
            let streamed_idx = dataset
                .open_vector_index_from_metadata("mv", &streamed_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let ref_idx = dataset
                .open_vector_index_from_metadata("mv", &ref_meta, &NoOpMetricsCollector)
                .await
                .unwrap();
            let q_vals = Float32Array::from_iter_values((0..dim).map(|i| (i as f32) * 0.2 + 0.1));
            let query = lance_index::vector::Query {
                column: "mv".to_string(),
                key: Arc::new(q_vals),
                k: 5,
                lower_bound: None,
                upper_bound: None,
                minimum_nprobes: 2,
                maximum_nprobes: Some(2),
                search_effort: 0.5,
                ef: None,
                refine_factor: None,
                metric_type: Some(DistanceType::Cosine),
                use_index: true,
                query_parallelism: lance_index::vector::DEFAULT_QUERY_PARALLELISM,
                dist_q_c: 0.0,
                approx_mode: Default::default(),
                segment_ef: Default::default(),
                rq_graph_scoring: Default::default(),
            };
            let pre_filter = Arc::new(lance_index::prefilter::NoFilter);
            let (got_parts, _) = streamed_idx.find_partitions(&query).unwrap();
            let (want_parts, _) = ref_idx.find_partitions(&query).unwrap();
            assert_eq!(got_parts, want_parts);
            for pid in 0..streamed_idx.ivf_model().num_partitions() {
                let got = streamed_idx
                    .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                    .await
                    .unwrap();
                let want = ref_idx
                    .search_in_partition(pid, &query, pre_filter.clone(), &NoOpMetricsCollector)
                    .await
                    .unwrap();
                assert_eq!(got, want);
            }
        }
    }

    #[tokio::test]
    async fn test_remap_stream_chunk_sync_vs_batch_parity_and_chunking() {
        use lance_index::scalar::BatchRowIdRemapper;
        #[cfg(debug_assertions)]
        use lance_index::scalar::LEGACY_TRAFFIC_ONLY;
        use lance_index::vector::storage::IvfQuantizationStorage;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct RecordingRemapper {
            mapping: HashMap<u64, Option<u64>>,
            max_chunk: AtomicUsize,
            calls: AtomicUsize,
            corrupt_len: bool,
        }

        #[async_trait::async_trait]
        impl BatchRowIdRemapper for RecordingRemapper {
            async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.max_chunk.fetch_max(row_ids.len(), Ordering::Relaxed);
                if self.corrupt_len {
                    return Ok(Vec::new());
                }
                Ok(row_ids
                    .iter()
                    .map(|id| self.mapping.get(id).copied().unwrap_or(Some(*id)))
                    .collect())
            }
        }

        // Build a minimal real `IvfQuantizationStorage<FlatQuantizer>` via an empty table.
        let dir = TempStrDir::default();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, true),
            Field::new("val", DataType::Int32, false),
        ]));
        let identity_field = Field::new(ROW_ID, DataType::UInt64, false);

        // Minimal 1-row storage just to exercise `remap_stream_chunk` with no read-time remapper.
        let init_vecs =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0f32, 2.0]), 2)
                .unwrap();
        let init_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            init_vecs.data_type().clone(),
            false,
        )]));
        let init_batch =
            RecordBatch::try_new(init_schema.clone(), vec![Arc::new(init_vecs)]).unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(init_batch)], init_schema),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        let params =
            VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(1));
        ds.create_index(&["vec"], IndexType::Vector, Some("v".into()), &params, true)
            .await
            .unwrap();
        let idx_meta = ds.load_indices().await.unwrap()[0].clone();
        let opened = ds
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let ivf = opened
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, FlatQuantizer>>()
            .unwrap();
        let storage: &IvfQuantizationStorage<FlatQuantizer> = ivf.storage();

        // > 65,536 rows with null `_rowid` slots, multiple fragments, deletes, moves, unchanged.
        const N: usize = 70_000;
        let row_ids = UInt64Array::from_iter((0..N).map(|i| {
            if i % 19 == 0 {
                None
            } else {
                Some((((i % 4) as u64) << 32) | (i as u64))
            }
        }));
        let vals = arrow_array::Int32Array::from_iter_values((0..N).map(|i| i as i32));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(row_ids), Arc::new(vals)]).unwrap();

        let mut map = HashMap::new();
        for i in 0..N {
            let addr = (((i % 4) as u64) << 32) | (i as u64);
            match i % 7 {
                0 => {
                    map.insert(addr, None);
                }
                1 => {
                    map.insert(addr, Some((10u64 << 32) | (i as u64)));
                }
                _ => {}
            }
        }
        let mut owned = RoaringBitmap::new();
        owned.insert(0);
        owned.insert(2);

        let sync_t = RowAddrTranslator::sync(RowAddrRemap::direct(map.clone()));
        let rec = Arc::new(RecordingRemapper {
            mapping: map.clone(),
            max_chunk: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            corrupt_len: false,
        });
        let batch_t = RowAddrTranslator::batch(rec.clone());

        // Without owned_fragments: exercises > 65,536 chunking.
        let exp_all = remap_stream_chunk(storage, &sync_t, None, &identity_field, batch.clone())
            .await
            .unwrap();
        let got_all = remap_stream_chunk(storage, &batch_t, None, &identity_field, batch.clone())
            .await
            .unwrap();
        assert_eq!(got_all, exp_all);
        assert!(rec.calls.load(Ordering::Relaxed) >= 2);
        assert!(rec.max_chunk.load(Ordering::Relaxed) <= 64 * 1024);

        // With owned_fragments subset: exact parity.
        let exp_owned = remap_stream_chunk(
            storage,
            &sync_t,
            Some(&owned),
            &identity_field,
            batch.clone(),
        )
        .await
        .unwrap();
        let got_owned = remap_stream_chunk(
            storage,
            &batch_t,
            Some(&owned),
            &identity_field,
            batch.clone(),
        )
        .await
        .unwrap();
        assert_eq!(got_owned, exp_owned);

        // All-unowned chunk returns empty AND still enforces `LEGACY_TRAFFIC_ONLY`.
        let empty_owned = RoaringBitmap::new();
        let got_empty = remap_stream_chunk(
            storage,
            &batch_t,
            Some(&empty_owned),
            &identity_field,
            batch.clone(),
        )
        .await
        .unwrap();
        assert_eq!(got_empty.num_rows(), 0);
        #[cfg(debug_assertions)]
        {
            let legacy_err = LEGACY_TRAFFIC_ONLY
                .scope(
                    (),
                    remap_stream_chunk(
                        storage,
                        &batch_t,
                        Some(&empty_owned),
                        &identity_field,
                        batch.clone(),
                    ),
                )
                .await
                .unwrap_err();
            assert!(
                legacy_err
                    .to_string()
                    .contains("legacy-only operation entered batch row-ID remapping")
            );
        }

        // Length mismatch from a buggy BatchRowIdRemapper fails cleanly.
        let bad_t = RowAddrTranslator::batch(Arc::new(RecordingRemapper {
            mapping: HashMap::new(),
            max_chunk: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            corrupt_len: true,
        }));
        let err = remap_stream_chunk(storage, &bad_t, None, &identity_field, batch.slice(0, 16))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("returned 0 results"));
    }

    /// A streamed partition reads the same index file as the ordinary
    /// partitions loaded alongside it. Loads admitted after it must keep running
    /// while `merge_partitions` streams it; a paused load holding a page-reader
    /// lock would block the streamed read forever.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_remap_streamed_partition_with_concurrent_loads_completes() {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 16usize;
        let num_rows = 4096usize;
        let mut rng = StdRng::seed_from_u64(42);
        let values =
            Float32Array::from_iter_values((0..num_rows * dim).map(|_| rng.random::<f32>()));
        let vectors = FixedSizeListArray::try_new_from_values(values, dim as i32).unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            vectors.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let mut dataset = Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".into()),
                &VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(16)),
                true,
            )
            .await
            .unwrap();
        let idx_meta = dataset.load_indices().await.unwrap()[0].clone();
        let opened = dataset
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Stream one partition that is larger than both neighbours, so the
        // partition before it is still loading when its result arrives and the
        // partitions after it are already loading when it is written.
        let sizes = (0..opened.ivf_model().num_partitions())
            .map(|pid| opened.partition_size(pid))
            .collect::<Vec<_>>();
        let streamed_pid = (1..sizes.len() - 1)
            .find(|&pid| sizes[pid] > sizes[pid - 1].max(sizes[pid + 1]))
            .expect("some interior partition is larger than both neighbours");
        let row_bytes = estimate_schema_row_bytes(
            &opened
                .as_any()
                .downcast_ref::<IVFIndex<FlatIndex, FlatQuantizer>>()
                .unwrap()
                .storage()
                .schema(),
        );
        let threshold_bytes = sizes[streamed_pid - 1].max(sizes[streamed_pid + 1]) * row_bytes;

        let streamed_count = Arc::new(AtomicUsize::new(0));
        let out_dir = dataset.indices_dir().join(uuid::Uuid::new_v4().to_string());
        let mut remapper = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_remapper(
            dataset.clone(),
            "vec".to_string(),
            out_dir,
            opened,
        )
        .unwrap();
        tokio::time::timeout(
            std::time::Duration::from_secs(120),
            Box::pin(remapper.remap_with_stream_threshold(
                RowAddrTranslator::sync(RowAddrRemap::empty()),
                None,
                Some(threshold_bytes),
                Some(Arc::clone(&streamed_count)),
            )),
        )
        .await
        .expect("remap hung while streaming a partition")
        .unwrap();
        assert!(streamed_count.load(Ordering::SeqCst) >= 1);
        assert!(streamed_count.load(Ordering::SeqCst) < sizes.len());
    }

    #[tokio::test]
    async fn test_ivf_builder_fresh_and_incremental_merge_memory_pool_parity() {
        use std::collections::HashMap;

        use datafusion::execution::memory_pool::MemoryPool;
        use lance_index::optimize::OptimizeOptions;
        use lance_index::vector::hnsw::HNSW;
        use lance_index::vector::hnsw::builder::HnswBuildParams;
        use lance_index::vector::pq::{PQBuildParams, ProductQuantizer};
        use lance_index::vector::sq::ScalarQuantizer;
        use lance_index::vector::sq::builder::SQBuildParams;
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
        use lance_index::vector::v3::shuffler::memory::VectorMemoryPoolSpillMetrics;
        use roaring::RoaringBitmap;
        use uuid::Uuid;

        use crate::index::vector::builder::memory_pool::NoGrowMemoryPool;

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let dim = 32usize;
        let num_rows = 1200usize;
        let make_vec_batch = |start_idx: usize, count: usize| -> RecordBatch {
            let values: Vec<f32> = (start_idx..(start_idx + count))
                .flat_map(|r| {
                    let cluster = (r % 8) as f32 * 5.0;
                    (0..dim).map(move |d| cluster + ((r * 31 + d * 17) % 100) as f32 * 0.01)
                })
                .collect();
            let vectors =
                FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32)
                    .unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "vec",
                vectors.data_type().clone(),
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(vectors)]).unwrap()
        };

        let batch1 = make_vec_batch(0, num_rows);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch1.clone())], batch1.schema()),
            uri,
            None,
        )
        .await
        .unwrap();

        let format_version = crate::index::vector::dataset_format_version(&dataset);
        let ivf_params = IvfBuildParams::new(8);

        // 1. Fresh IVF_FLAT under tight NoGrowMemoryPool with mild pool contention
        //    so `TwoFileShuffler` exercises reactive `try_grow -> Err` flushing
        //    even with pool-bounded scan batches, keeps peak <= limit, frees to 0.
        let flat_before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let flat_pool = NoGrowMemoryPool::new(64 * 1024);
        let flat_pool_dyn: Arc<dyn MemoryPool> = flat_pool.clone();
        let shuffle_contender =
            datafusion::execution::memory_pool::MemoryConsumer::new("ShuffleContender")
                .register(&flat_pool_dyn);
        // Leave 30 KiB free (pool-derived batch target is 32 KiB, flush headroom
        // reserves 16 KiB -> 14 KiB free for accumulation): the first ~10 KiB
        // bounded batch accumulates without shrinking headroom, and the second
        // ~10 KiB batch hits `try_grow -> Err` while `accumulated` is non-empty.
        shuffle_contender.try_grow(34 * 1024).unwrap();
        let flat_dir = dataset.indices_dir().join("pool-fresh-flat");
        let flat_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut flat_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            flat_dir.clone(),
            DistanceType::L2,
            flat_shuffler,
            Some(ivf_params.clone()),
            Some(()),
            (),
            None,
        )
        .unwrap();
        flat_builder.with_memory_pool(Arc::clone(&flat_pool_dyn));
        let flat_summary = flat_builder.build().await.unwrap();
        let flat_after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert_eq!(flat_summary.num_vectors_shuffled, num_rows);
        assert!(
            flat_after.static_oversized_stream_routes > flat_before.static_oversized_stream_routes
                || flat_after.window_split_events > flat_before.window_split_events
                || flat_after.fresh_stream_fallbacks > flat_before.fresh_stream_fallbacks,
            "expected static or reactive streaming route under 64 KiB pool: before={flat_before:?}, after={flat_after:?}"
        );
        assert!(
            flat_after.shuffler_try_grow_err_flushes > flat_before.shuffler_try_grow_err_flushes,
            "expected reactive shuffler try_grow flush under contended 64 KiB pool: before={flat_before:?}, after={flat_after:?}"
        );
        assert!(flat_pool.peak_reserved() <= 64 * 1024);
        drop(flat_builder);
        drop(shuffle_contender);
        assert_eq!(flat_pool.reserved(), 0);

        // 1b. Shared-pool contention: large enough pool limit so partitions do
        //     not statically pre-route, while an external consumer holds most
        //     of the pool so `try_grow -> Err` triggers pure reactive window
        //     splits / fresh streaming fallbacks.
        let contend_before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let contend_pool = NoGrowMemoryPool::new(4 * 1024 * 1024);
        let contend_pool_dyn: Arc<dyn MemoryPool> = contend_pool.clone();
        // Hold 4 MiB - 24 KiB during partition build: the multi-partition
        // window (~180 KiB) fails admission -> `window_split_events > 0`, AND
        // individual partitions (~30 KiB each > 24 KiB free) also fail
        // singleton admission -> `fresh_stream_fallbacks > 0`!
        let external_holder =
            datafusion::execution::memory_pool::MemoryConsumer::new("ExternalContender")
                .register(&contend_pool_dyn);
        let contend_dir = dataset.indices_dir().join("pool-fresh-flat-contend");
        let contend_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut contend_builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            contend_dir.clone(),
            DistanceType::L2,
            contend_shuffler,
            Some(ivf_params.clone()),
            Some(()),
            (),
            None,
        )
        .unwrap();
        contend_builder.with_memory_pool(Arc::clone(&contend_pool_dyn));
        // Shuffle with ample room, then apply contention across partition build
        // so both `window_split_events` and `fresh_stream_fallbacks` trigger
        // independently on the shared pool.
        let scan_stream = dataset
            .scan()
            .project(&["vec"])
            .unwrap()
            .with_row_id()
            .try_into_stream()
            .await
            .unwrap();
        let centroids = {
            let mut ivf_b = IvfBuildParams::new(8);
            ivf_b.max_iters = 5;
            crate::index::vector::ivf::build_ivf_model_with_options(
                &dataset,
                "vec",
                16,
                DistanceType::L2,
                &ivf_b,
                None,
                Arc::new(lance_index::progress::NoopIndexBuildProgress),
                crate::index::vector::ivf::IvfTraining::IndexBuild(
                    lance_linalg::distance::l2::F32L2Kernel::Standard,
                ),
            )
            .await
            .unwrap()
        };
        contend_builder
            .with_ivf(centroids)
            .with_quantizer(FlatQuantizer::new(16, DistanceType::L2));
        contend_builder
            .shuffle_data(Some(scan_stream))
            .await
            .unwrap();
        let hold_bytes = (4 * 1024 * 1024usize)
            .saturating_sub(contend_pool.reserved())
            .saturating_sub(24 * 1024);
        external_holder.try_grow(hold_bytes).unwrap();
        let contend_summary = contend_builder.build().await.unwrap();
        let contend_after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert_eq!(contend_summary.num_vectors_shuffled, num_rows);
        assert_eq!(
            contend_after.static_oversized_stream_routes,
            contend_before.static_oversized_stream_routes,
            "contention test must trigger pure reactive fallback, not static pre-routing"
        );
        assert!(
            contend_after.window_split_events > contend_before.window_split_events,
            "expected reactive window split under pool contention: before={contend_before:?}, after={contend_after:?}"
        );
        assert!(
            contend_after.fresh_stream_fallbacks > contend_before.fresh_stream_fallbacks,
            "expected reactive fresh streaming fallback under pool contention: before={contend_before:?}, after={contend_after:?}"
        );
        assert!(contend_pool.peak_reserved() <= 4 * 1024 * 1024);
        drop(contend_builder);
        drop(external_holder);
        assert_eq!(contend_pool.reserved(), 0);

        // 2. Fresh IVF_PQ under tight NoGrowMemoryPool.
        let pq_params = PQBuildParams::new(4, 8);
        let pq_pool = NoGrowMemoryPool::new(48 * 1024);
        let pq_pool_dyn: Arc<dyn MemoryPool> = pq_pool.clone();
        let pq_dir = dataset.indices_dir().join("pool-fresh-pq");
        let pq_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut pq_builder = IvfIndexBuilder::<FlatIndex, ProductQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            pq_dir.clone(),
            DistanceType::L2,
            pq_shuffler,
            Some(ivf_params.clone()),
            Some(pq_params.clone()),
            (),
            None,
        )
        .unwrap();
        pq_builder.with_memory_pool(Arc::clone(&pq_pool_dyn));
        let pq_summary = pq_builder.build().await.unwrap();
        assert_eq!(pq_summary.num_vectors_shuffled, num_rows);
        assert!(pq_pool.peak_reserved() <= 48 * 1024);
        drop(pq_builder);
        assert_eq!(pq_pool.reserved(), 0);

        // 3. Fresh IVF_RQ under tight NoGrowMemoryPool.
        let rq_params = RQBuildParams::new(1);
        let rq_pool = NoGrowMemoryPool::new(48 * 1024);
        let rq_pool_dyn: Arc<dyn MemoryPool> = rq_pool.clone();
        let rq_dir = dataset.indices_dir().join("pool-fresh-rq");
        let rq_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut rq_builder = IvfIndexBuilder::<FlatIndex, RabitQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            rq_dir.clone(),
            DistanceType::L2,
            rq_shuffler,
            Some(ivf_params.clone()),
            Some(rq_params.clone()),
            (),
            None,
        )
        .unwrap();
        rq_builder.with_memory_pool(Arc::clone(&rq_pool_dyn));
        let rq_summary = rq_builder.build().await.unwrap();
        assert_eq!(rq_summary.num_vectors_shuffled, num_rows);
        assert!(rq_pool.peak_reserved() <= 48 * 1024);
        drop(rq_builder);
        assert_eq!(rq_pool.reserved(), 0);

        // 4. Fresh IVF_HNSW_SQ under NoGrowMemoryPool:
        //    (a) Pool too small for one non-spillable HNSW partition (256 KiB)
        //        fails cleanly with ResourcesExhausted and releases all leases.
        let sq_params = SQBuildParams::default();
        let hnsw_params = HnswBuildParams::default();
        let tiny_hnsw_pool = NoGrowMemoryPool::new(256 * 1024);
        let tiny_hnsw_pool_dyn: Arc<dyn MemoryPool> = tiny_hnsw_pool.clone();
        let tiny_hnsw_dir = dataset.indices_dir().join("pool-fresh-hnsw-sq-tiny");
        let tiny_hnsw_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut tiny_hnsw_builder = IvfIndexBuilder::<HNSW, ScalarQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            tiny_hnsw_dir,
            DistanceType::L2,
            tiny_hnsw_shuffler,
            Some(ivf_params.clone()),
            Some(sq_params.clone()),
            hnsw_params.clone(),
            None,
        )
        .unwrap();
        tiny_hnsw_builder.with_memory_pool(Arc::clone(&tiny_hnsw_pool_dyn));
        let Err(hnsw_err) = tiny_hnsw_builder.build().await else {
            panic!("non-spillable HNSW partition exceeding pool must fail with ResourcesExhausted");
        };
        assert!(
            hnsw_err.to_string().contains("ResourcesExhausted")
                || hnsw_err.to_string().contains("IVF memory broker"),
            "unexpected HNSW error: {hnsw_err}"
        );
        assert!(tiny_hnsw_pool.peak_reserved() <= 256 * 1024);
        // Dropping the failed builder drops any cached shuffle reader offsets.
        drop(tiny_hnsw_builder);
        assert_eq!(tiny_hnsw_pool.reserved(), 0);

        //    (b) Pool sized for single-partition HNSW (2 MiB) succeeds cleanly.
        let hnsw_pool = NoGrowMemoryPool::new(2 * 1024 * 1024);
        let hnsw_pool_dyn: Arc<dyn MemoryPool> = hnsw_pool.clone();
        let hnsw_dir = dataset.indices_dir().join("pool-fresh-hnsw-sq");
        let hnsw_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut hnsw_builder = IvfIndexBuilder::<HNSW, ScalarQuantizer>::new(
            dataset.clone(),
            "vec".to_string(),
            hnsw_dir,
            DistanceType::L2,
            hnsw_shuffler,
            Some(ivf_params.clone()),
            Some(sq_params),
            hnsw_params,
            None,
        )
        .unwrap();
        hnsw_builder.with_memory_pool(Arc::clone(&hnsw_pool_dyn));
        let hnsw_summary = hnsw_builder.build().await.unwrap();
        assert_eq!(hnsw_summary.num_vectors_shuffled, num_rows);
        assert!(hnsw_pool.peak_reserved() <= 2 * 1024 * 1024);
        // `IvfIndexBuilder` caches the completed shuffle reader for retries;
        // dropping the builder releases `TwoFileShuffleReader::offsets`.
        drop(hnsw_builder);
        assert_eq!(hnsw_pool.reserved(), 0);

        // 5. Incremental merge (IVF_PQ) with deleted rows and new rows
        //    under tight NoGrowMemoryPool vs unbounded merge: verify
        //    `merge_stream_fallbacks > 0` and exact row-set parity!
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("pq_idx".into()),
                &VectorIndexParams::with_ivf_pq_params(
                    DistanceType::L2,
                    IvfBuildParams::new(8),
                    pq_params.clone(),
                ),
                true,
            )
            .await
            .unwrap();
        // Append a second fragment and delete some rows from fragment 0 to
        // exercise `old_data_filter` during incremental merge.
        let batch2 = make_vec_batch(num_rows, 400);
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch2.clone())], batch2.schema()),
                None,
            )
            .await
            .unwrap();
        dataset.delete("_rowid < 100").await.unwrap();

        let new_frag_id = dataset
            .get_fragments()
            .last()
            .expect("appended fragment")
            .id() as u32;
        let idx_meta = dataset.load_indices().await.unwrap()[0].clone();
        let opened = dataset
            .open_vector_index("vec", &idx_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let opened_ivf = opened
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, ProductQuantizer>>()
            .unwrap();
        let mut effective_frags = RoaringBitmap::new();
        if let Some(bitmap) = idx_meta.fragment_bitmap.as_ref() {
            effective_frags |= bitmap;
        }
        // On tables without stable row IDs, stored row IDs are physical row
        // addresses even when `index_version < VECTOR_ROW_ADDR_DOMAIN_VERSION`.
        let address_domain =
            !dataset.manifest.uses_stable_row_ids() || idx_meta.results_are_row_addrs();
        let existing_source = ExistingIndex::with_coverage(
            Arc::clone(&opened),
            dataset.clone(),
            effective_frags,
            RoaringBitmap::new(),
            address_domain,
        );

        // Run unbounded incremental merge as oracle.
        let oracle_uuid = Uuid::new_v4();
        let oracle_dir = dataset.indices_dir().join(oracle_uuid.to_string());
        let oracle_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut oracle_builder = IvfIndexBuilder::<FlatIndex, ProductQuantizer>::new_incremental(
            dataset.clone(),
            "vec".to_string(),
            oracle_dir,
            DistanceType::L2,
            oracle_shuffler,
            (),
            None,
            OptimizeOptions::merge(1),
        )
        .unwrap();
        oracle_builder
            .with_ivf(opened_ivf.ivf_model().clone())
            .with_quantizer(
                opened_ivf
                    .quantizer()
                    .try_into()
                    .expect("expected ProductQuantizer"),
            )
            .with_fragment_filter(vec![new_frag_id])
            .with_existing_index_sources(vec![existing_source.clone()]);
        let oracle_summary = oracle_builder.build().await.unwrap();

        // Run shared-pool-contended incremental merge so partitions fit
        // `decoded_budget_bytes` statically while `try_grow -> Err` triggers
        // pure reactive `merge_stream_fallbacks > 0`.
        let merge_before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let merge_pool = NoGrowMemoryPool::new(4 * 1024 * 1024);
        let merge_pool_dyn: Arc<dyn MemoryPool> = merge_pool.clone();
        let merge_holder =
            datafusion::execution::memory_pool::MemoryConsumer::new("MergeContender")
                .register(&merge_pool_dyn);
        let tight_uuid = Uuid::new_v4();
        let tight_dir = dataset.indices_dir().join(tight_uuid.to_string());
        let tight_shuffler = create_owned_ivf_shuffler(8, format_version, None).unwrap();
        let mut tight_builder = IvfIndexBuilder::<FlatIndex, ProductQuantizer>::new_incremental(
            dataset.clone(),
            "vec".to_string(),
            tight_dir,
            DistanceType::L2,
            tight_shuffler,
            (),
            None,
            OptimizeOptions::merge(1),
        )
        .unwrap();
        tight_builder
            .with_memory_pool(Arc::clone(&merge_pool_dyn))
            .with_ivf(opened_ivf.ivf_model().clone())
            .with_quantizer(
                opened_ivf
                    .quantizer()
                    .try_into()
                    .expect("expected ProductQuantizer"),
            )
            .with_fragment_filter(vec![new_frag_id])
            .with_existing_index_sources(vec![existing_source]);
        // Shuffle the 400-row delta with headroom, then apply pool contention
        // across partition merge so `try_grow -> Err` triggers pure reactive
        // `merge_stream_fallbacks > 0`.
        let delta_stream = dataset
            .scan()
            .with_fragments(dataset.get_existing_fragment_metadata_from_ids(&[new_frag_id]))
            .project(&["vec"])
            .unwrap()
            .with_row_id()
            .try_into_stream()
            .await
            .unwrap();
        tight_builder
            .shuffle_data(Some(delta_stream))
            .await
            .unwrap();
        let merge_hold_bytes = (4 * 1024 * 1024usize)
            .saturating_sub(merge_pool.reserved())
            .saturating_sub(16 * 1024);
        merge_holder.try_grow(merge_hold_bytes).unwrap();
        let tight_summary = tight_builder.build().await.unwrap();
        let merge_after = VectorMemoryPoolSpillMetrics::global().snapshot();

        assert_eq!(
            merge_after.static_oversized_stream_routes, merge_before.static_oversized_stream_routes,
            "contended incremental merge must trigger pure reactive merge_stream_fallbacks"
        );
        assert!(
            merge_after.merge_stream_fallbacks > merge_before.merge_stream_fallbacks,
            "expected reactive incremental merge stream fallback under pool contention: before={merge_before:?}, after={merge_after:?}"
        );
        assert!(merge_pool.peak_reserved() <= 4 * 1024 * 1024);
        drop(tight_builder);
        drop(merge_holder);
        assert_eq!(merge_pool.reserved(), 0);
        assert_eq!(
            tight_summary.num_vectors_shuffled,
            oracle_summary.num_vectors_shuffled
        );

        // Compare final partition counts & row ID sets between oracle and tight merge.
        let load_row_ids_by_part = |uuid: Uuid| {
            let dataset = dataset.clone();
            async move {
                let idx = IVFIndex::<FlatIndex, ProductQuantizer>::try_new(
                    dataset.table_state.storage.clone(),
                    dataset.indices_dir(),
                    uuid,
                    None,
                    dataset.table_state.metadata_cache.as_ref(),
                    dataset.index_cache.for_index(&uuid, None),
                    HashMap::new(),
                    Default::default(),
                )
                .await
                .unwrap();
                let mut per_part = Vec::new();
                for pid in 0..idx.ivf_model().num_partitions() {
                    let mut ids = Vec::new();
                    if idx.partition_size(pid) > 0 {
                        let mut stream = idx
                            .partition_reader(pid, false, &NoOpMetricsCollector)
                            .await
                            .unwrap();
                        while let Some(batch) = stream.try_next().await.unwrap() {
                            ids.extend_from_slice(
                                batch[ROW_ID].as_primitive::<UInt64Type>().values(),
                            );
                        }
                    }
                    ids.sort_unstable();
                    per_part.push(ids);
                }
                per_part
            }
        };
        let oracle_parts = load_row_ids_by_part(oracle_uuid).await;
        let tight_parts = load_row_ids_by_part(tight_uuid).await;
        assert_eq!(tight_parts, oracle_parts);
        let total_live: usize = tight_parts.iter().map(Vec::len).sum();
        let expected_live = dataset.count_rows(None).await.unwrap();
        assert_eq!(total_live, expected_live);
        assert!(tight_parts.iter().flatten().all(|&id| id >= 100));
    }

    #[tokio::test]
    async fn test_build_options_default_shares_single_memory_pool_across_stages() {
        use arrow_array::{FixedSizeListArray, Float32Array};
        use arrow_schema::{DataType, Field, Schema};
        use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_index::vector::v3::shuffler::TwoFileShuffler;

        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let dim = 8i32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim),
            false,
        )]));
        let values = Float32Array::from_iter_values((0..(64 * dim as usize)).map(|i| i as f32));
        let fsl = FixedSizeListArray::try_new_from_values(values, dim).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
        let reader = arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Dataset::write(reader, dir.as_str(), None).await.unwrap();

        let shuffler: Box<dyn lance_index::vector::v3::shuffler::Shuffler> = Box::new(
            TwoFileShuffler::new(dataset.indices_dir().join("default_pool_shuffle"), 2),
        );
        let options =
            crate::index::vector::builder::pipeline::BuildOptions::<FlatIndex, FlatQuantizer>::new(
                dataset.clone(),
                "vec".to_string(),
                dataset.indices_dir().join("default_pool_idx"),
                DistanceType::L2,
                Some(shuffler),
                Some(IvfBuildParams::new(2)),
                Some(()),
                (),
                None,
                true,
            );
        let pool_ptr = Arc::clone(&options.memory_pool);
        assert_eq!(pool_ptr.reserved(), 0);

        let mut input = crate::index::vector::builder::pipeline::BuildInput {
            update: None,
            ivf: None,
            quantizer: None,
            vectors: crate::index::vector::builder::pipeline::VectorInput::Dataset,
            spill_scope: None,
        };
        crate::index::vector::builder::pipeline::build_ivf_index(&options, &mut input, Vec::new())
            .await
            .unwrap();
        // `input` still holds the prepared `TwoFileShuffleReader`, whose resident
        // offsets reservation lives in `options.memory_pool` — proving shuffle
        // and `write_partitions` shared the exact same per-build `Arc<dyn MemoryPool>`.
        assert!(Arc::ptr_eq(&options.memory_pool, &pool_ptr));
        assert!(
            pool_ptr.reserved() > 0,
            "expected resident shuffle offsets to be tracked in options.memory_pool while input is alive"
        );
        drop(input);
        assert_eq!(pool_ptr.reserved(), 0);
    }

    #[tokio::test]
    async fn test_incremental_flat_merge_float64_physical_width_admission() {
        use arrow_array::{FixedSizeListArray, Float64Array};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::execution::memory_pool::MemoryPool;
        use lance_index::vector::flat::index::{FlatIndex, FlatQuantizer};
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_index::vector::v3::shuffler::create_owned_ivf_shuffler;
        use lance_index::vector::v3::shuffler::memory::{
            NoGrowMemoryPool, VectorMemoryPoolSpillMetrics,
        };

        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let dim = 128i32;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), dim),
            false,
        )]));
        let make_f64_batch = |start: usize, count: usize| {
            let mut vals = Vec::with_capacity(count * dim as usize);
            for r in 0..count {
                let id = (start + r) as f64;
                for d in 0..dim as usize {
                    vals.push((id * 0.013 + d as f64 * 0.17).sin());
                }
            }
            let fsl =
                FixedSizeListArray::try_new_from_values(Float64Array::from(vals), dim).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap()
        };

        // Write 256 Float64 rows (128-dim => 1,024 B/row values + 8 B row_id = 1,032 B/row;
        // 256 rows = ~264 KiB physical vs ~134 KiB if misestimated as Float32).
        let reader1 =
            arrow_array::RecordBatchIterator::new(vec![Ok(make_f64_batch(0, 256))], schema.clone());
        let mut dataset = Dataset::write(reader1, dir.as_str(), None).await.unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("flat_f64_idx".into()),
                &VectorIndexParams::with_ivf_flat_params(DistanceType::L2, IvfBuildParams::new(1)),
                true,
            )
            .await
            .unwrap();

        // Append 128 more Float64 rows (total 384 rows in partition 0 => ~396 KiB physical,
        // conservative admission ~498 KiB vs ~252 KiB if misestimated as Float32).
        let reader2 = arrow_array::RecordBatchIterator::new(
            vec![Ok(make_f64_batch(256, 128))],
            schema.clone(),
        );
        dataset.append(reader2, None).await.unwrap();
        let format_version = crate::index::vector::dataset_format_version(&dataset);
        let indices = dataset.load_indices().await.unwrap();
        let existing_meta = indices
            .iter()
            .find(|i| i.name == "flat_f64_idx")
            .unwrap()
            .clone();
        let existing_idx = dataset
            .open_vector_index("vec", &existing_meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let existing_ivf = existing_idx
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, FlatQuantizer>>()
            .unwrap()
            .ivf_model()
            .clone();

        // Pick a pool decoded budget of 360 KiB:
        // - Under Float32 misestimation (~252 KiB < 360 KiB), this would have
        //   incorrectly admitted in-memory and materialized ~396 KiB (> 360 KiB)!
        // - With physical Float64 width (~498 KiB > 360 KiB), it deterministically
        //   routes to exclusive streaming merge (`static_oversized_stream_routes > 0`)
        //   with `peak_reserved <= 360 KiB` and exact Float64 parity!
        let merge_pool = NoGrowMemoryPool::new(360 * 1024);
        let merge_pool_dyn: Arc<dyn MemoryPool> = merge_pool.clone();
        let before = VectorMemoryPoolSpillMetrics::global().snapshot();
        let merge_uuid = uuid::Uuid::new_v4();
        let shuffler = create_owned_ivf_shuffler(1, format_version, None).unwrap();
        let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new_incremental(
            dataset.clone(),
            "vec".to_string(),
            dataset.indices_dir().join(merge_uuid.to_string()),
            DistanceType::L2,
            shuffler,
            (),
            None,
            lance_index::optimize::OptimizeOptions::merge(1),
        )
        .unwrap();
        builder
            .with_ivf(existing_ivf)
            .with_quantizer(FlatQuantizer::new(dim as usize, DistanceType::L2))
            .with_existing_indices(vec![existing_idx], true)
            .with_fragment_filter(vec![1])
            .with_memory_pool(Arc::clone(&merge_pool_dyn));
        let summary = builder.build().await.unwrap();
        let after = VectorMemoryPoolSpillMetrics::global().snapshot();
        assert_eq!(summary.indices_merged, 1);
        assert_eq!(summary.num_vectors_shuffled, 128);
        assert!(
            after.static_oversized_stream_routes > before.static_oversized_stream_routes,
            "Float64 merge partition (~498 KiB) must exceed 360 KiB decoded budget and route to streaming: before={before:?}, after={after:?}"
        );
        assert!(
            merge_pool.peak_reserved() <= 360 * 1024,
            "Float64 streaming merge peak ({}) must stay within 360 KiB pool",
            merge_pool.peak_reserved()
        );
        drop(builder);
        assert_eq!(merge_pool.reserved(), 0);

        // Verify the merged index contains all 384 Float64 rows intact.
        let merged_idx = IVFIndex::<FlatIndex, FlatQuantizer>::try_new(
            dataset.table_state.storage.clone(),
            dataset.indices_dir(),
            merge_uuid,
            None,
            dataset.table_state.metadata_cache.as_ref(),
            dataset.index_cache.for_index(&merge_uuid, None),
            HashMap::new(),
            Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(merged_idx.partition_size(0), 384);
        let part_batches: Vec<RecordBatch> = merged_idx
            .partition_reader(0, true, &NoOpMetricsCollector)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total_rows: usize = part_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 384);
        let flat_col = part_batches[0]
            .column_by_name(lance_index::vector::flat::storage::FLAT_COLUMN)
            .unwrap();
        assert_eq!(
            flat_col.as_fixed_size_list().value_type(),
            DataType::Float64
        );
    }
}

#[cfg(test)]
pub(super) mod optimize_tests;
