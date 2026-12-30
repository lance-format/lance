// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delivery of selected rows through the terminal projection read.

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicU64;

use arrow_schema::{ArrowError, DataType};

use super::budgeted::PreparedRowBatch;
use super::*;

/// Round a byte size up to Arrow's 64-byte `MutableBuffer` alignment boundary.
fn round_up_64(bytes: u64) -> u64 {
    bytes.saturating_add(63) & !63
}

/// Base per-chunk allocation overhead for trailing offset slots in non-list
/// variable-width arrays (List/LargeList/Map are tracked per-column in
/// `ListTakeColumn` to model Arrow `take_list` preallocation and doubling).
fn field_base_overhead(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Binary | DataType::Utf8 => 4,
        DataType::LargeBinary | DataType::LargeUtf8 => 8,
        DataType::Struct(fields) => fields
            .iter()
            .map(|f| field_base_overhead(f.data_type()))
            .sum(),
        DataType::FixedSizeList(child, _) => field_base_overhead(child.data_type()),
        _ => 0,
    }
}

fn chunk_base_overhead(schema: &ArrowSchema) -> u64 {
    schema
        .fields()
        .iter()
        .map(|f| field_base_overhead(f.data_type()))
        .sum()
}

/// One `MutableBuffer` allocated inside Arrow's `MutableArrayData::new` tree
/// during `take_list` / `take_map`.
enum BufferInit {
    /// `MutableBuffer::new`: `round_up_64(root_init_elems * mult + base)`
    Bytes { mult: u64, base: u64 },
    /// `MutableBuffer::new` for `Boolean` values: `round_up_64((root_init_elems * mult).div_ceil(8))`
    Bits { mult: u64 },
    /// `MutableBuffer::from_len_zeroed` for null bitmaps: unrounded `(root_init_elems * mult).div_ceil(8)`
    UnroundedBits { mult: u64 },
}

struct MutableBufferModel {
    init: BufferInit,
    /// Fixed initial bytes written before rows are appended (e.g. initial `0` offset).
    base_bytes: u64,
    /// Extra bytes reserved transiently on append beyond written length (e.g.
    /// Arrow `try_extend_offsets` reserves `size_of_val(offsets)` = `+ offset_width`).
    extra_reserve_bytes: u64,
    is_bits: bool,
    /// Actual bytes (or bits, when `is_bits`) appended for each source row `0..source_rows`.
    row_amount: Vec<u64>,
}

impl MutableBufferModel {
    fn capacity_bytes(&self, root_init_elems: u64, chunk_amount: u64) -> u64 {
        let init = match self.init {
            BufferInit::Bytes { mult, base } => {
                round_up_64(root_init_elems.saturating_mul(mult).saturating_add(base))
            }
            BufferInit::Bits { mult } => {
                round_up_64(root_init_elems.saturating_mul(mult).div_ceil(8))
            }
            BufferInit::UnroundedBits { mult } => root_init_elems.saturating_mul(mult).div_ceil(8),
        };
        let actual_raw = if self.is_bits {
            chunk_amount.div_ceil(8)
        } else {
            chunk_amount.saturating_add(self.base_bytes)
        };
        let peak_required = actual_raw.saturating_add(self.extra_reserve_bytes);
        if peak_required <= init {
            init
        } else {
            round_up_64(peak_required).saturating_mul(2)
        }
    }
}

/// Recursively builds one [`MutableBufferModel`] for every `MutableBuffer`
/// created by Arrow 59.3.3 `MutableArrayData::with_capacities` (matching
/// `arrow-data::data::new_buffers` and `transform::MutableArrayData::new`),
/// propagating `cap_mult` through `List` / `LargeList` / `Map` / `Struct` and
/// multiplying by `size` through `FixedSizeList`.
fn collect_mutable_buffers(
    array: &dyn Array,
    cap_mult: u64,
    parent_use_nulls: bool,
    row_ranges: &[Option<(usize, usize)>],
    out: &mut Vec<MutableBufferModel>,
) {
    let use_nulls = parent_use_nulls || array.null_count() > 0;
    let range_elems =
        |r: Option<(usize, usize)>| r.map_or(0u64, |(s, e)| e.saturating_sub(s) as u64);
    if use_nulls {
        // `MutableArrayData::new` allocates validity bitmaps via
        // `MutableBuffer::from_len_zeroed(ceil(capacity, 8))` without 64-byte rounding.
        out.push(MutableBufferModel {
            init: BufferInit::UnroundedBits { mult: cap_mult },
            base_bytes: 0,
            extra_reserve_bytes: 0,
            is_bits: true,
            row_amount: row_ranges.iter().copied().map(range_elems).collect(),
        });
    }

    match array.data_type() {
        DataType::Null => {}
        DataType::Boolean => {
            out.push(MutableBufferModel {
                init: BufferInit::Bits { mult: cap_mult },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: true,
                row_amount: row_ranges.iter().copied().map(range_elems).collect(),
            });
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(4),
                    base: 4,
                },
                base_bytes: 4,
                extra_reserve_bytes: 4,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(4))
                    .collect(),
            });
            // Arrow `new_buffers` preallocates `capacity * size_of::<u8>()` for values.
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult,
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| r.map_or(0, |(s, e)| (offsets[e] - offsets[s]).max(0) as u64))
                    .collect(),
            });
        }
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(4),
                    base: 4,
                },
                base_bytes: 4,
                extra_reserve_bytes: 4,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(4))
                    .collect(),
            });
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult,
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| r.map_or(0, |(s, e)| (offsets[e] - offsets[s]).max(0) as u64))
                    .collect(),
            });
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(8),
                    base: 8,
                },
                base_bytes: 8,
                extra_reserve_bytes: 8,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(8))
                    .collect(),
            });
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult,
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| r.map_or(0, |(s, e)| (offsets[e] - offsets[s]).max(0) as u64))
                    .collect(),
            });
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(8),
                    base: 8,
                },
                base_bytes: 8,
                extra_reserve_bytes: 8,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(8))
                    .collect(),
            });
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult,
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| r.map_or(0, |(s, e)| (offsets[e] - offsets[s]).max(0) as u64))
                    .collect(),
            });
        }
        DataType::BinaryView | DataType::Utf8View => {
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(16),
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(16))
                    .collect(),
            });
        }
        DataType::FixedSizeList(_, len) => {
            let fsl = array.as_fixed_size_list();
            let len = *len as usize;
            let child_ranges: Vec<Option<(usize, usize)>> = row_ranges
                .iter()
                .copied()
                .map(|r| r.map(|(s, e)| (s * len, e * len)))
                .collect();
            collect_mutable_buffers(
                fsl.values().as_ref(),
                cap_mult.saturating_mul(len as u64),
                use_nulls,
                &child_ranges,
                out,
            );
        }
        DataType::Struct(_) => {
            for col in array.as_struct().columns() {
                collect_mutable_buffers(col.as_ref(), cap_mult, use_nulls, row_ranges, out);
            }
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(4),
                    base: 4,
                },
                base_bytes: 4,
                extra_reserve_bytes: 4,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(4))
                    .collect(),
            });
            let child_ranges: Vec<Option<(usize, usize)>> = row_ranges
                .iter()
                .copied()
                .map(|r| r.map(|(s, e)| (offsets[s] as usize, offsets[e] as usize)))
                .collect();
            collect_mutable_buffers(
                list.values().as_ref(),
                cap_mult,
                use_nulls,
                &child_ranges,
                out,
            );
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(8),
                    base: 8,
                },
                base_bytes: 8,
                extra_reserve_bytes: 8,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(8))
                    .collect(),
            });
            let child_ranges: Vec<Option<(usize, usize)>> = row_ranges
                .iter()
                .copied()
                .map(|r| r.map(|(s, e)| (offsets[s] as usize, offsets[e] as usize)))
                .collect();
            collect_mutable_buffers(
                list.values().as_ref(),
                cap_mult,
                use_nulls,
                &child_ranges,
                out,
            );
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(4),
                    base: 4,
                },
                base_bytes: 4,
                extra_reserve_bytes: 4,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(4))
                    .collect(),
            });
            let child_ranges: Vec<Option<(usize, usize)>> = row_ranges
                .iter()
                .copied()
                .map(|r| r.map(|(s, e)| (offsets[s] as usize, offsets[e] as usize)))
                .collect();
            collect_mutable_buffers(map.entries(), cap_mult, use_nulls, &child_ranges, out);
        }
        DataType::Dictionary(key_type, _) => {
            let kw = key_type.byte_width_opt().unwrap_or(4) as u64;
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(kw),
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(kw))
                    .collect(),
            });
        }
        dt => {
            let per_elem = dt.byte_width_opt().map_or_else(
                || {
                    (array.get_array_memory_size() as u64)
                        .div_ceil(array.len().max(1) as u64)
                        .max(1)
                },
                |bw| bw as u64,
            );
            out.push(MutableBufferModel {
                init: BufferInit::Bytes {
                    mult: cap_mult.saturating_mul(per_elem),
                    base: 0,
                },
                base_bytes: 0,
                extra_reserve_bytes: 0,
                is_bits: false,
                row_amount: row_ranges
                    .iter()
                    .copied()
                    .map(|r| range_elems(r).saturating_mul(per_elem))
                    .collect(),
            });
        }
    }
}

/// Exact per-buffer chunk estimator for one `List`, `LargeList`, or `Map`
/// column (including nested inside `Struct` or `FixedSizeList`) taken via
/// Arrow's `take_list`.
struct ListTakeColumn {
    offset_width: u64,
    /// Multiplies `chunk_rows` when computing the root `MutableArrayData`
    /// initial capacity (1 for top-level/struct lists; `len` inside `FixedSizeList`).
    rows_mult: u64,
    init_elems_per_row: u64,
    buffers: Vec<MutableBufferModel>,
}

impl ListTakeColumn {
    fn from_list_like(
        source_rows: usize,
        offset_width: u64,
        rows_mult: u64,
        child: &dyn Array,
        row_ranges: Vec<Option<(usize, usize)>>,
    ) -> Self {
        let init_elems_per_row = child.len().checked_div(source_rows).unwrap_or(0) as u64;
        let mut buffers = Vec::new();
        collect_mutable_buffers(child, 1, child.null_count() > 0, &row_ranges, &mut buffers);
        Self {
            offset_width,
            rows_mult,
            init_elems_per_row,
            buffers,
        }
    }

    fn chunk_capacity_bytes(&self, chunk_rows: u64, buf_amounts: &[u64]) -> u64 {
        let effective_rows = chunk_rows.saturating_mul(self.rows_mult);
        let offsets_bytes = effective_rows
            .saturating_add(1)
            .saturating_mul(self.offset_width);
        let root_init_elems = self.init_elems_per_row.saturating_mul(effective_rows);
        let child_bytes = self
            .buffers
            .iter()
            .zip(buf_amounts.iter())
            .map(|(buf, &amt)| buf.capacity_bytes(root_init_elems, amt))
            .fold(0u64, u64::saturating_add);
        offsets_bytes.saturating_add(child_bytes)
    }
}

fn collect_list_take_columns(
    array: &dyn Array,
    source_rows: usize,
    rows_mult: u64,
    out: &mut Vec<ListTakeColumn>,
) {
    match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let stride = rows_mult as usize;
            let row_ranges = (0..source_rows)
                .map(|row| {
                    let s = row * stride;
                    let e = s + stride;
                    let any_valid = (s..e).any(|i| !list.is_null(i));
                    any_valid.then(|| (offsets[s] as usize, offsets[e] as usize))
                })
                .collect();
            out.push(ListTakeColumn::from_list_like(
                list.len(),
                4,
                rows_mult,
                list.values().as_ref(),
                row_ranges,
            ));
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let stride = rows_mult as usize;
            let row_ranges = (0..source_rows)
                .map(|row| {
                    let s = row * stride;
                    let e = s + stride;
                    let any_valid = (s..e).any(|i| !list.is_null(i));
                    any_valid.then(|| (offsets[s] as usize, offsets[e] as usize))
                })
                .collect();
            out.push(ListTakeColumn::from_list_like(
                list.len(),
                8,
                rows_mult,
                list.values().as_ref(),
                row_ranges,
            ));
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let stride = rows_mult as usize;
            let row_ranges = (0..source_rows)
                .map(|row| {
                    let s = row * stride;
                    let e = s + stride;
                    let any_valid = (s..e).any(|i| !map.is_null(i));
                    any_valid.then(|| (offsets[s] as usize, offsets[e] as usize))
                })
                .collect();
            out.push(ListTakeColumn::from_list_like(
                map.len(),
                4,
                rows_mult,
                map.entries(),
                row_ranges,
            ));
        }
        DataType::Struct(_) => {
            for col in array.as_struct().columns() {
                collect_list_take_columns(col.as_ref(), source_rows, rows_mult, out);
            }
        }
        DataType::FixedSizeList(_, len) => {
            let fsl = array.as_fixed_size_list();
            collect_list_take_columns(
                fsl.values().as_ref(),
                source_rows,
                rows_mult.saturating_mul(*len as u64),
                out,
            );
        }
        _ => {}
    }
}

/// Exact additive bytes Arrow `take` allocates for one output row of non-list
/// columns (List/LargeList/Map are handled by [`ListTakeColumn`]).
fn flat_array_row_take_bytes(array: &dyn Array, row: usize) -> u64 {
    match array.data_type() {
        DataType::List(_) | DataType::LargeList(_) | DataType::Map(_, _) => 0,
        DataType::Binary => (array.as_binary::<i32>().value_length(row) as u64).saturating_add(4),
        DataType::LargeBinary => {
            (array.as_binary::<i64>().value_length(row) as u64).saturating_add(8)
        }
        DataType::Utf8 => (array.as_string::<i32>().value_length(row) as u64).saturating_add(4),
        DataType::LargeUtf8 => {
            (array.as_string::<i64>().value_length(row) as u64).saturating_add(8)
        }
        DataType::BinaryView | DataType::Utf8View => 16,
        DataType::Boolean => 1,
        DataType::FixedSizeBinary(w) => *w as u64,
        DataType::FixedSizeList(_, len) => {
            let fsl = array.as_fixed_size_list();
            let len = *len as usize;
            let start = row * len;
            (start..start + len)
                .map(|i| flat_array_row_take_bytes(fsl.values().as_ref(), i))
                .fold(0u64, u64::saturating_add)
        }
        DataType::Struct(_) => array
            .as_struct()
            .columns()
            .iter()
            .map(|c| flat_array_row_take_bytes(c.as_ref(), row))
            .fold(0u64, u64::saturating_add),
        DataType::Dictionary(key_type, _) => key_type.byte_width_opt().unwrap_or(4) as u64,
        dt => dt.byte_width_opt().map_or_else(
            || (array.get_array_memory_size() as u64).div_ceil(array.len().max(1) as u64),
            |bw| bw as u64,
        ),
    }
}

fn flat_record_batch_row_bytes(batch: &RecordBatch, row: usize) -> u64 {
    batch
        .columns()
        .iter()
        .map(|col| flat_array_row_take_bytes(col.as_ref(), row))
        .fold(0u64, u64::saturating_add)
}

struct ChunkGatherState {
    row_stream: Arc<RowStreamRead>,
    scan_budget: ScanBudget,
    read_data: Option<MaterializedBlobBatch>,
    unique_fetched_bytes: u64,
    new_fields_data: Option<RecordBatch>,
    carried_data: Option<RecordBatch>,
    all_indices: Vec<u32>,
    chunks: VecDeque<(Range<usize>, u64)>,
    total_chunks: usize,
    #[cfg(test)]
    gather_id: u64,
    #[cfg(test)]
    next_chunk_index: usize,
    batch_size_bytes: Option<u64>,
    pending_splits: VecDeque<MaterializedBlobBatch>,
}

#[cfg(test)]
impl FilteredReadOptions {
    pub(crate) fn with_gather_probe(mut self, probe: Arc<GatherProbe>) -> Self {
        self.gather_probe = Some(probe);
        self
    }
}

impl RowStreamRead {
    pub(super) async fn execute_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        admission: crate::dataset::blob::BlobMaterializationAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        if batch.num_rows() == 0 {
            return Ok(vec![MaterializedBlobBatch::unreserved(
                RecordBatch::new_empty(self.output_schema.clone()),
            )]);
        }
        let (internal_plan, options) = self.plan_batch(self.key_array(&batch, "input")?).await?;
        let read = self.planned_read(internal_plan, options, batch_index)?;
        let output_schema = read.output_schema.clone();
        let read_batches = read.collect_all(decode_parallelism).await?;
        drop(read);
        let attached = self
            .concat_read_batches(&output_schema, batch, read_batches)?
            .into_iter()
            .map(|(batch, read_data)| self.attach_columns(batch, read_data))
            .collect::<DataFusionResult<Vec<_>>>()?;
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let results = if let Some(output_schema) = &self.source.materialization_output_schema {
            // All pieces are one logical output, so they are admitted together.
            // Waiting for a second admission while an earlier piece holds its
            // reservation could stall the scan.
            let mut batches = Vec::with_capacity(attached.len());
            let mut reservations = Vec::new();
            for piece in attached {
                let (batch, piece_reservations) = piece.into_parts();
                batches.push(batch);
                reservations.push(piece_reservations);
            }
            crate::dataset::blob::materialize_blob_v2_binary_batches_with_admission(
                &self.dataset,
                output_schema,
                batches,
                &self.materialization_context,
                admission,
            )
            .await?
            .into_iter()
            .zip(reservations)
            .map(|(materialized, piece_reservations)| {
                piece_reservations
                    .into_iter()
                    .fold(materialized, MaterializedBlobBatch::with_reservation)
            })
            .collect()
        } else {
            drop(admission);
            attached
        };
        let mut output = Vec::with_capacity(results.len());
        for result in results {
            if let Some(budget) = batch_size_bytes {
                output.extend(result.split_by_bytes((budget * 2) as usize)?);
            } else {
                output.push(result);
            }
        }
        Ok(output)
    }

    /// Combines the batches read for the rows of `batch` and pairs them with those rows.
    ///
    /// The result usually has one entry. Rows from several data files can reference
    /// more dictionary values than the key type addresses, and no single array holds
    /// those. The rows are then halved, in order, until each part fits.
    fn concat_read_batches(
        &self,
        schema: &SchemaRef,
        batch: RecordBatch,
        read_batches: Vec<MaterializedBlobBatch>,
    ) -> DataFusionResult<Vec<(RecordBatch, MaterializedBlobBatch)>> {
        let mut read = Vec::with_capacity(read_batches.len());
        let mut reservations = Vec::new();
        for read_batch in read_batches {
            let (batch, batch_reservations) = read_batch.into_parts();
            read.push(batch);
            reservations.extend(batch_reservations);
        }

        let mut output = Vec::with_capacity(1);
        let mut pending = vec![(batch, read)];
        while let Some((rows, read)) = pending.pop() {
            match arrow_select::concat::concat_batches(schema, &read) {
                Ok(data) => {
                    let data = reservations.iter().cloned().fold(
                        MaterializedBlobBatch::unreserved(data),
                        MaterializedBlobBatch::with_reservation,
                    );
                    output.push((rows, data));
                }
                Err(
                    ArrowError::DictionaryKeyOverflowError | ArrowError::OffsetOverflowError(_),
                ) if rows.num_rows() > 1 => {
                    let middle = rows.num_rows() / 2;
                    // The first half is pushed last so that it is handled first.
                    for half in [
                        rows.slice(middle, rows.num_rows() - middle),
                        rows.slice(0, middle),
                    ] {
                        let keys: HashSet<u64> =
                            self.key_array(&half, "input")?.iter().flatten().collect();
                        let mut half_read = Vec::with_capacity(read.len());
                        for part in &read {
                            let is_needed: BooleanArray = self
                                .key_array(part, "read")?
                                .iter()
                                .map(|key| Some(key.is_some_and(|key| keys.contains(&key))))
                                .collect();
                            let part = arrow::compute::filter_record_batch(part, &is_needed)?;
                            if part.num_rows() > 0 {
                                half_read.push(part);
                            }
                        }
                        pending.push((half, half_read));
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(output)
    }

    /// Reads a prepared batch under `unit_admission` (and optional parent
    /// `probe`), drops the raw-page reservation immediately once decoded, and
    /// streams gathered output batches lazily (bounded to `unit_bytes` per
    /// gather call when keys repeat).
    async fn execute_prepared_batch(
        self: Arc<Self>,
        prepared: PreparedRowBatch,
        unit_admission: UnitAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        if prepared.batch.num_rows() == 0 || prepared.fragments.is_empty() {
            drop(prepared.probe);
            drop(unit_admission);
            return Ok(
                futures::stream::iter(vec![Ok(MaterializedBlobBatch::unreserved(
                    RecordBatch::new_empty(self.output_schema.clone()),
                ))])
                .boxed(),
            );
        }
        let task_stream = FilteredReadStream::budgeted_prepared_whole_read_stream(
            prepared.fragments,
            prepared.rows,
            prepared.estimate,
            unit_admission,
            prepared.probe,
        );
        #[cfg(test)]
        let task_stream = match prepared.decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };
        let read_batches: Vec<MaterializedBlobBatch> = task_stream
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .try_concat()
            .await?;
        let pieces =
            self.concat_read_batches(&prepared.output_schema, prepared.batch, read_batches)?;
        let max_multiplicity = prepared.max_multiplicity;
        Ok(futures::stream::iter(pieces.into_iter().map(Ok))
            .and_then(move |(batch, read_data)| {
                future::ready(self.clone().attach_columns_stream(
                    batch,
                    read_data,
                    max_multiplicity,
                ))
            })
            .try_flatten()
            .boxed())
    }

    async fn finalize_attached_batch(
        &self,
        attached: MaterializedBlobBatch,
        batch_size_bytes: Option<u64>,
    ) -> DataFusionResult<Vec<MaterializedBlobBatch>> {
        let result = if let Some(output_schema) = &self.source.materialization_output_schema {
            let admission = self.materialization_context.admission(
                self.scan_budget
                    .as_ref()
                    .map(|scan_budget| scan_budget.payload_reader().admission()),
            );
            let (batch, reservations) = attached.into_parts();
            reservations.into_iter().fold(
                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                    &self.dataset,
                    output_schema,
                    batch,
                    &self.materialization_context,
                    admission,
                )
                .await?,
                MaterializedBlobBatch::with_reservation,
            )
        } else {
            attached
        };
        if let Some(budget) = batch_size_bytes {
            Ok(result.split_by_bytes((budget * 2) as usize)?)
        } else {
            Ok(vec![result])
        }
    }

    /// Streams gathered output batches. When keys repeat under a read memory
    /// budget, partitions the gather into contiguous chunks sized from exact
    /// decoded per-row byte widths (`<= unit_bytes`, including Arrow `take`
    /// offset and `take_list` capacity preallocations) and gathers each chunk
    /// lazily only when polled.
    fn attach_columns_stream(
        self: Arc<Self>,
        batch: RecordBatch,
        read_data: MaterializedBlobBatch,
        max_multiplicity: u64,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let Some(scan_budget) = self.scan_budget.clone().filter(|_| max_multiplicity > 1) else {
            let attached = self.attach_columns(batch, read_data)?;
            let this = self;
            return Ok(futures::stream::once(async move {
                let parts = this
                    .finalize_attached_batch(attached, batch_size_bytes)
                    .await?;
                Ok::<_, DataFusionError>(futures::stream::iter(parts.into_iter().map(Ok)))
            })
            .try_flatten()
            .boxed());
        };

        let _compute_timer = self.baseline_metrics.elapsed_compute().timer();
        let keys = self.key_array(&batch, "input")?;
        let read_keys = self.key_array(read_data.batch(), "read")?;
        let key_to_index: HashMap<u64, u32> = read_keys
            .values()
            .iter()
            .enumerate()
            .map(|(index, key)| (*key, index as u32))
            .collect();
        let (batch, keys) = if keys.null_count() > 0
            || keys
                .values()
                .iter()
                .any(|key| !key_to_index.contains_key(key))
        {
            let matched: BooleanArray = keys
                .iter()
                .map(|key| key.map(|key| key_to_index.contains_key(&key)))
                .collect();
            let filtered_keys = arrow::compute::filter(keys, &matched)?
                .as_primitive::<UInt64Type>()
                .clone();
            (
                arrow::compute::filter_record_batch(&batch, &matched)?,
                filtered_keys,
            )
        } else {
            let cloned_keys = keys.clone();
            (batch, cloned_keys)
        };
        if batch.num_rows() == 0 {
            drop(read_data);
            return Ok(
                futures::stream::iter(vec![Ok(MaterializedBlobBatch::unreserved(
                    RecordBatch::new_empty(self.output_schema.clone()),
                ))])
                .boxed(),
            );
        }

        let new_fields_data = read_data
            .batch()
            .project_by_schema(&self.source.new_fields_schema)?;
        let unique_fetched_bytes = new_fields_data.get_array_memory_size() as u64;
        let carried_data = batch.project_by_schema(&self.carried_schema)?;
        let all_indices: Vec<u32> = keys.values().iter().map(|key| key_to_index[key]).collect();

        let unit_bytes = scan_budget.unit_bytes().max(1);
        let base_bytes = chunk_base_overhead(new_fields_data.schema().as_ref());
        let nullable_cols = new_fields_data
            .schema()
            .fields()
            .iter()
            .filter(|f| f.is_nullable())
            .count() as u64;
        let unique_flat_row_bytes: Vec<u64> = (0..new_fields_data.num_rows())
            .map(|row| flat_record_batch_row_bytes(&new_fields_data, row))
            .collect();
        let mut list_cols = Vec::new();
        for col in new_fields_data.columns() {
            collect_list_take_columns(col.as_ref(), new_fields_data.num_rows(), 1, &mut list_cols);
        }

        let mut chunks = VecDeque::new();
        let mut list_buf_acc: Vec<Vec<u64>> = list_cols
            .iter()
            .map(|c| vec![0u64; c.buffers.len()])
            .collect();
        let mut scratch_buf: Vec<u64> = Vec::new();
        let mut start = 0usize;
        while start < all_indices.len() {
            let mut end = start;
            let mut sum_flat_bytes = 0u64;
            for acc in &mut list_buf_acc {
                acc.fill(0);
            }
            let mut chunk_est = base_bytes;
            while end < all_indices.len() {
                let u = all_indices[end] as usize;
                let row_flat_bytes = unique_flat_row_bytes[u];
                let next_len = (end - start + 1) as u64;
                let null_bytes = nullable_cols.saturating_mul(next_len.div_ceil(8));
                let mut list_bytes = 0u64;
                for (col, acc) in list_cols.iter().zip(list_buf_acc.iter()) {
                    scratch_buf.clear();
                    scratch_buf.extend(
                        col.buffers
                            .iter()
                            .zip(acc.iter())
                            .map(|(b, &prev)| prev.saturating_add(b.row_amount[u])),
                    );
                    list_bytes =
                        list_bytes.saturating_add(col.chunk_capacity_bytes(next_len, &scratch_buf));
                }
                let next_total = base_bytes
                    .saturating_add(sum_flat_bytes)
                    .saturating_add(row_flat_bytes)
                    .saturating_add(null_bytes)
                    .saturating_add(list_bytes);
                if end > start && next_total > unit_bytes {
                    break;
                }
                sum_flat_bytes = sum_flat_bytes.saturating_add(row_flat_bytes);
                for (col, acc) in list_cols.iter().zip(list_buf_acc.iter_mut()) {
                    for (b, prev) in col.buffers.iter().zip(acc.iter_mut()) {
                        *prev = prev.saturating_add(b.row_amount[u]);
                    }
                }
                chunk_est = next_total;
                end += 1;
            }
            chunks.push_back((start..end, chunk_est));
            start = end;
        }
        let total_chunks = chunks.len();
        #[cfg(test)]
        let gather_id = self
            .source
            .read_options
            .gather_probe
            .as_ref()
            .map_or(0, |probe| probe.next_gather_id());
        drop(_compute_timer);

        let state = ChunkGatherState {
            row_stream: self,
            scan_budget,
            read_data: Some(read_data),
            unique_fetched_bytes,
            new_fields_data: Some(new_fields_data),
            carried_data: Some(carried_data),
            all_indices,
            chunks,
            total_chunks,
            #[cfg(test)]
            gather_id,
            #[cfg(test)]
            next_chunk_index: 0,
            batch_size_bytes,
            pending_splits: VecDeque::new(),
        };
        Ok(futures::stream::try_unfold(state, |mut st| async move {
            loop {
                if let Some(next_batch) = st.pending_splits.pop_front() {
                    return Ok::<_, DataFusionError>(Some((next_batch, st)));
                }
                let Some((range, est_alloc_bytes)) = st.chunks.pop_front() else {
                    return Ok(None);
                };
                let is_last = st.chunks.is_empty();
                let chunk_indices =
                    UInt32Array::from_iter_values(st.all_indices[range.clone()].iter().copied());
                let taken = {
                    let new_fields_data = st
                        .new_fields_data
                        .as_ref()
                        .expect("chunk gather holds new_fields_data until final chunk");
                    arrow_select::take::take_record_batch(new_fields_data, &chunk_indices)?
                };
                let taken_bytes = taken.get_array_memory_size() as u64;
                #[cfg(test)]
                {
                    let chunk_idx = st.next_chunk_index;
                    st.next_chunk_index += 1;
                    if let Some(probe) = &st.row_stream.source.read_options.gather_probe {
                        probe.record(
                            st.gather_id,
                            chunk_idx,
                            chunk_indices.len(),
                            est_alloc_bytes,
                            taken_bytes,
                        );
                    }
                }
                #[cfg(not(test))]
                let _ = est_alloc_bytes;
                let carried_slice = st
                    .carried_data
                    .as_ref()
                    .expect("chunk gather holds carried_data until final chunk")
                    .slice(range.start, range.len());
                let merged = carried_slice.merge_with_schema(
                    &taken,
                    st.row_stream.source.intermediate_output_schema.as_ref(),
                )?;
                if is_last {
                    // Release decoded source buffers as soon as the final chunk
                    // has been gathered so physical buffer release matches the
                    // budget release below.
                    st.new_fields_data = None;
                    st.carried_data = None;
                }
                let attached = if st.total_chunks == 1 {
                    let read_data = st.read_data.take().expect("single chunk holds read_data");
                    let growth = taken_bytes.saturating_sub(st.unique_fetched_bytes);
                    let copies = (growth > 0).then(|| st.scan_budget.charge(growth));
                    let attached = read_data.with_batch(merged);
                    match copies {
                        Some(copies) => attached.with_reservation(Arc::new(copies)),
                        None => attached,
                    }
                } else {
                    let chunk_reservation = st.scan_budget.charge(taken_bytes);
                    if is_last {
                        // Release unique decoded rows as soon as the final chunk
                        // has been gathered.
                        st.read_data = None;
                    }
                    MaterializedBlobBatch::unreserved(merged)
                        .with_reservation(Arc::new(chunk_reservation))
                };
                let parts = st
                    .row_stream
                    .finalize_attached_batch(attached, st.batch_size_bytes)
                    .await?;
                st.pending_splits.extend(parts);
            }
        })
        .boxed())
    }

    async fn unordered_prepared_batch(
        self: Arc<Self>,
        prepared: PreparedRowBatch,
        unit_admission: UnitAdmission,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        if prepared.batch.num_rows() == 0 || prepared.fragments.is_empty() {
            drop(prepared.probe);
            drop(unit_admission);
            return Ok(futures::stream::empty().boxed());
        }
        let keys = self.key_array(&prepared.batch, "input")?;
        let positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if prepared.max_multiplicity > 1 || positions.len() != keys.len() - keys.null_count() {
            return self
                .execute_prepared_batch(prepared, unit_admission, decode_parallelism)
                .await;
        }
        let carried = prepared
            .batch
            .project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let task_stream = FilteredReadStream::budgeted_prepared_whole_read_stream(
            prepared.fragments,
            prepared.rows,
            prepared.estimate,
            unit_admission,
            prepared.probe,
        );
        #[cfg(test)]
        let task_stream = match prepared.decode_probe {
            Some(probe) => task_stream
                .map_ok(move |task| probe.clone().observe(task))
                .boxed(),
            None => task_stream,
        };
        Ok(task_stream
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, DataFusionError>)))
            .try_flatten()
            .and_then(move |part| {
                let result = (|| {
                    let read_keys = self.key_array(part.batch(), "read")?;
                    let indices = read_keys
                        .values()
                        .iter()
                        .map(|key| {
                            positions.get(key).copied().ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "row-stream read returned unrequested key {key}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;
                    let payload = part
                        .batch()
                        .project_by_schema(self.source.new_fields_schema.as_ref())?;
                    let merged = if carried.num_columns() == 0 {
                        RecordBatch::try_new_with_options(
                            self.output_schema.clone(),
                            payload.columns().to_vec(),
                            &RecordBatchOptions::new().with_row_count(Some(payload.num_rows())),
                        )?
                    } else {
                        let carried = arrow_select::take::take_record_batch(
                            &carried,
                            &UInt32Array::from(indices),
                        )?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    };
                    let output = part.with_batch(merged);
                    if let Some(budget) = budget {
                        Ok(output.split_by_bytes((budget * 2) as usize)?)
                    } else {
                        Ok(vec![output])
                    }
                })();
                future::ready(result)
            })
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    /// For unique selected keys, gather the carried columns into the storage
    /// batch's order. Each decoded payload batch passes through independently.
    /// Repeated keys (e.g. list-element hits) use occurrence-aware expansion.
    async fn unordered_batch(
        self: Arc<Self>,
        batch: RecordBatch,
        batch_index: u32,
        decode_parallelism: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let keys = self.key_array(&batch, "input")?;
        let positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if positions.len() != keys.len() - keys.null_count() {
            let admission = self.materialization_context.admission(None);
            let batches = self
                .execute_batch(batch, batch_index, admission, decode_parallelism)
                .await?;
            return Ok(futures::stream::iter(batches.into_iter().map(Ok)).boxed());
        }

        let (plan, options) = self.plan_batch(keys).await?;
        let read = self.planned_read(plan, options, batch_index)?;
        let carried = batch.project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let tasks = futures::stream::unfold(read, |read| async move {
            let item = read.task_stream.lock().await.next().await?;
            Some((item, read))
        });
        Ok(tasks
            .try_buffered(decode_parallelism)
            .map_err(DataFusionError::from)
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok::<_, DataFusionError>)))
            .try_flatten()
            .and_then(move |part| {
                let result = (|| {
                    let read_keys = self.key_array(part.batch(), "read")?;
                    let indices = read_keys
                        .values()
                        .iter()
                        .map(|key| {
                            positions.get(key).copied().ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "row-stream read returned unrequested key {key}"
                                ))
                            })
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;
                    let payload = part
                        .batch()
                        .project_by_schema(self.source.new_fields_schema.as_ref())?;
                    let merged = if carried.num_columns() == 0 {
                        RecordBatch::try_new_with_options(
                            self.output_schema.clone(),
                            payload.columns().to_vec(),
                            &RecordBatchOptions::new().with_row_count(Some(payload.num_rows())),
                        )?
                    } else {
                        let carried = arrow_select::take::take_record_batch(
                            &carried,
                            &UInt32Array::from(indices),
                        )?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    };
                    let output = part.with_batch(merged);
                    if let Some(budget) = budget {
                        Ok(output.split_by_bytes((budget * 2) as usize)?)
                    } else {
                        Ok(vec![output])
                    }
                })();
                future::ready(result)
            })
            .map_ok(|parts| futures::stream::iter(parts.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    pub(super) fn apply(
        self: Arc<Self>,
        input: SendableRecordBatchStream,
        fixed_row_limit: Option<usize>,
        target_partitions: Option<usize>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        let batch_target_rows = self
            .source
            .read_options
            .batch_size
            .map(|batch_size| batch_size as usize)
            .unwrap_or_else(|| get_default_batch_size().unwrap_or(BATCH_SIZE_FALLBACK));
        let on_result = self.clone();
        let on_done = self.clone();
        // Bound the number of input keys before fetching and concatenating their
        // columns. A row-only coalescer passes large input batches through whole.
        // A large scattered list of narrow winners can keep many wide decoder
        // allocations active. Group only the selected keys by physical address;
        // the join still carries every occurrence's score and metadata.
        let options = &self.source.read_options;
        let storage_key = if self
            .source
            .plan
            .schema()
            .column_with_name(ROW_ADDR)
            .is_some()
        {
            Some(ROW_ADDR)
        } else if !self.dataset.manifest.uses_stable_row_ids() {
            Some(ROW_ID)
        } else {
            None
        };
        let key_window = fixed_row_limit
            .filter(|&rows| {
                rows < batch_target_rows && options.selected_page_rows.is_some_and(|k| k > rows)
            })
            .and_then(|_| {
                let key_schema = input.schema();
                if !key_schema
                    .fields()
                    .iter()
                    .all(|field| schema_fixes_width(field.data_type()))
                {
                    return None;
                }
                let width = estimated_bytes_per_row(
                    key_schema.as_ref(),
                    self.dataset.schema(),
                    &MeasuredWidths::default(),
                )?;
                let budget = options.file_reader_options.as_ref()?.batch_size_bytes?;
                // One input copy, the permutation vector and one permuted copy.
                let per_key = 2.0 * width + std::mem::size_of::<u32>() as f64;
                Some(((budget as f64 / per_key) as usize).clamp(1, u32::MAX as usize))
            });
        let layout = key_window.zip(storage_key);
        let input = if let Some((window, name)) = layout {
            let schema = input.schema();
            let grouped = StrictBatchSizeStream::new(input, window).and_then(move |batch| {
                future::ready((|| {
                    let keys = batch.column_by_name(name).ok_or_else(|| {
                        DataFusionError::Internal(format!("missing physical take key {name}"))
                    })?;
                    let order = arrow::compute::sort_to_indices(keys, None, None)?;
                    Ok(arrow_select::take::take_record_batch(&batch, &order)?)
                })())
            });
            Box::pin(RecordBatchStreamAdapter::new(schema, grouped)) as SendableRecordBatchStream
        } else {
            input
        };
        // The decoder, storage and Arrow output can simultaneously own wide
        // buffers. Spend a fraction of the existing byte target on each
        // physical run, and finish it before allocating for the next.
        let fixed_row_limit = if layout.is_some() {
            fixed_row_limit.map(|n| (n / 8).max(1))
        } else {
            fixed_row_limit
        };
        let batches: BoxStream<'static, DataFusionResult<MaterializedBlobBatch>> =
            if let Some(scan_budget) = self.scan_budget.clone() {
                let effective_target = fixed_row_limit
                    .filter(|&rows| rows < batch_target_rows)
                    .unwrap_or(batch_target_rows);
                let prepared = self.clone().budgeted_prepared_batches(
                    input,
                    effective_target,
                    scan_budget.clone(),
                );
                if self.source.read_options.unordered_row_stream
                    && self.source.materialization_output_schema.is_none()
                {
                    let (active_batches, decode_parallelism) = if layout.is_some() {
                        (1, 1)
                    } else {
                        (ROW_STREAM_CONCURRENT_BATCHES, self.decode_parallelism())
                    };
                    prepared
                        .map(move |prepared| {
                            let this = self.clone();
                            let unit_admission = scan_budget.admission();
                            futures::stream::once(async move {
                                this.unordered_prepared_batch(
                                    prepared?,
                                    unit_admission,
                                    decode_parallelism,
                                )
                                .await
                            })
                            .try_flatten()
                            .boxed()
                        })
                        .flatten_unordered(active_batches)
                        .boxed()
                } else {
                    prepared
                        .map(move |prepared| {
                            let prepared = prepared?;
                            let this = self.clone();
                            let unit_admission = scan_budget.admission();
                            let decode_parallelism = this.decode_parallelism();
                            DataFusionResult::Ok(
                                SpawnedTask::spawn(capture_compute_concurrency(
                                    this.execute_prepared_batch(
                                        prepared,
                                        unit_admission,
                                        decode_parallelism,
                                    )
                                    .in_current_span(),
                                ))
                                .map(|res| match res {
                                    Ok(result) => result,
                                    Err(join_error) => {
                                        Err(DataFusionError::External(Box::new(join_error)))
                                    }
                                }),
                            )
                        })
                        .boxed()
                        .try_buffered(ROW_STREAM_CONCURRENT_BATCHES)
                        .try_flatten()
                        .boxed()
                }
            } else {
                let batches =
                    if let Some(rows) = fixed_row_limit.filter(|&rows| rows < batch_target_rows) {
                        StrictBatchSizeStream::new(input, rows).left_stream()
                    } else {
                        coalesce_batches(input, batch_target_rows).right_stream()
                    };
                if self.source.read_options.unordered_row_stream
                    && self.source.materialization_output_schema.is_none()
                {
                    let (active_batches, decode_parallelism) = if layout.is_some() {
                        (1, 1)
                    } else {
                        (ROW_STREAM_CONCURRENT_BATCHES, self.decode_parallelism())
                    };
                    batches
                        .enumerate()
                        .map(move |(i, batch)| {
                            let this = self.clone();
                            futures::stream::once(async move {
                                this.unordered_batch(batch?, i as u32, decode_parallelism)
                                    .await
                            })
                            .try_flatten()
                            .boxed()
                        })
                        .flatten_unordered(active_batches)
                        .boxed()
                } else {
                    // A batch of nearby rows may need only one request, so a
                    // fixed shallow window would leave the I/O pipe mostly idle
                    let concurrent_batches =
                        capped_cpu_pool_size(self.decode_parallelism(), target_partitions)
                            .max(ROW_STREAM_CONCURRENT_BATCHES);
                    // Scattered rows also fan out within each batch. Keep that
                    // narrow, or the two would multiply into lock contention
                    let decode_parallelism =
                        self.decode_parallelism().min(ROW_STREAM_CONCURRENT_BATCHES);
                    batches
                        .enumerate()
                        .map(move |(batch_index, batch)| {
                            let batch = batch?;
                            let this = self.clone();
                            let admission = this.materialization_context.admission(None);
                            DataFusionResult::Ok(
                                // SpawnedTask aborts on drop: cancelling the query
                                // cancels in-flight batches
                                SpawnedTask::spawn(capture_compute_concurrency(
                                    this.execute_batch(
                                        batch,
                                        batch_index as u32,
                                        admission,
                                        decode_parallelism,
                                    )
                                    .in_current_span(),
                                ))
                                .map(|res| match res {
                                    Ok(result) => result,
                                    Err(join_error) => {
                                        Err(DataFusionError::External(Box::new(join_error)))
                                    }
                                }),
                            )
                        })
                        .boxed()
                        .try_buffered(concurrent_batches)
                        .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
                        .try_flatten()
                        .boxed()
                }
            };
        batches
            .map_ok(MaterializedBlobBatch::into_batch)
            .map(move |result| {
                on_result
                    .global_metrics
                    .io_metrics
                    .record(&on_result.scan_scheduler);
                match on_result
                    .baseline_metrics
                    .record_poll(Poll::Ready(Some(result)))
                {
                    Poll::Ready(Some(result)) => result,
                    _ => unreachable!("record_poll returned a different poll state"),
                }
            })
            .finally(move || {
                on_done.baseline_metrics.done();
                on_done
                    .global_metrics
                    .io_metrics
                    .record(&on_done.scan_scheduler);
            })
    }
}

/// Counts futures actually under poll at the storage/decode boundary. The
/// yield lets eligible sibling tasks start even on an in-memory fixture.
#[cfg(test)]
#[derive(Debug, Default)]
pub(super) struct DecodeProbe {
    active: AtomicUsize,
    peak: AtomicUsize,
    polls: AtomicUsize,
}

#[cfg(test)]
impl DecodeProbe {
    pub(super) fn observe(
        self: Arc<Self>,
        task: MaterializedReadBatchesFut,
    ) -> MaterializedReadBatchesFut {
        async move {
            self.polls.fetch_add(1, Ordering::Relaxed);
            let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
            self.peak.fetch_max(active, Ordering::Relaxed);
            tokio::task::yield_now().await;
            let result = task.await;
            self.active.fetch_sub(1, Ordering::Relaxed);
            result
        }
        .boxed()
    }

    pub(super) fn polls(&self) -> usize {
        self.polls.load(Ordering::Relaxed)
    }

    pub(super) fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }
}

/// Records each `take_record_batch` invocation in budgeted chunked gather so
/// tests can verify per-gather row/byte bounds, same-gather chunk identity,
/// and lazy polling directly.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct GatherProbe {
    next_id: AtomicU64,
    calls: Mutex<Vec<GatherRecord>>,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherRecord {
    pub gather_id: u64,
    pub chunk_index: usize,
    pub rows: usize,
    pub estimated_alloc_bytes: u64,
    pub actual_bytes: u64,
}

#[cfg(test)]
impl GatherProbe {
    pub(super) fn next_gather_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn record(
        &self,
        gather_id: u64,
        chunk_index: usize,
        rows: usize,
        estimated_alloc_bytes: u64,
        actual_bytes: u64,
    ) {
        self.calls.lock().unwrap().push(GatherRecord {
            gather_id,
            chunk_index,
            rows,
            estimated_alloc_bytes,
            actual_bytes,
        });
    }

    pub fn snapshot(&self) -> Vec<GatherRecord> {
        self.calls.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests;
