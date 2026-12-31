// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Delivery of selected rows through the terminal projection read.

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicU64;

use arrow_array::{ArrayRef, downcast_dictionary_array};
use arrow_schema::{ArrowError, DataType};

use super::budgeted::{PreparedRowBatch, max_row_stream_coalesce_bytes};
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
    /// Each entry is `(input_range_in_carried, index_range_in_all_indices, est_alloc_bytes)`.
    chunks: VecDeque<(Range<usize>, Range<usize>, u64)>,
    total_chunks: usize,
    #[cfg(test)]
    gather_id: u64,
    #[cfg(test)]
    next_chunk_index: usize,
    batch_size_bytes: Option<u64>,
    source_input_rows: usize,
    pending_splits: Option<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>>,
}

/// Per-column zero-copy restoration plan produced by
/// `strip_array_dictionary_values` so `split_materialized_batch_stream` can
/// size and deep-copy only row-proportional (splittable) buffers via
/// `lance_arrow::stream::rechunk_stream_by_size_deep_copy` while sharing all
/// dictionary value buffers and collectively-live indivisible `ByteView` data
/// buffers zero-copy (`Arc::clone` / `slice`) across emitted chunks.
enum DictRestorePlan {
    Keep,
    Dict(ArrayRef),
    ByteView(ArrayRef),
    Struct(Vec<Self>),
    List(Box<Self>),
    LargeList(Box<Self>),
    ListView(Box<Self>),
    LargeListView(Box<Self>),
    Map(Box<Self>),
    FixedSizeList(Box<Self>),
}

impl DictRestorePlan {
    fn is_keep(&self) -> bool {
        match self {
            Self::Keep => true,
            Self::Dict(_) | Self::ByteView(_) => false,
            Self::Struct(children) => children.iter().all(Self::is_keep),
            Self::List(inner)
            | Self::LargeList(inner)
            | Self::ListView(inner)
            | Self::LargeListView(inner)
            | Self::Map(inner)
            | Self::FixedSizeList(inner) => inner.is_keep(),
        }
    }

    fn has_byte_view(&self) -> bool {
        match self {
            Self::ByteView(_) => true,
            Self::Keep | Self::Dict(_) => false,
            Self::Struct(children) => children.iter().any(Self::has_byte_view),
            Self::List(inner)
            | Self::LargeList(inner)
            | Self::ListView(inner)
            | Self::LargeListView(inner)
            | Self::Map(inner)
            | Self::FixedSizeList(inner) => inner.has_byte_view(),
        }
    }
}

fn data_type_has_top_level_or_struct_byte_view(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_has_top_level_or_struct_byte_view(f.data_type())),
        _ => false,
    }
}

fn data_type_contains_non_dict_byte_view(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::Dictionary(_, _) => false,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_contains_non_dict_byte_view(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_contains_non_dict_byte_view(f.data_type())),
        _ => false,
    }
}

/// O(1)-per-row logical materialized bytes of non-dictionary (row-proportional)
/// buffers across `start..end`. Dictionary value buffers are excluded because
/// Arrow `take` / `filter` shares them zero-copy via `Arc::clone`.
fn row_proportional_array_range_bytes(array: &dyn Array, start: usize, end: usize) -> usize {
    let len = end.saturating_sub(start);
    if len == 0 {
        return 0;
    }
    match array.data_type() {
        DataType::Binary => {
            let offs = array.as_binary::<i32>().value_offsets();
            (offs[end] - offs[start]).max(0) as usize + len.saturating_mul(4)
        }
        DataType::LargeBinary => {
            let offs = array.as_binary::<i64>().value_offsets();
            (offs[end] - offs[start]).max(0) as usize + len.saturating_mul(8)
        }
        DataType::Utf8 => {
            let offs = array.as_string::<i32>().value_offsets();
            (offs[end] - offs[start]).max(0) as usize + len.saturating_mul(4)
        }
        DataType::LargeUtf8 => {
            let offs = array.as_string::<i64>().value_offsets();
            (offs[end] - offs[start]).max(0) as usize + len.saturating_mul(8)
        }
        DataType::BinaryView => {
            let view = array.as_binary_view();
            (start..end).fold(0usize, |acc, r| {
                let payload = if view.is_valid(r) {
                    let n = view.value(r).len();
                    if n > 12 { n } else { 0 }
                } else {
                    0
                };
                acc.saturating_add(16).saturating_add(payload)
            })
        }
        DataType::Utf8View => {
            let view = array.as_string_view();
            (start..end).fold(0usize, |acc, r| {
                let payload = if view.is_valid(r) {
                    let n = view.value(r).len();
                    if n > 12 { n } else { 0 }
                } else {
                    0
                };
                acc.saturating_add(16).saturating_add(payload)
            })
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offs = list.value_offsets();
            len.saturating_mul(4)
                .saturating_add(row_proportional_array_range_bytes(
                    list.values().as_ref(),
                    offs[start] as usize,
                    offs[end] as usize,
                ))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offs = list.value_offsets();
            len.saturating_mul(8)
                .saturating_add(row_proportional_array_range_bytes(
                    list.values().as_ref(),
                    offs[start] as usize,
                    offs[end] as usize,
                ))
        }
        DataType::ListView(_) => {
            let list = array.as_list_view::<i32>();
            (start..end).fold(len.saturating_mul(8), |acc, r| {
                if list.is_valid(r) {
                    let off = list.value_offset(r) as usize;
                    let sz = list.value_size(r) as usize;
                    acc.saturating_add(row_proportional_array_range_bytes(
                        list.values().as_ref(),
                        off,
                        off.saturating_add(sz),
                    ))
                } else {
                    acc
                }
            })
        }
        DataType::LargeListView(_) => {
            let list = array.as_list_view::<i64>();
            (start..end).fold(len.saturating_mul(16), |acc, r| {
                if list.is_valid(r) {
                    let off = list.value_offset(r) as usize;
                    let sz = list.value_size(r) as usize;
                    acc.saturating_add(row_proportional_array_range_bytes(
                        list.values().as_ref(),
                        off,
                        off.saturating_add(sz),
                    ))
                } else {
                    acc
                }
            })
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offs = map.value_offsets();
            len.saturating_mul(4)
                .saturating_add(row_proportional_array_range_bytes(
                    map.entries(),
                    offs[start] as usize,
                    offs[end] as usize,
                ))
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let w = (*size).max(0) as usize;
            let base = fsl.offset();
            row_proportional_array_range_bytes(
                fsl.values().as_ref(),
                base.saturating_add(start).saturating_mul(w),
                base.saturating_add(end).saturating_mul(w),
            )
        }
        DataType::Struct(_) => {
            let st = array.as_struct();
            st.columns().iter().fold(0usize, |acc, col| {
                let (cs, ce) = if col.len() == st.len() {
                    (start, end)
                } else {
                    (st.offset() + start, st.offset() + end)
                };
                acc.saturating_add(row_proportional_array_range_bytes(col.as_ref(), cs, ce))
            })
        }
        DataType::Dictionary(key_type, _) => {
            len.saturating_mul(key_type.byte_width_opt().unwrap_or(4))
        }
        DataType::FixedSizeBinary(w) => len.saturating_mul((*w).max(0) as usize),
        DataType::Boolean => len.div_ceil(8),
        dt => dt.byte_width_opt().map_or_else(
            || {
                array
                    .get_array_memory_size()
                    .div_ceil(array.len().max(1))
                    .saturating_mul(len)
            },
            |bw| len.saturating_mul(bw),
        ),
    }
}

fn row_proportional_batch_memory_size(batch: &RecordBatch) -> usize {
    let schema = batch.schema();
    if !schema
        .fields()
        .iter()
        .any(|f| data_type_contains_dictionary(f.data_type()))
    {
        return batch.get_array_memory_size();
    }
    batch
        .columns()
        .iter()
        .zip(schema.fields().iter())
        .map(|(col, field)| {
            if data_type_contains_dictionary(field.data_type()) {
                strip_array_dictionary_values(col, field, None)
                    .0
                    .get_array_memory_size()
            } else {
                col.get_array_memory_size()
            }
        })
        .sum()
}

fn row_proportional_batch_range_bytes(batch: &RecordBatch, start: usize, end: usize) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        acc.saturating_add(row_proportional_array_range_bytes(col.as_ref(), start, end))
    })
}

fn surviving_rows_materialized_bytes(batch: &RecordBatch, rows: &[usize]) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        let col_bytes = rows.iter().fold(0usize, |cacc, &r| {
            cacc.saturating_add(row_proportional_array_range_bytes(col.as_ref(), r, r + 1))
        });
        acc.saturating_add(col_bytes)
    })
}

/// Returns `true` when compacting `carried` to only `surviving_rows` reclaims
/// more than 75% of its row-proportional backing memory even after extrapolating
/// across the original un-sliced input batch (`source_input_rows`).
///
/// Extrapolating by `parent_rows / carried.num_rows()` separates:
/// - **Collectively retained all-live slices**: e.g., a 64 x 4 MiB all-live
///   input batch sliced by `take_pending` / `unit_cut` into 8-row sub-batches
///   (`surviving = 32 MiB`, `parent_rows = 64`, `carried.num_rows() = 8` ->
///   `extrapolated = 256 MiB`, `4 * 256 < 256` is `false` -> zero-copy sharing).
/// - **Sparse dead-parent survivors**: e.g., `[8 MiB stale, 32 B live]` whether
///   processed together (`batch_size = 512`) or sliced one row at a time
///   (`batch_size = 1`, `surviving = 32 B`, `parent_rows = 2`,
///   `carried.num_rows() = 1` -> `extrapolated = 64 B`, `4 * 64 < 8 MiB` is
///   `true` -> compacts and drops the dead 8 MiB parent).
fn should_compact_sparse_carried(
    carried: &RecordBatch,
    surviving_rows: &[usize],
    pre_filter_rows: usize,
    source_input_rows: usize,
) -> bool {
    if carried.num_columns() == 0 || surviving_rows.is_empty() {
        return false;
    }
    let retained = row_proportional_batch_memory_size(carried);
    let surviving = surviving_rows_materialized_bytes(carried, surviving_rows);
    let denom_rows = pre_filter_rows.max(carried.num_rows()).max(1);
    let parent_rows = source_input_rows.max(denom_rows);
    let extrapolated = surviving.saturating_mul(parent_rows) / denom_rows;
    extrapolated.saturating_mul(4) < retained
}

pub(super) fn sparse_carried_check_limit(
    scan_budget: Option<&ScanBudget>,
    batch_size_bytes: Option<u64>,
) -> usize {
    let coalesce = scan_budget.map(max_row_stream_coalesce_bytes);
    let byte_cap = batch_size_bytes
        .map(|budget| usize::try_from(budget.saturating_mul(2)).unwrap_or(usize::MAX));
    match (coalesce, byte_cap) {
        (Some(c), Some(b)) => c.min(b),
        (Some(c), None) => c,
        (None, Some(b)) => b,
        (None, None) => usize::MAX,
    }
}

fn trim_nulls(nulls: Option<&arrow_buffer::NullBuffer>) -> Option<arrow_buffer::NullBuffer> {
    nulls.map(|n| arrow_buffer::NullBuffer::new(arrow_buffer::BooleanBuffer::from_iter(n.iter())))
}

/// Compacts a `GenericByteViewArray` using the exact payload comparison from
/// `lance_arrow::deepcopy::sliced_extra_bytes` (`total_buffer_bytes_used() < retained_data`),
/// avoiding `get_array_memory_size()` struct-overhead false positives that
/// would otherwise call `.gc()` on tightly packed shared payloads.
fn compact_byte_view_array<T: arrow_array::types::ByteViewType + ?Sized>(
    array: &ArrayRef,
    view: &arrow_array::GenericByteViewArray<T>,
) -> ArrayRef {
    let retained_len: usize = view.data_buffers().iter().map(|b| b.len()).sum();
    let retained_cap: usize = view.data_buffers().iter().map(|b| b.capacity()).sum();
    let used_data = view.total_buffer_bytes_used();
    // Trigger capacity-only `.gc()` only when backing capacity materially
    // exceeds both Arrow's default small block size (64 KiB) and 2x the
    // referenced payload (e.g., a 32 KiB `Buffer::slice_with_length` over a
    // 4 MiB allocation). Arrow 59 allocates 16 KiB initial blocks for small
    // strings; triggering `.gc()` on that default slack would copy shared
    // small leaves during sparse struct compaction.
    let min_needed_cap = used_data.saturating_add(view.data_buffers().len().saturating_mul(63));
    let gc_view = ((retained_len > 0 && used_data < retained_len)
        || (retained_cap > 64 * 1024 && min_needed_cap.saturating_mul(2) < retained_cap))
        .then(|| view.gc());
    let current = gc_view.as_ref().unwrap_or(view);
    let used_views = current.len().saturating_mul(16);
    let retained_views = current.views().inner().capacity();
    if retained_views > used_views.saturating_mul(4).saturating_add(4096) {
        // SAFETY: `current` is already a valid `GenericByteViewArray<T>`;
        // copying its sliced views descriptor slice while cloning
        // `data_buffers` zero-copy preserves every UTF-8, offset, and length
        // invariant.
        return Arc::new(unsafe {
            arrow_array::GenericByteViewArray::<T>::new_unchecked(
                arrow_buffer::ScalarBuffer::from(current.views().to_vec()),
                current.data_buffers().to_vec(),
                trim_nulls(current.nulls()),
            )
        });
    }
    match gc_view {
        Some(gc) => Arc::new(gc),
        None => Arc::clone(array),
    }
}

/// Garbage-collects `Utf8View` / `BinaryView` buffers only when doing so
/// strictly shrinks retained payload bytes (avoiding `.gc()` amplification on
/// tightly packed or shared backing buffers).
fn compact_byte_views_if_smaller(array: &ArrayRef) -> ArrayRef {
    if !data_type_contains_non_dict_byte_view(array.data_type()) {
        return Arc::clone(array);
    }
    match array.data_type() {
        DataType::Utf8View => compact_byte_view_array(array, array.as_string_view()),
        DataType::BinaryView => compact_byte_view_array(array, array.as_binary_view()),
        DataType::Struct(fields) => {
            let st = array.as_struct();
            if fields.is_empty() {
                return Arc::new(arrow_array::StructArray::new_empty_fields(
                    st.len(),
                    trim_nulls(st.nulls()),
                ));
            }
            let cols = st
                .columns()
                .iter()
                .map(|col| {
                    let aligned = if col.len() == st.len() {
                        Arc::clone(col)
                    } else {
                        col.slice(st.offset(), st.len())
                    };
                    compact_byte_views_if_smaller(&aligned)
                })
                .collect();
            Arc::new(arrow_array::StructArray::new(
                fields.clone(),
                cols,
                trim_nulls(st.nulls()),
            ))
        }
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i32>::from_lengths(list.offsets().lengths());
            let child = list.values().slice(first, last - first);
            let compacted = compact_byte_views_if_smaller(&child);
            Arc::new(arrow_array::GenericListArray::<i32>::new(
                Arc::clone(field),
                rebased,
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i64>::from_lengths(list.offsets().lengths());
            let child = list.values().slice(first, last - first);
            let compacted = compact_byte_views_if_smaller(&child);
            Arc::new(arrow_array::GenericListArray::<i64>::new(
                Arc::clone(field),
                rebased,
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::ListView(field) => {
            let list = array.as_list_view::<i32>();
            let compacted = compact_byte_views_if_smaller(list.values());
            Arc::new(arrow_array::GenericListViewArray::<i32>::new(
                Arc::clone(field),
                list.offsets().clone(),
                list.sizes().clone(),
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::LargeListView(field) => {
            let list = array.as_list_view::<i64>();
            let compacted = compact_byte_views_if_smaller(list.values());
            Arc::new(arrow_array::GenericListViewArray::<i64>::new(
                Arc::clone(field),
                list.offsets().clone(),
                list.sizes().clone(),
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[map.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i32>::from_lengths(map.offsets().lengths());
            let entries: ArrayRef = Arc::new(map.entries().slice(first, last - first));
            let compacted = compact_byte_views_if_smaller(&entries);
            Arc::new(arrow_array::MapArray::new(
                Arc::clone(field),
                rebased,
                compacted.as_struct().clone(),
                trim_nulls(map.nulls()),
                *ordered,
            ))
        }
        DataType::FixedSizeList(field, size) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let start = fsl.offset().saturating_mul(width);
            let len = fsl.len().saturating_mul(width);
            let trimmed = fsl.values().slice(start, len);
            let compacted = compact_byte_views_if_smaller(&trimmed);
            Arc::new(
                arrow_array::FixedSizeListArray::try_new_with_length(
                    Arc::clone(field),
                    *size,
                    compacted,
                    trim_nulls(fsl.nulls()),
                    fsl.len(),
                )
                .expect("valid fixed-size list"),
            )
        }
        _ => Arc::clone(array),
    }
}

/// Deep-copies a sliced non-dictionary array to drop dead parent buffers while
/// avoiding both Arrow's `take_list` capacity preallocation on sliced lists and
/// `.gc()` memory amplification on shared `Utf8View` / `BinaryView` buffers.
fn compact_sliced_non_dict_array(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Utf8View | DataType::BinaryView => compact_byte_views_if_smaller(array),
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i32>::from_lengths(list.offsets().lengths());
            let child = list.values().slice(first, last - first);
            let compacted = compact_sliced_non_dict_array(&child);
            Arc::new(arrow_array::GenericListArray::<i32>::new(
                Arc::clone(field),
                rebased,
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[list.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i64>::from_lengths(list.offsets().lengths());
            let child = list.values().slice(first, last - first);
            let compacted = compact_sliced_non_dict_array(&child);
            Arc::new(arrow_array::GenericListArray::<i64>::new(
                Arc::clone(field),
                rebased,
                compacted,
                trim_nulls(list.nulls()),
            ))
        }
        DataType::Map(field, ordered) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let first = offsets[0] as usize;
            let last = offsets[map.len()] as usize;
            let rebased = arrow_buffer::OffsetBuffer::<i32>::from_lengths(map.offsets().lengths());
            let entries: ArrayRef = Arc::new(map.entries().slice(first, last - first));
            let compacted = compact_sliced_non_dict_array(&entries);
            Arc::new(arrow_array::MapArray::new(
                Arc::clone(field),
                rebased,
                compacted.as_struct().clone(),
                trim_nulls(map.nulls()),
                *ordered,
            ))
        }
        DataType::ListView(_) | DataType::LargeListView(_) => {
            lance_arrow::deepcopy::deep_copy_array_sliced(array.as_ref())
        }
        DataType::Struct(fields) if data_type_contains_non_dict_byte_view(array.data_type()) => {
            let st = array.as_struct();
            if fields.is_empty() {
                return Arc::new(arrow_array::StructArray::new_empty_fields(
                    st.len(),
                    trim_nulls(st.nulls()),
                ));
            }
            let cols = st
                .columns()
                .iter()
                .map(|col| {
                    let aligned = if col.len() == st.len() {
                        Arc::clone(col)
                    } else {
                        col.slice(st.offset(), st.len())
                    };
                    compact_sliced_non_dict_array(&aligned)
                })
                .collect();
            Arc::new(arrow_array::StructArray::new(
                fields.clone(),
                cols,
                trim_nulls(st.nulls()),
            ))
        }
        DataType::FixedSizeList(field, size)
            if data_type_contains_non_dict_byte_view(array.data_type()) =>
        {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let start = fsl.offset().saturating_mul(width);
            let len = fsl.len().saturating_mul(width);
            let trimmed = fsl.values().slice(start, len);
            let compacted = compact_sliced_non_dict_array(&trimmed);
            Arc::new(
                arrow_array::FixedSizeListArray::try_new_with_length(
                    Arc::clone(field),
                    *size,
                    compacted,
                    trim_nulls(fsl.nulls()),
                    fsl.len(),
                )
                .expect("valid fixed-size list"),
            )
        }
        dt if data_type_contains_non_dict_byte_view(dt) => compact_byte_views_if_smaller(array),
        _ => lance_arrow::deepcopy::deep_copy_array_sliced(array.as_ref()),
    }
}

fn compact_sliced_batch(batch: &RecordBatch) -> DataFusionResult<RecordBatch> {
    let schema = batch.schema();
    let cols = batch
        .columns()
        .iter()
        .map(compact_sliced_non_dict_array)
        .collect();
    Ok(RecordBatch::try_new_with_options(
        schema,
        cols,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

fn compact_carried_rows(
    batch: &RecordBatch,
    indices: &UInt32Array,
) -> DataFusionResult<RecordBatch> {
    if indices.is_empty() {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    // Detach any dictionary values once up front so run-by-run compaction and
    // `concat` never copy shared dictionary value buffers.
    let orig_schema = batch.schema();
    let has_dict = orig_schema
        .fields()
        .iter()
        .any(|f| data_type_contains_dictionary(f.data_type()));
    let (work_batch, dict_plans) = if has_dict {
        let mut stripped_fields = Vec::with_capacity(batch.num_columns());
        let mut stripped_cols = Vec::with_capacity(batch.num_columns());
        let mut plans = Vec::with_capacity(batch.num_columns());
        for (col, field) in batch.columns().iter().zip(orig_schema.fields().iter()) {
            let (stripped_col, stripped_field, plan) =
                strip_array_dictionary_values(col, field, None);
            stripped_cols.push(stripped_col);
            stripped_fields.push(stripped_field);
            plans.push(plan);
        }
        let stripped_schema = Arc::new(ArrowSchema::new_with_metadata(
            stripped_fields,
            orig_schema.metadata().clone(),
        ));
        let stripped_batch = RecordBatch::try_new_with_options(
            stripped_schema,
            stripped_cols,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?;
        (stripped_batch, Some(plans))
    } else {
        (batch.clone(), None)
    };

    let compacted_work = if indices.null_count() == 0 {
        let vals = indices.values();
        let runs = contiguous_ascending_runs(vals);
        if runs.len() == 1 {
            let run = &runs[0];
            let start = vals[run.start] as usize;
            compact_sliced_batch(&work_batch.slice(start, run.len()))?
        } else {
            // Compact each contiguous ascending run independently before
            // concatenating, avoiding Arrow 59's `take_list` preallocation
            // (`values.len() / list.len() * indices.len()`) on sparse
            // noncontiguous survivors such as `[32 B live, 256 MiB stale, 32 B live]`.
            // Top-level ByteView columns use `take` + guarded compaction so
            // shared `data_buffers` are never duplicated across runs.
            let work_schema = work_batch.schema();
            let mut out_cols = Vec::with_capacity(work_batch.num_columns());
            for col in work_batch.columns() {
                if matches!(col.data_type(), DataType::Utf8View | DataType::BinaryView) {
                    let taken = arrow_select::take::take(col.as_ref(), indices, None)?;
                    out_cols.push(compact_byte_views_if_smaller(&taken));
                } else {
                    let mut pieces = Vec::with_capacity(runs.len());
                    for run in &runs {
                        let start = vals[run.start] as usize;
                        let sliced_col = col.slice(start, run.len());
                        pieces.push(compact_sliced_non_dict_array(&sliced_col));
                    }
                    let piece_refs: Vec<&dyn Array> = pieces.iter().map(|a| a.as_ref()).collect();
                    out_cols.push(arrow_select::concat::concat(&piece_refs)?);
                }
            }
            RecordBatch::try_new_with_options(
                work_schema,
                out_cols,
                &RecordBatchOptions::new().with_row_count(Some(indices.len())),
            )?
        }
    } else {
        let taken = arrow_select::take::take_record_batch(&work_batch, indices)?;
        let work_schema = taken.schema();
        let cols = taken
            .columns()
            .iter()
            .zip(work_schema.fields().iter())
            .map(|(col, field)| {
                if data_type_contains_non_dict_byte_view(field.data_type()) {
                    compact_byte_views_if_smaller(col)
                } else {
                    col.clone()
                }
            })
            .collect();
        RecordBatch::try_new_with_options(
            work_schema,
            cols,
            &RecordBatchOptions::new().with_row_count(Some(taken.num_rows())),
        )?
    };

    if let Some(plans) = dict_plans {
        let mut restored_cols = Vec::with_capacity(compacted_work.num_columns());
        for ((col, orig_field), plan) in compacted_work
            .columns()
            .iter()
            .zip(orig_schema.fields().iter())
            .zip(plans.iter())
        {
            restored_cols.push(restore_array_dictionary_values(col, orig_field, plan)?);
        }
        Ok(RecordBatch::try_new_with_options(
            orig_schema,
            restored_cols,
            &RecordBatchOptions::new().with_row_count(Some(compacted_work.num_rows())),
        )?)
    } else {
        Ok(compacted_work)
    }
}

fn data_type_contains_dictionary(dt: &DataType) -> bool {
    match dt {
        DataType::Dictionary(_, _) => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => data_type_contains_dictionary(f.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| data_type_contains_dictionary(f.data_type())),
        _ => false,
    }
}

fn maybe_strip_indivisible_live_byte_view_typed<T: arrow_array::types::ByteViewType + ?Sized>(
    array: &ArrayRef,
    view: &arrow_array::GenericByteViewArray<T>,
    field: &Arc<arrow_schema::Field>,
    max_bytes: usize,
    parent_rows: usize,
) -> Option<(ArrayRef, Arc<arrow_schema::Field>, DictRestorePlan)> {
    let n = view.len();
    let Ok(n_u32) = u32::try_from(n) else {
        return None;
    };
    if n == 0 {
        return None;
    }
    let retained_cap: usize = view.data_buffers().iter().map(|b| b.capacity()).sum();
    if retained_cap <= max_bytes {
        return None;
    }
    let used = view.total_buffer_bytes_used();
    let all_rows_indivisible = (0..n).all(|r| {
        view.is_valid(r) && {
            let bytes: &[u8] = view.value(r).as_ref();
            bytes.len() > max_bytes
        }
    });
    if !all_rows_indivisible {
        return None;
    }
    let extrapolated = used.saturating_mul(parent_rows.max(n)) / n;
    if extrapolated.saturating_mul(4) < retained_cap {
        return None;
    }
    let used_views = n.saturating_mul(16);
    let preserved: ArrayRef =
        if view.views().inner().capacity() > used_views.saturating_mul(4).saturating_add(4096) {
            // SAFETY: `view` is already a valid `GenericByteViewArray<T>`; copying
            // its sliced views descriptors while cloning `data_buffers` zero-copy
            // preserves every UTF-8, offset, and length invariant.
            Arc::new(unsafe {
                arrow_array::GenericByteViewArray::<T>::new_unchecked(
                    arrow_buffer::ScalarBuffer::from(view.views().to_vec()),
                    view.data_buffers().to_vec(),
                    trim_nulls(view.nulls()),
                )
            })
        } else {
            Arc::clone(array)
        };
    let placeholder: ArrayRef = Arc::new(UInt32Array::from_iter_values(0..n_u32));
    let new_field = Arc::new(
        arrow_schema::Field::new(field.name(), DataType::UInt32, false)
            .with_metadata(field.metadata().clone()),
    );
    Some((placeholder, new_field, DictRestorePlan::ByteView(preserved)))
}

fn strip_array_dictionary_values(
    array: &ArrayRef,
    field: &Arc<arrow_schema::Field>,
    indivisible_bv_preserve: Option<(usize, usize)>,
) -> (ArrayRef, Arc<arrow_schema::Field>, DictRestorePlan) {
    let dt = array.data_type();
    if !data_type_contains_dictionary(dt)
        && (indivisible_bv_preserve.is_none() || !data_type_has_top_level_or_struct_byte_view(dt))
    {
        return (Arc::clone(array), Arc::clone(field), DictRestorePlan::Keep);
    }
    match dt {
        DataType::Utf8View => {
            if let Some((max_bytes, parent_rows)) = indivisible_bv_preserve
                && let Some(stripped) = maybe_strip_indivisible_live_byte_view_typed(
                    array,
                    array.as_string_view(),
                    field,
                    max_bytes,
                    parent_rows,
                )
            {
                return stripped;
            }
            (Arc::clone(array), Arc::clone(field), DictRestorePlan::Keep)
        }
        DataType::BinaryView => {
            if let Some((max_bytes, parent_rows)) = indivisible_bv_preserve
                && let Some(stripped) = maybe_strip_indivisible_live_byte_view_typed(
                    array,
                    array.as_binary_view(),
                    field,
                    max_bytes,
                    parent_rows,
                )
            {
                return stripped;
            }
            (Arc::clone(array), Arc::clone(field), DictRestorePlan::Keep)
        }
        DataType::Dictionary(key_type, _) => {
            let (keys_arr, values_arr) = downcast_dictionary_array!(
                array => (
                    Arc::new(array.keys().clone()) as ArrayRef,
                    Arc::clone(array.values()),
                ),
                _ => unreachable!("checked Dictionary data type"),
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(field.name(), (**key_type).clone(), field.is_nullable())
                    .with_metadata(field.metadata().clone()),
            );
            (keys_arr, new_field, DictRestorePlan::Dict(values_arr))
        }
        DataType::Struct(fields) => {
            let st = array.as_struct();
            let mut new_fields = Vec::with_capacity(fields.len());
            let mut new_cols = Vec::with_capacity(fields.len());
            let mut plans = Vec::with_capacity(fields.len());
            for (child_field, col) in fields.iter().zip(st.columns().iter()) {
                let aligned = if col.len() == st.len() {
                    Arc::clone(col)
                } else {
                    col.slice(st.offset(), st.len())
                };
                let (stripped_col, stripped_field, plan) =
                    strip_array_dictionary_values(&aligned, child_field, indivisible_bv_preserve);
                new_fields.push(stripped_field);
                new_cols.push(stripped_col);
                plans.push(plan);
            }
            if plans.iter().all(DictRestorePlan::is_keep) {
                return (Arc::clone(array), Arc::clone(field), DictRestorePlan::Keep);
            }
            let new_fields = arrow_schema::Fields::from(new_fields);
            let new_struct =
                arrow_array::StructArray::new(new_fields.clone(), new_cols, st.nulls().cloned());
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::Struct(new_fields),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_struct),
                new_field,
                DictRestorePlan::Struct(plans),
            )
        }
        DataType::List(child_field) => {
            let list = array.as_list::<i32>();
            let (stripped_vals, new_child, plan) =
                strip_array_dictionary_values(list.values(), child_field, None);
            let new_list = arrow_array::GenericListArray::<i32>::new(
                Arc::clone(&new_child),
                list.offsets().clone(),
                stripped_vals,
                list.nulls().cloned(),
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::List(new_child),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_list),
                new_field,
                DictRestorePlan::List(Box::new(plan)),
            )
        }
        DataType::LargeList(child_field) => {
            let list = array.as_list::<i64>();
            let (stripped_vals, new_child, plan) =
                strip_array_dictionary_values(list.values(), child_field, None);
            let new_list = arrow_array::GenericListArray::<i64>::new(
                Arc::clone(&new_child),
                list.offsets().clone(),
                stripped_vals,
                list.nulls().cloned(),
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::LargeList(new_child),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_list),
                new_field,
                DictRestorePlan::LargeList(Box::new(plan)),
            )
        }
        DataType::ListView(child_field) => {
            let list = array.as_list_view::<i32>();
            let (stripped_vals, new_child, plan) =
                strip_array_dictionary_values(list.values(), child_field, None);
            let new_list = arrow_array::GenericListViewArray::<i32>::new(
                Arc::clone(&new_child),
                list.offsets().clone(),
                list.sizes().clone(),
                stripped_vals,
                list.nulls().cloned(),
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::ListView(new_child),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_list),
                new_field,
                DictRestorePlan::ListView(Box::new(plan)),
            )
        }
        DataType::LargeListView(child_field) => {
            let list = array.as_list_view::<i64>();
            let (stripped_vals, new_child, plan) =
                strip_array_dictionary_values(list.values(), child_field, None);
            let new_list = arrow_array::GenericListViewArray::<i64>::new(
                Arc::clone(&new_child),
                list.offsets().clone(),
                list.sizes().clone(),
                stripped_vals,
                list.nulls().cloned(),
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::LargeListView(new_child),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_list),
                new_field,
                DictRestorePlan::LargeListView(Box::new(plan)),
            )
        }
        DataType::Map(entries_field, ordered) => {
            let map = array.as_map();
            let entries_arr: ArrayRef = Arc::new(map.entries().clone());
            let (stripped_entries, new_entries_field, plan) =
                strip_array_dictionary_values(&entries_arr, entries_field, None);
            let new_map = arrow_array::MapArray::new(
                Arc::clone(&new_entries_field),
                map.offsets().clone(),
                stripped_entries.as_struct().clone(),
                map.nulls().cloned(),
                *ordered,
            );
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::Map(new_entries_field, *ordered),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_map),
                new_field,
                DictRestorePlan::Map(Box::new(plan)),
            )
        }
        DataType::FixedSizeList(child_field, size) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let trimmed = fsl.values().slice(
                fsl.offset().saturating_mul(width),
                fsl.len().saturating_mul(width),
            );
            let (stripped_vals, new_child, plan) =
                strip_array_dictionary_values(&trimmed, child_field, None);
            let new_fsl = arrow_array::FixedSizeListArray::try_new_with_length(
                Arc::clone(&new_child),
                *size,
                stripped_vals,
                fsl.nulls().cloned(),
                fsl.len(),
            )
            .expect("valid fixed-size list");
            let new_field = Arc::new(
                arrow_schema::Field::new(
                    field.name(),
                    DataType::FixedSizeList(new_child, *size),
                    field.is_nullable(),
                )
                .with_metadata(field.metadata().clone()),
            );
            (
                Arc::new(new_fsl),
                new_field,
                DictRestorePlan::FixedSizeList(Box::new(plan)),
            )
        }
        _ => (Arc::clone(array), Arc::clone(field), DictRestorePlan::Keep),
    }
}

fn wrap_dictionary_keys(
    keys: &ArrayRef,
    key_type: &DataType,
    values: &ArrayRef,
) -> std::result::Result<ArrayRef, ArrowError> {
    use arrow_array::types::{
        Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    };
    macro_rules! wrap {
        ($kt:ty) => {{
            let k = keys.as_primitive::<$kt>().clone();
            Ok(Arc::new(arrow_array::DictionaryArray::<$kt>::try_new(
                k,
                Arc::clone(values),
            )?) as ArrayRef)
        }};
    }
    match key_type {
        DataType::Int8 => wrap!(Int8Type),
        DataType::Int16 => wrap!(Int16Type),
        DataType::Int32 => wrap!(Int32Type),
        DataType::Int64 => wrap!(Int64Type),
        DataType::UInt8 => wrap!(UInt8Type),
        DataType::UInt16 => wrap!(UInt16Type),
        DataType::UInt32 => wrap!(UInt32Type),
        DataType::UInt64 => wrap!(UInt64Type),
        other => Err(ArrowError::InvalidArgumentError(format!(
            "unsupported dictionary key type: {other}"
        ))),
    }
}

fn restore_array_dictionary_values(
    array: &ArrayRef,
    orig_field: &Arc<arrow_schema::Field>,
    plan: &DictRestorePlan,
) -> std::result::Result<ArrayRef, ArrowError> {
    match (plan, orig_field.data_type()) {
        (DictRestorePlan::Keep, _) => Ok(Arc::clone(array)),
        (DictRestorePlan::Dict(values), DataType::Dictionary(key_type, _)) => {
            wrap_dictionary_keys(array, key_type, values)
        }
        (DictRestorePlan::ByteView(orig), _) => {
            let idx = array.as_primitive::<arrow_array::types::UInt32Type>();
            if idx.is_empty() {
                Ok(orig.slice(0, 0))
            } else {
                let start = idx.value(0) as usize;
                let len = idx.len();
                debug_assert!((0..len).all(|i| idx.value(i) as usize == start + i));
                Ok(orig.slice(start, len))
            }
        }
        (DictRestorePlan::Struct(child_plans), DataType::Struct(orig_fields)) => {
            let st = array.as_struct();
            let mut restored_cols = Vec::with_capacity(orig_fields.len());
            for ((col, child_field), child_plan) in st
                .columns()
                .iter()
                .zip(orig_fields.iter())
                .zip(child_plans.iter())
            {
                let aligned = if col.len() == st.len() {
                    Arc::clone(col)
                } else {
                    col.slice(st.offset(), st.len())
                };
                restored_cols.push(restore_array_dictionary_values(
                    &aligned,
                    child_field,
                    child_plan,
                )?);
            }
            Ok(Arc::new(arrow_array::StructArray::new(
                orig_fields.clone(),
                restored_cols,
                st.nulls().cloned(),
            )))
        }
        (DictRestorePlan::List(inner_plan), DataType::List(orig_child)) => {
            let list = array.as_list::<i32>();
            let restored_vals =
                restore_array_dictionary_values(list.values(), orig_child, inner_plan)?;
            Ok(Arc::new(arrow_array::GenericListArray::<i32>::new(
                Arc::clone(orig_child),
                list.offsets().clone(),
                restored_vals,
                list.nulls().cloned(),
            )))
        }
        (DictRestorePlan::LargeList(inner_plan), DataType::LargeList(orig_child)) => {
            let list = array.as_list::<i64>();
            let restored_vals =
                restore_array_dictionary_values(list.values(), orig_child, inner_plan)?;
            Ok(Arc::new(arrow_array::GenericListArray::<i64>::new(
                Arc::clone(orig_child),
                list.offsets().clone(),
                restored_vals,
                list.nulls().cloned(),
            )))
        }
        (DictRestorePlan::ListView(inner_plan), DataType::ListView(orig_child)) => {
            let list = array.as_list_view::<i32>();
            let restored_vals =
                restore_array_dictionary_values(list.values(), orig_child, inner_plan)?;
            Ok(Arc::new(arrow_array::GenericListViewArray::<i32>::new(
                Arc::clone(orig_child),
                list.offsets().clone(),
                list.sizes().clone(),
                restored_vals,
                list.nulls().cloned(),
            )))
        }
        (DictRestorePlan::LargeListView(inner_plan), DataType::LargeListView(orig_child)) => {
            let list = array.as_list_view::<i64>();
            let restored_vals =
                restore_array_dictionary_values(list.values(), orig_child, inner_plan)?;
            Ok(Arc::new(arrow_array::GenericListViewArray::<i64>::new(
                Arc::clone(orig_child),
                list.offsets().clone(),
                list.sizes().clone(),
                restored_vals,
                list.nulls().cloned(),
            )))
        }
        (DictRestorePlan::Map(inner_plan), DataType::Map(orig_entries_field, ordered)) => {
            let map = array.as_map();
            let entries_arr: ArrayRef = Arc::new(map.entries().clone());
            let restored_entries =
                restore_array_dictionary_values(&entries_arr, orig_entries_field, inner_plan)?;
            Ok(Arc::new(arrow_array::MapArray::new(
                Arc::clone(orig_entries_field),
                map.offsets().clone(),
                restored_entries.as_struct().clone(),
                map.nulls().cloned(),
                *ordered,
            )))
        }
        (DictRestorePlan::FixedSizeList(inner_plan), DataType::FixedSizeList(orig_child, size)) => {
            let fsl = array.as_fixed_size_list();
            let width = (*size).max(0) as usize;
            let trimmed = fsl.values().slice(
                fsl.offset().saturating_mul(width),
                fsl.len().saturating_mul(width),
            );
            let restored_vals = restore_array_dictionary_values(&trimmed, orig_child, inner_plan)?;
            Ok(Arc::new(
                arrow_array::FixedSizeListArray::try_new_with_length(
                    Arc::clone(orig_child),
                    *size,
                    restored_vals,
                    fsl.nulls().cloned(),
                    fsl.len(),
                )?,
            ))
        }
        _ => Ok(Arc::clone(array)),
    }
}

fn emit_zero_copy_singleton_slices(
    batch: RecordBatch,
    reservations: Vec<Arc<dyn Send + Sync>>,
) -> BoxStream<'static, DataFusionResult<MaterializedBlobBatch>> {
    let reservations = Arc::new(reservations);
    futures::stream::unfold(
        (batch, 0usize, reservations),
        |(batch, idx, reservations)| async move {
            if idx >= batch.num_rows() {
                return None;
            }
            let slice = batch.slice(idx, 1);
            let out = reservations.iter().cloned().fold(
                MaterializedBlobBatch::unreserved(slice),
                MaterializedBlobBatch::with_reservation,
            );
            Some((Ok(out), (batch, idx + 1, reservations)))
        },
    )
    .boxed()
}

/// Lazily split an oversized `MaterializedBlobBatch` one chunk per poll by
/// delegating all row-window sizing and deep-copy splitting to the shared
/// `lance_arrow::stream::rechunk_stream_by_size_deep_copy` SSOT while
/// preserving:
/// - Shared dictionary value buffers (excluded from the split threshold and
///   re-attached via `Arc::clone` on each emitted chunk so dictionary-heavy
///   batches never duplicate shared values across sibling chunks);
/// - Collectively-live zero-copy parent sharing (using exact `source_input_rows`
///   from `budgeted.rs` so all-live permuted wide carried singletons and
///   indivisible shared-ByteView upstream slices stay zero-copy without
///   exempting sparse dead-parent survivors or mixed distinct payloads).
fn split_materialized_batch_stream(
    input: MaterializedBlobBatch,
    batch_size_bytes: Option<u64>,
    source_input_rows: usize,
    preserve_permuted_singleton: bool,
) -> BoxStream<'static, DataFusionResult<MaterializedBlobBatch>> {
    let Some(budget) = batch_size_bytes else {
        return futures::stream::once(future::ready(Ok(input))).boxed();
    };
    let (batch, reservations) = input.into_parts();
    if batch.num_rows() == 0 {
        drop(reservations);
        return futures::stream::empty().boxed();
    }
    let n = batch.num_rows();
    let parent_rows = source_input_rows.max(n);
    let max_bytes = usize::try_from(budget.saturating_mul(2)).unwrap_or(usize::MAX);
    let orig_schema = batch.schema();
    let needs_strip = orig_schema.fields().iter().any(|f| {
        data_type_contains_dictionary(f.data_type())
            || data_type_has_top_level_or_struct_byte_view(f.data_type())
    });

    let (work_batch, work_schema, plans) = if needs_strip {
        let mut stripped_fields = Vec::with_capacity(batch.num_columns());
        let mut stripped_cols = Vec::with_capacity(batch.num_columns());
        let mut plans = Vec::with_capacity(batch.num_columns());
        for (col, field) in batch.columns().iter().zip(orig_schema.fields().iter()) {
            let (stripped_col, stripped_field, plan) =
                strip_array_dictionary_values(col, field, Some((max_bytes, parent_rows)));
            stripped_cols.push(stripped_col);
            stripped_fields.push(stripped_field);
            plans.push(plan);
        }
        if plans.iter().all(DictRestorePlan::is_keep) {
            (batch.clone(), orig_schema.clone(), None)
        } else {
            let stripped_schema = Arc::new(ArrowSchema::new_with_metadata(
                stripped_fields,
                orig_schema.metadata().clone(),
            ));
            let stripped_batch = match RecordBatch::try_new_with_options(
                stripped_schema.clone(),
                stripped_cols,
                &RecordBatchOptions::new().with_row_count(Some(n)),
            ) {
                Ok(b) => b,
                Err(e) => return futures::stream::once(future::ready(Err(e.into()))).boxed(),
            };
            (stripped_batch, stripped_schema, Some(plans))
        }
    } else {
        (batch.clone(), orig_schema.clone(), None)
    };

    let has_detached_byte_view = plans
        .as_ref()
        .is_some_and(|p| p.iter().any(DictRestorePlan::has_byte_view));
    let work_bytes = work_batch.get_array_memory_size();
    if work_bytes <= max_bytes {
        drop(work_batch);
        drop(plans);
        if has_detached_byte_view && n > 1 {
            return emit_zero_copy_singleton_slices(batch, reservations);
        }
        let passthrough = reservations.into_iter().fold(
            MaterializedBlobBatch::unreserved(batch),
            MaterializedBlobBatch::with_reservation,
        );
        return futures::stream::once(future::ready(Ok(passthrough))).boxed();
    }

    let any_oversized_splittable_col = work_batch.columns().iter().any(|col| {
        col.get_array_memory_size() > max_bytes
            && row_proportional_array_range_bytes(col.as_ref(), 0, n) / n <= max_bytes
    });
    if n == 1 {
        let row_bytes = row_proportional_batch_range_bytes(&work_batch, 0, 1);
        let allow_zero_copy = (preserve_permuted_singleton && !has_detached_byte_view)
            || (!any_oversized_splittable_col && row_bytes > max_bytes);
        if allow_zero_copy && row_bytes.saturating_mul(parent_rows).saturating_mul(4) >= work_bytes
        {
            drop(work_batch);
            drop(plans);
            let passthrough = reservations.into_iter().fold(
                MaterializedBlobBatch::unreserved(batch),
                MaterializedBlobBatch::with_reservation,
            );
            return futures::stream::once(future::ready(Ok(passthrough))).boxed();
        }
    } else if !any_oversized_splittable_col {
        let all_rows_indivisible =
            (0..n).all(|r| row_proportional_batch_range_bytes(&work_batch, r, r + 1) > max_bytes);
        if all_rows_indivisible {
            let batch_mat_bytes = row_proportional_batch_range_bytes(&work_batch, 0, n);
            let extrapolated = batch_mat_bytes.saturating_mul(parent_rows) / n;
            if extrapolated.saturating_mul(4) >= work_bytes {
                drop(work_batch);
                drop(plans);
                return emit_zero_copy_singleton_slices(batch, reservations);
            }
        }
    }
    drop(batch);

    let input_stream = if has_detached_byte_view && n > 1 {
        futures::stream::iter(
            (0..n).map(move |idx| Ok::<_, DataFusionError>(work_batch.slice(idx, 1))),
        )
        .boxed()
    } else {
        futures::stream::once(future::ready(Ok::<_, DataFusionError>(work_batch))).boxed()
    };
    let stream = lance_arrow::stream::rechunk_stream_by_size_deep_copy(
        input_stream,
        work_schema,
        0,
        max_bytes,
    );
    match plans {
        None => stream
            .map_ok(move |chunk| {
                reservations.iter().cloned().fold(
                    MaterializedBlobBatch::unreserved(chunk),
                    MaterializedBlobBatch::with_reservation,
                )
            })
            .boxed(),
        Some(plans) => {
            let plans = Arc::new(plans);
            stream
                .and_then(move |chunk| {
                    let restored = (|| -> DataFusionResult<MaterializedBlobBatch> {
                        let mut cols = Vec::with_capacity(chunk.num_columns());
                        for ((col, orig_field), plan) in chunk
                            .columns()
                            .iter()
                            .zip(orig_schema.fields().iter())
                            .zip(plans.iter())
                        {
                            cols.push(restore_array_dictionary_values(col, orig_field, plan)?);
                        }
                        let restored_batch = RecordBatch::try_new_with_options(
                            orig_schema.clone(),
                            cols,
                            &RecordBatchOptions::new().with_row_count(Some(chunk.num_rows())),
                        )?;
                        Ok(reservations.iter().cloned().fold(
                            MaterializedBlobBatch::unreserved(restored_batch),
                            MaterializedBlobBatch::with_reservation,
                        ))
                    })();
                    future::ready(restored)
                })
                .boxed()
        }
    }
}

struct UnorderedWideCarriedState {
    carried: Option<RecordBatch>,
    payload: Option<RecordBatch>,
    output_schema: SchemaRef,
    indices: Vec<u32>,
    runs: VecDeque<Range<usize>>,
    multi_run: bool,
    reservations: Vec<Arc<dyn Send + Sync>>,
    budget: Option<u64>,
    source_input_rows: usize,
    pending_splits: Option<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>>,
}

/// Partition `0..indices.len()` into maximal contiguous ascending runs where
/// `indices[k] == indices[k - 1] + 1`. Every run maps a contiguous payload
/// slice to a contiguous carried-input slice with zero copies.
fn contiguous_ascending_runs(indices: &[u32]) -> VecDeque<Range<usize>> {
    let mut runs = VecDeque::new();
    let mut start = 0usize;
    while start < indices.len() {
        let mut end = start + 1;
        while end < indices.len() && indices[end - 1].checked_add(1) == Some(indices[end]) {
            end += 1;
        }
        runs.push_back(start..end);
        start = end;
    }
    runs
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
        let read = self
            .planned_read(internal_plan, options, batch_index)
            .await?;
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
        let source_input_rows = prepared.source_input_rows;
        Ok(futures::stream::iter(pieces.into_iter().map(Ok))
            .and_then(move |(batch, read_data)| {
                future::ready(self.clone().attach_columns_stream(
                    batch,
                    read_data,
                    max_multiplicity,
                    source_input_rows,
                ))
            })
            .try_flatten()
            .boxed())
    }

    async fn materialize_attached_batch(
        &self,
        attached: MaterializedBlobBatch,
    ) -> DataFusionResult<MaterializedBlobBatch> {
        if let Some(output_schema) = &self.source.materialization_output_schema {
            let admission = self.materialization_context.admission(
                self.scan_budget
                    .as_ref()
                    .map(|scan_budget| scan_budget.payload_reader().admission()),
            );
            let (batch, reservations) = attached.into_parts();
            Ok(reservations.into_iter().fold(
                crate::dataset::blob::materialize_blob_v2_binary_batch_with_admission(
                    &self.dataset,
                    output_schema,
                    batch,
                    &self.materialization_context,
                    admission,
                )
                .await?,
                MaterializedBlobBatch::with_reservation,
            ))
        } else {
            Ok(attached)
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
        source_input_rows: usize,
    ) -> DataFusionResult<BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>> {
        let batch_size_bytes = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let carried_bytes = if self.carried_schema.fields().is_empty() {
            0
        } else {
            batch
                .project_by_schema(&self.carried_schema)?
                .get_array_memory_size()
        };
        let wide_carried = self
            .scan_budget
            .as_ref()
            .is_some_and(|sb| carried_bytes > max_row_stream_coalesce_bytes(sb));
        let needs_sparse_check =
            carried_bytes > sparse_carried_check_limit(self.scan_budget.as_ref(), batch_size_bytes);
        // For unique-key batches without wide carried filtering, keep the fast
        // direct path (which already merges carried columns zero-copy when all
        // keys are live).
        let unique_needs_zero_copy_filter = if max_multiplicity <= 1 && wide_carried {
            let keys = self.key_array(&batch, "input")?;
            keys.null_count() > 0 || read_data.batch().num_rows() != batch.num_rows()
        } else {
            false
        };
        let Some(scan_budget) = self
            .scan_budget
            .clone()
            .filter(|_| max_multiplicity > 1 || unique_needs_zero_copy_filter)
        else {
            let input_rows = batch.num_rows();
            let batch = if needs_sparse_check && input_rows > 0 {
                let carried_preview = batch.project_by_schema(&self.carried_schema)?;
                let all_rows: Vec<usize> = (0..input_rows).collect();
                if should_compact_sparse_carried(
                    &carried_preview,
                    &all_rows,
                    input_rows,
                    source_input_rows,
                ) {
                    let take_idx = UInt32Array::from_iter_values(0..input_rows as u32);
                    compact_carried_rows(&batch, &take_idx)?
                } else {
                    batch
                }
            } else {
                batch
            };
            let attached = self.attach_columns(batch, read_data)?;
            // Only compact ByteView buffers after `attach_columns` when
            // `filter_record_batch` actually dropped rows AND the surviving
            // carried slice is sparse relative to the parent backing buffer
            // (using pre-filter `input_rows` as the extrapolation denominator
            // so 1 survivor out of 128 distinct 32 KiB views is not
            // extrapolated back to 4 MiB, while preserving zero-copy sharing
            // on collectively live batches).
            let attached = if needs_sparse_check
                && attached.batch().num_rows() > 0
                && attached.batch().num_rows() < input_rows
                && self
                    .carried_schema
                    .fields()
                    .iter()
                    .any(|f| data_type_contains_non_dict_byte_view(f.data_type()))
            {
                let attached_carried = attached
                    .batch()
                    .project_by_schema(self.carried_schema.as_ref())?;
                let surviving_rows: Vec<usize> = (0..attached_carried.num_rows()).collect();
                if should_compact_sparse_carried(
                    &attached_carried,
                    &surviving_rows,
                    input_rows,
                    source_input_rows,
                ) {
                    drop(attached_carried);
                    let (b, reservations) = attached.into_parts();
                    let schema = b.schema();
                    let cols = b
                        .columns()
                        .iter()
                        .zip(schema.fields().iter())
                        .map(|(col, field)| {
                            if data_type_contains_non_dict_byte_view(field.data_type()) {
                                compact_byte_views_if_smaller(col)
                            } else {
                                col.clone()
                            }
                        })
                        .collect();
                    let compacted = RecordBatch::try_new_with_options(
                        schema,
                        cols,
                        &RecordBatchOptions::new().with_row_count(Some(b.num_rows())),
                    )?;
                    reservations.into_iter().fold(
                        MaterializedBlobBatch::unreserved(compacted),
                        MaterializedBlobBatch::with_reservation,
                    )
                } else {
                    attached
                }
            } else {
                attached
            };
            let this = self;
            return Ok(futures::stream::once(async move {
                let materialized = this.materialize_attached_batch(attached).await?;
                Ok::<_, DataFusionError>(split_materialized_batch_stream(
                    materialized,
                    batch_size_bytes,
                    source_input_rows,
                    false,
                ))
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
        let needs_filter = keys.null_count() > 0
            || keys
                .values()
                .iter()
                .any(|key| !key_to_index.contains_key(key));

        // When carried columns are oversized and null/stale rows are present,
        // decide once at the batch survival boundary whether to compact sparse
        // survivors (reclaiming > 75% dead parent memory) or slice maximal
        // contiguous live runs zero-copy (avoiding 2x OOM duplication on
        // predominantly live wide carried batches).
        let (batch, live_runs, all_indices) =
            if needs_filter && (wide_carried || needs_sparse_check) {
                let mut runs: Vec<Range<usize>> = Vec::new();
                let mut indices: Vec<u32> = Vec::new();
                let mut live_rows: Vec<usize> = Vec::new();
                let mut run_start: Option<usize> = None;
                for (row_idx, key_opt) in keys.iter().enumerate() {
                    if let Some(read_idx) = key_opt.and_then(|k| key_to_index.get(&k).copied()) {
                        if run_start.is_none() {
                            run_start = Some(row_idx);
                        }
                        live_rows.push(row_idx);
                        indices.push(read_idx);
                    } else if let Some(start) = run_start.take() {
                        runs.push(start..row_idx);
                    }
                }
                if let Some(start) = run_start {
                    runs.push(start..batch.num_rows());
                }
                let carried_preview = batch.project_by_schema(&self.carried_schema)?;
                if should_compact_sparse_carried(
                    &carried_preview,
                    &live_rows,
                    batch.num_rows(),
                    source_input_rows,
                ) {
                    drop(carried_preview);
                    let take_idx =
                        UInt32Array::from_iter_values(live_rows.iter().map(|&row| row as u32));
                    let compacted = compact_carried_rows(&batch, &take_idx)?;
                    let n = compacted.num_rows();
                    (compacted, vec![0..n], indices)
                } else {
                    drop(carried_preview);
                    (batch, runs, indices)
                }
            } else if needs_filter {
                let matched: BooleanArray = keys
                    .iter()
                    .map(|key| key.map(|key| key_to_index.contains_key(&key)))
                    .collect();
                let filtered_keys = arrow::compute::filter(keys, &matched)?
                    .as_primitive::<UInt64Type>()
                    .clone();
                let filtered_batch = arrow::compute::filter_record_batch(&batch, &matched)?;
                let indices: Vec<u32> = filtered_keys
                    .values()
                    .iter()
                    .map(|key| key_to_index[key])
                    .collect();
                let n = filtered_batch.num_rows();
                let runs = if n > 0 { vec![0..n] } else { Vec::new() };
                (filtered_batch, runs, indices)
            } else {
                let indices: Vec<u32> = keys.values().iter().map(|key| key_to_index[key]).collect();
                let n = batch.num_rows();
                let runs = if n > 0 { vec![0..n] } else { Vec::new() };
                (batch, runs, indices)
            };
        if all_indices.is_empty() {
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
        let mut idx_cursor = 0usize;
        for run in live_runs {
            let run_len = run.len();
            let mut run_offset = 0usize;
            while run_offset < run_len {
                let idx_start = idx_cursor + run_offset;
                let mut idx_end = idx_start;
                let idx_limit = idx_cursor + run_len;
                let mut sum_flat_bytes = 0u64;
                for acc in &mut list_buf_acc {
                    acc.fill(0);
                }
                let mut chunk_est = base_bytes;
                while idx_end < idx_limit {
                    let u = all_indices[idx_end] as usize;
                    let row_flat_bytes = unique_flat_row_bytes[u];
                    let next_len = (idx_end - idx_start + 1) as u64;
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
                        list_bytes = list_bytes
                            .saturating_add(col.chunk_capacity_bytes(next_len, &scratch_buf));
                    }
                    let next_total = base_bytes
                        .saturating_add(sum_flat_bytes)
                        .saturating_add(row_flat_bytes)
                        .saturating_add(null_bytes)
                        .saturating_add(list_bytes);
                    if idx_end > idx_start && next_total > unit_bytes {
                        break;
                    }
                    sum_flat_bytes = sum_flat_bytes.saturating_add(row_flat_bytes);
                    for (col, acc) in list_cols.iter().zip(list_buf_acc.iter_mut()) {
                        for (b, prev) in col.buffers.iter().zip(acc.iter_mut()) {
                            *prev = prev.saturating_add(b.row_amount[u]);
                        }
                    }
                    chunk_est = next_total;
                    idx_end += 1;
                }
                let chunk_len = idx_end - idx_start;
                let input_range = (run.start + run_offset)..(run.start + run_offset + chunk_len);
                chunks.push_back((input_range, idx_start..idx_end, chunk_est));
                run_offset += chunk_len;
            }
            idx_cursor += run_len;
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
            source_input_rows,
            pending_splits: None,
        };
        Ok(futures::stream::try_unfold(state, |mut st| async move {
            loop {
                if let Some(split_stream) = st.pending_splits.as_mut() {
                    match split_stream.try_next().await? {
                        Some(next_batch) => {
                            return Ok::<_, DataFusionError>(Some((next_batch, st)));
                        }
                        None => st.pending_splits = None,
                    }
                }
                let Some((input_range, idx_range, est_alloc_bytes)) = st.chunks.pop_front() else {
                    return Ok(None);
                };
                let is_last = st.chunks.is_empty();
                let chunk_indices = UInt32Array::from_iter_values(
                    st.all_indices[idx_range.clone()].iter().copied(),
                );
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
                    .slice(input_range.start, input_range.len());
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
                let materialized = st.row_stream.materialize_attached_batch(attached).await?;
                st.pending_splits = Some(split_materialized_batch_stream(
                    materialized,
                    st.batch_size_bytes,
                    st.source_input_rows,
                    false,
                ));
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
        let mut positions: HashMap<u64, u32> = keys
            .iter()
            .enumerate()
            .filter_map(|(i, key)| key.map(|key| (key, i as u32)))
            .collect();
        if prepared.max_multiplicity > 1 || positions.len() != keys.len() - keys.null_count() {
            return self
                .execute_prepared_batch(prepared, unit_admission, decode_parallelism)
                .await;
        }
        let mut carried = prepared
            .batch
            .project_by_schema(self.carried_schema.as_ref())?;
        let budget = self
            .source
            .read_options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes);
        let max_coalesce = self.scan_budget.as_ref().map(max_row_stream_coalesce_bytes);
        let sparse_limit = sparse_carried_check_limit(self.scan_budget.as_ref(), budget);
        let mut wide_carried = carried.num_columns() > 0
            && max_coalesce.is_some_and(|limit| carried.get_array_memory_size() > limit);
        let mut needs_sparse_check =
            carried.num_columns() > 0 && carried.get_array_memory_size() > sparse_limit;
        let source_input_rows = prepared.source_input_rows;
        let physical_address_keys =
            self.source.key_column == ROW_ADDR || !self.dataset.manifest.uses_stable_row_ids();
        if needs_sparse_check && physical_address_keys {
            let frag_lookup: HashMap<u32, &OpenedFragmentRead> = prepared
                .fragments
                .iter()
                .map(|frag| (frag.fragment_id(), frag.as_ref()))
                .collect();
            let mut live_positions = Vec::new();
            let mut live_keys = Vec::new();
            for (pos, key_opt) in keys.iter().enumerate() {
                if let Some(key) = key_opt {
                    let addr = lance_core::utils::address::RowAddress::from(key);
                    if frag_lookup
                        .get(&addr.fragment_id())
                        .is_some_and(|frag| frag.contains_planned_row(u64::from(addr.row_offset())))
                    {
                        live_positions.push(pos);
                        live_keys.push(key);
                    }
                }
            }
            if should_compact_sparse_carried(
                &carried,
                &live_positions,
                carried.num_rows(),
                source_input_rows,
            ) {
                let take_idx =
                    UInt32Array::from_iter_values(live_positions.iter().map(|&pos| pos as u32));
                carried = compact_carried_rows(&carried, &take_idx)?;
                positions = live_keys
                    .into_iter()
                    .enumerate()
                    .map(|(new_pos, key)| (key, new_pos as u32))
                    .collect();
                wide_carried = carried.num_columns() > 0
                    && max_coalesce.is_some_and(|limit| carried.get_array_memory_size() > limit);
                needs_sparse_check =
                    carried.num_columns() > 0 && carried.get_array_memory_size() > sparse_limit;
            }
        }
        let prepared_rows = prepared.rows;
        drop(prepared.batch);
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
                let result: DataFusionResult<
                    BoxStream<'static, DataFusionResult<MaterializedBlobBatch>>,
                > = (|| {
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
                    // Under stable row IDs, exact surviving positions are only
                    // known once decoded; check whether the batch's extrapolated
                    // surviving rows are sparse before deciding between zero-copy
                    // runs and compacting this part's carried slice (including
                    // when `take_pending` sliced the parent down to 1 live row
                    // or when `batch_size_bytes` is tighter than `max_coalesce`).
                    let stable_sparse_survivor =
                        needs_sparse_check && !physical_address_keys && !indices.is_empty() && {
                            let part_rows: Vec<usize> =
                                indices.iter().map(|&idx| idx as usize).collect();
                            let part_bytes =
                                surviving_rows_materialized_bytes(&carried, &part_rows);
                            let est_sub_batch_surviving =
                                part_bytes.saturating_mul(prepared_rows as usize) / indices.len();
                            let parent_rows = source_input_rows.max(carried.num_rows());
                            let extrapolated = est_sub_batch_surviving.saturating_mul(parent_rows)
                                / carried.num_rows().max(1);
                            extrapolated.saturating_mul(4)
                                < row_proportional_batch_memory_size(&carried)
                        };
                    if wide_carried && !stable_sparse_survivor {
                        // Oversized carried input: never call `take_record_batch`
                        // on `carried` (which duplicates Binary/List/Map/Struct
                        // payloads). Lazily stream maximal contiguous ascending
                        // runs via zero-copy `RecordBatch::slice`, preserving
                        // payload alignment and reservation lifetime.
                        let runs = contiguous_ascending_runs(&indices);
                        let multi_run = runs.len() > 1;
                        let (_raw_batch, reservations) = part.into_parts();
                        let state = UnorderedWideCarriedState {
                            carried: Some(carried.clone()),
                            payload: Some(payload),
                            output_schema: self.output_schema.clone(),
                            indices,
                            runs,
                            multi_run,
                            reservations,
                            budget,
                            source_input_rows,
                            pending_splits: None,
                        };
                        return Ok(futures::stream::try_unfold(state, |mut st| async move {
                            loop {
                                if let Some(split_stream) = st.pending_splits.as_mut() {
                                    match split_stream.try_next().await? {
                                        Some(next_batch) => {
                                            return Ok::<_, DataFusionError>(Some((
                                                next_batch, st,
                                            )));
                                        }
                                        None => st.pending_splits = None,
                                    }
                                }
                                let Some(pos_range) = st.runs.pop_front() else {
                                    return Ok(None);
                                };
                                let is_last = st.runs.is_empty();
                                let len = pos_range.len();
                                let input_start = st.indices[pos_range.start] as usize;
                                let carried_slice = st
                                    .carried
                                    .as_ref()
                                    .expect("wide carried state holds carried until final run")
                                    .slice(input_start, len);
                                let payload_slice = st
                                    .payload
                                    .as_ref()
                                    .expect("wide carried state holds payload until final run")
                                    .slice(pos_range.start, len);
                                let merged = carried_slice
                                    .merge_with_schema(&payload_slice, st.output_schema.as_ref())?;
                                let output = st.reservations.iter().cloned().fold(
                                    MaterializedBlobBatch::unreserved(merged),
                                    MaterializedBlobBatch::with_reservation,
                                );
                                if is_last {
                                    st.carried = None;
                                    st.payload = None;
                                    st.reservations.clear();
                                }
                                st.pending_splits = Some(split_materialized_batch_stream(
                                    output,
                                    st.budget,
                                    st.source_input_rows,
                                    st.multi_run && len == 1,
                                ));
                            }
                        })
                        .boxed());
                    }
                    let merged = if carried.num_columns() == 0 {
                        RecordBatch::try_new_with_options(
                            self.output_schema.clone(),
                            payload.columns().to_vec(),
                            &RecordBatchOptions::new().with_row_count(Some(payload.num_rows())),
                        )?
                    } else if stable_sparse_survivor {
                        let carried = compact_carried_rows(&carried, &UInt32Array::from(indices))?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    } else {
                        let carried = arrow_select::take::take_record_batch(
                            &carried,
                            &UInt32Array::from(indices),
                        )?;
                        carried.merge_with_schema(&payload, self.output_schema.as_ref())?
                    };
                    let output = part.with_batch(merged);
                    Ok(split_materialized_batch_stream(
                        output,
                        budget,
                        source_input_rows,
                        false,
                    ))
                })();
                future::ready(result)
            })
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
        let read = self.planned_read(plan, options, batch_index).await?;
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
                                SpawnedTask::spawn(lance_core::cache::with_current_admission(
                                    capture_compute_concurrency(
                                        this.execute_prepared_batch(
                                            prepared,
                                            unit_admission,
                                            decode_parallelism,
                                        )
                                        .in_current_span(),
                                    ),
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
                                SpawnedTask::spawn(lance_core::cache::with_current_admission(
                                    capture_compute_concurrency(
                                        this.execute_batch(
                                            batch,
                                            batch_index as u32,
                                            admission,
                                            decode_parallelism,
                                        )
                                        .in_current_span(),
                                    ),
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
