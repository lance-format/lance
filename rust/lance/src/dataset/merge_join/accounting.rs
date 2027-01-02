// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Materialized byte and Arrow selection-workspace accounting for bounded-memory merge.

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, Schema as ArrowSchema};
use lance_core::{Error, Result};

/// Computes the sequential two-phase peak memory for a Legacy V1 row group:
/// - Phase 1 (`interleave` over live rows only): live output + live interleave workspace.
/// - Phase 2 (`add_blanks` via `BlankPlan::Take` over live + deleted rows, one column at a time):
///   the live input batch (`sum_live_output`) remains alive alongside the restored output
///   (`sum_live_output + deleted * row0_output`), max single-column `take` workspace, and
///   top-level `take_indices` (skipped entirely when `deleted_in_group == 0` since `add_blanks`
///   returns immediately).
pub(in crate::dataset) fn legacy_v1_peak_bytes(
    sum_live_output: usize,
    sum_live_interleave_ws: usize,
    row0_output: usize,
    sum_col_take_ws: &[usize],
    row0_col_take_ws: &[usize],
    live_rows: usize,
    deleted_in_group: u32,
) -> usize {
    let phase1_interleave = sum_live_output.saturating_add(sum_live_interleave_ws);
    if deleted_in_group == 0 {
        return phase1_interleave;
    }
    let deleted = deleted_in_group as usize;
    let total_rows = live_rows.saturating_add(deleted);
    let max_col_take_ws = sum_col_take_ws
        .iter()
        .zip(row0_col_take_ws)
        .map(|(&live_ws, &r0_ws)| live_ws.saturating_add(deleted.saturating_mul(r0_ws)))
        .max()
        .unwrap_or(0);
    // `add_blanks_with_plans` retains the live input batch (`sum_live_output`) while `take`
    // materializes the restored output batch (`sum_live_output + deleted * row0_output`).
    let phase2_restored_take = sum_live_output
        .saturating_mul(2)
        .saturating_add(deleted.saturating_mul(row0_output))
        .saturating_add(max_col_take_ws)
        .saturating_add(total_rows.saturating_mul(std::mem::size_of::<u32>()));
    phase1_interleave.max(phase2_restored_take)
}

pub(in crate::dataset) fn schema_null_physical_row_bytes(schema: &ArrowSchema) -> usize {
    schema.fields().iter().fold(0usize, |acc, field| {
        acc.saturating_add(null_physical_row_bytes(field.data_type()))
    })
}

pub(in crate::dataset) fn check_legacy_v1_hash_budget(
    batches: &[RecordBatch],
    indices: &[(usize, usize)],
    deleted_in_group: u32,
    pool_size: usize,
    out_schema: &ArrowSchema,
) -> Result<()> {
    let null_index = batches.len();
    let null_output = schema_null_physical_row_bytes(out_schema);
    let null_col_interleave_ws: Vec<usize> = out_schema
        .fields()
        .iter()
        .map(|f| null_interleave_workspace_bytes(f.data_type()))
        .collect();
    let null_col_take_ws: Vec<usize> = out_schema
        .fields()
        .iter()
        .map(|f| null_take_workspace_bytes(f.data_type()))
        .collect();
    let num_cols = out_schema.fields().len();
    let mut sum_live_output = 0usize;
    let mut sum_live_interleave_ws = 0usize;
    let mut row0_output = 0usize;
    let mut sum_col_take_ws = vec![0usize; num_cols];
    let mut row0_col_take_ws = vec![0usize; num_cols];
    let mut sum_32bit_col_bytes = vec![0u64; num_cols];
    let mut row0_32bit_col_bytes = vec![0u64; num_cols];

    for (idx_pos, &(batch_i, row_i)) in indices.iter().enumerate() {
        let mut row_output = 0usize;
        let mut row_interleave_ws = std::mem::size_of::<(usize, usize)>();
        if batch_i < null_index {
            let batch = &batches[batch_i];
            for (col_idx, col) in batch.columns().iter().enumerate() {
                let col_ref = col.as_ref();
                row_output = row_output.saturating_add(array_range_bytes(col_ref, row_i, 1));
                let col_il_ws = interleave_selection_workspace_bytes(col_ref, row_i, 1)
                    .max(null_col_interleave_ws[col_idx]);
                row_interleave_ws = row_interleave_ws.saturating_add(col_il_ws);
                let col_tk_ws = take_selection_workspace_bytes(col_ref, row_i, 1)
                    .max(null_col_take_ws[col_idx]);
                sum_col_take_ws[col_idx] = sum_col_take_ws[col_idx].saturating_add(col_tk_ws);
                if idx_pos == 0 {
                    row0_col_take_ws[col_idx] = col_tk_ws;
                }
                let off_bytes = col_32bit_offset_row_bytes(col_ref, row_i);
                sum_32bit_col_bytes[col_idx] =
                    sum_32bit_col_bytes[col_idx].saturating_add(off_bytes);
                if idx_pos == 0 {
                    row0_32bit_col_bytes[col_idx] = off_bytes;
                }
            }
            row_output = row_output.max(null_output);
        } else {
            row_output = null_output;
            for (col_idx, &ws) in null_col_interleave_ws.iter().enumerate() {
                row_interleave_ws = row_interleave_ws.saturating_add(ws);
                let tk_ws = null_col_take_ws[col_idx];
                sum_col_take_ws[col_idx] = sum_col_take_ws[col_idx].saturating_add(tk_ws);
                if idx_pos == 0 {
                    row0_col_take_ws[col_idx] = tk_ws;
                }
            }
        }
        if idx_pos == 0 {
            row0_output = row_output;
        }
        sum_live_output = sum_live_output.saturating_add(row_output);
        sum_live_interleave_ws = sum_live_interleave_ws.saturating_add(row_interleave_ws);
    }

    let total_peak = legacy_v1_peak_bytes(
        sum_live_output,
        sum_live_interleave_ws,
        row0_output,
        &sum_col_take_ws,
        &row0_col_take_ws,
        indices.len(),
        deleted_in_group,
    );
    check_legacy_v1_restored_budget(
        total_peak,
        &sum_32bit_col_bytes,
        &row0_32bit_col_bytes,
        deleted_in_group,
        pool_size,
        out_schema,
    )
}

pub(in crate::dataset) fn check_legacy_v1_restored_budget(
    total_restored: usize,
    sum_32bit_col_bytes: &[u64],
    row0_32bit_col_bytes: &[u64],
    deleted_in_group: u32,
    pool_size: usize,
    schema: &ArrowSchema,
) -> Result<()> {
    if total_restored > pool_size {
        return Err(Error::not_supported(format!(
            "Legacy V1 merge row group requires {total_restored} bytes after restoring \
             {deleted_in_group} deleted rows, exceeding the merge memory budget of {pool_size} \
             bytes. Upgrade to Lance V2 format or increase LANCE_MEM_POOL_SIZE."
        )));
    }
    for (col_idx, field) in schema.fields().iter().enumerate() {
        let total_col = sum_32bit_col_bytes[col_idx].saturating_add(
            (deleted_in_group as u64).saturating_mul(row0_32bit_col_bytes[col_idx]),
        );
        if total_col > i32::MAX as u64 {
            return Err(Error::not_supported(format!(
                "Legacy V1 merge row group column '{}' requires {total_col} bytes after restoring \
                 {deleted_in_group} deleted rows, exceeding the 32-bit Arrow offset limit ({}). \
                 Upgrade to Lance V2 format.",
                field.name(),
                i32::MAX
            )));
        }
    }
    Ok(())
}

pub(in crate::dataset) fn schema_null_output_row_bytes(schema: &ArrowSchema) -> usize {
    schema
        .fields()
        .iter()
        .fold(std::mem::size_of::<(usize, usize)>(), |acc, field| {
            acc.saturating_add(null_output_row_bytes(field.data_type()))
        })
}

/// Physical byte allocation and peak temporary Arrow selection workspace (or sequential
/// file-encoder rep/def serialization workspace) incurred for a single NULL output row of
/// `data_type`.
pub(super) fn null_output_row_bytes(data_type: &DataType) -> usize {
    null_physical_row_bytes(data_type).saturating_add(
        null_interleave_workspace_bytes(data_type)
            .max(null_take_workspace_bytes(data_type))
            .max(null_encoder_repdef_workspace_bytes(data_type)),
    )
}

fn is_narrow_nullable_leaf(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null | DataType::Boolean | DataType::Int8 | DataType::UInt8 => true,
        DataType::FixedSizeBinary(width) => *width <= 1,
        DataType::Dictionary(key_type, _) => {
            matches!(key_type.as_ref(), DataType::Int8 | DataType::UInt8)
        }
        DataType::FixedSizeList(field, size) => {
            let stride = (*size).max(0) as usize;
            match field.data_type() {
                DataType::Boolean => stride < 16,
                dt => dt
                    .primitive_width()
                    .is_some_and(|w| stride.saturating_mul(w) < std::mem::size_of::<u16>()),
            }
        }
        _ => false,
    }
}

fn null_encoder_repdef_workspace_bytes(data_type: &DataType) -> usize {
    null_encoder_repdef_workspace_bytes_inner(data_type, 0, false)
}

fn null_encoder_repdef_workspace_bytes_inner(
    data_type: &DataType,
    specials: usize,
    has_enclosing_rep: bool,
) -> usize {
    match data_type {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::Map(field, _) => {
            let child_specials = if specials == 0 { 1 } else { specials };
            std::mem::size_of::<i64>().saturating_add(null_encoder_repdef_workspace_bytes_inner(
                field.data_type(),
                child_specials,
                true,
            ))
        }
        DataType::Struct(fields) => fields.iter().fold(0usize, |acc, field| {
            acc.saturating_add(null_encoder_repdef_workspace_bytes_inner(
                field.data_type(),
                specials,
                has_enclosing_rep,
            ))
        }),
        DataType::FixedSizeList(field, size)
            if matches!(field.data_type(), DataType::Struct(_)) =>
        {
            let stride = (*size).max(0) as usize;
            let child_specials = specials.max(1).saturating_mul(stride);
            null_encoder_repdef_workspace_bytes_inner(
                field.data_type(),
                child_specials,
                has_enclosing_rep,
            )
            .max(child_specials.saturating_mul(6))
        }
        _ => {
            if has_enclosing_rep {
                specials.max(1).saturating_mul(14)
            } else if specials > 0 {
                specials.saturating_mul(6)
            } else if is_narrow_nullable_leaf(data_type) {
                std::mem::size_of::<u16>()
            } else {
                0
            }
        }
    }
}

/// Physical byte allocation incurred for a single NULL output row of `data_type` (excluding
/// temporary Arrow selection workspace). Fixed-size composite types such as `FixedSizeList` and
/// `FixedSizeBinary` allocate full child/value slots even for NULL rows.
fn null_physical_row_bytes(data_type: &DataType) -> usize {
    match data_type {
        DataType::Null => 0,
        DataType::Boolean => 1,
        dt if dt.primitive_width().is_some() => dt.primitive_width().unwrap_or(1),
        DataType::FixedSizeBinary(width) => ((*width).max(0) as usize).max(1),
        DataType::FixedSizeList(field, size) => ((*size).max(0) as usize)
            .saturating_mul(null_physical_row_bytes(field.data_type()))
            .saturating_add(1),
        DataType::Struct(fields) => fields.iter().fold(1usize, |acc, field| {
            acc.saturating_add(null_physical_row_bytes(field.data_type()))
        }),
        DataType::Utf8 | DataType::Binary | DataType::List(_) => std::mem::size_of::<i32>(),
        DataType::LargeUtf8 | DataType::LargeBinary | DataType::LargeList(_) => {
            std::mem::size_of::<i64>()
        }
        DataType::Utf8View | DataType::BinaryView => 16,
        DataType::ListView(_) | DataType::Map(_, _) => std::mem::size_of::<i32>() * 2,
        DataType::LargeListView(_) => std::mem::size_of::<i64>() * 2,
        DataType::Dictionary(key_type, _) => key_type.primitive_width().unwrap_or(4),
        DataType::RunEndEncoded(run_ends, values) => run_ends
            .data_type()
            .primitive_width()
            .unwrap_or(4)
            .saturating_add(null_physical_row_bytes(values.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .map(|(_, field)| null_physical_row_bytes(field.data_type()))
            .max()
            .unwrap_or(0)
            .saturating_add(1),
        _ => 16,
    }
}

pub(super) fn null_interleave_workspace_bytes(data_type: &DataType) -> usize {
    match data_type {
        DataType::FixedSizeList(field, size) => {
            let stride = (*size).max(0) as usize;
            let self_ws = if field.data_type().is_primitive() {
                0
            } else {
                stride.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            self_ws.saturating_add(
                stride.saturating_mul(null_interleave_workspace_bytes(field.data_type())),
            )
        }
        DataType::Struct(fields) => fields.iter().fold(0usize, |acc, field| {
            acc.saturating_add(null_interleave_workspace_bytes(field.data_type()))
        }),
        DataType::RunEndEncoded(_, _) => std::mem::size_of::<(usize, usize)>() * 2 + 8,
        _ => 0,
    }
}

pub(super) fn null_take_workspace_bytes(data_type: &DataType) -> usize {
    match data_type {
        DataType::FixedSizeList(field, size) => {
            let stride = (*size).max(0) as usize;
            stride
                .saturating_mul(std::mem::size_of::<u32>())
                .saturating_add(stride.saturating_mul(null_take_workspace_bytes(field.data_type())))
        }
        DataType::Struct(fields) => fields.iter().fold(0usize, |acc, field| {
            acc.saturating_add(null_take_workspace_bytes(field.data_type()))
        }),
        _ => 0,
    }
}

pub(super) fn hash_entry_bytes(
    batches: &[RecordBatch],
    batch_i: usize,
    row_i: usize,
    null_row_bytes: usize,
) -> usize {
    if batch_i >= batches.len() {
        return null_row_bytes;
    }
    full_batch_row_bytes(&batches[batch_i], row_i).max(null_row_bytes)
}

pub(in crate::dataset) fn full_batch_row_bytes(batch: &RecordBatch, row: usize) -> usize {
    batch
        .columns()
        .iter()
        .fold(std::mem::size_of::<(usize, usize)>(), |acc, col| {
            acc.saturating_add(array_range_peak_bytes(col.as_ref(), row, 1))
        })
}

/// Exact per-column output row bytes when merging `lhs` at `lhs_row` with an optional
/// matched `rhs` at `rhs_row`, respecting `skip_null` per column so wide columns on
/// opposite sides are summed rather than taking only `max(lhs_row, rhs_row)`.
pub(in crate::dataset) fn merged_output_row_bytes(
    lhs: &RecordBatch,
    lhs_col_indices: &[usize],
    lhs_row: usize,
    rhs: Option<(&RecordBatch, &[usize], usize)>,
    skip_null: bool,
) -> usize {
    lhs_col_indices.iter().enumerate().fold(
        std::mem::size_of::<(usize, usize)>(),
        |acc, (pos, &lhs_ci)| {
            let lhs_col = lhs.column(lhs_ci);
            let cell_bytes = if let Some((rhs_batch, rhs_col_indices, rhs_row)) = rhs {
                let rhs_col = rhs_batch.column(rhs_col_indices[pos]);
                if skip_null && rhs_col.is_null(rhs_row) {
                    array_range_peak_bytes(lhs_col.as_ref(), lhs_row, 1)
                } else {
                    array_range_peak_bytes(rhs_col.as_ref(), rhs_row, 1)
                }
            } else {
                array_range_peak_bytes(lhs_col.as_ref(), lhs_row, 1)
            };
            acc.saturating_add(cell_bytes)
        },
    )
}

pub(in crate::dataset) fn batch_row_bytes(
    batch: &RecordBatch,
    indices: &[usize],
    row: usize,
) -> usize {
    indices
        .iter()
        .fold(std::mem::size_of::<(usize, usize)>(), |acc, &col_idx| {
            acc.saturating_add(array_range_peak_bytes(
                batch.column(col_idx).as_ref(),
                row,
                1,
            ))
        })
}

/// Peak materialized bytes plus temporary Arrow `interleave`/`take` child-index workspace (or
/// sequential file-encoder rep/def serialization workspace) for selecting `len` rows starting
/// at `start` from `array`.
pub(super) fn array_range_peak_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    array_range_bytes(array, start, len).saturating_add(
        selection_workspace_bytes(array, start, len)
            .max(encoder_repdef_workspace_bytes(array, start, len)),
    )
}

/// Estimated peak temporary workspace allocated by `lance-encoding`'s `RepDefBuilder`
/// serialization when encoding `len` rows starting at `start` from `array` into a single page.
///
/// Nested `List`/`LargeList`/`ListView`/`LargeListView`/`Map` columns expand `u16` repetition and
/// definition buffers per child leaf item (`rep_levels` + `spare_rep` + `Arc<[u16]>` + encoded
/// buffer + optional `def_levels` + `spare_def` + `Arc<[u16]>`, up to ~14 B per leaf item), which
/// can dominate compact primitive/boolean payloads (such as `List<Boolean>` or `List<Int8>`).
pub(super) fn encoder_repdef_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    encoder_repdef_workspace_bytes_inner(array, start, len, 0, false)
}

fn encoder_repdef_workspace_bytes_inner(
    array: &dyn Array,
    start: usize,
    len: usize,
    specials: usize,
    has_enclosing_rep: bool,
) -> usize {
    let len = if start >= array.len() {
        0
    } else {
        len.min(array.len() - start)
    };
    if len == 0 && specials == 0 {
        return 0;
    }
    let end = start + len;
    match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| list.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(encoder_repdef_workspace_bytes_inner(
                    list.values().as_ref(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                ))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| list.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(encoder_repdef_workspace_bytes_inner(
                    list.values().as_ref(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                ))
        }
        DataType::ListView(_) => {
            let list = array.as_list_view::<i32>();
            let offsets = list.offsets();
            let sizes = list.sizes();
            let values = list.values().as_ref();
            let mut total = len.saturating_mul(std::mem::size_of::<i64>());
            let mut own_specials = 0usize;
            for idx in start..end {
                if list.is_null(idx) || sizes[idx] <= 0 {
                    own_specials += 1;
                } else {
                    let child_start = offsets[idx].max(0) as usize;
                    let child_len = sizes[idx] as usize;
                    total = total.saturating_add(encoder_repdef_workspace_bytes_inner(
                        values,
                        child_start,
                        child_len,
                        0,
                        true,
                    ));
                }
            }
            let carried = specials.saturating_add(own_specials);
            if carried > 0 {
                total = total.saturating_add(encoder_repdef_workspace_bytes_inner(
                    values, 0, 0, carried, true,
                ));
            }
            total
        }
        DataType::LargeListView(_) => {
            let list = array.as_list_view::<i64>();
            let offsets = list.offsets();
            let sizes = list.sizes();
            let values = list.values().as_ref();
            let mut total = len.saturating_mul(std::mem::size_of::<i64>());
            let mut own_specials = 0usize;
            for idx in start..end {
                if list.is_null(idx) || sizes[idx] <= 0 {
                    own_specials += 1;
                } else {
                    let child_start = offsets[idx].max(0) as usize;
                    let child_len = sizes[idx] as usize;
                    total = total.saturating_add(encoder_repdef_workspace_bytes_inner(
                        values,
                        child_start,
                        child_len,
                        0,
                        true,
                    ));
                }
            }
            let carried = specials.saturating_add(own_specials);
            if carried > 0 {
                total = total.saturating_add(encoder_repdef_workspace_bytes_inner(
                    values, 0, 0, carried, true,
                ));
            }
            total
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let (child_start, child_len, own_specials) = if len == 0 {
                (0, 0, 0)
            } else {
                let cs = offsets[start].max(0) as usize;
                let cl = (offsets[end] - offsets[start]).max(0) as usize;
                let sp = (start..end)
                    .filter(|&i| map.is_null(i) || offsets[i] == offsets[i + 1])
                    .count();
                (cs, cl, sp)
            };
            len.saturating_mul(std::mem::size_of::<i64>())
                .saturating_add(encoder_repdef_workspace_bytes_inner(
                    map.entries(),
                    child_start,
                    child_len,
                    specials.saturating_add(own_specials),
                    true,
                ))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(encoder_repdef_workspace_bytes_inner(
                    child.as_ref(),
                    start,
                    len,
                    specials,
                    has_enclosing_rep,
                ))
            })
        }
        DataType::FixedSizeList(field, size)
            if matches!(field.data_type(), DataType::Struct(_)) =>
        {
            // `FixedSizeListStructuralEncoder` expands structural `Fsl` rep/def layers over
            // struct children and multiplies enclosing null/empty-list markers by `dimension`.
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_len = len.saturating_mul(stride);
            let child_specials = specials.saturating_mul(stride);
            encoder_repdef_workspace_bytes_inner(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                child_len,
                child_specials,
                has_enclosing_rep,
            )
            .max(child_len.saturating_add(child_specials).saturating_mul(6))
        }
        _ => {
            let total_len = len.saturating_add(specials);
            if has_enclosing_rep {
                // `RepDefBuilder` serializes up to 14 B/item (8 B rep + 6 B def) per leaf item.
                total_len.saturating_mul(14)
            } else if specials > 0 {
                total_len.saturating_mul(6)
            } else if is_narrow_nullable_leaf(array.data_type()) {
                // Pure-validity `try_serialize_pure_validity` allocates 2 B/item for `Arc<[u16]>`
                // whenever any row in the output chunk (including another source batch or an
                // unmatched LHS key) is null.
                total_len.saturating_mul(std::mem::size_of::<u16>())
            } else {
                0
            }
        }
    }
}

/// Peak temporary child-index selection workspace allocated by Arrow's `interleave` or `take`
/// kernels when selecting `len` rows starting at `start` from `array`.
pub(super) fn selection_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    interleave_selection_workspace_bytes(array, start, len)
        .max(take_selection_workspace_bytes(array, start, len))
}

/// Peak temporary child-index selection workspace allocated by `arrow_select::interleave`
/// when selecting `len` rows starting at `start` from `array`.
///
/// Arrow's `interleave` expands non-primitive `List`/`LargeList`/`FixedSizeList` and all `Map`
/// child elements into `Vec<(usize, usize)>` (16 B/element on 64-bit). For packed child types
/// like `List<Boolean>` (1 bit/element output), this workspace exceeds output bytes by 128x.
pub fn interleave_selection_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::FixedSizeList(field, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_start = start.saturating_mul(stride);
            let child_len = len.saturating_mul(stride);
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                fsl.values().as_ref(),
                child_start,
                child_len,
            ))
        }
        DataType::List(field) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                list.values().as_ref(),
                child_start,
                child_len,
            ))
        }
        DataType::LargeList(field) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_indices = if field.data_type().is_primitive() {
                0
            } else {
                child_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
            };
            child_indices.saturating_add(interleave_selection_workspace_bytes(
                list.values().as_ref(),
                child_start,
                child_len,
            ))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            child_len
                .saturating_mul(std::mem::size_of::<(usize, usize)>())
                .saturating_add(interleave_selection_workspace_bytes(
                    map.entries(),
                    child_start,
                    child_len,
                ))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(interleave_selection_workspace_bytes(
                    child.as_ref(),
                    start,
                    len,
                ))
            })
        }
        DataType::RunEndEncoded(_, _) => {
            len.saturating_mul(std::mem::size_of::<(usize, usize)>() * 2 + 8)
        }
        _ => 0,
    }
}

/// Peak temporary child-index selection workspace allocated by `arrow_select::take::take`
/// (used by deleted-row restoration and sort batch materialization) when selecting `len` rows
/// starting at `start` from `array`.
pub(super) fn take_selection_workspace_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    match array.data_type() {
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            let child_len = len.saturating_mul(stride);
            child_len
                .saturating_mul(std::mem::size_of::<u32>())
                .saturating_add(take_selection_workspace_bytes(
                    fsl.values().as_ref(),
                    start.saturating_mul(stride),
                    child_len,
                ))
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            // `arrow_select::take::take_bytes` allocates a temporary `Vec<(usize, usize)>`
            // (16 B per valid output row) of source byte ranges whenever any output row is null.
            let valid_len = if array.null_count() == 0 {
                len
            } else {
                (start..start + len)
                    .filter(|&row| array.is_valid(row))
                    .count()
            };
            valid_len.saturating_mul(std::mem::size_of::<(usize, usize)>())
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(0usize, |acc, child| {
                acc.saturating_add(take_selection_workspace_bytes(child.as_ref(), start, len))
            })
        }
        _ => 0,
    }
}

/// Returns the byte/child-element contribution of `row` to any 32-bit offset buffer of `array`.
pub(super) fn col_32bit_offset_row_bytes(array: &dyn Array, row: usize) -> u64 {
    if row >= array.len() {
        return 0;
    }
    match array.data_type() {
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::List(_) => {
            let offsets = array.as_list::<i32>().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        DataType::Map(_, _) => {
            let offsets = array.as_map().value_offsets();
            (offsets[row + 1] - offsets[row]).max(0) as u64
        }
        _ => 0,
    }
}

pub(in crate::dataset) fn array_range_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::Null => 0,
        DataType::Boolean => len.div_ceil(8).max(1),
        dt if dt.primitive_width().is_some() => {
            len.saturating_mul(dt.primitive_width().unwrap_or(1))
        }
        DataType::FixedSizeBinary(width) => len.saturating_mul((*width).max(0) as usize).max(len),
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().value_offsets();
            let data_bytes = (offsets[end] - offsets[start]).max(0) as usize;
            data_bytes.saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Utf8View => {
            let views = array.as_string_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::BinaryView => {
            let views = array.as_binary_view();
            let mut total = len.saturating_mul(16);
            for idx in start..end {
                if views.is_valid(idx) {
                    let bytes = views.value(idx).len();
                    if bytes > 12 {
                        total = total.saturating_add(bytes);
                    }
                }
            }
            total
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            array_range_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                len.saturating_mul(stride),
            )
            .saturating_add(len.div_ceil(8))
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(list.values().as_ref(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i64>()))
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            array_range_bytes(map.entries(), child_start, child_len)
                .saturating_add(len.saturating_mul(std::mem::size_of::<i32>()))
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array
                .columns()
                .iter()
                .fold(len.div_ceil(8), |acc, child| {
                    acc.saturating_add(array_range_bytes(child.as_ref(), start, len))
                })
        }
        DataType::Dictionary(key_type, _) => {
            len.saturating_mul(key_type.primitive_width().unwrap_or(4))
        }
        _ => array.slice(start, len).get_array_memory_size(),
    }
}

/// Estimates the `arrow_row::RowConverter` encoded byte footprint of `array` across rows
/// `[start, start + len)` (accounting for dictionary/run-end expansion, per-boolean 2-byte
/// encoding, and `arrow_row`'s variable-length block framing for lists/maps/bytes) without
/// allocating encoded rows or value-sized caches.
pub(in crate::dataset) fn expanded_key_bytes(array: &dyn Array) -> usize {
    expanded_key_range_bytes(array, 0, array.len())
}

/// Exact `arrow_row::variable::non_null_padded_length(len)` for a single variable-length value.
#[inline]
fn arrow_row_variable_padded_len(len: usize) -> usize {
    if len <= 32 {
        1usize.saturating_add(len.div_ceil(8).saturating_mul(9))
    } else {
        4usize.saturating_add(len.div_ceil(32).saturating_mul(33))
    }
}

/// Strict upper bound on `sum_{i=1..elem_count} non_null_padded_length(L_i)` given
/// `payload_bytes = sum(L_i)`.
///
/// For any `L > 32`, `4 + ceil(L, 32) * 33 <= L + floor(L / 32) + 36`, and `floor` is
/// superadditive (`sum(L_i / 32) <= payload_bytes / 32`). For `elem_count == 1`, returns the
/// exact padded length.
#[inline]
fn variable_block_framed_bytes(payload_bytes: usize, elem_count: usize) -> usize {
    if elem_count == 0 {
        return 0;
    }
    if elem_count == 1 {
        return arrow_row_variable_padded_len(payload_bytes);
    }
    payload_bytes
        .saturating_add(payload_bytes / 32)
        .saturating_add(elem_count.saturating_mul(36))
}

/// Encoded `arrow_row` byte length for a single NULL value of `data_type` (used when pricing
/// null entries in `Dictionary` keys, where Arrow emits the value type's encoded null row).
fn encoded_null_key_bytes(data_type: &DataType) -> usize {
    match data_type {
        DataType::Null | DataType::Boolean => 2,
        dt if dt.primitive_width().is_some() => dt.primitive_width().unwrap_or(1).saturating_add(1),
        DataType::FixedSizeBinary(width) => ((*width).max(0) as usize).saturating_add(1),
        DataType::FixedSizeList(field, size) => 1usize.saturating_add(
            ((*size).max(0) as usize).saturating_mul(encoded_null_key_bytes(field.data_type())),
        ),
        DataType::Struct(fields) => fields.iter().fold(1usize, |acc, field| {
            acc.saturating_add(encoded_null_key_bytes(field.data_type()))
        }),
        DataType::Dictionary(_, value_type) => encoded_null_key_bytes(value_type),
        DataType::RunEndEncoded(_, value_field) => encoded_null_key_bytes(value_field.data_type()),
        _ => 1,
    }
}

pub(super) fn expanded_key_range_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    if len == 0 || start >= array.len() {
        return 0;
    }
    let len = len.min(array.len() - start);
    let end = start + len;
    match array.data_type() {
        DataType::Null | DataType::Boolean => len.saturating_mul(2),
        dt if dt.primitive_width().is_some() => {
            len.saturating_mul(dt.primitive_width().unwrap_or(1).saturating_add(1))
        }
        DataType::FixedSizeBinary(width) => {
            len.saturating_mul(((*width).max(0) as usize).saturating_add(1))
        }
        DataType::Utf8 => {
            let arr = array.as_string::<i32>();
            let offsets = arr.value_offsets();
            let mut total = 0usize;
            for idx in start..end {
                if arr.is_valid(idx) {
                    let elem_len = (offsets[idx + 1] - offsets[idx]).max(0) as usize;
                    total = total.saturating_add(arrow_row_variable_padded_len(elem_len));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::LargeUtf8 => {
            let arr = array.as_string::<i64>();
            let offsets = arr.value_offsets();
            let mut total = 0usize;
            for idx in start..end {
                if arr.is_valid(idx) {
                    let elem_len = (offsets[idx + 1] - offsets[idx]).max(0) as usize;
                    total = total.saturating_add(arrow_row_variable_padded_len(elem_len));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::Binary => {
            let arr = array.as_binary::<i32>();
            let offsets = arr.value_offsets();
            let mut total = 0usize;
            for idx in start..end {
                if arr.is_valid(idx) {
                    let elem_len = (offsets[idx + 1] - offsets[idx]).max(0) as usize;
                    total = total.saturating_add(arrow_row_variable_padded_len(elem_len));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::LargeBinary => {
            let arr = array.as_binary::<i64>();
            let offsets = arr.value_offsets();
            let mut total = 0usize;
            for idx in start..end {
                if arr.is_valid(idx) {
                    let elem_len = (offsets[idx + 1] - offsets[idx]).max(0) as usize;
                    total = total.saturating_add(arrow_row_variable_padded_len(elem_len));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::Utf8View => {
            let views = array.as_string_view();
            let mut total = 0usize;
            for idx in start..end {
                if views.is_valid(idx) {
                    total =
                        total.saturating_add(arrow_row_variable_padded_len(views.value(idx).len()));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::BinaryView => {
            let views = array.as_binary_view();
            let mut total = 0usize;
            for idx in start..end {
                if views.is_valid(idx) {
                    total =
                        total.saturating_add(arrow_row_variable_padded_len(views.value(idx).len()));
                } else {
                    total = total.saturating_add(1);
                }
            }
            total
        }
        DataType::Dictionary(key_type, value_type) => {
            let null_len = encoded_null_key_bytes(value_type);
            macro_rules! sum_dict_keys {
                ($kt:ty) => {{
                    let dict = array.as_dictionary::<$kt>();
                    let keys = dict.keys();
                    let values = dict.values().as_ref();
                    let num_values = values.len();
                    let mut total = 0usize;
                    for row in start..end {
                        if keys.is_valid(row) {
                            let val_idx = keys.value(row) as usize;
                            if val_idx < num_values {
                                total = total
                                    .saturating_add(expanded_key_range_bytes(values, val_idx, 1));
                            }
                        } else {
                            total = total.saturating_add(null_len);
                        }
                    }
                    total
                }};
            }
            match key_type.as_ref() {
                DataType::Int8 => sum_dict_keys!(Int8Type),
                DataType::Int16 => sum_dict_keys!(Int16Type),
                DataType::Int32 => sum_dict_keys!(Int32Type),
                DataType::Int64 => sum_dict_keys!(Int64Type),
                DataType::UInt8 => sum_dict_keys!(UInt8Type),
                DataType::UInt16 => sum_dict_keys!(UInt16Type),
                DataType::UInt32 => sum_dict_keys!(UInt32Type),
                DataType::UInt64 => sum_dict_keys!(UInt64Type),
                _ => array_range_bytes(array, start, len),
            }
        }
        DataType::RunEndEncoded(run_ends_field, _) => {
            macro_rules! sum_ree {
                ($rt:ty) => {{
                    let run_array = array.as_run::<$rt>();
                    let logical_offset = run_array.offset();
                    let adj_start = start.saturating_add(logical_offset);
                    let adj_end = end.saturating_add(logical_offset);
                    let run_ends = run_array.run_ends().values();
                    let values = run_array.values().as_ref();
                    let mut total = 0usize;
                    let mut prev_end = 0usize;
                    for (run_idx, &run_end) in run_ends.iter().enumerate() {
                        let run_end = run_end as usize;
                        let overlap_start = prev_end.max(adj_start);
                        let overlap_end = run_end.min(adj_end);
                        if overlap_end > overlap_start {
                            let run_len = overlap_end - overlap_start;
                            let val_bytes = expanded_key_range_bytes(values, run_idx, 1);
                            total = total.saturating_add(run_len.saturating_mul(val_bytes));
                        }
                        prev_end = run_end;
                        if prev_end >= adj_end {
                            break;
                        }
                    }
                    total
                }};
            }
            match run_ends_field.data_type() {
                DataType::Int16 => sum_ree!(Int16Type),
                DataType::Int32 => sum_ree!(Int32Type),
                DataType::Int64 => sum_ree!(Int64Type),
                _ => array_range_bytes(array, start, len),
            }
        }
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            struct_array.columns().iter().fold(len, |acc, child| {
                acc.saturating_add(expanded_key_range_bytes(child.as_ref(), start, len))
            })
        }
        DataType::FixedSizeList(_, size) => {
            let fsl = array.as_fixed_size_list();
            let stride = (*size).max(0) as usize;
            len.saturating_add(expanded_key_range_bytes(
                fsl.values().as_ref(),
                start.saturating_mul(stride),
                len.saturating_mul(stride),
            ))
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_encoded =
                expanded_key_range_bytes(list.values().as_ref(), child_start, child_len);
            variable_block_framed_bytes(child_encoded, child_len).saturating_add(len)
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_encoded =
                expanded_key_range_bytes(list.values().as_ref(), child_start, child_len);
            variable_block_framed_bytes(child_encoded, child_len).saturating_add(len)
        }
        DataType::ListView(_) => {
            let list = array.as_list_view::<i32>();
            let offsets = list.offsets();
            let sizes = list.sizes();
            let values = list.values().as_ref();
            let mut total = len;
            for idx in start..end {
                if list.is_valid(idx) {
                    let child_start = offsets[idx].max(0) as usize;
                    let child_len = sizes[idx].max(0) as usize;
                    let child_encoded = expanded_key_range_bytes(values, child_start, child_len);
                    total =
                        total.saturating_add(variable_block_framed_bytes(child_encoded, child_len));
                }
            }
            total
        }
        DataType::LargeListView(_) => {
            let list = array.as_list_view::<i64>();
            let offsets = list.offsets();
            let sizes = list.sizes();
            let values = list.values().as_ref();
            let mut total = len;
            for idx in start..end {
                if list.is_valid(idx) {
                    let child_start = offsets[idx].max(0) as usize;
                    let child_len = sizes[idx].max(0) as usize;
                    let child_encoded = expanded_key_range_bytes(values, child_start, child_len);
                    total =
                        total.saturating_add(variable_block_framed_bytes(child_encoded, child_len));
                }
            }
            total
        }
        DataType::Map(_, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let child_start = offsets[start].max(0) as usize;
            let child_len = (offsets[end] - offsets[start]).max(0) as usize;
            let child_encoded = expanded_key_range_bytes(map.entries(), child_start, child_len);
            variable_block_framed_bytes(child_encoded, child_len).saturating_add(len)
        }
        _ => array_range_bytes(array, start, len),
    }
}
