// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! VectorIndexExec - a vector search answered by a memtable index, with MVCC
//! visibility.

use std::any::Any;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::cast::AsArray;
use arrow_array::types::{ByteViewType, UInt8Type};
use arrow_array::{Array, ArrayRef, Float32Array, GenericByteViewArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use arrow_select::interleave::interleave;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::EquivalenceProperties;
use futures::Stream;
use lance_core::datatypes::{BlobKind, BlobV2Layout};
use lance_core::{Error, Result};
use lance_table_runtime::blob::blob_v2_layout;

use super::super::builder::VectorQuery;
use crate::dataset::mem_wal::index::{
    HNSW_DEFAULT_SEARCH_EF, HnswMemIndex, IndexStore, MemMatches, RankedMatch, SearchContext,
};
use crate::dataset::mem_wal::memtable::batch_store::{BatchStore, StoredBatch};
use crate::dataset::mem_wal::memtable::scanner::exec::{
    hashbrown_map_bytes, scan_record_batch, take_projected_columns,
};
use crate::dataset::merge_join::accounting::interleave_selection_workspace_bytes;

/// Distance column name in output.
pub const DISTANCE_COLUMN: &str = "_distance";

/// Register a vector search memory consumer unless the pool is unbounded.
pub(super) fn register_vector_memory(
    pool: &Arc<dyn MemoryPool>,
    consumer_name: &str,
) -> Option<MemoryReservation> {
    if matches!(pool.memory_limit(), MemoryLimit::Infinite) {
        return None;
    }
    Some(MemoryConsumer::new(consumer_name).register(pool))
}

/// Fallibly grow a memory reservation by `bytes`.
///
/// Never calls infallible `MemoryReservation::grow`.
#[inline]
pub(super) fn try_grow_bytes(
    reservation: Option<&MemoryReservation>,
    bytes: usize,
) -> DataFusionResult<()> {
    if let Some(res) = reservation
        && bytes != 0
    {
        res.try_grow(bytes)?;
    }
    Ok(())
}

/// Fallibly resize a memory reservation to `target` bytes.
///
/// Never calls infallible `MemoryReservation::resize`.
#[inline]
pub(super) fn try_resize_bytes(
    reservation: Option<&MemoryReservation>,
    target: usize,
) -> DataFusionResult<()> {
    if let Some(res) = reservation {
        res.try_resize(target)?;
    }
    Ok(())
}

/// Shrink a memory reservation down to `target` bytes if currently larger.
///
/// Strictly shrink-only; never grows.
#[inline]
pub(super) fn shrink_reservation_to(reservation: Option<&MemoryReservation>, target: usize) {
    if let Some(res) = reservation {
        let current = res.size();
        if current > target {
            res.shrink(current - target);
        }
    }
}

/// Convert a `lance_core::Error` into `DataFusionError`, unwrapping any
/// `Error::External` that already wraps a `DataFusionError` so
/// `ResourcesExhausted` and custom `External(Box<...>)` budget errors preserve
/// their exact identity.
pub(super) fn unwrap_lance_error(err: Error) -> DataFusionError {
    match err {
        Error::External { source } => match source.downcast::<DataFusionError>() {
            Ok(df_err) => *df_err,
            Err(source) => DataFusionError::External(source),
        },
        other => DataFusionError::External(Box::new(other)),
    }
}

pub(super) fn schema_metadata_bytes(meta: &HashMap<String, String>) -> usize {
    if meta.is_empty() {
        return 0;
    }
    meta.iter().fold(
        hashbrown_map_bytes::<String, String>(meta.len()),
        |acc, (k, v)| acc.saturating_add(k.len()).saturating_add(v.len()),
    )
}

fn field_has_prepared_blob(field: &Field) -> bool {
    if blob_v2_layout(field) == Some(BlobV2Layout::Prepared) {
        return true;
    }
    match field.data_type() {
        DataType::Struct(children) => children.iter().any(|child| field_has_prepared_blob(child)),
        DataType::List(child) | DataType::LargeList(child) => field_has_prepared_blob(child),
        _ => false,
    }
}

pub(super) fn schema_has_prepared_blob(schema: &Schema) -> bool {
    schema.fields().iter().any(|f| field_has_prepared_blob(f))
}

pub(super) fn batch_has_prepared_blob(batch: &RecordBatch) -> bool {
    schema_has_prepared_blob(batch.schema().as_ref())
}

fn estimate_prepared_field_descriptor_bytes(array: &dyn Array, field: &Field) -> usize {
    if blob_v2_layout(field) == Some(BlobV2Layout::Prepared) {
        let Some(values) = array.as_struct_opt() else {
            return 0;
        };
        let m = values.len();
        let kinds = values
            .column_by_name("kind")
            .and_then(|c| c.as_primitive_opt::<UInt8Type>());
        let uris = values
            .column_by_name("uri")
            .and_then(|c| c.as_string_opt::<i32>());
        let mut uri_data_bytes = 0usize;
        if let (Some(kinds), Some(uris)) = (kinds, uris) {
            for row in 0..m {
                if values.is_null(row) {
                    continue;
                }
                if let Ok(kind) = BlobKind::try_from(kinds.value(row))
                    && matches!(
                        kind,
                        BlobKind::Managed | BlobKind::ManagedWithBase | BlobKind::External
                    )
                {
                    uri_data_bytes = uri_data_bytes.saturating_add(uris.value(row).len());
                }
            }
        }
        // Descriptor columns: kind (u8) + position (u64) + size (u64) + blob_id (u32)
        // + uri offsets ((m + 1) * i32) + exact uri_data_bytes + optional validity bitmap
        // (each buffer 64-byte aligned in Arrow) + fresh StructArray + 5 child arrays +
        // buffer owners + rebuilt `ArrowField`.
        let has_nulls = values.nulls().is_some();
        let fixed_cols = align_up_64(m)
            .saturating_add(align_up_64(m.saturating_mul(8)).saturating_mul(2))
            .saturating_add(align_up_64(m.saturating_mul(4)));
        let uri_offsets = align_up_64(m.saturating_add(1).saturating_mul(4));
        let uri_data = align_up_64(uri_data_bytes);
        let validity = if has_nulls {
            align_up_64(m.div_ceil(8))
        } else {
            0
        };
        let descriptor_objects = arrow_node_self_bytes(field.data_type(), has_nulls)
            .saturating_add(vec_capacity_bytes::<ArrayRef>(5))
            .saturating_add(arrow_node_self_bytes(&DataType::UInt8, false))
            .saturating_add(arrow_node_self_bytes(&DataType::UInt64, false).saturating_mul(2))
            .saturating_add(arrow_node_self_bytes(&DataType::UInt32, false))
            .saturating_add(arrow_node_self_bytes(&DataType::Utf8, false))
            .saturating_add(ARROW_ARC_HEADER_BYTES)
            .saturating_add(std::mem::size_of::<Field>());
        return fixed_cols
            .saturating_add(uri_offsets)
            .saturating_add(uri_data)
            .saturating_add(validity)
            .saturating_add(descriptor_objects)
            .saturating_add(field.name().len())
            .saturating_add(schema_metadata_bytes(field.metadata()));
    }
    if !field_has_prepared_blob(field) {
        return 0;
    }

    let field_overhead = arrow_node_self_bytes(field.data_type(), array.nulls().is_some())
        .saturating_add(ARROW_ARC_HEADER_BYTES)
        .saturating_add(std::mem::size_of::<Field>())
        .saturating_add(field.name().len())
        .saturating_add(schema_metadata_bytes(field.metadata()));
    match field.data_type() {
        DataType::Struct(children) => {
            let Some(values) = array.as_struct_opt() else {
                return 0;
            };
            let struct_containers = vec_capacity_bytes::<ArrayRef>(children.len())
                .saturating_add(vec_capacity_bytes::<FieldRef>(children.len()))
                .saturating_add(ARROW_ARC_HEADER_BYTES)
                .saturating_add(
                    children
                        .len()
                        .saturating_mul(std::mem::size_of::<FieldRef>()),
                );
            values.columns().iter().zip(children.iter()).fold(
                struct_containers.saturating_add(field_overhead),
                |acc, (child_arr, child_field)| {
                    acc.saturating_add(estimate_prepared_field_descriptor_bytes(
                        child_arr.as_ref(),
                        child_field.as_ref(),
                    ))
                },
            )
        }
        DataType::List(child) => {
            let Some(values) = array.as_list_opt::<i32>() else {
                return 0;
            };
            field_overhead.saturating_add(estimate_prepared_field_descriptor_bytes(
                values.values().as_ref(),
                child.as_ref(),
            ))
        }
        DataType::LargeList(child) => {
            let Some(values) = array.as_list_opt::<i64>() else {
                return 0;
            };
            field_overhead.saturating_add(estimate_prepared_field_descriptor_bytes(
                values.values().as_ref(),
                child.as_ref(),
            ))
        }
        _ => 0,
    }
}

/// Exact transient descriptor-buffer and container bytes allocated by
/// [`scan_record_batch`] (`prepared_blob_batch_to_descriptors`) for `batch`.
/// Returns `0` in O(num_fields) when `batch` has no Prepared Blob v2 columns.
pub(super) fn estimate_prepared_blob_descriptor_bytes(batch: &RecordBatch) -> usize {
    if !batch_has_prepared_blob(batch) {
        return 0;
    }
    let schema = batch.schema();
    // `prepared_blob_batch_to_descriptors` allocates `columns: Vec<ArrayRef>`,
    // `fields: Vec<FieldRef>`, `Fields` (`Arc<[FieldRef]>`), and clones schema metadata.
    let batch_containers = vec_capacity_bytes::<ArrayRef>(batch.num_columns())
        .saturating_add(vec_capacity_bytes::<FieldRef>(batch.num_columns()))
        .saturating_add(ARROW_ARC_HEADER_BYTES)
        .saturating_add(
            batch
                .num_columns()
                .saturating_mul(std::mem::size_of::<FieldRef>()),
        )
        .saturating_add(schema_metadata_bytes(schema.metadata()));
    batch.columns().iter().zip(schema.fields().iter()).fold(
        batch_containers,
        |acc, (col, field)| {
            acc.saturating_add(estimate_prepared_field_descriptor_bytes(
                col.as_ref(),
                field.as_ref(),
            ))
        },
    )
}

fn find_visible_batch(
    batch_store: &BatchStore,
    visible_batch_count: usize,
    pos: u64,
) -> Option<(usize, &StoredBatch)> {
    let mut lo = 0usize;
    let mut hi = visible_batch_count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let Some(stored) = batch_store.get(mid) else {
            hi = mid;
            continue;
        };
        if stored.row_offset.saturating_add(stored.num_rows as u64) <= pos {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo >= visible_batch_count {
        return None;
    }
    let stored = batch_store.get(lo)?;
    let batch_end = stored.row_offset.saturating_add(stored.num_rows as u64);
    if pos >= stored.row_offset && pos < batch_end {
        Some((lo, stored))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
enum SelectionRanges<'a> {
    SingleRows(&'a [(usize, usize)]),
    Slices(&'a [(usize, usize, usize)]),
}

impl SelectionRanges<'_> {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::SingleRows(rows) => rows.is_empty(),
            Self::Slices(slices) => slices.is_empty(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::SingleRows(rows) => rows.len(),
            Self::Slices(slices) => slices.len(),
        }
    }

    #[inline]
    fn total_elems(&self) -> usize {
        match self {
            Self::SingleRows(rows) => rows.len(),
            Self::Slices(slices) => slices
                .iter()
                .fold(0usize, |acc, &(_, _, len)| acc.saturating_add(len)),
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize, usize, usize)) {
        match self {
            Self::SingleRows(rows) => {
                for &(b, r) in *rows {
                    f(b, r, 1);
                }
            }
            Self::Slices(slices) => {
                for &(b, start, len) in *slices {
                    f(b, start, len);
                }
            }
        }
    }
}

fn data_type_needs_interleave_selection_workspace(dt: &DataType) -> bool {
    match dt {
        DataType::Null | DataType::Boolean | DataType::FixedSizeBinary(_) => false,
        dt if dt.primitive_width().is_some() => false,
        DataType::FixedSizeList(f, _) if f.data_type().primitive_width().is_some() => false,
        _ => true,
    }
}

fn byte_view_interleave_bytes<T: ByteViewType + ?Sized>(
    arrays: &[&dyn Array],
    ranges: SelectionRanges<'_>,
    total_elems: usize,
    validity: usize,
    est_res: Option<&MemoryReservation>,
) -> DataFusionResult<(usize, usize)> {
    let views_bytes = align_up_64(total_elems.saturating_mul(16));
    let mut total_source_buffers = 0usize;
    for array in arrays {
        if let Some(view_arr) = array.as_any().downcast_ref::<GenericByteViewArray<T>>() {
            total_source_buffers =
                total_source_buffers.saturating_add(view_arr.data_buffers().len());
        }
    }
    let remap_workspace = total_source_buffers
        .saturating_mul(std::mem::size_of::<Option<u32>>())
        .saturating_add(
            arrays
                .len()
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<usize>()),
        );
    let max_distinct_buffers = total_source_buffers.min(total_elems);
    let set_bytes = hashbrown_map_bytes::<(usize, u32), ()>(max_distinct_buffers);
    let set_res = est_res.map(MemoryReservation::new_empty);
    try_grow_bytes(set_res.as_ref(), set_bytes)?;
    let mut referenced_buffers: HashSet<(usize, u32)> =
        HashSet::with_capacity(max_distinct_buffers);
    let mut retained_buf_bytes = 0usize;
    ranges.for_each(|batch_idx, start, len| {
        let Some(view_arr) = arrays[batch_idx]
            .as_any()
            .downcast_ref::<GenericByteViewArray<T>>()
        else {
            return;
        };
        let views = view_arr.views();
        let data_buffers = view_arr.data_buffers();
        for row in start..start.saturating_add(len).min(view_arr.len()) {
            if view_arr.is_null(row) {
                continue;
            }
            let raw = views[row];
            let byte_len = raw as u32;
            if byte_len > 12 {
                let buf_idx = (raw >> 64) as u32;
                if referenced_buffers.insert((batch_idx, buf_idx))
                    && let Some(buf) = data_buffers.get(buf_idx as usize)
                {
                    retained_buf_bytes = retained_buf_bytes.saturating_add(buf.capacity());
                }
            }
        }
    });
    let data_buf_arc_bytes = ARROW_ARC_HEADER_BYTES.saturating_add(
        referenced_buffers
            .len()
            .saturating_mul(std::mem::size_of::<arrow_buffer::Buffer>()),
    );
    drop(referenced_buffers);
    drop(set_res);
    Ok((
        views_bytes
            .saturating_add(retained_buf_bytes)
            .saturating_add(data_buf_arc_bytes)
            .saturating_add(validity),
        remap_workspace,
    ))
}

/// Estimate `(output_bytes, extra_workspace_bytes)` for interleaving `ranges`
/// across `arrays`, pre-charging all recursive estimator scratch into `est_res`
/// before allocation.
///
/// `extra_workspace_bytes` covers workspace not already counted by
/// `merge_join::accounting::interleave_selection_workspace_bytes` (namely
/// `Utf8View`/`BinaryView` buffer-remap tables and `Dictionary` source-length
/// masks, values masks, key mappings, masked value slices, and interner tables).
fn interleave_col_ranges(
    arrays: &[&dyn Array],
    ranges: SelectionRanges<'_>,
    est_res: Option<&MemoryReservation>,
) -> DataFusionResult<(usize, usize)> {
    if arrays.is_empty() {
        return Ok((0, 0));
    }
    let dt = arrays[0].data_type();
    let total_elems = ranges.total_elems();
    if ranges.is_empty() || total_elems == 0 {
        return Ok((
            data_type_empty_array_bytes(dt),
            data_type_empty_array_scratch_bytes(dt),
        ));
    }
    let has_nulls = arrays.iter().any(|a| a.null_count() > 0);
    let validity = if has_nulls {
        align_up_64(total_elems.div_ceil(8))
    } else {
        0
    };
    let node_self = arrow_node_self_bytes(dt, has_nulls);
    match dt {
        DataType::Null => Ok((node_self, 0)),
        DataType::Boolean => Ok((
            node_self
                .saturating_add(align_up_64(total_elems.div_ceil(8)))
                .saturating_add(validity),
            0,
        )),
        dt if dt.primitive_width().is_some() => Ok((
            node_self
                .saturating_add(align_up_64(
                    total_elems.saturating_mul(dt.primitive_width().unwrap()),
                ))
                .saturating_add(validity),
            0,
        )),
        DataType::FixedSizeBinary(w) => Ok((
            node_self
                .saturating_add(align_up_64(
                    total_elems.saturating_mul((*w).max(0) as usize),
                ))
                .saturating_add(validity),
            0,
        )),
        DataType::Utf8 => {
            let mut data_bytes = 0usize;
            ranges.for_each(|b, start, len| {
                let offsets = arrays[b].as_string::<i32>().value_offsets();
                let end = start.saturating_add(len).min(arrays[b].len());
                if start < end {
                    data_bytes =
                        data_bytes.saturating_add((offsets[end] - offsets[start]) as usize);
                }
            });
            Ok((
                node_self
                    .saturating_add(align_up_64(data_bytes))
                    .saturating_add(align_up_64(total_elems.saturating_add(1).saturating_mul(4)))
                    .saturating_add(validity),
                0,
            ))
        }
        DataType::LargeUtf8 => {
            let mut data_bytes = 0usize;
            ranges.for_each(|b, start, len| {
                let offsets = arrays[b].as_string::<i64>().value_offsets();
                let end = start.saturating_add(len).min(arrays[b].len());
                if start < end {
                    data_bytes =
                        data_bytes.saturating_add((offsets[end] - offsets[start]) as usize);
                }
            });
            Ok((
                node_self
                    .saturating_add(align_up_64(data_bytes))
                    .saturating_add(align_up_64(total_elems.saturating_add(1).saturating_mul(8)))
                    .saturating_add(validity),
                0,
            ))
        }
        DataType::Binary => {
            let mut data_bytes = 0usize;
            ranges.for_each(|b, start, len| {
                let offsets = arrays[b].as_binary::<i32>().value_offsets();
                let end = start.saturating_add(len).min(arrays[b].len());
                if start < end {
                    data_bytes =
                        data_bytes.saturating_add((offsets[end] - offsets[start]) as usize);
                }
            });
            Ok((
                node_self
                    .saturating_add(align_up_64(data_bytes))
                    .saturating_add(align_up_64(total_elems.saturating_add(1).saturating_mul(4)))
                    .saturating_add(validity),
                0,
            ))
        }
        DataType::LargeBinary => {
            let mut data_bytes = 0usize;
            ranges.for_each(|b, start, len| {
                let offsets = arrays[b].as_binary::<i64>().value_offsets();
                let end = start.saturating_add(len).min(arrays[b].len());
                if start < end {
                    data_bytes =
                        data_bytes.saturating_add((offsets[end] - offsets[start]) as usize);
                }
            });
            Ok((
                node_self
                    .saturating_add(align_up_64(data_bytes))
                    .saturating_add(align_up_64(total_elems.saturating_add(1).saturating_mul(8)))
                    .saturating_add(validity),
                0,
            ))
        }
        DataType::Utf8View => {
            let (out, ws) = byte_view_interleave_bytes::<arrow_array::types::StringViewType>(
                arrays,
                ranges,
                total_elems,
                validity,
                est_res,
            )?;
            Ok((node_self.saturating_add(out), ws))
        }
        DataType::BinaryView => {
            let (out, ws) = byte_view_interleave_bytes::<arrow_array::types::BinaryViewType>(
                arrays,
                ranges,
                total_elems,
                validity,
                est_res,
            )?;
            Ok((node_self.saturating_add(out), ws))
        }
        DataType::FixedSizeList(field, width) => {
            let stride = (*width).max(0) as usize;
            let total_children = total_elems.saturating_mul(stride);
            if let Some(elem_w) = field.data_type().primitive_width() {
                let child_has_nulls = arrays
                    .iter()
                    .any(|a| a.as_fixed_size_list().values().null_count() > 0);
                let child_validity = if child_has_nulls {
                    align_up_64(total_children.div_ceil(8))
                } else {
                    0
                };
                return Ok((
                    node_self
                        .saturating_add(arrow_node_self_bytes(field.data_type(), child_has_nulls))
                        .saturating_add(align_up_64(total_children.saturating_mul(elem_w)))
                        .saturating_add(child_validity)
                        .saturating_add(validity),
                    0,
                ));
            }
            let level_res = est_res.map(MemoryReservation::new_empty);
            let scratch = arrays
                .len()
                .saturating_mul(std::mem::size_of::<&dyn Array>())
                .saturating_add(ranges.len().saturating_mul(std::mem::size_of::<(
                    usize,
                    usize,
                    usize,
                )>()));
            try_grow_bytes(level_res.as_ref(), scratch)?;
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_fixed_size_list().values().as_ref())
                .collect();
            let mut child_ranges = Vec::with_capacity(ranges.len());
            ranges.for_each(|b, start, len| {
                let fsl = arrays[b].as_fixed_size_list();
                let end = start.saturating_add(len).min(fsl.len());
                if start < end {
                    let c_start = fsl.value_offset(start).max(0) as usize;
                    let c_end = fsl.value_offset(end).max(0) as usize;
                    if c_end > c_start {
                        child_ranges.push((b, c_start, c_end - c_start));
                    }
                }
            });
            let (child_out, child_ws) = interleave_col_ranges(
                &child_arrays,
                SelectionRanges::Slices(&child_ranges),
                est_res,
            )?;
            drop(child_ranges);
            drop(child_arrays);
            drop(level_res);
            Ok((
                node_self.saturating_add(child_out).saturating_add(validity),
                child_ws,
            ))
        }
        DataType::List(_) => {
            let offset_bytes = align_up_64(total_elems.saturating_add(1).saturating_mul(4));
            let level_res = est_res.map(MemoryReservation::new_empty);
            let scratch = arrays
                .len()
                .saturating_mul(std::mem::size_of::<&dyn Array>())
                .saturating_add(ranges.len().saturating_mul(std::mem::size_of::<(
                    usize,
                    usize,
                    usize,
                )>()));
            try_grow_bytes(level_res.as_ref(), scratch)?;
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_list::<i32>().values().as_ref())
                .collect();
            let mut child_ranges = Vec::with_capacity(ranges.len());
            ranges.for_each(|b, start, len| {
                let list = arrays[b].as_list::<i32>();
                let offsets = list.value_offsets();
                let end = start.saturating_add(len).min(list.len());
                if start < end {
                    let c_start = offsets[start].max(0) as usize;
                    let c_end = offsets[end].max(0) as usize;
                    if c_end > c_start {
                        child_ranges.push((b, c_start, c_end - c_start));
                    }
                }
            });
            let (child_out, child_ws) = interleave_col_ranges(
                &child_arrays,
                SelectionRanges::Slices(&child_ranges),
                est_res,
            )?;
            drop(child_ranges);
            drop(child_arrays);
            drop(level_res);
            Ok((
                node_self
                    .saturating_add(offset_bytes)
                    .saturating_add(child_out)
                    .saturating_add(validity),
                child_ws,
            ))
        }
        DataType::LargeList(_) => {
            let offset_bytes = align_up_64(total_elems.saturating_add(1).saturating_mul(8));
            let level_res = est_res.map(MemoryReservation::new_empty);
            let scratch = arrays
                .len()
                .saturating_mul(std::mem::size_of::<&dyn Array>())
                .saturating_add(ranges.len().saturating_mul(std::mem::size_of::<(
                    usize,
                    usize,
                    usize,
                )>()));
            try_grow_bytes(level_res.as_ref(), scratch)?;
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_list::<i64>().values().as_ref())
                .collect();
            let mut child_ranges = Vec::with_capacity(ranges.len());
            ranges.for_each(|b, start, len| {
                let list = arrays[b].as_list::<i64>();
                let offsets = list.value_offsets();
                let end = start.saturating_add(len).min(list.len());
                if start < end {
                    let c_start = offsets[start].max(0) as usize;
                    let c_end = offsets[end].max(0) as usize;
                    if c_end > c_start {
                        child_ranges.push((b, c_start, c_end - c_start));
                    }
                }
            });
            let (child_out, child_ws) = interleave_col_ranges(
                &child_arrays,
                SelectionRanges::Slices(&child_ranges),
                est_res,
            )?;
            drop(child_ranges);
            drop(child_arrays);
            drop(level_res);
            Ok((
                node_self
                    .saturating_add(offset_bytes)
                    .saturating_add(child_out)
                    .saturating_add(validity),
                child_ws,
            ))
        }
        DataType::Map(_, _) => {
            let offset_bytes = align_up_64(total_elems.saturating_add(1).saturating_mul(4));
            let level_res = est_res.map(MemoryReservation::new_empty);
            let scratch = arrays
                .len()
                .saturating_mul(std::mem::size_of::<&dyn Array>())
                .saturating_add(ranges.len().saturating_mul(std::mem::size_of::<(
                    usize,
                    usize,
                    usize,
                )>()));
            try_grow_bytes(level_res.as_ref(), scratch)?;
            let child_arrays: Vec<&dyn Array> = arrays
                .iter()
                .map(|a| a.as_map().entries() as &dyn Array)
                .collect();
            let mut child_ranges = Vec::with_capacity(ranges.len());
            ranges.for_each(|b, start, len| {
                let map = arrays[b].as_map();
                let offsets = map.value_offsets();
                let end = start.saturating_add(len).min(map.len());
                if start < end {
                    let c_start = offsets[start].max(0) as usize;
                    let c_end = offsets[end].max(0) as usize;
                    if c_end > c_start {
                        child_ranges.push((b, c_start, c_end - c_start));
                    }
                }
            });
            let (child_out, child_ws) = interleave_col_ranges(
                &child_arrays,
                SelectionRanges::Slices(&child_ranges),
                est_res,
            )?;
            drop(child_ranges);
            drop(child_arrays);
            drop(level_res);
            Ok((
                node_self
                    .saturating_add(offset_bytes)
                    .saturating_add(child_out)
                    .saturating_add(validity),
                child_ws,
            ))
        }
        DataType::Struct(fields) => {
            let level_res = est_res.map(MemoryReservation::new_empty);
            let scratch = vec_capacity_bytes::<&dyn Array>(arrays.len());
            try_grow_bytes(level_res.as_ref(), scratch)?;
            let mut child_arrays: Vec<&dyn Array> = Vec::with_capacity(arrays.len());
            // Arrow `interleave_struct` collects `Result<Vec<ArrayRef>, _>`
            // (so `RawVec` starts at `MIN_NON_ZERO_CAP` = 4 and doubles on
            // growth), plus transient per-child `Vec<&dyn Array>` and
            // `Interleave` `Vec<&StructArray>` of length `arrays.len()`.
            let struct_children_vec_bytes = vec_capacity_bytes::<ArrayRef>(fields.len());
            let struct_vec_growth_ws = if fields.len() > 4 {
                struct_children_vec_bytes / 2
            } else {
                0
            };
            let level_ws = scratch
                .saturating_add(vec_capacity_bytes::<usize>(arrays.len()))
                .saturating_add(struct_vec_growth_ws);
            let mut out_total = node_self
                .saturating_add(validity)
                .saturating_add(struct_children_vec_bytes);
            let mut max_child_ws = 0usize;
            for field_idx in 0..fields.len() {
                child_arrays.clear();
                for a in arrays {
                    child_arrays.push(a.as_struct().column(field_idx).as_ref());
                }
                let (c_out, c_ws) = interleave_col_ranges(&child_arrays, ranges, est_res)?;
                out_total = out_total.saturating_add(c_out);
                max_child_ws = max_child_ws.max(c_ws);
            }
            drop(child_arrays);
            drop(level_res);
            Ok((out_total, level_ws.saturating_add(max_child_ws)))
        }
        DataType::Dictionary(key_type, val_type) => {
            // Arrow `interleave_dictionaries` + `merge_dictionary_values` allocate:
            // 1. One source-length BooleanBuffer mask per source dictionary (+ a second
            //    `key_mask_owned` bitmap when the source dictionary has nulls).
            // 2. One `values_mask` bitmap and one `key_mappings: Vec<K::Native>` sized
            //    to `dict.values().len()` per source dictionary.
            // 3. `masked_values`, `Interner` bucket table, and `interleave` indices sized
            //    to referenced dictionary values (bounded by `total_elems.min(total_dict_values)`).
            let key_width = key_type.primitive_width().unwrap_or(4);
            let keys_bytes = align_up_64(total_elems.saturating_mul(key_width));
            let mut dict_values_bytes = data_type_empty_array_bytes(val_type.as_ref());
            let mut total_dict_values = 0usize;
            let mut source_masks_bytes = 0usize;
            let mut values_masks_bytes = 0usize;
            let mut key_mappings_bytes = 0usize;
            for arr in arrays {
                let row_mask_bytes = arr.len().div_ceil(8);
                let mask_copies = if arr.null_count() > 0 { 2 } else { 1 };
                source_masks_bytes =
                    source_masks_bytes.saturating_add(row_mask_bytes.saturating_mul(mask_copies));
                if let Some(d) = arr.as_any_dictionary_opt() {
                    let vlen = d.values().len();
                    dict_values_bytes =
                        dict_values_bytes.saturating_add(d.values().get_array_memory_size());
                    total_dict_values = total_dict_values.saturating_add(vlen);
                    values_masks_bytes = values_masks_bytes.saturating_add(vlen.div_ceil(8));
                    key_mappings_bytes =
                        key_mappings_bytes.saturating_add(vlen.saturating_mul(key_width));
                } else {
                    dict_values_bytes =
                        dict_values_bytes.saturating_add(arr.get_array_memory_size());
                }
            }
            let max_referenced = total_elems.min(total_dict_values);
            let masked_values_bytes = max_referenced.saturating_mul(24);
            let interner_shift = (max_referenced as u64).saturating_add(128).leading_zeros();
            let interner_buckets = ((u64::MAX >> interner_shift) as usize).saturating_add(1);
            let interner_bytes = interner_buckets.saturating_mul(32);
            let merge_indices_bytes =
                max_referenced.saturating_mul(std::mem::size_of::<(usize, usize)>());
            let dict_vecs_bytes = arrays
                .len()
                .saturating_mul(std::mem::size_of::<usize>().saturating_mul(4));
            let out = node_self
                .saturating_add(keys_bytes)
                .saturating_add(dict_values_bytes)
                .saturating_add(validity);
            let ws = dict_values_bytes
                .saturating_add(keys_bytes)
                .saturating_add(source_masks_bytes)
                .saturating_add(values_masks_bytes)
                .saturating_add(key_mappings_bytes)
                .saturating_add(masked_values_bytes)
                .saturating_add(interner_bytes)
                .saturating_add(merge_indices_bytes)
                .saturating_add(dict_vecs_bytes);
            Ok((out, ws))
        }
        _ => {
            let total = arrays
                .iter()
                .fold(0usize, |acc, a| {
                    acc.saturating_add(a.get_array_memory_size())
                })
                .saturating_add(data_type_overhead_beyond_array_memory_size(dt));
            Ok((total, 0))
        }
    }
}

/// Arrow `MutableBuffer` / `Buffer` 64-byte SIMD alignment minimum.
const ARROW_BUFFER_ALIGNMENT: usize = 64;
/// `ArcInner` strong/weak refcount header (2 * usize = 16 B on 64-bit).
pub(super) const ARROW_ARC_HEADER_BYTES: usize = std::mem::size_of::<usize>() * 2;
/// Heap footprint of one `Arc<Bytes>` buffer-owner allocation (`ArcInner`,
/// `Bytes`, and allocator size-class slack).
const ARROW_BUFFER_OWNER_BYTES: usize = 80;

#[inline]
pub(super) fn align_up_64(bytes: usize) -> usize {
    if bytes == 0 {
        0
    } else {
        bytes.saturating_add(ARROW_BUFFER_ALIGNMENT - 1) & !(ARROW_BUFFER_ALIGNMENT - 1)
    }
}

/// Provable upper bound on `Vec<T>::capacity()` when populated by `push` or
/// `Result<Vec<T>, _>::collect()` (where `size_hint().0 == 0`, so Rust's
/// `RawVec` starts at `MIN_NON_ZERO_CAP` and doubles on growth).
#[inline]
pub(super) fn vec_capacity_bound<T>(len: usize) -> usize {
    if len == 0 || std::mem::size_of::<T>() == 0 {
        return 0;
    }
    let min_cap = if std::mem::size_of::<T>() == 1 {
        8
    } else if std::mem::size_of::<T>() <= 1024 {
        4
    } else {
        1
    };
    len.max(min_cap).checked_next_power_of_two().unwrap_or(len)
}

#[inline]
pub(super) fn vec_capacity_bytes<T>(len: usize) -> usize {
    vec_capacity_bound::<T>(len).saturating_mul(std::mem::size_of::<T>())
}

/// Exact compile-time `size_of` of the concrete Arrow array struct stored
/// inside `Arc<dyn Array>` for `dt`.
#[inline]
fn arrow_array_object_bytes(dt: &DataType) -> usize {
    use arrow_array::{
        BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray, FixedSizeBinaryArray,
        FixedSizeListArray, Int32Array, LargeBinaryArray, LargeListArray, LargeListViewArray,
        LargeStringArray, ListArray, ListViewArray, MapArray, NullArray, RunArray, StringArray,
        StringViewArray, StructArray, UnionArray, types::Int64Type,
    };
    match dt {
        DataType::Null => std::mem::size_of::<NullArray>(),
        DataType::Boolean => std::mem::size_of::<BooleanArray>(),
        dt if dt.primitive_width().is_some() => std::mem::size_of::<Int32Array>(),
        DataType::FixedSizeBinary(_) => std::mem::size_of::<FixedSizeBinaryArray>(),
        DataType::Utf8 => std::mem::size_of::<StringArray>(),
        DataType::LargeUtf8 => std::mem::size_of::<LargeStringArray>(),
        DataType::Binary => std::mem::size_of::<BinaryArray>(),
        DataType::LargeBinary => std::mem::size_of::<LargeBinaryArray>(),
        DataType::Utf8View => std::mem::size_of::<StringViewArray>(),
        DataType::BinaryView => std::mem::size_of::<BinaryViewArray>(),
        DataType::FixedSizeList(_, _) => std::mem::size_of::<FixedSizeListArray>(),
        DataType::List(_) => std::mem::size_of::<ListArray>(),
        DataType::LargeList(_) => std::mem::size_of::<LargeListArray>(),
        DataType::ListView(_) => std::mem::size_of::<ListViewArray>(),
        DataType::LargeListView(_) => std::mem::size_of::<LargeListViewArray>(),
        DataType::Map(_, _) => std::mem::size_of::<MapArray>(),
        DataType::Struct(_) => std::mem::size_of::<StructArray>(),
        DataType::Union(_, _) => std::mem::size_of::<UnionArray>(),
        DataType::Dictionary(_, _) => std::mem::size_of::<DictionaryArray<Int64Type>>(),
        DataType::RunEndEncoded(_, _) => std::mem::size_of::<RunArray<Int64Type>>(),
        _ => std::mem::size_of::<DictionaryArray<Int64Type>>()
            .max(std::mem::size_of::<StructArray>())
            .max(std::mem::size_of::<UnionArray>()),
    }
}

#[inline]
fn arrow_node_buffer_count(dt: &DataType) -> usize {
    match dt {
        DataType::Null | DataType::FixedSizeList(_, _) | DataType::Struct(_) => 0,
        DataType::Boolean
        | DataType::FixedSizeBinary(_)
        | DataType::List(_)
        | DataType::LargeList(_)
        | DataType::Map(_, _)
        | DataType::Dictionary(_, _)
        | DataType::RunEndEncoded(_, _) => 1,
        dt if dt.primitive_width().is_some() => 1,
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::Utf8View
        | DataType::BinaryView
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Union(_, _) => 2,
        _ => 2,
    }
}

#[inline]
fn union_children_vec_bytes(fields: &arrow_schema::UnionFields) -> usize {
    let max_slot = fields
        .iter()
        .map(|(type_id, _)| usize::from(type_id.max(0) as u8).saturating_add(1))
        .max()
        .unwrap_or(0);
    vec_capacity_bytes::<Option<ArrayRef>>(max_slot)
}

/// Retained `Vec<ArrayRef>` backing bytes for a `StructArray` child vector.
///
/// When built empty (`new_empty_array` -> `StructArray::from(ArrayData)`),
/// Rust's `InPlaceIterable` `Vec::from_iter` specialization reuses the larger
/// `Vec<ArrayData>` backing allocation in place, retaining
/// `vec_capacity_bytes::<ArrayData>(num_fields)` bytes rather than
/// `vec_capacity_bytes::<ArrayRef>(num_fields)`. Non-empty `StructArray`s built
/// via `Result<Vec<ArrayRef>, _>::collect()` grow to
/// `vec_capacity_bytes::<ArrayRef>(num_fields)`.
#[inline]
pub(super) fn struct_children_vec_retained_bytes(num_fields: usize, is_empty: bool) -> usize {
    let ref_cap = vec_capacity_bytes::<ArrayRef>(num_fields);
    if is_empty {
        ref_cap.max(vec_capacity_bytes::<arrow::array::ArrayData>(num_fields))
    } else {
        ref_cap
    }
}

/// Heap object + buffer-owner bytes for ONE freshly allocated Arrow array node
/// (`ArcInner` + concrete Arrow array struct + `Arc<Bytes>` per owned buffer +
/// optional validity owner).
#[inline]
pub(super) fn arrow_node_self_bytes(dt: &DataType, has_nulls: bool) -> usize {
    let owners = arrow_node_buffer_count(dt).saturating_add(usize::from(has_nulls));
    ARROW_ARC_HEADER_BYTES
        .saturating_add(arrow_array_object_bytes(dt))
        .saturating_add(owners.saturating_mul(ARROW_BUFFER_OWNER_BYTES))
}

/// Total retained heap footprint allocated by `new_empty_array(dt)` (recursive
/// `Arc<ConcreteArray>` objects, `Arc<Bytes>` buffer owners, and `Struct`/`Union`
/// child `Vec<ArrayRef>` capacities including in-place `Vec<ArrayData>` reuse).
pub(super) fn data_type_empty_array_bytes(dt: &DataType) -> usize {
    let self_bytes = arrow_node_self_bytes(dt, false);
    match dt {
        DataType::Struct(fields) => self_bytes
            .saturating_add(struct_children_vec_retained_bytes(fields.len(), true))
            .saturating_add(fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(data_type_empty_array_bytes(f.data_type()))
            })),
        DataType::Union(fields, _) => self_bytes
            .saturating_add(union_children_vec_bytes(fields))
            .saturating_add(fields.iter().fold(0usize, |acc, (_, f)| {
                acc.saturating_add(data_type_empty_array_bytes(f.data_type()))
            })),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => {
            self_bytes.saturating_add(data_type_empty_array_bytes(child.data_type()))
        }
        DataType::RunEndEncoded(_, values) => {
            self_bytes.saturating_add(data_type_empty_array_bytes(values.data_type()))
        }
        DataType::Dictionary(_, values) => {
            self_bytes.saturating_add(data_type_empty_array_bytes(values.as_ref()))
        }
        _ => self_bytes,
    }
}

/// Transient `ArrayData` heap scratch allocated inside `ArrayData::new_empty(dt)`
/// before `make_array` drops the intermediate `ArrayData` tree.
///
/// For `DataType::Struct`, the `Vec<ArrayData>` backing buffer is already
/// charged in [`data_type_empty_array_bytes`] (since `StructArray::from(ArrayData)`
/// can retain it in place), so only the worst-case non-in-place `Vec<ArrayRef>`
/// overlap plus per-node `Vec<Buffer>` scratch is added here.
pub(super) fn data_type_empty_array_scratch_bytes(dt: &DataType) -> usize {
    let node_buffers = vec_capacity_bytes::<arrow_buffer::Buffer>(arrow_node_buffer_count(dt));
    match dt {
        DataType::Struct(fields) => node_buffers
            .saturating_add(vec_capacity_bytes::<ArrayRef>(fields.len()))
            .saturating_add(fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(data_type_empty_array_scratch_bytes(f.data_type()))
            })),
        DataType::Union(fields, _) => node_buffers
            .saturating_add(vec_capacity_bytes::<arrow::array::ArrayData>(fields.len()))
            .saturating_add(fields.iter().fold(0usize, |acc, (_, f)| {
                acc.saturating_add(data_type_empty_array_scratch_bytes(f.data_type()))
            })),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => node_buffers
            .saturating_add(vec_capacity_bytes::<arrow::array::ArrayData>(1))
            .saturating_add(data_type_empty_array_scratch_bytes(child.data_type())),
        DataType::RunEndEncoded(run_ends, values) => node_buffers
            .saturating_add(vec_capacity_bytes::<arrow::array::ArrayData>(2))
            .saturating_add(data_type_empty_array_scratch_bytes(run_ends.data_type()))
            .saturating_add(data_type_empty_array_scratch_bytes(values.data_type())),
        DataType::Dictionary(_, values) => node_buffers
            .saturating_add(vec_capacity_bytes::<arrow::array::ArrayData>(1))
            .saturating_add(data_type_empty_array_scratch_bytes(values.as_ref())),
        _ => node_buffers,
    }
}

/// Heap bytes of fresh Arrow array wrappers (`ArcInner`, concrete array struct,
/// and child `Vec` capacities, sharing underlying `Arc<Bytes>` buffers) allocated
/// by `Array::slice(offset, len)`.
pub(super) fn array_slice_wrapper_bytes(array: &dyn Array) -> usize {
    let dt = array.data_type();
    let self_wrapper = ARROW_ARC_HEADER_BYTES.saturating_add(arrow_array_object_bytes(dt));
    match dt {
        DataType::Struct(_) => {
            let s = array.as_struct();
            self_wrapper
                .saturating_add(vec_capacity_bytes::<ArrayRef>(s.num_columns()))
                .saturating_add(s.columns().iter().fold(0usize, |acc, col| {
                    acc.saturating_add(array_slice_wrapper_bytes(col.as_ref()))
                }))
        }
        DataType::Union(fields, _) => {
            if let Some(u) = array.as_any().downcast_ref::<arrow_array::UnionArray>() {
                self_wrapper
                    .saturating_add(union_children_vec_bytes(fields))
                    .saturating_add(fields.iter().fold(0usize, |acc, (type_id, _)| {
                        acc.saturating_add(array_slice_wrapper_bytes(u.child(type_id).as_ref()))
                    }))
            } else {
                self_wrapper
            }
        }
        DataType::Dictionary(_, _) => array.as_any_dictionary_opt().map_or(self_wrapper, |d| {
            self_wrapper.saturating_add(array_slice_wrapper_bytes(d.values().as_ref()))
        }),
        DataType::FixedSizeList(_, _) => self_wrapper.saturating_add(array_slice_wrapper_bytes(
            array.as_fixed_size_list().values().as_ref(),
        )),
        // `MapArray::slice` clones its inline `entries: StructArray` by value,
        // allocating a fresh child-pointer `Vec<ArrayRef>` while sharing children.
        DataType::Map(_, _) => self_wrapper.saturating_add(vec_capacity_bytes::<ArrayRef>(
            array.as_map().entries().num_columns(),
        )),
        _ => self_wrapper,
    }
}

/// Fresh Arrow wrapper heap bytes allocated by `RecordBatch::slice(offset, len)`
/// (allocation-free).
pub(super) fn batch_slice_wrapper_bytes(batch: &RecordBatch) -> usize {
    batch.columns().iter().fold(
        vec_capacity_bytes::<ArrayRef>(batch.num_columns()),
        |acc, col| acc.saturating_add(array_slice_wrapper_bytes(col.as_ref())),
    )
}

/// Retained heap metadata omitted by `Array::get_array_memory_size()` (which
/// already includes `size_of::<ConcreteArray>()` at every node): covers
/// recursive `ArcInner` headers, `Arc<Bytes>` buffer owners, and `StructArray` /
/// `UnionArray` child `Vec` capacities.
pub(super) fn data_type_overhead_beyond_array_memory_size(dt: &DataType) -> usize {
    let self_uncounted = ARROW_ARC_HEADER_BYTES
        .saturating_add(arrow_node_buffer_count(dt).saturating_mul(ARROW_BUFFER_OWNER_BYTES));
    match dt {
        DataType::Struct(fields) => self_uncounted
            .saturating_add(vec_capacity_bytes::<ArrayRef>(fields.len()))
            .saturating_add(fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(data_type_overhead_beyond_array_memory_size(f.data_type()))
            })),
        DataType::Union(fields, _) => self_uncounted
            .saturating_add(union_children_vec_bytes(fields))
            .saturating_add(fields.iter().fold(0usize, |acc, (_, f)| {
                acc.saturating_add(data_type_overhead_beyond_array_memory_size(f.data_type()))
            })),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => self_uncounted.saturating_add(
            data_type_overhead_beyond_array_memory_size(child.data_type()),
        ),
        DataType::RunEndEncoded(_, values) => self_uncounted.saturating_add(
            data_type_overhead_beyond_array_memory_size(values.data_type()),
        ),
        DataType::Dictionary(_, values) => self_uncounted
            .saturating_add(data_type_overhead_beyond_array_memory_size(values.as_ref())),
        _ => self_uncounted,
    }
}

/// Complete non-buffer heap bytes retained by a live Arrow array (concrete
/// `size_of::<ConcreteArray>()`, `ArcInner` headers, `Arc<Bytes>` buffer owners
/// including optional validity owners, `ByteView` `Arc<[Buffer]>` slices, and
/// `StructArray`/`UnionArray` child `Vec` capacities including in-place
/// `Vec<ArrayData>` reuse on empty `StructArray`s), computed without allocating.
fn array_retained_object_and_container_bytes(array: &dyn Array) -> usize {
    let dt = array.data_type();
    let self_bytes = arrow_node_self_bytes(dt, array.nulls().is_some());
    match dt {
        DataType::Struct(_) => {
            let s = array.as_struct();
            self_bytes
                .saturating_add(struct_children_vec_retained_bytes(
                    s.num_columns(),
                    s.is_empty(),
                ))
                .saturating_add(s.columns().iter().fold(0usize, |acc, col| {
                    acc.saturating_add(array_retained_object_and_container_bytes(col.as_ref()))
                }))
        }
        DataType::Union(fields, _) => {
            if let Some(u) = array.as_any().downcast_ref::<arrow_array::UnionArray>() {
                self_bytes
                    .saturating_add(union_children_vec_bytes(fields))
                    .saturating_add(fields.iter().fold(0usize, |acc, (type_id, _)| {
                        acc.saturating_add(array_retained_object_and_container_bytes(
                            u.child(type_id).as_ref(),
                        ))
                    }))
            } else {
                data_type_empty_array_bytes(dt).saturating_add(
                    usize::from(array.nulls().is_some()).saturating_mul(ARROW_BUFFER_OWNER_BYTES),
                )
            }
        }
        DataType::Utf8View => self_bytes
            .saturating_add(ARROW_ARC_HEADER_BYTES)
            .saturating_add(
                array
                    .as_string_view()
                    .data_buffers()
                    .len()
                    .saturating_mul(std::mem::size_of::<arrow_buffer::Buffer>()),
            ),
        DataType::BinaryView => self_bytes
            .saturating_add(ARROW_ARC_HEADER_BYTES)
            .saturating_add(
                array
                    .as_binary_view()
                    .data_buffers()
                    .len()
                    .saturating_mul(std::mem::size_of::<arrow_buffer::Buffer>()),
            ),
        DataType::List(_) => self_bytes.saturating_add(array_retained_object_and_container_bytes(
            array.as_list::<i32>().values().as_ref(),
        )),
        DataType::LargeList(_) => self_bytes.saturating_add(
            array_retained_object_and_container_bytes(array.as_list::<i64>().values().as_ref()),
        ),
        DataType::FixedSizeList(_, _) => self_bytes.saturating_add(
            array_retained_object_and_container_bytes(array.as_fixed_size_list().values().as_ref()),
        ),
        DataType::Map(_, _) => self_bytes.saturating_add(
            array_retained_object_and_container_bytes(array.as_map().entries()),
        ),
        DataType::Dictionary(_, val_type) => {
            let child = array.as_any_dictionary_opt().map_or_else(
                || data_type_empty_array_bytes(val_type.as_ref()),
                |d| array_retained_object_and_container_bytes(d.values().as_ref()),
            );
            self_bytes.saturating_add(child)
        }
        DataType::ListView(_) | DataType::LargeListView(_) | DataType::RunEndEncoded(_, _) => {
            data_type_empty_array_bytes(dt).saturating_add(
                usize::from(array.nulls().is_some()).saturating_mul(ARROW_BUFFER_OWNER_BYTES),
            )
        }
        _ => self_bytes,
    }
}

/// Full retained heap footprint of a materialized `RecordBatch` (actual buffer
/// capacities, concrete Arrow array structs, `ArcInner` / `Arc<Bytes>` owners,
/// and container capacities), computed in a single allocation-free pass without
/// materializing `ArrayData` trees or deduplication hash sets.
pub(super) fn columns_retained_bytes(columns: &[ArrayRef]) -> usize {
    columns.iter().fold(
        std::mem::size_of::<RecordBatch>()
            .saturating_add(vec_capacity_bytes::<ArrayRef>(columns.len())),
        |acc, col| {
            acc.saturating_add(col.get_buffer_memory_size())
                .saturating_add(array_retained_object_and_container_bytes(col.as_ref()))
        },
    )
}

pub(super) fn batch_retained_bytes(batch: &RecordBatch) -> usize {
    columns_retained_bytes(batch.columns())
}

fn interleave_output_and_workspace_bytes(
    contributing_batches: &[&StoredBatch],
    projected_col_indices: &[usize],
    row_indices: &[(usize, usize)],
    reservation: Option<&MemoryReservation>,
) -> DataFusionResult<(usize, usize)> {
    if contributing_batches.is_empty() || projected_col_indices.is_empty() || row_indices.is_empty()
    {
        return Ok((0, 0));
    }
    let est_res = reservation.map(MemoryReservation::new_empty);
    try_grow_bytes(
        est_res.as_ref(),
        contributing_batches
            .len()
            .saturating_mul(std::mem::size_of::<&dyn Array>()),
    )?;
    let mut arrays: Vec<&dyn Array> = Vec::with_capacity(contributing_batches.len());
    let ranges = SelectionRanges::SingleRows(row_indices);
    let mut total_output = 0usize;
    let mut total_workspace = 0usize;
    for &src_col_idx in projected_col_indices {
        arrays.clear();
        for batch in contributing_batches {
            arrays.push(batch.data.column(src_col_idx).as_ref());
        }
        if data_type_needs_interleave_selection_workspace(arrays[0].data_type()) {
            for &(b, r) in row_indices {
                total_workspace = total_workspace
                    .saturating_add(interleave_selection_workspace_bytes(arrays[b], r, 1));
            }
        }
        let (col_out, col_extra_ws) = interleave_col_ranges(&arrays, ranges, est_res.as_ref())?;
        total_output = total_output.saturating_add(col_out);
        total_workspace = total_workspace.saturating_add(col_extra_ws);
    }
    drop(arrays);
    drop(est_res);
    Ok((total_output, total_workspace))
}

/// Shared SSOT materializer for `VectorIndexExec` and `MemTableBruteForceVectorExec`.
///
/// Retains only `&StoredBatch` references (avoiding per-batch `RecordBatch`
/// clones and `Vec<ArrayRef>` / `Schema` allocations), interleaves only requested
/// columns directly, looks up batches via O(log B) binary search without allocating
/// `Vec<StoredBatch>`, pre-charges all transient coordinates, interleave
/// output/workspace, and Prepared Blob v2 descriptor conversions into `reservation`,
/// and reconciles `reservation` to the final batch's retained capacity.
pub(super) fn materialize_vector_rows(
    batch_store: &BatchStore,
    readable_count: usize,
    projection: Option<&[usize]>,
    output_schema: &SchemaRef,
    with_row_id: bool,
    results: Vec<(f32, u64)>,
    reservation: Option<&MemoryReservation>,
) -> DataFusionResult<Option<RecordBatch>> {
    if results.is_empty() {
        drop(results);
        shrink_reservation_to(reservation, 0);
        return Ok(None);
    }

    let visible_batch_count = readable_count.min(batch_store.len());
    if visible_batch_count == 0 {
        drop(results);
        shrink_reservation_to(reservation, 0);
        return Ok(None);
    }

    let hits_bound = results.len();
    let max_distinct_batches = hits_bound.min(visible_batch_count);
    let distances_bytes = hits_bound.saturating_mul(std::mem::size_of::<f32>());
    let row_positions_bytes = if with_row_id {
        hits_bound.saturating_mul(std::mem::size_of::<u64>())
    } else {
        0
    };
    let projected_col_count = match projection {
        Some(proj_indices) => proj_indices.len(),
        None => batch_store
            .get(0)
            .map_or(output_schema.fields().len(), |b| b.data.num_columns()),
    };
    let projected_meta_bytes = if projection.is_some() {
        batch_store
            .get(0)
            .map_or(0, |b| schema_metadata_bytes(b.data.schema().metadata()))
    } else {
        0
    };
    let projection_container_bytes = vec_capacity_bytes::<ArrayRef>(projected_col_count)
        .saturating_add(vec_capacity_bytes::<ArrayRef>(
            projected_col_count.saturating_add(2),
        ))
        .saturating_add(vec_capacity_bytes::<FieldRef>(projected_col_count).saturating_mul(2))
        .saturating_add(vec_capacity_bytes::<usize>(projected_col_count).saturating_mul(2))
        .saturating_add(projected_meta_bytes);
    let coord_bytes = hits_bound
        .saturating_mul(std::mem::size_of::<(usize, usize)>())
        .saturating_add(distances_bytes)
        .saturating_add(row_positions_bytes)
        .saturating_add(hashbrown_map_bytes::<usize, usize>(max_distinct_batches))
        .saturating_add(
            max_distinct_batches
                .saturating_mul(std::mem::size_of::<&StoredBatch>())
                .saturating_mul(3),
        )
        .saturating_add(max_distinct_batches.saturating_mul(std::mem::size_of::<&dyn Array>()))
        .saturating_add(projection_container_bytes);
    try_grow_bytes(reservation, coord_bytes)?;

    let mut row_indices = Vec::with_capacity(hits_bound);
    let mut distances = Vec::with_capacity(hits_bound);
    let mut row_positions = if with_row_id {
        Vec::with_capacity(hits_bound)
    } else {
        Vec::new()
    };
    let mut batch_indices = HashMap::new();
    let mut contributing_batches: Vec<&StoredBatch> = Vec::new();

    for &(distance, pos) in &results {
        let Some((batch_id, stored)) = find_visible_batch(batch_store, visible_batch_count, pos)
        else {
            continue;
        };

        let batch_index = match batch_indices.entry(batch_id) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let batch_index = contributing_batches.len();
                contributing_batches.push(stored);
                *entry.insert(batch_index)
            }
        };

        row_indices.push((batch_index, (pos - stored.row_offset) as usize));
        distances.push(distance);
        if with_row_id {
            row_positions.push(pos);
        }
    }

    // Release caller's `results` buffer now that coordinates are extracted.
    drop(results);
    shrink_reservation_to(reservation, coord_bytes);

    let Some(&first) = contributing_batches.first() else {
        shrink_reservation_to(reservation, 0);
        return Ok(None);
    };

    let (projected_schema, projected_col_indices): (SchemaRef, Vec<usize>) = match projection {
        Some(proj_indices) => (
            Arc::new(first.data.schema().project(proj_indices)?),
            proj_indices.to_vec(),
        ),
        None => (first.data.schema(), (0..first.data.num_columns()).collect()),
    };

    let mut final_columns = if projected_col_indices.is_empty() {
        drop(contributing_batches);
        drop(batch_indices);
        drop(row_indices);
        shrink_reservation_to(
            reservation,
            distances_bytes.saturating_add(row_positions_bytes),
        );
        Vec::new()
    } else {
        let output_bytes_est = if reservation.is_some() {
            let (out_bytes, ws_bytes) = interleave_output_and_workspace_bytes(
                &contributing_batches,
                &projected_col_indices,
                &row_indices,
                reservation,
            )?;
            try_grow_bytes(reservation, out_bytes.saturating_add(ws_bytes))?;
            out_bytes
        } else {
            0
        };
        let mut interleaved_columns: Vec<ArrayRef> =
            Vec::with_capacity(projected_col_indices.len());
        let mut chunks: Vec<&dyn Array> = Vec::with_capacity(contributing_batches.len());
        for &src_col_idx in &projected_col_indices {
            chunks.clear();
            for batch in &contributing_batches {
                chunks.push(batch.data.column(src_col_idx).as_ref());
            }
            interleaved_columns.push(interleave(&chunks, &row_indices)?);
        }
        drop(chunks);
        let mut interleaved = RecordBatch::try_new(projected_schema, interleaved_columns)?;
        drop(contributing_batches);
        drop(batch_indices);
        drop(row_indices);
        shrink_reservation_to(
            reservation,
            output_bytes_est
                .saturating_add(projection_container_bytes)
                .saturating_add(distances_bytes)
                .saturating_add(row_positions_bytes),
        );

        if batch_has_prepared_blob(&interleaved) {
            let blob_desc_bytes = if reservation.is_some() {
                let bytes = estimate_prepared_blob_descriptor_bytes(&interleaved);
                try_grow_bytes(reservation, bytes)?;
                bytes
            } else {
                0
            };
            interleaved = scan_record_batch(&interleaved)?;
            if blob_desc_bytes > 0 {
                shrink_reservation_to(
                    reservation,
                    batch_retained_bytes(&interleaved)
                        .saturating_add(projection_container_bytes)
                        .saturating_add(distances_bytes)
                        .saturating_add(row_positions_bytes),
                );
            }
        }

        if projection.is_some() {
            let projected_indices: Vec<usize> = (0..interleaved.num_columns()).collect();
            take_projected_columns(
                interleaved.columns(),
                interleaved.schema().fields(),
                &projected_indices,
                output_schema.as_ref(),
                distances.len(),
            )?
        } else {
            interleaved.columns().to_vec()
        }
    };

    final_columns.push(Arc::new(Float32Array::from(distances)));

    if with_row_id {
        final_columns.push(Arc::new(UInt64Array::from(row_positions)));
    }

    let batch = RecordBatch::try_new(output_schema.clone(), final_columns)?;
    if reservation.is_some() {
        try_resize_bytes(reservation, batch_retained_bytes(&batch))?;
    }
    Ok(Some(batch))
}

/// ExecutionPlan node that answers a vector search from the memtable index
/// planning chose, with MVCC visibility.
pub struct VectorIndexExec {
    batch_store: Arc<BatchStore>,
    indexes: Arc<IndexStore>,
    query: VectorQuery,
    readable_count: usize,
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// Whether to include _rowid column (row position) in output.
    with_row_id: bool,
    /// Whether this vector scan deduplicates by primary key (passing the
    /// complete `SupersededLog` to override-aware indexes; raw scans leave this
    /// `false` so superseded rows are retained).
    dedup_pk: bool,
}

impl Debug for VectorIndexExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("VectorIndexExec");
        debug
            .field("column", &self.query.column)
            .field("k", &self.query.k);
        if let Some(ef) = self.query.ef {
            debug.field("ef", &ef);
        }
        if let Some(refine) = self.query.refine_factor {
            debug.field("refine_factor", &refine);
        }
        if let Some(metric) = &self.query.distance_type {
            debug.field("distance_type", metric);
        }
        debug.field("readable_count", &self.readable_count);
        debug.field("with_row_id", &self.with_row_id);
        debug.finish()
    }
}

impl VectorIndexExec {
    /// Create a new VectorIndexExec.
    ///
    /// # Arguments
    ///
    /// * `batch_store` - Lock-free batch store containing data
    /// * `indexes` - The memtable's indexes, one of which answers `query`
    /// * `query` - Vector query parameters
    /// * `readable_count` - Exclusive count of batch positions this scan may read
    /// * `projection` - Optional column indices to project
    /// * `base_schema` - Schema after projection (will add _distance column, and _rowid if with_row_id)
    /// * `with_row_id` - Whether to include _rowid column (row position)
    pub fn new(
        batch_store: Arc<BatchStore>,
        indexes: Arc<IndexStore>,
        query: VectorQuery,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        base_schema: SchemaRef,
        with_row_id: bool,
    ) -> Result<Self> {
        let column = &query.column;
        if indexes
            .index_answering(column, &query.mem_query()?)
            .is_none()
        {
            return Err(Error::invalid_input(format!(
                "no index on column '{column}' answers this vector search"
            )));
        }

        // Build output schema: base fields + _distance + optional _rowid
        let mut fields: Vec<Field> = base_schema
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields.push(Field::new(DISTANCE_COLUMN, DataType::Float32, true));
        if with_row_id {
            fields.push(Field::new(lance_core::ROW_ID, DataType::UInt64, true));
        }
        let output_schema = Arc::new(Schema::new(fields));

        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(output_schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        Ok(Self {
            batch_store,
            indexes,
            query,
            readable_count,
            projection,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            with_row_id,
            dedup_pk: false,
        })
    }

    /// Enable primary-key deduplication filtering during indexed vector search.
    pub(crate) fn with_dedup_pk(mut self, dedup_pk: bool) -> Self {
        self.dedup_pk = dedup_pk;
        self
    }

    #[cfg(test)]
    fn materialize_rows(&self, results: &[(f32, u64)]) -> DataFusionResult<Vec<RecordBatch>> {
        materialize_vector_rows(
            &self.batch_store,
            self.readable_count,
            self.projection.as_deref(),
            &self.output_schema,
            self.with_row_id,
            results.to_vec(),
            None,
        )
        .map(|opt| opt.into_iter().collect())
    }
}

/// Lazy single-batch stream for [`VectorIndexExec`] that defers all index
/// search and row materialization until the first poll and releases its
/// `MemoryReservation` deterministically on yield, error, or early drop.
struct VectorIndexStream {
    batch_store: Arc<BatchStore>,
    indexes: Arc<IndexStore>,
    query: VectorQuery,
    readable_count: usize,
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    with_row_id: bool,
    dedup_pk: bool,
    memory_pool: Arc<dyn MemoryPool>,
    done: bool,
}

impl VectorIndexStream {
    /// Estimate transient search scratch bytes for `index` before executing the
    /// search under a bounded `MemoryPool`.
    fn estimate_search_scratch_bytes(
        &self,
        index: &Arc<dyn crate::dataset::mem_wal::index::MemIndex>,
        max_readable_row: u64,
    ) -> usize {
        let ef_actual = self
            .query
            .ef
            .unwrap_or(self.query.k.max(HNSW_DEFAULT_SEARCH_EF))
            .max(self.query.k);
        if let Some(hnsw) = (index.as_ref() as &dyn Any).downcast_ref::<HnswMemIndex>() {
            // HNSW searches the published graph before filtering `row_id <= max_readable_row`,
            // and concurrent inserts are bounded by `hnsw.capacity()`.
            let max_graph_nodes = hnsw
                .capacity()
                .max(hnsw.len())
                .max(self.batch_store.total_rows())
                .max((max_readable_row as usize).saturating_add(1));
            let ef_capped = ef_actual.min(max_graph_nodes);
            let visited_words = max_graph_nodes
                .div_ceil(usize::BITS as usize)
                .saturating_mul(std::mem::size_of::<usize>());
            let visited_touched = max_graph_nodes
                .checked_next_power_of_two()
                .unwrap_or(usize::MAX / 4)
                .saturating_mul(std::mem::size_of::<u32>());
            let candidates_heap = max_graph_nodes
                .max(ef_capped)
                .checked_next_power_of_two()
                .unwrap_or(usize::MAX / 8)
                .saturating_mul(std::mem::size_of::<(u32, f32)>());
            let result_vecs = ef_capped.saturating_mul(8 + 16 + 16).saturating_add(
                self.query
                    .k
                    .min(ef_capped)
                    .saturating_mul(std::mem::size_of::<RankedMatch>()),
            );
            let f16_coercion = hnsw.dim().saturating_mul(std::mem::size_of::<u16>());
            visited_words
                .saturating_add(visited_touched)
                .saturating_add(candidates_heap)
                .saturating_add(result_vecs)
                .saturating_add(f16_coercion)
        } else {
            // Baseline floor for non-HNSW MemIndex plugins; plugins with
            // independent search parameters (e.g. uncapped config refine_factor)
            // coordinate plugin-specific search-scratch admission externally
            // while relying on shared exact materialization here.
            let query_dim = self.query.query_vector.len();
            let total_rows = self
                .batch_store
                .total_rows()
                .max((max_readable_row as usize).saturating_add(1));
            query_dim
                .saturating_mul(16)
                .saturating_add(ef_actual.saturating_mul(48))
                .saturating_add(self.query.k.saturating_mul(48))
                .saturating_add(total_rows.div_ceil(8))
        }
    }

    fn query_index_with_memory(
        &self,
        reservation: Option<&MemoryReservation>,
    ) -> DataFusionResult<Vec<(f32, u64)>> {
        let Some(max_readable_row) = self.batch_store.max_visible_row(self.readable_count) else {
            return Ok(vec![]);
        };
        let query = self.query.mem_query().map_err(unwrap_lance_error)?;
        let column = &self.query.column;
        let index = self
            .indexes
            .index_answering(column, &query)
            .ok_or_else(|| {
                unwrap_lance_error(Error::internal(format!(
                    "no index on '{column}' answers the vector search planning routed to it"
                )))
            })?;

        if reservation.is_some() {
            let search_bytes = self.estimate_search_scratch_bytes(&index, max_readable_row);
            try_grow_bytes(reservation, search_bytes)?;
        }

        let superseded = self.dedup_pk.then(|| self.indexes.superseded_log());
        let Some(MemMatches::Ranked(matches)) = index
            .search_with_superseded_opt(&query, &SearchContext::new(max_readable_row), superseded)
            .map_err(unwrap_lance_error)?
        else {
            return Err(unwrap_lance_error(Error::internal(format!(
                "the index on '{column}' accepted a vector search, then did not answer it"
            ))));
        };

        // A row past the readable count may still fail its append.
        let mut results: Vec<(f32, u64)> = matches
            .into_iter()
            .filter(|m| m.position <= max_readable_row)
            .map(|m| (m.score, m.position))
            .collect();

        if self.query.distance_lower_bound.is_some() || self.query.distance_upper_bound.is_some() {
            results.retain(|&(dist, _)| {
                let above_lower = self.query.distance_lower_bound.is_none_or(|lb| dist >= lb);
                let below_upper = self.query.distance_upper_bound.is_none_or(|ub| dist < ub);
                above_lower && below_upper
            });
        }

        results.truncate(self.query.k);
        shrink_reservation_to(
            reservation,
            results
                .capacity()
                .saturating_mul(std::mem::size_of::<(f32, u64)>()),
        );
        Ok(results)
    }
}

impl Stream for VectorIndexStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        self.done = true;

        let res = register_vector_memory(&self.memory_pool, "VectorIndexExec");
        let results = match self.query_index_with_memory(res.as_ref()) {
            Ok(results) => results,
            Err(err) => {
                drop(res);
                return Poll::Ready(Some(Err(err)));
            }
        };
        let outcome = materialize_vector_rows(
            &self.batch_store,
            self.readable_count,
            self.projection.as_deref(),
            &self.output_schema,
            self.with_row_id,
            results,
            res.as_ref(),
        );
        drop(res);
        match outcome {
            Ok(Some(batch)) => Poll::Ready(Some(Ok(batch))),
            Ok(None) => Poll::Ready(None),
            Err(err) => Poll::Ready(Some(Err(err))),
        }
    }
}

impl RecordBatchStream for VectorIndexStream {
    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }
}

impl DisplayAs for VectorIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "VectorIndexExec: column={}, k={}",
                    self.query.column, self.query.k
                )?;
                if let Some(ef) = self.query.ef {
                    write!(f, ", ef={}", ef)?;
                }
                write!(f, ", with_row_id={}", self.with_row_id)
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "VectorIndexExec\ncolumn={}\nk={}",
                    self.query.column, self.query.k
                )?;
                if let Some(ef) = self.query.ef {
                    write!(f, "\nef={}", ef)?;
                }
                write!(f, "\nwith_row_id={}", self.with_row_id)
            }
        }
    }
}

impl ExecutionPlan for VectorIndexExec {
    fn name(&self) -> &str {
        "VectorIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(datafusion::error::DataFusionError::Internal(
                "VectorIndexExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        Ok(Box::pin(VectorIndexStream {
            batch_store: self.batch_store.clone(),
            indexes: self.indexes.clone(),
            query: self.query.clone(),
            readable_count: self.readable_count,
            projection: self.projection.clone(),
            output_schema: self.output_schema.clone(),
            with_row_id: self.with_row_id,
            dedup_pk: self.dedup_pk,
            memory_pool: context.memory_pool().clone(),
            done: false,
        }))
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DataFusionResult<Arc<Statistics>> {
        let visible_rows = self
            .batch_store
            .max_visible_row(self.readable_count)
            .map_or(0, |row| row as usize + 1);
        Ok(Arc::new(Statistics {
            // Visibility and filtering may leave fewer than k results.
            num_rows: Precision::Inexact(self.query.k.min(visible_rows)),
            total_byte_size: Precision::Absent,
            column_statistics: Statistics::unknown_column(&self.schema()),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        true // Vector search naturally supports limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
    use arrow_array::{
        Array, FixedSizeListArray, Int32Array, RecordBatchOptions, StringArray, StructArray,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::Fields;
    use futures::TryStreamExt;
    use lance_linalg::distance::DistanceType;

    use crate::dataset::mem_wal::index::{
        FlushContext, FlushOutcome, MemIndex, MemQuery, RankedMatch, RowPosition, VectorMemQuery,
    };

    // Note: additional end-to-end tests for VectorIndexExec live next to the
    // in-memory HNSW index in `dataset/mem_wal/index/hnsw.rs`.

    #[derive(Debug)]
    struct StubVectorIndex {
        columns: Vec<String>,
        matches: Vec<RankedMatch>,
    }

    impl StubVectorIndex {
        fn new(column: &str, matches: Vec<RankedMatch>) -> Self {
            Self {
                columns: vec![column.to_string()],
                matches,
            }
        }
    }

    #[lance_derive::async_trait]
    impl MemIndex for StubVectorIndex {
        fn columns(&self) -> &[String] {
            &self.columns
        }

        fn can_answer(&self, query: &dyn MemQuery) -> bool {
            query.as_any().is::<VectorMemQuery>()
        }

        fn insert(&self, _batch: &RecordBatch, _row_offset: RowPosition) -> Result<()> {
            Ok(())
        }

        fn resident_bytes(&self) -> usize {
            0
        }

        fn search(&self, query: &dyn MemQuery, _ctx: &SearchContext) -> Result<Option<MemMatches>> {
            if !query.as_any().is::<VectorMemQuery>() {
                return Ok(None);
            }
            Ok(Some(MemMatches::Ranked(self.matches.clone())))
        }

        async fn flush(&self, _ctx: &FlushContext<'_>) -> Result<FlushOutcome> {
            Err(Error::internal("stub vector index does not flush"))
        }
    }

    fn vector_query(column: &str, query: [f32; 2], k: usize) -> VectorQuery {
        VectorQuery {
            column: column.to_string(),
            query_vector: Arc::new(Float32Array::from(query.to_vec())),
            k,
            nprobes: 1,
            maximum_nprobes: None,
            distance_type: Some(DistanceType::L2),
            ef: None,
            refine_factor: None,
            distance_lower_bound: None,
            distance_upper_bound: None,
        }
    }

    fn make_id_vec_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
        ]))
    }

    fn make_id_vec_batch(schema: &SchemaRef, ids: &[i32], vectors: &[[f32; 2]]) -> RecordBatch {
        let id_array = Arc::new(Int32Array::from(ids.to_vec())) as Arc<dyn Array>;
        let values: Vec<f32> = vectors.iter().flat_map(|v| v.iter().copied()).collect();
        let inner = Arc::new(Float32Array::from(values));
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_array = Arc::new(FixedSizeListArray::try_new(item, 2, inner, None).unwrap());
        RecordBatch::try_new(schema.clone(), vec![id_array, vec_array]).unwrap()
    }

    fn make_stub_indexes(column: &str, matches: Vec<RankedMatch>) -> Arc<IndexStore> {
        let mut store = IndexStore::new();
        store.add_index(
            "vec_idx".to_string(),
            Arc::new(StubVectorIndex::new(column, matches)),
        );
        Arc::new(store)
    }

    #[test]
    fn test_distance_column_name() {
        assert_eq!(DISTANCE_COLUMN, "_distance");
    }

    #[tokio::test]
    async fn test_materialize_rows_preserves_cross_batch_order_ties_and_duplicates() {
        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(8));

        // Batch 0: rows 0..2, Batch 1: empty (rows 2..2), Batch 2: rows 2..4, Batch 3: rows 4..6
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[10, 11],
                &[[1.0, 0.0], [2.0, 0.0]],
            ))
            .unwrap();
        batch_store
            .append(make_id_vec_batch(&schema, &[], &[]))
            .unwrap();
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[20, 21],
                &[[3.0, 0.0], [4.0, 0.0]],
            ))
            .unwrap();
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[30, 31],
                &[[5.0, 0.0], [6.0, 0.0]],
            ))
            .unwrap();

        // Interleaved across batches (B2 -> B0 -> B3 -> B0 -> B2(repeat) -> B3 -> B2)
        // with equal-distance ties ordered differently from row_position and a duplicate pos.
        let ranked = vec![
            RankedMatch::new(3, 0.1),
            RankedMatch::new(0, 0.2),
            RankedMatch::new(5, 0.2),
            RankedMatch::new(1, 0.2),
            RankedMatch::new(3, 0.3),
            RankedMatch::new(4, 0.4),
            RankedMatch::new(2, 0.5),
        ];
        let indexes = make_stub_indexes("vector", ranked);
        let exec = VectorIndexExec::new(
            batch_store,
            indexes,
            vector_query("vector", [0.0, 0.0], 7),
            4,
            None,
            schema,
            true,
        )
        .unwrap();

        let batches: Vec<RecordBatch> = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values(),
            &[21, 10, 31, 11, 21, 30, 20]
        );
        assert_eq!(
            batch[DISTANCE_COLUMN]
                .as_primitive::<Float32Type>()
                .values(),
            &[0.1, 0.2, 0.2, 0.2, 0.3, 0.4, 0.5]
        );
        assert_eq!(
            batch[lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values(),
            &[3, 0, 5, 1, 3, 4, 2]
        );
    }

    #[rstest::rstest]
    #[case::without_row_id(false)]
    #[case::with_row_id(true)]
    fn test_materialize_rows_projection_nested_struct_and_duplicates(#[case] with_row_id: bool) {
        let full_meta_fields: Fields = vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, false),
        ]
        .into();
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
            Field::new("meta", DataType::Struct(full_meta_fields.clone()), true),
        ]));

        let make_batch = |ids: &[i32], a_vals: &[i32], b_vals: &[&str], valid: &[bool]| {
            let id_col = Arc::new(Int32Array::from(ids.to_vec())) as Arc<dyn Array>;
            let vec_values: Vec<f32> = ids.iter().flat_map(|&id| [id as f32, 0.0]).collect();
            let vec_col = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec_values)),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let meta_col = Arc::new(
                StructArray::try_new(
                    full_meta_fields.clone(),
                    vec![
                        Arc::new(Int32Array::from(a_vals.to_vec())) as Arc<dyn Array>,
                        Arc::new(StringArray::from(b_vals.to_vec())) as Arc<dyn Array>,
                    ],
                    Some(NullBuffer::from(valid.to_vec())),
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            RecordBatch::try_new(source_schema.clone(), vec![id_col, vec_col, meta_col]).unwrap()
        };

        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store
            .append(make_batch(
                &[10, 11],
                &[100, 101],
                &["x", "y"],
                &[true, false],
            ))
            .unwrap();
        batch_store
            .append(make_batch(
                &[20, 21],
                &[200, 201],
                &["p", "q"],
                &[false, true],
            ))
            .unwrap();

        let narrowed_meta_fields: Fields = vec![Field::new("a", DataType::Int32, false)].into();
        let base_schema = Arc::new(Schema::new(vec![
            Field::new("meta", DataType::Struct(narrowed_meta_fields), true),
            Field::new("id", DataType::Int32, false),
        ]));
        let exec = VectorIndexExec::new(
            batch_store.clone(),
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 4),
            2,
            Some(vec![2, 0]),
            base_schema,
            with_row_id,
        )
        .unwrap();

        let hits = [(0.1, 3), (0.2, 1), (0.3, 2), (0.4, 0)];
        let batches = exec.materialize_rows(&hits).unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_columns(), if with_row_id { 4 } else { 3 });
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values(),
            &[21, 11, 20, 10]
        );
        let meta = batch["meta"].as_struct();
        assert_eq!(meta.num_columns(), 1);
        assert!(!meta.is_null(0));
        assert!(meta.is_null(1));
        assert!(meta.is_null(2));
        assert!(!meta.is_null(3));
        let a_col = meta.column(0).as_primitive::<Int32Type>();
        assert_eq!(a_col.value(0), 201);
        assert_eq!(a_col.value(3), 100);
        assert_eq!(
            batch[DISTANCE_COLUMN]
                .as_primitive::<Float32Type>()
                .values(),
            &[0.1, 0.2, 0.3, 0.4]
        );
        if with_row_id {
            assert_eq!(
                batch[lance_core::ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values(),
                &[3, 1, 2, 0]
            );
        }

        // Duplicate projection indices ([0, 0]) also preserve order without panicking.
        let dup_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("id", DataType::Int32, false),
        ]));
        let dup_exec = VectorIndexExec::new(
            batch_store,
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 2),
            2,
            Some(vec![0, 0]),
            dup_schema,
            false,
        )
        .unwrap();
        let dup_batches = dup_exec.materialize_rows(&[(0.1, 2), (0.2, 0)]).unwrap();
        assert_eq!(dup_batches.len(), 1);
        assert_eq!(
            dup_batches[0]
                .column(0)
                .as_primitive::<Int32Type>()
                .values(),
            &[20, 10]
        );
        assert_eq!(
            dup_batches[0]
                .column(1)
                .as_primitive::<Int32Type>()
                .values(),
            &[20, 10]
        );
    }

    #[rstest::rstest]
    #[case::distance_only(false)]
    #[case::distance_and_row_id(true)]
    fn test_materialize_rows_zero_column_projection_and_zero_column_batches(
        #[case] with_row_id: bool,
    ) {
        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[1, 2],
                &[[0.0, 0.0], [1.0, 0.0]],
            ))
            .unwrap();
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[3, 4],
                &[[2.0, 0.0], [3.0, 0.0]],
            ))
            .unwrap();

        let empty_schema = Arc::new(Schema::empty());
        let exec = VectorIndexExec::new(
            batch_store,
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 3),
            2,
            Some(vec![]),
            empty_schema.clone(),
            with_row_id,
        )
        .unwrap();

        let batches = exec
            .materialize_rows(&[(0.1, 3), (0.2, 0), (0.3, 2)])
            .unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.num_columns(), if with_row_id { 2 } else { 1 });
        assert_eq!(
            batch[DISTANCE_COLUMN]
                .as_primitive::<Float32Type>()
                .values(),
            &[0.1, 0.2, 0.3]
        );
        if with_row_id {
            assert_eq!(
                batch[lance_core::ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values(),
                &[3, 0, 2]
            );
        }

        // Nonempty zero-column stored batches with projection = None.
        let zero_col_store = Arc::new(BatchStore::with_capacity(4));
        for rows in [2usize, 2usize] {
            let batch = RecordBatch::try_new_with_options(
                empty_schema.clone(),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )
            .unwrap();
            zero_col_store.append(batch).unwrap();
        }
        let zero_col_exec = VectorIndexExec::new(
            zero_col_store,
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 3),
            2,
            None,
            empty_schema,
            with_row_id,
        )
        .unwrap();
        let zero_batches = zero_col_exec
            .materialize_rows(&[(0.5, 2), (0.6, 1), (0.7, 3)])
            .unwrap();
        assert_eq!(zero_batches.len(), 1);
        assert_eq!(zero_batches[0].num_rows(), 3);
        assert_eq!(
            zero_batches[0][DISTANCE_COLUMN]
                .as_primitive::<Float32Type>()
                .values(),
            &[0.5, 0.6, 0.7]
        );
        if with_row_id {
            assert_eq!(
                zero_batches[0][lance_core::ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values(),
                &[2, 1, 3]
            );
        }
    }

    #[test]
    fn test_materialize_rows_empty_unreadable_and_out_of_bounds_positions() {
        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[10, 11],
                &[[0.0, 0.0], [1.0, 0.0]],
            ))
            .unwrap();
        batch_store
            .append(make_id_vec_batch(
                &schema,
                &[20, 21],
                &[[2.0, 0.0], [3.0, 0.0]],
            ))
            .unwrap();

        // readable_count = 0 returns empty even for non-empty results.
        let hidden_exec = VectorIndexExec::new(
            batch_store.clone(),
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 4),
            0,
            None,
            schema.clone(),
            true,
        )
        .unwrap();
        assert!(
            hidden_exec
                .materialize_rows(&[(0.1, 0)])
                .unwrap()
                .is_empty()
        );

        // readable_count = 1 hides batch 1 (positions 2..4); u64::MAX and out-of-bounds are skipped.
        let exec = VectorIndexExec::new(
            batch_store,
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 4),
            1,
            None,
            schema,
            true,
        )
        .unwrap();
        assert!(exec.materialize_rows(&[]).unwrap().is_empty());
        assert!(
            exec.materialize_rows(&[(0.1, 2), (0.2, u64::MAX)])
                .unwrap()
                .is_empty()
        );

        let mixed = exec
            .materialize_rows(&[(0.1, u64::MAX), (0.2, 1), (0.3, 2), (0.4, 0)])
            .unwrap();
        assert_eq!(mixed.len(), 1);
        assert_eq!(
            mixed[0]["id"].as_primitive::<Int32Type>().values(),
            &[11, 10]
        );
        assert_eq!(
            mixed[0][DISTANCE_COLUMN]
                .as_primitive::<Float32Type>()
                .values(),
            &[0.2, 0.4]
        );
        assert_eq!(
            mixed[0][lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values(),
            &[1, 0]
        );
    }

    #[test]
    fn test_materialize_rows_invalid_projection_returns_error() {
        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(2));
        batch_store
            .append(make_id_vec_batch(&schema, &[1], &[[0.0, 0.0]]))
            .unwrap();

        let exec = VectorIndexExec::new(
            batch_store,
            make_stub_indexes("vector", vec![]),
            vector_query("vector", [0.0, 0.0], 1),
            1,
            Some(vec![99]),
            schema,
            false,
        )
        .unwrap();

        assert!(exec.materialize_rows(&[(0.0, 0)]).is_err());
    }

    #[tokio::test]
    async fn test_vector_index_exec_multi_batch_hnsw_order() {
        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let mut indexes = IndexStore::new();
        indexes.add_hnsw(
            "vec_hnsw".to_string(),
            1,
            "vector".to_string(),
            DistanceType::L2,
            16,
            8,
        );
        let indexes = Arc::new(indexes);

        // Interleaved L2^2 distances from [0.0, 0.0] across 3 batches:
        // pos 0 (id=100, b0): 0.25, pos 1 (id=101, b0): 4.00
        // pos 2 (id=200, b1): 0.01, pos 3 (id=201, b1): 2.25
        // pos 4 (id=300, b2): 0.09, pos 5 (id=301, b2): 1.00
        let b0 = make_id_vec_batch(&schema, &[100, 101], &[[0.5, 0.0], [2.0, 0.0]]);
        let b1 = make_id_vec_batch(&schema, &[200, 201], &[[0.1, 0.0], [1.5, 0.0]]);
        let b2 = make_id_vec_batch(&schema, &[300, 301], &[[0.3, 0.0], [1.0, 0.0]]);

        indexes.insert(&b0, 0).unwrap();
        batch_store.append(b0).unwrap();
        indexes.insert(&b1, 2).unwrap();
        batch_store.append(b1).unwrap();
        indexes.insert(&b2, 4).unwrap();
        batch_store.append(b2).unwrap();

        let id_only_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let exec = VectorIndexExec::new(
            batch_store,
            indexes,
            vector_query("vector", [0.0, 0.0], 6),
            3,
            Some(vec![0]),
            id_only_schema,
            true,
        )
        .unwrap();

        let batches: Vec<RecordBatch> = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values(),
            &[200, 300, 100, 301, 201, 101]
        );
        assert_eq!(
            batch[lance_core::ROW_ID]
                .as_primitive::<UInt64Type>()
                .values(),
            &[2, 4, 0, 5, 3, 1]
        );
        let distances = batch[DISTANCE_COLUMN]
            .as_primitive::<Float32Type>()
            .values();
        let expected_distances = [0.01f32, 0.09, 0.25, 1.0, 2.25, 4.0];
        assert_eq!(distances.len(), expected_distances.len());
        for (actual, expected) in distances.iter().zip(expected_distances) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "expected distance {expected}, got {actual}"
            );
        }
        assert!(distances.windows(2).all(|w| w[0] <= w[1]));
    }

    use super::super::test_support::{
        TestCustomBudgetError, TestCustomBudgetPool, task_ctx_with_pool,
    };

    fn make_prepared_uri_blob_batch(
        rows: usize,
        uri_len: usize,
    ) -> (SchemaRef, Field, RecordBatch) {
        use lance_table_runtime::blob::{
            BlobDescriptor, BlobDescriptorArrayBuilder, prepared_blob_batch_to_descriptors,
        };

        let ids: Vec<i32> = (0..rows as i32).collect();
        let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32 * 0.001, 0.0]).collect();
        let vec_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec_vals)),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;

        let uri = format!("s3://bucket/{}", "a".repeat(uri_len - 12));
        assert_eq!(uri.len(), uri_len);
        let mut builder = BlobDescriptorArrayBuilder::new("blob");
        for _ in 0..rows {
            builder
                .push(BlobDescriptor::External {
                    base_id: 0,
                    uri: uri.clone(),
                    offset: 0,
                    size: 16,
                })
                .unwrap();
        }
        let (prepared_field, blob_struct) = builder.finish().unwrap().into_parts();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
            prepared_field,
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), vec_arr, blob_struct],
        )
        .unwrap();
        let sample_desc = prepared_blob_batch_to_descriptors(&batch.slice(0, 1)).unwrap();
        let desc_field = sample_desc.schema().field(2).as_ref().clone();
        (schema, desc_field, batch)
    }

    #[tokio::test]
    async fn test_vector_index_exec_wide_projected_refusal_and_narrow_success() {
        use arrow_array::LargeBinaryArray;
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
            Field::new("payload", DataType::LargeBinary, false),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let payload_bytes = vec![0xABu8; 64 * 1024];
        for b in 0..4 {
            let ids: Vec<i32> = (0..16).map(|i| b * 16 + i).collect();
            let vec_vals: Vec<f32> = ids.iter().flat_map(|&id| [id as f32, 0.0]).collect();
            let vec_arr = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec_vals)),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let payloads = Arc::new(LargeBinaryArray::from(vec![payload_bytes.as_slice(); 16]))
                as Arc<dyn Array>;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(ids)), vec_arr, payloads],
            )
            .unwrap();
            batch_store.append(batch).unwrap();
        }

        let ranked: Vec<RankedMatch> = (0..32u64)
            .map(|pos| RankedMatch::new(pos, pos as f32 * 0.1))
            .collect();
        let indexes = make_stub_indexes("vector", ranked);

        // Wide projection (32 * 64 KiB = 2 MiB) refused cleanly under a 512 KiB pool.
        let wide_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let wide_exec = VectorIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            vector_query("vector", [0.0, 0.0], 32),
            4,
            None,
            schema,
            false,
        )
        .unwrap();
        let err = wide_exec
            .execute(0, task_ctx_with_pool(wide_pool.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got {err:?}"
        );
        assert_eq!(wide_pool.reserved(), 0);

        // Narrow projection (id only) over the same wide table succeeds under the same 512 KiB pool.
        let narrow_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let narrow_exec = VectorIndexExec::new(
            batch_store,
            indexes,
            vector_query("vector", [0.0, 0.0], 32),
            4,
            Some(vec![0]),
            narrow_schema,
            true,
        )
        .unwrap();
        let batches: Vec<RecordBatch> = narrow_exec
            .execute(0, task_ctx_with_pool(wide_pool.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 32);
        assert_eq!(wide_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_vector_index_exec_prepared_blob_9mib_success_and_5mib_refusal() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        let rows = 4097;
        let (_schema, desc_blob_field, batch) = make_prepared_uri_blob_batch(rows, 900);
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store.append(batch).unwrap();

        let ranked: Vec<RankedMatch> = (0..rows as u64)
            .map(|pos| RankedMatch::new(pos, pos as f32 * 0.001))
            .collect();
        let indexes = make_stub_indexes("vector", ranked);

        let desc_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            desc_blob_field,
        ]));

        // Live interleaved + descriptor URI buffers require ~7.6 MiB -> 5 MiB refuses cleanly.
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(5 * 1024 * 1024));
        let exec = VectorIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            vector_query("vector", [0.0, 0.0], rows),
            1,
            Some(vec![0, 2]),
            desc_schema.clone(),
            false,
        )
        .unwrap();
        let err = exec
            .execute(0, task_ctx_with_pool(tight_pool.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got {err:?}"
        );
        assert_eq!(tight_pool.reserved(), 0);

        // Under a 9 MiB pool, exact URI pre-sizing succeeds cleanly (previously doubled to ~11.3 MiB).
        let ok_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(9 * 1024 * 1024));
        let batches: Vec<RecordBatch> = exec
            .execute(0, task_ctx_with_pool(ok_pool.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), rows);
        assert_eq!(ok_pool.reserved(), 0);

        // Nested List<PreparedBlob> also accounts for descriptor conversion recursively.
        let list_rows = 2048;
        let (prepared_schema, nested_desc_field, prepared_batch) =
            make_prepared_uri_blob_batch(list_rows, 900);
        let prepared_item_field = Arc::new(prepared_schema.field(2).as_ref().clone());
        let list_offsets: Vec<i32> = (0..=list_rows as i32).collect();
        let list_arr = Arc::new(arrow_array::ListArray::new(
            prepared_item_field.clone(),
            arrow_buffer::OffsetBuffer::new(list_offsets.into()),
            prepared_batch.column(2).clone(),
            None,
        )) as Arc<dyn Array>;
        let nested_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            prepared_schema.field(1).as_ref().clone(),
            Field::new("blobs", DataType::List(prepared_item_field), true),
        ]));
        let nested_batch = RecordBatch::try_new(
            nested_schema,
            vec![
                prepared_batch.column(0).clone(),
                prepared_batch.column(1).clone(),
                list_arr,
            ],
        )
        .unwrap();
        let nested_store = Arc::new(BatchStore::with_capacity(2));
        nested_store.append(nested_batch).unwrap();
        let nested_ranked: Vec<RankedMatch> = (0..list_rows as u64)
            .map(|pos| RankedMatch::new(pos, pos as f32 * 0.001))
            .collect();
        let nested_indexes = make_stub_indexes("vector", nested_ranked);
        let nested_desc_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("blobs", DataType::List(Arc::new(nested_desc_field)), true),
        ]));
        let nested_exec = VectorIndexExec::new(
            nested_store,
            nested_indexes,
            vector_query("vector", [0.0, 0.0], list_rows),
            1,
            Some(vec![0, 2]),
            nested_desc_schema,
            false,
        )
        .unwrap();
        let nested_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let nested_err = nested_exec
            .execute(0, task_ctx_with_pool(nested_tight.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            matches!(nested_err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted on nested List<PreparedBlob>, got {nested_err:?}"
        );
        assert_eq!(nested_tight.reserved(), 0);
    }

    #[tokio::test]
    async fn test_vector_index_exec_utf8_view_backing_buffer_refusal_and_custom_error_identity() {
        use arrow_array::StringViewArray;
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ),
            Field::new("text", DataType::Utf8View, false),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        // Build a Utf8View batch backed by a single 1 MiB data buffer; selecting row 0
        // retains the entire 1 MiB buffer via `interleave_views`.
        let rows = 1024;
        let ids: Vec<i32> = (0..rows as i32).collect();
        let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32, 0.0]).collect();
        let vec_arr = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec_vals)),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let big_buf = arrow_buffer::Buffer::from_vec(vec![b'x'; rows * 1024]);
        let prefix = u32::from_le_bytes(*b"xxxx") as u128;
        let view_words: Vec<u128> = (0..rows)
            .map(|i| 1024u128 | (prefix << 32) | (((i * 1024) as u128) << 96))
            .collect();
        let views =
            Arc::new(StringViewArray::try_new(view_words.into(), vec![big_buf], None).unwrap())
                as Arc<dyn Array>;
        batch_store
            .append(
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from(ids)), vec_arr, views],
                )
                .unwrap(),
            )
            .unwrap();

        let indexes = make_stub_indexes("vector", vec![RankedMatch::new(0, 0.0)]);
        let exec = VectorIndexExec::new(
            batch_store,
            indexes,
            vector_query("vector", [0.0, 0.0], 1),
            1,
            None,
            schema,
            false,
        )
        .unwrap();

        // 256 KiB pool refuses because selecting 1 non-inline view retains the ~1 MiB data buffer.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let err = exec
            .execute(0, task_ctx_with_pool(pool.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(pool.reserved(), 0);

        // Custom external budget error preserves exact error identity (never buried in lance::Error).
        let custom_pool = Arc::new(TestCustomBudgetPool::new(256 * 1024));
        let err = exec
            .execute(0, task_ctx_with_pool(custom_pool.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        match err {
            DataFusionError::External(source) => {
                assert!(
                    source.downcast_ref::<TestCustomBudgetError>().is_some(),
                    "expected TestCustomBudgetError, got {source:?}"
                );
            }
            other => {
                panic!("expected DataFusionError::External(TestCustomBudgetError), got {other:?}")
            }
        }
        assert_eq!(custom_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_dictionary_multi_batch_small_k_source_mask_accounting() {
        use arrow_array::DictionaryArray;
        use arrow_array::types::Int32Type;
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        // Two 262,144-row batches with distinct small dictionaries:
        // Arrow `interleave_dictionaries` allocates one source-length bitmap per
        // dictionary (`2 * 32 KiB = 64 KiB`) plus key mappings + Interner (~8 KiB)
        // even when only k=2 hits (1 per batch) are materialized.
        let batch_rows = 262_144usize;
        let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tag", dict_dt.clone(), false),
        ]));
        let make_dict_batch = |base_id: i32, vals: [&str; 4]| {
            let ids: Vec<i32> = (0..batch_rows as i32).map(|i| base_id + i).collect();
            let keys = Int32Array::from(vec![0i32; batch_rows]);
            let values = Arc::new(StringArray::from(vals.to_vec()));
            let dict = Arc::new(DictionaryArray::<Int32Type>::new(keys, values)) as Arc<dyn Array>;
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids)), dict])
                .unwrap()
        };

        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store
            .append(make_dict_batch(0, ["a0", "a1", "a2", "a3"]))
            .unwrap();
        batch_store
            .append(make_dict_batch(batch_rows as i32, ["b0", "b1", "b2", "b3"]))
            .unwrap();

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tag", dict_dt, false),
            Field::new(DISTANCE_COLUMN, DataType::Float32, true),
        ]));

        // Verify estimator charges source-length masks (>= 64 KiB) even for k=2 hits.
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(48 * 1024));
        let tight_res = register_vector_memory(&tight_pool, "dict_test");
        let err = materialize_vector_rows(
            &batch_store,
            2,
            None,
            &out_schema,
            false,
            vec![(0.1, 0), (0.2, batch_rows as u64)],
            tight_res.as_ref(),
        )
        .unwrap_err();
        drop(tight_res);
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight_pool.reserved(), 0);

        // Under an ample 256 KiB pool, the same k=2 multi-batch dictionary merge succeeds cleanly.
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let ample_res = register_vector_memory(&ample_pool, "dict_test");
        let batch = materialize_vector_rows(
            &batch_store,
            2,
            None,
            &out_schema,
            false,
            vec![(0.1, 0), (0.2, batch_rows as u64)],
            ample_res.as_ref(),
        )
        .unwrap()
        .unwrap();
        drop(ample_res);
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(ample_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_vector_index_exec_lazy_drop_invalid_projection_and_historical_hnsw_refusal() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        let schema = make_id_vec_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let mut indexes = IndexStore::new();
        // Capacity 32_768 forces HNSW search scratch > 384 KiB even when readable_count = 1.
        indexes.add_hnsw(
            "vec_hnsw".to_string(),
            1,
            "vector".to_string(),
            DistanceType::L2,
            32_768,
            8,
        );
        let indexes = Arc::new(indexes);

        let b0 = make_id_vec_batch(&schema, &[1, 2], &[[0.1, 0.0], [0.2, 0.0]]);
        let b1 = make_id_vec_batch(&schema, &[3, 4], &[[0.3, 0.0], [0.4, 0.0]]);
        indexes.insert(&b0, 0).unwrap();
        batch_store.append(b0).unwrap();
        indexes.insert(&b1, 2).unwrap();
        batch_store.append(b1).unwrap();

        // Dropping stream before first poll (e.g. LIMIT 0) performs zero work and reserves 0 bytes.
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
        let historical_exec = VectorIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            vector_query("vector", [0.0, 0.0], 2),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let stream = historical_exec
            .execute(0, task_ctx_with_pool(tiny_pool.clone()))
            .unwrap();
        assert_eq!(tiny_pool.reserved(), 0);
        drop(stream);
        assert_eq!(tiny_pool.reserved(), 0);

        // Polling historical HNSW scan under a 128 KiB pool refuses cleanly (enforced HNSW capacity bound).
        let small_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let err = historical_exec
            .execute(0, task_ctx_with_pool(small_pool.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(small_pool.reserved(), 0);

        // Invalid projection releases 100% of reservations on error.
        let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
        let bad_proj = VectorIndexExec::new(
            batch_store,
            indexes,
            vector_query("vector", [0.0, 0.0], 2),
            2,
            Some(vec![99]),
            schema,
            false,
        )
        .unwrap();
        assert!(
            bad_proj
                .execute(0, task_ctx_with_pool(ample_pool.clone()))
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .is_err()
        );
        assert_eq!(ample_pool.reserved(), 0);
    }

    #[test]
    fn test_materialize_vector_rows_wide_schema_many_batches_no_per_batch_col_clones() {
        use datafusion::execution::memory_pool::GreedyMemoryPool;

        // 512 Int32 columns x 512 1-row batches:
        // Cloning RecordBatch per batch would allocate 512 * 512 * 16 B = 4 MiB of
        // Vec<ArrayRef> on top of the 1 MiB output; retaining only &StoredBatch
        // keeps total peak well under 2 MiB and fully charged before allocation.
        let num_cols = 512usize;
        let num_batches = 512usize;
        let fields: Vec<Field> = (0..num_cols)
            .map(|i| Field::new(format!("c{i}"), DataType::Int32, false))
            .collect();
        let schema = Arc::new(Schema::new(fields.clone()));
        let col: ArrayRef = Arc::new(Int32Array::from(vec![42]));
        let one_row_batch = RecordBatch::try_new(schema, vec![col; num_cols]).unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(num_batches));
        for _ in 0..num_batches {
            batch_store.append(one_row_batch.clone()).unwrap();
        }

        let mut out_fields = fields;
        out_fields.push(Field::new(DISTANCE_COLUMN, DataType::Float32, false));
        let out_schema = Arc::new(Schema::new(out_fields));

        let results: Vec<(f32, u64)> = (0..num_batches).map(|i| (i as f32, i as u64)).collect();

        // 2 MiB pool succeeds (output is ~1 MiB + ~24 KiB coords/containers).
        let ok_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let res = MemoryConsumer::new("wide_schema_ok").register(&ok_pool);
        let batch = materialize_vector_rows(
            &batch_store,
            num_batches,
            None,
            &out_schema,
            false,
            results.clone(),
            Some(&res),
        )
        .unwrap()
        .unwrap();
        assert_eq!(batch.num_rows(), num_batches);
        assert_eq!(batch.num_columns(), num_cols + 1);
        drop(res);
        assert_eq!(ok_pool.reserved(), 0);

        // 512 KiB pool refuses cleanly before interleaving and releases 100%.
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let res = MemoryConsumer::new("wide_schema_tight").register(&tight_pool);
        let err = materialize_vector_rows(
            &batch_store,
            num_batches,
            None,
            &out_schema,
            false,
            results,
            Some(&res),
        )
        .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop(res);
        assert_eq!(tight_pool.reserved(), 0);
    }

    #[test]
    fn test_materialize_wide_struct_accounts_for_child_pointer_vec() {
        use arrow_array::StructArray;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

        // 1 hit, projected non-null Struct with 4,096 non-null Int32 children (no blobs):
        // Child data is 16 KiB, while Arrow `interleave_struct` retains a
        // 4,096 * size_of::<ArrayRef>() (64 KiB on 64-bit) child pointer Vec.
        const NUM_CHILDREN: usize = 4096;
        let child_fields: arrow_schema::Fields = (0..NUM_CHILDREN)
            .map(|i| Arc::new(Field::new(format!("f{i}"), DataType::Int32, false)))
            .collect();
        let child_col: ArrayRef = Arc::new(Int32Array::from(vec![7]));
        let struct_arr = Arc::new(StructArray::new(
            child_fields.clone(),
            vec![child_col; NUM_CHILDREN],
            None,
        )) as ArrayRef;
        let struct_field = Field::new("s", DataType::Struct(child_fields), false);
        let schema = Arc::new(Schema::new(vec![struct_field.clone()]));
        let batch = RecordBatch::try_new(schema, vec![struct_arr]).unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(1));
        batch_store.append(batch).unwrap();

        let out_schema = Arc::new(Schema::new(vec![
            struct_field,
            Field::new(DISTANCE_COLUMN, DataType::Float32, false),
        ]));
        let results = vec![(0.0f32, 0u64)];

        // 64 KiB, 256 KiB, and 512 KiB pools must all refuse cleanly before
        // calling `interleave`: 4,096 fresh Int32 children allocate ~770 KiB
        // (child Vec<ArrayRef> + 64 B aligned buffers + Arc<Array>/Arc<Bytes> owners).
        for limit in [64 * 1024, 256 * 1024, 512 * 1024] {
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let res = MemoryConsumer::new("wide_struct_tight").register(&tight_pool);
            let err = materialize_vector_rows(
                &batch_store,
                1,
                Some(&[0]),
                &out_schema,
                false,
                results.clone(),
                Some(&res),
            )
            .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            drop(res);
            assert_eq!(tight_pool.reserved(), 0);
        }

        // 2 MiB pool succeeds and final retained reservation strictly bounds
        // the ~770 KiB actual heap footprint (get_array_memory_size + child Vec
        // + Arc<Array>/Arc<Bytes> owners >= 800 KiB).
        let ok_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let res = MemoryConsumer::new("wide_struct_ok").register(&ok_pool);
        let out = materialize_vector_rows(
            &batch_store,
            1,
            Some(&[0]),
            &out_schema,
            false,
            results,
            Some(&res),
        )
        .unwrap()
        .unwrap();
        assert_eq!(out.num_rows(), 1);
        let min_retained = 800 * 1024;
        assert!(
            res.size() >= min_retained,
            "final_retained ({}) must bound Struct child Vec<ArrayRef> + Arrow object/buffer owners (>= {})",
            res.size(),
            min_retained
        );
        drop(res);
        assert_eq!(ok_pool.reserved(), 0);

        // Empty `List<Struct<4,096 Int32>>` row (`[]`) still allocates an empty
        // child `StructArray` whose `StructArray::from(ArrayData)` can reuse the
        // larger `Vec<ArrayData>` backing allocation in place (~1,245,732 B actual).
        // Must refuse under 512 KiB / 1 MiB, and succeed under 2 MiB while retaining
        // >= `N * (size_of::<ArrayData>() + size_of::<Int32Array>() + 2 * size_of::<usize>())`
        // and >= 1,250,000 B through final reconciliation.
        let empty_wide_struct = arrow_array::new_empty_array(out_schema.field(0).data_type());
        let list_item = Arc::new(Field::new(
            "item",
            out_schema.field(0).data_type().clone(),
            true,
        ));
        let list_arr = Arc::new(arrow_array::ListArray::new(
            list_item.clone(),
            arrow_buffer::OffsetBuffer::new(vec![0i32, 0].into()),
            empty_wide_struct,
            None,
        )) as ArrayRef;
        let list_field = Field::new("ls", DataType::List(list_item), false);
        let list_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![list_field.clone()])),
            vec![list_arr],
        )
        .unwrap();
        let list_store = Arc::new(BatchStore::with_capacity(1));
        list_store.append(list_batch).unwrap();
        let list_out_schema = Arc::new(Schema::new(vec![
            list_field,
            Field::new(DISTANCE_COLUMN, DataType::Float32, false),
        ]));
        for limit in [512 * 1024, 1024 * 1024] {
            let tight_list_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let res =
                MemoryConsumer::new("empty_list_wide_struct_tight").register(&tight_list_pool);
            let err = materialize_vector_rows(
                &list_store,
                1,
                Some(&[0]),
                &list_out_schema,
                false,
                vec![(0.0f32, 0u64)],
                Some(&res),
            )
            .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            drop(res);
            assert_eq!(tight_list_pool.reserved(), 0);
        }

        let ok_list_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let res = MemoryConsumer::new("empty_list_wide_struct_ok").register(&ok_list_pool);
        let list_out = materialize_vector_rows(
            &list_store,
            1,
            Some(&[0]),
            &list_out_schema,
            false,
            vec![(0.0f32, 0u64)],
            Some(&res),
        )
        .unwrap()
        .unwrap();
        assert_eq!(list_out.num_rows(), 1);
        let empty_struct_lower = NUM_CHILDREN
            * (std::mem::size_of::<arrow::array::ArrayData>()
                + std::mem::size_of::<Int32Array>()
                + 2 * std::mem::size_of::<usize>());
        assert!(
            res.size() >= empty_struct_lower.max(1_250_000),
            "empty List<wide Struct> final_retained ({}) must retain ArrayData Vec reuse + recursive Arrow objects (>= {})",
            res.size(),
            empty_struct_lower.max(1_250_000)
        );
        drop(res);
        assert_eq!(ok_list_pool.reserved(), 0);

        // Nested 4,096 one-field Struct children x 16 selected rows:
        // Concrete `StructArray` (104 B) + `Int32Array` (96 B) + `RawVec`
        // `MIN_NON_ZERO_CAP` (4 * 16 = 64 B) for each 1-field child `Vec<ArrayRef>`
        // retains 1,769,592 B in Arrow 59.3.3. A 1,800 KiB (1,843,200 B) pool
        // must refuse cleanly before `interleave`, while a 2 MiB pool succeeds
        // with allocation-free reconciliation and preserves >= 1,800,000 B.
        let inner_fields: arrow_schema::Fields =
            vec![Arc::new(Field::new("v", DataType::Int32, false))].into();
        let inner_col: ArrayRef = Arc::new(Int32Array::from(vec![7; 16]));
        let inner_struct = Arc::new(StructArray::new(
            inner_fields.clone(),
            vec![inner_col],
            None,
        )) as ArrayRef;
        let nested_fields: arrow_schema::Fields = (0..NUM_CHILDREN)
            .map(|i| {
                Arc::new(Field::new(
                    format!("s{i}"),
                    DataType::Struct(inner_fields.clone()),
                    false,
                ))
            })
            .collect();
        let nested_struct = Arc::new(StructArray::new(
            nested_fields.clone(),
            vec![inner_struct; NUM_CHILDREN],
            None,
        )) as ArrayRef;
        let nested_field = Field::new("nested", DataType::Struct(nested_fields), false);
        let nested_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![nested_field.clone()])),
            vec![nested_struct],
        )
        .unwrap();
        let nested_store = Arc::new(BatchStore::with_capacity(1));
        nested_store.append(nested_batch).unwrap();
        let nested_out_schema = Arc::new(Schema::new(vec![
            nested_field,
            Field::new(DISTANCE_COLUMN, DataType::Float32, false),
        ]));
        let nested_results: Vec<(f32, u64)> = (0..16).map(|r| (r as f32, r as u64)).collect();

        let tight_nested_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1800 * 1024));
        let res = MemoryConsumer::new("nested_wide_struct_tight").register(&tight_nested_pool);
        let err = materialize_vector_rows(
            &nested_store,
            1,
            Some(&[0]),
            &nested_out_schema,
            false,
            nested_results.clone(),
            Some(&res),
        )
        .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        drop(res);
        assert_eq!(tight_nested_pool.reserved(), 0);

        let ok_nested_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let res = MemoryConsumer::new("nested_wide_struct_ok").register(&ok_nested_pool);
        let nested_out = materialize_vector_rows(
            &nested_store,
            1,
            Some(&[0]),
            &nested_out_schema,
            false,
            nested_results,
            Some(&res),
        )
        .unwrap()
        .unwrap();
        assert_eq!(nested_out.num_rows(), 16);
        let min_nested_retained = 1_800_000usize;
        assert!(
            res.size() >= min_nested_retained,
            "nested wide Struct final_retained ({}) must bound concrete Struct/Primitive objects + small Vec capacities (>= {})",
            res.size(),
            min_nested_retained
        );
        drop(res);
        assert_eq!(ok_nested_pool.reserved(), 0);

        // `MapArray::slice` clones its inline `entries: StructArray` by value,
        // including its two-element child `Vec<ArrayRef>`. Verify
        // `batch_slice_wrapper_bytes` bounds 4,096 Map children under a Struct.
        let map_entries = StructArray::new(
            vec![
                Arc::new(Field::new("keys", DataType::Int32, false)),
                Arc::new(Field::new("values", DataType::Int32, false)),
            ]
            .into(),
            vec![
                Arc::new(Int32Array::from(vec![1])) as ArrayRef,
                Arc::new(Int32Array::from(vec![2])) as ArrayRef,
            ],
            None,
        );
        let map_arr: ArrayRef = Arc::new(arrow_array::MapArray::new(
            Arc::new(Field::new(
                "entries",
                map_entries.data_type().clone(),
                false,
            )),
            arrow_buffer::OffsetBuffer::new(vec![0i32, 1].into()),
            map_entries,
            None,
            false,
        ));
        let map_fields: arrow_schema::Fields = (0..NUM_CHILDREN)
            .map(|i| {
                Arc::new(Field::new(
                    format!("m{i}"),
                    map_arr.data_type().clone(),
                    false,
                ))
            })
            .collect();
        let map_struct_batch = RecordBatch::try_from_iter(vec![(
            "s",
            Arc::new(StructArray::new(
                map_fields,
                vec![map_arr; NUM_CHILDREN],
                None,
            )) as ArrayRef,
        )])
        .unwrap();
        let map_slice_lower = std::mem::size_of::<ArrayRef>()
            + std::mem::size_of::<StructArray>()
            + ARROW_ARC_HEADER_BYTES
            + NUM_CHILDREN * std::mem::size_of::<ArrayRef>()
            + NUM_CHILDREN
                * (std::mem::size_of::<arrow_array::MapArray>()
                    + ARROW_ARC_HEADER_BYTES
                    + 2 * std::mem::size_of::<ArrayRef>());
        let map_slice_bound = batch_slice_wrapper_bytes(&map_struct_batch);
        assert!(
            map_slice_bound >= map_slice_lower,
            "Map slice bound ({map_slice_bound}) must bound cloned entries Vec<ArrayRef> (>= {map_slice_lower})"
        );
    }
}
