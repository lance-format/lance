// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemTableBruteForceVectorExec — KNN over the active memtable without an HNSW.
//!
//! Mirrors [`super::VectorIndexExec`]'s output contract (same schema, same row
//! shape, same `_distance` / `_rowid` semantics) so the LSM caller can swap one
//! for the other based on whether the memtable's `IndexStore` has an HNSW for
//! the queried column. The active memtable is the LSM's unindexed-rows path:
//! whenever the HNSW config is absent (cold-start before the Indexer commits,
//! or new rows in the window between commit and next memtable rotation), this
//! exec keeps KNN correct by computing exact distances row-by-row.

use std::any::Any;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fmt::{Debug, Formatter};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, ListArray, RecordBatch, RecordBatchOptions, cast::AsArray,
};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryPool, MemoryReservation};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::expressions::{
    BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr,
    Literal, NegativeExpr, NotExpr, TryCastExpr,
};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExprRef, ScalarFunctionExpr};
use futures::Stream;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_index::scalar::inverted::reserve_heap;
use lance_linalg::distance::DistanceType;

use super::super::builder::VectorQuery;
use super::vector::{
    ARROW_ARC_HEADER_BYTES, DISTANCE_COLUMN, align_up_64, arrow_node_self_bytes,
    batch_has_prepared_blob, batch_slice_wrapper_bytes, data_type_empty_array_bytes,
    data_type_empty_array_scratch_bytes, data_type_overhead_beyond_array_memory_size,
    estimate_prepared_blob_descriptor_bytes, materialize_vector_rows, register_vector_memory,
    schema_metadata_bytes, shrink_reservation_to, try_grow_bytes, try_resize_bytes,
    unwrap_lance_error, vec_capacity_bytes,
};
use super::{newest_pk_positions_with_memory, scalar_var_heap_bytes_at};

use crate::dataset::mem_wal::hnsw::is_fsl_row_eligible;
use crate::dataset::mem_wal::index::{
    BTreeMemIndex, IndexStore, OWN_KEY_INDEX, SearchContext, encoded_value_upper_bound,
    evaluate_index_filter,
};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::memtable::scanner::exec::scan_record_batch;
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;
use crate::dataset::mem_wal::scanner::{
    VectorColumnShape, collect_eligible_multivector_indices, eligible_fsl_mask, gather_fsl_tokens,
    normalize_vector_query_to_fsl, reject_unresolved_multivector_query, resolve_field_in_schema,
    resolve_vector_column_shape, resolve_vector_with_parent_nulls, validate_vector_distance_type,
};

/// Distance metric used when [`VectorQuery::distance_type`] is `None`. The
/// indexed path defers to the index's own metric, but with no index there is
/// no inherent default — L2 matches what most callers configure and what the
/// SSTable/base arms use when re-ranking unindexed candidates.
const DEFAULT_DISTANCE_TYPE: DistanceType = DistanceType::L2;

/// Once over `1 / NEWEST_SEEK_SHARE` of visible rows pass, one pass hashing
/// every visible key beats a key-index seek per row.
const NEWEST_SEEK_SHARE: u64 = 8;

/// `BTreeMemIndex` stores probe keys up to 23 bytes inline and allocates a
/// boxed `[u8]` heap copy for probes strictly larger than 23 bytes.
const BTREE_INLINE_BYTES_CAP: usize = 23;

/// Worst-case compiled NFA (10 MiB) + DFA (2 MiB) fixed regex engine budget.
const REGEX_ENGINE_BASE_BYTES: usize = 12 * 1024 * 1024;

/// Conservative upper bound on `regex-syntax` AST + Unicode HIR expansion per
/// input pattern byte (covers `\w`, `GRAPHEME_BASE`, `CASE_FOLDING_SIMPLE`,
/// and `Vec` doubling before NFA/DFA size limits run).
const REGEX_BYTES_PER_PATTERN_BYTE: usize = 16 * 1024;

/// Default micro-batch chunk size for Tier 2 bounded predicate evaluation.
const TIER2_MICRO_BATCH_ROWS: usize = 64;

/// Bounded max-heap entry for top-`k` nearest neighbors (`distance ASC`,
/// tie-broken by `position ASC`). The worst candidate sits at the heap root.
#[derive(Debug, Clone, Copy)]
struct RankedCandidate {
    distance: f32,
    position: u64,
}

impl PartialEq for RankedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.position == other.position
    }
}

impl Eq for RankedCandidate {}

impl PartialOrd for RankedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.position.cmp(&other.position))
    }
}

/// The part of the prefilter the memtable's filter indexes answer.
#[derive(Debug, Clone)]
struct IndexFilter {
    /// The index searches the filter was split into.
    expr: ScalarIndexExpr,
    /// Whether the searches are the whole filter; if not, even an exact answer
    /// is only a superset.
    covers_filter: bool,
}

/// How a search keeps only each primary key's newest visible version.
enum Newest {
    /// Every row is its key's newest version, or there is no key.
    Any,
    /// The newest versions' positions, from a pass over every visible key.
    Among(HashSet<u64>),
    /// A seek in the key index per row.
    Seek,
}

/// Subtree cost estimate for `evaluate_index_filter`.
#[derive(Debug, Clone, Copy)]
struct IndexFilterCost {
    all_btree_leaves: bool,
    leaf_count: usize,
    res_bytes: usize,
    peak_bytes: usize,
}

/// Upper bound on bytes retained by a `RoaringTreemap` covering `0..visible_rows`.
fn all_visible_roaring_bytes(visible_rows: u64) -> usize {
    let containers = (visible_rows as usize).div_ceil(65_536).max(1);
    let container_vec_cap = containers
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX / 64);
    containers
        .saturating_mul(8_192)
        .saturating_add(container_vec_cap.saturating_mul(64))
        .saturating_add(256)
}

fn estimate_index_filter_tree(
    expr: &ScalarIndexExpr,
    indexes: &IndexStore,
    visible_rows: u64,
    total_rows: usize,
    leaf_budget: Option<u64>,
) -> IndexFilterCost {
    let all_vis = all_visible_roaring_bytes(visible_rows);
    match expr {
        ScalarIndexExpr::Query(search) => {
            let is_btree = search.index_name == OWN_KEY_INDEX
                || indexes.get_index(&search.index_name).is_some_and(|idx| {
                    (idx.as_ref() as &dyn Any)
                        .downcast_ref::<BTreeMemIndex>()
                        .is_some()
                });
            let (res_bytes, vec_growth) = if let Some(budget) = leaf_budget
                && is_btree
            {
                let matched_one = (budget as usize)
                    .saturating_mul(8)
                    .saturating_add(4096)
                    .min(all_vis);
                let res = matched_one.saturating_mul(2).max(all_vis);
                // 4 * (budget + 1).next_power_of_two() * 8 covers Rust RawVec doubling
                // realloc overlap simultaneously with `found`/`excluded` buffers.
                let vec_cap = (budget as usize)
                    .saturating_add(1)
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 32);
                (res, vec_cap.saturating_mul(32))
            } else {
                let res = all_vis.saturating_mul(2);
                let vec_cap = total_rows
                    .saturating_add(1)
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 32);
                (res, vec_cap.saturating_mul(32))
            };
            IndexFilterCost {
                all_btree_leaves: is_btree,
                leaf_count: 1,
                res_bytes,
                peak_bytes: res_bytes.saturating_add(vec_growth),
            }
        }
        ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
            let l = estimate_index_filter_tree(lhs, indexes, visible_rows, total_rows, leaf_budget);
            let r = estimate_index_filter_tree(rhs, indexes, visible_rows, total_rows, leaf_budget);
            let res_bytes = l
                .res_bytes
                .saturating_add(r.res_bytes)
                .min(all_vis.saturating_mul(2));
            let peak_bytes = l
                .peak_bytes
                .max(l.res_bytes.saturating_add(r.peak_bytes))
                .max(
                    l.res_bytes
                        .saturating_add(r.res_bytes)
                        .saturating_add(res_bytes),
                );
            IndexFilterCost {
                all_btree_leaves: l.all_btree_leaves && r.all_btree_leaves,
                leaf_count: l.leaf_count.saturating_add(r.leaf_count),
                res_bytes,
                peak_bytes,
            }
        }
        ScalarIndexExpr::Not(_) => IndexFilterCost {
            all_btree_leaves: false,
            leaf_count: 1,
            res_bytes: all_vis,
            peak_bytes: all_vis,
        },
    }
}

#[inline]
fn downcast_expr<T: 'static>(expr: &PhysicalExprRef) -> Option<&T> {
    (expr.as_ref() as &dyn Any).downcast_ref::<T>()
}

#[inline]
fn is_expr<T: 'static>(expr: &PhysicalExprRef) -> bool {
    downcast_expr::<T>(expr).is_some()
}

/// Project a physical predicate down to only the columns it references and
/// remap `Column` indices to `0..col_indices.len()`.
fn prepare_projected_filter(
    predicate: &PhysicalExprRef,
) -> DataFusionResult<(Vec<usize>, PhysicalExprRef)> {
    let mut col_indices = Vec::new();
    predicate.apply(|expr| {
        if let Some(col) = downcast_expr::<Column>(expr) {
            col_indices.push(col.index());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    col_indices.sort_unstable();
    col_indices.dedup();
    let projected = Arc::clone(predicate)
        .transform(|expr| {
            if let Some(col) = downcast_expr::<Column>(&expr) {
                let mapped = col_indices
                    .binary_search(&col.index())
                    .expect("collected column index must be present");
                return Ok(Transformed::yes(Arc::new(Column::new(col.name(), mapped))));
            }
            Ok(Transformed::no(expr))
        })?
        .data;
    Ok((col_indices, projected))
}

fn project_filter_batch(
    batch: &RecordBatch,
    col_indices: &[usize],
) -> DataFusionResult<RecordBatch> {
    if col_indices.is_empty() {
        RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )
        .map_err(DataFusionError::from)
    } else {
        batch.project(col_indices).map_err(DataFusionError::from)
    }
}

/// Maximum simultaneous `filter_record_batch` selection-copy depth along any
/// root-to-child evaluation path:
/// - `AND`/`OR` holds 1 `selection_batch` while evaluating its right child.
/// - `CaseExpr` (`case_when_no_expr` / `case_when_with_expr` / `expr_or_expr`)
///   can hold up to 2 filtered copies simultaneously (`remainder_batch` +
///   `then_batch`, old + new `remainder_batch`, or `then_batch` + `else_batch`).
fn selection_copy_depth(expr: &PhysicalExprRef) -> usize {
    if let Some(bin) = downcast_expr::<BinaryExpr>(expr)
        && matches!(bin.op(), Operator::And | Operator::Or)
    {
        return selection_copy_depth(bin.left())
            .max(1usize.saturating_add(selection_copy_depth(bin.right())));
    }
    if is_expr::<CaseExpr>(expr) {
        let child_max = expr
            .children()
            .into_iter()
            .map(selection_copy_depth)
            .max()
            .unwrap_or(0);
        return 2usize.saturating_add(child_max);
    }
    expr.children()
        .into_iter()
        .map(selection_copy_depth)
        .max()
        .unwrap_or(0)
}

/// Backing string/binary buffer bytes that DataFusion `concat`/`concat_ws`
/// (`ColumnarValueRef::from_columnar_value`) and Arrow `concat_elements_bytes`
/// (`Operator::StringConcat`) inspect to preallocate output builders.
fn backing_string_buffer_bytes(array: &dyn Array) -> usize {
    match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().values().len(),
        DataType::LargeUtf8 => array.as_string::<i64>().values().len(),
        DataType::Binary => array.as_binary::<i32>().values().len(),
        DataType::LargeBinary => array.as_binary::<i64>().values().len(),
        DataType::Utf8View => array.as_string_view().total_buffer_bytes_used(),
        DataType::BinaryView => array.as_binary_view().total_buffer_bytes_used(),
        _ => 0,
    }
}

fn expr_backing_prealloc_bytes(expr: &PhysicalExprRef, slice: &RecordBatch) -> usize {
    downcast_expr::<Column>(expr).map_or(0, |col| {
        backing_string_buffer_bytes(slice.column(col.index()).as_ref())
    })
}

fn expr_has_concat(expr: &PhysicalExprRef) -> bool {
    if let Some(bin) = downcast_expr::<BinaryExpr>(expr)
        && matches!(bin.op(), Operator::StringConcat)
    {
        return true;
    }
    if let Some(func) = downcast_expr::<ScalarFunctionExpr>(expr) {
        let name = func.name().to_ascii_lowercase();
        if matches!(name.as_str(), "concat" | "concat_ws") {
            return true;
        }
    }
    expr.children().into_iter().any(expr_has_concat)
}

fn col_needs_string_compaction(col: &dyn Array) -> bool {
    matches!(
        col.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
    ) && backing_string_buffer_bytes(col) > exact_array_filter_copy_bytes(col)
}

fn compact_filter_slice_bytes(slice: &RecordBatch) -> usize {
    slice.columns().iter().fold(0usize, |acc, col| {
        if col_needs_string_compaction(col.as_ref()) {
            acc.saturating_add(exact_array_filter_copy_bytes(col.as_ref()))
        } else {
            acc
        }
    })
}

fn compact_filter_slice(slice: &RecordBatch) -> DataFusionResult<RecordBatch> {
    let n = slice.num_rows();
    let indices = arrow_array::UInt32Array::from_iter_values(0..n as u32);
    let cols = slice
        .columns()
        .iter()
        .map(|col| {
            if col_needs_string_compaction(col.as_ref()) {
                arrow_select::take::take(col.as_ref(), &indices, None)
            } else {
                Ok(col.clone())
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(DataFusionError::from)?;
    RecordBatch::try_new_with_options(
        slice.schema(),
        cols,
        &RecordBatchOptions::new().with_row_count(Some(n)),
    )
    .map_err(DataFusionError::from)
}

/// Exact slice-aware copy bytes allocated by `arrow_select::filter::filter_record_batch`
/// for `array[start..start + len]`, traversed strictly over borrowed ranges
/// without calling `Array::slice` (zero heap allocations). Includes
/// `Utf8View`/`BinaryView` data-buffer descriptor clones and nested
/// `List`/`LargeList`/`Map` `MutableBuffer::reserve` doubling overlap.
fn exact_array_range_filter_copy_bytes(array: &dyn Array, start: usize, len: usize) -> usize {
    let dt = array.data_type();
    let end = start.saturating_add(len).min(array.len());
    let actual_len = end.saturating_sub(start);
    if actual_len == 0 {
        return data_type_empty_array_bytes(dt)
            .saturating_add(data_type_empty_array_scratch_bytes(dt));
    }
    let has_nulls = array.nulls().is_some();
    let validity = if has_nulls {
        align_up_64(actual_len.div_ceil(8))
    } else {
        0
    };
    let node_self = arrow_node_self_bytes(dt, has_nulls);
    match dt {
        DataType::Null => node_self,
        DataType::Boolean => node_self
            .saturating_add(align_up_64(actual_len.div_ceil(8)))
            .saturating_add(validity),
        dt if dt.primitive_width().is_some() => node_self
            .saturating_add(align_up_64(
                actual_len.saturating_mul(dt.primitive_width().unwrap()),
            ))
            .saturating_add(validity),
        DataType::FixedSizeBinary(w) => node_self
            .saturating_add(align_up_64(actual_len.saturating_mul((*w).max(0) as usize)))
            .saturating_add(validity),
        DataType::Utf8 => {
            let offsets = array.as_string::<i32>().value_offsets();
            let data = (offsets[end] - offsets[start]).max(0) as usize;
            node_self
                .saturating_add(align_up_64(data))
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(4)))
                .saturating_add(validity)
        }
        DataType::LargeUtf8 => {
            let offsets = array.as_string::<i64>().value_offsets();
            let data = (offsets[end] - offsets[start]).max(0) as usize;
            node_self
                .saturating_add(align_up_64(data))
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(8)))
                .saturating_add(validity)
        }
        DataType::Binary => {
            let offsets = array.as_binary::<i32>().value_offsets();
            let data = (offsets[end] - offsets[start]).max(0) as usize;
            node_self
                .saturating_add(align_up_64(data))
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(4)))
                .saturating_add(validity)
        }
        DataType::LargeBinary => {
            let offsets = array.as_binary::<i64>().value_offsets();
            let data = (offsets[end] - offsets[start]).max(0) as usize;
            node_self
                .saturating_add(align_up_64(data))
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(8)))
                .saturating_add(validity)
        }
        DataType::Utf8View => {
            let view_arr = array.as_string_view();
            node_self
                .saturating_add(align_up_64(actual_len.saturating_mul(16)))
                .saturating_add(ARROW_ARC_HEADER_BYTES)
                .saturating_add(
                    view_arr
                        .data_buffers()
                        .len()
                        .saturating_mul(std::mem::size_of::<Buffer>()),
                )
                .saturating_add(validity)
        }
        DataType::BinaryView => {
            let view_arr = array.as_binary_view();
            node_self
                .saturating_add(align_up_64(actual_len.saturating_mul(16)))
                .saturating_add(ARROW_ARC_HEADER_BYTES)
                .saturating_add(
                    view_arr
                        .data_buffers()
                        .len()
                        .saturating_mul(std::mem::size_of::<Buffer>()),
                )
                .saturating_add(validity)
        }
        DataType::FixedSizeList(item, _) => {
            let fsl = array.as_fixed_size_list();
            let c_start = fsl.value_offset(start).max(0) as usize;
            let c_end = fsl.value_offset(end).max(0) as usize;
            let child_bytes = if c_end > c_start {
                exact_array_range_filter_copy_bytes(fsl.values().as_ref(), c_start, c_end - c_start)
            } else {
                data_type_empty_array_bytes(item.data_type())
                    .saturating_add(data_type_empty_array_scratch_bytes(item.data_type()))
            };
            node_self
                .saturating_add(child_bytes)
                .saturating_add(validity)
        }
        DataType::List(item) => {
            let list = array.as_list::<i32>();
            let offsets = list.value_offsets();
            let c_start = offsets[start].max(0) as usize;
            let c_end = offsets[end].max(0) as usize;
            let child_logical = if c_end > c_start {
                exact_array_range_filter_copy_bytes(
                    list.values().as_ref(),
                    c_start,
                    c_end - c_start,
                )
            } else {
                data_type_empty_array_bytes(item.data_type())
                    .saturating_add(data_type_empty_array_scratch_bytes(item.data_type()))
            };
            // 3x covers MutableBuffer::reserve doubling overlap (old <= cap + new <= 2*cap).
            node_self
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(4)))
                .saturating_add(validity)
                .saturating_add(child_logical.saturating_mul(3))
        }
        DataType::LargeList(item) => {
            let list = array.as_list::<i64>();
            let offsets = list.value_offsets();
            let c_start = offsets[start].max(0) as usize;
            let c_end = offsets[end].max(0) as usize;
            let child_logical = if c_end > c_start {
                exact_array_range_filter_copy_bytes(
                    list.values().as_ref(),
                    c_start,
                    c_end - c_start,
                )
            } else {
                data_type_empty_array_bytes(item.data_type())
                    .saturating_add(data_type_empty_array_scratch_bytes(item.data_type()))
            };
            node_self
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(8)))
                .saturating_add(validity)
                .saturating_add(child_logical.saturating_mul(3))
        }
        DataType::Map(entries, _) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            let c_start = offsets[start].max(0) as usize;
            let c_end = offsets[end].max(0) as usize;
            let child_logical = if c_end > c_start {
                exact_array_range_filter_copy_bytes(map.entries(), c_start, c_end - c_start)
            } else {
                data_type_empty_array_bytes(entries.data_type())
                    .saturating_add(data_type_empty_array_scratch_bytes(entries.data_type()))
            };
            node_self
                .saturating_add(align_up_64(actual_len.saturating_add(1).saturating_mul(4)))
                .saturating_add(validity)
                .saturating_add(child_logical.saturating_mul(3))
        }
        DataType::Struct(_) => {
            let s = array.as_struct();
            let base = node_self
                .saturating_add(validity)
                .saturating_add(vec_capacity_bytes::<ArrayRef>(s.num_columns()));
            s.columns().iter().fold(base, |acc, col| {
                acc.saturating_add(exact_array_range_filter_copy_bytes(
                    col.as_ref(),
                    start,
                    actual_len,
                ))
            })
        }
        DataType::Dictionary(key_type, val_type) => {
            let key_w = key_type.primitive_width().unwrap_or(4);
            let dict_values = array
                .as_any_dictionary_opt()
                .map_or_else(
                    || array.get_array_memory_size(),
                    |d| d.values().get_array_memory_size(),
                )
                .saturating_add(data_type_overhead_beyond_array_memory_size(
                    val_type.as_ref(),
                ));
            node_self
                .saturating_add(align_up_64(actual_len.saturating_mul(key_w)))
                .saturating_add(dict_values)
                .saturating_add(validity)
        }
        dt => array
            .get_array_memory_size()
            .saturating_add(data_type_overhead_beyond_array_memory_size(dt)),
    }
}

fn exact_array_filter_copy_bytes(array: &dyn Array) -> usize {
    exact_array_range_filter_copy_bytes(array, 0, array.len())
}

fn exact_filter_slice_copy_bytes(slice: &RecordBatch) -> usize {
    let base = vec_capacity_bytes::<ArrayRef>(slice.num_columns());
    slice.columns().iter().fold(base, |acc, col| {
        acc.saturating_add(exact_array_filter_copy_bytes(col.as_ref()))
    })
}

/// Provable worst-case `StringViewArrayBuilder` completed + in-progress block
/// bytes for `chunk_len` strings with total byte length `total_u` and max
/// single-string length `max_u` (DataFusion starts at 8 KiB, doubles before
/// each allocation starting at 16 KiB up to 2 MiB, and flushes on overflow).
fn string_view_worst_case_block_bytes(chunk_len: usize, total_u: usize, max_u: usize) -> usize {
    if chunk_len == 0 || total_u == 0 || max_u <= 12 {
        return 0;
    }
    const MAX_BLOCK_SIZE: usize = 2 * 1024 * 1024;
    let mut block_size: usize = 8 * 1024;
    let mut rem_rows = chunk_len;
    let mut rem_bytes = total_u;
    let mut total_blocks = 0usize;
    while rem_rows > 0 && rem_bytes > 0 {
        block_size = block_size.saturating_mul(2).min(MAX_BLOCK_SIZE);
        let this_block = block_size.max(max_u);
        total_blocks = total_blocks.saturating_add(this_block);
        let min_consumed = this_block.saturating_sub(max_u.saturating_sub(1)).max(1);
        if rem_bytes < min_consumed {
            break;
        }
        rem_bytes -= min_consumed;
        rem_rows -= 1;
    }
    total_blocks
}

fn is_fixed_width_or_boolean(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Null | DataType::Boolean | DataType::FixedSizeBinary(_)
    ) || dt.primitive_width().is_some()
}

fn fixed_width_bytes(dt: &DataType) -> usize {
    match dt {
        DataType::Null => 0,
        DataType::Boolean => 1,
        DataType::FixedSizeBinary(w) => (*w).max(0) as usize,
        _ => dt.primitive_width().unwrap_or(8),
    }
}

fn is_var_width_string_or_binary(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    )
}

fn is_literal_or_column(expr: &PhysicalExprRef) -> bool {
    is_expr::<Literal>(expr) || is_expr::<Column>(expr)
}

fn literal_str(expr: &PhysicalExprRef) -> Option<&str> {
    let lit = downcast_expr::<Literal>(expr)?;
    match lit.value() {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn is_simple_like_literal(pattern: &str) -> bool {
    let inner = pattern.strip_prefix('%').unwrap_or(pattern);
    let inner = inner.strip_suffix('%').unwrap_or(inner);
    !inner.contains(['%', '_', '\\'])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PredicateTier {
    /// Verified fixed-width / boolean / zero-extra-scratch allowlist.
    Tier1 { non_leaf_bytes_per_row: usize },
    /// Verified proven-bounded string / regex built-ins (micro-batched).
    Tier2 { has_column_regex: bool },
    /// Unverified / opaque expression (controlled refusal under bounded pool).
    Tier3Refuse,
}

impl PredicateTier {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Tier3Refuse, _) | (_, Self::Tier3Refuse) => Self::Tier3Refuse,
            (
                Self::Tier2 {
                    has_column_regex: a,
                },
                Self::Tier2 {
                    has_column_regex: b,
                },
            ) => Self::Tier2 {
                has_column_regex: a || b,
            },
            (Self::Tier2 { has_column_regex }, _) | (_, Self::Tier2 { has_column_regex }) => {
                Self::Tier2 { has_column_regex }
            }
            (
                Self::Tier1 {
                    non_leaf_bytes_per_row: a,
                },
                Self::Tier1 {
                    non_leaf_bytes_per_row: b,
                },
            ) => Self::Tier1 {
                non_leaf_bytes_per_row: a.saturating_add(b),
            },
        }
    }

    fn with_node_width(self, node_width: usize) -> Self {
        match self {
            Self::Tier1 {
                non_leaf_bytes_per_row,
            } => Self::Tier1 {
                non_leaf_bytes_per_row: non_leaf_bytes_per_row.saturating_add(node_width),
            },
            other => other,
        }
    }
}

fn literal_bytes_len(expr: &PhysicalExprRef) -> usize {
    let Some(lit) = downcast_expr::<Literal>(expr) else {
        return 0;
    };
    match lit.value() {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => s.len(),
        ScalarValue::Binary(Some(b))
        | ScalarValue::LargeBinary(Some(b))
        | ScalarValue::BinaryView(Some(b)) => b.len(),
        _ => 0,
    }
}

/// Proven per-row upper bound in bytes for formatting/casting a non-null value
/// of `dt` into a variable-width string or binary type (`Utf8`, `LargeUtf8`,
/// `Utf8View`, `Binary`, `LargeBinary`, `BinaryView`).
///
/// Returns `None` for dictionary, nested (`List`/`Map`/`Struct`/`Union`), or
/// unknown types whose variable-width cast output cannot be bounded by a fixed
/// per-row constant; callers fail closed with `PredicateTier::Tier3Refuse`.
fn cast_source_max_formatted_bytes(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::Null => Some(0),
        DataType::Boolean => Some(5),
        DataType::FixedSizeBinary(w) => Some(((*w).max(0) as usize).saturating_mul(2)),
        DataType::Timestamp(_, Some(tz)) => Some(128usize.saturating_add(tz.len())),
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => Some(
            (*p as usize)
                .saturating_add(usize::from(s.unsigned_abs()))
                .saturating_add(4),
        ),
        _ if dt.primitive_width().is_some() => Some(128),
        _ => None,
    }
}

fn expr_is_scalar(expr: &PhysicalExprRef) -> bool {
    if is_expr::<Column>(expr) {
        return false;
    }
    if is_expr::<Literal>(expr) {
        return true;
    }
    expr.children().into_iter().all(expr_is_scalar)
}

fn scalar_arg_materialization_bytes(
    arg: &PhysicalExprRef,
    cost: ExprSliceCost,
    schema: &Schema,
    target_len: usize,
) -> usize {
    let Ok(dt) = arg.data_type(schema) else {
        return 0;
    };
    if is_var_width_string_or_binary(&dt) {
        let item_bytes = cost.out_max_item_bytes;
        var_string_builder_bytes(
            &dt,
            target_len,
            target_len.saturating_mul(item_bytes),
            item_bytes,
            false,
        )
    } else {
        target_len
            .saturating_mul(fixed_width_bytes(&dt))
            .saturating_add(target_len.div_ceil(8))
    }
}

#[derive(Clone, Copy)]
enum ScalarBroadcastPolicy<'a> {
    /// Always broadcasts scalar arguments to `chunk_len`, even when all
    /// arguments are scalar (DataFusion `BinaryExpr` `RegexMatch*` and
    /// `StringConcat` unconditionally call `into_array(batch.num_rows())`).
    AlwaysPad,
    /// Broadcasts scalar arguments to `chunk_len` when mixed with an array
    /// argument (`ColumnarValue::values_to_arrays` / `Hint::Pad`), and
    /// materializes 1-row scalar arrays (`to_array(1)`) when all arguments are
    /// scalar.
    MixedPadOrSingular,
    /// Uses per-argument `Hint::Pad` (`true`) vs `Hint::AcceptsSingular`
    /// (`false`) when mixed with an array argument, and materializes 1-row
    /// scalar arrays (`to_array(1)`) when all arguments are scalar.
    MixedMaskOrSingular(&'a [bool]),
}

/// Account for DataFusion's scalar-to-array materialization / broadcast across
/// both mixed scalar+array and all-scalar expressions.
fn scalar_broadcast_bytes(
    args: &[PhysicalExprRef],
    costs: &[ExprSliceCost],
    slice: &RecordBatch,
    chunk_len: usize,
    policy: ScalarBroadcastPolicy<'_>,
) -> usize {
    if args.is_empty() {
        return 0;
    }
    let has_array = args.iter().any(|a| !expr_is_scalar(a));
    let schema = slice.schema();
    let mut total = 0usize;
    for (idx, (arg, &cost)) in args.iter().zip(costs.iter()).enumerate() {
        if !expr_is_scalar(arg) {
            continue;
        }
        let target_len = match policy {
            ScalarBroadcastPolicy::AlwaysPad => chunk_len,
            ScalarBroadcastPolicy::MixedPadOrSingular => {
                if has_array {
                    chunk_len
                } else {
                    1
                }
            }
            ScalarBroadcastPolicy::MixedMaskOrSingular(mask) => {
                if has_array && mask.get(idx).copied().unwrap_or(true) {
                    chunk_len
                } else {
                    1
                }
            }
        };
        total = total.saturating_add(scalar_arg_materialization_bytes(
            arg,
            cost,
            schema.as_ref(),
            target_len,
        ));
    }
    total
}

fn classify_predicate(expr: &PhysicalExprRef, schema: &Schema) -> PredicateTier {
    if is_expr::<Column>(expr) || is_expr::<Literal>(expr) {
        return PredicateTier::Tier1 {
            non_leaf_bytes_per_row: 0,
        };
    }

    let Ok(out_dt) = expr.data_type(schema) else {
        return PredicateTier::Tier3Refuse;
    };

    if is_expr::<NegativeExpr>(expr)
        || is_expr::<NotExpr>(expr)
        || is_expr::<IsNullExpr>(expr)
        || is_expr::<IsNotNullExpr>(expr)
    {
        let child = expr.children().into_iter().fold(
            PredicateTier::Tier1 {
                non_leaf_bytes_per_row: 0,
            },
            |acc, c| acc.combine(classify_predicate(c, schema)),
        );
        return child.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
    }

    if is_expr::<InListExpr>(expr) {
        if !is_fixed_width_or_boolean(&out_dt) {
            return PredicateTier::Tier3Refuse;
        }
        let combined = expr.children().into_iter().fold(
            PredicateTier::Tier1 {
                non_leaf_bytes_per_row: 0,
            },
            |acc, c| acc.combine(classify_predicate(c, schema)),
        );
        return combined.with_node_width(2);
    }

    if let Some(case_expr) = downcast_expr::<CaseExpr>(expr) {
        let mut combined = expr.children().into_iter().fold(
            PredicateTier::Tier1 {
                non_leaf_bytes_per_row: 0,
            },
            |acc, c| acc.combine(classify_predicate(c, schema)),
        );
        // `case_when_with_expr` filters `base_values` across branches; non-fixed-width
        // base expressions need Tier 2 var-width accounting or Tier 3 refusal.
        let mut base_row_bytes = 0usize;
        if let Some(base) = case_expr.expr() {
            let Ok(base_dt) = base.data_type(schema) else {
                return PredicateTier::Tier3Refuse;
            };
            if is_fixed_width_or_boolean(&base_dt) {
                base_row_bytes = fixed_width_bytes(&base_dt).saturating_add(1);
            } else if is_var_width_string_or_binary(&base_dt) {
                combined = combined.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            } else {
                return PredicateTier::Tier3Refuse;
            }
        }
        if is_fixed_width_or_boolean(&out_dt) {
            // Cover `remainder_rows`, `then_rows`, `next_rows`, `ResultBuilder`
            // partial indices, `when_value`/mask bitmaps (24 B/row), optional
            // `base_values` copy, plus 2x output width (branch arrays + merged result).
            let case_row_bytes = fixed_width_bytes(&out_dt)
                .saturating_add(1)
                .saturating_mul(2)
                .saturating_add(24)
                .saturating_add(base_row_bytes);
            return combined.with_node_width(case_row_bytes);
        }
        if is_var_width_string_or_binary(&out_dt) {
            return combined.combine(PredicateTier::Tier2 {
                has_column_regex: false,
            });
        }
        return PredicateTier::Tier3Refuse;
    }

    if is_expr::<CastExpr>(expr) || is_expr::<TryCastExpr>(expr) {
        let Some(src_expr) = expr.children().into_iter().next() else {
            return PredicateTier::Tier3Refuse;
        };
        let Ok(src_dt) = src_expr.data_type(schema) else {
            return PredicateTier::Tier3Refuse;
        };
        let child = classify_predicate(src_expr, schema);
        if is_fixed_width_or_boolean(&out_dt) {
            return child.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
        }
        if is_var_width_string_or_binary(&out_dt) {
            if !is_var_width_string_or_binary(&src_dt)
                && cast_source_max_formatted_bytes(&src_dt).is_none()
            {
                return PredicateTier::Tier3Refuse;
            }
            return child.combine(PredicateTier::Tier2 {
                has_column_regex: false,
            });
        }
        return PredicateTier::Tier3Refuse;
    }

    if let Some(bin) = downcast_expr::<BinaryExpr>(expr) {
        if matches!(
            bin.op(),
            Operator::RegexMatch
                | Operator::RegexIMatch
                | Operator::RegexNotMatch
                | Operator::RegexNotIMatch
        ) {
            if !is_literal_or_column(bin.right()) {
                return PredicateTier::Tier3Refuse;
            }
            let left_tier = classify_predicate(bin.left(), schema);
            return left_tier.combine(PredicateTier::Tier2 {
                has_column_regex: is_expr::<Column>(bin.right()),
            });
        }
        if matches!(
            bin.op(),
            Operator::LikeMatch
                | Operator::ILikeMatch
                | Operator::NotLikeMatch
                | Operator::NotILikeMatch
        ) {
            let left_tier = classify_predicate(bin.left(), schema);
            let case_insensitive =
                matches!(bin.op(), Operator::ILikeMatch | Operator::NotILikeMatch);
            if !case_insensitive
                && let Some(pat) = literal_str(bin.right())
                && pat.len() <= 256
                && is_simple_like_literal(pat)
                && literal_bytes_len(bin.left()) <= 256
            {
                return left_tier.with_node_width(2);
            }
            if !is_literal_or_column(bin.right()) {
                return PredicateTier::Tier3Refuse;
            }
            return left_tier.combine(PredicateTier::Tier2 {
                has_column_regex: is_expr::<Column>(bin.right()),
            });
        }
        let combined =
            classify_predicate(bin.left(), schema).combine(classify_predicate(bin.right(), schema));
        if matches!(bin.op(), Operator::StringConcat) {
            return combined.combine(PredicateTier::Tier2 {
                has_column_regex: false,
            });
        }
        if is_fixed_width_or_boolean(&out_dt) {
            if literal_bytes_len(bin.left()) > 256 || literal_bytes_len(bin.right()) > 256 {
                return combined.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            }
            return combined.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
        }
        return PredicateTier::Tier3Refuse;
    }

    if let Some(like) = downcast_expr::<LikeExpr>(expr) {
        let input_tier = classify_predicate(like.expr(), schema);
        if !like.case_insensitive()
            && let Some(pat) = literal_str(like.pattern())
            && pat.len() <= 256
            && is_simple_like_literal(pat)
            && literal_bytes_len(like.expr()) <= 256
        {
            return input_tier.with_node_width(2);
        }
        if !is_literal_or_column(like.pattern()) {
            return PredicateTier::Tier3Refuse;
        }
        return input_tier.combine(PredicateTier::Tier2 {
            has_column_regex: is_expr::<Column>(like.pattern()),
        });
    }

    if let Some(func) = downcast_expr::<ScalarFunctionExpr>(expr) {
        let args = func.args();
        let args_tier = args.iter().fold(
            PredicateTier::Tier1 {
                non_leaf_bytes_per_row: 0,
            },
            |acc, a| acc.combine(classify_predicate(a, schema)),
        );
        // Admit Lance's optimizer-generated `_lance_compare_floats` UDF by
        // concrete `ScalarUDF` identity (`TypeId` + `PartialEq`), preventing
        // spoofing by arbitrary user UDFs sharing the same name while
        // preserving signed-zero and NaN comparison semantics under finite
        // memory pools.
        if func.fun() == lance_datafusion::signed_zero::COMPARE_FLOATS_UDF.as_ref() {
            if args.len() != 3 || out_dt != DataType::Boolean || literal_str(&args[2]).is_none() {
                return PredicateTier::Tier3Refuse;
            }
            let (Ok(left_dt), Ok(right_dt)) =
                (args[0].data_type(schema), args[1].data_type(schema))
            else {
                return PredicateTier::Tier3Refuse;
            };
            if !matches!(
                left_dt,
                DataType::Float16 | DataType::Float32 | DataType::Float64
            ) || left_dt != right_dt
            {
                return PredicateTier::Tier3Refuse;
            }
            // Covers `left.into_array(num_rows)` when `left` is scalar
            // (<= 8 B/row) plus boolean output and `IsDistinctFrom` /
            // `IsNotDistinctFrom` bitmaps (<= 2 B/row).
            let node_width = fixed_width_bytes(&left_dt).saturating_add(2);
            return args_tier.with_node_width(node_width);
        }
        let name = func.name().to_ascii_lowercase();
        match name.as_str() {
            "octet_length" if is_fixed_width_or_boolean(&out_dt) => {
                return args_tier.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
            }
            "character_length" | "char_length" | "length" if is_fixed_width_or_boolean(&out_dt) => {
                if args.iter().any(|a| literal_bytes_len(a) > 256) {
                    return args_tier.combine(PredicateTier::Tier2 {
                        has_column_regex: false,
                    });
                }
                return args_tier.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
            }
            "starts_with" | "ends_with" | "contains" if is_fixed_width_or_boolean(&out_dt) => {
                // DataFusion `starts_with`/`ends_with`/`contains` use
                // `Signature::coercible(logical_string())` and call
                // `arrow::compute::kernels::cast::cast` internally when the two
                // string argument types differ (e.g., `Utf8` vs `LargeUtf8` /
                // `Utf8View`). Route mismatched types or large literals to Tier 2.
                let types_mismatch = args.len() == 2
                    && match (args[0].data_type(schema), args[1].data_type(schema)) {
                        (Ok(dt0), Ok(dt1)) => dt0 != dt1,
                        _ => true,
                    };
                if types_mismatch || args.iter().any(|a| literal_bytes_len(a) > 256) {
                    return args_tier.combine(PredicateTier::Tier2 {
                        has_column_regex: false,
                    });
                }
                return args_tier.with_node_width(fixed_width_bytes(&out_dt).saturating_add(1));
            }
            "strpos" if is_fixed_width_or_boolean(&out_dt) => {
                // DataFusion `strpos` uses `make_scalar_function` (`Hint::Pad`),
                // which broadcasts scalar arguments to `chunk_len` rows.
                return args_tier.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            }
            "repeat" => {
                if args.len() != 2 || !is_literal_or_column(&args[1]) {
                    return PredicateTier::Tier3Refuse;
                }
                return args_tier.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            }
            "lpad" | "rpad" => {
                if args.len() < 2 || args.len() > 3 || !is_literal_or_column(&args[1]) {
                    return PredicateTier::Tier3Refuse;
                }
                return args_tier.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            }
            "replace" | "concat" | "concat_ws" | "upper" | "lower" | "substr" | "substring"
            | "btrim" | "ltrim" | "rtrim" | "trim" => {
                return args_tier.combine(PredicateTier::Tier2 {
                    has_column_regex: false,
                });
            }
            "regexp_like" => {
                if args.len() < 2
                    || args.len() > 3
                    || !is_literal_or_column(&args[1])
                    || (args.len() == 3 && !is_literal_or_column(&args[2]))
                {
                    return PredicateTier::Tier3Refuse;
                }
                return args_tier.combine(PredicateTier::Tier2 {
                    has_column_regex: is_expr::<Column>(&args[1])
                        || args.get(2).is_some_and(is_expr::<Column>),
                });
            }
            _ => return PredicateTier::Tier3Refuse,
        }
    }

    PredicateTier::Tier3Refuse
}

#[derive(Debug, Clone, Copy, Default)]
struct ExprSliceCost {
    scratch_bytes: usize,
    out_total_bytes: usize,
    out_max_item_bytes: usize,
}

fn string_col_stats(array: &dyn Array) -> (usize, usize) {
    let mut total = 0usize;
    let mut max_item = 0usize;
    match array.data_type() {
        DataType::Utf8 => {
            let arr = array.as_string::<i32>();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        DataType::LargeUtf8 => {
            let arr = array.as_string::<i64>();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        DataType::Utf8View => {
            let arr = array.as_string_view();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        DataType::Binary => {
            let arr = array.as_binary::<i32>();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        DataType::LargeBinary => {
            let arr = array.as_binary::<i64>();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        DataType::BinaryView => {
            let arr = array.as_binary_view();
            for r in 0..arr.len() {
                if !arr.is_null(r) {
                    let l = arr.value(r).len();
                    total = total.saturating_add(l);
                    max_item = max_item.max(l);
                }
            }
        }
        _ => {}
    }
    (total, max_item)
}

fn string_len_at(expr: &PhysicalExprRef, slice: &RecordBatch, row: usize) -> Option<usize> {
    if let Some(lit) = downcast_expr::<Literal>(expr) {
        return match lit.value() {
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)) => Some(s.len()),
            ScalarValue::Binary(Some(b))
            | ScalarValue::LargeBinary(Some(b))
            | ScalarValue::BinaryView(Some(b)) => Some(b.len()),
            _ => Some(0),
        };
    }
    if let Some(col) = downcast_expr::<Column>(expr) {
        let arr = slice.column(col.index());
        if row >= arr.len() || arr.is_null(row) {
            return Some(0);
        }
        return Some(match arr.data_type() {
            DataType::Utf8 => arr.as_string::<i32>().value(row).len(),
            DataType::LargeUtf8 => arr.as_string::<i64>().value(row).len(),
            DataType::Utf8View => arr.as_string_view().value(row).len(),
            DataType::Binary => arr.as_binary::<i32>().value(row).len(),
            DataType::LargeBinary => arr.as_binary::<i64>().value(row).len(),
            DataType::BinaryView => arr.as_binary_view().value(row).len(),
            _ => 0,
        });
    }
    None
}

fn nonneg_int_at(expr: &PhysicalExprRef, slice: &RecordBatch, row: usize) -> usize {
    if let Some(lit) = downcast_expr::<Literal>(expr) {
        return match lit.value() {
            ScalarValue::Int8(Some(v)) => (*v).max(0) as usize,
            ScalarValue::Int16(Some(v)) => (*v).max(0) as usize,
            ScalarValue::Int32(Some(v)) => (*v).max(0) as usize,
            ScalarValue::Int64(Some(v)) => (*v).max(0) as usize,
            ScalarValue::UInt8(Some(v)) => *v as usize,
            ScalarValue::UInt16(Some(v)) => *v as usize,
            ScalarValue::UInt32(Some(v)) => *v as usize,
            ScalarValue::UInt64(Some(v)) => (*v).min(usize::MAX as u64) as usize,
            _ => 0,
        };
    }
    if let Some(col) = downcast_expr::<Column>(expr) {
        let arr = slice.column(col.index());
        if row >= arr.len() || arr.is_null(row) {
            return 0;
        }
        return match arr.data_type() {
            DataType::Int8 => arr
                .as_primitive::<arrow_array::types::Int8Type>()
                .value(row)
                .max(0) as usize,
            DataType::Int16 => arr
                .as_primitive::<arrow_array::types::Int16Type>()
                .value(row)
                .max(0) as usize,
            DataType::Int32 => arr
                .as_primitive::<arrow_array::types::Int32Type>()
                .value(row)
                .max(0) as usize,
            DataType::Int64 => arr
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(row)
                .max(0) as usize,
            DataType::UInt8 => arr
                .as_primitive::<arrow_array::types::UInt8Type>()
                .value(row) as usize,
            DataType::UInt16 => arr
                .as_primitive::<arrow_array::types::UInt16Type>()
                .value(row) as usize,
            DataType::UInt32 => arr
                .as_primitive::<arrow_array::types::UInt32Type>()
                .value(row) as usize,
            DataType::UInt64 => arr
                .as_primitive::<arrow_array::types::UInt64Type>()
                .value(row)
                .min(usize::MAX as u64) as usize,
            _ => 0,
        };
    }
    0
}

fn var_string_builder_bytes(
    out_dt: &DataType,
    chunk_len: usize,
    total_u: usize,
    max_u: usize,
    pre_sized: bool,
) -> usize {
    let nulls = chunk_len.div_ceil(8);
    match out_dt {
        DataType::Utf8View | DataType::BinaryView => {
            string_view_worst_case_block_bytes(chunk_len, total_u, max_u)
                .saturating_add(chunk_len.saturating_mul(16))
                .saturating_add(nulls)
        }
        DataType::LargeUtf8 | DataType::LargeBinary => {
            let data = if pre_sized {
                total_u
            } else {
                total_u
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 2)
            };
            data.saturating_add(chunk_len.saturating_add(1).saturating_mul(8))
                .saturating_add(nulls)
        }
        _ => {
            let data = if pre_sized {
                total_u
            } else {
                total_u
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 2)
            };
            data.saturating_add(chunk_len.saturating_add(1).saturating_mul(4))
                .saturating_add(nulls)
        }
    }
}

fn regex_compile_bytes(
    pattern_expr: &PhysicalExprRef,
    flags_expr: Option<&PhysicalExprRef>,
    slice: &RecordBatch,
    is_like: bool,
) -> usize {
    let max_pat_len = if let Some(pat) = literal_str(pattern_expr) {
        pat.len()
    } else if let Some(col) = downcast_expr::<Column>(pattern_expr) {
        string_col_stats(slice.column(col.index()).as_ref()).1
    } else {
        0
    };
    let max_flag_len = flags_expr.map_or(0, |flag_expr| {
        if let Some(flags) = literal_str(flag_expr) {
            flags.len()
        } else if let Some(col) = downcast_expr::<Column>(flag_expr) {
            string_col_stats(slice.column(col.index()).as_ref()).1
        } else {
            0
        }
    });
    let mut effective_len = if is_like {
        max_pat_len.saturating_mul(2).saturating_add(4)
    } else {
        max_pat_len
    };
    if flags_expr.is_some() {
        // Arrow `regexp_is_match` prefixes patterns as `format!("(?{flag}){pattern}")`.
        effective_len = effective_len.saturating_add(max_flag_len).saturating_add(3);
    }
    effective_len
        .saturating_mul(REGEX_BYTES_PER_PATTERN_BYTE)
        .saturating_add(REGEX_ENGINE_BASE_BYTES)
        .saturating_add(effective_len.saturating_mul(2))
}

fn estimate_tier2_slice_bytes(
    expr: &PhysicalExprRef,
    slice: &RecordBatch,
) -> DataFusionResult<ExprSliceCost> {
    let chunk_len = slice.num_rows();
    if let Some(col) = downcast_expr::<Column>(expr) {
        let (total, max_item) = string_col_stats(slice.column(col.index()).as_ref());
        return Ok(ExprSliceCost {
            scratch_bytes: 0,
            out_total_bytes: total,
            out_max_item_bytes: max_item,
        });
    }
    if downcast_expr::<Literal>(expr).is_some() {
        let item_len = literal_bytes_len(expr);
        return Ok(ExprSliceCost {
            scratch_bytes: 0,
            out_total_bytes: chunk_len.saturating_mul(item_len),
            out_max_item_bytes: item_len,
        });
    }

    let out_dt = expr.data_type(slice.schema().as_ref())?;

    if let Some(bin) = downcast_expr::<BinaryExpr>(expr) {
        let l = estimate_tier2_slice_bytes(bin.left(), slice)?;
        let r = estimate_tier2_slice_bytes(bin.right(), slice)?;
        let bin_args = [Arc::clone(bin.left()), Arc::clone(bin.right())];
        let bin_costs = [l, r];
        if matches!(
            bin.op(),
            Operator::RegexMatch
                | Operator::RegexIMatch
                | Operator::RegexNotMatch
                | Operator::RegexNotIMatch
        ) {
            let regex_bytes = regex_compile_bytes(bin.right(), None, slice, false);
            let broadcast = scalar_broadcast_bytes(
                &bin_args,
                &bin_costs,
                slice,
                chunk_len,
                ScalarBroadcastPolicy::AlwaysPad,
            );
            return Ok(ExprSliceCost {
                scratch_bytes: l
                    .scratch_bytes
                    .saturating_add(r.scratch_bytes)
                    .saturating_add(regex_bytes)
                    .saturating_add(broadcast)
                    .saturating_add(chunk_len.div_ceil(8)),
                out_total_bytes: 0,
                out_max_item_bytes: 0,
            });
        }
        if matches!(
            bin.op(),
            Operator::LikeMatch
                | Operator::ILikeMatch
                | Operator::NotLikeMatch
                | Operator::NotILikeMatch
        ) {
            let case_insensitive =
                matches!(bin.op(), Operator::ILikeMatch | Operator::NotILikeMatch);
            let is_simple =
                !case_insensitive && literal_str(bin.right()).is_some_and(is_simple_like_literal);
            let extra = if is_simple {
                chunk_len.div_ceil(8)
            } else {
                regex_compile_bytes(bin.right(), None, slice, true)
                    .saturating_add(chunk_len.div_ceil(8))
            };
            let broadcast = scalar_broadcast_bytes(
                &bin_args,
                &bin_costs,
                slice,
                chunk_len,
                ScalarBroadcastPolicy::MixedMaskOrSingular(&[false, false]),
            );
            return Ok(ExprSliceCost {
                scratch_bytes: l
                    .scratch_bytes
                    .saturating_add(r.scratch_bytes)
                    .saturating_add(extra)
                    .saturating_add(broadcast),
                out_total_bytes: 0,
                out_max_item_bytes: 0,
            });
        }
        if matches!(bin.op(), Operator::StringConcat) {
            let total_u = l.out_total_bytes.saturating_add(r.out_total_bytes);
            let max_u = l.out_max_item_bytes.saturating_add(r.out_max_item_bytes);
            // Arrow `concat_elements_bytes` preallocates from backing `values.len() - offsets[0]`.
            let prealloc_u = l
                .out_total_bytes
                .max(expr_backing_prealloc_bytes(bin.left(), slice))
                .saturating_add(
                    r.out_total_bytes
                        .max(expr_backing_prealloc_bytes(bin.right(), slice)),
                );
            let builder =
                var_string_builder_bytes(&out_dt, chunk_len, prealloc_u.max(total_u), max_u, false);
            let broadcast = scalar_broadcast_bytes(
                &bin_args,
                &bin_costs,
                slice,
                chunk_len,
                ScalarBroadcastPolicy::AlwaysPad,
            );
            return Ok(ExprSliceCost {
                scratch_bytes: l
                    .scratch_bytes
                    .saturating_add(r.scratch_bytes)
                    .saturating_add(builder)
                    .saturating_add(broadcast),
                out_total_bytes: total_u,
                out_max_item_bytes: max_u,
            });
        }
        let broadcast = scalar_broadcast_bytes(
            &bin_args,
            &bin_costs,
            slice,
            chunk_len,
            ScalarBroadcastPolicy::MixedMaskOrSingular(&[false, false]),
        );
        let own = chunk_len
            .saturating_mul(fixed_width_bytes(&out_dt))
            .saturating_add(chunk_len.div_ceil(8));
        return Ok(ExprSliceCost {
            scratch_bytes: l
                .scratch_bytes
                .saturating_add(r.scratch_bytes)
                .saturating_add(broadcast)
                .saturating_add(own),
            out_total_bytes: 0,
            out_max_item_bytes: 0,
        });
    }

    if let Some(like) = downcast_expr::<LikeExpr>(expr) {
        let inp = estimate_tier2_slice_bytes(like.expr(), slice)?;
        let pat = estimate_tier2_slice_bytes(like.pattern(), slice)?;
        let is_simple = !like.case_insensitive()
            && literal_str(like.pattern()).is_some_and(is_simple_like_literal);
        let extra = if is_simple {
            chunk_len.div_ceil(8)
        } else {
            regex_compile_bytes(like.pattern(), None, slice, true)
                .saturating_add(chunk_len.div_ceil(8))
        };
        let broadcast = scalar_broadcast_bytes(
            &[Arc::clone(like.expr()), Arc::clone(like.pattern())],
            &[inp, pat],
            slice,
            chunk_len,
            ScalarBroadcastPolicy::MixedMaskOrSingular(&[false, false]),
        );
        return Ok(ExprSliceCost {
            scratch_bytes: inp
                .scratch_bytes
                .saturating_add(pat.scratch_bytes)
                .saturating_add(extra)
                .saturating_add(broadcast),
            out_total_bytes: 0,
            out_max_item_bytes: 0,
        });
    }

    if let Some(func) = downcast_expr::<ScalarFunctionExpr>(expr) {
        let args = func.args();
        let mut child_costs = Vec::with_capacity(args.len());
        let mut child_scratch = 0usize;
        for arg in args {
            let c = estimate_tier2_slice_bytes(arg, slice)?;
            child_scratch = child_scratch.saturating_add(c.scratch_bytes);
            child_costs.push(c);
        }

        if func.fun() == lance_datafusion::signed_zero::COMPARE_FLOATS_UDF.as_ref() {
            // `CompareFloats::invoke_with_args` broadcasts `left` via
            // `into_array(num_rows)` if scalar, materializes `right` as a 1-row
            // array if scalar (`to_array()`), and allocates up to 8 boolean
            // buffers/bitmaps (`values`, null union, `IsDistinctFrom` masks).
            let left_broadcast = if args.first().is_some_and(expr_is_scalar) {
                scalar_arg_materialization_bytes(
                    &args[0],
                    child_costs[0],
                    slice.schema().as_ref(),
                    chunk_len,
                )
            } else {
                0
            };
            let right_scalar = if args.get(1).is_some_and(expr_is_scalar) {
                scalar_arg_materialization_bytes(
                    &args[1],
                    child_costs[1],
                    slice.schema().as_ref(),
                    1,
                )
            } else {
                0
            };
            let bitmaps = chunk_len.div_ceil(8).saturating_mul(8);
            return Ok(ExprSliceCost {
                scratch_bytes: child_scratch
                    .saturating_add(left_broadcast)
                    .saturating_add(right_scalar)
                    .saturating_add(bitmaps),
                out_total_bytes: 0,
                out_max_item_bytes: 0,
            });
        }

        let name = func.name().to_ascii_lowercase();

        match name.as_str() {
            "repeat" => {
                let mut total_out = 0usize;
                let mut max_item_out = 0usize;
                if is_literal_or_column(&args[0]) {
                    for r in 0..chunk_len {
                        let s_len = string_len_at(&args[0], slice, r).unwrap_or(0);
                        let n = nonneg_int_at(&args[1], slice, r);
                        let row_out = s_len.saturating_mul(n);
                        total_out = total_out.saturating_add(row_out);
                        max_item_out = max_item_out.max(row_out);
                    }
                } else {
                    let mut max_n = 0usize;
                    for r in 0..chunk_len {
                        max_n = max_n.max(nonneg_int_at(&args[1], slice, r));
                    }
                    total_out = child_costs[0].out_total_bytes.saturating_mul(max_n);
                    max_item_out = child_costs[0].out_max_item_bytes.saturating_mul(max_n);
                }
                let builder =
                    var_string_builder_bytes(&out_dt, chunk_len, total_out, max_item_out, true);
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                // DataFusion `repeat` simultaneously allocates any scalar-to-array
                // broadcast via `values_to_arrays`, the output builder, AND a
                // reusable `String::with_capacity(max_item_capacity)` buffer.
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(builder)
                        .saturating_add(max_item_out),
                    out_total_bytes: total_out,
                    out_max_item_bytes: max_item_out,
                });
            }
            "lpad" | "rpad" => {
                let mut sum_target_len = 0usize;
                let mut max_target_len = 0usize;
                for r in 0..chunk_len {
                    let t = nonneg_int_at(&args[1], slice, r);
                    sum_target_len = sum_target_len.saturating_add(t);
                    max_target_len = max_target_len.max(t);
                }
                let max_fill_bytes = if args.len() == 3 {
                    child_costs[2].out_max_item_bytes.max(1)
                } else {
                    1
                };
                let char_byte_offsets = max_target_len
                    .saturating_add(1)
                    .saturating_mul(std::mem::size_of::<usize>());
                let padding_buf = max_target_len
                    .saturating_mul(4)
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 2);
                let fill_chars_raw = max_fill_bytes.saturating_mul(std::mem::size_of::<char>());
                let fill_chars = fill_chars_raw.saturating_mul(3).max(
                    fill_chars_raw
                        .checked_next_power_of_two()
                        .unwrap_or(usize::MAX / 2)
                        .saturating_mul(2),
                );
                let total_out = sum_target_len.saturating_mul(4);
                let max_out = max_target_len.saturating_mul(4);
                let offset_w = if matches!(out_dt, DataType::LargeUtf8) {
                    8
                } else {
                    4
                };
                let out_builder = total_out
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX / 2)
                    .saturating_add(chunk_len.saturating_add(1).saturating_mul(offset_w))
                    .saturating_add(chunk_len.div_ceil(8));
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(char_byte_offsets)
                        .saturating_add(padding_buf)
                        .saturating_add(fill_chars)
                        .saturating_add(out_builder),
                    out_total_bytes: total_out,
                    out_max_item_bytes: max_out,
                });
            }
            "replace" if args.len() == 3 => {
                let mut total_u = 0usize;
                let mut max_row_u = 0usize;
                if is_literal_or_column(&args[0])
                    && is_literal_or_column(&args[1])
                    && is_literal_or_column(&args[2])
                {
                    for r in 0..chunk_len {
                        let s_len = string_len_at(&args[0], slice, r).unwrap_or(0);
                        let from_len = string_len_at(&args[1], slice, r).unwrap_or(0);
                        let to_len = string_len_at(&args[2], slice, r).unwrap_or(0);
                        let row_u = match s_len.checked_div(from_len) {
                            None => {
                                s_len.saturating_add(s_len.saturating_add(1).saturating_mul(to_len))
                            }
                            Some(q) => s_len.max(
                                q.saturating_mul(to_len)
                                    .saturating_add(s_len.checked_rem(from_len).unwrap_or(0)),
                            ),
                        };
                        total_u = total_u.saturating_add(row_u);
                        max_row_u = max_row_u.max(row_u);
                    }
                } else {
                    let s_max = child_costs[0].out_max_item_bytes;
                    let to_max = child_costs[2].out_max_item_bytes;
                    let min_from = literal_str(&args[1]).map_or(0, str::len);
                    max_row_u = match s_max.checked_div(min_from) {
                        None => {
                            s_max.saturating_add(s_max.saturating_add(1).saturating_mul(to_max))
                        }
                        Some(q) => s_max.max(
                            q.saturating_mul(to_max)
                                .saturating_add(s_max.checked_rem(min_from).unwrap_or(0)),
                        ),
                    };
                    total_u = chunk_len.saturating_mul(max_row_u);
                }
                let builder =
                    var_string_builder_bytes(&out_dt, chunk_len, total_u, max_row_u, false);
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(builder),
                    out_total_bytes: total_u,
                    out_max_item_bytes: max_row_u,
                });
            }
            "concat" | "concat_ws" => {
                // DataFusion `ColumnarValueRef::from_columnar_value` preallocates
                // `data_size` using backing `values().len()` / `total_buffer_bytes_used()`,
                // which on an uncompacted slice can exceed logical bytes (or be smaller
                // than logical bytes for inline/shared `Utf8View`/`BinaryView` values).
                let mut total_u = 0usize;
                let mut max_u = 0usize;
                let mut prealloc_u = 0usize;
                let mut may_grow_data = false;
                for (idx, (arg, cost)) in args.iter().zip(child_costs.iter()).enumerate() {
                    let factor = if name == "concat_ws" && idx == 0 {
                        args.len().saturating_sub(2)
                    } else {
                        1
                    };
                    let raw_backing = if downcast_expr::<Column>(arg).is_some() {
                        expr_backing_prealloc_bytes(arg, slice)
                    } else {
                        cost.out_total_bytes
                    };
                    if raw_backing < cost.out_total_bytes {
                        may_grow_data = true;
                    }
                    let arg_prealloc = cost.out_total_bytes.max(raw_backing);
                    total_u = total_u.saturating_add(cost.out_total_bytes.saturating_mul(factor));
                    max_u = max_u.saturating_add(cost.out_max_item_bytes.saturating_mul(factor));
                    prealloc_u = prealloc_u.saturating_add(arg_prealloc.saturating_mul(factor));
                }
                let builder = if matches!(out_dt, DataType::Utf8View | DataType::BinaryView) {
                    // `ConcatStringViewBuilder` / `ConcatBinaryViewBuilder` simultaneously
                    // allocate `data: Vec::with_capacity(data_size)` and `block: Vec<u8>`
                    // (initialized empty, growing via `extend_from_slice` across each row's
                    // fragments before copying into `data`). Worst-case simultaneous realloc
                    // peak for `block` is `< 3 * max_u` (and bounded by `next_power_of_two(max_u) * 2`).
                    let data_peak = if may_grow_data {
                        prealloc_u.max(total_u.saturating_mul(3))
                    } else {
                        prealloc_u.max(total_u)
                    };
                    let block_peak = max_u.saturating_mul(3).max(
                        max_u
                            .checked_next_power_of_two()
                            .unwrap_or(usize::MAX / 2)
                            .saturating_mul(2),
                    );
                    let concat_view_bytes = data_peak
                        .saturating_add(block_peak)
                        .saturating_add(chunk_len.saturating_mul(16))
                        .saturating_add(chunk_len.div_ceil(8));
                    concat_view_bytes.max(var_string_builder_bytes(
                        &out_dt,
                        chunk_len,
                        prealloc_u.max(total_u),
                        max_u,
                        false,
                    ))
                } else {
                    let data_for_builder = if may_grow_data {
                        prealloc_u.max(total_u.saturating_mul(3))
                    } else {
                        prealloc_u.max(total_u)
                    };
                    var_string_builder_bytes(&out_dt, chunk_len, data_for_builder, max_u, false)
                };
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch.saturating_add(builder),
                    out_total_bytes: total_u,
                    out_max_item_bytes: max_u,
                });
            }
            "upper" | "lower" => {
                let total_u = child_costs
                    .first()
                    .map_or(0, |c| c.out_total_bytes.saturating_mul(4));
                let max_u = child_costs
                    .first()
                    .map_or(0, |c| c.out_max_item_bytes.saturating_mul(4));
                let builder = var_string_builder_bytes(&out_dt, chunk_len, total_u, max_u, false);
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch.saturating_add(builder),
                    out_total_bytes: total_u,
                    out_max_item_bytes: max_u,
                });
            }
            "substr" | "substring" => {
                let total_u = child_costs.first().map_or(0, |c| c.out_total_bytes);
                let max_u = child_costs.first().map_or(0, |c| c.out_max_item_bytes);
                let builder = var_string_builder_bytes(&out_dt, chunk_len, total_u, max_u, false);
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(builder),
                    out_total_bytes: total_u,
                    out_max_item_bytes: max_u,
                });
            }
            "btrim" | "ltrim" | "rtrim" | "trim" => {
                let total_u = child_costs.first().map_or(0, |c| c.out_total_bytes);
                let max_u = child_costs.first().map_or(0, |c| c.out_max_item_bytes);
                let builder = var_string_builder_bytes(&out_dt, chunk_len, total_u, max_u, false);
                // DataFusion `general_trim` collects pattern characters into a
                // `Vec<char>` (`4 B/char`) grown from empty; bound simultaneous
                // realloc overlap (`old + new <= 3 * chars_bytes`).
                let pattern_ws = if let Some(pat_cost) = child_costs.get(1) {
                    let chars_bytes = pat_cost
                        .out_max_item_bytes
                        .saturating_mul(std::mem::size_of::<char>());
                    chars_bytes.saturating_mul(3).max(
                        chars_bytes
                            .checked_next_power_of_two()
                            .unwrap_or(usize::MAX / 2)
                            .saturating_mul(2),
                    )
                } else {
                    0
                };
                // DataFusion trim uses `[Hint::Pad, Hint::AcceptsSingular]`.
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedMaskOrSingular(&[true, false]),
                );
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(pattern_ws)
                        .saturating_add(builder),
                    out_total_bytes: total_u,
                    out_max_item_bytes: max_u,
                });
            }
            "strpos" => {
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                let own = chunk_len
                    .saturating_mul(fixed_width_bytes(&out_dt))
                    .saturating_add(chunk_len.div_ceil(8));
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch.saturating_add(broadcast).saturating_add(own),
                    out_total_bytes: 0,
                    out_max_item_bytes: 0,
                });
            }
            "starts_with" | "ends_with" | "contains" => {
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedMaskOrSingular(&[false, false]),
                );
                // Account for internal `arrow::compute::kernels::cast::cast`
                // when argument string types differ (e.g., `Utf8` vs `LargeUtf8`
                // or `Utf8View`).
                let mut coercion_cast_bytes = 0usize;
                if args.len() == 2 {
                    let schema = slice.schema();
                    if let (Ok(dt0), Ok(dt1)) = (
                        args[0].data_type(schema.as_ref()),
                        args[1].data_type(schema.as_ref()),
                    ) && dt0 != dt1
                    {
                        let target_dt = if matches!(dt0, DataType::Utf8View)
                            || matches!(dt1, DataType::Utf8View)
                        {
                            DataType::Utf8View
                        } else if matches!(dt0, DataType::LargeUtf8)
                            || matches!(dt1, DataType::LargeUtf8)
                        {
                            DataType::LargeUtf8
                        } else {
                            DataType::Utf8
                        };
                        for (arg, (dt, cost)) in
                            args.iter().zip([dt0, dt1].iter().zip(child_costs.iter()))
                        {
                            if *dt != target_dt {
                                let (arg_len, arg_total) = if expr_is_scalar(arg) {
                                    (1, cost.out_max_item_bytes)
                                } else {
                                    (chunk_len, cost.out_total_bytes)
                                };
                                coercion_cast_bytes =
                                    coercion_cast_bytes.saturating_add(var_string_builder_bytes(
                                        &target_dt,
                                        arg_len,
                                        arg_total,
                                        cost.out_max_item_bytes,
                                        false,
                                    ));
                            }
                        }
                    }
                }
                let own = chunk_len
                    .saturating_mul(fixed_width_bytes(&out_dt))
                    .saturating_add(chunk_len.div_ceil(8));
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(coercion_cast_bytes)
                        .saturating_add(own),
                    out_total_bytes: 0,
                    out_max_item_bytes: 0,
                });
            }
            "character_length" | "char_length" | "length" => {
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedMaskOrSingular(&[false]),
                );
                let own = chunk_len
                    .saturating_mul(fixed_width_bytes(&out_dt))
                    .saturating_add(chunk_len.div_ceil(8));
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch.saturating_add(broadcast).saturating_add(own),
                    out_total_bytes: 0,
                    out_max_item_bytes: 0,
                });
            }
            "regexp_like" => {
                let regex_bytes = regex_compile_bytes(&args[1], args.get(2), slice, false);
                let row_input_bytes = child_costs.first().map_or(0, |c| c.out_total_bytes);
                let broadcast = scalar_broadcast_bytes(
                    args,
                    &child_costs,
                    slice,
                    chunk_len,
                    ScalarBroadcastPolicy::MixedPadOrSingular,
                );
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch
                        .saturating_add(broadcast)
                        .saturating_add(regex_bytes)
                        .saturating_add(row_input_bytes)
                        .saturating_add(chunk_len.div_ceil(8)),
                    out_total_bytes: 0,
                    out_max_item_bytes: 0,
                });
            }
            _ => {
                let own = chunk_len
                    .saturating_mul(fixed_width_bytes(&out_dt))
                    .saturating_add(chunk_len.div_ceil(8));
                return Ok(ExprSliceCost {
                    scratch_bytes: child_scratch.saturating_add(own),
                    out_total_bytes: 0,
                    out_max_item_bytes: 0,
                });
            }
        }
    }

    if is_expr::<CastExpr>(expr) || is_expr::<TryCastExpr>(expr) {
        let Some(src_expr) = expr.children().into_iter().next() else {
            return Err(DataFusionError::ResourcesExhausted(
                "cannot bound variable-width cast without source expression under finite MemoryPool"
                    .to_string(),
            ));
        };
        let src_dt = src_expr.data_type(slice.schema().as_ref())?;
        let child = estimate_tier2_slice_bytes(src_expr, slice)?;
        if is_var_width_string_or_binary(&out_dt) {
            let (total_u, max_u) = if is_var_width_string_or_binary(&src_dt) {
                (child.out_total_bytes, child.out_max_item_bytes)
            } else if let Some(max_per_row) = cast_source_max_formatted_bytes(&src_dt) {
                (chunk_len.saturating_mul(max_per_row), max_per_row)
            } else {
                return Err(DataFusionError::ResourcesExhausted(format!(
                    "cannot bound variable-width cast from {src_dt:?} to {out_dt:?} under finite MemoryPool"
                )));
            };
            let builder = var_string_builder_bytes(&out_dt, chunk_len, total_u, max_u, false);
            return Ok(ExprSliceCost {
                scratch_bytes: child.scratch_bytes.saturating_add(builder),
                out_total_bytes: total_u,
                out_max_item_bytes: max_u,
            });
        }
        let own = chunk_len
            .saturating_mul(fixed_width_bytes(&out_dt))
            .saturating_add(chunk_len.div_ceil(8));
        return Ok(ExprSliceCost {
            scratch_bytes: child.scratch_bytes.saturating_add(own),
            out_total_bytes: 0,
            out_max_item_bytes: 0,
        });
    }

    if let Some(case_expr) = downcast_expr::<CaseExpr>(expr) {
        let mut child_scratch = 0usize;
        let mut sum_total = 0usize;
        let mut max_item = 0usize;
        let mut base_copy_bytes = 0usize;
        if let Some(base) = case_expr.expr() {
            let base_cost = estimate_tier2_slice_bytes(base, slice)?;
            child_scratch = child_scratch.saturating_add(base_cost.scratch_bytes);
            let base_dt = base.data_type(slice.schema().as_ref())?;
            base_copy_bytes = if is_var_width_string_or_binary(&base_dt) {
                var_string_builder_bytes(
                    &base_dt,
                    chunk_len,
                    base_cost.out_total_bytes,
                    base_cost.out_max_item_bytes,
                    false,
                )
            } else {
                chunk_len
                    .saturating_mul(fixed_width_bytes(&base_dt))
                    .saturating_add(chunk_len.div_ceil(8))
            };
        }
        for (when_expr, then_expr) in case_expr.when_then_expr() {
            let w = estimate_tier2_slice_bytes(when_expr, slice)?;
            let t = estimate_tier2_slice_bytes(then_expr, slice)?;
            child_scratch = child_scratch
                .saturating_add(w.scratch_bytes)
                .saturating_add(t.scratch_bytes);
            sum_total = sum_total.saturating_add(t.out_total_bytes);
            max_item = max_item.max(t.out_max_item_bytes);
        }
        if let Some(else_expr) = case_expr.else_expr() {
            let e = estimate_tier2_slice_bytes(else_expr, slice)?;
            child_scratch = child_scratch.saturating_add(e.scratch_bytes);
            sum_total = sum_total.saturating_add(e.out_total_bytes);
            max_item = max_item.max(e.out_max_item_bytes);
        }
        // Disjoint rows can select different THEN/ELSE branches, so the merged
        // output can reach the sum of all branch totals (capped by
        // `chunk_len * max_item` since each row selects at most one branch).
        let combined_total = sum_total.min(chunk_len.saturating_mul(max_item));
        // Row-index vectors (`remainder_rows`, `then_rows`, `next_rows`,
        // `ResultBuilder` partial indices, and `when_value`/mask bitmaps) plus
        // 2x output bytes (`ResultBuilder` partial branch arrays + final merged output).
        let row_index_ws = chunk_len.saturating_mul(24).saturating_add(base_copy_bytes);
        if is_var_width_string_or_binary(&out_dt) {
            let builder =
                var_string_builder_bytes(&out_dt, chunk_len, combined_total, max_item, false);
            return Ok(ExprSliceCost {
                scratch_bytes: child_scratch
                    .saturating_add(row_index_ws)
                    .saturating_add(builder.saturating_mul(2)),
                out_total_bytes: combined_total,
                out_max_item_bytes: max_item,
            });
        }
        let own = chunk_len
            .saturating_mul(fixed_width_bytes(&out_dt))
            .saturating_add(chunk_len.div_ceil(8))
            .saturating_mul(2);
        return Ok(ExprSliceCost {
            scratch_bytes: child_scratch
                .saturating_add(row_index_ws)
                .saturating_add(own),
            out_total_bytes: 0,
            out_max_item_bytes: 0,
        });
    }

    // Other nodes (NotExpr, NegativeExpr, IsNullExpr, IsNotNullExpr, InListExpr)
    let mut child_scratch = 0usize;
    let mut max_total = 0usize;
    let mut max_item = 0usize;
    for child in expr.children() {
        let c = estimate_tier2_slice_bytes(child, slice)?;
        child_scratch = child_scratch.saturating_add(c.scratch_bytes);
        max_total = max_total.max(c.out_total_bytes);
        max_item = max_item.max(c.out_max_item_bytes);
    }
    if is_var_width_string_or_binary(&out_dt) {
        let builder = var_string_builder_bytes(&out_dt, chunk_len, max_total, max_item, false);
        Ok(ExprSliceCost {
            scratch_bytes: child_scratch.saturating_add(builder),
            out_total_bytes: max_total,
            out_max_item_bytes: max_item,
        })
    } else {
        let own = chunk_len
            .saturating_mul(fixed_width_bytes(&out_dt))
            .saturating_add(chunk_len.div_ceil(8));
        Ok(ExprSliceCost {
            scratch_bytes: child_scratch.saturating_add(own),
            out_total_bytes: 0,
            out_max_item_bytes: 0,
        })
    }
}

/// Estimate query coercion bytes allocated by `normalize_vector_query_to_fsl`
/// when coercing a `Float32` query to `Float16` or `Float64`.
fn estimate_query_coercion_bytes(query: &dyn Array, shape: &VectorColumnShape) -> usize {
    let (inner_dt, num_elems) = match query.data_type() {
        DataType::FixedSizeList(field, width) => (
            field.data_type(),
            query.len().saturating_mul((*width).max(0) as usize),
        ),
        DataType::List(field) => {
            let list = query.as_list::<i32>();
            let offsets = list.value_offsets();
            let items = (offsets[list.len()] - offsets[0]).max(0) as usize;
            match field.data_type() {
                DataType::FixedSizeList(inner, w) => (
                    inner.data_type(),
                    items.saturating_mul((*w).max(0) as usize),
                ),
                dt => (dt, items),
            }
        }
        DataType::LargeList(field) => {
            let list = query.as_list::<i64>();
            let offsets = list.value_offsets();
            let items = (offsets[list.len()] - offsets[0]).max(0) as usize;
            match field.data_type() {
                DataType::FixedSizeList(inner, w) => (
                    inner.data_type(),
                    items.saturating_mul((*w).max(0) as usize),
                ),
                dt => (dt, items),
            }
        }
        dt => (dt, query.len()),
    };
    if inner_dt == &DataType::Float32 && &shape.element != inner_dt && shape.element.is_floating() {
        num_elems.saturating_mul(shape.element.primitive_width().unwrap_or(8))
    } else {
        0
    }
}

/// Brute-force KNN over an active memtable without an HNSW. Produces the same
/// output schema as [`super::VectorIndexExec`].
#[derive(Clone)]
pub struct MemTableBruteForceVectorExec {
    batch_store: Arc<BatchStore>,
    query: VectorQuery,
    readable_count: usize,
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    with_row_id: bool,
    /// Optional prefilter predicate, compiled against the memtable schema.
    /// Applied per row before the top-k cut so the KNN only ranks matching
    /// rows (true prefilter, not a lossy post-filter on the top-k).
    filter: Option<PhysicalExprRef>,
    /// Primary-key columns. When set, only the newest version of each PK is
    /// eligible for top-k. With a filter, this evaluates the predicate against
    /// the current PK version instead of falling back to a stale older version.
    pk_columns: Option<Vec<String>>,
    /// Key index for newest-version checks; filter indexes to narrow the
    /// prefilter's rows.
    indexes: Option<Arc<IndexStore>>,
    /// The prefilter as searches in `indexes`, when they answer some of it.
    index_filter: Option<IndexFilter>,
    /// Pre-resolved vector column shape from the full memtable schema so an
    /// empty memtable with a projection excluding the vector column still
    /// recognizes valid multi-token queries instead of failing closed.
    column_shape: Option<VectorColumnShape>,
}

impl Debug for MemTableBruteForceVectorExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemTableBruteForceVectorExec")
            .field("column", &self.query.column)
            .field("k", &self.query.k)
            .field("readable_count", &self.readable_count)
            .field("with_row_id", &self.with_row_id)
            .finish()
    }
}

impl MemTableBruteForceVectorExec {
    /// Build the exec. `base_schema` is the post-projection row schema (no
    /// `_distance`, no `_rowid`); `_distance` is appended unconditionally and
    /// `_rowid` only when `with_row_id` is set, matching [`VectorIndexExec`].
    pub fn new(
        batch_store: Arc<BatchStore>,
        query: VectorQuery,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        base_schema: SchemaRef,
        with_row_id: bool,
    ) -> Result<Self> {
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
            query,
            readable_count,
            projection,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            with_row_id,
            filter: None,
            pk_columns: None,
            indexes: None,
            index_filter: None,
            column_shape: None,
        })
    }

    /// Attach an optional prefilter predicate (compiled against the memtable
    /// schema). Rows that fail the predicate are excluded before the top-k cut.
    ///
    /// Under an `UnboundedMemoryPool` (DataFusion's default `TaskContext`), all
    /// predicates run unchanged with zero extra overhead. Under a finite/bounded
    /// `MemoryPool`, predicates whose evaluation scratch memory cannot be
    /// statically or dynamically bounded (e.g., custom UDFs or casts to
    /// variable-width strings from nested/dictionary types) fail closed with
    /// `DataFusionError::ResourcesExhausted` before evaluation. Callers such as
    /// `MemTableScanner` or `LsmVectorSearchPlanner` that require such
    /// expressions under a finite pool can evaluate them in a post-scan
    /// `FilterExec` or rewrite them with supported SQL built-ins / scalar
    /// index pushdown.
    pub fn with_filter(mut self, filter: Option<PhysicalExprRef>) -> Self {
        self.filter = filter;
        self
    }

    /// Provide the primary-key columns so search keeps only the newest version
    /// of each PK (see `pk_columns`).
    pub fn with_pk_columns(mut self, pk_columns: Option<Vec<String>>) -> Self {
        self.pk_columns = pk_columns.filter(|columns| !columns.is_empty());
        self
    }

    /// Use the memtable's indexes to skip or narrow newest-version checks.
    /// Required by [`Self::with_index_filter`].
    pub fn with_indexes(mut self, indexes: Arc<IndexStore>) -> Self {
        self.indexes = Some(indexes);
        self
    }

    /// Narrow the prefilter's rows with `expr`, the indexed part of the filter;
    /// `covers_filter` if it is the whole filter. Inert without [`Self::with_indexes`].
    pub fn with_index_filter(mut self, expr: ScalarIndexExpr, covers_filter: bool) -> Self {
        self.index_filter = Some(IndexFilter {
            expr,
            covers_filter,
        });
        self
    }

    /// Supply the vector column shape resolved against the full memtable schema
    /// so projected scans over an empty memtable do not misclassify the vector
    /// column as missing.
    pub(in crate::dataset::mem_wal) fn with_column_shape(
        mut self,
        column_shape: Option<VectorColumnShape>,
    ) -> Self {
        self.column_shape = column_shape;
        self
    }

    fn eval_predicate_to_bool_array(
        predicate: &PhysicalExprRef,
        batch: &RecordBatch,
    ) -> DataFusionResult<BooleanArray> {
        // Propagate DataFusionError directly so `ResourcesExhausted` and typed
        // `External` errors originating inside predicate evaluation preserve
        // exact error identity.
        let values = predicate.evaluate(batch)?.into_array(batch.num_rows())?;
        let mask = values
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| {
                unwrap_lance_error(Error::invalid_input(
                    "vector prefilter predicate did not evaluate to boolean".to_string(),
                ))
            })?
            .clone();
        Ok(mask)
    }

    fn eval_micro_batched_mask(
        projected_filter: &PhysicalExprRef,
        filter_batch: &RecordBatch,
        copy_depth: usize,
        has_column_regex: bool,
        batch_res: &MemoryReservation,
    ) -> DataFusionResult<BooleanArray> {
        let n = filter_batch.num_rows();
        let out_mask_bytes = n.div_ceil(8).saturating_mul(2);
        try_grow_bytes(Some(batch_res), out_mask_bytes)?;

        let compact_for_concat = expr_has_concat(projected_filter);
        let slice_wrapper_bytes = batch_slice_wrapper_bytes(filter_batch);
        let mut values_builder = BooleanBufferBuilder::new(n);
        let mut nulls_builder = BooleanBufferBuilder::new(n);
        let mut any_null = false;
        let mut offset = 0usize;

        while offset < n {
            let mut chunk_len = if has_column_regex {
                1
            } else {
                TIER2_MICRO_BATCH_ROWS.min(n - offset)
            };
            loop {
                let slice_res = batch_res.new_empty();
                try_grow_bytes(Some(&slice_res), slice_wrapper_bytes)?;
                let raw_slice = filter_batch.slice(offset, chunk_len);
                let eval_slice = if compact_for_concat {
                    let compact_col_bytes = compact_filter_slice_bytes(&raw_slice);
                    if compact_col_bytes > 0 {
                        let compact_bytes = compact_col_bytes
                            .saturating_add(chunk_len.saturating_mul(std::mem::size_of::<u32>()));
                        match try_grow_bytes(Some(&slice_res), compact_bytes) {
                            Ok(()) => compact_filter_slice(&raw_slice)?,
                            Err(err) => {
                                drop(raw_slice);
                                drop(slice_res);
                                if chunk_len > 1 {
                                    chunk_len = (chunk_len / 2).max(1);
                                    continue;
                                }
                                return Err(err);
                            }
                        }
                    } else {
                        raw_slice
                    }
                } else {
                    raw_slice
                };

                let expr_cost = estimate_tier2_slice_bytes(projected_filter, &eval_slice)?;
                let selection_copy = if copy_depth > 0 {
                    copy_depth.saturating_mul(exact_filter_slice_copy_bytes(&eval_slice))
                } else {
                    0
                };
                let slice_bytes = expr_cost.scratch_bytes.saturating_add(selection_copy);
                match try_grow_bytes(Some(&slice_res), slice_bytes) {
                    Ok(()) => {
                        let chunk_mask =
                            Self::eval_predicate_to_bool_array(projected_filter, &eval_slice)?;
                        for r in 0..chunk_len {
                            let valid = chunk_mask.is_valid(r);
                            any_null |= !valid;
                            nulls_builder.append(valid);
                            values_builder.append(valid && chunk_mask.value(r));
                        }
                        drop(chunk_mask);
                        drop(eval_slice);
                        drop(slice_res);
                        offset += chunk_len;
                        break;
                    }
                    Err(err) => {
                        drop(eval_slice);
                        drop(slice_res);
                        if chunk_len > 1 {
                            chunk_len = (chunk_len / 2).max(1);
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
        }

        let values = values_builder.finish();
        let nulls = any_null.then(|| NullBuffer::new(nulls_builder.finish()));
        Ok(BooleanArray::new(values, nulls))
    }

    /// Evaluate the prefilter predicate against a memtable batch with zero-copy
    /// filter-column projection and 3-tier proven-bound admission under a
    /// bounded `MemoryPool`.
    fn filter_mask_with_memory(
        &self,
        batch: &RecordBatch,
        prepared_filter: Option<&mut (Vec<usize>, PhysicalExprRef, usize, Option<PredicateTier>)>,
        batch_res: Option<&MemoryReservation>,
    ) -> DataFusionResult<Option<BooleanArray>> {
        let Some((col_indices, projected_filter, depth, cached_tier)) = prepared_filter else {
            return Ok(None);
        };
        let n = batch.num_rows();
        if n == 0 {
            return Ok(Some(BooleanArray::from(Vec::<bool>::new())));
        }
        // Keep projected filter-batch containers and any transient Prepared
        // Blob v2 descriptor columns accounted in a scoped reservation that
        // releases automatically when `filter_batch` drops on return.
        let filter_batch_res = batch_res.map(MemoryReservation::new_empty);
        if filter_batch_res.is_some() && !col_indices.is_empty() {
            let proj_bytes = vec_capacity_bytes::<ArrayRef>(col_indices.len())
                .saturating_add(vec_capacity_bytes::<FieldRef>(col_indices.len()))
                .saturating_add(ARROW_ARC_HEADER_BYTES)
                .saturating_add(
                    col_indices
                        .len()
                        .saturating_mul(std::mem::size_of::<FieldRef>()),
                )
                .saturating_add(schema_metadata_bytes(batch.schema().metadata()));
            try_grow_bytes(filter_batch_res.as_ref(), proj_bytes)?;
        }
        let mut filter_batch = project_filter_batch(batch, col_indices)?;
        if batch_has_prepared_blob(&filter_batch) {
            if filter_batch_res.is_some() {
                let desc_bytes = estimate_prepared_blob_descriptor_bytes(&filter_batch);
                try_grow_bytes(filter_batch_res.as_ref(), desc_bytes)?;
            }
            filter_batch = scan_record_batch(&filter_batch)?;
        }

        let Some(res) = batch_res else {
            return Self::eval_predicate_to_bool_array(projected_filter, &filter_batch).map(Some);
        };

        let tier = *cached_tier.get_or_insert_with(|| {
            classify_predicate(projected_filter, filter_batch.schema().as_ref())
        });
        match tier {
            PredicateTier::Tier1 {
                non_leaf_bytes_per_row,
            } => {
                let final_mask_bytes = n.div_ceil(8).saturating_mul(2);
                let and_or_copy = if *depth > 0 {
                    (*depth).saturating_mul(exact_filter_slice_copy_bytes(&filter_batch))
                } else {
                    0
                };
                let full_bytes = n
                    .saturating_mul(non_leaf_bytes_per_row)
                    .saturating_add(final_mask_bytes)
                    .saturating_add(and_or_copy);
                let prev_size = res.size();
                match try_grow_bytes(Some(res), full_bytes) {
                    Ok(()) => {
                        let mask =
                            Self::eval_predicate_to_bool_array(projected_filter, &filter_batch)?;
                        shrink_reservation_to(
                            Some(res),
                            prev_size.saturating_add(final_mask_bytes),
                        );
                        Ok(Some(mask))
                    }
                    Err(err) => {
                        if *depth > 0 && n > 1 {
                            Self::eval_micro_batched_mask(
                                projected_filter,
                                &filter_batch,
                                *depth,
                                false,
                                res,
                            )
                            .map(Some)
                        } else {
                            Err(err)
                        }
                    }
                }
            }
            PredicateTier::Tier2 { has_column_regex } => Self::eval_micro_batched_mask(
                projected_filter,
                &filter_batch,
                *depth,
                has_column_regex,
                res,
            )
            .map(Some),
            PredicateTier::Tier3Refuse => Err(DataFusionError::ResourcesExhausted(format!(
                "MemTableBruteForceVectorExec refused unverified prefilter expression under bounded memory pool: {projected_filter}"
            ))),
        }
    }

    /// Build a row validity mask keeping only `rows` when `rows` is a strict
    /// subset of `0..num_rows`. Returns `None` when every row is kept.
    fn kept_rows_null_buffer(num_rows: usize, rows: &[u32]) -> Option<NullBuffer> {
        if rows.len() == num_rows {
            return None;
        }
        let mut valid = vec![false; num_rows];
        for &row in rows {
            valid[row as usize] = true;
        }
        Some(NullBuffer::from(valid))
    }

    /// Construct a zero-copy `ListArray` sharing `list`'s offsets and child
    /// token buffers with an intersected outer document null bitmap so
    /// `DistanceType::multivec` skips excluded rows without copying tokens.
    fn mask_multivector_list(list: &ListArray, effective_nulls: Option<NullBuffer>) -> ListArray {
        let DataType::List(item_field) = list.data_type() else {
            unreachable!("multivector column must be List<FixedSizeList>");
        };
        ListArray::new(
            item_field.clone(),
            list.offsets().clone(),
            list.values().clone(),
            effective_nulls,
        )
    }

    /// Resolve the vector column's shape from the planner-supplied full-schema
    /// shape or the first visible batch schema (falling back to any stored
    /// batch or `output_schema` when the store has no visible rows so direct
    /// callers still fail closed on bad metrics).
    fn resolve_column_shape(&self, column_name: &str) -> Result<Option<VectorColumnShape>> {
        if let Some(shape) = &self.column_shape {
            return Ok(Some(shape.clone()));
        }
        if let Some(batch) = self
            .batch_store
            .iter()
            .take(self.readable_count)
            .find(|b| b.num_rows > 0)
        {
            return resolve_vector_column_shape(batch.data.schema().as_ref(), column_name)
                .map(Some);
        }
        if let Some(batch) = self.batch_store.iter().next() {
            return resolve_vector_column_shape(batch.data.schema().as_ref(), column_name)
                .map(Some);
        }
        if resolve_field_in_schema(self.output_schema.as_ref(), column_name).is_some() {
            return resolve_vector_column_shape(self.output_schema.as_ref(), column_name).map(Some);
        }
        Ok(None)
    }

    /// Ascending candidate positions from the filter indexes (`None`: every
    /// visible row), and whether they are exactly the rows the filter keeps.
    fn index_candidates_with_memory(
        &self,
        max_readable_row: u64,
        cand_res: Option<&MemoryReservation>,
    ) -> DataFusionResult<(Option<Vec<u64>>, bool)> {
        let (Some(indexes), Some(index_filter)) = (&self.indexes, &self.index_filter) else {
            return Ok((None, false));
        };
        let visible_rows = max_readable_row.saturating_add(1);

        // Fast path on MemoryLimit::Infinite.
        let Some(res) = cand_res else {
            let ctx = SearchContext::new(max_readable_row);
            return Ok(
                match evaluate_index_filter(&index_filter.expr, indexes, &ctx) {
                    Ok(result) => {
                        let settled = result.is_exact() && index_filter.covers_filter;
                        if result.at_most.len() == visible_rows {
                            (None, settled)
                        } else {
                            (Some(result.at_most.into()), settled)
                        }
                    }
                    Err(error) => {
                        log::warn!(
                            "a memtable index failed to search {}; filtering every row instead: {error}",
                            index_filter.expr
                        );
                        (None, false)
                    }
                },
            );
        };

        let total_rows = self.batch_store.total_rows().max(visible_rows as usize);
        let probe =
            estimate_index_filter_tree(&index_filter.expr, indexes, visible_rows, total_rows, None);

        // Case 2: non-BTree plugin with physical recheck available -> skip index
        // prefilter under bounded pool and stream exact physical recheck.
        if self.filter.is_some() && !probe.all_btree_leaves {
            return Ok((None, false));
        }

        if self.filter.is_some() {
            // Case 1: all BTree leaves + physical recheck fallback.
            let target_root_budget = (visible_rows / 4).max(1024).min(visible_rows);
            let mut leaf_budget = (target_root_budget / (probe.leaf_count.max(1) as u64))
                .max(64)
                .min(visible_rows);
            loop {
                let cost = estimate_index_filter_tree(
                    &index_filter.expr,
                    indexes,
                    visible_rows,
                    total_rows,
                    Some(leaf_budget),
                );
                match try_grow_bytes(Some(res), cost.peak_bytes) {
                    Ok(()) => break,
                    Err(_) => {
                        if leaf_budget <= 64 {
                            // Too tight even for minimum leaf budget -> streaming physical recheck.
                            shrink_reservation_to(Some(res), 0);
                            return Ok((None, false));
                        }
                        leaf_budget = (leaf_budget / 2).max(64);
                    }
                }
            }

            let ctx = SearchContext::new(max_readable_row).with_match_budget(leaf_budget);
            match evaluate_index_filter(&index_filter.expr, indexes, &ctx) {
                Ok(result) => {
                    let settled = result.is_exact() && index_filter.covers_filter;
                    let match_count = result.at_most.len();
                    if match_count == visible_rows || match_count > target_root_budget {
                        drop(result);
                        shrink_reservation_to(Some(res), 0);
                        return Ok((None, false));
                    }
                    let vec_bytes =
                        (match_count as usize).saturating_mul(std::mem::size_of::<u64>());
                    if try_grow_bytes(Some(res), vec_bytes).is_err() {
                        drop(result);
                        shrink_reservation_to(Some(res), 0);
                        return Ok((None, false));
                    }
                    let positions: Vec<u64> = result.at_most.into();
                    try_resize_bytes(
                        Some(res),
                        positions
                            .capacity()
                            .saturating_mul(std::mem::size_of::<u64>()),
                    )?;
                    Ok((Some(positions), settled))
                }
                Err(error) => {
                    log::warn!(
                        "a memtable index failed to search {}; filtering every row instead: {error}",
                        index_filter.expr
                    );
                    shrink_reservation_to(Some(res), 0);
                    Ok((None, false))
                }
            }
        } else {
            // Case 3: no physical recheck available -> fail closed if peak cannot fit.
            try_grow_bytes(Some(res), probe.peak_bytes)?;
            let ctx = SearchContext::new(max_readable_row);
            match evaluate_index_filter(&index_filter.expr, indexes, &ctx) {
                Ok(result) => {
                    let settled = result.is_exact() && index_filter.covers_filter;
                    if result.at_most.len() == visible_rows {
                        drop(result);
                        shrink_reservation_to(Some(res), 0);
                        return Ok((None, settled));
                    }
                    let vec_bytes =
                        (result.at_most.len() as usize).saturating_mul(std::mem::size_of::<u64>());
                    try_grow_bytes(Some(res), vec_bytes)?;
                    let positions: Vec<u64> = result.at_most.into();
                    try_resize_bytes(
                        Some(res),
                        positions
                            .capacity()
                            .saturating_mul(std::mem::size_of::<u64>()),
                    )?;
                    Ok((Some(positions), settled))
                }
                Err(error) => {
                    log::warn!(
                        "a memtable index failed to search {}; filtering every row instead: {error}",
                        index_filter.expr
                    );
                    shrink_reservation_to(Some(res), 0);
                    Ok((None, false))
                }
            }
        }
    }

    /// Push one finite distance candidate into the bounded top-`k` max-heap,
    /// applying inclusive lower and exclusive upper distance bounds upfront.
    #[inline]
    fn push_topk(
        &self,
        heap: &mut BinaryHeap<RankedCandidate>,
        distance: f32,
        position: u64,
        heap_res: Option<&MemoryReservation>,
    ) -> DataFusionResult<()> {
        if !distance.is_finite() {
            return Ok(());
        }
        if let Some(lb) = self.query.distance_lower_bound
            && distance < lb
        {
            return Ok(());
        }
        if let Some(ub) = self.query.distance_upper_bound
            && distance >= ub
        {
            return Ok(());
        }
        let candidate = RankedCandidate { distance, position };
        if heap.len() < self.query.k {
            reserve_heap(heap, heap_res).map_err(unwrap_lance_error)?;
            heap.push(candidate);
        } else if let Some(&worst) = heap.peek()
            && candidate < worst
        {
            heap.pop();
            heap.push(candidate);
        }
        Ok(())
    }

    /// Apply `newest` filtering and score `rows` from `scan_batch`, pushing
    /// competitive hits into `heap`.
    #[allow(clippy::too_many_arguments)]
    fn score_batch(
        &self,
        start: u64,
        max_readable_row: u64,
        scan_batch: &RecordBatch,
        mut rows: Vec<u32>,
        newest: &Newest,
        shape: &VectorColumnShape,
        distance_type: DistanceType,
        query_flat: &Arc<dyn Array>,
        num_query_tokens: usize,
        heap: &mut BinaryHeap<RankedCandidate>,
        heap_res: Option<&MemoryReservation>,
        batch_res: Option<&MemoryReservation>,
    ) -> DataFusionResult<()> {
        let column_name = self.query.column.as_str();
        // Only a key's newest version is eligible, so a newer non-matching
        // version excludes the key.
        match newest {
            Newest::Any => {}
            Newest::Among(positions) => {
                rows.retain(|&row| positions.contains(&(start + row as u64)));
            }
            Newest::Seek => {
                let (Some(indexes), Some(pk_columns)) = (&self.indexes, &self.pk_columns) else {
                    unreachable!("a seek is chosen only with a key index and key columns");
                };
                let pk_indices = resolve_pk_indices(scan_batch, pk_columns)?;
                let seek_base_bytes = rows
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>())
                    .saturating_add(
                        pk_indices
                            .len()
                            .saturating_mul(std::mem::size_of::<ScalarValue>()),
                    );
                try_grow_bytes(batch_res, seek_base_bytes)?;

                let mut kept = Vec::with_capacity(rows.len());
                let mut values = Vec::with_capacity(pk_indices.len());
                let is_composite = pk_indices.len() > 1;
                let fixed_width_single_pk = !is_composite
                    && scan_batch
                        .column(pk_indices[0])
                        .data_type()
                        .primitive_width()
                        .is_some();
                let row_res = if fixed_width_single_pk {
                    None
                } else {
                    batch_res.map(MemoryReservation::new_empty)
                };
                for row in rows {
                    let r = row as usize;
                    let mut charged_row = false;
                    if row_res.is_some() {
                        let mut scalar_copy_bytes = 0usize;
                        let mut encoded_tuple_bytes = 0usize;
                        for &col_idx in &pk_indices {
                            let col = scan_batch.column(col_idx).as_ref();
                            scalar_copy_bytes =
                                scalar_copy_bytes.saturating_add(scalar_var_heap_bytes_at(col, r));
                            if is_composite {
                                encoded_tuple_bytes = encoded_tuple_bytes
                                    .saturating_add(encoded_value_upper_bound(col, r));
                            }
                        }
                        // BTreeMemIndex::newest_visible allocates a boxed `[u8]` heap copy
                        // inside `InlineBytes` whenever the probe exceeds 23 bytes.
                        let btree_probe_copy_bytes = if is_composite {
                            if encoded_tuple_bytes > BTREE_INLINE_BYTES_CAP {
                                encoded_tuple_bytes
                            } else {
                                0
                            }
                        } else if scalar_copy_bytes > BTREE_INLINE_BYTES_CAP {
                            scalar_copy_bytes
                        } else {
                            0
                        };
                        let probe_bytes = scalar_copy_bytes
                            .saturating_add(encoded_tuple_bytes)
                            .saturating_add(btree_probe_copy_bytes);
                        if probe_bytes > 0 {
                            try_grow_bytes(row_res.as_ref(), probe_bytes)?;
                            charged_row = true;
                        }
                    }
                    values.clear();
                    for &col_idx in &pk_indices {
                        values.push(ScalarValue::try_from_array(scan_batch.column(col_idx), r)?);
                    }
                    let is_newest =
                        indexes.pk_is_newest(&values, start + row as u64, max_readable_row);
                    values.clear();
                    if charged_row {
                        shrink_reservation_to(row_res.as_ref(), 0);
                    }
                    if is_newest {
                        kept.push(row);
                    }
                }
                drop(row_res);
                rows = kept;
            }
        }
        if rows.is_empty() {
            return Ok(());
        }

        let (column, parent_nulls) = resolve_vector_with_parent_nulls(scan_batch, column_name)
            .map_err(|e| {
                unwrap_lance_error(Error::invalid_input(format!(
                    "Vector column '{}' not found in memtable schema: {}",
                    column_name, e
                )))
            })?;

        if shape.is_multivector {
            let list = column.as_list_opt::<i32>().ok_or_else(|| {
                unwrap_lance_error(Error::invalid_input(format!(
                    "Multivector column '{}' must be List<FixedSizeList>; got {:?}",
                    column_name,
                    column.data_type()
                )))
            })?;
            let DataType::List(item_field) = list.data_type() else {
                unreachable!("as_list_opt::<i32> guarantees DataType::List");
            };
            let offsets = list.value_offsets();
            let start_tok = offsets[0] as usize;
            let end_tok = offsets[list.len()] as usize;
            if start_tok == end_tok {
                return Ok(());
            }
            let flat_tokens = list.values().slice(start_tok, end_tok - start_tok);
            let token_fsl = flat_tokens.as_fixed_size_list_opt().ok_or_else(|| {
                unwrap_lance_error(Error::invalid_input(format!(
                    "Multivector column '{}' values must be FixedSizeList; got {:?}",
                    column_name,
                    flat_tokens.data_type()
                )))
            })?;
            let mask_bytes = token_fsl
                .len()
                .div_ceil(8)
                .saturating_add(list.len())
                .saturating_add(list.len().div_ceil(8).saturating_mul(3));
            try_grow_bytes(batch_res, mask_bytes)?;

            let token_mask =
                eligible_fsl_mask(token_fsl, distance_type).map_err(unwrap_lance_error)?;
            let kept_nulls = Self::kept_rows_null_buffer(list.len(), &rows);
            let combined_nulls = NullBuffer::union(parent_nulls.as_ref(), list.nulls());
            let effective_nulls = NullBuffer::union(combined_nulls.as_ref(), kept_nulls.as_ref());

            if token_mask.is_none() {
                // Zero-copy path: reuse original offsets and child token buffers.
                let score_res = batch_res.map(MemoryReservation::new_empty);
                if score_res.is_some() {
                    let elem_size = token_fsl.value_type().primitive_width().unwrap_or(4);
                    // `DistanceType::multivec` copies the full unsliced backing child when
                    // `backing_values.null_count() > 0`.
                    let backing_values = list.values().as_fixed_size_list().values();
                    let null_copy_bytes = if backing_values.null_count() > 0 {
                        backing_values.len().saturating_mul(elem_size)
                    } else {
                        0
                    };
                    let dist_bytes = list
                        .len()
                        .saturating_mul(4)
                        .saturating_add(num_query_tokens.saturating_mul(4))
                        .saturating_add(null_copy_bytes);
                    try_grow_bytes(score_res.as_ref(), dist_bytes)?;
                }
                let masked;
                let scoring_list = if kept_nulls.is_none()
                    && parent_nulls.as_ref().is_none_or(|n| n.null_count() == 0)
                {
                    list
                } else {
                    masked = Self::mask_multivector_list(list, effective_nulls);
                    &masked
                };
                let distances = distance_type
                    .multivec(query_flat.as_ref(), scoring_list)
                    .map_err(|e| {
                        unwrap_lance_error(Error::invalid_input(format!(
                            "brute-force multivector distance computation failed for column '{}': {}",
                            column_name, e
                        )))
                    })?;
                for row in rows {
                    let dist = distances[row as usize];
                    self.push_topk(heap, dist, start + row as u64, heap_res)?;
                }
                drop(distances);
                drop(score_res);
            } else {
                // Compaction path: strip genuinely ineligible tokens via the shared collector.
                let compact_res = batch_res.map(MemoryReservation::new_empty);
                let idx_est = list
                    .len()
                    .saturating_add(token_fsl.len().saturating_mul(4))
                    .saturating_add(list.len().saturating_add(1).saturating_mul(4));
                try_grow_bytes(compact_res.as_ref(), idx_est)?;

                let (doc_keep, kept_token_indices, new_offsets) =
                    collect_eligible_multivector_indices(
                        offsets,
                        start_tok,
                        end_tok,
                        effective_nulls.as_ref(),
                        token_mask.as_ref(),
                    )
                    .map_err(|e| unwrap_lance_error(Error::invalid_input(e.to_string())))?;
                if kept_token_indices.is_empty() {
                    return Ok(());
                }
                let actual_idx_bytes = doc_keep
                    .capacity()
                    .saturating_add(kept_token_indices.capacity().saturating_mul(4))
                    .saturating_add(new_offsets.capacity().saturating_mul(4));
                try_resize_bytes(compact_res.as_ref(), actual_idx_bytes)?;

                let dim = token_fsl.value_length().max(0) as usize;
                let elem_size = token_fsl.value_type().primitive_width().unwrap_or(4);
                let gathered_elems = kept_token_indices.len().saturating_mul(dim);
                let gather_bytes = {
                    let values_bytes = gathered_elems.saturating_mul(elem_size);
                    let fsl_null_bytes = if token_fsl.nulls().is_some() {
                        kept_token_indices.len().div_ceil(8)
                    } else {
                        0
                    };
                    let val_null_bytes = if token_fsl.values().null_count() > 0 {
                        gathered_elems.div_ceil(8)
                    } else {
                        0
                    };
                    // `gather_fsl_tokens` uses zero-take `copy_prim` for Float32|Float16|Float64|UInt8|Int8.
                    let take_scratch = if matches!(
                        token_fsl.value_type(),
                        DataType::Float32
                            | DataType::Float16
                            | DataType::Float64
                            | DataType::UInt8
                            | DataType::Int8
                    ) {
                        0
                    } else {
                        kept_token_indices.len().saturating_mul(4)
                    };
                    values_bytes
                        .saturating_add(fsl_null_bytes)
                        .saturating_add(val_null_bytes)
                        .saturating_add(take_scratch)
                };
                try_grow_bytes(compact_res.as_ref(), gather_bytes)?;

                let filtered_tokens =
                    gather_fsl_tokens(flat_tokens.as_fixed_size_list(), &kept_token_indices)
                        .map_err(unwrap_lance_error)?;
                let gathered_fsl = filtered_tokens.as_fixed_size_list();
                let kept_docs = new_offsets.len().saturating_sub(1);
                let multivec_null_copy = if gathered_fsl.values().null_count() > 0 {
                    gathered_fsl.values().len().saturating_mul(elem_size)
                } else {
                    0
                };
                let multivec_bytes = kept_docs
                    .saturating_mul(4)
                    .saturating_add(num_query_tokens.saturating_mul(4))
                    .saturating_add(multivec_null_copy);
                // Keep `gathered_fsl` charged simultaneously alongside `multivec`'s
                // output and optional zero-filled null copy until dropped.
                try_grow_bytes(compact_res.as_ref(), multivec_bytes)?;

                let eligible_list = ListArray::new(
                    item_field.clone(),
                    OffsetBuffer::new(new_offsets.into()),
                    filtered_tokens,
                    None,
                );
                let distances = distance_type
                    .multivec(query_flat.as_ref(), &eligible_list)
                    .map_err(|e| {
                        unwrap_lance_error(Error::invalid_input(format!(
                            "brute-force multivector distance computation failed for column '{}': {}",
                            column_name, e
                        )))
                    })?;
                let kept_doc_rows = doc_keep
                    .iter()
                    .enumerate()
                    .filter_map(|(row_idx, &keep)| keep.then_some(row_idx as u64));
                for (row_idx, dist) in kept_doc_rows.zip(distances) {
                    self.push_topk(heap, dist, start + row_idx, heap_res)?;
                }
                drop(eligible_list);
                drop(kept_token_indices);
                drop(doc_keep);
                drop(compact_res);
            }
            return Ok(());
        }

        let column_fsl = column.as_fixed_size_list_opt().ok_or_else(|| {
            unwrap_lance_error(Error::invalid_input(format!(
                "Vector column '{}' must be FixedSizeList; got {:?}",
                column_name,
                column.data_type()
            )))
        })?;

        let dim = column_fsl.value_length() as usize;
        let values_f32 = column_fsl.values().as_primitive_opt::<Float32Type>();
        let score_res = batch_res.map(MemoryReservation::new_empty);
        if score_res.is_some() {
            let n = column_fsl.len();
            let non_f32_mask_bytes = if values_f32.is_none() {
                n.div_ceil(8)
            } else {
                0
            };
            let dist_out_bytes = n.saturating_mul(4).saturating_add(
                if column_fsl.null_count() > 0 || column_fsl.values().null_count() > 0 {
                    n.div_ceil(8)
                } else {
                    0
                },
            );
            let stored_dt = column_fsl.value_type();
            let query_dt = query_flat.data_type();
            let val_len = column_fsl.values().len();
            let has_val_nulls = column_fsl.values().null_count() > 0;
            // Exact lance-linalg dtype dispatch (`distance/arrow.rs:233-246, 256-275`).
            let conversion_and_null_bytes = match (stored_dt, query_dt) {
                (DataType::Int8, _) => {
                    if has_val_nulls {
                        val_len
                    } else {
                        0
                    }
                }
                (DataType::Float32, DataType::Int8) => query_flat
                    .len()
                    .saturating_mul(4)
                    .saturating_add(if has_val_nulls {
                        val_len.saturating_mul(4)
                    } else {
                        0
                    }),
                (DataType::Int16 | DataType::Int32, _) => {
                    let q_f32 = query_flat.len().saturating_mul(4);
                    let v_f32 = val_len.saturating_mul(4);
                    let v_nulls = if has_val_nulls {
                        val_len
                            .div_ceil(8)
                            .saturating_add(val_len.saturating_mul(4))
                    } else {
                        0
                    };
                    q_f32.saturating_add(v_f32).saturating_add(v_nulls)
                }
                (dt, _) => {
                    if has_val_nulls {
                        val_len.saturating_mul(dt.primitive_width().unwrap_or(4))
                    } else {
                        0
                    }
                }
            };
            try_grow_bytes(
                score_res.as_ref(),
                non_f32_mask_bytes
                    .saturating_add(dist_out_bytes)
                    .saturating_add(conversion_and_null_bytes),
            )?;
        }

        let non_f32_mask = if values_f32.is_none() {
            eligible_fsl_mask(column_fsl, distance_type).map_err(unwrap_lance_error)?
        } else {
            None
        };
        let distances = distance_type
            .batch(query_flat.as_ref(), column_fsl)
            .map_err(|e| {
                unwrap_lance_error(Error::invalid_input(format!(
                    "brute-force distance computation failed for column '{}': {}",
                    column_name, e
                )))
            })?;

        for row in rows {
            let row_usize = row as usize;
            if let Some(ref pnulls) = parent_nulls
                && pnulls.is_null(row_usize)
            {
                continue;
            }
            if let Some(vals) = values_f32
                && !is_fsl_row_eligible::<Float32Type>(
                    column_fsl,
                    vals,
                    dim,
                    row_usize,
                    distance_type,
                )
            {
                continue;
            }
            if let Some(ref mask) = non_f32_mask
                && !mask.value(row_usize)
            {
                continue;
            }
            if distances.is_null(row_usize) {
                continue;
            }
            let dist = distances.value(row_usize);
            self.push_topk(heap, dist, start + row as u64, heap_res)?;
        }
        drop(distances);
        drop(score_res);
        Ok(())
    }

    /// Shared SSOT batch-selection & prefilter traversal used by both the
    /// single-pass streaming consumer and the two-pass PK-override consumer.
    ///
    /// Borrows `&stored_batch.data` directly without whole-batch scan
    /// conversion: scoring only touches the numeric vector column and PK
    /// columns, while `filter_mask_with_memory` projects to filter-referenced
    /// columns first and converts only when a referenced column contains a
    /// Prepared Blob v2 field.
    #[allow(clippy::too_many_arguments)]
    fn for_each_filtered_batch<F>(
        &self,
        max_readable_row: u64,
        index_candidates: Option<&[u64]>,
        settled: bool,
        prepared_filter: &mut Option<(Vec<usize>, PhysicalExprRef, usize, Option<PredicateTier>)>,
        root_res: Option<&MemoryReservation>,
        mut on_batch: F,
    ) -> DataFusionResult<()>
    where
        F: FnMut(
            usize,
            u64,
            &RecordBatch,
            Vec<u32>,
            Option<&MemoryReservation>,
        ) -> DataFusionResult<()>,
    {
        let mut current_row: u64 = 0;
        let mut next_candidate = 0usize;
        for (batch_position, stored_batch) in self.batch_store.iter().enumerate() {
            let n = stored_batch.num_rows;
            let start = current_row;
            current_row += n as u64;
            if n == 0 || batch_position >= self.readable_count || start > max_readable_row {
                continue;
            }
            let end = current_row.min(max_readable_row + 1);
            let batch_res = root_res.map(MemoryReservation::new_empty);

            let mut rows: Vec<u32> = match index_candidates {
                Some(positions) => {
                    let first = next_candidate;
                    while next_candidate < positions.len() && positions[next_candidate] < end {
                        next_candidate += 1;
                    }
                    let count = next_candidate - first;
                    if count == 0 {
                        continue;
                    }
                    try_grow_bytes(
                        batch_res.as_ref(),
                        count.saturating_mul(std::mem::size_of::<u32>()),
                    )?;
                    let mut out = Vec::with_capacity(count);
                    for &pos in &positions[first..next_candidate] {
                        out.push((pos - start) as u32);
                    }
                    out
                }
                None => {
                    let count = (end - start) as usize;
                    try_grow_bytes(
                        batch_res.as_ref(),
                        count.saturating_mul(std::mem::size_of::<u32>()),
                    )?;
                    (0..count as u32).collect()
                }
            };
            if rows.is_empty() {
                continue;
            }

            let run_filter = !settled && prepared_filter.is_some();
            if run_filter
                && let Some(mask) = self.filter_mask_with_memory(
                    &stored_batch.data,
                    prepared_filter.as_mut(),
                    batch_res.as_ref(),
                )?
            {
                rows.retain(|&row| mask.is_valid(row as usize) && mask.value(row as usize));
            }
            if rows.is_empty() {
                continue;
            }
            on_batch(
                batch_position,
                start,
                &stored_batch.data,
                rows,
                batch_res.as_ref(),
            )?;
        }
        Ok(())
    }

    fn execute_sync(
        &self,
        pool: &Arc<dyn MemoryPool>,
    ) -> DataFusionResult<(Option<RecordBatch>, Option<MemoryReservation>)> {
        if self.query.k == 0 {
            return Ok((None, None));
        }

        let root_res = register_vector_memory(pool, "MemTableBruteForceVectorExec");
        let column_name = self.query.column.as_str();
        let distance_type = self.query.distance_type.unwrap_or(DEFAULT_DISTANCE_TYPE);
        let max_readable_row = self.batch_store.max_visible_row(self.readable_count);
        let Some(shape) = self
            .resolve_column_shape(column_name)
            .map_err(unwrap_lance_error)?
        else {
            reject_unresolved_multivector_query(self.query.query_vector.as_ref(), column_name)
                .map_err(unwrap_lance_error)?;
            return Ok((None, None));
        };

        let query_res = root_res.as_ref().map(MemoryReservation::new_empty);
        if query_res.is_some() {
            let coerce_bytes =
                estimate_query_coercion_bytes(self.query.query_vector.as_ref(), &shape);
            try_grow_bytes(query_res.as_ref(), coerce_bytes)?;
        }
        let query_fsl =
            normalize_vector_query_to_fsl(self.query.query_vector.as_ref(), &shape, column_name)
                .map_err(unwrap_lance_error)?;
        validate_vector_distance_type(distance_type, &shape, &query_fsl.value_type())
            .map_err(unwrap_lance_error)?;
        let Some(max_readable_row) = max_readable_row else {
            return Ok((None, None));
        };
        if eligible_fsl_mask(&query_fsl, distance_type)
            .map_err(unwrap_lance_error)?
            .is_some()
        {
            return Ok((None, None));
        }
        let num_query_tokens = query_fsl.len();
        let query_flat = query_fsl.values().clone();

        let mut prepared_filter = match &self.filter {
            Some(predicate) => {
                let (cols, proj) = prepare_projected_filter(predicate)?;
                let depth = selection_copy_depth(&proj);
                Some((cols, proj, depth, None))
            }
            None => None,
        };

        let cand_res = root_res.as_ref().map(MemoryReservation::new_empty);
        let (index_candidates, settled) =
            self.index_candidates_with_memory(max_readable_row, cand_res.as_ref())?;

        // Decide whether PK recency can be determined upfront (enabling pure
        // single-pass streaming) or needs `passed_rows` to choose Seek vs Among.
        let need_passed_count_for_newest = self.pk_columns.is_some()
            && self
                .indexes
                .as_ref()
                .is_some_and(|idx| idx.has_pk_index() && idx.pk_has_overrides());

        let pk_res = root_res.as_ref().map(MemoryReservation::new_empty);
        let mut heap_res = root_res.as_ref().map(MemoryReservation::new_empty);
        let mut heap: BinaryHeap<RankedCandidate> = BinaryHeap::new();

        if !need_passed_count_for_newest {
            let newest = match &self.pk_columns {
                None => Newest::Any,
                Some(_)
                    if self
                        .indexes
                        .as_ref()
                        .is_some_and(|idx| idx.has_pk_index() && !idx.pk_has_overrides()) =>
                {
                    Newest::Any
                }
                Some(pk_columns) => Newest::Among(newest_pk_positions_with_memory(
                    &self.batch_store,
                    pk_columns,
                    self.readable_count,
                    max_readable_row,
                    pk_res.as_ref(),
                )?),
            };

            self.for_each_filtered_batch(
                max_readable_row,
                index_candidates.as_deref(),
                settled,
                &mut prepared_filter,
                root_res.as_ref(),
                |_batch_position, start, batch, rows, batch_res| {
                    self.score_batch(
                        start,
                        max_readable_row,
                        batch,
                        rows,
                        &newest,
                        &shape,
                        distance_type,
                        &query_flat,
                        num_query_tokens,
                        &mut heap,
                        heap_res.as_ref(),
                        batch_res,
                    )
                },
            )?;
        } else {
            // Two-pass prefilter storing ONLY `(batch_position, start, rows: Vec<u32>)`
            // without cloning stored batches across passes.
            let passed_res = root_res.as_ref().map(MemoryReservation::new_empty);
            let mut passed: Vec<(usize, u64, Vec<u32>)> = Vec::new();
            let mut passed_rows: u64 = 0;

            self.for_each_filtered_batch(
                max_readable_row,
                index_candidates.as_deref(),
                settled,
                &mut prepared_filter,
                root_res.as_ref(),
                |batch_position, start, _batch, mut rows, _batch_res| {
                    rows.shrink_to_fit();
                    passed_rows += rows.len() as u64;
                    let retained_bytes = rows
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>())
                        .saturating_add(std::mem::size_of::<(usize, u64, Vec<u32>)>());
                    try_grow_bytes(passed_res.as_ref(), retained_bytes)?;
                    passed.push((batch_position, start, rows));
                    Ok(())
                },
            )?;

            let pk_columns = self
                .pk_columns
                .as_ref()
                .expect("need_passed_count_for_newest implies pk_columns");
            let newest = if passed_rows <= (max_readable_row + 1) / NEWEST_SEEK_SHARE {
                Newest::Seek
            } else {
                Newest::Among(newest_pk_positions_with_memory(
                    &self.batch_store,
                    pk_columns,
                    self.readable_count,
                    max_readable_row,
                    pk_res.as_ref(),
                )?)
            };

            for (batch_position, start, rows) in passed {
                let Some(stored_batch) = self.batch_store.get(batch_position) else {
                    continue;
                };
                let batch_res = root_res.as_ref().map(MemoryReservation::new_empty);
                self.score_batch(
                    start,
                    max_readable_row,
                    &stored_batch.data,
                    rows,
                    &newest,
                    &shape,
                    distance_type,
                    &query_flat,
                    num_query_tokens,
                    &mut heap,
                    heap_res.as_ref(),
                    batch_res.as_ref(),
                )?;
            }
            drop(passed_res);
        }

        // Drop scoring & prefilter reservations before materialization,
        // transferring `heap_res` seamlessly into `materialize_vector_rows`.
        drop(pk_res);
        drop(index_candidates);
        drop(cand_res);
        drop(query_flat);
        drop(query_fsl);
        drop(query_res);

        let sorted = heap.into_sorted_vec();
        let results_bytes = sorted
            .len()
            .saturating_mul(std::mem::size_of::<(f32, u64)>());
        try_grow_bytes(heap_res.as_ref(), results_bytes)?;
        let results: Vec<(f32, u64)> = sorted
            .into_iter()
            .map(|c| (c.distance, c.position))
            .collect();
        shrink_reservation_to(
            heap_res.as_ref(),
            results
                .capacity()
                .saturating_mul(std::mem::size_of::<(f32, u64)>()),
        );

        let batch = materialize_vector_rows(
            &self.batch_store,
            self.readable_count,
            self.projection.as_deref(),
            &self.output_schema,
            self.with_row_id,
            results,
            heap_res.as_ref(),
        )?;
        drop(root_res);
        if batch.is_none() {
            heap_res = None;
        }
        Ok((batch, heap_res))
    }
}

type BruteForceFuture = Pin<
    Box<
        dyn Future<Output = DataFusionResult<(Option<RecordBatch>, Option<MemoryReservation>)>>
            + Send,
    >,
>;

enum BruteForceStreamState {
    Init {
        exec: Box<MemTableBruteForceVectorExec>,
        pool: Arc<dyn MemoryPool>,
    },
    Running(BruteForceFuture),
    Done,
}

/// Lazy `spawn_cpu`-backed single-batch stream for [`MemTableBruteForceVectorExec`]
/// ensuring zero work on early drop before first poll and deterministic RAII
/// release of all `MemoryReservation`s on yield, error, or mid-flight drop.
struct BruteForceVectorStream {
    schema: SchemaRef,
    state: BruteForceStreamState,
}

impl BruteForceVectorStream {
    fn new(
        schema: SchemaRef,
        exec: MemTableBruteForceVectorExec,
        pool: Arc<dyn MemoryPool>,
    ) -> Self {
        Self {
            schema,
            state: BruteForceStreamState::Init {
                exec: Box::new(exec),
                pool,
            },
        }
    }
}

impl Stream for BruteForceVectorStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            match &mut self.state {
                BruteForceStreamState::Done => return Poll::Ready(None),
                BruteForceStreamState::Init { .. } => {
                    let BruteForceStreamState::Init { exec, pool } =
                        std::mem::replace(&mut self.state, BruteForceStreamState::Done)
                    else {
                        unreachable!()
                    };
                    let fut = spawn_cpu(move || exec.execute_sync(&pool));
                    self.state = BruteForceStreamState::Running(Box::pin(fut));
                }
                BruteForceStreamState::Running(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(result) => {
                        self.state = BruteForceStreamState::Done;
                        return match result {
                            Ok((Some(batch), res)) => {
                                drop(res);
                                Poll::Ready(Some(Ok(batch)))
                            }
                            Ok((None, res)) => {
                                drop(res);
                                Poll::Ready(None)
                            }
                            Err(err) => Poll::Ready(Some(Err(err))),
                        };
                    }
                },
            }
        }
    }
}

impl RecordBatchStream for BruteForceVectorStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl DisplayAs for MemTableBruteForceVectorExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "MemTableBruteForceVectorExec: column={}, k={}, with_row_id={}",
                    self.query.column, self.query.k, self.with_row_id
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "MemTableBruteForceVectorExec\ncolumn={}\nk={}\nwith_row_id={}",
                    self.query.column, self.query.k, self.with_row_id
                )
            }
        }
    }
}

impl ExecutionPlan for MemTableBruteForceVectorExec {
    fn name(&self) -> &str {
        "MemTableBruteForceVectorExec"
    }

    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        apply_expression_roots(&self.filter, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(datafusion::error::DataFusionError::Internal(
                "MemTableBruteForceVectorExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        Ok(Box::pin(BruteForceVectorStream::new(
            self.output_schema.clone(),
            self.clone(),
            context.memory_pool().clone(),
        )))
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
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{BooleanArray, FixedSizeListArray, Float32Array, Int32Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::common::collect;
    use datafusion::prelude::{Expr, SessionContext, col, lit};
    use lance_datafusion::planner::Planner;

    fn make_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]))
    }

    fn make_schema_with_active() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
            Field::new("active", DataType::Boolean, true),
        ]))
    }

    fn make_batch(schema: SchemaRef, ids: &[i32], vectors: &[[f32; 2]]) -> RecordBatch {
        let id_array = Arc::new(Int32Array::from(ids.to_vec())) as Arc<dyn Array>;
        let values: Vec<f32> = vectors.iter().flat_map(|v| v.iter().copied()).collect();
        let inner = Arc::new(Float32Array::from(values));
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_array =
            Arc::new(FixedSizeListArray::try_new(field, 2, inner, None).expect("build fsl"))
                as Arc<dyn Array>;
        RecordBatch::try_new(schema, vec![id_array, vec_array]).expect("build batch")
    }

    fn make_batch_with_active(
        schema: SchemaRef,
        ids: &[i32],
        vectors: &[[f32; 2]],
        active: &[Option<bool>],
    ) -> RecordBatch {
        let id_array = Arc::new(Int32Array::from(ids.to_vec())) as Arc<dyn Array>;
        let values: Vec<f32> = vectors.iter().flat_map(|v| v.iter().copied()).collect();
        let inner = Arc::new(Float32Array::from(values));
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_array =
            Arc::new(FixedSizeListArray::try_new(field, 2, inner, None).expect("build fsl"))
                as Arc<dyn Array>;
        let active_array = Arc::new(BooleanArray::from(active.to_vec())) as Arc<dyn Array>;
        RecordBatch::try_new(schema, vec![id_array, vec_array, active_array]).expect("build batch")
    }

    fn store_with_batches(batches: Vec<RecordBatch>) -> Arc<BatchStore> {
        let store = Arc::new(BatchStore::with_capacity(batches.len().max(1)));
        for batch in batches {
            store.append(batch).expect("append batch");
        }
        store
    }

    fn query_for(vector: [f32; 2], k: usize) -> VectorQuery {
        let values = Arc::new(Float32Array::from(vector.to_vec())) as Arc<dyn Array>;
        VectorQuery {
            column: "vector".to_string(),
            query_vector: values,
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

    fn physical_filter(schema: SchemaRef, expr: Expr) -> PhysicalExprRef {
        let planner = Planner::new(schema);
        let optimized = planner.optimize_expr(expr).expect("optimize filter");
        planner
            .create_physical_expr(&optimized)
            .expect("create physical filter")
    }

    async fn execute_to_batches(exec: Arc<dyn ExecutionPlan>) -> Vec<RecordBatch> {
        let ctx = SessionContext::new();
        let stream = exec.execute(0, ctx.task_ctx()).expect("execute");
        collect(stream).await.expect("collect")
    }

    fn ids_from_batches(batches: &[RecordBatch]) -> Vec<i32> {
        let mut ids = Vec::new();
        for batch in batches {
            let id_arr = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            for row in 0..batch.num_rows() {
                ids.push(id_arr.value(row));
            }
        }
        ids
    }

    #[tokio::test]
    async fn top_k_by_distance() {
        // Five rows; query at (0,0); L2 distances are id² each — expect ids in
        // ascending order, capped at k=3.
        let schema = make_schema();
        let batch = make_batch(
            schema.clone(),
            &[0, 1, 2, 3, 4],
            &[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
        );
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 3);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                query,
                /* readable_count = */ usize::MAX,
                None,
                schema,
                false,
            )
            .expect("ctor"),
        );
        let out = execute_to_batches(exec).await;
        // Concat and check ids + distances in order.
        let total: usize = out.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3, "k=3 cap not honored: got {total} rows");

        let mut id_dist: Vec<(i32, f32)> = Vec::new();
        for batch in &out {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            let dists = batch
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                id_dist.push((ids.value(i), dists.value(i)));
            }
        }
        id_dist.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        assert_eq!(id_dist[0].0, 0);
        assert_eq!(id_dist[1].0, 1);
        assert_eq!(id_dist[2].0, 2);
    }

    #[tokio::test]
    async fn empty_memtable_returns_empty_with_distance_schema() {
        let schema = make_schema();
        let store = Arc::new(BatchStore::with_capacity(4));
        let query = query_for([0.5, 0.5], 10);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(store, query, usize::MAX, None, schema, false)
                .expect("ctor"),
        );
        let out_schema = exec.schema();
        assert!(
            out_schema.field_with_name(DISTANCE_COLUMN).is_ok(),
            "output schema must contain `{DISTANCE_COLUMN}` even with empty memtable; got {:?}",
            out_schema
        );
        let out = execute_to_batches(exec).await;
        let total: usize = out.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0);
    }

    #[tokio::test]
    async fn respects_indexed_count() {
        // Two batches of two rows. Freeze at batch 0 — only ids 0,1 are
        // visible candidates; the (closer) ids 2,3 in batch 1 are excluded.
        let schema = make_schema();
        let b0 = make_batch(schema.clone(), &[0, 1], &[[5.0, 0.0], [6.0, 0.0]]);
        let b1 = make_batch(schema.clone(), &[2, 3], &[[1.0, 0.0], [2.0, 0.0]]);
        let store = store_with_batches(vec![b0, b1]);
        let query = query_for([0.0, 0.0], 4);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store, query, /* readable_count = */ 1, None, schema, false,
            )
            .expect("ctor"),
        );
        let out = execute_to_batches(exec).await;
        let mut returned_ids: Vec<i32> = Vec::new();
        for batch in &out {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            for i in 0..batch.num_rows() {
                returned_ids.push(ids.value(i));
            }
        }
        returned_ids.sort();
        assert_eq!(returned_ids, vec![0, 1]);
    }

    #[tokio::test]
    async fn applies_distance_bounds() {
        let schema = make_schema();
        let batch = make_batch(
            schema.clone(),
            &[0, 1, 2, 3],
            &[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        );
        let store = store_with_batches(vec![batch]);
        let mut query = query_for([0.0, 0.0], 10);
        // L2² distances: 0, 1, 4, 9. Keep only distances in [1, 5) — ids 1, 2.
        query.distance_lower_bound = Some(1.0);
        query.distance_upper_bound = Some(5.0);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(store, query, usize::MAX, None, schema, false)
                .expect("ctor"),
        );
        let out = execute_to_batches(exec).await;
        let mut ids: Vec<i32> = Vec::new();
        for batch in &out {
            let id_arr = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            for i in 0..batch.num_rows() {
                ids.push(id_arr.value(i));
            }
        }
        ids.sort();
        assert_eq!(ids, vec![1, 2]);
    }

    #[tokio::test]
    async fn populates_row_id_when_requested() {
        let schema = make_schema();
        let batch = make_batch(
            schema.clone(),
            &[10, 11, 12],
            &[[3.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        );
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 3);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                query,
                usize::MAX,
                None,
                schema,
                /* with_row_id = */ true,
            )
            .expect("ctor"),
        );
        let out_schema = exec.schema();
        assert!(out_schema.field_with_name(lance_core::ROW_ID).is_ok());

        let out = execute_to_batches(exec).await;
        let mut pairs: Vec<(i32, u64)> = Vec::new();
        for batch in &out {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            let rowids = batch
                .column_by_name(lance_core::ROW_ID)
                .unwrap()
                .as_primitive::<arrow_array::types::UInt64Type>();
            for i in 0..batch.num_rows() {
                pairs.push((ids.value(i), rowids.value(i)));
            }
        }
        // Row offsets are insert-order: id=10 → 0, id=11 → 1, id=12 → 2.
        pairs.sort_by_key(|(id, _)| *id);
        assert_eq!(pairs, vec![(10, 0), (11, 1), (12, 2)]);
    }

    #[tokio::test]
    async fn prefilter_null_predicate_excludes_rows() {
        let schema = make_schema_with_active();
        let batch = make_batch_with_active(
            schema.clone(),
            &[1, 2, 3],
            &[[0.0, 0.0], [3.0, 0.0], [1.0, 0.0]],
            &[None, Some(true), Some(false)],
        );
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 3);
        let filter = physical_filter(schema.clone(), col("active").eq(lit(true)));
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(store, query, usize::MAX, None, schema, false)
                .expect("ctor")
                .with_filter(Some(filter)),
        );

        let out = execute_to_batches(exec).await;
        assert_eq!(
            ids_from_batches(&out),
            vec![2],
            "NULL predicate results must be excluded from vector prefilter candidates"
        );
    }

    #[tokio::test]
    async fn prefilter_with_pk_columns_drops_stale_matching_version() {
        let schema = make_schema_with_active();
        let batch = make_batch_with_active(
            schema.clone(),
            &[5, 5],
            &[[0.0, 0.0], [10.0, 0.0]],
            &[Some(true), Some(false)],
        );
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 10);
        let filter = physical_filter(schema.clone(), col("active").eq(lit(true)));
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(store, query, usize::MAX, None, schema, false)
                .expect("ctor")
                .with_filter(Some(filter))
                .with_pk_columns(Some(vec!["id".to_string()])),
        );

        let out = execute_to_batches(exec).await;
        assert!(
            out.iter().all(|batch| batch.num_rows() == 0),
            "the older matching vector version must not leak when the newest PK fails the filter"
        );
    }

    #[tokio::test]
    async fn pk_columns_keep_newest_version_without_filter() {
        let schema = make_schema();
        let batch = make_batch(schema.clone(), &[5, 5], &[[0.0, 0.0], [10.0, 0.0]]);
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 10);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                query,
                usize::MAX,
                None,
                schema,
                /* with_row_id = */ true,
            )
            .expect("ctor")
            .with_pk_columns(Some(vec!["id".to_string()])),
        );

        let out = execute_to_batches(exec).await;
        let row_ids: Vec<u64> = out
            .iter()
            .flat_map(|batch| {
                let row_ids = batch
                    .column_by_name(lance_core::ROW_ID)
                    .unwrap()
                    .as_primitive::<arrow_array::types::UInt64Type>();
                (0..batch.num_rows())
                    .map(|row| row_ids.value(row))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            row_ids,
            vec![1],
            "brute-force vector PK recency must keep only the newest duplicate"
        );
    }

    #[tokio::test]
    async fn empty_pk_columns_do_not_collapse_results() {
        let schema = make_schema();
        let batch = make_batch(
            schema.clone(),
            &[1, 2, 3],
            &[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        );
        let store = store_with_batches(vec![batch]);
        let query = query_for([0.0, 0.0], 3);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(store, query, usize::MAX, None, schema, false)
                .expect("ctor")
                .with_pk_columns(Some(vec![])),
        );

        let out = execute_to_batches(exec).await;
        let mut ids = ids_from_batches(&out);
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "empty PK columns should behave like no PK columns, not one empty tuple key"
        );
    }

    fn make_multivec_schema(element: DataType, dim: i32) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(Arc::new(Field::new("item", element, true)), dim),
                    true,
                ))),
                true,
            ),
            Field::new("active", DataType::Boolean, true),
        ]))
    }

    fn make_f32_multivec_batch(
        schema: SchemaRef,
        ids: &[i32],
        docs: &[Option<&[[f32; 2]]>],
        active: &[bool],
    ) -> RecordBatch {
        let mut flat: Vec<f32> = Vec::new();
        let mut offsets: Vec<i32> = Vec::with_capacity(docs.len() + 1);
        offsets.push(0);
        let mut validity: Vec<bool> = Vec::with_capacity(docs.len());
        for doc in docs {
            match doc {
                Some(tokens) => {
                    validity.push(true);
                    for tok in *tokens {
                        flat.extend_from_slice(tok);
                    }
                    offsets.push((flat.len() / 2) as i32);
                }
                None => {
                    validity.push(false);
                    offsets.push((flat.len() / 2) as i32);
                }
            }
        }
        let fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(flat)),
                None,
            )
            .expect("build fsl"),
        );
        let nulls = validity
            .iter()
            .any(|&v| !v)
            .then(|| NullBuffer::from(validity));
        let list = ListArray::new(
            Arc::new(Field::new("item", fsl.data_type().clone(), true)),
            OffsetBuffer::new(offsets.into()),
            fsl,
            nulls,
        );
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids.to_vec())) as Arc<dyn Array>,
                Arc::new(list) as Arc<dyn Array>,
                Arc::new(BooleanArray::from(active.to_vec())) as Arc<dyn Array>,
            ],
        )
        .expect("build multivec batch")
    }

    fn oracle_maxsim_f32(query: &[[f32; 2]], doc: &[[f32; 2]], metric: DistanceType) -> f32 {
        query
            .iter()
            .map(|q| {
                doc.iter()
                    .map(|v| match metric {
                        DistanceType::L2 => {
                            let dx = q[0] - v[0];
                            let dy = q[1] - v[1];
                            dx * dx + dy * dy
                        }
                        DistanceType::Dot => 1.0 - (q[0] * v[0] + q[1] * v[1]),
                        DistanceType::Cosine => {
                            let qn = (q[0] * q[0] + q[1] * q[1]).sqrt();
                            let vn = (v[0] * v[0] + v[1] * v[1]).sqrt();
                            1.0 - (q[0] * v[0] + q[1] * v[1]) / (qn * vn)
                        }
                        other => panic!("unexpected metric {other:?}"),
                    })
                    .min_by(f32::total_cmp)
                    .unwrap()
            })
            .sum()
    }

    fn id_dist_from_batches(batches: &[RecordBatch]) -> Vec<(i32, f32)> {
        let mut out = Vec::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            let dists = batch
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                out.push((ids.value(i), dists.value(i)));
            }
        }
        out
    }

    #[tokio::test]
    async fn multivector_scores_match_oracle_across_metrics_dtypes_and_query_shapes() {
        use arrow_array::{
            Float16Array, Float64Array, LargeListArray, UInt8Array, types::Float32Type as F32T,
        };
        use half::f16;

        let docs_data: &[&[[f32; 2]]] = &[
            &[[1.0, 0.0], [0.0, 1.0]],
            &[[0.5, 0.5], [2.0, 0.0]],
            &[[-1.0, 0.0], [0.0, -1.0]],
        ];
        let query_tokens: &[[f32; 2]] = &[[1.0, 0.0], [0.0, 1.0]];
        let schema = make_multivec_schema(DataType::Float32, 2);
        let batch = make_f32_multivec_batch(
            schema.clone(),
            &[10, 20, 30],
            &[Some(docs_data[0]), Some(docs_data[1]), Some(docs_data[2])],
            &[true, true, true],
        );
        let store = store_with_batches(vec![batch]);

        // Test L2, Cosine, Dot across multi-row FSL, sliced FSL, List, LargeList, and 1-token flat.
        let full_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(Float32Array::from(vec![9.0, 9.0, 1.0, 0.0, 0.0, 1.0])),
            None,
        )
        .unwrap();
        let sliced_fsl: Arc<dyn Array> = Arc::new(full_fsl.slice(1, 2));
        let list_query: Arc<dyn Array> = Arc::new(ListArray::from_iter_primitive::<F32T, _, _>([
            Some(vec![Some(1.0_f32), Some(0.0)]),
            Some(vec![Some(0.0_f32), Some(1.0)]),
        ]));
        let large_list_query: Arc<dyn Array> =
            Arc::new(LargeListArray::from_iter_primitive::<F32T, _, _>([
                Some(vec![Some(1.0_f32), Some(0.0)]),
                Some(vec![Some(0.0_f32), Some(1.0)]),
            ]));
        let multi_shapes: Vec<Arc<dyn Array>> = vec![sliced_fsl, list_query, large_list_query];

        for metric in [DistanceType::L2, DistanceType::Cosine, DistanceType::Dot] {
            let mut expected: Vec<(i32, f32)> = [10, 20, 30]
                .iter()
                .zip(docs_data.iter())
                .map(|(&id, doc)| (id, oracle_maxsim_f32(query_tokens, doc, metric)))
                .collect();
            expected.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            for q in &multi_shapes {
                let exec = Arc::new(
                    MemTableBruteForceVectorExec::new(
                        store.clone(),
                        VectorQuery {
                            column: "vector".to_string(),
                            query_vector: q.clone(),
                            k: 3,
                            nprobes: 1,
                            maximum_nprobes: None,
                            distance_type: Some(metric),
                            ef: None,
                            refine_factor: None,
                            distance_lower_bound: None,
                            distance_upper_bound: None,
                        },
                        usize::MAX,
                        None,
                        schema.clone(),
                        false,
                    )
                    .expect("ctor"),
                );
                let got = id_dist_from_batches(&execute_to_batches(exec).await);
                assert_eq!(got.len(), expected.len());
                for ((gid, gd), (eid, ed)) in got.iter().zip(expected.iter()) {
                    assert_eq!(gid, eid, "metric={metric:?}");
                    assert!(
                        (gd - ed).abs() < 1e-5,
                        "metric={metric:?} id={gid} got={gd} expected={ed}"
                    );
                }
            }

            // 1-token flat primitive query.
            let flat_q: Arc<dyn Array> = Arc::new(Float32Array::from(vec![1.0_f32, 0.0]));
            let mut exp_1: Vec<(i32, f32)> = [10, 20, 30]
                .iter()
                .zip(docs_data.iter())
                .map(|(&id, doc)| (id, oracle_maxsim_f32(&[[1.0, 0.0]], doc, metric)))
                .collect();
            exp_1.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    VectorQuery {
                        column: "vector".to_string(),
                        query_vector: flat_q,
                        k: 3,
                        nprobes: 1,
                        maximum_nprobes: None,
                        distance_type: Some(metric),
                        ef: None,
                        refine_factor: None,
                        distance_lower_bound: None,
                        distance_upper_bound: None,
                    },
                    usize::MAX,
                    None,
                    schema.clone(),
                    false,
                )
                .expect("ctor"),
            );
            let got = id_dist_from_batches(&execute_to_batches(exec).await);
            assert_eq!(got.len(), exp_1.len(), "metric={metric:?}");
            for ((gid, gd), (eid, ed)) in got.iter().zip(exp_1.iter()) {
                assert_eq!(gid, eid);
                assert!((gd - ed).abs() < 1e-5);
            }
        }

        // Float16 & Float64 multivector columns with Float32 query coercion.
        for (dtype, values) in [
            (
                DataType::Float16,
                Arc::new(Float16Array::from_iter_values(
                    [1.0_f32, 0.0, 0.0, 1.0, 0.5, 0.5, 2.0, 0.0]
                        .into_iter()
                        .map(f16::from_f32),
                )) as Arc<dyn Array>,
            ),
            (
                DataType::Float64,
                Arc::new(Float64Array::from(vec![
                    1.0_f64, 0.0, 0.0, 1.0, 0.5, 0.5, 2.0, 0.0,
                ])) as Arc<dyn Array>,
            ),
        ] {
            let s = make_multivec_schema(dtype.clone(), 2);
            let fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", dtype, true)),
                    2,
                    values,
                    None,
                )
                .unwrap(),
            );
            let list = ListArray::new(
                Arc::new(Field::new("item", fsl.data_type().clone(), true)),
                OffsetBuffer::new(vec![0, 2, 4].into()),
                fsl,
                None,
            );
            let b = RecordBatch::try_new(
                s.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(list),
                    Arc::new(BooleanArray::from(vec![true, true])),
                ],
            )
            .unwrap();
            let st = store_with_batches(vec![b]);
            let f32_q = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec![1.0_f32, 0.0, 0.0, 1.0])),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    st,
                    VectorQuery {
                        column: "vector".to_string(),
                        query_vector: f32_q,
                        k: 2,
                        nprobes: 1,
                        maximum_nprobes: None,
                        distance_type: Some(DistanceType::Cosine),
                        ef: None,
                        refine_factor: None,
                        distance_lower_bound: None,
                        distance_upper_bound: None,
                    },
                    usize::MAX,
                    None,
                    s,
                    false,
                )
                .expect("ctor"),
            );
            let got = id_dist_from_batches(&execute_to_batches(exec).await);
            assert_eq!(got.len(), 2);
            assert_eq!(got[0].0, 1);
            assert!(got[0].1.abs() < 1e-3);
            assert_eq!(got[1].0, 2);
            let exp_2 = oracle_maxsim_f32(query_tokens, docs_data[1], DistanceType::Cosine);
            assert!((got[1].1 - exp_2).abs() < 2e-3);
        }

        // UInt8 multivector + Hamming.
        let u8_schema = make_multivec_schema(DataType::UInt8, 2);
        let u8_fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                2,
                Arc::new(UInt8Array::from(vec![
                    0b1111_0000_u8,
                    0b0000_1111,
                    0b1010_1010,
                    0b0101_0101,
                    0b0000_0000,
                    0b0000_0000,
                ])),
                None,
            )
            .unwrap(),
        );
        let u8_list = ListArray::new(
            Arc::new(Field::new("item", u8_fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 3].into()),
            u8_fsl,
            None,
        );
        let u8_batch = RecordBatch::try_new(
            u8_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![100, 200])),
                Arc::new(u8_list),
                Arc::new(BooleanArray::from(vec![true, true])),
            ],
        )
        .unwrap();
        let u8_q = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                2,
                Arc::new(UInt8Array::from(vec![
                    0b1111_0000_u8,
                    0b0000_1111,
                    0b0000_0000,
                    0b0000_0000,
                ])),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store_with_batches(vec![u8_batch]),
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: u8_q,
                    k: 2,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::Hamming),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                u8_schema,
                false,
            )
            .expect("ctor"),
        );
        let got = id_dist_from_batches(&execute_to_batches(exec).await);
        // Doc 100: min hamming to q0=0, to q1=8 -> sum 8.0
        // Doc 200: min hamming to q0=8, to q1=0 -> sum 8.0
        assert_eq!(got, vec![(100, 8.0), (200, 8.0)]);
    }

    #[tokio::test]
    async fn multivector_sliced_zero_copy_mask_and_mixed_validity_compaction() {
        // Check 1: sliced ListArray (offsets[0] > 0) with 90% retained docs reuses
        // child & offset buffers zero-copy and matches oracle distances & projected vectors.
        let schema = make_multivec_schema(DataType::Float32, 2);
        let ids: Vec<i32> = (0..12).collect();
        let active: Vec<bool> = (0..12).map(|i| i != 3).collect(); // 9/10 kept after slice(2, 10)
        let owned_tokens: Vec<Vec<[f32; 2]>> = (0..12)
            .map(|i| vec![[i as f32 + 1.0, 0.0], [0.0, i as f32 + 1.0]])
            .collect();
        let docs: Vec<Option<&[[f32; 2]]>> =
            owned_tokens.iter().map(|v| Some(v.as_slice())).collect();
        let full_batch = make_f32_multivec_batch(schema.clone(), &ids, &docs, &active);
        let sliced_batch = full_batch.slice(2, 10);
        let sliced_list = sliced_batch
            .column_by_name("vector")
            .unwrap()
            .as_list::<i32>();
        assert!(
            sliced_list.value_offsets()[0] > 0,
            "must exercise non-zero offset"
        );

        let kept: Vec<u32> = (0..10).filter(|&i| i != 1).collect();
        let kept_nulls = MemTableBruteForceVectorExec::kept_rows_null_buffer(10, &kept);
        let masked = MemTableBruteForceVectorExec::mask_multivector_list(sliced_list, kept_nulls);
        assert!(Arc::ptr_eq(masked.values(), sliced_list.values()));
        assert_eq!(
            masked.offsets().inner().as_ptr(),
            sliced_list.offsets().inner().as_ptr()
        );

        let store = store_with_batches(vec![sliced_batch]);
        let filter = physical_filter(schema.clone(), col("active").eq(lit(true)));
        let q = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec![3.0_f32, 0.0])),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: q,
                    k: 3,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::L2),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                schema.clone(),
                false,
            )
            .expect("ctor")
            .with_filter(Some(filter)),
        );
        let out = execute_to_batches(exec).await;
        // id=3 (closest at 0.0? No: id=2 has [3,0] -> d=0; id=3 filtered out; id=4 has [5,0] -> d=4; id=5 has [6,0] -> d=9)
        let got = id_dist_from_batches(&out);
        assert_eq!(got, vec![(2, 0.0), (4, 4.0), (5, 9.0)]);

        // Check 2: held-back sparse selection with mixed-validity tokens (NaN, ±Inf,
        // zero-norm under Cosine, null token, child-null, empty doc, null doc) drops
        // only ineligible tokens for scoring while preserving original projected vector.
        let mut flat_vals: Vec<Option<f32>> = Vec::new();
        let mut tok_valid: Vec<bool> = Vec::new();
        let mut doc_offsets: Vec<i32> = vec![0];
        let mut doc_valid: Vec<bool> = Vec::new();
        let mut sparse_ids: Vec<i32> = Vec::new();
        let mut sparse_active: Vec<bool> = Vec::new();

        // 98 inactive background rows
        for i in 0..98 {
            sparse_ids.push(1000 + i);
            sparse_active.push(false);
            doc_valid.push(true);
            flat_vals.extend([Some(1.0), Some(0.0)]);
            tok_valid.push(true);
            doc_offsets.push(tok_valid.len() as i32);
        }
        // Row 98 (active): mixed tokens [NaN, 1], [0, 0] (zero-norm), null token, [+Inf, 0], valid [0, 1]
        sparse_ids.push(77);
        sparse_active.push(true);
        doc_valid.push(true);
        flat_vals.extend([
            Some(f32::NAN),
            Some(1.0),
            Some(0.0),
            Some(0.0),
            Some(9.0),
            Some(9.0),
            Some(f32::INFINITY),
            Some(0.0),
            Some(0.0),
            Some(1.0),
        ]);
        tok_valid.extend([true, true, false, true, true]);
        doc_offsets.push(tok_valid.len() as i32);

        // Row 99 (active): all-ineligible (only NaN + zero-norm) -> excluded
        sparse_ids.push(78);
        sparse_active.push(true);
        doc_valid.push(true);
        flat_vals.extend([Some(f32::NAN), Some(0.0), Some(0.0), Some(0.0)]);
        tok_valid.extend([true, true]);
        doc_offsets.push(tok_valid.len() as i32);

        // Row 100 (active): empty doc -> excluded
        sparse_ids.push(79);
        sparse_active.push(true);
        doc_valid.push(true);
        doc_offsets.push(tok_valid.len() as i32);

        // Row 101 (active): null outer doc -> excluded
        sparse_ids.push(80);
        sparse_active.push(true);
        doc_valid.push(false);
        doc_offsets.push(tok_valid.len() as i32);

        // Row 102 (active): child-null token [Some(3.0), None] + valid [0.0, 2.0].
        // Cosine keeps [Some(3.0), None] (normalize_fsl parity -> buffer [3.0, 0.0], dist 0.0 to [1, 0]);
        // L2 drops [Some(3.0), None] as ineligible, leaving [0.0, 2.0] (dist 13.0 to [3, 0]).
        sparse_ids.push(81);
        sparse_active.push(true);
        doc_valid.push(true);
        flat_vals.extend([Some(3.0), None, Some(0.0), Some(2.0)]);
        tok_valid.extend([true, true]);
        doc_offsets.push(tok_valid.len() as i32);

        let fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(flat_vals)),
                Some(NullBuffer::from(tok_valid)),
            )
            .unwrap(),
        );
        let list = ListArray::new(
            Arc::new(Field::new("item", fsl.data_type().clone(), true)),
            OffsetBuffer::new(doc_offsets.into()),
            fsl,
            Some(NullBuffer::from(doc_valid)),
        );
        let mixed_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(sparse_ids)),
                Arc::new(list),
                Arc::new(BooleanArray::from(sparse_active)),
            ],
        )
        .unwrap();
        let mixed_store = store_with_batches(vec![mixed_batch]);
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                mixed_store.clone(),
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: Arc::new(Float32Array::from(vec![1.0_f32, 0.0])),
                    k: 10,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::Cosine),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                schema.clone(),
                false,
            )
            .expect("ctor")
            .with_filter(Some(physical_filter(
                schema.clone(),
                col("active").eq(lit(true)),
            ))),
        );
        let out = execute_to_batches(exec).await;
        let got = id_dist_from_batches(&out);
        // id=81 survives via Cosine child-null token [3, None] -> dist 0.0;
        // id=77 survives via eligible token [0, 1] -> dist 1.0.
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 81);
        assert!(got[0].1.abs() < 1e-5);
        assert_eq!(got[1].0, 77);
        assert!((got[1].1 - 1.0).abs() < 1e-5);
        // Original projected vectors still carry raw tokens (including child-null, NaN, and null token).
        let projected_vec = out[0].column_by_name("vector").unwrap().as_list::<i32>();
        let doc81_tokens = projected_vec.value(0);
        let doc81_fsl = doc81_tokens.as_fixed_size_list();
        assert_eq!(doc81_fsl.len(), 2);
        assert!(doc81_fsl.value(0).is_null(1));
        let doc77_tokens = projected_vec.value(1);
        let doc77_fsl = doc77_tokens.as_fixed_size_list();
        assert_eq!(
            doc77_fsl.len(),
            5,
            "original projected multivector must not be stripped"
        );
        assert!(doc77_fsl.is_null(2));
        assert!(
            doc77_fsl
                .value(0)
                .as_primitive::<Float32Type>()
                .value(0)
                .is_nan()
        );

        // Same mixed_batch under L2 must drop id=81's child-null token [Some(3.0), None]
        // (so id=81 scores 13.0 via [0, 2] instead of 0.0).
        let l2_exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                mixed_store,
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: Arc::new(Float32Array::from(vec![3.0_f32, 0.0])),
                    k: 10,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::L2),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                schema.clone(),
                false,
            )
            .expect("ctor")
            .with_filter(Some(physical_filter(schema, col("active").eq(lit(true))))),
        );
        let l2_got = id_dist_from_batches(&execute_to_batches(l2_exec).await);
        assert_eq!(l2_got, vec![(77, 9.0), (78, 9.0), (81, 13.0)]);
    }

    #[tokio::test]
    async fn multivector_ineligible_query_and_f16_underflow_return_empty() {
        use arrow_array::Float16Array;
        use half::f16;

        let schema = make_multivec_schema(DataType::Float16, 2);
        let fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float16, true)),
                2,
                Arc::new(Float16Array::from_iter_values(
                    [1.0_f32, 0.0].into_iter().map(f16::from_f32),
                )),
                None,
            )
            .unwrap(),
        );
        let list = ListArray::new(
            Arc::new(Field::new("item", fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1].into()),
            fsl,
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(list),
                Arc::new(BooleanArray::from(vec![true])),
            ],
        )
        .unwrap();
        let store = store_with_batches(vec![batch]);

        // Second query token underflows to Float16 [0.0, 0.0] -> zero norm under Cosine.
        let underflow_q = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec![1.0_f32, 0.0, 1e-10, 0.0])),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store.clone(),
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: underflow_q,
                    k: 5,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::Cosine),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                schema.clone(),
                false,
            )
            .expect("ctor"),
        );
        assert!(execute_to_batches(exec).await.is_empty());

        // NaN token in multi-token query returns empty under L2.
        let nan_q = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec![1.0_f32, 0.0, f32::NAN, 1.0])),
                None,
            )
            .unwrap(),
        ) as Arc<dyn Array>;
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: nan_q,
                    k: 5,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::L2),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                schema,
                false,
            )
            .expect("ctor"),
        );
        assert!(execute_to_batches(exec).await.is_empty());
    }

    #[tokio::test]
    async fn multivector_pk_dedup_bounds_projection_and_empty_token_batch() {
        let schema = make_multivec_schema(DataType::Float32, 2);
        // Batch 0: only empty and null docs (start_tok == end_tok).
        let b0 =
            make_f32_multivec_batch(schema.clone(), &[1, 2], &[Some(&[]), None], &[true, true]);
        // Batch 1: stale PK 5 at [1.5, 0.0] (d=2.25, inside [1.0, 9.0)),
        // PK 7 at [1,0] (d=1), PK 9 at [2,0] (d=4).
        let b1 = make_f32_multivec_batch(
            schema.clone(),
            &[5, 7, 9],
            &[
                Some(&[[1.5, 0.0]]),
                Some(&[[1.0, 0.0]]),
                Some(&[[2.0, 0.0]]),
            ],
            &[true, true, true],
        );
        // Batch 2: PK 5 rewritten to [3,0] (d=9).
        let b2 = make_f32_multivec_batch(schema.clone(), &[5], &[Some(&[[3.0, 0.0]])], &[true]);
        let store = store_with_batches(vec![b0, b1, b2]);
        let proj_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store,
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: Arc::new(Float32Array::from(vec![0.0_f32, 0.0])),
                    k: 10,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::L2),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: Some(1.0),
                    distance_upper_bound: Some(9.0),
                },
                usize::MAX,
                Some(vec![0]),
                proj_schema,
                true,
            )
            .expect("ctor")
            .with_pk_columns(Some(vec!["id".to_string()])),
        );
        let out = execute_to_batches(exec).await;
        // PK 5 newest is d=9.0 (excluded by upper bound < 9.0); PK 7 (d=1.0) and PK 9 (d=4.0) remain.
        assert_eq!(id_dist_from_batches(&out), vec![(7, 1.0), (9, 4.0)]);
        assert!(out[0].column_by_name("vector").is_none());
        let row_ids: Vec<u64> = out[0]
            .column_by_name(lance_core::ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values()
            .to_vec();
        assert_eq!(row_ids, vec![3, 4]);
    }

    #[tokio::test]
    async fn multi_batch_materialize_preserves_ranked_order_for_limit_and_offset() {
        use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;

        let schema = make_multivec_schema(DataType::Float32, 2);
        // Batch 0: id=10 (d=0.01), id=40 (d=16.0)
        let b0 = make_f32_multivec_batch(
            schema.clone(),
            &[10, 40],
            &[Some(&[[0.1, 0.0]]), Some(&[[4.0, 0.0]])],
            &[true, true],
        );
        // Batch 1: id=20 (d=1.0), id=30 (d=4.0)
        let b1 = make_f32_multivec_batch(
            schema.clone(),
            &[20, 30],
            &[Some(&[[1.0, 0.0]]), Some(&[[2.0, 0.0]])],
            &[true, true],
        );
        let store = Arc::new(BatchStore::with_capacity(4));
        let indexes = IndexStore::new();
        for batch in [b0, b1] {
            let (pos, off, _) = store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, off, Some(pos))
                .unwrap();
        }
        let indexes = Arc::new(indexes);
        let q = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(Float32Array::from(vec![0.0_f32, 0.0])),
            None,
        )
        .unwrap();

        let mut scanner = MemTableScanner::new(store, indexes, schema);
        scanner.nearest("vector", &q, 4).unwrap();
        scanner.distance_metric(DistanceType::L2);
        scanner.limit(Some(2), Some(1)).unwrap();
        let plan = scanner.create_plan().await.unwrap();
        let batches = execute_to_batches(plan).await;
        // Exact distance order across batches is [10, 20, 30, 40]; offset=1, limit=2 must emit [20, 30].
        assert_eq!(ids_from_batches(&batches), vec![20, 30]);
    }

    #[tokio::test]
    async fn early_metric_validation_rejects_invalid_combinations_before_shortcuts() {
        use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;
        use arrow_array::{Int8Array, UInt8Array};

        // 1. UInt8 multivector + Cosine with zero-norm [0, 0] query must error (not Ok(empty)).
        let u8_schema = make_multivec_schema(DataType::UInt8, 2);
        let u8_fsl = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                2,
                Arc::new(UInt8Array::from(vec![1u8, 2])),
                None,
            )
            .unwrap(),
        );
        let u8_list = ListArray::new(
            Arc::new(Field::new("item", u8_fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1].into()),
            u8_fsl,
            None,
        );
        let u8_batch = RecordBatch::try_new(
            u8_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(u8_list),
                Arc::new(BooleanArray::from(vec![false])),
            ],
        )
        .unwrap();
        let zero_u8_q: Arc<dyn Array> = Arc::new(UInt8Array::from(vec![0u8, 0]));
        let exec = Arc::new(
            MemTableBruteForceVectorExec::new(
                store_with_batches(vec![u8_batch.clone()]),
                VectorQuery {
                    column: "vector".to_string(),
                    query_vector: zero_u8_q.clone(),
                    k: 5,
                    nprobes: 1,
                    maximum_nprobes: None,
                    distance_type: Some(DistanceType::Cosine),
                    ef: None,
                    refine_factor: None,
                    distance_lower_bound: None,
                    distance_upper_bound: None,
                },
                usize::MAX,
                None,
                u8_schema.clone(),
                false,
            )
            .expect("ctor")
            .with_filter(Some(physical_filter(
                u8_schema.clone(),
                col("active").eq(lit(true)),
            ))),
        );
        assert!(
            datafusion::physical_plan::collect(exec, SessionContext::new().task_ctx())
                .await
                .is_err(),
            "UInt8 + Cosine must fail even with zero-norm query and 0 matching rows"
        );

        // 2. Empty MemTableScanner with UInt8 + L2 must fail closed at plan time.
        let mut empty_scanner = MemTableScanner::new(
            Arc::new(BatchStore::with_capacity(4)),
            Arc::new(IndexStore::new()),
            u8_schema.clone(),
        );
        empty_scanner
            .nearest("vector", zero_u8_q.as_ref(), 3)
            .unwrap();
        empty_scanner.distance_metric(DistanceType::L2);
        assert!(empty_scanner.create_plan().await.is_err());

        // 3. Int8 multivector rejected.
        let i8_schema = make_multivec_schema(DataType::Int8, 2);
        let mut i8_scanner = MemTableScanner::new(
            Arc::new(BatchStore::with_capacity(4)),
            Arc::new(IndexStore::new()),
            i8_schema,
        );
        let i8_q = Int8Array::from(vec![1i8, 2]);
        assert!(i8_scanner.nearest("vector", &i8_q, 3).is_err());

        // 4. LargeList<FixedSizeList> column rejected.
        let large_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::LargeList(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    true,
                ))),
                true,
            ),
        ]));
        let mut large_scanner = MemTableScanner::new(
            Arc::new(BatchStore::with_capacity(4)),
            Arc::new(IndexStore::new()),
            large_schema,
        );
        let f32_q = Float32Array::from(vec![1.0_f32, 0.0]);
        assert!(large_scanner.nearest("vector", &f32_q, 3).is_err());

        // 5. Unresolved column on an empty MemTableScanner or direct exec fails closed
        //    on multi-row FixedSizeList and List queries instead of returning Ok(empty).
        let two_row_fsl: Arc<dyn Array> = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec![1.0_f32, 0.0, 0.0, 1.0])),
                None,
            )
            .unwrap(),
        );
        let list_q: Arc<dyn Array> = Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some(vec![Some(1.0_f32), Some(0.0)])],
        ));
        for unresolved_q in [two_row_fsl.clone(), list_q.clone()] {
            let mut missing_scanner = MemTableScanner::new(
                Arc::new(BatchStore::with_capacity(4)),
                Arc::new(IndexStore::new()),
                u8_schema.clone(),
            );
            missing_scanner
                .nearest("missing_vec", unresolved_q.as_ref(), 3)
                .unwrap();
            assert!(
                missing_scanner.create_plan().await.is_err(),
                "unresolved column must reject multi-row FSL/List queries at plan time"
            );

            let direct_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    Arc::new(BatchStore::with_capacity(4)),
                    VectorQuery {
                        column: "missing_vec".to_string(),
                        query_vector: unresolved_q,
                        k: 3,
                        nprobes: 1,
                        maximum_nprobes: None,
                        distance_type: Some(DistanceType::L2),
                        ef: None,
                        refine_factor: None,
                        distance_lower_bound: None,
                        distance_upper_bound: None,
                    },
                    usize::MAX,
                    None,
                    u8_schema.clone(),
                    false,
                )
                .expect("ctor"),
            );
            assert!(
                datafusion::physical_plan::collect(direct_exec, SessionContext::new().task_ctx())
                    .await
                    .is_err(),
                "direct brute-force exec must reject unresolved multi-row FSL/List queries"
            );
        }

        // 6. Valid multi-token query with projection excluding the vector column on an
        //    empty MemTableScanner must succeed and return empty (not fail as unresolved).
        let f32_mv_schema = make_multivec_schema(DataType::Float32, 2);
        for valid_mv_q in [two_row_fsl, list_q] {
            let mut empty_proj_scanner = MemTableScanner::new(
                Arc::new(BatchStore::with_capacity(4)),
                Arc::new(IndexStore::new()),
                f32_mv_schema.clone(),
            );
            empty_proj_scanner.project(&["id"]).unwrap();
            empty_proj_scanner
                .nearest("vector", valid_mv_q.as_ref(), 3)
                .unwrap();
            empty_proj_scanner.distance_metric(DistanceType::Cosine);
            let plan = empty_proj_scanner.create_plan().await.unwrap();
            let batches = execute_to_batches(plan).await;
            assert!(
                batches.is_empty(),
                "empty projected multivector scan must return Ok(empty)"
            );
        }
    }

    #[tokio::test]
    async fn single_vector_legacy_int8_queries_and_multi_row_rejection() {
        use arrow_array::{Int8Array, Int16Array};

        // Legacy Int8 query (flat + 1-row FSL) against Float32, Int16, and Int32 single-vector columns.
        for (dtype, values) in [
            (
                DataType::Float32,
                Arc::new(Float32Array::from(vec![1.0_f32, 0.0, 5.0, 0.0])) as Arc<dyn Array>,
            ),
            (
                DataType::Int16,
                Arc::new(Int16Array::from(vec![1_i16, 0, 5, 0])) as Arc<dyn Array>,
            ),
            (
                DataType::Int32,
                Arc::new(Int32Array::from(vec![1_i32, 0, 5, 0])) as Arc<dyn Array>,
            ),
        ] {
            let s = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(Arc::new(Field::new("item", dtype.clone(), true)), 2),
                    true,
                ),
            ]));
            let fsl = FixedSizeListArray::try_new(
                Arc::new(Field::new("item", dtype, true)),
                2,
                values,
                None,
            )
            .unwrap();
            let batch = RecordBatch::try_new(
                s.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(fsl)],
            )
            .unwrap();
            let store = store_with_batches(vec![batch]);
            let flat_i8: Arc<dyn Array> = Arc::new(Int8Array::from(vec![1_i8, 0]));
            let fsl_i8: Arc<dyn Array> = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Int8, true)),
                    2,
                    Arc::new(Int8Array::from(vec![1_i8, 0])),
                    None,
                )
                .unwrap(),
            );
            for q in [flat_i8, fsl_i8] {
                let exec = Arc::new(
                    MemTableBruteForceVectorExec::new(
                        store.clone(),
                        VectorQuery {
                            column: "vector".to_string(),
                            query_vector: q,
                            k: 2,
                            nprobes: 1,
                            maximum_nprobes: None,
                            distance_type: Some(DistanceType::L2),
                            ef: None,
                            refine_factor: None,
                            distance_lower_bound: None,
                            distance_upper_bound: None,
                        },
                        usize::MAX,
                        None,
                        s.clone(),
                        false,
                    )
                    .expect("ctor"),
                );
                let got = id_dist_from_batches(&execute_to_batches(exec).await);
                assert_eq!(got, vec![(1, 0.0), (2, 16.0)]);
            }
        }

        // Single-vector column still rejects multi-row FSL and List queries.
        let s = make_schema();
        let batch = make_batch(s.clone(), &[1], &[[1.0, 0.0]]);
        let store = store_with_batches(vec![batch]);
        let two_row_fsl: Arc<dyn Array> = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                2,
                Arc::new(Float32Array::from(vec![1.0_f32, 0.0, 0.0, 1.0])),
                None,
            )
            .unwrap(),
        );
        let list_q: Arc<dyn Array> = Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(
            [Some(vec![Some(1.0_f32), Some(0.0)])],
        ));
        for bad_q in [two_row_fsl, list_q] {
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    VectorQuery {
                        column: "vector".to_string(),
                        query_vector: bad_q,
                        k: 1,
                        nprobes: 1,
                        maximum_nprobes: None,
                        distance_type: Some(DistanceType::L2),
                        ef: None,
                        refine_factor: None,
                        distance_lower_bound: None,
                        distance_upper_bound: None,
                    },
                    usize::MAX,
                    None,
                    s.clone(),
                    false,
                )
                .expect("ctor"),
            );
            assert!(
                datafusion::physical_plan::collect(exec, SessionContext::new().task_ctx())
                    .await
                    .is_err()
            );
        }
    }

    mod memory_pool_tests {
        use super::*;
        use arrow_array::{Int8Array, Int16Array, LargeBinaryArray, StringArray, StringViewArray};
        use arrow_buffer::OffsetBuffer;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::physical_plan::{ColumnarValue, ExecutionPlan, collect};
        use futures::StreamExt;
        use lance_core::FieldId;

        use crate::dataset::mem_wal::index::{
            FlushContext, FlushOutcome, MemIndex, MemMatches, MemQuery, MemSearchResult,
            PositionSet, RowPosition, ScalarQuery, SearchContext,
        };
        use crate::dataset::mem_wal::memtable::scanner::exec::test_support::{
            BlockingMemoryPool, CountingPredicate, TestCustomBudgetError, TestCustomBudgetPool,
            task_ctx_with_pool,
        };

        fn compile_filter(schema: &SchemaRef, sql: &str) -> PhysicalExprRef {
            let planner = Planner::new(schema.clone());
            let expr = planner.parse_filter(sql).unwrap();
            planner.create_physical_expr(&expr).unwrap()
        }

        #[test]
        fn test_string_view_worst_case_block_theorem_exact_values() {
            // Five 9 KiB strings: 16 + 32 + 64 = 112 KiB exact.
            assert_eq!(
                string_view_worst_case_block_bytes(5, 5 * 9 * 1024, 9 * 1024),
                112 * 1024
            );
            // 64 * 100 B: single 16 KiB block.
            assert_eq!(
                string_view_worst_case_block_bytes(64, 64 * 100, 100),
                16 * 1024
            );
            // 64 * 16 KiB: 16 + 32 + 64 + 128 + 256 + 512 + 1024 = 2032 KiB.
            assert_eq!(
                string_view_worst_case_block_bytes(64, 64 * 16 * 1024, 16 * 1024),
                2032 * 1024
            );
            // Inline strings (<= 12 B): 0 external block bytes.
            assert_eq!(string_view_worst_case_block_bytes(64, 64 * 12, 12), 0);
        }

        #[test]
        fn test_exact_filter_slice_copy_bytes_view_buffers_and_nested_list_doubling() {
            use arrow_array::{BinaryViewArray, LargeListArray, MapArray, StructArray};

            // Step 2A checklist item 1: Utf8View AND BinaryView include
            // `data_buffers().len() * size_of::<Buffer>()`.
            let long_a = "a".repeat(2048);
            let long_b = "b".repeat(2048);
            let str_view = StringViewArray::from(vec![long_a.as_str(), long_b.as_str()]);
            let sliced_str_view = str_view.slice(0, 1);
            let expected_str_view = arrow_node_self_bytes(&DataType::Utf8View, false)
                + align_up_64(16)
                + ARROW_ARC_HEADER_BYTES
                + str_view
                    .data_buffers()
                    .len()
                    .saturating_mul(std::mem::size_of::<Buffer>());
            assert_eq!(
                exact_array_filter_copy_bytes(&sliced_str_view),
                expected_str_view
            );

            let bin_a = vec![0xAAu8; 2048];
            let bin_b = vec![0xBBu8; 2048];
            let bin_view = BinaryViewArray::from(vec![bin_a.as_slice(), bin_b.as_slice()]);
            let sliced_bin_view = bin_view.slice(0, 1);
            let expected_bin_view = arrow_node_self_bytes(&DataType::BinaryView, false)
                + align_up_64(16)
                + ARROW_ARC_HEADER_BYTES
                + bin_view
                    .data_buffers()
                    .len()
                    .saturating_mul(std::mem::size_of::<Buffer>());
            assert_eq!(
                exact_array_filter_copy_bytes(&sliced_bin_view),
                expected_bin_view
            );

            // One-field Struct accounts for concrete StructArray/Int32Array
            // object sizes and RawVec MIN_NON_ZERO_CAP (4 * size_of::<ArrayRef>()).
            let one_field_struct = StructArray::new(
                vec![Arc::new(Field::new("v", DataType::Int32, false))].into(),
                vec![Arc::new(Int32Array::from(vec![1; 16])) as ArrayRef],
                None,
            );
            assert_eq!(
                exact_array_filter_copy_bytes(&one_field_struct),
                arrow_node_self_bytes(one_field_struct.data_type(), false)
                    + vec_capacity_bytes::<ArrayRef>(1)
                    + arrow_node_self_bytes(&DataType::Int32, false)
                    + align_up_64(16 * 4)
            );

            // Step 2A checklist item 2: List, LargeList, AND Map charge 3x child
            // logical bytes for MutableBuffer::reserve doubling overlap.
            let child_strings = StringArray::from(vec!["hello_world", "foo_bar", "baz_qux"]);
            let child_logical = exact_array_filter_copy_bytes(&child_strings);

            let list_arr = ListArray::new(
                Arc::new(Field::new("item", DataType::Utf8, true)),
                OffsetBuffer::new(vec![0i32, 2, 3].into()),
                Arc::new(child_strings.clone()),
                None,
            );
            assert_eq!(
                exact_array_filter_copy_bytes(&list_arr),
                arrow_node_self_bytes(list_arr.data_type(), false)
                    + align_up_64((2 + 1) * 4)
                    + child_logical * 3
            );

            let large_list_arr = LargeListArray::new(
                Arc::new(Field::new("item", DataType::Utf8, true)),
                OffsetBuffer::new(vec![0i64, 2, 3].into()),
                Arc::new(child_strings.clone()),
                None,
            );
            assert_eq!(
                exact_array_filter_copy_bytes(&large_list_arr),
                arrow_node_self_bytes(large_list_arr.data_type(), false)
                    + align_up_64((2 + 1) * 8)
                    + child_logical * 3
            );

            let keys_field = Arc::new(Field::new("keys", DataType::Utf8, false));
            let vals_field = Arc::new(Field::new("values", DataType::Int32, true));
            let entries = StructArray::new(
                vec![keys_field.clone(), vals_field.clone()].into(),
                vec![
                    Arc::new(child_strings) as Arc<dyn Array>,
                    Arc::new(Int32Array::from(vec![10, 20, 30])) as Arc<dyn Array>,
                ],
                None,
            );
            let entries_logical = exact_array_filter_copy_bytes(&entries);
            let entries_field = Arc::new(Field::new(
                "entries",
                DataType::Struct(vec![keys_field, vals_field].into()),
                false,
            ));
            let map_arr = MapArray::new(
                entries_field,
                OffsetBuffer::new(vec![0i32, 2, 3].into()),
                entries,
                None,
                false,
            );
            assert_eq!(
                exact_array_filter_copy_bytes(&map_arr),
                arrow_node_self_bytes(map_arr.data_type(), false)
                    + align_up_64((2 + 1) * 4)
                    + entries_logical * 3
            );

            // Wide Struct inside List: `batch_slice_wrapper_bytes` bounds the
            // ~524 KiB recursive `StructArray::slice` wrappers before slicing,
            // and `exact_array_filter_copy_bytes` traverses borrowed ranges
            // without allocating `Array::slice` wrappers.
            use datafusion::execution::memory_pool::{
                GreedyMemoryPool, MemoryConsumer, MemoryPool,
            };
            const WIDE: usize = 4096;
            let wide_fields: arrow_schema::Fields = (0..WIDE)
                .map(|i| Arc::new(Field::new(format!("f{i}"), DataType::Int32, false)))
                .collect();
            let wide_child: ArrayRef = Arc::new(StructArray::new(
                wide_fields.clone(),
                vec![Arc::new(Int32Array::from(vec![7])) as ArrayRef; WIDE],
                None,
            ));
            let wide_list = ListArray::new(
                Arc::new(Field::new(
                    "item",
                    DataType::Struct(wide_fields.clone()),
                    true,
                )),
                OffsetBuffer::new(vec![0i32, 1].into()),
                wide_child.clone(),
                None,
            );
            let wide_list_copy = exact_array_filter_copy_bytes(&wide_list);
            assert_eq!(
                wide_list_copy,
                arrow_node_self_bytes(wide_list.data_type(), false)
                    + align_up_64(2 * 4)
                    + exact_array_filter_copy_bytes(wide_child.as_ref()) * 3
            );
            let wide_struct_batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "s",
                    DataType::Struct(wide_fields),
                    false,
                )])),
                vec![wide_child],
            )
            .unwrap();
            let wrapper_bytes = batch_slice_wrapper_bytes(&wide_struct_batch);
            assert!(
                wrapper_bytes >= 524_424,
                "batch_slice_wrapper_bytes ({wrapper_bytes}) must bound Struct<4,096 Int32> slice wrappers (>= 524,424)"
            );
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
            let res = MemoryConsumer::new("wide_struct_slice_tight").register(&tight_pool);
            let pred = Arc::new(datafusion_physical_expr::expressions::IsNullExpr::new(
                Arc::new(datafusion_physical_expr::expressions::Column::new("s", 0)),
            )) as PhysicalExprRef;
            let err = MemTableBruteForceVectorExec::eval_micro_batched_mask(
                &pred,
                &wide_struct_batch,
                0,
                false,
                &res,
            )
            .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            drop(res);
            assert_eq!(tight_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_wide_unprojected_succeeds_and_wide_projected_refuses() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("payload", DataType::LargeBinary, false),
            ]));
            let payload_chunk = vec![0xCDu8; 64 * 1024];
            let store = Arc::new(BatchStore::with_capacity(8));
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
                let payloads = Arc::new(LargeBinaryArray::from(vec![payload_chunk.as_slice(); 16]))
                    as Arc<dyn Array>;
                store
                    .append(
                        RecordBatch::try_new(
                            schema.clone(),
                            vec![Arc::new(Int32Array::from(ids)), vec_arr, payloads],
                        )
                        .unwrap(),
                    )
                    .unwrap();
            }

            // Narrow projection (id only) over wide unprojected table SUCCEEDS under 256 KiB pool.
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
            let narrow_schema =
                Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let narrow_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 32),
                    4,
                    Some(vec![0]),
                    narrow_schema,
                    false,
                )
                .unwrap(),
            );
            let batches = collect(narrow_exec, task_ctx_with_pool(pool.clone()))
                .await
                .unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows(), 32);
            assert_eq!(pool.reserved(), 0);

            // Wide projection (32 * 64 KiB = 2 MiB) REFUSES cleanly under the same 256 KiB pool.
            let wide_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 32),
                    4,
                    None,
                    schema,
                    false,
                )
                .unwrap(),
            );
            let err = collect(wide_exec, task_ctx_with_pool(pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_native_int8_succeeds_below_f32_size_and_nullable_int16_refuses() {
            // Native Int8: 10,000 x 1,536 Int8 batch would require 58.6 MiB if converted to Float32,
            // but dispatches directly to native Int8 and succeeds well under a 2 MiB pool.
            let dim = 1536i32;
            let rows = 10_000usize;
            let int8_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Int8, true)),
                        dim,
                    ),
                    false,
                ),
            ]));
            let ids: Vec<i32> = (0..rows as i32).collect();
            let mut vals = vec![1i8; rows * dim as usize];
            vals[0] = 5;
            let fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Int8, true)),
                    dim,
                    Arc::new(Int8Array::from(vals)),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let store = store_with_batches(vec![
                RecordBatch::try_new(
                    int8_schema.clone(),
                    vec![Arc::new(Int32Array::from(ids)), fsl],
                )
                .unwrap(),
            ]);
            let id_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let q = VectorQuery {
                column: "vector".to_string(),
                query_vector: Arc::new(Int8Array::from(vec![5i8; dim as usize])),
                k: 5,
                nprobes: 1,
                maximum_nprobes: None,
                distance_type: Some(DistanceType::L2),
                ef: None,
                refine_factor: None,
                distance_lower_bound: None,
                distance_upper_bound: None,
            };
            let pool_2m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    q,
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap(),
            );
            let batches = collect(exec, task_ctx_with_pool(pool_2m.clone()))
                .await
                .unwrap();
            assert_eq!(batches[0].num_rows(), 5);
            assert_eq!(pool_2m.reserved(), 0);

            // Nullable Int16 + Int8 query allocates dual Float32 buffers (8 B/comp) -> refused under tight pool.
            let i16_dim = 512i32;
            let i16_rows = 256usize; // 256 * 512 * 8 B = 1 MiB dual Float32 peak
            let i16_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Int16, true)),
                        i16_dim,
                    ),
                    false,
                ),
            ]));
            let mut i16_vals: Vec<Option<i16>> = vec![Some(1); i16_rows * i16_dim as usize];
            i16_vals[0] = None;
            let i16_fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Int16, true)),
                    i16_dim,
                    Arc::new(Int16Array::from(i16_vals)),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let i16_store = store_with_batches(vec![
                RecordBatch::try_new(
                    i16_schema,
                    vec![
                        Arc::new(Int32Array::from((0..i16_rows as i32).collect::<Vec<_>>())),
                        i16_fsl,
                    ],
                )
                .unwrap(),
            ]);
            let i16_q = VectorQuery {
                column: "vector".to_string(),
                query_vector: Arc::new(Int8Array::from(vec![1i8; i16_dim as usize])),
                k: 5,
                nprobes: 1,
                maximum_nprobes: None,
                distance_type: Some(DistanceType::Cosine),
                ef: None,
                refine_factor: None,
                distance_lower_bound: None,
                distance_upper_bound: None,
            };
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(768 * 1024));
            let i16_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    i16_store,
                    i16_q,
                    1,
                    Some(vec![0]),
                    id_schema,
                    false,
                )
                .unwrap(),
            );
            let err = collect(i16_exec, task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_three_tier_predicates_and_projection_and_regex_admission() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("text", DataType::Utf8, false),
                Field::new("pat", DataType::Utf8, false),
                Field::new("repl", DataType::Utf8, false),
                Field::new("wide_blob", DataType::LargeBinary, false),
            ]));
            let rows = 200usize;
            let ids: Vec<i64> = (0..rows as i64).collect();
            let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32 * 0.1, 0.0]).collect();
            let vec_arr = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec_vals)),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let texts: Vec<String> = (0..rows).map(|i| format!("row_{i:04}")).collect();
            let pats: Vec<String> = (0..rows).map(|i| format!("^row_{i:04}$")).collect();
            let repls: Vec<String> = vec!["r".repeat(16 * 1024); rows];
            let wide_chunk = vec![0xEFu8; 64 * 1024]; // 200 * 64 KiB = 12.5 MiB unreferenced!
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow_array::Int64Array::from(ids)),
                    vec_arr,
                    Arc::new(StringArray::from(
                        texts.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        pats.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        repls.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeBinaryArray::from(vec![wide_chunk.as_slice(); rows])),
                ],
            )
            .unwrap();
            let store = store_with_batches(vec![batch]);
            let id_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));

            // 1. Tier 1 AND filter projects out unreferenced 12.5 MiB `wide_blob` -> succeeds under 128 KiB pool!
            let and_filter = compile_filter(&schema, "id % 7 = 3 AND text = 'row_0003'");
            let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 5),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(and_filter)),
            );
            let out = collect(exec, task_ctx_with_pool(tiny_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].num_rows(), 1);
            assert_eq!(
                out[0]
                    .column(0)
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .value(0),
                3
            );
            assert_eq!(tiny_pool.reserved(), 0);

            // 2. Tier 2 regexp_like(text, pat) with 200 distinct patterns SUCCEEDS under 16 MiB pool (chunk_len=1)
            //    and REFUSES cleanly under an 8 MiB pool (< 12 MiB engine floor).
            let regex_filter = compile_filter(&schema, "regexp_like(text, pat)");
            let pool_16m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
            let regex_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 5),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(regex_filter.clone())),
            );
            let out = collect(regex_exec.clone(), task_ctx_with_pool(pool_16m.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 5);
            assert_eq!(pool_16m.reserved(), 0);

            let pool_8m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
            let err = collect(regex_exec, task_ctx_with_pool(pool_8m.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_8m.reserved(), 0);

            // 3. Tier 2 `replace(s, 'a', repl)` worst-case 256 MiB refused BEFORE evaluation.
            let big_a_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("s", DataType::Utf8, false),
                Field::new("repl", DataType::Utf8, false),
            ]));
            let big_a = "a".repeat(16 * 1024);
            let big_r = "b".repeat(16 * 1024);
            let big_vec = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let big_store = store_with_batches(vec![
                RecordBatch::try_new(
                    big_a_schema.clone(),
                    vec![
                        Arc::new(arrow_array::Int64Array::from(vec![1i64])),
                        big_vec,
                        Arc::new(StringArray::from(vec![big_a.as_str()])),
                        Arc::new(StringArray::from(vec![big_r.as_str()])),
                    ],
                )
                .unwrap(),
            ]);
            let replace_filter = compile_filter(&big_a_schema, "replace(s, 'a', repl) = 'x'");
            let pool_32m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
            let replace_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    big_store.clone(),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(replace_filter)),
            );
            let err = collect(replace_exec, task_ctx_with_pool(pool_32m.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_32m.reserved(), 0);

            // 4. Tier 2 `lpad(s, 16384, '界')` and `repeat(s, 64)` refused under tight pools.
            let lpad_filter = compile_filter(&big_a_schema, "lpad(s, 16384, '界') = 'x'");
            let pool_64k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
            let lpad_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    big_store.clone(),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(lpad_filter)),
            );
            assert!(matches!(
                collect(lpad_exec, task_ctx_with_pool(pool_64k.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_64k.reserved(), 0);

            let repeat_filter = compile_filter(&big_a_schema, "repeat(s, 64) = 'x'");
            let pool_1m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let repeat_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    big_store,
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(repeat_filter)),
            );
            assert!(matches!(
                collect(repeat_exec, task_ctx_with_pool(pool_1m.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_1m.reserved(), 0);

            // 5. Tier 2 Unicode `\w` * 4096 regex pattern (8 KiB) reserves ~140 MiB -> refused under 64 MiB.
            let evil_pat = "\\w".repeat(4096);
            let evil_sql = format!("regexp_like(text, '{evil_pat}')");
            let evil_filter = compile_filter(&schema, &evil_sql);
            let pool_64m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
            let evil_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(evil_filter)),
            );
            assert!(matches!(
                collect(evil_exec, task_ctx_with_pool(pool_64m.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_64m.reserved(), 0);

            // 6. Tier 3 unverified / opaque PhysicalExpr refused BEFORE evaluation (`evaluations == 0`).
            let (opaque_pred, eval_count) = CountingPredicate::instrumented(true, None);
            let opaque_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 5),
                    1,
                    Some(vec![0]),
                    id_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(opaque_pred)),
            );
            let err = collect(opaque_exec, task_ctx_with_pool(pool_16m.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(
                eval_count.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "Tier 3 expression must be refused BEFORE calling evaluate()"
            );
            assert_eq!(pool_16m.reserved(), 0);
        }

        #[tokio::test]
        async fn test_non_btree_plugin_skips_to_streaming_recheck_under_bounded_pool() {
            #[derive(Debug)]
            struct DummyScalarPlugin {
                cols: Vec<String>,
                search_calls: Arc<std::sync::atomic::AtomicUsize>,
            }

            #[lance_derive::async_trait]
            impl MemIndex for DummyScalarPlugin {
                fn columns(&self) -> &[String] {
                    &self.cols
                }
                fn can_answer(&self, query: &dyn MemQuery) -> bool {
                    query.as_any().is::<ScalarQuery>()
                }
                fn insert(&self, _batch: &RecordBatch, _row_offset: RowPosition) -> Result<()> {
                    Ok(())
                }
                fn resident_bytes(&self) -> usize {
                    0
                }
                fn search(
                    &self,
                    _query: &dyn MemQuery,
                    ctx: &SearchContext,
                ) -> Result<Option<MemMatches>> {
                    self.search_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(Some(MemMatches::Filter(MemSearchResult::at_most(
                        PositionSet::all_visible(ctx.max_visible),
                    ))))
                }
                async fn flush(&self, _ctx: &FlushContext<'_>) -> Result<FlushOutcome> {
                    Ok(FlushOutcome::Skip)
                }
            }

            let schema = make_schema();
            let batch = make_batch(
                schema.clone(),
                &[10, 20, 30],
                &[[3.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
            );
            let store = store_with_batches(vec![batch]);
            let search_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut idx_store = IndexStore::new();
            idx_store.add_index(
                "custom_ngram".to_string(),
                Arc::new(DummyScalarPlugin {
                    cols: vec!["id".to_string()],
                    search_calls: search_calls.clone(),
                }),
            );
            let filter = compile_filter(&schema, "id >= 20");
            let index_expr =
                ScalarIndexExpr::Query(lance_index::scalar::expression::ScalarIndexSearch {
                    column: "id".to_string(),
                    index_name: "custom_ngram".to_string(),
                    index_type: "NGram".to_string(),
                    query: Arc::new(lance_index::scalar::SargableQuery::Equals(
                        ScalarValue::Int32(Some(20)),
                    )),
                    needs_recheck: true,
                    fragment_bitmap: None,
                });

            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 5),
                    1,
                    None,
                    schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter))
                .with_indexes(Arc::new(idx_store))
                .with_index_filter(index_expr, false),
            );
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(pool.clone()))
                .await
                .unwrap();
            assert_eq!(search_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert_eq!(out[0].num_rows(), 2);
            assert_eq!(pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_pk_among_and_seek_custom_error_and_raii_zero_leak() {
            // Large string PK (> 23 B InlineBytes probe) triggers controlled refusal in Newest::Among & Seek.
            let pk_schema = Arc::new(Schema::new(vec![
                Field::new("pk", DataType::Utf8, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
            ]));
            let rows = 64usize;
            let pks: Vec<String> = (0..rows)
                .map(|i| format!("pk_{i:04}_{}", "z".repeat(4096)))
                .collect();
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
            let store = store_with_batches(vec![
                RecordBatch::try_new(
                    pk_schema.clone(),
                    vec![
                        Arc::new(StringArray::from(
                            pks.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                        vec_arr,
                    ],
                )
                .unwrap(),
            ]);

            // 1. Custom budget error identity preserved through `newest_pk_positions_with_memory`.
            let custom_pool = Arc::new(TestCustomBudgetPool::new(64 * 1024));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 5),
                    1,
                    None,
                    pk_schema.clone(),
                    false,
                )
                .unwrap()
                .with_pk_columns(Some(vec!["pk".to_string()])),
            );
            let err = collect(exec.clone(), task_ctx_with_pool(custom_pool.clone()))
                .await
                .unwrap_err();
            match err {
                DataFusionError::External(source) => {
                    assert!(source.downcast_ref::<TestCustomBudgetError>().is_some());
                }
                other => panic!("expected TestCustomBudgetError, got {other:?}"),
            }
            assert_eq!(custom_pool.reserved(), 0);

            // 2. Dropping stream before first poll (LIMIT 0) reserves 0 bytes.
            let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
            let stream = exec
                .execute(0, task_ctx_with_pool(tiny_pool.clone()))
                .unwrap();
            assert_eq!(tiny_pool.reserved(), 0);
            drop(stream);
            assert_eq!(tiny_pool.reserved(), 0);

            // 3. Tier 1 runtime error (`CAST(pk AS INT) = 1`) releases 100% of reservations.
            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let bad_cast = compile_filter(&pk_schema, "CAST(pk AS INT) = 1");
            let bad_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 5),
                    1,
                    None,
                    pk_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(bad_cast)),
            );
            assert!(
                collect(bad_exec, task_ctx_with_pool(ample_pool.clone()))
                    .await
                    .is_err()
            );
            assert_eq!(ample_pool.reserved(), 0);

            // 4. Shared-pool concurrency across 4 concurrent searches drains back to 0.
            let shared_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
            let mut handles = Vec::new();
            for _ in 0..4 {
                let e = exec.clone();
                let p = shared_pool.clone();
                handles.push(tokio::spawn(async move {
                    collect(e, task_ctx_with_pool(p)).await.unwrap()
                }));
            }
            for h in handles {
                let batches = h.await.unwrap();
                assert_eq!(batches[0].num_rows(), 5);
            }
            assert_eq!(shared_pool.reserved(), 0);

            // 5. Deterministic mid-flight stream drop: pause worker inside its first
            //    non-zero `try_grow`, assert `reserved() > 0`, drop the stream while
            //    the worker is blocked, release it, then assert `reserved() == 0`.
            let drop_pool = Arc::new(BlockingMemoryPool::new(8 * 1024 * 1024));
            let mut stream = exec
                .execute(0, task_ctx_with_pool(drop_pool.clone()))
                .unwrap();
            let poll_pool = drop_pool.clone();
            let entered_task = tokio::task::spawn_blocking(move || {
                poll_pool.wait_until_entered();
            });
            let _ = futures::future::poll_fn(|cx| {
                let _ = stream.poll_next_unpin(cx);
                std::task::Poll::Ready(())
            })
            .await;
            entered_task.await.unwrap();
            assert!(
                drop_pool.reserved() > 0,
                "worker must hold an active reservation before stream drop"
            );
            drop(stream);
            drop_pool.release_worker();
            let drain_pool = drop_pool.clone();
            tokio::task::spawn_blocking(move || {
                drain_pool.wait_until_drained();
            })
            .await
            .unwrap();
            assert_eq!(drop_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier1_case_expression_selection_copy_accounting_and_refusal() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("active", DataType::Boolean, false),
                Field::new("archived", DataType::Boolean, false),
                Field::new("text", DataType::Utf8, false),
            ]));
            // 16 rows x 256 KiB = 4 MiB referenced text (single-row CASE holds 2 x 256 KiB = 512 KiB).
            let rows = 16usize;
            let big_text = "x".repeat(256 * 1024);
            let ids: Vec<i32> = (0..rows as i32).collect();
            let vecs: Vec<f32> = ids.iter().flat_map(|&i| [i as f32, 0.0]).collect();
            let active: Vec<bool> = (0..rows).map(|i| i % 2 == 0).collect();
            let archived: Vec<bool> = (0..rows).map(|i| i % 2 == 1).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vecs)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(BooleanArray::from(active)),
                    Arc::new(BooleanArray::from(archived)),
                    Arc::new(StringArray::from(vec![big_text.as_str(); rows])),
                ],
            )
            .unwrap();
            let store = store_with_batches(vec![batch]);
            let case_filter = compile_filter(
                &schema,
                "CASE WHEN active THEN octet_length(text) WHEN archived THEN CAST(1 AS INT) ELSE CAST(0 AS INT) END > CAST(0 AS INT)",
            );
            assert!(selection_copy_depth(&case_filter) >= 2);

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(case_filter)),
            );

            // Under 384 KiB, even a 1-row CASE slice (2 x 256 KiB = 512 KiB selection copies) must refuse.
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(384 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            // Under 1 MiB (< full 8 MiB batch CASE copy, > 1-row 512 KiB slice), refinement SUCCEEDS.
            let refined_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(refined_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(refined_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_sliced_concat_and_dynamic_regex_flags_accounting() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("text", DataType::Utf8, false),
                Field::new("flags", DataType::Utf8, false),
            ]));
            // 64 rows x 64 KiB = 4 MiB parent values buffer.
            let rows = 64usize;
            let chunk = "a".repeat(64 * 1024);
            let ids: Vec<i32> = (0..rows as i32).collect();
            let vecs: Vec<f32> = ids.iter().flat_map(|&i| [i as f32, 0.0]).collect();
            let flag_vals: Vec<&str> = (0..rows)
                .map(|i| if i % 2 == 0 { "i" } else { "m" })
                .collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vecs)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from(vec![chunk.as_str(); rows])),
                    Arc::new(StringArray::from(flag_vals)),
                ],
            )
            .unwrap();

            // 1. Direct estimator check on an uncompacted 1-row slice over a 4 MiB parent
            //    proves `concat(text, text)` charges the backing buffer preallocation (>= 8 MiB).
            let concat_expr =
                compile_filter(&schema, "octet_length(concat(text, text)) > CAST(0 AS INT)");
            let (_, proj_concat) = prepare_projected_filter(&concat_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &[2]).unwrap().slice(0, 1);
            let raw_cost = estimate_tier2_slice_bytes(&proj_concat, &raw_slice).unwrap();
            assert!(
                raw_cost.scratch_bytes >= 8 * 1024 * 1024,
                "uncompacted 1-row slice must charge backing buffer prealloc, got {}",
                raw_cost.scratch_bytes
            );

            // 2. Through execution, slice compaction lets `concat(text, text)` succeed under 1 MiB
            //    (< 8 MiB uncompacted prealloc!) while refusing cleanly under 128 KiB.
            let store = store_with_batches(vec![batch]);
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let concat_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(concat_expr)),
            );
            let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
            let err = collect(concat_exec.clone(), task_ctx_with_pool(tiny_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tiny_pool.reserved(), 0);

            let medium_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let out = collect(concat_exec, task_ctx_with_pool(medium_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(medium_pool.reserved(), 0);

            // 3. Dynamic regex flags column forces single-row evaluation (`has_column_regex = true`)
            //    and charges effective flag+pattern length.
            let dyn_flag_expr = compile_filter(&schema, "regexp_like(text, '^a', flags)");
            assert_eq!(
                classify_predicate(&dyn_flag_expr, schema.as_ref()),
                PredicateTier::Tier2 {
                    has_column_regex: true
                }
            );
            let regex_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(dyn_flag_expr)),
            );
            let tight_regex_pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let err = collect(
                regex_exec.clone(),
                task_ctx_with_pool(tight_regex_pool.clone()),
            )
            .await
            .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_regex_pool.reserved(), 0);

            let ok_regex_pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
            let out = collect(regex_exec, task_ctx_with_pool(ok_regex_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(ok_regex_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_predicate_error_identity_preserved_for_resources_exhausted_and_external() {
            use std::hash::{Hash, Hasher};

            #[derive(Debug)]
            struct FailingPredicate {
                mode: u8,
            }

            impl std::fmt::Display for FailingPredicate {
                fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                    write!(f, "failing_predicate({})", self.mode)
                }
            }

            impl PartialEq for FailingPredicate {
                fn eq(&self, other: &Self) -> bool {
                    self.mode == other.mode
                }
            }

            impl Eq for FailingPredicate {}

            impl Hash for FailingPredicate {
                fn hash<H: Hasher>(&self, state: &mut H) {
                    self.mode.hash(state);
                }
            }

            impl PhysicalExpr for FailingPredicate {
                fn data_type(&self, _: &Schema) -> DataFusionResult<DataType> {
                    Ok(DataType::Boolean)
                }

                fn nullable(&self, _: &Schema) -> DataFusionResult<bool> {
                    Ok(false)
                }

                fn evaluate(&self, _: &RecordBatch) -> DataFusionResult<ColumnarValue> {
                    if self.mode == 0 {
                        Err(DataFusionError::ResourcesExhausted(
                            "predicate memory exhausted".to_string(),
                        ))
                    } else {
                        Err(DataFusionError::External(Box::new(TestCustomBudgetError(
                            "predicate external budget",
                        ))))
                    }
                }

                fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
                    vec![]
                }

                fn with_new_children(
                    self: Arc<Self>,
                    _: Vec<Arc<dyn PhysicalExpr>>,
                ) -> DataFusionResult<Arc<dyn PhysicalExpr>> {
                    Ok(self)
                }

                fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                    write!(f, "failing_predicate")
                }
            }

            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0, 0.0, 1.0, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                ],
            )
            .unwrap();
            let store = store_with_batches(vec![batch]);

            // Unbounded pool evaluates the predicate directly and must preserve
            // `DataFusionError::ResourcesExhausted` verbatim.
            let exec_oom = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 2),
                    1,
                    None,
                    schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(Arc::new(FailingPredicate { mode: 0 }))),
            );
            let err = collect(exec_oom, Arc::new(TaskContext::default()))
                .await
                .unwrap_err();
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted, got {err:?}"
            );

            // Typed `DataFusionError::External(TestCustomBudgetError)` must downcast cleanly.
            let exec_ext = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 2),
                    1,
                    None,
                    schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(Arc::new(FailingPredicate { mode: 1 }))),
            );
            let err = collect(exec_ext, Arc::new(TaskContext::default()))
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
                    panic!(
                        "expected DataFusionError::External(TestCustomBudgetError), got {other:?}"
                    )
                }
            }
        }

        #[tokio::test]
        async fn test_multivector_cosine_compacted_nullable_and_sliced_backing_child_refusal() {
            // 1. Sliced nullable multivector: zero-copy path still copies the full unsliced backing
            //    child in `vector_values` when `null_count > 0`.
            let dim = 256i32;
            let total_tokens = 2048usize; // 2048 * 256 * 4 = 2 MiB backing child
            let mut vals = vec![Some(1.0f32); total_tokens * dim as usize];
            vals[0] = None; // 1 null in unsliced backing child triggers full-buffer copy!
            let child_f32 = Arc::new(Float32Array::from(vals)) as Arc<dyn Array>;
            let token_fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim,
                    child_f32,
                    None,
                )
                .unwrap(),
            );
            let offsets: Vec<i32> = (0..=total_tokens as i32).collect();
            let full_list = ListArray::new(
                Arc::new(Field::new("item", token_fsl.data_type().clone(), true)),
                OffsetBuffer::new(offsets.into()),
                token_fsl,
                None,
            );
            // Slice to just the last 2 rows (still backed by the 2 MiB nullable child!).
            let sliced_list = Arc::new(full_list.slice(total_tokens - 2, 2)) as Arc<dyn Array>;
            let mv_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("mv", sliced_list.data_type().clone(), true),
            ]));
            let mv_batch = RecordBatch::try_new(
                mv_schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1, 2])), sliced_list],
            )
            .unwrap();
            let mv_store = store_with_batches(vec![mv_batch]);
            let q_fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim,
                    Arc::new(Float32Array::from(vec![1.0f32; dim as usize])),
                    None,
                )
                .unwrap(),
            ) as Arc<dyn Array>;
            let mut mv_query = VectorQuery {
                column: "mv".to_string(),
                query_vector: q_fsl,
                k: 1,
                nprobes: 1,
                maximum_nprobes: None,
                distance_type: Some(DistanceType::Cosine),
                ef: None,
                refine_factor: None,
                distance_lower_bound: None,
                distance_upper_bound: None,
            };
            let id_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let mv_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    mv_store,
                    mv_query.clone(),
                    1,
                    Some(vec![0]),
                    id_schema.clone(),
                    false,
                )
                .unwrap(),
            );
            // Under 512 KiB, full 2 MiB unsliced backing-child copy is refused cleanly!
            let pool_512k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
            assert!(matches!(
                collect(mv_exec.clone(), task_ctx_with_pool(pool_512k.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_512k.reserved(), 0);

            // Under 4 MiB, the same query succeeds cleanly.
            let pool_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let res = collect(mv_exec, task_ctx_with_pool(pool_4m.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 1);
            assert_eq!(pool_4m.reserved(), 0);

            // 2. Cosine compaction with nullable components: doc 0 has an ineligible NaN token
            //    (forcing `token_mask.is_some()` compaction) while kept rows retain tokens with
            //    null components (~512 KiB gathered + ~512 KiB simultaneous zero-filled distance
            //    copy = ~1 MiB live).
            let comp_rows = 513usize; // row 0 has NaN token, 512 kept rows * 256 * 4 = 512 KiB each
            let mut comp_vals = vec![Some(1.0f32); comp_rows * dim as usize];
            comp_vals[0] = Some(f32::NAN); // ineligible token -> forces compaction path!
            comp_vals[dim as usize] = None; // kept row 1 has a null component!
            let comp_fsl = Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim,
                    Arc::new(Float32Array::from(comp_vals)),
                    None,
                )
                .unwrap(),
            );
            let comp_offsets: Vec<i32> = (0..=comp_rows as i32).collect();
            let comp_list = Arc::new(ListArray::new(
                Arc::new(Field::new("item", comp_fsl.data_type().clone(), true)),
                OffsetBuffer::new(comp_offsets.into()),
                comp_fsl,
                None,
            )) as Arc<dyn Array>;
            let comp_ids: Vec<i32> = (0..comp_rows as i32).collect();
            let comp_batch = RecordBatch::try_new(
                mv_schema.clone(),
                vec![Arc::new(Int32Array::from(comp_ids)), comp_list],
            )
            .unwrap();
            let comp_store = store_with_batches(vec![comp_batch]);
            let filter_out_row0 = compile_filter(&mv_schema, "id > 0");
            mv_query.k = 2;
            let comp_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    comp_store,
                    mv_query,
                    1,
                    Some(vec![0]),
                    id_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_out_row0)),
            );
            // 768 KiB fits gathered_fsl (512 KiB) alone, but NOT simultaneous gathered_fsl + null-copy (1 MiB)!
            let pool_768k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(768 * 1024));
            assert!(matches!(
                collect(comp_exec.clone(), task_ctx_with_pool(pool_768k.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_768k.reserved(), 0);

            let pool_2m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
            let res = collect(comp_exec, task_ctx_with_pool(pool_2m.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 2);
            assert_eq!(pool_2m.reserved(), 0);
        }

        #[tokio::test]
        async fn test_newest_seek_large_single_and_composite_pk_refusal() {
            // Single-column Utf8 PK (> 23 B InlineBytes probe) with PK BTree index + override.
            let schema = Arc::new(Schema::new(vec![
                Field::new("pk1", DataType::Utf8, false),
                Field::new("pk2", DataType::Utf8, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
            ]));
            let big_pk = "k".repeat(32 * 1024); // 32 KiB per PK (> 23 B InlineBytes heap copy)
            let make_pk_batch = |val: &str| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(StringArray::from(vec![val])),
                        Arc::new(StringArray::from(vec![val])),
                        Arc::new(
                            FixedSizeListArray::try_new(
                                Arc::new(Field::new("item", DataType::Float32, true)),
                                2,
                                Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                                None,
                            )
                            .unwrap(),
                        ) as Arc<dyn Array>,
                    ],
                )
                .unwrap()
            };
            let b0 = make_pk_batch(&big_pk);
            let b1 = make_pk_batch(&big_pk); // override -> sets pk_has_overrides() = true!
            let store = store_with_batches(vec![b0.clone(), b1.clone()]);

            // Composite PK BTree index triggers Newest::Seek when scoring with a filter.
            let mut idx_store = IndexStore::new();
            idx_store.enable_pk_index(&[
                ("pk1".to_string(), FieldId::from(0)),
                ("pk2".to_string(), FieldId::from(1)),
            ]);
            idx_store.insert(&b0, 0).unwrap();
            idx_store.insert(&b1, 1).unwrap();
            assert!(idx_store.pk_has_overrides());

            let pk_schema = Arc::new(Schema::new(vec![Field::new("pk1", DataType::Utf8, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 1),
                    2,
                    Some(vec![0]),
                    pk_schema,
                    false,
                )
                .unwrap()
                .with_pk_columns(Some(vec!["pk1".to_string(), "pk2".to_string()]))
                .with_indexes(Arc::new(idx_store)),
            );
            // Composite seek charges scalar_copy (64 KiB) + encoded_tuple (~64 KiB) + btree_probe (~64 KiB) ~= 192 KiB.
            let pool_96k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(96 * 1024));
            assert!(matches!(
                collect(exec.clone(), task_ctx_with_pool(pool_96k.clone())).await,
                Err(DataFusionError::ResourcesExhausted(_))
            ));
            assert_eq!(pool_96k.reserved(), 0);

            let pool_512k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
            let res = collect(exec, task_ctx_with_pool(pool_512k.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 1);
            assert_eq!(pool_512k.reserved(), 0);
        }

        #[tokio::test]
        async fn test_prepared_blob_narrow_projection_does_not_charge_resident_batch_columns() {
            use arrow_array::LargeBinaryArray;
            use lance_table_runtime::blob::{BlobDescriptor, BlobDescriptorArrayBuilder};

            let rows = 16usize;
            let ids: Vec<i32> = (0..rows as i32).collect();
            let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32, 0.0]).collect();
            // 16 rows x 512 KiB = 8 MiB resident payload column in BatchStore.
            let payload_row = vec![0xCDu8; 512 * 1024];
            let payloads: Vec<&[u8]> = vec![payload_row.as_slice(); rows];

            let mut blob_builder = BlobDescriptorArrayBuilder::new("blob");
            for _ in 0..rows {
                blob_builder
                    .push(BlobDescriptor::External {
                        base_id: 0,
                        uri: "s3://bucket/small-blob-ref".to_string(),
                        offset: 0,
                        size: 16,
                    })
                    .unwrap();
            }
            let (prepared_field, blob_struct) = blob_builder.finish().unwrap().into_parts();

            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("payload", DataType::LargeBinary, false),
                prepared_field,
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec_vals)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(LargeBinaryArray::from(payloads)),
                    blob_struct,
                ],
            )
            .unwrap();

            let store = store_with_batches(vec![batch]);
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap(),
            );

            // Pool is 1 MiB — 8x smaller than the 8 MiB resident payload column.
            // Scoring borrows `&stored_batch.data` directly without whole-batch
            // scan conversion or re-charging already-resident BatchStore columns.
            let pool_1m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let res = collect(exec, task_ctx_with_pool(pool_1m.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 4);
            assert_eq!(pool_1m.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_concat_utf8view_accounts_for_builder_block_scratch() {
            use arrow_array::StringViewArray;

            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("sv", DataType::Utf8View, false),
            ]));
            let big = "x".repeat(4 * 1024 * 1024);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringViewArray::from(vec![big.as_str()])),
                ],
            )
            .unwrap();

            let filter_expr =
                compile_filter(&schema, "octet_length(concat(sv, '!')) > CAST(0 AS INT)");
            let (_, proj_expr) = prepare_projected_filter(&filter_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &[2]).unwrap();
            let cost = estimate_tier2_slice_bytes(&proj_expr, &raw_slice).unwrap();
            // `data` (~4 MiB) + `block` realloc peak (~12-16 MiB) >= 16 MiB.
            assert!(
                cost.scratch_bytes >= 16 * 1024 * 1024,
                "concat on 4 MiB Utf8View must cover data + block realloc peak (>= 16 MiB), got {}",
                cost.scratch_bytes
            );

            let store = store_with_batches(vec![batch]);
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_expr)),
            );

            // 6 MiB fits 1x row size (4 MiB) but NOT ConcatStringViewBuilder `data + block`.
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(6 * 1024 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            // 32 MiB covers `data + block` peak and succeeds cleanly.
            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(ample_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 1);
            assert_eq!(ample_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_cast_fixed_size_binary_and_tier3_refuse_dictionary_to_utf8() {
            use arrow_array::types::Int32Type;
            use arrow_array::{DictionaryArray, FixedSizeBinaryArray};
            use datafusion::execution::memory_pool::UnboundedMemoryPool;

            // 1) FixedSizeBinary(512 KiB) cast to Binary must charge its real width
            //    (>= 512 KiB, not a 64 B/row placeholder).
            let fsb_width = 512 * 1024i32;
            let fsb_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("fsb", DataType::FixedSizeBinary(fsb_width), false),
            ]));
            let fsb_bytes = vec![0xABu8; fsb_width as usize];
            let fsb_arr =
                FixedSizeBinaryArray::try_from_iter(std::iter::once(fsb_bytes.as_slice())).unwrap();
            let fsb_batch = RecordBatch::try_new(
                fsb_schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(fsb_arr),
                ],
            )
            .unwrap();

            let cast_fsb_expr: PhysicalExprRef = Arc::new(BinaryExpr::new(
                Arc::new(CastExpr::new(
                    Arc::new(Column::new("fsb", 2)),
                    DataType::Binary,
                    None,
                )),
                Operator::NotEq,
                Arc::new(Literal::new(ScalarValue::Binary(Some(vec![])))),
            ));
            let (_, proj_fsb) = prepare_projected_filter(&cast_fsb_expr).unwrap();
            let raw_fsb_slice = project_filter_batch(&fsb_batch, &[2]).unwrap();
            let fsb_cost = estimate_tier2_slice_bytes(&proj_fsb, &raw_fsb_slice).unwrap();
            assert!(
                fsb_cost.scratch_bytes >= 1024 * 1024,
                "FixedSizeBinary(512 KiB) cast must charge >= 1 MiB, got {}",
                fsb_cost.scratch_bytes
            );

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let fsb_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![fsb_batch]),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(cast_fsb_expr)),
            );
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
            let err = collect(fsb_exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let out = collect(fsb_exec, task_ctx_with_pool(ample_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 1);
            assert_eq!(ample_pool.reserved(), 0);

            // 2) Dictionary(Int32, Utf8) cast to Utf8 has unbounded dict values and
            //    must fail closed (Tier3Refuse) under any finite pool, while still
            //    running unchanged under UnboundedMemoryPool.
            let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
            let dict_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("dict_col", dict_dt, false),
            ]));
            let dict_arr = DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0]),
                Arc::new(StringArray::from(vec!["hello"])),
            )
            .unwrap();
            let dict_batch = RecordBatch::try_new(
                dict_schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(dict_arr),
                ],
            )
            .unwrap();
            let cast_dict_expr: PhysicalExprRef = Arc::new(BinaryExpr::new(
                Arc::new(CastExpr::new(
                    Arc::new(Column::new("dict_col", 2)),
                    DataType::Utf8,
                    None,
                )),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Utf8(Some("hello".to_string())))),
            ));
            assert_eq!(
                classify_predicate(&cast_dict_expr, dict_schema.as_ref()),
                PredicateTier::Tier3Refuse
            );

            let dict_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![dict_batch]),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(cast_dict_expr)),
            );
            let finite_pool: Arc<dyn MemoryPool> =
                Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
            let err = collect(dict_exec.clone(), task_ctx_with_pool(finite_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(finite_pool.reserved(), 0);

            let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
            let out = collect(dict_exec, task_ctx_with_pool(unbounded))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 1);
        }

        #[tokio::test]
        async fn test_tier2_case_disjoint_branch_string_totals_under_repeat() {
            // 4 rows each selecting a disjoint 16 KiB column branch via CASE,
            // then repeated 64x => 4 * 16 KiB * 64 = 4 MiB total output.
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("c0", DataType::Utf8, true),
                Field::new("c1", DataType::Utf8, true),
                Field::new("c2", DataType::Utf8, true),
                Field::new("c3", DataType::Utf8, true),
            ]));
            let s16k = "a".repeat(16 * 1024);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![
                                0.0f32, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0,
                            ])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from(vec![
                        Some(s16k.as_str()),
                        None,
                        None,
                        None,
                    ])),
                    Arc::new(StringArray::from(vec![
                        None,
                        Some(s16k.as_str()),
                        None,
                        None,
                    ])),
                    Arc::new(StringArray::from(vec![
                        None,
                        None,
                        Some(s16k.as_str()),
                        None,
                    ])),
                    Arc::new(StringArray::from(vec![
                        None,
                        None,
                        None,
                        Some(s16k.as_str()),
                    ])),
                ],
            )
            .unwrap();

            let filter_expr = compile_filter(
                &schema,
                "octet_length(repeat(CASE WHEN id = CAST(0 AS INT) THEN c0 WHEN id = CAST(1 AS INT) THEN c1 WHEN id = CAST(2 AS INT) THEN c2 ELSE c3 END, 64)) > CAST(0 AS INT)",
            );
            let (cols, proj_expr) = prepare_projected_filter(&filter_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &cols).unwrap();
            let cost = estimate_tier2_slice_bytes(&proj_expr, &raw_slice).unwrap();
            assert!(
                cost.scratch_bytes >= 4 * 1024 * 1024,
                "disjoint CASE branches repeated 64x must charge >= 4 MiB, got {}",
                cost.scratch_bytes
            );

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch]),
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_expr)),
            );
            // 1.5 MiB cannot fit a 4-row chunk (4 MiB), so micro-batching must
            // split cleanly and still succeed (single-row peak ~1 MiB), whereas
            // 512 KiB must fail closed.
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(ample_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(ample_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_scalar_broadcast_repeat_and_strpos_accounted() {
            let rows = 64usize;
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("n", DataType::Int64, false),
                Field::new("needle", DataType::Utf8, false),
            ]));
            let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32, 0.0]).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((0..rows as i32).collect::<Vec<_>>())),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec_vals)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(arrow_array::Int64Array::from(vec![0i64; rows])),
                    Arc::new(StringArray::from(vec!["x"; rows])),
                ],
            )
            .unwrap();

            let lit_1m = "z".repeat(1024 * 1024);

            // 1) repeat('<1 MiB literal>', n) with n=0 has 0 output bytes, yet
            //    DataFusion `values_to_arrays` broadcasts the 1 MiB literal to `chunk_len`.
            let repeat_sql = format!("octet_length(repeat('{lit_1m}', n)) = CAST(0 AS INT)");
            let repeat_expr = compile_filter(&schema, &repeat_sql);
            let (cols, proj_repeat) = prepare_projected_filter(&repeat_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &cols).unwrap();
            let repeat_cost = estimate_tier2_slice_bytes(&proj_repeat, &raw_slice).unwrap();
            assert!(
                repeat_cost.scratch_bytes >= rows * 1024 * 1024,
                "repeat scalar broadcast for 64 rows must charge >= 64 MiB, got {}",
                repeat_cost.scratch_bytes
            );

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let repeat_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch.clone()]),
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(repeat_expr)),
            );
            // 512 KiB cannot fit even a 1-row broadcast (1 MiB) -> must refuse.
            let pool_512k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
            let err = collect(repeat_exec.clone(), task_ctx_with_pool(pool_512k.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_512k.reserved(), 0);

            // 4 MiB micro-batches down to 1-2 rows and succeeds cleanly.
            let pool_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let out = collect(repeat_exec, task_ctx_with_pool(pool_4m.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(pool_4m.reserved(), 0);

            // 2) strpos('<1 MiB literal>', needle) also pads the scalar literal to `chunk_len`.
            let strpos_sql = format!("strpos('{lit_1m}', needle) = CAST(0 AS INT)");
            let strpos_expr = compile_filter(&schema, &strpos_sql);
            assert!(matches!(
                classify_predicate(&strpos_expr, schema.as_ref()),
                PredicateTier::Tier2 { .. }
            ));
            let (scols, proj_strpos) = prepare_projected_filter(&strpos_expr).unwrap();
            let raw_sslice = project_filter_batch(&batch, &scols).unwrap();
            let strpos_cost = estimate_tier2_slice_bytes(&proj_strpos, &raw_sslice).unwrap();
            assert!(
                strpos_cost.scratch_bytes >= rows * 1024 * 1024,
                "strpos scalar broadcast for 64 rows must charge >= 64 MiB, got {}",
                strpos_cost.scratch_bytes
            );

            let strpos_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch]),
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(strpos_expr)),
            );
            let err = collect(strpos_exec.clone(), task_ctx_with_pool(pool_512k.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_512k.reserved(), 0);

            let out = collect(strpos_exec, task_ctx_with_pool(pool_4m.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(pool_4m.reserved(), 0);

            // 3) All-scalar `BinaryExpr` `RegexMatch` unconditionally broadcasts
            //    scalars to `chunk_len` via `into_array(batch.num_rows())`, and
            //    all-scalar `Eq` materializes 1-row scalar copies (`to_scalar()`).
            let all_scalar_regex: PhysicalExprRef = Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(ScalarValue::Utf8(Some(lit_1m.clone())))),
                Operator::RegexMatch,
                Arc::new(Literal::new(ScalarValue::Utf8(Some("a".to_string())))),
            ));
            let regex_cost = estimate_tier2_slice_bytes(&all_scalar_regex, &raw_slice).unwrap();
            assert!(
                regex_cost.scratch_bytes >= rows * 1024 * 1024,
                "all-scalar RegexMatch must charge chunk_len broadcast (>= 64 MiB), got {}",
                regex_cost.scratch_bytes
            );

            let all_scalar_eq: PhysicalExprRef = Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(ScalarValue::Utf8(Some(lit_1m.clone())))),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Utf8(Some(lit_1m)))),
            ));
            assert!(matches!(
                classify_predicate(&all_scalar_eq, schema.as_ref()),
                PredicateTier::Tier2 { .. }
            ));
            let eq_cost = estimate_tier2_slice_bytes(&all_scalar_eq, &raw_slice).unwrap();
            assert!(
                eq_cost.scratch_bytes >= 2 * 1024 * 1024,
                "all-scalar Eq with two 1 MiB literals must charge >= 2 MiB, got {}",
                eq_cost.scratch_bytes
            );
        }

        #[tokio::test]
        async fn test_tier2_starts_with_mismatched_string_types_accounts_for_cast() {
            let rows = 16usize;
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("s_utf8", DataType::Utf8, false),
                Field::new("p_large", DataType::LargeUtf8, false),
            ]));
            let s_row = format!("pre_{}", "x".repeat(256 * 1024));
            let vec_vals: Vec<f32> = (0..rows).flat_map(|i| [i as f32, 0.0]).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((0..rows as i32).collect::<Vec<_>>())),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec_vals)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from(vec![s_row.as_str(); rows])),
                    Arc::new(arrow_array::LargeStringArray::from(vec!["pre_"; rows])),
                ],
            )
            .unwrap();

            let filter_expr = compile_filter(&schema, "starts_with(s_utf8, p_large)");
            assert!(matches!(
                classify_predicate(&filter_expr, schema.as_ref()),
                PredicateTier::Tier2 { .. }
            ));
            let (cols, proj_expr) = prepare_projected_filter(&filter_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &cols).unwrap();
            let cost = estimate_tier2_slice_bytes(&proj_expr, &raw_slice).unwrap();
            // 16 rows * 256 KiB = 4 MiB coerced Utf8 -> LargeUtf8 copy.
            assert!(
                cost.scratch_bytes >= 4 * 1024 * 1024,
                "starts_with(Utf8, LargeUtf8) must charge internal cast (>= 4 MiB), got {}",
                cost.scratch_bytes
            );

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch]),
                    query_for([0.0, 0.0], 4),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_expr)),
            );
            // 128 KiB cannot fit even a 1-row 256 KiB cast -> fails closed cleanly.
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            // 8 MiB fits the cast and succeeds cleanly.
            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(ample_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 4);
            assert_eq!(ample_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_btrim_pattern_vec_char_scratch_accounted() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("short_col", DataType::Utf8, false),
                Field::new("pat_col", DataType::Utf8, false),
            ]));
            let pat_1m = "a".repeat(1024 * 1024);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from(vec!["ab"])),
                    Arc::new(StringArray::from(vec![pat_1m.as_str()])),
                ],
            )
            .unwrap();

            let filter_expr = compile_filter(&schema, "btrim(short_col, pat_col) = 'b'");
            let (cols, proj_expr) = prepare_projected_filter(&filter_expr).unwrap();
            let raw_slice = project_filter_batch(&batch, &cols).unwrap();
            let cost = estimate_tier2_slice_bytes(&proj_expr, &raw_slice).unwrap();
            // 1 MiB pattern -> 4 MiB Vec<char>, realloc overlap >= 8 MiB.
            assert!(
                cost.scratch_bytes >= 8 * 1024 * 1024,
                "btrim 1 MiB pattern must account for Vec<char> scratch (>= 8 MiB), got {}",
                cost.scratch_bytes
            );

            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch]),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_expr)),
            );

            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            let ample_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
            let out = collect(exec, task_ctx_with_pool(ample_pool.clone()))
                .await
                .unwrap();
            assert_eq!(out[0].num_rows(), 1);
            assert_eq!(ample_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_tier2_postgres_like_binary_operators_accounted() {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("s", DataType::Utf8, false),
                Field::new("pat", DataType::Utf8, false),
            ]));
            let big_pat = format!("%{}%", "a".repeat(32 * 1024));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(StringArray::from(vec!["hello"])),
                    Arc::new(StringArray::from(vec![big_pat.as_str()])),
                ],
            )
            .unwrap();

            for op in [
                Operator::LikeMatch,
                Operator::ILikeMatch,
                Operator::NotLikeMatch,
                Operator::NotILikeMatch,
            ] {
                let col_pat_expr: PhysicalExprRef = Arc::new(BinaryExpr::new(
                    Arc::new(Column::new("s", 2)),
                    op,
                    Arc::new(Column::new("pat", 3)),
                ));
                assert_eq!(
                    classify_predicate(&col_pat_expr, schema.as_ref()),
                    PredicateTier::Tier2 {
                        has_column_regex: true
                    },
                    "operator {op:?} with column pattern must be Tier2(has_column_regex=true)"
                );
                let (cols, proj_expr) = prepare_projected_filter(&col_pat_expr).unwrap();
                let raw_slice = project_filter_batch(&batch, &cols).unwrap();
                let cost = estimate_tier2_slice_bytes(&proj_expr, &raw_slice).unwrap();
                assert!(
                    cost.scratch_bytes >= 512 * 1024,
                    "operator {op:?} with 32 KiB pattern must charge regex compile scratch, got {}",
                    cost.scratch_bytes
                );
            }

            // Complex non-simple literal with `ILikeMatch` (`~~*`) must route to Tier 2
            // and refuse cleanly under a tight pool instead of slipping through Tier 1.
            let ilike_expr: PhysicalExprRef = Arc::new(BinaryExpr::new(
                Arc::new(Column::new("s", 2)),
                Operator::ILikeMatch,
                Arc::new(Literal::new(ScalarValue::Utf8(Some(big_pat)))),
            ));
            assert_eq!(
                classify_predicate(&ilike_expr, schema.as_ref()),
                PredicateTier::Tier2 {
                    has_column_regex: false
                }
            );
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store_with_batches(vec![batch]),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(ilike_expr)),
            );
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
            let err = collect(exec.clone(), task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);
        }

        #[tokio::test]
        async fn test_memtable_scanner_float_comparison_udf_signed_zero_nan_and_spoof_refusal() {
            use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;
            use datafusion::logical_expr::expr::ScalarFunction;
            use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};

            // Rows exercise signed-zero (-0.0 vs +0.0) and negative-NaN (-NaN vs 1.0 / +NaN)
            // semantics preserved by Planner::optimize_expr -> `_lance_compare_floats`.
            let neg_nan = f32::from_bits(0xffc0_0000);
            let pos_nan = f32::from_bits(0x7fc0_0000);
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("x", DataType::Float32, true),
                Field::new("y", DataType::Float32, true),
                Field::new("s", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(vec![
                                0.0f32, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0,
                            ])),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(Float32Array::from(vec![1.0f32, -0.0, neg_nan, neg_nan])),
                    Arc::new(Float32Array::from(vec![2.0f32, 0.0, 1.0, pos_nan])),
                    Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
                ],
            )
            .unwrap();
            let store = Arc::new(BatchStore::with_capacity(1));
            let indexes = IndexStore::new();
            let (pos, off, _) = store.append(batch.clone()).unwrap();
            indexes
                .insert_with_batch_position(&batch, off, Some(pos))
                .unwrap();
            let indexes = Arc::new(indexes);
            let query_vec = Float32Array::from(vec![0.0f32, 0.0]);
            let pool_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));

            let run_filter = |sql: &str| {
                let store = store.clone();
                let indexes = indexes.clone();
                let schema = schema.clone();
                let query_vec = query_vec.clone();
                let pool = pool_4m.clone();
                let sql = sql.to_string();
                async move {
                    let mut scanner = MemTableScanner::new(store, indexes, schema);
                    scanner.project(&["id"]).unwrap();
                    scanner.nearest("vector", &query_vec, 8).unwrap();
                    scanner.filter(&sql).unwrap();
                    let plan = scanner.create_plan().await.unwrap();
                    let batches = collect(plan, task_ctx_with_pool(pool.clone()))
                        .await
                        .unwrap();
                    assert_eq!(pool.reserved(), 0);
                    let mut ids: Vec<i32> = batches
                        .iter()
                        .flat_map(|b| {
                            b.column_by_name("id")
                                .unwrap()
                                .as_primitive::<arrow_array::types::Int32Type>()
                                .values()
                                .iter()
                                .copied()
                        })
                        .collect();
                    ids.sort_unstable();
                    ids
                }
            };

            // 1) Normal MemTableScanner path: `x < y` matches only row 0 (1.0 < 2.0);
            //    `-0.0 < 0.0` and `-NaN < 1.0` must both be false.
            assert_eq!(run_filter("x < y").await, vec![0]);
            // 2) `x = y` treats `-0.0 == +0.0` (row 1) and `-NaN == +NaN` (row 3) as equal.
            assert_eq!(run_filter("x = y").await, vec![1, 3]);
            // 3) `x IS DISTINCT FROM y` keeps only rows 0 and 2.
            assert_eq!(run_filter("x IS DISTINCT FROM y").await, vec![0, 2]);
            // 4) Tier 2 child inside `_lance_compare_floats` (`repeat` -> cast -> float compare)
            //    runs cleanly through MemTableScanner under a bounded pool; under Lance's
            //    canonicalized total order, finite 1.0 sorts below both 2.0 (row 0) and +NaN (row 3).
            assert_eq!(
                run_filter("CAST(octet_length(repeat(s, 1)) AS FLOAT) < y").await,
                vec![0, 3]
            );

            // 5) Tight-pool refusal on a large float batch verifies memory accounting is active.
            let big_rows = 65_536usize;
            let f64_schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    false,
                ),
                Field::new("x", DataType::Float64, false),
                Field::new("y", DataType::Float64, false),
            ]));
            let f64_vecs: Vec<f32> = (0..big_rows).flat_map(|_| [0.0f32, 0.0]).collect();
            let f64_batch = RecordBatch::try_new(
                f64_schema.clone(),
                vec![
                    Arc::new(Int32Array::from((0..big_rows as i32).collect::<Vec<_>>())),
                    Arc::new(
                        FixedSizeListArray::try_new(
                            Arc::new(Field::new("item", DataType::Float32, true)),
                            2,
                            Arc::new(Float32Array::from(f64_vecs)),
                            None,
                        )
                        .unwrap(),
                    ),
                    Arc::new(arrow_array::Float64Array::from(vec![1.0f64; big_rows])),
                    Arc::new(arrow_array::Float64Array::from(vec![2.0f64; big_rows])),
                ],
            )
            .unwrap();
            let big_store = Arc::new(BatchStore::with_capacity(1));
            let big_indexes = IndexStore::new();
            let (pos, off, _) = big_store.append(f64_batch.clone()).unwrap();
            big_indexes
                .insert_with_batch_position(&f64_batch, off, Some(pos))
                .unwrap();
            let mut big_scanner =
                MemTableScanner::new(big_store, Arc::new(big_indexes), f64_schema);
            big_scanner.project(&["id"]).unwrap();
            big_scanner.nearest("vector", &query_vec, 1).unwrap();
            big_scanner.filter("x < y").unwrap();
            let big_plan = big_scanner.create_plan().await.unwrap();
            // 65,536 rows * 10 B/row = 640 KiB > 64 KiB tight pool -> must refuse cleanly.
            let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
            let err = collect(big_plan, task_ctx_with_pool(tight_pool.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(tight_pool.reserved(), 0);

            // 6) Spoofed user UDF with the same name `_lance_compare_floats` and signature
            //    must STILL be refused fail-closed as Tier3Refuse under a finite pool.
            let spoof_udf = create_udf(
                "_lance_compare_floats",
                vec![DataType::Float32, DataType::Float32, DataType::Utf8],
                DataType::Boolean,
                Volatility::Immutable,
                Arc::new(|_args: &[ColumnarValue]| {
                    Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
                }),
            );
            let spoof_logical = Expr::ScalarFunction(ScalarFunction::new_udf(
                Arc::new(spoof_udf),
                vec![col("x"), col("y"), lit("<")],
            ));
            let spoof_phys = Planner::new(schema.clone())
                .create_physical_expr(&spoof_logical)
                .unwrap();
            assert_eq!(
                classify_predicate(&spoof_phys, schema.as_ref()),
                PredicateTier::Tier3Refuse
            );
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let spoof_exec = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(spoof_phys)),
            );
            let err = collect(spoof_exec, task_ctx_with_pool(pool_4m.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_4m.reserved(), 0);
        }

        #[tokio::test]
        async fn test_wide_schema_narrow_projection_runs_under_tight_pool_without_blob_conversion()
        {
            use lance_table_runtime::blob::{BlobDescriptor, BlobDescriptorArrayBuilder};

            const EXTRA_COLS: usize = 4096;
            let mut fields = Vec::with_capacity(EXTRA_COLS + 3);
            let mut cols: Vec<ArrayRef> = Vec::with_capacity(EXTRA_COLS + 3);
            fields.push(Field::new("id", DataType::Int32, false));
            cols.push(Arc::new(Int32Array::from(vec![7])));
            fields.push(Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                false,
            ));
            cols.push(Arc::new(
                FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    2,
                    Arc::new(Float32Array::from(vec![0.0f32, 0.0])),
                    None,
                )
                .unwrap(),
            ));
            for i in 0..EXTRA_COLS {
                fields.push(Field::new(format!("c{i}"), DataType::Int32, false));
                cols.push(Arc::new(Int32Array::from(vec![i as i32])));
            }

            let wide_schema = Arc::new(Schema::new(fields.clone()));
            let wide_batch = RecordBatch::try_new(wide_schema.clone(), cols.clone()).unwrap();
            let store = store_with_batches(vec![wide_batch]);
            let out_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
            let pool_64k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));

            // 1) 4,098-column non-blob schema, narrow `id` projection, k = 1, 64 KiB pool:
            //    must borrow `&stored_batch.data` without whole-batch scan conversion.
            let exec_no_filter = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store.clone(),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema.clone(),
                    false,
                )
                .unwrap(),
            );
            let res = collect(exec_no_filter, task_ctx_with_pool(pool_64k.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 1);
            assert_eq!(pool_64k.reserved(), 0);

            // 2) Same wide schema with narrow filter `id >= 0`: filter projects only `[id]`.
            let filter_id = compile_filter(&wide_schema, "id >= 0");
            let exec_filtered = Arc::new(
                MemTableBruteForceVectorExec::new(
                    store,
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema.clone(),
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_id)),
            );
            let res = collect(exec_filtered, task_ctx_with_pool(pool_64k.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 1);
            assert_eq!(pool_64k.reserved(), 0);

            // 3) Wide schema WITH 1 Prepared Blob v2 column alongside 4,096 primitive columns:
            //    - narrow `id` projection + non-blob filter skips blob conversion completely;
            //    - filter referencing ONLY `blob` converts only that 1-column projection;
            //    - full wide projection charges container + descriptor bytes and refuses 64 KiB.
            let mut blob_builder = BlobDescriptorArrayBuilder::new("blob");
            blob_builder
                .push(BlobDescriptor::External {
                    base_id: 0,
                    uri: "s3://bucket/obj".to_string(),
                    offset: 0,
                    size: 16,
                })
                .unwrap();
            let (blob_field, blob_arr) = blob_builder.finish().unwrap().into_parts();
            fields.push(blob_field);
            cols.push(blob_arr);
            let blob_wide_schema = Arc::new(Schema::new(fields));
            let blob_wide_batch = RecordBatch::try_new(blob_wide_schema.clone(), cols).unwrap();

            // Container overhead for 4,099 columns is >= 4,099 * (16 + 16) > 128 KiB.
            assert!(
                estimate_prepared_blob_descriptor_bytes(&blob_wide_batch) >= 128 * 1024,
                "wide batch descriptor estimate must include conversion container overhead"
            );

            let blob_store = store_with_batches(vec![blob_wide_batch]);
            let filter_blob = compile_filter(&blob_wide_schema, "blob IS NOT NULL");
            let exec_blob_filter = Arc::new(
                MemTableBruteForceVectorExec::new(
                    blob_store.clone(),
                    query_for([0.0, 0.0], 1),
                    1,
                    Some(vec![0]),
                    out_schema,
                    false,
                )
                .unwrap()
                .with_filter(Some(filter_blob)),
            );
            let res = collect(exec_blob_filter, task_ctx_with_pool(pool_64k.clone()))
                .await
                .unwrap();
            assert_eq!(res[0].num_rows(), 1);
            assert_eq!(pool_64k.reserved(), 0);

            // Full wide projection (`projection: None`) exceeds 64 KiB pool -> fail closed.
            let exec_wide_proj = Arc::new(
                MemTableBruteForceVectorExec::new(
                    blob_store,
                    query_for([0.0, 0.0], 1),
                    1,
                    None,
                    blob_wide_schema,
                    false,
                )
                .unwrap(),
            );
            let err = collect(exec_wide_proj, task_ctx_with_pool(pool_64k.clone()))
                .await
                .unwrap_err();
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
            assert_eq!(pool_64k.reserved(), 0);
        }
    }
}
