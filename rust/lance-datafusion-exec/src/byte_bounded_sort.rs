// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Byte-bounded external sort for constrained-memory execution pools.
//!
//! DataFusion's `ExternalSorter` writes intermediate multi-level merge output in
//! fixed row-count batches, which can coalesce multiple multi-MiB keys into an
//! oversized intermediate batch that exceeds a tight memory pool on the next
//! merge pass. This module provides a crate-private [`ByteBoundedSortExec`] that
//! replaces single-partition `SortExec(HardCapBatchSizeExec)` nodes under small
//! spilling pools (`< 256 MiB`) using only public DataFusion/Arrow APIs:
//! - public `SpillManager::create_in_progress_file` / `append_batch` / `finish`,
//! - public `SpillManager::read_spill_as_stream_unbuffered` (zero prefetch),
//! - pull-driven `BinaryHeap` k-way merge with zero-copy singleton pass-through
//!   and explicit reservation of all input, reader, scratch, and pick memory on
//!   the execution `MemoryPool`.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow::datatypes::ArrowNativeType;
use arrow_array::types::{BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, Utf8Type};
use arrow_array::{
    Array, ArrayRef, BinaryViewArray, FixedSizeListArray, GenericByteArray, GenericListArray,
    GenericListViewArray, MapArray, RecordBatch, StringViewArray, StructArray, UInt32Array,
    downcast_dictionary_array,
};
use arrow_ord::ord::{DynComparator, make_comparator};
use arrow_ord::sort::{SortColumn, lexsort_to_indices};
use arrow_schema::{DataType, SchemaRef};
use arrow_select::concat::concat_batches;
use arrow_select::interleave::interleave_record_batch;
use arrow_select::take::take_record_batch;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{DataFusionError, Result as DFResult, resources_err};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::{SendableRecordBatchStream, SpillFile, TaskContext};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr};
use datafusion_physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, SpillMetrics,
};
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SpillManager,
    Statistics, StatisticsArgs,
};
use futures::{StreamExt, TryStreamExt, stream};

use crate::exec::HardCapBatchSizeExec;

/// Minimum memory pool required to activate [`ByteBoundedSortExec`].
///
/// A 2-way merge reserves `2 * SPILL_READER_OVERHEAD_BYTES` (1 MiB) before run
/// batches and output scratch, so pools below 4 MiB (e.g. tiny synthetic unit
/// test pools like 512 KiB) stay on DataFusion's native `SortExec`.
pub const MIN_CONSTRAINED_SORT_POOL_BYTES: u64 = 4 * 1024 * 1024;

/// Pools strictly below this threshold (and at least
/// [`MIN_CONSTRAINED_SORT_POOL_BYTES`]) activate [`ByteBoundedSortExec`] for
/// `SortExec(HardCapBatchSizeExec)` plans, keeping ample-memory (`4 GiB / 2 CPU`
/// `300 MiB` and uncapped) runs on DataFusion's native `SortExec`.
pub const CONSTRAINED_SORT_POOL_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;

/// Conservative per-row scratch for Arrow `lexsort_to_indices` (16-byte sort
/// tuple + 4-byte `UInt32` index + slice/tie overhead).
const SORT_SCRATCH_BYTES_PER_ROW: usize = 32;

/// Memory per queued `(run_idx, row_idx)` pick entry during multi-row k-way merge.
const MERGE_PICK_BYTES_PER_ROW: usize = 16;

/// Live buffer allowance per active `SpillReaderStream` derived from pinned
/// DataFusion 55.3.0 / Tokio 1.54.1:
/// - 128 KiB `ReaderStream` (`datafusion_execution::disk_manager`)
/// - 128 KiB `tokio::fs::File` read buffer
/// - 128 KiB `SpillReaderStream::current_buffer` leftover chunk
/// - 128 KiB `MessageFramer` / `pending` slack
const SPILL_READER_OVERHEAD_BYTES: usize = 512 * 1024;

/// Maximum number of sorted spill files merged in one pass.
const MAX_MERGE_FAN_IN: usize = 32;

/// Maximum number of open spill run files kept alive during run generation
/// before compacting via an intermediate merge pass (prevents `EMFILE` on
/// processes with a 1,024-descriptor limit).
const DEFAULT_MAX_LIVE_SPILL_RUNS: usize = 64;

/// Rewrite single-partition `SortExec(fetch: None, input: HardCapBatchSizeExec)`
/// nodes into [`ByteBoundedSortExec`] for constrained spilling executions.
pub fn rewrite_constrained_sorts(
    plan: Arc<dyn ExecutionPlan>,
    pool_bytes: usize,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    if (pool_bytes as u64) < MIN_CONSTRAINED_SORT_POOL_BYTES {
        return Ok(plan);
    }
    plan.transform_up(|node| {
        if let Some(sort) = node.downcast_ref::<SortExec>()
            && sort.fetch().is_none()
            && !sort.preserve_partitioning()
            && let Some(hard_cap) = sort.input().downcast_ref::<HardCapBatchSizeExec>()
        {
            let replacement = Arc::new(ByteBoundedSortExec::new(
                sort.expr().clone(),
                Arc::clone(sort.input()),
                sort.properties().clone(),
                hard_cap.max_bytes(),
                pool_bytes,
            ));
            return Ok(Transformed::yes(replacement as Arc<dyn ExecutionPlan>));
        }
        Ok(Transformed::no(node))
    })
    .map(|t| t.data)
}

#[derive(Debug)]
pub struct ByteBoundedSortExec {
    ordering: LexOrdering,
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    max_input_bytes: usize,
    pool_bytes: usize,
    max_live_spill_runs: usize,
    #[cfg(test)]
    peak_live_runs: Option<Arc<std::sync::atomic::AtomicUsize>>,
    metrics: ExecutionPlanMetricsSet,
}

impl ByteBoundedSortExec {
    pub fn new(
        ordering: LexOrdering,
        input: Arc<dyn ExecutionPlan>,
        properties: Arc<PlanProperties>,
        max_input_bytes: usize,
        pool_bytes: usize,
    ) -> Self {
        Self {
            ordering,
            input,
            properties,
            max_input_bytes,
            pool_bytes,
            max_live_spill_runs: DEFAULT_MAX_LIVE_SPILL_RUNS,
            #[cfg(test)]
            peak_live_runs: None,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    #[cfg(test)]
    fn with_max_live_spill_runs(
        mut self,
        max_live_spill_runs: usize,
        peak_live_runs: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        self.max_live_spill_runs = max_live_spill_runs.max(2);
        self.peak_live_runs = Some(peak_live_runs);
        self
    }
}

impl DisplayAs for ByteBoundedSortExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ByteBoundedSortExec(expr=[{}], max_input_bytes={}, pool_bytes={})",
            self.ordering, self.max_input_bytes, self.pool_bytes
        )
    }
}

impl ExecutionPlan for ByteBoundedSortExec {
    fn name(&self) -> &str {
        "ByteBoundedSortExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> DFResult<datafusion_common::tree_node::TreeNodeRecursion>,
    ) -> DFResult<datafusion_common::tree_node::TreeNodeRecursion> {
        for expr in self.ordering.iter() {
            if f(&expr.expr)? == datafusion_common::tree_node::TreeNodeRecursion::Stop {
                return Ok(datafusion_common::tree_node::TreeNodeRecursion::Stop);
            }
        }
        Ok(datafusion_common::tree_node::TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            ordering: self.ordering.clone(),
            input: children[0].clone(),
            properties: self.properties.clone(),
            max_input_bytes: self.max_input_bytes,
            pool_bytes: self.pool_bytes,
            max_live_spill_runs: self.max_live_spill_runs,
            #[cfg(test)]
            peak_live_runs: self.peak_live_runs.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, Arc::clone(&context))?;
        let schema = input_stream.schema();
        let ordering = self.ordering.clone();
        let pool_bytes = self.pool_bytes.max(1);
        let target_spill_batch_bytes = self
            .max_input_bytes
            .min(pool_bytes / 8)
            .clamp(64 * 1024, 4 << 20);
        let default_batch_size = context.session_config().batch_size().max(1);

        let spill_metrics = SpillMetrics::new(&self.metrics, partition);
        let intermediate_runs_written =
            MetricBuilder::new(&self.metrics).counter("intermediate_merge_runs_written", partition);
        let intermediate_runs_read =
            MetricBuilder::new(&self.metrics).counter("intermediate_merge_runs_read", partition);
        let merge_interleave_calls =
            MetricBuilder::new(&self.metrics).counter("merge_interleave_calls", partition);

        let runtime = context.runtime_env();
        let spill_manager =
            SpillManager::new(Arc::clone(&runtime), spill_metrics, Arc::clone(&schema));
        let reservation = MemoryConsumer::new(format!("ByteBoundedSort[{partition}]"))
            .with_can_spill(true)
            .register(&runtime.memory_pool);

        let is_constrained_cgroup = lance_core::memory::constrained_cgroup_limit_bytes(
            lance_core::memory::cgroup_memory_limit_bytes(),
        )
        .is_some();

        let cfg = SortConfig {
            schema: Arc::clone(&schema),
            ordering,
            pool_bytes,
            target_spill_batch_bytes,
            default_batch_size,
            max_live_spill_runs: self.max_live_spill_runs,
            is_constrained_cgroup,
            #[cfg(test)]
            peak_live_runs: self.peak_live_runs.clone(),
            spill_manager,
            intermediate_runs_written,
            intermediate_runs_read,
            merge_interleave_calls,
        };

        let out_stream = futures::stream::once(async move {
            execute_byte_bounded_sort(input_stream, cfg, reservation).await
        })
        .try_flatten();

        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, out_stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DFResult<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }
}

struct SortConfig {
    schema: SchemaRef,
    ordering: LexOrdering,
    pool_bytes: usize,
    target_spill_batch_bytes: usize,
    default_batch_size: usize,
    max_live_spill_runs: usize,
    is_constrained_cgroup: bool,
    #[cfg(test)]
    peak_live_runs: Option<Arc<std::sync::atomic::AtomicUsize>>,
    spill_manager: SpillManager,
    intermediate_runs_written: Count,
    intermediate_runs_read: Count,
    merge_interleave_calls: Count,
}

impl SortConfig {
    fn record_live_runs(&self, _count: usize) {
        #[cfg(test)]
        if let Some(peak) = &self.peak_live_runs {
            peak.fetch_max(_count, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn release_constrained_spill_memory(&self, file: Option<&dyn SpillFile>) {
        if !self.is_constrained_cgroup {
            return;
        }
        if let Some(path) = file.and_then(|f| f.path()) {
            lance_core::memory::release_file_page_cache(path);
        }
        lance_core::memory::trim_glibc_heap();
    }

    fn emit_merge_stats(&self) {
        tracing::debug!(
            target: "lance::byte_bounded_sort",
            intermediate_runs_written = self.intermediate_runs_written.value(),
            intermediate_runs_read = self.intermediate_runs_read.value(),
            "byte_bounded_sort_merge_stats"
        );
    }
}

struct SortedRun {
    file: Arc<dyn SpillFile>,
    max_batch_bytes: usize,
    total_bytes: usize,
    is_intermediate: bool,
    /// True iff every batch written to this run satisfied
    /// `num_rows == 1 && batch_bytes >= target_spill_batch_bytes`.
    only_oversized_singletons: bool,
}

fn view_data_buffer_bytes(col: &dyn Array) -> usize {
    match col.data_type() {
        DataType::Utf8View => col
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map(|sv| sv.data_buffers().iter().map(|b| b.len()).sum())
            .unwrap_or(0),
        DataType::BinaryView => col
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .map(|bv| bv.data_buffers().iter().map(|b| b.len()).sum())
            .unwrap_or(0),
        DataType::Struct(_) => col
            .as_any()
            .downcast_ref::<StructArray>()
            .map(|s| {
                s.columns()
                    .iter()
                    .map(|c| view_data_buffer_bytes(c.as_ref()))
                    .sum()
            })
            .unwrap_or(0),
        DataType::List(_) => col
            .as_any()
            .downcast_ref::<GenericListArray<i32>>()
            .map(|l| view_data_buffer_bytes(l.values().as_ref()))
            .unwrap_or(0),
        DataType::LargeList(_) => col
            .as_any()
            .downcast_ref::<GenericListArray<i64>>()
            .map(|l| view_data_buffer_bytes(l.values().as_ref()))
            .unwrap_or(0),
        DataType::ListView(_) => col
            .as_any()
            .downcast_ref::<GenericListViewArray<i32>>()
            .map(|l| view_data_buffer_bytes(l.values().as_ref()))
            .unwrap_or(0),
        DataType::LargeListView(_) => col
            .as_any()
            .downcast_ref::<GenericListViewArray<i64>>()
            .map(|l| view_data_buffer_bytes(l.values().as_ref()))
            .unwrap_or(0),
        DataType::FixedSizeList(_, _) => col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .map(|l| view_data_buffer_bytes(l.values().as_ref()))
            .unwrap_or(0),
        DataType::Map(_, _) => col
            .as_any()
            .downcast_ref::<MapArray>()
            .map(|m| view_data_buffer_bytes(m.entries()))
            .unwrap_or(0),
        DataType::Dictionary(_, _) => downcast_dictionary_array! {
            col => view_data_buffer_bytes(col.values().as_ref()),
            _ => 0,
        },
        _ => 0,
    }
}

/// Logical memory size of `batch` without double-counting buffers that share a
/// single backing allocation (e.g., Arrow IPC decoded batches where every column
/// and offset buffer slices one contiguous IPC message body).
fn batch_logical_memory_size(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|col| {
            let size = col
                .to_data()
                .get_slice_memory_size()
                .unwrap_or_else(|_| col.get_array_memory_size());
            size.saturating_add(view_data_buffer_bytes(col.as_ref()))
        })
        .sum()
}

fn is_oversized_singleton(batch: &RecordBatch, target_spill_batch_bytes: usize) -> bool {
    batch.num_rows() == 1 && batch_logical_memory_size(batch) >= target_spill_batch_bytes
}

fn byte_array_row_len<T: ByteArrayType>(arr: &GenericByteArray<T>, row: usize) -> usize {
    let offsets = arr.value_offsets();
    offsets[row + 1]
        .as_usize()
        .saturating_sub(offsets[row].as_usize())
        .saturating_add(std::mem::size_of::<T::Offset>())
}

fn array_row_byte_size(col: &dyn Array, row: usize) -> usize {
    match col.data_type() {
        DataType::Utf8 => byte_array_row_len(
            col.as_any()
                .downcast_ref::<GenericByteArray<Utf8Type>>()
                .expect("Utf8"),
            row,
        ),
        DataType::LargeUtf8 => byte_array_row_len(
            col.as_any()
                .downcast_ref::<GenericByteArray<LargeUtf8Type>>()
                .expect("LargeUtf8"),
            row,
        ),
        DataType::Binary => byte_array_row_len(
            col.as_any()
                .downcast_ref::<GenericByteArray<BinaryType>>()
                .expect("Binary"),
            row,
        ),
        DataType::LargeBinary => byte_array_row_len(
            col.as_any()
                .downcast_ref::<GenericByteArray<LargeBinaryType>>()
                .expect("LargeBinary"),
            row,
        ),
        DataType::Utf8View => {
            let arr = col
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("Utf8View");
            if arr.is_null(row) {
                16
            } else {
                arr.value(row).len().saturating_add(16)
            }
        }
        DataType::BinaryView => {
            let arr = col
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .expect("BinaryView");
            if arr.is_null(row) {
                16
            } else {
                arr.value(row).len().saturating_add(16)
            }
        }
        DataType::Dictionary(_, _) => {
            downcast_dictionary_array! {
                col => {
                    let key_bytes = col.keys().data_type().primitive_width().unwrap_or(4);
                    if col.is_null(row) {
                        key_bytes
                    } else {
                        let val_idx = col.keys().value(row).as_usize();
                        key_bytes.saturating_add(array_row_byte_size(col.values().as_ref(), val_idx))
                    }
                }
                _ => 16,
            }
        }
        DataType::FixedSizeBinary(width) => (*width).max(0) as usize,
        DataType::FixedSizeList(field, len) => {
            let arr = col
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .expect("FixedSizeList");
            // Arrow `take` copies physical child slots even when the parent row is null.
            let len = (*len).max(0) as usize;
            if let Some(elem) = field.data_type().primitive_width() {
                elem.saturating_mul(len).saturating_add(1)
            } else {
                let values = arr.values().as_ref();
                let start = row.saturating_mul(len);
                let mut total = 1usize;
                for idx in start..start.saturating_add(len) {
                    total = total.saturating_add(array_row_byte_size(values, idx));
                }
                total
            }
        }
        DataType::Struct(_) => {
            let arr = col.as_any().downcast_ref::<StructArray>().expect("Struct");
            // Arrow `take` copies every physical child slot even when the parent Struct is null.
            let mut total = 1usize;
            for child in arr.columns() {
                total = total.saturating_add(array_row_byte_size(child.as_ref(), row));
            }
            total
        }
        DataType::List(_) => {
            let arr = col
                .as_any()
                .downcast_ref::<GenericListArray<i32>>()
                .expect("List");
            let offsets = arr.value_offsets();
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            let values = arr.values().as_ref();
            let mut total = std::mem::size_of::<i32>();
            for idx in start..end {
                total = total.saturating_add(array_row_byte_size(values, idx));
            }
            total
        }
        DataType::LargeList(_) => {
            let arr = col
                .as_any()
                .downcast_ref::<GenericListArray<i64>>()
                .expect("LargeList");
            let offsets = arr.value_offsets();
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            let values = arr.values().as_ref();
            let mut total = std::mem::size_of::<i64>();
            for idx in start..end {
                total = total.saturating_add(array_row_byte_size(values, idx));
            }
            total
        }
        DataType::ListView(_) => {
            let arr = col
                .as_any()
                .downcast_ref::<GenericListViewArray<i32>>()
                .expect("ListView");
            let start = arr.value_offsets()[row].as_usize();
            let len = arr.value_sizes()[row].as_usize();
            let values = arr.values().as_ref();
            let mut total = 2 * std::mem::size_of::<i32>();
            for idx in start..start.saturating_add(len) {
                total = total.saturating_add(array_row_byte_size(values, idx));
            }
            total
        }
        DataType::LargeListView(_) => {
            let arr = col
                .as_any()
                .downcast_ref::<GenericListViewArray<i64>>()
                .expect("LargeListView");
            let start = arr.value_offsets()[row].as_usize();
            let len = arr.value_sizes()[row].as_usize();
            let values = arr.values().as_ref();
            let mut total = 2 * std::mem::size_of::<i64>();
            for idx in start..start.saturating_add(len) {
                total = total.saturating_add(array_row_byte_size(values, idx));
            }
            total
        }
        DataType::Map(_, _) => {
            let arr = col.as_any().downcast_ref::<MapArray>().expect("Map");
            let offsets = arr.value_offsets();
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            let entries = arr.entries();
            let mut total = std::mem::size_of::<i32>();
            for idx in start..end {
                total = total.saturating_add(array_row_byte_size(entries, idx));
            }
            total
        }
        DataType::Boolean => 1,
        dt => dt.primitive_width().unwrap_or(16),
    }
}

/// O(num_columns) logical byte estimate for a single row in `batch`.
fn row_byte_size(batch: &RecordBatch, row: usize) -> usize {
    let mut total = 0usize;
    for col in batch.columns() {
        total = total.saturating_add(array_row_byte_size(col.as_ref(), row));
    }
    total.max(1)
}

fn max_single_row_bytes(batch: &RecordBatch) -> usize {
    let n = batch.num_rows();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return batch_logical_memory_size(batch);
    }
    let mut max_row = 0usize;
    for r in 0..n {
        max_row = max_row.max(row_byte_size(batch, r));
    }
    max_row
}

fn eval_sort_columns(batch: &RecordBatch, ordering: &LexOrdering) -> DFResult<Vec<SortColumn>> {
    ordering
        .iter()
        .map(|expr| {
            let values = expr.expr.evaluate(batch)?.into_array(batch.num_rows())?;
            Ok(SortColumn {
                values,
                options: Some(expr.options),
            })
        })
        .collect()
}

fn eval_key_arrays(batch: &RecordBatch, ordering: &LexOrdering) -> DFResult<Vec<ArrayRef>> {
    ordering
        .iter()
        .map(|expr| expr.expr.evaluate(batch)?.into_array(batch.num_rows()))
        .collect()
}

/// Compute byte-bounded sorted slice ranges `(start, len, est_bytes)` over `indices`
/// (`<= target_bytes`, always `>= 1` row) without copying any array buffers.
fn compute_sorted_slice_ranges(
    batch: &RecordBatch,
    indices: &UInt32Array,
    target_bytes: usize,
) -> VecDeque<(usize, usize, usize)> {
    let total = indices.len();
    let mut ranges = VecDeque::new();
    let mut start = 0usize;
    while start < total {
        let mut end = start;
        let mut acc = 0usize;
        while end < total {
            let r_bytes = row_byte_size(batch, indices.value(end) as usize);
            if end > start && acc.saturating_add(r_bytes) > target_bytes {
                break;
            }
            acc = acc.saturating_add(r_bytes);
            end += 1;
            if acc >= target_bytes {
                break;
            }
        }
        ranges.push_back((start, end - start, acc));
        start = end;
    }
    ranges
}

/// Write a single already-sorted 1-row batch directly to a new spill file (zero copy).
fn spill_single_row_batch(cfg: &SortConfig, batch: &RecordBatch) -> DFResult<SortedRun> {
    let mut writer = cfg
        .spill_manager
        .create_in_progress_file("ByteBoundedSort oversized singleton")?;
    let gc_size = writer.append_batch(batch)?;
    let max_batch_bytes = gc_size;
    let file = writer
        .finish()?
        .ok_or_else(|| DataFusionError::Internal("singleton spill produced no file".into()))?;
    cfg.release_constrained_spill_memory(Some(file.as_ref()));
    Ok(SortedRun {
        file,
        max_batch_bytes,
        total_bytes: gc_size,
        is_intermediate: false,
        only_oversized_singletons: is_oversized_singleton(batch, cfg.target_spill_batch_bytes),
    })
}

/// Sort `in_mem` and spill it as byte-bounded sorted batches, accurately accounting
/// for every live buffer (`in_mem`, `concat`, `incoming`, `sort_scratch`, `slice`)
/// on `reservation`.
fn flush_in_mem_to_spill(
    cfg: &SortConfig,
    in_mem: &mut Vec<RecordBatch>,
    in_mem_bytes: &mut usize,
    in_mem_rows: &mut usize,
    incoming_bytes: usize,
    reservation: &mut MemoryReservation,
) -> DFResult<Option<SortedRun>> {
    if in_mem.is_empty() {
        return Ok(None);
    }

    // 1-row fast path: already sorted, zero concat/sort/take copy!
    if in_mem.len() == 1 && in_mem[0].num_rows() == 1 {
        let single = in_mem.pop().unwrap();
        *in_mem_bytes = 0;
        *in_mem_rows = 0;
        reservation
            .try_resize(batch_logical_memory_size(&single).saturating_add(incoming_bytes))?;
        let run = spill_single_row_batch(cfg, &single)?;
        drop(single);
        reservation.try_resize(incoming_bytes)?;
        return Ok(Some(run));
    }

    // Obtain single combined batch (skip concat when `in_mem.len() == 1`).
    let combined = if in_mem.len() == 1 {
        let batch = in_mem.pop().unwrap();
        *in_mem_bytes = 0;
        *in_mem_rows = 0;
        batch
    } else {
        let cur_bytes = *in_mem_bytes;
        // Reserve inputs + concat + incoming simultaneously.
        reservation.try_resize(cur_bytes.saturating_mul(2).saturating_add(incoming_bytes))?;
        let batch = concat_batches(&cfg.schema, in_mem.iter())?;
        // Immediately drop inputs before allocating sort indices / take slices.
        in_mem.clear();
        *in_mem_bytes = 0;
        *in_mem_rows = 0;
        reservation.try_resize(batch_logical_memory_size(&batch).saturating_add(incoming_bytes))?;
        batch
    };

    let combined_bytes = batch_logical_memory_size(&combined);
    let total_rows = combined.num_rows();
    let sort_scratch = total_rows.saturating_mul(SORT_SCRATCH_BYTES_PER_ROW);
    let max_row = max_single_row_bytes(&combined);
    let max_slice_bytes = max_row
        .max(cfg.target_spill_batch_bytes)
        .min(combined_bytes);
    reservation.try_resize(
        combined_bytes
            .saturating_add(incoming_bytes)
            .saturating_add(sort_scratch)
            .saturating_add(max_slice_bytes),
    )?;

    let sort_cols = eval_sort_columns(&combined, &cfg.ordering)?;
    let indices = lexsort_to_indices(&sort_cols, None)?;
    drop(sort_cols);

    let mut writer = cfg
        .spill_manager
        .create_in_progress_file("ByteBoundedSort sorted run")?;
    let mut max_batch_bytes = 0usize;
    let mut total_bytes = 0usize;
    let mut only_oversized_singletons = true;
    let mut start = 0usize;
    while start < total_rows {
        let mut end = start;
        let mut acc = 0usize;
        while end < total_rows {
            let r_bytes = row_byte_size(&combined, indices.value(end) as usize);
            if end > start && acc.saturating_add(r_bytes) > cfg.target_spill_batch_bytes {
                break;
            }
            acc = acc.saturating_add(r_bytes);
            end += 1;
            if acc >= cfg.target_spill_batch_bytes {
                break;
            }
        }
        let sub_idx = indices.slice(start, end - start);
        let slice = take_record_batch(&combined, &sub_idx)?;
        only_oversized_singletons &= is_oversized_singleton(&slice, cfg.target_spill_batch_bytes);
        let gc_size = writer.append_batch(&slice)?;
        max_batch_bytes = max_batch_bytes.max(gc_size);
        total_bytes = total_bytes.saturating_add(gc_size);
        start = end;
    }
    drop(indices);
    drop(combined);
    reservation.try_resize(incoming_bytes)?;

    let file = writer.finish()?;
    cfg.release_constrained_spill_memory(file.as_deref());
    Ok(file.map(|file| SortedRun {
        file,
        max_batch_bytes,
        total_bytes,
        is_intermediate: false,
        only_oversized_singletons,
    }))
}

async fn compact_runs_for_fd_limit(
    runs: &mut VecDeque<SortedRun>,
    in_mem: &mut Vec<RecordBatch>,
    in_mem_bytes: &mut usize,
    in_mem_rows: &mut usize,
    cfg: &SortConfig,
    max_merge_picks: usize,
    reservation: &mut MemoryReservation,
) -> DFResult<()> {
    if runs.len() < cfg.max_live_spill_runs {
        return Ok(());
    }
    if let Some(run) =
        flush_in_mem_to_spill(cfg, in_mem, in_mem_bytes, in_mem_rows, 0, reservation)?
    {
        runs.push_back(run);
        cfg.record_live_runs(runs.len());
    }
    reservation.free();
    let target_runs = (cfg.max_live_spill_runs / 2).max(2);
    while runs.len() > target_runs {
        merge_one_intermediate_pass(runs, cfg, max_merge_picks, reservation).await?;
        cfg.record_live_runs(runs.len());
    }
    Ok(())
}

async fn merge_one_intermediate_pass(
    runs: &mut VecDeque<SortedRun>,
    cfg: &SortConfig,
    max_merge_picks: usize,
    reservation: &mut MemoryReservation,
) -> DFResult<()> {
    let (selected, required_bytes, all_oversized_singletons) =
        select_merge_runs(runs, cfg, max_merge_picks)?;
    reservation.try_resize(required_bytes)?;

    let mut streams = Vec::with_capacity(selected.len());
    for run in selected {
        if run.is_intermediate {
            cfg.intermediate_runs_read.add(1);
        }
        streams.push(
            cfg.spill_manager
                .read_spill_as_stream_unbuffered(run.file, Some(run.max_batch_bytes))?,
        );
    }

    let mut merger = KWayMergeState::new(
        Arc::clone(&cfg.schema),
        cfg.ordering.clone(),
        streams,
        cfg.target_spill_batch_bytes,
        max_merge_picks,
        all_oversized_singletons,
        cfg.is_constrained_cgroup,
        cfg.merge_interleave_calls.clone(),
    )
    .await?;

    let mut writer = cfg
        .spill_manager
        .create_in_progress_file("ByteBoundedSort intermediate merge")?;
    let mut max_batch_bytes = 0usize;
    let mut total_bytes = 0usize;
    let mut only_oversized_singletons = true;
    while let Some(batch) = merger.next_batch().await? {
        if batch.num_rows() == 0 {
            continue;
        }
        only_oversized_singletons &= is_oversized_singleton(&batch, cfg.target_spill_batch_bytes);
        let gc_size = writer.append_batch(&batch)?;
        max_batch_bytes = max_batch_bytes.max(gc_size);
        total_bytes = total_bytes.saturating_add(gc_size);
    }
    drop(merger);
    reservation.free();

    if let Some(file) = writer.finish()? {
        cfg.release_constrained_spill_memory(Some(file.as_ref()));
        cfg.intermediate_runs_written.add(1);
        runs.push_back(SortedRun {
            file,
            max_batch_bytes,
            total_bytes,
            is_intermediate: true,
            only_oversized_singletons,
        });
    }
    Ok(())
}

async fn execute_byte_bounded_sort(
    mut input: SendableRecordBatchStream,
    cfg: SortConfig,
    mut reservation: MemoryReservation,
) -> DFResult<SendableRecordBatchStream> {
    let run_budget = (cfg.pool_bytes / 4).max(1);
    let max_merge_picks =
        (cfg.target_spill_batch_bytes / MERGE_PICK_BYTES_PER_ROW).clamp(1, cfg.default_batch_size);
    let mut in_mem: Vec<RecordBatch> = Vec::new();
    let mut in_mem_bytes = 0usize;
    let mut in_mem_rows = 0usize;
    let mut runs: VecDeque<SortedRun> = VecDeque::new();

    while let Some(batch) = input.next().await {
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        let incoming_bytes = batch_logical_memory_size(&batch);
        let incoming_rows = batch.num_rows();

        if incoming_bytes > cfg.pool_bytes {
            return resources_err!(
                "ByteBoundedSort: single input batch ({incoming_bytes} bytes) exceeds memory pool ({} bytes)",
                cfg.pool_bytes
            );
        }

        // Isolate oversized singletons so they never share a multi-batch `in_mem` run.
        let in_mem_has_oversized_singleton =
            in_mem.len() == 1 && is_oversized_singleton(&in_mem[0], cfg.target_spill_batch_bytes);
        if in_mem_has_oversized_singleton
            && let Some(run) = flush_in_mem_to_spill(
                &cfg,
                &mut in_mem,
                &mut in_mem_bytes,
                &mut in_mem_rows,
                incoming_bytes,
                &mut reservation,
            )?
        {
            runs.push_back(run);
            cfg.record_live_runs(runs.len());
        }

        if is_oversized_singleton(&batch, cfg.target_spill_batch_bytes) {
            if in_mem.is_empty() && runs.is_empty() {
                // Lone-singleton zero-spill fast path: hold in `in_mem` until stream ends
                // or a second batch arrives.
                reservation.try_resize(incoming_bytes)?;
                in_mem.push(batch);
                in_mem_bytes = incoming_bytes;
                in_mem_rows = incoming_rows;
                continue;
            }
            // Flush `in_mem` first if holding both simultaneously would exceed the pool.
            if !in_mem.is_empty()
                && in_mem_bytes.saturating_add(incoming_bytes) > cfg.pool_bytes
                && let Some(run) = flush_in_mem_to_spill(
                    &cfg,
                    &mut in_mem,
                    &mut in_mem_bytes,
                    &mut in_mem_rows,
                    incoming_bytes,
                    &mut reservation,
                )?
            {
                runs.push_back(run);
                cfg.record_live_runs(runs.len());
            }
            reservation.try_resize(in_mem_bytes.saturating_add(incoming_bytes))?;
            let run = spill_single_row_batch(&cfg, &batch)?;
            drop(batch);
            runs.push_back(run);
            cfg.record_live_runs(runs.len());
            reservation.try_resize(in_mem_bytes)?;
            compact_runs_for_fd_limit(
                &mut runs,
                &mut in_mem,
                &mut in_mem_bytes,
                &mut in_mem_rows,
                &cfg,
                max_merge_picks,
                &mut reservation,
            )
            .await?;
            continue;
        }

        let effective_in_mem =
            in_mem_bytes.saturating_add(in_mem_rows.saturating_mul(SORT_SCRATCH_BYTES_PER_ROW));
        let incoming_effective =
            incoming_bytes.saturating_add(incoming_rows.saturating_mul(SORT_SCRATCH_BYTES_PER_ROW));
        if !in_mem.is_empty()
            && effective_in_mem.saturating_add(incoming_effective) > run_budget
            && let Some(run) = flush_in_mem_to_spill(
                &cfg,
                &mut in_mem,
                &mut in_mem_bytes,
                &mut in_mem_rows,
                incoming_bytes,
                &mut reservation,
            )?
        {
            runs.push_back(run);
            cfg.record_live_runs(runs.len());
        }

        reservation.try_resize(in_mem_bytes.saturating_add(incoming_bytes))?;
        in_mem_bytes = in_mem_bytes.saturating_add(incoming_bytes);
        in_mem_rows = in_mem_rows.saturating_add(incoming_rows);
        in_mem.push(batch);
        compact_runs_for_fd_limit(
            &mut runs,
            &mut in_mem,
            &mut in_mem_bytes,
            &mut in_mem_rows,
            &cfg,
            max_merge_picks,
            &mut reservation,
        )
        .await?;
    }

    // No-spill fast path: everything fit in memory!
    if runs.is_empty() {
        if in_mem.is_empty() {
            reservation.free();
            cfg.emit_merge_stats();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&cfg.schema),
                stream::empty(),
            )));
        }
        if in_mem.len() == 1 && in_mem[0].num_rows() == 1 {
            let single = in_mem.pop().unwrap();
            cfg.emit_merge_stats();
            let one_stream = stream::try_unfold(
                (Some(single), reservation),
                |(mut single_opt, res)| async move {
                    match single_opt.take() {
                        Some(batch) => {
                            res.free();
                            Ok(Some((batch, (None, res))))
                        }
                        None => Ok(None),
                    }
                },
            );
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&cfg.schema),
                one_stream,
            )));
        }
        let combined = if in_mem.len() == 1 {
            in_mem.pop().unwrap()
        } else {
            reservation.try_resize(in_mem_bytes.saturating_mul(2))?;
            let batch = concat_batches(&cfg.schema, in_mem.iter())?;
            in_mem.clear();
            reservation.try_resize(batch_logical_memory_size(&batch))?;
            batch
        };
        let combined_bytes = batch_logical_memory_size(&combined);
        let sort_scratch = combined
            .num_rows()
            .saturating_mul(SORT_SCRATCH_BYTES_PER_ROW);
        let indices_bytes = combined
            .num_rows()
            .saturating_mul(std::mem::size_of::<u32>());
        let max_slice_bytes = max_single_row_bytes(&combined)
            .max(cfg.target_spill_batch_bytes)
            .min(combined_bytes);
        let required_peak = combined_bytes
            .saturating_add(sort_scratch.max(indices_bytes.saturating_add(max_slice_bytes)));
        // If even in-memory sort scratch + single output slice exceeds pool, fall through to spill path!
        if reservation.try_resize(required_peak).is_ok() {
            reservation.try_resize(combined_bytes.saturating_add(sort_scratch))?;
            let sort_cols = eval_sort_columns(&combined, &cfg.ordering)?;
            let indices = lexsort_to_indices(&sort_cols, None)?;
            drop(sort_cols);
            let ranges =
                compute_sorted_slice_ranges(&combined, &indices, cfg.target_spill_batch_bytes);
            let base_bytes = combined_bytes.saturating_add(indices_bytes);
            reservation.try_resize(base_bytes)?;

            // Materialize each sorted slice lazily on demand while carrying the live
            // reservation for `combined` + `indices` until the final slice is yielded.
            let lazy_stream = stream::try_unfold(
                (
                    Some((combined, indices, ranges)),
                    base_bytes,
                    combined_bytes,
                    reservation,
                ),
                |(mut state, base_bytes, combined_bytes, res)| async move {
                    let Some((combined, indices, mut ranges)) = state.take() else {
                        res.free();
                        return Ok(None);
                    };
                    let Some((start, len, est_bytes)) = ranges.pop_front() else {
                        drop(indices);
                        drop(combined);
                        res.free();
                        return Ok(None);
                    };
                    let slice_reserve = est_bytes.min(combined_bytes);
                    res.try_resize(base_bytes.saturating_add(slice_reserve))?;
                    let sub_idx = indices.slice(start, len);
                    let taken = take_record_batch(&combined, &sub_idx)?;
                    if ranges.is_empty() {
                        drop(indices);
                        drop(combined);
                        res.free();
                        Ok(Some((taken, (None, base_bytes, combined_bytes, res))))
                    } else {
                        res.try_resize(base_bytes)?;
                        Ok(Some((
                            taken,
                            (
                                Some((combined, indices, ranges)),
                                base_bytes,
                                combined_bytes,
                                res,
                            ),
                        )))
                    }
                },
            );
            cfg.emit_merge_stats();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&cfg.schema),
                lazy_stream,
            )));
        }
        // Fallback: spill single run if sort scratch didn't fit in pool.
        in_mem.push(combined);
    }

    // Flush any remaining in-memory batches into a final sorted spill run.
    if let Some(run) = flush_in_mem_to_spill(
        &cfg,
        &mut in_mem,
        &mut in_mem_bytes,
        &mut in_mem_rows,
        0,
        &mut reservation,
    )? {
        runs.push_back(run);
        cfg.record_live_runs(runs.len());
    }
    reservation.free();

    if runs.is_empty() {
        cfg.emit_merge_stats();
        return Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&cfg.schema),
            stream::empty(),
        )));
    }
    if runs.len() == 1 {
        let only = runs.pop_front().unwrap();
        if only.is_intermediate {
            cfg.intermediate_runs_read.add(1);
        }
        cfg.emit_merge_stats();
        let stream = cfg
            .spill_manager
            .read_spill_as_stream_unbuffered(only.file, Some(only.max_batch_bytes))?;
        return Ok(stream);
    }

    // Balanced multi-level k-way merge with zero prefetch and explicit reservation.
    while runs.len() > 1 {
        let (selected, required_bytes, all_oversized_singletons) =
            select_merge_runs(&mut runs, &cfg, max_merge_picks)?;
        let is_final = runs.is_empty();

        reservation.try_resize(required_bytes)?;

        let mut streams = Vec::with_capacity(selected.len());
        for run in selected {
            if run.is_intermediate {
                cfg.intermediate_runs_read.add(1);
            }
            streams.push(
                cfg.spill_manager
                    .read_spill_as_stream_unbuffered(run.file, Some(run.max_batch_bytes))?,
            );
        }

        let merger = KWayMergeState::new(
            Arc::clone(&cfg.schema),
            cfg.ordering.clone(),
            streams,
            cfg.target_spill_batch_bytes,
            max_merge_picks,
            all_oversized_singletons,
            cfg.is_constrained_cgroup,
            cfg.merge_interleave_calls.clone(),
        )
        .await?;

        if is_final {
            cfg.emit_merge_stats();
            let final_stream = merger.into_stream(reservation);
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&cfg.schema),
                final_stream,
            )));
        }

        // Intermediate pass: write merged run directly to a new spill file.
        let mut writer = cfg
            .spill_manager
            .create_in_progress_file("ByteBoundedSort intermediate merge")?;
        let mut max_batch_bytes = 0usize;
        let mut total_bytes = 0usize;
        let mut only_oversized_singletons = true;
        let mut merger = merger;
        while let Some(batch) = merger.next_batch().await? {
            if batch.num_rows() == 0 {
                continue;
            }
            only_oversized_singletons &=
                is_oversized_singleton(&batch, cfg.target_spill_batch_bytes);
            let gc_size = writer.append_batch(&batch)?;
            max_batch_bytes = max_batch_bytes.max(gc_size);
            total_bytes = total_bytes.saturating_add(gc_size);
        }
        drop(merger);
        reservation.free();

        if let Some(file) = writer.finish()? {
            cfg.release_constrained_spill_memory(Some(file.as_ref()));
            cfg.intermediate_runs_written.add(1);
            runs.push_back(SortedRun {
                file,
                max_batch_bytes,
                total_bytes,
                is_intermediate: true,
                only_oversized_singletons,
            });
            cfg.record_live_runs(runs.len());
        }
    }

    if let Some(only) = runs.pop_front() {
        if only.is_intermediate {
            cfg.intermediate_runs_read.add(1);
        }
        cfg.emit_merge_stats();
        let stream = cfg
            .spill_manager
            .read_spill_as_stream_unbuffered(only.file, Some(only.max_batch_bytes))?;
        return Ok(stream);
    }

    cfg.emit_merge_stats();
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&cfg.schema),
        stream::empty(),
    )))
}

fn merge_reservation_bytes(
    input_bytes: usize,
    k: usize,
    all_oversized_singletons: bool,
    target_spill_batch_bytes: usize,
    max_merge_picks: usize,
) -> usize {
    let reader_overhead = k.saturating_mul(SPILL_READER_OVERHEAD_BYTES);
    let (picks_overhead, output_scratch) = if all_oversized_singletons {
        (0, 0)
    } else {
        (
            max_merge_picks.saturating_mul(MERGE_PICK_BYTES_PER_ROW),
            target_spill_batch_bytes,
        )
    };
    input_bytes
        .saturating_add(reader_overhead)
        .saturating_add(picks_overhead)
        .saturating_add(output_scratch)
}

/// Select the smallest runs (by `total_bytes`, tie-broken by `max_batch_bytes`)
/// that fit inside the merge reservation budget, forming a balanced Huffman-like
/// merge tree and avoiding quadratic rewrites under the open-FD compaction cap.
fn select_merge_run_indices(
    meta: &[(usize, usize, bool)],
    pool_bytes: usize,
    target_spill_batch_bytes: usize,
    max_merge_picks: usize,
) -> Option<(Vec<usize>, usize, bool)> {
    let fan_in_budget = (pool_bytes * 3 / 4).max(1);
    let mut order: Vec<usize> = (0..meta.len()).collect();
    order.sort_by_key(|&i| (meta[i].0, meta[i].1));

    let try_pick = |candidates: &[usize]| -> Option<(Vec<usize>, usize, bool)> {
        let mut chosen = Vec::new();
        let mut input_bytes = 0usize;
        let mut all_singletons = true;
        let mut last_required = 0usize;
        for &idx in candidates {
            if chosen.len() >= MAX_MERGE_FAN_IN {
                break;
            }
            let (_, max_batch_bytes, only_singletons) = meta[idx];
            let next_k = chosen.len() + 1;
            let next_input = input_bytes.saturating_add(max_batch_bytes);
            let next_singletons = all_singletons && only_singletons;
            let required = merge_reservation_bytes(
                next_input,
                next_k,
                next_singletons,
                target_spill_batch_bytes,
                max_merge_picks,
            );
            let budget = if next_k <= 2 {
                pool_bytes
            } else {
                fan_in_budget
            };
            if required > budget {
                break;
            }
            chosen.push(idx);
            input_bytes = next_input;
            all_singletons = next_singletons;
            last_required = required;
        }
        if chosen.len() >= 2 {
            Some((chosen, last_required, all_singletons))
        } else {
            None
        }
    };

    if let Some(res) = try_pick(&order) {
        return Some(res);
    }

    // Fallback: if a small non-singleton run prevented seating two oversized
    // singletons (because mixed mode requires `output_scratch + picks_overhead`),
    // select the smallest oversized-singleton runs so zero-copy pass-through can proceed.
    let singleton_order: Vec<usize> = order.into_iter().filter(|&i| meta[i].2).collect();
    try_pick(&singleton_order)
}

fn select_merge_runs(
    runs: &mut VecDeque<SortedRun>,
    cfg: &SortConfig,
    max_merge_picks: usize,
) -> DFResult<(Vec<SortedRun>, usize, bool)> {
    let meta: Vec<(usize, usize, bool)> = runs
        .iter()
        .map(|r| {
            (
                r.total_bytes,
                r.max_batch_bytes,
                r.only_oversized_singletons,
            )
        })
        .collect();
    let Some((chosen_indices, required_bytes, all_oversized_singletons)) = select_merge_run_indices(
        &meta,
        cfg.pool_bytes,
        cfg.target_spill_batch_bytes,
        max_merge_picks,
    ) else {
        let r0 = runs.front().map(|r| r.max_batch_bytes).unwrap_or(0);
        let r1 = runs.get(1).map(|r| r.max_batch_bytes).unwrap_or(0);
        return resources_err!(
            "ByteBoundedSort: cannot seat minimum 2 runs for merge (r0={r0} B, r1={r1} B, reader_overhead={} B) within pool ({} B)",
            2 * SPILL_READER_OVERHEAD_BYTES,
            cfg.pool_bytes
        );
    };

    let mut is_chosen = vec![false; runs.len()];
    for &idx in &chosen_indices {
        is_chosen[idx] = true;
    }
    let mut selected = Vec::with_capacity(chosen_indices.len());
    let mut remaining = VecDeque::with_capacity(runs.len() - chosen_indices.len());
    for (idx, run) in runs.drain(..).enumerate() {
        if is_chosen[idx] {
            selected.push(run);
        } else {
            remaining.push_back(run);
        }
    }
    *runs = remaining;

    Ok((selected, required_bytes, all_oversized_singletons))
}

struct RunCursor {
    stream: SendableRecordBatchStream,
    current_batch: Option<RecordBatch>,
    key_arrays: Vec<ArrayRef>,
    row_idx: usize,
    exhausted: bool,
}

/// Pull-driven k-way merge with zero prefetch and O(1) cached pair comparators.
struct KWayMergeState {
    schema: SchemaRef,
    ordering: LexOrdering,
    cursors: Vec<RunCursor>,
    /// Upper-triangular (`a < b`) cached per-column comparators for active runs.
    pair_cmps: Vec<Vec<Option<Vec<DynComparator>>>>,
    /// Min-heap of active `run_idx` values.
    heap: Vec<usize>,
    target_spill_batch_bytes: usize,
    max_merge_picks: usize,
    all_oversized_singletons: bool,
    is_constrained_cgroup: bool,
    reclaimed_batches: usize,
    merge_interleave_calls: Count,
    /// Deferred 1-row batch when flushing pending `picks` before an opportunistic
    /// zero-copy singleton pass-through in mixed mode.
    pending_singleton: Option<(usize, RecordBatch)>,
    /// Cursor whose batch was yielded/exhausted and whose successor load is
    /// deferred until the next `next_batch()` pull so the yielded batch and its
    /// replacement are never resident simultaneously.
    pending_refill: Option<usize>,
}

impl KWayMergeState {
    #[allow(clippy::too_many_arguments)]
    async fn new(
        schema: SchemaRef,
        ordering: LexOrdering,
        streams: Vec<SendableRecordBatchStream>,
        target_spill_batch_bytes: usize,
        max_merge_picks: usize,
        all_oversized_singletons: bool,
        is_constrained_cgroup: bool,
        merge_interleave_calls: Count,
    ) -> DFResult<Self> {
        let k = streams.len();
        let mut cursors = Vec::with_capacity(k);
        for stream in streams {
            cursors.push(RunCursor {
                stream,
                current_batch: None,
                key_arrays: Vec::new(),
                row_idx: 0,
                exhausted: false,
            });
        }
        let pair_cmps = (0..k).map(|_| (0..k).map(|_| None).collect()).collect();
        let mut state = Self {
            schema,
            ordering,
            cursors,
            pair_cmps,
            heap: Vec::with_capacity(k),
            target_spill_batch_bytes,
            max_merge_picks,
            all_oversized_singletons,
            is_constrained_cgroup,
            reclaimed_batches: 0,
            merge_interleave_calls,
            pending_singleton: None,
            pending_refill: None,
        };
        for idx in 0..k {
            state.load_next_batch(idx).await?;
            if state.cursors[idx].current_batch.is_some() {
                state.heap_push(idx);
            }
        }
        Ok(state)
    }

    /// Drop every cached Arrow comparator referencing `run_idx` so its
    /// captured `ArrayData` buffers are released before replacement or on EOF.
    fn clear_comparators_for(&mut self, run_idx: usize) {
        let k = self.cursors.len();
        for other in 0..k {
            if other == run_idx {
                continue;
            }
            let (a, b) = if run_idx < other {
                (run_idx, other)
            } else {
                (other, run_idx)
            };
            self.pair_cmps[a][b] = None;
        }
    }

    async fn load_next_batch(&mut self, run_idx: usize) -> DFResult<()> {
        self.clear_comparators_for(run_idx);
        let prev_bytes = self.cursors[run_idx]
            .current_batch
            .take()
            .map(|b| batch_logical_memory_size(&b))
            .unwrap_or(0);
        self.cursors[run_idx].key_arrays.clear();
        self.cursors[run_idx].row_idx = 0;
        if self.is_constrained_cgroup {
            self.reclaimed_batches += 1;
            if prev_bytes >= 2 * 1024 * 1024 || self.reclaimed_batches.is_multiple_of(8) {
                lance_core::memory::trim_glibc_heap();
            }
        }
        loop {
            match self.cursors[run_idx].stream.next().await {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    let keys = eval_key_arrays(&batch, &self.ordering)?;
                    self.cursors[run_idx].current_batch = Some(batch);
                    self.cursors[run_idx].key_arrays = keys;
                    self.cursors[run_idx].row_idx = 0;
                    self.rebuild_comparators_for(run_idx)?;
                    return Ok(());
                }
                Some(Err(e)) => return Err(e),
                None => {
                    self.cursors[run_idx].exhausted = true;
                    return Ok(());
                }
            }
        }
    }

    fn rebuild_comparators_for(&mut self, run_idx: usize) -> DFResult<()> {
        let k = self.cursors.len();
        for other in 0..k {
            if other == run_idx || self.cursors[other].current_batch.is_none() {
                continue;
            }
            let (a, b) = if run_idx < other {
                (run_idx, other)
            } else {
                (other, run_idx)
            };
            let mut cmps = Vec::with_capacity(self.ordering.len());
            for (col_idx, expr) in self.ordering.iter().enumerate() {
                let cmp = make_comparator(
                    self.cursors[a].key_arrays[col_idx].as_ref(),
                    self.cursors[b].key_arrays[col_idx].as_ref(),
                    expr.options,
                )?;
                cmps.push(cmp);
            }
            self.pair_cmps[a][b] = Some(cmps);
        }
        Ok(())
    }

    fn compare_runs(&self, lhs: usize, rhs: usize) -> Ordering {
        if lhs == rhs {
            return Ordering::Equal;
        }
        let lhs_row = self.cursors[lhs].row_idx;
        let rhs_row = self.cursors[rhs].row_idx;
        let (a, b, a_row, b_row, reversed) = if lhs < rhs {
            (lhs, rhs, lhs_row, rhs_row, false)
        } else {
            (rhs, lhs, rhs_row, lhs_row, true)
        };
        let cmps = self.pair_cmps[a][b]
            .as_ref()
            .expect("active run pair comparator must exist");
        for cmp in cmps {
            let ord = cmp(a_row, b_row);
            if ord != Ordering::Equal {
                return if reversed { ord.reverse() } else { ord };
            }
        }
        // Deterministic tie-breaker by run index.
        lhs.cmp(&rhs)
    }

    fn heap_push(&mut self, run_idx: usize) {
        self.heap.push(run_idx);
        let mut idx = self.heap.len() - 1;
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.compare_runs(self.heap[idx], self.heap[parent]) == Ordering::Less {
                self.heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn heap_pop(&mut self) -> Option<usize> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap.swap_remove(0);
        if !self.heap.is_empty() {
            let mut idx = 0;
            let len = self.heap.len();
            loop {
                let left = 2 * idx + 1;
                let right = left + 1;
                let mut smallest = idx;
                if left < len
                    && self.compare_runs(self.heap[left], self.heap[smallest]) == Ordering::Less
                {
                    smallest = left;
                }
                if right < len
                    && self.compare_runs(self.heap[right], self.heap[smallest]) == Ordering::Less
                {
                    smallest = right;
                }
                if smallest != idx {
                    self.heap.swap(idx, smallest);
                    idx = smallest;
                } else {
                    break;
                }
            }
        }
        Some(top)
    }

    async fn next_batch(&mut self) -> DFResult<Option<RecordBatch>> {
        // Refill any cursor whose previous batch was yielded on the prior pull,
        // so the consumer drops the yielded batch before the successor is loaded.
        if let Some(run_idx) = self.pending_refill.take() {
            self.load_next_batch(run_idx).await?;
            if self.cursors[run_idx].current_batch.is_some() {
                self.heap_push(run_idx);
            }
        }

        // Direct zero-copy singleton pass-through mode: every run contains ONLY
        // 1-row batches, so we move the winning batch unconditionally via `.take()`
        // without rechecking `row_bytes`, allocating `picks`, or calling `interleave`.
        if self.all_oversized_singletons {
            let Some(winner) = self.heap_pop() else {
                return Ok(None);
            };
            self.clear_comparators_for(winner);
            self.cursors[winner].key_arrays.clear();
            let batch = self.cursors[winner]
                .current_batch
                .take()
                .expect("heap entry has live batch");
            self.pending_refill = Some(winner);
            return Ok(Some(batch));
        }

        // Emit any deferred singleton from the previous mixed-mode flush.
        if let Some((winner, batch)) = self.pending_singleton.take() {
            self.pending_refill = Some(winner);
            return Ok(Some(batch));
        }

        if self.heap.is_empty() {
            return Ok(None);
        }

        let mut picks: Vec<(usize, usize)> = Vec::new();
        let mut acc_bytes = 0usize;

        while let Some(winner) = self.heap_pop() {
            let batch_ref = self.cursors[winner]
                .current_batch
                .as_ref()
                .expect("heap entry has live batch");
            let row_idx = self.cursors[winner].row_idx;

            // Opportunistic zero-copy 1-row pass-through in mixed mode.
            if batch_ref.num_rows() == 1
                && batch_logical_memory_size(batch_ref) >= self.target_spill_batch_bytes
            {
                self.clear_comparators_for(winner);
                self.cursors[winner].key_arrays.clear();
                let single = self.cursors[winner].current_batch.take().unwrap();
                if picks.is_empty() {
                    self.pending_refill = Some(winner);
                    return Ok(Some(single));
                }
                // Flush accumulated picks first, then emit the singleton on next call.
                let out = self.materialize_picks(&picks)?;
                self.pending_singleton = Some((winner, single));
                return Ok(Some(out));
            }

            let batch_num_rows = batch_ref.num_rows();
            let r_bytes = row_byte_size(batch_ref, row_idx);
            if !picks.is_empty()
                && (acc_bytes.saturating_add(r_bytes) > self.target_spill_batch_bytes
                    || picks.len() >= self.max_merge_picks)
            {
                // Re-insert winner and flush current picks.
                self.heap_push(winner);
                break;
            }

            picks.push((winner, row_idx));
            acc_bytes = acc_bytes.saturating_add(r_bytes);
            self.cursors[winner].row_idx += 1;

            if self.cursors[winner].row_idx >= batch_num_rows {
                // Flush-before-replace invariant: materialize pending `picks` BEFORE
                // dropping `cursors[winner].current_batch`, and defer loading the
                // successor batch until the next pull.
                let out = self.materialize_picks(&picks)?;
                self.clear_comparators_for(winner);
                self.cursors[winner].current_batch = None;
                self.cursors[winner].key_arrays.clear();
                self.cursors[winner].row_idx = 0;
                self.pending_refill = Some(winner);
                return Ok(Some(out));
            } else {
                self.heap_push(winner);
                if acc_bytes >= self.target_spill_batch_bytes || picks.len() >= self.max_merge_picks
                {
                    break;
                }
            }
        }

        if picks.is_empty() {
            return Ok(None);
        }
        let out = self.materialize_picks(&picks)?;
        Ok(Some(out))
    }

    fn materialize_picks(&self, picks: &[(usize, usize)]) -> DFResult<RecordBatch> {
        self.merge_interleave_calls.add(1);
        // Map only active runs into a dense slice for `interleave_record_batch`.
        let mut active_batches: Vec<&RecordBatch> = Vec::with_capacity(self.cursors.len());
        let mut run_to_dense: Vec<usize> = vec![usize::MAX; self.cursors.len()];
        for (run_idx, cursor) in self.cursors.iter().enumerate() {
            if let Some(batch) = &cursor.current_batch {
                run_to_dense[run_idx] = active_batches.len();
                active_batches.push(batch);
            }
        }
        let dense_picks: Vec<(usize, usize)> = picks
            .iter()
            .map(|&(run_idx, row_idx)| (run_to_dense[run_idx], row_idx))
            .collect();
        let out = interleave_record_batch(&active_batches, &dense_picks)?;
        debug_assert_eq!(out.schema(), self.schema);
        Ok(out)
    }

    fn into_stream(
        self,
        reservation: MemoryReservation,
    ) -> impl futures::Stream<Item = DFResult<RecordBatch>> + Send {
        stream::try_unfold((self, reservation), |(mut state, res)| async move {
            match state.next_batch().await? {
                Some(batch) => Ok(Some((batch, (state, res)))),
                None => {
                    res.free();
                    Ok(None)
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, UInt64Array};
    use arrow_schema::{Field, Schema, SortOptions};
    use datafusion_execution::memory_pool::PeakRecordingPool;
    use datafusion_physical_expr::PhysicalSortExpr;
    use datafusion_physical_expr::expressions::Column;

    use crate::exec::{
        LanceExecutionOptions, OneShotExec, execute_plan_with_context, new_task_context,
    };

    fn make_utf8_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("value", DataType::Utf8, true),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]))
    }

    #[test]
    fn test_logical_size_counts_view_payload_window_once() {
        // The payload is a window of a much larger allocation, as in a decoded
        // IPC message. Only the window counts, not the allocation's capacity.
        let message = arrow::buffer::Buffer::from(vec![b'x'; 64 * 1024]);
        let payload = message.slice_with_length(1024, 200);
        let mut builder = arrow_array::builder::StringViewBuilder::new();
        let block = builder.append_block(payload);
        builder.try_append_view(block, 0, 100).unwrap();
        builder.try_append_view(block, 100, 100).unwrap();
        let views = Arc::new(builder.finish()) as ArrayRef;
        let nested = Arc::new(StructArray::new(
            vec![Arc::new(Field::new("v", DataType::Utf8View, false))].into(),
            vec![Arc::clone(&views)],
            None,
        )) as ArrayRef;

        for column in [views, nested] {
            let batch = RecordBatch::try_from_iter([("c", column)]).unwrap();
            assert_eq!(batch_logical_memory_size(&batch), 2 * 16 + 200);
        }
    }

    fn make_sort_plan(batches: Vec<RecordBatch>, max_input_bytes: usize) -> Arc<dyn ExecutionPlan> {
        let schema = batches[0].schema();
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(batches.into_iter().map(Ok)),
        ));
        let capped = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::new(stream)),
            max_input_bytes,
        ));
        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new("value", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        Arc::new(SortExec::new([sort_expr].into(), capped))
    }

    fn metric_count(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
        let mut total = 0usize;
        let _ = plan.clone().transform_up(|node| {
            if let Some(ms) = node.metrics() {
                for m in ms.iter() {
                    if m.value().name() == name {
                        total += m.value().as_usize();
                    }
                }
            }
            Ok(Transformed::no(node))
        });
        total
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_eight_12mib_keys_intermediate_merge() {
        let schema = make_utf8_schema();
        let pool_bytes = 51 * 1024 * 1024_u64;
        // 8 distinct 12 MiB keys in reverse order across separate batches.
        let mut batches = Vec::new();
        let key_len = 12 * 1024 * 1024;
        for i in (0..8u64).rev() {
            let mut s = format!("k{i:02}_");
            s.extend(std::iter::repeat_n(
                (b'a' + i as u8) as char,
                key_len - s.len(),
            ));
            let arr = Arc::new(StringArray::from(vec![s]));
            let addrs = Arc::new(UInt64Array::from(vec![1000 + i]));
            batches.push(RecordBatch::try_new(Arc::clone(&schema), vec![arr, addrs]).unwrap());
        }

        let plan = make_sort_plan(batches, (pool_bytes / 6) as usize);
        let rewritten = rewrite_constrained_sorts(plan, pool_bytes as usize).unwrap();
        assert_eq!(rewritten.name(), "ByteBoundedSortExec");

        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(pool_bytes),
            ..Default::default()
        };
        let ctx = new_task_context(&options).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let out: Vec<RecordBatch> = execute_plan_with_context(Arc::clone(&rewritten), options, ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let got_addrs: Vec<u64> = out
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got_addrs, (1000..1008u64).collect::<Vec<_>>());
        assert!(
            metric_count(&rewritten, "intermediate_merge_runs_written") > 0,
            "8 x 12 MiB keys under 51 MiB pool must write intermediate merge runs"
        );
        assert!(
            metric_count(&rewritten, "intermediate_merge_runs_read") > 0,
            "8 x 12 MiB keys under 51 MiB pool must read back intermediate merge runs"
        );
        assert_eq!(
            metric_count(&rewritten, "merge_interleave_calls"),
            0,
            "all-oversized-singleton merges must use zero-copy pass-through without interleave"
        );
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "peak reservation {peak} exceeded pool {pool_bytes}"
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_mixed_width_and_near_target_singleton() {
        let schema = make_utf8_schema();
        let pool_bytes = 51 * 1024 * 1024_u64;
        let max_input = (pool_bytes / 6) as usize;

        // 1) Mixed-width dataset: 12 MiB singletons interleaved with small 64 B batches + nulls.
        let mut batches = Vec::new();
        for idx in 0..3u64 {
            let mut big = format!("m_{idx}_");
            big.extend(std::iter::repeat_n('z', 12 * 1024 * 1024 - big.len()));
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(vec![Some(big)])),
                        Arc::new(UInt64Array::from(vec![100 + idx])),
                    ],
                )
                .unwrap(),
            );
            let small_vals: Vec<Option<String>> = (0..256u64)
                .map(|j| {
                    if j == 0 {
                        None
                    } else {
                        Some(format!("a_{idx}_{j:04}_{}", "x".repeat(48)))
                    }
                })
                .collect();
            let small_addrs: Vec<u64> = (0..256u64).map(|j| 10_000 * (idx + 1) + j).collect();
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(small_vals)),
                        Arc::new(UInt64Array::from(small_addrs)),
                    ],
                )
                .unwrap(),
            );
        }

        let plan = make_sort_plan(batches, max_input);
        let rewritten = rewrite_constrained_sorts(plan, pool_bytes as usize).unwrap();
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(pool_bytes),
            ..Default::default()
        };
        let out: Vec<RecordBatch> = execute_plan_with_context(
            Arc::clone(&rewritten),
            options.clone(),
            new_task_context(&options).unwrap(),
        )
        .unwrap()
        .try_collect()
        .await
        .unwrap();
        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3 + 3 * 256);
        // Verify strict ascending nulls-first ordering across every emitted row.
        let mut prev: Option<Option<String>> = None;
        for b in &out {
            let col = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            for r in 0..b.num_rows() {
                let cur = if col.is_null(r) {
                    None
                } else {
                    Some(col.value(r).to_string())
                };
                if let Some(p) = &prev {
                    assert!(p <= &cur, "out of order in mixed-width merge");
                }
                prev = Some(cur);
            }
        }

        // 2) Near-target Utf8 singleton whose string payload is slightly below `near_target`
        // (e.g. `near_target - 8` bytes) but whose Arrow `get_array_memory_size()` >= `near_target`
        // due to offsets + `_rowaddr`: `all_oversized_singletons` pass-through MUST NOT
        // invoke `interleave_record_batch` even though `row_byte_size` could differ from
        // write-time `get_array_memory_size()`.
        let near_pool = 12 * 1024 * 1024_u64;
        // For near_pool = 12 MiB and max_input = 4 MiB, target_spill_batch_bytes = 12 MiB / 8 = 1.5 MiB.
        let near_target = (near_pool / 8) as usize;
        let mut near_batches = Vec::new();
        for i in (0..6u64).rev() {
            let mut s = format!("n{i}_");
            s.extend(std::iter::repeat_n('q', near_target - 8 - s.len()));
            let b = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![s])),
                    Arc::new(UInt64Array::from(vec![i])),
                ],
            )
            .unwrap();
            assert!(b.get_array_memory_size() >= near_target);
            near_batches.push(b);
        }
        let near_plan = make_sort_plan(near_batches, 4 * 1024 * 1024);
        let near_rewritten = rewrite_constrained_sorts(near_plan, near_pool as usize).unwrap();
        let near_opts = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(near_pool),
            ..Default::default()
        };
        let near_out: Vec<RecordBatch> = execute_plan_with_context(
            Arc::clone(&near_rewritten),
            near_opts.clone(),
            new_task_context(&near_opts).unwrap(),
        )
        .unwrap()
        .try_collect()
        .await
        .unwrap();
        let near_addrs: Vec<u64> = near_out
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(near_addrs, (0..6u64).collect::<Vec<_>>());
        assert_eq!(
            metric_count(&near_rewritten, "merge_interleave_calls"),
            0,
            "near-target all-singleton merge must never invoke interleave_record_batch"
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_many_short_keys_and_reader_admission_boundary() {
        let schema = make_utf8_schema();
        // Many short keys (120K x 8B) under a tight 8 MiB pool exercises sort_scratch,
        // picks accounting, and multi-batch spill reader overhead (512 KiB/reader).
        let pool_bytes = 8 * 1024 * 1024_u64;
        let mut batches = Vec::new();
        for b in 0..30u64 {
            let vals: Vec<String> = (0..4000u64)
                .map(|i| format!("k{:07}", (b * 4000 + i).wrapping_mul(2654435761) % 100_000))
                .collect();
            let addrs: Vec<u64> = (0..4000u64).map(|i| b * 4000 + i).collect();
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(vals)),
                        Arc::new(UInt64Array::from(addrs)),
                    ],
                )
                .unwrap(),
            );
        }

        let plan = make_sort_plan(batches, 1024 * 1024);
        let rewritten = rewrite_constrained_sorts(plan, pool_bytes as usize).unwrap();
        let options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: Some(pool_bytes),
            ..Default::default()
        };
        let ctx = new_task_context(&options).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let out: Vec<RecordBatch> = execute_plan_with_context(Arc::clone(&rewritten), options, ctx)
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 120_000);
        let mut prev: Option<String> = None;
        for b in &out {
            let col = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            for r in 0..b.num_rows() {
                let cur = col.value(r).to_string();
                if let Some(p) = &prev {
                    assert!(p <= &cur, "short-key output out of order");
                }
                prev = Some(cur);
            }
        }
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "short-key peak reservation {peak} exceeded pool {pool_bytes}"
        );

        // Verify reader admission boundary directly: with 512 KiB/reader + 1 MiB target
        // + picks, a 4 MiB pool can seat at most 2 runs of 1 MiB multi-batch spills,
        // and mixing a singleton run with a non-singleton run always reserves full scratch.
        let req_mixed = merge_reservation_bytes(
            12 * 1024 * 1024 + 512 * 1024,
            2,
            false,
            4 * 1024 * 1024,
            8192,
        );
        let req_singleton = merge_reservation_bytes(
            12 * 1024 * 1024 + 12 * 1024 * 1024,
            2,
            true,
            4 * 1024 * 1024,
            8192,
        );
        assert_eq!(
            req_singleton,
            24 * 1024 * 1024 + 2 * SPILL_READER_OVERHEAD_BYTES
        );
        assert!(
            req_mixed
                >= 12 * 1024 * 1024
                    + 512 * 1024
                    + 2 * SPILL_READER_OVERHEAD_BYTES
                    + 4 * 1024 * 1024
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_deferred_singleton_refill_and_comparator_eviction() {
        let schema = make_utf8_schema();
        let make_singleton = |prefix: &str, addr: u64| {
            let mut s = String::with_capacity(2 * 1024 * 1024);
            s.push_str(prefix);
            while s.len() < 2 * 1024 * 1024 {
                s.push('z');
            }
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![Some(s.as_str())])),
                    Arc::new(UInt64Array::from(vec![addr])),
                ],
            )
            .unwrap()
        };

        // Two runs of 2 oversized singletons each (run 0: k00, k02; run 1: k01, k03).
        let s0: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![
                Ok(make_singleton("k00_", 0)),
                Ok(make_singleton("k02_", 2)),
            ]),
        ));
        let s1: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![
                Ok(make_singleton("k01_", 1)),
                Ok(make_singleton("k03_", 3)),
            ]),
        ));
        let ordering: LexOrdering = [PhysicalSortExpr {
            expr: Arc::new(Column::new("value", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }]
        .into();

        let interleave_count = Count::new();
        let mut merger = KWayMergeState::new(
            Arc::clone(&schema),
            ordering,
            vec![s0, s1],
            1024 * 1024,
            1024,
            true,
            false,
            interleave_count.clone(),
        )
        .await
        .unwrap();

        // Pull 1st singleton (k00 from run 0): successor k02 must NOT be loaded yet,
        // and cached pair comparator (0, 1) must be cleared immediately.
        let b0 = merger.next_batch().await.unwrap().unwrap();
        assert_eq!(
            b0.column(1)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            0
        );
        assert!(
            merger.cursors[0].current_batch.is_none(),
            "winner cursor must defer refill until next pull"
        );
        assert_eq!(merger.pending_refill, Some(0));
        assert!(
            merger.pair_cmps[0][1].is_none(),
            "cached comparator referencing yielded winner must be cleared"
        );
        drop(b0);

        let mut seen = vec![0u64];
        while let Some(b) = merger.next_batch().await.unwrap() {
            seen.push(
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .value(0),
            );
        }
        assert_eq!(seen, vec![0, 1, 2, 3]);
        assert_eq!(interleave_count.value(), 0);
        // After EOF, all cached comparators must be None (no retained key buffers).
        assert!(merger.pair_cmps[0][1].is_none());
        assert!(merger.cursors[0].exhausted && merger.cursors[1].exhausted);
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_wide_fixed_size_binary_multi_pass() {
        use arrow_array::FixedSizeBinaryArray;

        let width: i32 = 256 * 1024;
        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::FixedSizeBinary(width), false),
            Field::new("_rowaddr", DataType::UInt64, false),
        ]));

        // 4 interleaved 48-row batches (192 rows * 256 KiB = 48 MiB total) under 51.2 MiB pool.
        let mut batches = Vec::new();
        for batch_idx in 0..4usize {
            let mut vals: Vec<Vec<u8>> = Vec::with_capacity(48);
            let mut addrs: Vec<u64> = Vec::with_capacity(48);
            for r in 0..48usize {
                let key_id = ((47 - r) * 4 + (3 - batch_idx)) as u32;
                let mut buf = vec![0u8; width as usize];
                buf[0..4].copy_from_slice(&key_id.to_be_bytes());
                vals.push(buf);
                addrs.push(key_id as u64);
            }
            let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
            let arr = FixedSizeBinaryArray::try_from_iter(refs.into_iter()).unwrap();
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(arr), Arc::new(UInt64Array::from(addrs))],
                )
                .unwrap(),
            );
        }

        // Verify FixedSizeBinary row sizing charges the declared key width.
        assert!(
            row_byte_size(&batches[0], 0) >= width as usize,
            "FixedSizeBinary row must charge declared width, got {}",
            row_byte_size(&batches[0], 0)
        );

        let pool_bytes = 51 * 1024 * 1024_u64;
        let plan = make_sort_plan(batches, 8 * 1024 * 1024);
        let opts = LanceExecutionOptions {
            mem_pool_size: Some(pool_bytes),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&opts).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let stream = execute_plan_with_context(plan, opts, ctx).unwrap();
        let out: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut addrs = Vec::new();
        for b in &out {
            // Every emitted batch must respect the bounded target (~4 MiB), not 24 MiB.
            assert!(
                batch_logical_memory_size(b) <= 5 * 1024 * 1024,
                "wide FixedSizeBinary output batch exceeded bound: {} bytes",
                batch_logical_memory_size(b)
            );
            let col = b.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
            addrs.extend(col.values().iter().copied());
        }
        assert_eq!(addrs, (0..192u64).collect::<Vec<_>>());
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "FixedSizeBinary peak reservation {peak} exceeded pool {pool_bytes}"
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_in_memory_lazy_slices_carry_reservation() {
        let schema = make_utf8_schema();
        let pool_bytes = 51 * 1024 * 1024_u64;
        // Single 9 MiB Utf8 batch (2,304 rows * 4 KiB) that fits under run_budget
        // (~12.75 MiB) and must be emitted lazily as ~4 MiB slices while carrying
        // the live reservation until the final slice is pulled.
        let mut vals = Vec::with_capacity(2304);
        let mut addrs_in = Vec::with_capacity(2304);
        for id in (0..2304u64).rev() {
            let mut s = format!("k{id:06}_");
            while s.len() < 4096 {
                s.push('a');
            }
            vals.push(Some(s));
            addrs_in.push(id);
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vals)),
                Arc::new(UInt64Array::from(addrs_in)),
            ],
        )
        .unwrap();

        let plan = make_sort_plan(vec![batch], 10 * 1024 * 1024);
        let opts = LanceExecutionOptions {
            mem_pool_size: Some(pool_bytes),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&opts).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let mut stream = execute_plan_with_context(plan, opts, ctx).unwrap();

        // First slice yielded while remaining slices are still backed by `combined + indices`:
        // reservation must remain > 0 until the final slice is pulled.
        let first = stream.next().await.unwrap().unwrap();
        assert!(first.num_rows() < 2304, "expected multiple lazy slices");
        assert!(
            pool.reserved() > 0,
            "in-memory lazy stream must retain reservation while unconsumed slices remain"
        );

        let mut addrs: Vec<u64> = first
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec();
        while let Some(b) = stream.next().await {
            let b = b.unwrap();
            addrs.extend(
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(addrs, (0..2304u64).collect::<Vec<_>>());
        assert_eq!(
            pool.reserved(),
            0,
            "reservation must drop to 0 once lazy stream is exhausted"
        );
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        // Combined (~9 MiB) + single target slice (~4 MiB) + indices (~9 KiB) < 15 MiB;
        // must not double-reserve all ~9 MiB of output slices simultaneously.
        assert!(
            peak <= 16 * 1024 * 1024,
            "lazy in-memory peak {peak} unexpectedly exceeded combined + single slice"
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_bounds_live_spill_fds_during_ingestion() {
        let schema = make_utf8_schema();
        let pool_bytes = 32 * 1024 * 1024_u64;
        // 12 distinct 6 MiB oversized singletons in reverse order with FD cap = 4.
        let mut batches = Vec::new();
        for i in (0..12u64).rev() {
            let mut s = format!("fd_{i:02}_");
            s.push_str(&"x".repeat(6 * 1024 * 1024 - s.len()));
            batches.push(
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(vec![Some(s.as_str())])),
                        Arc::new(UInt64Array::from(vec![i])),
                    ],
                )
                .unwrap(),
            );
        }

        let input_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(batches.into_iter().map(Ok)),
        ));
        let capped = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::new(input_stream)),
            4 * 1024 * 1024,
        ));
        let ordering: LexOrdering = [PhysicalSortExpr {
            expr: Arc::new(Column::new("value", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }]
        .into();
        let props = capped.properties().clone();
        let peak_live_runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sort_exec = Arc::new(
            ByteBoundedSortExec::new(
                ordering,
                capped,
                props,
                4 * 1024 * 1024,
                pool_bytes as usize,
            )
            .with_max_live_spill_runs(4, Arc::clone(&peak_live_runs)),
        );

        let opts = LanceExecutionOptions {
            mem_pool_size: Some(pool_bytes),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&opts).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let plan: Arc<dyn ExecutionPlan> = sort_exec.clone();
        let stream = plan.execute(0, ctx).unwrap();
        let out: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let addrs: Vec<u64> = out
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(addrs, (0..12u64).collect::<Vec<_>>());
        let observed_peak_runs = peak_live_runs.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            observed_peak_runs <= 4,
            "live spill runs during ingestion reached {observed_peak_runs}, exceeding cap 4"
        );
        assert!(
            metric_count(&plan, "intermediate_merge_runs_written") > 0,
            "expected ingestion FD compaction to write intermediate merged runs"
        );
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "FD-bounded sort peak reservation {peak} exceeded pool {pool_bytes}"
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_nested_struct_binary_payload_bounds_slice_memory() {
        use arrow_array::{BinaryArray, Int64Array, StructArray};
        use arrow_schema::Fields;

        let payload_fields = Fields::from(vec![Field::new("blob", DataType::Binary, false)]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("nested", DataType::Struct(payload_fields.clone()), false),
        ]));

        // 6 rows, each carrying a 3 MiB Binary inside a Struct (18 MiB total),
        // under a 24 MiB pool (target_spill_batch_bytes = 3 MiB, run_budget = 6 MiB).
        let blob_len = 3 * 1024 * 1024;
        let keys: Vec<i64> = vec![5, 2, 4, 0, 3, 1];
        let blobs: Vec<Vec<u8>> = keys.iter().map(|&k| vec![k as u8; blob_len]).collect();
        let key_arr: ArrayRef = Arc::new(Int64Array::from(keys));
        let blob_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values(blobs.iter()));
        let struct_arr: ArrayRef = Arc::new(StructArray::new(payload_fields, vec![blob_arr], None));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![key_arr, struct_arr]).unwrap();

        // Confirm row_byte_size recursively accounts for the nested 3 MiB Binary payload.
        assert!(
            row_byte_size(&batch, 0) >= blob_len,
            "nested Struct {{ Binary(3 MiB) }} row_byte_size underestimated: {}",
            row_byte_size(&batch, 0)
        );

        let pool_bytes = 24 * 1024 * 1024_u64;
        let input_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter((0..6usize).map(move |i| Ok(batch.slice(i, 1)))),
        ));
        let capped = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::new(input_stream)),
            4 * 1024 * 1024,
        ));
        let ordering: LexOrdering = [PhysicalSortExpr {
            expr: Arc::new(Column::new("key", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }]
        .into();
        let props = capped.properties().clone();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ByteBoundedSortExec::new(
            ordering,
            capped,
            props,
            4 * 1024 * 1024,
            pool_bytes as usize,
        ));

        let opts = LanceExecutionOptions {
            mem_pool_size: Some(pool_bytes),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&opts).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let out: Vec<RecordBatch> = plan.execute(0, ctx).unwrap().try_collect().await.unwrap();

        let mut got_keys = Vec::new();
        for b in &out {
            assert!(
                b.num_rows() <= 1,
                "each 3 MiB nested row must stay in its own <= 3 MiB output batch, got {} rows",
                b.num_rows()
            );
            let k = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0);
            let s = b.column(1).as_any().downcast_ref::<StructArray>().unwrap();
            let blob = s
                .column(0)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap()
                .value(0);
            assert_eq!(blob.len(), blob_len);
            assert_eq!(blob[0], k as u8);
            got_keys.push(k);
        }
        assert_eq!(got_keys, vec![0, 1, 2, 3, 4, 5]);
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "nested Struct{{Binary}} peak reservation {peak} exceeded pool {pool_bytes}"
        );
    }

    #[test]
    fn test_byte_bounded_sort_size_ordered_selection_avoids_quadratic_rewrites() {
        // Simulate 4,096 × 12 MiB singleton runs (48 GiB input) under a 51.2 MiB pool
        // with the 64-FD compaction cap. FIFO selection caused ~2,471 GiB of quadratic
        // intermediate rewrites; size-ordered selection must stay O(N log N) (<= 400 GiB).
        let pool_bytes = (256 * 1024 * 1024_usize) / 5; // 51.2 MiB
        let target = 4 * 1024 * 1024_usize;
        let max_picks = 8192_usize;
        let run_size = 12 * 1024 * 1024_usize;
        let mut live: Vec<(usize, usize, bool)> = Vec::new();
        let mut intermediate_bytes_written: u64 = 0;

        let target_runs = (DEFAULT_MAX_LIVE_SPILL_RUNS / 2).max(2);
        for _ in 0..4096usize {
            live.push((run_size, run_size, true));
            if live.len() >= DEFAULT_MAX_LIVE_SPILL_RUNS {
                while live.len() > target_runs {
                    let (chosen, _req, all_singletons) =
                        select_merge_run_indices(&live, pool_bytes, target, max_picks)
                            .expect("must seat at least 2 runs");
                    assert!(chosen.len() >= 2 && all_singletons);
                    let mut merged_total = 0usize;
                    let mut merged_max = 0usize;
                    let mut picked = vec![false; live.len()];
                    for &idx in &chosen {
                        picked[idx] = true;
                        merged_total += live[idx].0;
                        merged_max = merged_max.max(live[idx].1);
                    }
                    live = live
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, r)| (!picked[i]).then_some(r))
                        .collect();
                    intermediate_bytes_written += merged_total as u64;
                    live.push((merged_total, merged_max, true));
                }
            }
        }
        // Finish draining remaining live runs to a final pass.
        while live.len() > 1 {
            let (chosen, _req, _all_singletons) =
                select_merge_run_indices(&live, pool_bytes, target, max_picks)
                    .expect("must seat at least 2 runs");
            if chosen.len() == live.len() {
                break; // final streaming pass does not write an intermediate spill file
            }
            let mut merged_total = 0usize;
            let mut merged_max = 0usize;
            let mut picked = vec![false; live.len()];
            for &idx in &chosen {
                picked[idx] = true;
                merged_total += live[idx].0;
                merged_max = merged_max.max(live[idx].1);
            }
            live = live
                .into_iter()
                .enumerate()
                .filter_map(|(i, r)| (!picked[i]).then_some(r))
                .collect();
            intermediate_bytes_written += merged_total as u64;
            live.push((merged_total, merged_max, true));
        }

        let max_expected = 400_u64 * 1024 * 1024 * 1024; // 400 GiB (O(N log_3 N) ~ 336 GiB)
        assert!(
            intermediate_bytes_written <= max_expected,
            "size-ordered merge rewrote {:.1} GiB (> 400 GiB threshold)",
            intermediate_bytes_written as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    #[tokio::test]
    async fn test_byte_bounded_sort_null_nested_struct_charges_physical_children() {
        use arrow::buffer::NullBuffer;
        use arrow_array::{BinaryArray, Int64Array, StructArray};
        use arrow_schema::Fields;

        let payload_fields = Fields::from(vec![Field::new("blob", DataType::Binary, false)]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("nested", DataType::Struct(payload_fields.clone()), true),
        ]));

        // Multi-row batch with NULL Struct parents whose underlying physical Binary child
        // holds 1.75 MiB per row (4 × 1.75 MiB = 7 MiB). Under a 24 MiB pool
        // (`target_spill_batch_bytes = 3 MiB`), Arrow `take` still copies physical children,
        // so every emitted slice must hold <= 1 row (1.75 MiB, never 2 rows = 3.5 MiB).
        let blob_len = 1_792 * 1024; // 1.75 MiB
        let keys: Vec<i64> = vec![3, 1, 2, 0];
        let blobs: Vec<Vec<u8>> = keys.iter().map(|&k| vec![k as u8; blob_len]).collect();
        let key_arr: ArrayRef = Arc::new(Int64Array::from(keys));
        let blob_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values(blobs.iter()));
        let all_null_parents = NullBuffer::new_null(4);
        let struct_arr: ArrayRef = Arc::new(StructArray::new(
            payload_fields,
            vec![blob_arr],
            Some(all_null_parents),
        ));
        let multi_row_batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![key_arr, struct_arr]).unwrap();

        assert!(
            row_byte_size(&multi_row_batch, 0) >= blob_len,
            "null Struct parent must still charge physical 1.75 MiB child: {}",
            row_byte_size(&multi_row_batch, 0)
        );

        let pool_bytes = 24 * 1024 * 1024_u64;
        let input_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(multi_row_batch)]),
        ));
        let ordering: LexOrdering = [PhysicalSortExpr {
            expr: Arc::new(Column::new("key", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        }]
        .into();
        let source = Arc::new(OneShotExec::new(input_stream));
        let props = source.properties().clone();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ByteBoundedSortExec::new(
            ordering,
            source,
            props,
            3 * 1024 * 1024,
            pool_bytes as usize,
        ));

        let opts = LanceExecutionOptions {
            mem_pool_size: Some(pool_bytes),
            use_spilling: true,
            ..Default::default()
        };
        let ctx = new_task_context(&opts).unwrap();
        let pool = Arc::clone(ctx.memory_pool());
        let out: Vec<RecordBatch> = plan.execute(0, ctx).unwrap().try_collect().await.unwrap();

        assert_eq!(
            out.len(),
            4,
            "4 × 1.75 MiB null-parent rows under 3 MiB target must emit 4 single-row slices"
        );
        let mut got_keys = Vec::new();
        for b in &out {
            assert_eq!(b.num_rows(), 1);
            assert!(b.column(1).is_null(0));
            got_keys.push(
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0),
            );
        }
        assert_eq!(got_keys, vec![0, 1, 2, 3]);
        let peak = PeakRecordingPool::from_pool(pool.as_ref())
            .unwrap()
            .peak_reserved();
        assert!(
            peak <= pool_bytes as usize,
            "null-parent Struct{{Binary}} peak reservation {peak} exceeded pool {pool_bytes}"
        );
    }

    #[test]
    fn test_rewrite_constrained_sorts_skips_tiny_pools_below_minimum() {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::UInt64, false)]));
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::empty(),
        ));
        let capped = Arc::new(HardCapBatchSizeExec::new(
            Arc::new(OneShotExec::new(stream)),
            64 * 1024,
        ));
        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new("k", 0)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let sort: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new([sort_expr].into(), capped));

        let tiny = rewrite_constrained_sorts(Arc::clone(&sort), 512 * 1024).unwrap();
        assert_eq!(tiny.name(), "SortExec");

        let min =
            rewrite_constrained_sorts(sort, MIN_CONSTRAINED_SORT_POOL_BYTES as usize).unwrap();
        assert_eq!(min.name(), "ByteBoundedSortExec");
    }
}
