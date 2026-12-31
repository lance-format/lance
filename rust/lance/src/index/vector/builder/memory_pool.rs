// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `MemoryPool`-backed partition build helpers: pool-derived window/budget
//! limits, detached window input guards, and shared-buffer output compaction.

use arrow::array::ArrayData;
use arrow_array::{Array as _, RecordBatch};
use datafusion::execution::memory_pool::{MemoryLimit, MemoryPool};
use lance_arrow::memory::MemoryAccumulator;
use lance_core::Result;
use lance_index::vector::v3::shuffler::memory::{
    MemoryPoolLease, finite_pool_limit_u64, min_some_u64,
};

use super::{FreshPartitionBuildLimits, fresh_partition_build_limits_for_limit};

/// Owns a window's input `MemoryPoolLease` independently of `AdmissionPermit`
/// and `OrderedPartitionResults`, together with the physical Arrow buffer
/// allocations already charged by that lease.
///
/// Each partition build task spawned from the window holds an `Arc` clone of
/// this guard (moved into `spawn_cpu` so cancelling the outer future never
/// frees the reservation early). Under constrained memory, shared outputs are
/// compacted and the guard drops as soon as every partition in the window
/// finishes building. Under ample memory, `BuiltPartition` retains the guard
/// and charges only newly allocated output buffers not already covered by
/// [`WindowInputGuard::covered_memory`], avoiding double-counting shared
/// backing allocations while keeping 100% of window bytes charged until the
/// last referencing partition is written and dropped.
pub(super) struct WindowInputGuard {
    _input_lease: MemoryPoolLease,
    covered_memory: MemoryAccumulator,
}

impl WindowInputGuard {
    pub(super) fn new<'a>(
        input_lease: MemoryPoolLease,
        batches: impl IntoIterator<Item = &'a RecordBatch>,
    ) -> Self {
        let mut covered_memory = MemoryAccumulator::default();
        for batch in batches {
            covered_memory.record_batch(batch);
        }
        Self {
            _input_lease: input_lease,
            covered_memory,
        }
    }

    pub(super) fn covered_memory(&self) -> &MemoryAccumulator {
        &self.covered_memory
    }
}

/// Compute the total deduplicated backing capacity (in bytes) of Arrow buffers
/// across `batches` that are NOT already covered by `covered` (e.g. a retained
/// [`WindowInputGuard`]), reusing [`lance_arrow::memory::MemoryAccumulator`] so
/// owned slices, custom allocations, and retained all-valid null bitmaps are
/// accounted consistently without overcounting slices or masking adjacent
/// allocations.
pub(super) fn unique_owned_memory_bytes<'a>(
    batches: impl IntoIterator<Item = &'a RecordBatch>,
    covered: Option<&MemoryAccumulator>,
) -> usize {
    match covered {
        Some(covered) => covered.additional_bytes_for_batches(batches),
        None => {
            let mut acc = MemoryAccumulator::default();
            for batch in batches {
                acc.record_batch(batch);
            }
            acc.total()
        }
    }
}

/// Decide whether built partition outputs should eagerly deep-copy shared/sliced
/// Arrow columns to detach their originating decoded window buffer before
/// dropping [`WindowInputGuard`].
///
/// Under tight cgroup limits or constrained finite pools (`< 2 GiB` or
/// `< 4 * decoded_budget_bytes`), eager compaction lets the shared window
/// allocation be reclaimed as soon as all partitions in that window finish
/// building. On ample-memory pools, skipping compaction avoids deep-copying
/// gigabytes of zero-copy window slices while retaining `Arc<WindowInputGuard>`
/// on each `BuiltPartition` so 100% of the window's bytes stay charged to the
/// `MemoryPool` until the last referencing partition is written and dropped.
pub(super) fn should_compact_shared_outputs(
    pool: &dyn MemoryPool,
    memory_limit: Option<u64>,
    decoded_budget_bytes: usize,
) -> bool {
    if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
        return true;
    }
    match pool.memory_limit() {
        MemoryLimit::Finite(limit) => {
            lance_core::memory::constrained_cgroup_limit_bytes(Some(limit as u64)).is_some()
                || limit < decoded_budget_bytes.saturating_mul(4)
        }
        MemoryLimit::Infinite | MemoryLimit::Unknown => false,
    }
}

/// Derive fresh partition build limits bounded by both cgroup/host memory and
/// the active DataFusion `MemoryPool`.
pub(super) fn fresh_partition_build_limits_for_pool(
    pool: &dyn MemoryPool,
    memory_limit: Option<u64>,
    is_hnsw: bool,
    cpus: usize,
) -> FreshPartitionBuildLimits {
    let effective_limit = min_some_u64(memory_limit, finite_pool_limit_u64(pool));
    let mut limits = fresh_partition_build_limits_for_limit(effective_limit, is_hnsw, cpus);
    if let MemoryLimit::Finite(pool_limit) = pool.memory_limit() {
        let pool_limit = pool_limit.max(1);
        limits.decoded_budget_bytes = limits.decoded_budget_bytes.min(pool_limit).max(1);
        limits.window_bytes = limits
            .window_bytes
            .min((pool_limit / 2).max(1))
            .min(limits.decoded_budget_bytes)
            .max(1);
    }
    limits
}

fn buffer_retains_excess_capacity(buf: &arrow_buffer::Buffer) -> bool {
    // Arrow's `MutableBuffer` rounds allocations up to 64-byte SIMD alignment
    // (minimum 64 bytes for non-empty buffers). Only capacities beyond that
    // alignment slack indicate a retained parent or oversized allocation.
    let aligned_len = if buf.is_empty() {
        0
    } else {
        buf.len().next_multiple_of(64).max(64)
    };
    buf.capacity() > aligned_len
}

fn array_data_retains_oversized_or_sliced_buffer(data: &ArrayData) -> bool {
    use arrow_schema::DataType;

    if data.offset() > 0 {
        return true;
    }
    if data.buffers().iter().any(buffer_retains_excess_capacity) {
        return true;
    }
    if let Some(nulls) = data.nulls() {
        let buf = nulls.buffer();
        if nulls.offset() > 0
            || buffer_retains_excess_capacity(buf)
            || buf.len() > data.len().div_ceil(8)
        {
            return true;
        }
    }
    if let Some(width) = data.data_type().primitive_width() {
        if data
            .buffers()
            .first()
            .is_some_and(|buf| buf.len() > data.len().saturating_mul(width))
        {
            return true;
        }
    } else {
        match data.data_type() {
            DataType::Boolean => {
                if data
                    .buffers()
                    .first()
                    .is_some_and(|buf| buf.len() > data.len().div_ceil(8))
                {
                    return true;
                }
            }
            DataType::FixedSizeBinary(w) => {
                let width = usize::try_from(*w).unwrap_or(0);
                if data
                    .buffers()
                    .first()
                    .is_some_and(|buf| buf.len() > data.len().saturating_mul(width))
                {
                    return true;
                }
            }
            DataType::FixedSizeList(_, size) => {
                let expected_child_len = data
                    .len()
                    .saturating_mul(usize::try_from(*size).unwrap_or(0));
                if data
                    .child_data()
                    .first()
                    .is_some_and(|child| child.len() > expected_child_len)
                {
                    return true;
                }
            }
            DataType::Binary | DataType::Utf8 => {
                let expected_offsets = data.len().saturating_add(1).saturating_mul(4);
                if data
                    .buffers()
                    .first()
                    .is_some_and(|buf| buf.len() > expected_offsets)
                {
                    return true;
                }
            }
            DataType::LargeBinary | DataType::LargeUtf8 => {
                let expected_offsets = data.len().saturating_add(1).saturating_mul(8);
                if data
                    .buffers()
                    .first()
                    .is_some_and(|buf| buf.len() > expected_offsets)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    data.child_data()
        .iter()
        .any(array_data_retains_oversized_or_sliced_buffer)
}

/// Returns `true` if any column (recursively including validity bitmaps and
/// child `FixedSizeList` / `List` buffers) has a non-zero offset or retains a
/// larger backing allocation (`buf.capacity() > buf.len()` or parent buffer
/// length exceeding the slice's `len()`).
#[cfg(test)]
pub(super) fn batch_retains_shared_or_oversized_buffer(batch: &RecordBatch) -> bool {
    batch
        .columns()
        .iter()
        .any(|col| array_data_retains_oversized_or_sliced_buffer(&col.to_data()))
}

/// Compact only the columns of a built partition storage batch whose Arrow
/// buffers retain excess backing capacity, non-zero slice offsets, or a larger
/// shared parent allocation (`force_compact` compacts all columns).
///
/// Column-granular compaction avoids deep-copying freshly allocated quantized
/// code columns (e.g. packed RQ/PQ/SQ codes) when only a thin column such as
/// `ROW_ID` is sliced from a shared decoded window buffer.
pub(super) fn compact_shared_output_batch(
    batch: RecordBatch,
    force_compact: bool,
) -> Result<RecordBatch> {
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    if force_compact {
        return Ok(lance_arrow::deepcopy::deep_copy_batch_sliced(&batch)?);
    }
    let mut needs_copy: Option<Vec<bool>> = None;
    for (idx, col) in batch.columns().iter().enumerate() {
        if array_data_retains_oversized_or_sliced_buffer(&col.to_data()) {
            let flags = needs_copy.get_or_insert_with(|| vec![false; batch.num_columns()]);
            flags[idx] = true;
        }
    }
    let Some(flags) = needs_copy else {
        return Ok(batch);
    };
    let columns = batch
        .columns()
        .iter()
        .zip(flags)
        .map(|(col, copy)| {
            if copy {
                lance_arrow::deepcopy::deep_copy_array_sliced(col.as_ref())
            } else {
                std::sync::Arc::clone(col)
            }
        })
        .collect();
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

#[cfg(test)]
pub use lance_index::vector::v3::shuffler::memory::NoGrowMemoryPool;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{FixedSizeListArray, Float32Array, UInt64Array};
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn test_compact_shared_output_batch_detaches_offset0_and_nonzero_slices() {
        let rows = 100usize;
        let dim = 16usize;
        let ids = UInt64Array::from_iter_values(0..rows as u64);
        let values = Float32Array::from_iter_values((0..(rows * dim)).map(|v| v as f32));
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let vecs = FixedSizeListArray::try_new(
            item_field.clone(),
            dim as i32,
            Arc::new(values),
            Some(NullBuffer::from(
                (0..rows).map(|i| i % 7 != 0).collect::<Vec<_>>(),
            )),
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new("vec", DataType::FixedSizeList(item_field, dim as i32), true),
        ]));
        let parent =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(vecs)]).unwrap();
        let parent_bytes = parent.get_array_memory_size();
        assert!(!batch_retains_shared_or_oversized_buffer(&parent));

        for start in [0usize, 25, 50, 75] {
            let slice = parent.slice(start, 25);
            assert!(
                batch_retains_shared_or_oversized_buffer(&slice),
                "slice starting at {start} must be detected as retaining parent buffer"
            );
            let compacted = compact_shared_output_batch(slice, false).unwrap();
            assert!(
                !batch_retains_shared_or_oversized_buffer(&compacted),
                "compacted slice starting at {start} must be standalone"
            );
            assert!(
                compacted.get_array_memory_size() < parent_bytes / 2,
                "compacted slice ({}) should be much smaller than parent ({parent_bytes})",
                compacted.get_array_memory_size()
            );
        }

        // Mixed batch: sliced `row_id` + already-standalone `vec` column must
        // compact only `row_id` without copying the standalone `vec` buffer.
        let sliced_ids = parent.column(0).slice(25, 25);
        let standalone_vec = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(vec![1.0f32; 25 * dim])),
            None,
        ));
        let orig_vec_ptr = standalone_vec.values().to_data().buffers()[0].as_ptr();
        let mixed = RecordBatch::try_new(schema, vec![sliced_ids, standalone_vec]).unwrap();
        let compacted = compact_shared_output_batch(mixed, false).unwrap();
        assert!(!batch_retains_shared_or_oversized_buffer(&compacted));
        assert_eq!(
            compacted.column(1).to_data().child_data()[0].buffers()[0].as_ptr(),
            orig_vec_ptr,
            "standalone column must not be deep-copied when only another column is sliced"
        );
    }

    #[test]
    fn test_fresh_partition_build_limits_for_pool_clamps_to_finite_pool() {
        let pool = NoGrowMemoryPool::new(16 * 1024 * 1024);
        let limits = fresh_partition_build_limits_for_pool(pool.as_ref(), None, false, 8);
        assert!(limits.decoded_budget_bytes <= 16 * 1024 * 1024);
        assert!(limits.window_bytes <= 8 * 1024 * 1024);
        assert!(limits.window_bytes <= limits.decoded_budget_bytes);
        assert!(should_compact_shared_outputs(
            pool.as_ref(),
            None,
            limits.decoded_budget_bytes,
        ));
    }

    #[test]
    fn test_should_compact_shared_outputs_skips_ample_pools() {
        let ample_pool = NoGrowMemoryPool::new(16 * 1024 * 1024 * 1024);
        assert!(!should_compact_shared_outputs(
            ample_pool.as_ref(),
            None,
            512 * 1024 * 1024,
        ));
        // Tight cgroup forces compaction even with a larger pool.
        assert!(should_compact_shared_outputs(
            ample_pool.as_ref(),
            Some(512 * 1024 * 1024),
            512 * 1024 * 1024,
        ));
        // Constrained finite pool (< 2 GiB) forces compaction.
        let tight_pool = NoGrowMemoryPool::new(1024 * 1024 * 1024);
        assert!(should_compact_shared_outputs(
            tight_pool.as_ref(),
            None,
            64 * 1024 * 1024,
        ));
    }

    #[test]
    fn test_window_input_guard_prevents_double_charging_shared_flat_and_mixed_outputs() {
        use lance_index::vector::v3::shuffler::memory::MemoryPoolBroker;

        let rows = 800usize;
        let dim = 64usize;
        let ids = UInt64Array::from_iter_values(0..rows as u64);
        let values = Float32Array::from_iter_values((0..(rows * dim)).map(|v| v as f32));
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let vecs =
            FixedSizeListArray::try_new(item_field.clone(), dim as i32, Arc::new(values), None)
                .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("_rowid", DataType::UInt64, false),
            Field::new("vec", DataType::FixedSizeList(item_field, dim as i32), true),
        ]));
        let parent =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(vecs)]).unwrap();
        let parent_bytes = unique_owned_memory_bytes([&parent], None);
        assert!(parent_bytes >= rows * dim * 4);

        let pool = NoGrowMemoryPool::new(parent_bytes * 2);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(Arc::clone(&pool_dyn), "window_guard_dedup");
        let input_lease = broker.try_acquire(parent_bytes).unwrap();
        let guard = Arc::new(WindowInputGuard::new(input_lease, [&parent]));

        // 8 zero-copy Flat partition slices referencing the same window parent:
        // each slice must charge 0 additional bytes (not 8x parent_bytes).
        let mut output_leases = Vec::new();
        for p in 0..8 {
            let slice = parent.slice(p * 100, 100);
            let extra = unique_owned_memory_bytes([&slice], Some(guard.covered_memory()));
            assert_eq!(
                extra, 0,
                "slice {p} sharing parent window buffer must not double-charge"
            );
            output_leases.push((slice, Arc::clone(&guard), broker.empty_lease()));
        }
        assert_eq!(pool.reserved(), parent_bytes);
        assert_eq!(broker.unbacked_bytes(), 0);

        // Mixed output (sliced `_rowid` from window + freshly allocated code column):
        // must charge ONLY the newly allocated column once.
        let sliced_ids = parent.column(0).slice(0, 100);
        let fresh_codes = Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(vec![2.0f32; 100 * dim])),
            None,
        ));
        let expected_fresh_bytes = fresh_codes.to_data().child_data()[0].buffers()[0].capacity();
        let mixed = RecordBatch::try_new(schema, vec![sliced_ids, fresh_codes]).unwrap();
        let mixed_extra = unique_owned_memory_bytes([&mixed], Some(guard.covered_memory()));
        assert_eq!(mixed_extra, expected_fresh_bytes);

        drop(output_leases);
        drop(guard);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn test_sliced_batches_charge_one_backing_allocation_and_preserve_adjacent_outputs() {
        use arrow_array::{ArrayRef, Int32Array, UInt8Array};
        use arrow_buffer::{Buffer, ScalarBuffer};
        use lance_index::vector::v3::shuffler::memory::MemoryPoolBroker;

        // 1. Owned Arrow allocation sliced into disjoint parts must charge the
        // backing allocation once (not `offset + capacity`).
        let values: ArrayRef = Arc::new(UInt8Array::new(
            ScalarBuffer::new(Buffer::from_vec(vec![1u8; 8192]), 0, 8192),
            None,
        ));
        let parent = RecordBatch::try_from_iter([("value", values)]).unwrap();
        let cap = parent.column(0).to_data().buffers()[0].capacity();
        assert!(cap >= 8192);

        let first = parent.slice(0, 4000);
        let second = parent.slice(4000, 4192);
        assert_eq!(
            unique_owned_memory_bytes([&first, &second], None),
            unique_owned_memory_bytes([&parent], None),
        );
        assert_eq!(unique_owned_memory_bytes([&first, &second], None), cap);

        // Empty slice retaining the owned parent allocation still charges `cap`
        // when uncovered and `0` when covered by `WindowInputGuard`.
        let empty_slice = parent.slice(4000, 0);
        assert_eq!(unique_owned_memory_bytes([&empty_slice], None), cap);

        // 2. A WindowInputGuard built from sliced inputs must cover strictly
        // `[data_ptr, data_ptr + capacity)` so an immediately adjacent custom
        // allocation at `[base + 8192, base + 9216)` is charged its full 1024 B
        // instead of being masked as 0 B.
        let owner = Arc::new(Buffer::from_vec(vec![0u8; 16384]));
        let input_part = &owner[0..8192];
        let output_part = &owner[8192..9216];
        // SAFETY: Both slices lie within `owner`, which each `Buffer` keeps alive.
        let input_buf = unsafe {
            Buffer::from_custom_allocation(
                std::ptr::NonNull::from(input_part).cast(),
                input_part.len(),
                owner.clone(),
            )
        };
        // SAFETY: `output_part` lies within `owner`, kept alive by the `Arc` clone.
        let output_buf = unsafe {
            Buffer::from_custom_allocation(
                std::ptr::NonNull::from(output_part).cast(),
                output_part.len(),
                owner.clone(),
            )
        };
        let adj_input = RecordBatch::try_from_iter([(
            "value",
            Arc::new(UInt8Array::new(ScalarBuffer::new(input_buf, 0, 8192), None)) as ArrayRef,
        )])
        .unwrap();
        let adj_output = RecordBatch::try_from_iter([(
            "value",
            Arc::new(UInt8Array::new(
                ScalarBuffer::new(output_buf, 0, 1024),
                None,
            )) as ArrayRef,
        )])
        .unwrap();

        let s0 = adj_input.slice(0, 4000);
        let s1 = adj_input.slice(4000, 4000);
        let s2 = adj_input.slice(8000, 192);
        let pool = NoGrowMemoryPool::new(cap * 4);
        let pool_dyn: Arc<dyn MemoryPool> = pool.clone();
        let broker = MemoryPoolBroker::new(pool_dyn, "window_guard_sliced");
        let guard = WindowInputGuard::new(broker.try_acquire(8192).unwrap(), [&s0, &s1, &s2]);
        assert_eq!(guard.covered_memory().total(), 8192);
        assert_eq!(
            unique_owned_memory_bytes([&adj_output], Some(guard.covered_memory())),
            1024
        );
        drop(guard);
        assert_eq!(pool.reserved(), 0);

        // 3. Sliced arrays retaining an all-valid validity bitmap (which
        // `to_data()` discards) are still fully accounted via `MemoryAccumulator`.
        let nullable: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(1), Some(2)]));
        let all_valid_slice = nullable.slice(1, 2);
        let expected_bytes = all_valid_slice.get_buffer_memory_size();
        assert!(expected_bytes > all_valid_slice.to_data().get_buffer_memory_size());
        let bitmap_batch = RecordBatch::try_from_iter([("v", all_valid_slice)]).unwrap();
        assert_eq!(
            unique_owned_memory_bytes([&bitmap_batch], None),
            expected_bytes
        );
        let bitmap_guard =
            WindowInputGuard::new(broker.try_acquire(expected_bytes).unwrap(), [&bitmap_batch]);
        assert_eq!(
            unique_owned_memory_bytes(
                [&bitmap_batch.slice(0, 1)],
                Some(bitmap_guard.covered_memory())
            ),
            0
        );
        drop(bitmap_guard);
        assert_eq!(pool.reserved(), 0);
    }
}
