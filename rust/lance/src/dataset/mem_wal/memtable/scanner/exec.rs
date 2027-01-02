// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! DataFusion ExecutionPlan implementations for MemWAL read path.
//!
//! This module contains execution nodes for:
//! - `MemTableScanExec` - Full table scan with MVCC visibility
//! - `ScalarMemIndexExec` - Filters answered from the memtable's indexes
//! - `VectorIndexExec` - HNSW vector search
//! - `MemTableBruteForceVectorExec` - KNN over the active memtable without an HNSW
//! - `FtsIndexExec` - Full-text search

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Fields, Schema};
use datafusion::common::ScalarValue;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::memory_pool::MemoryReservation;
use lance_arrow::RecordBatchExt;

mod brute_force_vector;
mod dedup_scan;
mod fts;
mod fts_memory;
mod scalar_index;
mod scan;
mod vector;

use crate::dataset::blob::prepared_blob_batch_to_descriptors;
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;

pub use brute_force_vector::MemTableBruteForceVectorExec;
pub use dedup_scan::MemTableDedupScanExec;
pub use fts::TransientFtsIndexSpec;
pub use fts::{FtsIndexExec, SCORE_COLUMN};
pub use scalar_index::ScalarMemIndexExec;
#[cfg(test)]
pub use scalar_index::{FALLBACK_READS_METRIC, NEWEST_CHECKS_METRIC};
pub use scan::{MemTableScanExec, ROW_ADDRESS_COLUMN};
pub use vector::VectorIndexExec;

pub(super) fn scan_record_batch(batch: &RecordBatch) -> DataFusionResult<RecordBatch> {
    prepared_blob_batch_to_descriptors(batch)
        .map_err(|error| DataFusionError::External(Box::new(error)))
}

/// Take `indices` out of `source_columns` and trim each to the shape
/// `output_schema` promises for that column name.
///
/// A projected struct leaf (`meta.a`) is served by taking the whole `meta`
/// column — the memtable stores columns whole — and narrowing it here.
/// `project_by_schema` recurses through structs, lists and maps and preserves
/// null buffers. Columns whose type already matches are passed through
/// untouched, so a projection with no nested paths costs nothing.
pub(super) fn take_projected_columns(
    source_columns: &[ArrayRef],
    source_fields: &Fields,
    indices: &[usize],
    output_schema: &Schema,
    num_rows: usize,
) -> DataFusionResult<Vec<ArrayRef>> {
    let mut out = Vec::with_capacity(indices.len());
    for &i in indices {
        let field = &source_fields[i];
        let column = source_columns[i].clone();
        let Ok(target) = output_schema.field_with_name(field.name()) else {
            out.push(column);
            continue;
        };
        if target.data_type() == field.data_type() {
            out.push(column);
            continue;
        }
        let src = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(vec![field.clone()])),
            vec![column],
            &RecordBatchOptions::new().with_row_count(Some(num_rows)),
        )
        .map_err(DataFusionError::from)?;
        let narrowed = src
            .project_by_schema(&Schema::new(vec![Arc::new(target.clone())]))
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        out.push(narrowed.column(0).clone());
    }
    Ok(out)
}

/// Checked conservative heap size of a hashbrown SwissTable `HashMap<K, V>`
/// holding `entries` elements, using the same 7/8 load-factor and power-of-two
/// bucket formula as [`BatchStore::hashbrown_set_bytes`]. Returns `None` on
/// byte-count overflow.
#[inline]
pub fn checked_hashbrown_map_bytes<K, V>(entries: usize) -> Option<usize> {
    if entries == 0 {
        return Some(0);
    }
    let min_buckets = entries.checked_mul(8)?.div_ceil(7).checked_add(1)?.max(4);
    let buckets = min_buckets.checked_next_power_of_two()?;
    let slot_bytes = std::mem::size_of::<(K, V)>().checked_add(1)?;
    buckets.checked_mul(slot_bytes)?.checked_add(16)
}

/// Conservative heap size of a hashbrown SwissTable `HashMap<K, V>` holding
/// `entries` elements, using the same 7/8 load-factor and power-of-two bucket
/// formula as [`BatchStore::hashbrown_set_bytes`].
#[inline]
pub fn hashbrown_map_bytes<K, V>(entries: usize) -> usize {
    checked_hashbrown_map_bytes::<K, V>(entries).unwrap_or(usize::MAX)
}

/// Heap bytes allocated by `ScalarValue::try_from_array(array, row)` beyond
/// `size_of::<ScalarValue>()` (primarily variable-width string/binary copies).
pub(super) fn scalar_var_heap_bytes_at(array: &dyn Array, row: usize) -> usize {
    if row >= array.len() || array.is_null(row) {
        return 0;
    }
    match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().value(row).len(),
        DataType::LargeUtf8 => array.as_string::<i64>().value(row).len(),
        DataType::Utf8View => array.as_string_view().value(row).len(),
        DataType::Binary => array.as_binary::<i32>().value(row).len(),
        DataType::LargeBinary => array.as_binary::<i64>().value(row).len(),
        DataType::BinaryView => array.as_binary_view().value(row).len(),
        DataType::FixedSizeBinary(w) => (*w).max(0) as usize,
        DataType::Dictionary(_, _) => array
            .get_array_memory_size()
            .div_ceil(array.len().max(1))
            .saturating_add(std::mem::size_of::<ScalarValue>()),
        _ => 0,
    }
}

pub(super) fn newest_pk_positions_with_memory(
    batch_store: &BatchStore,
    pk_columns: &[String],
    readable_count: usize,
    max_readable_row: u64,
    reservation: Option<&MemoryReservation>,
) -> DataFusionResult<HashSet<u64>> {
    let mut newest: HashMap<Vec<ScalarValue>, u64> = HashMap::new();
    let mut key_bytes = 0usize;
    let mut table_bytes = 0usize;
    let mut current_row: u64 = 0;

    for (batch_position, stored_batch) in batch_store.iter().enumerate() {
        let n = stored_batch.num_rows;
        if n == 0 {
            continue;
        }
        if batch_position >= readable_count {
            current_row += n as u64;
            continue;
        }
        let pk_indices = resolve_pk_indices(&stored_batch.data, pk_columns)?;
        for row in 0..n {
            let pos = current_row + row as u64;
            if pos > max_readable_row {
                break;
            }
            if reservation.is_none() {
                let key = pk_key(&stored_batch.data, &pk_indices, row)?;
                newest.insert(key, pos);
                continue;
            }

            let row_key_est = pk_indices
                .len()
                .saturating_mul(std::mem::size_of::<ScalarValue>())
                .saturating_add(pk_indices.iter().fold(0usize, |acc, &col_idx| {
                    acc.saturating_add(scalar_var_heap_bytes_at(
                        stored_batch.data.column(col_idx).as_ref(),
                        row,
                    ))
                }));
            vector::try_grow_bytes(reservation, row_key_est)?;
            let key = pk_key(&stored_batch.data, &pk_indices, row)?;
            if let Some(existing) = newest.get_mut(&key) {
                *existing = pos;
                drop(key);
                vector::shrink_reservation_to(reservation, key_bytes.saturating_add(table_bytes));
                continue;
            }

            let actual_key_bytes = key
                .capacity()
                .saturating_mul(std::mem::size_of::<ScalarValue>())
                .saturating_add(key.iter().fold(0usize, |acc, value| {
                    acc.saturating_add(
                        value
                            .size()
                            .saturating_sub(std::mem::size_of::<ScalarValue>()),
                    )
                }));
            key_bytes = key_bytes.saturating_add(actual_key_bytes);
            vector::try_resize_bytes(reservation, key_bytes.saturating_add(table_bytes))?;

            if newest.len() == newest.capacity() {
                let next_table_bytes =
                    hashbrown_map_bytes::<Vec<ScalarValue>, u64>(newest.len().saturating_add(1));
                // Charge old and new SwissTables simultaneously across rehash.
                vector::try_grow_bytes(reservation, next_table_bytes)?;
                newest.reserve(1);
                table_bytes = next_table_bytes;
                vector::shrink_reservation_to(reservation, key_bytes.saturating_add(table_bytes));
            }
            newest.insert(key, pos);
        }
        current_row += n as u64;
    }

    let out_entries = newest.len();
    let out_set_bytes = BatchStore::hashbrown_set_bytes(out_entries);
    // Charge output HashSet while `newest` is still live.
    vector::try_grow_bytes(reservation, out_set_bytes)?;
    let mut out = HashSet::with_capacity(out_entries);
    for pos in newest.into_values() {
        out.insert(pos);
    }
    vector::shrink_reservation_to(reservation, BatchStore::hashbrown_set_bytes(out.len()));
    Ok(out)
}

fn pk_key(
    batch: &RecordBatch,
    pk_indices: &[usize],
    row: usize,
) -> DataFusionResult<Vec<ScalarValue>> {
    let mut key = Vec::with_capacity(pk_indices.len());
    for &col_idx in pk_indices {
        key.push(ScalarValue::try_from_array(
            batch.column(col_idx).as_ref(),
            row,
        )?);
    }
    Ok(key)
}

#[cfg(test)]
pub(super) mod test_support {
    use std::fmt::{Display, Formatter};
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    use arrow_array::{BooleanArray, RecordBatch};
    use arrow_schema::{DataType, Schema};
    use datafusion::error::{DataFusionError, Result as DFResult};
    use datafusion::execution::TaskContext;
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation,
    };
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_plan::ColumnarValue;

    /// Build a DataFusion `TaskContext` backed by `pool`.
    pub(super) fn task_ctx_with_pool(pool: Arc<dyn MemoryPool>) -> Arc<TaskContext> {
        let runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .build()
                .unwrap(),
        );
        Arc::new(TaskContext::default().with_runtime(runtime))
    }

    /// Typed external budget error used to prove `DataFusionError::External`
    /// downcast identity is preserved end-to-end.
    #[derive(Debug)]
    pub(super) struct TestCustomBudgetError(pub(super) &'static str);

    impl Display for TestCustomBudgetError {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "test custom budget exceeded: {}", self.0)
        }
    }

    impl std::error::Error for TestCustomBudgetError {}

    /// Finite `MemoryPool` that returns `DataFusionError::External(TestCustomBudgetError)`
    /// on budget exhaustion, mirroring Sophon's `ReadBudgetError` pool.
    #[derive(Debug)]
    pub(super) struct TestCustomBudgetPool {
        limit: usize,
        reserved: AtomicUsize,
    }

    impl TestCustomBudgetPool {
        pub(super) fn new(limit: usize) -> Self {
            Self {
                limit,
                reserved: AtomicUsize::new(0),
            }
        }
    }

    impl Display for TestCustomBudgetPool {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "TestCustomBudgetPool(limit={})", self.limit)
        }
    }

    impl MemoryPool for TestCustomBudgetPool {
        fn name(&self) -> &str {
            "TestCustomBudgetPool"
        }

        fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
            self.reserved.fetch_add(additional, Ordering::SeqCst);
        }

        fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
            self.reserved.fetch_sub(shrink, Ordering::SeqCst);
        }

        fn try_grow(&self, _reservation: &MemoryReservation, additional: usize) -> DFResult<()> {
            let mut cur = self.reserved.load(Ordering::SeqCst);
            loop {
                let next = cur.saturating_add(additional);
                if next > self.limit {
                    return Err(DataFusionError::External(Box::new(TestCustomBudgetError(
                        "vector read budget",
                    ))));
                }
                match self
                    .reserved
                    .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
                {
                    Ok(_) => return Ok(()),
                    Err(actual) => cur = actual,
                }
            }
        }

        fn reserved(&self) -> usize {
            self.reserved.load(Ordering::SeqCst)
        }

        fn memory_limit(&self) -> MemoryLimit {
            MemoryLimit::Finite(self.limit)
        }
    }

    /// Deterministic `MemoryPool` wrapper that pauses the worker thread right
    /// after its first non-zero `try_grow` succeeds, allowing tests to observe
    /// `reserved() > 0`, drop the owning stream while the worker is mid-flight,
    /// release the worker, and deterministically assert `reserved() == 0` once
    /// the reservation drops.
    #[derive(Debug)]
    pub(super) struct BlockingMemoryPool {
        inner: GreedyMemoryPool,
        armed: AtomicBool,
        state: Mutex<BlockingPoolState>,
        cvar: Condvar,
    }

    #[derive(Debug, Default)]
    struct BlockingPoolState {
        entered: bool,
        released: bool,
        drained: bool,
    }

    impl BlockingMemoryPool {
        pub(super) fn new(limit: usize) -> Self {
            Self {
                inner: GreedyMemoryPool::new(limit),
                armed: AtomicBool::new(true),
                state: Mutex::new(BlockingPoolState::default()),
                cvar: Condvar::new(),
            }
        }

        /// Block until the worker thread has succeeded in its first non-zero
        /// `try_grow` and is currently paused inside the pool.
        pub(super) fn wait_until_entered(&self) {
            let mut guard = self.state.lock().unwrap();
            while !guard.entered {
                guard = self.cvar.wait(guard).unwrap();
            }
        }

        /// Unblock the paused worker thread.
        pub(super) fn release_worker(&self) {
            let mut guard = self.state.lock().unwrap();
            guard.released = true;
            self.cvar.notify_all();
        }

        /// Block until the worker's reservations have drained back to 0.
        pub(super) fn wait_until_drained(&self) {
            let mut guard = self.state.lock().unwrap();
            while !guard.drained && self.inner.reserved() > 0 {
                guard = self.cvar.wait(guard).unwrap();
            }
        }
    }

    impl Display for BlockingMemoryPool {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "BlockingMemoryPool({})", self.inner)
        }
    }

    impl MemoryPool for BlockingMemoryPool {
        fn name(&self) -> &str {
            "BlockingMemoryPool"
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
            if self.inner.reserved() == 0 {
                let mut guard = self.state.lock().unwrap();
                if guard.entered {
                    guard.drained = true;
                    self.cvar.notify_all();
                }
            }
        }

        fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DFResult<()> {
            self.inner.try_grow(reservation, additional)?;
            if additional > 0 && self.armed.swap(false, Ordering::SeqCst) {
                let mut guard = self.state.lock().unwrap();
                guard.entered = true;
                self.cvar.notify_all();
                while !guard.released {
                    guard = self.cvar.wait(guard).unwrap();
                }
            }
            Ok(())
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    /// Test predicate that counts evaluations and can fail on a chosen call
    /// (1-based). It lets tests observe when a scan evaluates a batch.
    #[derive(Debug)]
    pub(super) struct CountingPredicate {
        evaluations: Arc<AtomicUsize>,
        result: bool,
        fail_on: Option<usize>,
    }

    impl CountingPredicate {
        pub(super) fn instrumented(
            result: bool,
            fail_on: Option<usize>,
        ) -> (Arc<dyn PhysicalExpr>, Arc<AtomicUsize>) {
            let evaluations = Arc::new(AtomicUsize::new(0));
            let expr = Arc::new(Self {
                evaluations: evaluations.clone(),
                result,
                fail_on,
            });
            (expr, evaluations)
        }
    }

    impl Display for CountingPredicate {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "counting_predicate")
        }
    }

    impl PartialEq for CountingPredicate {
        fn eq(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.evaluations, &other.evaluations)
        }
    }

    impl Eq for CountingPredicate {}

    impl Hash for CountingPredicate {
        fn hash<H: Hasher>(&self, state: &mut H) {
            Arc::as_ptr(&self.evaluations).hash(state);
        }
    }

    impl PhysicalExpr for CountingPredicate {
        fn data_type(&self, _: &Schema) -> DFResult<DataType> {
            Ok(DataType::Boolean)
        }

        fn nullable(&self, _: &Schema) -> DFResult<bool> {
            Ok(false)
        }

        fn evaluate(&self, batch: &RecordBatch) -> DFResult<ColumnarValue> {
            let call = self.evaluations.fetch_add(1, Ordering::SeqCst) + 1;
            if self.fail_on == Some(call) {
                return Err(DataFusionError::Execution(
                    "counting predicate failure".to_string(),
                ));
            }
            Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                self.result;
                batch.num_rows()
            ]))))
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![]
        }

        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn PhysicalExpr>>,
        ) -> DFResult<Arc<dyn PhysicalExpr>> {
            Ok(self)
        }

        fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "counting_predicate")
        }
    }
}
