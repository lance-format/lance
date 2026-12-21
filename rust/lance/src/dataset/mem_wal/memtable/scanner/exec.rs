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

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{Fields, Schema};
use datafusion::common::ScalarValue;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use lance_arrow::RecordBatchExt;

mod brute_force_vector;
mod dedup_scan;
mod fts;
mod scalar_index;
mod scan;
mod vector;

use crate::dataset::blob::prepared_blob_batch_to_descriptors;
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;

pub use brute_force_vector::MemTableBruteForceVectorExec;
pub use dedup_scan::MemTableDedupScanExec;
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

pub(super) fn newest_pk_positions(
    batch_store: &BatchStore,
    pk_columns: &[String],
    readable_count: usize,
    max_readable_row: u64,
) -> DataFusionResult<HashSet<u64>> {
    let mut newest: HashMap<Vec<ScalarValue>, u64> = HashMap::new();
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
            let key = pk_key(&stored_batch.data, &pk_indices, row)?;
            newest.insert(key, pos);
        }
        current_row += n as u64;
    }
    Ok(newest.into_values().collect())
}

fn pk_key(
    batch: &RecordBatch,
    pk_indices: &[usize],
    row: usize,
) -> DataFusionResult<Vec<ScalarValue>> {
    pk_indices
        .iter()
        .map(|&col_idx| ScalarValue::try_from_array(batch.column(col_idx).as_ref(), row))
        .collect()
}

#[cfg(test)]
pub(super) mod test_support {
    use std::fmt::{Display, Formatter};
    use std::hash::{Hash, Hasher};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{BooleanArray, RecordBatch};
    use arrow_schema::{DataType, Schema};
    use datafusion::error::{DataFusionError, Result as DFResult};
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_plan::ColumnarValue;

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
