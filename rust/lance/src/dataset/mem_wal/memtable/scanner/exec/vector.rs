// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! VectorIndexExec - a vector search answered by a memtable index, with MVCC
//! visibility.

use std::collections::{HashMap, hash_map::Entry};
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use arrow_array::{Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::EquivalenceProperties;
use futures::stream::{self, StreamExt};
use lance_arrow::interleave_batches;
use lance_core::{Error, Result};

use super::super::builder::VectorQuery;
use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::index::{MemMatches, SearchContext};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::memtable::scanner::exec::{scan_record_batch, take_projected_columns};

/// Distance column name in output.
pub const DISTANCE_COLUMN: &str = "_distance";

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

    /// Last row position within `readable_count`, or None if nothing is
    /// readable.
    fn compute_max_readable_row(&self) -> Option<u64> {
        let mut max_readable_row_exclusive: u64 = 0;
        let mut current_row: u64 = 0;

        for (batch_position, stored_batch) in self.batch_store.iter().enumerate() {
            let batch_end = current_row + stored_batch.num_rows as u64;
            if batch_position < self.readable_count {
                max_readable_row_exclusive = batch_end;
            }
            current_row = batch_end;
        }

        if max_readable_row_exclusive > 0 {
            Some(max_readable_row_exclusive - 1)
        } else {
            None
        }
    }

    /// Search the index planning chose and return `(distance, position)` pairs.
    /// Planning chose an index that accepted this query, so none now, or a
    /// decline, is an error.
    fn query_index(&self) -> Result<Vec<(f32, u64)>> {
        let Some(max_readable_row) = self.compute_max_readable_row() else {
            return Ok(vec![]);
        };
        let query = self.query.mem_query()?;
        let column = &self.query.column;
        let index = self
            .indexes
            .index_answering(column, &query)
            .ok_or_else(|| {
                Error::internal(format!(
                    "no index on '{column}' answers the vector search planning routed to it"
                ))
            })?;
        let superseded = self.dedup_pk.then(|| self.indexes.superseded_log());
        let Some(MemMatches::Ranked(matches)) = index.search_with_superseded_opt(
            &query,
            &SearchContext::new(max_readable_row),
            superseded,
        )?
        else {
            return Err(Error::internal(format!(
                "the index on '{column}' accepted a vector search, then did not answer it"
            )));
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
        Ok(results)
    }

    /// Materialize rows from batch store preserving `results` ranked order,
    /// with `_distance` (and optional `_rowid`) appended.
    fn materialize_rows(&self, results: &[(f32, u64)]) -> DataFusionResult<Vec<RecordBatch>> {
        if results.is_empty() {
            return Ok(vec![]);
        }

        let visible_batches = self.batch_store.visible_batches(self.readable_count);
        if visible_batches.is_empty() {
            return Ok(vec![]);
        }

        let mut row_indices = Vec::with_capacity(results.len());
        let mut distances = Vec::with_capacity(results.len());
        let mut row_positions = Vec::with_capacity(results.len());
        let mut batch_indices = HashMap::new();
        let mut projected_batches = Vec::new();

        for &(distance, pos) in results {
            let batch_id = visible_batches.partition_point(|batch| {
                batch.row_offset.saturating_add(batch.num_rows as u64) <= pos
            });
            let Some(stored) = visible_batches.get(batch_id) else {
                continue;
            };
            let batch_end = stored.row_offset.saturating_add(stored.num_rows as u64);
            if pos < stored.row_offset || pos >= batch_end {
                continue;
            }

            let batch_index = match batch_indices.entry(batch_id) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let projected = match &self.projection {
                        Some(proj_indices) => stored.data.project(proj_indices)?,
                        None => stored.data.clone(),
                    };
                    let batch_index = projected_batches.len();
                    projected_batches.push(projected);
                    *entry.insert(batch_index)
                }
            };

            row_indices.push((batch_index, (pos - stored.row_offset) as usize));
            distances.push(distance);
            row_positions.push(pos);
        }

        let Some(first) = projected_batches.first() else {
            return Ok(vec![]);
        };

        let mut final_columns = if first.num_columns() == 0 {
            Vec::new()
        } else {
            let interleaved = interleave_batches(&projected_batches, &row_indices)?;
            let interleaved = scan_record_batch(&interleaved)?;
            if self.projection.is_some() {
                let projected_indices: Vec<usize> = (0..interleaved.num_columns()).collect();
                take_projected_columns(
                    interleaved.columns(),
                    interleaved.schema().fields(),
                    &projected_indices,
                    self.output_schema.as_ref(),
                    distances.len(),
                )?
            } else {
                interleaved.columns().to_vec()
            }
        };

        final_columns.push(Arc::new(Float32Array::from(distances)));

        if self.with_row_id {
            final_columns.push(Arc::new(UInt64Array::from(row_positions)));
        }

        let batch = RecordBatch::try_new(self.output_schema.clone(), final_columns)?;
        Ok(vec![batch])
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
        _context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        // Query the index (visibility filtering happens inside search)
        let results = self
            .query_index()
            .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;

        // Materialize the rows
        let batches = self.materialize_rows(&results)?;

        let stream = stream::iter(batches.into_iter().map(Ok)).boxed();

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            stream,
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
}
