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

use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{
    Array, BooleanArray, Float32Array, ListArray, RecordBatch, UInt32Array, UInt64Array,
    cast::AsArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExprRef};
use futures::stream::{self, StreamExt, TryStreamExt};
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_linalg::distance::DistanceType;

use super::super::builder::VectorQuery;
use super::newest_pk_positions;
use super::vector::DISTANCE_COLUMN;

use crate::dataset::mem_wal::hnsw::is_fsl_row_eligible;
use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::index::{SearchContext, evaluate_index_filter};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::memtable::scanner::exec::{scan_record_batch, take_projected_columns};
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;
use crate::dataset::mem_wal::scanner::{
    VectorColumnShape, collect_eligible_multivector_indices, eligible_fsl_mask,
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

    /// Evaluate the prefilter predicate against a memtable batch, returning a
    /// keep-mask (`true` = retain). `Ok(None)` when no filter is configured.
    fn filter_mask(&self, batch: &RecordBatch) -> Result<Option<BooleanArray>> {
        let Some(ref predicate) = self.filter else {
            return Ok(None);
        };
        let values = predicate
            .evaluate(batch)
            .and_then(|v| v.into_array(batch.num_rows()))
            .map_err(|e| {
                Error::invalid_input(format!("vector prefilter evaluation failed: {}", e))
            })?;
        let mask = values
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| {
                Error::invalid_input(
                    "vector prefilter predicate did not evaluate to boolean".to_string(),
                )
            })?
            .clone();
        Ok(Some(mask))
    }

    /// Last row position within `readable_count`, or `None` if nothing is
    /// readable. Identical to `VectorIndexExec`'s helper so both arms cut at
    /// the same bound.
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
    fn index_candidates(&self, max_readable_row: u64) -> (Option<Vec<u64>>, bool) {
        let (Some(indexes), Some(index_filter)) = (&self.indexes, &self.index_filter) else {
            return (None, false);
        };
        let ctx = SearchContext::new(max_readable_row);
        match evaluate_index_filter(&index_filter.expr, indexes, &ctx) {
            Ok(result) => {
                let settled = result.is_exact() && index_filter.covers_filter;
                if result.at_most.len() == max_readable_row + 1 {
                    (None, settled)
                } else {
                    (Some(result.at_most.into()), settled)
                }
            }
            // A failed search falls back to filtering every row, never "no rows".
            Err(error) => {
                log::warn!(
                    "a memtable index failed to search {}; filtering every row instead: {error}",
                    index_filter.expr
                );
                (None, false)
            }
        }
    }

    /// How to keep only each key's newest visible version, given `passed`
    /// prefiltered rows: skip with no rewrites, seek when few, else hash every key.
    fn newest_rule(&self, max_readable_row: u64, passed: u64) -> Result<Newest> {
        let Some(pk_columns) = &self.pk_columns else {
            return Ok(Newest::Any);
        };
        if let Some(indexes) = &self.indexes
            && indexes.has_pk_index()
        {
            // Read at execution: the flag is set before a rewrite is visible
            // and never cleared.
            if !indexes.pk_has_overrides() {
                return Ok(Newest::Any);
            }
            if passed <= (max_readable_row + 1) / NEWEST_SEEK_SHARE {
                return Ok(Newest::Seek);
            }
        }
        newest_pk_positions(
            &self.batch_store,
            pk_columns,
            self.readable_count,
            max_readable_row,
        )
        .map(Newest::Among)
        .map_err(|e| Error::invalid_input(e.to_string()))
    }

    /// Visible rows passing the prefilter, per batch: `(first row position,
    /// batch, kept row offsets)`. Rows are tracked by offset, never copied.
    fn prefiltered_rows(&self, max_readable_row: u64) -> Result<Vec<(u64, RecordBatch, Vec<u32>)>> {
        let (index_candidates, settled) = self.index_candidates(max_readable_row);
        let mut current_row: u64 = 0;
        let mut next_candidate = 0usize;
        let mut passed = Vec::new();
        for (batch_position, stored_batch) in self.batch_store.iter().enumerate() {
            let n = stored_batch.num_rows;
            let start = current_row;
            current_row += n as u64;
            if n == 0 || batch_position >= self.readable_count || start > max_readable_row {
                continue;
            }
            let end = current_row.min(max_readable_row + 1);

            let mut rows: Vec<u32> = match &index_candidates {
                Some(positions) => {
                    let first = next_candidate;
                    while next_candidate < positions.len() && positions[next_candidate] < end {
                        next_candidate += 1;
                    }
                    positions[first..next_candidate]
                        .iter()
                        .map(|&pos| (pos - start) as u32)
                        .collect()
                }
                None => (0..(end - start) as u32).collect(),
            };
            if rows.is_empty() {
                continue;
            }
            let scan_batch = scan_record_batch(&stored_batch.data)?;

            // A NULL predicate result excludes the row, as in SQL.
            if !settled && let Some(mask) = self.filter_mask(&scan_batch)? {
                rows.retain(|&row| mask.is_valid(row as usize) && mask.value(row as usize));
            }
            if !rows.is_empty() {
                passed.push((start, scan_batch, rows));
            }
        }
        Ok(passed)
    }

    /// Top-k `(distance, row_position)`, nearest first, over prefiltered
    /// newest-version rows; null vectors, ineligible tokens, and non-finite
    /// distances are skipped, matching HNSW and base/SSTable eligibility.
    fn compute_topk(&self) -> Result<Vec<(f32, u64)>> {
        if self.query.k == 0 {
            return Ok(Vec::new());
        }
        let column_name = self.query.column.as_str();
        let distance_type = self.query.distance_type.unwrap_or(DEFAULT_DISTANCE_TYPE);
        let max_readable_row = self.compute_max_readable_row();
        let Some(shape) = self.resolve_column_shape(column_name)? else {
            reject_unresolved_multivector_query(self.query.query_vector.as_ref(), column_name)?;
            return Ok(Vec::new());
        };
        let query_fsl =
            normalize_vector_query_to_fsl(self.query.query_vector.as_ref(), &shape, column_name)?;
        validate_vector_distance_type(distance_type, &shape, &query_fsl.value_type())?;
        let Some(max_readable_row) = max_readable_row else {
            return Ok(Vec::new());
        };
        if eligible_fsl_mask(&query_fsl, distance_type)?.is_some() {
            return Ok(Vec::new());
        }
        let query_flat = query_fsl.values().clone();

        let passed = self.prefiltered_rows(max_readable_row)?;
        // When PK columns are configured, only the newest version of each PK is
        // eligible. This keeps top-k slots from being consumed by superseded
        // rows and makes filtered search evaluate the predicate against the
        // current version of the PK.
        let passed_rows = passed.iter().map(|(_, _, rows)| rows.len() as u64).sum();
        let newest = self.newest_rule(max_readable_row, passed_rows)?;

        let mut candidates: Vec<(f32, u64)> = Vec::new();
        for (start, scan_batch, mut rows) in passed {
            // Only a key's newest version is eligible, so a newer non-matching
            // version excludes the key.
            match &newest {
                Newest::Any => {}
                Newest::Among(positions) => {
                    rows.retain(|&row| positions.contains(&(start + row as u64)));
                }
                Newest::Seek => {
                    let (Some(indexes), Some(pk_columns)) = (&self.indexes, &self.pk_columns)
                    else {
                        unreachable!("a seek is chosen only with a key index and key columns");
                    };
                    let pk_indices = resolve_pk_indices(&scan_batch, pk_columns)?;
                    let mut kept = Vec::with_capacity(rows.len());
                    for row in rows {
                        let values = pk_indices
                            .iter()
                            .map(|&column| {
                                ScalarValue::try_from_array(scan_batch.column(column), row as usize)
                            })
                            .collect::<DataFusionResult<Vec<_>>>()?;
                        if indexes.pk_is_newest(&values, start + row as u64, max_readable_row) {
                            kept.push(row);
                        }
                    }
                    rows = kept;
                }
            }
            if rows.is_empty() {
                continue;
            }

            let (column, parent_nulls) = resolve_vector_with_parent_nulls(&scan_batch, column_name)
                .map_err(|e| {
                    Error::invalid_input(format!(
                        "Vector column '{}' not found in memtable schema: {}",
                        column_name, e
                    ))
                })?;

            if shape.is_multivector {
                let list = column.as_list_opt::<i32>().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Multivector column '{}' must be List<FixedSizeList>; got {:?}",
                        column_name,
                        column.data_type()
                    ))
                })?;
                let DataType::List(item_field) = list.data_type() else {
                    unreachable!("as_list_opt::<i32> guarantees DataType::List");
                };
                let offsets = list.value_offsets();
                let start_tok = offsets[0] as usize;
                let end_tok = offsets[list.len()] as usize;
                if start_tok == end_tok {
                    continue;
                }
                let flat_tokens = list.values().slice(start_tok, end_tok - start_tok);
                let token_fsl = flat_tokens.as_fixed_size_list_opt().ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Multivector column '{}' values must be FixedSizeList; got {:?}",
                        column_name,
                        flat_tokens.data_type()
                    ))
                })?;
                let token_mask = eligible_fsl_mask(token_fsl, distance_type)?;
                let kept_nulls = Self::kept_rows_null_buffer(list.len(), &rows);
                let combined_nulls = NullBuffer::union(parent_nulls.as_ref(), list.nulls());
                let effective_nulls =
                    NullBuffer::union(combined_nulls.as_ref(), kept_nulls.as_ref());

                if token_mask.is_none() {
                    // Zero-copy path: reuse original offsets and child token buffers;
                    // DistanceType::multivec skips null rows immediately.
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
                            Error::invalid_input(format!(
                                "brute-force multivector distance computation failed for column '{}': {}",
                                column_name, e
                            ))
                        })?;
                    for row in rows {
                        let dist = distances[row as usize];
                        if dist.is_finite() {
                            candidates.push((dist, start + row as u64));
                        }
                    }
                } else {
                    // Compaction path: strip genuinely ineligible tokens via the
                    // shared MemWAL eligibility collector so base/SSTable/memtable
                    // share exact token-level semantics.
                    let (doc_keep, kept_token_indices, new_offsets) =
                        collect_eligible_multivector_indices(
                            offsets,
                            start_tok,
                            end_tok,
                            effective_nulls.as_ref(),
                            token_mask.as_ref(),
                        )
                        .map_err(|e| Error::invalid_input(e.to_string()))?;
                    if kept_token_indices.is_empty() {
                        continue;
                    }
                    let filtered_tokens = arrow_select::take::take(
                        flat_tokens.as_ref(),
                        &UInt32Array::from(kept_token_indices),
                        None,
                    )?;
                    let eligible_list = ListArray::new(
                        item_field.clone(),
                        OffsetBuffer::new(new_offsets.into()),
                        filtered_tokens,
                        None,
                    );
                    let distances = distance_type
                        .multivec(query_flat.as_ref(), &eligible_list)
                        .map_err(|e| {
                            Error::invalid_input(format!(
                                "brute-force multivector distance computation failed for column '{}': {}",
                                column_name, e
                            ))
                        })?;
                    let kept_doc_rows = doc_keep
                        .iter()
                        .enumerate()
                        .filter_map(|(row_idx, &keep)| keep.then_some(row_idx as u64));
                    for (row_idx, dist) in kept_doc_rows.zip(distances) {
                        if dist.is_finite() {
                            candidates.push((dist, start + row_idx));
                        }
                    }
                }
                continue;
            }

            let column_fsl = column.as_fixed_size_list_opt().ok_or_else(|| {
                Error::invalid_input(format!(
                    "Vector column '{}' must be FixedSizeList; got {:?}",
                    column_name,
                    column.data_type()
                ))
            })?;

            let dim = column_fsl.value_length() as usize;
            let values_f32 = column_fsl.values().as_primitive_opt::<Float32Type>();
            let non_f32_mask = if values_f32.is_none() {
                eligible_fsl_mask(column_fsl, distance_type)?
            } else {
                None
            };
            let distances = distance_type
                .batch(query_flat.as_ref(), column_fsl)
                .map_err(|e| {
                    Error::invalid_input(format!(
                        "brute-force distance computation failed for column '{}': {}",
                        column_name, e
                    ))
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
                if !dist.is_finite() {
                    continue;
                }
                candidates.push((dist, start + row as u64));
            }
        }

        // Every remaining distance is finite; break ties deterministically by
        // row position so pagination and top-k cuts are reproducible.
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        if self.query.distance_lower_bound.is_some() || self.query.distance_upper_bound.is_some() {
            candidates.retain(|&(dist, _)| {
                let above_lower = self.query.distance_lower_bound.is_none_or(|lb| dist >= lb);
                let below_upper = self.query.distance_upper_bound.is_none_or(|ub| dist < ub);
                above_lower && below_upper
            });
        }

        candidates.truncate(self.query.k);
        Ok(candidates)
    }

    /// Materialize the top-k rows from the batch store in exact `results`
    /// ranked order (`distance ASC, row_position ASC`). Takes once per
    /// contributing source batch and interleaves only when multiple batches
    /// contribute, so downstream `GlobalLimitExec(offset, limit)` paginates
    /// exact distance-ordered results.
    fn materialize_rows(&self, results: &[(f32, u64)]) -> DataFusionResult<Vec<RecordBatch>> {
        if results.is_empty() {
            return Ok(vec![]);
        }

        let mut batch_ranges = Vec::new();
        let mut current_row = 0usize;
        for stored_batch in self.batch_store.iter() {
            let start = current_row;
            let end = current_row + stored_batch.num_rows;
            batch_ranges.push((start, end));
            current_row = end;
        }

        struct RankedRow {
            offset: u32,
            distance: f32,
            pos: u64,
        }

        let mut batch_slots: HashMap<usize, usize> = HashMap::new();
        let mut grouped: Vec<(usize, Vec<RankedRow>)> = Vec::new();
        let mut interleave_indices: Vec<(usize, usize)> = Vec::with_capacity(results.len());
        for &(distance, pos) in results {
            let pos_usize = pos as usize;
            for (batch_id, &(start, end)) in batch_ranges.iter().enumerate() {
                if pos_usize >= start && pos_usize < end {
                    let slot = match batch_slots.get(&batch_id) {
                        Some(&slot) => slot,
                        None => {
                            let slot = grouped.len();
                            batch_slots.insert(batch_id, slot);
                            grouped.push((batch_id, Vec::new()));
                            slot
                        }
                    };
                    let local_idx = grouped[slot].1.len();
                    grouped[slot].1.push(RankedRow {
                        offset: (pos_usize - start) as u32,
                        distance,
                        pos,
                    });
                    interleave_indices.push((slot, local_idx));
                    break;
                }
            }
        }

        let mut taken_batches = Vec::with_capacity(grouped.len());
        for (batch_id, rows_with_dist) in grouped {
            if let Some(stored) = self.batch_store.get(batch_id) {
                let data = scan_record_batch(&stored.data)?;
                let rows: Vec<u32> = rows_with_dist.iter().map(|r| r.offset).collect();
                let distances: Vec<f32> = rows_with_dist.iter().map(|r| r.distance).collect();
                let row_positions: Vec<u64> = rows_with_dist.iter().map(|r| r.pos).collect();

                let indices = UInt32Array::from(rows);

                let mut columns: Vec<Arc<dyn Array>> = data
                    .columns()
                    .iter()
                    .map(|col| arrow_select::take::take(col.as_ref(), &indices, None))
                    .collect::<std::result::Result<Vec<_>, _>>()?;

                columns.push(Arc::new(Float32Array::from(distances)));

                let source_schema = data.schema();
                let mut final_columns = if let Some(ref proj_indices) = self.projection {
                    let mut projected: Vec<_> = take_projected_columns(
                        &columns,
                        source_schema.fields(),
                        proj_indices,
                        self.output_schema.as_ref(),
                        row_positions.len(),
                    )?;
                    // Distance was just pushed onto `columns`; keep it last.
                    projected.push(columns.last().unwrap().clone());
                    projected
                } else {
                    columns
                };

                if self.with_row_id {
                    final_columns.push(Arc::new(UInt64Array::from(row_positions)));
                }

                let batch = RecordBatch::try_new(self.output_schema.clone(), final_columns)?;
                taken_batches.push(batch);
            }
        }

        if taken_batches.len() <= 1 {
            return Ok(taken_batches);
        }

        let num_cols = self.output_schema.fields().len();
        let mut interleaved_columns = Vec::with_capacity(num_cols);
        for col_idx in 0..num_cols {
            let arrays: Vec<&dyn Array> = taken_batches
                .iter()
                .map(|batch| batch.column(col_idx).as_ref())
                .collect();
            interleaved_columns.push(arrow_select::interleave::interleave(
                &arrays,
                &interleave_indices,
            )?);
        }
        let batch = RecordBatch::try_new(self.output_schema.clone(), interleaved_columns)?;
        Ok(vec![batch])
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
        _context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        // Ranking is CPU-bound: run it on the CPU pool when polled, not in `execute`.
        let exec = self.clone();
        let batches = stream::once(spawn_cpu(move || {
            let results = exec
                .compute_topk()
                .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?;
            exec.materialize_rows(&results)
        }))
        .map_ok(|batches| stream::iter(batches.into_iter().map(Ok)))
        .try_flatten()
        .boxed();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            batches,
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
}
