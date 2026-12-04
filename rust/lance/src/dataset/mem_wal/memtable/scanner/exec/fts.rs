// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FtsIndexExec - Full-text search with MVCC visibility.

use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, UInt32Builder};
use arrow_array::{BooleanArray, Float32Array, RecordBatch, RecordBatchOptions, UInt64Array};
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
use futures::stream::{self, StreamExt};
use lance_arrow::interleave_batches;
use lance_core::{Error, Result};
use lance_index::scalar::inverted::DOC_INDEX_FIELD;

use super::super::builder::FtsQuery;
use super::{newest_pk_positions, scan_record_batch};
use crate::dataset::mem_wal::index::IndexStore;
use crate::dataset::mem_wal::index::{
    FtsEntry, FtsMemQuery, MemMatches, SearchContext, SearchOptions, search_cross_column,
};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::memtable::scanner::exec::take_projected_columns;
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;

/// Score column name in output.
pub const SCORE_COLUMN: &str = "_score";

/// Batch range info for efficient row position lookup.
#[derive(Debug, Clone)]
struct BatchRange {
    start: usize,
    end: usize,
    batch_id: usize,
}

/// One scored hit: row position, the element ordinal for a list-element
/// document, and the BM25 score.
type FtsHit = (u64, Option<Vec<u32>>, f32);

type MaterializedFtsRows = (
    Vec<Arc<dyn arrow_array::Array>>,
    Vec<f32>,
    Vec<u64>,
    Vec<Option<Vec<u32>>>,
);

/// ExecutionPlan node that queries FTS index with MVCC visibility.
#[derive(Clone)]
pub struct FtsIndexExec {
    batch_store: Arc<BatchStore>,
    indexes: Arc<IndexStore>,
    query: FtsQuery,
    readable_count: usize,
    projection: Option<Vec<usize>>,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// Pre-computed batch ranges for O(log n) lookup.
    batch_ranges: Vec<BatchRange>,
    /// Last row position within `readable_count` (None if nothing is readable).
    max_readable_row: Option<u64>,
    /// Whether to include _rowid column (row position) in output.
    with_row_id: bool,
    /// Whether results identify element documents with `_doc_index`.
    with_doc_index: bool,
    /// Optional prefilter predicate, compiled against the memtable schema.
    /// Applied to the materialized full-schema hits before projection so the
    /// FTS arm only returns rows matching the predicate.
    filter: Option<PhysicalExprRef>,
    /// Primary-key columns. When set, materialized hits are kept only if their
    /// row position is the newest visible version of that PK.
    pk_columns: Option<Vec<String>>,
}

impl Debug for FtsIndexExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FtsIndexExec")
            .field("columns", &self.query.columns())
            .field("expr", &self.query.expr)
            .field("readable_count", &self.readable_count)
            .field("with_row_id", &self.with_row_id)
            .finish()
    }
}

impl FtsIndexExec {
    /// Create a new FtsIndexExec.
    ///
    /// # Arguments
    ///
    /// * `batch_store` - Lock-free batch store containing data
    /// * `indexes` - Index registry with FTS indexes
    /// * `query` - FTS query parameters
    /// * `readable_count` - Exclusive count of batch positions this scan may read
    /// * `projection` - Optional column indices to project
    /// * `base_schema` - Schema before adding score column (and _rowid if with_row_id)
    /// * `with_row_id` - Whether to include _rowid column (row position)
    pub fn new(
        batch_store: Arc<BatchStore>,
        indexes: Arc<IndexStore>,
        query: FtsQuery,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        base_schema: SchemaRef,
        with_row_id: bool,
    ) -> Result<Self> {
        if !query.is_answered_by(&indexes) {
            return Err(Error::invalid_input(format!(
                "no full-text index answers this search over {:?}",
                query.columns()
            )));
        }
        let with_doc_index = query.document_granularity.is_list_element();

        // Build output schema: base fields + optional _doc_index + _score + optional _rowid
        let mut fields: Vec<Field> = base_schema
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        if with_doc_index {
            fields.push(DOC_INDEX_FIELD.clone());
        }
        // `_score` is nullable here to stay schema-compatible with
        // `lance_index::scalar::inverted::FTS_SCHEMA` (the schema base/SSTable
        // FTS exec nodes emit). The LSM `full_text_search` planner unions the
        // active arm with base/SSTable arms; UnionExec requires schema equality
        // including nullability. The actual emitted column is always populated.
        fields.push(Field::new(SCORE_COLUMN, DataType::Float32, true));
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

        // Pre-compute batch ranges for O(log n) lookup and max readable row
        let mut batch_ranges = Vec::new();
        let mut current_row = 0usize;
        let mut max_readable_row_exclusive: u64 = 0;

        for (batch_id, stored_batch) in batch_store.iter().enumerate() {
            let batch_start = current_row;
            let batch_end = current_row + stored_batch.num_rows;
            batch_ranges.push(BatchRange {
                start: batch_start,
                end: batch_end,
                batch_id,
            });
            if batch_id < readable_count {
                max_readable_row_exclusive = batch_end as u64;
            }
            current_row = batch_end;
        }

        // Convert exclusive end to inclusive last position, or None if nothing readable
        let max_readable_row = if max_readable_row_exclusive > 0 {
            Some(max_readable_row_exclusive - 1)
        } else {
            None
        };

        Ok(Self {
            batch_store,
            indexes,
            query,
            readable_count,
            projection,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            batch_ranges,
            max_readable_row,
            with_row_id,
            with_doc_index,
            filter: None,
            pk_columns: None,
        })
    }

    /// Attach an optional prefilter predicate (compiled against the memtable
    /// schema). Hits that fail the predicate are dropped before projection.
    pub fn with_filter(mut self, filter: Option<PhysicalExprRef>) -> Self {
        self.filter = filter;
        self
    }

    /// Provide primary-key columns for newest-version filtering.
    pub fn with_pk_columns(mut self, pk_columns: Option<Vec<String>>) -> Self {
        self.pk_columns = pk_columns;
        self
    }

    /// Find batch for a row position using binary search. O(log n).
    #[inline]
    fn find_batch(&self, row_pos: usize) -> Option<&BatchRange> {
        // Binary search: find the batch where start <= row_pos < end
        let idx = self.batch_ranges.partition_point(|b| b.end <= row_pos);
        self.batch_ranges
            .get(idx)
            .filter(|b| row_pos >= b.start && row_pos < b.end)
    }

    /// Query the index and return matching rows with BM25 scores.
    fn query_index(&self) -> Result<Vec<FtsHit>> {
        let columns = self.query.columns();
        if columns.len() > 1 {
            return self.query_across_columns();
        }
        let Some((column, question)) = self.query.index_questions().into_iter().next() else {
            return Err(Error::invalid_input(
                "full-text search names no column to search".to_string(),
            ));
        };
        let index = self
            .indexes
            .index_answering(column, &question)
            .ok_or_else(|| declined(column))?;

        // The scanner carries the tree the index evaluates, so there is nothing
        // to translate here.
        let query_expr = self.query.expr.clone();

        let pk_recency_is_noop = self.pk_columns.is_none()
            || (self.indexes.has_pk_index() && !self.indexes.pk_has_overrides());
        let can_prune_in_index = self.filter.is_none() && pk_recency_is_noop;

        // Search the index using the query expression. WAND pruning is only
        // safe when the index search itself sees the final candidate set.
        let mut options = SearchOptions::new().with_include_tail(self.query.include_tail);
        if can_prune_in_index {
            options = options.with_wand_factor(self.query.wand_factor);
            if let Some(limit) = self.query.limit {
                options = options.with_limit(limit);
            }
        }
        let query = FtsMemQuery {
            expr: query_expr,
            options,
            granularity: self.query.document_granularity,
        };
        let Some(max_visible) = self.max_readable_row else {
            return Ok(vec![]);
        };
        let Some(MemMatches::Ranked(ranked)) =
            index.search(&query, &SearchContext::new(max_visible))?
        else {
            return Err(declined(column));
        };
        Ok(ranked
            .into_iter()
            .map(|hit| (hit.position, hit.element, hit.score))
            .collect())
    }

    /// Route each leaf of a cross-column tree to the index holding its column.
    ///
    /// No WAND pruning and no query limit: the clauses combine over full result
    /// sets, the same way a single-index compound query already does. The
    /// visibility ceiling goes *in* rather than being applied after, so leaves
    /// read from indexes whose tails have advanced differently still meet over
    /// one cut.
    fn query_across_columns(&self) -> Result<Vec<FtsHit>> {
        let Some(max_visible) = self.max_readable_row else {
            return Ok(vec![]);
        };
        let options = SearchOptions::new().with_include_tail(self.query.include_tail);
        let ctx = SearchContext::new(max_visible);
        Ok(search_cross_column(&self.query.expr, |column, leaf| {
            let query = FtsMemQuery {
                expr: leaf.clone(),
                options: options.clone(),
                granularity: self.query.document_granularity,
            };
            let index = self
                .indexes
                .index_answering(column, &query)
                .ok_or_else(|| declined(column))?;
            match index.search(&query, &ctx)? {
                Some(MemMatches::Ranked(ranked)) => {
                    Ok(ranked.into_iter().map(FtsEntry::from).collect())
                }
                _ => Err(declined(column)),
            }
        })?
        .into_iter()
        .map(|entry| (entry.row_position, entry.doc_index, entry.score))
        .collect())
    }

    /// Filter results by MVCC visibility using max_row_position. O(n).
    fn filter_by_visibility(&self, results: Vec<FtsHit>) -> Vec<FtsHit> {
        let Some(max_readable) = self.max_readable_row else {
            return vec![];
        };
        results
            .into_iter()
            .filter(|(pos, _, _)| *pos <= max_readable)
            .collect()
    }

    /// Target payload bytes per materialized chunk so unbounded scans stream
    /// in bounded memory instead of gathering the whole matching payload at once.
    fn materialize_chunk_rows(&self) -> usize {
        const TARGET_CHUNK_BYTES: usize = 512 * 1024;
        const MAX_CHUNK_ROWS: usize = 1024;
        let max_row_bytes = (0..self.readable_count)
            .filter_map(|i| self.batch_store.get(i))
            .filter(|stored| stored.data.num_rows() > 0)
            .map(|stored| stored.data.get_array_memory_size() / stored.data.num_rows())
            .max()
            .unwrap_or(0);
        (TARGET_CHUNK_BYTES / max_row_bytes.max(1)).clamp(1, MAX_CHUNK_ROWS)
    }

    /// Materialize one chunk of sorted hits from the batch store, applying any
    /// prefilter, PK freshness check, and remaining row limit.
    fn materialize_rows_sorted(
        &self,
        results: &[FtsHit],
        limit: Option<usize>,
        newest_positions: Option<&HashSet<u64>>,
    ) -> DataFusionResult<Option<RecordBatch>> {
        if results.is_empty() || limit == Some(0) {
            return Ok(None);
        }

        let mut row_indices = Vec::with_capacity(results.len());
        let mut all_scores = Vec::with_capacity(results.len());
        let mut all_row_positions = Vec::with_capacity(results.len());
        let mut all_doc_indices = Vec::with_capacity(results.len());
        let mut batch_indices = HashMap::new();
        let mut scan_batches = Vec::new();

        // Keep a coordinate for every hit, including distinct element documents
        // at the same row address. Interleave gathers the columns in hit order.
        for (pos, doc_index, score) in results {
            if let Some(batch_range) = self.find_batch(*pos as usize)
                && let Some(stored) = self.batch_store.get(batch_range.batch_id)
            {
                let batch_index = match batch_indices.entry(batch_range.batch_id) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let batch_index = scan_batches.len();
                        scan_batches.push(scan_record_batch(&stored.data)?);
                        *entry.insert(batch_index)
                    }
                };
                row_indices.push((batch_index, *pos as usize - batch_range.start));
                all_scores.push(*score);
                all_row_positions.push(*pos);
                all_doc_indices.push(doc_index.clone());
            }
        }

        let Some(first) = scan_batches.first() else {
            return Ok(None);
        };
        let final_columns = if first.num_columns() == 0 {
            Vec::new()
        } else {
            interleave_batches(&scan_batches, &row_indices)?
                .columns()
                .to_vec()
        };

        // Prefilter: evaluate the predicate against the full-schema hits and drop
        // non-matching rows before applying the query limit and projection (a
        // NULL result excludes the row, matching SQL). When a predicate exists,
        // query_index deliberately avoids pushing the limit into the index so
        // this remains an exact prefilter, not a lossy post-filter.
        let (final_columns, all_scores, all_row_positions, all_doc_indices) =
            if let Some(ref predicate) = self.filter {
                let data_batch = RecordBatch::try_new_with_options(
                    first.schema(),
                    final_columns,
                    &RecordBatchOptions::new().with_row_count(Some(row_indices.len())),
                )?;
                let mask = predicate
                    .evaluate(&data_batch)?
                    .into_array(data_batch.num_rows())?;
                let mask = mask
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| {
                        datafusion::error::DataFusionError::Internal(
                            "FTS prefilter predicate did not evaluate to boolean".to_string(),
                        )
                    })?;
                let filtered_columns = data_batch
                    .columns()
                    .iter()
                    .map(|c| arrow_select::filter::filter(c.as_ref(), mask))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let filtered_scores: Vec<f32> = all_scores
                    .iter()
                    .zip(mask.iter())
                    .filter_map(|(s, keep)| keep.unwrap_or(false).then_some(*s))
                    .collect();
                let filtered_positions: Vec<u64> = all_row_positions
                    .iter()
                    .zip(mask.iter())
                    .filter_map(|(p, keep)| keep.unwrap_or(false).then_some(*p))
                    .collect();
                let filtered_doc_indices: Vec<Option<Vec<u32>>> = all_doc_indices
                    .iter()
                    .zip(mask.iter())
                    .filter(|(_, keep)| keep.unwrap_or(false))
                    .map(|(index, _)| index.clone())
                    .collect();
                (
                    filtered_columns,
                    filtered_scores,
                    filtered_positions,
                    filtered_doc_indices,
                )
            } else {
                (
                    final_columns,
                    all_scores,
                    all_row_positions,
                    all_doc_indices,
                )
            };

        let (mut final_columns, mut all_scores, mut all_row_positions, mut all_doc_indices) = self
            .filter_to_newest_pk(
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
                newest_positions,
            )?;

        if all_scores.is_empty() {
            return Ok(None);
        }

        if let Some(limit) = limit
            && all_scores.len() > limit
        {
            final_columns = final_columns
                .into_iter()
                .map(|column| column.slice(0, limit))
                .collect();
            all_scores.truncate(limit);
            all_row_positions.truncate(limit);
            all_doc_indices.truncate(limit);
        }

        if self.with_doc_index {
            let mut builder = ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
                "item",
                DataType::UInt32,
                false,
            ));
            for doc_index in all_doc_indices {
                let doc_index = doc_index.ok_or_else(|| {
                    datafusion::error::DataFusionError::Internal(
                        "element-document FTS result is missing its document coordinate"
                            .to_string(),
                    )
                })?;
                builder.values().append_slice(&doc_index);
                builder.append(true);
            }
            final_columns.push(Arc::new(builder.finish()));
        }

        // Add score column
        let n_hits = all_scores.len();
        final_columns.push(Arc::new(Float32Array::from(all_scores)));

        // Apply projection if needed
        let mut projected_columns = if let Some(ref proj_indices) = self.projection {
            // Source shape comes from the memtable's own batches; `final_columns`
            // holds one entry per source column, concatenated across hits.
            let source_fields = self
                .batch_store
                .get(0)
                .map(|stored| scan_record_batch(&stored.data))
                .transpose()?
                .map(|batch| batch.schema().fields().clone());
            let mut projected: Vec<_> = match source_fields {
                Some(fields) => take_projected_columns(
                    &final_columns,
                    &fields,
                    proj_indices,
                    self.output_schema.as_ref(),
                    n_hits,
                )?,
                None => proj_indices
                    .iter()
                    .map(|&i| final_columns[i].clone())
                    .collect(),
            };
            if self.with_doc_index {
                projected.push(final_columns[final_columns.len() - 2].clone());
            }
            // Always include score as last column
            projected.push(final_columns.last().unwrap().clone());
            projected
        } else {
            final_columns
        };

        // Add _rowid column if requested
        if self.with_row_id {
            projected_columns.push(Arc::new(UInt64Array::from(all_row_positions)));
        }

        let batch = RecordBatch::try_new(self.output_schema.clone(), projected_columns)?;
        Ok(Some(batch))
    }

    fn compute_newest_positions(&self) -> DataFusionResult<Option<HashSet<u64>>> {
        match (&self.pk_columns, self.max_readable_row) {
            (Some(pk_columns), Some(max_readable_row))
                if !pk_columns.is_empty() && !self.indexes.has_pk_index() =>
            {
                Ok(Some(newest_pk_positions(
                    &self.batch_store,
                    pk_columns,
                    self.readable_count,
                    max_readable_row,
                )?))
            }
            _ => Ok(None),
        }
    }

    fn filter_to_newest_pk(
        &self,
        final_columns: Vec<Arc<dyn arrow_array::Array>>,
        all_scores: Vec<f32>,
        all_row_positions: Vec<u64>,
        all_doc_indices: Vec<Option<Vec<u32>>>,
        newest_positions: Option<&HashSet<u64>>,
    ) -> DataFusionResult<MaterializedFtsRows> {
        let Some(pk_columns) = &self.pk_columns else {
            return Ok((
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
            ));
        };
        if pk_columns.is_empty() || all_scores.is_empty() {
            return Ok((
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
            ));
        }
        let Some(max_readable_row) = self.max_readable_row else {
            return Ok((
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
            ));
        };
        if self.indexes.has_pk_index() && !self.indexes.pk_has_overrides() {
            return Ok((
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
            ));
        }
        let Some(first) = self.batch_store.get(0) else {
            return Ok((
                final_columns,
                all_scores,
                all_row_positions,
                all_doc_indices,
            ));
        };
        let data_batch =
            RecordBatch::try_new(scan_record_batch(&first.data)?.schema(), final_columns)?;
        let pk_indices = resolve_pk_indices(&data_batch, pk_columns)?;
        let keep = (0..data_batch.num_rows())
            .map(|row| {
                Ok(match newest_positions {
                    Some(newest) => newest.contains(&all_row_positions[row]),
                    None => {
                        let values: Vec<ScalarValue> = pk_indices
                            .iter()
                            .map(|&col| ScalarValue::try_from_array(data_batch.column(col), row))
                            .collect::<DataFusionResult<_>>()?;
                        self.indexes
                            .pk_is_newest(&values, all_row_positions[row], max_readable_row)
                    }
                })
            })
            .collect::<DataFusionResult<Vec<_>>>()?;

        let mask = BooleanArray::from_iter(keep.iter().copied());
        let filtered_columns = data_batch
            .columns()
            .iter()
            .map(|c| arrow_select::filter::filter(c.as_ref(), &mask))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let filtered_scores = all_scores
            .into_iter()
            .zip(keep.iter())
            .filter_map(|(s, keep)| keep.then_some(s))
            .collect();
        let filtered_positions = all_row_positions
            .into_iter()
            .zip(keep.iter())
            .filter_map(|(p, keep)| keep.then_some(p))
            .collect();
        let filtered_doc_indices = all_doc_indices
            .into_iter()
            .zip(keep.iter())
            .filter_map(|(index, keep)| keep.then_some(index))
            .collect();

        Ok((
            filtered_columns,
            filtered_scores,
            filtered_positions,
            filtered_doc_indices,
        ))
    }
}

impl DisplayAs for FtsIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "FtsIndexExec: columns={:?}, query_type={:?}, with_row_id={}",
                    self.query.columns(),
                    self.query.expr,
                    self.with_row_id
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "FtsIndexExec\ncolumns={:?}\nquery_type={:?}\nwith_row_id={}",
                    self.query.columns(),
                    self.query.expr,
                    self.with_row_id
                )
            }
        }
    }
}

impl ExecutionPlan for FtsIndexExec {
    fn name(&self) -> &str {
        "FtsIndexExec"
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
                "FtsIndexExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        // Query the index
        let results = self.query_index()?;

        // Filter by visibility
        let mut visible_results = self.filter_by_visibility(results);
        if visible_results.is_empty() || self.query.limit == Some(0) {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.output_schema.clone(),
                stream::empty().boxed(),
            )));
        }

        // Sort by score descending (best matches first)
        visible_results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        let newest_positions = self.compute_newest_positions()?;
        let chunk_rows = self.materialize_chunk_rows();
        let exec = self.clone();
        let remaining = self.query.limit;
        let stream = stream::unfold(
            (exec, visible_results, 0usize, remaining, newest_positions),
            move |(exec, hits, mut offset, mut remaining, newest_positions)| async move {
                while offset < hits.len() && remaining != Some(0) {
                    let end = (offset + chunk_rows).min(hits.len());
                    let chunk = &hits[offset..end];
                    offset = end;
                    match exec.materialize_rows_sorted(chunk, remaining, newest_positions.as_ref())
                    {
                        Ok(Some(batch)) => {
                            if let Some(rem) = remaining.as_mut() {
                                *rem = rem.saturating_sub(batch.num_rows());
                            }
                            return Some((
                                Ok(batch),
                                (exec, hits, offset, remaining, newest_positions),
                            ));
                        }
                        Ok(None) => continue,
                        Err(err) => {
                            let end = hits.len();
                            return Some((Err(err), (exec, hits, end, Some(0), newest_positions)));
                        }
                    }
                }
                None
            },
        )
        .boxed();

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.output_schema.clone(),
            stream,
        )))
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DataFusionResult<Arc<Statistics>> {
        Ok(Arc::new(Statistics {
            num_rows: Precision::Absent,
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
        false
    }
}

/// The error for a full-text index that declined, while searching, a query it
/// accepted while planning.
fn declined(column: &str) -> Error {
    Error::internal(format!(
        "the full-text index on '{column}' accepted a search, then did not answer it"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::mem_wal::index::FtsMemIndex;
    use arrow::array::AsArray;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{Array, Int32Array, StringArray, record_batch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_expr::expressions::Column;
    use futures::TryStreamExt;
    use lance_index::scalar::InvertedIndexParams;
    use lance_index::scalar::inverted::{DOC_INDEX_COL, DocumentGranularity};

    fn create_test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &Schema, start_id: i32) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![start_id, start_id + 1, start_id + 2])),
                Arc::new(StringArray::from(vec![
                    "hello world",
                    "goodbye world",
                    "hello again",
                ])),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_fts_index_search() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        // Create index registry with FTS index on "text" (field_id = 1)
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());

        // Insert test data and update index
        let batch = create_test_batch(&schema, 0);
        registry.insert(&batch, 0).unwrap();
        batch_store.append(batch).unwrap();

        let indexes = Arc::new(registry);

        let query = FtsQuery::match_query("text", "hello");

        let exec = FtsIndexExec::new(batch_store, indexes, query, 1, None, schema, false).unwrap();

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        // "hello" appears in docs 0 and 2
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 2);

        // Check that _score column exists
        let result_schema = batches[0].schema();
        assert!(result_schema.field_with_name(SCORE_COLUMN).is_ok());
    }

    #[tokio::test]
    async fn test_element_document_fts_index_search() {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("alpha beta");
        tags.values().append_value("beta gamma");
        tags.append(true);
        tags.values().append_value("beta");
        tags.append(true);
        let tags = tags.finish();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tags", tags.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(tags)],
        )
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry
            .add_fts_with_params(
                "tags_element_idx".to_string(),
                1,
                "tags".to_string(),
                InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();
        registry.insert(&batch, 0).unwrap();
        batch_store.append(batch).unwrap();

        let exec = FtsIndexExec::new(
            batch_store,
            Arc::new(registry),
            FtsQuery::match_query("tags", "beta")
                .with_document_granularity(DocumentGranularity::ListElement),
            1,
            None,
            schema,
            false,
        )
        .unwrap();
        let stream = exec.execute(0, Arc::new(TaskContext::default())).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut hits = Vec::new();
        for batch in batches {
            let ids = batch["id"].as_primitive::<arrow::datatypes::Int32Type>();
            let coordinates = batch[DOC_INDEX_COL].as_list::<i32>();
            for row in 0..batch.num_rows() {
                let coordinate = coordinates
                    .value(row)
                    .as_primitive::<arrow::datatypes::UInt32Type>()
                    .value(0);
                hits.push((ids.value(row), coordinate));
            }
        }
        hits.sort_unstable();
        assert_eq!(hits, vec![(0, 0), (0, 1), (1, 0)]);
    }

    #[test]
    fn materialize_ranked_element_hits_across_batches() {
        let first = record_batch!(
            ("id", Int32, [1, 2, 3]),
            ("text", Utf8, ["old", "two elements", "null predicate"]),
            ("keep", Boolean, [Some(true), Some(true), None])
        )
        .unwrap();
        let second = record_batch!(
            ("id", Int32, [1, 4, 5]),
            ("text", Utf8, ["newest", "below limit", "discard"]),
            ("keep", Boolean, [Some(true), Some(true), Some(false)])
        )
        .unwrap();
        let schema = Arc::new(first.schema().project(&[0, 1]).unwrap());
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(first).unwrap();
        batch_store.append(second).unwrap();

        let mut indexes = IndexStore::new();
        indexes
            .add_fts_with_params(
                "text_idx".to_string(),
                1,
                "text".to_string(),
                InvertedIndexParams::default()
                    .document_granularity(DocumentGranularity::ListElement),
            )
            .unwrap();

        let mut query = FtsQuery::match_query("text", "query")
            .with_document_granularity(DocumentGranularity::ListElement);
        query.limit = Some(3);
        let exec = FtsIndexExec::new(
            batch_store,
            Arc::new(indexes),
            query,
            2,
            Some(vec![0, 1]),
            schema,
            false,
        )
        .unwrap()
        .with_filter(Some(Arc::new(Column::new("keep", 2))))
        .with_pk_columns(Some(vec!["id".to_string()]));
        let hits = [
            (5, Some(vec![0]), 10.0),
            (0, Some(vec![0]), 9.0),
            (1, Some(vec![1]), 8.0),
            (2, Some(vec![0]), 7.0),
            (3, Some(vec![0]), 6.0),
            (1, Some(vec![0]), 6.0),
            (4, Some(vec![0]), 4.0),
        ];

        let newest = exec.compute_newest_positions().unwrap();
        let batch = exec
            .materialize_rows_sorted(&hits, exec.query.limit, newest.as_ref())
            .unwrap()
            .unwrap();
        let ids = batch["id"].as_primitive::<arrow::datatypes::Int32Type>();
        let scores = batch[SCORE_COLUMN].as_primitive::<arrow::datatypes::Float32Type>();
        let coordinates = batch[DOC_INDEX_COL].as_list::<i32>();
        let docs: Vec<_> = (0..batch.num_rows())
            .map(|row| {
                coordinates
                    .value(row)
                    .as_primitive::<arrow::datatypes::UInt32Type>()
                    .value(0)
            })
            .collect();
        assert_eq!(ids.values(), &[2, 1, 2]);
        assert_eq!(scores.values(), &[8.0, 6.0, 6.0]);
        assert_eq!(docs, vec![1, 0, 0]);
        let text = batch["text"].as_string::<i32>();
        assert_eq!(text.value(0), "two elements");
        assert_eq!(text.value(1), "newest");
        assert_eq!(text.value(2), "two elements");
    }

    #[rstest::rstest]
    #[case::mutable_tail(100)]
    #[case::partitions(1)]
    #[tokio::test]
    async fn test_fts_top_k_keeps_visible_hit_after_append(#[case] freeze_threshold: usize) {
        let first = record_batch!(
            ("id", Int32, [1]),
            ("text", Utf8, ["alpha with some unrelated words"])
        )
        .unwrap();
        let second = record_batch!(("id", Int32, [2]), ("text", Utf8, ["alpha beta"])).unwrap();
        let schema = first.schema();
        let batch_store = Arc::new(BatchStore::with_capacity(2));
        let mut indexes = IndexStore::new();
        indexes.add_index(
            "text_idx".to_string(),
            Arc::new(
                FtsMemIndex::new(1, "text".to_string())
                    .with_freeze_threshold_rows(freeze_threshold),
            ),
        );
        let indexes = Arc::new(indexes);
        indexes.insert(&first, 0).unwrap();
        batch_store.append(first).unwrap();

        let plan = |readable_count| {
            FtsIndexExec::new(
                batch_store.clone(),
                indexes.clone(),
                FtsQuery::match_query("text", "alpha beta").with_limit(Some(1)),
                readable_count,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
        };
        let old = plan(1);
        indexes.insert(&second, 1).unwrap();
        batch_store.append(second).unwrap();
        let fresh = plan(2);

        for (exec, expected) in [(fresh, 2), (old, 1)] {
            let batches: Vec<_> = exec
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let ids: Vec<_> = batches
                .iter()
                .flat_map(|b| {
                    b["id"]
                        .as_primitive::<arrow::datatypes::Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(ids, [expected]);
        }
    }

    #[tokio::test]
    async fn test_fts_index_visibility() {
        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));

        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());

        // Insert two batches at positions 0 and 1
        // Each batch has 3 rows, so batch1 has rows 0-2, batch2 has rows 3-5
        let batch1 = create_test_batch(&schema, 0);
        let batch2 = create_test_batch(&schema, 5);
        registry.insert(&batch1, 0).unwrap();
        registry.insert(&batch2, 3).unwrap(); // start_row_id=3 since batch1 has 3 rows
        batch_store.append(batch1).unwrap();
        batch_store.append(batch2).unwrap();

        let indexes = Arc::new(registry);

        let query = FtsQuery::match_query("text", "hello");

        // Query with max_readable=0 should only see first batch
        let exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap();

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 2); // "hello" in batch1 docs 0 and 2

        // Query with max_readable=1 should see both batches
        let exec = FtsIndexExec::new(batch_store, indexes, query, 2, None, schema, false).unwrap();

        let ctx = Arc::new(TaskContext::default());
        let stream = exec.execute(0, ctx).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 4); // "hello" in both batches
    }

    #[test]
    fn test_score_column_name() {
        assert_eq!(SCORE_COLUMN, "_score");
    }

    #[tokio::test]
    async fn test_wide_rows_stream_in_bounded_chunks() {
        const ROWS: usize = 128;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
            Field::new("payload", DataType::Utf8, true),
            Field::new("keep", DataType::Boolean, false),
        ]));
        let payload = "x".repeat(16 * 1024);
        // First 40 rows fail `keep`, forcing the stream to skip an empty
        // post-filter chunk before filling `limit = 5`.
        let keep: Vec<bool> = (0..ROWS).map(|i| i >= 40).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from((0..ROWS as i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(vec!["lance"; ROWS])),
                Arc::new(StringArray::from(vec![payload.as_str(); ROWS])),
                Arc::new(BooleanArray::from(keep)),
            ],
        )
        .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let mut indexes = IndexStore::new();
        indexes.add_fts("text_fts".to_string(), 1, "text".to_string());
        indexes.insert(&batch, 0).unwrap();
        batch_store.append(batch).unwrap();
        let indexes = Arc::new(indexes);

        // Unbounded scan streams multiple bounded chunks (~512 KiB each).
        let exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            FtsQuery::match_query("text", "lance"),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let batches: Vec<RecordBatch> = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            batches.len() > 1,
            "wide rows must stream in multiple chunks"
        );
        assert!(
            batches
                .iter()
                .all(|b| b.get_array_memory_size() <= 1024 * 1024),
            "each materialized chunk must stay bounded"
        );
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
            })
            .copied()
            .collect();
        assert_eq!(ids, (0..ROWS as i32).collect::<Vec<_>>());

        // Filtered + limited scan across chunks skips empty chunks and stops at limit.
        let filtered = FtsIndexExec::new(
            batch_store,
            indexes,
            FtsQuery::match_query("text", "lance").with_limit(Some(5)),
            1,
            None,
            schema,
            false,
        )
        .unwrap()
        .with_filter(Some(Arc::new(Column::new("keep", 3))));
        let batches: Vec<RecordBatch> = filtered
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
            })
            .copied()
            .collect();
        assert_eq!(ids, vec![40, 41, 42, 43, 44]);
    }
}
