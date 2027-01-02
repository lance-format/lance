// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! FtsIndexExec - Full-text search with MVCC visibility.

use std::collections::{BTreeMap, HashMap, HashSet, hash_map::Entry};
use std::fmt::{Debug, Formatter};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::builder::{ListBuilder, UInt32Builder};
use arrow_array::{
    ArrayRef, BooleanArray, Float32Array, RecordBatch, RecordBatchOptions, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::apply_expression_roots;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, Statistics,
};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExprRef};
use futures::Stream;
use lance_arrow::interleave_batches;
use lance_core::{Error, Result};
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::{DOC_INDEX_FIELD, FtsSearchMemory};

use super::super::builder::FtsQuery;
use super::fts_memory::{
    checked_add, checked_mul, estimate_interleave_bytes, estimate_predicate_scratch_bytes,
    validate_predicate_admitted,
};
use super::vector::{
    columns_retained_bytes, estimate_prepared_blob_descriptor_bytes, schema_has_prepared_blob,
};
use super::{
    newest_pk_positions_with_memory, scalar_var_heap_bytes_at, scan_record_batch,
    take_projected_columns,
};
use crate::dataset::mem_wal::index::{
    FtsEntry, FtsMemIndex, FtsMemQuery, IndexStore, MemMatches, ReservedEntries, SearchContext,
    SearchOptions, TokenizerMemoryProfile, encoded_value_upper_bound,
    search_cross_column_with_memory,
};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::scanner::exec::resolve_pk_indices;
use crate::index::scalar::inverted::ResolvedFtsField;
use crate::io::exec::fts::matches::native_search_error;

/// Score column name in output.
pub const SCORE_COLUMN: &str = "_score";

/// Maximum chunk size under an unbounded memory pool.
const UNBOUNDED_MATERIALIZE_CHUNK_ROWS: usize = 8192;

/// Minimum chunk size under an unbounded memory pool when filtering/deduping.
const UNBOUNDED_FILTERED_MIN_CHUNK_ROWS: usize = 64;

/// Maximum chunk size under a finite DataFusion `MemoryPool`.
const BOUNDED_MATERIALIZE_CHUNK_ROWS: usize = 1024;

/// Batch range info for efficient row position lookup.
#[derive(Debug, Clone)]
struct BatchRange {
    start: usize,
    end: usize,
    batch_id: usize,
}

/// Find batch for a row position using binary search. O(log n).
#[inline]
fn find_batch_range(batch_ranges: &[BatchRange], row_pos: usize) -> Option<&BatchRange> {
    let idx = batch_ranges.partition_point(|b| b.end <= row_pos);
    batch_ranges
        .get(idx)
        .filter(|b| row_pos >= b.start && row_pos < b.end)
}

/// Specification for a query-local transient FTS `IndexStore` built lazily
/// during `FtsIndexExec::execute` under the query's DataFusion `MemoryPool`.
#[derive(Debug, Clone)]
pub struct TransientFtsIndexSpec {
    pub(crate) schema: SchemaRef,
    pub(crate) columns: Vec<(String, ResolvedFtsField, InvertedIndexParams)>,
    pub(crate) pk_columns: Vec<(String, i32)>,
}

impl TransientFtsIndexSpec {
    pub(crate) fn answers(&self, query: &FtsQuery) -> bool {
        let questions = query.index_questions();
        !questions.is_empty()
            && questions.iter().all(|(col, question)| {
                self.columns.iter().any(|(c, resolved, _)| {
                    c == col && resolved.document_granularity == question.granularity
                })
            })
    }
}

enum FtsIndexSource {
    Maintained(Arc<IndexStore>),
    Deferred(TransientFtsIndexSpec),
}

/// ExecutionPlan node that queries FTS index with MVCC visibility.
pub struct FtsIndexExec {
    batch_store: Arc<BatchStore>,
    source: FtsIndexSource,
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
    /// Cached schema probe so non-blob schemas skip `scan_record_batch` entirely.
    has_prepared_blob: bool,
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
            .field(
                "deferred",
                &matches!(self.source, FtsIndexSource::Deferred(_)),
            )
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
        Self::build_common(
            batch_store,
            FtsIndexSource::Maintained(indexes),
            query,
            readable_count,
            projection,
            base_schema,
            with_row_id,
        )
    }

    /// Create an `FtsIndexExec` that builds a query-local transient FTS
    /// `IndexStore` lazily during `execute()` under `TaskContext::memory_pool()`.
    pub(crate) fn new_deferred(
        batch_store: Arc<BatchStore>,
        spec: TransientFtsIndexSpec,
        query: FtsQuery,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        base_schema: SchemaRef,
        with_row_id: bool,
    ) -> Result<Self> {
        if !spec.answers(&query) {
            return Err(Error::invalid_input(format!(
                "deferred transient FTS spec does not cover search over {:?}",
                query.columns()
            )));
        }
        Self::build_common(
            batch_store,
            FtsIndexSource::Deferred(spec),
            query,
            readable_count,
            projection,
            base_schema,
            with_row_id,
        )
    }

    fn build_common(
        batch_store: Arc<BatchStore>,
        source: FtsIndexSource,
        query: FtsQuery,
        readable_count: usize,
        projection: Option<Vec<usize>>,
        base_schema: SchemaRef,
        with_row_id: bool,
    ) -> Result<Self> {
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

        let has_prepared_blob = if let Some(first) = batch_store.get(0) {
            schema_has_prepared_blob(first.data.schema().as_ref())
        } else if let FtsIndexSource::Deferred(ref spec) = source {
            schema_has_prepared_blob(spec.schema.as_ref())
        } else {
            false
        };

        Ok(Self {
            batch_store,
            source,
            query,
            readable_count,
            projection,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            batch_ranges,
            max_readable_row,
            has_prepared_blob,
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

    fn logical_filter_schema(&self) -> DataFusionResult<Option<SchemaRef>> {
        let raw_schema = if let Some(first) = self.batch_store.get(0) {
            first.data.schema()
        } else if let FtsIndexSource::Deferred(ref spec) = self.source {
            spec.schema.clone()
        } else {
            return Ok(None);
        };
        if self.has_prepared_blob {
            let empty = RecordBatch::new_empty(raw_schema);
            Ok(Some(scan_record_batch(&empty)?.schema()))
        } else {
            Ok(Some(raw_schema))
        }
    }

    fn build_deferred_store(
        &self,
        spec: &TransientFtsIndexSpec,
        memory: Option<&FtsSearchMemory>,
    ) -> DataFusionResult<(Arc<IndexStore>, Option<MemoryReservation>)> {
        let transient_res = memory.map(FtsSearchMemory::reservation);
        let mut store = IndexStore::new();
        if !spec.pk_columns.is_empty() {
            store.enable_pk_index(&spec.pk_columns);
        }
        let mut retained_analyzer_bytes = 0usize;
        for (column, resolved_field, params) in &spec.columns {
            if let Some(res) = transient_res.as_ref() {
                // Pre-admit configuration copying & stop-word filter construction
                // with zero heap allocation BEFORE `TokenizerMemoryProfile::from_params`
                // (which serializes `params`) or `params.clone()`.
                let config_bytes = params
                    .build_configuration_bytes()
                    .map_err(|e| DataFusionError::ResourcesExhausted(e.to_string()))?;
                res.try_grow(config_bytes)?;

                let analyzer_bytes = TokenizerMemoryProfile::from_params(params)
                    .analyzer_build_bytes()
                    .map_err(native_search_error)?;
                let extra_bytes = analyzer_bytes.saturating_sub(config_bytes);
                if extra_bytes > 0 {
                    res.try_grow(extra_bytes)?;
                }

                let total_analyzer_bytes = analyzer_bytes.max(config_bytes);
                retained_analyzer_bytes = checked_add(
                    retained_analyzer_bytes,
                    total_analyzer_bytes,
                    "FTS deferred analyzer reservation",
                )?;
            }
            store
                .add_query_local_fts_with_resolved_field(
                    format!("__transient_fts_{column}"),
                    resolved_field.final_field_id,
                    column.clone(),
                    params.clone(),
                    resolved_field.clone(),
                )
                .map_err(native_search_error)?;
        }

        let mut stem_cache_charged = BTreeMap::new();
        let pk_col_names: Vec<String> = spec.pk_columns.iter().map(|(n, _)| n.clone()).collect();
        for position in 0..self.readable_count {
            let Some(stored) = self.batch_store.get(position) else {
                break;
            };
            store
                .insert_with_batch_position_and_memory(
                    &stored.data,
                    stored.row_offset,
                    Some(stored.batch_position),
                    &pk_col_names,
                    memory,
                    transient_res.as_ref(),
                    retained_analyzer_bytes,
                    &mut stem_cache_charged,
                )
                .map_err(native_search_error)?;
        }
        Ok((Arc::new(store), transient_res))
    }

    /// Query the index and return matching rows with BM25 scores under `memory`,
    /// along with a flag indicating whether results are already MVCC-filtered
    /// and sorted descending by score.
    fn query_index_with_memory(
        &self,
        indexes: &IndexStore,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<(ReservedEntries, bool)> {
        let columns = self.query.columns();
        if columns.len() > 1 {
            return self
                .query_across_columns_with_memory(indexes, memory)
                .map(|entries| (entries, false));
        }
        let Some((column, question)) = self.query.index_questions().into_iter().next() else {
            return Err(Error::invalid_input(
                "full-text search names no column to search".to_string(),
            ));
        };
        let index = indexes
            .index_answering(column, &question)
            .ok_or_else(|| declined(column))?;

        let pk_recency_is_noop =
            self.pk_columns.is_none() || (indexes.has_pk_index() && !indexes.pk_has_overrides());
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
            expr: self.query.expr.clone(),
            options,
            granularity: self.query.document_granularity,
        };
        let Some(max_visible) = self.max_readable_row else {
            return Ok((ReservedEntries::empty(memory), true));
        };

        if let Some(fts) = (index.as_ref() as &dyn std::any::Any).downcast_ref::<FtsMemIndex>() {
            return fts
                .search_with_memory(&query, max_visible, memory)
                .map(|entries| (entries, true));
        }

        let Some(MemMatches::Ranked(ranked)) =
            index.search(&query, &SearchContext::new(max_visible))?
        else {
            return Err(declined(column));
        };
        let entries: Vec<FtsEntry> = ranked.into_iter().map(FtsEntry::from).collect();
        ReservedEntries::from_plugin_results(entries, memory).map(|entries| (entries, false))
    }

    /// Route each leaf of a cross-column tree to the index holding its column.
    fn query_across_columns_with_memory(
        &self,
        indexes: &IndexStore,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<ReservedEntries> {
        let Some(max_visible) = self.max_readable_row else {
            return Ok(ReservedEntries::empty(memory));
        };
        let options = SearchOptions::new().with_include_tail(self.query.include_tail);
        let ctx = SearchContext::new(max_visible);
        search_cross_column_with_memory(&self.query.expr, memory, |column, leaf| {
            let query = FtsMemQuery {
                expr: leaf.clone(),
                options: options.clone(),
                granularity: self.query.document_granularity,
            };
            let index = indexes
                .index_answering(column, &query)
                .ok_or_else(|| declined(column))?;
            if let Some(fts) = (index.as_ref() as &dyn std::any::Any).downcast_ref::<FtsMemIndex>()
            {
                return fts.search_with_memory(&query, max_visible, memory);
            }
            match index.search(&query, &ctx)? {
                Some(MemMatches::Ranked(ranked)) => {
                    let entries: Vec<FtsEntry> = ranked.into_iter().map(FtsEntry::from).collect();
                    ReservedEntries::from_plugin_results(entries, memory)
                }
                _ => Err(declined(column)),
            }
        })
    }

    #[cfg(test)]
    fn materialize_rows_sorted(
        &self,
        results: &[(u64, Option<Vec<u32>>, f32)],
    ) -> DataFusionResult<Vec<RecordBatch>> {
        let entries: Vec<FtsEntry> = results
            .iter()
            .map(|(pos, doc_index, score)| FtsEntry {
                row_position: *pos,
                doc_index: doc_index.clone(),
                score: *score,
            })
            .collect();
        let indexes = match &self.source {
            FtsIndexSource::Maintained(indexes) => Some(indexes.clone()),
            FtsIndexSource::Deferred(_) => None,
        };
        let needs_pk_dedup = self
            .pk_columns
            .as_ref()
            .is_some_and(|cols| !cols.is_empty())
            && self.max_readable_row.is_some()
            && !indexes
                .as_ref()
                .is_some_and(|idx| idx.has_pk_index() && !idx.pk_has_overrides());
        let pk_dedup_indexes = if needs_pk_dedup {
            indexes.filter(|idx| idx.has_pk_index())
        } else {
            None
        };
        let mut state = ActiveStreamState {
            batch_store: self.batch_store.clone(),
            batch_ranges: self.batch_ranges.clone(),
            readable_count: self.readable_count,
            output_schema: self.output_schema.clone(),
            projection: self.projection.clone(),
            with_row_id: self.with_row_id,
            with_doc_index: self.with_doc_index,
            has_prepared_blob: self.has_prepared_blob,
            filter: self.filter.clone(),
            pk_columns: self.pk_columns.clone(),
            max_readable_row: self.max_readable_row,
            pk_dedup_indexes,
            _transient_res: None,
            memory: None,
            results: ReservedEntries::unaccounted(entries),
            cursor: 0,
            remaining_limit: self.query.limit,
            newest_pk_positions: None,
            needs_pk_dedup,
        };
        let mut batches = Vec::new();
        while state.cursor < state.results.len() && state.remaining_limit != Some(0) {
            let chunk_rows = state.target_chunk_rows();
            if let Some(batch) = state.next_chunk(chunk_rows)? {
                batches.push(batch);
            }
        }
        Ok(batches)
    }
}

struct ActiveStreamState {
    batch_store: Arc<BatchStore>,
    batch_ranges: Vec<BatchRange>,
    readable_count: usize,
    output_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    with_row_id: bool,
    with_doc_index: bool,
    has_prepared_blob: bool,
    filter: Option<PhysicalExprRef>,
    pk_columns: Option<Vec<String>>,
    max_readable_row: Option<u64>,
    pk_dedup_indexes: Option<Arc<IndexStore>>,
    _transient_res: Option<MemoryReservation>,
    memory: Option<Arc<FtsSearchMemory>>,
    results: ReservedEntries,
    cursor: usize,
    remaining_limit: Option<usize>,
    newest_pk_positions: Option<(HashSet<u64>, Option<MemoryReservation>)>,
    needs_pk_dedup: bool,
}

impl ActiveStreamState {
    fn target_chunk_rows(&self) -> usize {
        let remaining_hits = self.results.len().saturating_sub(self.cursor);
        let target = if self.memory.is_some() {
            if self.filter.is_none() && !self.needs_pk_dedup {
                self.remaining_limit
                    .unwrap_or(BOUNDED_MATERIALIZE_CHUNK_ROWS)
                    .clamp(1, BOUNDED_MATERIALIZE_CHUNK_ROWS)
            } else {
                // Use a larger initial chunk when filtering or PK-deduping so
                // selective predicates do not pay tiny-chunk overhead under
                // ample finite pools; the chunk-halving loop still shrinks
                // cleanly down to 1 row when headroom is tight.
                self.remaining_limit
                    .unwrap_or(BOUNDED_MATERIALIZE_CHUNK_ROWS)
                    .clamp(256, BOUNDED_MATERIALIZE_CHUNK_ROWS)
            }
        } else if self.filter.is_none() && !self.needs_pk_dedup {
            self.remaining_limit
                .unwrap_or(UNBOUNDED_MATERIALIZE_CHUNK_ROWS)
                .clamp(1, UNBOUNDED_MATERIALIZE_CHUNK_ROWS)
        } else {
            self.remaining_limit
                .unwrap_or(UNBOUNDED_MATERIALIZE_CHUNK_ROWS)
                .clamp(
                    UNBOUNDED_FILTERED_MIN_CHUNK_ROWS,
                    UNBOUNDED_MATERIALIZE_CHUNK_ROWS,
                )
        };
        target.min(remaining_hits).max(1)
    }

    fn next_chunk(&mut self, initial_chunk_rows: usize) -> DataFusionResult<Option<RecordBatch>> {
        let remaining_hits = self.results.len().saturating_sub(self.cursor);
        if remaining_hits == 0 || self.remaining_limit == Some(0) {
            return Ok(None);
        }

        let mut chunk_rows = initial_chunk_rows.min(remaining_hits).max(1);

        loop {
            let slice = &self.results.rows()[self.cursor..self.cursor + chunk_rows];
            let mut row_indices = Vec::with_capacity(slice.len());
            let mut chunk_scores = Vec::with_capacity(slice.len());
            let mut chunk_positions = Vec::with_capacity(slice.len());
            let mut chunk_doc_indices = Vec::with_capacity(slice.len());
            let mut batch_indices: HashMap<usize, usize> = HashMap::new();
            let mut raw_batches: Vec<RecordBatch> = Vec::new();
            let mut doc_idx_bytes = 0usize;

            for entry in slice {
                if let Some(batch_range) =
                    find_batch_range(&self.batch_ranges, entry.row_position as usize)
                    && let Some(stored) = self.batch_store.get(batch_range.batch_id)
                {
                    let batch_index = match batch_indices.entry(batch_range.batch_id) {
                        Entry::Occupied(e) => *e.get(),
                        Entry::Vacant(e) => {
                            let idx = raw_batches.len();
                            raw_batches.push(stored.data.clone());
                            *e.insert(idx)
                        }
                    };
                    row_indices
                        .push((batch_index, entry.row_position as usize - batch_range.start));
                    chunk_scores.push(entry.score);
                    chunk_positions.push(entry.row_position);
                    if let Some(ref coords) = entry.doc_index {
                        doc_idx_bytes = checked_add(
                            doc_idx_bytes,
                            checked_mul(
                                coords.len(),
                                std::mem::size_of::<u32>(),
                                "FTS chunk doc_index",
                            )?,
                            "FTS chunk doc_index total",
                        )?;
                    }
                    chunk_doc_indices.push(entry.doc_index.clone());
                }
            }

            let Some(first_batch) = raw_batches.first() else {
                self.cursor += chunk_rows;
                return Ok(None);
            };
            let raw_refs: Vec<&RecordBatch> = raw_batches.iter().collect();
            let meta_bytes = checked_add(
                checked_mul(
                    row_indices.len(),
                    std::mem::size_of::<(usize, usize)>()
                        + std::mem::size_of::<f32>()
                        + std::mem::size_of::<u64>()
                        + std::mem::size_of::<Option<Vec<u32>>>(),
                    "FTS chunk metadata",
                )?,
                doc_idx_bytes,
                "FTS chunk metadata total",
            )?;

            // Step 1: Pre-admit `interleave_batches` BEFORE allocating; halve
            // `chunk_rows` if a bounded chunk exceeds the current pool headroom.
            let chunk_res = if let Some(mem) = self.memory.as_ref() {
                let interleave_est = estimate_interleave_bytes(&raw_refs, &row_indices)?;
                let total_est = checked_add(interleave_est, meta_bytes, "FTS chunk interleave")?;
                let res = mem.reservation();
                if let Err(err) = res.try_grow(total_est) {
                    if chunk_rows > 1 {
                        chunk_rows = (chunk_rows / 2).max(1);
                        continue;
                    }
                    return Err(err);
                }
                Some(res)
            } else {
                None
            };

            let raw_chunk = if first_batch.num_columns() == 0 {
                RecordBatch::try_new_with_options(
                    first_batch.schema(),
                    Vec::new(),
                    &RecordBatchOptions::new().with_row_count(Some(row_indices.len())),
                )?
            } else {
                interleave_batches(&raw_batches, &row_indices)?
            };
            drop(raw_batches);

            // Step 2: Chunk-level prepared-blob descriptor conversion (skipped
            // completely when the memtable schema has no prepared blob columns).
            let data_batch = if self.has_prepared_blob {
                let blob_res = if let Some(mem) = self.memory.as_ref() {
                    let blob_est = estimate_prepared_blob_descriptor_bytes(&raw_chunk);
                    let res = mem.reservation();
                    if let Err(err) = res.try_grow(blob_est) {
                        drop(raw_chunk);
                        drop(chunk_res);
                        if chunk_rows > 1 {
                            chunk_rows = (chunk_rows / 2).max(1);
                            continue;
                        }
                        return Err(err);
                    }
                    Some(res)
                } else {
                    None
                };
                let converted = scan_record_batch(&raw_chunk)?;
                drop(raw_chunk);
                drop(blob_res);
                if let Some(res) = chunk_res.as_ref() {
                    let actual = checked_add(
                        columns_retained_bytes(converted.columns()),
                        meta_bytes,
                        "FTS chunk post-blob size",
                    )?;
                    if let Err(err) = res.try_resize(actual) {
                        drop(converted);
                        drop(chunk_res);
                        if chunk_rows > 1 {
                            chunk_rows = (chunk_rows / 2).max(1);
                            continue;
                        }
                        return Err(err);
                    }
                }
                converted
            } else {
                if let Some(res) = chunk_res.as_ref() {
                    let actual = checked_add(
                        columns_retained_bytes(raw_chunk.columns()),
                        meta_bytes,
                        "FTS chunk materialized size",
                    )?;
                    if let Err(err) = res.try_resize(actual) {
                        drop(raw_chunk);
                        drop(chunk_res);
                        if chunk_rows > 1 {
                            chunk_rows = (chunk_rows / 2).max(1);
                            continue;
                        }
                        return Err(err);
                    }
                }
                raw_chunk
            };
            let source_schema = data_batch.schema();

            // Step 3: Conservative prefilter admission & evaluation.
            let (mut final_columns, mut scores, mut positions, mut doc_indices) =
                if let Some(ref predicate) = self.filter {
                    let filter_res = if let Some(mem) = self.memory.as_ref() {
                        // Structural rejections (disallowed/custom UDFs) fail immediately here.
                        let pred_est = estimate_predicate_scratch_bytes(&data_batch, predicate)?;
                        let res = mem.reservation();
                        if let Err(err) = res.try_grow(pred_est) {
                            drop(data_batch);
                            drop(chunk_res);
                            if chunk_rows > 1 {
                                chunk_rows = (chunk_rows / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                        Some(res)
                    } else {
                        None
                    };

                    let mask = predicate
                        .evaluate(&data_batch)?
                        .into_array(data_batch.num_rows())?;
                    let mask = mask
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .ok_or_else(|| {
                            DataFusionError::Internal(
                                "FTS prefilter predicate did not evaluate to boolean".to_string(),
                            )
                        })?;
                    let filtered_columns = data_batch
                        .columns()
                        .iter()
                        .map(|c| arrow_select::filter::filter(c.as_ref(), mask))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let filtered_scores: Vec<f32> = chunk_scores
                        .into_iter()
                        .zip(mask.iter())
                        .filter_map(|(s, keep)| keep.unwrap_or(false).then_some(s))
                        .collect();
                    let filtered_positions: Vec<u64> = chunk_positions
                        .into_iter()
                        .zip(mask.iter())
                        .filter_map(|(p, keep)| keep.unwrap_or(false).then_some(p))
                        .collect();
                    let filtered_doc_indices: Vec<Option<Vec<u32>>> = chunk_doc_indices
                        .into_iter()
                        .zip(mask.iter())
                        .filter_map(|(index, keep)| keep.unwrap_or(false).then_some(index))
                        .collect();
                    drop(data_batch);
                    drop(filter_res);
                    if let Some(res) = chunk_res.as_ref() {
                        let cols_bytes = columns_retained_bytes(&filtered_columns);
                        if let Err(err) = res.try_resize(cols_bytes) {
                            drop(filtered_columns);
                            drop(chunk_res);
                            if chunk_rows > 1 {
                                chunk_rows = (chunk_rows / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                    }
                    (
                        filtered_columns,
                        filtered_scores,
                        filtered_positions,
                        filtered_doc_indices,
                    )
                } else {
                    let cols = data_batch.columns().to_vec();
                    drop(data_batch);
                    (cols, chunk_scores, chunk_positions, chunk_doc_indices)
                };

            if scores.is_empty() {
                self.cursor += chunk_rows;
                return Ok(None);
            }

            // Step 4: PK recency deduplication.
            if self.needs_pk_dedup {
                let Some(pk_columns) = self.pk_columns.as_deref() else {
                    unreachable!("needs_pk_dedup requires non-empty pk_columns");
                };
                let Some(max_readable_row) = self.max_readable_row else {
                    unreachable!("needs_pk_dedup requires max_readable_row");
                };

                if self.pk_dedup_indexes.is_none() && self.newest_pk_positions.is_none() {
                    let pk_res = self.memory.as_ref().map(|m| m.reservation());
                    let newest = newest_pk_positions_with_memory(
                        &self.batch_store,
                        pk_columns,
                        self.readable_count,
                        max_readable_row,
                        pk_res.as_ref(),
                    )?;
                    self.newest_pk_positions = Some((newest, pk_res));
                }

                let pk_batch = RecordBatch::try_new_with_options(
                    source_schema.clone(),
                    final_columns,
                    &RecordBatchOptions::new().with_row_count(Some(scores.len())),
                )?;
                let mut pk_key_oom: Option<DataFusionError> = None;
                let keep = if let Some((ref newest, _)) = self.newest_pk_positions {
                    positions
                        .iter()
                        .map(|pos| newest.contains(pos))
                        .collect::<Vec<_>>()
                } else {
                    let pk_indices = resolve_pk_indices(&pk_batch, pk_columns)?;
                    let indexes = self
                        .pk_dedup_indexes
                        .as_ref()
                        .expect("pk_dedup_indexes present when newest_pk_positions is None");
                    let mut keep = Vec::with_capacity(pk_batch.num_rows());
                    let key_res = self.memory.as_ref().map(|m| m.reservation());
                    let is_composite = pk_indices.len() > 1;
                    for (row, &pos) in positions.iter().enumerate().take(pk_batch.num_rows()) {
                        if let Some(res) = key_res.as_ref() {
                            let mut key_est = checked_mul(
                                pk_indices.len(),
                                std::mem::size_of::<ScalarValue>(),
                                "FTS PK recency key",
                            )?;
                            let mut encoded_est = if is_composite { 16usize } else { 0usize };
                            for &col in &pk_indices {
                                let array = pk_batch.column(col).as_ref();
                                key_est = checked_add(
                                    key_est,
                                    scalar_var_heap_bytes_at(array, row),
                                    "FTS PK recency key cell",
                                )?;
                                if is_composite {
                                    encoded_est = checked_add(
                                        encoded_est,
                                        encoded_value_upper_bound(array, row),
                                        "FTS PK composite encoded key",
                                    )?;
                                }
                            }
                            let total_key_est =
                                checked_add(key_est, encoded_est, "FTS PK recency total key")?;
                            if let Err(err) = res.try_resize(total_key_est) {
                                pk_key_oom = Some(err);
                                break;
                            }
                        }
                        let values: Vec<ScalarValue> = pk_indices
                            .iter()
                            .map(|&col| ScalarValue::try_from_array(pk_batch.column(col), row))
                            .collect::<DataFusionResult<_>>()?;
                        let is_newest = indexes.pk_is_newest(&values, pos, max_readable_row);
                        if let Some(res) = key_res.as_ref() {
                            res.free();
                        }
                        keep.push(is_newest);
                    }
                    drop(key_res);
                    keep
                };
                if let Some(err) = pk_key_oom {
                    drop(pk_batch);
                    drop(chunk_res);
                    if chunk_rows > 1 {
                        chunk_rows = (chunk_rows / 2).max(1);
                        continue;
                    }
                    return Err(err);
                }

                let all_kept = keep.iter().all(|&k| k);
                let any_kept = keep.iter().any(|&k| k);
                if !any_kept {
                    self.cursor += chunk_rows;
                    return Ok(None);
                } else if all_kept {
                    final_columns = pk_batch.columns().to_vec();
                } else {
                    let pk_filter_res = if let Some(mem) = self.memory.as_ref() {
                        let copy_bytes = checked_add(
                            columns_retained_bytes(pk_batch.columns()),
                            checked_add(keep.len().div_ceil(8), 64, "PK filter mask")?,
                            "PK filter copy",
                        )?;
                        let res = mem.reservation();
                        if let Err(err) = res.try_grow(copy_bytes) {
                            drop(pk_batch);
                            drop(chunk_res);
                            if chunk_rows > 1 {
                                chunk_rows = (chunk_rows / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                        Some(res)
                    } else {
                        None
                    };
                    let mask = BooleanArray::from_iter(keep.iter().copied());
                    final_columns = pk_batch
                        .columns()
                        .iter()
                        .map(|c| arrow_select::filter::filter(c.as_ref(), &mask))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    scores = scores
                        .into_iter()
                        .zip(keep.iter())
                        .filter_map(|(s, &k)| k.then_some(s))
                        .collect();
                    positions = positions
                        .into_iter()
                        .zip(keep.iter())
                        .filter_map(|(p, &k)| k.then_some(p))
                        .collect();
                    doc_indices = doc_indices
                        .into_iter()
                        .zip(keep.iter())
                        .filter_map(|(idx, &k)| k.then_some(idx))
                        .collect();
                    drop(pk_batch);
                    drop(pk_filter_res);
                    if let Some(res) = chunk_res.as_ref() {
                        let cols_bytes = columns_retained_bytes(&final_columns);
                        if let Err(err) = res.try_resize(cols_bytes) {
                            drop(final_columns);
                            drop(chunk_res);
                            if chunk_rows > 1 {
                                chunk_rows = (chunk_rows / 2).max(1);
                                continue;
                            }
                            return Err(err);
                        }
                    }
                }
            }

            // Step 5: Apply remaining query limit.
            if let Some(rem) = self.remaining_limit
                && scores.len() > rem
            {
                final_columns = final_columns
                    .into_iter()
                    .map(|column| column.slice(0, rem))
                    .collect();
                scores.truncate(rem);
                positions.truncate(rem);
                doc_indices.truncate(rem);
            }

            let n_hits = scores.len();

            // Step 6: Pre-admit output synthetic columns (`_doc_index`, `_score`,
            // `_rowid`) and any nested-struct projection narrowing before allocating.
            let out_res = if let Some(mem) = self.memory.as_ref() {
                let mut out_est = checked_mul(n_hits, std::mem::size_of::<f32>(), "score column")?;
                if self.with_row_id {
                    out_est = checked_add(
                        out_est,
                        checked_mul(n_hits, std::mem::size_of::<u64>(), "rowid column")?,
                        "output with rowid",
                    )?;
                }
                if self.with_doc_index {
                    let coord_elems = doc_indices.iter().try_fold(0usize, |acc, idx| {
                        checked_add(
                            acc,
                            idx.as_ref().map_or(0, Vec::len),
                            "doc_index list elements",
                        )
                    })?;
                    let doc_bytes = checked_add(
                        checked_mul(n_hits + 1, std::mem::size_of::<i32>(), "doc_index offsets")?,
                        checked_mul(coord_elems, std::mem::size_of::<u32>(), "doc_index values")?,
                        "doc_index column",
                    )?;
                    out_est = checked_add(out_est, doc_bytes, "output with doc_index")?;
                }
                if let Some(ref proj_indices) = self.projection {
                    let source_fields = source_schema.fields();
                    for &i in proj_indices {
                        let field = &source_fields[i];
                        if let Ok(target) = self.output_schema.field_with_name(field.name())
                            && target.data_type() != field.data_type()
                        {
                            out_est = checked_add(
                                out_est,
                                columns_retained_bytes(&final_columns[i..=i]),
                                "nested struct projection",
                            )?;
                        }
                    }
                }
                let res = mem.reservation();
                if let Err(err) = res.try_grow(out_est) {
                    drop(final_columns);
                    drop(chunk_res);
                    if chunk_rows > 1 {
                        chunk_rows = (chunk_rows / 2).max(1);
                        continue;
                    }
                    return Err(err);
                }
                Some(res)
            } else {
                None
            };

            if self.with_doc_index {
                let mut builder = ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
                    "item",
                    DataType::UInt32,
                    false,
                ));
                for doc_index in doc_indices {
                    let doc_index = doc_index.ok_or_else(|| {
                        DataFusionError::Internal(
                            "element-document FTS result is missing its document coordinate"
                                .to_string(),
                        )
                    })?;
                    builder.values().append_slice(&doc_index);
                    builder.append(true);
                }
                final_columns.push(Arc::new(builder.finish()));
            }

            final_columns.push(Arc::new(Float32Array::from(scores)));

            let mut projected_columns: Vec<ArrayRef> =
                if let Some(ref proj_indices) = self.projection {
                    let mut projected = take_projected_columns(
                        &final_columns,
                        source_schema.fields(),
                        proj_indices,
                        self.output_schema.as_ref(),
                        n_hits,
                    )?;
                    if self.with_doc_index {
                        projected.push(final_columns[final_columns.len() - 2].clone());
                    }
                    projected.push(final_columns.last().unwrap().clone());
                    projected
                } else {
                    final_columns
                };

            if self.with_row_id {
                projected_columns.push(Arc::new(UInt64Array::from(positions)));
            }

            let batch = RecordBatch::try_new_with_options(
                self.output_schema.clone(),
                projected_columns,
                &RecordBatchOptions::new().with_row_count(Some(n_hits)),
            )?;
            drop(out_res);
            drop(chunk_res);

            self.cursor += chunk_rows;
            if let Some(ref mut rem) = self.remaining_limit {
                *rem = rem.saturating_sub(n_hits);
            }
            return Ok(Some(batch));
        }
    }
}

enum StreamState {
    Active(Box<ActiveStreamState>),
    Done,
}

struct ReservedBatchStream {
    output_schema: SchemaRef,
    state: StreamState,
}

impl ReservedBatchStream {
    fn empty(output_schema: SchemaRef) -> Self {
        Self {
            output_schema,
            state: StreamState::Done,
        }
    }

    fn active(state: ActiveStreamState) -> Self {
        Self {
            output_schema: state.output_schema.clone(),
            state: StreamState::Active(Box::new(state)),
        }
    }
}

impl Stream for ReservedBatchStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            let StreamState::Active(active) = &mut self.state else {
                return Poll::Ready(None);
            };
            if active.cursor >= active.results.len() || active.remaining_limit == Some(0) {
                self.state = StreamState::Done;
                return Poll::Ready(None);
            }
            let chunk_rows = active.target_chunk_rows();
            match active.next_chunk(chunk_rows) {
                Ok(Some(batch)) => {
                    if active.cursor >= active.results.len() || active.remaining_limit == Some(0) {
                        // Drop all reservations immediately once the final batch is produced.
                        self.state = StreamState::Done;
                    }
                    return Poll::Ready(Some(Ok(batch)));
                }
                Ok(None) => {
                    // Chunk filtered to zero surviving rows; advance to the next chunk.
                    continue;
                }
                Err(err) => {
                    self.state = StreamState::Done;
                    return Poll::Ready(Some(Err(err)));
                }
            }
        }
    }
}

impl RecordBatchStream for ReservedBatchStream {
    fn schema(&self) -> SchemaRef {
        self.output_schema.clone()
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
            return Err(DataFusionError::Internal(
                "FtsIndexExec does not have children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let memory = FtsSearchMemory::for_pool(context.memory_pool());

        // Validate conservative prefilter allowlist structurally up front under
        // a finite MemoryPool so unsupported/custom expressions fail closed
        // immediately without allocating transient index or chunk buffers.
        if let (Some(predicate), Some(_)) = (self.filter.as_ref(), memory.as_ref())
            && let Some(logical_schema) = self.logical_filter_schema()?
        {
            validate_predicate_admitted(logical_schema.as_ref(), predicate)?;
        }

        if self.max_readable_row.is_none() || self.query.limit == Some(0) {
            return Ok(Box::pin(ReservedBatchStream::empty(
                self.output_schema.clone(),
            )));
        }

        let (indexes, mut transient_res) = match &self.source {
            FtsIndexSource::Maintained(indexes) => (indexes.clone(), None),
            FtsIndexSource::Deferred(spec) => self.build_deferred_store(spec, memory.as_deref())?,
        };

        // Query the index under the task's MemoryPool.
        let (mut visible_results, already_sorted_and_visible) = self
            .query_index_with_memory(&indexes, memory.as_deref())
            .map_err(native_search_error)?;

        if !already_sorted_and_visible {
            // Filter by MVCC visibility in-place.
            if let Some(max_readable) = self.max_readable_row {
                visible_results
                    .rows_mut()
                    .retain(|entry| entry.row_position <= max_readable);
            } else {
                visible_results.rows_mut().clear();
            }
            visible_results.reconcile_doc_index_reservation();
        }

        if visible_results.is_empty() {
            return Ok(Box::pin(ReservedBatchStream::empty(
                self.output_schema.clone(),
            )));
        }

        // Pre-admit full-`n` sort scratch (`slice::sort_by` / driftsort can
        // allocate up to `n * size_of::<FtsEntry>()`).
        if !already_sorted_and_visible && visible_results.len() > 1 {
            let sort_res = if let Some(mem) = memory.as_ref() {
                let sort_bytes = checked_mul(
                    visible_results.len(),
                    std::mem::size_of::<FtsEntry>(),
                    "FTS hit sort scratch",
                )?;
                let res = mem.reservation();
                res.try_grow(sort_bytes)?;
                Some(res)
            } else {
                None
            };
            visible_results.rows_mut().sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            drop(sort_res);
        }

        // Drop the transient index store and release its reservation BEFORE
        // streaming materialization unless PK recency dedup still needs it.
        let needs_pk_dedup = self
            .pk_columns
            .as_ref()
            .is_some_and(|cols| !cols.is_empty())
            && self.max_readable_row.is_some()
            && !(indexes.has_pk_index() && !indexes.pk_has_overrides());
        let pk_dedup_indexes = if needs_pk_dedup && indexes.has_pk_index() {
            Some(indexes)
        } else {
            drop(indexes);
            drop(transient_res.take());
            None
        };

        Ok(Box::pin(ReservedBatchStream::active(ActiveStreamState {
            batch_store: self.batch_store.clone(),
            batch_ranges: self.batch_ranges.clone(),
            readable_count: self.readable_count,
            output_schema: self.output_schema.clone(),
            projection: self.projection.clone(),
            with_row_id: self.with_row_id,
            with_doc_index: self.with_doc_index,
            has_prepared_blob: self.has_prepared_blob,
            filter: self.filter.clone(),
            pk_columns: self.pk_columns.clone(),
            max_readable_row: self.max_readable_row,
            pk_dedup_indexes,
            _transient_res: transient_res,
            memory,
            results: visible_results,
            cursor: 0,
            remaining_limit: self.query.limit,
            newest_pk_positions: None,
            needs_pk_dedup,
        })))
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

        let batches = exec.materialize_rows_sorted(&hits).unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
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

    fn task_ctx_with_pool(
        pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
    ) -> Arc<TaskContext> {
        let runtime = Arc::new(
            datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .build()
                .unwrap(),
        );
        Arc::new(TaskContext::default().with_runtime(runtime))
    }

    fn compile_sql_filter(
        ctx: &datafusion::prelude::SessionContext,
        schema: &Schema,
        sql_predicate: &str,
    ) -> PhysicalExprRef {
        let df_schema = datafusion::common::DFSchema::try_from(schema.clone()).unwrap();
        let state = ctx.state();
        let logical = state
            .create_logical_expr(sql_predicate, &df_schema)
            .unwrap();
        state.create_physical_expr(logical, &df_schema).unwrap()
    }

    #[tokio::test]
    async fn test_limit_none_streaming_all_paths_and_raii_cleanup() {
        use datafusion::execution::memory_pool::{
            GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
        };
        use futures::StreamExt;

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());

        let mut row_offset = 0u64;
        for batch_i in 0..3 {
            // Overlap IDs across batches so PK dedup has real overrides.
            let ids: Vec<i32> = (0..200).map(|j| batch_i * 100 + j).collect();
            let texts: Vec<String> = (0..200)
                .map(|j| format!("hello document payload {} {j} {batch_i}", "p".repeat(1024)))
                .collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(texts)),
                ],
            )
            .unwrap();
            registry.insert(&batch, row_offset).unwrap();
            row_offset += batch.num_rows() as u64;
            batch_store.append(batch).unwrap();
        }
        let indexes = Arc::new(registry);
        let query = FtsQuery::match_query("text", "hello");
        assert!(query.limit.is_none());

        // Path 1: Maintained index, limit == None, tight pool forcing chunk halving.
        let unbounded_exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            3,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let expected_rows: usize = unbounded_exec
            .execute(
                0,
                task_ctx_with_pool(Arc::new(UnboundedMemoryPool::default())),
            )
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(expected_rows, 600);

        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            3,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let mut stream = exec
            .execute(0, task_ctx_with_pool(tight_pool.clone()))
            .unwrap();
        let mut batches = Vec::new();
        while let Some(item) = stream.next().await {
            batches.push(item.unwrap());
        }
        let got_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(got_rows, expected_rows);
        assert!(
            batches.len() > 1,
            "expected multi-chunk streaming under tight pool, got {} batches",
            batches.len()
        );
        // RAII guarantee: reserved() MUST be 0 while exhausted `stream` AND `exec` stay alive!
        assert_eq!(tight_pool.reserved(), 0);
        drop(stream);
        drop(exec);

        // Early drop mid-stream must also release 100% of reservations immediately.
        let early_exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            3,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let mut early_stream = early_exec
            .execute(0, task_ctx_with_pool(tight_pool.clone()))
            .unwrap();
        let first = early_stream.next().await.unwrap().unwrap();
        assert!(first.num_rows() > 0);
        drop(early_stream);
        assert_eq!(tight_pool.reserved(), 0);
        drop(early_exec);

        // Path 2: Deferred transient index, limit == None.
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let resolved_field = crate::index::scalar::inverted::resolve_fts_field(
            &lance_schema,
            "text",
            DocumentGranularity::Row,
        )
        .unwrap();
        let spec = TransientFtsIndexSpec {
            schema: schema.clone(),
            columns: vec![(
                "text".to_string(),
                resolved_field,
                InvertedIndexParams::default(),
            )],
            pk_columns: Vec::new(),
        };
        let deferred_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let deferred_exec = FtsIndexExec::new_deferred(
            batch_store.clone(),
            spec,
            query.clone(),
            3,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let mut deferred_stream = deferred_exec
            .execute(0, task_ctx_with_pool(deferred_pool.clone()))
            .unwrap();
        let mut deferred_rows = 0usize;
        while let Some(item) = deferred_stream.next().await {
            deferred_rows += item.unwrap().num_rows();
        }
        assert_eq!(deferred_rows, expected_rows);
        assert_eq!(deferred_pool.reserved(), 0);
        drop(deferred_stream);
        drop(deferred_exec);

        // Path 3: Maintained index + prefilter + PK dedup, limit == None.
        let session = datafusion::prelude::SessionContext::new();
        let pred = compile_sql_filter(&session, &schema, "id >= 50");
        let dedup_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let dedup_exec = FtsIndexExec::new(batch_store, indexes, query, 3, None, schema, false)
            .unwrap()
            .with_filter(Some(pred))
            .with_pk_columns(Some(vec!["id".to_string()]));
        let mut dedup_stream = dedup_exec
            .execute(0, task_ctx_with_pool(dedup_pool.clone()))
            .unwrap();
        let mut dedup_rows = 0usize;
        while let Some(item) = dedup_stream.next().await {
            dedup_rows += item.unwrap().num_rows();
        }
        // Distinct IDs in 0..400 with id >= 50 => 350 rows.
        assert_eq!(dedup_rows, 350);
        assert_eq!(dedup_pool.reserved(), 0);
        drop(dedup_stream);
        drop(dedup_exec);
    }

    #[tokio::test]
    async fn test_conservative_prefilter_allowlist_and_fail_closed() {
        use arrow_array::builder::{ListBuilder, StringBuilder};
        use datafusion::execution::memory_pool::{
            GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
        };
        use datafusion::logical_expr::{
            ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
        };

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct SpoofedLowerUdf {
            signature: Signature,
        }

        impl ScalarUDFImpl for SpoofedLowerUdf {
            fn name(&self) -> &str {
                "lower"
            }
            fn signature(&self) -> &Signature {
                &self.signature
            }
            fn return_type(&self, _arg_types: &[DataType]) -> DataFusionResult<DataType> {
                Ok(DataType::Utf8)
            }
            fn invoke_with_args(
                &self,
                args: ScalarFunctionArgs,
            ) -> DataFusionResult<ColumnarValue> {
                Ok(args.args[0].clone())
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("tag", DataType::Utf8, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                false,
            ),
        ]));
        let mut list_builder = ListBuilder::new(StringBuilder::new());
        for tags in [&["k1", "k2"][..], &["k2", "k3"][..], &["k1"][..]] {
            for t in tags {
                list_builder.values().append_value(t);
            }
            list_builder.append(true);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "hello one",
                    "hello two",
                    "hello three",
                ])),
                Arc::new(StringArray::from(vec!["Alpha-1", "Beta-2", "Alpha-3"])),
                Arc::new(list_builder.finish()),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());
        registry.insert(&batch, 0).unwrap();
        batch_store.append(batch).unwrap();
        let indexes = Arc::new(registry);
        let query = FtsQuery::match_query("text", "hello");

        let session = datafusion::prelude::SessionContext::new();
        let allowed_sqls = [
            ("id >= 1 AND lower(tag) = 'alpha-1'", 1usize),
            ("split_part(tag, '-', 1) = 'Alpha'", 2),
            ("concat(tag, '_x') = 'Alpha-1_x'", 1),
            ("concat_ws(':', tag, 'end') = 'Beta-2:end'", 1),
            ("tag LIKE 'Alpha%'", 2),
            ("tag IN ('Alpha-1', 'Beta-2')", 2),
            ("tag IN (tag, 'other')", 3),
            ("CAST(id AS VARCHAR) = '2'", 1),
            ("CASE WHEN id = 1 THEN true ELSE false END", 1),
            ("md5(tag) IS NOT NULL", 3),
            ("array_has(tags, 'k1')", 2),
        ];

        for (sql, expected) in allowed_sqls {
            let pred = compile_sql_filter(&session, &schema, sql);
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let exec = FtsIndexExec::new(
                batch_store.clone(),
                indexes.clone(),
                query.clone(),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(pred));
            let batches: Vec<RecordBatch> = exec
                .execute(0, task_ctx_with_pool(pool.clone()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let count: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(count, expected, "allowed predicate failed: {sql}");
            assert_eq!(pool.reserved(), 0, "leaked reservation for: {sql}");
        }

        let disallowed_sqls = [
            "repeat(tag, 4) = 'Alpha-1Alpha-1Alpha-1Alpha-1'",
            "array_to_string(tags, ',') = 'k1,k2'",
            "regexp_match(tag, 'Alpha') IS NOT NULL",
            "tag LIKE tag",
        ];

        for sql in disallowed_sqls {
            let pred = compile_sql_filter(&session, &schema, sql);
            // Finite pool MUST fail closed with ResourcesExhausted.
            let finite_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
            let exec_finite = FtsIndexExec::new(
                batch_store.clone(),
                indexes.clone(),
                query.clone(),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(pred.clone()));
            let err = match exec_finite.execute(0, task_ctx_with_pool(finite_pool.clone())) {
                Err(e) => e,
                Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
            };
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted for disallowed '{sql}', got {err:?}"
            );
            assert_eq!(finite_pool.reserved(), 0);

            // UnboundedMemoryPool MUST remain unrestricted and succeed.
            let exec_unbounded = FtsIndexExec::new(
                batch_store.clone(),
                indexes.clone(),
                query.clone(),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(pred));
            let ok = exec_unbounded
                .execute(
                    0,
                    task_ctx_with_pool(Arc::new(UnboundedMemoryPool::default())),
                )
                .unwrap()
                .try_collect::<Vec<_>>()
                .await;
            assert!(ok.is_ok(), "unbounded pool should allow '{sql}': {ok:?}");
        }

        // Spoofed custom UDF named "lower" MUST fail closed under finite MemoryPool.
        let spoof_session = datafusion::prelude::SessionContext::new();
        spoof_session.register_udf(ScalarUDF::new_from_impl(SpoofedLowerUdf {
            signature: Signature::exact(vec![DataType::Utf8], Volatility::Immutable),
        }));
        let spoof_pred = compile_sql_filter(&spoof_session, &schema, "lower(tag) = 'Alpha-1'");
        let finite_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let exec_spoof = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap()
        .with_filter(Some(spoof_pred.clone()));
        let err = match exec_spoof.execute(0, task_ctx_with_pool(finite_pool.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "spoofed custom UDF named 'lower' must be rejected, got {err:?}"
        );
        assert_eq!(finite_pool.reserved(), 0);

        let exec_spoof_unbounded =
            FtsIndexExec::new(batch_store, indexes, query, 1, None, schema, false)
                .unwrap()
                .with_filter(Some(spoof_pred));
        let rows: usize = exec_spoof_unbounded
            .execute(
                0,
                task_ctx_with_pool(Arc::new(UnboundedMemoryPool::default())),
            )
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 1);
    }

    #[tokio::test]
    async fn test_dictionary_interleave_and_nested_list_dictionary_accounting() {
        use arrow_array::DictionaryArray;
        use arrow_array::builder::ListBuilder;
        use arrow_array::types::Int32Type;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        // Top-level Dictionary across 2 batches (1 hit each, 256 KiB dict per batch).
        let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("cat", dict_dt.clone(), false),
        ]));
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());

        for b in 0..2 {
            let dict_vals: Vec<String> = (0..256)
                .map(|i| format!("b{b}_v{i}_{}", "x".repeat(1024)))
                .collect();
            let dict = DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0, 1]),
                Arc::new(StringArray::from(dict_vals)),
            )
            .unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![b * 10, b * 10 + 1])),
                    Arc::new(StringArray::from(vec!["needle match", "other row"])),
                    Arc::new(dict),
                ],
            )
            .unwrap();
            registry.insert(&batch, (b * 2) as u64).unwrap();
            batch_store.append(batch).unwrap();
        }
        let indexes = Arc::new(registry);
        let query = FtsQuery::match_query("text", "needle");

        // Tight pool (128 KiB) cannot cover 2x 512 KiB dictionary merge/fallback workspace.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            2,
            None,
            schema.clone(),
            false,
        )
        .unwrap();
        let err = exec
            .execute(0, task_ctx_with_pool(tight.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight.reserved(), 0);

        // Ample pool succeeds with zero leak.
        let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
        let rows: usize = exec
            .execute(0, task_ctx_with_pool(ample.clone()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 2);
        assert_eq!(ample.reserved(), 0);

        // Nested List<Dictionary<Int32, Utf8>> selected child cardinality check.
        let nested_schema = Arc::new(Schema::new(vec![Field::new(
            "nested",
            DataType::List(Arc::new(Field::new("item", dict_dt, true))),
            false,
        )]));
        let mut lb =
            ListBuilder::new(arrow_array::builder::StringDictionaryBuilder::<Int32Type>::new());
        // Row 0 has 1 element; Row 1 has 4,000 elements.
        lb.values().append_value("tiny");
        lb.append(true);
        for _ in 0..4000 {
            lb.values().append_value("tiny");
        }
        lb.append(true);
        let nested_batch =
            RecordBatch::try_new(nested_schema, vec![Arc::new(lb.finish())]).unwrap();
        let small_est = estimate_interleave_bytes(&[&nested_batch], &[(0, 0)]).unwrap();
        let large_est = estimate_interleave_bytes(&[&nested_batch], &[(0, 1)]).unwrap();
        assert!(
            large_est > small_est + 40_000,
            "nested List<Dictionary> estimate must scale with selected child elements: small={small_est}, large={large_est}"
        );
    }

    #[tokio::test]
    async fn test_prepared_blob_chunk_level_conversion_and_uri_doubling() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let mut blob_builder = crate::blob::BlobDescriptorArrayBuilder::new("blob");
        let uri_1k = format!("_blobs/{}", "u".repeat(1024));
        let mut ids = Vec::with_capacity(1000);
        let mut texts = Vec::with_capacity(1000);
        for i in 0..1000i32 {
            ids.push(i);
            texts.push(if i == 777 {
                "unique_needle_token".to_string()
            } else {
                "background filler".to_string()
            });
            blob_builder
                .push(crate::blob::BlobDescriptor::Managed {
                    base_id: None,
                    uri: uri_1k.clone(),
                    offset: i as u64,
                    size: 16,
                })
                .unwrap();
        }
        let (blob_field, blob_array) = blob_builder.finish().unwrap().into_parts();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
            blob_field,
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
                blob_array,
            ],
        )
        .unwrap();

        let output_schema =
            crate::dataset::blob::prepared_blob_batch_to_descriptors(&batch.slice(0, 1))
                .unwrap()
                .schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());
        registry.insert(&batch, 0).unwrap();
        batch_store.append(batch).unwrap();
        let indexes = Arc::new(registry);
        let query = FtsQuery::match_query("text", "unique_needle_token");

        // Modest pool (256 KiB << whole-batch 3 MiB URI doubling) MUST succeed
        // because conversion runs only on the 1-row interleaved chunk!
        let modest: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let exec = FtsIndexExec::new(
            batch_store.clone(),
            indexes.clone(),
            query.clone(),
            1,
            None,
            output_schema,
            false,
        )
        .unwrap();
        let batches: Vec<RecordBatch> = exec
            .execute(0, task_ctx_with_pool(modest.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 1);
        assert_eq!(modest.reserved(), 0);

        // Ultra-tight pool (2 KiB < 3x 1 KiB URI doubling for 1 hit) MUST fail closed.
        let tiny: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024));
        let err = match exec.execute(0, task_ctx_with_pool(tiny.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tiny.reserved(), 0);
    }

    #[tokio::test]
    async fn test_deferred_transient_build_oom_and_parity() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".to_string(), 1, "text".to_string());
        for i in 0..4 {
            let batch = create_test_batch(&schema, i * 10);
            registry.insert(&batch, (i * 3) as u64).unwrap();
            batch_store.append(batch).unwrap();
        }
        let indexes = Arc::new(registry);
        // Use no limit so all matching documents (including equal-BM25 ties)
        // are compared deterministically against the maintained index.
        let query = FtsQuery::match_query("text", "hello").with_limit(None);

        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let resolved_field = crate::index::scalar::inverted::resolve_fts_field(
            &lance_schema,
            "text",
            DocumentGranularity::Row,
        )
        .unwrap();
        let spec = TransientFtsIndexSpec {
            schema: schema.clone(),
            columns: vec![(
                "text".to_string(),
                resolved_field,
                InvertedIndexParams::default(),
            )],
            pk_columns: Vec::new(),
        };

        let deferred = FtsIndexExec::new_deferred(
            batch_store.clone(),
            spec,
            query.clone(),
            4,
            None,
            schema.clone(),
            false,
        )
        .unwrap();

        // Tight pool fails closed cleanly during deferred transient build with zero leak.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024));
        let err = match deferred.execute(0, task_ctx_with_pool(tight.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight.reserved(), 0);

        // Ample pool matches maintained index exactly and releases all memory.
        let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
        let deferred_batches: Vec<RecordBatch> = deferred
            .execute(0, task_ctx_with_pool(ample.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(ample.reserved(), 0);

        let maintained =
            FtsIndexExec::new(batch_store, indexes, query, 4, None, schema, false).unwrap();
        let maintained_batches: Vec<RecordBatch> = maintained
            .execute(0, task_ctx_with_pool(ample.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(ample.reserved(), 0);

        let collect_sorted_id_scores = |bs: &[RecordBatch]| -> Vec<(i32, u32)> {
            let mut out: Vec<(i32, u32)> = bs
                .iter()
                .flat_map(|b| {
                    let ids = b["id"].as_primitive::<arrow::datatypes::Int32Type>();
                    let scores = b[SCORE_COLUMN].as_primitive::<arrow::datatypes::Float32Type>();
                    (0..b.num_rows()).map(move |i| (ids.value(i), scores.value(i).to_bits()))
                })
                .collect();
            out.sort_unstable();
            out
        };
        assert_eq!(
            collect_sorted_id_scores(&deferred_batches),
            collect_sorted_id_scores(&maintained_batches)
        );
    }

    #[test]
    fn test_dictionary_interleave_charges_source_selection_masks() {
        use arrow_array::{DictionaryArray, types::Int32Type};

        // Two independently encoded 1,000,000-row batches with a 2-value dictionary
        // string column and only 1 selected hit each: arrow-select's
        // `interleave_dictionaries` allocates a selection bitmask sized to each
        // source `dictionary.len()` (~125 KiB per batch = ~250 KiB total).
        let n_rows = 1_000_000usize;
        let dict_schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            false,
        )]));
        let keys_a = Int32Array::from(vec![0i32; n_rows]);
        let vals_a = StringArray::from(vec!["a", "b"]);
        let dict_a = DictionaryArray::<Int32Type>::try_new(keys_a, Arc::new(vals_a)).unwrap();
        let batch_a = RecordBatch::try_new(dict_schema.clone(), vec![Arc::new(dict_a)]).unwrap();

        let keys_b = Int32Array::from(vec![1i32; n_rows]);
        let vals_b = StringArray::from(vec!["c", "d"]);
        let dict_b = DictionaryArray::<Int32Type>::try_new(keys_b, Arc::new(vals_b)).unwrap();
        let batch_b = RecordBatch::try_new(dict_schema, vec![Arc::new(dict_b)]).unwrap();

        let est = estimate_interleave_bytes(&[&batch_a, &batch_b], &[(0, 0), (1, 0)]).unwrap();
        let expected_selection_masks = 2 * n_rows.div_ceil(8);
        assert!(
            est >= expected_selection_masks,
            "dictionary interleave estimate ({est}) must cover source selection masks (>= {expected_selection_masks})"
        );
    }

    #[test]
    fn test_udf_concat_ws_separator_repetitions_and_scalar_broadcast() {
        use datafusion::common::DFSchema;
        use datafusion::prelude::SessionContext;

        let n_rows = 64usize;
        let wide_sep = "S".repeat(512);
        let schema = Arc::new(Schema::new(vec![
            Field::new("sep", DataType::Utf8, false),
            Field::new("a", DataType::Utf8, false),
            Field::new("b", DataType::Utf8, false),
            Field::new("c", DataType::Utf8, false),
            Field::new("d", DataType::Utf8, false),
            Field::new("e", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![wide_sep.as_str(); n_rows])),
                Arc::new(StringArray::from(vec!["x"; n_rows])),
                Arc::new(StringArray::from(vec!["y"; n_rows])),
                Arc::new(StringArray::from(vec!["z"; n_rows])),
                Arc::new(StringArray::from(vec!["w"; n_rows])),
                Arc::new(StringArray::from(vec!["v"; n_rows])),
            ],
        )
        .unwrap();
        let df_schema = DFSchema::try_from(schema.as_ref().clone()).unwrap();
        let ctx = SessionContext::new();

        // `concat_ws(sep, a, b, c, d, e)` repeats `sep` 4 times (`args.len() - 2 = 4`).
        let concat_ws_2 = ctx
            .create_physical_expr(
                ctx.parse_sql_expr("character_length(concat_ws(sep, a, b)) > 0", &df_schema)
                    .unwrap(),
                &df_schema,
            )
            .unwrap();
        let concat_ws_5 = ctx
            .create_physical_expr(
                ctx.parse_sql_expr(
                    "character_length(concat_ws(sep, a, b, c, d, e)) > 0",
                    &df_schema,
                )
                .unwrap(),
                &df_schema,
            )
            .unwrap();
        let est_2 = estimate_predicate_scratch_bytes(&batch, &concat_ws_2).unwrap();
        let est_5 = estimate_predicate_scratch_bytes(&batch, &concat_ws_5).unwrap();
        let extra_sep_bytes = 3 * n_rows * 512;
        assert!(
            est_5 >= est_2 + extra_sep_bytes,
            "concat_ws must charge (args.len() - 2) separator repetitions: est_2={est_2}, est_5={est_5}"
        );

        // `strpos(large_literal, a)` broadcasts the scalar literal to `n_rows` elements.
        let large_lit = "L".repeat(4096);
        let strpos_sql = format!("strpos('{large_lit}', a) >= 0");
        let strpos_expr = ctx
            .create_physical_expr(
                ctx.parse_sql_expr(&strpos_sql, &df_schema).unwrap(),
                &df_schema,
            )
            .unwrap();
        let strpos_est = estimate_predicate_scratch_bytes(&batch, &strpos_expr).unwrap();
        assert!(
            strpos_est >= n_rows * 4096,
            "strpos(large_literal, col) must charge scalar broadcast (>= {}), got {strpos_est}",
            n_rows * 4096
        );

        // Volatile 0-arg UDFs like `random()` return a per-row Array, so
        // `concat(random(), large_literal)` must treat the output as Array and
        // charge the broadcast of `large_literal` across all `n_rows`.
        let volatile_sql = format!("character_length(concat(random(), '{large_lit}')) > 0");
        let volatile_expr = ctx
            .create_physical_expr(
                ctx.parse_sql_expr(&volatile_sql, &df_schema).unwrap(),
                &df_schema,
            )
            .unwrap();
        let volatile_est = estimate_predicate_scratch_bytes(&batch, &volatile_expr).unwrap();
        assert!(
            volatile_est >= n_rows * 4096,
            "concat(random(), large_literal) must charge volatile array + scalar broadcast (>= {}), got {volatile_est}",
            n_rows * 4096
        );
    }

    #[tokio::test]
    async fn test_chunk_reconciliation_halves_on_utf8view_and_composite_pk() {
        use arrow_array::StringViewArray;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        // Two batches with Utf8View payloads + composite PK overrides. Interleaving
        // rows across both batches retains both source Utf8View data buffers, so
        // post-interleave `StoredBatch::estimate_array_size` exceeds per-row slice
        // size; chunk halving must shrink cleanly instead of failing immediately.
        let schema = Arc::new(Schema::new(vec![
            Field::new("pk1", DataType::Utf8, false),
            Field::new("pk2", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("payload", DataType::Utf8View, false),
        ]));
        let n_per_batch = 16usize;
        let payload_a = "A".repeat(4096);
        let payload_b = "B".repeat(4096);
        let batch0 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    (0..n_per_batch)
                        .map(|i| format!("key_{i:04}"))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    (0..n_per_batch).map(|i| i as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(vec!["needle alpha"; n_per_batch])),
                Arc::new(StringViewArray::from(vec![payload_a.as_str(); n_per_batch])),
            ],
        )
        .unwrap();
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    (0..n_per_batch)
                        .map(|i| format!("key_{i:04}"))
                        .collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    (0..n_per_batch).map(|i| i as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(vec!["needle beta"; n_per_batch])),
                Arc::new(StringViewArray::from(vec![payload_b.as_str(); n_per_batch])),
            ],
        )
        .unwrap();

        let batch_store = Arc::new(BatchStore::with_capacity(4));
        let mut registry = IndexStore::new();
        registry.enable_pk_index(&[("pk1".to_string(), 0), ("pk2".to_string(), 1)]);
        registry.add_fts("text_idx".to_string(), 2, "text".to_string());
        registry.insert(&batch0, 0).unwrap();
        batch_store.append(batch0).unwrap();
        registry.insert(&batch1, n_per_batch as u64).unwrap();
        batch_store.append(batch1).unwrap();
        assert!(registry.pk_has_overrides());

        let exec = FtsIndexExec::new(
            batch_store,
            Arc::new(registry),
            FtsQuery::match_query("text", "needle"),
            2,
            None,
            schema,
            false,
        )
        .unwrap()
        .with_pk_columns(Some(vec!["pk1".to_string(), "pk2".to_string()]));

        // Pool sized so a single-row chunk fits (one 64 KiB view buffer + key),
        // while a full multi-batch chunk forces halving cleanly.
        let bounded: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let batches: Vec<RecordBatch> = exec
            .execute(0, task_ctx_with_pool(bounded.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, n_per_batch);
        assert_eq!(bounded.reserved(), 0);
    }

    #[tokio::test]
    async fn test_deferred_analyzer_construction_bounded_by_memory_pool() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let jieba_params = InvertedIndexParams::default().base_tokenizer("jieba".to_string());
        let jieba_est = TokenizerMemoryProfile::from_params(&jieba_params)
            .analyzer_build_bytes()
            .unwrap();
        assert!(
            jieba_est >= 24 * 1024 * 1024,
            "built-in jieba analyzer_build_bytes must cover dictionary load (>= 24 MiB), got {jieba_est}"
        );

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(4));
        batch_store.append(create_test_batch(&schema, 0)).unwrap();
        batch_store.append(create_test_batch(&schema, 10)).unwrap();
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let resolved_field = crate::index::scalar::inverted::resolve_fts_field(
            &lance_schema,
            "text",
            DocumentGranularity::Row,
        )
        .unwrap();
        let spec = TransientFtsIndexSpec {
            schema: schema.clone(),
            columns: vec![("text".to_string(), resolved_field.clone(), jieba_params)],
            pk_columns: Vec::new(),
        };
        let deferred = FtsIndexExec::new_deferred(
            batch_store.clone(),
            spec,
            FtsQuery::match_query("text", "hello"),
            2,
            None,
            schema.clone(),
            false,
        )
        .unwrap();

        // A 1 MiB pool must reject the deferred Jieba analyzer BEFORE loading
        // the dictionary and leave 0 bytes reserved.
        let small: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let err = match deferred.execute(0, task_ctx_with_pool(small.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted before Jieba dict load, got {err:?}"
        );
        assert_eq!(small.reserved(), 0);

        // Verify an unconditional dictionary-backed analyzer (ICU, >= 4 MiB) is
        // rejected under a tight pool AND keeps its full analyzer reservation
        // held across multi-batch reconciliation until the transient store drops.
        let icu_params = InvertedIndexParams::default().base_tokenizer("icu".to_string());
        let icu_est = TokenizerMemoryProfile::from_params(&icu_params)
            .analyzer_build_bytes()
            .unwrap();
        assert!(
            icu_est >= 4 * 1024 * 1024,
            "ICU analyzer_build_bytes must cover dictionary load (>= 4 MiB), got {icu_est}"
        );
        let icu_spec = TransientFtsIndexSpec {
            schema: schema.clone(),
            columns: vec![("text".to_string(), resolved_field, icu_params)],
            pk_columns: Vec::new(),
        };
        let deferred_icu = FtsIndexExec::new_deferred(
            batch_store,
            icu_spec.clone(),
            FtsQuery::match_query("text", "hello"),
            2,
            None,
            schema,
            false,
        )
        .unwrap();

        let small_icu: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let err = match deferred_icu.execute(0, task_ctx_with_pool(small_icu.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted before ICU dict load, got {err:?}"
        );
        assert_eq!(small_icu.reserved(), 0);

        let ok_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(icu_est + 16 * 1024 * 1024));
        let memory = FtsSearchMemory::for_pool(&ok_pool);
        let (store, transient_res) = deferred_icu
            .build_deferred_store(&icu_spec, memory.as_deref())
            .unwrap();
        let res = transient_res.expect("bounded pool must retain transient reservation");
        assert!(
            res.size() >= icu_est + store.resident_bytes(),
            "batch reconciliation must keep analyzer dictionary bytes reserved: res={} < icu_est={} + resident={}",
            res.size(),
            icu_est,
            store.resident_bytes()
        );
        assert!(
            ok_pool.reserved() >= icu_est,
            "pool.reserved()={} must retain ICU analyzer reservation >= {}",
            ok_pool.reserved(),
            icu_est
        );
        drop(store);
        drop(res);
        assert_eq!(ok_pool.reserved(), 0);

        let batches: Vec<RecordBatch> = deferred_icu
            .execute(0, task_ctx_with_pool(ok_pool.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert!(total_rows > 0, "expected ICU deferred FTS matches");
        assert_eq!(ok_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn test_finite_pool_rejects_regex_prefilter_before_compilation() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let schema = create_test_schema();
        let batch = create_test_batch(&schema, 0);
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        let mut registry = IndexStore::new();
        registry.add_fts("text_idx".into(), 1, "text".into());
        registry.insert(&batch, 0).unwrap();
        batch_store.append(batch.clone()).unwrap();
        let registry = Arc::new(registry);
        let session = datafusion::prelude::SessionContext::new();

        for (sql_filter, expected_unbounded_rows) in [
            (r"text ~ '\w{100}'", 0usize),
            (r"text ~ 'a{100000}'", 0usize),
            (r"text ~* 'hello'", 2usize),
            (r"text LIKE 'X%1______________'", 0usize),
            (r"text ILIKE 'hello%'", 2usize),
        ] {
            let predicate = compile_sql_filter(&session, &schema, sql_filter);
            assert!(
                matches!(
                    validate_predicate_admitted(&schema, &predicate),
                    Err(DataFusionError::ResourcesExhausted(_))
                ),
                "validate_predicate_admitted must reject `{sql_filter}` under finite MemoryPool"
            );
            assert!(
                matches!(
                    estimate_predicate_scratch_bytes(&batch, &predicate),
                    Err(DataFusionError::ResourcesExhausted(_))
                ),
                "estimate_predicate_scratch_bytes must reject `{sql_filter}` under finite MemoryPool"
            );

            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
            let exec = FtsIndexExec::new(
                batch_store.clone(),
                registry.clone(),
                FtsQuery::match_query("text", "hello").with_limit(None),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(predicate.clone()));
            let err = match exec.execute(0, task_ctx_with_pool(pool.clone())) {
                Err(e) => e,
                Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
            };
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted for `{sql_filter}` under 128 KiB pool, got {err:?}"
            );
            assert_eq!(pool.reserved(), 0);

            // Unbounded pool remains unrestricted.
            let unbounded_exec = FtsIndexExec::new(
                batch_store.clone(),
                registry.clone(),
                FtsQuery::match_query("text", "hello").with_limit(None),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(predicate));
            let batches: Vec<RecordBatch> = unbounded_exec
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(
                rows, expected_unbounded_rows,
                "unbounded row count mismatch for `{sql_filter}`"
            );
        }

        // Non-regex LIKE fast paths (`Eq`, `StartsWith`, `EndsWith`, `Contains`)
        // remain admitted and succeed under a tight 128 KiB finite pool.
        for (fast_like, expected_rows) in [
            (r"text LIKE 'hello%'", 2usize),
            (r"text LIKE '%world'", 1usize),
            (r"text LIKE '%hello%'", 2usize),
            (r"text LIKE 'hello world'", 1usize),
        ] {
            let predicate = compile_sql_filter(&session, &schema, fast_like);
            validate_predicate_admitted(&schema, &predicate).unwrap();
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
            let exec = FtsIndexExec::new(
                batch_store.clone(),
                registry.clone(),
                FtsQuery::match_query("text", "hello").with_limit(None),
                1,
                None,
                schema.clone(),
                false,
            )
            .unwrap()
            .with_filter(Some(predicate));
            let batches: Vec<RecordBatch> = exec
                .execute(0, task_ctx_with_pool(pool.clone()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(
                rows, expected_rows,
                "fast-path LIKE row count mismatch for `{fast_like}`"
            );
            assert_eq!(pool.reserved(), 0);
        }

        // Oversized non-regex LIKE literal (> 4 KiB) is rejected, and large
        // string literals in comparisons charge all simultaneous DataFusion
        // evaluation copies (4x literal size) so tight pools reject them.
        let big_like = format!("text LIKE '{}%'", "a".repeat(8 * 1024));
        let big_like_pred = compile_sql_filter(&session, &schema, &big_like);
        assert!(
            matches!(
                validate_predicate_admitted(&schema, &big_like_pred),
                Err(DataFusionError::ResourcesExhausted(_))
            ),
            "oversized LIKE literal must be rejected under finite MemoryPool"
        );

        let big_eq = format!("text = '{}'", "b".repeat(4 * 1024 * 1024));
        let big_eq_pred = compile_sql_filter(&session, &schema, &big_eq);
        let eq_est = estimate_predicate_scratch_bytes(&batch, &big_eq_pred).unwrap();
        assert!(
            eq_est >= 16 * 1024 * 1024,
            "4 MiB literal comparison must reserve all simultaneous copies (>= 16 MiB), got {eq_est}"
        );
        let tight_8m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
        let eq_exec = FtsIndexExec::new(
            batch_store,
            registry,
            FtsQuery::match_query("text", "hello").with_limit(None),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap()
        .with_filter(Some(big_eq_pred));
        let err = match eq_exec.execute(0, task_ctx_with_pool(tight_8m.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted for 4 MiB literal under 8 MiB pool, got {err:?}"
        );
        assert_eq!(tight_8m.reserved(), 0);

        // Scalar-base `CASE` broadcasts its base across `rows` via `into_array(rows)`
        // and may copy it during partial-match filtering; verify 1,024 rows x 64 KiB
        // literal base charges >= 128 MiB and fails closed under a 16 MiB pool.
        let n_case_rows = 1024usize;
        let case_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..n_case_rows as i32)),
                Arc::new(StringArray::from(vec!["hello world"; n_case_rows])),
            ],
        )
        .unwrap();
        let case_sql = format!(
            "CASE '{}' WHEN text THEN true ELSE false END",
            "c".repeat(64 * 1024)
        );
        let case_pred = compile_sql_filter(&session, &schema, &case_sql);
        let case_est = estimate_predicate_scratch_bytes(&case_batch, &case_pred).unwrap();
        assert!(
            case_est >= 128 * 1024 * 1024,
            "scalar-base CASE over 1,024 rows must reserve >= 128 MiB, got {case_est}"
        );
        let case_store = Arc::new(BatchStore::with_capacity(4));
        let mut case_idx = IndexStore::new();
        case_idx.add_fts("text_idx".into(), 1, "text".into());
        case_idx.insert(&case_batch, 0).unwrap();
        case_store.append(case_batch).unwrap();
        let tight_256k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let case_exec = FtsIndexExec::new(
            case_store,
            Arc::new(case_idx),
            FtsQuery::match_query("text", "hello").with_limit(None),
            1,
            None,
            schema,
            false,
        )
        .unwrap()
        .with_filter(Some(case_pred));
        let err = match case_exec.execute(0, task_ctx_with_pool(tight_256k.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted for scalar-base CASE under 256 KiB pool, got {err:?}"
        );
        assert_eq!(tight_256k.reserved(), 0);

        // Under a 4 MiB pool, adaptive chunk halving shrinks chunks so each
        // chunk's broadcast stays within budget and completes cleanly.
        let bounded_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let batches: Vec<RecordBatch> = case_exec
            .execute(0, task_ctx_with_pool(bounded_4m.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(bounded_4m.reserved(), 0);
    }

    #[tokio::test]
    async fn test_direct_physical_expr_broadcast_and_preselection_accounting() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::logical_expr::Operator;
        use datafusion::scalar::ScalarValue;
        use datafusion_physical_expr::expressions::{BinaryExpr, CaseExpr, Column, Literal};

        let schema = create_test_schema();
        let n_rows = 1024usize;
        let big_str = "d".repeat(64 * 1024);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..n_rows as i32)),
                Arc::new(StringArray::from(vec!["hello world"; n_rows])),
            ],
        )
        .unwrap();
        let store = Arc::new(BatchStore::with_capacity(4));
        let mut idx = IndexStore::new();
        idx.add_fts("text_idx".into(), 1, "text".into());
        idx.insert(&batch, 0).unwrap();
        store.append(batch.clone()).unwrap();
        let idx = Arc::new(idx);

        // 1) Scalar-only searched CASE (no optimizer folding):
        //    `CASE WHEN true THEN '<64 KiB>' ELSE '' END = text`
        let searched_case: PhysicalExprRef = Arc::new(
            CaseExpr::try_new(
                None,
                vec![(
                    Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                    Arc::new(Literal::new(ScalarValue::Utf8(Some(big_str.clone())))),
                )],
                Some(Arc::new(Literal::new(ScalarValue::Utf8(Some(
                    String::new(),
                ))))),
            )
            .unwrap(),
        );
        let searched_case_pred: PhysicalExprRef = Arc::new(BinaryExpr::new(
            searched_case,
            Operator::Eq,
            Arc::new(Column::new("text", 1)),
        ));
        let sc_est = estimate_predicate_scratch_bytes(&batch, &searched_case_pred).unwrap();
        assert!(
            sc_est >= 128 * 1024 * 1024,
            "scalar-only searched CASE over 1,024 rows must reserve >= 128 MiB, got {sc_est}"
        );
        let sc_exec = FtsIndexExec::new(
            store.clone(),
            idx.clone(),
            FtsQuery::match_query("text", "hello").with_limit(None),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap()
        .with_filter(Some(searched_case_pred));
        let tight_256k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let err = match sc_exec.execute(0, task_ctx_with_pool(tight_256k.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight_256k.reserved(), 0);
        let bounded_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let batches: Vec<RecordBatch> = sc_exec
            .execute(0, task_ctx_with_pool(bounded_4m.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(bounded_4m.reserved(), 0);

        // 2) Scalar string concatenation (no optimizer folding):
        //    `('<64 KiB>' || 'x') = text`
        let scalar_concat: PhysicalExprRef = Arc::new(BinaryExpr::new(
            Arc::new(Literal::new(ScalarValue::Utf8(Some(big_str)))),
            Operator::StringConcat,
            Arc::new(Literal::new(ScalarValue::Utf8(Some("x".to_string())))),
        ));
        let concat_pred: PhysicalExprRef = Arc::new(BinaryExpr::new(
            scalar_concat,
            Operator::Eq,
            Arc::new(Column::new("text", 1)),
        ));
        let cc_est = estimate_predicate_scratch_bytes(&batch, &concat_pred).unwrap();
        assert!(
            cc_est >= 192 * 1024 * 1024,
            "scalar StringConcat over 1,024 rows must reserve broadcast + output (>= 192 MiB), got {cc_est}"
        );
        let cc_exec = FtsIndexExec::new(
            store,
            idx,
            FtsQuery::match_query("text", "hello").with_limit(None),
            1,
            None,
            schema.clone(),
            false,
        )
        .unwrap()
        .with_filter(Some(concat_pred));
        let tight_256k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let err = match cc_exec.execute(0, task_ctx_with_pool(tight_256k.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight_256k.reserved(), 0);
        let bounded_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let batches: Vec<RecordBatch> = cc_exec
            .execute(0, task_ctx_with_pool(bounded_4m.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(bounded_4m.reserved(), 0);

        // 3) Nested AND preselection over wide payload rows:
        //    `id >= 0 AND (id >= 1 AND id >= 2)` retains overlapping
        //    `selection_batch` copies in `BinaryExpr::evaluate`.
        let wide_rows = 64usize;
        let wide_payload = format!("hello {}", "w".repeat(64 * 1024));
        let wide_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..wide_rows as i32)),
                Arc::new(StringArray::from(vec![wide_payload.as_str(); wide_rows])),
            ],
        )
        .unwrap();
        let wide_store = Arc::new(BatchStore::with_capacity(4));
        let mut wide_idx = IndexStore::new();
        wide_idx.add_fts("text_idx".into(), 1, "text".into());
        wide_idx.insert(&wide_batch, 0).unwrap();
        wide_store.append(wide_batch.clone()).unwrap();

        let cmp = |n: i32| -> PhysicalExprRef {
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::GtEq,
                Arc::new(Literal::new(ScalarValue::Int32(Some(n)))),
            ))
        };
        let nested_and: PhysicalExprRef = Arc::new(BinaryExpr::new(
            cmp(0),
            Operator::And,
            Arc::new(BinaryExpr::new(cmp(1), Operator::And, cmp(2))),
        ));
        let single_batch_bytes = wide_rows * wide_payload.len();
        let and_est = estimate_predicate_scratch_bytes(&wide_batch, &nested_and).unwrap();
        assert!(
            and_est >= single_batch_bytes * 3,
            "nested AND preselection must reserve >= 3x wide batch ({} B), got {and_est}",
            single_batch_bytes * 3
        );
        let and_exec = FtsIndexExec::new(
            wide_store,
            Arc::new(wide_idx),
            FtsQuery::match_query("text", "hello").with_limit(None),
            1,
            None,
            schema,
            false,
        )
        .unwrap()
        .with_filter(Some(nested_and));
        let tight_128k: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let err = match and_exec.execute(0, task_ctx_with_pool(tight_128k.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        assert_eq!(tight_128k.reserved(), 0);
        let bounded_4m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let batches: Vec<RecordBatch> = and_exec
            .execute(0, task_ctx_with_pool(bounded_4m.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            wide_rows - 2
        );
        assert_eq!(bounded_4m.reserved(), 0);
    }

    #[tokio::test]
    async fn test_deferred_large_custom_stop_words_rejected_before_copy() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

        let schema = create_test_schema();
        let batch_store = Arc::new(BatchStore::with_capacity(10));
        batch_store.append(create_test_batch(&schema, 0)).unwrap();
        batch_store.append(create_test_batch(&schema, 10)).unwrap();
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let resolved = crate::index::scalar::inverted::resolve_fts_field(
            &lance_schema,
            "text",
            DocumentGranularity::Row,
        )
        .unwrap();
        let params = InvertedIndexParams::default()
            .remove_stop_words(true)
            .custom_stop_words(Some(vec!["x".repeat(4 * 1024 * 1024)]));
        let config_bytes = params.build_configuration_bytes().unwrap();
        assert!(config_bytes > 64 * 1024 * 1024);
        assert_eq!(
            TokenizerMemoryProfile::from_params(&params)
                .analyzer_build_bytes()
                .unwrap(),
            config_bytes
        );

        let spec = TransientFtsIndexSpec {
            schema: schema.clone(),
            columns: vec![("text".into(), resolved, params)],
            pk_columns: vec![],
        };
        let exec = FtsIndexExec::new_deferred(
            batch_store,
            spec.clone(),
            FtsQuery::match_query("text", "hello").with_limit(None),
            2,
            None,
            schema,
            false,
        )
        .unwrap();

        // A 256 KiB pool must reject the 4 MiB custom stop-word configuration
        // BEFORE copying or building the analyzer, leaving 0 bytes reserved.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let err = match exec.execute(0, task_ctx_with_pool(tight.clone())) {
            Err(e) => e,
            Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        };
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted for 4 MiB custom stop words under 256 KiB pool, got {err:?}"
        );
        assert_eq!(tight.reserved(), 0);

        // Under an ample pool, multi-batch reconciliation keeps the full
        // configuration + stop-word reservation held until the transient store drops.
        let ample: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(config_bytes + 16 * 1024 * 1024));
        let memory = FtsSearchMemory::for_pool(&ample);
        let (store, transient_res) = exec.build_deferred_store(&spec, memory.as_deref()).unwrap();
        let res = transient_res.expect("bounded pool must retain transient reservation");
        assert!(
            res.size() >= config_bytes + store.resident_bytes(),
            "batch reconciliation must keep config/stop-word bytes reserved: res={} < config={} + resident={}",
            res.size(),
            config_bytes,
            store.resident_bytes()
        );
        drop(store);
        drop(res);
        assert_eq!(ample.reserved(), 0);

        let batches: Vec<RecordBatch> = exec
            .execute(0, task_ctx_with_pool(ample.clone()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
        assert_eq!(ample.reserved(), 0);
    }
}
