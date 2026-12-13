// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Read shared candidates once, then rank only each query's own candidates.

use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, Float32Array, Int32Array, RecordBatch, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, FieldRef, Schema};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::context::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion_physical_expr::{Distribution, EquivalenceProperties};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::{OnMissing, Schema as LanceSchema, parse_field_path};
use lance_core::utils::futures::FinallyStreamExt;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{ROW_ID, ROW_ID_FIELD};
use lance_datafusion::utils::ExecutionPlanMetricsSetExt;
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::Query;
use lance_io::scheduler::IoStats;
use tracing::{Instrument, trace_span};

use crate::dataset::{Dataset, ProjectionRequest};
use crate::index::vector::utils::get_vector_type;
use crate::io::exec::filtered_read::{FilteredReadExec, FilteredReadOptions, coalesce_batches};
use crate::io::exec::utils::{InstrumentedRecordBatchStreamAdapter, IoMetrics};
use crate::{Error, Result};

use super::{
    ANNIvfBatchExec, BatchKnnCandidate, BatchKnnExtra, KNNVectorDistanceExec, QUERY_INDEX_COL,
    knn_empty_result_schema, would_enter_heap,
};

/// Limit materialized vectors independently of batch width and refine factor.
/// Scoring gathers at most another chunk's worth of vectors for one query at a
/// time. A single vector wider than the budget is still read on its own.
const VECTOR_BATCH_BYTES: usize = 32 * 1024 * 1024;

/// Group small ANN outputs before deduplicating row IDs. At 768 float32
/// dimensions, 512 distinct candidates fetch 1.5 MiB of vector payload.
/// Larger windows can merge sparse reads across increasingly large gaps.
const CANDIDATE_BATCH_ROWS: usize = 512;

#[derive(Clone)]
pub(super) struct RefinementMetrics {
    vectors_read: Count,
    read_batches: Count,
    row_stream_takes: Count,
    shared_winner_gathers: Count,
    peak_vector_bytes: Count,
    vector_bytes: Arc<RefinementVectorBytes>,
    io_stats: IoStats,
    io_metrics: IoMetrics,
}

#[derive(Default)]
struct RefinementVectorBytes {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl RefinementMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            vectors_read: metrics.new_count("refine_vectors_read", partition),
            read_batches: metrics.new_count("refine_read_batches", partition),
            row_stream_takes: metrics.new_count("refine_row_stream_takes", partition),
            shared_winner_gathers: metrics.new_count("refine_shared_winner_gathers", partition),
            peak_vector_bytes: metrics.new_count("refine_peak_vector_bytes", partition),
            vector_bytes: Arc::new(RefinementVectorBytes::default()),
            io_stats: IoStats::new(),
            io_metrics: IoMetrics::new(metrics, partition),
        }
    }

    fn flush_io(&self) {
        self.io_metrics.record_stats(self.io_stats.snapshot());
    }

    fn charge_vector_bytes(&self, bytes: usize) -> VectorBytesCharge {
        let live = self.vector_bytes.live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let previous = self.vector_bytes.peak.fetch_max(live, Ordering::Relaxed);
        if live > previous {
            self.peak_vector_bytes.add(live - previous);
        }
        VectorBytesCharge {
            counters: self.vector_bytes.clone(),
            bytes,
        }
    }
}

struct VectorBytesCharge {
    counters: Arc<RefinementVectorBytes>,
    bytes: usize,
}

impl Drop for VectorBytesCharge {
    fn drop(&mut self) {
        self.counters.live.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

// Move the entire take into scoring. A running CPU task can finish after its
// awaiting future is dropped, so the charge follows the arrays into that task.
struct RefinementTake {
    vectors: ArrayRef,
    retained_root: Option<ArrayRef>,
    row_ids: UInt64Array,
    _charge: VectorBytesCharge,
}

#[derive(Clone)]
pub(super) struct ChunkRefiner {
    node: Arc<BatchRefineExec>,
    stats: RefinementMetrics,
    row_stream: Option<RowStreamTake>,
}

#[derive(Clone)]
struct RowStreamTake {
    context: Arc<TaskContext>,
    options: FilteredReadOptions,
    key_schema: Arc<Schema>,
}

impl ChunkRefiner {
    fn for_quantized_execution(
        node: Arc<BatchRefineExec>,
        stats: RefinementMetrics,
        context: Arc<TaskContext>,
    ) -> Result<Self> {
        let version = node
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format();
        let row_stream = if version == ConcreteFileVersion::V1 {
            None
        } else {
            let projection = node
                .dataset
                .empty_projection()
                .union_column(&node.query.column, OnMissing::Error)?
                .with_row_id();
            Some(RowStreamTake {
                context,
                options: FilteredReadOptions::new(projection),
                key_schema: Arc::new(Schema::new(vec![ROW_ID_FIELD.clone()])),
            })
        };
        Ok(Self {
            node,
            stats,
            row_stream,
        })
    }

    pub(super) fn schema(&self) -> Arc<Schema> {
        self.node.schema()
    }

    pub(super) fn has_row_stream(&self) -> bool {
        self.row_stream.is_some()
    }

    pub(super) fn reservation(&self, candidate_count: usize) -> usize {
        // The take and gather can coexist. Include space for the projected
        // root, row IDs, and nested buffers, and isolate oversized takes.
        self.node
            .rows_per_take
            .min(candidate_count)
            .saturating_mul(self.node.vector_row_bytes)
            .saturating_mul(2)
            .clamp(1, EXACT_WORK_BYTES)
    }

    pub(super) async fn refine(
        &self,
        batch: RecordBatch,
        query_range: Range<usize>,
    ) -> DataFusionResult<RecordBatch> {
        if batch.num_rows() == 0 {
            return Ok(RecordBatch::new_empty(self.schema()));
        }
        Ok(self
            .node
            .clone()
            .refine(stream::iter([Ok(batch)]), query_range, self.stats.clone())
            .await?)
    }

    pub(super) async fn refine_query(
        &self,
        row_ids: &UInt64Array,
        query_index: usize,
    ) -> DataFusionResult<RecordBatch> {
        if row_ids.is_empty() {
            return Ok(RecordBatch::new_empty(self.schema()));
        }
        if row_ids.null_count() != 0 {
            return Err(
                Error::internal("Batch refinement input has NULL candidate identity").into(),
            );
        }
        let mut sorted = row_ids.values().to_vec();
        trace_span!("refine_sort_candidate_ids").in_scope(|| sorted.sort_unstable());
        if sorted.len() <= self.node.rows_per_take
            && sorted.windows(2).all(|pair| pair[0] != pair[1])
        {
            return Ok(self
                .node
                .refine_single_take(sorted, query_index, &self.stats, self.row_stream.as_ref())
                .await?);
        }
        // The shared path preserves multiplicity for repeated candidates and
        // uses the same bounded storage for queries spanning several takes.
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(QUERY_INDEX_COL, DataType::Int32, false),
                Field::new(ROW_ID, DataType::UInt64, true),
            ])),
            vec![
                Arc::new(Int32Array::from_value(query_index as i32, row_ids.len())),
                Arc::new(row_ids.clone()),
            ],
        )?;
        self.refine(batch, query_index..query_index + 1).await
    }
}

pub(super) const EXACT_WORK_BYTES: usize = VECTOR_BATCH_BYTES * 2;

#[derive(Debug)]
pub struct BatchRefineExec {
    dataset: Arc<Dataset>,
    input: Arc<dyn ExecutionPlan>,
    query: Query,
    query_count: usize,
    rows_per_take: usize,
    vector_row_bytes: usize,
    query_chunks: bool,
    projection: Arc<LanceSchema>,
    retained_root: Option<FieldRef>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl BatchRefineExec {
    pub(crate) fn try_new(
        dataset: Arc<Dataset>,
        input: Arc<dyn ExecutionPlan>,
        query: Query,
        query_count: usize,
    ) -> Result<Self> {
        if query_count == 0 || query.k == 0 || !query.key.len().is_multiple_of(query_count) {
            return Err(Error::invalid_input(format!(
                "Batch refinement requires positive k and a key divisible by query_count: k={}, key_length={}, query_count={query_count}",
                query.k,
                query.key.len()
            )));
        }
        let (vector_type, element_type) = get_vector_type(dataset.schema(), &query.column)?;
        let DataType::FixedSizeList(_, dim) = vector_type else {
            return Err(Error::invalid_input(format!(
                "Batch refinement requires fixed-size vectors, got {vector_type} for '{}'",
                query.column
            )));
        };
        let width = element_type.primitive_width().ok_or_else(|| {
            Error::invalid_input(format!(
                "Batch refinement requires primitive vector elements, got {element_type}"
            ))
        })?;
        let row_bytes = (dim as usize)
            .checked_mul(width)
            .and_then(|bytes| bytes.checked_add(1))
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Vector byte size overflows: dimension={dim}, element_width={width}"
                ))
            })?;
        if dim <= 0 || query.key.len() / query_count != dim as usize || query.metric_type.is_none()
        {
            return Err(Error::invalid_input(format!(
                "Invalid batch refinement query: dimension={dim}, key_length={}, query_count={query_count}, metric={:?}",
                query.key.len(),
                query.metric_type
            )));
        }
        for (name, expected) in [
            (ROW_ID, DataType::UInt64),
            (QUERY_INDEX_COL, DataType::Int32),
        ] {
            let schema = input.schema();
            let field = schema.field_with_name(name)?;
            if field.data_type() != &expected {
                return Err(Error::invalid_input(format!(
                    "Batch refinement requires {name}: {expected}, got {}",
                    field.data_type()
                )));
            }
        }
        let projection = dataset
            .schema()
            .project_preserve_system_columns(&[query.column.as_str(), ROW_ID])?;
        let vector_row_bytes = row_bytes
            .saturating_add(128)
            .saturating_add(parse_field_path(&query.column)?.len().saturating_mul(32));
        Ok(Self {
            dataset,
            input,
            query,
            query_count,
            rows_per_take: (VECTOR_BATCH_BYTES / row_bytes).max(1),
            vector_row_bytes,
            query_chunks: false,
            projection: Arc::new(projection),
            retained_root: None,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(knn_empty_result_schema(true)),
                Partitioning::RoundRobinBatch(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// The query this node refines against: the caller's `k`, refine factor and
    /// exact-distance bounds, not the widened candidate query of its input.
    pub fn query(&self) -> &Query {
        &self.query
    }

    /// Rebuild this node with a different per-query `k`.
    ///
    /// Only the refined cut moves: a caller widening the result past
    /// `k * refine_factor` must also widen the input's candidate count, or the
    /// refine has no more candidates to keep.
    pub fn with_k(&self, k: usize) -> Result<Self> {
        let mut query = self.query.clone();
        query.k = k;
        let mut node = Self::try_new(
            self.dataset.clone(),
            self.input.clone(),
            query,
            self.query_count,
        )?;
        node.rows_per_take = self.rows_per_take;
        if self.query_chunks {
            node = node.with_query_chunks(self.retained_root.is_some())?;
        }
        Ok(node)
    }

    pub(crate) fn retained_bytes_per_query(
        schema: &LanceSchema,
        query: &Query,
    ) -> Result<Option<usize>> {
        let (vector_type, element_type) = get_vector_type(schema, &query.column)?;
        let DataType::FixedSizeList(_, dim) = vector_type else {
            return Ok(None);
        };
        let Some(width) = element_type.primitive_width() else {
            return Ok(None);
        };
        let depth = parse_field_path(&query.column)?.len();
        // One-row Arrow buffers include allocation overhead and ancestor
        // validity. Output assembly overlaps the retained winners.
        Ok((dim as usize)
            .checked_mul(width)
            .and_then(|bytes| bytes.checked_add(512))
            .and_then(|bytes| bytes.checked_add(depth.checked_mul(256)?))
            .and_then(|bytes| bytes.checked_mul(query.k))
            .and_then(|bytes| bytes.checked_mul(2)))
    }

    /// Each input batch owns a disjoint consecutive range of query indices
    /// and holds all ANN candidates for the queries in that range.
    pub(crate) fn with_query_chunks(mut self, retain_vector: bool) -> Result<Self> {
        self.query_chunks = true;
        let result_schema = knn_empty_result_schema(true);
        let mut fields = result_schema.fields().to_vec();
        if retain_vector {
            let root = self
                .projection
                .fields
                .iter()
                .find(|field| field.name != ROW_ID)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "Batch refinement projection is missing vector '{}'",
                        self.query.column
                    ))
                })?;
            let root = Arc::new(Field::from(root));
            fields.push(root.clone());
            self.retained_root = Some(root);
        }
        // The per-query exact path inherits this metadata from its vector take.
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            self.dataset.schema().metadata.clone(),
        ));
        self.properties = Arc::new(
            self.properties
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(schema))
                .with_emission_type(EmissionType::Incremental),
        );
        Ok(self)
    }

    #[tracing::instrument(level = "trace", skip_all, fields(row_count = row_ids.len()))]
    async fn take_vectors(
        &self,
        row_ids: &[u64],
        stats: &RefinementMetrics,
    ) -> Result<RefinementTake> {
        let projection = ProjectionRequest::Schema(self.projection.clone());
        let batch = self
            .dataset
            .take_builder(row_ids, projection)?
            .execute_with_io_stats(Some(stats.io_stats.recorder()))
            .await?;
        self.materialized_take(batch, stats)
    }

    #[tracing::instrument(level = "trace", skip_all, fields(row_count = row_ids.len()))]
    async fn take_vector_stream(
        &self,
        row_ids: Vec<u64>,
        stats: &RefinementMetrics,
        read: &RowStreamTake,
    ) -> Result<RefinementTake> {
        let options = read
            .options
            .clone()
            .with_batch_size(row_ids.len() as u32)
            .with_row_stream_io_stats(stats.io_stats.recorder());
        let keys = RecordBatch::try_new(
            read.key_schema.clone(),
            vec![Arc::new(UInt64Array::from(row_ids))],
        )?;
        let input = MemorySourceConfig::try_new_exec(&[vec![keys]], read.key_schema.clone(), None)?;
        let take = FilteredReadExec::try_new(self.dataset.clone(), options, Some(input))?;
        let mut batches: Vec<_> = take.execute(0, read.context.clone())?.try_collect().await?;
        // The row stream can split a take at decode boundaries. Gather those
        // pieces before exact scoring so positions refer to the whole take.
        let batch = if batches.len() == 1 {
            batches.swap_remove(0)
        } else {
            arrow_select::concat::concat_batches(&take.schema(), &batches)?
        };
        drop(batches);
        stats.row_stream_takes.add(1);
        self.materialized_take(batch, stats)
    }

    fn materialized_take(
        &self,
        batch: RecordBatch,
        stats: &RefinementMetrics,
    ) -> Result<RefinementTake> {
        stats.vectors_read.add(batch.num_rows());
        stats.read_batches.add(1);
        let vectors = KNNVectorDistanceExec::resolve_vector_column(&batch, &self.query.column)?;
        let charge = stats.charge_vector_bytes(vectors.get_array_memory_size());
        let retained_root = self
            .retained_root
            .as_ref()
            .map(|field| {
                batch.column_by_name(field.name()).cloned().ok_or_else(|| {
                    Error::internal(format!(
                        "Batch refinement take missing projected root '{}'",
                        field.name()
                    ))
                })
            })
            .transpose()?;
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::internal("Batch refinement take missing _rowid"))?
            .as_primitive::<UInt64Type>()
            .clone();
        Ok(RefinementTake {
            vectors,
            retained_root,
            row_ids,
            _charge: charge,
        })
    }

    async fn refine_single_take(
        &self,
        row_ids: Vec<u64>,
        query_index: usize,
        stats: &RefinementMetrics,
        row_stream: Option<&RowStreamTake>,
    ) -> Result<RecordBatch> {
        let take = match row_stream {
            Some(read) => self.take_vector_stream(row_ids, stats, read).await?,
            None => self.take_vectors(&row_ids, stats).await?,
        };
        let query = self.query.clone();
        let dim = query.key.len() / self.query_count;
        let schema = self.schema();
        let score_span = trace_span!("refine_exact_score", query_index);
        spawn_cpu(move || {
            let score_guard = score_span.enter();
            let metric = query
                .metric_type
                .ok_or_else(|| Error::internal("Batch refinement metric is missing"))?;
            let key = query.key.slice(query_index * dim, dim);
            let distances = metric.batch(key.as_ref(), take.vectors.as_fixed_size_list())?;
            let mut winners = BinaryHeap::with_capacity(query.k.min(take.row_ids.len()));
            let query_index = query_index as i32;
            for (position, distance) in distances.iter().enumerate() {
                let Some(distance) = distance else { continue };
                if !in_exact_range(&query, distance) {
                    continue;
                }
                // Use the returned identity because a stable-ID take can
                // omit candidates that no longer exist.
                let candidate = BatchKnnCandidate {
                    query_index,
                    distance,
                    row_id: take.row_ids.value(position),
                    extra: BatchKnnExtra::RowIdOnly,
                };
                if winners.len() < query.k {
                    winners.push((candidate, position as u32));
                } else if let Some(mut worst) = winners.peek_mut()
                    && candidate < worst.0
                {
                    *worst = (candidate, position as u32);
                }
            }
            let winners = winners.into_sorted_vec();
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(Int32Array::from_value(query_index, winners.len())),
                Arc::new(Float32Array::from_iter_values(
                    winners.iter().map(|(hit, _)| hit.distance),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    winners.iter().map(|(hit, _)| hit.row_id),
                )),
            ];
            drop(score_guard);
            if let Some(root) = &take.retained_root {
                let _gather = trace_span!(parent: &score_span, "refine_gather_winners").entered();
                let positions = UInt32Array::from_iter_values(winners.iter().map(|(_, pos)| *pos));
                columns.push(arrow_select::take::take(root.as_ref(), &positions, None)?);
            }
            drop(take);
            Ok(RecordBatch::try_new(schema, columns)?)
        })
        .await
    }

    async fn refine(
        self: Arc<Self>,
        mut input: impl futures::Stream<Item = DataFusionResult<RecordBatch>> + Unpin,
        query_range: Range<usize>,
        stats: RefinementMetrics,
    ) -> Result<RecordBatch> {
        let mut heaps = query_range
            .clone()
            .map(|_| BinaryHeap::<BatchKnnCandidate>::new())
            .collect::<Vec<_>>();
        let mut gathered_vectors = None;
        while let Some(batch) = input.next().await {
            let batch = batch?;
            let batch_range = query_range.clone();
            let candidates = spawn_cpu(move || -> Result<Vec<(u64, usize)>> {
                let ids = batch
                    .column_by_name(ROW_ID)
                    .ok_or_else(|| Error::internal("Batch refinement input missing _rowid"))?
                    .as_primitive::<UInt64Type>();
                let queries = batch
                    .column_by_name(QUERY_INDEX_COL)
                    .ok_or_else(|| Error::internal("Batch refinement input missing query_index"))?
                    .as_primitive::<Int32Type>();
                let mut candidates = Vec::with_capacity(batch.num_rows());
                for (id, query) in ids.iter().zip(queries.iter()) {
                    let (Some(id), Some(query)) = (id, query) else {
                        return Err(Error::internal(
                            "Batch refinement input has NULL candidate identity",
                        ));
                    };
                    if query < 0 || !batch_range.contains(&(query as usize)) {
                        return Err(Error::internal(format!(
                            "Candidate query_index={query} is outside the refinement range {batch_range:?}"
                        )));
                    }
                    candidates.push((id, query as usize - batch_range.start));
                }
                candidates.sort_unstable();
                Ok(candidates)
            })
            .instrument(trace_span!("refine_prepare_candidates"))
            .await?;
            let mut offset = 0;
            while offset < candidates.len() {
                let start = offset;
                let mut row_ids =
                    Vec::with_capacity(self.rows_per_take.min(candidates.len() - offset));
                while offset < candidates.len() {
                    let row_id = candidates[offset].0;
                    if row_ids.last() != Some(&row_id) {
                        if row_ids.len() == self.rows_per_take {
                            break;
                        }
                        row_ids.push(row_id);
                    }
                    offset += 1;
                }
                let take = self.take_vectors(&row_ids, &stats).await?;
                let gather_once = self.query_chunks
                    && start == 0
                    && offset == candidates.len()
                    && self.retained_root.is_some();
                let grouping = trace_span!("refine_group_candidates").entered();
                // The ANN prefilter excludes deleted rows. Stable-ID lookup
                // can also omit missing IDs: join by returned identity so an
                // omitted row never shifts a candidate onto another vector.
                let positions: HashMap<u64, u32> = take
                    .row_ids
                    .values()
                    .iter()
                    .enumerate()
                    .map(|(index, id)| (*id, index as u32))
                    .collect();
                let mut groups = vec![Vec::new(); query_range.len()];
                for &(id, query_index) in &candidates[start..offset] {
                    if let Some(&position) = positions.get(&id) {
                        groups[query_index].push(position);
                    }
                }
                drop(grouping);
                let query = self.query.clone();
                let query_count = self.query_count;
                let first_query = query_range.start;
                let rows_per_take = self.rows_per_take;
                (heaps, gathered_vectors) = spawn_cpu(move || -> Result<_> {
                    let scoring = trace_span!("refine_shared_score").entered();
                    let metric = query
                        .metric_type
                        .ok_or_else(|| Error::internal("Batch refinement metric is missing"))?;
                    let dim = query.key.len() / query_count;
                    for (local_index, indices) in groups.into_iter().enumerate() {
                        let query_index = first_query + local_index;
                        if indices.is_empty() {
                            continue;
                        }
                        // Do not score the union against every query: only this
                        // query's original ANN candidates are eligible for top-k.
                        // Repeated candidates within one query must not expand
                        // the scoring buffer beyond the vector read budget.
                        for indices in indices.chunks(rows_per_take) {
                            let indices = UInt32Array::from(indices.to_vec());
                            let selected =
                                arrow_select::take::take(take.vectors.as_ref(), &indices, None)?;
                            let key = query.key.slice(query_index * dim, dim);
                            let distances =
                                metric.batch(key.as_ref(), selected.as_fixed_size_list())?;
                            let heap = &mut heaps[local_index];
                            for (position, distance) in distances.iter().enumerate() {
                                let Some(distance) = distance else { continue };
                                if !in_exact_range(&query, distance) {
                                    continue;
                                }
                                let row_position = indices.value(position);
                                let row_id = take.row_ids.value(row_position as usize);
                                if would_enter_heap(
                                    heap,
                                    query.k,
                                    distance,
                                    row_id,
                                    query_index as i32,
                                ) {
                                    if heap.len() == query.k {
                                        heap.pop();
                                    }
                                    let extra = match &take.retained_root {
                                        Some(_) if gather_once => {
                                            BatchKnnExtra::RetainedVectorPosition(row_position)
                                        }
                                        Some(root) => BatchKnnExtra::RetainedVectorRoot(
                                            KNNVectorDistanceExec::take_vector_row(
                                                root.as_ref(),
                                                row_position,
                                            )?,
                                        ),
                                        None => BatchKnnExtra::RowIdOnly,
                                    };
                                    heap.push(BatchKnnCandidate {
                                        query_index: query_index as i32,
                                        distance,
                                        row_id,
                                        extra,
                                    });
                                }
                            }
                        }
                    }
                    drop(scoring);
                    let vectors = if let Some(root) =
                        take.retained_root.as_ref().filter(|_| gather_once)
                    {
                        let _gather = trace_span!("refine_gather_shared_winners").entered();
                        // This take contains every candidate of the chunk. The
                        // heap winners only need to pin their input positions
                        // until we can gather their projected root together.
                        let mut positions =
                            UInt32Array::builder(heaps.iter().map(BinaryHeap::len).sum());
                        for heap in &heaps {
                            let mut ordered: Vec<_> = heap.iter().collect();
                            ordered.sort_unstable();
                            for hit in ordered {
                                let BatchKnnExtra::RetainedVectorPosition(position) = hit.extra
                                else {
                                    return Err(Error::internal(
                                        "Batch refinement winner is missing its vector position",
                                    ));
                                };
                                positions.append_value(position);
                            }
                        }
                        Some(arrow_select::take::take(
                            root.as_ref(),
                            &positions.finish(),
                            None,
                        )?)
                    } else {
                        None
                    };
                    drop(take);
                    Ok((heaps, vectors))
                })
                .instrument(trace_span!("refine_shared_scoring_job"))
                .await?;
                if gathered_vectors.is_some() {
                    stats.shared_winner_gathers.add(1);
                }
            }
        }
        let mut results = heaps
            .into_iter()
            .flat_map(BinaryHeap::into_vec)
            .collect::<Vec<_>>();
        results.sort_unstable_by(|left, right| {
            left.query_index
                .cmp(&right.query_index)
                .then_with(|| left.cmp(right))
        });
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(
                results
                    .iter()
                    .map(|candidate| candidate.query_index)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float32Array::from(
                results
                    .iter()
                    .map(|candidate| candidate.distance)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                results
                    .iter()
                    .map(|candidate| candidate.row_id)
                    .collect::<Vec<_>>(),
            )),
        ];
        if let Some(field) = &self.retained_root {
            if let Some(vectors) = gathered_vectors {
                columns.push(vectors);
            } else if results.is_empty() {
                columns.push(arrow_array::new_empty_array(field.data_type()));
            } else {
                let rows = results
                    .iter()
                    .map(|candidate| match &candidate.extra {
                        BatchKnnExtra::RetainedVectorRoot(row) => Ok(row.as_ref()),
                        _ => Err(Error::internal(
                            "Batch refinement winner is missing its vector",
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                columns.push(arrow_select::concat::concat(&rows)?);
            }
        }
        Ok(RecordBatch::try_new(self.schema(), columns)?)
    }
}

fn in_exact_range(query: &Query, distance: f32) -> bool {
    !(distance.is_nan()
        || query.lower_bound.is_some_and(|bound| distance < bound)
        || query.upper_bound.is_some_and(|bound| distance >= bound))
}

impl DisplayAs for BatchRefineExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "BatchRefine: query_count={}, k={}, rows_per_take={}",
            self.query_count, self.query.k, self.rows_per_take
        )
    }
}

impl ExecutionPlan for BatchRefineExec {
    fn name(&self) -> &str {
        "BatchRefineExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(format!(
                "BatchRefineExec requires one child, got {}",
                children.len()
            )));
        }
        let input = children.remove(0);
        let mut node = Self::try_new(
            self.dataset.clone(),
            input,
            self.query.clone(),
            self.query_count,
        )?;
        node.rows_per_take = self.rows_per_take;
        if self.query_chunks {
            node = node.with_query_chunks(self.retained_root.is_some())?;
        }
        Ok(Arc::new(node))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let node = Arc::new(Self {
            dataset: self.dataset.clone(),
            input: self.input.clone(),
            query: self.query.clone(),
            query_count: self.query_count,
            rows_per_take: self.rows_per_take,
            vector_row_bytes: self.vector_row_bytes,
            query_chunks: self.query_chunks,
            projection: self.projection.clone(),
            retained_root: self.retained_root.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
        });
        let stats = RefinementMetrics::new(&self.metrics, partition);
        let result_stats = stats.clone();
        let final_stats = stats.clone();
        let result = if self.query_chunks
            && let Some(input) = self.input.downcast_ref::<ANNIvfBatchExec>()
            && input.has_quantized_refinement()
        {
            let refiner = ChunkRefiner::for_quantized_execution(node, stats, context.clone())?;
            input.execute_quantized(partition, context, Some(refiner))?
        } else {
            let input = self.input.execute(partition, context)?;
            if self.query_chunks {
                input
                    .and_then(move |batch| {
                        let refiner = ChunkRefiner {
                            node: node.clone(),
                            stats: stats.clone(),
                            row_stream: None,
                        };
                        async move {
                            if batch.num_rows() == 0 {
                                return Ok(RecordBatch::new_empty(refiner.schema()));
                            }
                            let queries = batch
                                .column_by_name(QUERY_INDEX_COL)
                                .ok_or_else(|| {
                                    Error::internal("Batch refinement input missing query_index")
                                })?
                                .as_primitive::<Int32Type>();
                            let start = queries.value(0);
                            let end = queries.value(queries.len() - 1);
                            if start < 0 || end < start || end as usize >= refiner.node.query_count
                            {
                                return Err(Error::internal(format!(
                                "Invalid refinement query chunk [{start}, {end}] for {} queries",
                                refiner.node.query_count
                            )).into());
                            }
                            refiner
                                .refine(batch, start as usize..end as usize + 1)
                                .await
                        }
                    })
                    .boxed()
            } else {
                let query_range = 0..self.query_count;
                // Per-query ANN plans can emit a separate batch for each query.
                // Only this path shares one set of heaps across the whole stream.
                let input = coalesce_batches(input, CANDIDATE_BATCH_ROWS).boxed();
                stream::once(async move {
                    node.refine(input, query_range, stats)
                        .await
                        .map_err(DataFusionError::from)
                })
                .boxed()
            }
        };
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            self.schema(),
            result
                .inspect(move |_| result_stats.flush_io())
                .finally(move || final_stats.flush_io())
                .boxed(),
            partition,
            &self.metrics,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::record_batch;
    use arrow_array::types::Float32Type;
    use lance_datafusion::utils::{BYTES_READ_METRIC, IOPS_METRIC, REQUESTS_METRIC};
    use lance_datagen::{ArrayGeneratorExt, BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_linalg::distance::DistanceType;
    use rstest::rstest;

    use crate::dataset::WriteParams;
    use crate::io::exec::testing::TestingExec;

    fn io_counts(metrics: &MetricsSet) -> [usize; 3] {
        [IOPS_METRIC, REQUESTS_METRIC, BYTES_READ_METRIC]
            .map(|name| metrics.sum_by_name(name).unwrap().as_usize())
    }

    #[rstest]
    #[case::sequential(false, 23)]
    #[case::overlapping(true, 36)]
    fn test_batch_refine_shared_candidates_peak_take_bytes(
        #[case] overlap: bool,
        #[case] expected_peak: usize,
    ) {
        let metrics = ExecutionPlanMetricsSet::new();
        let stats = RefinementMetrics::new(&metrics, 0);
        assert_eq!(stats.peak_vector_bytes.value(), 0);
        let mut first = Some(stats.charge_vector_bytes(13));
        if !overlap {
            drop(first.take());
        }
        let second = stats.charge_vector_bytes(23);
        assert_eq!(stats.peak_vector_bytes.value(), expected_peak);
        drop(first);
        drop(second);
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 0);
        assert_eq!(stats.peak_vector_bytes.value(), expected_peak);

        let next_execution = RefinementMetrics::new(&metrics, 0);
        assert_eq!(next_execution.peak_vector_bytes.value(), 0);
        let _charge = next_execution.charge_vector_bytes(5);
        assert_eq!(next_execution.peak_vector_bytes.value(), 5);
        assert_eq!(stats.peak_vector_bytes.value(), expected_peak);
    }

    #[tokio::test]
    async fn test_batch_refine_shared_candidates_release_take_bytes() {
        let stats = RefinementMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let failed = || -> Result<()> {
            let _charge = stats.charge_vector_bytes(11);
            Err(Error::internal("failed exact scoring"))
        };
        assert!(
            failed()
                .unwrap_err()
                .to_string()
                .contains("failed exact scoring")
        );
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 0);

        let mut pending = Box::pin(async {
            let _charge = stats.charge_vector_bytes(21);
            futures::future::pending::<()>().await;
        });
        assert!(futures::poll!(&mut pending).is_pending());
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 21);
        drop(pending);
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 0);
        assert_eq!(stats.peak_vector_bytes.value(), 21);

        let (release, wait_for_release) = tokio::sync::oneshot::channel();
        let (complete, wait_for_completion) = tokio::sync::oneshot::channel();
        let mut pending = Box::pin(async {
            let charge = stats.charge_vector_bytes(31);
            tokio::spawn(async move {
                wait_for_release.await.unwrap();
                drop(charge);
                complete.send(()).unwrap();
            })
            .await
            .unwrap();
        });
        assert!(futures::poll!(&mut pending).is_pending());
        drop(pending);
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 31);
        release.send(()).unwrap();
        wait_for_completion.await.unwrap();
        assert_eq!(stats.vector_bytes.live.load(Ordering::Relaxed), 0);
        assert_eq!(stats.peak_vector_bytes.value(), 31);
    }

    #[rstest]
    #[tokio::test]
    async fn test_batch_refine_shared_candidates(
        #[values(1, 100)] rows_per_take: usize,
        #[values(false, true)] stable_row_ids: bool,
        #[values("normal", "deleted", "bounded", "all_null", "empty", "disjoint")] scenario: &str,
        #[values(false, true)] retain_vector: bool,
    ) {
        let nulls = if scenario == "all_null" {
            vec![true; 8]
        } else {
            vec![false, false, false, false, false, false, false, true]
        };
        let data = gen_batch()
            .col(
                "vec",
                array::cycle_vec(
                    array::cycle::<Float32Type>(vec![
                        0.0,
                        2.0,
                        3.0,
                        10.0,
                        15.0,
                        f32::NAN,
                        30.0,
                        0.0,
                    ]),
                    Dimension::from(1),
                )
                .with_nulls(&nulls),
            )
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1));
        let mut dataset = Dataset::write(
            data,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let ids = dataset
            .scan()
            .with_row_id()
            .project::<&str>(&[])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = ids[ROW_ID].as_primitive::<UInt64Type>().values();
        // Both queries share invalid rows. Each also has a better neighbor in
        // the other query's candidates, which must never become eligible.
        let mut candidates = record_batch!(
            (QUERY_INDEX_COL, Int32, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
            (
                ROW_ID,
                UInt64,
                [
                    ids[0], ids[0], ids[2], ids[4], ids[5], ids[7], ids[1], ids[3], ids[6], ids[5],
                    ids[7]
                ]
            )
        )
        .unwrap();
        if scenario == "deleted" {
            dataset.delete("id = 2").await.unwrap();
            // Physical-ID takes require live rows, as guaranteed by the ANN
            // prefilter. Stable-ID takes can additionally omit missing IDs.
            if !stable_row_ids {
                let mask = arrow_array::BooleanArray::from_iter(
                    candidates[ROW_ID]
                        .as_primitive::<UInt64Type>()
                        .iter()
                        .map(|id| id.map(|id| id != ids[2])),
                );
                candidates = arrow_select::filter::filter_record_batch(&candidates, &mask).unwrap();
            }
        }
        if scenario == "disjoint" {
            let mask = arrow_array::BooleanArray::from_iter(
                candidates[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .iter()
                    .map(|id| id.map(|id| id != ids[5] && id != ids[7])),
            );
            candidates = arrow_select::filter::filter_record_batch(&candidates, &mask).unwrap();
        }
        let query = Query {
            column: "vec".to_string(),
            key: Arc::new(Float32Array::from(vec![9.0, 0.0])),
            k: 1,
            lower_bound: (scenario == "bounded").then_some(5.0),
            upper_bound: (scenario == "bounded").then_some(101.0),
            minimum_nprobes: 1,
            maximum_nprobes: Some(1),
            search_effort: 0.5,
            ef: None,
            refine_factor: Some(2),
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 1,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            rq_graph_scoring: Default::default(),
            segment_ef: Default::default(),
        };
        let input = if scenario == "empty" {
            candidates.slice(0, 0)
        } else {
            candidates
        };
        let input_candidates = input.clone();
        // Per-query ANN emits separate batches. Shared rows must still be
        // read once, even when the vector budget forces multiple takes.
        let batches = if retain_vector {
            vec![input]
        } else {
            let split = input[QUERY_INDEX_COL]
                .as_primitive::<Int32Type>()
                .values()
                .partition_point(|&index| index == 0);
            vec![
                input.slice(0, split),
                input.slice(split, input.num_rows() - split),
            ]
        };
        let input = Arc::new(TestingExec::new(batches));
        let mut node = BatchRefineExec::try_new(Arc::new(dataset), input, query, 2).unwrap();
        if retain_vector {
            node = node.with_query_chunks(true).unwrap();
        }
        node.rows_per_take = rows_per_take;
        let node = Arc::new(node);
        let output = node
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .next()
            .await
            .unwrap()
            .unwrap();
        // Query zero includes equal-distance candidates and, when taken
        // separately, exercises the gather-once path after deduplication.
        // Query one retains candidate order through the returned row IDs.
        let refiner = ChunkRefiner::for_quantized_execution(
            node.clone(),
            RefinementMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            Arc::new(TaskContext::default()),
        )
        .unwrap();
        let candidate_rows = input_candidates[ROW_ID].as_primitive::<UInt64Type>();
        let candidate_queries = input_candidates[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        let output_queries = output[QUERY_INDEX_COL].as_primitive::<Int32Type>();
        for query_index in 0..2 {
            let mut ids: Vec<_> = candidate_rows
                .values()
                .iter()
                .zip(candidate_queries.values())
                .filter_map(|(&id, &index)| (index == query_index).then_some(id))
                .collect();
            ids.sort_unstable();
            ids.dedup();
            let expected = arrow_select::filter::filter_record_batch(
                &output,
                &arrow_array::BooleanArray::from_iter(
                    output_queries
                        .values()
                        .iter()
                        .map(|&index| Some(index == query_index)),
                ),
            )
            .unwrap();
            let refined = refiner
                .refine_query(&UInt64Array::from(ids), query_index as usize)
                .await
                .unwrap();
            assert_eq!(refined, expected);
        }
        assert_eq!(
            output.schema().column_with_name("vec").is_some(),
            retain_vector
        );
        assert_eq!(output.schema(), node.schema());
        if matches!(scenario, "empty" | "all_null") {
            assert_eq!(output.num_rows(), 0);
        } else {
            assert_eq!(
                output[QUERY_INDEX_COL].as_primitive::<Int32Type>().values(),
                &[0, 1]
            );
            let expected = [
                ids[if scenario == "deleted" { 4 } else { 2 }],
                ids[if scenario == "bounded" { 3 } else { 1 }],
            ];
            assert_eq!(
                output[ROW_ID].as_primitive::<UInt64Type>().values(),
                &expected
            );
            if retain_vector {
                let vectors = output["vec"].as_fixed_size_list();
                let values = vectors.values().as_primitive::<Float32Type>().values();
                let expected = [
                    if scenario == "deleted" { 15.0 } else { 3.0 },
                    if scenario == "bounded" { 10.0 } else { 2.0 },
                ];
                assert_eq!(values, &expected);
            }
            let distances = [36.0, if scenario == "bounded" { 100.0 } else { 4.0 }];
            assert_eq!(
                output["_distance"].as_primitive::<Float32Type>().values(),
                &distances
            );
        }
        let metrics = node.metrics().unwrap();
        assert_eq!(
            io_counts(&metrics).map(|total| total == 0),
            [scenario == "empty"; 3]
        );
        if scenario == "normal" && rows_per_take == 100 && !stable_row_ids && retain_vector {
            let read = refiner.row_stream.as_ref().unwrap();
            for row_stream in [false, true] {
                let metrics = ExecutionPlanMetricsSet::new();
                let stats = RefinementMetrics::new(&metrics, 0);
                assert_eq!(io_counts(&metrics.clone_inner()), [0; 3]);
                let mut expected = [0; 3];
                let mut previous = [0; 3];
                // The second take touches two fragments and must report a
                // different nonzero delta from the first take.
                for keys in [vec![ids[0]], vec![ids[0], ids[4]]] {
                    let delta = if row_stream {
                        let input = RecordBatch::try_new(
                            read.key_schema.clone(),
                            vec![Arc::new(UInt64Array::from(keys.clone()))],
                        )
                        .unwrap();
                        let source = MemorySourceConfig::try_new_exec(
                            &[vec![input]],
                            read.key_schema.clone(),
                            None,
                        )
                        .unwrap();
                        let reader = FilteredReadExec::try_new(
                            node.dataset.clone(),
                            read.options.clone().with_batch_size(keys.len() as u32),
                            Some(source),
                        )
                        .unwrap();
                        reader
                            .execute(0, read.context.clone())
                            .unwrap()
                            .try_collect::<Vec<_>>()
                            .await
                            .unwrap();
                        let delta = io_counts(&reader.metrics().unwrap());
                        node.take_vector_stream(keys, &stats, read).await.unwrap();
                        delta
                    } else {
                        let recorder = IoStats::new();
                        node.dataset
                            .take_builder(&keys, node.projection.clone())
                            .unwrap()
                            .execute_with_io_stats(Some(recorder.recorder()))
                            .await
                            .unwrap();
                        let snapshot = recorder.snapshot();
                        node.take_vectors(&keys, &stats).await.unwrap();
                        [snapshot.iops, snapshot.requests, snapshot.bytes_read].map(|n| n as usize)
                    };
                    assert!(delta.iter().all(|n| *n > 0));
                    assert_ne!(delta, previous);
                    previous = delta;
                    for (total, delta) in expected.iter_mut().zip(delta) {
                        *total += delta;
                    }
                    for _ in 0..2 {
                        stats.flush_io();
                        assert_eq!(io_counts(&metrics.clone_inner()), expected);
                    }
                }
            }
        }
        let peak = metrics
            .sum_by_name("refine_peak_vector_bytes")
            .unwrap()
            .as_usize();
        assert_eq!(peak == 0, scenario == "empty");
        let read = metrics
            .sum_by_name("refine_vectors_read")
            .unwrap()
            .as_usize();
        assert_eq!(
            read,
            if scenario == "empty" {
                0
            } else if scenario == "deleted" {
                7
            } else if scenario == "disjoint" {
                6
            } else {
                8
            }
        );
        let batches = metrics
            .sum_by_name("refine_read_batches")
            .unwrap()
            .as_usize();
        assert_eq!(
            batches,
            if scenario == "empty" {
                0
            } else {
                let candidates = if scenario == "deleted" && !stable_row_ids {
                    7_usize
                } else if scenario == "disjoint" {
                    6
                } else {
                    8
                };
                candidates.div_ceil(rows_per_take)
            }
        );
    }

    #[tokio::test]
    async fn test_batch_refine_with_k() {
        let data = gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(1)))
            .into_reader_rows(RowCount::from(1), BatchCount::from(1));
        let dataset = Arc::new(Dataset::write(data, "memory://", None).await.unwrap());
        let input = Arc::new(TestingExec::new(vec![
            record_batch!((QUERY_INDEX_COL, Int32, [0]), (ROW_ID, UInt64, [0])).unwrap(),
        ]));
        let query = Query {
            column: "vec".to_string(),
            key: Arc::new(Float32Array::from(vec![0.0])),
            k: 1,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: Some(1),
            search_effort: 0.5,
            ef: None,
            refine_factor: Some(3),
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 1,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            rq_graph_scoring: Default::default(),
            segment_ef: Default::default(),
        };
        let mut node = BatchRefineExec::try_new(dataset, input, query, 1).unwrap();
        node.rows_per_take = 1;

        let widened = node.with_k(2).unwrap();
        assert_eq!(widened.query().k, 2);
        assert_eq!(widened.query().refine_factor, Some(3));
        assert_eq!(widened.rows_per_take, 1);
        assert!(node.with_k(0).is_err());
    }
}
