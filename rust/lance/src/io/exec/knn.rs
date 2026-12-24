// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(test)]
use lance_core::utils::row_addr_remap::RowAddrRemap;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

use arrow::array::{Float32Builder, Int32Builder};
use arrow::datatypes::{Float32Type, UInt32Type, UInt64Type};
use arrow_array::{Array, Float32Array, UInt32Array, UInt64Array};
use arrow_array::{
    ArrayRef, BooleanArray, RecordBatch, StringArray,
    builder::{ListBuilder, UInt32Builder},
    cast::AsArray,
};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::{ScalarValue, tree_node::TreeNodeRecursion};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ChildStats;
use datafusion::physical_plan::PlanProperties;
use datafusion::physical_plan::StatisticsArgs;
use datafusion::physical_plan::expressions::{BinaryExpr, Column, Literal};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, SendableRecordBatchStream,
    Statistics,
};
use datafusion::prelude::SessionConfig;
use datafusion::{common::ColumnStatistics, physical_plan::metrics::ExecutionPlanMetricsSet};
use datafusion::{
    common::stats::Precision,
    physical_plan::execution_plan::{Boundedness, EmissionType},
};
use datafusion::{
    error::{DataFusionError, Result as DataFusionResult},
    physical_plan::metrics::MetricsSet,
};
use datafusion_physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, OrderingRequirements, PhysicalSortExpr,
};
use datafusion_physical_plan::metrics::{BaselineMetrics, Count, Time};
use futures::{Stream, StreamExt, TryFutureExt, TryStreamExt, future, stream};
use itertools::Itertools;
use lance_core::utils::futures::FinallyStreamExt;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_core::{
    ROW_ID_FIELD,
    utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu},
};
use lance_datafusion::exec::DefaultTargetPartitions;
use lance_datafusion::utils::{
    DELTAS_SEARCHED_METRIC, ExecutionPlanMetricsSetExt, FIND_PARTITIONS_ELAPSED_METRIC,
    INDEX_SEGMENTS_SKIPPED_METRIC, PARTITIONS_RANKED_METRIC, PARTITIONS_SEARCHED_METRIC,
};
use lance_index::IndexType;
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::vector::DIST_Q_C_COLUMN;
use lance_index::vector::graph::OrderedFloat;
use lance_index::vector::hnsw::builder::HnswQueryParams;
use lance_index::vector::quantizer::Quantizer;
use lance_index::vector::segment_ef::{SegmentEfPolicy, SegmentRows, segment_efs};
use lance_index::vector::{
    ApproxMode, DIST_COL, INDEX_UUID_COLUMN, PART_ID_COLUMN, PartitionSearchControl, Query,
    VectorIndex, flat::compute_distance,
};
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_arrow;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use tokio::sync::Notify;
use uuid::Uuid;

use crate::dataset::rowids::RowAddrToRowId;
use crate::dataset::{Dataset, ProjectionRequest, TakeBuilder};
use crate::index::DatasetIndexExt;
use crate::index::prefilter::lookup::PreparedRowAddrMask;
use crate::index::prefilter::{DatasetPreFilter, mask_selects_nothing};
use crate::index::vector::details::vector_index_distance_scales;
use crate::index::vector::ivf::VectorQueryContract;
use crate::index::vector::ivf::search_memory::{
    PartitionSearchMemory, SegmentSearchMemory, admit_partitions, with_partition_memory,
    with_search_memory,
};
use crate::index::vector::ivf::v2::{PreparedRqQuantizedQuery, RabitIndex};
use crate::index::vector::utils::{get_vector_type, validate_distance_type_for};
use crate::index::vector::{
    vector_segments_are_address_domain, vector_segments_row_addr_to_row_id,
};
use crate::session::Session;
use crate::session::index_caches::{
    QuantizedRefinementCache, QuantizedRefinementKey, QuantizedRefinementOptions,
    QuantizedRefinementResult, SegmentOwnershipMaskKey,
};
use crate::{Error, Result};
use lance_arrow::*;

use super::utils::{
    IndexMetrics, InstrumentedRecordBatchStreamAdapter, PreFilterMasks, PreFilterSource,
    build_prefilter,
};

pub mod adaptive_probe;
mod batch;
mod batch_probe;
mod batch_quantized;
mod direct_take;
#[cfg(test)]
mod direct_take_tests;
#[cfg(test)]
mod empty_prefilter_tests;
mod refine;
mod topk;
pub use topk::AnnTopK;
pub mod warp;

pub use batch::{ANNIvfBatchExec, new_knn_batch_exec};
pub use batch_quantized::QuantizedBatchOptions;
pub use refine::BatchRefineExec;

use adaptive_probe::{AutoProbePolicy, FilteredProbeBudget};

pub const QUERY_INDEX_COL: &str = "query_index";

pub fn query_index_field() -> Field {
    Field::new(QUERY_INDEX_COL, DataType::Int32, false)
}

pub struct AnnPartitionMetrics {
    index_metrics: IndexMetrics,
    partitions_ranked: Count,
    deltas_searched: Count,
    find_partitions_elapsed: Time,
    baseline_metrics: BaselineMetrics,
}

impl AnnPartitionMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            index_metrics: IndexMetrics::new(metrics, partition),
            partitions_ranked: metrics.new_count(PARTITIONS_RANKED_METRIC, partition),
            deltas_searched: metrics.new_count(DELTAS_SEARCHED_METRIC, partition),
            find_partitions_elapsed: metrics.new_time(FIND_PARTITIONS_ELAPSED_METRIC, partition),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
        }
    }
}

pub struct AnnIndexMetrics {
    index_metrics: IndexMetrics,
    partitions_searched: Count,
    segments_skipped: Count,
    direct_take_rows: Count,
    baseline_metrics: BaselineMetrics,
}

impl AnnIndexMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            index_metrics: IndexMetrics::new(metrics, partition),
            partitions_searched: metrics.new_count(PARTITIONS_SEARCHED_METRIC, partition),
            segments_skipped: metrics.new_count(INDEX_SEGMENTS_SKIPPED_METRIC, partition),
            direct_take_rows: metrics.new_count(direct_take::DIRECT_TAKE_ROWS_METRIC, partition),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
        }
    }

    /// Loads index data under the session's read memory budget; see
    /// [`IndexMetrics::with_read_budget`].
    pub fn with_read_budget(
        mut self,
        session: &Session,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> Self {
        self.index_metrics = self.index_metrics.with_read_budget(session, context);
        self
    }
}

/// Below this centroid-scalar work count (`num_partitions * dim`), finding IVF
/// partitions takes well under ~100us, so running inline avoids CPU-pool
/// wakeup latency (~200-600us on large multi-core hosts).
const INLINE_FIND_PARTITIONS_ELEMENTS: usize = 262_144;

/// Find IVF partitions for `query`, running inline when the centroid work is small
/// and offloading to the CPU pool otherwise.
pub async fn find_partitions_on_cpu(
    index: Arc<dyn VectorIndex>,
    query: Query,
) -> DataFusionResult<(UInt32Array, Float32Array)> {
    if index.total_partitions().saturating_mul(query.key.len()) <= INLINE_FIND_PARTITIONS_ELEMENTS {
        return index
            .find_partitions(&query)
            .map_err(|e| DataFusionError::Execution(format!("Failed to find partitions: {}", e)));
    }
    spawn_cpu(move || index.find_partitions(&query))
        .await
        .map_err(|e| DataFusionError::Execution(format!("Failed to find partitions: {}", e)))
}

/// Apply Lance's adaptive probe policy to `query` given ranked centroid distances.
pub async fn apply_auto_probe_policy(
    query: &mut Query,
    index: &dyn VectorIndex,
    prefilter: &dyn PreFilter,
    segment_prefilter: &dyn PreFilter,
    centroid_distances: &[f32],
) -> DataFusionResult<()> {
    let policy = AutoProbePolicy::from_env(query, index, prefilter, segment_prefilter).await?;
    policy.apply(query, centroid_distances, index.metric_type());
    raise_budget_for_prefilter(
        query,
        index,
        Some(index.num_rows()),
        prefilter,
        segment_prefilter,
        centroid_distances,
    )
    .await
}

/// Raise the initial probe budget the policy gave `query` to what its prefilter
/// asks for, waiting for the prefilter if it can matter.
async fn raise_budget_for_prefilter(
    query: &mut Query,
    index: &dyn VectorIndex,
    index_rows: Option<u64>,
    prefilter: &dyn PreFilter,
    segment_prefilter: &dyn PreFilter,
    centroid_distances: &[f32],
) -> DataFusionResult<()> {
    if let Some(budget) =
        FilteredProbeBudget::from_prefilter(query, index, index_rows, prefilter, segment_prefilter)
            .await?
    {
        budget.apply(query, centroid_distances, index.metric_type());
    }
    Ok(())
}

/// Holds the segments of one search to the contract of the first one opened:
/// merging distances ranked by different metrics or index types would rank
/// part of the data by the wrong one, whichever path left them under one name.
pub fn check_segment_contract(
    first: &mut Option<(Uuid, VectorQueryContract)>,
    uuid: Uuid,
    contract: VectorQueryContract,
) -> Result<()> {
    match first {
        None => {
            *first = Some((uuid, contract));
            Ok(())
        }
        Some((first_uuid, expected)) if *expected != contract => Err(Error::index(format!(
            "vector index segments {first_uuid} ({expected}) and {uuid} ({contract}) cannot \
             answer one search: a search ranks every segment of an index by one metric and \
             index type; replace all segments of the index in one commit"
        ))),
        Some(_) => Ok(()),
    }
}

/// Widen Int8 queries for Float32 index models and normalize cosine queries.
pub fn normalize_query_for_index(index: &dyn VectorIndex, query: Query) -> DataFusionResult<Query> {
    let mut query = query;
    if query.key.data_type() == &DataType::Int8
        && index
            .ivf_model()
            .centroids_array()
            .is_some_and(|centroids| centroids.value_type() == DataType::Float32)
    {
        // Int8 builds train Float32 centroids and quantizers. Widen only the ANN
        // query; exact refinement and unindexed rows still use the Int8 column.
        query.key = cast(query.key.as_ref(), &DataType::Float32)?;
    }
    if index.metric_type() != DistanceType::Cosine {
        return Ok(query);
    }

    let key = normalize_arrow(&query.key)
        .map_err(|e| DataFusionError::Execution(format!("Failed to normalize query: {e}")))?
        .0;
    query.key = key;
    Ok(query)
}

/// Scale candidate distances while forwarding the other columns unchanged.
pub fn scale_distance(plan: Arc<dyn ExecutionPlan>, factor: f32) -> Result<Arc<dyn ExecutionPlan>> {
    if factor == 1.0 {
        return Ok(plan);
    }
    let schema = plan.schema();
    let projections: Vec<(Arc<dyn PhysicalExpr>, String)> = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let column = Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>;
            let expr = if field.name() == DIST_COL {
                Arc::new(BinaryExpr::new(
                    column,
                    Operator::Multiply,
                    Arc::new(Literal::new(ScalarValue::Float32(Some(factor)))),
                )) as Arc<dyn PhysicalExpr>
            } else {
                column
            };
            (expr, field.name().clone())
        })
        .collect();
    Ok(Arc::new(ProjectionExec::try_new(projections, plan)?))
}

/// Normalize a batch query's concatenated key for a cosine index.
///
/// `query.key` holds `query_count` vectors of length `dim` concatenated, so each
/// vector must be normalized **independently** — normalizing the whole buffer
/// would divide every vector by a single global norm that depends on the other
/// queries in the batch, corrupting per-query cosine distances. The
/// same element-type conversion as [`normalize_query_for_index`] applies to
/// non-cosine queries.
pub fn normalize_batch_query_for_index(
    index: &dyn VectorIndex,
    mut query: Query,
    query_count: usize,
    dim: usize,
) -> DataFusionResult<Query> {
    if index.metric_type() != DistanceType::Cosine {
        return normalize_query_for_index(index, query);
    }

    let normalized: Vec<ArrayRef> = (0..query_count)
        .map(|i| {
            normalize_arrow(&query.key.slice(i * dim, dim))
                .map(|(key, _)| key)
                .map_err(|e| DataFusionError::Execution(format!("Failed to normalize query: {e}")))
        })
        .collect::<DataFusionResult<_>>()?;
    let refs: Vec<&dyn Array> = normalized.iter().map(|a| a.as_ref()).collect();
    query.key = arrow_select::concat::concat(&refs).map_err(|e| {
        DataFusionError::Execution(format!("Failed to concat normalized query: {e}"))
    })?;
    Ok(query)
}

/// [ExecutionPlan] compute vector distance from a query vector.
///
/// Preconditions:
/// - `input` schema must contains `query.column`,
/// - The column must be a vector column.
///
/// WARNING: Internal API with no stability guarantees.
#[derive(Debug)]
pub struct KNNVectorDistanceExec {
    /// Inner input node.
    pub input: Arc<dyn ExecutionPlan>,

    /// The vector query to execute.
    pub query: ArrayRef,
    pub is_batch: bool,
    pub query_count: usize,
    pub k: usize,
    pub lower_bound: Option<f32>,
    pub upper_bound: Option<f32>,
    pub column: String,
    pub distance_type: DistanceType,
    retain_vector: bool,

    input_schema: SchemaRef,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,

    metrics: ExecutionPlanMetricsSet,
}

pub struct KnnBatchParams {
    pub is_batch: bool,
    pub query_count: usize,
    pub k: usize,
    pub lower_bound: Option<f32>,
    pub upper_bound: Option<f32>,
    pub distance_type: DistanceType,
    pub retain_vector: bool,
}

struct BatchKnnConfig {
    stored_schema: SchemaRef,
    output_schema: SchemaRef,
    column: String,
    query: ArrayRef,
    query_count: usize,
    k: usize,
    lower_bound: Option<f32>,
    upper_bound: Option<f32>,
    distance_type: DistanceType,
    retain_vector: bool,
}

impl DisplayAs for KNNVectorDistanceExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                if self.is_batch {
                    write!(
                        f,
                        "KNNVectorDistance: queries={}, k={}, metric={}",
                        self.query_count, self.k, self.distance_type,
                    )
                } else {
                    write!(f, "KNNVectorDistance: metric={}", self.distance_type,)
                }
            }
            DisplayFormatType::TreeRender => {
                if self.is_batch {
                    write!(
                        f,
                        "KNNVectorDistance\nqueries={}\nk={}\nmetric={}",
                        self.query_count, self.k, self.distance_type,
                    )
                } else {
                    write!(f, "KNNVectorDistance\nmetric={}", self.distance_type,)
                }
            }
        }
    }
}

impl KNNVectorDistanceExec {
    fn remove_field_path_from_fields(
        fields: &[Arc<Field>],
        path: &[String],
    ) -> DataFusionResult<Vec<Arc<Field>>> {
        if path.is_empty() {
            return Ok(fields.to_vec());
        }
        let mut removed = false;
        let mut new_fields = Vec::with_capacity(fields.len());
        for field in fields {
            if field.name() != &path[0] {
                new_fields.push(field.clone());
                continue;
            }
            removed = true;
            if path.len() == 1 {
                continue;
            }
            match field.data_type() {
                DataType::Struct(children) => {
                    let child_fields = children.iter().cloned().collect::<Vec<_>>();
                    let projected_children =
                        Self::remove_field_path_from_fields(&child_fields, &path[1..])?;
                    if projected_children.is_empty() {
                        continue;
                    }
                    let updated = Field::new(
                        field.name(),
                        DataType::Struct(projected_children.into()),
                        field.is_nullable(),
                    )
                    .with_metadata(field.metadata().clone());
                    new_fields.push(Arc::new(updated));
                }
                _ => {
                    return Err(DataFusionError::Internal(format!(
                        "batch KNN cannot remove nested path '{}': '{}' is not a struct",
                        path.join("."),
                        field.name()
                    )));
                }
            }
        }
        if !removed {
            return Err(DataFusionError::Internal(format!(
                "batch KNN expected vector column '{}' in scan batch schema",
                path.join(".")
            )));
        }
        Ok(new_fields)
    }

    fn remove_vector_from_schema(schema: &Schema, column: &str) -> DataFusionResult<Schema> {
        let path = lance_core::datatypes::parse_field_path(column).map_err(|err| {
            DataFusionError::Internal(format!(
                "batch KNN failed to parse vector column path '{column}': {err}"
            ))
        })?;
        let fields = schema.fields().iter().cloned().collect::<Vec<_>>();
        let updated_fields = Self::remove_field_path_from_fields(&fields, &path)?;
        Ok(Schema::new_with_metadata(
            updated_fields,
            schema.metadata().clone(),
        ))
    }

    fn remove_vector_from_batch(
        batch: &RecordBatch,
        column: &str,
    ) -> DataFusionResult<RecordBatch> {
        let slim_schema = Self::remove_vector_from_schema(batch.schema().as_ref(), column)?;
        batch
            .project_by_schema(&slim_schema)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }

    fn resolve_vector_column(batch: &RecordBatch, column: &str) -> DataFusionResult<ArrayRef> {
        if let Some(col) = batch.column_by_name(column) {
            return Ok(col.clone());
        }
        let parts = lance_core::datatypes::parse_field_path(column).map_err(|e| {
            DataFusionError::Internal(format!(
                "batch KNN failed to parse vector column path '{column}': {e}"
            ))
        })?;
        if parts.is_empty() {
            return Err(DataFusionError::Internal(format!(
                "batch KNN has invalid empty vector column path '{column}'"
            )));
        }
        let mut current = batch.column_by_name(&parts[0]).cloned().ok_or_else(|| {
            DataFusionError::Internal(format!(
                "batch KNN expected vector column '{column}' in scan batch (missing root field '{}')",
                parts[0]
            ))
        })?;
        for part in &parts[1..] {
            let struct_array = current
                .as_any()
                .downcast_ref::<arrow_array::StructArray>()
                .ok_or_else(|| {
                    DataFusionError::Internal(format!(
                        "batch KNN expected struct while resolving '{column}', but parent of '{part}' was not a struct"
                    ))
                })?;
            current = struct_array.column_by_name(part).cloned().ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "batch KNN expected vector column '{column}' in scan batch (missing nested field '{part}')"
                ))
            })?;
        }
        Ok(current)
    }

    /// Create a new [`KNNVectorDistanceExec`] node.
    ///
    /// Returns an error if the preconditions are not met.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        column: &str,
        query: ArrayRef,
        distance_type: DistanceType,
    ) -> Result<Self> {
        Self::try_new_batch(
            input,
            column,
            query,
            KnnBatchParams {
                is_batch: false,
                query_count: 1,
                k: 0,
                lower_bound: None,
                upper_bound: None,
                distance_type,
                retain_vector: false,
            },
        )
    }

    pub(crate) fn try_new_batch(
        input: Arc<dyn ExecutionPlan>,
        column: &str,
        query: ArrayRef,
        params: KnnBatchParams,
    ) -> Result<Self> {
        let KnnBatchParams {
            is_batch,
            query_count,
            k,
            lower_bound,
            upper_bound,
            distance_type,
            retain_vector,
        } = params;
        if query_count == 0 {
            return Err(Error::invalid_input(
                "query_count must be positive for KNN".to_string(),
            ));
        }
        if !query.len().is_multiple_of(query_count) {
            return Err(Error::invalid_input(format!(
                "query length ({}) must be divisible by query_count ({})",
                query.len(),
                query_count
            )));
        }
        if is_batch && k == 0 {
            return Err(Error::invalid_input(
                "k must be positive for batch KNN".to_string(),
            ));
        }

        let mut input_schema = input.schema().as_ref().clone();
        let (_, element_type) = get_vector_type(&(&input_schema).try_into()?, column)?;
        validate_distance_type_for(distance_type, &element_type)?;

        // FlatExec appends a distance column to the input schema. The input
        // may already have a distance column (possibly in the wrong position), so
        // we need to remove it before adding a new one.
        if input_schema.column_with_name(DIST_COL).is_some() {
            input_schema = input_schema.without_column(DIST_COL);
        }
        if is_batch && input_schema.column_with_name(QUERY_INDEX_COL).is_some() {
            return Err(Error::invalid_input(format!(
                "batch KNN cannot run when the input already contains reserved column '{QUERY_INDEX_COL}'"
            )));
        }

        let stored_schema = if is_batch && !retain_vector {
            Arc::new(Self::remove_vector_from_schema(&input_schema, column)?)
        } else {
            Arc::new(input_schema)
        };

        let output_schema = if is_batch {
            stored_schema
                .as_ref()
                .try_with_column_at(0, query_index_field())?
        } else {
            stored_schema.as_ref().clone()
        };
        let output_schema = Arc::new(output_schema.try_with_column(Field::new(
            DIST_COL,
            DataType::Float32,
            true,
        ))?);

        // This node has the same partitioning & boundedness as the input node
        // but it destroys any ordering.
        let properties = if is_batch {
            Arc::new(PlanProperties::new(
                EquivalenceProperties::new(output_schema.clone()),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            ))
        } else {
            Arc::new(
                input
                    .properties()
                    .as_ref()
                    .clone()
                    .with_eq_properties(EquivalenceProperties::new(output_schema.clone())),
            )
        };

        Ok(Self {
            input,
            query,
            is_batch,
            query_count,
            k,
            lower_bound,
            upper_bound,
            column: column.to_string(),
            distance_type,
            retain_vector,
            input_schema: stored_schema,
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Rebuild this node with a different per-query `k`.
    ///
    /// A batch node bounds every query's candidates by its own `k` and carries no
    /// enclosing top-k `SortExec`, so a caller that rewrites the plan to widen the
    /// candidate set has nothing else to move. `k` feeds only the execute-time cut,
    /// never the schema or plan properties, so the rest of the node carries over.
    ///
    /// Returns an error for a zero `k` on a batch node, matching `try_new_batch`.
    pub fn with_k(&self, k: usize) -> Result<Self> {
        if self.is_batch && k == 0 {
            return Err(Error::invalid_input(
                "k must be positive for batch KNN".to_string(),
            ));
        }
        Ok(Self {
            input: self.input.clone(),
            query: self.query.clone(),
            is_batch: self.is_batch,
            query_count: self.query_count,
            k,
            lower_bound: self.lower_bound,
            upper_bound: self.upper_bound,
            column: self.column.clone(),
            distance_type: self.distance_type,
            retain_vector: self.retain_vector,
            input_schema: self.input_schema.clone(),
            output_schema: self.output_schema.clone(),
            properties: self.properties.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    fn take_vector_row(vectors: &dyn Array, row_index: u32) -> DataFusionResult<ArrayRef> {
        let indices = UInt32Array::from_iter([Some(row_index)]);
        arrow_select::take::take(vectors, &indices, None)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }

    fn take_slim_batch_field(
        results: &[BatchKnnCandidate],
        field_name: &str,
    ) -> DataFusionResult<ArrayRef> {
        Self::take_slim_batch_field_if_present(results, field_name)?.ok_or_else(|| {
            DataFusionError::Internal(format!("column '{field_name}' missing from slim batch"))
        })
    }

    fn take_slim_batch_field_if_present(
        results: &[BatchKnnCandidate],
        field_name: &str,
    ) -> DataFusionResult<Option<ArrayRef>> {
        use std::collections::HashMap;

        type SlimBatchGroup = (Arc<RecordBatch>, Vec<(usize, u32)>);
        let mut groups: HashMap<*const RecordBatch, SlimBatchGroup> = HashMap::new();
        for (result_index, candidate) in results.iter().enumerate() {
            let BatchKnnExtra::WithSlimBatch {
                slim_batch,
                row_index,
                ..
            } = &candidate.extra
            else {
                return Err(DataFusionError::Internal(
                    "batch KNN expected slim batch in candidate heap".to_string(),
                ));
            };
            groups
                .entry(Arc::as_ptr(slim_batch))
                .or_insert_with(|| (Arc::clone(slim_batch), Vec::new()))
                .1
                .push((result_index, *row_index));
        }

        let mut ordered: Vec<Option<ArrayRef>> = vec![None; results.len()];
        for (_, (slim_batch, entries)) in groups {
            let indices =
                UInt32Array::from_iter(entries.iter().map(|(_, row_index)| Some(*row_index)));
            let taken = arrow_select::take::take_record_batch(slim_batch.as_ref(), &indices)
                .map_err(|e| {
                    DataFusionError::ArrowError(Box::new(e), Some("take top-k rows".to_string()))
                })?;
            let Some(column) = taken.column_by_name(field_name) else {
                continue;
            };
            for (offset, (result_index, _)) in entries.iter().enumerate() {
                ordered[*result_index] = Some(column.slice(offset, 1));
            }
        }
        if ordered.iter().all(Option::is_none) {
            return Ok(None);
        }
        if ordered.iter().any(Option::is_none) {
            return Err(DataFusionError::Internal(format!(
                "column '{field_name}' inconsistently present in slim batches"
            )));
        }

        let row_arrays: Vec<&dyn Array> = ordered
            .iter()
            .map(|array| {
                array
                    .as_ref()
                    .expect("every result mapped from slim batch")
                    .as_ref()
            })
            .collect();
        arrow::compute::concat(&row_arrays)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
            .map(Some)
    }

    fn build_struct_column_for_path(
        field: &Field,
        path: &[String],
        leaf_column: ArrayRef,
        slim_column: Option<&dyn Array>,
    ) -> DataFusionResult<ArrayRef> {
        if path.is_empty() {
            return Ok(leaf_column);
        }
        let DataType::Struct(children) = field.data_type() else {
            return Err(DataFusionError::Internal(format!(
                "batch KNN expected struct field '{}' while rebuilding nested vector path '{}'",
                field.name(),
                path.join(".")
            )));
        };
        let slim_struct = slim_column
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<arrow_array::StructArray>()
                    .ok_or_else(|| {
                        DataFusionError::Internal(format!(
                            "batch KNN expected slim column '{}' to be a struct while rebuilding nested vector path '{}'",
                            field.name(),
                            path.join(".")
                        ))
                    })
            })
            .transpose()?;
        let mut columns = Vec::with_capacity(children.len());
        for child in children.iter() {
            if child.name() == &path[0] {
                if path.len() == 1 {
                    columns.push(leaf_column.clone());
                } else {
                    let child_slim_column = slim_struct
                        .and_then(|struct_array| struct_array.column_by_name(child.name()));
                    columns.push(Self::build_struct_column_for_path(
                        child,
                        &path[1..],
                        leaf_column.clone(),
                        child_slim_column.map(|column| column.as_ref()),
                    )?);
                }
            } else if let Some(column) =
                slim_struct.and_then(|struct_array| struct_array.column_by_name(child.name()))
            {
                columns.push(column.clone());
            } else {
                columns.push(arrow_array::new_null_array(
                    child.data_type(),
                    leaf_column.len(),
                ));
            }
        }
        let struct_array = arrow_array::StructArray::try_new(
            children.clone(),
            columns,
            slim_struct.and_then(|struct_array| struct_array.nulls().cloned()),
        )
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
        Ok(Arc::new(struct_array))
    }

    fn take_retained_vector_column(
        results: &[BatchKnnCandidate],
        field: &Field,
        field_path: &[String],
    ) -> DataFusionResult<ArrayRef> {
        let vector_rows: Vec<&dyn Array> = results
            .iter()
            .map(|candidate| {
                let BatchKnnExtra::WithSlimBatch {
                    vector_row: Some(vector_row),
                    ..
                } = &candidate.extra
                else {
                    return Err(DataFusionError::Internal(
                        "batch KNN expected vector rows in candidate heap".to_string(),
                    ));
                };
                Ok(vector_row.as_ref())
            })
            .collect::<DataFusionResult<Vec<_>>>()?;
        let leaf_column = arrow::compute::concat(&vector_rows)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
        if field_path.len() <= 1 {
            Ok(leaf_column)
        } else {
            let slim_column = Self::take_slim_batch_field_if_present(results, field.name())?;
            Self::build_struct_column_for_path(
                field,
                &field_path[1..],
                leaf_column,
                slim_column.as_deref(),
            )
        }
    }

    fn assemble_batch_output(
        results: &[BatchKnnCandidate],
        stored_schema: &Schema,
        column: &str,
        retain_vector: bool,
    ) -> DataFusionResult<RecordBatch> {
        let field_path = lance_core::datatypes::parse_field_path(column).map_err(|e| {
            DataFusionError::Internal(format!(
                "batch KNN failed to parse vector column path '{column}': {e}"
            ))
        })?;
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(stored_schema.fields().len());
        for field in stored_schema.fields() {
            if field.name() == ROW_ID {
                let row_ids =
                    UInt64Array::from_iter(results.iter().map(|candidate| Some(candidate.row_id)));
                columns.push(Arc::new(row_ids));
            } else if retain_vector && !field_path.is_empty() && field.name() == &field_path[0] {
                columns.push(Self::take_retained_vector_column(
                    results,
                    field,
                    &field_path,
                )?);
            } else {
                columns.push(Self::take_slim_batch_field(results, field.name())?);
            }
        }
        RecordBatch::try_new(Arc::new(stored_schema.clone()), columns)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }

    async fn execute_batch(
        input: SendableRecordBatchStream,
        config: BatchKnnConfig,
    ) -> DataFusionResult<RecordBatch> {
        let BatchKnnConfig {
            stored_schema,
            output_schema,
            column,
            query,
            query_count,
            k,
            lower_bound,
            upper_bound,
            distance_type,
            retain_vector,
        } = config;
        let query_dim = query.len() / query_count;
        let needs_slim_batch = stored_schema.fields().iter().any(|f| f.name() != ROW_ID);
        // k can exceed the number of rows in the entire scan.
        let mut heaps = vec![BinaryHeap::<BatchKnnCandidate>::new(); query_count];
        let mut input = input;

        while let Some(batch) = input.next().await {
            let batch = batch?;
            if batch.num_rows() == 0 {
                continue;
            }

            let row_ids = batch
                .column_by_name(ROW_ID)
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "KNNVectorDistanceExec batch mode requires _rowid in input".to_string(),
                    )
                })?
                .as_primitive::<UInt64Type>()
                .clone();

            let mut slim_batch: Option<Arc<RecordBatch>> = None;
            let vectors = if retain_vector {
                Some(Self::resolve_vector_column(&batch, &column)?)
            } else {
                None
            };

            for (query_index, heap) in heaps.iter_mut().enumerate().take(query_count) {
                let key = query.slice(query_index * query_dim, query_dim);
                let with_distances = compute_distance(key, distance_type, &column, batch.clone())
                    .await
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                let distances = with_distances[DIST_COL].as_primitive::<Float32Type>();
                let distance_values = distances.values();
                for row_index in 0..distances.len() {
                    if !distances.is_valid(row_index) {
                        continue;
                    }
                    let distance = distance_values[row_index];
                    if distance.is_nan() {
                        continue;
                    }
                    // Single-query flat KNN applies distance_range as a plan filter.
                    // Batch mode filters before insertion so top-k stays per query.
                    if lower_bound.is_some_and(|lower_bound| distance < lower_bound)
                        || upper_bound.is_some_and(|upper_bound| distance >= upper_bound)
                    {
                        continue;
                    }
                    let query_index = query_index as i32;
                    let row_id = row_ids.value(row_index);
                    if !would_enter_heap(heap, k, distance, row_id, query_index) {
                        continue;
                    }

                    let extra = if retain_vector || needs_slim_batch {
                        let row_index = row_index as u32;
                        if slim_batch.is_none() {
                            let slim = Self::remove_vector_from_batch(&batch, &column)?;
                            slim_batch = Some(Arc::new(slim));
                        }
                        let slim_batch = slim_batch.as_ref().expect("slim batch");
                        let vector_row = if retain_vector {
                            Some(Self::take_vector_row(
                                vectors.as_ref().expect("vectors"),
                                row_index,
                            )?)
                        } else {
                            None
                        };
                        BatchKnnExtra::WithSlimBatch {
                            slim_batch: Arc::clone(slim_batch),
                            row_index,
                            vector_row,
                        }
                    } else {
                        BatchKnnExtra::RowIdOnly
                    };
                    let candidate = BatchKnnCandidate {
                        query_index,
                        distance,
                        row_id,
                        extra,
                    };
                    if heap.len() < k {
                        heap.push(candidate);
                    } else {
                        heap.pop();
                        heap.push(candidate);
                    }
                }
            }
        }

        let mut results = heaps
            .into_iter()
            .flat_map(BinaryHeap::into_vec)
            .collect::<Vec<_>>();
        results.sort_by(|left, right| {
            left.query_index
                .cmp(&right.query_index)
                .then_with(|| left.distance.total_cmp(&right.distance))
                .then_with(|| left.row_id.cmp(&right.row_id))
        });

        if results.is_empty() {
            return Ok(RecordBatch::new_empty(output_schema));
        }

        let mut query_indices = Int32Builder::with_capacity(results.len());
        let mut distances = Float32Builder::with_capacity(results.len());
        for result in &results {
            query_indices.append_value(result.query_index);
            distances.append_value(result.distance);
        }

        let output =
            Self::assemble_batch_output(&results, stored_schema.as_ref(), &column, retain_vector)?;

        output
            .try_with_column_at(0, query_index_field(), Arc::new(query_indices.finish()))
            .and_then(|batch| {
                batch.try_with_column(
                    Field::new(DIST_COL, DataType::Float32, true),
                    Arc::new(distances.finish()),
                )
            })
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }
}

impl ExecutionPlan for KNNVectorDistanceExec {
    fn name(&self) -> &str {
        "KNNVectorDistanceExec"
    }

    /// Flat KNN inherits the schema from input node, and add one distance column.
    fn schema(&self) -> arrow_schema::SchemaRef {
        self.output_schema.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "KNNVectorDistanceExec node must have exactly one child".to_string(),
            ));
        }

        Ok(Arc::new(Self::try_new_batch(
            children.pop().expect("length checked"),
            &self.column,
            self.query.clone(),
            KnnBatchParams {
                is_batch: self.is_batch,
                query_count: self.query_count,
                k: self.k,
                lower_bound: self.lower_bound,
                upper_bound: self.upper_bound,
                distance_type: self.distance_type,
                retain_vector: self.retain_vector,
            },
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context)?;
        if self.is_batch {
            let stream = stream::once(Self::execute_batch(
                input_stream,
                BatchKnnConfig {
                    stored_schema: self.input_schema.clone(),
                    output_schema: self.output_schema.clone(),
                    column: self.column.clone(),
                    query: self.query.clone(),
                    query_count: self.query_count,
                    k: self.k,
                    lower_bound: self.lower_bound,
                    upper_bound: self.upper_bound,
                    distance_type: self.distance_type,
                    retain_vector: self.retain_vector,
                },
            ));
            let schema = self.schema();
            return Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
                schema,
                stream.boxed(),
                partition,
                &self.metrics,
            )) as SendableRecordBatchStream);
        }
        let key = self.query.clone();
        let column = self.column.clone();
        let dt = self.distance_type;
        let schema = self.schema();

        // Empty batches don't have a vector column to score; filter them out
        // before the transform so it always sees real work.
        let filtered_input = input_stream.try_filter(|batch| future::ready(batch.num_rows() > 0));

        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let elapsed_compute = baseline.elapsed_compute().clone();

        let stream = filtered_input
            .map(move |batch_result| {
                let key = key.clone();
                let column = column.clone();
                let elapsed_compute = elapsed_compute.clone();
                async move {
                    let batch = batch_result?;
                    // Time around the .await to capture the spawn_blocking
                    // distance work, which otherwise runs while this future is
                    // Pending and is missed by a poll-time timer.
                    let start = Instant::now();
                    let batch = compute_distance(key, dt, &column, batch)
                        .await
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    elapsed_compute.add_duration(start.elapsed());

                    let _t = elapsed_compute.timer();
                    let distances = batch[DIST_COL].as_primitive::<Float32Type>();
                    let distance_values = distances.values();
                    let mask = BooleanArray::from_iter((0..distances.len()).map(|row_index| {
                        Some(distances.is_valid(row_index) && !distance_values[row_index].is_nan())
                    }));
                    arrow::compute::filter_record_batch(&batch, &mask)
                        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
                }
            })
            .buffer_unordered(get_num_compute_intensive_cpus());

        let stream = stream.map(move |batch| {
            let poll = baseline.record_poll(std::task::Poll::Ready(Some(batch)));
            match poll {
                std::task::Poll::Ready(Some(b)) => b,
                _ => unreachable!("record_poll preserves Ready(Some) input"),
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DataFusionResult<Arc<Statistics>> {
        let inner_stats = &input_stats[0];
        let input_schema = self.input.schema();
        let input_stats_by_name = inner_stats
            .column_statistics
            .iter()
            .zip(input_schema.fields())
            .map(|(stats, field)| (field.name().as_str(), stats.clone()))
            .collect::<HashMap<_, _>>();
        let vector_root = lance_core::datatypes::parse_field_path(&self.column)
            .ok()
            .and_then(|parts| parts.first().cloned())
            .unwrap_or_else(|| self.column.clone());
        let dist_stats = input_stats_by_name
            .get(vector_root.as_str())
            .map(|stats| ColumnStatistics {
                null_count: stats.null_count,
                ..Default::default()
            })
            .unwrap_or_default();
        let column_statistics = self
            .output_schema
            .fields()
            .iter()
            .map(|field| {
                if field.name() == QUERY_INDEX_COL {
                    ColumnStatistics::default()
                } else if field.name() == DIST_COL {
                    dist_stats.clone()
                } else {
                    input_stats_by_name
                        .get(field.name().as_str())
                        .cloned()
                        .unwrap_or_default()
                }
            })
            .collect::<Vec<_>>();
        Ok(Arc::new(Statistics {
            num_rows: inner_stats.num_rows,
            column_statistics,
            ..Statistics::new_unknown(self.schema().as_ref())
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

    fn required_input_distribution(&self) -> Vec<Distribution> {
        // Both batch and non-batch modes execute a single input partition at a time,
        // so all input must be coalesced to one partition before distance computation.
        vec![Distribution::SinglePartition]
    }
}

#[derive(Clone)]
struct BatchKnnCandidate {
    query_index: i32,
    distance: f32,
    row_id: u64,
    extra: BatchKnnExtra,
}

#[derive(Clone)]
enum BatchKnnExtra {
    RowIdOnly,
    RetainedVectorRoot(ArrayRef),
    RetainedVectorPosition(u32),
    WithSlimBatch {
        slim_batch: Arc<RecordBatch>,
        row_index: u32,
        vector_row: Option<ArrayRef>,
    },
}

fn would_enter_heap(
    heap: &BinaryHeap<BatchKnnCandidate>,
    k: usize,
    distance: f32,
    row_id: u64,
    query_index: i32,
) -> bool {
    if heap.len() < k {
        return true;
    }
    let worst = heap.peek().expect("heap non-empty when len >= k");
    let probe = BatchKnnCandidate {
        query_index,
        distance,
        row_id,
        extra: BatchKnnExtra::RowIdOnly,
    };
    probe.cmp(worst).is_lt()
}

impl PartialEq for BatchKnnCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.query_index == other.query_index
            && self.distance == other.distance
            && self.row_id == other.row_id
    }
}

impl Eq for BatchKnnCandidate {}

impl PartialOrd for BatchKnnCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for BatchKnnCandidate {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.row_id.cmp(&other.row_id))
            .then_with(|| self.query_index.cmp(&other.query_index))
    }
}

pub static KNN_INDEX_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| knn_empty_result_schema(false));

/// Schema for empty vector-search results (e.g. `fast_search` with no index).
pub fn knn_empty_result_schema(include_query_index: bool) -> SchemaRef {
    let mut fields = vec![
        Field::new(DIST_COL, DataType::Float32, true),
        ROW_ID_FIELD.clone(),
    ];
    if include_query_index {
        fields.insert(0, query_index_field());
    }
    Arc::new(Schema::new(fields))
}

pub static KNN_PARTITION_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new(
            PART_ID_COLUMN,
            DataType::List(Field::new("item", DataType::UInt32, false).into()),
            false,
        ),
        Field::new(
            DIST_Q_C_COLUMN,
            DataType::List(Field::new("item", DataType::Float32, false).into()),
            false,
        ),
        Field::new(INDEX_UUID_COLUMN, DataType::Utf8, false),
    ]))
});

/// Create a new ANN execution node. `overlay_block`, when `Some`, excludes rows whose index
/// entries may be stale due to a newer data overlay (see [`ANNIvfSubIndexExec::with_overlay_block`]).
/// `external_mask`, when `Some`, additionally restricts the scan to a caller-supplied
/// allow/block set (see [`ANNIvfSubIndexExec::with_external_mask`]).
pub fn new_knn_exec(
    dataset: Arc<Dataset>,
    indices: &[IndexMetadata],
    query: &Query,
    prefilter_source: PreFilterSource,
    overlay_block: Option<RowAddrMask>,
    external_mask: Option<Arc<RowAddrMask>>,
    quantized_refine_factor: Option<u32>,
) -> Result<Arc<dyn ExecutionPlan>> {
    new_knn_exec_with_refinement_cache(
        dataset,
        indices,
        query,
        prefilter_source,
        overlay_block,
        external_mask,
        quantized_refine_factor,
        None,
    )
}

type OpenedIndicesMap = Arc<std::sync::Mutex<HashMap<Uuid, Arc<dyn VectorIndex>>>>;

// Keep the public constructor's signature and conservative behavior for callers
// that cannot prove the scanner-level eligibility conditions.
#[allow(clippy::too_many_arguments)]
pub fn new_knn_exec_with_refinement_cache(
    dataset: Arc<Dataset>,
    indices: &[IndexMetadata],
    query: &Query,
    prefilter_source: PreFilterSource,
    overlay_block: Option<RowAddrMask>,
    external_mask: Option<Arc<RowAddrMask>>,
    quantized_refine_factor: Option<u32>,
    refinement_cache_options: Option<QuantizedRefinementOptions>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let opened_indices: OpenedIndicesMap =
        Arc::new(std::sync::Mutex::new(HashMap::with_capacity(indices.len())));
    let mut ivf_node = ANNIvfPartitionExec::try_new(
        dataset.clone(),
        indices.iter().map(|idx| idx.uuid).collect_vec(),
        query.clone(),
    )?;
    ivf_node.opened_indices = Some(opened_indices.clone());

    let mut sub_index = ANNIvfSubIndexExec::try_new(
        Arc::new(ivf_node),
        dataset,
        indices.to_vec(),
        query.clone(),
        prefilter_source,
    )?;
    sub_index.opened_indices = Some(opened_indices);
    if let Some(overlay_block) = overlay_block {
        sub_index = sub_index.with_overlay_block(overlay_block);
    }
    if external_mask.is_some() {
        sub_index = sub_index.with_external_mask(external_mask);
    }
    if let Some(factor) = quantized_refine_factor {
        sub_index = sub_index.with_quantized_refine_factor(factor)?;
    }

    sub_index.refinement_cache_options = refinement_cache_options;
    Ok(Arc::new(sub_index))
}

/// [ExecutionPlan] to execute the find the closest IVF partitions.
///
/// It searches the partition IDs using the input query.
///
/// It searches all index deltas in parallel.  For each delta it returns a
/// single batch with the partition IDs and the delta index `uuid`:
///
/// The number of partitions returned is at most `maximum_nprobes`.  If
/// `maximum_nprobes` is not set, it will return all partitions.  The partitions
/// are returned in sorted order from closest to farthest.
///
/// Typically, all partition ids will be identical for each delta index (since delta
/// indices have identical partitions) but the downstream nodes do not rely on this.
///
/// TODO: We may want to search the partitions once instead of once per delta index
/// since the centroids are the same.
///
/// ```text
/// {
///    "__ivf_part_id": List<UInt32>,
///    "__index_uuid": String,
/// }
/// ```
#[derive(Debug)]
pub struct ANNIvfPartitionExec {
    pub dataset: Arc<Dataset>,

    /// The vector query to execute.
    pub query: Query,

    /// The UUIDs of the indices to search.
    pub index_uuids: Vec<Uuid>,

    pub properties: Arc<PlanProperties>,

    pub metrics: ExecutionPlanMetricsSet,

    /// Query-scoped cache so [`ANNIvfSubIndexExec`] reuses indices already opened
    /// by this node instead of calling `open_vector_index` a second time.
    opened_indices: Option<OpenedIndicesMap>,
}

impl ANNIvfPartitionExec {
    pub fn try_new(dataset: Arc<Dataset>, index_uuids: Vec<Uuid>, query: Query) -> Result<Self> {
        let dataset_schema = dataset.schema();
        get_vector_type(dataset_schema, &query.column)?;
        if index_uuids.is_empty() {
            return Err(Error::execution(
                "ANNIVFPartitionExec node: no index found for query".to_string(),
            ));
        }

        let schema = KNN_PARTITION_SCHEMA.clone();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));

        Ok(Self {
            dataset,
            query,
            index_uuids,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            opened_indices: None,
        })
    }
}

impl DisplayAs for ANNIvfPartitionExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "ANNIvfPartition: uuid={}, minimum_nprobes={}, maximum_nprobes={:?}, deltas={}",
                    self.index_uuids[0],
                    self.query.minimum_nprobes,
                    self.query.maximum_nprobes,
                    self.index_uuids.len()
                )
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "ANNIvfPartition\nuuid={}\nminimum_nprobes={}\nmaximum_nprobes={:?}\ndeltas={}",
                    self.index_uuids[0],
                    self.query.minimum_nprobes,
                    self.query.maximum_nprobes,
                    self.index_uuids.len()
                )
            }
        }
    }
}

impl ExecutionPlan for ANNIvfPartitionExec {
    fn name(&self) -> &str {
        "ANNIVFPartitionExec"
    }

    fn schema(&self) -> SchemaRef {
        KNN_PARTITION_SCHEMA.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DataFusionResult<Arc<Statistics>> {
        Ok(Arc::new(Statistics {
            num_rows: Precision::Exact(self.query.minimum_nprobes),
            ..Statistics::new_unknown(self.schema().as_ref())
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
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
            Err(DataFusionError::Internal(
                "ANNIVFPartitionExec node does not accept children".to_string(),
            ))
        } else {
            Ok(self)
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let timer = Instant::now();

        let target_partitions = context.session_config().target_partitions();
        let query = self.query.clone();
        let ds = self.dataset.clone();
        let metrics = Arc::new(AnnPartitionMetrics::new(&self.metrics, partition));
        metrics.deltas_searched.add(self.index_uuids.len());
        let metrics_clone = metrics.clone();
        let opened_indices = self.opened_indices.clone();

        let stream = stream::iter(self.index_uuids.clone())
            .map(move |uuid| {
                let query = query.clone();
                let ds = ds.clone();
                let metrics = metrics.clone();
                let opened_indices = opened_indices.clone();
                async move {
                    let index = {
                        let _open_timer =
                            IndexTimer::new(&metrics.index_metrics, IndexTiming::IndexOpen);
                        ds.open_vector_index_for_query(&query.column, &uuid, &metrics.index_metrics)
                            .await?
                    };
                    if let Some(cache) = &opened_indices
                        && let Ok(mut guard) = cache.lock()
                    {
                        guard.insert(uuid, index.clone());
                    }
                    let contract = VectorQueryContract::of_index(index.as_ref());
                    // Normalize cosine queries once before partition ranking.
                    let query = normalize_query_for_index(index.as_ref(), query.clone())?;

                    metrics.partitions_ranked.add(index.total_partitions());

                    let (partitions, dist_q_c) = {
                        let _timer = metrics.find_partitions_elapsed.timer();
                        find_partitions_on_cpu(index, query).await?
                    };

                    let mut part_list_builder = ListBuilder::new(UInt32Builder::new())
                        .with_field(Field::new("item", DataType::UInt32, false));
                    part_list_builder.append_value(partitions.iter());
                    let partition_col = part_list_builder.finish();

                    let mut dist_q_c_list_builder = ListBuilder::new(Float32Builder::new())
                        .with_field(Field::new("item", DataType::Float32, false));
                    dist_q_c_list_builder.append_value(dist_q_c.iter());
                    let dist_q_c_col = dist_q_c_list_builder.finish();

                    let uuid_col = StringArray::from(vec![uuid.to_string()]);
                    let batch = RecordBatch::try_new(
                        KNN_PARTITION_SCHEMA.clone(),
                        vec![
                            Arc::new(partition_col),
                            Arc::new(dist_q_c_col),
                            Arc::new(uuid_col),
                        ],
                    )?;
                    metrics.baseline_metrics.record_output(batch.num_rows());
                    Ok::<_, DataFusionError>((batch, uuid, contract))
                }
            })
            .buffered(self.index_uuids.len().min(target_partitions).max(1))
            .map({
                // `buffered` keeps the order, so the first segment listed sets
                // the contract.
                let mut first = None;
                move |opened| {
                    let (batch, uuid, contract) = opened?;
                    check_segment_contract(&mut first, uuid, contract)?;
                    Ok(batch)
                }
            })
            .finally(move || {
                // Partition ranking reads centroids from memory, so this is
                // typically zero; flushed for symmetry with ANNSubIndex.
                metrics_clone.index_metrics.flush_io();
                metrics_clone.baseline_metrics.done();
                metrics_clone
                    .baseline_metrics
                    .elapsed_compute()
                    .add_duration(timer.elapsed());
            });
        let schema = self.schema();
        Ok(
            Box::pin(RecordBatchStreamAdapter::new(schema, stream.boxed()))
                as SendableRecordBatchStream,
        )
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

/// Datafusion [ExecutionPlan] to run search on vector index partitions.
///
/// A IVF-{PQ/SQ/HNSW} query plan is:
///
/// ```text
/// AnnSubIndexExec: k=10
///   AnnPartitionExec: nprobes=20
/// ```
///
/// The partition index returns one batch per delta with `maximum_nprobes` partitions in sorted order.
///
/// The sub-index then runs a KNN search on each partition in parallel.
///
/// First, the index will search `minimum_probes` partitions on each delta.  These are read while the
/// prefilter is still being evaluated.  Once it is ready, a filter that passes few rows raises the number
/// of partitions (see `FilteredProbeBudget`) and the additional ones are searched too.  If there are
/// enough results at that point to satisfy K then the results will be sorted and returned.
///
/// If there are not enough results then the prefilter will be consulted to determine how many potential
/// results exist.  If the number is smaller than K then those additional results will be fetched directly
/// and given maximum distance.
///
/// If the number of results is larger then additional partitions will be searched in batches of
/// `cpu_parallelism` until min(K, num_filtered_results) are found or `maximum_nprobes` partitions
/// have been searched.
///
/// For a task pool with a finite or unknown limit, this operator reserves IVF
/// payload bytes per partition before preparing it. All segments of one search
/// share a single progress exception that can grow the pool when no partition
/// is in flight. Request admission must leave room for one partition's peak,
/// including its decoded buffers and scoring scratch. Search strategies that
/// prefetch outside this admission use the built-in partition scorer in this
/// mode. A pool reporting an infinite limit uses the configured strategy.
/// V2.0 and other modern layouts without attributable sizes prepare one
/// partition at a time across all segments. Legacy readers continue to use
/// their existing search path.
///
/// TODO: In the future, if we can know that a filter will be highly selective (through cost estimation or
/// user-provided hints) we wait for the prefilter results before we load any partitions.  If there are less
/// than K (or some threshold) results then we can return without search.
#[derive(Debug)]
pub struct ANNIvfSubIndexExec {
    /// Inner input source node.
    input: Arc<dyn ExecutionPlan>,

    dataset: Arc<Dataset>,

    indices: Vec<IndexMetadata>,

    /// Vector Query.
    query: Query,

    /// Prefiltering input
    prefilter_source: PreFilterSource,

    /// Row addresses whose index entries are stale due to a newer data overlay. Blocked from
    /// index results at execution time via [`DatasetPreFilter::with_overlay_block`].
    overlay_block: Option<RowAddrMask>,

    /// Optional external row-address allow/block mask, combined with the
    /// prefilter using logical AND.
    external_mask: Option<Arc<RowAddrMask>>,

    /// Datafusion Plan Properties
    properties: Arc<PlanProperties>,

    metrics: ExecutionPlanMetricsSet,

    /// Coarse-candidate overfetch factor for RQ Fast-to-Accurate refinement.
    quantized_refine_factor: Option<u32>,

    /// Proven by the scanner; execution also checks masks and prefilters.
    refinement_cache_options: Option<QuantizedRefinementOptions>,

    /// Query-scoped cache shared with [`ANNIvfPartitionExec`] to avoid reopening
    /// each delta index twice per query.
    opened_indices: Option<OpenedIndicesMap>,
}

impl ANNIvfSubIndexExec {
    /// Whether this ANN node applies a filter and reads only IVF_RQ segments.
    pub(crate) fn is_filtered_ivf_rq(&self) -> bool {
        (!matches!(self.prefilter_source, PreFilterSource::None) || self.external_mask.is_some())
            && self.indices.iter().all(|index| {
                index.index_details.as_ref().is_some_and(|details| {
                    crate::index::vector::details::derive_vector_index_type(details) == "IVF_RQ"
                })
            })
    }

    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
        indices: Vec<IndexMetadata>,
        query: Query,
        prefilter_source: PreFilterSource,
    ) -> Result<Self> {
        if input.schema().field_with_name(PART_ID_COLUMN).is_err() {
            return Err(Error::index(format!(
                "ANNSubIndexExec node: input schema does not have \"{}\" column",
                PART_ID_COLUMN
            )));
        }
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(KNN_INDEX_SCHEMA.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            dataset,
            indices,
            query,
            prefilter_source,
            overlay_block: None,
            external_mask: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
            quantized_refine_factor: None,
            refinement_cache_options: None,
            opened_indices: None,
        })
    }

    /// Block stale row addresses (see the `overlay_block` field) from index results.
    pub fn with_overlay_block(mut self, overlay_block: RowAddrMask) -> Self {
        self.overlay_block = Some(overlay_block);
        self
    }

    /// Restrict the ANN search to a caller-supplied row-address allow/block set.
    /// Intersected with the prefilter, so top-k is computed over surviving rows
    /// rather than filtered afterwards. No-op when `mask` is `None`.
    pub fn with_external_mask(mut self, mask: Option<Arc<RowAddrMask>>) -> Self {
        self.external_mask = mask;
        self
    }

    /// Refine RQ candidates from one-bit Fast scores to multi-bit Accurate scores.
    pub fn with_quantized_refine_factor(mut self, factor: u32) -> Result<Self> {
        if factor == 0 {
            return Err(Error::invalid_input(
                "quantized refine factor must be greater than zero",
            ));
        }
        self.quantized_refine_factor = Some(factor);
        Ok(self)
    }

    /// Returns a reference to the vector query.
    pub fn query(&self) -> &Query {
        &self.query
    }

    /// Returns a reference to the dataset.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Returns a reference to the index metadata.
    pub fn indices(&self) -> &[IndexMetadata] {
        &self.indices
    }

    /// Returns a reference to the prefilter source.
    pub fn prefilter_source(&self) -> &PreFilterSource {
        &self.prefilter_source
    }

    /// Returns the quantized refinement candidate overfetch factor, if configured.
    pub fn quantized_refine_factor(&self) -> Option<u32> {
        self.quantized_refine_factor
    }

    /// Returns the stale-overlay row-address block mask, if configured.
    pub fn overlay_block(&self) -> Option<&RowAddrMask> {
        self.overlay_block.as_ref()
    }

    /// Returns the external row-address restriction mask, if configured.
    pub fn external_mask(&self) -> Option<&Arc<RowAddrMask>> {
        self.external_mask.as_ref()
    }
}

impl DisplayAs for ANNIvfSubIndexExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let metric_str = self
            .query
            .metric_type
            .map(|m| format!("{:?}", m))
            .unwrap_or_else(|| "default".to_string());
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "ANNSubIndex: name={}, k={}, deltas={}, metric={}",
                    self.indices[0].name,
                    self.query.k * self.query.refine_factor.unwrap_or(1) as usize,
                    self.indices.len(),
                    metric_str,
                )?;
                if let Some(factor) = self.quantized_refine_factor {
                    write!(f, ", quantized_refine_factor={factor}")?;
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "ANNSubIndex\nname={}\nk={}\ndeltas={}\nmetric={}",
                    self.indices[0].name,
                    self.query.k * self.query.refine_factor.unwrap_or(1) as usize,
                    self.indices.len(),
                    metric_str,
                )?;
                if let Some(factor) = self.quantized_refine_factor {
                    write!(f, "\nquantized_refine_factor={factor}")?;
                }
                Ok(())
            }
        }
    }
}

struct ANNIvfEarlySearchResults {
    k: usize,
    /// The query's upper distance bound when the partition searches run without
    /// it. Only hits below it count as found, so probing stops where it would
    /// if the searches applied the bound.
    deferred_upper_bound: Option<f32>,
    initial_ids: Mutex<Vec<u64>>,
    /// The rows counted so far, when the index can return a row more than once.
    ///
    /// A multivector index stores one entry per vector of a row, all under that
    /// row's id, so its hits have to be counted by distinct row: `k` hits can be
    /// far fewer than `k` rows. `None` when each row has a single entry.
    distinct_rows: Option<Mutex<HashSet<u64>>>,
    num_results_found: AtomicUsize,
    deltas_remaining: AtomicUsize,
    all_deltas_done: Notify,
    took_no_rows_shortcut: AtomicBool,
    unseen_rows: Option<UnseenRowSource>,
}

impl ANNIvfEarlySearchResults {
    fn new(deltas_remaining: usize, k: usize) -> Self {
        Self {
            k,
            deferred_upper_bound: None,
            // k can exceed the number of indexed rows. Allocate as results arrive.
            initial_ids: Mutex::new(Vec::new()),
            distinct_rows: None,
            num_results_found: AtomicUsize::new(0),
            deltas_remaining: AtomicUsize::new(deltas_remaining),
            all_deltas_done: Notify::new(),
            took_no_rows_shortcut: AtomicBool::new(false),
            unseen_rows: None,
        }
    }

    fn with_deferred_upper_bound(mut self, upper_bound: Option<f32>) -> Self {
        self.deferred_upper_bound = upper_bound;
        self
    }

    /// Count each row once however many of its vectors are found.
    fn with_multivector_rows(mut self) -> Self {
        self.distinct_rows = Some(Mutex::new(HashSet::new()));
        self
    }

    /// Row ids of the hits in `batch` that count as found.
    fn found_ids(&self, batch: &RecordBatch) -> impl Iterator<Item = u64> {
        let upper_bound = self.deferred_upper_bound;
        let distances = batch[DIST_COL].as_primitive::<Float32Type>().values();
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
        distances
            .iter()
            .zip(row_ids)
            .filter(move |(distance, _)| upper_bound.is_none_or(|upper| **distance < upper))
            .map(|(_, row_id)| *row_id)
    }

    fn record_batch(&self, batch: &RecordBatch) {
        let mut initial_ids = self.initial_ids.lock().unwrap();
        if let Some(distinct_rows) = &self.distinct_rows {
            let mut distinct_rows = distinct_rows.lock().unwrap();
            for id in self.found_ids(batch) {
                if initial_ids.len() == self.k {
                    break;
                }
                if distinct_rows.insert(id) {
                    initial_ids.push(id);
                }
            }
            return;
        }
        let ids_to_record = self.k - initial_ids.len();
        initial_ids.extend(self.found_ids(batch).take(ids_to_record));
    }

    /// Count the hits of a late partition search, restricted to the rows
    /// `seg_mask` selects when the batch still holds rows of other segments.
    fn record_late_batch(&self, batch: &RecordBatch, seg_mask: Option<&RowAddrMask>) {
        let selected = self
            .found_ids(batch)
            .filter(|&id| seg_mask.is_none_or(|mask| mask.selected(id)));
        let num_rows = if let Some(distinct_rows) = &self.distinct_rows {
            let mut distinct_rows = distinct_rows.lock().unwrap();
            selected.filter(|&id| distinct_rows.insert(id)).count()
        } else {
            selected.count()
        };
        self.num_results_found
            .fetch_add(num_rows, Ordering::Relaxed);
    }

    async fn wait_for_minimum_to_finish(&self) -> usize {
        if self.deltas_remaining.fetch_sub(1, Ordering::Relaxed) == 1 {
            {
                let new_num_results_found = self.initial_ids.lock().unwrap().len();
                self.num_results_found
                    .store(new_num_results_found, Ordering::Relaxed);
            }
            self.all_deltas_done.notify_waiters();
        } else {
            self.all_deltas_done.notified().await;
        }
        self.num_results_found.load(Ordering::Relaxed)
    }
}

/// A filter row can stand in for an unprobed index entry only if fragment
/// coverage establishes its owner. After a fragment rewrite, several physical
/// segments of a logical index can each contribute part of the same fragment.
struct UnseenRowSource {
    dataset: Arc<Dataset>,
    segments: Arc<Vec<IndexMetadata>>,
    address_domain: bool,
    exclusive_coverage: tokio::sync::OnceCell<bool>,
}

impl UnseenRowSource {
    fn new(dataset: Arc<Dataset>, segments: Arc<Vec<IndexMetadata>>, address_domain: bool) -> Self {
        Self {
            dataset,
            segments,
            address_domain,
            exclusive_coverage: Default::default(),
        }
    }

    /// The prefilter already restricts rows to the selected segments' coverage.
    /// That establishes row ownership only for fragments with a unique contributor
    /// in the *whole* logical index, including segments the caller left out.
    /// Check once per search, and only for a small, enumerable mask.
    async fn has_exclusive_coverage(&self, mask: &RowAddrMask) -> bool {
        *self
            .exclusive_coverage
            .get_or_init(|| async {
                let Some(first) = self.segments.first() else {
                    return false;
                };
                let Ok(indices) = self.dataset.load_indices().await else {
                    return false;
                };
                let mut siblings = indices
                    .iter()
                    .filter(|idx| idx.name == first.name)
                    .peekable();
                let Some(head) = siblings.next() else {
                    return false;
                };
                let physical = self.address_domain || !self.dataset.manifest.uses_stable_row_ids();
                if siblings.peek().is_none() {
                    let Some(bitmap) = &head.fragment_bitmap else {
                        return false;
                    };
                    return self.segments.len() == 1
                        && first.uuid == head.uuid
                        && (!physical
                            || mask.allow_list().is_some_and(|rows| {
                                rows.iter().all(|(&id, _)| bitmap.contains(id))
                            }));
                }
                // In the physical domain, overlaps outside the allow-list cannot
                // affect this search. Stable row IDs do not name physical fragments.
                let scope: RoaringBitmap = if physical {
                    let Some(rows) = mask.allow_list() else {
                        return false;
                    };
                    rows.iter().map(|(&id, _)| id).collect()
                } else {
                    let mut scope = RoaringBitmap::new();
                    for segment in self.segments.iter() {
                        let Some(bitmap) = &segment.fragment_bitmap else {
                            return false;
                        };
                        scope |= bitmap;
                    }
                    scope & self.dataset.fragment_bitmap().as_ref()
                };
                let selected: HashSet<_> = self.segments.iter().map(|idx| idx.uuid).collect();
                let mut claimed = RoaringBitmap::new();
                for sibling in std::iter::once(head).chain(siblings) {
                    let Some(bitmap) = &sibling.fragment_bitmap else {
                        return false;
                    };
                    if scope.is_disjoint(bitmap) {
                        continue;
                    }
                    if !selected.contains(&sibling.uuid) || !claimed.is_disjoint(bitmap) {
                        return false;
                    }
                    claimed |= &scope & bitmap;
                }
                claimed == scope
            })
            .await
    }
}

/// When late search stops for one query, given how many rows the prefilter allows.
///
/// Shared by the single-query and batch paths so both stop at the same row count
/// and take the fewer-than-k shortcut under the same condition.
struct LateSearchBudget {
    k: usize,
    /// Upper bound on the rows the prefilter allows, when the mask knows it.
    prefilter_rows: Option<usize>,
    /// Whether the query bounds the distance of its rows.
    has_distance_range: bool,
}

impl LateSearchBudget {
    fn new(prefilter_mask: &RowAddrMask, k: usize) -> Self {
        Self {
            k,
            prefilter_rows: prefilter_mask.max_len().map(|len| len as usize),
            has_distance_range: false,
        }
    }

    /// Record whether `query` has a distance range. The rows the shortcut
    /// returns are never scored, so they cannot be checked against one.
    fn with_distance_range_of(mut self, query: &Query) -> Self {
        self.has_distance_range = query.lower_bound.is_some() || query.upper_bound.is_some();
        self
    }

    /// Rows after which a query probes no further: `k`, or fewer when the
    /// prefilter allows fewer.
    fn stop_at(&self) -> usize {
        self.prefilter_rows.unwrap_or(usize::MAX).min(self.k)
    }

    /// An unbounded query can fit the entire mask, but probing hasn't found
    /// every allowed row. This is a cardinality test, not an ownership proof.
    fn has_small_unbounded_remainder(&self, found: usize) -> bool {
        !self.has_distance_range
            && self
                .prefilter_rows
                .is_some_and(|rows| found < rows && rows <= self.k)
    }

    async fn can_emit_from_mask(
        &self,
        found: usize,
        mask: &RowAddrMask,
        source: Option<&UnseenRowSource>,
    ) -> bool {
        self.has_small_unbounded_remainder(found)
            && match source {
                Some(source) => source.has_exclusive_coverage(mask).await,
                None => cfg!(test), // Only synthetic test indices have no backing dataset.
            }
    }
}

/// Those of `identifiers` whose vector in `column` an index with `metric` can
/// hold, in their original order.
///
/// A vector index has no entry for a row it could not index, so probing never
/// reaches one. The fewer-than-k shortcut returns the prefilter rows that
/// probing has not reached without scoring them, so it must drop these first:
/// no vector search matches a row the index left out. See
/// [`indexable_vectors`] for which rows those are.
///
/// `identifiers` are whatever the segment stores, and `address_domain` says
/// which that is. They are read and joined in that same domain and returned
/// in it, so the shortcut hands the rest of the pipeline the identifiers it
/// already works in. Reading a stored address as if it were a row id resolves
/// to a different row, or to none at all -- which here looks exactly like a
/// row whose vector is null, so every allowed row past the first fragment
/// would silently vanish.
async fn retain_rows_with_vectors(
    dataset: &Dataset,
    column: &str,
    identifiers: Vec<u64>,
    address_domain: bool,
    metric: DistanceType,
) -> Result<Vec<u64>> {
    if identifiers.is_empty() {
        return Ok(identifiers);
    }
    let (returned, batch) =
        take_unseen_vectors(dataset, column, &identifiers, address_domain).await?;
    let vectors = KNNVectorDistanceExec::resolve_vector_column(&batch, column)?;
    let indexable = indexable_vectors(&vectors, metric)?;
    // Join on the returned identity: a take may omit or reorder rows.
    let with_vectors = returned
        .values()
        .iter()
        .enumerate()
        .filter(|(row, _)| indexable[*row])
        .map(|(_, identifier)| *identifier)
        .collect::<HashSet<_>>();
    Ok(identifiers
        .into_iter()
        .filter(|identifier| with_vectors.contains(identifier))
        .collect())
}

/// For each row of `vectors`, whether an index with `metric` holds an entry
/// for it.
///
/// Index builds drop a row whose vector is null, has a null element or, for
/// float vectors, a non-finite element (`KeepFiniteVectors`). A cosine index
/// normalizes first, so a zero vector, whose normalized form is `NaN`, is
/// dropped as well, while a null element counts as zero there: normalizing
/// does not keep element nulls, so `[1.0, NULL]` stays in the index. Other
/// column types keep the plain null check.
fn indexable_vectors(vectors: &ArrayRef, metric: DistanceType) -> Result<Vec<bool>> {
    let Some(fsl) = vectors.as_fixed_size_list_opt() else {
        return Ok((0..vectors.len())
            .map(|row| vectors.is_valid(row))
            .collect());
    };
    let is_float = matches!(
        fsl.value_type(),
        DataType::Float16 | DataType::Float32 | DataType::Float64
    );
    // Check what the build checks: the normalized vectors under cosine, whose
    // elements carry no nulls, and the vectors themselves otherwise. Only the
    // row nulls are read from `fsl`.
    let normalized = if is_float && metric == DistanceType::Cosine && fsl.value_length() > 0 {
        Some(lance_linalg::kernels::normalize_fsl(fsl)?)
    } else {
        None
    };
    let checked = normalized.as_ref().unwrap_or(fsl);
    Ok((0..fsl.len())
        .map(|row| {
            let vector = checked.value(row);
            fsl.is_valid(row)
                && vector.null_count() == 0
                && (!is_float || is_all_finite(vector.as_ref()))
        })
        .collect())
}

/// Whether every element of a float vector is finite.
fn is_all_finite(values: &dyn Array) -> bool {
    match values.data_type() {
        DataType::Float16 => values
            .as_primitive::<arrow::datatypes::Float16Type>()
            .values()
            .iter()
            .all(|v| v.is_finite()),
        DataType::Float32 => values
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|v| v.is_finite()),
        DataType::Float64 => values
            .as_primitive::<arrow::datatypes::Float64Type>()
            .values()
            .iter()
            .all(|v| v.is_finite()),
        _ => true,
    }
}

/// Read `column` for `identifiers`, returning the identifier of each row read
/// along with the batch holding its vectors.
///
/// See [`retain_rows_with_vectors`] for the domain of the identifiers.
async fn take_unseen_vectors(
    dataset: &Dataset,
    column: &str,
    identifiers: &[u64],
    address_domain: bool,
) -> Result<(UInt64Array, RecordBatch)> {
    let identity = if address_domain { ROW_ADDR } else { ROW_ID };
    let batch = if address_domain {
        let dataset = Arc::new(dataset.clone());
        let projection = Arc::new(
            ProjectionRequest::try_from_columns([column], dataset.schema())?
                .into_projection_plan(dataset.clone())?,
        );
        TakeBuilder::try_new_from_addresses(dataset, identifiers.to_vec(), projection)?
            .with_row_address(true)
            .execute()
            .await?
    } else {
        let projection = ProjectionRequest::try_from_columns([column, ROW_ID], dataset.schema())?;
        dataset.take_rows(identifiers, projection).await?
    };
    let returned = batch
        .column_by_name(identity)
        .ok_or_else(|| {
            Error::internal(format!(
                "take of unseen prefilter rows is missing {identity}"
            ))
        })?
        .as_primitive::<UInt64Type>()
        .clone();
    Ok((returned, batch))
}

/// Score the multivector rows that the fewer-than-k shortcut found unprobed.
///
/// This search is for one query vector, and its distances are summed with those
/// of the query's other vectors into the distance of a row. An unscored row
/// would turn that sum infinite whatever the other vectors found, so these rows
/// get their real distance, on the scale `index` reports its own distances in.
/// Rows without a vector are dropped.
async fn score_unseen_multivectors(
    dataset: &Dataset,
    column: &str,
    identifiers: Vec<u64>,
    address_domain: bool,
    index: &dyn VectorIndex,
    query: &Query,
) -> Result<RecordBatch> {
    if identifiers.is_empty() {
        return Ok(RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone()));
    }
    let (returned, batch) =
        take_unseen_vectors(dataset, column, &identifiers, address_domain).await?;
    let metric = index.metric_type();
    let (native_scale, _) = vector_index_distance_scales(metric, [index.index_type()], []);
    let scored = compute_distance(query.key.clone(), metric, column, batch).await?;
    let (distances, row_ids): (Vec<_>, Vec<_>) = scored[DIST_COL]
        .as_primitive::<Float32Type>()
        .iter()
        .zip(returned.values())
        .filter_map(|(distance, row_id)| {
            let distance = distance.filter(|distance| !distance.is_nan())?;
            Some((distance * native_scale, *row_id))
        })
        .unzip();
    Ok(RecordBatch::try_new(
        KNN_INDEX_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(distances)),
            Arc::new(UInt64Array::from(row_ids)),
        ],
    )?)
}

/// Whether an index segment can still produce rows. A segment whose fragments all
/// moved to newer deltas cannot, so late search skips it instead of probing it to
/// `maximum_nprobes`.
fn segment_owns_rows(seg_mask: Option<&RowAddrMask>) -> bool {
    !seg_mask.is_some_and(|mask| mask.max_len() == Some(0))
}

struct LatePartitionSearchControl {
    state: Arc<ANNIvfEarlySearchResults>,
    max_results: usize,
    seg_mask: Option<Arc<RowAddrMask>>,
}

/// A query prefilter restricted to the fragments owned by one physical index segment.
///
/// The shared dataset prefilter covers the union of every segment.  When an in-place
/// update removes a fragment from an older segment's metadata, this additional mask
/// keeps that segment's stale physical rows out of its local top-k.
pub struct SegmentPreFilter {
    base: Arc<DatasetPreFilter>,
    ownership_mask: Arc<RowAddrMask>,
    always_intersect: bool,
    final_mask: Mutex<Option<Arc<RowAddrMask>>>,
    lookup_mask: OnceLock<PreparedRowAddrMask>,
    probed_rows: AtomicUsize,
}

impl SegmentPreFilter {
    pub fn new(base: Arc<DatasetPreFilter>, ownership_mask: Arc<RowAddrMask>) -> Self {
        Self {
            base,
            ownership_mask,
            always_intersect: false,
            final_mask: Mutex::new(None),
            lookup_mask: OnceLock::new(),
            probed_rows: AtomicUsize::new(0),
        }
    }

    /// Always intersect `base` with `ownership_mask`, even when `base.only_deletions()`
    /// is true (e.g., when `base` restricts to an explicit fragment subset that may be
    /// narrower than the segment's owned fragments).
    pub fn with_mask(base: Arc<DatasetPreFilter>, ownership_mask: Arc<RowAddrMask>) -> Self {
        Self {
            base,
            ownership_mask,
            always_intersect: true,
            final_mask: Mutex::new(None),
            lookup_mask: OnceLock::new(),
            probed_rows: AtomicUsize::new(0),
        }
    }

    fn prepared_lookup(&self, num_rows_lower_bound: usize) -> Option<&PreparedRowAddrMask> {
        if let Some(lookup) = self.lookup_mask.get() {
            return Some(lookup);
        }
        let total = self
            .probed_rows
            .fetch_add(num_rows_lower_bound, Ordering::Relaxed)
            .saturating_add(num_rows_lower_bound);
        (total >= 65536).then(|| {
            self.lookup_mask
                .get_or_init(|| PreparedRowAddrMask::for_probe_rows(self.mask(), total))
        })
    }
}

#[lance_derive::async_trait]
impl PreFilter for SegmentPreFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.base.wait_for_ready().await?;
        let mut final_mask = self.final_mask.lock().unwrap();
        final_mask.get_or_insert_with(|| {
            if mask_selects_nothing(&self.ownership_mask) {
                return self.ownership_mask.clone();
            }
            // The ownership mask is an allow list of the live rows of this segment's
            // fragments at the dataset's current version, all of which a deletions-only
            // base also selects, so the intersection is the ownership mask itself.
            // Reusing it avoids copying the dataset-wide mask for every segment.
            if !self.always_intersect && self.base.only_deletions() {
                return self.ownership_mask.clone();
            }
            let base_mask = self.base.mask();
            if mask_selects_nothing(&base_mask) || self.ownership_mask.is_select_all() {
                return base_mask;
            }
            Arc::new(base_mask.intersect_ref(&self.ownership_mask))
        });
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.final_mask
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|mask| mask_selects_nothing(mask))
            || self.base.selects_nothing()
    }

    // A deletions-only base may still restrict rows to the selected segments'
    // fragments, so it is not `is_empty` when a scan selects one segment out of
    // several. Its final mask is the ownership mask either way (see
    // `wait_for_ready`), so a partition the ownership mask fully selects can still
    // take the no-filter fast path.
    fn needs_partition_row_ids(&self) -> bool {
        !self.always_intersect && self.base.only_deletions()
    }

    fn deletions_only(&self) -> bool {
        !self.always_intersect && self.base.only_deletions()
    }

    fn is_empty_for(&self, rows: &RowAddrTreeMap) -> bool {
        !self.always_intersect
            && self.base.only_deletions()
            && self.ownership_mask.selects_all(rows)
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.final_mask
            .lock()
            .unwrap()
            .as_ref()
            .expect("mask called without call to wait_for_ready")
            .clone()
    }

    /// `filter_row_ids` below is exactly `mask().selected_indices`: the
    /// ownership restriction is already part of the final mask.
    fn is_mask_equivalent(&self) -> bool {
        true
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        if let Some(mask) = self.prepared_lookup(row_ids.size_hint().0) {
            return mask.selected_indices(row_ids);
        }
        self.mask().selected_indices(row_ids)
    }

    fn filter_row_offsets_into(&self, row_ids: &[u64], out: &mut Vec<u32>) {
        match self.prepared_lookup(row_ids.len()) {
            Some(mask) => mask.selected_offsets_into(row_ids, out),
            None => self.mask().selected_offsets_into(row_ids.iter(), out),
        }
    }
}

/// Replace a search result's stored row addresses with row ids.
///
/// A row whose address no longer resolves -- deleted, or moved by a rewrite
/// the segment has not caught up with -- is dropped rather than reported under
/// whatever row now occupies its slot.
pub fn translate_hits_to_row_ids(
    batch: RecordBatch,
    lookup: &RowAddrToRowId,
) -> DataFusionResult<RecordBatch> {
    let row_addrs = batch[ROW_ID].as_primitive::<UInt64Type>();
    let mut row_ids = Vec::with_capacity(row_addrs.len());
    let mut keep = Vec::with_capacity(row_addrs.len());
    for (offset, row_addr) in row_addrs.values().iter().enumerate() {
        if let Some(row_id) = lookup(*row_addr) {
            row_ids.push(row_id);
            keep.push(offset as u32);
        }
    }
    let batch = if keep.len() == row_addrs.len() {
        batch
    } else {
        batch.take(&UInt32Array::from(keep))?
    };
    Ok(batch.replace_column_by_name(ROW_ID, Arc::new(UInt64Array::from(row_ids)))?)
}

/// The cached [`SegmentOwnershipMaskKey`] entry of `index` at the dataset's
/// version; `None` when the segment needs no restriction.
pub async fn segment_ownership_mask(
    dataset: &Arc<Dataset>,
    index: &IndexMetadata,
) -> Result<Option<Arc<RowAddrMask>>> {
    let Some(owned_fragments) = index.fragment_bitmap.as_ref() else {
        return Ok(None);
    };
    let address_domain = index.results_are_row_addrs();
    let key = SegmentOwnershipMaskKey {
        uuid: &index.uuid,
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    let loader_dataset = dataset.clone();
    let mask = dataset
        .index_cache
        .get_or_insert_with_key(key, || async move {
            // Cloned only on a miss so a cache hit does not copy the bitmap.
            futures::future::OptionFuture::from(DatasetPreFilter::create_restricted_deletion_mask(
                loader_dataset,
                owned_fragments.clone(),
                // This mask is checked against the identifiers the segment
                // stores, the same way the shared prefilter is, so it follows
                // the segment's own domain. The cache key names the segment,
                // whose domain is fixed, so entries never collide.
                address_domain,
            ))
            .await
            .transpose()
        })
        .await?;
    Ok((*mask).clone())
}

/// The `ef` of each segment of `indices` that `query.segment_ef` searches with
/// less than the query's `ef`, by segment uuid.
///
/// Shares come from each segment's live rows over the whole dataset, not from
/// the probed partitions, so every partition of a segment gets the same `ef`;
/// see [`SegmentEfPolicy::Proportional`] for what partition skew does to it.
///
/// Empty, so every segment keeps the query's `ef`, for a single segment, the
/// uniform policy, or when the manifest cannot tell how many rows (or deleted
/// rows) some segment covers: a segment without a fragment bitmap, or a fragment
/// without a recorded row count.
fn delta_segment_efs(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    query: &Query,
) -> DataFusionResult<HashMap<Uuid, usize>> {
    if indices.len() < 2 || query.segment_ef.policy == SegmentEfPolicy::Uniform {
        return Ok(HashMap::new());
    }
    let fragments: HashMap<u64, _> = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect();
    let mut segments = Vec::with_capacity(indices.len());
    for index in indices {
        let Some(bitmap) = index.fragment_bitmap.as_ref() else {
            return Ok(HashMap::new());
        };
        let mut segment = SegmentRows {
            rows: 0,
            dead_rows: 0,
        };
        for fragment_id in bitmap.iter() {
            // A fragment retired from the dataset holds no live rows.
            let Some(fragment) = fragments.get(&u64::from(fragment_id)) else {
                continue;
            };
            let deleted = match &fragment.deletion_file {
                None => Some(0),
                Some(deletion_file) => deletion_file.num_deleted_rows,
            };
            let (Some(rows), Some(deleted)) = (fragment.physical_rows, deleted) else {
                return Ok(HashMap::new());
            };
            segment.rows += rows;
            segment.dead_rows += deleted.min(rows);
        }
        segments.push(segment);
    }

    let ef = HnswQueryParams::from(query).ef;
    let k = query.k * query.refine_factor.unwrap_or(1) as usize;
    if ef < k {
        // The search itself rejects this ef; leave every segment to report it.
        return Ok(HashMap::new());
    }
    let efs = segment_efs(ef, k, &segments, &query.segment_ef)?;
    Ok(indices
        .iter()
        .zip(efs)
        .filter(|(_, segment_ef)| *segment_ef != ef)
        .map(|(index, segment_ef)| (index.uuid, segment_ef))
        .collect())
}

/// The rows of the fragments that `index` covers, deleted or not, or `None` when
/// the manifest does not record them.
fn covered_rows(dataset: &Dataset, index: &IndexMetadata) -> Option<u64> {
    let covered = index.fragment_bitmap.as_ref()?;
    dataset
        .manifest
        .fragments
        .iter()
        .filter(|fragment| covered.contains(fragment.id as u32))
        .map(|fragment| fragment.physical_rows.map(|rows| rows as u64))
        .sum()
}

async fn prefilter_for_segment(
    dataset: Arc<Dataset>,
    index: &IndexMetadata,
    base: Arc<DatasetPreFilter>,
) -> Result<Arc<dyn PreFilter>> {
    match segment_ownership_mask(&dataset, index).await? {
        Some(ownership_mask) => Ok(Arc::new(SegmentPreFilter::new(base, ownership_mask))),
        None => Ok(base),
    }
}

impl PartitionSearchControl for LatePartitionSearchControl {
    fn should_stop(&self) -> bool {
        self.state.num_results_found.load(Ordering::Relaxed) >= self.max_results
    }

    fn record_batch(&self, batch: &RecordBatch) {
        // The batch this sees is the raw partition result; the stream applies the
        // segment restriction afterwards, so only the rows that survive it may count
        // towards the shared budget.
        self.state
            .record_late_batch(batch, self.seg_mask.as_deref());
    }
}

/// Drop the rows of `batch` whose fragment the segment no longer owns.
///
/// A segment's index file can still hold rows for fragments that were pruned from its
/// `fragment_bitmap`, for example after an in-place column update. Once a newer delta
/// owns such a fragment, those rows must not reach the query, and they must not reach
/// the shared search accounting either: a stale row that is counted and only dropped
/// later can satisfy the `k` budget on its own, so the segment that owns the fresh
/// copy stops probing and the query returns fewer than `k` current rows.
fn restrict_to_segment(
    batch: RecordBatch,
    seg_mask: Option<&RowAddrMask>,
) -> DataFusionResult<RecordBatch> {
    let Some(seg_mask) = seg_mask else {
        return Ok(batch);
    };
    if batch.num_rows() == 0 {
        return Ok(batch);
    }
    let keep = BooleanArray::from_iter(
        batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .map(|&id| Some(seg_mask.selected(id))),
    );
    if keep.false_count() == 0 {
        return Ok(batch);
    }
    arrow::compute::filter_record_batch(&batch, &keep)
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

struct RestrictedPreFilter {
    inner: Arc<dyn PreFilter>,
    restriction: Arc<RowAddrMask>,
}

#[lance_derive::async_trait]
impl PreFilter for RestrictedPreFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.inner.wait_for_ready().await
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.inner.selects_nothing()
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(self.inner.mask().as_ref().clone() & self.restriction.as_ref().clone())
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask().selected_indices(row_ids)
    }
}

/// Segment-scoped wrapper over a `PreFilter` + `RowAddrMask` restriction that
/// computes the intersection at most once per segment and short-circuits
/// pointer-equal, allow-all, and empty masks without cloning Roaring bitmaps on
/// every probed partition.
struct CachedRestrictedPreFilter {
    inner: Arc<dyn PreFilter>,
    restriction: Arc<RowAddrMask>,
    cached_mask: OnceLock<Arc<RowAddrMask>>,
}

impl CachedRestrictedPreFilter {
    fn new(inner: Arc<dyn PreFilter>, restriction: Arc<RowAddrMask>) -> Self {
        Self {
            inner,
            restriction,
            cached_mask: OnceLock::new(),
        }
    }

    fn compute_mask(&self) -> Arc<RowAddrMask> {
        use lance_select::RowSetOps;

        let inner_mask = self.inner.mask();
        if Arc::ptr_eq(&inner_mask, &self.restriction) || mask_selects_nothing(&inner_mask) {
            return inner_mask;
        }
        if mask_selects_nothing(&self.restriction) {
            return self.restriction.clone();
        }
        if matches!(inner_mask.as_ref(), RowAddrMask::BlockList(b) if b.is_empty()) {
            return self.restriction.clone();
        }
        Arc::new(inner_mask.intersect_ref(&self.restriction))
    }
}

#[lance_derive::async_trait]
impl PreFilter for CachedRestrictedPreFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.inner.wait_for_ready().await
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.inner.selects_nothing()
            || mask_selects_nothing(&self.restriction)
            || self
                .cached_mask
                .get()
                .is_some_and(|mask| mask_selects_nothing(mask))
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.cached_mask.get_or_init(|| self.compute_mask()).clone()
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask().selected_indices(row_ids)
    }
}

async fn cached_quantized_partition<Fut: Future<Output = DataFusionResult<RecordBatch>> + Send>(
    cache: Option<&QuantizedRefinementCache>,
    partition_id: usize,
    dist_q_c: f32,
    load: impl FnOnce() -> Fut + Send,
) -> DataFusionResult<RecordBatch> {
    let Some(cache) = cache else {
        return load().await;
    };
    let key = QuantizedRefinementKey {
        identity: cache.identity,
        partition_id,
        dist_q_c,
    };
    let result = cache
        .cache
        .get_or_insert_with_key(key, || async {
            let batch = load().await?;
            QuantizedRefinementResult::copy_from(&batch)
        })
        .await?;
    Ok(result.0.clone())
}

fn quantized_top_k(batch: &RecordBatch, query: &Query) -> Result<RecordBatch> {
    let row_ids = batch
        .column_by_name(ROW_ID)
        .ok_or_else(|| Error::internal("quantized refinement result has no row-id column"))?
        .as_primitive::<UInt64Type>();
    let distances = batch
        .column_by_name(DIST_COL)
        .ok_or_else(|| Error::internal("quantized refinement result has no distance column"))?
        .as_primitive::<Float32Type>();
    if row_ids.len() != distances.len() {
        return Err(Error::internal(format!(
            "quantized refinement returned {} row ids and {} distances",
            row_ids.len(),
            distances.len()
        )));
    }

    let lower_bound = query.lower_bound.unwrap_or(f32::MIN);
    let upper_bound = query.upper_bound.unwrap_or(f32::MAX);
    let mut top_results = BinaryHeap::with_capacity(query.k.min(row_ids.len()));
    for row_idx in 0..row_ids.len() {
        if row_ids.is_null(row_idx) || distances.is_null(row_idx) {
            continue;
        }
        let distance = distances.value(row_idx);
        if distance.is_nan() || distance < lower_bound || distance >= upper_bound {
            continue;
        }
        let node = (OrderedFloat(distance), row_ids.value(row_idx));
        if top_results.len() < query.k {
            top_results.push(node);
        } else if top_results.peek().is_some_and(|farthest| farthest > &node) {
            top_results.pop();
            top_results.push(node);
        }
    }

    let mut ordered = top_results.into_vec();
    ordered.sort_unstable();
    let mut row_ids = Vec::with_capacity(ordered.len());
    let mut distances = Vec::with_capacity(ordered.len());
    for (distance, row_id) in ordered {
        row_ids.push(row_id);
        distances.push(distance.0);
    }
    Ok(RecordBatch::try_new(
        KNN_INDEX_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(distances)),
            Arc::new(UInt64Array::from(row_ids)),
        ],
    )?)
}

fn wrap_candidate_prefilter(
    pre_filter: &Arc<dyn PreFilter>,
    seg_mask: &Option<Arc<RowAddrMask>>,
) -> Arc<dyn PreFilter> {
    match seg_mask {
        Some(restriction) => Arc::new(CachedRestrictedPreFilter::new(
            pre_filter.clone(),
            restriction.clone(),
        )),
        None => pre_filter.clone(),
    }
}

/// Bounded `O(k)` streaming top-`k` merger for per-partition quantized
/// refinement batches, preserving `(distance ASC, row_id ASC)` ordering while
/// allowing callers to drop each partition batch immediately after recording.
struct QuantizedTopKHeap {
    k: usize,
    batches_seen: usize,
    single: Option<RecordBatch>,
    heap: BinaryHeap<(OrderedFloat, u64)>,
}

impl QuantizedTopKHeap {
    fn new(k: usize) -> Self {
        Self {
            k,
            batches_seen: 0,
            single: None,
            heap: BinaryHeap::new(),
        }
    }

    fn push_rows(&mut self, batch: &RecordBatch) {
        let distances = batch.column(0).as_primitive::<Float32Type>();
        let row_ids = batch.column(1).as_primitive::<UInt64Type>();
        for row_idx in 0..batch.num_rows() {
            if row_ids.is_null(row_idx) || distances.is_null(row_idx) {
                continue;
            }
            let distance = distances.value(row_idx);
            if distance.is_nan() {
                continue;
            }
            let node = (OrderedFloat(distance), row_ids.value(row_idx));
            if self.heap.len() < self.k {
                self.heap.push(node);
            } else if self.heap.peek().is_some_and(|farthest| farthest > &node) {
                self.heap.pop();
                self.heap.push(node);
            }
        }
    }

    fn push_batch(&mut self, batch: &RecordBatch) {
        if self.k == 0 {
            return;
        }
        if self.batches_seen == 0 && batch.num_rows() <= self.k {
            self.batches_seen = 1;
            self.single = Some(batch.clone());
            return;
        }
        if let Some(first) = self.single.take() {
            self.heap.reserve(self.k);
            self.push_rows(&first);
        } else if self.batches_seen == 0 {
            self.heap.reserve(self.k);
        }
        self.batches_seen += 1;
        self.push_rows(batch);
    }

    fn finish(self) -> Result<RecordBatch> {
        if self.batches_seen == 0 || self.k == 0 {
            return Ok(RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone()));
        }
        if let Some(single) = self.single {
            return Ok(single);
        }
        let mut ordered = self.heap.into_vec();
        ordered.sort_unstable();
        let mut distances = Vec::with_capacity(ordered.len());
        let mut row_ids = Vec::with_capacity(ordered.len());
        for (distance, row_id) in ordered {
            distances.push(distance.0);
            row_ids.push(row_id);
        }
        Ok(RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(distances)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )?)
    }
}

fn validate_quantized_refine_candidate_limit(
    index: &dyn VectorIndex,
    query: &Query,
    quantized_refine_factor: Option<u32>,
) -> DataFusionResult<Option<usize>> {
    let Some(factor) = quantized_refine_factor else {
        return Ok(None);
    };
    if !matches!(
        index.index_type(),
        IndexType::IvfRq | IndexType::IvfSq | IndexType::IvfHnswSq
    ) {
        return Err(DataFusionError::NotImplemented(format!(
            "quantized refinement requires an IVF_RQ flat, IVF_SQ, or IVF_HNSW_SQ index, got {}",
            index.index_type()
        )));
    }
    if matches!(index.index_type(), IndexType::IvfSq | IndexType::IvfHnswSq)
        && let Quantizer::Scalar(sq) = index.quantizer()
        && sq.num_bits() != 8
    {
        return Err(DataFusionError::NotImplemented(format!(
            "quantized refinement requires SQ8, got SQ num_bits={}",
            sq.num_bits()
        )));
    }
    let candidate_count = query.k.checked_mul(factor as usize).ok_or_else(|| {
        DataFusionError::Execution(format!(
            "quantized refinement candidate count overflows: k={} factor={factor}",
            query.k
        ))
    })?;
    if index.index_type() == IndexType::IvfHnswSq {
        match query.ef {
            Some(ef) if ef < candidate_count => {
                return Err(DataFusionError::Execution(format!(
                    "ef must be greater than or equal to the quantized refinement candidate count: ef={ef}, candidate_count={candidate_count}"
                )));
            }
            None => {
                candidate_count.checked_add(candidate_count / 2).ok_or_else(|| {
                    DataFusionError::Execution(format!(
                        "default HNSW ef overflows for quantized refinement candidate_count={candidate_count}"
                    ))
                })?;
            }
            Some(_) => {}
        }
    }
    Ok(Some(candidate_count))
}

fn effective_query_parallelism(
    query: &Query,
    index: &dyn VectorIndex,
    target_partitions: Option<usize>,
) -> usize {
    let cpu_pool_size = capped_cpu_pool_size(get_num_compute_intensive_cpus(), target_partitions);
    effective_query_parallelism_for(
        query,
        cpu_pool_size,
        index.auto_query_parallelism(cpu_pool_size),
    )
}

/// The session's `target_partitions` when a caller set it, `None` when a Lance
/// session left it at DataFusion's default.
///
/// A session Lance did not build carries no marker, so its value counts as set,
/// and so does a value changed after Lance built the session. A later change
/// to the default value itself cannot be told apart; set
/// `LanceExecutionOptions::target_partition` to limit a session reliably.
fn explicit_target_partitions(config: &SessionConfig) -> Option<usize> {
    let target = config.target_partitions();
    let is_default = config
        .get_extension::<DefaultTargetPartitions>()
        .is_some_and(|default| default.0 == target);
    (!is_default).then_some(target)
}

/// Caps the CPU pool at `target_partitions` only when a caller set it (#7087).
///
/// DataFusion's default `target_partitions` is the core count. Capping at that
/// would undo a `LANCE_CPU_THREADS` set above the core count, which is how callers
/// oversubscribe partition search: each probed partition is loaded from object
/// storage, so an 8-CPU container would otherwise load at most 8 at a time.
fn capped_cpu_pool_size(cpu_pool_size: usize, target_partitions: Option<usize>) -> usize {
    target_partitions
        .map_or(cpu_pool_size, |target| cpu_pool_size.min(target))
        .max(1)
}

fn effective_query_parallelism_for(
    query: &Query,
    cpu_pool_size: usize,
    auto_parallelism: usize,
) -> usize {
    let cpu_pool_size = cpu_pool_size.max(1);
    match query.query_parallelism {
        -1 => cpu_pool_size,
        0 => auto_parallelism.clamp(1, cpu_pool_size),
        n if n > 0 => (n as usize).min(cpu_pool_size).max(1),
        _ => 1,
    }
}

/// Per-delta [`MetricsCollector`] wrapper that counts partition cache lookups
/// (hits + misses) during one `search_partitions` call so shared-heap WaRP
/// preloads record the exact number of partitions touched when a pending filter
/// turns empty.
struct ProbeCountingMetrics {
    inner: IndexMetrics,
    cache_lookups: AtomicUsize,
}

impl ProbeCountingMetrics {
    fn new(inner: IndexMetrics) -> Self {
        Self {
            inner,
            cache_lookups: AtomicUsize::new(0),
        }
    }

    fn cache_lookups(&self) -> usize {
        self.cache_lookups.load(Ordering::Relaxed)
    }
}

impl MetricsCollector for ProbeCountingMetrics {
    fn records_index_segments(&self) -> bool {
        self.inner.records_index_segments()
    }

    fn record_index_segments(&self, segments: &[String]) {
        self.inner.record_index_segments(segments);
    }

    fn record_timing(&self, stage: IndexTiming, duration: std::time::Duration) {
        self.inner.record_timing(stage, duration);
    }

    fn record_parts_loaded(&self, num_parts: usize) {
        self.inner.record_parts_loaded(num_parts);
    }

    fn record_index_loads(&self, num_indexes: usize) {
        self.inner.record_index_loads(num_indexes);
    }

    fn record_comparisons(&self, num_comparisons: usize) {
        self.inner.record_comparisons(num_comparisons);
    }

    fn record_index_cache_hits(&self, num_hits: usize) {
        self.cache_lookups.fetch_add(num_hits, Ordering::Relaxed);
        self.inner.record_index_cache_hits(num_hits);
    }

    fn record_index_cache_misses(&self, num_misses: usize) {
        self.cache_lookups.fetch_add(num_misses, Ordering::Relaxed);
        self.inner.record_index_cache_misses(num_misses);
    }

    fn record_batch_reads(&self, num_reads: usize) {
        self.inner.record_batch_reads(num_reads);
    }

    fn record_single_page_reads(&self, num_reads: usize) {
        self.inner.record_single_page_reads(num_reads);
    }

    fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
        self.inner.io_stats()
    }

    fn read_budget(&self) -> Option<lance_io::read_budget::BudgetReader> {
        self.inner.read_budget()
    }
}

fn validate_initial_partition_inputs(
    index: &dyn VectorIndex,
    partitions: &UInt32Array,
    q_c_dists: &Float32Array,
    minimum_nprobes: usize,
) -> DataFusionResult<()> {
    if partitions.len() != q_c_dists.len() {
        return Err(DataFusionError::from(Error::invalid_input(format!(
            "partition count {} does not match centroid distance count {}",
            partitions.len(),
            q_c_dists.len()
        ))));
    }
    let total_partitions = index.total_partitions();
    for idx in 0..minimum_nprobes {
        let part_id = partitions.value(idx) as usize;
        if part_id >= total_partitions {
            return Err(DataFusionError::from(Error::index(format!(
                "partition id {part_id} is out of range of {total_partitions} partitions"
            ))));
        }
    }
    Ok(())
}

fn search_admitted_partitions<St, Search, Fut, Output>(
    probes: St,
    partitions: Arc<UInt32Array>,
    memory: Option<SegmentSearchMemory>,
    parallelism: usize,
    mut search: Search,
) -> impl Stream<Item = Output>
where
    St: Stream<Item = usize> + Unpin,
    Search: FnMut(usize) -> Fut,
    Fut: Future<Output = Output>,
{
    admit_partitions(probes, memory, move |idx| partitions.value(*idx) as usize)
        .map(move |probe| {
            let work =
                probe.map(|work| with_partition_memory(work.reservation, search(work.probe)));
            async move { Some(work?.await) }
        })
        .buffered(parallelism)
        .filter_map(std::future::ready)
}

impl ANNIvfSubIndexExec {
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    async fn search_partition(
        index: Arc<dyn VectorIndex>,
        query: Query,
        part_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
    ) -> DataFusionResult<RecordBatch> {
        Self::search_partition_with_rq_context(
            index,
            query,
            part_id,
            pre_filter,
            None,
            metrics,
            seg_mask,
            quantized_refine_factor,
            result_cache,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_partition_with_rq_context(
        index: Arc<dyn VectorIndex>,
        query: Query,
        part_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        candidate_prefilter: Option<Arc<dyn PreFilter>>,
        metrics: Arc<AnnIndexMetrics>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
    ) -> DataFusionResult<RecordBatch> {
        let candidate_limit = validate_quantized_refine_candidate_limit(
            index.as_ref(),
            &query,
            quantized_refine_factor,
        )?;
        Self::search_partition_validated(
            index,
            query,
            part_id,
            pre_filter,
            candidate_prefilter,
            metrics,
            seg_mask,
            candidate_limit,
            result_cache,
            rq_query_context,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_partition_validated(
        index: Arc<dyn VectorIndex>,
        query: Query,
        part_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        candidate_prefilter: Option<Arc<dyn PreFilter>>,
        metrics: Arc<AnnIndexMetrics>,
        seg_mask: Option<Arc<RowAddrMask>>,
        candidate_limit: Option<usize>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
    ) -> DataFusionResult<RecordBatch> {
        let is_fused_rq = candidate_limit.is_some()
            && query.lower_bound.is_none()
            && query.upper_bound.is_none()
            && index.as_any().is::<RabitIndex>()
            && rq_query_context.is_some();
        let batch = if let (Some(cache), Some(_)) = (&result_cache, candidate_limit) {
            let key = QuantizedRefinementKey {
                identity: cache.identity,
                partition_id: part_id,
                dist_q_c: query.dist_q_c,
            };
            let result = cache
                .cache
                .get_or_insert_with_key(key, || async {
                    let batch = Self::compute_partition(
                        index,
                        query.clone(),
                        part_id,
                        pre_filter,
                        candidate_prefilter,
                        metrics.clone(),
                        seg_mask,
                        candidate_limit,
                        rq_query_context,
                    )
                    .await?;
                    if is_fused_rq {
                        Ok(QuantizedRefinementResult::from_owned(batch))
                    } else {
                        QuantizedRefinementResult::copy_from(&batch)
                    }
                })
                .await?;
            result.0.clone()
        } else {
            Self::compute_partition(
                index,
                query,
                part_id,
                pre_filter,
                candidate_prefilter,
                metrics.clone(),
                seg_mask,
                candidate_limit,
                rq_query_context,
            )
            .await?
        };
        metrics.baseline_metrics.record_output(batch.num_rows());
        Ok(batch)
    }

    #[allow(clippy::too_many_arguments)]
    async fn compute_partition(
        index: Arc<dyn VectorIndex>,
        query: Query,
        part_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        candidate_prefilter: Option<Arc<dyn PreFilter>>,
        metrics: Arc<AnnIndexMetrics>,
        seg_mask: Option<Arc<RowAddrMask>>,
        candidate_limit: Option<usize>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
    ) -> DataFusionResult<RecordBatch> {
        let batch = if let Some(candidate_limit) = candidate_limit {
            let index_type = index.index_type();
            if index_type == IndexType::IvfRq
                && query.lower_bound.is_none()
                && query.upper_bound.is_none()
                && let Some(rabit_index) = index.as_any().downcast_ref::<RabitIndex>()
                && let Some(rq_query_context) = rq_query_context.as_deref()
            {
                let candidate_prefilter = candidate_prefilter
                    .unwrap_or_else(|| wrap_candidate_prefilter(&pre_filter, &seg_mask));
                return rabit_index
                    .search_and_refine_quantized_partition(
                        part_id,
                        &query,
                        pre_filter,
                        candidate_prefilter,
                        seg_mask,
                        &metrics.index_metrics,
                        candidate_limit,
                        rq_query_context,
                    )
                    .await
                    .map_err(|e| {
                        DataFusionError::from(e)
                            .context("failed to search and refine quantized partition")
                    });
            }
            let candidate_prefilter: Arc<dyn PreFilter> = match &seg_mask {
                Some(restriction) => Arc::new(RestrictedPreFilter {
                    inner: pre_filter,
                    restriction: restriction.clone(),
                }),
                None => pre_filter,
            };
            if index_type == IndexType::IvfSq {
                // SQ8 already scores every selected row at its full precision.
                // Native flat search applies bounds before truncating the heap.
                let mut sq_query = query.clone();
                sq_query.refine_factor = None;
                let batch = index
                    .search_in_partition(
                        part_id,
                        &sq_query,
                        candidate_prefilter,
                        &metrics.index_metrics,
                    )
                    .await?;
                restrict_to_segment(batch, seg_mask.as_deref())?
            } else if index_type == IndexType::IvfRq
                && (query.lower_bound.is_some() || query.upper_bound.is_some())
            {
                // Fast and Accurate scores use different scales. Let the
                // existing Accurate range search choose candidates so bounds
                // apply before top-k truncation.
                let mut accurate_query = query.clone();
                accurate_query.approx_mode = ApproxMode::Accurate;
                accurate_query.refine_factor = None;
                let batch = index
                    .search_in_partition(
                        part_id,
                        &accurate_query,
                        candidate_prefilter,
                        &metrics.index_metrics,
                    )
                    .await
                    .map_err(|e| {
                        DataFusionError::from(e)
                            .context("failed to search bounded quantized refinement candidates")
                    })?;
                restrict_to_segment(batch, seg_mask.as_deref())?
            } else {
                let mut coarse_query = query.clone();
                coarse_query.refine_factor = None;
                if index_type == IndexType::IvfRq {
                    coarse_query.approx_mode = ApproxMode::Fast;
                    coarse_query.lower_bound = None;
                    coarse_query.upper_bound = None;
                } else {
                    coarse_query.k = candidate_limit;
                }
                let candidates = index
                    .search_in_partition_with_candidates(
                        part_id,
                        &coarse_query,
                        candidate_prefilter,
                        &metrics.index_metrics,
                        candidate_limit,
                    )
                    .await
                    .map_err(|e| {
                        DataFusionError::from(e)
                            .context("failed to discover quantized refinement candidates")
                    })?;
                let scored = if index_type == IndexType::IvfRq {
                    // Fast RQ discovery scores need to be recomputed at Accurate precision.
                    let offsets = candidates
                        .candidates
                        .iter()
                        .map(|candidate| candidate.offset_in_partition)
                        .collect::<Vec<_>>();
                    if offsets.is_empty() {
                        RecordBatch::new_empty(KNN_INDEX_SCHEMA.clone())
                    } else {
                        index
                            .score_partition_candidates(
                                part_id,
                                &query,
                                &offsets,
                                &metrics.index_metrics,
                            )
                            .await
                            .map_err(|e| {
                                DataFusionError::from(e)
                                    .context("failed to score quantized refinement candidates")
                            })?
                    }
                } else {
                    // HNSW already computed distances at the stored SQ8 precision.
                    candidates.batch
                };
                let scored = restrict_to_segment(scored, seg_mask.as_deref())?;
                quantized_top_k(&scored, &query).map_err(|e| {
                    DataFusionError::from(e)
                        .context("failed to select quantized refinement results")
                })?
            }
        } else {
            let batch = index
                .search_in_partition(part_id, &query, pre_filter, &metrics.index_metrics)
                .map_err(|e| DataFusionError::from(e).context("Failed to calculate KNN"))
                .await?;
            restrict_to_segment(batch, seg_mask.as_deref())?
        };
        Ok(batch)
    }

    fn instrument_sequential_partition_stream(
        stream: stream::BoxStream<'static, DataFusionResult<RecordBatch>>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        record_initial: bool,
        record_partition_per_batch: bool,
        mut initial_partitions_searched: Option<(
            usize,
            Arc<dyn PreFilter>,
            Arc<ProbeCountingMetrics>,
        )>,
        seg_mask: Option<Arc<RowAddrMask>>,
    ) -> stream::BoxStream<'static, DataFusionResult<RecordBatch>> {
        stream
            .map(move |batch| {
                let batch = restrict_to_segment(batch?, seg_mask.as_deref())?;
                if let Some((minimum_nprobes, prefilter, probe_metrics)) =
                    initial_partitions_searched.take()
                {
                    let count = if prefilter.selects_nothing() {
                        probe_metrics.cache_lookups().min(minimum_nprobes)
                    } else {
                        minimum_nprobes
                    };
                    metrics.partitions_searched.add(count);
                }
                if record_partition_per_batch {
                    metrics.partitions_searched.add(1);
                }
                metrics.baseline_metrics.record_output(batch.num_rows());
                if record_initial {
                    state.record_batch(&batch);
                }
                Ok(batch)
            })
            .boxed()
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn late_search(
        index: Arc<dyn VectorIndex>,
        query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        prefilter: Arc<dyn PreFilter>,
        global_prefilter: Arc<DatasetPreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        target_partitions: Option<usize>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        Self::late_search_with_rq_context(
            index,
            query,
            partitions,
            q_c_dists,
            prefilter,
            global_prefilter,
            metrics,
            state,
            target_partitions,
            seg_mask,
            quantized_refine_factor,
            result_cache,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn late_search_with_rq_context(
        index: Arc<dyn VectorIndex>,
        query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        prefilter: Arc<dyn PreFilter>,
        global_prefilter: Arc<DatasetPreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        target_partitions: Option<usize>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
        memory: Option<SegmentSearchMemory>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        let stream = futures::stream::once(async move {
            let max_nprobes = query
                .maximum_nprobes
                .unwrap_or(partitions.len())
                .min(partitions.len());
            let min_nprobes = query.minimum_nprobes.min(max_nprobes);

            // Every delta must reach the barrier, even if it has no partitions left
            // to search, so that siblings waiting for the initial search can proceed.
            let found_so_far = state.wait_for_minimum_to_finish().await;
            // The prefilter is complete by now. A delta whose own mask selects
            // nothing had its initial partitions loaded but not scored, and has
            // nothing left to find whatever the probe budget says; this is where
            // it is counted, once.
            if let Err(err) = prefilter.wait_for_ready().await {
                return stream::once(async move { Err(DataFusionError::from(err)) }).boxed();
            }
            if prefilter.selects_nothing() {
                metrics.segments_skipped.add(1);
                return futures::stream::empty().boxed();
            }
            if max_nprobes <= min_nprobes {
                // We've already searched all partitions, no late search needed
                return futures::stream::empty().boxed();
            }

            if found_so_far >= query.k {
                // We found enough results, no need for late search
                return futures::stream::empty().boxed();
            }

            if !segment_owns_rows(seg_mask.as_deref()) {
                // Probing this segment can neither produce a row nor move the shared
                // budget that stops the late search.
                return futures::stream::empty().boxed();
            }

            // We know the prefilter should be ready at this point so we shouldn't
            // need to call wait_for_ready
            let prefilter_mask = global_prefilter.mask();
            let mut budget =
                LateSearchBudget::new(&prefilter_mask, query.k).with_distance_range_of(&query);
            budget.has_distance_range |= state.deferred_upper_bound.is_some();

            // Quantized refinement must score every returned row.
            if quantized_refine_factor.is_none()
                && budget
                    .can_emit_from_mask(found_so_far, &prefilter_mask, state.unseen_rows.as_ref())
                    .await
            {
                // In this case there are fewer than k results matching the prefilter so
                // just return the prefilter ids and don't bother searching any further

                // This next if check should be true, because the mask only reports a
                // row count when it lists its rows
                // Collect the addresses up front so no non-`Send` iterator is held
                // across the vector lookup below.
                let prefilter_addrs = prefilter_mask
                    .iter_addrs()
                    .map(|addrs| addrs.map(u64::from).collect::<Vec<_>>());
                if let Some(prefilter_addrs) = prefilter_addrs {
                    // Emit the prefilter rows that the partition search did not reach.
                    //
                    // The prefilter mask is shared by all deltas. When a per-segment
                    // restriction is in effect (`seg_mask` is `Some`) each delta emits only
                    // the addresses its own segment owns; the segments partition the
                    // fragments, so each address is emitted by exactly one delta. Without a
                    // restriction the mask is global, so only the first delta emits (guarded
                    // by a shared flag) to avoid duplicating rows across deltas.
                    let should_emit = seg_mask.is_some()
                        || state
                            .took_no_rows_shortcut
                            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok();
                    if should_emit {
                        let found_addrs = {
                            let initial_addrs = state.initial_ids.lock().unwrap();
                            HashSet::<_>::from_iter(initial_addrs.iter().copied())
                        };
                        let mut not_found_addrs = prefilter_addrs
                            .into_iter()
                            .filter(|addr| {
                                !found_addrs.contains(addr)
                                    && seg_mask.as_ref().is_none_or(|m| m.selected(*addr))
                            })
                            .collect::<Vec<_>>();
                        if state.distinct_rows.is_some()
                            && let Some(source) = &state.unseen_rows
                        {
                            let scored = score_unseen_multivectors(
                                &source.dataset,
                                &query.column,
                                not_found_addrs,
                                source.address_domain,
                                index.as_ref(),
                                &query,
                            )
                            .await
                            .map_err(DataFusionError::from);
                            return stream::once(async move { scored }).boxed();
                        }
                        if let Some(source) = &state.unseen_rows {
                            not_found_addrs = match retain_rows_with_vectors(
                                &source.dataset,
                                &query.column,
                                not_found_addrs,
                                source.address_domain,
                                index.metric_type(),
                            )
                            .await
                            {
                                Ok(addrs) => addrs,
                                Err(err) => {
                                    return stream::once(
                                        async move { Err(DataFusionError::from(err)) },
                                    )
                                    .boxed();
                                }
                            };
                        }
                        let not_found_addrs = UInt64Array::from(not_found_addrs);
                        let not_found_distance =
                            Float32Array::from_value(f32::INFINITY, not_found_addrs.len());
                        let not_found_batch = RecordBatch::try_new(
                            KNN_INDEX_SCHEMA.clone(),
                            vec![Arc::new(not_found_distance), Arc::new(not_found_addrs)],
                        )
                        .unwrap();
                        return futures::stream::once(async move { Ok(not_found_batch) }).boxed();
                    } else {
                        // We meet all the criteria for an early exit, but we aren't the first
                        // delta and the mask is global, so skip to avoid duplicate rows.
                        return futures::stream::empty().boxed();
                    }
                }
            }

            // Stop searching if we have k results or we've found all the results
            // that could possible match the prefilter
            let max_results = budget.stop_at();

            let state_clone = state.clone();

            let query_parallelism =
                effective_query_parallelism(&query, index.as_ref(), target_partitions);
            if query_parallelism <= 1 && quantized_refine_factor.is_none() {
                return stream::once(async move {
                    let prefilter: Arc<dyn PreFilter> = prefilter;
                    let index_metrics: Arc<dyn MetricsCollector> =
                        Arc::new(metrics.index_metrics.clone());
                    let stream = with_search_memory(
                        memory,
                        index.search_partitions(
                            query,
                            partitions,
                            q_c_dists,
                            min_nprobes,
                            max_nprobes,
                            prefilter,
                            Some(Arc::new(LatePartitionSearchControl {
                                state: state.clone(),
                                max_results,
                                seg_mask: seg_mask.clone(),
                            })),
                            index_metrics,
                        ),
                    )
                        .await
                        .map_err(|e| {
                            DataFusionError::from(e).context("Failed to search partitions")
                        })?;
                    Ok::<stream::BoxStream<'static, DataFusionResult<RecordBatch>>, DataFusionError>(
                        Self::instrument_sequential_partition_stream(
                            stream.boxed(),
                            metrics,
                            state,
                            false,
                            true,
                            None,
                            seg_mask,
                        ),
                    )
                })
                .try_flatten()
                .boxed();
            }

            let shared_candidate_prefilter = wrap_candidate_prefilter(&prefilter, &seg_mask);
            let probes = futures::stream::iter(min_nprobes..max_nprobes).take_while(move |_| {
                let found_so_far = state_clone.num_results_found.load(Ordering::Relaxed);
                std::future::ready(found_so_far < max_results)
            });
            search_admitted_partitions(
                probes,
                partitions.clone(),
                memory,
                query_parallelism,
                move |idx| {
                    let part_id = partitions.value(idx);
                    let mut query = query.clone();
                    query.dist_q_c = q_c_dists.value(idx);
                    let metrics = metrics.clone();
                    let pre_filter = prefilter.clone();
                    let candidate_prefilter = shared_candidate_prefilter.clone();
                    let state = state.clone();
                    let index = index.clone();
                    let seg_mask = seg_mask.clone();
                    let quantized_refine_factor = quantized_refine_factor;
                    let result_cache = result_cache.clone();
                    let rq_query_context = rq_query_context.clone();
                    async move {
                        metrics.partitions_searched.add(1);
                        let batch = Self::search_partition_with_rq_context(
                            index,
                            query,
                            part_id as usize,
                            pre_filter,
                            Some(candidate_prefilter),
                            metrics,
                            seg_mask,
                            quantized_refine_factor,
                            result_cache,
                            rq_query_context,
                        )
                        .await?;
                        state.record_late_batch(&batch, None);
                        Ok(batch)
                    }
                },
            )
            .boxed()
        });
        stream.flatten()
    }

    /// The part of a segment's search that depends on the prefilter: the rest of
    /// a filtered query's initial budget, then the late search.
    ///
    /// [`Self::initial_search_with_rq_context`] reads its partitions while the
    /// prefilter is still being evaluated, so it covers the budget of an
    /// unfiltered query. Searching the rest before the late search keeps it ahead
    /// of the barrier where the deltas add up the rows they found.
    ///
    /// `index_rows` are the rows of the segment, `None` if unknown.
    #[allow(clippy::too_many_arguments)]
    fn filtered_search_with_rq_context(
        index: Arc<dyn VectorIndex>,
        index_rows: Option<u64>,
        mut query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        prefilter: Arc<dyn PreFilter>,
        global_prefilter: Arc<DatasetPreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        target_partitions: Option<usize>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
        memory: Option<SegmentSearchMemory>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        stream::once(async move {
            let searched = query.minimum_nprobes.min(partitions.len());
            raise_budget_for_prefilter(
                &mut query,
                index.as_ref(),
                index_rows,
                global_prefilter.as_ref(),
                prefilter.as_ref(),
                q_c_dists.values(),
            )
            .await?;
            let additional = query.minimum_nprobes.min(partitions.len()) - searched;
            let additional_search = (additional > 0).then(|| {
                let mut query = query.clone();
                query.minimum_nprobes = additional;
                Self::initial_search_with_rq_context(
                    index.clone(),
                    query,
                    Arc::new(partitions.slice(searched, additional)),
                    Arc::new(q_c_dists.slice(searched, additional)),
                    prefilter.clone(),
                    metrics.clone(),
                    state.clone(),
                    target_partitions,
                    seg_mask.clone(),
                    quantized_refine_factor,
                    result_cache.clone(),
                    rq_query_context.clone(),
                    memory.clone(),
                )
            });
            let late_search = Self::late_search_with_rq_context(
                index,
                query,
                partitions,
                q_c_dists,
                prefilter,
                global_prefilter,
                metrics,
                state,
                target_partitions,
                seg_mask,
                quantized_refine_factor,
                result_cache,
                rq_query_context,
                memory,
            );
            Ok::<_, DataFusionError>(stream::iter(additional_search).flatten().chain(late_search))
        })
        .try_flatten()
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn initial_search(
        index: Arc<dyn VectorIndex>,
        query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        target_partitions: Option<usize>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        Self::initial_search_with_rq_context(
            index,
            query,
            partitions,
            q_c_dists,
            prefilter,
            metrics,
            state,
            target_partitions,
            seg_mask,
            quantized_refine_factor,
            result_cache,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn initial_search_with_rq_context(
        index: Arc<dyn VectorIndex>,
        query: Query,
        partitions: Arc<UInt32Array>,
        q_c_dists: Arc<Float32Array>,
        prefilter: Arc<dyn PreFilter>,
        metrics: Arc<AnnIndexMetrics>,
        state: Arc<ANNIvfEarlySearchResults>,
        target_partitions: Option<usize>,
        seg_mask: Option<Arc<RowAddrMask>>,
        quantized_refine_factor: Option<u32>,
        result_cache: Option<Arc<QuantizedRefinementCache>>,
        rq_query_context: Option<Arc<PreparedRqQuantizedQuery>>,
        memory: Option<SegmentSearchMemory>,
    ) -> impl Stream<Item = DataFusionResult<RecordBatch>> {
        let minimum_nprobes = query.minimum_nprobes.min(partitions.len());

        let query_parallelism =
            effective_query_parallelism(&query, index.as_ref(), target_partitions);
        if query_parallelism <= 1 && quantized_refine_factor.is_none() {
            return stream::once(async move {
                if !index.supports_batch_partition_search()
                    && index.supports_prepared_partition_search()
                    && prefilter.selects_nothing()
                {
                    validate_initial_partition_inputs(
                        index.as_ref(),
                        &partitions,
                        &q_c_dists,
                        minimum_nprobes,
                    )?;
                    return Ok::<
                        stream::BoxStream<'static, DataFusionResult<RecordBatch>>,
                        DataFusionError,
                    >(stream::empty().boxed());
                }
                let is_shared_heap = index.supports_batch_partition_search();
                let prefilter_check = prefilter.clone();
                let probe_metrics =
                    Arc::new(ProbeCountingMetrics::new(metrics.index_metrics.clone()));
                let index_metrics: Arc<dyn MetricsCollector> = probe_metrics.clone();
                let stream = with_search_memory(
                    memory,
                    index.search_partitions(
                        query,
                        partitions,
                        q_c_dists,
                        0,
                        minimum_nprobes,
                        prefilter,
                        None,
                        index_metrics,
                    ),
                )
                .await
                .map_err(|e| DataFusionError::from(e).context("Failed to search partitions"))?;
                let initial_partitions_searched =
                    is_shared_heap.then_some((minimum_nprobes, prefilter_check, probe_metrics));
                Ok::<stream::BoxStream<'static, DataFusionResult<RecordBatch>>, DataFusionError>(
                    Self::instrument_sequential_partition_stream(
                        stream.boxed(),
                        metrics,
                        state,
                        true,
                        !is_shared_heap,
                        initial_partitions_searched,
                        seg_mask,
                    ),
                )
            })
            .try_flatten()
            .boxed();
        }

        if minimum_nprobes == 0 {
            return stream::empty().boxed();
        }

        if !index.supports_prepared_partition_search() {
            metrics.partitions_searched.add(minimum_nprobes);
            return futures::stream::iter(0..minimum_nprobes)
                .map(move |idx| {
                    let part_id = partitions.value(idx);
                    let mut query = query.clone();
                    query.dist_q_c = q_c_dists.value(idx);
                    let metrics = metrics.clone();
                    let index = index.clone();
                    let pre_filter = prefilter.clone();
                    let state = state.clone();
                    let seg_mask = seg_mask.clone();
                    let quantized_refine_factor = quantized_refine_factor;
                    let result_cache = result_cache.clone();
                    let rq_query_context = rq_query_context.clone();
                    async move {
                        let batch = Self::search_partition_with_rq_context(
                            index,
                            query,
                            part_id as usize,
                            pre_filter,
                            None,
                            metrics,
                            seg_mask,
                            quantized_refine_factor,
                            result_cache,
                            rq_query_context,
                        )
                        .await?;
                        state.record_batch(&batch);
                        Ok(batch)
                    }
                })
                .buffered(query_parallelism)
                .boxed();
        }

        let candidate_limit = match validate_quantized_refine_candidate_limit(
            index.as_ref(),
            &query,
            quantized_refine_factor,
        ) {
            Ok(limit) => limit,
            Err(err) => return stream::once(async move { Err(err) }).boxed(),
        };
        if partitions.len() != q_c_dists.len() {
            let err = DataFusionError::from(Error::invalid_input(format!(
                "partition count {} does not match centroid distance count {}",
                partitions.len(),
                q_c_dists.len()
            )));
            return stream::once(async move { Err(err) }).boxed();
        }
        let total_partitions = index.total_partitions();
        if let Some(bad_idx) =
            (0..minimum_nprobes).find(|&idx| partitions.value(idx) as usize >= total_partitions)
        {
            let bad_part_id = partitions.value(bad_idx) as usize;
            let mut query = query.clone();
            query.dist_q_c = q_c_dists.value(bad_idx);
            return stream::once(async move {
                Self::search_partition_validated(
                    index,
                    query,
                    bad_part_id,
                    prefilter,
                    None,
                    metrics,
                    seg_mask,
                    candidate_limit,
                    result_cache,
                    rq_query_context,
                )
                .await
            })
            .boxed();
        }
        if prefilter.selects_nothing() {
            return stream::empty().boxed();
        }

        let is_fused_rq = candidate_limit.is_some()
            && query.lower_bound.is_none()
            && query.upper_bound.is_none()
            && index.as_any().is::<RabitIndex>()
            && rq_query_context.is_some();
        let shared_candidate_prefilter = wrap_candidate_prefilter(&prefilter, &seg_mask);

        if query_parallelism <= 1
            && is_fused_rq
            && let Some(candidate_limit) = candidate_limit
            && let Some(rq_query_context) = rq_query_context.clone()
        {
            return stream::once(async move {
                prefilter.wait_for_ready().await?;
                if prefilter.selects_nothing()
                    || seg_mask
                        .as_deref()
                        .is_some_and(|mask| mask.max_len() == Some(0))
                {
                    return Ok(None);
                }
                metrics.partitions_searched.add(minimum_nprobes);
                let rabit_index = index
                    .as_any()
                    .downcast_ref::<RabitIndex>()
                    .expect("RabitIndex checked above");
                let mut top_k = QuantizedTopKHeap::new(query.k);
                if let Some(cache) = result_cache {
                    for idx in 0..minimum_nprobes {
                        let part_id = partitions.value(idx) as usize;
                        let mut part_query = query.clone();
                        part_query.dist_q_c = q_c_dists.value(idx);
                        let key = QuantizedRefinementKey {
                            identity: cache.identity,
                            partition_id: part_id,
                            dist_q_c: part_query.dist_q_c,
                        };
                        let result = cache
                            .cache
                            .get_or_insert_with_key(key, || async {
                                let reservation = match &memory {
                                    Some(memory) => Some(memory.reserve(part_id).await),
                                    None => None,
                                };
                                let batch = with_partition_memory(
                                    reservation,
                                    rabit_index.search_and_refine_quantized_partition(
                                        part_id,
                                        &part_query,
                                        prefilter.clone(),
                                        shared_candidate_prefilter.clone(),
                                        seg_mask.clone(),
                                        &metrics.index_metrics,
                                        candidate_limit,
                                        rq_query_context.as_ref(),
                                    ),
                                )
                                .await?;
                                Ok(QuantizedRefinementResult::from_owned(batch))
                            })
                            .await?;
                        state.record_batch(&result.0);
                        top_k.push_batch(&result.0);
                    }
                } else {
                    // Boxed for CI clippy `large_futures`: the chunked refinement
                    // future grew past 16 KiB.
                    Box::pin(with_search_memory(
                        memory,
                        rabit_index.search_and_refine_quantized_partitions_chunked(
                            partitions.as_ref(),
                            q_c_dists.as_ref(),
                            minimum_nprobes,
                            &query,
                            prefilter,
                            shared_candidate_prefilter,
                            seg_mask,
                            &metrics.index_metrics,
                            candidate_limit,
                            rq_query_context.as_ref(),
                            |batch| {
                                state.record_batch(&batch);
                                top_k.push_batch(&batch);
                            },
                        ),
                    ))
                    .await
                    .map_err(|e| {
                        DataFusionError::from(e)
                            .context("failed to search and refine quantized partitions")
                    })?;
                }
                let merged = top_k.finish().map_err(|e| {
                    DataFusionError::from(e).context("failed to merge quantized refinement results")
                })?;
                metrics.baseline_metrics.record_output(merged.num_rows());
                Ok(Some(merged))
            })
            .try_filter_map(|batch| std::future::ready(Ok(batch)))
            .boxed();
        }
        search_admitted_partitions(
            futures::stream::iter(0..minimum_nprobes),
            partitions.clone(),
            memory,
            query_parallelism,
            move |idx| {
                let part_id = partitions.value(idx);
                let mut query = query.clone();
                query.dist_q_c = q_c_dists.value(idx);
                let metrics = metrics.clone();
                let index = index.clone();
                let pre_filter = prefilter.clone();
                let candidate_prefilter = shared_candidate_prefilter.clone();
                let state = state.clone();
                let seg_mask = seg_mask.clone();
                let result_cache = result_cache.clone();
                let rq_query_context = rq_query_context.clone();
                async move {
                    if pre_filter.selects_nothing() {
                        return Ok(None);
                    }
                    if is_fused_rq {
                        pre_filter.wait_for_ready().await?;
                        if pre_filter.selects_nothing()
                            || seg_mask
                                .as_deref()
                                .is_some_and(|mask| mask.max_len() == Some(0))
                        {
                            return Ok(None);
                        }
                    }
                    metrics.partitions_searched.add(1);
                    let batch = Self::search_partition_validated(
                        index,
                        query,
                        part_id as usize,
                        pre_filter,
                        Some(candidate_prefilter),
                        metrics,
                        seg_mask,
                        candidate_limit,
                        result_cache,
                        rq_query_context,
                    )
                    .await?;
                    state.record_batch(&batch);
                    Ok(Some(batch))
                }
            },
        )
        .try_filter_map(|batch| std::future::ready(Ok(batch)))
        .boxed()
    }
}

impl ExecutionPlan for ANNIvfSubIndexExec {
    fn name(&self) -> &str {
        "ANNSubIndexExec"
    }

    fn schema(&self) -> arrow_schema::SchemaRef {
        KNN_INDEX_SCHEMA.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        match &self.prefilter_source {
            PreFilterSource::None => vec![&self.input],
            PreFilterSource::FilteredRowIds(src) => vec![&self.input, &src],
            PreFilterSource::ScalarIndexQuery(src) => vec![&self.input, &src],
        }
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        // Prefilter inputs must be a single partition
        self.children()
            .iter()
            .map(|_| Distribution::SinglePartition)
            .collect()
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let plan = if children.len() == 1 || children.len() == 2 {
            let prefilter_source = if children.len() == 2 {
                let prefilter = children.pop().expect("length checked");
                match &self.prefilter_source {
                    PreFilterSource::None => PreFilterSource::None,
                    PreFilterSource::FilteredRowIds(_) => {
                        PreFilterSource::FilteredRowIds(prefilter)
                    }
                    PreFilterSource::ScalarIndexQuery(_) => {
                        PreFilterSource::ScalarIndexQuery(prefilter)
                    }
                }
            } else {
                self.prefilter_source.clone()
            };

            Self {
                input: children.pop().expect("length checked"),
                dataset: self.dataset.clone(),
                indices: self.indices.clone(),
                query: self.query.clone(),
                prefilter_source,
                overlay_block: self.overlay_block.clone(),
                external_mask: self.external_mask.clone(),
                properties: self.properties.clone(),
                metrics: ExecutionPlanMetricsSet::new(),
                quantized_refine_factor: self.quantized_refine_factor,
                refinement_cache_options: self.refinement_cache_options,
                opened_indices: self.opened_indices.clone(),
            }
        } else {
            return Err(DataFusionError::Internal(
                "ANNSubIndexExec node must have exactly one or two (prefilter) child".to_string(),
            ));
        };
        Ok(Arc::new(plan))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> DataFusionResult<datafusion::physical_plan::SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context.clone())?;
        let schema = self.schema();
        let target_partitions = explicit_target_partitions(context.session_config());
        let mut query = self.query.clone();
        let quantized_refine_factor = self.quantized_refine_factor;
        // Refinement re-scores the candidates exactly and applies the range to
        // those distances. The search ranks by approximate distances, so its own
        // upper bound could only lose rows that are in range: the nearest
        // candidates are kept with or without it. The lower bound has to stay,
        // or rows nearer than the range would use up the candidate list.
        let deferred_upper_bound = if query.refine_factor.is_some() {
            query.upper_bound.take()
        } else {
            None
        };
        let cache_options = self.refinement_cache_options;
        let cache_eligible = cache_options.is_some()
            && quantized_refine_factor.is_some()
            && matches!(self.prefilter_source, PreFilterSource::None)
            && self.overlay_block.is_none()
            && self.external_mask.is_none();
        let ds = self.dataset.clone();
        let column = self.query.column.clone();
        let indices = Arc::new(self.indices.clone());
        // Per-segment fragment restriction, applied to every partition result before
        // the shared search accounting sees it. Only enabled when every segment has a
        // fragment_bitmap, mirroring the `all_have_bitmaps` gate in
        // DatasetPreFilter::new so we never restrict more aggressively than the
        // shared prefilter's fallback.
        let restricted_segments: Arc<HashSet<Uuid>> =
            Arc::new(if indices.iter().all(|idx| idx.fragment_bitmap.is_some()) {
                indices.iter().map(|idx| idx.uuid).collect()
            } else {
                HashSet::new()
            });
        let prefilter_source = self.prefilter_source.clone();
        let metrics = Arc::new(
            AnnIndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.dataset.session, &context),
        );
        let metrics_clone = metrics.clone();
        let timer = Instant::now();

        // Per-delta-index stream:
        //   Stream<(parttitions, index uuid)>
        let per_index_stream = input_stream
            .and_then(move |batch| {
                let part_id_col = batch.column_by_name(PART_ID_COLUMN).unwrap_or_else(|| {
                    panic!("ANNSubIndexExec: input missing {} column", PART_ID_COLUMN)
                });
                let part_id_arr = part_id_col.as_list::<i32>().clone();
                let dist_q_c_col = batch.column_by_name(DIST_Q_C_COLUMN).unwrap_or_else(|| {
                    panic!("ANNSubIndexExec: input missing {} column", DIST_Q_C_COLUMN)
                });
                let dist_q_c_arr = dist_q_c_col.as_list::<i32>().clone();
                let index_uuid_col = batch.column_by_name(INDEX_UUID_COLUMN).unwrap_or_else(|| {
                    panic!(
                        "ANNSubIndexExec: input missing {} column",
                        INDEX_UUID_COLUMN
                    )
                });
                let index_uuid = index_uuid_col.as_string::<i32>().clone();

                let plan: Vec<DataFusionResult<(_, _, _)>> = part_id_arr
                    .iter()
                    .zip(dist_q_c_arr.iter())
                    .zip(index_uuid.iter())
                    .map(|((part_id, dist_q_c), uuid)| {
                        let partitions =
                            Arc::new(part_id.unwrap().as_primitive::<UInt32Type>().clone());
                        let dist_q_c =
                            Arc::new(dist_q_c.unwrap().as_primitive::<Float32Type>().clone());
                        let uuid = Uuid::parse_str(uuid.unwrap()).map_err(|e| {
                            DataFusionError::Execution(format!(
                                "Invalid UUID in __index_uuid column: {e}"
                            ))
                        })?;
                        Ok((partitions, dist_q_c, uuid))
                    })
                    .collect_vec();
                async move { DataFusionResult::Ok(stream::iter(plan)) }
            })
            .try_flatten();
        let memory = PartitionSearchMemory::for_pool(context.memory_pool());
        let memory_pool = context.memory_pool().clone();
        let address_domain = vector_segments_are_address_domain(indices.iter())?;
        let pre_filter = build_prefilter(
            context,
            partition,
            &prefilter_source,
            ds.clone(),
            &indices,
            PreFilterMasks::row_ids(self.overlay_block.clone(), self.external_mask.clone()),
            &self.metrics,
            // A vector search consults the prefilter against the identifiers
            // its partitions actually store, before anything translates them
            // to row ids, so the mask must be in that same domain.
            address_domain,
        )?;
        let direct_take_vec_bytes = direct_take::plan_eligible_vector_byte_width(
            ds.as_ref(),
            &indices,
            &query,
            quantized_refine_factor,
            self.external_mask.as_ref(),
            pre_filter.as_ref(),
        );
        let indices_by_uuid = Arc::new(
            indices
                .iter()
                .cloned()
                .map(|index| (index.uuid, index))
                .collect::<HashMap<_, _>>(),
        );

        let mut state = ANNIvfEarlySearchResults::new(indices.len(), query.k)
            .with_deferred_upper_bound(deferred_upper_bound);
        state.unseen_rows = Some(UnseenRowSource::new(
            ds.clone(),
            indices.clone(),
            address_domain,
        ));
        if matches!(
            get_vector_type(ds.schema(), &query.column),
            Ok((DataType::List(_), _))
        ) {
            state = state.with_multivector_rows();
        }
        let state = Arc::new(state);
        let delta_efs = Arc::new(delta_segment_efs(ds.as_ref(), &indices, &query)?);
        let opened_indices = self.opened_indices.clone();

        if let Some(vector_byte_width) =
            direct_take_vec_bytes.filter(|_| !pre_filter.is_empty() && !pre_filter.deletions_only())
        {
            let original_query = self.query.clone();
            // Everything this branch emits -- the direct take and both IVF
            // arms -- names rows the way the segments do, so its hits are
            // translated once here, exactly as the ordinary path below does.
            // It returns early, so it gets no translation otherwise.
            let translate_ds = ds.clone();
            let translate_indices = indices.clone();
            let direct_or_ivf = stream::once(async move {
                let raw_segments: Vec<_> = per_index_stream.try_collect().await?;
                if raw_segments.is_empty() {
                    return Ok::<
                        stream::BoxStream<'static, DataFusionResult<RecordBatch>>,
                        DataFusionError,
                    >(stream::empty().boxed());
                }

                struct PreparedSegment {
                    part_ids: Arc<UInt32Array>,
                    q_c_dists: Arc<Float32Array>,
                    index_uuid: Uuid,
                    index_metadata: IndexMetadata,
                    segment_pre_filter: Arc<dyn PreFilter>,
                    raw_index: Arc<dyn VectorIndex>,
                    query: Query,
                    policy_applied: bool,
                    selects_nothing: bool,
                }

                let mut prepared = Vec::with_capacity(raw_segments.len());
                for (part_ids, q_c_dists, index_uuid) in raw_segments {
                    let index_metadata = indices_by_uuid
                        .get(&index_uuid)
                        .ok_or_else(|| {
                            DataFusionError::Execution(format!(
                                "ANNSubIndexExec: input referenced unknown index segment {index_uuid}"
                            ))
                        })?
                        .clone();
                    let segment_pre_filter = prefilter_for_segment(
                        ds.clone(),
                        &index_metadata,
                        pre_filter.clone(),
                    )
                    .await?;
                    let cached_index = opened_indices
                        .as_ref()
                        .and_then(|cache| cache.lock().ok())
                        .and_then(|mut guard| guard.remove(&index_uuid));
                    let raw_index = if let Some(index) = cached_index {
                        index
                    } else {
                        let _open_timer =
                            IndexTimer::new(&metrics.index_metrics, IndexTiming::IndexOpen);
                        ds.open_vector_index_for_query(&column, &index_uuid, &metrics.index_metrics)
                            .await?
                    };
                    let mut seg_query = query.clone();
                    if let Some(ef) = delta_efs.get(&index_uuid) {
                        seg_query.ef = Some(*ef);
                    }
                    prepared.push(PreparedSegment {
                        part_ids,
                        q_c_dists,
                        index_uuid,
                        index_metadata,
                        segment_pre_filter,
                        raw_index,
                        query: seg_query,
                        policy_applied: false,
                        selects_nothing: false,
                    });
                }

                let any_pre_transform = prepared.iter().any(|s| {
                    s.raw_index
                        .as_any()
                        .is::<lance_index::vector::pretransform::PreTransformIndex>()
                });
                // Verify physical index type is `IvfRq` across all opened segments (legacy
                // or raw-committed segments can differ from manifest details).
                let all_ivf_rq = prepared
                    .iter()
                    .all(|s| s.raw_index.index_type() == IndexType::IvfRq);
                // Preserve streaming overlap whenever ANY segment would overlap partition
                // I/O with a pending prefilter: either partition-parallel / non-shared-heap
                // paths (`prepare_partition` try_join!) OR request-planned partition preloads
                // (`IVFIndex::preloads_partitions`).
                let would_lose_overlap = prepared.iter().any(|s| {
                    let qp = effective_query_parallelism(
                        &s.query,
                        s.raw_index.as_ref(),
                        target_partitions,
                    );
                    qp > 1
                        || !s.raw_index.supports_batch_partition_search()
                        || s.raw_index.preloads_partitions()
                });

                if !any_pre_transform && all_ivf_rq && (!would_lose_overlap || pre_filter.is_ready())
                {
                    pre_filter.wait_for_ready().await?;
                    if pre_filter.selects_nothing() {
                        metrics.segments_skipped.add(prepared.len());
                        return DataFusionResult::Ok(stream::empty().boxed());
                    }
                    if pre_filter.is_exact_mask() {
                        let mask = pre_filter.mask();
                        // Check bounded fragment count (at most 5 `BTreeMap` entries) BEFORE
                        // any full-mask cardinality scan (`max_len()` / `allow.len()`) so
                        // scattered masks reject immediately with zero cardinality scans,
                        // zero `load_indices()` calls, and zero cache residency probes.
                        if direct_take::mask_has_bounded_fragments(mask.as_ref())
                            && let Some(m) = mask.max_len().map(|len| len as usize)
                            && m > 0
                            && m <= direct_take::MAX_DIRECT_TAKE_ROWS
                            && m.saturating_mul(vector_byte_width)
                                <= direct_take::MAX_DIRECT_TAKE_BYTES
                        {
                            let budget = LateSearchBudget::new(&mask, original_query.k)
                                .with_distance_range_of(&original_query);
                            if !budget.has_small_unbounded_remainder(0)
                                && let Some(take_io) = direct_take::estimate_take_io(
                                    ds.as_ref(),
                                    mask.as_ref(),
                                    m,
                                    vector_byte_width,
                                )
                                // Tagged FRI is already rejected synchronously in
                                // `plan_eligible_vector_byte_width` via `FLAG_FRAGMENT_REUSE_INDEX`.
                                // Defer the legacy v0 FRI `load_indices()` check until AFTER all
                                // eligibility and geometry checks pass, and fall back conservatively
                                // to standard IVF on any error so it never adds a failure point.
                                && !crate::index::DatasetIndexExt::load_indices(ds.as_ref())
                                    .await
                                    .map(|all| {
                                        all.iter().any(|idx| {
                                            idx.name
                                                == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME
                                        })
                                    })
                                    .unwrap_or(true)
                            {
                            // `mask_has_bounded_fragments` + `estimate_take_io` already guaranteed
                            // `distinct_fragments <= MAX_DIRECT_TAKE_FRAGMENTS`, so scattered
                            // filters never reach this per-segment residency loop.
                            let mut ivf_work = direct_take::IvfGuaranteedWork::default();
                            for seg in &mut prepared {
                                // Skip delta segments whose ownership-restricted prefilter
                                // selects zero rows: standard IVF skips them without loading
                                // partitions (`partition_search.rs:360`, `knn.rs:3199`), so
                                // they must never inflate cold IVF work or trigger direct take.
                                seg.segment_pre_filter.wait_for_ready().await?;
                                if seg.segment_pre_filter.selects_nothing() {
                                    seg.selects_nothing = true;
                                    continue;
                                }

                                seg.query = normalize_query_for_index(
                                    seg.raw_index.as_ref(),
                                    seg.query.clone(),
                                )?;
                                // The prefilter is ready, so the first wave covers
                                // the filtered budget and is priced with it.
                                apply_auto_probe_policy(
                                    &mut seg.query,
                                    seg.raw_index.as_ref(),
                                    pre_filter.as_ref(),
                                    seg.segment_pre_filter.as_ref(),
                                    seg.q_c_dists.values(),
                                )
                                .await?;
                                seg.policy_applied = true;

                                let min_probes =
                                    seg.query.minimum_nprobes.min(seg.part_ids.len());
                                if min_probes == 0 {
                                    continue;
                                }
                                let cold_probes = seg
                                    .raw_index
                                    .count_cold_partitions(
                                        &seg.part_ids.values()[..min_probes],
                                        min_probes,
                                    )
                                    .await;
                                let warm_probes = min_probes.saturating_sub(cold_probes);
                                ivf_work.total_min_probes += min_probes;
                                ivf_work.cold_min_probes += cold_probes;
                                ivf_work.warm_min_probes += warm_probes;
                                if cold_probes > 0
                                    && let Ok(Some(payload_bytes)) =
                                        seg.raw_index.ivf_partition_payload_bytes()
                                {
                                    let total_bytes: u64 = (0..min_probes)
                                        .filter_map(|i| {
                                            payload_bytes
                                                .get(seg.part_ids.value(i) as usize)
                                                .copied()
                                        })
                                        .sum();
                                    ivf_work.cold_ivf_bytes =
                                        ivf_work.cold_ivf_bytes.saturating_add(
                                            total_bytes.saturating_mul(cold_probes as u64)
                                                / (min_probes as u64),
                                        );
                                }
                                if warm_probes > 0 {
                                    let total_rows: usize = (0..min_probes)
                                        .map(|i| {
                                            seg.raw_index
                                                .partition_size(seg.part_ids.value(i) as usize)
                                        })
                                        .sum();
                                    ivf_work.warm_ivf_rows = ivf_work
                                        .warm_ivf_rows
                                        .saturating_add(
                                            total_rows.saturating_mul(warm_probes) / min_probes,
                                        );
                                }
                            }

                            if direct_take::DirectTakeCostConfig::DEFAULT.should_direct_take(
                                m,
                                &take_io,
                                &ivf_work,
                            ) && let Some(reservation) =
                                direct_take::try_reserve_direct_take_memory(
                                    &memory_pool,
                                    take_io.take_bytes,
                                )
                            {
                                let opened_pairs: Vec<(Uuid, Arc<dyn VectorIndex>)> = prepared
                                    .iter()
                                    .map(|s| (s.index_uuid, s.raw_index.clone()))
                                    .collect();
                                let batch = direct_take::execute_direct_take(
                                    ds,
                                    &indices,
                                    &opened_pairs,
                                    &original_query,
                                    mask.as_ref(),
                                    &metrics,
                                    reservation,
                                    address_domain,
                                )
                                .await?;
                                return DataFusionResult::Ok(
                                    stream::once(async move { Ok(batch) }).boxed(),
                                );
                            }

                            // Post-Wave-1 Tier 2 late-wave bypass:
                            // Uses a pure O(1) remaining-probe check before Wave 1 (ZERO
                            // late-tail cache lookups when Wave 1 already satisfies `k`, e.g.
                            // `warm_ivf_cold_data` `tenant_2000`). Only if Wave 1 falls short
                            // of `k` do we inspect read-only `peek_tier_with_key` residency
                            // over the exact expected late-wave horizon on non-empty segments.
                            let has_late_probe_budget = take_io.distinct_fragments
                                <= direct_take::MAX_DIRECT_TAKE_FRAGMENTS
                                && take_io.take_bytes <= direct_take::MAX_DIRECT_TAKE_BYTES
                                && prepared.iter().any(|seg| {
                                    if seg.selects_nothing {
                                        return false;
                                    }
                                    let max_p = seg
                                        .query
                                        .maximum_nprobes
                                        .unwrap_or(seg.part_ids.len())
                                        .min(seg.part_ids.len());
                                    let min_p = seg.query.minimum_nprobes.min(max_p);
                                    max_p > min_p
                                });
                            if has_late_probe_budget {
                                    struct Wave1SegmentState {
                                        seg: PreparedSegment,
                                        seg_mask: Option<Arc<RowAddrMask>>,
                                        segment_pre_filter: Arc<dyn PreFilter>,
                                        seg_memory: Option<SegmentSearchMemory>,
                                    }

                                    let mut wave1_states = Vec::with_capacity(prepared.len());
                                    let mut early_streams = Vec::with_capacity(prepared.len());
                                    for seg in prepared {
                                        let seg_mask =
                                            if restricted_segments.contains(&seg.index_uuid) {
                                                segment_ownership_mask(&ds, &seg.index_metadata)
                                                    .await?
                                            } else {
                                                None
                                            };
                                        let segment_pre_filter = if seg
                                            .raw_index
                                            .supports_prepared_partition_search()
                                            && seg.query.k != 0
                                            && seg.query.refine_factor != Some(0)
                                            && !seg.segment_pre_filter.is_empty()
                                            && !seg.segment_pre_filter.deletions_only()
                                            && seg.segment_pre_filter.is_mask_equivalent()
                                        {
                                            let index = seg.raw_index.clone();
                                            let partitions = seg.part_ids.clone();
                                            let initial_probes =
                                                seg.query.minimum_nprobes.min(partitions.len());
                                            let partition_row_counts = move || {
                                                (0..initial_probes)
                                                    .map(|idx| {
                                                        index.partition_size(
                                                            partitions.value(idx) as usize,
                                                        )
                                                    })
                                                    .collect()
                                            };
                                            let dataset_filter: Arc<dyn PreFilter> =
                                                pre_filter.clone();
                                            if Arc::ptr_eq(
                                                &dataset_filter,
                                                &seg.segment_pre_filter,
                                            ) {
                                                pre_filter.with_query_membership(
                                                    seg.segment_pre_filter.clone(),
                                                    partition_row_counts,
                                                )
                                            } else {
                                                DatasetPreFilter::with_restricted_membership(
                                                    seg.segment_pre_filter.clone(),
                                                    partition_row_counts,
                                                )
                                            }
                                        } else {
                                            seg.segment_pre_filter.clone()
                                        };
                                        let seg_memory = memory
                                            .as_ref()
                                            .filter(|_| {
                                                seg.raw_index.supports_prepared_partition_search()
                                            })
                                            .map(|m| SegmentSearchMemory::new(m.clone(), &seg.raw_index));
                                        let early = Self::initial_search_with_rq_context(
                                            seg.raw_index.clone(),
                                            seg.query.clone(),
                                            seg.part_ids.clone(),
                                            seg.q_c_dists.clone(),
                                            segment_pre_filter.clone(),
                                            metrics.clone(),
                                            state.clone(),
                                            target_partitions,
                                            seg_mask.clone(),
                                            None,
                                            None,
                                            None,
                                            seg_memory.clone(),
                                        );
                                        early_streams.push(early);
                                        wave1_states.push(Wave1SegmentState {
                                            seg,
                                            seg_mask,
                                            segment_pre_filter,
                                            seg_memory,
                                        });
                                    }

                                    let wave1_batches: Vec<RecordBatch> = stream::iter(
                                        early_streams
                                            .into_iter()
                                            .map(Ok::<_, DataFusionError>),
                                    )
                                    .try_flatten_unordered(None)
                                    .try_collect()
                                    .await?;
                                    // All segments' Wave-1 streams have completed above. Read
                                    // the exact unique initial row count directly WITHOUT calling
                                    // `state.wait_for_minimum_to_finish()`, so `deltas_remaining`
                                    // stays intact for `late_search_with_rq_context` if Tier 2
                                    // declines (preventing single- and multi-segment deadlocks).
                                    let found_so_far = state.initial_ids.lock().unwrap().len();

                                    if found_so_far >= budget.stop_at() {
                                        return DataFusionResult::Ok(
                                            stream::iter(wave1_batches.into_iter().map(Ok)).boxed(),
                                        );
                                    }

                                    if !budget.has_small_unbounded_remainder(found_so_far) {
                                        let needed =
                                            budget.stop_at().saturating_sub(found_so_far);
                                        let rem_matching = m.saturating_sub(found_so_far).max(1);
                                        let mut exp_cold_probes = 0usize;
                                        let mut exp_cold_bytes = 0u64;
                                        for ws in &wave1_states {
                                            if ws.seg.selects_nothing {
                                                continue;
                                            }
                                            let max_p = ws
                                                .seg
                                                .query
                                                .maximum_nprobes
                                                .unwrap_or(ws.seg.part_ids.len())
                                                .min(ws.seg.part_ids.len());
                                            let min_p = ws.seg.query.minimum_nprobes.min(max_p);
                                            let rem_p = max_p.saturating_sub(min_p);
                                            if rem_p == 0 {
                                                continue;
                                            }
                                            let horizon = ((needed as u64)
                                                .saturating_mul(ws.seg.part_ids.len() as u64)
                                                / (rem_matching as u64))
                                                .clamp(1, rem_p as u64)
                                                as usize;
                                            let cold_h = ws
                                                .seg
                                                .raw_index
                                                .count_cold_partitions(
                                                    &ws.seg.part_ids.values()
                                                        [min_p..min_p + horizon],
                                                    horizon,
                                                )
                                                .await;
                                            exp_cold_probes += cold_h;
                                            if cold_h > 0
                                                && let Ok(Some(payload_bytes)) =
                                                    ws.seg.raw_index.ivf_partition_payload_bytes()
                                            {
                                                let total_bytes: u64 = (min_p..min_p + horizon)
                                                    .filter_map(|i| {
                                                        payload_bytes
                                                            .get(ws.seg.part_ids.value(i) as usize)
                                                            .copied()
                                                    })
                                                    .sum();
                                                exp_cold_bytes = exp_cold_bytes.saturating_add(
                                                    total_bytes.saturating_mul(cold_h as u64)
                                                        / (horizon as u64),
                                                );
                                            }
                                        }

                                        if direct_take::DirectTakeCostConfig::DEFAULT
                                            .should_direct_take_after_wave1(
                                                m,
                                                &take_io,
                                                exp_cold_probes,
                                                exp_cold_bytes,
                                            )
                                            && let Some(reservation) =
                                                direct_take::try_reserve_direct_take_memory(
                                                    &memory_pool,
                                                    take_io.take_bytes,
                                                )
                                        {
                                            // Reserve memory BEFORE discarding Wave-1 batches so a
                                            // tight DataFusion pool falls back cleanly to late search!
                                            drop(wave1_batches);
                                            let opened_pairs: Vec<(Uuid, Arc<dyn VectorIndex>)> =
                                                wave1_states
                                                    .iter()
                                                    .map(|ws| {
                                                        (
                                                            ws.seg.index_uuid,
                                                            ws.seg.raw_index.clone(),
                                                        )
                                                    })
                                                    .collect();
                                            let batch = direct_take::execute_direct_take(
                                                ds,
                                                &indices,
                                                &opened_pairs,
                                                &original_query,
                                                mask.as_ref(),
                                                &metrics,
                                                reservation,
                                                address_domain,
                                            )
                                            .await?;
                                            return DataFusionResult::Ok(
                                                stream::once(async move { Ok(batch) }).boxed(),
                                            );
                                        }
                                    }

                                    // Tier 2 declined: emit Wave 1 results followed by standard
                                    // late search across all segments.
                                    let late_streams: Vec<_> = wave1_states
                                        .into_iter()
                                        .map(|ws| {
                                            Self::late_search_with_rq_context(
                                                ws.seg.raw_index,
                                                ws.seg.query,
                                                ws.seg.part_ids,
                                                ws.seg.q_c_dists,
                                                ws.segment_pre_filter,
                                                pre_filter.clone(),
                                                metrics.clone(),
                                                state.clone(),
                                                target_partitions,
                                                ws.seg_mask,
                                                None,
                                                None,
                                                None,
                                                ws.seg_memory,
                                            )
                                            .boxed()
                                        })
                                        .collect();
                                    let late_merged = stream::iter(
                                        late_streams
                                            .into_iter()
                                            .map(Ok::<_, DataFusionError>),
                                    )
                                    .try_flatten_unordered(None);
                                    return DataFusionResult::Ok(
                                        stream::iter(wave1_batches.into_iter().map(Ok))
                                            .chain(late_merged)
                                            .boxed(),
                                    );
                                }
                            }
                        }
                    }
                }

                // Fallback to standard IVF search over the already-opened segments.
                let fallback = stream::iter(
                    prepared
                        .into_iter()
                        .map(Ok::<PreparedSegment, DataFusionError>),
                )
                    .and_then(move |seg| {
                        let ds = ds.clone();
                        let metrics = metrics.clone();
                        let pre_filter = pre_filter.clone();
                        let state = state.clone();
                        let restricted_segments = restricted_segments.clone();
                        let memory = memory.clone();
                        async move {
                            let PreparedSegment {
                                part_ids,
                                q_c_dists,
                                index_uuid,
                                index_metadata,
                                segment_pre_filter,
                                raw_index,
                                mut query,
                                policy_applied,
                                selects_nothing: _,
                            } = seg;
                            if !policy_applied {
                                query = normalize_query_for_index(raw_index.as_ref(), query)?;
                                let policy = AutoProbePolicy::from_env(
                                    &query,
                                    raw_index.as_ref(),
                                    pre_filter.as_ref(),
                                    segment_pre_filter.as_ref(),
                                )
                                .await?;
                                policy.apply(
                                    &mut query,
                                    q_c_dists.values(),
                                    raw_index.metric_type(),
                                );
                            }
                            let seg_mask = if restricted_segments.contains(&index_uuid) {
                                segment_ownership_mask(&ds, &index_metadata).await?
                            } else {
                                None
                            };
                            let segment_pre_filter = if raw_index
                                .supports_prepared_partition_search()
                                && query.k != 0
                                && query.refine_factor != Some(0)
                                && !segment_pre_filter.is_empty()
                                && !segment_pre_filter.deletions_only()
                                && segment_pre_filter.is_mask_equivalent()
                            {
                                let index = raw_index.clone();
                                let partitions = part_ids.clone();
                                let initial_probes = query.minimum_nprobes.min(partitions.len());
                                let partition_row_counts = move || {
                                    (0..initial_probes)
                                        .map(|idx| {
                                            index.partition_size(partitions.value(idx) as usize)
                                        })
                                        .collect()
                                };
                                let dataset_filter: Arc<dyn PreFilter> = pre_filter.clone();
                                if Arc::ptr_eq(&dataset_filter, &segment_pre_filter) {
                                    pre_filter.with_query_membership(
                                        segment_pre_filter,
                                        partition_row_counts,
                                    )
                                } else {
                                    DatasetPreFilter::with_restricted_membership(
                                        segment_pre_filter,
                                        partition_row_counts,
                                    )
                                }
                            } else {
                                segment_pre_filter
                            };
                            let memory = memory
                                .filter(|_| raw_index.supports_prepared_partition_search())
                                .map(|memory| SegmentSearchMemory::new(memory, &raw_index));
                            let early_search = Self::initial_search_with_rq_context(
                                raw_index.clone(),
                                query.clone(),
                                part_ids.clone(),
                                q_c_dists.clone(),
                                segment_pre_filter.clone(),
                                metrics.clone(),
                                state.clone(),
                                target_partitions,
                                seg_mask.clone(),
                                None,
                                None,
                                None,
                                memory.clone(),
                            );
                            let late_search = Self::filtered_search_with_rq_context(
                                raw_index.clone(),
                                Some(raw_index.num_rows()),
                                query,
                                part_ids,
                                q_c_dists,
                                segment_pre_filter,
                                pre_filter,
                                metrics,
                                state,
                                target_partitions,
                                seg_mask,
                                None,
                                None,
                                None,
                                memory,
                            );
                            DataFusionResult::Ok(early_search.chain(late_search).boxed())
                        }
                    })
                    .try_flatten_unordered(None)
                    .boxed();
                DataFusionResult::Ok(fallback)
            })
            .try_flatten();
            let direct_or_ivf = stream::once(async move {
                let lookup = vector_segments_row_addr_to_row_id(&translate_ds, &translate_indices)
                    .await
                    .map_err(DataFusionError::from)?;
                Ok::<stream::BoxStream<'static, DataFusionResult<RecordBatch>>, DataFusionError>(
                    match lookup {
                        Some(lookup) => direct_or_ivf
                            .map(move |batch| translate_hits_to_row_ids(batch?, lookup.as_ref()))
                            .boxed(),
                        None => direct_or_ivf.boxed(),
                    },
                )
            })
            .try_flatten()
            .finally(move || {
                metrics_clone.index_metrics.flush_io();
                metrics_clone
                    .baseline_metrics
                    .elapsed_compute()
                    .add_duration(timer.elapsed());
                metrics_clone.baseline_metrics.done();
            })
            .boxed();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                direct_or_ivf,
            )));
        }

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            per_index_stream
                .and_then(move |(part_ids, q_c_dists, index_uuid)| {
                    let ds = ds.clone();
                    let column = column.clone();
                    let metrics = metrics.clone();
                    let pre_filter = pre_filter.clone();
                    let indices_by_uuid = indices_by_uuid.clone();
                    let state = state.clone();
                    let restricted_segments = restricted_segments.clone();
                    let quantized_refine_factor = quantized_refine_factor;
                    let opened_indices = opened_indices.clone();
                    let memory = memory.clone();
                    let mut query = query.clone();
                    if let Some(ef) = delta_efs.get(&index_uuid) {
                        query.ef = Some(*ef);
                    }
                    async move {
                        let index_metadata = indices_by_uuid.get(&index_uuid).ok_or_else(|| {
                            DataFusionError::Execution(format!(
                                "ANNSubIndexExec: input referenced unknown index segment {index_uuid}"
                            ))
                        })?;
                        let segment_pre_filter = prefilter_for_segment(
                            ds.clone(),
                            index_metadata,
                            pre_filter.clone(),
                        )
                        .await?;
                        let cached_index = opened_indices
                            .as_ref()
                            .and_then(|cache| cache.lock().ok())
                            .and_then(|mut guard| guard.remove(&index_uuid));
                        let raw_index = if let Some(index) = cached_index {
                            index
                        } else {
                            let _open_timer = IndexTimer::new(&metrics.index_metrics, IndexTiming::IndexOpen);
                            ds.open_vector_index_for_query(&column, &index_uuid, &metrics.index_metrics).await?
                        };
                        let result_cache = if let Some(options) = cache_options.filter(|_| cache_eligible && matches!(raw_index.index_type(), IndexType::IvfRq | IndexType::IvfSq | IndexType::IvfHnswSq)) {
                            QuantizedRefinementCache::for_segment(&ds, index_metadata, &query, options).await?
                        } else { None };
                        query = normalize_query_for_index(raw_index.as_ref(), query)?;
                        let policy = AutoProbePolicy::from_env(&query, raw_index.as_ref(), pre_filter.as_ref(), segment_pre_filter.as_ref()).await?;
                        policy.apply(&mut query, q_c_dists.values(), raw_index.metric_type());
                        let result_cache = result_cache.zip(quantized_refine_factor).map(|(mut cache, factor)| {
                            cache.identity = QuantizedRefinementKey::query_identity(
                                cache.identity, &query, raw_index.metric_type(), factor,
                            );
                            Arc::new(cache)
                        });

                        // A segment's index file may still physically contain rows for
                        // fragments that were pruned from its fragment_bitmap (e.g. after an
                        // in-place column update via update_columns). Once a newer delta
                        // segment owns such a fragment, the stale rows in this segment must
                        // not be returned, otherwise the same row is emitted by two segments.
                        // Build a per-segment restriction mask, reusing the scheme-aware
                        // helper so it is correct for both row-address and stable-row-id
                        // datasets. The shared prefilter is built from the union of all
                        // segment bitmaps and cannot express this per-segment rule.
                        let seg_mask = if restricted_segments.contains(&index_uuid) {
                            segment_ownership_mask(&ds, index_metadata).await?
                        } else {
                            None
                        };

                        let row_addr_to_row_id = vector_segments_row_addr_to_row_id(
                            &ds,
                            std::slice::from_ref(index_metadata),
                        )
                        .await?;
                        let segment_pre_filter = if raw_index.supports_prepared_partition_search()
                            && query.k != 0
                            && query.refine_factor != Some(0)
                            && !segment_pre_filter.is_empty()
                            && !segment_pre_filter.deletions_only()
                            && segment_pre_filter.is_mask_equivalent()
                        {
                            let index = raw_index.clone();
                            let partitions = part_ids.clone();
                            let initial_probes = query.minimum_nprobes.min(partitions.len());
                            // Only initial probes are guaranteed to execute. Late
                            // probes may stop early and cannot fund preparation.
                            let partition_row_counts = move || {
                                (0..initial_probes)
                                    .map(|idx| index.partition_size(partitions.value(idx) as usize))
                                    .collect()
                            };
                            let dataset_filter: Arc<dyn PreFilter> = pre_filter.clone();
                            if Arc::ptr_eq(&dataset_filter, &segment_pre_filter) {
                                pre_filter.with_query_membership(segment_pre_filter, partition_row_counts)
                            } else {
                                // A segment ownership filter derived from this query's
                                // filter: prepare its own final mask.
                                DatasetPreFilter::with_restricted_membership(
                                    segment_pre_filter,
                                    partition_row_counts,
                                )
                            }
                        } else {
                            segment_pre_filter
                        };

                        let rq_query_context = (quantized_refine_factor.is_some()
                            && raw_index.as_any().is::<RabitIndex>())
                        .then(|| Arc::new(PreparedRqQuantizedQuery::new()));

                        let memory = memory
                            .filter(|_| raw_index.supports_prepared_partition_search())
                            .map(|memory| SegmentSearchMemory::new(memory, &raw_index));
                        let early_search = Self::initial_search_with_rq_context(
                            raw_index.clone(),
                            query.clone(),
                            part_ids.clone(),
                            q_c_dists.clone(),
                            segment_pre_filter.clone(),
                            metrics.clone(),
                            state.clone(),
                            target_partitions,
                            seg_mask.clone(),
                            quantized_refine_factor,
                            result_cache.clone(),
                            rq_query_context.clone(),
                            memory.clone(),
                        );
                        // The index of a multivector column has an entry per vector.
                        let index_rows = if state.distinct_rows.is_some() {
                            covered_rows(&ds, index_metadata)
                        } else {
                            Some(raw_index.num_rows())
                        };
                        let late_search = Self::filtered_search_with_rq_context(
                            raw_index.clone(),
                            index_rows,
                            query,
                            part_ids,
                            q_c_dists,
                            segment_pre_filter,
                            pre_filter,
                            metrics,
                            state,
                            target_partitions,
                            seg_mask,
                            quantized_refine_factor,
                            result_cache,
                            rq_query_context,
                            memory,
                        );
                        let hits = early_search.chain(late_search);
                        let hits = match row_addr_to_row_id {
                            Some(lookup) => hits
                                .map(move |batch| translate_hits_to_row_ids(batch?, lookup.as_ref()))
                                .boxed(),
                            None => hits.boxed(),
                        };
                        DataFusionResult::Ok(hits)
                    }
                })
                // Must use flatten_unordered to avoid deadlock.
                // Each delta stream is split into an early and late search.  The late search
                // will not start until the early search is complete across all deltas.
                .try_flatten_unordered(None)
                .finally(move || {
                    // Publish the exact index-file I/O measured for this query
                    // (cache misses only) to the iops/requests/bytes_read gauges.
                    metrics_clone.index_metrics.flush_io();
                    metrics_clone
                        .baseline_metrics
                        .elapsed_compute()
                        .add_duration(timer.elapsed());
                    metrics_clone.baseline_metrics.done();
                })
                .boxed(),
        )))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        let mut requests = vec![ChildStats::Skip; self.children().len()];
        requests[0] = ChildStats::At(partition);
        requests
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DataFusionResult<Arc<Statistics>> {
        Ok(Arc::new(Statistics {
            num_rows: Precision::Exact(
                self.query.k
                    * self.query.refine_factor.unwrap_or(1) as usize
                    * input_stats[0].num_rows.get_value().unwrap_or(&1),
            ),
            ..Statistics::new_unknown(self.schema().as_ref())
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

#[derive(Debug)]
pub struct MultivectorScoringExec {
    // the inputs are sorted ANN search results
    inputs: Vec<Arc<dyn ExecutionPlan>>,
    query: Query,
    /// The most distinct rows read from each input, `None` to read them all.
    rows_per_input: Option<usize>,
    properties: Arc<PlanProperties>,
}

impl MultivectorScoringExec {
    /// Score only the first `rows` distinct rows of each sorted input.
    ///
    /// The index stores one entry per vector of a row, so a limit on the
    /// entries of an input could hold the vectors of only a few rows.
    pub fn with_rows_per_input(mut self, rows: usize) -> Self {
        self.rows_per_input = Some(rows);
        self
    }

    pub fn try_new(inputs: Vec<Arc<dyn ExecutionPlan>>, query: Query) -> Result<Self> {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(KNN_INDEX_SCHEMA.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        Ok(Self {
            inputs,
            query,
            rows_per_input: None,
            properties,
        })
    }

    /// Returns a reference to the vector query.
    pub fn query(&self) -> &Query {
        &self.query
    }
}

impl DisplayAs for MultivectorScoringExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "MultivectorScoring: k={}", self.query.k)
            }
            DisplayFormatType::TreeRender => {
                write!(f, "MultivectorScoring\nk={}", self.query.k)
            }
        }
    }
}

impl ExecutionPlan for MultivectorScoringExec {
    fn name(&self) -> &str {
        "MultivectorScoringExec"
    }

    fn schema(&self) -> arrow_schema::SchemaRef {
        KNN_INDEX_SCHEMA.clone()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.inputs.iter().collect()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        // This node fully consumes and re-orders the input rows.  It must be
        // run on a single partition.
        self.children()
            .iter()
            .map(|_| Distribution::SinglePartition)
            .collect()
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        // Each input must arrive closest first: reading stops after the first
        // `rows_per_input` distinct rows, and the last distance read is taken
        // as the input's worst one. Without this requirement the optimizer may
        // drop the sort below this node.
        self.inputs
            .iter()
            .map(|input| {
                let schema = input.schema();
                let sort_exprs = [DIST_COL, ROW_ID]
                    .into_iter()
                    .map(|name| {
                        let index = schema.index_of(name).ok()?;
                        Some(PhysicalSortExpr {
                            expr: Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>,
                            options: arrow_schema::SortOptions {
                                descending: false,
                                nulls_first: false,
                            },
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                LexOrdering::new(sort_exprs).map(OrderingRequirements::from)
            })
            .collect()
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
        let mut plan = Self::try_new(children, self.query.clone())?;
        plan.rows_per_input = self.rows_per_input;
        Ok(Arc::new(plan))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::context::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let inputs = self
            .inputs
            .iter()
            .map(|input| input.execute(partition, context.clone()))
            .collect::<DataFusionResult<Vec<_>>>()?;

        // collect the top k results from each stream,
        // and max-reduce for each query,
        // records the minimum distance for each query as estimation.
        //
        // Reduce each stream as a whole: its sort splits the output into
        // batches of the session batch size, and the index stores one entry per
        // sub-vector, so a row id can show up in more than one batch. The
        // stream is sorted by distance, so the last entry read is the worst, and
        // with `rows_per_input` reading stops before the first row past it.
        let rows_per_input = self.rows_per_input;
        let reduced_futures = inputs
            .into_iter()
            .map(|mut stream| async move {
                let mut query_results: HashMap<u64, f32> = HashMap::new();
                let mut min_sim = 0.0;
                'read: while let Some(batch) = stream.try_next().await? {
                    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
                    let dists = batch[DIST_COL].as_primitive::<Float32Type>();
                    debug_assert_eq!(dists.null_count(), 0);

                    for (&row_id, &dist) in row_ids.values().iter().zip(dists.values().iter()) {
                        // it's cosine distance, so we need to convert it to similarity
                        let sim = 1.0 - dist;
                        if let Some(best) = query_results.get_mut(&row_id) {
                            *best = best.max(sim);
                        } else if rows_per_input.is_some_and(|rows| query_results.len() >= rows) {
                            break 'read;
                        } else {
                            query_results.insert(row_id, sim);
                        }
                        min_sim = sim;
                    }
                }
                Ok::<_, DataFusionError>((min_sim, query_results))
            })
            .collect::<Vec<_>>();

        let k = self.query.k;
        let refactor = self.query.refine_factor.unwrap_or(1) as usize;
        let num_queries = self.inputs.len() as f32;
        let lower_bound = self.query.lower_bound;
        let upper_bound = self.query.upper_bound;
        let stream = stream::once(async move {
            // at most, we will have k * refine_factor results for each query
            let mut results = HashMap::with_capacity(k * refactor);
            let mut missed_sim_sum = 0.0;
            let reduced_inputs = futures::future::try_join_all(reduced_futures).await?;
            for (min_sim, query_results) in reduced_inputs {
                // for a row `r`:
                // if `r` is in only `results``, then `results[r] += min_sim`
                // if `r` is in only `query_results`, then `results[r] = query_results[r] + missed_similarities`,
                // here `missed_similarities` is the sum of `min_sim` from previous iterations
                // if `r` is in both, then `results[r] += query_results[r]`
                results.iter_mut().for_each(|(row_id, sim)| {
                    if let Some(new_dist) = query_results.get(row_id) {
                        *sim += new_dist;
                    } else {
                        *sim += min_sim;
                    }
                });
                query_results.into_iter().for_each(|(row_id, sim)| {
                    results.entry(row_id).or_insert(sim + missed_sim_sum);
                });
                missed_sim_sum += min_sim;
            }

            let (dists, row_ids): (Vec<_>, Vec<_>) = results
                .into_iter()
                .filter_map(|(row_id, sim)| {
                    // it's similarity, so we need to convert it back to distance
                    let dist = num_queries - sim;
                    let in_range = !dist.is_nan()
                        && lower_bound.is_none_or(|lower| dist >= lower)
                        && upper_bound.is_none_or(|upper| dist < upper);
                    in_range.then_some((dist, row_id))
                })
                .unzip();
            let row_ids = UInt64Array::from(row_ids);
            let dists = Float32Array::from(dists);
            let batch = RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![Arc::new(dists), Arc::new(row_ids)],
            )?;
            Ok::<_, DataFusionError>(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream.boxed(),
        )))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::adaptive_probe::AutoProbeConfig;
    use super::*;
    use datafusion::physical_plan::StatisticsArgs;
    use datafusion::physical_plan::StatisticsContext;
    use lance_index::scalar::minhash_lsh::{MinHashHit, TopHits};

    use std::any::Any;

    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
    use arrow::datatypes::Float32Type;
    use arrow_array::{
        ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatchIterator,
        RecordBatchReader, StringArray, StructArray,
    };
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use datafusion::error::Result as DataFusionResult;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool, PeakRecordingPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::prelude::SessionContext;
    use lance_core::deepsize::DeepSizeOf;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::{ExecutionStatsCallback, ExecutionSummaryCounts};
    use lance_datafusion::utils::FIND_PARTITIONS_ELAPSED_METRIC;
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_derive::async_trait;
    use lance_file::version::LanceFileVersion;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::pq::PQBuildParams;
    use lance_index::vector::quantizer::QuantizationType;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_index::vector::v3::subindex::SubIndexType;
    use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, PreparedPartitionSearchHandle};
    use lance_index::{Index, IndexType};
    use lance_io::traits::Reader;
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::generate_random_array;
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::prefilter::FilterLoader;
    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::ivf::v2::STREAMING_SEARCH_BATCH_SIZE;
    use crate::io::exec::testing::TestingExec;
    use lance_index::vector::segment_ef::SegmentEfParams;

    #[derive(Clone, Copy)]
    enum IvfPoolCase {
        Exhausted,
        TwoPartitions,
        Unsized,
    }

    #[rstest]
    #[case::shared_heap(1, false, IvfPoolCase::Exhausted)]
    #[case::partition_parallel(2, false, IvfPoolCase::Exhausted)]
    #[case::equal_distance_at_cutoff(1, true, IvfPoolCase::Exhausted)]
    #[case::two_partitions_at_a_time(1, false, IvfPoolCase::TwoPartitions)]
    #[case::unsized_segments(2, false, IvfPoolCase::Unsized)]
    #[tokio::test]
    // The builder's colocation test temporarily changes the process override.
    #[serial_test::serial]
    async fn ivf_partition_search_uses_the_task_pool(
        #[case] query_parallelism: i32,
        #[case] has_cutoff_tie: bool,
        #[case] pool_case: IvfPoolCase,
    ) {
        let dir = TempStrDir::default();
        let input = |values: [f32; 6]| {
            let values = Float32Array::from_iter_values(values.into_iter().flat_map(|v| [v, 0.]));
            let vectors = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
            let batch =
                RecordBatch::try_from_iter([("vector", Arc::new(vectors) as ArrayRef)]).unwrap();
            let schema = batch.schema();
            RecordBatchIterator::new([Ok(batch)], schema)
        };
        let (first, second, centroids, expected) = if has_cutoff_tie {
            (
                [-1., 1., -3., 3., 98., 99.],
                [-2., 2., -4., 4., 96., 97.],
                [-10., 0., 10., 0., 100., 0.],
                vec![1., 4.],
            )
        } else {
            (
                [1., 2., 48., 49., 98., 99.],
                [3., 4., 46., 47., 96., 97.],
                [0., 0., 50., 0., 100., 0.],
                vec![
                    1., 4., 9., 16., 2116., 2209., 2304., 2401., 9216., 9409., 9604., 9801.,
                ],
            )
        };
        let file_version = match pool_case {
            IvfPoolCase::Unsized => LanceFileVersion::V2_0,
            _ => LanceFileVersion::V2_1,
        };
        let mut dataset = Dataset::write(
            input(first),
            &dir,
            Some(WriteParams {
                data_storage_version: Some(file_version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(centroids.to_vec()), 2)
                .unwrap(),
        );
        let num_partitions = centroids.len();
        let ivf = IvfBuildParams::try_with_centroids(num_partitions, centroids).unwrap();
        let params = if matches!(pool_case, IvfPoolCase::Unsized) {
            VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf)
        } else {
            // IVF_PQ flushes the auxiliary pages at partition boundaries.
            // The 8-bit codebook represents every test residual exactly, so
            // scoring it yields the same squared distances as IVF_FLAT.
            let codebook = Float32Array::from_iter_values(
                (i8::MIN..=i8::MAX).flat_map(|residual| [f32::from(residual), 0.0]),
            );
            let pq = PQBuildParams::with_codebook(1, 8, Arc::new(codebook));
            VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf, pq)
        };
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();
        let mut dataset = Dataset::write(
            input(second),
            &dir,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 2);
        let mut segments = Vec::new();
        let mut partition_bytes = Vec::new();
        for segment in indices.iter() {
            let index = dataset
                .open_vector_index("vector", &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(index.supports_prepared_partition_search());
            let bytes = index.ivf_partition_payload_bytes().unwrap();
            if matches!(pool_case, IvfPoolCase::Unsized) {
                assert!(bytes.is_none());
            } else {
                let bytes = bytes.expect("IVF_PQ fixture must have partition-owned pages");
                assert_eq!(bytes.len(), num_partitions);
                assert!(bytes.iter().all(|&size| size > 0));
                partition_bytes
                    .extend(bytes.into_iter().map(|size| usize::try_from(size).unwrap()));
            }
            segments.push(index);
        }
        partition_bytes.sort_unstable();
        let largest_partition = partition_bytes.last().copied().unwrap_or(0);

        let query = Query {
            column: "vector".to_owned(),
            key: Arc::new(Float32Array::from(vec![0., 0.])),
            k: if has_cutoff_tie { 1 } else { 6 },
            minimum_nprobes: num_partitions,
            maximum_nprobes: Some(num_partitions),
            lower_bound: None,
            upper_bound: None,
            ef: None,
            refine_factor: None,
            metric_type: Some(MetricType::L2),
            use_index: true,
            dist_q_c: 0.,
            query_parallelism,
            search_effort: 1.,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };
        let plan = new_knn_exec(
            dataset,
            &indices,
            &query,
            PreFilterSource::None,
            None,
            None,
            None,
        )
        .unwrap();
        let pool_capacity = match pool_case {
            IvfPoolCase::Exhausted => 0,
            IvfPoolCase::TwoPartitions => {
                // Any two probes fit. A third probe needs memory back from
                // scoring, regardless of which segment supplies each probe.
                let capacity = partition_bytes.iter().rev().take(2).sum::<usize>();
                let smallest_three = partition_bytes.iter().take(3).sum::<usize>();
                assert!(
                    capacity < smallest_three,
                    "partition bytes: {partition_bytes:?}"
                );
                capacity
            }
            IvfPoolCase::Unsized => 1,
        };
        let pool = Arc::new(PeakRecordingPool::new(Arc::new(GreedyMemoryPool::new(
            pool_capacity,
        ))));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build_arc()
            .unwrap();
        let context = SessionContext::new_with_config_rt(SessionConfig::new(), runtime).task_ctx();
        if matches!(pool_case, IvfPoolCase::Unsized) {
            // A V2.0 segment records no payload, so admission sizes each
            // partition by its load estimate. Exercise the shared admission
            // with the actual V2.0 segment metadata used by the plan below.
            let admission = PartitionSearchMemory::for_pool(context.memory_pool()).unwrap();
            let first = SegmentSearchMemory::new(admission.clone(), &segments[0]);
            let second = SegmentSearchMemory::new(admission, &segments[1]);
            let active = first.reserve(0).await;
            let waiting = second.reserve(0);
            tokio::pin!(waiting);
            assert!(futures::poll!(&mut waiting).is_pending());
            assert!(pool.reserved() > 0);
            drop(active);
            assert!(futures::poll!(&mut waiting).is_ready());
        }
        let batches: Vec<RecordBatch> = plan
            .execute(0, context)
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut distances: Vec<f32> = batches
            .iter()
            .flat_map(|batch| {
                batch[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        distances.sort_by(f32::total_cmp);
        assert_eq!(distances, expected);
        match pool_case {
            IvfPoolCase::Exhausted => assert_eq!(pool.peak_reserved(), largest_partition),
            IvfPoolCase::TwoPartitions => {
                assert!(pool.peak_reserved() > largest_partition);
                assert!(pool.peak_reserved() <= pool_capacity);
            }
            IvfPoolCase::Unsized => assert!(pool.peak_reserved() > 0),
        }
        assert_eq!(pool.reserved(), 0);
        if has_cutoff_tie {
            let unbounded = plan
                .execute(0, SessionContext::new().task_ctx())
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let row_ids = |batches: &[RecordBatch]| {
                let mut ids: Vec<u64> = batches
                    .iter()
                    .flat_map(|batch| {
                        batch[ROW_ID]
                            .as_primitive::<UInt64Type>()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect();
                ids.sort_unstable();
                ids
            };
            // With one scoring task, splitting the preparation windows cannot
            // reorder the partition that supplies the equal-distance candidate.
            assert_eq!(row_ids(&batches), row_ids(&unbounded));
        }
    }

    #[tokio::test]
    async fn query_membership_wraps_small_segment_filter_without_preparation() {
        let base = empty_prefilter().await;
        let segment: Arc<dyn PreFilter> = Arc::new(SegmentPreFilter::new(
            base.clone(),
            Arc::new(RowAddrMask::from_allowed([0_u64, 2].into_iter().collect())),
        ));
        assert!(segment.is_mask_equivalent());
        // Structural rejection (fewer than 32 fragments) precedes reading any
        // partition counts.
        let returned = DatasetPreFilter::with_restricted_membership(segment.clone(), || {
            panic!("an ineligible mask must not consume preparation metadata")
        });
        assert!(!Arc::ptr_eq(&segment, &returned));
        returned.wait_for_ready().await.unwrap();
        let rows = [0, 1, 2];
        assert_eq!(returned.filter_row_ids(Box::new(rows.iter())), [0, 2]);
        assert!(returned.prepared_mask().is_none());
    }

    /// A segment ownership filter prepares its own final mask (filter ∩
    /// ownership); the view agrees with the segment's position filter and the
    /// dataset filter's query-level preparation is left untouched.
    #[tokio::test]
    async fn query_membership_prepares_segment_final_mask() {
        let row = |fragment: u32, offset: u32| {
            u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                fragment, offset,
            ))
        };
        let filter = RowAddrMask::from_allowed(
            (0..40)
                .flat_map(|fragment| (0..10).map(move |offset| row(fragment, offset)))
                .collect(),
        );
        let base = prefilter_with_mask(Some(filter)).await;
        let mut owned = RowAddrTreeMap::new();
        for fragment in (0..40).filter(|fragment| *fragment != 5) {
            owned.insert_fragment(fragment);
        }
        let segment: Arc<dyn PreFilter> = Arc::new(SegmentPreFilter::new(
            base.clone(),
            Arc::new(RowAddrMask::from_allowed(owned)),
        ));
        let returned = DatasetPreFilter::with_restricted_membership(segment.clone(), || vec![4096]);
        assert!(!Arc::ptr_eq(&segment, &returned));
        returned.wait_for_ready().await.unwrap();
        let prepared = returned
            .prepared_mask()
            .expect("the segment's final mask is prepared");
        assert!(base.prepared_mask().is_none());
        let rows = [
            row(0, 3),
            row(5, 3),
            row(7, 10),
            row(39, 9),
            row(40, 0),
            row(0, 3),
        ];
        let expected = segment.filter_row_ids(Box::new(rows.iter()));
        assert_eq!(expected, [0, 3, 5]);
        assert_eq!(prepared.selected_indices(rows.iter()), expected);
        assert_eq!(returned.filter_row_ids(Box::new(rows.iter())), expected);
    }

    pub(super) fn base_query() -> Query {
        Query {
            column: "vec".to_string(),
            key: Arc::new(Float32Array::from(vec![0.0f32])) as ArrayRef,
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        }
    }

    #[rstest]
    #[case::empty(0, 0)]
    #[case::values_and_nulls(0, 5)]
    #[case::null_distance(2, 1)]
    #[case::nan_distance(3, 1)]
    #[case::null_row_id(4, 1)]
    fn test_quantized_top_k_large_k(
        #[case] offset: usize,
        #[case] rows: usize,
        #[values(1, usize::MAX)] k: usize,
    ) {
        let batch = arrow_array::record_batch!(
            (
                DIST_COL,
                Float32,
                [Some(3.0), Some(1.0), None, Some(f32::NAN), Some(2.0)]
            ),
            (
                ROW_ID,
                UInt64,
                [Some(10), Some(20), Some(30), Some(40), None]
            )
        )
        .unwrap()
        .slice(offset, rows);
        let query = Query { k, ..base_query() };
        let result = quantized_top_k(&batch, &query).unwrap();
        let mut expected = if rows == 5 { vec![20, 10] } else { vec![] };
        expected.truncate(k);
        let row_ids = result[ROW_ID].as_primitive::<UInt64Type>();
        assert_eq!(row_ids.values().as_ref(), expected);
        let distances = result[DIST_COL].as_primitive::<Float32Type>();
        for (&row_id, &distance) in row_ids.values().iter().zip(distances.values()) {
            assert_eq!(distance, if row_id == 20 { 1.0 } else { 3.0 });
        }
    }

    #[rstest]
    #[case::sequential(1)]
    #[case::parallel(2)]
    #[tokio::test]
    async fn hnsw_input_errors_survive_ann_execution(#[case] parallelism: i32) {
        let batches = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(4)),
            )
            .into_reader_rows(RowCount::from(16), BatchCount::from(1));
        let mut dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            4,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
            HnswBuildParams::default().num_edges(4).ef_construction(8),
            SQBuildParams::default(),
        );
        Box::pin(dataset.create_index(&["vector"], IndexType::Vector, None, &params, true))
            .await
            .unwrap();
        let key = Float32Array::from(vec![0.1; 4]);
        let mut invalid = dataset.scan();
        invalid
            .nearest("vector", &key, 8)
            .unwrap()
            .minimum_nprobes(2)
            .query_parallelism(parallelism)
            .ef(1);
        let error = Box::pin(invalid.try_into_batch()).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("ef=1, k=8"), "{error}");

        let mut valid = dataset.scan();
        valid
            .nearest("vector", &key, 8)
            .unwrap()
            .minimum_nprobes(2)
            .query_parallelism(parallelism)
            .ef(8)
            .with_row_id();
        let result = Box::pin(valid.try_into_batch()).await.unwrap();
        let mut exact = dataset.scan();
        exact
            .nearest("vector", &key, 8)
            .unwrap()
            .use_index(false)
            .with_row_id();
        let truth = Box::pin(exact.try_into_batch()).await.unwrap();
        let truth = truth
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>();
        let found = result
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<UInt64Type>();
        let hits = found
            .values()
            .iter()
            .filter(|row| truth.values().contains(row))
            .count();
        assert_eq!(result.num_rows(), 8);
        assert!(hits as f32 / 8.0 >= 0.5, "recall below 0.5: {hits}/8");
    }

    #[rstest]
    #[case::single_segment(3, vec![vec![(3.0, 3), (1.0, 1), (2.0, 2)]])]
    #[case::multiple_segments(2, vec![vec![(4.0, 4), (1.0, 3)], vec![(2.0, 2), (0.0, 1)]])]
    #[case::empty_segment(2, vec![vec![], vec![(2.0, 2)], vec![]])]
    #[case::fewer_than_k(4, vec![vec![(2.0, 2)], vec![(1.0, 1)]])]
    #[case::zero_k(0, vec![vec![(1.0, 1)]])]
    #[case::ties_and_duplicates(3, vec![vec![(1.0, 7), (1.0, 3)], vec![(1.0, 3), (1.0, 5)]])]
    #[case::worse_after_full(1, vec![vec![(1.0, 1)], vec![(2.0, 2)]])]
    #[case::float_total_order(3, vec![vec![(f32::NAN, 1), (-0.0, 3)], vec![(0.0, 2), (f32::NEG_INFINITY, 4)]])]
    #[case::signed_zero_at_capacity(1, vec![vec![(0.0, 2)], vec![(-0.0, 3)]])]
    fn test_ann_batch_candidate_merge_matches_sort(
        #[case] k: usize,
        #[case] segments: Vec<Vec<(f32, u64)>>,
    ) {
        let mut expected = segments.iter().flatten().copied().collect::<Vec<_>>();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        expected.truncate(k);

        let mut hits = TopHits::new(k);
        let mut candidates_seen = 0;
        for segment in segments {
            for (distance, row_id) in segment {
                hits.push(MinHashHit {
                    distance: OrderedFloat(distance),
                    row_id,
                });
                candidates_seen += 1;
                assert_eq!(hits.missing(), k.saturating_sub(candidates_seen));
            }
        }
        let actual = hits.into_sorted();
        assert_eq!(actual.len(), expected.len());
        for (candidate, (distance, row_id)) in actual.iter().zip(expected) {
            assert_eq!(candidate.distance.0.to_bits(), distance.to_bits());
            assert_eq!(candidate.row_id, row_id);
        }
    }

    #[test]
    fn test_effective_query_parallelism_clamps_to_cpu_pool() {
        let mut query = base_query();

        query.query_parallelism = -1;
        assert_eq!(effective_query_parallelism_for(&query, 16, 1), 16);

        query.query_parallelism = 0;
        assert_eq!(effective_query_parallelism_for(&query, 16, 1), 1);
        assert_eq!(effective_query_parallelism_for(&query, 16, 8), 8);
        assert_eq!(effective_query_parallelism_for(&query, 16, 128), 16);

        query.query_parallelism = 1;
        assert_eq!(effective_query_parallelism_for(&query, 16, 8), 1);

        query.query_parallelism = 4;
        assert_eq!(effective_query_parallelism_for(&query, 16, 1), 4);

        query.query_parallelism = 128;
        assert_eq!(effective_query_parallelism_for(&query, 16, 1), 16);
    }

    #[rstest]
    // An unset target leaves an oversubscribed pool alone.
    #[case::default_target_oversubscribed(64, None, 64)]
    // A caller-set target_partitions still caps the pool (#7087).
    #[case::explicit_lower_target(64, Some(4), 4)]
    #[case::explicit_higher_target(6, Some(16), 6)]
    #[case::empty_pool(0, None, 1)]
    fn test_capped_cpu_pool_size(
        #[case] cpu_pool_size: usize,
        #[case] target_partitions: Option<usize>,
        #[case] expected: usize,
    ) {
        assert_eq!(
            capped_cpu_pool_size(cpu_pool_size, target_partitions),
            expected
        );
    }

    #[test]
    fn test_explicit_target_partitions() {
        // A target equal to the core count is still explicit when a caller set it.
        let cores = SessionConfig::new().target_partitions();
        let explicit = SessionConfig::new().with_target_partitions(cores);
        assert_eq!(explicit_target_partitions(&explicit), Some(cores));
        let default = SessionConfig::new().with_extension(Arc::new(DefaultTargetPartitions(cores)));
        assert_eq!(explicit_target_partitions(&default), None);
        // A target changed after the session was built is explicit again.
        let changed = default.with_target_partitions(cores + 1);
        assert_eq!(explicit_target_partitions(&changed), Some(cores + 1));
    }

    #[test]
    fn test_effective_query_parallelism_respects_target_partitions() {
        // effective_query_parallelism caps cpu_pool_size at target_partitions before
        // passing it to effective_query_parallelism_for, so the ceiling is
        // min(cpu_pool_size, target_partitions).
        let mut query = base_query();
        let cpu_pool_size = 16;

        // use-all-cpus mode: capped at target_partitions
        query.query_parallelism = -1;
        assert_eq!(
            effective_query_parallelism_for(&query, cpu_pool_size.min(4), 1),
            4
        );

        // auto mode: auto_parallelism also clamped to the reduced cpu_pool_size
        query.query_parallelism = 0;
        assert_eq!(
            effective_query_parallelism_for(&query, cpu_pool_size.min(4), 8),
            4
        );

        // explicit parallelism > target_partitions: clamped down
        query.query_parallelism = 16;
        assert_eq!(
            effective_query_parallelism_for(&query, cpu_pool_size.min(4), 1),
            4
        );
    }

    #[derive(Debug, DeepSizeOf)]
    struct ThreadCapturingIndex {
        thread_name: Arc<Mutex<Option<String>>>,
        row_ids: Vec<u64>,
        num_partitions: usize,
    }

    #[derive(Clone, Copy, Debug, DeepSizeOf)]
    enum PreparedIndexKind {
        Flat,
        Product,
        Hnsw,
        Legacy,
    }

    #[derive(Debug, DeepSizeOf)]
    pub(super) struct PreparedThreadCapturingIndex {
        metric: DistanceType,
        kind: PreparedIndexKind,
        prepared_partitions: Arc<Mutex<Vec<usize>>>,
        searched_partitions: Arc<Mutex<Vec<usize>>>,
        search_threads: Arc<Mutex<Vec<String>>>,
        /// The rows each partition returns, indexed by partition id.
        row_ids: Vec<Vec<u64>>,
        pub(super) batch_sizes: Arc<Mutex<Vec<usize>>>,
    }

    #[async_trait]
    impl Index for ThreadCapturingIndex {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }

        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }

        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }

        fn index_type(&self) -> IndexType {
            IndexType::Vector
        }

        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok(RoaringBitmap::new())
        }
    }

    #[async_trait]
    impl VectorIndex for ThreadCapturingIndex {
        async fn search(
            &self,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }

        fn find_partitions(&self, _query: &Query) -> Result<(UInt32Array, Float32Array)> {
            let thread_name = std::thread::current()
                .name()
                .unwrap_or("unknown")
                .to_string();
            *self.thread_name.lock().unwrap() = Some(thread_name);
            Ok((UInt32Array::from(vec![0]), Float32Array::from(vec![0.0])))
        }

        fn total_partitions(&self) -> usize {
            self.num_partitions
        }

        async fn search_in_partition(
            &self,
            _partition_id: usize,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }

        fn is_loadable(&self) -> bool {
            false
        }

        fn use_residual(&self) -> bool {
            false
        }

        async fn load(
            &self,
            _reader: Arc<dyn Reader>,
            _offset: usize,
            _length: usize,
        ) -> Result<Box<dyn VectorIndex>> {
            unimplemented!()
        }

        fn num_rows(&self) -> u64 {
            0
        }

        fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
            Box::new(self.row_ids.iter())
        }

        async fn remap(&mut self, _mapping: &RowAddrRemap) -> Result<()> {
            Ok(())
        }

        async fn to_batch_stream(&self, _with_vector: bool) -> Result<SendableRecordBatchStream> {
            unimplemented!()
        }

        fn ivf_model(&self) -> &lance_index::vector::ivf::storage::IvfModel {
            unimplemented!()
        }

        fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
            unimplemented!()
        }

        fn partition_size(&self, _part_id: usize) -> usize {
            unimplemented!()
        }

        fn sub_index_type(
            &self,
        ) -> (
            lance_index::vector::v3::subindex::SubIndexType,
            lance_index::vector::quantizer::QuantizationType,
        ) {
            unimplemented!()
        }

        fn metric_type(&self) -> DistanceType {
            DistanceType::L2
        }
    }

    #[async_trait]
    impl Index for PreparedThreadCapturingIndex {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }

        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }

        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }

        fn index_type(&self) -> IndexType {
            IndexType::Vector
        }

        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok(RoaringBitmap::new())
        }
    }

    #[async_trait]
    impl VectorIndex for PreparedThreadCapturingIndex {
        async fn search(
            &self,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }

        fn find_partitions(&self, _query: &Query) -> Result<(UInt32Array, Float32Array)> {
            unimplemented!()
        }

        fn total_partitions(&self) -> usize {
            self.row_ids.len()
        }

        async fn search_in_partition(
            &self,
            partition_id: usize,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            // Only the parallel path reaches this. Tests that must stay on the sequential
            // path assert that every partition went through prepare_partition_search,
            // which this entry point never records.
            self.search_prepared_partition(
                Box::new(partition_id),
                &lance_index::metrics::NoOpMetricsCollector,
            )
        }

        async fn prepare_partition_search(
            &self,
            partition_id: usize,
            _query: &Query,
            _pre_filter: Arc<dyn PreFilter>,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<PreparedPartitionSearchHandle> {
            self.prepared_partitions.lock().unwrap().push(partition_id);
            Ok(Box::new(partition_id))
        }

        fn search_prepared_partition(
            &self,
            prepared: PreparedPartitionSearchHandle,
            _metrics: &dyn lance_index::metrics::MetricsCollector,
        ) -> Result<RecordBatch> {
            let partition_id = *prepared.downcast::<usize>().unwrap();
            self.searched_partitions.lock().unwrap().push(partition_id);
            self.search_threads.lock().unwrap().push(
                std::thread::current()
                    .name()
                    .unwrap_or("unknown")
                    .to_string(),
            );
            let row_ids = &self.row_ids[partition_id];
            // Distances stay distinct within a partition so a test can tell whether the
            // distance column survived a filter aligned with its row ids.
            let dists = (0..row_ids.len())
                .map(|offset| partition_id as f32 + offset as f32 * 0.5)
                .collect::<Vec<_>>();
            Ok(RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![
                    Arc::new(Float32Array::from(dists)),
                    Arc::new(UInt64Array::from(row_ids.clone())),
                ],
            )?)
        }

        fn supports_prepared_partition_search(&self) -> bool {
            !matches!(self.kind, PreparedIndexKind::Legacy)
        }

        async fn search_partitions_batch(
            self: Arc<Self>,
            query: Query,
            partitions_per_query: Vec<Arc<UInt32Array>>,
            _q_c_dists_per_query: Vec<Arc<Float32Array>>,
            pre_filter: Arc<dyn PreFilter>,
            metrics: Arc<dyn MetricsCollector>,
        ) -> Result<Vec<RecordBatch>> {
            self.batch_sizes
                .lock()
                .unwrap()
                .push(partitions_per_query.len());
            pre_filter.wait_for_ready().await?;
            let mask = pre_filter.mask();
            partitions_per_query
                .into_iter()
                .map(|partitions| {
                    let mut rows = Vec::new();
                    for &partition_id in partitions.values() {
                        let batch = self.search_prepared_partition(
                            Box::new(partition_id as usize),
                            metrics.as_ref(),
                        )?;
                        rows.extend(
                            batch[DIST_COL]
                                .as_primitive::<Float32Type>()
                                .values()
                                .iter()
                                .copied()
                                .zip(
                                    batch[ROW_ID]
                                        .as_primitive::<UInt64Type>()
                                        .values()
                                        .iter()
                                        .copied(),
                                )
                                .filter(|&(_, row_id)| mask.selected(row_id)),
                        );
                    }
                    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    rows.truncate(query.k);
                    let (distances, row_ids): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
                    Ok(RecordBatch::try_new(
                        KNN_INDEX_SCHEMA.clone(),
                        vec![
                            Arc::new(Float32Array::from(distances)),
                            Arc::new(UInt64Array::from(row_ids)),
                        ],
                    )?)
                })
                .collect()
        }

        #[allow(clippy::too_many_arguments)]
        async fn search_partitions(
            self: Arc<Self>,
            _query: Query,
            partitions: Arc<UInt32Array>,
            _q_c_dists: Arc<Float32Array>,
            start_idx: usize,
            end_idx: usize,
            _pre_filter: Arc<dyn PreFilter>,
            control: Option<Arc<dyn PartitionSearchControl>>,
            _metrics: Arc<dyn lance_index::metrics::MetricsCollector>,
        ) -> Result<SendableRecordBatchStream> {
            let (batch_tx, batch_rx) = mpsc::channel(1);
            let prepared_partition_ids = (start_idx..end_idx)
                .map(|idx| partitions.value(idx) as usize)
                .collect::<Vec<_>>();
            self.prepared_partitions
                .lock()
                .unwrap()
                .extend(prepared_partition_ids.iter().copied());
            // Mirror the production streaming path (v2.rs): search prepared partitions
            // in batches of STREAMING_SEARCH_BATCH_SIZE, one `spawn_cpu` per batch, with
            // the channel send in async code so no CPU-pool thread parks (#7642).
            tokio::spawn(async move {
                for chunk in prepared_partition_ids.chunks(*STREAMING_SEARCH_BATCH_SIZE) {
                    if control
                        .as_ref()
                        .is_some_and(|control| control.should_stop())
                        || batch_tx.is_closed()
                    {
                        return;
                    }
                    let chunk = chunk.to_vec();
                    let index = self.clone();
                    let control_for_search = control.clone();
                    let cancel_probe = batch_tx.clone();
                    let search_output = spawn_cpu(move || {
                        let mut outputs: Vec<DataFusionResult<RecordBatch>> =
                            Vec::with_capacity(chunk.len());
                        let mut stopped = false;
                        for partition_id in chunk {
                            if control_for_search
                                .as_ref()
                                .is_some_and(|control| control.should_stop())
                                || cancel_probe.is_closed()
                            {
                                stopped = true;
                                break;
                            }
                            match index
                                .search_prepared_partition(
                                    Box::new(partition_id),
                                    &lance_index::metrics::NoOpMetricsCollector,
                                )
                                .map_err(datafusion::error::DataFusionError::from)
                            {
                                Ok(batch) => {
                                    if let Some(control) = control_for_search.as_ref() {
                                        control.record_batch(&batch);
                                    }
                                    outputs.push(Ok(batch));
                                }
                                Err(err) => {
                                    outputs.push(Err(err));
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                        Ok::<_, datafusion::error::DataFusionError>((outputs, stopped))
                    })
                    .await;

                    let (outputs, stopped) = match search_output {
                        Ok(output) => output,
                        Err(err) => {
                            let _ = batch_tx.send(Err(err)).await;
                            return;
                        }
                    };
                    for output in outputs {
                        if batch_tx.send(output).await.is_err() {
                            return;
                        }
                    }
                    if stopped {
                        return;
                    }
                }
            });

            Ok(Box::pin(RecordBatchStreamAdapter::new(
                KNN_INDEX_SCHEMA.clone(),
                ReceiverStream::new(batch_rx),
            )))
        }

        fn is_loadable(&self) -> bool {
            false
        }

        fn use_residual(&self) -> bool {
            false
        }

        async fn load(
            &self,
            _reader: Arc<dyn Reader>,
            _offset: usize,
            _length: usize,
        ) -> Result<Box<dyn VectorIndex>> {
            unimplemented!()
        }

        fn num_rows(&self) -> u64 {
            self.row_ids.iter().map(|ids| ids.len() as u64).sum()
        }

        fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
            Box::new(self.row_ids.iter().flatten())
        }

        async fn remap(&mut self, _mapping: &RowAddrRemap) -> Result<()> {
            Ok(())
        }

        async fn to_batch_stream(&self, _with_vector: bool) -> Result<SendableRecordBatchStream> {
            unimplemented!()
        }

        fn ivf_model(&self) -> &lance_index::vector::ivf::storage::IvfModel {
            unimplemented!()
        }

        fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
            unimplemented!()
        }

        fn partition_size(&self, _part_id: usize) -> usize {
            unimplemented!()
        }

        fn sub_index_type(&self) -> (SubIndexType, QuantizationType) {
            match self.kind {
                PreparedIndexKind::Flat => (SubIndexType::Flat, QuantizationType::Flat),
                PreparedIndexKind::Product => (SubIndexType::Flat, QuantizationType::Product),
                PreparedIndexKind::Hnsw => (SubIndexType::Hnsw, QuantizationType::Flat),
                PreparedIndexKind::Legacy => panic!("legacy sub-index metadata is unavailable"),
            }
        }

        fn metric_type(&self) -> DistanceType {
            self.metric
        }
    }

    pub(super) async fn empty_prefilter() -> Arc<DatasetPreFilter> {
        prefilter_with_mask(None).await
    }

    pub(super) async fn prefilter_with_mask(mask: Option<RowAddrMask>) -> Arc<DatasetPreFilter> {
        static NEXT_PREFILTER_DATASET_ID: AtomicUsize = AtomicUsize::new(0);
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let uri = format!(
            "memory://sequential-prefilter-{}",
            NEXT_PREFILTER_DATASET_ID.fetch_add(1, Ordering::Relaxed)
        );
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
                &uri,
                None,
            )
            .await
            .unwrap(),
        );
        let mut indexed_fragments = RoaringBitmap::new();
        for fragment in dataset.manifest.fragments.iter() {
            indexed_fragments.insert(fragment.id as u32);
        }
        let index = IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            fields: vec![],
            covering_fields: vec![],
            name: "test".to_string(),
            dataset_version: 1,
            fragment_bitmap: Some(indexed_fragments),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let mut prefilter = DatasetPreFilter::new(dataset, &[index], None);
        if let Some(mask) = mask {
            prefilter = prefilter.with_overlay_block(mask);
        }
        let prefilter = Arc::new(prefilter);
        prefilter.wait_for_ready().await.unwrap();
        prefilter
    }

    #[rstest]
    #[case::indices_first(false)]
    #[case::offsets_first(true)]
    #[tokio::test]
    async fn test_segment_prepared_mask_preserves_ownership_and_offsets(
        #[case] offsets_first: bool,
    ) {
        let selected = (0..70000_u64)
            .filter(|row| row % 3 == 0)
            .collect::<RowAddrTreeMap>();
        for query_mask in [
            RowAddrMask::from_allowed(selected.clone()),
            RowAddrMask::from_block(selected),
        ] {
            let base = prefilter_with_mask(Some(query_mask)).await;
            let mut rows = (0..70000_u64).rev().collect::<Vec<_>>();
            rows.extend([3, 7, u64::MAX, 3_u64 << 32]);
            let mut offsets = vec![u32::MAX];
            base.filter_row_offsets_into(&rows[..8], &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&offset| u64::from(offset))
                    .collect::<Vec<_>>(),
                base.mask().selected_indices(rows[..8].iter())
            );
            base.filter_row_offsets_into(&rows, &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&offset| u64::from(offset))
                    .collect::<Vec<_>>(),
                base.mask().selected_indices(rows.iter())
            );
            assert_eq!(
                base.filter_row_ids(Box::new(rows.iter())),
                base.mask().selected_indices(rows.iter())
            );
            let ownership = Arc::new(RowAddrMask::from_block([3, 4, 6, 7].into_iter().collect()));
            let filter = SegmentPreFilter::new(base, ownership);
            filter.wait_for_ready().await.unwrap();
            let expected = filter.mask().selected_indices(rows.iter());
            assert_eq!(
                filter.filter_row_ids(Box::new(rows[..8].iter())),
                filter.mask().selected_indices(rows[..8].iter())
            );
            let mut offsets = vec![u32::MAX];
            filter.filter_row_offsets_into(&rows[..8], &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&offset| u64::from(offset))
                    .collect::<Vec<_>>(),
                filter.mask().selected_indices(rows[..8].iter())
            );
            assert!(filter.lookup_mask.get().is_none());
            if offsets_first {
                filter.filter_row_offsets_into(&rows, &mut offsets);
                assert_eq!(
                    offsets
                        .iter()
                        .map(|&offset| u64::from(offset))
                        .collect::<Vec<_>>(),
                    expected
                );
                assert!(filter.lookup_mask.get().is_some());
            }
            assert_eq!(filter.filter_row_ids(Box::new(rows.iter())), expected);
            assert!(filter.lookup_mask.get().is_some());
            filter.filter_row_offsets_into(&rows, &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&offset| u64::from(offset))
                    .collect::<Vec<_>>(),
                expected
            );
            filter.filter_row_offsets_into(&[], &mut offsets);
            assert!(offsets.is_empty());
            assert_eq!(
                filter.filter_row_ids(Box::new(rows[..8].iter())),
                filter.mask().selected_indices(rows[..8].iter())
            );
            assert!(!filter.needs_partition_row_ids());
        }
    }

    #[tokio::test]
    async fn test_segment_prepared_mask_skips_large_domain() {
        let (mask, probes) = crate::index::prefilter::lookup::tests::broad_mask_and_probes();
        let base = prefilter_with_mask(Some(mask.as_ref().clone())).await;
        let filter = SegmentPreFilter::new(base, Arc::new(RowAddrMask::all_rows()));
        filter.wait_for_ready().await.unwrap();
        let mask = filter.mask();
        let mut offsets = Vec::new();
        for probe in &probes {
            filter.filter_row_offsets_into(probe, &mut offsets);
            assert_eq!(
                offsets
                    .iter()
                    .map(|&row| u64::from(row))
                    .collect::<Vec<_>>(),
                mask.selected_indices(probe.iter())
            );
            assert_eq!(
                filter.filter_row_ids(Box::new(probe.iter())),
                mask.selected_indices(probe.iter())
            );
        }
        assert!(Arc::ptr_eq(
            filter.lookup_mask.get().unwrap().original_mask().unwrap(),
            &mask
        ));
    }

    #[tokio::test]
    async fn test_append_only_deltas_keep_empty_prefilter_fast_path() {
        let first = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(4)),
            )
            .into_reader_rows(RowCount::from(20), BatchCount::from(1));
        let first_schema = first.schema();
        let mut dataset = Dataset::write(first, "memory://", None).await.unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_owned()),
                &VectorIndexParams::ivf_flat(1, DistanceType::L2),
                true,
            )
            .await
            .unwrap();
        let first_index = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let first_version = dataset.manifest.version;
        let first_fragments = dataset.table_state.fragment_bitmap.as_ref().clone();
        let field_id = dataset.schema().field("vector").unwrap().id;

        let second = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(4)),
            )
            .into_reader_rows(RowCount::from(20), BatchCount::from(1));
        assert_eq!(second.schema(), first_schema);
        dataset.append(second, None).await.unwrap();
        let appended_fragments = dataset.table_state.fragment_bitmap.as_ref() - &first_fragments;
        let dataset = Arc::new(dataset);
        let old_segment = IndexMetadata {
            uuid: first_index[0].uuid,
            fields: vec![field_id],
            covering_fields: vec![],
            name: "vector_idx".to_string(),
            dataset_version: first_version,
            fragment_bitmap: Some(first_fragments.clone()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let new_segment = IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![field_id],
            covering_fields: vec![],
            name: "vector_idx".to_string(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(appended_fragments.clone()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        assert!(
            !appended_fragments.is_empty(),
            "the append fixture must create at least one new fragment"
        );
        let base = Arc::new(DatasetPreFilter::new(
            dataset.clone(),
            &[old_segment.clone(), new_segment.clone()],
            None,
        ));
        base.wait_for_ready().await.unwrap();
        assert!(base.is_empty(), "the combined delta coverage is unfiltered");
        let segment_prefilter = prefilter_for_segment(dataset.clone(), &old_segment, base)
            .await
            .unwrap();
        segment_prefilter.wait_for_ready().await.unwrap();

        // The ownership mask is derived from the manifest, so the same segment at
        // the same version serves the cached entry instead of walking the fragments.
        let first_mask = segment_ownership_mask(&dataset, &old_segment)
            .await
            .unwrap()
            .expect("a segment that owns a subset of the fragments is restricted");
        let second_mask = segment_ownership_mask(&dataset, &old_segment)
            .await
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&first_mask, &second_mask));
        let cached_mask = dataset
            .index_cache
            .get_with_key(&SegmentOwnershipMaskKey {
                uuid: &old_segment.uuid,
                version: dataset.manifest.version,
                store_identity: &dataset.table_state.storage.store_prefix,
                e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
            })
            .await
            .expect("the ownership mask is cached under the segment's key");
        assert!(Arc::ptr_eq(
            &first_mask,
            cached_mask.as_ref().as_ref().unwrap()
        ));
        // The base only removes deleted rows (none here), so the segment reuses its
        // ownership mask instead of intersecting a copy of the dataset-wide mask.
        assert!(Arc::ptr_eq(&segment_prefilter.mask(), &first_mask));

        assert!(
            !segment_prefilter.is_empty(),
            "the segment ownership restriction is not globally empty"
        );
        assert!(segment_prefilter.needs_partition_row_ids());
        let old_partition_rows = first_fragments
            .iter()
            .flat_map(|fragment_id| {
                (0..20_u64).map(move |offset| (u64::from(fragment_id) << 32) | offset)
            })
            .collect::<RowAddrTreeMap>();
        assert!(
            segment_prefilter.is_empty_for(&old_partition_rows),
            "an append-only segment must preserve the unfiltered partition fast path"
        );
        let old_fragment_id = first_fragments.iter().next().unwrap();
        let mut rows_past_fragment_end = old_partition_rows.clone();
        rows_past_fragment_end.insert((u64::from(old_fragment_id) << 32) | 20);
        assert!(
            !segment_prefilter.is_empty_for(&rows_past_fragment_end),
            "even owned fragments are bounded by their current physical row count"
        );

        // A scan that selects only the old segment builds its base from that segment's
        // fragments alone. The base then restricts rows to those fragments and is no
        // longer empty, but every row of the segment's partition still passes, so the
        // partition must keep the fast path (#11166).
        let single_segment_base = Arc::new(DatasetPreFilter::new(
            dataset.clone(),
            std::slice::from_ref(&old_segment),
            None,
        ));
        single_segment_base.wait_for_ready().await.unwrap();
        assert!(
            !single_segment_base.is_empty(),
            "one selected segment restricts the base to its fragments"
        );
        let single_segment_prefilter =
            prefilter_for_segment(dataset.clone(), &old_segment, single_segment_base)
                .await
                .unwrap();
        single_segment_prefilter.wait_for_ready().await.unwrap();
        assert!(single_segment_prefilter.needs_partition_row_ids());
        assert!(
            single_segment_prefilter.is_empty_for(&old_partition_rows),
            "a segment-scoped scan must keep the unfiltered partition fast path"
        );
        let appended_partition_rows = appended_fragments
            .iter()
            .flat_map(|fragment_id| {
                (0..20_u64).map(move |offset| (u64::from(fragment_id) << 32) | offset)
            })
            .collect::<RowAddrTreeMap>();
        assert!(
            !single_segment_prefilter.is_empty_for(&appended_partition_rows),
            "rows outside the segment's fragments must still be filtered"
        );

        let appended_fragment_id = appended_fragments.iter().next().unwrap();
        let mut rows_with_unowned_entry = old_partition_rows;
        rows_with_unowned_entry.insert(u64::from(appended_fragment_id) << 32);
        assert!(!segment_prefilter.is_empty_for(&rows_with_unowned_entry));

        let index = dataset
            .open_vector_index(
                "vector",
                &old_segment.uuid,
                &lance_index::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let batch_query = Query {
            column: "vector".to_owned(),
            key: Arc::new(Float32Array::from(vec![
                0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            ])),
            k: 5,
            ..base_query()
        };
        let partition = Arc::new(UInt32Array::from(vec![0]));
        let centroid_dist = Arc::new(Float32Array::from(vec![0.0]));
        let partitions = vec![partition; 2];
        let centroid_dists = vec![centroid_dist; 2];
        let unfiltered = index
            .clone()
            .search_partitions_batch(
                batch_query.clone(),
                partitions.clone(),
                centroid_dists.clone(),
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(lance_index::metrics::NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let owned = index
            .search_partitions_batch(
                batch_query,
                partitions,
                centroid_dists,
                segment_prefilter,
                Arc::new(lance_index::metrics::NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(owned, unfiltered);
        assert!(owned.iter().all(|batch| batch.num_rows() == 5));

        let mut retired = dataset.as_ref().clone();
        retired.delete("_rowid < 4294967296").await.unwrap();
        let deleted_row = u64::from(appended_fragment_id) << 32;
        retired
            .delete(&format!("_rowid = {deleted_row}"))
            .await
            .unwrap();
        let retired = Arc::new(retired);
        let retired_base = Arc::new(DatasetPreFilter::new(
            retired.clone(),
            std::slice::from_ref(&new_segment),
            None,
        ));
        retired_base.wait_for_ready().await.unwrap();
        assert!(!retired_base.is_empty());
        assert!(retired_base.only_deletions());
        let retired_segment = prefilter_for_segment(retired, &new_segment, retired_base)
            .await
            .unwrap();
        retired_segment.wait_for_ready().await.unwrap();
        let live_rows = (1..20_u64)
            .map(|offset| deleted_row | offset)
            .collect::<RowAddrTreeMap>();
        assert!(retired_segment.needs_partition_row_ids());
        assert!(retired_segment.is_empty_for(&live_rows));
        let live_ids = (1..20_u64)
            .map(|offset| deleted_row | offset)
            .collect::<Vec<_>>();
        assert_eq!(
            retired_segment.filter_row_ids(Box::new(live_ids.iter())),
            (0..live_ids.len() as u64).collect::<Vec<_>>()
        );
        let mut stale_rows = live_rows;
        stale_rows.insert(deleted_row);
        assert!(!retired_segment.is_empty_for(&stale_rows));
        stale_rows.insert(0);
        assert!(!retired_segment.is_empty_for(&stale_rows));

        let ordinary_base = Arc::new(
            DatasetPreFilter::new(dataset, &[old_segment, new_segment], None)
                .with_overlay_block(RowAddrMask::allow_nothing()),
        );
        let ordinary_segment =
            SegmentPreFilter::new(ordinary_base, Arc::new(RowAddrMask::all_rows()));
        assert!(
            !ordinary_segment.needs_partition_row_ids(),
            "a user filter cannot take the no-filter fast path, so partition coverage is unused"
        );
    }

    /// Rows of `fragment_id` in the space the ownership mask is built in: row
    /// addresses, or row ids on a stable-row-id dataset where each fragment of
    /// the fixture holds 20 consecutive ids.
    fn fixture_rows(fragment_id: u32, stable_row_ids: bool) -> impl Iterator<Item = u64> {
        (0..20_u64).map(move |offset| {
            if stable_row_ids {
                u64::from(fragment_id) * 20 + offset
            } else {
                (u64::from(fragment_id) << 32) | offset
            }
        })
    }

    #[rstest]
    #[case::row_addresses(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn test_segment_ownership_mask_follows_dataset_version(#[case] stable_row_ids: bool) {
        let vectors = || {
            lance_datagen::gen_batch()
                .col(
                    "vector",
                    array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(4)),
                )
                .into_reader_rows(RowCount::from(20), BatchCount::from(1))
        };
        let params = WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        };
        let dataset = Dataset::write(vectors(), "memory://", Some(params))
            .await
            .unwrap();
        let first_fragments = dataset.table_state.fragment_bitmap.as_ref().clone();
        let segment = IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![dataset.schema().field("vector").unwrap().id],
            covering_fields: vec![],
            name: "vector_idx".to_string(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(first_fragments.clone()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        fn key<'a>(
            segment: &'a IndexMetadata,
            dataset: &'a Dataset,
        ) -> SegmentOwnershipMaskKey<'a> {
            SegmentOwnershipMaskKey {
                uuid: &segment.uuid,
                version: dataset.manifest.version,
                store_identity: &dataset.table_state.storage.store_prefix,
                e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
            }
        }

        // A segment that owns every fragment needs no restriction, and that
        // answer is cached like a mask is: deciding it also walks every fragment.
        let dataset = Arc::new(dataset);
        assert!(
            segment_ownership_mask(&dataset, &segment)
                .await
                .unwrap()
                .is_none()
        );
        let cached = dataset
            .index_cache
            .get_with_key(&key(&segment, &dataset))
            .await
            .expect("the no-restriction answer is cached");
        assert!(cached.is_none());

        // An append makes a new version with a fragment the segment does not own.
        let mut appended = (*dataset).clone();
        appended.append(vectors(), None).await.unwrap();
        let appended = Arc::new(appended);
        let new_fragment = (appended.table_state.fragment_bitmap.as_ref() - &first_fragments)
            .iter()
            .next()
            .unwrap();
        let mask = segment_ownership_mask(&appended, &segment)
            .await
            .unwrap()
            .expect("the new version restricts the segment to the fragments it owns");
        let owned_fragment = first_fragments.iter().next().unwrap();
        assert!(fixture_rows(owned_fragment, stable_row_ids).all(|row| mask.selected(row)));
        assert!(fixture_rows(new_fragment, stable_row_ids).all(|row| !mask.selected(row)));
        let cached = appended
            .index_cache
            .get_with_key(&key(&segment, &appended))
            .await
            .expect("the mask is cached under the new version's key");
        assert!(Arc::ptr_eq(&mask, cached.as_ref().as_ref().unwrap()));

        // The old version keeps its own entry.
        let stale = dataset
            .index_cache
            .get_with_key(&key(&segment, &dataset))
            .await
            .unwrap();
        assert!(stale.is_none());
    }

    pub(super) fn prepared_metrics() -> Arc<AnnIndexMetrics> {
        Arc::new(AnnIndexMetrics::new(&ExecutionPlanMetricsSet::new(), 0))
    }

    pub(super) type PreparedIndexState = (
        Arc<dyn VectorIndex>,
        Arc<Mutex<Vec<usize>>>,
        Arc<Mutex<Vec<usize>>>,
        Arc<Mutex<Vec<String>>>,
    );

    /// One partition per row id, each returning that single row.
    fn prepared_index(row_ids: Vec<u64>) -> PreparedIndexState {
        prepared_index_multi(row_ids.into_iter().map(|row_id| vec![row_id]).collect())
    }

    /// One partition per entry, each returning the rows in that entry.
    pub(super) fn prepared_index_multi(row_ids: Vec<Vec<u64>>) -> PreparedIndexState {
        let prepared_partitions = Arc::new(Mutex::new(Vec::new()));
        let searched_partitions = Arc::new(Mutex::new(Vec::new()));
        let search_threads = Arc::new(Mutex::new(Vec::new()));
        let index: Arc<dyn VectorIndex> = Arc::new(PreparedThreadCapturingIndex {
            metric: DistanceType::L2,
            kind: PreparedIndexKind::Flat,
            prepared_partitions: prepared_partitions.clone(),
            searched_partitions: searched_partitions.clone(),
            search_threads: search_threads.clone(),
            row_ids,
            batch_sizes: Arc::default(),
        });
        (
            index,
            prepared_partitions,
            searched_partitions,
            search_threads,
        )
    }

    #[rstest]
    #[case::l2("l2", true)]
    #[case::cosine("cosine", true)]
    #[case::dot("dot", true)]
    #[case::fixed_dot("fixed_dot", false)]
    #[case::bounded_dot("bounded_dot", true)]
    #[case::bounded_cosine("bounded_cosine", true)]
    #[case::extrapolated_dot("extrapolated_dot", true)]
    #[case::hamming("hamming", false)]
    #[case::float16_query("f16", true)]
    #[case::float64_query("query_f64", true)]
    #[case::int8_query("int8", true)]
    #[case::null_query("null", true)]
    #[case::nan_query("nan", true)]
    #[case::infinite_query("infinite", true)]
    #[case::negative_infinite_query("negative_infinite", true)]
    #[case::multivector("multi", true)]
    #[case::product("product", true)]
    #[case::hnsw("hnsw", true)]
    #[case::legacy("legacy", true)]
    #[case::bounded("bounded", true)]
    #[case::fixed("fixed", false)]
    #[case::extrapolated("extrapolated", true)]
    #[case::refine("refine", true)]
    fn test_auto_policy_gates_before_reading_experimental_config(
        #[case] scenario: &str,
        #[case] reads_config: bool,
        #[values(1, 100, 101, 200, 500, 1000, 1001, 10_000, 10_001, 100_000)] k: usize,
    ) {
        let mut query = base_query();
        query.k = if matches!(scenario, "extrapolated" | "extrapolated_dot") {
            100_001
        } else {
            k
        };
        query.key = match scenario {
            "f16" => Arc::new(arrow_array::Float16Array::from(vec![half::f16::ZERO])),
            "query_f64" => Arc::new(arrow_array::Float64Array::from(vec![0.0])),
            "int8" => Arc::new(arrow_array::Int8Array::from(vec![0])),
            "null" => Arc::new(Float32Array::from(vec![None::<f32>])),
            "nan" => Arc::new(Float32Array::from(vec![f32::NAN])),
            "infinite" => Arc::new(Float32Array::from(vec![f32::INFINITY])),
            "negative_infinite" => Arc::new(Float32Array::from(vec![f32::NEG_INFINITY])),
            "multi" => Arc::new(Float32Array::from(vec![0.0, 1.0])),
            _ => Arc::new(Float32Array::from(vec![0.0])),
        };
        if matches!(scenario, "bounded" | "bounded_dot" | "bounded_cosine") {
            query.maximum_nprobes = Some(2);
        } else if matches!(scenario, "fixed" | "fixed_dot") {
            query.maximum_nprobes = Some(query.minimum_nprobes);
        }
        if scenario == "refine" {
            query.refine_factor = Some(2);
        }
        let index = PreparedThreadCapturingIndex {
            metric: match scenario {
                "cosine" | "bounded_cosine" => DistanceType::Cosine,
                "dot" | "fixed_dot" | "bounded_dot" | "extrapolated_dot" => DistanceType::Dot,
                "hamming" => DistanceType::Hamming,
                _ => DistanceType::L2,
            },
            kind: match scenario {
                "product" => PreparedIndexKind::Product,
                "hnsw" => PreparedIndexKind::Hnsw,
                "legacy" => PreparedIndexKind::Legacy,
                _ => PreparedIndexKind::Flat,
            },
            prepared_partitions: Arc::default(),
            searched_partitions: Arc::default(),
            search_threads: Arc::default(),
            row_ids: vec![vec![1], vec![2]],
            batch_sizes: Arc::default(),
        };
        let mut called = false;
        let result = AutoProbePolicy::select_with_config(&query, &index, |_, _| {
            called = true;
            Err(DataFusionError::Execution(
                "invalid LANCE_AUTO_PROBE_MARGIN".to_owned(),
            ))
        });
        assert_eq!(called, reads_config);
        if reads_config {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("LANCE_AUTO_PROBE_MARGIN")
            );
        } else {
            assert_eq!(
                result.unwrap(),
                if matches!(scenario, "fixed" | "fixed_dot") {
                    AutoProbePolicy::Fixed
                } else {
                    AutoProbePolicy::Legacy
                }
            );
        }
    }

    #[tokio::test]
    async fn test_find_partitions_runs_on_cpu_runtime() {
        let thread_name = Arc::new(Mutex::new(None));
        let index: Arc<dyn VectorIndex> = Arc::new(ThreadCapturingIndex {
            thread_name: thread_name.clone(),
            row_ids: Vec::new(),
            num_partitions: INLINE_FIND_PARTITIONS_ELEMENTS + 1,
        });

        let (_partitions, _distances) = find_partitions_on_cpu(index, base_query()).await.unwrap();

        let thread_name = thread_name.lock().unwrap().clone().unwrap();
        assert!(
            thread_name.contains("lance-cpu"),
            "expected find_partitions to run on the dedicated cpu runtime, got thread {thread_name}",
        );
    }

    // Batch analogue of `test_find_partitions_runs_on_cpu_runtime`: the batch
    // node's per-query centroid ranking multiplies the CPU cost, so it must also
    // run on the dedicated cpu runtime rather than a Tokio async worker.
    #[tokio::test]
    async fn test_find_partitions_batch_runs_on_cpu_runtime() {
        let thread_name = Arc::new(Mutex::new(None));
        let index: Arc<dyn VectorIndex> = Arc::new(ThreadCapturingIndex {
            thread_name: thread_name.clone(),
            row_ids: Vec::new(),
            num_partitions: 1,
        });

        // Two query vectors of dim 1 concatenated into one key.
        let mut query = base_query();
        query.key = Arc::new(Float32Array::from(vec![0.0f32, 1.0f32]));
        let prefilter = empty_prefilter().await;
        let plans = batch_probe::plan_batch_probes(
            index,
            query,
            2,
            1,
            prefilter.as_ref(),
            prefilter.as_ref(),
        )
        .await
        .unwrap();
        assert_eq!(plans.len(), 2, "one probe plan per query");

        let thread_name = thread_name.lock().unwrap().clone().unwrap();
        assert!(
            thread_name.contains("lance-cpu"),
            "expected batch find_partitions to run on the dedicated cpu runtime, got thread {thread_name}",
        );
    }

    // All partitions fit in a single search batch, so they are searched in one
    // `spawn_cpu` dispatch and therefore share one cpu thread. The partition count
    // adapts to the configured batch size so the single-batch property holds under
    // any valid `LANCE_IVF_STREAMING_SEARCH_BATCH_SIZE`, including 1.
    #[tokio::test]
    async fn test_sequential_initial_search_prepares_all_then_searches_on_one_cpu_thread() {
        let num_partitions = 3.min(*STREAMING_SEARCH_BATCH_SIZE);
        let row_ids = (0..num_partitions).map(|i| 10 + i as u64).collect();
        let (index, prepared_partitions, searched_partitions, search_threads) =
            prepared_index(row_ids);
        let mut query = base_query();
        query.minimum_nprobes = num_partitions;
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

        let partition_idx = (0..num_partitions as u32).collect::<Vec<_>>();
        let q_c_dists = (0..num_partitions)
            .map(|i| i as f32 * 0.1)
            .collect::<Vec<_>>();
        let batches = ANNIvfSubIndexExec::initial_search(
            index,
            query,
            Arc::new(UInt32Array::from(partition_idx)),
            Arc::new(Float32Array::from(q_c_dists)),
            empty_prefilter().await,
            prepared_metrics(),
            state,
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        let expected: Vec<usize> = (0..num_partitions).collect();
        assert_eq!(batches.len(), num_partitions);
        assert_eq!(*prepared_partitions.lock().unwrap(), expected);
        assert_eq!(*searched_partitions.lock().unwrap(), expected);
        let search_threads = search_threads.lock().unwrap().clone();
        assert_eq!(search_threads.len(), num_partitions);
        assert!(
            search_threads.iter().all(|name| name.contains("lance-cpu")),
            "expected prepared searches to run on the cpu runtime, got threads {search_threads:?}",
        );
        assert!(
            search_threads.iter().all(|name| name == &search_threads[0]),
            "expected all prepared searches to reuse one cpu thread, got threads {search_threads:?}",
        );
    }

    // Regression guard for the batched streaming search (#7642): with more partitions
    // than a single batch, the search spans multiple `spawn_cpu` dispatches. Verify that
    // every partition is still prepared and searched in order across the batch boundary,
    // and that all search work stays on the cpu runtime.
    //
    // Note: this does not reproduce the single-thread-pool deadlock the async recv/send
    // fixes -- that requires a 1-thread CPU pool, which is a process-global singleton and
    // impractical to force in a unit test (same limitation noted for the #7423 fix).
    #[tokio::test]
    async fn test_sequential_search_spans_multiple_cpu_batches() {
        let num_partitions = *STREAMING_SEARCH_BATCH_SIZE + 3;
        let row_ids = (0..num_partitions).map(|i| i as u64 * 10).collect();
        let (index, prepared_partitions, searched_partitions, search_threads) =
            prepared_index(row_ids);
        let mut query = base_query();
        query.minimum_nprobes = num_partitions;
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

        let partition_idx = (0..num_partitions as u32).collect::<Vec<_>>();
        let q_c_dists = (0..num_partitions).map(|i| i as f32).collect::<Vec<_>>();
        let batches = ANNIvfSubIndexExec::initial_search(
            index,
            query,
            Arc::new(UInt32Array::from(partition_idx.clone())),
            Arc::new(Float32Array::from(q_c_dists)),
            empty_prefilter().await,
            prepared_metrics(),
            state,
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        let expected: Vec<usize> = (0..num_partitions).collect();
        assert_eq!(batches.len(), num_partitions);
        assert_eq!(*prepared_partitions.lock().unwrap(), expected);
        assert_eq!(*searched_partitions.lock().unwrap(), expected);
        let search_threads = search_threads.lock().unwrap().clone();
        assert_eq!(search_threads.len(), num_partitions);
        assert!(
            search_threads.iter().all(|name| name.contains("lance-cpu")),
            "expected prepared searches to run on the cpu runtime, got threads {search_threads:?}",
        );
    }

    #[rstest]
    #[case::uncapped(false)]
    #[case::auto_initial_cap(true)]
    #[tokio::test]
    async fn test_sequential_late_search_prepares_all_then_stops_search_early(
        #[case] has_auto_cap: bool,
    ) {
        let (index, prepared_partitions, searched_partitions, _search_threads) =
            prepared_index(vec![21, 22, 23]);
        let mut query = base_query();
        query.k = 2;
        query.minimum_nprobes = 0;
        query.maximum_nprobes = Some(3);
        if has_auto_cap {
            AutoProbeConfig {
                min_initial_nprobes: 1,
                margin: 80.0,
                max_initial_nprobes: Some(1),
            }
            .apply(&mut query, &[0.1, 0.2, 0.3], DistanceType::L2);
            assert_eq!(query.minimum_nprobes, 1);
            assert_eq!(query.maximum_nprobes, Some(3));
        }
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        state.record_batch(
            &RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![
                    Arc::new(Float32Array::from(vec![0.0])),
                    Arc::new(UInt64Array::from(vec![999])),
                ],
            )
            .unwrap(),
        );

        let prefilter = empty_prefilter().await;
        let batches = ANNIvfSubIndexExec::late_search(
            index,
            query,
            Arc::new(UInt32Array::from(vec![0, 1, 2])),
            Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3])),
            prefilter.clone(),
            prefilter,
            prepared_metrics(),
            state.clone(),
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        assert_eq!(batches.len(), 1);
        let first_late_partition = usize::from(has_auto_cap);
        assert_eq!(
            *prepared_partitions.lock().unwrap(),
            (first_late_partition..3).collect::<Vec<_>>()
        );
        assert_eq!(
            *searched_partitions.lock().unwrap(),
            vec![first_late_partition]
        );
        assert_eq!(state.num_results_found.load(Ordering::Relaxed), 2);
    }

    fn row_ids_of(batches: &[RecordBatch]) -> Vec<u64> {
        batches
            .iter()
            .flat_map(|batch| {
                batch[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn dists_of(batches: &[RecordBatch]) -> Vec<f32> {
        batches
            .iter()
            .flat_map(|batch| {
                batch[DIST_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// A probe can reach a row whose fragment the segment no longer owns. Such a row
    /// must be dropped before the shared accounting sees it: counting it and only
    /// dropping it downstream lets it consume the `k` budget on its own, so the segment
    /// stops probing early and the query returns fewer than `k` current rows.
    ///
    /// Partitions 0 and 2 hold rows this segment no longer owns and 1 and 3 hold rows
    /// it does, so the restriction is exercised in both the initial and the late search.
    /// The two parallelism settings pick different code paths: the sequential one counts
    /// inside the index via `LatePartitionSearchControl`, the parallel one counts in
    /// `search_partition`.
    #[rstest]
    #[tokio::test]
    async fn test_unowned_row_does_not_fill_the_shared_budget(
        #[values(1, 2)] query_parallelism: i32,
    ) {
        // Every partition mixes owned and unowned rows differently: partition 0 loses its
        // first row, partition 1 its last, partition 2 all of them and partition 3 its
        // last, so the restriction has to keep part of a batch rather than all or nothing.
        let (index, prepared_partitions, searched_partitions, _search_threads) =
            prepared_index_multi(vec![vec![21, 22, 24], vec![25, 26], vec![20], vec![23, 27]]);
        let seg_mask = Arc::new(RowAddrMask::from_allowed(
            lance_select::RowAddrTreeMap::from_iter([22u64, 23, 24, 25]),
        ));
        let partitions = Arc::new(UInt32Array::from(vec![0, 1, 2, 3]));
        let q_c_dists = Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3, 0.4]));

        let mut query = base_query();
        query.k = 4;
        query.minimum_nprobes = 2;
        query.maximum_nprobes = Some(4);
        query.query_parallelism = query_parallelism;
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

        let early = ANNIvfSubIndexExec::initial_search(
            index.clone(),
            query.clone(),
            partitions.clone(),
            q_c_dists.clone(),
            empty_prefilter().await,
            prepared_metrics(),
            state.clone(),
            None,
            Some(seg_mask.clone()),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        assert_eq!(
            row_ids_of(&early),
            vec![22, 24, 25],
            "the initial search must emit the owned rows and only those"
        );
        assert_eq!(
            dists_of(&early),
            vec![0.5, 1.0, 1.0],
            "the distance column must stay aligned with the surviving row ids"
        );
        assert_eq!(
            *state.initial_ids.lock().unwrap(),
            vec![22, 24, 25],
            "unowned rows must not take up the initial result budget"
        );

        let prefilter = empty_prefilter().await;
        let late = ANNIvfSubIndexExec::late_search(
            index,
            query,
            partitions,
            q_c_dists,
            prefilter.clone(),
            prefilter,
            prepared_metrics(),
            state.clone(),
            None,
            Some(seg_mask),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        assert_eq!(
            *searched_partitions.lock().unwrap(),
            vec![0, 1, 2, 3],
            "the all-unowned partition 2 must not stop the late search"
        );
        assert_eq!(
            row_ids_of(&late),
            vec![23],
            "the late search must emit only rows the segment owns"
        );
        assert_eq!(
            state.num_results_found.load(Ordering::Relaxed),
            4,
            "only rows that survive the segment restriction may be counted"
        );
        // A parallelism setting the cpu pool cannot honour would silently rerun the
        // sequential path, leaving `search_partition`'s restriction untested.
        let prepared_partitions = prepared_partitions.lock().unwrap();
        if query_parallelism == 1 {
            assert_eq!(*prepared_partitions, vec![0, 1, 2, 3]);
        } else {
            assert!(
                prepared_partitions.is_empty(),
                "the parallel path must not prepare partitions, got {prepared_partitions:?}",
            );
        }
    }

    /// Every fragment the segment used to own now belongs to a newer delta, so it can
    /// never contribute a row nor move the shared budget that ends the late search.
    /// Probing it to `maximum_nprobes` would be pure waste.
    #[tokio::test]
    async fn test_segment_owning_nothing_skips_the_late_search() {
        let (index, _prepared_partitions, searched_partitions, _search_threads) =
            prepared_index(vec![21, 22, 23, 24]);
        let seg_mask = Arc::new(RowAddrMask::from_allowed(
            lance_select::RowAddrTreeMap::new(),
        ));
        let partitions = Arc::new(UInt32Array::from(vec![0, 1, 2, 3]));
        let q_c_dists = Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3, 0.4]));

        let mut query = base_query();
        query.k = 4;
        query.minimum_nprobes = 1;
        query.maximum_nprobes = Some(4);
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

        ANNIvfSubIndexExec::initial_search(
            index.clone(),
            query.clone(),
            partitions.clone(),
            q_c_dists.clone(),
            empty_prefilter().await,
            prepared_metrics(),
            state.clone(),
            None,
            Some(seg_mask.clone()),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        let prefilter = empty_prefilter().await;
        let late = ANNIvfSubIndexExec::late_search(
            index,
            query,
            partitions,
            q_c_dists,
            prefilter.clone(),
            prefilter,
            prepared_metrics(),
            state.clone(),
            None,
            Some(seg_mask),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

        assert!(late.is_empty());
        assert_eq!(
            *searched_partitions.lock().unwrap(),
            vec![0],
            "only the initial probe may run; the late search must not probe at all"
        );
    }

    /// The partitions a selective filter adds are searched even when the first
    /// wave already found `k` rows, since those may not be the nearest matches.
    /// Late search continues after them, and only while rows are missing.
    #[rstest]
    #[case::first_wave_found_k(1, 19..31)]
    #[case::first_wave_found_nothing(0, 19..41)]
    #[tokio::test]
    async fn test_filtered_budget_precedes_late_search(
        #[case] rows_found: usize,
        #[case] expected_partitions: std::ops::Range<usize>,
    ) {
        // All 64 rows are in partition 40.
        let mut row_ids = vec![vec![]; 64];
        row_ids[40] = (0..64).collect();
        let (index, _prepared, searched_partitions, _threads) = prepared_index_multi(row_ids);
        // 2 of 64 rows pass, so k = 1 gets the budget of an unfiltered k = 32. Equal
        // distances select the profile caps: 24 partitions for k = 10 and 38 for
        // k = 100, which interpolate to 31.
        let allowed = [40_u64, 50].iter().collect();
        let prefilter = prefilter_with_mask(Some(RowAddrMask::from_allowed(allowed))).await;
        let mut query = base_query();
        query.k = 1;
        // The budget of the first wave, which did not wait for the prefilter.
        query.minimum_nprobes = 19;
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        state.record_batch(
            &RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![
                    Arc::new(Float32Array::from(vec![0.0; rows_found])),
                    Arc::new(UInt64Array::from(vec![999; rows_found])),
                ],
            )
            .unwrap(),
        );
        ANNIvfSubIndexExec::filtered_search_with_rq_context(
            index,
            Some(64),
            query,
            Arc::new(UInt32Array::from_iter_values(0..64)),
            Arc::new(Float32Array::from(vec![0.1; 64])),
            prefilter.clone(),
            prefilter,
            prepared_metrics(),
            state,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        let mut searched_partitions = searched_partitions.lock().unwrap().clone();
        searched_partitions.sort_unstable();
        assert_eq!(searched_partitions, expected_partitions.collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn test_delta_skipping_late_search_releases_sibling() {
        let prefilter = empty_prefilter().await;
        let state = Arc::new(ANNIvfEarlySearchResults::new(2, 4));

        let (index_a, _prepared_a, searched_a, _threads_a) = prepared_index(vec![21]);
        let mut query_a = base_query();
        query_a.k = 4;
        query_a.minimum_nprobes = 1;
        let delta_a = ANNIvfSubIndexExec::late_search(
            index_a,
            query_a,
            Arc::new(UInt32Array::from(vec![0])),
            Arc::new(Float32Array::from(vec![0.1])),
            prefilter.clone(),
            prefilter.clone(),
            prepared_metrics(),
            state.clone(),
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>();

        let (index_b, _prepared_b, searched_b, _threads_b) = prepared_index(vec![31, 32, 33, 34]);
        let mut query_b = base_query();
        query_b.k = 4;
        query_b.minimum_nprobes = 1;
        query_b.maximum_nprobes = Some(4);
        let delta_b = ANNIvfSubIndexExec::late_search(
            index_b,
            query_b,
            Arc::new(UInt32Array::from(vec![0, 1, 2, 3])),
            Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3, 0.4])),
            prefilter.clone(),
            prefilter,
            prepared_metrics(),
            state,
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>();

        let (result_a, result_b) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            futures::future::join(delta_a, delta_b),
        )
        .await
        .expect("late search deadlocked because one delta skipped the shared barrier");

        result_a.unwrap();
        result_b.unwrap();
        assert!(searched_a.lock().unwrap().is_empty());
        assert!(!searched_b.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn knn_flat_search() {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("key", DataType::Int32, false),
            ArrowField::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    128,
                ),
                true,
            ),
            ArrowField::new("uri", DataType::Utf8, true),
        ]));

        let batches: Vec<RecordBatch> = (0..20)
            .map(|i| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20)),
                        Arc::new(
                            FixedSizeListArray::try_new_from_values(
                                generate_random_array(128 * 20),
                                128,
                            )
                            .unwrap(),
                        ),
                        Arc::new(StringArray::from_iter_values(
                            (i * 20..(i + 1) * 20).map(|i| format!("s3://bucket/file-{}", i)),
                        )),
                    ],
                )
                .unwrap()
            })
            .collect();

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();

        let write_params = WriteParams {
            max_rows_per_file: 40,
            max_rows_per_group: 10,
            ..Default::default()
        };
        let vector_arr = batches[0].column_by_name("vector").unwrap();
        let q = as_fixed_size_list_array(&vector_arr).value(5);

        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
        Dataset::write(reader, test_uri, Some(write_params))
            .await
            .unwrap();

        let dataset = Dataset::open(test_uri).await.unwrap();
        let stream = dataset
            .scan()
            .nearest("vector", q.as_primitive::<Float32Type>(), 10)
            .unwrap()
            .try_into_stream()
            .await
            .unwrap();
        let results = stream.try_collect::<Vec<_>>().await.unwrap();

        assert!(results[0].schema().column_with_name(DIST_COL).is_some());

        assert_eq!(results.len(), 1);

        let stream = dataset.scan().try_into_stream().await.unwrap();
        let all_with_distances = stream
            .and_then(|batch| compute_distance(q.clone(), DistanceType::L2, "vector", batch))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let all_with_distances =
            concat_batches(&results[0].schema(), all_with_distances.iter()).unwrap();
        let dist_arr = all_with_distances.column_by_name(DIST_COL).unwrap();
        let distances = dist_arr.as_primitive::<Float32Type>();
        let indices = sort_to_indices(distances, None, Some(10)).unwrap();
        let expected = take_record_batch(&all_with_distances, &indices).unwrap();
        assert_eq!(expected, results[0]);
    }

    #[test]
    fn test_create_knn_flat() {
        let dim: usize = 128;
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("key", DataType::Int32, false),
            ArrowField::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                true,
            ),
            ArrowField::new("uri", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::new_empty(schema);

        let input: Arc<dyn ExecutionPlan> = Arc::new(TestingExec::new(vec![batch]));

        let idx = KNNVectorDistanceExec::try_new(
            input,
            "vector",
            Arc::new(generate_random_array(dim)),
            DistanceType::L2,
        )
        .unwrap();
        assert_eq!(
            idx.schema().as_ref(),
            &ArrowSchema::new(vec![
                ArrowField::new("key", DataType::Int32, false),
                ArrowField::new(
                    "vector",
                    DataType::FixedSizeList(
                        Arc::new(ArrowField::new("item", DataType::Float32, true)),
                        dim as i32,
                    ),
                    true,
                ),
                ArrowField::new("uri", DataType::Utf8, true),
                ArrowField::new(DIST_COL, DataType::Float32, true),
            ])
        );
    }

    #[test]
    fn test_batch_with_k_rebuilds_the_cut_and_keeps_the_schema() {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    4,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
        ]));
        let batch = RecordBatch::new_empty(schema);
        let input: Arc<dyn ExecutionPlan> = Arc::new(TestingExec::new(vec![batch]));
        let query = Arc::new(Float32Array::from(vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
        ])) as ArrayRef;
        let plan = KNNVectorDistanceExec::try_new_batch(
            input,
            "vec",
            query,
            KnnBatchParams {
                is_batch: true,
                query_count: 2,
                k: 2,
                lower_bound: None,
                upper_bound: None,
                distance_type: DistanceType::L2,
                retain_vector: false,
            },
        )
        .unwrap();

        let widened = plan.with_k(7).unwrap();
        assert_eq!(widened.k, 7);
        assert_eq!(widened.query_count, 2);
        assert!(widened.is_batch);
        assert_eq!(widened.schema(), plan.schema());
        assert_eq!(plan.k, 2, "the original node is left alone");

        assert!(plan.with_k(0).is_err(), "batch k must stay positive");
    }

    #[test]
    fn test_batch_partition_statistics_aligns_with_output_schema() {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            ArrowField::new(
                "vec",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new("item", DataType::Float32, true)),
                    4,
                ),
                true,
            ),
            ROW_ID_FIELD.clone(),
        ]));
        let batch = RecordBatch::new_empty(schema);
        let input: Arc<dyn ExecutionPlan> = Arc::new(TestingExec::new(vec![batch]));
        let query = Arc::new(Float32Array::from(vec![0.0, 1.0, 2.0, 3.0])) as ArrayRef;
        let plan = KNNVectorDistanceExec::try_new_batch(
            input,
            "vec",
            query,
            KnnBatchParams {
                is_batch: true,
                query_count: 1,
                k: 2,
                lower_bound: None,
                upper_bound: None,
                distance_type: DistanceType::L2,
                retain_vector: false,
            },
        )
        .unwrap();
        let stats = StatisticsContext::new()
            .compute(&plan, &StatisticsArgs::new())
            .unwrap();
        assert_eq!(
            stats.column_statistics.len(),
            plan.schema().fields().len(),
            "partition stats must align with output schema"
        );
        let schema = plan.schema();
        let query_index_pos = schema
            .column_with_name(QUERY_INDEX_COL)
            .expect("query_index must exist")
            .0;
        let dist_pos = schema
            .column_with_name(DIST_COL)
            .expect("distance must exist")
            .0;
        assert_eq!(
            stats.column_statistics[query_index_pos],
            ColumnStatistics::default(),
        );
        assert_eq!(
            stats.column_statistics[dist_pos].null_count,
            stats.column_statistics[schema.column_with_name("i").unwrap().0].null_count,
            "distance null-count should be derived from vector/input nullability and remain aligned"
        );
    }

    #[test]
    fn test_remove_vector_from_schema_nested_path() {
        let payload_field = ArrowField::new(
            "payload",
            DataType::Struct(
                vec![
                    ArrowField::new(
                        "vec",
                        DataType::FixedSizeList(
                            Arc::new(ArrowField::new("item", DataType::Float32, true)),
                            4,
                        ),
                        true,
                    ),
                    ArrowField::new("tag", DataType::Utf8, true),
                ]
                .into(),
            ),
            true,
        );
        let schema = ArrowSchema::new(vec![
            ArrowField::new("i", DataType::Int32, true),
            payload_field,
            ROW_ID_FIELD.clone(),
        ]);
        let without_vec =
            KNNVectorDistanceExec::remove_vector_from_schema(&schema, "payload.vec").unwrap();
        let payload = without_vec.field_with_name("payload").unwrap();
        let DataType::Struct(children) = payload.data_type() else {
            panic!("payload should remain struct");
        };
        assert!(children.iter().all(|f| f.name() != "vec"));
        assert!(children.iter().any(|f| f.name() == "tag"));
    }

    #[test]
    fn test_take_vector_row_copies_single_row() {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..12).map(|v| v as f32).collect::<Vec<_>>()),
            4,
        )
        .unwrap();
        let row = KNNVectorDistanceExec::take_vector_row(&vectors, 2).unwrap();
        assert_eq!(row.len(), 1);
        assert_eq!(
            row.to_data().offset(),
            0,
            "take/copy should not retain row offset into the full input buffer"
        );
    }

    #[test]
    fn test_resolve_vector_column_supports_escaped_nested_path() {
        let vec_field = ArrowField::new(
            "vec.with.dot",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        );
        let payload_field = ArrowField::new(
            "payload",
            DataType::Struct(vec![vec_field.clone()].into()),
            true,
        );
        let schema = Arc::new(ArrowSchema::new(vec![payload_field]));
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..8).map(|v| v as f32).collect::<Vec<_>>()),
            4,
        )
        .unwrap();
        let payload = StructArray::from(vec![(Arc::new(vec_field), Arc::new(vectors) as ArrayRef)]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(payload)]).unwrap();
        let vector =
            KNNVectorDistanceExec::resolve_vector_column(&batch, "payload.`vec.with.dot`").unwrap();
        assert_eq!(vector.len(), 2);
    }

    #[test]
    fn test_remove_vector_from_batch_nested_keeps_siblings() {
        let vec_field = ArrowField::new(
            "vec.with.dot",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        );
        let tag_field = ArrowField::new("tag", DataType::Utf8, true);
        let payload_field = ArrowField::new(
            "payload",
            DataType::Struct(vec![vec_field.clone(), tag_field.clone()].into()),
            true,
        );
        let schema = Arc::new(ArrowSchema::new(vec![payload_field]));
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..8).map(|v| v as f32).collect::<Vec<_>>()),
            4,
        )
        .unwrap();
        let tags = StringArray::from(vec!["a", "b"]);
        let payload = StructArray::from(vec![
            (Arc::new(vec_field), Arc::new(vectors) as ArrayRef),
            (Arc::new(tag_field), Arc::new(tags) as ArrayRef),
        ]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(payload)]).unwrap();

        let slim =
            KNNVectorDistanceExec::remove_vector_from_batch(&batch, "payload.`vec.with.dot`")
                .unwrap();
        let payload = slim.column_by_name("payload").unwrap().as_struct();
        assert!(payload.column_by_name("vec.with.dot").is_none());
        assert!(payload.column_by_name("tag").is_some());
    }

    #[test]
    fn test_assemble_batch_output_retained_nested_vector_keeps_sibling_values() {
        let vec_field = ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                4,
            ),
            true,
        );
        let tag_field = ArrowField::new("tag", DataType::Utf8, true);
        let payload_field = ArrowField::new(
            "payload",
            DataType::Struct(vec![vec_field.clone(), tag_field.clone()].into()),
            true,
        );
        let schema = Arc::new(ArrowSchema::new(vec![payload_field, ROW_ID_FIELD.clone()]));
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..12).map(|v| v as f32).collect::<Vec<_>>()),
            4,
        )
        .unwrap();
        let tags = StringArray::from(vec!["a", "b", "c"]);
        let payload = StructArray::from(vec![
            (Arc::new(vec_field), Arc::new(vectors) as ArrayRef),
            (Arc::new(tag_field), Arc::new(tags) as ArrayRef),
        ]);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(payload) as ArrayRef,
                Arc::new(UInt64Array::from(vec![10, 11, 12])) as ArrayRef,
            ],
        )
        .unwrap();
        let slim_batch = Arc::new(
            KNNVectorDistanceExec::remove_vector_from_batch(&batch, "payload.vec").unwrap(),
        );
        let vectors = KNNVectorDistanceExec::resolve_vector_column(&batch, "payload.vec").unwrap();
        let results = [2, 0]
            .into_iter()
            .map(|row_index| BatchKnnCandidate {
                query_index: 0,
                distance: row_index as f32,
                row_id: 10 + row_index as u64,
                extra: BatchKnnExtra::WithSlimBatch {
                    slim_batch: Arc::clone(&slim_batch),
                    row_index,
                    vector_row: Some(
                        KNNVectorDistanceExec::take_vector_row(vectors.as_ref(), row_index)
                            .unwrap(),
                    ),
                },
            })
            .collect::<Vec<_>>();

        let output = KNNVectorDistanceExec::assemble_batch_output(
            &results,
            schema.as_ref(),
            "payload.vec",
            true,
        )
        .unwrap();

        let payload = output.column_by_name("payload").unwrap().as_struct();
        let tags = payload.column_by_name("tag").unwrap().as_string::<i32>();
        assert!(tags.is_valid(0));
        assert!(tags.is_valid(1));
        assert_eq!(tags.value(0), "c");
        assert_eq!(tags.value(1), "a");
        let vectors = payload.column_by_name("vec").unwrap();
        assert_eq!(vectors.len(), 2);
    }

    #[tokio::test]
    async fn test_multivector_score() {
        let query = Query {
            column: "vector".to_string(),
            key: Arc::new(generate_random_array(1)),
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::Cosine),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };

        async fn multivector_scoring(
            inputs: Vec<Arc<dyn ExecutionPlan>>,
            query: Query,
        ) -> Result<HashMap<u64, f32>> {
            let ctx = Arc::new(datafusion::execution::context::TaskContext::default());
            let plan = MultivectorScoringExec::try_new(inputs, query.clone())?;
            let batches = plan
                .execute(0, ctx.clone())
                .unwrap()
                .try_collect::<Vec<_>>()
                .await?;
            let mut results = HashMap::new();
            for batch in batches {
                let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
                let dists = batch[DIST_COL].as_primitive::<Float32Type>();
                for (row_id, dist) in row_ids.values().iter().zip(dists.values().iter()) {
                    results.insert(*row_id, *dist);
                }
            }
            Ok(results)
        }

        let batches = (0..3)
            .map(|i| {
                RecordBatch::try_new(
                    KNN_INDEX_SCHEMA.clone(),
                    vec![
                        Arc::new(Float32Array::from(vec![i as f32 + 1.0, i as f32 + 2.0])),
                        Arc::new(UInt64Array::from(vec![i + 1, i + 2])),
                    ],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();

        let mut res: Option<HashMap<_, _>> = None;
        for perm in batches.into_iter().permutations(3) {
            let inputs = perm
                .into_iter()
                .map(|batch| {
                    let input: Arc<dyn ExecutionPlan> = Arc::new(TestingExec::new(vec![batch]));
                    input
                })
                .collect::<Vec<_>>();
            let new_res = multivector_scoring(inputs, query.clone()).await.unwrap();
            assert_eq!(new_res.len(), 4);
            if let Some(res) = &res {
                for (row_id, dist) in new_res.iter() {
                    assert_eq!(res.get(row_id).unwrap(), dist)
                }
            } else {
                res = Some(new_res);
            }
        }

        // A row id repeated across batches of one stream counts once, with its
        // best similarity, and the stream contributes one min_sim.
        let batch_42_best = RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(vec![0.1])),
                Arc::new(UInt64Array::from(vec![42])),
            ],
        )
        .unwrap();
        let batch_42_worse = RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(vec![0.2])),
                Arc::new(UInt64Array::from(vec![42])),
            ],
        )
        .unwrap();
        let batch_99 = RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(vec![0.5])),
                Arc::new(UInt64Array::from(vec![99])),
            ],
        )
        .unwrap();

        // One stream split over two batches: row 42 keeps its best similarity
        // (1.0 - 0.1) instead of accumulating (1.0 - 0.1) + (1.0 - 0.2).
        let one_stream: Arc<dyn ExecutionPlan> = Arc::new(TestingExec::new(vec![
            batch_42_best.clone(),
            batch_42_worse.clone(),
        ]));
        let res = multivector_scoring(vec![one_stream], query.clone())
            .await
            .unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[&42], 1.0f32 - (1.0f32 - 0.1f32));

        // Two streams, the second split over two batches. Row 7 is missing
        // from the second stream, so it is charged that stream's min_sim, which
        // comes from its last batch.
        let batch_42_and_7 = RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(vec![0.1, 0.3])),
                Arc::new(UInt64Array::from(vec![42, 7])),
            ],
        )
        .unwrap();
        let two_streams = vec![
            Arc::new(TestingExec::new(vec![batch_42_and_7])) as Arc<dyn ExecutionPlan>,
            Arc::new(TestingExec::new(vec![batch_42_worse, batch_99])) as Arc<dyn ExecutionPlan>,
        ];
        let res = multivector_scoring(two_streams, query.clone())
            .await
            .unwrap();
        assert_eq!(res.len(), 3);
        assert_eq!(res[&42], 2.0f32 - ((1.0f32 - 0.1f32) + (1.0f32 - 0.2f32)));
        assert_eq!(res[&7], 2.0f32 - ((1.0f32 - 0.3f32) + (1.0f32 - 0.5f32)));
        assert_eq!(res[&99], 2.0f32 - ((1.0f32 - 0.5f32) + (1.0f32 - 0.3f32)));

        let mut bounded_query = query.clone();
        bounded_query.lower_bound = Some(0.25);
        bounded_query.upper_bound = Some(0.75);
        let bounded_plan = MultivectorScoringExec::try_new(vec![], bounded_query.clone()).unwrap();
        assert_eq!(bounded_plan.query().column, bounded_query.column);
        assert_eq!(bounded_plan.query().k, bounded_query.k);
        assert_eq!(bounded_plan.query().lower_bound, Some(0.25));
        assert_eq!(bounded_plan.query().upper_bound, Some(0.75));
    }

    /// The scorer keeps only the first distinct rows of each input, so the sort
    /// below it must survive DataFusion's physical optimizer.
    #[tokio::test]
    async fn test_multivector_scoring_keeps_input_sort_after_optimization() {
        use datafusion::physical_optimizer::PhysicalOptimizerRule;
        use datafusion::physical_optimizer::ensure_requirements::EnsureRequirements;
        use datafusion::physical_plan::sorts::sort::SortExec;

        let batch = RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![
                Arc::new(Float32Array::from(vec![0.9, 0.8, 0.2, 0.1])),
                Arc::new(UInt64Array::from(vec![0, 1, 2, 3])),
            ],
        )
        .unwrap();
        let ordering = [DIST_COL, ROW_ID].map(|name| PhysicalSortExpr {
            expr: datafusion::physical_plan::expressions::col(name, KNN_INDEX_SCHEMA.as_ref())
                .unwrap(),
            options: arrow_schema::SortOptions {
                descending: false,
                nulls_first: false,
            },
        });
        let input = Arc::new(SortExec::new(
            ordering.into(),
            Arc::new(TestingExec::new(vec![batch])),
        ));
        let scorer: Arc<dyn ExecutionPlan> = Arc::new(
            MultivectorScoringExec::try_new(vec![input], base_query())
                .unwrap()
                .with_rows_per_input(2),
        );

        let optimized = EnsureRequirements::new()
            .optimize(scorer.clone(), &Default::default())
            .unwrap();
        for plan in [scorer, optimized] {
            let batches = plan
                .execute(0, SessionContext::new().task_ctx())
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let mut row_ids = batches
                .iter()
                .flat_map(|batch| batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec())
                .collect::<Vec<_>>();
            row_ids.sort_unstable();
            assert_eq!(row_ids, vec![2, 3]);
        }
    }

    /// A test dataset for testing the nprobes parameter.
    ///
    /// The dataset has 100 partitions and filterable columns setup to easily create
    /// filters whose results are spread across the partitions evenly.
    struct NprobesTestFixture {
        dataset: Dataset,
        centroids: Arc<dyn Array>,
        _tmp_dir: TempStrDir,
    }

    impl NprobesTestFixture {
        pub async fn new(num_centroids: usize, num_deltas: usize) -> Self {
            let tempdir = TempStrDir::default();
            let tmppath = tempdir.as_str();

            // We create 100 centroids
            // We generate 10,000 vectors evenly divided (100 vectors per centroid)
            // We assign labels 0..60 to the vectors so each label has ~164 vectors
            //   spread out through all of the centroids
            let centroids = array::cycle_unit_circle(num_centroids as u32)
                .generate_default(RowCount::from(num_centroids as u64))
                .unwrap();

            // Let's not deal with fractions
            assert!(100 % num_deltas == 0, "num_deltas must divide 100");
            let rows_per_frag = 100;
            let num_frags = 100;
            let frags_per_delta = num_frags / num_deltas;

            let batches = lance_datagen::gen_batch()
                .col("vector", array::jitter_centroids(centroids.clone(), 0.0001))
                .col("label", array::cycle::<UInt32Type>(Vec::from_iter(0..61)))
                .col("userid", array::step::<UInt64Type>())
                .into_reader_rows(
                    RowCount::from(rows_per_frag),
                    BatchCount::from(num_frags as u32),
                )
                .collect::<Vec<_>>();
            let schema = batches[0].as_ref().unwrap().schema();

            let mut first = true;
            for batches in batches.chunks(frags_per_delta) {
                let delta_batches = batches
                    .iter()
                    .map(|maybe_batch| Ok(maybe_batch.as_ref().unwrap().clone()))
                    .collect::<Vec<_>>();
                let reader = RecordBatchIterator::new(delta_batches, schema.clone());
                let mut dataset = Dataset::write(
                    reader,
                    tmppath,
                    Some(WriteParams {
                        mode: WriteMode::Append,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();

                let ivf_params = IvfBuildParams::try_with_centroids(
                    num_centroids,
                    Arc::new(centroids.as_fixed_size_list().clone()),
                )
                .unwrap();

                let codebook = array::rand::<Float32Type>()
                    .generate_default(RowCount::from(256 * 2))
                    .unwrap();
                let pq_params = PQBuildParams::with_codebook(2, 8, codebook);
                let index_params =
                    VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf_params, pq_params);

                if first {
                    first = false;
                    dataset
                        .create_index(&["vector"], IndexType::Vector, None, &index_params, false)
                        .await
                        .unwrap();
                } else {
                    dataset
                        .optimize_indices(&OptimizeOptions::append())
                        .await
                        .unwrap();
                }
            }

            let dataset = Dataset::open(tmppath).await.unwrap();
            Self {
                dataset,
                centroids,
                _tmp_dir: tempdir,
            }
        }

        pub fn get_centroid(&self, idx: usize) -> Arc<dyn Array> {
            let centroids = self.centroids.as_fixed_size_list();
            centroids.value(idx).clone()
        }
    }

    #[derive(Default)]
    struct StatsHolder {
        pub collected_stats: Arc<Mutex<Option<ExecutionSummaryCounts>>>,
    }

    impl StatsHolder {
        fn get_setter(&self) -> ExecutionStatsCallback {
            let collected_stats = self.collected_stats.clone();
            Arc::new(move |stats| {
                *collected_stats.lock().unwrap() = Some(stats.clone());
            })
        }

        fn consume(self) -> ExecutionSummaryCounts {
            self.collected_stats.lock().unwrap().take().unwrap()
        }
    }

    fn assert_find_partitions_elapsed_recorded(stats: &ExecutionSummaryCounts) {
        assert!(
            stats
                .all_times
                .get(FIND_PARTITIONS_ELAPSED_METRIC)
                .copied()
                .unwrap_or_default()
                > 0
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_no_max_nprobes(#[values(1, 4)] num_deltas: usize) {
        let fixture = NprobesTestFixture::new(100, num_deltas).await;

        let q = fixture.get_centroid(0);
        let stats_holder = StatsHolder::default();

        let results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 50)
            .unwrap()
            .minimum_nprobes(10)
            .prefilter(true)
            .scan_stats_callback(stats_holder.get_setter())
            .filter("label = 17")
            .unwrap()
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        assert_eq!(results.num_rows(), 50);

        let stats = stats_holder.consume();

        // We should not search _all_ partitions because we should hit 50 results partway
        // through the late search.
        // The exact number here is deterministic but depends on the number of CPUs
        if get_num_compute_intensive_cpus() <= 32 {
            assert!(*stats.all_counts.get(PARTITIONS_SEARCHED_METRIC).unwrap() < 100 * num_deltas);
        }
        assert_find_partitions_elapsed_recorded(&stats);
    }

    /// The ANN operators report the exact index-file I/O performed for a query
    /// (bytes_read / iops), measured only on cache misses.  A cold search loads
    /// partitions from storage and reports non-zero I/O; an immediately
    /// following warm search serves every partition from the index cache and
    /// reports zero -- which is the cache-effectiveness signal the metric adds.
    #[tokio::test]
    async fn test_io_metrics_cold_vs_warm() {
        let fixture = NprobesTestFixture::new(100, 1).await;
        let q = fixture.get_centroid(0);

        let run = |holder: &StatsHolder| {
            let setter = holder.get_setter();
            async {
                fixture
                    .dataset
                    .scan()
                    .nearest("vector", q.as_ref(), 10)
                    .unwrap()
                    .minimum_nprobes(10)
                    .scan_stats_callback(setter)
                    .project(&Vec::<String>::new())
                    .unwrap()
                    .with_row_id()
                    .try_into_batch()
                    .await
                    .unwrap()
            }
        };

        // Cold: a freshly opened dataset has an empty index cache, so the
        // sub-index search must read partitions (and their quantization storage)
        // from disk.  Those reads flow through the per-query I/O sink.
        let cold_holder = StatsHolder::default();
        run(&cold_holder).await;
        let cold = cold_holder.consume();
        assert!(
            cold.parts_loaded > 0,
            "cold search should load partitions, got parts_loaded={}",
            cold.parts_loaded
        );
        assert!(
            cold.bytes_read > 0,
            "cold search should report index-file I/O, got bytes_read={}",
            cold.bytes_read
        );
        assert!(
            cold.iops > 0,
            "cold search should report index-file IOPS, got iops={}",
            cold.iops
        );

        // Warm: the same query on the same dataset finds every partition it
        // needs already cached, so no index-file I/O is performed.
        let warm_holder = StatsHolder::default();
        run(&warm_holder).await;
        let warm = warm_holder.consume();
        assert_eq!(
            warm.parts_loaded, 0,
            "warm search should not reload partitions, got parts_loaded={}",
            warm.parts_loaded
        );
        assert_eq!(
            warm.bytes_read, 0,
            "warm search should report no index-file I/O, got bytes_read={}",
            warm.bytes_read
        );
        // Cache hits eliminate I/O, not query preparation or distance/TopK work.
        for stats in [&cold, &warm] {
            for name in [
                "ANNSubIndexExec_elapsed_compute",
                "index_partition_load_time",
                "index_partition_prepare_time",
                "index_search_time",
                "index_query_prepare_time",
                "index_distance_topk_time",
                "index_result_materialize_time",
            ] {
                assert!(
                    stats.all_times.get(name).is_some_and(|time| *time > 0),
                    "missing timing {name}: {:?}",
                    stats.all_times
                );
            }
            // Small chunks score inline with zero CPU-pool queue wait, so the
            // metric is present even when its duration is 0.
            assert!(
                stats.all_times.contains_key("index_cpu_queue_wait_time"),
                "missing timing index_cpu_queue_wait_time: {:?}",
                stats.all_times
            );
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_partition_prepare_metrics_cold_vs_warm(#[values(false, true)] is_prepared: bool) {
        let fixture = NprobesTestFixture::new(100, 1).await;
        let indices = fixture.dataset.load_indices().await.unwrap();
        let index = fixture
            .dataset
            .open_vector_index(
                "vector",
                &indices[0].uuid,
                &lance_index::metrics::NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let query = Query {
            column: "vector".to_owned(),
            key: fixture.get_centroid(0),
            ..base_query()
        };
        let mut previous = None;
        for is_warm in [false, true] {
            let metrics = ExecutionPlanMetricsSet::new();
            let collector = IndexMetrics::new(&metrics, 0);
            let prefilter = Arc::new(lance_index::prefilter::NoFilter);
            // Call both entry points directly so CPU/session limits cannot silently
            // turn the parallel-path regression into another sequential search.
            let batch = if is_prepared {
                let handle = index
                    .prepare_partition_search(0, &query, prefilter, &collector)
                    .await
                    .unwrap();
                index.search_prepared_partition(handle, &collector).unwrap()
            } else {
                index
                    .search_in_partition(0, &query, prefilter, &collector)
                    .await
                    .unwrap()
            };
            assert_eq!(batch.num_rows(), query.k);
            if let Some(previous) = &previous {
                assert_eq!(&batch, previous);
            }
            previous = Some(batch);
            let timings = metrics.clone_inner();
            let prepare = timings
                .sum_by_name("index_partition_prepare_time")
                .unwrap()
                .as_usize();
            let load = timings
                .sum_by_name("index_partition_load_time")
                .unwrap()
                .as_usize();
            assert!(
                prepare > 0,
                "missing preparation time: prepared={is_prepared}, warm={is_warm}"
            );
            // DataFusion rounds zero-duration updates up to 1ns, so positivity
            // alone cannot detect a missing preparation timer.
            assert!(
                prepare >= load,
                "preparation must include partition loading"
            );
        }
    }

    /// The new I/O metrics must actually surface in `EXPLAIN ANALYZE` text on
    /// the ANN operators: non-zero on a cold query (partition reads on
    /// `ANNSubIndex`, index-open reads on `ANNIvfPartition`) and zero on a warm
    /// query (everything served from the index cache).
    #[tokio::test]
    async fn test_io_metrics_visible_in_explain_analyze() {
        // Returns the value of `metric=` from the analyzed-plan line for `node`.
        fn node_metric<'a>(plan: &'a str, node: &str, metric: &str) -> &'a str {
            let line = plan
                .lines()
                .find(|l| l.trim_start().starts_with(node))
                .unwrap_or_else(|| panic!("plan missing node {node}:\n{plan}"));
            let after = line
                .split_once(&format!("{metric}="))
                .unwrap_or_else(|| panic!("node {node} line missing {metric}=:\n{line}"))
                .1;
            after.split([',', ']']).next().unwrap().trim()
        }

        let fixture = NprobesTestFixture::new(100, 1).await;
        let q = fixture.get_centroid(0);

        // Cold: a freshly opened dataset must show real index-file I/O.
        let cold = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 10)
            .unwrap()
            .minimum_nprobes(10)
            .analyze_plan()
            .await
            .unwrap();
        // Sub-index partition reads.
        assert_ne!(node_metric(&cold, "ANNSubIndex", "bytes_read"), "0");
        assert_ne!(node_metric(&cold, "ANNSubIndex", "iops"), "0");
        // Index-open reads (centroids/metadata) now attributed to the partition
        // operator -- the value this part of the change adds.
        assert_ne!(node_metric(&cold, "ANNIvfPartition", "bytes_read"), "0");
        assert_ne!(node_metric(&cold, "ANNIvfPartition", "iops"), "0");

        // Warm: same query, everything cache-resident -> zero index-file I/O.
        let warm = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 10)
            .unwrap()
            .minimum_nprobes(10)
            .analyze_plan()
            .await
            .unwrap();
        assert_eq!(node_metric(&warm, "ANNSubIndex", "bytes_read"), "0");
        assert_eq!(node_metric(&warm, "ANNIvfPartition", "bytes_read"), "0");
    }

    #[rstest]
    #[tokio::test]
    async fn test_no_prefilter_results(#[values(1, 4)] num_deltas: usize) {
        let fixture = NprobesTestFixture::new(100, num_deltas).await;

        let q = fixture.get_centroid(0);
        let initial_nprobes = 20;
        let stats_holder = StatsHolder::default();

        let results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 50)
            .unwrap()
            .minimum_nprobes(initial_nprobes)
            .prefilter(true)
            .scan_stats_callback(stats_holder.get_setter())
            .filter("label = 17 AND label = 18")
            .unwrap()
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        assert_eq!(results.num_rows(), 0);

        let stats = stats_holder.consume();
        // The prefilter excludes every delta: each skips its initial partition
        // reads, is counted once at the barrier, and probes no further.
        assert_eq!(
            stats
                .all_counts
                .get(INDEX_SEGMENTS_SKIPPED_METRIC)
                .copied()
                .unwrap_or_default(),
            num_deltas
        );
        assert_eq!(
            stats
                .all_counts
                .get(PARTITIONS_SEARCHED_METRIC)
                .copied()
                .unwrap_or_default(),
            0
        );
        assert_find_partitions_elapsed_recorded(&stats);
    }

    #[rstest]
    #[tokio::test]
    async fn test_some_max_nprobes(#[values(1, 4)] num_deltas: usize) {
        let fixture = NprobesTestFixture::new(100, num_deltas).await;

        for (max_nprobes, expected_results) in [(10, 16), (20, 33), (30, 48)] {
            let q = fixture.get_centroid(0);
            let stats_holder = StatsHolder::default();
            let results = fixture
                .dataset
                .scan()
                .nearest("vector", q.as_ref(), 50)
                .unwrap()
                .minimum_nprobes(max_nprobes)
                .maximum_nprobes(max_nprobes)
                .prefilter(true)
                .filter("label = 17")
                .unwrap()
                .scan_stats_callback(stats_holder.get_setter())
                .project(&Vec::<String>::new())
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();

            let stats = stats_holder.consume();

            assert_eq!(results.num_rows(), expected_results);
            assert_eq!(
                stats.all_counts.get(PARTITIONS_SEARCHED_METRIC).unwrap(),
                &(max_nprobes * num_deltas)
            );
            assert_eq!(
                stats.all_counts.get(PARTITIONS_RANKED_METRIC).unwrap(),
                &(100 * num_deltas)
            );
            assert_find_partitions_elapsed_recorded(&stats);
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_fewer_than_k_results(#[values(1, 4)] num_deltas: usize) {
        let fixture = NprobesTestFixture::new(100, num_deltas).await;

        let q = fixture.get_centroid(0);
        let initial_nprobes = 20;
        // Use a fixed budget to identify which matching rows the initial search
        // reaches, independently of centroid tie ordering and Auto calibration.
        let initial_results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 50)
            .unwrap()
            .minimum_nprobes(initial_nprobes)
            .maximum_nprobes(initial_nprobes)
            .prefilter(true)
            .filter("userid < 20")
            .unwrap()
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        assert!(initial_results.num_rows() > 0 && initial_results.num_rows() < 20);
        let stats_holder = StatsHolder::default();
        let results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 50)
            .unwrap()
            .minimum_nprobes(initial_nprobes)
            .prefilter(true)
            .filter("userid < 20")
            .unwrap()
            .scan_stats_callback(stats_holder.get_setter())
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        let stats = stats_holder.consume();

        // Only the first delta holds rows below 20. The excluded deltas skip
        // their initial partition reads and are counted once at the barrier;
        // only the matching delta probes its initial partitions and stops early.
        assert_eq!(
            stats
                .all_counts
                .get(INDEX_SEGMENTS_SKIPPED_METRIC)
                .copied()
                .unwrap_or_default(),
            num_deltas - 1
        );
        assert_eq!(
            stats
                .all_counts
                .get(PARTITIONS_SEARCHED_METRIC)
                .copied()
                .unwrap_or_default(),
            initial_nprobes
        );
        assert_find_partitions_elapsed_recorded(&stats);
        assert_eq!(results.num_rows(), 20);

        // Only the rows missing from the fixed-budget search should be emitted
        // by the cheap prefilter shortcut with a placeholder distance.
        let initial_ids = initial_results[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values();
        for (row_id, distance) in results[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .zip(results[DIST_COL].as_primitive::<Float32Type>().values())
        {
            if initial_ids.contains(row_id) {
                assert!(distance.is_finite());
            } else {
                assert_eq!(*distance, f32::INFINITY);
            }
        }
        let num_infinite_results = results[DIST_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .filter(|distance| distance.is_infinite())
            .count();
        assert_eq!(num_infinite_results, 20 - initial_results.num_rows());

        // If we set a refine factor then the distance should not be infinite.
        let results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 50)
            .unwrap()
            .minimum_nprobes(initial_nprobes)
            .prefilter(true)
            .refine(1)
            .filter("userid < 20")
            .unwrap()
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        assert_eq!(results.num_rows(), 20);
        let num_infinite_results = results
            .column(0)
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .filter(|val| val.is_infinite())
            .count();
        assert_eq!(num_infinite_results, 0);
    }

    #[rstest]
    #[tokio::test]
    async fn test_dataset_too_small(#[values(1, 4)] num_deltas: usize) {
        let fixture = NprobesTestFixture::new(100, num_deltas).await;

        let q = fixture.get_centroid(0);
        let stats_holder = StatsHolder::default();
        // There is no filter but we only have 10K rows.  Since maximum_nprobes is not set
        // we will search all partitions.
        let results = fixture
            .dataset
            .scan()
            .nearest("vector", q.as_ref(), 40000)
            .unwrap()
            .minimum_nprobes(10)
            .scan_stats_callback(stats_holder.get_setter())
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        let stats = stats_holder.consume();

        assert_eq!(
            stats.all_counts.get(PARTITIONS_SEARCHED_METRIC).unwrap(),
            &(100 * num_deltas)
        );
        assert_find_partitions_elapsed_recorded(&stats);
        assert_eq!(results.num_rows(), 10000);
    }

    fn segment_over(dataset: &Dataset, fragments: Option<RoaringBitmap>) -> IndexMetadata {
        IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![],
            covering_fields: vec![],
            name: "vector_idx".to_string(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: fragments,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    /// The delta segments' `ef` comes from the rows the manifest records for
    /// each segment's fragments; the base keeps the query's `ef`.
    #[tokio::test]
    async fn test_delta_segment_efs_from_manifest_rows() {
        let reader = lance_datagen::gen_batch()
            .col("x", array::step::<arrow_array::types::Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(10));
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("x >= 950").await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 10);

        let base = segment_over(&dataset, Some(RoaringBitmap::from_iter(0..8)));
        let small = segment_over(&dataset, Some(RoaringBitmap::from_iter([8])));
        // Half of this fragment is deleted.
        let half_dead = segment_over(&dataset, Some(RoaringBitmap::from_iter([9])));
        let indices = [small.clone(), base.clone(), half_dead.clone()];
        assert_eq!(
            indices
                .each_ref()
                .map(|index| covered_rows(&dataset, index)),
            [Some(100), Some(800), Some(100)]
        );

        let mut query = base_query();
        query.ef = Some(128);
        query.segment_ef = SegmentEfParams {
            policy: SegmentEfPolicy::Proportional { multiplier: 4.0 },
            floor: 20,
            scale_floor_by_dead: false,
        };
        // Live shares: 100 / 950 and 50 / 950 of the rows.
        let efs = delta_segment_efs(&dataset, &indices, &query).unwrap();
        assert_eq!(efs, HashMap::from([(small.uuid, 54), (half_dead.uuid, 27)]));

        // The default ef (1.5 * k, floored) is what the deltas scale from.
        query.ef = None;
        let default_ef = HnswQueryParams::from(&query).ef;
        let efs = delta_segment_efs(&dataset, &indices, &query).unwrap();
        assert!(efs.values().all(|ef| *ef < default_ef));
        assert!(!efs.contains_key(&base.uuid));

        // Nothing changes under the uniform policy or a single segment.
        query.segment_ef.policy = SegmentEfPolicy::Uniform;
        assert!(
            delta_segment_efs(&dataset, &indices, &query)
                .unwrap()
                .is_empty()
        );
        query.segment_ef.policy = SegmentEfPolicy::Capped { divisor: 4 };
        assert!(
            delta_segment_efs(&dataset, std::slice::from_ref(&base), &query)
                .unwrap()
                .is_empty()
        );

        // Without a fragment bitmap the segment's rows are unknown.
        let unknown = segment_over(&dataset, None);
        assert_eq!(covered_rows(&dataset, &unknown), None);
        assert!(
            delta_segment_efs(&dataset, &[base, unknown], &query)
                .unwrap()
                .is_empty()
        );
        let mut uncounted = dataset.clone();
        Arc::make_mut(&mut Arc::make_mut(&mut uncounted.manifest).fragments)[8].physical_rows =
            None;
        assert_eq!(covered_rows(&uncounted, &small), None);
        assert!(
            delta_segment_efs(&uncounted, &indices, &query)
                .unwrap()
                .is_empty()
        );
    }

    struct FixedPreFilter(Arc<RowAddrMask>);

    #[rstest]
    #[case(10_000, 10_000)]
    #[case(99_999, 1_809_980)]
    #[case(100_001, 1_810_020)]
    #[case(200_000, 3_810_000)]
    #[tokio::test]
    async fn large_k_uses_segment_density_and_global_completion(
        #[case] k: usize,
        #[case] expected_demand: usize,
    ) {
        let (index, ..) = prepared_index_multi(vec![(0..400_000).collect()]);
        let filter =
            |count: u64| FixedPreFilter(Arc::new(RowAddrMask::from_allowed((0..count).collect())));
        let mut query = base_query();
        query.k = k;
        let expected = |demand| {
            let mut profile_query = query.clone();
            profile_query.k = demand;
            AutoProbePolicy::Adaptive(
                AutoProbeConfig::from_env(&profile_query, DistanceType::L2)
                    .unwrap()
                    .unwrap(),
            )
        };
        let segment = filter(20_000);
        let policy = AutoProbePolicy::from_env(&query, index.as_ref(), &filter(300_000), &segment)
            .await
            .unwrap();
        // In the final learned interval, each additional match needs 20 scanned rows.
        assert_eq!(policy, expected(expected_demand));
        let policy = AutoProbePolicy::from_env(&query, index.as_ref(), &filter(k as u64), &segment)
            .await
            .unwrap();
        assert_eq!(policy, expected(query.k));
    }

    #[lance_derive::async_trait]
    impl PreFilter for FixedPreFilter {
        async fn wait_for_ready(&self) -> Result<()> {
            Ok(())
        }

        fn is_empty(&self) -> bool {
            false
        }

        fn mask(&self) -> Arc<RowAddrMask> {
            self.0.clone()
        }

        fn selects_nothing(&self) -> bool {
            mask_selects_nothing(&self.0)
        }

        fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
            self.0.selected_indices(row_ids)
        }
    }

    /// Late search stops at `k` rows, or at the prefilter's row count when it
    /// allows fewer, and returns the unseen allowed rows unscored only while
    /// fewer than `k` rows match and some are still missing. Masks that cannot
    /// count their rows (block lists, whole fragments) leave the budget at `k`.
    #[test]
    fn late_search_budget_follows_the_prefilter_row_count() {
        let k = 4;
        let allow = |rows: &[u64]| RowAddrMask::from_allowed(rows.iter().collect());

        let few = LateSearchBudget::new(&allow(&[1, 2]), k);
        assert_eq!(few.stop_at(), 2);
        assert!(few.has_small_unbounded_remainder(0));
        assert!(few.has_small_unbounded_remainder(1));
        assert!(
            !few.has_small_unbounded_remainder(2),
            "every allowed row is already found"
        );

        let exactly_k = LateSearchBudget::new(&allow(&[1, 2, 3, 4]), k);
        assert_eq!(exactly_k.stop_at(), k);
        assert!(exactly_k.has_small_unbounded_remainder(3));
        assert!(!exactly_k.has_small_unbounded_remainder(4));

        let many = LateSearchBudget::new(&allow(&[1, 2, 3, 4, 5]), k);
        assert_eq!(many.stop_at(), k);
        assert!(
            !many.has_small_unbounded_remainder(0),
            "more than k rows must be ranked"
        );

        let nothing = LateSearchBudget::new(&RowAddrMask::allow_nothing(), k);
        assert_eq!(nothing.stop_at(), 0);
        assert!(!nothing.has_small_unbounded_remainder(0));

        let mut whole_fragment = RowAddrTreeMap::new();
        whole_fragment.insert_fragment(0);
        for uncounted in [
            RowAddrMask::all_rows(),
            RowAddrMask::from_allowed(whole_fragment),
        ] {
            let budget = LateSearchBudget::new(&uncounted, k);
            assert_eq!(budget.stop_at(), k);
            assert!(!budget.has_small_unbounded_remainder(0));
        }
    }

    /// A segment restricted to no rows cannot produce any; an unrestricted
    /// segment, or one that still owns a row, can.
    #[test]
    fn segment_owns_rows_only_with_a_nonempty_restriction() {
        assert!(segment_owns_rows(None));
        assert!(segment_owns_rows(Some(&RowAddrMask::all_rows())));
        assert!(segment_owns_rows(Some(&RowAddrMask::from_allowed(
            [7u64].iter().collect()
        ))));
        assert!(!segment_owns_rows(Some(&RowAddrMask::allow_nothing())));
    }

    /// A segment's prefilter selects nothing only once its own mask is
    /// ready and is an empty allow list: a base filter that keeps a row of
    /// another fragment, intersected with the segment's ownership, proves
    /// it; a segment that owns the selected fragment does not. Before
    /// readiness nothing is claimed.
    #[tokio::test]
    async fn segment_prefilter_selects_nothing_from_its_ready_mask() {
        let (dataset, _dir) = delta_fixture(1, 10, false).await;
        let dataset = Arc::new(dataset);
        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        struct MaskLoader(RowAddrMask);
        #[lance_derive::async_trait]
        impl FilterLoader for MaskLoader {
            async fn load(self: Box<Self>) -> Result<Arc<RowAddrMask>> {
                Ok(Arc::new(self.0))
            }
        }
        let owning = |fragments: &[u32]| {
            let mut owned = RowAddrTreeMap::new();
            for fragment in fragments {
                owned.insert_fragment(*fragment);
            }
            Arc::new(RowAddrMask::from_allowed(owned))
        };
        let base = |mask: RowAddrMask| {
            Arc::new(DatasetPreFilter::new(
                dataset.clone(),
                &indices,
                Some(Box::new(MaskLoader(mask)) as Box<dyn FilterLoader>),
            ))
        };
        let mut first_row = RowAddrTreeMap::new();
        first_row.insert(0);
        let base_allow = base(RowAddrMask::from_allowed(first_row));
        let other = SegmentPreFilter::new(base_allow.clone(), owning(&[1]));
        assert!(
            !other.selects_nothing(),
            "nothing is known before readiness"
        );
        other.wait_for_ready().await.unwrap();
        assert!(other.selects_nothing());
        assert!(!base_allow.selects_nothing(), "the base filter keeps a row");
        let owner = SegmentPreFilter::new(base_allow, owning(&[0]));
        owner.wait_for_ready().await.unwrap();
        assert!(!owner.selects_nothing());
        let empty = base(RowAddrMask::allow_nothing());
        assert!(
            !empty.selects_nothing(),
            "nothing is known before readiness"
        );
        empty.wait_for_ready().await.unwrap();
        assert!(empty.selects_nothing());
    }

    /// Segment position filtering is exactly membership of its final mask
    /// (filter ∩ ownership), so consumers may test that mask directly.
    #[tokio::test]
    async fn segment_prefilter_positions_are_final_mask_membership() {
        let other_fragment =
            u64::from(lance_core::utils::address::RowAddress::new_from_parts(1, 0));
        let mut allowed = RowAddrTreeMap::new();
        for row in [0_u64, 1, 2, other_fragment] {
            allowed.insert(row);
        }
        let base = prefilter_with_mask(Some(RowAddrMask::from_allowed(allowed))).await;
        let mut owned = RowAddrTreeMap::new();
        owned.insert_fragment(0);
        let segment = SegmentPreFilter::new(base, Arc::new(RowAddrMask::from_allowed(owned)));
        assert!(segment.is_mask_equivalent());
        segment.wait_for_ready().await.unwrap();
        let rows = [2_u64, 7, other_fragment, 0, 2];
        let positions = segment.filter_row_ids(Box::new(rows.iter()));
        assert_eq!(positions, segment.mask().selected_indices(rows.iter()));
        assert_eq!(positions, [0, 3, 4]);
    }

    /// After the barrier, a delta whose prefilter selects nothing is
    /// counted and probes no partition; a delta with a selectable row keeps
    /// searching past its minimum probes.
    #[tokio::test]
    async fn late_search_skips_a_delta_the_prefilter_excludes() {
        let (index, _prepared, searched_partitions, _threads) =
            prepared_index(vec![21, 22, 23, 24]);
        let partitions = Arc::new(UInt32Array::from(vec![0, 1, 2, 3]));
        let q_c_dists = Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3, 0.4]));
        let mut query = base_query();
        query.k = 4;
        query.minimum_nprobes = 1;
        query.maximum_nprobes = Some(4);
        let run = |mask: RowAddrMask| {
            let index = index.clone();
            let query = query.clone();
            let partitions = partitions.clone();
            let q_c_dists = q_c_dists.clone();
            async move {
                let prefilter: Arc<dyn PreFilter> = Arc::new(FixedPreFilter(Arc::new(mask)));
                let metrics = prepared_metrics();
                let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
                let late = ANNIvfSubIndexExec::late_search(
                    index,
                    query,
                    partitions,
                    q_c_dists,
                    prefilter,
                    empty_prefilter().await,
                    metrics.clone(),
                    state,
                    None,
                    None,
                    None,
                    None,
                )
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
                (late.len(), metrics.segments_skipped.value())
            }
        };
        let (batches, skipped) = run(RowAddrMask::allow_nothing()).await;
        assert_eq!((batches, skipped), (0, 1));
        assert!(searched_partitions.lock().unwrap().is_empty());
        let mut allow = RowAddrTreeMap::new();
        allow.insert(22);
        let (_, skipped) = run(RowAddrMask::from_allowed(allow)).await;
        assert_eq!(skipped, 0);
        assert!(
            !searched_partitions.lock().unwrap().is_empty(),
            "a selectable row keeps the delta searched"
        );
    }

    /// `num_deltas` appends, each its own IVF_FLAT delta of two partitions,
    /// with a `userid` BTree so a `userid` range is an index-only prefilter
    /// whose rows lie in a known subset of the deltas.
    async fn delta_fixture(
        num_deltas: usize,
        rows_per_delta: usize,
        stable_row_ids: bool,
    ) -> (Dataset, TempStrDir) {
        let make = |start: u64| {
            lance_datagen::gen_batch()
                .col(
                    "vector",
                    array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(8)),
                )
                .col("userid", array::step_custom::<UInt64Type>(start, 1))
                .into_reader_rows(RowCount::from(rows_per_delta as u64), BatchCount::from(1))
        };
        let dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            make(0),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_owned()),
                &VectorIndexParams::ivf_flat(2, DistanceType::L2),
                true,
            )
            .await
            .unwrap();
        for delta in 1..num_deltas {
            dataset
                .append(make((delta * rows_per_delta) as u64), None)
                .await
                .unwrap();
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        dataset
            .create_index(
                &["userid"],
                IndexType::BTree,
                None,
                &lance_index::scalar::ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("vector_idx")
                .await
                .unwrap()
                .len(),
            num_deltas
        );
        (dataset, dir)
    }

    /// Top-10 rows of a filtered nearest search as (row id, distance),
    /// probing every partition so the indexed search is exhaustive.
    async fn knn_rows(
        dataset: &Dataset,
        query: &dyn Array,
        filter: &str,
        use_index: bool,
        stats: Option<&StatsHolder>,
    ) -> Vec<(u64, f32)> {
        let mut scanner = dataset.scan();
        scanner
            .nearest("vector", query, 10)
            .unwrap()
            .minimum_nprobes(2)
            .prefilter(true)
            .use_index(use_index)
            .filter(filter)
            .unwrap()
            .project(&Vec::<String>::new())
            .unwrap()
            .with_row_id();
        if let Some(stats) = stats {
            scanner.scan_stats_callback(stats.get_setter());
        }
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch.column_by_name("_rowid").unwrap();
        let ids = ids.as_primitive::<UInt64Type>();
        let distances = batch.column_by_name("_distance").unwrap();
        let distances = distances.as_primitive::<Float32Type>();
        let mut rows: Vec<(u64, f32)> = (0..batch.num_rows())
            .map(|i| (ids.value(i), distances.value(i)))
            .collect();
        rows.sort_by_key(|row| row.0);
        rows
    }

    /// An index-only prefilter whose rows lie in some deltas only lets the
    /// others skip their candidate search, with the rows and distances of
    /// the exhaustive flat search; a block list proves nothing.
    #[rstest]
    #[tokio::test]
    async fn prefilter_skips_deltas_it_excludes(#[values(false, true)] stable_row_ids: bool) {
        let (dataset, _dir) = delta_fixture(4, 50, stable_row_ids).await;
        let first = dataset
            .scan()
            .project(&["vector"])
            .unwrap()
            .limit(Some(1), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let query = first.column(0).as_fixed_size_list().value(0);
        for (filter, expected_skipped) in [
            ("userid < 50", 3),
            ("userid >= 100 AND userid < 150", 3),
            ("userid >= 50", 1),
            ("userid < 1000", 0),
            ("userid > 1000", 4),
            ("userid != 7", 0),
        ] {
            let stats = StatsHolder::default();
            let pruned = knn_rows(&dataset, query.as_ref(), filter, true, Some(&stats)).await;
            let flat = knn_rows(&dataset, query.as_ref(), filter, false, None).await;
            assert_eq!(
                pruned.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                flat.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                "{filter}"
            );
            for ((_, pruned), (_, flat)) in pruned.iter().zip(&flat) {
                assert!(
                    (pruned - flat).abs() <= 1e-4 * flat.abs().max(1.0),
                    "{filter}"
                );
            }
            // Counted once per delta at the barrier, whenever the prefilter
            // became ready; the count does not depend on timing.
            let counts = stats.consume().all_counts;
            assert_eq!(
                counts
                    .get(INDEX_SEGMENTS_SKIPPED_METRIC)
                    .copied()
                    .unwrap_or_default(),
                expected_skipped,
                "{filter}"
            );
        }
        // After a delete and a compaction the deltas' coverage is remapped to
        // the new fragments; the pruned search must still agree with the
        // exhaustive flat search, and no delta is counted twice.
        let mut dataset = dataset;
        dataset.delete("userid % 7 = 0").await.unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 100,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let deltas = dataset
            .load_indices_by_name("vector_idx")
            .await
            .unwrap()
            .len();
        for filter in [
            "userid < 50",
            "userid >= 100 AND userid < 150",
            "userid > 1000",
        ] {
            let stats = StatsHolder::default();
            let pruned = knn_rows(&dataset, query.as_ref(), filter, true, Some(&stats)).await;
            let flat = knn_rows(&dataset, query.as_ref(), filter, false, None).await;
            assert_eq!(
                pruned.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                flat.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                "after compaction, {filter}"
            );
            let skipped = stats
                .consume()
                .all_counts
                .get(INDEX_SEGMENTS_SKIPPED_METRIC)
                .copied()
                .unwrap_or_default();
            assert!(skipped <= deltas, "after compaction, {filter}");
            if filter == "userid > 1000" {
                assert_eq!(skipped, deltas, "after compaction, {filter}");
            }
        }
    }

    #[tokio::test]
    async fn test_cached_restricted_prefilter_computes_mask_once_and_matches_restricted() {
        use std::sync::atomic::AtomicUsize;

        struct CountingPreFilter {
            mask: Arc<RowAddrMask>,
            mask_calls: AtomicUsize,
        }

        #[lance_derive::async_trait]
        impl PreFilter for CountingPreFilter {
            async fn wait_for_ready(&self) -> Result<()> {
                Ok(())
            }

            fn is_empty(&self) -> bool {
                false
            }

            fn mask(&self) -> Arc<RowAddrMask> {
                self.mask_calls.fetch_add(1, Ordering::Relaxed);
                self.mask.clone()
            }

            fn filter_row_ids<'a>(
                &self,
                row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>,
            ) -> Vec<u64> {
                self.mask().selected_indices(row_ids)
            }
        }

        let restriction = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            1u64, 2, 3, 5, 8,
        ])));
        let cases: Vec<(&str, Arc<RowAddrMask>)> = vec![
            (
                "allow_intersect",
                Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
                    2u64, 3, 4, 8,
                ]))),
            ),
            (
                "block_intersect",
                Arc::new(RowAddrMask::from_block(RowAddrTreeMap::from_iter([
                    2u64, 5,
                ]))),
            ),
            ("all_rows", Arc::new(RowAddrMask::all_rows())),
            ("ptr_eq_restriction", restriction.clone()),
            (
                "empty_allow",
                Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::new())),
            ),
        ];

        let probe_rows = [0u64, 1, 2, 3, 4, 5, 6, 8];
        for (label, inner_mask) in cases {
            let counting = Arc::new(CountingPreFilter {
                mask: inner_mask.clone(),
                mask_calls: AtomicUsize::new(0),
            });
            let restricted = RestrictedPreFilter {
                inner: counting.clone(),
                restriction: restriction.clone(),
            };
            let expected_mask = restricted.mask();
            let expected_ids = restricted.filter_row_ids(Box::new(probe_rows.iter()));

            let counting_cached = Arc::new(CountingPreFilter {
                mask: inner_mask,
                mask_calls: AtomicUsize::new(0),
            });
            let cached =
                CachedRestrictedPreFilter::new(counting_cached.clone(), restriction.clone());
            cached.wait_for_ready().await.unwrap();

            let first_mask = cached.mask();
            for _ in 0..16 {
                assert!(Arc::ptr_eq(&first_mask, &cached.mask()), "{label}");
                assert_eq!(
                    cached.filter_row_ids(Box::new(probe_rows.iter())),
                    expected_ids,
                    "{label}"
                );
            }
            assert_eq!(
                first_mask.as_ref(),
                expected_mask.as_ref(),
                "mask mismatch for {label}"
            );
            assert_eq!(
                counting_cached.mask_calls.load(Ordering::Relaxed),
                1,
                "inner.mask() should be computed exactly once for {label}"
            );
        }
    }

    #[test]
    fn test_quantized_top_k_heap_streaming_matches_sorted_top_k() {
        let make_batch = |pairs: &[(f32, u64)]| {
            let dists = Float32Array::from_iter_values(pairs.iter().map(|(d, _)| *d));
            let ids = UInt64Array::from_iter_values(pairs.iter().map(|(_, id)| *id));
            RecordBatch::try_new(
                KNN_INDEX_SCHEMA.clone(),
                vec![Arc::new(dists), Arc::new(ids)],
            )
            .unwrap()
        };

        let b0 = make_batch(&[(0.5, 10), (0.2, 7), (f32::NAN, 99)]);
        let b1 = make_batch(&[(0.2, 3), (0.1, 8), (0.2, 5)]);
        let b2 = make_batch(&[(0.1, 2), (0.4, 1)]);

        let mut heap = QuantizedTopKHeap::new(4);
        heap.push_batch(&b0);
        heap.push_batch(&b1);
        heap.push_batch(&b2);
        let merged = heap.finish().unwrap();

        let got: Vec<(u32, u64)> = merged
            .column(0)
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .map(|d| d.to_bits())
            .zip(
                merged
                    .column(1)
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .collect();
        assert_eq!(
            got,
            vec![
                (0.1_f32.to_bits(), 2),
                (0.1_f32.to_bits(), 8),
                (0.2_f32.to_bits(), 3),
                (0.2_f32.to_bits(), 5),
            ]
        );
    }

    #[tokio::test]
    async fn test_parallel_fused_ivf_rq_pending_empty_prefilter_skips_metrics_and_shares_mask() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
        use lance_datagen::{Dimension, gen_batch};
        use lance_index::metrics::NoOpMetricsCollector;

        struct PendingFilter {
            ready: AtomicBool,
            empty_on_ready: bool,
            mask: Arc<RowAddrMask>,
            mask_calls: AtomicUsize,
        }

        #[async_trait]
        impl PreFilter for PendingFilter {
            async fn wait_for_ready(&self) -> Result<()> {
                self.ready.store(true, Ordering::Release);
                Ok(())
            }
            fn is_empty(&self) -> bool {
                false
            }
            fn selects_nothing(&self) -> bool {
                self.empty_on_ready && self.ready.load(Ordering::Acquire)
            }
            fn mask(&self) -> Arc<RowAddrMask> {
                self.mask_calls.fetch_add(1, Ordering::Relaxed);
                self.mask.clone()
            }
            fn filter_row_ids<'a>(
                &self,
                row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>,
            ) -> Vec<u64> {
                self.mask().selected_indices(row_ids)
            }
        }

        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("id", array::step::<arrow::datatypes::Int32Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(Dimension::from(32)),
            )
            .into_dataset(
                dir.as_str(),
                FragmentCount::from(1),
                FragmentRowCount::from(256),
            )
            .await
            .unwrap();
        let params = VectorIndexParams::ivf_rq(4, 5, DistanceType::L2);
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let uuid = dataset.load_indices().await.unwrap()[0].uuid;
        let index = dataset
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        let query = Query {
            column: "vector".to_string(),
            key: Arc::new(Float32Array::from(vec![0.25_f32; 32])),
            k: 5,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 4,
            maximum_nprobes: Some(4),
            search_effort: 1.0,
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 2,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Fast,
            rq_graph_scoring: Default::default(),
            segment_ef: Default::default(),
        };
        let (partitions, q_c_dists) = index.find_partitions(&query).unwrap();
        let partitions = Arc::new(partitions);
        let q_c_dists = Arc::new(q_c_dists);

        // Case 1: Pending prefilter resolves empty under query_parallelism=2 ->
        // 0 partitions_searched and 0 partition loads.
        let empty_filter = Arc::new(PendingFilter {
            ready: AtomicBool::new(false),
            empty_on_ready: true,
            mask: Arc::new(RowAddrMask::allow_nothing()),
            mask_calls: AtomicUsize::new(0),
        });
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        let rq_ctx = Arc::new(PreparedRqQuantizedQuery::new());
        let batches: Vec<RecordBatch> = ANNIvfSubIndexExec::initial_search_with_rq_context(
            index.clone(),
            query.clone(),
            partitions.clone(),
            q_c_dists.clone(),
            empty_filter,
            metrics.clone(),
            state,
            Some(4),
            None,
            Some(2),
            None,
            Some(rq_ctx),
            None,
        )
        .try_collect()
        .await
        .unwrap();
        assert!(batches.is_empty());
        let parts_loaded = metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert_eq!(metrics.partitions_searched.value(), 0);
        assert_eq!(parts_loaded, 0);

        // Case 2: Non-empty prefilter with segment restriction under query_parallelism=2 ->
        // CachedRestrictedPreFilter is shared across all 4 parallel partitions so
        // inner.mask() is invoked at most once.
        let restriction = Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
            0u64..256,
        )));
        let non_empty_filter = Arc::new(PendingFilter {
            ready: AtomicBool::new(false),
            empty_on_ready: false,
            mask: Arc::new(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                (0u64..256).step_by(2),
            ))),
            mask_calls: AtomicUsize::new(0),
        });
        let metrics_set2 = ExecutionPlanMetricsSet::new();
        let metrics2 = Arc::new(AnnIndexMetrics::new(&metrics_set2, 0));
        let state2 = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        let rq_ctx2 = Arc::new(PreparedRqQuantizedQuery::new());
        let batches2: Vec<RecordBatch> = ANNIvfSubIndexExec::initial_search_with_rq_context(
            index,
            query,
            partitions,
            q_c_dists,
            non_empty_filter.clone(),
            metrics2.clone(),
            state2,
            Some(4),
            Some(restriction),
            Some(2),
            None,
            Some(rq_ctx2),
            None,
        )
        .try_collect()
        .await
        .unwrap();
        assert!(!batches2.is_empty());
        assert_eq!(metrics2.partitions_searched.value(), 4);
        assert_eq!(
            non_empty_filter.mask_calls.load(Ordering::Relaxed),
            1,
            "parallel fused partitions must share one CachedRestrictedPreFilter per segment"
        );
    }

    /// The fewer-than-k shortcut must leave out exactly the rows an index
    /// build leaves out, so the build itself is the oracle here.
    #[rstest::rstest]
    #[case::cosine(DistanceType::Cosine)]
    #[case::l2(DistanceType::L2)]
    #[case::dot(DistanceType::Dot)]
    fn test_indexable_vectors_match_index_build(#[case] metric: DistanceType) {
        use lance_index::vector::ivf::IvfTransformer;
        use lance_index::vector::transform::Transformer;

        let rows: [Option<[Option<f32>; 2]>; 7] = [
            Some([Some(1.0), Some(2.0)]),
            Some([Some(1.0), None]),
            Some([None, None]),
            Some([Some(0.0), Some(0.0)]),
            Some([Some(f32::NAN), Some(1.0)]),
            Some([Some(f32::INFINITY), Some(1.0)]),
            None,
        ];
        let values = Float32Array::from_iter(
            rows.iter()
                .flat_map(|row| row.unwrap_or([Some(0.0), Some(0.0)])),
        );
        let vectors: ArrayRef = Arc::new(
            FixedSizeListArray::try_new(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                2,
                Arc::new(values),
                Some(rows.iter().map(Option::is_some).collect()),
            )
            .unwrap(),
        );
        let row_ids = UInt64Array::from_iter_values(0..rows.len() as u64);
        let batch = RecordBatch::try_from_iter([
            ("vector", vectors.clone()),
            (ROW_ID, Arc::new(row_ids) as ArrayRef),
        ])
        .unwrap();
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.0, 1.0]),
            2,
        )
        .unwrap();
        let built = IvfTransformer::new_flat(centroids, metric, "vector", None)
            .transform(&batch)
            .unwrap();
        let kept = built[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        let expected = (0..rows.len() as u64)
            .map(|row| kept.contains(&row))
            .collect::<Vec<_>>();
        if metric == DistanceType::Cosine {
            // The build keeps a nonzero vector with a null element.
            assert!(expected[1], "{expected:?}");
        }
        assert_eq!(indexable_vectors(&vectors, metric).unwrap(), expected);
    }
}
