// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact vector distance execution for single and batched searches.

use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{Float32Builder, Int32Builder};
use arrow::datatypes::{Float32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch, UInt32Array, UInt64Array, cast::AsArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::{ColumnStatistics, tree_node::TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream, Statistics, StatisticsArgs,
};
use datafusion_physical_expr::{Distribution, EquivalenceProperties};
use futures::{StreamExt, TryStreamExt, future, stream};
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::{ROW_ID, utils::tokio::get_num_compute_intensive_cpus};
use lance_index::vector::{DIST_COL, flat::compute_distance};
use lance_linalg::distance::DistanceType;

use super::{
    BatchKnnCandidate, BatchKnnExtra, QUERY_INDEX_COL, query_index_field, would_enter_heap,
};
use crate::index::vector::utils::{get_vector_type, validate_distance_type_for};
use crate::io::exec::utils::InstrumentedRecordBatchStreamAdapter;
use crate::{Error, Result};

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

    pub(super) fn resolve_vector_column(
        batch: &RecordBatch,
        column: &str,
    ) -> DataFusionResult<ArrayRef> {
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

    pub(super) fn take_vector_row(
        vectors: &dyn Array,
        row_index: u32,
    ) -> DataFusionResult<ArrayRef> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{FixedSizeListArray, Float32Array, StringArray, StructArray};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use datafusion::physical_plan::StatisticsContext;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::ROW_ID_FIELD;
    use lance_testing::datagen::generate_random_array;

    use crate::io::exec::testing::TestingExec;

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
}
