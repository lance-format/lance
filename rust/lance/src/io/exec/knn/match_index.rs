// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::builder::{ListBuilder, UInt32Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, ListArray, RecordBatch, UInt32Array};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExpr};
use futures::TryStreamExt;
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::ROW_ID;
use lance_core::utils::tokio::spawn_cpu;
use lance_index::vector::{MATCH_INDEX_COL, MATCH_INDEX_FIELD, NO_ELEMENT};
use lance_linalg::distance::DistanceType;

use crate::dataset::Dataset;
use crate::{Error, Result};

/// Per row of `vectors` and per query vector of `query`, the position in the
/// row of the vector closest to it; ties go to the first. A null or empty row
/// gets a null list.
pub fn match_indices(
    query: &dyn Array,
    vectors: &ListArray,
    distance_type: DistanceType,
) -> Result<ListArray> {
    let DataType::FixedSizeList(_, dim) = vectors.value_type() else {
        return Err(Error::invalid_input(format!(
            "match index needs a multivector column, got {}",
            vectors.data_type()
        )));
    };
    let dim = dim as usize;
    if dim == 0 || !query.len().is_multiple_of(dim) {
        return Err(Error::invalid_input(format!(
            "query has {} values, which is not a multiple of the vector dimension {dim}",
            query.len()
        )));
    }
    let mut matches = ListBuilder::new(UInt32Builder::new());
    for row in 0..vectors.len() {
        if vectors.is_null(row) || vectors.value_length(row) == 0 {
            matches.append_null();
            continue;
        }
        let row_vectors = vectors.value(row);
        for token in 0..query.len() / dim {
            let distances = distance_type.batch(
                query.slice(token * dim, dim).as_ref(),
                row_vectors.as_fixed_size_list(),
            )?;
            let closest = distances
                .iter()
                .enumerate()
                .filter_map(|(position, distance)| Some((position, distance?)))
                .filter(|(_, distance)| !distance.is_nan())
                .fold(None, |best: Option<(usize, f32)>, next| match best {
                    Some(best) if best.1 <= next.1 => Some(best),
                    _ => Some(next),
                });
            matches
                .values()
                .append_option(closest.map(|(position, _)| position as u32));
        }
        matches.append(true);
    }
    Ok(matches.finish())
}

/// Completes [`MATCH_INDEX_COL`](lance_index::vector::MATCH_INDEX_COL) by
/// scoring every vector of the rows the index has no position for.
///
/// An input without the column has every row scored. An input with it has
/// only the rows holding [`NO_ELEMENT`] scored; their vectors are read from
/// the dataset unless the input already carries them.
#[derive(Debug)]
pub struct MatchIndexExec {
    input: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    column: String,
    query: ArrayRef,
    distance_type: DistanceType,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl MatchIndexExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        dataset: Arc<Dataset>,
        column: &str,
        query: ArrayRef,
        distance_type: DistanceType,
    ) -> Result<Self> {
        let schema = if input.schema().column_with_name(MATCH_INDEX_COL).is_some() {
            input.schema()
        } else {
            Arc::new(
                input
                    .schema()
                    .as_ref()
                    .try_with_column(MATCH_INDEX_FIELD.clone())?,
            )
        };
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(schema.clone())),
        );
        Ok(Self {
            input,
            dataset,
            column: column.to_string(),
            query,
            distance_type,
            schema,
            properties,
        })
    }
}

impl DisplayAs for MatchIndexExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let reported = self
            .input
            .schema()
            .column_with_name(MATCH_INDEX_COL)
            .is_some();
        write!(
            f,
            "MatchIndex: column={}, metric={}, rescore={}",
            self.column,
            self.distance_type,
            if reported { "unknown" } else { "all" }
        )
    }
}

impl ExecutionPlan for MatchIndexExec {
    fn name(&self) -> &str {
        "MatchIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children
            .try_into()
            .map_err(|_| DataFusionError::Internal("MatchIndexExec requires one child".into()))?;
        Ok(Arc::new(Self::try_new(
            input,
            self.dataset.clone(),
            &self.column,
            self.query.clone(),
            self.distance_type,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let (dataset, column, query, distance_type) = (
            self.dataset.clone(),
            self.column.clone(),
            self.query.clone(),
            self.distance_type,
        );
        let stream = input.and_then(move |batch| {
            let (dataset, column, query) = (dataset.clone(), column.clone(), query.clone());
            async move {
                complete_match_index(batch, &dataset, &column, query, distance_type)
                    .await
                    .map_err(DataFusionError::from)
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

/// The rows of `batch` whose match is not known: all of them without a
/// [`MATCH_INDEX_COL`], else those holding [`NO_ELEMENT`].
fn rows_to_rescore(batch: &RecordBatch) -> Vec<u32> {
    let Some(reported) = batch.column_by_name(MATCH_INDEX_COL) else {
        return (0..batch.num_rows() as u32).collect();
    };
    let reported = reported.as_list::<i32>();
    (0..reported.len())
        .filter(|&row| {
            reported.is_valid(row)
                && reported
                    .value(row)
                    .as_primitive::<UInt32Type>()
                    .iter()
                    .any(|element| element == Some(NO_ELEMENT))
        })
        .map(|row| row as u32)
        .collect()
}

async fn complete_match_index(
    batch: RecordBatch,
    dataset: &Dataset,
    column: &str,
    query: ArrayRef,
    distance_type: DistanceType,
) -> Result<RecordBatch> {
    let pending = rows_to_rescore(&batch);
    let reported = batch.column_by_name(MATCH_INDEX_COL).cloned();
    if pending.is_empty() && reported.is_some() {
        return Ok(batch);
    }
    let vectors = match batch.column_by_qualified_name(column) {
        Some(vectors) => {
            arrow_select::take::take(vectors, &UInt32Array::from(pending.clone()), None)?
        }
        None => {
            let row_ids = batch.column_by_name(ROW_ID).ok_or_else(|| {
                Error::internal(format!(
                    "MatchIndexExec input has neither {column} nor {ROW_ID}: {}",
                    batch.schema()
                ))
            })?;
            let row_ids = row_ids.as_primitive::<UInt64Type>();
            let row_ids = pending
                .iter()
                .map(|&row| row_ids.value(row as usize))
                .collect::<Vec<_>>();
            let projection = Arc::new(dataset.schema().project(&[column])?);
            let rows = dataset.take_rows(&row_ids, projection).await?;
            rows.column_by_qualified_name(column)
                .ok_or_else(|| Error::internal(format!("take returned no column {column}")))?
                .clone()
        }
    };
    let exact = spawn_cpu(move || {
        let vectors = vectors.as_list_opt::<i32>().ok_or_else(|| {
            Error::invalid_input(format!(
                "match index needs a multivector column, got {}",
                vectors.data_type()
            ))
        })?;
        match_indices(query.as_ref(), vectors, distance_type)
    })
    .await?;

    let Some(reported) = reported else {
        return Ok(batch.try_with_column(MATCH_INDEX_FIELD.clone(), Arc::new(exact))?);
    };
    // Keep what the index reported; only unknown positions take the exact one.
    let reported = reported.as_list::<i32>();
    let mut exact_rows = pending.iter().zip(0..).peekable();
    let mut matches = ListBuilder::new(UInt32Builder::new());
    for row in 0..reported.len() {
        if reported.is_null(row) {
            matches.append_null();
            continue;
        }
        let elements = reported.value(row);
        let elements = elements.as_primitive::<UInt32Type>();
        // A row without vectors has no exact match either.
        let rescored = exact_rows
            .next_if(|(pending, _)| **pending as usize == row)
            .filter(|(_, position)| exact.is_valid(*position))
            .map(|(_, position)| exact.value(position));
        let rescored = rescored
            .as_ref()
            .map(|values| values.as_primitive::<UInt32Type>());
        for (token, element) in elements.iter().enumerate() {
            matches.values().append_option(match (element, rescored) {
                (Some(NO_ELEMENT), Some(rescored)) if token < rescored.len() => {
                    rescored.is_valid(token).then(|| rescored.value(token))
                }
                (Some(NO_ELEMENT), _) => None,
                (element, _) => element,
            });
        }
        matches.append(true);
    }
    let column = batch.schema().index_of(MATCH_INDEX_COL)?;
    let mut columns = batch.columns().to_vec();
    columns[column] = Arc::new(matches.finish());
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{FixedSizeListArray, Float32Array};
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::Field;
    use lance_arrow::FixedSizeListArrayExt;

    #[test]
    fn match_indices_reports_the_closest_vector_per_query_vector() {
        // Rows: [(0,1), (1,0)], null, [], [(1,0), (1,0), (0,1)].
        let values = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0., 1., 1., 0., 9., 9., 1., 0., 1., 0., 0., 1.]),
            2,
        )
        .unwrap();
        let vectors = ListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 1, 0, 3]),
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let query = Float32Array::from(vec![1., 0., 0., 1.]);

        let matches = match_indices(&query, &vectors, DistanceType::L2).unwrap();

        let expected = ListArray::from_iter_primitive::<UInt32Type, _, _>(vec![
            Some(vec![Some(1), Some(0)]),
            None,
            None,
            Some(vec![Some(0), Some(2)]),
        ]);
        assert_eq!(matches, expected);
        assert!(match_indices(&Float32Array::from(vec![1.]), &vectors, DistanceType::L2).is_err());
    }
}
