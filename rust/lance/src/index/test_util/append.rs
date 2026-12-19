// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Append test fixtures shared by unit tests and the `index_suite`
//! integration target.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, FixedSizeListArray, Int32Array, RecordBatch};
use arrow_schema::Schema;
use lance_arrow::FixedSizeListArrayExt;

use crate::Dataset;

pub fn clustered_vector_batch(
    schema: Arc<Schema>,
    start_id: i32,
    rows: usize,
    dimension: usize,
    center: f32,
) -> (RecordBatch, Arc<FixedSizeListArray>) {
    let values = (0..rows)
        .flat_map(|row| {
            (0..dimension).map(move |column| center + row as f32 * 0.01 + column as f32 * 0.0001)
        })
        .collect::<Vec<_>>();
    let vectors = Arc::new(
        FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(values),
            dimension as i32,
        )
        .unwrap(),
    );
    let ids = Arc::new(Int32Array::from_iter_values(
        start_id..start_id + rows as i32,
    ));
    let batch = RecordBatch::try_new(schema, vec![ids, vectors.clone() as ArrayRef]).unwrap();
    (batch, vectors)
}

pub async fn nearest_id(
    dataset: &Dataset,
    query: &arrow_array::Float32Array,
    num_probes: usize,
) -> i32 {
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .nearest("vector", query, 1)
        .unwrap()
        .minimum_nprobes(num_probes)
        .maximum_nprobes(num_probes)
        .refine(1)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);
    result["id"]
        .as_primitive::<arrow::datatypes::Int32Type>()
        .value(0)
}
