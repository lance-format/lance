// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A key lookup on a map column (`m['k']`) reads the whole map column in scan
//! projections, filters, `count_rows`, `delete` and `add_columns`.

use std::sync::Arc;

use arrow_array::builder::{Int32Builder, MapBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_file::version::LanceFileVersion;

use crate::Dataset;
use crate::dataset::{NewColumnTransform, WriteParams};

/// Rows: `{k: 1}`, `{k: 2, j: 3}` and a null map.
async fn map_dataset() -> Dataset {
    let mut builder = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
    builder.keys().append_value("k");
    builder.values().append_value(1);
    builder.append(true).unwrap();
    builder.keys().append_value("k");
    builder.values().append_value(2);
    builder.keys().append_value("j");
    builder.values().append_value(3);
    builder.append(true).unwrap();
    builder.append(false).unwrap();
    let map = builder.finish();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("m", map.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef,
            Arc::new(map) as ArrayRef,
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn int32_column(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Int32Type>()
        .iter()
        .collect()
}

#[tokio::test]
async fn test_map_key_lookup_in_projection() {
    let dataset = map_dataset().await;
    let batch = dataset
        .scan()
        .project_with_transform(&[("id", "id"), ("y", "m['k']"), ("z", "m['j']")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "id"), vec![Some(0), Some(1), Some(2)]);
    assert_eq!(int32_column(&batch, "y"), vec![Some(1), Some(2), None]);
    assert_eq!(int32_column(&batch, "z"), vec![None, Some(3), None]);
}

#[tokio::test]
async fn test_map_key_lookup_in_filter() {
    let dataset = map_dataset().await;
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter("m['k'] = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "id"), vec![Some(1)]);

    assert_eq!(
        dataset
            .count_rows(Some("m['k'] = 2".to_string()))
            .await
            .unwrap(),
        1
    );
}

#[tokio::test]
async fn test_map_key_lookup_in_delete() {
    let mut dataset = map_dataset().await;
    dataset.delete("m['k'] = 2").await.unwrap();
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "id"), vec![Some(0), Some(2)]);
}

#[tokio::test]
async fn test_map_key_lookup_in_add_columns() {
    let mut dataset = map_dataset().await;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("k".to_string(), "m['k']".to_string())]),
            None,
            None,
        )
        .await
        .unwrap();
    let batch = dataset
        .scan()
        .project(&["id", "k"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "k"), vec![Some(1), Some(2), None]);
}
