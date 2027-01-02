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

/// An integer literal is an Int64, which the lookup converts to the Int32 keys.
#[tokio::test]
async fn test_int32_map_key_lookup() {
    let mut builder = MapBuilder::new(None, Int32Builder::new(), Int32Builder::new());
    for value in [10, 20] {
        builder.keys().append_value(1);
        builder.values().append_value(value);
        builder.append(true).unwrap();
    }
    let map = builder.finish();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "m",
        map.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(map) as ArrayRef]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let batch = dataset
        .scan()
        .project_with_transform(&[("y", "m[1]")])
        .unwrap()
        .filter("m[1] = 20")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "y"), vec![Some(20)]);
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

/// Row: `{entries: {x: 1, y: 2, key: 5}, k: {x: 3, y: 4, key: 6}}`, in a map
/// named with the
/// `entries`, `key` and `value` field names Lance writes.
async fn struct_map_dataset() -> Dataset {
    use arrow_array::builder::{MapFieldNames, StructBuilder};
    use arrow_schema::Fields;

    let value_fields = Fields::from(vec![
        ArrowField::new("x", DataType::Int32, true),
        ArrowField::new("y", DataType::Int32, true),
        ArrowField::new("key", DataType::Int32, true),
    ]);
    let names = MapFieldNames {
        entry: "entries".to_string(),
        key: "key".to_string(),
        value: "value".to_string(),
    };
    let mut builder = MapBuilder::new(
        Some(names),
        StringBuilder::new(),
        StructBuilder::from_fields(value_fields, 2),
    );
    for (key, x, y, z) in [("entries", 1, 2, 5), ("k", 3, 4, 6)] {
        builder.keys().append_value(key);
        let values = builder.values();
        values
            .field_builder::<Int32Builder>(0)
            .unwrap()
            .append_value(x);
        values
            .field_builder::<Int32Builder>(1)
            .unwrap()
            .append_value(y);
        values
            .field_builder::<Int32Builder>(2)
            .unwrap()
            .append_value(z);
        values.append(true);
    }
    builder.append(true).unwrap();
    let map = builder.finish();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("m", map.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0])) as ArrayRef,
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

/// A key named like the map's `entries` field is still a key lookup.
#[tokio::test]
async fn test_map_key_named_like_entries_field() {
    let dataset = struct_map_dataset().await;
    let batch = dataset
        .scan()
        .project_with_transform(&[("x", "m['entries'].x"), ("y", "m['k'].y")])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "x"), vec![Some(1)]);
    assert_eq!(int32_column(&batch, "y"), vec![Some(4)]);
}

/// `m['entries'].key` spells the map's own key path `m.entries.key`, but it is
/// a lookup, so `add_columns` reads the whole map to evaluate it.
#[tokio::test]
async fn test_map_key_lookup_spelling_a_map_child_in_add_columns() {
    let mut dataset = struct_map_dataset().await;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![(
                "z".to_string(),
                "m['entries'].key".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();
    let batch = dataset
        .scan()
        .project(&["z"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(int32_column(&batch, "z"), vec![Some(5)]);
}

/// A path to a real child of a map, unlike a key lookup, names that child:
/// dropping `m.entries.value.x` keeps the rest of the map.
#[tokio::test]
async fn test_drop_map_value_child_keeps_siblings() {
    let mut dataset = struct_map_dataset().await;

    dataset.drop_columns(&["m.entries.value.x"]).await.unwrap();

    let schema = dataset.schema();
    assert!(schema.field("m.entries.value.y").is_some());
    assert!(schema.field("m.entries.value.x").is_none());
    assert!(schema.field("m.entries.key").is_some());
}
