// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Int32Array, ListArray, MapArray, RecordBatch, RecordBatchIterator,
    StringArray, StructArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::prelude::{SessionContext, col, lit};
use datafusion_substrait::substrait::proto::ExtendedExpression;
use lance_datafusion::substrait::encode_substrait;
use prost::Message;

use crate::Dataset;

async fn map_dataset() -> (Arc<Dataset>, Arc<ArrowSchema>) {
    let value_fields = vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Utf8, true),
    ];
    let value_type = DataType::Struct(value_fields.clone().into());
    let entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(
            vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", value_type, true),
            ]
            .into(),
        ),
        false,
    ));
    let item_fields = vec![Field::new("c", DataType::Int32, true)];
    let item_field = Arc::new(Field::new(
        "item",
        DataType::Struct(item_fields.clone().into()),
        true,
    ));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("m", DataType::Map(entries_field.clone(), false), true),
        Field::new("ls", DataType::List(item_field.clone()), true),
        Field::new("id", DataType::Int32, false),
    ]));

    let value_struct = StructArray::new(
        value_fields.into(),
        vec![
            Arc::new(Int32Array::from(vec![Some(10)])) as ArrayRef,
            Arc::new(StringArray::from(vec![Some("x")])) as ArrayRef,
        ],
        None,
    );
    let entries = StructArray::new(
        vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", value_struct.data_type().clone(), true),
        ]
        .into(),
        vec![
            Arc::new(StringArray::from(vec!["k0"])) as ArrayRef,
            Arc::new(value_struct) as ArrayRef,
        ],
        None,
    );
    let map_array = MapArray::new(
        entries_field,
        OffsetBuffer::new(vec![0i32, 1, 1, 1].into()),
        entries,
        Some(NullBuffer::from(vec![true, true, false])),
        false,
    );
    let item_struct = StructArray::new(
        item_fields.into(),
        vec![Arc::new(Int32Array::from(vec![Some(100)])) as ArrayRef],
        None,
    );
    let list_array = ListArray::new(
        item_field,
        OffsetBuffer::new(vec![0i32, 1, 1, 1].into()),
        Arc::new(item_struct),
        Some(NullBuffer::from(vec![true, true, false])),
    );
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(map_array) as ArrayRef,
            Arc::new(list_array) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let dataset = Arc::new(Dataset::write(reader, "memory://", None).await.unwrap());
    (dataset, schema)
}

#[tokio::test]
async fn test_filter_substrait_map_of_struct_datafusion_names() {
    let (dataset, schema) = map_dataset().await;
    let state = SessionContext::new().state();
    let bytes = encode_substrait(col("id").eq(lit(2i32)), schema, &state).unwrap();
    let envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
    assert_eq!(
        envelope.base_schema.as_ref().unwrap().names,
        ["m", "a", "b", "ls", "c", "id"]
    );

    let mut scanner = dataset.scan();
    scanner.filter_substrait(&bytes).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[2]);
    assert!(batch["m"].is_valid(0));
    assert_eq!(batch["m"].as_map().value_length(0), 0);
}

#[tokio::test]
async fn test_filter_substrait_map_of_struct_pyarrow_names() {
    let (dataset, schema) = map_dataset().await;
    let state = SessionContext::new().state();
    let bytes = encode_substrait(col("id").eq(lit(2i32)), schema, &state).unwrap();
    let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
    // PyArrow omits nested names below both Map and List types.
    envelope.base_schema.as_mut().unwrap().names =
        ["m", "ls", "id"].map(ToString::to_string).to_vec();
    let pyarrow_bytes = envelope.encode_to_vec();

    let mut scanner = dataset.scan();
    scanner.filter_substrait(&pyarrow_bytes).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[2]);
    assert!(batch["m"].is_valid(0));
    assert_eq!(batch["m"].as_map().value_length(0), 0);
}
