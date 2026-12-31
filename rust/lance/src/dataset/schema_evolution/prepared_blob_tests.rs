// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Tests of columns added from writer-prepared Blob v2 values.

use arrow_array::{ArrayRef, Int32Array, RecordBatchIterator, StructArray, UInt32Array};
use lance_file::version::LanceFileVersion;
use rstest::rstest;

use super::*;
use crate::dataset::{WriteMode, WriteParams};

/// A column added from writer-prepared Blob v2 values must be stored under the
/// logical Blob v2 type, as an append of the same values would store it.
/// Otherwise the table keeps the prepared children (`kind`, `blob_id`, ...) in
/// its schema and every later append or merge_insert of ordinary blob values
/// is refused with "Append with different schema".
#[rstest]
#[tokio::test]
async fn test_add_prepared_blob_v2_column_stores_logical_schema(
    #[values("reader", "udf", "all_nulls", "merge")] path: &str,
    #[values(false, true)] nested: bool,
) -> Result<()> {
    let id_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            [RecordBatch::try_new(
                id_schema.clone(),
                vec![Arc::new(Int32Array::from(vec![0, 1, 2]))],
            )],
            id_schema.clone(),
        ),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await?;
    assert_eq!(dataset.get_fragments().len(), 2);

    let mut prepared = crate::BlobDescriptorArrayBuilder::new("blob");
    if path == "all_nulls" {
        for _ in 0..3 {
            prepared.push_null()?;
        }
    } else {
        prepared.push_inline(b"abc".as_slice())?;
        prepared.push_inline(b"".as_slice())?;
        prepared.push_null()?;
    }
    let (prepared_field, prepared_values) = prepared.finish()?.into_parts();
    let (new_field, new_values): (ArrowField, ArrayRef) = if nested {
        let tags = Int32Array::from(vec![10, 11, 12]);
        let meta = StructArray::from(vec![
            (Arc::new(prepared_field.clone()), prepared_values),
            (
                Arc::new(ArrowField::new("tag", DataType::Int32, true)),
                Arc::new(tags) as ArrayRef,
            ),
        ]);
        (
            ArrowField::new("meta", meta.data_type().clone(), true),
            Arc::new(meta),
        )
    } else {
        (prepared_field, prepared_values)
    };
    let new_schema = Arc::new(ArrowSchema::new(vec![new_field.clone()]));
    let new_batch = RecordBatch::try_new(new_schema.clone(), vec![new_values.clone()])?;
    match path {
        "reader" => {
            dataset
                .add_columns(
                    NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                        [Ok(new_batch)],
                        new_schema,
                    ))),
                    None,
                    None,
                )
                .await?
        }
        "udf" => {
            let values = new_values.clone();
            let mapper_schema = new_schema.clone();
            let mapper = move |batch: &RecordBatch| {
                let ids = batch["id"].as_primitive::<arrow_array::types::Int32Type>();
                let indices =
                    UInt32Array::from_iter_values(ids.values().iter().map(|id| *id as u32));
                Ok(RecordBatch::try_new(
                    mapper_schema.clone(),
                    vec![arrow::compute::take(values.as_ref(), &indices, None)?],
                )?)
            };
            dataset
                .add_columns(
                    NewColumnTransform::BatchUDF(BatchUDF {
                        mapper: Box::new(mapper),
                        output_schema: new_schema,
                        result_checkpoint: None,
                    }),
                    Some(vec!["id".to_string()]),
                    None,
                )
                .await?
        }
        "all_nulls" => {
            dataset
                .add_columns(NewColumnTransform::AllNulls(new_schema), None, None)
                .await?
        }
        "merge" => {
            let right_schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                new_field,
            ]));
            let right = RecordBatch::try_new(
                right_schema.clone(),
                vec![Arc::new(Int32Array::from(vec![0, 1, 2])), new_values],
            )?;
            dataset
                .merge(
                    RecordBatchIterator::new([Ok(right)], right_schema),
                    "id",
                    "id",
                )
                .await?
        }
        _ => unreachable!(),
    }

    // The type the table stores for the new column.
    let stored = ArrowSchema::from(dataset.schema());
    let mut stored_blob = stored
        .field_with_name(if nested { "meta" } else { "blob" })
        .unwrap()
        .clone();
    if nested {
        let DataType::Struct(children) = stored_blob.data_type() else {
            panic!("meta is not a struct: {stored_blob:?}");
        };
        stored_blob = children.find("blob").unwrap().1.as_ref().clone();
    }

    // An ordinary append of logical blob values in the complete logical shape
    // (`data`, `uri`, `position`, `size`), which is what `lance.blob_array`
    // builds in Python.
    let logical_fields = lance_core::datatypes::BLOB_V2_LOGICAL_FIELDS.clone();
    let logical_field = ArrowField::new("blob", DataType::Struct(logical_fields.clone()), true)
        .with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::BLOB_V2_EXT_NAME.to_string(),
        )]));
    let appended: ArrayRef = Arc::new(StructArray::new(
        logical_fields,
        vec![
            Arc::new(arrow_array::LargeBinaryArray::from(vec![Some(
                b"xyz".as_slice(),
            )])),
            Arc::new(arrow_array::StringArray::from(vec![None::<&str>])),
            Arc::new(arrow_array::UInt64Array::from(vec![None::<u64>])),
            Arc::new(arrow_array::UInt64Array::from(vec![None::<u64>])),
        ],
        None,
    ));
    let (append_field, append_values): (ArrowField, ArrayRef) = if nested {
        let meta = StructArray::from(vec![
            (Arc::new(logical_field), appended),
            (
                Arc::new(ArrowField::new("tag", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![13])) as ArrayRef,
            ),
        ]);
        (
            ArrowField::new("meta", meta.data_type().clone(), true),
            Arc::new(meta),
        )
    } else {
        (logical_field, appended)
    };
    let append_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        append_field,
    ]));
    let append = RecordBatch::try_new(
        append_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![3])), append_values],
    )?;
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(append)], append_schema),
        crate::dataset::WriteDestination::Dataset(Arc::new(dataset)),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await?;

    // Stored under the logical Blob v2 type, not the prepared input shape.
    assert!(
        matches!(
            lance_table_runtime::blob::blob_v2_layout(&stored_blob),
            Some(lance_core::datatypes::BlobV2Layout::Logical)
        ),
        "stored {stored_blob:?}"
    );

    let column = if nested { "meta.blob" } else { "blob" };
    let dataset = Arc::new(dataset);
    let mut payloads = Vec::new();
    for blob in dataset.take_blobs_by_indices(&[0, 1, 2, 3], column).await? {
        payloads.push(match blob {
            Some(blob) => Some(blob.read().await?.to_vec()),
            None => None,
        });
    }
    let expected: Vec<Option<Vec<u8>>> = if path == "all_nulls" {
        vec![None, None, None, Some(b"xyz".to_vec())]
    } else {
        vec![
            Some(b"abc".to_vec()),
            Some(Vec::new()),
            None,
            Some(b"xyz".to_vec()),
        ]
    };
    assert_eq!(payloads, expected);
    if nested && path != "all_nulls" {
        // The sibling after the blob keeps the field id its data file was written with.
        let tags = dataset.scan().project(&["meta"])?.try_into_batch().await?;
        let tags = tags["meta"].as_struct()["tag"].clone();
        assert_eq!(
            tags.as_primitive::<arrow_array::types::Int32Type>(),
            &Int32Array::from(vec![10, 11, 12, 13])
        );
    }
    Ok(())
}
