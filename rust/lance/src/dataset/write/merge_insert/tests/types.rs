// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
use crate::utils::test::data_file_schema;
use crate::{BlobArrayBuilder, blob_field};
use arrow_array::{GenericListArray, LargeBinaryArray, OffsetSizeTrait};
use lance_arrow::BLOB_META_KEY;
use lance_core::datatypes::{BlobHandling, OnMissing, OnTypeMismatch};

#[tokio::test]
async fn test_merge_insert_full_fragment_rewrite_with_json_columns() {
    // This test verifies the "all rows updated" fast path in handle_fragment
    // correctly converts Arrow JSON (Utf8) to Lance JSON (LargeBinary/JSONB)
    // before writing. Without conversion, the file would have Utf8 data (i32
    // offsets) but schema says LargeBinary (i64 offsets), causing decoder panic
    // on subsequent reads.
    //
    // To trigger the fast path we need:
    // 1. Subschema update (not all columns) → forces v1 update_fragments path
    // 2. ALL rows in a fragment updated → triggers the fast path
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, is_arrow_json_field};

    let test_dir = TempStrDir::default();
    let mut json_metadata = HashMap::new();
    json_metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Int64, true),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata.clone()),
    ]));
    // Small fragment so ALL rows will be updated
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(StringArray::from(vec![
                r#"{"x":1}"#,
                r#"{"x":2}"#,
                r#"{"x":3}"#,
            ])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let dataset = Arc::new(
        Dataset::write(reader, test_dir.as_ref(), Some(write_params))
            .await
            .unwrap(),
    );
    assert_eq!(dataset.get_fragments().len(), 1);

    // Subschema update: only provide [id, meta] (missing "name" and "score")
    // This forces the v1 path (update_fragments) instead of v2 (create_plan).
    // Update ALL rows → triggers the "all rows updated" fast path.
    let update_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata),
    ]));
    let update_batch = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])), // all rows
            Arc::new(StringArray::from(vec![
                r#"{"updated":true,"id":1}"#,
                r#"{"updated":true,"id":2}"#,
                r#"{"updated":true,"id":3}"#,
            ])),
        ],
    )
    .unwrap();
    let update_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        vec![Ok(update_batch)],
        update_schema,
    ));
    let stream = reader_to_stream(update_reader);

    // Execute merge_insert with subschema
    let mut builder = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()]).unwrap();
    builder.when_matched(WhenMatched::UpdateAll);
    builder.when_not_matched(WhenNotMatched::DoNothing);
    let job = builder.try_build().unwrap();
    let (updated_dataset, stats) = job.execute(stream).await.unwrap();

    assert_eq!(stats.num_updated_rows, 3);

    // Critical: read the data back. Without the fix, this would PANIC with:
    // "the offset of the new Buffer cannot exceed the existing Length:
    //  slice offset=0 Length=N selfLen=N/2"
    let batches = updated_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let result = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(result.num_rows(), 3);

    // Verify JSON column is in Arrow JSON format (Utf8) on read
    let result_schema = result.schema();
    let meta_field = result_schema.field_with_name("meta").unwrap();
    assert!(
        is_arrow_json_field(meta_field),
        "Expected Arrow JSON (Utf8 + arrow.json), got {:?}",
        meta_field
    );

    // Verify data correctness
    let metas = result
        .column_by_name("meta")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("meta should be StringArray after read conversion");
    for i in 0..3 {
        let val = metas.value(i);
        assert!(
            val.contains("updated"),
            "row {} should have updated meta, got: {}",
            i,
            val
        );
    }

    // Verify non-updated columns are preserved
    let scores = result
        .column_by_name("score")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(scores.values(), &[10, 20, 30]);

    // Also verify via take (exercises the take read conversion path)
    let take_result = updated_dataset
        .take(&[0, 1, 2], updated_dataset.schema().clone())
        .await
        .unwrap();
    let take_schema = take_result.schema();
    let take_meta_field = take_schema.field_with_name("meta").unwrap();
    assert!(
        is_arrow_json_field(take_meta_field),
        "take() should return Arrow JSON, got {:?}",
        take_meta_field
    );
}

#[tokio::test]
async fn test_merge_insert_subschema_with_json_columns() {
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;

    // Create a dataset with an Arrow JSON extension column
    let test_dir = TempStrDir::default();
    let mut json_metadata = HashMap::new();
    json_metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Int64, true),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata.clone()),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])),
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
            Arc::new(StringArray::from(vec![
                r#"{"x":1}"#,
                r#"{"x":2}"#,
                r#"{"x":3}"#,
                r#"{"x":4}"#,
                r#"{"x":5}"#,
            ])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Arc::new(
        Dataset::write(reader, test_dir.as_ref(), None)
            .await
            .unwrap(),
    );

    // Perform a subschema merge_insert: only update "meta" column (JSON type)
    // This exercises the update_fragments path with interleave_batches
    let update_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Utf8, true).with_metadata(json_metadata),
    ]));
    let update_batch = RecordBatch::try_new(
        update_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![2, 4])),
            Arc::new(StringArray::from(vec![
                r#"{"updated":true,"id":2}"#,
                r#"{"updated":true,"id":4}"#,
            ])),
        ],
    )
    .unwrap();
    let update_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
        vec![Ok(update_batch)],
        update_schema,
    ));
    let stream = reader_to_stream(update_reader);

    // Execute merge_insert with subschema (only id + meta columns)
    let mut builder = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()]).unwrap();
    builder.when_matched(WhenMatched::UpdateAll);
    builder.when_not_matched(WhenNotMatched::DoNothing);
    let job = builder.try_build().unwrap();
    let (updated_dataset, stats) = job.execute(stream).await.unwrap();

    // Verify: the merge should not fail with type mismatch
    assert_eq!(stats.num_updated_rows, 2);

    // Read back and verify the JSON column was updated correctly
    let batches = updated_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let result = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(result.num_rows(), 5);

    // Verify the "score" column (not in update) is preserved, and "meta" updated
    let ids = result
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let scores = result
        .column_by_name("score")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let metas = result
        .column_by_name("meta")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for i in 0..5 {
        let id = ids.value(i);
        let score = scores.value(i);
        let meta = metas.value(i);
        // score = id * 10, regardless of row order
        assert_eq!(score, id * 10, "id={} score mismatch", id);
        if id == 2 || id == 4 {
            assert!(
                meta.contains("updated"),
                "id={} should have updated meta, got: {}",
                id,
                meta
            );
        } else {
            assert!(
                meta.contains("\"x\""),
                "id={} should have original meta, got: {}",
                id,
                meta
            );
        }
    }
}

/// A legacy blob source merges into a 2.1 table, and into a 2.2 table whose
/// column is Blob v2. Partial + indexed patches the blob column in place,
/// which fails for Blob v2 sources too, so it is not covered here.
#[rstest::rstest]
#[case::full(false, false)]
#[case::full_indexed(true, false)]
#[case::partial(false, true)]
#[tokio::test]
async fn test_merge_insert_with_blob_v1_source_provides_blob(
    #[case] indexed: bool,
    #[case] partial: bool,
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[values(false, true)] delete_unmatched: bool,
) {
    use arrow_array::LargeBinaryArray;
    use arrow_schema::Schema as ArrowSchema;
    use lance_arrow::BLOB_META_KEY;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("blobs", DataType::LargeBinary, true).with_metadata(HashMap::from([(
            BLOB_META_KEY.to_string(),
            "true".to_string(),
        )])),
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let make_batch = |blob_values: Vec<Option<&[u8]>>, ids, others| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(LargeBinaryArray::from(blob_values)),
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(others)),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_batch(
                vec![Some(b"foo"), Some(b"bar")],
                vec![0, 1],
                vec![10, 20],
            ))],
            schema.clone(),
        ),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let mut batch = make_batch(vec![Some(b"baz"), Some(b"qux")], vec![1, 2], vec![200, 300]);
    if partial {
        batch = batch.project(&[0, 1]).unwrap();
    }
    let source = Box::new(RecordBatchIterator::new(
        vec![Ok(batch.clone())],
        batch.schema(),
    ));

    let mut builder =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    builder
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    if delete_unmatched {
        builder.when_not_matched_by_source(WhenNotMatchedBySource::Delete);
    }
    let (new_dataset, _) = builder
        .try_build()
        .unwrap()
        .execute_reader(source)
        .await
        .unwrap();

    let ids = new_dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = ids["id"]
        .as_primitive::<arrow_array::types::Int64Type>()
        .values();
    let indices: Vec<u64> = (0..ids.len() as u64).collect();
    let blobs = new_dataset
        .take_blobs_by_indices(&indices, "blobs")
        .await
        .unwrap();
    let mut actual = Vec::new();
    for (id, blob) in ids.iter().zip(blobs) {
        actual.push((*id, blob.unwrap().read().await.unwrap().to_vec()));
    }
    actual.sort();
    let mut expected = vec![(1, b"baz".to_vec()), (2, b"qux".to_vec())];
    if !delete_unmatched {
        expected.insert(0, (0, b"foo".to_vec()));
    }
    assert_eq!(actual, expected);
}

fn blob_list<O: OffsetSizeTrait>(payloads: &[&[u8]], legacy: bool) -> ArrayRef {
    let (item, values): (Field, ArrayRef) = if legacy {
        (
            Field::new("item", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
            Arc::new(LargeBinaryArray::from(payloads.to_vec())),
        )
    } else {
        let mut builder = BlobArrayBuilder::new(payloads.len());
        for payload in payloads {
            builder.push_bytes(payload).unwrap();
        }
        (blob_field("item", true), builder.finish().unwrap())
    };
    Arc::new(GenericListArray::<O>::new(
        Arc::new(item),
        OffsetBuffer::from_lengths(std::iter::repeat_n(1, payloads.len())),
        values,
        None,
    ))
}

#[rstest::rstest]
#[case::full(false, false)]
#[case::full_indexed(true, false)]
#[case::partial_indexed(true, true)]
#[tokio::test]
async fn test_merge_insert_legacy_blob_lists(#[case] indexed: bool, #[case] partial: bool) {
    let make_batch = |is_source| {
        let (ids, payloads, flags): (_, [&[u8]; 2], _) = if is_source {
            ([1, 2], [b"updated", b"inserted"], [200, 300])
        } else {
            ([0, 1], [b"keep", b"old"], [10, 20])
        };
        let flags: ArrayRef = Arc::new(Int64Array::from(flags.to_vec()));
        // The source's ordinary struct child is non-nullable; the target's is nullable.
        let flag = Arc::new(Field::new("flag", DataType::Int64, !is_source));
        let attrs = Arc::new(StructArray::from(vec![(flag, flags.clone())])) as ArrayRef;
        RecordBatch::try_from_iter_with_nullable([
            (
                "id",
                Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef,
                false,
            ),
            ("list_blobs", blob_list::<i32>(&payloads, is_source), true),
            (
                "large_list_blobs",
                blob_list::<i64>(&payloads, is_source),
                true,
            ),
            ("attrs", attrs, true),
            ("other", flags, true),
        ])
        .unwrap()
    };
    let mut dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![make_batch(false)])
        .await
        .unwrap();
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let dataset = Arc::new(dataset);
    let make_job = || {
        MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
    };
    let source = make_batch(true);
    if !indexed {
        let wrong_width = RecordBatch::try_from_iter([
            ("id", source["id"].clone()),
            ("list_blobs", source["large_list_blobs"].clone()),
        ])
        .unwrap();
        let error = make_job()
            .execute_batches(vec![wrong_width])
            .await
            .unwrap_err();
        assert!(
            matches!(&error, Error::SchemaMismatch { difference, .. }
                if difference.contains("list_blobs") && difference.contains("large_list")),
            "{error}"
        );
    }
    let source = if partial {
        source.project(&[0, 1, 2, 3]).unwrap()
    } else {
        source
    };
    let (dataset, stats) = make_job().execute_batches(vec![source]).await.unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    assert_eq!(stats.num_inserted_rows, 1);

    let batch = dataset
        .scan()
        .blob_handling(BlobHandling::AllBinary)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 3);
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let lists = batch["list_blobs"].as_list::<i32>();
    let large_lists = batch["large_list_blobs"].as_list::<i64>();
    let flags = batch["attrs"].as_struct()["flag"].as_primitive::<arrow_array::types::Int64Type>();
    let others = batch["other"].as_primitive::<arrow_array::types::Int64Type>();
    let expected: [(i64, &[u8], i64, Option<i64>); 3] = [
        (0, b"keep", 10, Some(10)),
        (1, b"updated", 200, Some(if partial { 20 } else { 200 })),
        (2, b"inserted", 300, (!partial).then_some(300)),
    ];
    for (id, payload, flag, other) in expected {
        let row = ids.iter().position(|value| value == Some(id)).unwrap();
        assert_eq!(lists.value(row).as_binary::<i64>().value(0), payload);
        assert_eq!(large_lists.value(row).as_binary::<i64>().value(0), payload);
        assert_eq!(flags.value(row), flag);
        assert_eq!(others.is_valid(row).then(|| others.value(row)), other);
    }
}

#[tokio::test]
async fn test_partial_merge_insert_with_reordered_blob_struct_children() {
    let int = |value: i64| Arc::new(Int64Array::from(vec![value])) as ArrayRef;
    let info = |children: [(&str, ArrayRef); 2]| {
        Arc::new(StructArray::from(
            RecordBatch::try_from_iter(children).unwrap(),
        )) as ArrayRef
    };
    let target_info = info([
        ("blobs", blob_list::<i32>(&[b"old"], false)),
        ("flag", int(10)),
    ]);
    let target = RecordBatch::try_from_iter_with_nullable([
        ("id", int(1), false),
        ("info", target_info, false),
        ("other", int(0), true),
    ])
    .unwrap();
    let dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![target])
        .await
        .unwrap();
    let source_info = info([
        ("flag", int(55)),
        ("blobs", blob_list::<i32>(&[b"inserted"], false)),
    ]);
    let source = RecordBatch::try_from_iter([("id", int(2)), ("info", source_info)]).unwrap();
    let (dataset, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    assert_eq!(stats.num_inserted_rows, 1);
    let batch = dataset
        .scan()
        .blob_handling(BlobHandling::AllBinary)
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    let info = batch["info"].as_struct();
    let flag = info["flag"].as_primitive::<arrow_array::types::Int64Type>();
    let blobs = info["blobs"].as_list::<i32>().value(0);
    assert_eq!(flag.value(0), 55);
    assert_eq!(blobs.as_binary::<i64>().value(0), b"inserted");
}

#[tokio::test]
async fn test_partial_merge_insert_preserves_promoted_blob_list_file_schema() {
    // Creating a 2.2 table from legacy inputs reproduces the historical list
    // tags around Blob v2 items.
    let target = RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int64Array::from(vec![1])) as ArrayRef, false),
        (
            "other",
            Arc::new(Int64Array::from(vec![10])) as ArrayRef,
            true,
        ),
        ("list_blobs", blob_list::<i32>(&[b"old"], true), true),
        ("large_list_blobs", blob_list::<i64>(&[b"old"], true), true),
    ])
    .unwrap();
    let mut dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![target])
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let original_schema = dataset.schema();
    let list_fields = [("list_blobs", "list"), ("large_list_blobs", "large_list")];
    for (name, tag) in list_fields {
        let field = original_schema.field(name).unwrap();
        assert_eq!(field.logical_type.as_str(), tag);
        assert!(field.children[0].is_blob_v2());
    }

    let source = RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int64Array::from(vec![2])) as ArrayRef, false),
        ("list_blobs", blob_list::<i32>(&[b"legacy"], true), true),
        (
            "large_list_blobs",
            blob_list::<i64>(&[b"native"], false),
            true,
        ),
    ])
    .unwrap();
    let source_schema = lance_core::datatypes::Schema::try_from(source.schema().as_ref()).unwrap();
    // The legacy item forces the projection fallback. The native item would
    // expose a fallback that rewrites the target's original list tag.
    let error = original_schema
        .project_by_schema(&source_schema, OnMissing::Error, OnTypeMismatch::Error)
        .unwrap_err();
    assert!(
        matches!(&error, Error::Schema { .. }) && error.to_string().contains("incompatible fields"),
        "{error}"
    );

    let UncommittedMergeInsert {
        transaction, stats, ..
    } = MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_uncommitted_batches(vec![source])
        .await
        .unwrap();
    assert_eq!(stats.num_inserted_rows, 1);
    assert_eq!(stats.num_updated_rows, 0);

    let Operation::Update {
        update_mode: Some(RewriteColumns),
        new_fragments,
        ..
    } = &transaction.operation
    else {
        panic!("Expected the partial merge write path");
    };
    let [fragment] = new_fragments.as_slice() else {
        panic!("Expected one inserted fragment");
    };
    let file_schema = data_file_schema(&dataset, &fragment.files[0].path).await;
    for (name, _) in list_fields {
        let original = original_schema.field(name).unwrap();
        let input = source_schema.field(name).unwrap();
        assert_ne!(input.id, original.id, "{name}");
        assert_ne!(input.children[0].id, original.children[0].id, "{name}");
        let written = file_schema.field(name).unwrap();
        assert_eq!(written.logical_type, original.logical_type, "{name}");
        assert_eq!(written.id, original.id, "{name}");
        assert_eq!(written.children[0].id, original.children[0].id, "{name}");
    }

    let dataset = CommitBuilder::new(dataset)
        .execute(transaction)
        .await
        .unwrap();
    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    scanner.filter("id = 2").unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    let list = batch["list_blobs"].as_list::<i32>().value(0);
    let large_list = batch["large_list_blobs"].as_list::<i64>().value(0);
    assert_eq!(list.as_binary::<i64>().value(0), b"legacy");
    assert_eq!(large_list.as_binary::<i64>().value(0), b"native");
    assert!(batch["other"].is_null(0));
}

#[rstest::rstest]
#[tokio::test]
async fn test_merge_insert_preserves_range_in_promoted_blob_list(
    #[values(false, true)] indexed: bool,
) {
    let make_batch = |item: Field, values: ArrayRef| {
        let blobs: ArrayRef = Arc::new(ListArray::new(
            Arc::new(item),
            OffsetBuffer::from_lengths([1]),
            values,
            None,
        ));
        RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
            ("blobs", blobs),
        ])
        .unwrap()
    };

    let test_dir = TempStrDir::default();
    let uri = format!("{test_dir}/table.lance");
    let object = format!("{test_dir}/object.bin");
    std::fs::write(&object, b"0123456789").unwrap();

    let target = RecordBatch::try_from_iter([
        ("id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        ("blobs", blob_list::<i32>(&[b"old"], true)),
    ])
    .unwrap();
    let mut dataset = InsertBuilder::new(uri.as_str())
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
        .execute(vec![target])
        .await
        .unwrap();
    let target_field = dataset.schema().field("blobs").unwrap();
    // Promoting the item leaves the historical list tag and a minimal Blob v2 schema.
    assert_eq!(target_field.logical_type.to_string(), "list");
    assert!(target_field.children[0].is_blob_v2());
    assert_eq!(target_field.children[0].children.len(), 2);
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let external_uri = Url::from_file_path(&object).unwrap().to_string();
    let source = make_batch(
        complete_blob_v2_field("item", true),
        complete_blob_v2_array(
            vec![None],
            vec![Some(external_uri)],
            vec![Some(2)],
            vec![Some(3)],
            None,
        ),
    );
    let (_, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .with_params(&WriteParams {
            allow_external_blob_outside_bases: true,
            ..Default::default()
        })
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);

    let dataset = crate::dataset::builder::DatasetBuilder::from_uri(&uri)
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let batch = dataset
        .scan()
        .blob_handling(BlobHandling::AllBinary)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);
    let blobs = batch["blobs"].as_list::<i32>().value(0);
    assert_eq!(blobs.as_binary::<i64>().value(0), b"234");
}

#[tokio::test]
async fn test_merge_insert_with_blob_v2_source_provides_blob() {
    use crate::{BlobArrayBuilder, blob_field};
    use arrow_schema::Schema as ArrowSchema;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        blob_field("blobs", true),
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let make_batch = |blob_values: &[&[u8]], ids, others| {
        let mut blobs = BlobArrayBuilder::new(blob_values.len());
        for value in blob_values {
            blobs.push_bytes(value).unwrap();
        }
        RecordBatch::try_new(
            schema.clone(),
            vec![
                blobs.finish().unwrap(),
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(others)),
            ],
        )
        .unwrap()
    };
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(make_batch(&[b"foo", b"bar"], vec![0, 1], vec![10, 20]))],
                schema.clone(),
            ),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let source = Box::new(RecordBatchIterator::new(
        vec![Ok(make_batch(
            &[b"baz", b"qux"],
            vec![1, 2],
            vec![200, 300],
        ))],
        schema,
    ));

    let job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    let (new_dataset, _) = job.execute_reader(source).await.unwrap();
    let blobs = new_dataset
        .take_blobs_by_indices(&[0, 1, 2], "blobs")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"foo"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"baz"
    );
    assert_eq!(
        blobs[2].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"qux"
    );
}

/// A partial-schema source carrying a Blob v2 column updates and inserts
/// whether or not the join key has a scalar index.
#[rstest::rstest]
#[tokio::test]
async fn test_merge_insert_partial_blob_v2_source(#[values(false, true)] indexed: bool) {
    use crate::{BlobArrayBuilder, blob_field};
    use arrow_schema::Schema as ArrowSchema;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        blob_field("blobs", true),
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let make_batch = |blob_values: &[&[u8]], ids: Vec<i64>| {
        let mut blobs = BlobArrayBuilder::new(blob_values.len());
        for value in blob_values {
            blobs.push_bytes(value).unwrap();
        }
        let others = ids.iter().map(|id| id * 10).collect::<Vec<_>>();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                blobs.finish().unwrap(),
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(others)),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(make_batch(&[b"foo", b"bar"], vec![0, 1]))],
            schema.clone(),
        ),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let source = make_batch(&[b"baz", b"qux"], vec![1, 2])
        .project(&[0, 1])
        .unwrap();
    let source = Box::new(RecordBatchIterator::new(
        vec![Ok(source.clone())],
        source.schema(),
    ));

    let (new_dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(source)
        .await
        .unwrap();

    let batch = new_dataset
        .scan()
        .project(&["id", "other"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let blobs = new_dataset
        .take_blobs_by_indices(&[0, 1, 2], "blobs")
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let others = batch["other"].as_primitive::<arrow_array::types::Int64Type>();
    let mut actual = Vec::new();
    for (row, blob) in blobs.into_iter().enumerate() {
        actual.push((
            ids.value(row),
            others.is_valid(row).then(|| others.value(row)),
            blob.unwrap().read().await.unwrap().to_vec(),
        ));
    }
    actual.sort();
    assert_eq!(
        actual,
        vec![
            (0, Some(0), b"foo".to_vec()),
            (1, Some(10), b"baz".to_vec()),
            (2, None, b"qux".to_vec()),
        ]
    );
}

#[tokio::test]
async fn test_merge_insert_preserves_carried_external_blob() {
    use crate::{BlobArrayBuilder, blob_field};

    let dataset_dir = TempStrDir::default();
    let external_dir = TempStrDir::default();
    let external_path = format!("{external_dir}/external.bin");
    std::fs::write(&external_path, b"external blob").unwrap();
    let external_uri = Url::from_file_path(&external_path).unwrap().to_string();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        blob_field("payload", true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_uri(external_uri.clone()).unwrap();
    blobs.push_bytes(b"internal blob").unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            blobs.finish().unwrap(),
            Arc::new(StringArray::from(vec!["a", "other"])),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &dataset_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 1,
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(dataset.get_fragments().len(), 2);

    let source = record_batch!(("id", Int64, [1]), ("tag", Utf8, ["updated"])).unwrap();
    let job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap();
    let (dataset, _) = job
        .execute_reader(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        ))
        .await
        .unwrap();

    let dataset = Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await);
    let result = dataset
        .scan()
        .project(&["id", "tag"])
        .unwrap()
        .scan_in_order(true)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2);
    let ids = result["id"].as_primitive::<arrow_array::types::Int64Type>();
    let row = ids.values().iter().position(|id| *id == 1).unwrap();
    assert_eq!(result["tag"].as_string::<i32>().value(row), "updated");
    let blobs = dataset
        .take_blobs_by_indices(&[row as u64], "payload")
        .await
        .unwrap();
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), lance_core::datatypes::BlobKind::External);
    assert_eq!(blob.uri(), Some(external_uri.as_str()));
    assert_eq!(blob.read().await.unwrap().as_ref(), b"external blob");

    let mut source_blob = BlobArrayBuilder::new(1);
    source_blob.push_uri(external_uri).unwrap();
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            source_blob.finish().unwrap(),
            Arc::new(StringArray::from(vec!["another update"])),
        ],
    )
    .unwrap();
    let job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap();
    let error = job
        .execute_reader(RecordBatchIterator::new(vec![Ok(source)], schema))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("in field 'payload' is outside registered external bases"),
        "{error:?}"
    );
}

#[tokio::test]
async fn test_merge_insert_with_complete_blob_v2_preserves_schema() {
    use arrow_schema::Schema as ArrowSchema;
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    use lance_core::datatypes::BLOB_V2_LOGICAL_FIELDS;

    let test_dir = TempStrDir::default();
    let blob_field = Field::new(
        "blobs",
        DataType::Struct(BLOB_V2_LOGICAL_FIELDS.clone()),
        true,
    )
    .with_metadata(HashMap::from([(
        ARROW_EXT_NAME_KEY.to_string(),
        BLOB_V2_EXT_NAME.to_string(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![
        blob_field,
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let make_batch = |blob_values: &[&[u8]], ids, others| {
        let blobs: arrow_array::ArrayRef = Arc::new(
            StructArray::try_new(
                BLOB_V2_LOGICAL_FIELDS.clone(),
                vec![
                    Arc::new(arrow_array::LargeBinaryArray::from_iter(
                        blob_values.iter().map(|value| Some(*value)),
                    )),
                    Arc::new(StringArray::from(vec![None::<&str>; blob_values.len()])),
                    Arc::new(UInt64Array::from(vec![None::<u64>; blob_values.len()])),
                    Arc::new(UInt64Array::from(vec![None::<u64>; blob_values.len()])),
                ],
                None,
            )
            .unwrap(),
        );
        RecordBatch::try_new(
            schema.clone(),
            vec![
                blobs,
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(others)),
            ],
        )
        .unwrap()
    };
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(make_batch(&[b"foo", b"bar"], vec![0, 1], vec![10, 20]))],
                schema.clone(),
            ),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let source = Box::new(RecordBatchIterator::new(
        vec![Ok(make_batch(
            &[b"baz", b"qux"],
            vec![1, 2],
            vec![200, 300],
        ))],
        schema,
    ));

    let job = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    let (new_dataset, _) = job.execute_reader(source).await.unwrap();
    let dataset_schema = ArrowSchema::from(new_dataset.schema());
    let DataType::Struct(blob_children) =
        dataset_schema.field_with_name("blobs").unwrap().data_type()
    else {
        panic!("expected complete logical blob struct after merge insert");
    };
    assert_eq!(blob_children.as_ref(), BLOB_V2_LOGICAL_FIELDS.as_ref());
    let blobs = new_dataset
        .take_blobs_by_indices(&[0, 1, 2], "blobs")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"foo"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"baz"
    );
    assert_eq!(
        blobs[2].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"qux"
    );
}

/// `with_params` reaches every path that writes a source's Blob values:
/// the v2 plan for a full-schema source and for a partial source that
/// updates, the indexed full-schema path, and the indexed partial-schema
/// insert. Each refuses a source URI outside the registered bases by
/// default, and stores it as an external reference when the caller allows
/// references outside the bases.
#[rstest::rstest]
#[case::v2_full(false, false, true)]
#[case::v2_partial_update(false, true, true)]
#[case::indexed_full(true, false, true)]
#[case::indexed_partial_insert(true, true, false)]
#[tokio::test]
async fn test_merge_insert_with_params_stores_external_blob_outside_bases(
    #[case] indexed: bool,
    #[case] partial: bool,
    #[case] update: bool,
    #[values(false, true)] allow: bool,
) {
    use crate::{BlobArrayBuilder, blob_field};
    use arrow_schema::Schema as ArrowSchema;

    let test_dir = TempStrDir::default();
    let outside = format!("{test_dir}/outside");
    std::fs::create_dir_all(&outside).unwrap();
    let outside_uri = |name: &str, bytes: &[u8]| {
        let path = format!("{outside}/{name}");
        std::fs::write(&path, bytes).unwrap();
        format!("file://{path}")
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        blob_field("blobs", true),
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let mut managed = BlobArrayBuilder::new(2);
    managed.push_bytes(b"foo").unwrap();
    managed.push_bytes(b"bar").unwrap();
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            managed.finish().unwrap(),
            Arc::new(Int64Array::from(vec![0, 1])),
            Arc::new(Int64Array::from(vec![0, 10])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial)], schema.clone()),
        &format!("{test_dir}/dataset"),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }

    let mut external = BlobArrayBuilder::new(2);
    external.push_uri(outside_uri("one", b"one")).unwrap();
    external.push_uri(outside_uri("two", b"two")).unwrap();
    let mut source = RecordBatch::try_new(
        schema.clone(),
        vec![
            external.finish().unwrap(),
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    if partial {
        source = source.project(&[0, 1]).unwrap();
    }

    let mut builder =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    builder
        .when_matched(if update {
            WhenMatched::UpdateAll
        } else {
            WhenMatched::DoNothing
        })
        .when_not_matched(WhenNotMatched::InsertAll);
    if allow {
        builder.with_params(&WriteParams {
            allow_external_blob_outside_bases: true,
            ..Default::default()
        });
    }
    let result = builder
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await;
    if !allow {
        let error = result.expect_err("a URI outside the bases is refused by default");
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("outside registered external bases"),
            "{error}"
        );
        return;
    }
    let (new_dataset, _) = result.unwrap();
    let new_dataset =
        Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&new_dataset).await);

    let ids = new_dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = ids["id"].as_primitive::<arrow_array::types::Int64Type>();
    let blobs = new_dataset
        .take_blobs_by_indices(&(0..ids.len() as u64).collect::<Vec<_>>(), "blobs")
        .await
        .unwrap();
    let mut actual = Vec::new();
    for (row, blob) in blobs.into_iter().enumerate() {
        let blob = blob.unwrap();
        let external = blob.uri().is_some();
        actual.push((
            ids.value(row),
            blob.read().await.unwrap().to_vec(),
            external,
        ));
    }
    actual.sort();
    let matched = if update {
        (1, b"one".to_vec(), true)
    } else {
        (1, b"bar".to_vec(), false)
    };
    assert_eq!(
        actual,
        vec![
            (0, b"foo".to_vec(), false),
            matched,
            (2, b"two".to_vec(), true)
        ]
    );
}

/// The file options of `with_params` reach every path that writes new
/// rows: with one row per file, three inserted rows make three fragments.
#[rstest::rstest]
#[case::v2_full(false, false)]
#[case::indexed_full(true, false)]
#[case::indexed_partial(true, true)]
#[tokio::test]
async fn test_merge_insert_with_params_applies_file_options_on_every_path(
    #[case] indexed: bool,
    #[case] partial: bool,
    #[values(false, true)] with_params: bool,
) {
    let initial = record_batch!(("id", Int64, [0, 1]), ("value", Int64, [0, 10])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    if indexed {
        dataset
            .create_index(
                &["id"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let before = dataset.get_fragments().len();
    let mut source =
        record_batch!(("id", Int64, [2, 3, 4]), ("value", Int64, [20, 30, 40])).unwrap();
    if partial {
        source = source.project(&[0]).unwrap();
    }

    let mut builder =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    builder
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    if with_params {
        builder.with_params(&WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        });
    }
    let (new_dataset, stats) = builder
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source.clone())],
            source.schema(),
        )))
        .await
        .unwrap();

    assert_eq!(stats.num_inserted_rows, 3);
    assert_eq!(
        new_dataset.get_fragments().len() - before,
        if with_params { 3 } else { 1 }
    );
}

fn string_representation(data_type: &DataType, values: &[Option<&str>]) -> ArrayRef {
    let strings: ArrayRef = Arc::new(StringArray::from(values.to_vec()));
    arrow_cast::cast(&strings, data_type).unwrap()
}

/// A merge source may hold the target's string columns, the join key
/// included, in any string representation; matched and inserted rows are
/// stored and read back as the target's.
#[rstest::rstest]
#[case::large_utf8(DataType::LargeUtf8)]
#[case::utf8_view(DataType::Utf8View)]
#[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::LargeUtf8)))]
#[tokio::test]
async fn test_merge_insert_converts_string_representations(
    #[case] source_type: DataType,
    #[values(false, true)] subschema: bool,
    #[values(false, true)] batches: bool,
) {
    let target_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Int64, true),
    ]));
    let target = RecordBatch::try_new(
        target_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(StringArray::from(vec![Some("old a"), Some("old b")])),
            Arc::new(Int64Array::from(vec![1, 2])),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(target)], target_schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap(),
    );

    let mut source_fields = vec![
        Field::new("key", source_type.clone(), false),
        Field::new("name", source_type.clone(), true),
    ];
    let mut source_columns = vec![
        string_representation(&source_type, &[Some("b"), Some("c")]),
        string_representation(
            &source_type,
            &[None, Some("a value longer than twelve bytes")],
        ),
    ];
    if !subschema {
        source_fields.push(Field::new("score", DataType::Int64, true));
        source_columns.push(Arc::new(Int64Array::from(vec![20, 30])));
    }
    let source_schema = Arc::new(Schema::new(source_fields));
    let source = RecordBatch::try_new(source_schema.clone(), source_columns).unwrap();

    let job = MergeInsertBuilder::try_new(dataset.clone(), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap();
    let (merged, stats) = if batches {
        job.execute_batches(vec![source]).await.unwrap()
    } else {
        job.execute_reader(RecordBatchIterator::new(vec![Ok(source)], source_schema))
            .await
            .unwrap()
    };
    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (1, 1));

    assert_eq!(Schema::from(merged.schema()), *target_schema);
    let result = merged
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "key".to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.schema().fields(), target_schema.fields());
    assert_eq!(
        result["key"].as_string::<i32>().iter().collect::<Vec<_>>(),
        [Some("a"), Some("b"), Some("c")]
    );
    assert_eq!(
        result["name"].as_string::<i32>().iter().collect::<Vec<_>>(),
        [
            Some("old a"),
            None,
            Some("a value longer than twelve bytes")
        ]
    );
    let expected_scores = if subschema {
        [Some(1), Some(2), None]
    } else {
        [Some(1), Some(20), Some(30)]
    };
    assert_eq!(
        result["score"]
            .as_primitive::<arrow_array::types::Int64Type>()
            .iter()
            .collect::<Vec<_>>(),
        expected_scores
    );
}

/// A merge source column of another family is still rejected, naming it.
#[tokio::test]
async fn test_merge_insert_rejects_binary_source_for_string_column() {
    let target_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let target = RecordBatch::try_new(
        target_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["a"])),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(target)], target_schema),
            "memory://",
            None,
        )
        .await
        .unwrap(),
    );
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("name", DataType::LargeBinary, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema,
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(arrow_array::LargeBinaryArray::from(vec![&b"b"[..]])),
        ],
    )
    .unwrap();
    let error = MergeInsertBuilder::try_new(dataset, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap_err();
    assert!(error.to_string().contains("name"), "{error}");
}

/// Yields one batch after a delay, so partitions finish out of order.
#[derive(Debug)]
struct DelayedPartition {
    batch: RecordBatch,
    delay: std::time::Duration,
}

impl PartitionStream for DelayedPartition {
    fn schema(&self) -> &Arc<Schema> {
        self.batch.schema_ref()
    }

    fn execute(
        &self,
        _context: Arc<datafusion::execution::TaskContext>,
    ) -> SendableRecordBatchStream {
        let batch = self.batch.clone();
        let delay = self.delay;
        Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::once(async move {
                tokio::time::sleep(delay).await;
                Ok(batch)
            }),
        ))
    }
}

/// Converting a source keeps `FirstSeen` picking the row of the first
/// partition, even when a later partition is ready sooner.
#[rstest::rstest]
#[case::unconverted(DataType::Utf8)]
#[case::large_utf8(DataType::LargeUtf8)]
#[case::utf8_view(DataType::Utf8View)]
#[case::dictionary(DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)))]
#[tokio::test]
async fn test_merge_insert_conversion_keeps_first_seen_order(#[case] source_type: DataType) {
    let target = record_batch!(("id", Int32, [1]), ("value", Utf8, [Some("old")])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(target.clone())], target.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("value", source_type.clone(), true),
    ]));
    let partitions = [("first", 80), ("second", 0)]
        .into_iter()
        .map(|(value, delay_ms)| {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2])),
                    string_representation(&source_type, &[Some(value), Some(value)]),
                ],
            )
            .unwrap();
            Arc::new(DelayedPartition {
                batch,
                delay: std::time::Duration::from_millis(delay_ms),
            }) as Arc<dyn PartitionStream>
        })
        .collect();
    let provider = Arc::new(StreamingTable::try_new(schema, partitions).unwrap());

    let (merged, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .source_dedupe_behavior(SourceDedupeBehavior::FirstSeen)
        .try_build()
        .unwrap()
        .execute_provider(provider)
        .await
        .unwrap();
    assert_eq!(
        (
            stats.num_updated_rows,
            stats.num_inserted_rows,
            stats.num_skipped_duplicates
        ),
        (1, 1, 2)
    );
    let result = merged
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "id".to_string(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        result["value"]
            .as_string::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [Some("first"), Some("first")]
    );
}

/// A merge keyed on a JSON column must match a source given as Arrow JSON text
/// against the stored documents. The join compares the key in the stored form
/// (JSONB), so the source text is converted before the join; handed over as
/// text it never compared equal and every source row was inserted again, even
/// a document that exists in the target. Documents are compared by content: a
/// differently formatted spelling of a stored document matches too. The source
/// text may be stored as `Utf8View` as well as `Utf8`.
#[rstest::rstest]
#[case::utf8(DataType::Utf8)]
#[case::utf8_view(DataType::Utf8View)]
#[tokio::test]
async fn test_merge_insert_on_json_key_matches_text_source(#[case] source_type: DataType) {
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;

    let json_metadata: HashMap<String, String> = [(
        ARROW_EXT_NAME_KEY.to_string(),
        ARROW_JSON_EXT_NAME.to_string(),
    )]
    .into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("json", DataType::Utf8, false).with_metadata(json_metadata),
        Field::new("value", DataType::Int32, false),
    ]));
    let docs = |rows: &[(&str, i32)]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    rows.iter().map(|(doc, _)| *doc).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|(_, value)| *value).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(docs(&[
                (r#"{"p":"a"}"#, 1),
                (r#"{"p":"b"}"#, 2),
                (r#"{"p":"c"}"#, 3),
            ]))],
            schema.clone(),
        ),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // The first row repeats a stored document byte for byte, the second is the
    // same document as a stored one spelled with other whitespace, and the
    // third is new.
    let source = docs(&[
        (r#"{"p":"b"}"#, 20),
        (r#"{"p": "c"}"#, 30),
        (r#"{"p":"d"}"#, 40),
    ]);
    let source_schema = Arc::new(Schema::new(vec![
        schema.field(0).clone().with_data_type(source_type.clone()),
        schema.field(1).clone(),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            arrow_cast::cast(source.column(0), &source_type).unwrap(),
            source.column(1).clone(),
        ],
    )
    .unwrap();
    let (dataset, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["json".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        )))
        .await
        .unwrap();
    assert_eq!(
        (stats.num_updated_rows, stats.num_inserted_rows),
        (2, 1),
        "documents that exist in the target must be updated, not inserted again"
    );

    let batch = dataset
        .scan()
        .project(&["value"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut values = batch["value"].as_primitive::<Int32Type>().values().to_vec();
    values.sort();
    assert_eq!(values, vec![1, 20, 30, 40]);
}

#[tokio::test]
async fn test_indexed_partial_merge_insert_reclaims_managed_blob_payloads_on_conflict() {
    use crate::{BlobArrayBuilder, blob_field};
    use arrow_schema::Schema as ArrowSchema;
    use lance_table::format::{IndexMetadata, Manifest};
    use lance_table::io::commit::{
        CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
        RenameCommitHandler,
    };
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Debug)]
    struct InjectOverwriteConflictHandler {
        uri: String,
        blobs_dir: std::path::PathBuf,
        schema: Arc<ArrowSchema>,
        racer_payload: Vec<u8>,
        saw_staged_blob: Arc<AtomicBool>,
        inner: RenameCommitHandler,
    }

    #[lance_derive::async_trait]
    impl CommitHandler for InjectOverwriteConflictHandler {
        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &object_store::path::Path,
            object_store: &lance_io::object_store::ObjectStore,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<lance_table::format::Transaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            if !self.saw_staged_blob.swap(true, Ordering::SeqCst) {
                let blob_count = std::fs::read_dir(&self.blobs_dir).unwrap().count();
                assert_eq!(
                    blob_count, 2,
                    "indexed partial-schema MergeInsert must write uncommitted _blobs/*.blob payload before commit"
                );
                let mut racer_blobs = BlobArrayBuilder::new(1);
                racer_blobs.push_bytes(&self.racer_payload).unwrap();
                let racer = RecordBatch::try_new(
                    self.schema.clone(),
                    vec![
                        racer_blobs.finish().unwrap(),
                        Arc::new(Int64Array::from(vec![99])),
                        Arc::new(Int64Array::from(vec![99])),
                    ],
                )
                .unwrap();
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(racer)], self.schema.clone()),
                    &self.uri,
                    Some(WriteParams {
                        mode: WriteMode::Overwrite,
                        data_storage_version: Some(LanceFileVersion::V2_2),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            }
            self.inner
                .commit(
                    manifest,
                    indices,
                    base_path,
                    object_store,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        blob_field("blobs", true),
        Field::new("id", DataType::Int64, true),
        Field::new("other", DataType::Int64, true),
    ]));
    let payload_1 = vec![b'a'; 100 * 1024];
    let payload_racer = vec![b'b'; 100 * 1024];
    let payload_conflict = vec![b'c'; 100 * 1024];

    let mut initial_blobs = BlobArrayBuilder::new(1);
    initial_blobs.push_bytes(&payload_1).unwrap();
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            initial_blobs.finish().unwrap(),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![10])),
        ],
    )
    .unwrap();

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial)], schema.clone()),
        test_dir.as_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let blobs_dir = std::path::Path::new(test_dir.as_str()).join("_blobs");
    let list_blobs = || -> BTreeSet<String> {
        std::fs::read_dir(&blobs_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    };
    let initial_blobs_set = list_blobs();
    assert_eq!(initial_blobs_set.len(), 1);

    let saw_staged_blob = Arc::new(AtomicBool::new(false));
    let handler = Arc::new(InjectOverwriteConflictHandler {
        uri: test_dir.as_str().to_string(),
        blobs_dir: blobs_dir.clone(),
        schema: schema.clone(),
        racer_payload: payload_racer,
        saw_staged_blob: saw_staged_blob.clone(),
        inner: RenameCommitHandler,
    });
    let dataset_with_handler = Arc::new(
        crate::dataset::DatasetBuilder::from_uri(test_dir.as_str())
            .with_commit_handler(handler)
            .load()
            .await
            .unwrap(),
    );

    let mut source_blobs = BlobArrayBuilder::new(1);
    source_blobs.push_bytes(&payload_conflict).unwrap();
    let source = RecordBatch::try_new(
        schema,
        vec![
            source_blobs.finish().unwrap(),
            Arc::new(Int64Array::from(vec![2])),
            Arc::new(Int64Array::from(vec![0])),
        ],
    )
    .unwrap()
    .project(&[0, 1])
    .unwrap();
    let source_schema = source.schema();

    let err = MergeInsertBuilder::try_new(dataset_with_handler, vec!["id".to_string()])
        .unwrap()
        .use_index(true)
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .conflict_retries(0)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        )))
        .await
        .unwrap_err();
    assert!(saw_staged_blob.load(Ordering::SeqCst));
    assert!(
        matches!(
            err,
            Error::IncompatibleTransaction { .. }
                | Error::CommitConflict { .. }
                | Error::RetryableCommitConflict { .. }
        ),
        "{err}"
    );
    // Only the initial blob (v1) and racer's overwrite blob (v3) may remain on disk.
    let remaining = list_blobs();
    assert_eq!(remaining.len(), 2, "leaked _blobs payload: {remaining:?}");
    assert!(initial_blobs_set.is_subset(&remaining));
}

/// V1 files store only indices into the dataset's one dictionary, so writing
/// rows that index another dictionary would silently change their values.
#[rstest::rstest]
#[case::same_dictionary(["a", "b"])]
#[case::different_dictionary(["x", "y"])]
#[tokio::test]
async fn test_v1_dictionary_upsert_is_rejected(#[case] source_values: [&str; 2]) {
    let dictionary_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, true),
        Field::new("value", dictionary_type.clone(), true),
    ]));
    let reader = |keys: [i32; 2], values: [&str; 2]| {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(keys.to_vec())),
            string_representation(&dictionary_type, &values.map(Some)),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        RecordBatchIterator::new([Ok(batch)], schema.clone())
    };
    let dataset = Dataset::write(
        reader([1, 2], ["a", "b"]),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let error = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(reader([2, 3], source_values))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::SchemaMismatch { .. }), "{error}");
    assert!(
        error.to_string().contains("dictionary for `value`"),
        "{error}"
    );
}
