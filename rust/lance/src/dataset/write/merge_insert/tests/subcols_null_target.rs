// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Partial struct updates of rows whose target struct is null.

use super::*;
use rstest::rstest;

/// Runs an update-only merge on `id` with a source that supplies part of `meta`.
async fn update_partial_meta(
    ds: Arc<Dataset>,
    ids: Vec<i64>,
    partial_meta: StructArray,
) -> Result<(Arc<Dataset>, MergeStats)> {
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", partial_meta.data_type().clone(), true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![Arc::new(Int64Array::from(ids)), Arc::new(partial_meta)],
    )
    .unwrap();
    MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        // One batch per row, so the check has to span batches.
        .execute_reader(Box::new(RecordBatchIterator::new(
            (0..source.num_rows()).map(move |row| Ok(source.slice(row, 1))),
            source_schema,
        )))
        .await
}

/// A column patch stores only the leaves the source supplies. When the target
/// struct is null and the source omits one of its non-nullable fields, that
/// field keeps recording the struct as null while the patched leaves record it
/// as valid, and the row can no longer be read or compacted. The merge must be
/// rejected before it writes anything.
#[rstest]
#[case::part_of_a_fragment(vec![3])]
#[case::a_whole_fragment(vec![3, 4])]
#[case::after_a_valid_fragment(vec![1, 3])]
#[tokio::test]
async fn test_merge_insert_partial_struct_rejects_null_target(#[case] source_ids: Vec<i64>) {
    let meta_fields: arrow_schema::Fields = vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, false),
    ]
    .into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Struct(meta_fields.clone()), true),
    ]));
    // The struct of id 3, in the second fragment, is null.
    let meta = StructArray::try_new(
        meta_fields,
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 0, 40])) as ArrayRef,
            Arc::new(Int64Array::from(vec![100, 200, 0, 400])),
        ],
        Some(vec![true, true, false, true].into()),
    )
    .unwrap();
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4])), Arc::new(meta)],
    )
    .unwrap();
    let ds = Arc::new(
        Dataset::write(
            Box::new(RecordBatchIterator::new([Ok(initial)], schema)),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                // Older files do not store struct validity.
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    assert_eq!(ds.get_fragments().len(), 2);

    let only_a = |ids: &[i64]| {
        StructArray::try_new(
            vec![Field::new("a", DataType::Int64, true)].into(),
            vec![Arc::new(Int64Array::from_iter_values(ids.iter().map(|id| id * 11))) as ArrayRef],
            None,
        )
        .unwrap()
    };

    let partial_meta = only_a(&source_ids);
    let error = update_partial_meta(ds.clone(), source_ids, partial_meta)
        .await
        .expect_err("a null target struct cannot take a partial update that omits `b`");
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "got: {error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("'meta' is null") && message.contains("'meta.b'"),
        "the error must name the struct and the omitted field: {message}"
    );
    // Nothing was committed, and the table still reads.
    assert_eq!(ds.latest_version_id().await.unwrap(), 1);
    assert_eq!(ds.count_rows(None).await.unwrap(), 4);

    // Rows whose target struct is valid still take the partial update, on
    // both write paths: ids 1 and 2 are a whole fragment, id 4 is part of one.
    let (updated, stats) = update_partial_meta(ds.clone(), vec![1, 2, 4], only_a(&[1, 2, 4]))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 3);
    let batch = updated
        .scan()
        .scan_in_order(true)
        .try_into_batch()
        .await
        .unwrap();
    let meta = batch["meta"].as_struct();
    assert_eq!(
        (0..4).map(|row| meta.is_valid(row)).collect::<Vec<_>>(),
        [true, true, false, true]
    );
    let values = |name: &str| {
        let column = meta.column_by_name(name).unwrap();
        let column = column.as_any().downcast_ref::<Int64Array>().unwrap();
        [column.value(0), column.value(1), column.value(3)]
    };
    assert_eq!(values("a"), [11, 22, 44]);
    assert_eq!(values("b"), [100, 200, 400]);
}

/// The omitted non-nullable field can sit in a nested struct. The row is then
/// unreadable when that struct or any struct above it is null in the target.
/// The inner struct is nullable only in the case that nulls it, so the other
/// case depends on the nullable struct above it.
#[rstest]
#[case::null_outer_struct(false, true)]
#[case::null_inner_struct(true, false)]
#[tokio::test]
async fn test_merge_insert_nested_partial_struct_rejects_null_target(
    #[case] outer_valid: bool,
    #[case] inner_valid: bool,
) {
    let inner_fields: arrow_schema::Fields = vec![
        Field::new("c", DataType::Int64, false),
        Field::new("d", DataType::Int64, true),
    ]
    .into();
    let meta_fields: arrow_schema::Fields = vec![
        Field::new("a", DataType::Int64, true),
        Field::new(
            "inner",
            DataType::Struct(inner_fields.clone()),
            !inner_valid,
        ),
    ]
    .into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Struct(meta_fields.clone()), true),
    ]));
    // id 1 is valid at every level. id 2 is null at the level under test.
    let inner = StructArray::try_new(
        inner_fields,
        vec![
            Arc::new(Int64Array::from(vec![7, 0])) as ArrayRef,
            Arc::new(Int64Array::from(vec![70, 0])),
        ],
        Some(vec![true, inner_valid].into()),
    )
    .unwrap();
    let meta = StructArray::try_new(
        meta_fields,
        vec![
            Arc::new(Int64Array::from(vec![10, 20])) as ArrayRef,
            Arc::new(inner),
        ],
        Some(vec![true, outer_valid].into()),
    )
    .unwrap();
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![1, 2])), Arc::new(meta)],
    )
    .unwrap();
    let ds = Arc::new(
        Dataset::write(
            Box::new(RecordBatchIterator::new([Ok(initial)], schema)),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    // The source supplies only `meta.inner.d`. Omitting the nullable `meta.a`
    // is fine. Omitting the non-nullable `meta.inner.c` is the problem.
    let only_d = |d: i64| {
        let inner = StructArray::try_new(
            vec![Field::new("d", DataType::Int64, true)].into(),
            vec![Arc::new(Int64Array::from(vec![d])) as ArrayRef],
            None,
        )
        .unwrap();
        StructArray::try_new(
            vec![Field::new("inner", inner.data_type().clone(), !inner_valid)].into(),
            vec![Arc::new(inner) as ArrayRef],
            None,
        )
        .unwrap()
    };

    let error = update_partial_meta(ds.clone(), vec![2], only_d(222))
        .await
        .expect_err("a hidden target struct cannot take a partial update that omits `c`");
    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "got: {error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("'meta.inner' is null") && message.contains("'meta.inner.c'"),
        "the error must name the struct and the omitted field: {message}"
    );
    assert_eq!(ds.latest_version_id().await.unwrap(), 1);

    let (updated, stats) = update_partial_meta(ds.clone(), vec![1], only_d(111))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    let batch = updated
        .scan()
        .scan_in_order(true)
        .try_into_batch()
        .await
        .unwrap();
    let inner = batch["meta"].as_struct().column_by_name("inner").unwrap();
    let value = |name: &str| {
        let column = inner.as_struct().column_by_name(name).unwrap();
        column
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    };
    assert_eq!((value("c"), value("d")), (7, 111));
}
