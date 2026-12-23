// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Partial struct updates of rows whose target struct is null.

use super::*;
use crate::dataset::NewColumnTransform;
use lance_io::{storage::BackendWrapper, utils::tracking_store::IOTracker};
use rstest::rstest;

/// How the merge finds the target rows. Each route hands the merger a
/// different projection of the target struct.
#[derive(Clone, Copy, Debug)]
enum Route {
    /// No index on `id`: the source is joined against a scan of the table,
    /// which reads the whole struct.
    FullTable,
    /// Every fragment is in the index on `id`: the take reads only the
    /// children the source supplies.
    Indexed,
    /// The index on `id` was built before the last fragment was written, so
    /// that fragment is scanned.
    UnindexedFragment,
}

async fn index_id(ds: &mut Dataset) {
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
}

/// Writes one fragment per batch and indexes `id` as `route` asks.
async fn write_fragments(
    batches: Vec<RecordBatch>,
    version: LanceFileVersion,
    route: Route,
) -> Dataset {
    let schema = batches[0].schema();
    let last = batches.len() - 1;
    let mut ds = None;
    for (position, batch) in batches.into_iter().enumerate() {
        let reader = RecordBatchIterator::new([Ok(batch)], schema.clone());
        match ds.as_mut() {
            None => {
                let params = WriteParams {
                    // Older files do not store struct validity.
                    data_storage_version: Some(version),
                    ..Default::default()
                };
                ds = Some(
                    Dataset::write(reader, "memory://", Some(params))
                        .await
                        .unwrap(),
                );
            }
            Some(ds) => ds.append(reader, None).await.unwrap(),
        }
        if matches!(route, Route::UnindexedFragment) && position + 1 == last {
            index_id(ds.as_mut().unwrap()).await;
        }
    }
    let mut ds = ds.unwrap();
    if matches!(route, Route::Indexed) {
        index_id(&mut ds).await;
    }
    ds
}

/// Runs an update-only merge on `id` with a source that supplies part of `meta`.
async fn update_partial_meta(
    ds: Arc<Dataset>,
    ids: Vec<i64>,
    partial_meta: StructArray,
) -> Result<(Arc<Dataset>, MergeStats)> {
    merge_partial_meta(ds, ids, partial_meta, WhenMatched::UpdateAll).await
}

async fn merge_partial_meta(
    ds: Arc<Dataset>,
    ids: Vec<i64>,
    partial_meta: StructArray,
    when_matched: WhenMatched,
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
        .when_matched(when_matched)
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

/// `id` 1 to 4 in two fragments, with a nullable `meta` of a nullable `a` and
/// a non-nullable `b`. The struct of id 3, in the second fragment, is null.
async fn null_meta_dataset(version: LanceFileVersion, route: Route) -> Dataset {
    let meta_fields: arrow_schema::Fields = vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, false),
    ]
    .into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Struct(meta_fields.clone()), true),
    ]));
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
        schema,
        vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4])), Arc::new(meta)],
    )
    .unwrap();
    let ds = write_fragments(
        vec![initial.slice(0, 2), initial.slice(2, 2)],
        version,
        route,
    )
    .await;
    assert_eq!(ds.get_fragments().len(), 2);
    ds
}

/// A source `meta` that holds only the nullable `a`.
fn only_a(ids: &[i64]) -> StructArray {
    StructArray::try_new(
        vec![Field::new("a", DataType::Int64, true)].into(),
        vec![Arc::new(Int64Array::from_iter_values(ids.iter().map(|id| id * 11))) as ArrayRef],
        None,
    )
    .unwrap()
}

/// The table sorted by `id`. A merge may move the rows it updates.
async fn read_by_id(ds: &Dataset) -> RecordBatch {
    let batch = ds.scan().try_into_batch().await.unwrap();
    let order = arrow::compute::sort_to_indices(&batch["id"], None, None).unwrap();
    arrow::compute::take_record_batch(&batch, &order).unwrap()
}

/// The values of the Int64 child `name` of `meta`, at `rows`.
fn meta_values(batch: &RecordBatch, name: &str, rows: &[usize]) -> Vec<i64> {
    let column = batch["meta"].as_struct().column_by_name(name).unwrap();
    let column = column.as_any().downcast_ref::<Int64Array>().unwrap();
    rows.iter().map(|row| column.value(*row)).collect()
}

fn meta_validity(batch: &RecordBatch) -> Vec<bool> {
    let meta = batch["meta"].as_struct();
    (0..batch.num_rows())
        .map(|row| meta.is_valid(row))
        .collect()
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
async fn test_merge_insert_partial_struct_rejects_null_target(
    #[case] source_ids: Vec<i64>,
    #[values(Route::FullTable, Route::Indexed, Route::UnindexedFragment)] route: Route,
) {
    let ds = Arc::new(null_meta_dataset(LanceFileVersion::V2_1, route).await);
    let version = ds.version().version;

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
    assert_eq!(ds.latest_version_id().await.unwrap(), version);
    assert_eq!(ds.count_rows(None).await.unwrap(), 4);

    // Rows whose target struct is valid still take the partial update, on
    // both write paths: ids 1 and 2 are a whole fragment, id 4 is part of one.
    let (updated, stats) = update_partial_meta(ds.clone(), vec![1, 2, 4], only_a(&[1, 2, 4]))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 3);
    let batch = read_by_id(&updated).await;
    assert_eq!(meta_validity(&batch), [true, true, false, true]);
    assert_eq!(meta_values(&batch, "a", &[0, 1, 3]), [11, 22, 44]);
    assert_eq!(meta_values(&batch, "b", &[0, 1, 3]), [100, 200, 400]);
}

/// The source can supply only a field that no data file stores yet, added by
/// an all-null `add_columns`. The target struct the join hands back must
/// still carry the stored validity: the null struct is rejected and the valid
/// ones take the update.
#[rstest]
#[tokio::test]
async fn test_merge_insert_partial_struct_null_target_with_unstored_field(
    #[values(Route::FullTable, Route::Indexed, Route::UnindexedFragment)] route: Route,
) {
    let mut ds = null_meta_dataset(LanceFileVersion::V2_2, route).await;
    let note = Field::new("note", DataType::Utf8, true);
    let added = Schema::new(vec![Field::new(
        "meta",
        DataType::Struct(vec![note.clone()].into()),
        true,
    )]);
    ds.add_columns(NewColumnTransform::AllNulls(Arc::new(added)), None, None)
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let version = ds.version().version;

    let only_note = |ids: &[i64]| {
        let notes = StringArray::from_iter_values(ids.iter().map(|id| format!("n{id}")));
        StructArray::try_new(
            vec![note.clone()].into(),
            vec![Arc::new(notes) as ArrayRef],
            None,
        )
        .unwrap()
    };

    let error = update_partial_meta(ds.clone(), vec![3], only_note(&[3]))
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
    assert_eq!(ds.latest_version_id().await.unwrap(), version);

    let (updated, stats) = update_partial_meta(ds.clone(), vec![1, 2, 4], only_note(&[1, 2, 4]))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 3);
    let batch = read_by_id(&updated).await;
    assert_eq!(meta_validity(&batch), [true, true, false, true]);
    assert_eq!(meta_values(&batch, "b", &[0, 1, 3]), [100, 200, 400]);
    let notes = batch["meta"].as_struct().column_by_name("note").unwrap();
    let notes = notes.as_string::<i32>();
    assert_eq!(
        [notes.value(0), notes.value(1), notes.value(3)],
        ["n1", "n2", "n4"]
    );
}

/// Only the rows the merge writes are checked. A null target struct that the
/// update condition filters out does not fail the merge.
#[rstest]
#[tokio::test]
async fn test_merge_insert_partial_struct_ignores_filtered_null_target(
    #[values(Route::FullTable, Route::Indexed)] route: Route,
) {
    let ds = Arc::new(null_meta_dataset(LanceFileVersion::V2_1, route).await);
    let when_matched = WhenMatched::update_if(&ds, "target.id != 3").unwrap();
    let (updated, stats) = merge_partial_meta(ds, vec![3, 4], only_a(&[3, 4]), when_matched)
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    let batch = read_by_id(&updated).await;
    assert_eq!(meta_validity(&batch), [true, true, false, true]);
    assert_eq!(meta_values(&batch, "a", &[0, 1, 3]), [10, 20, 44]);
}

/// The check reads nothing beyond what the join already reads. Here the
/// omitted non-nullable field is a wide embedding. A partial struct source
/// patches columns in place, so a merge that sets only `meta.note` must not
/// read it.
#[tokio::test]
async fn test_merge_insert_partial_struct_does_not_read_omitted_field() {
    const ROWS: usize = 256;
    const DIM: i32 = 1024;
    const EMBEDDING_BYTES: u64 = (ROWS * DIM as usize * 4) as u64;

    let item = Arc::new(Field::new("item", DataType::Float32, true));
    // Scattered values, so the stored embedding is no smaller than this.
    let values = Float32Array::from_iter_values(
        (0..(ROWS * DIM as usize) as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32),
    );
    let embedding = FixedSizeListArray::try_new(item.clone(), DIM, Arc::new(values), None).unwrap();
    let note = Field::new("note", DataType::Utf8, true);
    let meta_fields: arrow_schema::Fields = vec![
        Field::new("embedding", DataType::FixedSizeList(item, DIM), false),
        note.clone(),
    ]
    .into();
    let meta = StructArray::try_new(
        meta_fields.clone(),
        vec![
            Arc::new(embedding) as ArrayRef,
            Arc::new(StringArray::from(vec!["old"; ROWS])),
        ],
        None,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Struct(meta_fields), true),
    ]));
    let ids: Vec<i64> = (0..ROWS as i64).collect();
    let initial = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(ids.clone())), Arc::new(meta)],
    )
    .unwrap();
    let ds = write_fragments(vec![initial], LanceFileVersion::V2_1, Route::Indexed).await;
    let io = IOTracker::default();
    let ds =
        Arc::new(ds.with_object_store_wrappers([Arc::new(io.clone()) as Arc<dyn BackendWrapper>]));

    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("meta", DataType::Struct(vec![note.clone()].into()), true),
    ]));
    let new_notes = StructArray::try_new(
        vec![note].into(),
        vec![Arc::new(StringArray::from(vec!["new"; ROWS])) as ArrayRef],
        None,
    )
    .unwrap();
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![Arc::new(Int64Array::from(ids)), Arc::new(new_notes)],
    )
    .unwrap();

    io.incremental_stats();
    let (updated, stats) = MergeInsertBuilder::try_new(ds, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            [Ok(source)],
            source_schema,
        )))
        .await
        .unwrap();
    let read_bytes = io.incremental_stats().read_bytes;

    assert_eq!(stats.num_updated_rows, ROWS as u64);
    assert!(
        read_bytes < EMBEDDING_BYTES / 2,
        "the merge read {read_bytes} bytes; the omitted embedding holds {EMBEDDING_BYTES}"
    );
    assert_eq!(
        updated
            .count_rows(Some("meta.note = 'new'".to_string()))
            .await
            .unwrap(),
        ROWS
    );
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
    #[values(Route::FullTable, Route::Indexed)] route: Route,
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
        schema,
        vec![Arc::new(Int64Array::from(vec![1, 2])), Arc::new(meta)],
    )
    .unwrap();
    let ds = Arc::new(write_fragments(vec![initial], LanceFileVersion::V2_1, route).await);
    let version = ds.version().version;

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
    assert_eq!(ds.latest_version_id().await.unwrap(), version);

    let (updated, stats) = update_partial_meta(ds.clone(), vec![1], only_d(111))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
    let batch = read_by_id(&updated).await;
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
