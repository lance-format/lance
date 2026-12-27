// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow_array::LargeBinaryArray;
use lance_arrow::RecordBatchExt;

/// Four rows keyed by `interval_idx` with `cells` (a `list<struct>`) null,
/// and a BTree index on the key so the merge takes the indexed join path.
async fn indexed_list_struct_dataset(target_keys: &[i64]) -> Dataset {
    let cells_type = DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(
            vec![
                Field::new("log_time", DataType::Int64, true),
                Field::new(
                    "header",
                    DataType::Struct(
                        vec![
                            Field::new("seq", DataType::UInt32, true),
                            Field::new("frame_id", DataType::Utf8, true),
                        ]
                        .into(),
                    ),
                    true,
                ),
                Field::new("data", DataType::LargeBinary, true),
            ]
            .into(),
        ),
        true,
    )));
    let schema = Arc::new(Schema::new(vec![
        Field::new("recording_id", DataType::Utf8, true),
        Field::new("interval_idx", DataType::Int64, true),
        Field::new("t_start", DataType::Int64, true),
        Field::new("duration_ns", DataType::Int64, true),
        Field::new("cells", cells_type.clone(), true),
    ]));
    let num_rows = target_keys.len();
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["rec"; num_rows])),
            Arc::new(Int64Array::from(target_keys.to_vec())),
            Arc::new(Int64Array::from(vec![0i64; num_rows])),
            Arc::new(Int64Array::from(vec![1i64; num_rows])),
            arrow_array::new_null_array(&cells_type, num_rows),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(target)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["interval_idx"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds
}
/// Two `cells` values, one cell each (`data` = "a" and "bb"). With
/// `reverse_nested` the struct children are declared in the reverse of
/// the dataset's order.
fn list_struct_cells(reverse_nested: bool) -> ListArray {
    use arrow_array::{LargeBinaryArray, UInt32Array};
    let mut header_fields = vec![
        Field::new("seq", DataType::UInt32, true),
        Field::new("frame_id", DataType::Utf8, true),
    ];
    let mut header_arrays: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(vec![7, 8])),
        Arc::new(StringArray::from(vec!["base", "map"])),
    ];
    if reverse_nested {
        header_fields.reverse();
        header_arrays.reverse();
    }
    let header = StructArray::new(header_fields.into(), header_arrays, None);
    let mut cell_fields = vec![
        Field::new("log_time", DataType::Int64, true),
        Field::new("header", header.data_type().clone(), true),
        Field::new("data", DataType::LargeBinary, true),
    ];
    let mut cell_arrays: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![100, 200])),
        Arc::new(header),
        Arc::new(LargeBinaryArray::from(vec![&b"a"[..], &b"bb"[..]])),
    ];
    if reverse_nested {
        cell_fields.reverse();
        cell_arrays.reverse();
    }
    let cells = StructArray::new(cell_fields.into(), cell_arrays, None);
    ListArray::new(
        Arc::new(Field::new("item", cells.data_type().clone(), true)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
        Arc::new(cells),
        None,
    )
}
async fn merge_indexed(
    ds: Dataset,
    source: RecordBatch,
    when_matched: WhenMatched,
    use_index: bool,
) -> Result<(Arc<Dataset>, MergeStats)> {
    let schema = source.schema();
    MergeInsertBuilder::try_new(Arc::new(ds), vec!["interval_idx".into()])?
        .when_matched(when_matched)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .use_index(use_index)
        .try_build()?
        .execute_reader(RecordBatchIterator::new([Ok(source)], schema))
        .await
}
/// Keys 0 and 1 must hold the cells "a" and "bb"; every other key stays null.
async fn assert_cells_filled(ds: &Dataset) {
    let after = ds
        .scan()
        .project(&["interval_idx", "cells"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let keys = after["interval_idx"].as_primitive::<arrow_array::types::Int64Type>();
    let cells = after["cells"].as_list::<i32>();
    for row in 0..after.num_rows() {
        let key = keys.value(row);
        assert_eq!(cells.is_valid(row), key < 2, "row {row} key {key}");
        if key < 2 {
            let cell = cells.value(row);
            let data = cell.as_struct()["data"]
                .as_binary::<i64>()
                .value(0)
                .to_vec();
            assert_eq!(
                data,
                if key == 0 {
                    b"a".to_vec()
                } else {
                    b"bb".to_vec()
                }
            );
        }
    }
}
/// A partial-schema source joined through the scalar index carries
/// `_rowaddr` next to `_rowid`; splitting the matched batch at its midpoint
/// built the `update_if` target struct from the wrong columns.
#[rstest::rstest]
#[case::unique_keys(vec![0, 1, 2, 3], true)]
#[case::unique_keys_no_condition(vec![0, 1, 2, 3], false)]
#[case::duplicate_keys(vec![0, 0, 1, 1], true)]
#[case::duplicate_keys_no_condition(vec![0, 0, 1, 1], false)]
#[tokio::test]
async fn test_indexed_partial_update_if_list_struct(
    #[case] target_keys: Vec<i64>,
    #[case] with_condition: bool,
) {
    let ds = indexed_list_struct_dataset(&target_keys).await;
    let cells = list_struct_cells(false);
    let schema = Arc::new(Schema::new(vec![
        Field::new("interval_idx", DataType::Int64, true),
        Field::new("cells", cells.data_type().clone(), true),
    ]));
    let source = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(vec![0i64, 1])), Arc::new(cells)],
    )
    .unwrap();
    let when_matched = if with_condition {
        WhenMatched::update_if(&ds, "target.cells IS NULL").unwrap()
    } else {
        WhenMatched::UpdateAll
    };
    let (ds, stats) = merge_indexed(ds, source, when_matched, true).await.unwrap();
    let expected_updates = target_keys.iter().filter(|k| **k < 2).count();
    assert_eq!(stats.num_updated_rows, expected_updates as u64);
    assert_cells_filled(&ds).await;
}
/// The `update_if` target struct is assembled by name with the dataset's
/// field types: the joined target columns come back in dataset order, and
/// a source may declare a column non-nullable or order a nested struct's
/// children differently from the dataset.
#[rstest::rstest]
#[case::column_order(false, true, vec![0, 1, 2, 3])]
#[case::non_nullable(false, false, vec![0, 0, 1, 1])]
#[case::non_nullable_partial(false, false, vec![0, 1, 2, 3])]
#[case::nested_field_order(true, true, vec![0, 1, 2, 3])]
#[tokio::test]
async fn test_indexed_partial_update_if_source_shape(
    #[case] reverse_nested: bool,
    #[case] nullable: bool,
    #[case] target_keys: Vec<i64>,
    #[values(false, true)] use_index: bool,
) {
    let ds = indexed_list_struct_dataset(&target_keys).await;
    let cells = list_struct_cells(reverse_nested);
    let schema = Arc::new(Schema::new(vec![
        Field::new("cells", cells.data_type().clone(), nullable),
        Field::new("interval_idx", DataType::Int64, true),
    ]));
    let source = RecordBatch::try_new(
        schema,
        vec![Arc::new(cells), Arc::new(Int64Array::from(vec![0i64, 1]))],
    )
    .unwrap();
    let condition = WhenMatched::update_if(&ds, "target.cells IS NULL").unwrap();
    let (ds, stats) = merge_indexed(ds, source, condition, use_index)
        .await
        .unwrap();
    let expected_updates = target_keys.iter().filter(|k| **k < 2).count();
    assert_eq!(stats.num_updated_rows, expected_updates as u64);
    assert_cells_filled(&ds).await;
}

#[rstest::rstest]
#[case::preserve_null(true, Some(7), false)]
#[case::replace_all_live_rows(true, Some(7), true)]
#[case::nullable_source(false, Some(7), false)]
#[case::reject_null(false, None, false)]
#[tokio::test]
async fn test_rewrite_columns_list_item_nullability(
    #[case] target_nullable: bool,
    #[case] update: Option<i32>,
    #[case] delete_second_row: bool,
) {
    let cells = |items: Vec<Option<i32>>, nullable| -> ArrayRef {
        Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, nullable)),
            OffsetBuffer::from_lengths(vec![1; items.len()]),
            Arc::new(Int32Array::from(items)),
            None,
        ))
    };
    let old = (!target_nullable).then_some(1);
    let target = RecordBatch::try_from_iter([
        ("cells", cells(vec![old, old], target_nullable)),
        ("interval_idx", Arc::new(Int64Array::from(vec![0, 1]))),
        ("other", Arc::new(Int32Array::from(vec![1, 2]))),
    ])
    .unwrap();
    let mut ds = InsertBuilder::new("memory://")
        .execute(vec![target])
        .await
        .unwrap();
    if delete_second_row {
        ds.delete("interval_idx = 1").await.unwrap();
    }
    let source = RecordBatch::try_from_iter([
        ("cells", cells(vec![update], !target_nullable)),
        ("interval_idx", Arc::new(Int64Array::from(vec![0]))),
    ])
    .unwrap();
    let result = merge_indexed(ds.clone(), source, WhenMatched::UpdateAll, false).await;
    if update.is_none() {
        let err = result.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("marked non-null"), "{err}");
        assert_eq!(ds.latest_version_id().await.unwrap(), ds.version().version);
    } else {
        let (updated, stats) = result.unwrap();
        assert_eq!(stats.num_updated_rows, 1);
        let batch = updated.scan().try_into_batch().await.unwrap();
        let expected = if delete_second_row {
            vec![update]
        } else {
            vec![update, old]
        };
        assert_eq!(&batch["cells"], &cells(expected, target_nullable));
    }
}

/// With same-typed columns a positional split would silently read the
/// wrong target column: here `target.duration_ns` must not read
/// `interval_idx`, which sits first in dataset order.
#[tokio::test]
async fn test_indexed_partial_update_if_same_type_column_order() {
    let ds = indexed_list_struct_dataset(&[0, 1, 2, 3]).await;
    let source = record_batch!(
        ("duration_ns", Int64, [5, 5]),
        ("t_start", Int64, [9, 9]),
        ("interval_idx", Int64, [0, 1])
    )
    .unwrap();
    let condition = WhenMatched::update_if(&ds, "target.duration_ns = 1").unwrap();
    let (ds, stats) = merge_indexed(ds, source, condition, true).await.unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let after = ds
        .scan()
        .project(&["interval_idx", "duration_ns"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let keys = after["interval_idx"].as_primitive::<arrow_array::types::Int64Type>();
    let durations = after["duration_ns"].as_primitive::<arrow_array::types::Int64Type>();
    for row in 0..after.num_rows() {
        let expected = if keys.value(row) < 2 { 5 } else { 1 };
        assert_eq!(durations.value(row), expected, "row {row}");
    }
}
/// A partial list source must fail before committing, including when an all-null
/// target would let the reader silently choose the wrong list structure.
#[rstest::rstest]
#[case::grows("list", Some(1), Some(2))]
#[case::shrinks("list", Some(2), Some(1))]
#[case::empty_to_value("list", Some(0), Some(1))]
#[case::null_to_value("list", None, Some(1))]
#[case::value_to_null("list", Some(1), None)]
#[case::same_length("list", Some(1), Some(1))]
#[case::large_list("large_list", Some(1), Some(2))]
#[case::under_struct("struct", Some(1), Some(2))]
#[case::nested_list("nested_list", Some(1), Some(2))]
#[case::fixed_size_list("fixed_size_list", Some(1), Some(1))]
#[tokio::test]
async fn test_merge_insert_partial_list_struct(
    #[case] shape: &str,
    #[case] stored_length: Option<usize>,
    #[case] source_length: Option<usize>,
    #[values(false, true)] use_index: bool,
    #[values(MergeInsertWriteMode::Auto, MergeInsertWriteMode::RewriteColumns)]
    mode: MergeInsertWriteMode,
    #[values(false, true)] full_source: bool,
) {
    let cells = |lengths: &[Option<usize>], full: bool| -> ArrayRef {
        let num_items = if shape == "fixed_size_list" {
            lengths.len()
        } else {
            lengths.iter().flatten().sum()
        };
        let mut fields = vec![Field::new("idx", DataType::Int32, true)];
        let mut columns: Vec<ArrayRef> = vec![Arc::new(Int32Array::from(vec![1; num_items]))];
        if full {
            fields.push(Field::new("timestamp", DataType::Int64, true));
            columns.push(Arc::new(Int64Array::from(vec![42; num_items])));
        }
        let items = Arc::new(StructArray::new(fields.into(), columns, None));
        let field = Arc::new(Field::new("item", items.data_type().clone(), true));
        let nulls = Some(arrow_buffer::NullBuffer::from(
            lengths.iter().map(Option::is_some).collect::<Vec<_>>(),
        ));
        let list: ArrayRef = match shape {
            "large_list" => Arc::new(arrow_array::LargeListArray::new(
                field,
                OffsetBuffer::from_lengths(lengths.iter().map(|n| n.unwrap_or(0))),
                items,
                nulls,
            )),
            "fixed_size_list" => Arc::new(FixedSizeListArray::new(field, 1, items, nulls)),
            _ => Arc::new(ListArray::new(
                field,
                OffsetBuffer::from_lengths(lengths.iter().map(|n| n.unwrap_or(0))),
                items,
                nulls,
            )),
        };
        match shape {
            "struct" => Arc::new(StructArray::from(vec![(
                Arc::new(Field::new("inner", list.data_type().clone(), true)),
                list,
            )])),
            "nested_list" => Arc::new(ListArray::new(
                Arc::new(Field::new("item", list.data_type().clone(), true)),
                OffsetBuffer::from_lengths(vec![1; lengths.len()]),
                list,
                None,
            )),
            _ => list,
        }
    };
    // Two fragments with both populated and null rows, so the result cannot
    // depend on the reader's batch boundaries or all-null placeholder handling.
    let target = RecordBatch::try_from_iter_with_nullable([
        (
            "key",
            Arc::new(Int64Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            true,
        ),
        (
            "t_start",
            Arc::new(Int64Array::from(vec![0; 4])) as ArrayRef,
            true,
        ),
        (
            "cells",
            cells(&[stored_length, Some(1), None, Some(1)], true),
            true,
        ),
    ])
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(target.clone())], target.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 2);
    if use_index {
        ds.create_index(
            &["key"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    }
    // Match Python table schemas even when this batch has no nulls.
    let source = RecordBatch::try_from_iter_with_nullable([
        (
            "key",
            Arc::new(Int64Array::from(vec![0, 2])) as ArrayRef,
            true,
        ),
        ("cells", cells(&[source_length, Some(1)], full_source), true),
    ])
    .unwrap();
    let version = ds.version().version;
    let result = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["key".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(mode)
        .use_index(use_index)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new(
            [Ok(source.clone())],
            source.schema(),
        ))
        .await;
    if full_source {
        let (updated, stats) = result.unwrap();
        assert_eq!(stats.num_updated_rows, 2);
        let expected = RecordBatch::try_new(
            target.schema(),
            vec![
                target["key"].clone(),
                target["t_start"].clone(),
                cells(&[source_length, Some(1), Some(1), Some(1)], true),
            ],
        )
        .unwrap();
        let actual = updated
            .scan()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first("key".into())]))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(actual, expected);
        return;
    }
    let error = result.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    let path = if shape == "struct" {
        "cells.inner"
    } else {
        "cells"
    };
    assert!(
        error.to_string().contains(&format!("list field '{path}'")),
        "{error}"
    );
    assert!(
        error.to_string().contains("Supply all item fields"),
        "{error}"
    );
    assert_eq!(ds.latest_version_id().await.unwrap(), version);
    assert_eq!(ds.scan().try_into_batch().await.unwrap(), target);
}

/// Both the indexed take and the unindexed scan must project the same struct
/// children. Lists require complete items, so use a struct to exercise supported
/// partial updates while preserving the omitted timestamp child.
#[rstest::rstest]
#[case::indexed_update_all(false, false)]
#[case::indexed_update_if(false, true)]
#[case::mixed_update_all(true, false)]
#[case::mixed_update_if(true, true)]
#[tokio::test]
async fn test_indexed_partial_update_if_nested_subset(
    #[case] unindexed_fragment: bool,
    #[case] with_condition: bool,
) {
    let cells = StructArray::new(
        vec![
            Field::new("idx", DataType::Int32, true),
            Field::new("timestamp", DataType::Int64, true),
            Field::new("data", DataType::LargeBinary, true),
        ]
        .into(),
        vec![
            Arc::new(Int32Array::from(vec![None, None, Some(-1), None])),
            Arc::new(Int64Array::from(vec![None, None, Some(42), None])),
            Arc::new(LargeBinaryArray::from(vec![
                None,
                None,
                Some(&b"old"[..]),
                None,
            ])),
        ],
        Some(vec![false, false, true, false].into()),
    );
    let target = RecordBatch::try_from_iter_with_nullable([
        (
            "interval_idx",
            Arc::new(Int64Array::from(vec![0, 2, 1, 3])) as ArrayRef,
            true,
        ),
        (
            "t_start",
            Arc::new(Int64Array::from(vec![0; 4])) as ArrayRef,
            true,
        ),
        ("cells", Arc::new(cells) as ArrayRef, true),
    ])
    .unwrap();
    let indexed = if unindexed_fragment {
        target.slice(0, 2)
    } else {
        target.clone()
    };
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(indexed)], target.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["interval_idx"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    if unindexed_fragment {
        ds.append(
            RecordBatchIterator::new([Ok(target.slice(2, 2))], target.schema()),
            None,
        )
        .await
        .unwrap();
    }
    assert_eq!(
        ds.get_fragments().len(),
        if unindexed_fragment { 2 } else { 1 }
    );
    let cells = StructArray::from(
        record_batch!(
            ("idx", Int32, [1, 2]),
            ("data", LargeBinary, [&b"a"[..], &b"bb"[..]])
        )
        .unwrap(),
    );
    let source = RecordBatch::try_from_iter_with_nullable([
        (
            "interval_idx",
            Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef,
            true,
        ),
        ("cells", Arc::new(cells) as ArrayRef, true),
    ])
    .unwrap();
    let when_matched = if with_condition {
        WhenMatched::update_if(&ds, "target.interval_idx = 0 OR target.cells.idx = -1").unwrap()
    } else {
        WhenMatched::UpdateAll
    };
    let (ds, stats) = merge_indexed(ds, source, when_matched, true).await.unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let after = ds
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "interval_idx".into(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(after.num_rows(), 4);
    assert_eq!(
        after["interval_idx"].as_primitive::<arrow_array::types::Int64Type>(),
        &Int64Array::from(vec![0, 1, 2, 3])
    );
    assert_eq!(
        after["t_start"].as_primitive::<arrow_array::types::Int64Type>(),
        target["t_start"].as_primitive::<arrow_array::types::Int64Type>()
    );
    let cells = after["cells"].as_struct();
    for row in 0..4 {
        assert_eq!(cells.is_valid(row), row < 2, "row {row}");
    }
    assert_eq!(
        cells["idx"].as_primitive::<Int32Type>(),
        &Int32Array::from(vec![Some(1), Some(2), None, None])
    );
    assert_eq!(
        cells["timestamp"].as_primitive::<arrow_array::types::Int64Type>(),
        &Int64Array::from(vec![None, Some(42), None, None])
    );
    assert_eq!(
        cells["data"].as_binary::<i64>(),
        &LargeBinaryArray::from(vec![Some(&b"a"[..]), Some(&b"bb"[..]), None, None])
    );
}

/// An `update_if` condition may read a struct field that a partial source
/// omits. The indexed take projected only the source's fields, so planning
/// the condition failed with "Field b not found in struct". A condition over
/// a whole struct, top-level or nested, still sees the source's fields only on
/// the indexed join. Row 1 fails the test on `b` and row 3 the test on
/// `t_start`. Row 1 has the same `inner.x` on both sides.
#[rstest::rstest]
#[case::full_table("target.meta.b > 100 AND target.t_start = 0", false, 1, vec![10, 88, 30])]
#[case::indexed("target.meta.b > 100 AND target.t_start = 0", true, 1, vec![10, 88, 30])]
#[case::indexed_nested("target.meta.inner.y > 500", true, 2, vec![10, 88, 77])]
#[case::indexed_whole_struct("source.meta != target.meta", true, 3, vec![99, 88, 77])]
#[case::indexed_whole_nested_struct(
    "source.meta.inner != target.meta.inner",
    true,
    2,
    vec![10, 88, 77]
)]
#[tokio::test]
async fn test_partial_struct_update_if_reads_omitted_field(
    #[case] condition: &str,
    #[case] use_index: bool,
    #[case] updated: u64,
    #[case] expected_a: Vec<i64>,
) {
    let with_inner = |meta: RecordBatch, inner: RecordBatch| {
        let inner = StructArray::from(inner);
        let field = Field::new("inner", inner.data_type().clone(), true);
        StructArray::from(meta.try_with_column(field, Arc::new(inner)).unwrap())
    };
    let meta = with_inner(
        record_batch!(("a", Int64, [10, 20, 30]), ("b", Int64, [50, 200, 300])).unwrap(),
        record_batch!(("x", Int64, [1, 2, 3]), ("y", Int64, [500, 600, 700])).unwrap(),
    );
    let target = RecordBatch::try_from_iter_with_nullable([
        (
            "interval_idx",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            true,
        ),
        (
            "t_start",
            Arc::new(Int64Array::from(vec![0, 0, 7])) as ArrayRef,
            true,
        ),
        ("meta", Arc::new(meta) as ArrayRef, true),
    ])
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(target.clone())], target.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["interval_idx"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let meta = with_inner(
        record_batch!(("a", Int64, [99, 88, 77])).unwrap(),
        record_batch!(("x", Int64, [1, 22, 33])).unwrap(),
    );
    let source = RecordBatch::try_from_iter_with_nullable([
        (
            "interval_idx",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            true,
        ),
        ("meta", Arc::new(meta) as ArrayRef, true),
    ])
    .unwrap();
    let condition = WhenMatched::update_if(&ds, condition).unwrap();
    let (ds, stats) = merge_indexed(ds, source, condition, use_index)
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, updated);
    let after = ds
        .scan()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "interval_idx".into(),
        )]))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let meta = after["meta"].as_struct();
    assert_eq!(
        meta["a"].as_primitive::<arrow_array::types::Int64Type>(),
        &Int64Array::from(expected_a)
    );
    assert_eq!(
        meta["b"].as_primitive::<arrow_array::types::Int64Type>(),
        &Int64Array::from(vec![50, 200, 300])
    );
    assert_eq!(
        meta["inner"].as_struct()["y"].as_primitive::<arrow_array::types::Int64Type>(),
        &Int64Array::from(vec![500, 600, 700])
    );
}

/// Six rows `id` 0..6 with `a = id * 10` and `b = "b{id}"` (or a struct `b` of
/// `x = id`, `y = "b{id}"`), two rows per fragment, optionally with `id = 0`
/// deleted, and a BTree index on `id`.
async fn indexed_condition_dataset(
    enable_stable_row_ids: bool,
    with_deletions: bool,
    struct_column: bool,
) -> Dataset {
    let ids = Int64Array::from_iter_values(0..6);
    let a = Int64Array::from_iter_values((0..6).map(|id| id * 10));
    let b = StringArray::from_iter_values((0..6).map(|id| format!("b{id}")));
    let (b_field, b): (Field, ArrayRef) = if struct_column {
        let s = StructArray::new(
            vec![
                Field::new("x", DataType::Int64, true),
                Field::new("y", DataType::Utf8, true),
            ]
            .into(),
            vec![Arc::new(ids.clone()), Arc::new(b)],
            None,
        );
        (Field::new("b", s.data_type().clone(), true), Arc::new(s))
    } else {
        (Field::new("b", DataType::Utf8, true), Arc::new(b))
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("a", DataType::Int64, true),
        b_field,
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(a), b]).unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if with_deletions {
        ds.delete("id = 0").await.unwrap();
    }
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds
}

/// `(id, a, b)` for every row, sorted by `id`; a struct `b` reports its `y`.
async fn id_a_b_rows(ds: &Dataset) -> Vec<(i64, i64, String)> {
    let batch = ds.scan().try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let a = batch["a"].as_primitive::<arrow_array::types::Int64Type>();
    let b = match batch["b"].data_type() {
        DataType::Struct(_) => batch["b"].as_struct()["y"].clone(),
        _ => batch["b"].clone(),
    };
    let b = b.as_string::<i32>();
    let mut rows = (0..batch.num_rows())
        .map(|i| (ids.value(i), a.value(i), b.value(i).to_string()))
        .collect::<Vec<_>>();
    rows.sort();
    rows
}

/// The rows of [`indexed_condition_dataset`] from `first_id` through `last_id`,
/// with `b` replaced by `B{id}` for each id in `updated`.
fn expected_rows(first_id: i64, last_id: i64, updated: &[i64]) -> Vec<(i64, i64, String)> {
    (first_id..=last_id)
        .map(|id| {
            let b = if updated.contains(&id) { "B" } else { "b" };
            (id, id * 10, format!("{b}{id}"))
        })
        .collect()
}

fn when_matched_a_over_25(ds: &Dataset, condition: &str) -> WhenMatched {
    match condition {
        "expr" => {
            WhenMatched::update_if_expr(logical_expr::col("target.a").gt(logical_expr::lit(25i64)))
        }
        condition => WhenMatched::update_if(ds, condition).unwrap(),
    }
}

/// Merge `source` keyed on `id`, updating the matched rows `condition` accepts.
async fn merge_on_id(
    ds: &Dataset,
    source: RecordBatch,
    condition: &str,
    insert: bool,
    write_mode: MergeInsertWriteMode,
    use_index: bool,
) -> Result<(Arc<Dataset>, MergeStats)> {
    let schema = source.schema();
    MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])?
        .when_matched(when_matched_a_over_25(ds, condition))
        .when_not_matched(if insert {
            WhenNotMatched::InsertAll
        } else {
            WhenNotMatched::DoNothing
        })
        .write_mode(write_mode)
        .use_index(use_index)
        .try_build()?
        .execute_reader(RecordBatchIterator::new([Ok(source)], schema))
        .await
}

/// A partial source `(b, id)` with `b = "B{id}"`.
fn partial_source(ids: Vec<i64>) -> RecordBatch {
    let b = StringArray::from_iter_values(ids.iter().map(|id| format!("B{id}")));
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("b", DataType::Utf8, true),
            Field::new("id", DataType::Int64, true),
        ])),
        vec![Arc::new(b), Arc::new(Int64Array::from(ids))],
    )
    .unwrap()
}

/// An `update_if` condition may read a target column the partial-schema source
/// omits. Creating a scalar index on the join key must not change that: the
/// indexed join only took the source's columns from the target, so the
/// condition failed to plan ("Field a not found in struct"). `RewriteRows` is
/// left out: with a partial source it gives up the index for the v2 plan.
#[rstest::rstest]
#[tokio::test]
async fn test_indexed_partial_update_if_reads_omitted_column(
    #[values("target.a > 25", "a > 25", "target.a > 25 AND source.b <> 'x'", "expr")]
    condition: &str,
    #[values(MergeInsertWriteMode::Auto, MergeInsertWriteMode::RewriteColumns)]
    write_mode: MergeInsertWriteMode,
    #[values((false, false), (true, true))] stable_row_ids_and_deletions: (bool, bool),
) {
    let (enable_stable_row_ids, with_deletions) = stable_row_ids_and_deletions;
    let ds = indexed_condition_dataset(enable_stable_row_ids, with_deletions, false).await;
    let source = partial_source(vec![1, 2, 3, 4, 9]);
    let (ds, stats) = merge_on_id(&ds, source, condition, false, write_mode, true)
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let first = i64::from(with_deletions);
    assert_eq!(id_a_b_rows(&ds).await, expected_rows(first, 5, &[3, 4]));
}

/// The unindexed (v2) plan gives the same result for the same conditions.
#[rstest::rstest]
#[tokio::test]
async fn test_unindexed_partial_update_if_reads_omitted_column(
    #[values("target.a > 25", "a > 25", "target.a > 25 AND source.b <> 'x'", "expr")]
    condition: &str,
) {
    let ds = indexed_condition_dataset(false, false, false).await;
    let source = partial_source(vec![1, 2, 3, 4, 9]);
    let (ds, stats) = merge_on_id(
        &ds,
        source,
        condition,
        false,
        MergeInsertWriteMode::Auto,
        false,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(id_a_b_rows(&ds).await, expected_rows(0, 5, &[3, 4]));
}

/// Rows in a fragment written after the index are read by a fallback scan
/// that is unioned with the indexed take, so that scan must carry the
/// condition's column as well.
#[rstest::rstest]
#[tokio::test]
async fn test_indexed_partial_update_if_reads_omitted_column_in_unindexed_fragment(
    #[values("target.a > 25", "expr")] condition: &str,
    #[values(MergeInsertWriteMode::Auto, MergeInsertWriteMode::RewriteColumns)]
    write_mode: MergeInsertWriteMode,
) {
    let mut ds = indexed_condition_dataset(false, false, false).await;
    let appended = record_batch!(
        ("id", Int64, [6, 7]),
        ("a", Int64, [60, 70]),
        ("b", Utf8, ["b6", "b7"])
    )
    .unwrap();
    let schema = appended.schema();
    ds.append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();
    let source = partial_source(vec![2, 3, 7]);
    let (ds, stats) = merge_on_id(&ds, source, condition, false, write_mode, true)
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(id_a_b_rows(&ds).await, expected_rows(0, 7, &[3, 7]));
}

/// The indexed join of a full-schema source also runs through the merger: a
/// `target.`-qualified DataFusion expression must resolve there as it does in
/// the v2 plan.
#[rstest::rstest]
#[tokio::test]
async fn test_indexed_full_schema_update_if(
    #[values("target.a > 25", "target.a > 25 AND source.id < 9", "expr")] condition: &str,
    #[values(false, true)] insert: bool,
) {
    let ds = indexed_condition_dataset(false, true, false).await;
    let source = record_batch!(
        ("id", Int64, [1, 2, 3, 4, 9]),
        ("a", Int64, [10, 20, 30, 40, 90]),
        ("b", Utf8, ["B1", "B2", "B3", "B4", "B9"])
    )
    .unwrap();
    let (ds, stats) = merge_on_id(
        &ds,
        source,
        condition,
        insert,
        MergeInsertWriteMode::Auto,
        true,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let mut expected = expected_rows(1, 5, &[3, 4]);
    if insert {
        expected.push((9, 90, "B9".into()));
    }
    assert_eq!(id_a_b_rows(&ds).await, expected);
}

/// A source that omits a nested child (`b.x`) is neither the full schema nor
/// a top-level subset, so the merger handles it with or without the index.
/// The condition reads the top-level column `a`, which the source also omits.
#[rstest::rstest]
#[tokio::test]
async fn test_nested_subset_update_if_reads_omitted_column(
    #[values("target.a > 25", "target.a > 25 AND source.id < 9", "expr")] condition: &str,
    #[values(false, true)] use_index: bool,
) {
    let ds = indexed_condition_dataset(false, true, true).await;
    let b = StructArray::new(
        vec![Field::new("y", DataType::Utf8, true)].into(),
        vec![Arc::new(StringArray::from(vec![
            "B1", "B2", "B3", "B4", "B9",
        ]))],
        None,
    );
    let source = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("b", b.data_type().clone(), true),
        ])),
        vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4, 9])), Arc::new(b)],
    )
    .unwrap();
    let (ds, stats) = merge_on_id(
        &ds,
        source,
        condition,
        false,
        MergeInsertWriteMode::Auto,
        use_index,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    assert_eq!(id_a_b_rows(&ds).await, expected_rows(1, 5, &[3, 4]));
}

/// An unqualified column both sides carry is ambiguous, with or without the
/// scalar index on the join key.
#[rstest::rstest]
#[tokio::test]
async fn test_update_if_unqualified_shared_column_is_ambiguous(
    #[values(false, true)] partial: bool,
    #[values(false, true)] use_index: bool,
) {
    let ds = indexed_condition_dataset(false, false, false).await;
    let source = if partial {
        partial_source(vec![3])
    } else {
        record_batch!(("id", Int64, [3]), ("a", Int64, [30]), ("b", Utf8, ["B3"])).unwrap()
    };
    let err = merge_on_id(
        &ds,
        source,
        "b <> 'x'",
        false,
        MergeInsertWriteMode::Auto,
        use_index,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("Ambiguous reference"), "{err}");
}

/// `list<struct<v>>` values with one element each.
fn single_tag_lists(values: &[&str]) -> ArrayRef {
    let mut builder = ListBuilder::new(arrow_array::builder::StructBuilder::from_fields(
        vec![Field::new("v", DataType::Utf8, true)],
        values.len(),
    ));
    for value in values {
        builder
            .values()
            .field_builder::<StringBuilder>(0)
            .unwrap()
            .append_value(*value);
        builder.values().append(true);
        builder.append(true);
    }
    Arc::new(builder.finish())
}

fn struct_of_x(xs: Vec<i64>) -> ArrayRef {
    Arc::new(StructArray::new(
        vec![Field::new("x", DataType::Int64, true)].into(),
        vec![Arc::new(Int64Array::from(xs))],
        None,
    ))
}

/// Conditions over nested fields, inside function calls and in lambdas
/// resolve with and without the index: `s` and `tags` are in the source, `a`
/// is not. Rows 3 and 4 satisfy each condition; rows 1 and 2 do not.
#[rstest::rstest]
#[tokio::test]
async fn test_update_if_nested_and_function_forms(
    #[values(
        "target.s.x > 2",
        "coalesce(target.s.x, 0) > 2",
        "target.s.x > 2 AND source.s.x > 0",
        "array_any_match(target.tags, t -> t.v = 'hit')",
        "coalesce(target.a, 0) > 25"
    )]
    condition: &str,
    #[values(false, true)] use_index: bool,
) {
    let target_tags = single_tag_lists(&["miss", "miss", "miss", "hit", "hit", "hit"]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("a", DataType::Int64, true),
        Field::new("s", struct_of_x(vec![]).data_type().clone(), true),
        Field::new("tags", target_tags.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..6)),
            Arc::new(Int64Array::from_iter_values((0..6).map(|id| id * 10))),
            struct_of_x((0..6).collect()),
            target_tags,
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let source_schema = Arc::new(schema.project(&[0, 2, 3]).unwrap());
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            struct_of_x(vec![101, 102, 103, 104]),
            single_tag_lists(&["new", "new", "new", "new"]),
        ],
    )
    .unwrap();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, condition).unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index(use_index)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(source)], source_schema))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    let after = ds
        .scan()
        .project(&["id", "s"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = after["id"].as_primitive::<arrow_array::types::Int64Type>();
    let xs = after["s"].as_struct()["x"].clone();
    let xs = xs.as_primitive::<arrow_array::types::Int64Type>();
    let mut rows = (0..after.num_rows())
        .map(|i| (ids.value(i), xs.value(i)))
        .collect::<Vec<_>>();
    rows.sort();
    assert_eq!(
        rows,
        vec![(0, 0), (1, 1), (2, 2), (3, 103), (4, 104), (5, 5)]
    );
}

/// A null struct in the source has null fields, whatever values its child array
/// holds under it. Source row 2 is a null struct over `x = 1`.
#[rstest::rstest]
#[case::hidden_value_does_not_match("source.s.x = 1", &[1])]
#[case::field_of_null_struct_is_null("source.s.x IS NULL", &[2, 3])]
#[tokio::test]
async fn test_update_if_ignores_values_under_null_source_struct(
    #[case] condition: &str,
    #[case] expected_updates: &[i64],
    #[values(false, true)] partial_source: bool,
    #[values(false, true)] use_index: bool,
) {
    let fields: arrow_schema::Fields = vec![Field::new("x", DataType::Int64, true)].into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("s", DataType::Struct(fields.clone()), true),
        Field::new("b", DataType::Utf8, true),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..6)),
            struct_of_x(vec![-1; 6]),
            Arc::new(StringArray::from(vec!["old"; 6])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(target)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let source_structs = StructArray::new(
        fields,
        vec![Arc::new(Int64Array::from(vec![
            Some(1),
            Some(1),
            None,
            Some(2),
        ]))],
        Some(vec![true, false, true, true].into()),
    );
    let source = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(source_structs),
            Arc::new(StringArray::from(vec!["new"; 4])),
        ],
    )
    .unwrap();
    let source = if partial_source {
        source.project(&[0, 1]).unwrap()
    } else {
        source
    };
    let source_schema = source.schema();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, condition).unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index(use_index)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(source)], source_schema))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, expected_updates.len() as u64);

    // Every target row starts with `x = -1`, which no source row has.
    let after = ds.scan().try_into_batch().await.unwrap();
    let ids = after["id"].as_primitive::<arrow_array::types::Int64Type>();
    let structs = after["s"].as_struct();
    let xs = structs["x"].as_primitive::<arrow_array::types::Int64Type>();
    let mut updated = (0..after.num_rows())
        .filter(|&i| structs.is_null(i) || xs.is_null(i) || xs.value(i) != -1)
        .map(|i| ids.value(i))
        .collect::<Vec<_>>();
    updated.sort_unstable();
    assert_eq!(updated, expected_updates);
}

/// A field read inside a computed struct, such as `coalesce`, also honors the
/// nulls of its parents. Every row has `target.s.inner.x = 2`. Source row 2 is
/// a null `s` over a valid `inner` with `x = 1`, so `coalesce` must fall back to
/// the target there and only row 1 matches.
#[rstest::rstest]
#[tokio::test]
async fn test_update_if_ignores_values_under_null_struct_in_computed_parent(
    #[values(
        "get_field(coalesce(source.s.inner, target.s.inner), 'x') = 1",
        "coalesce(source.s.inner, target.s.inner)['x'] = 1"
    )]
    condition: &str,
    #[values(false, true)] partial_source: bool,
    #[values(false, true)] use_index: bool,
) {
    let inner_fields: arrow_schema::Fields = vec![Field::new("x", DataType::Int64, true)].into();
    let s_fields: arrow_schema::Fields = vec![Field::new(
        "inner",
        DataType::Struct(inner_fields.clone()),
        true,
    )]
    .into();
    let s_of = |xs: Vec<i64>, valid: Option<Vec<bool>>| -> ArrayRef {
        let inner = StructArray::new(
            inner_fields.clone(),
            vec![Arc::new(Int64Array::from(xs))],
            None,
        );
        Arc::new(StructArray::new(
            s_fields.clone(),
            vec![Arc::new(inner)],
            valid.map(Into::into),
        ))
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("s", DataType::Struct(s_fields.clone()), true),
        Field::new("b", DataType::Utf8, true),
    ]));
    let target = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..5)),
            s_of(vec![2; 5], None),
            Arc::new(StringArray::from(vec!["old"; 5])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(target)], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let source = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            s_of(vec![1, 1, 3], Some(vec![true, false, true])),
            Arc::new(StringArray::from(vec!["new"; 3])),
        ],
    )
    .unwrap();
    let source = if partial_source {
        source.project(&[0, 1]).unwrap()
    } else {
        source
    };
    let source_schema = source.schema();
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, condition).unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index(use_index)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(source)], source_schema))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);

    // Every target row starts with `x = 2`; an updated row has `x = 1` or a null `s`.
    let after = ds.scan().try_into_batch().await.unwrap();
    let ids = after["id"].as_primitive::<arrow_array::types::Int64Type>();
    let structs = after["s"].as_struct();
    let inner = structs["inner"].as_struct();
    let xs = inner["x"].as_primitive::<arrow_array::types::Int64Type>();
    let mut updated = (0..after.num_rows())
        .filter(|&i| structs.is_null(i) || inner.is_null(i) || xs.value(i) != 2)
        .map(|i| ids.value(i))
        .collect::<Vec<_>>();
    updated.sort_unstable();
    assert_eq!(updated, [1]);
}

/// A literal compared with a `Float32` column the source omits is narrowed to
/// the column's type, as for any filter: `score = 0.1` matches the stored
/// `0.1f32`. An unqualified column only becomes a target field once bound, so
/// the literal must be resolved against the bound condition. The name is also
/// matched ignoring case, as the planner does.
#[rstest::rstest]
#[tokio::test]
async fn test_update_if_float32_omitted_column_literal(
    #[values("target.score = 0.1", "score = 0.1", "SCORE = 0.1")] condition: &str,
    #[values(false, true)] use_index: bool,
) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("score", DataType::Float32, true),
        Field::new("b", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..6)),
            Arc::new(Float32Array::from_iter_values(
                (0..6).map(|id| id as f32 / 10.0),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..6).map(|id| format!("b{id}")),
            )),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    let source = partial_source(vec![1, 2]);
    let schema = source.schema();
    let (_, stats) = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::update_if(&ds, condition).unwrap())
        .when_not_matched(WhenNotMatched::DoNothing)
        .use_index(use_index)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(source)], schema))
        .await
        .unwrap();
    assert_eq!(stats.num_updated_rows, 1);
}

/// A primary key nested in a struct the partial source omits must not stop the
/// indexed join from planning a SQL condition: the condition is parsed against
/// every dataset column, where the key's struct becomes a nullable field.
#[rstest::rstest]
#[tokio::test]
async fn test_indexed_partial_update_if_omits_nested_primary_key(
    #[values(false, true)] use_index: bool,
) {
    let pk = Field::new("pk", DataType::Utf8, false).with_metadata(
        [(
            lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
            "true".to_string(),
        )]
        .into(),
    );
    let info_fields: arrow_schema::Fields = vec![pk].into();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("info", DataType::Struct(info_fields.clone()), false),
        Field::new("b", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5])),
            Arc::new(StructArray::new(
                info_fields,
                vec![Arc::new(StringArray::from(vec![
                    "p0", "p1", "p2", "p3", "p4", "p5",
                ]))],
                None,
            )),
            Arc::new(StringArray::from(vec!["b0", "b1", "b2", "b3", "b4", "b5"])),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();

    let (ds, stats) = merge_on_id(
        &ds,
        partial_source(vec![1, 3]),
        "target.b <> source.b",
        false,
        MergeInsertWriteMode::Auto,
        use_index,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, 2);
    ds.schema().verify_primary_key().unwrap();
    let b = ds
        .scan()
        .project(&["b"])
        .unwrap()
        .filter("id IN (1, 3)")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut b = b["b"]
        .as_string::<i32>()
        .iter()
        .map(|v| v.unwrap().to_string())
        .collect::<Vec<_>>();
    b.sort();
    assert_eq!(b, ["B1", "B3"]);
}

/// Six rows `id` 0..6 with `a = id * 10`, `f = id / 10` as `Float32`,
/// `c = "c{id}"` and `b = "b{id}"`, two rows per fragment, and a BTree index
/// on `id`.
async fn indexed_float_condition_dataset() -> Dataset {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("a", DataType::Int64, true),
            Field::new("f", DataType::Float32, true),
            Field::new("c", DataType::Utf8, true),
            Field::new("b", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..6)),
            Arc::new(Int64Array::from_iter_values((0..6).map(|id| id * 10))),
            Arc::new(arrow_array::Float32Array::from_iter_values(
                (0..6).map(|id| id as f32 / 10.0),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..6).map(|id| format!("c{id}")),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..6).map(|id| format!("b{id}")),
            )),
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds
}

/// A condition on target columns the partial source omits selects the same
/// rows with and without the index, as a filter on the dataset would. On the
/// indexed join such a column is read through the `target` struct, so a
/// membership list on a `Float32` column has to be coerced to the column type
/// there too (0.3 as a double is not the stored 0.3f32), and a function
/// argument has to resolve to the target column.
#[rstest::rstest]
#[case::in_list("f IN (0.3, 0.4)", &[3, 4])]
#[case::qualified_in_list("target.f IN (0.3, 0.4)", &[3, 4])]
#[case::not_in_list("f NOT IN (0.3, 0.4)", &[1, 2])]
#[case::negated_in_list("NOT (f IN (0.3, 0.4))", &[1, 2])]
#[case::in_list_with_null("f IN (0.3, NULL)", &[3])]
#[case::between("f BETWEEN 0.3 AND 0.4", &[3, 4])]
#[case::equality_or("f = 0.3 OR target.f = 0.4", &[3, 4])]
#[case::integer_in_list("a IN (30, 40)", &[3, 4])]
#[case::function("abs(a) > 25", &[3, 4])]
#[case::qualified_function("abs(target.a) > 25", &[3, 4])]
#[case::nested_function("abs(abs(a) - 100) < 75", &[3, 4])]
#[case::function_in_list("upper(c) IN ('C3', 'C4')", &[3, 4])]
#[case::function_with_source_column("concat(c, source.b) = 'c3B3'", &[3])]
#[case::like("c LIKE 'c3%'", &[3])]
#[case::is_not_null("f IS NOT NULL AND a > 25", &[3, 4])]
#[case::cast("CAST(f AS DOUBLE) > 0.25", &[3, 4])]
#[case::coalesce("coalesce(a, 0) > 25", &[3, 4])]
#[tokio::test]
async fn test_partial_update_if_on_omitted_columns_matches_with_and_without_index(
    #[case] condition: &str,
    #[case] updated: &[i64],
    #[values(false, true)] use_index: bool,
) {
    let ds = indexed_float_condition_dataset().await;
    let (ds, stats) = merge_on_id(
        &ds,
        partial_source(vec![1, 2, 3, 4, 9]),
        condition,
        false,
        MergeInsertWriteMode::Auto,
        use_index,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, updated.len() as u64);
    let batch = ds.scan().try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let b = batch["b"].as_string::<i32>();
    let mut rows = (0..batch.num_rows())
        .map(|i| (ids.value(i), b.value(i).to_string()))
        .collect::<Vec<_>>();
    rows.sort();
    let expected = (0..6)
        .map(|id| {
            let prefix = if updated.contains(&id) { "B" } else { "b" };
            (id, format!("{prefix}{id}"))
        })
        .collect::<Vec<_>>();
    assert_eq!(rows, expected);
}

/// Rows `id` 0..6 with `x` (`Int64`), a struct `s` of `q` (`Int8`) and `b =
/// "b{id}"`, two rows per fragment and a BTree index on `id`, written to
/// `uri`. `q` holds -56, which `100 + 100` wraps to as `Int8`, and 1, which
/// `x + 128` equals on that row.
async fn int8_struct_dataset(uri: &str) -> Dataset {
    let q = arrow_array::Int8Array::from(vec![0, -56, 44, 1, 4, 5]);
    let s = StructArray::new(
        vec![Field::new("q", DataType::Int8, true)].into(),
        vec![Arc::new(q)],
        None,
    );
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("x", DataType::Int64, true),
            Field::new("s", s.data_type().clone(), true),
            Field::new("b", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Int64Array::from_iter_values(0..6)),
            Arc::new(Int64Array::from(vec![0, 0, 0, -127, 0, 0])),
            Arc::new(s),
            Arc::new(StringArray::from_iter_values(
                (0..6).map(|id| format!("b{id}")),
            )),
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await
    .unwrap();
    ds
}

/// `(id, b)` for every row of the dataset at `uri`, opened afresh, sorted by `id`.
async fn reopened_id_b_rows(uri: &str) -> Vec<(i64, String)> {
    let batch = Dataset::open(uri)
        .await
        .unwrap()
        .scan()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
    let b = batch["b"].as_string::<i32>();
    let mut rows = (0..batch.num_rows())
        .map(|i| (ids.value(i), b.value(i).to_string()))
        .collect::<Vec<_>>();
    rows.sort();
    rows
}

/// A compound item of a membership list on an `Int8` struct field keeps
/// numeric promotion, as in a plain filter: `100 + 100` is 200 rather than
/// `Int8`'s wrapped -56, and `x + 128` adds as `Int64` instead of failing to
/// narrow 128. The merge reads `s` through the `target` struct with and without
/// the index, and only the matching row is committed.
#[rstest::rstest]
#[case::constant_sum("target.s.q IN (100 + 100, 44)", 2)]
#[case::column_sum("target.s.q IN (target.x + 128)", 3)]
#[case::unqualified_column("target.s.q IN (x + 128)", 3)]
#[case::not_in("target.s.q NOT IN (target.x + 128, -56, 4)", 2)]
#[tokio::test]
async fn test_partial_update_if_in_list_compound_items_on_int8_field(
    #[case] condition: &str,
    #[case] updated: i64,
    #[values(false, true)] use_index: bool,
) {
    let dir = TempStrDir::default();
    let ds = int8_struct_dataset(dir.as_str()).await;
    let (_, stats) = merge_on_id(
        &ds,
        partial_source(vec![1, 2, 3, 4, 9]),
        condition,
        false,
        MergeInsertWriteMode::Auto,
        use_index,
    )
    .await
    .unwrap();
    assert_eq!(stats.num_updated_rows, 1, "{condition}");
    let expected = (0..6)
        .map(|id| {
            let prefix = if id == updated { "B" } else { "b" };
            (id, format!("{prefix}{id}"))
        })
        .collect::<Vec<_>>();
    assert_eq!(reopened_id_b_rows(dir.as_str()).await, expected);
}

/// An unqualified column that both the source and the target carry is
/// ambiguous inside a function argument as it is outside one, and the error
/// says how to qualify it.
#[rstest::rstest]
#[tokio::test]
async fn test_partial_update_if_ambiguous_column_in_function(
    #[values("upper(b) = 'B3'", "b = 'B3'")] condition: &str,
) {
    let ds = indexed_float_condition_dataset().await;
    let err = merge_on_id(
        &ds,
        partial_source(vec![1, 3]),
        condition,
        false,
        MergeInsertWriteMode::Auto,
        true,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Write 'source.b' or 'target.b' instead"),
        "{err}"
    );
}
