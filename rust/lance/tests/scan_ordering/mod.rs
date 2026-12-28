// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    ArrayRef, BinaryArray, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, RecordBatchReader, StringArray, UInt32Array, cast::AsArray, record_batch,
    types::Int32Type,
};
use arrow_ord::sort::{SortColumn, lexsort_to_indices};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SortOptions};
use arrow_select::take;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::dataset::scanner::{ColumnOrdering, MaterializationStyle, OrderedIndexMode};
use lance::index::DatasetIndexExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn test_scan_sort_byte_view_keys(
    #[values(false, true)] project_keys: bool,
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)] storage_version: LanceFileVersion,
) {
    let long_text = "a value that does not fit inline";
    let high_bytes: &[u8] = b"\xffa value that does not fit inline";
    let low_bytes: &[u8] = b"\x00";
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, true)
            .with_metadata([("description".into(), "sort key".into())].into()),
        ArrowField::new("bytes", DataType::Binary, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..8)),
            Arc::new(StringArray::from(vec![
                Some("short"),
                None,
                Some(long_text),
                Some("short"),
                Some(long_text),
                Some("éclair"),
                None,
                Some("short"),
            ])),
            Arc::new(BinaryArray::from(vec![
                Some(low_bytes),
                Some(high_bytes),
                Some(low_bytes),
                Some(high_bytes),
                None,
                Some(low_bytes),
                None,
                Some(high_bytes),
            ])),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 4)), Ok(batch.slice(4, 4))], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 4,
            data_storage_version: Some(storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let mut scan = dataset.scan();
    if !project_keys {
        scan.project(&["id"]).unwrap();
    }
    scan.order_by(Some(vec![
        ColumnOrdering::asc_nulls_first("text".into()),
        ColumnOrdering {
            column_name: "bytes".into(),
            ascending: false,
            nulls_first: false,
        },
        ColumnOrdering::asc_nulls_first("id".into()),
    ]))
    .unwrap();

    let result = scan.try_into_batch().await.unwrap();
    let expected =
        take::take_record_batch(&batch, &UInt32Array::from(vec![1, 6, 2, 4, 3, 7, 0, 5])).unwrap();
    let expected = if project_keys {
        expected
    } else {
        expected.project(&[0]).unwrap()
    };
    assert_eq!(result.schema(), expected.schema());
    assert_eq!(result, expected);

    let plan = scan.create_plan().await.unwrap();
    if project_keys {
        let ordering = plan.properties().output_ordering().unwrap();
        assert_eq!(ordering.len(), 3);
    }

    scan.limit(Some(3), Some(2)).unwrap();
    assert_eq!(scan.try_into_batch().await.unwrap(), expected.slice(2, 3));

    assert_eq!(
        sort_key_types(&plan),
        Some(vec![
            DataType::Utf8View,
            DataType::BinaryView,
            DataType::Int32
        ])
    );
}

fn sort_key_types(plan: &Arc<dyn ExecutionPlan>) -> Option<Vec<DataType>> {
    let mut sort_types = None;
    plan.apply(|node| {
        if let Some(sort) = node.downcast_ref::<SortExec>() {
            let schema = sort.input().schema();
            sort_types = Some(
                sort.expr()
                    .iter()
                    .map(|key| key.expr.data_type(&schema))
                    .collect::<datafusion::common::Result<Vec<_>>>()?,
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    sort_types
}

#[tokio::test]
async fn test_single_binary_sort_keeps_specialized_merge() {
    let values = BinaryArray::from(vec![&b"b"[..], &b"ab"[..], &b"a"[..]]);
    let batch = RecordBatch::try_from_iter([("key", Arc::new(values) as _)]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let mut scan = dataset.scan();
    scan.order_by(Some(vec![ColumnOrdering::asc_nulls_last("key".into())]))
        .unwrap();

    assert_eq!(
        sort_key_types(&scan.create_plan().await.unwrap()),
        Some(vec![DataType::Binary])
    );
    let expected = take::take_record_batch(&batch, &UInt32Array::from(vec![2, 1, 0])).unwrap();
    assert_eq!(scan.try_into_batch().await.unwrap(), expected);
}

#[rstest]
#[case::single(false)]
#[case::prefix(true)]
#[tokio::test]
async fn test_byte_key_ordering_served_by_btree(#[case] prefix: bool) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4]),
        ("key", Utf8, ["cat", "a long sort key", "z", "b", "d"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["key"],
            IndexType::BTree,
            Some("key_order".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();

    let mut ordering = vec![ColumnOrdering::asc_nulls_last("key".into())];
    if prefix {
        ordering.push(ColumnOrdering::desc_nulls_last("id".into()));
    }
    let mut scan = dataset.scan();
    scan.ordered_index(OrderedIndexMode::Required)
        .order_by(Some(ordering))
        .unwrap()
        .limit(Some(3), None)
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("OrderedIndexScan"), "{plan}");
    let expected = take::take_record_batch(&batch, &UInt32Array::from(vec![1, 3, 0])).unwrap();
    let output = scan.try_into_batch().await.unwrap();
    assert_eq!(output.schema(), schema);
    assert_eq!(output, expected);
    if prefix {
        assert!(plan.contains("SortExec: TopK(fetch=3)"), "{plan}");
        assert!(plan.contains("sort_prefix=[key@0 ASC"), "{plan}");
        assert_eq!(
            sort_key_types(&scan.create_plan().await.unwrap()),
            Some(vec![DataType::Utf8, DataType::Int32])
        );
        scan.ordered_index(OrderedIndexMode::Off);
        assert_eq!(
            sort_key_types(&scan.create_plan().await.unwrap()),
            Some(vec![DataType::Utf8View, DataType::Int32])
        );
        assert_eq!(scan.try_into_batch().await.unwrap(), expected);
    }
}

/// A fast search returns the same rows whether or not a B-tree supplies the
/// order: those in fragments that the filter's index covers.
#[rstest]
#[case::same_column("ts >= 0", [10, 11])]
#[case::other_column("cat = 1", [5, 6])]
#[tokio::test]
async fn test_ordered_fast_search_skips_fragments_outside_filter_index(
    #[case] filter: &str,
    #[case] expected: [i32; 2],
) {
    // Fragment 0 is in both indexes, fragment 1 only in `cat`, fragment 2 in neither.
    let mut dataset = Dataset::write(
        ordered_fast_search_batch([10, 11]),
        "memory://",
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index(&["ts"], IndexType::BTree, None, &params, false)
        .await
        .unwrap();
    dataset
        .append(ordered_fast_search_batch([5, 6]), None)
        .await
        .unwrap();
    dataset
        .create_index(&["cat"], IndexType::BTree, None, &params, false)
        .await
        .unwrap();
    dataset
        .append(ordered_fast_search_batch([0, 1]), None)
        .await
        .unwrap();

    for mode in [OrderedIndexMode::Off, OrderedIndexMode::Required] {
        let mut scan = dataset.scan();
        scan.ordered_index(mode)
            .fast_search()
            .filter(filter)
            .unwrap()
            .project(&["ts"])
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(2), None)
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert_eq!(
            plan.contains("OrderedIndexScan"),
            mode == OrderedIndexMode::Required,
            "{plan}"
        );
        let rows = scan.try_into_batch().await.unwrap();
        assert_eq!(
            rows["ts"].as_primitive::<Int32Type>().values(),
            &expected,
            "{plan}"
        );
    }
}

fn ordered_fast_search_batch(ts: [i32; 2]) -> impl RecordBatchReader + Send + 'static {
    let batch = record_batch!(("ts", Int32, ts.to_vec()), ("cat", Int32, [1, 1])).unwrap();
    RecordBatchIterator::new([Ok(batch.clone())], batch.schema())
}

/// A top-k reads the sort keys and the narrow columns, and takes the wide
/// columns for the rows that survive the limit. A full sort, a scan that reads
/// every column early, and a limit that keeps every row still read everything
/// in one pass.
#[rstest]
#[tokio::test]
async fn test_top_k_takes_wide_columns_after_limit(
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let num_rows = 240;
    // Every value of `x` repeats, and every 13th row is null.
    let x = Int32Array::from_iter((0..num_rows).map(|i| (i % 13 != 0).then_some(i * 7 % 11)));
    let vector = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..num_rows * 16).map(|value| value as f32)),
        16,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..num_rows)) as ArrayRef,
        ),
        ("x", Arc::new(x) as ArrayRef),
        ("vector", Arc::new(vector) as ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 64,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // Row 22 holds the smallest `x`.
    dataset.delete("id = 22").await.unwrap();

    // The four fragments hold 239 live rows.
    for (case, limit, offset, style, source_read, takes_vector) in [
        (
            "top-k",
            Some(5),
            None,
            MaterializationStyle::Heuristic,
            "projection=[id, x], num_fragments=4, range_before=None, range_after=None, row_id=true",
            true,
        ),
        (
            "offset and limit leave one row",
            Some(235),
            Some(3),
            MaterializationStyle::Heuristic,
            "projection=[id, x], num_fragments=4, range_before=None, range_after=None, row_id=true",
            true,
        ),
        (
            "offset and limit keep every row",
            Some(236),
            Some(3),
            MaterializationStyle::Heuristic,
            "projection=[id, x, vector], num_fragments=4, range_before=None, range_after=None, row_id=false",
            false,
        ),
        (
            "full sort",
            None,
            None,
            MaterializationStyle::Heuristic,
            "projection=[id, x, vector], num_fragments=4, range_before=None, range_after=None, row_id=false",
            false,
        ),
        (
            "all early",
            Some(5),
            None,
            MaterializationStyle::AllEarly,
            "projection=[id, x, vector], num_fragments=4, range_before=None, range_after=None, row_id=false",
            false,
        ),
    ] {
        let mut scan = dataset.scan();
        scan.order_by(Some(vec![ColumnOrdering::asc_nulls_last("x".into())]))
            .unwrap()
            .limit(limit, offset)
            .unwrap()
            .materialization_style(style);
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(plan.contains(source_read), "{case}:\n{plan}");
        assert_eq!(
            plan.contains("projection=[vector], source=stream(_rowid)"),
            takes_vector,
            "{case}:\n{plan}"
        );
    }

    let all_rows = dataset.scan().try_into_batch().await.unwrap();
    for (ascending, nulls_first) in [(true, false), (false, true)] {
        let order = lexsort_to_indices(
            &[
                SortColumn {
                    values: all_rows["x"].clone(),
                    options: Some(SortOptions {
                        descending: !ascending,
                        nulls_first,
                    }),
                },
                SortColumn {
                    values: all_rows["id"].clone(),
                    options: None,
                },
            ],
            None,
        )
        .unwrap();
        let sorted = take::take_record_batch(&all_rows, &order).unwrap();
        for (limit, offset) in [(5, 0), (5, 3), (235, 3), (300, 0)] {
            let mut scan = dataset.scan();
            scan.order_by(Some(vec![
                ColumnOrdering {
                    column_name: "x".into(),
                    ascending,
                    nulls_first,
                },
                ColumnOrdering::asc_nulls_first("id".into()),
            ]))
            .unwrap()
            .limit(Some(limit as i64), Some(offset as i64))
            .unwrap();
            let expected = sorted.slice(offset, limit.min(sorted.num_rows() - offset));
            assert_eq!(
                scan.try_into_batch().await.unwrap(),
                expected,
                "ascending={ascending}, nulls_first={nulls_first}, limit={limit}, offset={offset}"
            );
        }
    }
}

/// A limit above the take threshold of non-covering ordered reads keeps the
/// one-pass read under the default materialization style, as the ordered-index
/// path does. An explicit late style still takes after the limit.
#[tokio::test]
async fn test_top_k_above_take_threshold_reads_in_one_pass() {
    let num_rows = 10_240;
    let vector = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values((0..num_rows * 16).map(|value| value as f32)),
        16,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..num_rows)) as ArrayRef,
        ),
        (
            "x",
            Arc::new(Int32Array::from_iter_values((0..num_rows).rev())) as ArrayRef,
        ),
        ("vector", Arc::new(vector) as ArrayRef),
    ])
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    for (case, limit, style, source_read, take) in [
        (
            "at the threshold",
            10_000,
            MaterializationStyle::Heuristic,
            "projection=[id, x], num_fragments=1, range_before=None, range_after=None, row_id=true",
            Some("projection=[vector], source=stream(_rowid)"),
        ),
        (
            "above the threshold",
            10_001,
            MaterializationStyle::Heuristic,
            "projection=[id, x, vector], num_fragments=1, range_before=None, range_after=None, row_id=false",
            None,
        ),
        (
            "above the threshold, all late",
            10_001,
            MaterializationStyle::AllLate,
            "projection=[x], num_fragments=1, range_before=None, range_after=None, row_id=true",
            Some("projection=[id, vector], source=stream(_rowid)"),
        ),
    ] {
        let mut scan = dataset.scan();
        scan.order_by(Some(vec![ColumnOrdering::asc_nulls_last("x".into())]))
            .unwrap()
            .limit(Some(limit), None)
            .unwrap()
            .materialization_style(style);
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(plan.contains(source_read), "{case}:\n{plan}");
        assert_eq!(
            plan.contains("source=stream"),
            take.is_some(),
            "{case}:\n{plan}"
        );
        if let Some(take) = take {
            assert!(plan.contains(take), "{case}:\n{plan}");
        }
    }
}
