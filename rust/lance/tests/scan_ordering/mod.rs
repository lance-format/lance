// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    BinaryArray, Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt32Array,
    record_batch,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use arrow_select::take;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::dataset::scanner::{ColumnOrdering, OrderedIndexMode};
use lance::index::DatasetIndexExt;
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
