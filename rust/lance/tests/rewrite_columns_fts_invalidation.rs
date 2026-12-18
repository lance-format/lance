// SPDX-License-Identifier: Apache-2.0
//! Small, fixture-independent contract test for row-level FTS invalidation.
#![cfg(feature = "fts-row-invalidation")]

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance::dataset::MergeInsertBuilder;
use lance::dataset::write::WriteParams;
use lance::dataset::write::merge_insert::{MergeInsertWriteMode, WhenMatched, WhenNotMatched};
use lance::index::DatasetIndexExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_datafusion::utils::reader_to_stream;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{
    BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams, inverted::InvertedIndexParams,
};
use lance_table::format::IndexMetadata;

async fn hits(dataset: &Dataset, term: &str, fast: bool) -> usize {
    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new(term.to_owned()))
        .unwrap();
    if fast {
        scan.fast_search();
    }
    scan.try_into_batch().await.unwrap().num_rows()
}

#[tokio::test]
async fn rewrite_columns_minimal_fts_row_invalidation_contract() {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("minimal-contract.lance");
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0, 1.0, 1.0, 0.0, 0.5, 0.5, -1.0, 0.0]),
        2,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 4])) as arrow_array::ArrayRef,
        ),
        (
            "keep",
            Arc::new(Int32Array::from(vec![10, 11, 12, 13])) as arrow_array::ArrayRef,
        ),
        ("vector", Arc::new(vectors) as arrow_array::ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["keep"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            true,
        )
        .await
        .unwrap();

    let mut before_scan = dataset.scan();
    before_scan.project(&["id", "keep", "vector"]).unwrap();
    before_scan.with_row_address();
    let before = before_scan.try_into_batch().await.unwrap();
    let btree_before = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == "keep_idx")
        .unwrap()
        .clone();

    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 3])),
            Arc::new(StringArray::from(vec!["newtoken"; 2])),
        ],
    )
    .unwrap();
    let updated = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        ))))
        .await
        .unwrap()
        .0;

    assert_eq!(updated.get_fragments().len(), 2);
    assert_eq!(hits(&updated, "oldtoken", false).await, 2);
    assert_eq!(hits(&updated, "newtoken", false).await, 2);
    assert_eq!(hits(&updated, "oldtoken", true).await, 2);
    assert_eq!(hits(&updated, "newtoken", true).await, 0);
    let indices = updated.load_indices().await.unwrap();
    let fts_mask = indices
        .iter()
        .find(|index| index.name == "text_idx")
        .unwrap()
        .fts_invalidation()
        .unwrap();
    assert_eq!(fts_mask.len(), 2);
    let btree_after: IndexMetadata = indices
        .iter()
        .find(|index| index.name == "keep_idx")
        .unwrap()
        .clone();
    assert_eq!(
        btree_before, btree_after,
        "the unrelated BTREE index metadata must remain unchanged"
    );

    let mut after_scan = updated.scan();
    after_scan.project(&["id", "keep", "vector"]).unwrap();
    after_scan.with_row_address();
    assert_eq!(
        before,
        after_scan.try_into_batch().await.unwrap(),
        "RewriteColumns must preserve row addresses, vector values, and other columns"
    );

    let mut updated = updated.as_ref().clone();
    updated
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 2);
    assert_eq!(hits(&reopened, "newtoken", true).await, 2);
}
