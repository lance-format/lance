// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A prefiltered boolean FTS query over a table with rows that are not in
//! the FTS indexes yet must return the matches from the indexed part as well
//! as from the unindexed part, every time it runs.

use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::{
    ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{BooleanQuery, FtsQuery, MatchQuery, Occur};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use rstest::rstest;

use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::index::DatasetIndexExt;

const INDEXED: i64 = 40;
const UNINDEXED: i64 = 5;
const RUNS: usize = 25;

fn schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("deleted", DataType::Boolean, false),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
            true,
        ),
        ArrowField::new("a", DataType::Utf8, true),
        ArrowField::new("b", DataType::Utf8, true),
    ]))
}

/// Every row matches "hello" in `a`; no row matches it in `b`.
fn rows(start: i64, count: i64) -> RecordBatch {
    let mut tags = ListBuilder::new(StringBuilder::new());
    for _ in 0..count {
        tags.values().append_value("public");
        tags.append(true);
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(start..start + count)),
        Arc::new(BooleanArray::from(vec![false; count as usize])),
        Arc::new(tags.finish()),
        Arc::new(StringArray::from_iter_values(
            (0..count).map(|_| "hello world"),
        )),
        Arc::new(StringArray::from_iter_values(
            (0..count).map(|_| "something else"),
        )),
    ];
    RecordBatch::try_new(schema(), columns).unwrap()
}

async fn dataset(stable_row_ids: bool) -> (TempStrDir, Dataset) {
    let path = TempStrDir::default();
    let params = WriteParams {
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new([Ok(rows(0, INDEXED))], schema());
    let mut dataset = Dataset::write(reader, path.as_str(), Some(params.clone()))
        .await
        .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::LabelList,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
            true,
        )
        .await
        .unwrap();
    for column in ["a", "b"] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    let reader = RecordBatchIterator::new([Ok(rows(INDEXED, UNINDEXED))], schema());
    let append = WriteParams {
        mode: WriteMode::Append,
        ..params
    };
    let dataset = Dataset::write(reader, path.as_str(), Some(append))
        .await
        .unwrap();
    (path, dataset)
}

fn query() -> FullTextSearchQuery {
    FullTextSearchQuery::new_query(FtsQuery::Boolean(BooleanQuery::new([
        (
            Occur::Should,
            MatchQuery::new("hello".to_string())
                .with_column(Some("a".to_string()))
                .into(),
        ),
        (
            Occur::Should,
            MatchQuery::new("hello".to_string())
                .with_column(Some("b".to_string()))
                .into(),
        ),
    ])))
    .limit(Some(100))
}

async fn count(dataset: &Dataset, prefilter: bool) -> usize {
    let mut scan = dataset.scan();
    scan.full_text_search(query()).unwrap();
    scan.filter("deleted = false AND array_has_any(tags, ['public'])")
        .unwrap();
    scan.prefilter(prefilter);
    scan.project(&["id"]).unwrap();
    scan.try_into_batch().await.unwrap().num_rows()
}

// The leaves of the boolean query read the prefilter concurrently; a
// current-thread runtime serializes them and hides a lost allow-list.
#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn prefiltered_boolean_fts_keeps_indexed_matches(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] prefilter: bool,
) {
    let (_path, dataset) = dataset(stable_row_ids).await;
    let expected = (INDEXED + UNINDEXED) as usize;
    let mut counts = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        counts.push(count(&dataset, prefilter).await);
    }
    assert!(
        counts.iter().all(|&n| n == expected),
        "expected {expected} rows in every run, got {counts:?}"
    );
}
