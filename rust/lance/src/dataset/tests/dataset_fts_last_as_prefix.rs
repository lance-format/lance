// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `MatchQuery::last_as_prefix` on datasets with partial and full index coverage.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{RecordBatch, RecordBatchIterator};
use lance_core::ROW_ID;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::inverted::query::{BooleanQuery, FtsQuery, MatchQuery, Occur, Operator};

use crate::Dataset;
use crate::dataset::tests::dataset_index::create_fragmented_fts_index_with_groups;
use crate::index::DatasetIndexExt;

async fn fts_results(dataset: &Dataset, query: FtsQuery) -> Vec<(u64, f32)> {
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scan.limit(Some(10), None).unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
    row_ids
        .iter()
        .copied()
        .zip(scores.iter().copied())
        .collect()
}

async fn fts_plan(dataset: &Dataset, query: FtsQuery) -> String {
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scan.limit(Some(10), None).unwrap();
    scan.explain_plan(false).await.unwrap()
}

#[tokio::test]
async fn test_match_last_as_prefix_across_index_coverage() {
    let indexed = arrow_array::record_batch!((
        "body",
        Utf8,
        [
            "lazy walrus",
            "lazy cat",
            "wall street",
            "lazy wallaby",
            "quick fox"
        ]
    ))
    .unwrap();
    let batch_reader = |batch: RecordBatch| {
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)].into_iter(), schema)
    };
    let mut dataset = Dataset::write(batch_reader(indexed), "memory://", None)
        .await
        .unwrap();
    create_fragmented_fts_index_with_groups(&mut dataset, "body", false, vec![vec![0]]).await;
    // The tail stays unindexed until the index is optimized, so the first pass
    // finds `walnut` only through flat search.
    let tail = arrow_array::record_batch!(("body", Utf8, ["lazy walnut", "walnut"])).unwrap();
    dataset.append(batch_reader(tail), None).await.unwrap();

    let query = |operator| -> FtsQuery {
        MatchQuery::new("lazy wal".into())
            .with_column(Some("body".into()))
            .with_operator(operator)
            .with_last_as_prefix(true)
            .into()
    };
    let mut previous = Vec::new();
    for full in [false, true] {
        if full {
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
        }
        let plan = fts_plan(&dataset, query(Operator::And)).await;
        assert_eq!(plan.contains("FlatMatchQuery"), !full, "{plan}");

        let and_hits = fts_results(&dataset, query(Operator::And)).await;
        let mut rows = and_hits.iter().map(|(row, _)| *row).collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(rows, vec![0, 3, (1 << 32)]);

        let or_hits = fts_results(&dataset, query(Operator::Or)).await;
        let mut rows = or_hits.iter().map(|(row, _)| *row).collect::<Vec<_>>();
        rows.sort_unstable();
        assert_eq!(rows, vec![0, 1, 2, 3, (1 << 32), (1 << 32) + 1]);

        // Without the flag `wal` is an exact term that no row contains.
        let exact: FtsQuery = MatchQuery::new("lazy wal".into())
            .with_column(Some("body".into()))
            .with_operator(Operator::And)
            .into();
        assert!(fts_results(&dataset, exact).await.is_empty());

        let hits = [and_hits, or_hits].concat();
        if previous.is_empty() {
            previous = hits;
        } else {
            assert_eq!(hits.len(), previous.len());
            for ((row, score), (expected_row, expected_score)) in hits.iter().zip(&previous) {
                assert_eq!(row, expected_row);
                assert!(
                    (score - expected_score).abs() <= 1e-5 * expected_score.abs().max(1.0),
                    "{row}: {score} vs {expected_score}"
                );
            }
        }
    }

    // The flag also applies inside a compound query.
    let nested: FtsQuery = BooleanQuery::new([
        (Occur::Must, query(Operator::Or)),
        (
            Occur::MustNot,
            MatchQuery::new("street".into())
                .with_column(Some("body".into()))
                .into(),
        ),
    ])
    .into();
    let mut rows = fts_results(&dataset, nested)
        .await
        .into_iter()
        .map(|(row, _)| row)
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, vec![0, 1, 3, (1 << 32), (1 << 32) + 1]);
}
