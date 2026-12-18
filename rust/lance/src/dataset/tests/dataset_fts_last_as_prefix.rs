// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `MatchQuery::last_as_prefix` on datasets with partial and full index coverage.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
use futures::TryStreamExt;
use lance_core::ROW_ID;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::inverted::query::{BooleanQuery, FtsQuery, MatchQuery, Occur, Operator};
use lance_table::format::overlay::OverlayCoverage;
use std::sync::Arc;

use crate::Dataset;
use crate::dataset::scanner::{MetadataRequest, TrackTotalHits};
use crate::dataset::tests::dataset_index::create_fragmented_fts_index_with_groups;
use crate::dataset::tests::dataset_overlay_index_masking::commit_overlay;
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

#[tokio::test]
async fn test_limited_boolean_prefix_reads_unindexed_rows() {
    let initial = arrow_array::record_batch!(("body", Utf8, ["lazy cat", "quick fox"])).unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index_with_groups(&mut dataset, "body", false, vec![vec![0]]).await;
    let tail = arrow_array::record_batch!(("body", Utf8, ["lazy walnut"])).unwrap();
    let schema = tail.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(tail)], schema), None)
        .await
        .unwrap();

    // A limit used to send this to the hybrid compound scorer, whose residual
    // path matches `wal` exactly and so missed the appended `walnut`.
    let query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            MatchQuery::new("lazy".into())
                .with_column(Some("body".into()))
                .into(),
        ),
        (
            Occur::Must,
            MatchQuery::new("wal".into())
                .with_column(Some("body".into()))
                .with_last_as_prefix(true)
                .into(),
        ),
    ])
    .into();
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let unlimited = batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
    assert_eq!(unlimited, vec![1 << 32]);
    let plan = fts_plan(&dataset, query.clone()).await;
    let limited = fts_results(&dataset, query)
        .await
        .into_iter()
        .map(|(row, _)| row)
        .collect::<Vec<_>>();
    assert_eq!(limited, unlimited, "{plan}");
}

#[tokio::test]
async fn test_exact_total_hits_refuses_prefix_queries() {
    let batch = arrow_array::record_batch!(("body", Utf8, ["walrus", "walnut"])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index_with_groups(&mut dataset, "body", false, vec![vec![0]]).await;
    let prefix = MatchQuery::new("wal".into())
        .with_column(Some("body".into()))
        .with_last_as_prefix(true);
    // The counter looks up `wal` as it is and would certify zero hits, so the
    // request is refused, also for a prefix leaf inside a positive OR.
    for query in [
        FtsQuery::from(prefix.clone()),
        BooleanQuery::new([(Occur::Should, prefix.into())]).into(),
    ] {
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new_query(query))
            .unwrap();
        let err = match scan
            .try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
            )
            .await
        {
            Ok(mut stream) => {
                while stream.try_next().await.unwrap().is_some() {}
                panic!(
                    "exact total hits accepted a prefix query: {:?}",
                    stream.metadata()
                );
            }
            Err(err) => err,
        };
        assert!(err.to_string().contains("UnsupportedMetadata"), "{err}");
    }
}

/// A vocabulary-expanding leaf picks its terms from every fragment, so a
/// fragment-restricted Boolean query must keep the same answer once the
/// unindexed tail is indexed.
#[rstest::rstest]
#[case::prefix(MatchQuery::new("wal".into()).with_last_as_prefix(true))]
#[case::fuzzy(MatchQuery::new("walx".into()).with_fuzziness(Some(1)))]
#[tokio::test]
async fn test_fragment_restricted_boolean_expansion_ignores_index_coverage(
    #[case] expanding: MatchQuery,
) {
    let initial = arrow_array::record_batch!(("body", Utf8, ["lazy wall"])).unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index_with_groups(&mut dataset, "body", false, vec![vec![0]]).await;
    let tail = arrow_array::record_batch!(("body", Utf8, ["lazy walk"])).unwrap();
    let schema = tail.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(tail)], schema), None)
        .await
        .unwrap();

    let query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            MatchQuery::new("lazy".into())
                .with_column(Some("body".into()))
                .into(),
        ),
        (
            Occur::Must,
            expanding
                .with_column(Some("body".into()))
                .with_max_expansions(1)
                .into(),
        ),
    ])
    .into();
    async fn first_fragment_rows(dataset: &Dataset, query: &FtsQuery, limit: bool) -> Vec<u64> {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .with_fragments(vec![dataset.get_fragments()[0].metadata().clone()])
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap();
        if limit {
            scan.limit(Some(10), None).unwrap();
        }
        let batch = scan.try_into_batch().await.unwrap();
        batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec()
    }

    let mut before = Vec::new();
    for limit in [false, true] {
        before.push(first_fragment_rows(&dataset, &query, limit).await);
    }
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let mut after = Vec::new();
    for limit in [false, true] {
        after.push(first_fragment_rows(&dataset, &query, limit).await);
    }
    assert_eq!(before, after);
}

/// An overlay rewrites indexed rows, so a term it adds is missing from the
/// index just like a term in an unindexed append. A fragment-restricted
/// Boolean query must still let that term take an expansion slot.
#[rstest::rstest]
#[case::prefix(MatchQuery::new("wal".into()).with_last_as_prefix(true))]
#[case::fuzzy(MatchQuery::new("walx".into()).with_fuzziness(Some(1)))]
#[tokio::test]
async fn test_fragment_restricted_boolean_expansion_sees_other_overlays(
    #[case] expanding: MatchQuery,
) {
    let batch = arrow_array::record_batch!(("body", Utf8, ["lazy wall", "lazy desk"])).unwrap();
    let schema = batch.schema();
    let params = crate::dataset::WriteParams {
        max_rows_per_file: 1,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(params),
    )
    .await
    .unwrap();
    create_fragmented_fts_index_with_groups(&mut dataset, "body", false, vec![vec![0, 1]]).await;
    let dataset = commit_overlay(
        dataset,
        "walk_overlay",
        1,
        &[0],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["lazy walk"]))],
    )
    .await;

    let query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            MatchQuery::new("lazy".into())
                .with_column(Some("body".into()))
                .into(),
        ),
        (
            Occur::Must,
            expanding
                .with_column(Some("body".into()))
                .with_max_expansions(1)
                .into(),
        ),
    ])
    .into();
    let FtsQuery::Boolean(boolean) = &query else {
        unreachable!()
    };
    let leaf = boolean.must[1].clone();
    // `walk` sorts before `wall`, so it takes the only expansion slot and
    // fragment 0 has no match, as the unrestricted leaf reports.
    for query in [&query, &leaf] {
        for limit in [false, true] {
            let mut scan = dataset.scan();
            scan.with_row_id()
                .with_fragments(vec![dataset.get_fragments()[0].metadata().clone()])
                .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                .unwrap();
            if limit {
                scan.limit(Some(10), None).unwrap();
            }
            let batch = scan.try_into_batch().await.unwrap();
            let rows = batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
            assert!(
                rows.is_empty(),
                "limit={limit} rows={rows:?} query={query:?}"
            );
        }
    }
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(leaf))
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let rows = batch[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
    assert_eq!(rows, vec![1 << 32]);
}
