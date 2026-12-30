// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector and full-text search through the real scanner, compared with Lance's
//! own path to the same index files.

mod common;

use common::{
    Counted, Search, assert_hits, delete_and_update, full_text, match_all, open_with,
    rewrite_and_append, rows, table, vector, write,
};
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use lance::Dataset;
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur, Operator, PhraseQuery,
};
use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams};
use lance_index_plugins::{FtsPlugin, IvfRqPlugin};
use lance_linalg::distance::DistanceType;
use rstest::rstest;

#[rstest]
#[tokio::test]
async fn ivf_rq_search(
    #[values(DistanceType::L2, DistanceType::Cosine, DistanceType::Dot)] metric: DistanceType,
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let params = VectorIndexParams::ivf_rq(2, 1, metric);
    table(&dir, "vector", IndexType::Vector, &params, stable_row_ids).await;
    let plugin = Counted::new(IvfRqPlugin);
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();

    for (filter, refine, effort) in [
        (None, None, None),
        (None, None, Some(0.0)),
        (None, None, Some(1.0)),
        (Some("id > 20"), None, None),
        (None, Some(4), None),
        (Some("key < 30"), Some(4), None),
    ] {
        let context = format!("{filter:?} {refine:?} {effort:?}");
        let search = Search {
            metric,
            k: 10,
            filter,
            refine,
            effort,
            use_index: true,
        };
        for seed in 0..3 {
            let query = vector(6000 + seed);
            let expected = search.run(&built_in, &query).await;
            assert_eq!(plugin.take_searches(), 0);
            let actual = search.run(&dataset, &query).await;
            assert!(plugin.take_searches() > 0);
            assert_hits(&actual, &expected, &context);
        }
    }
    let recall = Search {
        metric,
        k: 10,
        filter: None,
        refine: None,
        effort: None,
        use_index: true,
    }
    .recall(&dataset)
    .await;
    assert!(recall >= 0.5, "recall is {recall}");
}

/// The first segment still has the old vectors of these rows.
#[rstest]
#[tokio::test]
async fn ivf_rq_ignores_replaced_vectors(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write(&dir, rows(0..150), stable_row_ids).await;
    let params = VectorIndexParams::ivf_rq(2, 1, DistanceType::L2);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let replaced = 20..30;
    let vectors = rows(521..531).column_by_name("vector").unwrap().clone();
    let ids = rows(replaced.clone()).column_by_name("id").unwrap().clone();
    let columns =
        RecordBatch::try_from_iter_with_nullable([("id", ids, false), ("vector", vectors, true)])
            .unwrap();
    let dataset = rewrite_and_append(&dir, columns).await;
    let segments = dataset.load_indices().await.unwrap();
    assert_eq!(segments.len(), 2);

    let plugin = Counted::new(IvfRqPlugin);
    let dataset = open_with(&dir, plugin.clone()).await;
    let search = Search {
        metric: DistanceType::L2,
        k: 5,
        filter: None,
        refine: None,
        effort: Some(1.0),
        use_index: true,
    };
    for id in replaced {
        let hits = search.run(&dataset, &vector(id as u64)).await;
        assert_eq!(plugin.take_searches(), 2);
        assert_eq!(hits.len(), 5);
        assert!(!hits.iter().any(|hit| hit.0 == id), "row {id} is stale");

        let refined = Search {
            refine: Some(4),
            ..search
        };
        let hits = refined.run(&dataset, &vector(id as u64 + 501)).await;
        assert_eq!(plugin.take_searches(), 2);
        assert_eq!(hits[0].0, id, "row {id} has its new vector");
        let mut found = hits.iter().map(|hit| hit.0).collect::<Vec<_>>();
        found.sort_unstable();
        found.dedup();
        assert_eq!(found.len(), 5, "a row comes back once");
    }
}

#[tokio::test]
async fn ivf_rq_declines_another_metric() {
    let dir = TempStrDir::default();
    let params = VectorIndexParams::ivf_rq(2, 1, DistanceType::L2);
    table(&dir, "vector", IndexType::Vector, &params, false).await;
    let plugin = Counted::new(IvfRqPlugin);
    let dataset = open_with(&dir, plugin.clone()).await;
    let search = Search {
        metric: DistanceType::Cosine,
        k: 10,
        filter: None,
        refine: None,
        effort: None,
        use_index: true,
    };
    // Lance scans instead, so the answer is exact.
    assert_eq!(search.recall(&dataset).await, 1.0);
    assert_eq!(plugin.take_searches(), 0);
}

const QUERIES: [&str; 4] = ["banana", "apple cherry", "moved", "filler date"];

/// Rows the index does not cover score as if it did, because Lance merges the
/// counts of both sides before either ranks.
#[tokio::test]
async fn fts_scores_do_not_depend_on_coverage() {
    let (partial, full) = (TempStrDir::default(), TempStrDir::default());
    let params = InvertedIndexParams::default();
    for (dir, indexed) in [(&partial, 0..100), (&full, 0..150)] {
        let rest = indexed.end..150;
        let mut dataset = write(dir, rows(indexed), false).await;
        dataset
            .create_index(&["body"], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
        if !rest.is_empty() {
            write(dir, rows(rest), false).await;
        }
    }
    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&partial, plugin.clone()).await;
    let reference = Dataset::open(&full).await.unwrap();
    for terms in ["banana", "apple cherry", "filler date"] {
        for limit in [None, Some(7)] {
            let expected = match_all(&reference, terms, None, None).await;
            let actual = match_all(&dataset, terms, None, limit).await;
            assert!(plugin.take_searches() > 0);
            let count = limit.map_or(expected.len(), |limit| limit as usize);
            assert_eq!(actual.len(), count);
            // Many rows tie, so only the scores at the cutoff are fixed.
            for ((id, score), (_, best)) in actual.iter().zip(&expected) {
                assert!((score - best).abs() < 1e-5, "{terms}: {score} != {best}");
                let (_, own) = expected.iter().find(|(other, _)| other == id).unwrap();
                assert!((score - own).abs() < 1e-5, "{terms}: row {id}");
            }
        }
    }
}

#[rstest]
#[tokio::test]
async fn fts_search(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write(&dir, rows(0..100), stable_row_ids).await;
    let params = InvertedIndexParams::default();
    dataset
        .create_index(&["body"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    delete_and_update(dataset).await;
    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    for terms in QUERIES {
        for filter in [None, Some("id > 40"), Some("key < 30")] {
            let expected = match_all(&built_in, terms, filter, None).await;
            assert!(!expected.is_empty(), "{terms} {filter:?} matches nothing");
            assert_eq!(plugin.take_searches(), 0);
            let actual = match_all(&dataset, terms, filter, None).await;
            assert!(plugin.take_searches() > 0);
            let ids = |hits: &[(i64, f32)]| {
                let mut ids: Vec<_> = hits.iter().map(|(id, _)| *id).collect();
                ids.sort_unstable();
                ids
            };
            assert_eq!(ids(&actual), ids(&expected), "{terms} {filter:?}");
        }
    }
}

fn term(terms: &str) -> MatchQuery {
    MatchQuery::new(terms.to_string()).with_column(Some("body".to_string()))
}

fn phrase() -> FtsQuery {
    PhraseQuery::new("banana filler".to_string())
        .with_column(Some("body".to_string()))
        .into()
}

fn on(column: &str, terms: &str) -> MatchQuery {
    MatchQuery::new(terms.to_string()).with_column(Some(column.to_string()))
}

fn all_of<const N: usize>(clauses: [(Occur, FtsQuery); N]) -> FtsQuery {
    BooleanQuery::new(clauses).into()
}

fn best_of() -> FtsQuery {
    MultiMatchQuery {
        match_queries: vec![
            term("moved banana"),
            on("text", "moved k37").with_boost(2.0),
        ],
    }
    .into()
}

fn boolean() -> FtsQuery {
    all_of([
        (Occur::Must, term("banana").into()),
        (Occur::MustNot, term("apple").into()),
    ])
}

/// Text searches made of several matches run as one search for each segment,
/// or as one for all of them if they span columns.
///
/// Every row is indexed. Rows have moved from the first segment of each index
/// to the second, and the first still has entries for them.
#[rstest]
#[case::must_and_must_not(boolean(), 2)]
#[case::should(all_of([
    (Occur::Should, term("banana").into()),
    (Occur::Should, term("moved").with_boost(2.5).into()),
]), 2)]
#[case::must_and_should(all_of([
    (Occur::Must, term("banana filler").with_operator(Operator::And).into()),
    (Occur::Should, term("cherry").into()),
]), 2)]
#[case::should_and_must_not(all_of([
    (Occur::Should, term("banana").into()),
    (Occur::Should, term("cherry").into()),
    (Occur::MustNot, term("filler").into()),
]), 2)]
#[case::nested_should(all_of([
    (Occur::Must, all_of([
        (Occur::Should, term("banana").into()),
        (Occur::Should, term("cherry").into()),
    ])),
    (Occur::Must, term("filler").into()),
]), 2)]
#[case::boosting(
    BoostQuery::new(term("banana").into(), term("filler").into(), Some(0.3)).into(), 2
)]
#[case::columns_must(all_of([
    (Occur::Must, term("banana").into()),
    (Occur::Must, on("text", "moved k37 k14").into()),
]), 1)]
#[case::columns_must_not(all_of([
    (Occur::Must, term("banana").into()),
    (Occur::MustNot, on("text", "moved k37").into()),
]), 1)]
#[case::columns_should(all_of([
    (Occur::Should, term("banana").into()),
    (Occur::Should, on("text", "moved k37").into()),
]), 1)]
// On its own, Lance searches each column for this and keeps the better score.
#[case::columns_best_of(best_of(), 4)]
#[case::columns_nested_best_of(all_of([
    (Occur::Must, best_of()),
    (Occur::Should, term("cherry").into()),
]), 1)]
#[case::columns_boosting(
    BoostQuery::new(term("banana").into(), on("text", "moved").into(), Some(0.3)).into(), 1
)]
#[tokio::test]
async fn fts_compound_search(
    #[case] query: FtsQuery,
    #[case] searches: usize,
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = write(&dir, rows(0..150), stable_row_ids).await;
    let params = InvertedIndexParams::default();
    for column in ["body", "text"] {
        dataset
            .create_index(&[column], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
    }
    delete_and_update(dataset).await;
    let mut dataset = Dataset::open(&dir).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    let query = FullTextSearchQuery::new_query(query);
    for filter in [None, Some("id > 40")] {
        let all = full_text(&built_in, query.clone(), filter, Some(1000)).await;
        assert!(all.len() > 3, "{filter:?} leaves {} rows", all.len());
        assert_eq!(plugin.take_searches(), 0);
        let actual = full_text(&dataset, query.clone(), filter, Some(1000)).await;
        assert_eq!(plugin.take_searches(), searches);
        assert_hits(&actual, &all, &format!("{filter:?}"));

        // Rows tie, so only the scores of the best are fixed.
        let best = full_text(&dataset, query.clone(), filter, Some(3)).await;
        assert_eq!(plugin.take_searches(), searches);
        assert_eq!(best.len(), 3);
        for ((id, score), (_, expected)) in best.iter().zip(&all) {
            assert!((score - expected).abs() < 1e-5, "{score} != {expected}");
            assert!(all.contains(&(*id, *score)), "row {id}");
        }
    }
}

/// The first segment of `body` still has the old text of these rows.
#[rstest]
#[case::one_match(term("banana").into(), 2)]
#[case::one_column(boolean(), 2)]
#[case::columns(all_of([
    (Occur::Must, term("banana").into()),
    (Occur::Should, on("text", "k14 k37").into()),
]), 1)]
#[tokio::test]
async fn fts_ignores_replaced_text(
    #[case] query: FtsQuery,
    #[case] searches: usize,
    #[values(false, true)] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = write(&dir, rows(0..150), stable_row_ids).await;
    let params = InvertedIndexParams::default();
    for column in ["body", "text"] {
        dataset
            .create_index(&[column], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
    }
    let ids = rows(0..50).column_by_name("id").unwrap().clone();
    let text = StringArray::from_iter_values((0..50).map(|id| match id {
        7 => "banana returns",
        _ => "replaced",
    }));
    let columns = RecordBatch::try_from_iter([("id", ids), ("body", Arc::new(text) as _)]);
    rewrite_and_append(&dir, columns.unwrap()).await;

    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let query = FullTextSearchQuery::new_query(query);
    let hits = full_text(&dataset, query, None, Some(1000)).await;
    assert_eq!(plugin.take_searches(), searches);
    let mut replaced = hits.iter().map(|hit| hit.0).filter(|id| *id < 50);
    assert_eq!(replaced.next(), Some(7));
    assert_eq!(replaced.next(), None);
    assert!(hits.len() > 10);
}

/// Rows 0 to 100 are indexed, and with `appended` another 50 are not.
async fn with_positions(dir: &str, appended: bool) {
    let mut dataset = write(dir, rows(0..100), false).await;
    let params = InvertedIndexParams::default().with_position(true);
    dataset
        .create_index(&["body"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    if appended {
        write(dir, rows(100..150), false).await;
    }
}

/// The language has no phrases or expanded terms yet. Lance's own reader still
/// answers those, in the same session.
#[rstest]
#[case::phrase(phrase(), false)]
#[case::phrase_partly_indexed(phrase(), true)]
#[case::fuzzy(term("bananna").with_fuzziness(Some(1)).into(), false)]
#[case::fuzzy_partly_indexed(term("bananna").with_fuzziness(Some(1)).into(), true)]
#[case::phrase_in_boolean(all_of([
    (Occur::Must, phrase()),
    (Occur::Should, term("cherry").into()),
]), false)]
#[tokio::test]
async fn fts_declined_shapes_fall_back(#[case] query: FtsQuery, #[case] appended: bool) {
    let dir = TempStrDir::default();
    with_positions(&dir, appended).await;
    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    let query = FullTextSearchQuery::new_query(query);
    let mut expected = full_text(&built_in, query.clone(), None, None).await;
    assert!(!expected.is_empty());
    let mut actual = full_text(&dataset, query, None, None).await;
    // Ties come back in any order.
    for hits in [&mut actual, &mut expected] {
        hits.sort_by_key(|(id, _)| *id);
    }
    assert_eq!(actual, expected);
    assert_eq!(plugin.take_searches(), 0);
}

/// Over a partly indexed table Lance splits a boolean query into plain matches,
/// which the plugin does answer.
#[tokio::test]
async fn fts_boolean_over_partly_indexed_table() {
    let dir = TempStrDir::default();
    with_positions(&dir, true).await;
    let plugin = Counted::new(FtsPlugin::default());
    let dataset = open_with(&dir, plugin.clone()).await;
    let built_in = Dataset::open(&dir).await.unwrap();
    let query = FullTextSearchQuery::new_query(boolean());
    let expected = full_text(&built_in, query.clone(), None, None).await;
    let actual = full_text(&dataset, query, None, None).await;
    assert!(plugin.take_searches() > 0);
    let score = |hits: &[(i64, f32)], id| hits.iter().find(|hit| hit.0 == id).unwrap().1;
    for (id, _) in &expected {
        score(&actual, *id);
    }
    assert_eq!(actual.len(), expected.len());
    // Rows 1 and 109 hold the same text, and only the first is indexed.
    assert_eq!(score(&actual, 1), score(&actual, 109));
}
