// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod reconstruction;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::vec;

use super::dataset_index::nested_fts_batch;

use crate::Dataset;

use crate::dataset::write::{WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::utils::test::copy_test_data_to_tmp;
use arrow::array::{AsArray, GenericListBuilder, GenericStringBuilder};
use arrow::datatypes::UInt64Type;
use arrow_array::RecordBatch;
use arrow_array::record_batch;
use arrow_array::{Array, GenericStringArray, ListArray, StructArray};
use arrow_array::{
    ArrayRef, Int32Array, RecordBatchIterator, StringArray,
    types::{Float32Type, Int32Type, Int64Type},
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::{
    InvertedListFormatVersion, Language,
    query::{MatchQuery, Operator},
    tokenizer::InvertedIndexParams,
};
use lance_index::{IndexType, scalar::ScalarIndexParams};
use lance_select::{RowAddrMask, RowAddrTreeMap};

use lance_index::scalar::inverted::builder::BLOCK_SIZE;
use lance_index::scalar::inverted::oracle::{brute_force_bm25f, brute_force_ids};
use lance_index::scalar::inverted::query::{
    BooleanQuery, CombinedFieldsQuery, FtsQuery, MultiMatchQuery, Occur,
};
use rstest::rstest;

/// Whitespace-tokenizing index params, so `brute_force_bm25f` can mirror them.
fn combined_fields_test_params() -> InvertedIndexParams {
    InvertedIndexParams::new("simple".to_string(), Language::English)
        .lower_case(true)
        .stem(false)
        .remove_stop_words(false)
        .ascii_folding(false)
        .max_token_length(None)
}

/// The standard `id`/`title`/`body` batch these tests score over.
fn combined_fields_batch(ids: Vec<i32>, titles: Vec<&str>, bodies: Vec<&str>) -> RecordBatch {
    record_batch!(
        ("id", Int32, ids),
        ("title", Utf8, titles),
        ("body", Utf8, bodies)
    )
    .unwrap()
}

/// Write one batch to `uri`, creating the dataset or appending to it.
///
/// `write_params` of `None` takes the write defaults: one fragment, row addresses
/// rather than stable row ids. Pass a [`WriteParams`] to pick a fragment layout
/// (`max_rows_per_file`), append instead of create (`mode`), or switch row-id
/// scheme (`enable_stable_row_ids`).
async fn write_fts_dataset(
    uri: &str,
    batch: RecordBatch,
    write_params: Option<WriteParams>,
) -> Dataset {
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        uri,
        write_params,
    )
    .await
    .unwrap()
}

/// Append one batch to an existing dataset. The appended fragments carry no
/// index, which is what routes their rows to the flat scan.
///
/// `max_rows_per_file` of `None` takes the write default, i.e. one fragment for
/// the whole batch; `Some(n)` spreads it over several.
async fn append_fts_dataset(
    uri: &str,
    batch: RecordBatch,
    max_rows_per_file: Option<usize>,
) -> Dataset {
    let mut params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    if let Some(max_rows_per_file) = max_rows_per_file {
        params.max_rows_per_file = max_rows_per_file;
    }
    write_fts_dataset(uri, batch, Some(params)).await
}

/// Build one inverted index per column in `columns`, at the dataset's current
/// version. Call sites list the columns explicitly because which ones carry an
/// index, and at which version, is what the coverage-skew tests vary.
async fn create_inverted_indices(
    dataset: &mut Dataset,
    columns: &[&str],
    params: &InvertedIndexParams,
) {
    for &column in columns {
        dataset
            .create_index(&[column], IndexType::Inverted, None, params, true)
            .await
            .unwrap();
    }
}

/// Write `titles`/`bodies` as the standard `id`/`title`/`body` batch, ids running
/// `0..titles.len()`, and index both text columns with [`combined_fields_test_params`].
/// `max_rows_per_file` picks the fragment layout, `None` taking the default of one.
///
/// The returned [`TempStrDir`] owns the dataset directory, so the caller has to keep it
/// bound while it reads the dataset; it is also what [`append_fts_dataset`] appends to.
async fn indexed_two_column_dataset(
    titles: &[&str],
    bodies: &[&str],
    max_rows_per_file: Option<usize>,
) -> (TempStrDir, Dataset) {
    let ids = (0..titles.len() as i32).collect();
    let batch = combined_fields_batch(ids, titles.to_vec(), bodies.to_vec());
    let write_params = max_rows_per_file.map(|max_rows_per_file| WriteParams {
        max_rows_per_file,
        ..Default::default()
    });
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, write_params).await;
    let params = combined_fields_test_params();
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;
    (test_uri, dataset)
}

fn combined_query(terms: &str, operator: Operator) -> FtsQuery {
    combined_query_with_boosts(terms, operator, None)
}

/// `boosts` of `None` leaves every weight at the default `1.0`. Explicit weights
/// exercise the `w_f` factors in `tf'`/`dl'`, which are invisible at 1.0: an
/// implementation that dropped `weight` still scores correctly with unit weights.
fn combined_query_with_boosts(
    terms: &str,
    operator: Operator,
    boosts: Option<Vec<f32>>,
) -> FtsQuery {
    combined_query_over(&["title", "body"], terms, operator, boosts)
}

/// Like [`combined_query_with_boosts`] but over an explicit column list, for the
/// datasets that are not the two-column `title`/`body` shape.
fn combined_query_over(
    columns: &[&str],
    terms: &str,
    operator: Operator,
    boosts: Option<Vec<f32>>,
) -> FtsQuery {
    let query = CombinedFieldsQuery::try_new(
        terms.to_string(),
        columns.iter().map(|c| c.to_string()).collect(),
    )
    .unwrap();
    let query = match boosts {
        Some(boosts) => query.try_with_boosts(boosts).unwrap(),
        None => query,
    };
    FtsQuery::CombinedFields(query.with_operator(operator))
}

/// Run an unlimited full-text query and return the matched `id`s in result order.
async fn fts_result_ids(dataset: &Dataset, query: FtsQuery) -> Vec<i32> {
    fts_result_id_scores(dataset, query, None)
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

/// Run a full-text query and return `(id, score)` pairs in result order.
///
/// `limit` is the query's top-k: `Some(k)` arms the pruning path, `None` takes the
/// exact scan over every match.
async fn fts_result_id_scores(
    dataset: &Dataset,
    query: FtsQuery,
    limit: Option<i64>,
) -> Vec<(i32, f32)> {
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query).limit(limit))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let scores = batch["_score"].as_primitive::<Float32Type>();
    (0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i)))
        .collect()
}

#[tokio::test]
async fn boolean_boost_scales_combined_fields_score() {
    let (uri, _) = indexed_two_column_dataset(&["mysql"], &["innodb"], None).await;
    let dataset = append_fts_dataset(
        &uri,
        combined_fields_batch(vec![1], vec!["innodb"], vec!["mysql"]),
        None,
    )
    .await;
    let clause = |term, boost: f32| -> FtsQuery {
        serde_json::from_value(serde_json::json!({"combined_fields": {
            "query": term, "columns": ["title", "body"], "boost": [2.0, 1.0],
            "query_boost": boost,
        }}))
        .unwrap()
    };
    let scores = |pairs: Vec<(i32, f32)>| pairs.into_iter().collect::<HashMap<_, _>>();
    let topic = scores(fts_result_id_scores(&dataset, clause("mysql", 1.0), None).await);
    let keywords = scores(fts_result_id_scores(&dataset, clause("innodb", 1.0), None).await);
    assert_eq!(topic.len(), 2);
    for boost in [3.0, 0.5, 0.0] {
        let leaf = clause("mysql", boost);
        let boosted = scores(fts_result_id_scores(&dataset, leaf.clone(), None).await);
        let query = BooleanQuery::new([
            (Occur::Should, leaf),
            (Occur::Should, clause("innodb", 1.0)),
        ]);
        let combined = scores(fts_result_id_scores(&dataset, query.into(), None).await);
        for id in [0, 1] {
            assert!(topic[&id] > 0.0 && keywords[&id] > 0.0);
            assert_eq!(boosted[&id], boost * topic[&id]);
            assert_eq!(combined[&id], boost * topic[&id] + keywords[&id]);
        }
    }
}

#[tokio::test]
async fn combined_fields_zero_boost_breaks_top_k_ties_by_row_id() {
    let (_uri, dataset) =
        indexed_two_column_dataset(&["mysql filler", "mysql mysql"], &["filler", "mysql"], None)
            .await;
    let query =
        CombinedFieldsQuery::try_new("mysql".into(), vec!["title".into(), "body".into()]).unwrap();
    let unboosted = fts_result_id_scores(&dataset, query.clone().into(), Some(1)).await;
    assert_eq!(unboosted[0].0, 1);
    let zero = query.try_with_boost(0.0).unwrap();
    assert_eq!(
        fts_result_id_scores(&dataset, zero.into(), Some(1)).await,
        [(0, 0.0)]
    );
}

/// Page through `query` one row at a time, `pages` pages deep, and return the
/// ids each page yielded in page order.
async fn fts_single_row_pages(dataset: &Dataset, query: FtsQuery, pages: i64) -> Vec<i32> {
    let mut ids = Vec::new();
    for offset in 0..pages {
        let batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(Some(1), Some(offset))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        ids.extend(
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied(),
        );
    }
    ids
}

/// The pagination contract for a tied FTS result: every one-row page visits a
/// row the earlier pages did not, and the pages agree with the order the same
/// query returns unpaginated.
///
/// It deliberately does not pin a particular id sequence. Ties are ordered by
/// the identifier the index stores -- a physical row address -- which a rewrite
/// moves, so the sequence is not stable across compaction and Lance does not
/// promise that it is. What ties do need is same-version determinism and pages
/// that neither skip nor repeat, which is what this asserts. (Nothing stronger
/// is available anyway: a delete shifts `docCount`/`avgdl`/`docFreq` and so
/// moves the scores themselves.)
async fn assert_tied_pages_visit_each_row_once(
    dataset: &Dataset,
    query: FtsQuery,
    pages: i64,
    context: &str,
) {
    let paged = fts_single_row_pages(dataset, query.clone(), pages).await;
    let distinct = paged.iter().copied().collect::<HashSet<_>>();
    assert_eq!(
        distinct.len(),
        paged.len(),
        "{context}: one-row pages repeated a row: {paged:?}"
    );
    let unpaginated = fts_result_id_scores(dataset, query, Some(pages))
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect::<Vec<_>>();
    assert_eq!(
        paged, unpaginated,
        "{context}: paging disagrees with the unpaginated order of the same query"
    );
}

/// Assert an explicit zero candidate budget returns no rows and keeps the
/// projected schema of the same unbounded query. The positive outer limit makes
/// the inner budget the only reason the result is empty.
async fn assert_zero_candidate_is_empty(dataset: &Dataset, query: FtsQuery) {
    let mut positive = dataset.scan();
    positive
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    let expected_schema = positive.schema().await.unwrap();

    let mut zero = dataset.scan();
    zero.project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query).limit(Some(0)))
        .unwrap()
        .limit(Some(2), None)
        .unwrap();
    assert_eq!(zero.schema().await.unwrap(), expected_schema);
    let batch = zero.try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 0);
    assert_eq!(batch.schema(), expected_schema);
}

/// The scan's ids as a set. A set compare on its own would hide a duplicate
/// emission, so the count is pinned here.
fn unique_ids(ids: Vec<i32>) -> HashSet<i32> {
    let set: HashSet<i32> = ids.iter().copied().collect();
    assert_eq!(set.len(), ids.len(), "duplicate row ids emitted: {ids:?}");
    set
}

/// Assert a scan's `(id, score)` results are exactly the documents
/// [`brute_force_bm25f`] matched, with scores equal to within 1e-3.
///
/// `context` names the invariant the call site is pinning down and is appended to
/// every failure message, so a failure says which one broke.
fn assert_matches_brute_force(actual: &[(i32, f32)], expected: &[Option<f32>], context: &str) {
    let expected_ids = brute_force_ids(expected);
    let actual_ids: HashSet<i32> = actual.iter().map(|(id, _)| *id).collect();
    // A set compare would hide a duplicate emission, so pin the row count too.
    assert_eq!(
        actual.len(),
        expected_ids.len(),
        "duplicate row emitted ({context}): {actual:?}"
    );
    assert_eq!(actual_ids, expected_ids, "matched ids differ ({context})");
    for (id, score) in actual {
        let want = expected[*id as usize].expect("scan returned an unmatched doc");
        assert!(
            (score - want).abs() < 1e-3,
            "score mismatch for id {id} ({context}): scan={score}, brute force={want}"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_global_corpus(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] combined: bool,
    #[values(false, true)] index_body: bool,
    #[values("all", "prefilter", "indexed", "unindexed", "mixed", "empty")] scope: &str,
    #[values(None, Some(1))] limit: Option<i64>,
) {
    let titles = [
        "alpha",
        "beta",
        "alpha",
        "alpha alpha",
        "",
        "",
        "alpha",
        "alpha",
    ];
    let bodies = ["", "", "alpha", "", "beta", "", "alpha gamma", "alpha"];
    let batch = record_batch!(
        ("id", Int32, (0..8).collect::<Vec<_>>()),
        (
            "title",
            Utf8,
            [
                Some("alpha"),
                Some("beta"),
                Some("alpha"),
                Some("alpha alpha"),
                None,
                Some(""),
                Some("alpha"),
                Some("alpha")
            ]
        ),
        (
            "body",
            Utf8,
            [
                None,
                None,
                Some("alpha"),
                Some(""),
                Some("beta"),
                None,
                Some("alpha gamma"),
                Some("alpha")
            ]
        )
    )
    .unwrap();
    let uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(
        &uri,
        batch.slice(0, 2),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut dataset, &["title"], &combined_fields_test_params()).await;
    dataset = append_fts_dataset(&uri, batch.slice(2, 6), Some(3)).await;
    // Different per-column coverage must fold each residual row exactly once.
    if index_body {
        create_inverted_indices(&mut dataset, &["body"], &combined_fields_test_params()).await;
    }
    let query = if combined {
        combined_query_with_boosts("alpha beta", Operator::Or, Some(vec![1.0, 2.0]))
    } else {
        MatchQuery::new("alpha beta".to_owned())
            .with_column(Some("title".to_owned()))
            .with_fuzziness(Some(0))
            .into()
    };
    let columns = if combined {
        vec![(1.0, titles.to_vec()), (2.0, bodies.to_vec())]
    } else {
        vec![(1.0, titles.to_vec())]
    };
    let mut expected = brute_force_bm25f(&columns, "alpha beta", false);
    for (id, score) in expected.iter_mut().enumerate() {
        let selected = match scope {
            "empty" => false,
            "prefilter" | "indexed" => id < 2,
            "unindexed" => (2..5).contains(&id),
            "mixed" => id < 5,
            _ => true,
        };
        if !selected {
            *score = None;
        }
    }
    for optimized in [false, true] {
        if optimized {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()).limit(limit))
            .unwrap();
        if scope == "prefilter" || scope == "empty" {
            scanner
                .prefilter(true)
                .filter(if scope == "empty" { "id < 0" } else { "id < 2" })
                .unwrap();
        } else if scope != "all" {
            let fragments = dataset.get_fragments();
            let selected = match scope {
                "indexed" => vec![fragments[0].clone().into()],
                "unindexed" => vec![fragments[1].clone().into()],
                "mixed" => fragments[..2].iter().cloned().map(Into::into).collect(),
                _ => unreachable!(),
            };
            scanner.with_fragments(selected);
        }
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>();
        let scores = result["_score"].as_primitive::<Float32Type>();
        let actual: Vec<_> = ids
            .values()
            .iter()
            .copied()
            .zip(scores.values().iter().copied())
            .collect();
        let context = format!(
            "combined={combined}, index_body={index_body}, scope={scope}, optimized={optimized}"
        );
        if scope == "empty" {
            assert!(actual.is_empty(), "{context}: {actual:?}");
        } else if let Some(limit) = limit {
            assert_topk_matches_brute_force(&actual, &expected, limit as usize, &context);
        } else {
            assert_matches_brute_force(&actual, &expected, &context);
        }
    }
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_code_analyzer_corpus(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] prefilter: bool,
) {
    let uri = TempStrDir::default();
    let batch = combined_fields_batch(
        (0..6).collect(),
        vec![
            "getUser",
            "setUser name",
            "user",
            "user user",
            "loadUser cache",
            "other thing here",
        ],
        vec![""; 6],
    );
    let mut dataset = write_fts_dataset(
        &uri,
        batch.slice(0, 3),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await;
    let params = InvertedIndexParams::default()
        .analyzer("code")
        .unwrap()
        .split_identifiers(true);
    create_inverted_indices(&mut dataset, &["title"], &params).await;
    dataset = append_fts_dataset(&uri, batch.slice(3, 3), None).await;
    let mut before: Option<Vec<(i32, f32)>> = None;
    for optimized in [false, true] {
        if optimized {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(
                MatchQuery::new("user".to_owned())
                    .with_column(Some("title".to_owned()))
                    .into(),
            ))
            .unwrap();
        if prefilter {
            scanner.prefilter(true).filter("id % 2 = 1").unwrap();
        }
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>();
        let scores = result["_score"].as_primitive::<Float32Type>();
        let mut actual: Vec<_> = ids
            .values()
            .iter()
            .copied()
            .zip(scores.values().iter().copied())
            .collect();
        actual.sort_by_key(|(id, _)| *id);
        assert!(!actual.is_empty());
        if let Some(before) = &before {
            assert_eq!(actual.len(), before.len());
            for ((id, score), (old_id, old_score)) in actual.iter().zip(before) {
                assert_eq!(id, old_id, "optimization changed matches");
                assert!(
                    (score - old_score).abs() < 1e-5,
                    "optimization changed id={id} score: {old_score} -> {score}"
                );
            }
        } else {
            before = Some(actual);
        }
    }
}

/// Assert `actual` is a valid exact top-`k` of `expected`: the right hit count, the exact
/// ranking's scores, each returned doc carrying its own score, no duplicate or
/// below-cutoff id. Identity is membership rather than an exact id set because ties at
/// the k-th score make the winning set ambiguous.
fn assert_topk_matches_brute_force(
    actual: &[(i32, f32)],
    expected: &[Option<f32>],
    k: usize,
    context: &str,
) {
    let mut expected_ranked: Vec<f32> = expected.iter().filter_map(|score| *score).collect();
    expected_ranked.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    // Not an early return: an all-empty comparison satisfies everything below.
    assert!(
        !expected_ranked.is_empty(),
        "the oracle matched nothing, so there is nothing to compare ({context})"
    );

    assert_eq!(
        actual.len(),
        expected_ranked.len().min(k),
        "hit count mismatch for k={k} ({context})"
    );

    let mut actual_scores: Vec<f32> = actual.iter().map(|(_, score)| *score).collect();
    actual_scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    for (got, want) in actual_scores.iter().zip(&expected_ranked) {
        assert!(
            (got - want).abs() < 1e-3,
            "top-{k} score mismatch ({context}): pruned={actual_scores:?} exact={expected_ranked:?}"
        );
    }

    // Per id: sorted scores alone accept ids and scores paired up wrongly.
    for (id, score) in actual {
        let want = expected[*id as usize].expect("scan returned an unmatched doc");
        assert!(
            (score - want).abs() < 1e-3,
            "score mismatch for id {id} at k={k} ({context}): scan={score}, brute force={want}"
        );
    }

    let returned_ids = unique_ids(actual.iter().map(|(id, _)| *id).collect());
    let cutoff = expected_ranked[actual.len() - 1];
    for id in &returned_ids {
        let want = expected[*id as usize].expect("scan returned an unmatched doc");
        assert!(
            want >= cutoff - 1e-3,
            "id {id} scores {want}, below the top-{k} cutoff {cutoff} ({context})"
        );
    }
}

#[tokio::test]
async fn test_fts_combined_fields_cross_field_and() {
    // combined_fields (BM25F) treats the target columns as one virtual field, so an
    // AND query matches when each term appears in at least one field. best_fields
    // (MultiMatch) evaluates AND per field, so it only matches a single field that
    // contains every term.
    let params = InvertedIndexParams::default();
    // row 0: the two terms are split across the fields;
    // row 1: both terms live in a single field;
    // row 2: only one of the two terms appears anywhere.
    let batch = combined_fields_batch(
        vec![0, 1, 2],
        vec!["john", "john smith", "john"],
        vec!["smith", "foo", "alice"],
    );
    let test_uri = TempStrDir::default();
    // Spread the rows across fragments so the merged scan exercises multi-fragment
    // row-id resolution.
    let mut dataset = write_fts_dataset(
        &test_uri,
        batch,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;

    let columns = vec!["title".to_string(), "body".to_string()];
    let combined = |op| combined_query("john smith", op);
    let multi = |op| {
        FtsQuery::MultiMatch(
            MultiMatchQuery::try_new("john smith".to_string(), columns.clone())
                .unwrap()
                .with_operator(op),
        )
    };

    // AND over the virtual field: row 0 (john|title + smith|body) and row 1
    // (both terms in title) match; row 2 (no "smith" anywhere) does not.
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, combined(Operator::And)).await),
        HashSet::from([0, 1])
    );
    // best_fields AND matches only row 1, where a single field holds both terms.
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, multi(Operator::And)).await),
        HashSet::from([1])
    );

    // OR matches any doc containing either term: every row has "john".
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, combined(Operator::Or)).await),
        HashSet::from([0, 1, 2])
    );
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, multi(Operator::Or)).await),
        HashSet::from([0, 1, 2])
    );
}

#[tokio::test]
async fn test_fts_combined_fields_boost_ranking() {
    // Per-column boosts move a document up the ranking in the BM25F direction:
    // boosting the field a term lives in counts that term more. Stemming and
    // stop words are disabled so the filler tokens contribute to document length
    // ("other" is an English stop word).
    let params = InvertedIndexParams::new("simple".to_string(), Language::English)
        .stem(false)
        .remove_stop_words(false);
    // id 0 has the term only in `title`; id 1 has it only in the shorter `body`.
    let batch = combined_fields_batch(
        vec![0, 1],
        vec!["lance", "other"],
        vec!["other other other", "lance"],
    );
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;

    let combined =
        |boosts: Vec<f32>| combined_query_with_boosts("lance", Operator::Or, Some(boosts));
    // Compare by score rather than result row-order (FTS batch order is not a
    // guaranteed ranking; only the scores are).
    let scores = |ids: Vec<(i32, f32)>| ids.into_iter().collect::<HashMap<i32, f32>>();

    // Equal weights: the shorter document (id 1, term in the 1-token body) wins.
    let equal = scores(fts_result_id_scores(&dataset, combined(vec![1.0, 1.0]), None).await);
    assert!(
        equal[&1] > equal[&0],
        "equal weights: {equal:?} should rank id 1 above id 0"
    );
    // Boosting `title` 3x lifts id 0 (term in title) above id 1.
    let boosted = scores(fts_result_id_scores(&dataset, combined(vec![3.0, 1.0]), None).await);
    assert!(
        boosted[&0] > boosted[&1],
        "title-boosted: {boosted:?} should rank id 0 above id 1"
    );
}

#[tokio::test]
async fn test_fts_combined_fields_nulls() {
    // NULL edge cases: a doc null in one field is still scored via the other; a
    // doc null in every field never matches; an entirely-null column is a no-op.
    let params = InvertedIndexParams::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("title", Utf8, [Some("lance"), None, None, Some("lance")]),
        ("body", Utf8, [None, Some("lance"), None, Some("lance")]),
        ("empty", Utf8, [None::<&str>, None, None, None])
    )
    .unwrap();
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
    create_inverted_indices(&mut dataset, &["title", "body", "empty"], &params).await;

    // Null in one field (0, 1) is scored via the other; null in both (2) never
    // matches; present in both (3) matches once.
    let query = combined_query("lance", Operator::Or);
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, query).await),
        HashSet::from([0, 1, 3])
    );

    // An entirely-null column contributes nothing (docCount' uses the max), so
    // combining it with `title` matches exactly the `title` hits.
    let with_empty = combined_query_over(&["title", "empty"], "lance", Operator::Or, None);
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, with_empty).await),
        HashSet::from([0, 3])
    );
}

#[tokio::test]
async fn test_fts_combined_fields_matches_brute_force_bm25f() {
    // Validate the combined-fields scan against an independent brute-force BM25F
    // reference (the primary correctness oracle). Stemming and stop words are
    // disabled so the reference can tokenize by whitespace.
    let titles = vec!["aa bb", "aa", "cc dd", "aa aa bb", "cc"];
    let bodies = vec!["cc", "bb cc dd", "aa", "dd", "aa bb"];
    let (_test_uri, dataset) = indexed_two_column_dataset(&titles, &bodies, None).await;

    let weights = [2.0f32, 1.0f32];
    let query = combined_query_with_boosts("aa bb", Operator::Or, Some(weights.to_vec()));

    let expected = brute_force_bm25f(
        &[(weights[0], titles.clone()), (weights[1], bodies.clone())],
        "aa bb",
        false,
    );
    let actual = fts_result_id_scores(&dataset, query, None).await;
    assert_matches_brute_force(&actual, &expected, "the fully-indexed two-column scan");
}

/// `combined_fields` against a real released-format index read from disk rather
/// than a synthetic fixture, so the row-granularity statistics path
/// ([`lance_index::scalar::inverted::index::InvertedIndex::bm25_row_stats_for_terms`])
/// is exercised on actual V1 and V2 files.
///
/// The checked-in fixtures index a plain `Utf8` column, so every row owns exactly
/// one document and they cannot reproduce the list-element multiplicity the
/// row-granularity path exists for (that lives in `combined/search.rs`'s unit tests).
/// What they do pin is that a released-format index scores against the
/// brute-force BM25F reference.
#[rstest]
#[case::v1("v3.0.1/fts_v1", 1)]
#[case::v2("v4.0.1/fts_v2", 2)]
#[tokio::test]
async fn test_fts_combined_fields_on_released_format_fixture(
    #[case] fixture_path: &str,
    #[case] expected_version: i32,
) {
    let test_dir = copy_test_data_to_tmp(fixture_path).unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].index_version, expected_version);

    // `test_data/{v3.0.1,v4.0.1}/datagen.py` writes 300 rows of
    // "lance database compatibility shared" for id % 3 == 0 and
    // "database lance compatibility shared" otherwise.
    const NUM_ROWS: usize = 300;
    let texts: Vec<&str> = (0..NUM_ROWS)
        .map(|id| {
            if id % 3 == 0 {
                "lance database compatibility shared"
            } else {
                "database lance compatibility shared"
            }
        })
        .collect();
    let expected = brute_force_bm25f(&[(1.0, texts)], "lance compatibility", false);

    let query = combined_query_over(&["text"], "lance compatibility", Operator::Or, None);
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int64Type>();
    let scores = batch
        .column_by_name("_score")
        .unwrap()
        .as_primitive::<Float32Type>();
    assert_eq!(batch.num_rows(), NUM_ROWS);
    for i in 0..batch.num_rows() {
        let id = ids.value(i) as usize;
        let want = expected[id].expect("every fixture row carries both query terms");
        assert!(
            (scores.value(i) - want).abs() < 1e-3,
            "score mismatch for id {id}: scan={}, brute force={want}",
            scores.value(i),
        );
    }
}

/// Drive the top-k path end-to-end through the scanner and confirm the pruned
/// top-k equals the exact brute-force BM25F top-k for OR and AND across every k.
///
/// Only a limited query arms MAXSCORE pruning; an unlimited one takes the exact
/// scan. The corpus is skewed, mixing a rare high-idf term ("zeta") with a common
/// low-idf term ("beta"), so MAXSCORE makes "beta" non-essential. The OR query
/// additionally carries an absent term ("missingterm", idf' == 0) to check the
/// clamped-ceiling handling.
///
/// `max_rows_per_file` picks the partition layout, so the multi-partition case also
/// exercises the cursors' cross-partition row-id merge.
#[rstest]
#[case::single_partition(None)]
#[case::multi_partition(Some(7))]
#[tokio::test]
async fn test_fts_combined_fields_topk_matches_brute_force(
    #[case] max_rows_per_file: Option<usize>,
) {
    let n = 40usize;
    let titles: Vec<String> = (0..n)
        .map(|i| {
            if i % 9 == 0 {
                "zeta gamma".to_string()
            } else {
                "gamma".to_string()
            }
        })
        .collect();
    let bodies: Vec<String> = (0..n)
        .map(|i| {
            // "beta" fills every body with a growing count (common, low idf);
            // one body also carries the rare "zeta" so a doc can hold it in
            // either field.
            let beta = vec!["beta"; 1 + i % 3].join(" ");
            if i == 3 { format!("{beta} zeta") } else { beta }
        })
        .collect();

    let title_refs: Vec<&str> = titles.iter().map(|s| s.as_str()).collect();
    let body_refs: Vec<&str> = bodies.iter().map(|s| s.as_str()).collect();
    let (_test_uri, dataset) =
        indexed_two_column_dataset(&title_refs, &body_refs, max_rows_per_file).await;

    let weights = [2.0f32, 1.0f32];

    for operator in [Operator::Or, Operator::And] {
        let require_all = operator == Operator::And;
        // The absent term is only valid for OR (AND with an absent term matches
        // nothing); keep it out of the AND case.
        let query_str = if require_all {
            "zeta beta"
        } else {
            "zeta beta missingterm"
        };
        let expected = brute_force_bm25f(
            &[
                (weights[0], title_refs.clone()),
                (weights[1], body_refs.clone()),
            ],
            query_str,
            require_all,
        );
        for k in [1usize, 2, 3, 5, 10, 50] {
            let query = combined_query_with_boosts(query_str, operator, Some(weights.to_vec()));
            let actual = fts_result_id_scores(&dataset, query, Some(k as i64)).await;
            assert_topk_matches_brute_force(&actual, &expected, k, &format!("op={operator:?}"));
        }
    }
}

/// Top-k recall where a term's postings span several [`BLOCK_SIZE`] blocks, so the
/// cursors decode and merge across block boundaries. `beta` sits under `docCount'`
/// (at equality its ceiling is 0 and pruning is trivial) with fewer `zeta`
/// documents than `beta` has blocks.
///
/// `alpha` has no such margin and covers the same paths with pruning that cannot
/// fire. `max_rows_per_file` varies fragments, not partitions.
#[rstest]
#[case::single_fragment(None)]
#[case::multi_fragment(Some(BLOCK_SIZE))]
#[tokio::test]
async fn test_fts_combined_fields_topk_matches_brute_force_across_blocks(
    #[case] max_rows_per_file: Option<usize>,
) {
    const CORPUS_BLOCKS: usize = 16;
    let num_docs = CORPUS_BLOCKS * BLOCK_SIZE;

    // Also derive the expected match counts, so corpus and expectations cannot drift.
    // Three `zeta` probes leave most of `beta`'s ten blocks untouched, and the first is
    // early so the threshold rises before much is decoded.
    let has_zeta = |doc: usize| [3, 703, 1403].contains(&doc);
    let has_beta = |doc: usize| doc % 5 >= 2;
    let has_alpha = |doc: usize| doc.is_multiple_of(7);
    // A subset, so its cursor merges two sources and no match count changes.
    let has_beta_in_title = |doc: usize| doc % 5 == 3;
    let count = |carries: &dyn Fn(usize) -> bool| (0..num_docs).filter(|&d| carries(d)).count();

    // `gamma` and `delta` are filler: no query uses them, they just vary `dl'`.
    let titles: Vec<String> = (0..num_docs)
        .map(|doc| {
            let mut title = if has_zeta(doc) {
                "zeta gamma".to_string()
            } else {
                "gamma".to_string()
            };
            if has_beta_in_title(doc) {
                title.push_str(" beta");
            }
            title
        })
        .collect();
    let bodies: Vec<String> = (0..num_docs)
        .map(|doc| {
            let mut body = if has_beta(doc) {
                vec!["beta"; 1 + doc % 3].join(" ")
            } else {
                "delta".to_string()
            };
            if has_alpha(doc) {
                body.push_str(" alpha");
            }
            body
        })
        .collect();

    // `beta` multi-block with a real ceiling, and rarer terms above it by ceiling.
    let beta_docs = count(&has_beta);
    let zeta_docs = count(&has_zeta);
    let alpha_docs = count(&has_alpha);
    assert!(
        beta_docs > 4 * BLOCK_SIZE && beta_docs < num_docs,
        "beta must span several blocks without covering the corpus, got {beta_docs} of {num_docs}"
    );
    assert!(
        zeta_docs < beta_docs / BLOCK_SIZE,
        "zeta ({zeta_docs} docs) must stay under beta's block count ({})",
        beta_docs / BLOCK_SIZE
    );
    assert!(
        2 * alpha_docs < beta_docs && 2 * zeta_docs < beta_docs,
        "the rare terms must stay well below beta ({beta_docs}): zeta={zeta_docs} alpha={alpha_docs}"
    );
    let beta_title_docs = count(&has_beta_in_title);
    assert!(
        beta_title_docs > 0 && count(&|doc| has_beta_in_title(doc) && !has_beta(doc)) == 0,
        "beta needs a second source in `title`, drawn from its own documents, got {beta_title_docs}"
    );

    let title_refs: Vec<&str> = titles.iter().map(|title| title.as_str()).collect();
    let body_refs: Vec<&str> = bodies.iter().map(|body| body.as_str()).collect();
    let (_test_uri, dataset) =
        indexed_two_column_dataset(&title_refs, &body_refs, max_rows_per_file).await;

    let weights = vec![2.0f32, 1.0f32];

    for (terms, operator, want_matches) in [
        (
            "zeta beta",
            Operator::Or,
            count(&|doc| has_zeta(doc) || has_beta(doc)),
        ),
        (
            "alpha beta",
            Operator::Or,
            count(&|doc| has_alpha(doc) || has_beta(doc)),
        ),
        (
            "zeta beta",
            Operator::And,
            count(&|doc| has_zeta(doc) && has_beta(doc)),
        ),
    ] {
        let expected = brute_force_bm25f(
            &[
                (weights[0], title_refs.clone()),
                (weights[1], body_refs.clone()),
            ],
            terms,
            operator == Operator::And,
        );
        // The oracle has to agree with the predicates the corpus was built from.
        assert_eq!(
            brute_force_ids(&expected).len(),
            want_matches,
            "corpus no longer matches as intended for {terms:?} {operator:?}"
        );
        assert!(want_matches > 0, "no matches for {terms:?} {operator:?}");
        // Below, at, and above the match count, to cover the exhausted-cursor path.
        for k in [1usize, 10, 100, num_docs] {
            let query = combined_query_with_boosts(terms, operator, Some(weights.clone()));
            let actual = fts_result_id_scores(&dataset, query, Some(k as i64)).await;
            assert_topk_matches_brute_force(
                &actual,
                &expected,
                k,
                &format!("terms={terms:?} op={operator:?}"),
            );
        }
    }
}

#[tokio::test]
async fn test_fts_combined_fields_tokenizer_validation() {
    // combined_fields accepts columns that differ only in storage-only params
    // (e.g. with_position) but rejects columns configured with different
    // tokenizers.
    let with_pos = InvertedIndexParams::new("simple".to_string(), Language::English)
        .with_position(true)
        .stem(false)
        .remove_stop_words(false);
    let without_pos = InvertedIndexParams::new("simple".to_string(), Language::English)
        .with_position(false)
        .stem(false)
        .remove_stop_words(false);
    let whitespace = InvertedIndexParams::new("whitespace".to_string(), Language::English)
        .stem(false)
        .remove_stop_words(false);

    let batch = record_batch!(
        ("id", Int32, [0, 1]),
        ("title", Utf8, ["aa", "bb"]),
        ("body", Utf8, ["bb", "aa"]),
        ("alt", Utf8, ["aa", "aa"])
    )
    .unwrap();
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
    // One index per column, each with its own tokenizer configuration, which is
    // what the query-time validation reads back.
    create_inverted_indices(&mut dataset, &["title"], &with_pos).await;
    create_inverted_indices(&mut dataset, &["body"], &without_pos).await;
    create_inverted_indices(&mut dataset, &["alt"], &whitespace).await;

    // title (with positions) and body (without) tokenize identically: accepted.
    let accepted = combined_query("aa", Operator::Or);
    assert_eq!(
        unique_ids(fts_result_ids(&dataset, accepted).await),
        HashSet::from([0, 1])
    );

    // title (simple) and alt (whitespace) use different tokenizers: rejected.
    let rejected = combined_query_over(&["title", "alt"], "aa", Operator::Or, None);
    let result = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(rejected.clone()))
        .unwrap()
        .try_into_batch()
        .await;
    let message = result
        .expect_err("expected a tokenizer-mismatch error")
        .to_string();
    assert!(
        message.contains("combined_fields") && message.contains("tokenizer"),
        "unexpected error: {message}"
    );

    // A zero candidate budget still has to execute the mixed plan far enough to
    // report the same tokenizer mismatch; the empty result cannot mask it.
    let appended = arrow_array::record_batch!(
        ("id", Int32, [2]),
        ("title", Utf8, ["aa"]),
        ("body", Utf8, ["aa"]),
        ("alt", Utf8, ["aa"])
    )
    .unwrap();
    dataset = append_fts_dataset(&test_uri, appended, None).await;
    let result = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(rejected).limit(Some(0)))
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await;
    let message = result
        .expect_err("expected the zero-budget mixed plan to report the tokenizer mismatch")
        .to_string();
    assert!(
        message.contains("combined_fields") && message.contains("tokenizer"),
        "unexpected error: {message}"
    );
}

#[tokio::test]
async fn test_fts_combined_fields_concatenation_identity() {
    // With integer weights, BM25F over (title^w_t, body^w_b) is identical to plain
    // BM25 over a single column that concatenates title repeated w_t times with body
    // repeated w_b times, as long as every title token also appears in body so the
    // max-based docFreq' blend matches the concatenated union. This cross-checks the
    // combined scan against Lance's own single-field BM25, an independent code path,
    // catching spec-interpretation errors.
    let params = combined_fields_test_params();
    let titles = ["cat", "dog", "bird", "cat dog"];
    let bodies = ["cat dog", "dog bird cat", "bird cat", "cat dog bird"];
    let (w_title, w_body) = (2usize, 1usize);
    let concat: Vec<String> = titles
        .iter()
        .zip(&bodies)
        .map(|(title, body)| {
            let mut parts: Vec<&str> = Vec::with_capacity(w_title + w_body);
            for _ in 0..w_title {
                parts.push(title);
            }
            for _ in 0..w_body {
                parts.push(body);
            }
            parts.join(" ")
        })
        .collect();

    let concat_refs: Vec<&str> = concat.iter().map(|s| s.as_str()).collect();
    let batch = record_batch!(
        ("id", Int32, (0..titles.len() as i32).collect::<Vec<_>>()),
        ("title", Utf8, titles.to_vec()),
        ("body", Utf8, bodies.to_vec()),
        ("concat", Utf8, concat_refs)
    )
    .unwrap();
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
    create_inverted_indices(&mut dataset, &["title", "body", "concat"], &params).await;

    let combined = combined_query_with_boosts(
        "cat dog",
        Operator::Or,
        Some(vec![w_title as f32, w_body as f32]),
    );
    let plain = FtsQuery::Match(
        MatchQuery::new("cat dog".to_string()).with_column(Some("concat".to_string())),
    );

    let combined_scores: HashMap<i32, f32> = fts_result_id_scores(&dataset, combined, None)
        .await
        .into_iter()
        .collect();
    let plain_scores: HashMap<i32, f32> = fts_result_id_scores(&dataset, plain, None)
        .await
        .into_iter()
        .collect();

    assert_eq!(
        combined_scores.keys().copied().collect::<HashSet<_>>(),
        plain_scores.keys().copied().collect::<HashSet<_>>(),
    );
    for (id, combined_score) in &combined_scores {
        let plain_score = plain_scores[id];
        assert!(
            (combined_score - plain_score).abs() < 1e-3,
            "id {id}: combined={combined_score}, concatenated single-field={plain_score}"
        );
    }
}

#[rstest]
#[case::or(Operator::Or)]
#[case::and(Operator::And)]
#[tokio::test]
async fn test_fts_combined_fields_covers_unindexed_fragments(#[case] operator: Operator) {
    // A combined_fields query must not silently drop rows appended after the indexes
    // were built. The indexed scan cannot score them (their fragment is in no
    // index), so the planner has to union in a flat scan the same way a single
    // MatchQuery does.
    //
    // Every row here matches, so both children of the union emit and the exact
    // scores also pin down that they scored against a single shared corpus. Only the
    // flat side sees the appended rows, so an indexed child that folded its own
    // statistics would score row 0 on a 1-document corpus while rows 1 and 2 were
    // scored on a 3-document one.
    let titles = vec!["alpha", "alpha alpha", "gamma"];
    let bodies = vec!["omega", "omega", "omega omega"];

    let (test_uri, mut dataset) =
        indexed_two_column_dataset(&titles[..1], &bodies[..1], None).await;

    // Two appended fragments, so the flat side has to cover more than one.
    for row in 1..3 {
        let batch = combined_fields_batch(vec![row as i32], vec![titles[row]], vec![bodies[row]]);
        dataset = append_fts_dataset(&test_uri, batch, Some(1)).await;
    }

    // A single-column match already falls back to a flat scan; combined_fields
    // must reach the same rows.
    let match_ids = fts_result_ids(
        &dataset,
        FtsQuery::Match(
            MatchQuery::new("alpha".to_string()).with_column(Some("title".to_string())),
        ),
    )
    .await;
    // Score order, so compare as a set: both alpha-bearing rows must be reached.
    assert_eq!(
        match_ids.iter().copied().collect::<HashSet<_>>(),
        HashSet::from([0, 1])
    );

    let expected = brute_force_bm25f(
        &[(1.0, titles.clone()), (1.0, bodies.clone())],
        "alpha omega",
        operator == Operator::And,
    );
    let actual =
        fts_result_id_scores(&dataset, combined_query("alpha omega", operator), None).await;
    // Row 0 comes from the indexed child and rows 1 and 2 from the flat one, so
    // matching the reference on all three proves the two share a corpus: the flat
    // scan publishes the blend that folds in the appended rows, and the indexed scan
    // waits for it instead of using its own `docCount'`/`docFreq'`/`avgdl'`.
    assert_matches_brute_force(
        &actual,
        &expected,
        "rows in unindexed fragments must be reached exactly once through the index/flat union",
    );
    assert_zero_candidate_is_empty(&dataset, combined_query("alpha omega", operator)).await;
}

/// An external row-address prefilter
/// ([`Scanner::with_row_id_prefilter`](crate::dataset::Scanner::with_row_id_prefilter))
/// must restrict a `combined_fields` result.
///
/// The two plan shapes reach it by different routes and are both checked: the
/// fully covered one is a single indexed scan that ANDs the mask into its
/// prefilter, while the mixed one adds a flat child whose rows never reach an
/// index-side prefilter and so is masked on its output instead.
///
/// The mask picks what is emitted, not the corpus the scores are measured
/// against, so the surviving rows keep the scores the unmasked query gave them.
/// Folding it into the statistics would make a masked query rank its results
/// differently from the same rows in an unmasked one.
#[rstest]
#[case::fully_indexed(false)]
#[case::mixed_index_and_flat(true)]
#[tokio::test]
async fn test_fts_combined_fields_respects_external_row_mask(#[case] append_unindexed: bool) {
    let titles = vec!["alpha", "alpha alpha", "gamma"];
    let bodies = vec!["omega", "omega", "omega omega"];

    let (_test_uri, mut dataset) = if append_unindexed {
        // Index only row 0, then append the rest so the planner unions an indexed
        // scan with a flat one.
        let (test_uri, mut dataset) =
            indexed_two_column_dataset(&titles[..1], &bodies[..1], None).await;
        for row in 1..3 {
            let batch =
                combined_fields_batch(vec![row as i32], vec![titles[row]], vec![bodies[row]]);
            dataset = append_fts_dataset(&test_uri, batch, Some(1)).await;
        }
        (test_uri, dataset)
    } else {
        indexed_two_column_dataset(&titles, &bodies, None).await
    };
    // Reload so the scanner sees the indices written above.
    dataset.checkout_latest().await.unwrap();

    // Row ids paired with the `id` values they carry, so the mask can be built in
    // `_rowid` space while the assertions stay in terms of `id`.
    let baseline = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "alpha omega",
            Operator::Or,
        )))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let baseline_ids = baseline["id"].as_primitive::<Int32Type>();
    let baseline_row_ids = baseline[ROW_ID].as_primitive::<UInt64Type>();
    let baseline_scores = baseline["_score"].as_primitive::<Float32Type>();
    let baseline: Vec<(i32, u64, f32)> = (0..baseline.num_rows())
        .map(|i| {
            (
                baseline_ids.value(i),
                baseline_row_ids.value(i),
                baseline_scores.value(i),
            )
        })
        .collect();
    assert_eq!(
        baseline.iter().map(|(id, ..)| *id).collect::<HashSet<_>>(),
        HashSet::from([0, 1, 2]),
        "every row matches this query, so all three must be in the baseline"
    );

    let masked = |allowed: Vec<u64>| {
        let dataset = dataset.clone();
        async move {
            let mut scan = dataset.scan();
            scan.project(&["id"])
                .unwrap()
                .full_text_search(FullTextSearchQuery::new_query(combined_query(
                    "alpha omega",
                    Operator::Or,
                )))
                .unwrap()
                .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
                    allowed,
                )));
            let batch = scan.try_into_batch().await.unwrap();
            let ids = batch["id"].as_primitive::<Int32Type>();
            let scores = batch["_score"].as_primitive::<Float32Type>();
            (0..batch.num_rows())
                .map(|i| (ids.value(i), scores.value(i)))
                .collect::<Vec<_>>()
        }
    };

    assert!(
        masked(vec![]).await.is_empty(),
        "an empty allow list must drop every combined_fields match"
    );

    // One row at a time, so both the indexed row (0) and the flat ones (1, 2) are
    // each checked on their own.
    for &(id, row_id, score) in &baseline {
        let actual = masked(vec![row_id]).await;
        assert_eq!(
            actual.len(),
            1,
            "allowing only _rowid {row_id} must return exactly id {id}, got {actual:?}"
        );
        assert_eq!(actual[0].0, id);
        assert!(
            (actual[0].1 - score).abs() < 1e-3,
            "masking must not move id {id}'s score: {} vs the unmasked {score}",
            actual[0].1
        );
    }
}

/// Per-column index skew, over both row-id schemes.
///
/// The indexed scan is restricted to fragments every target column covers. That
/// restriction has to be expressed in the same id space the index stores, and the
/// inverted index trains with `_rowid` (`TrainingCriteria::with_row_id`), which is a
/// logical stable id when the dataset uses stable row ids and a row address
/// otherwise. A fragment-address block list therefore matches nothing under stable
/// row ids, letting the indexed scan emit the very rows the flat scan also emits,
/// the same duplicate-across-a-UNION failure `do_create_deletion_mask_row_id`
/// documents for issue #6877.
///
/// `Operator::And` is checked here too: it decides matching across the virtual field
/// as a whole, so a row whose terms are split between an indexed and a stale-indexed
/// column must still be admitted, and the flat side has to evaluate the operator over
/// the same blended `tf'` the indexed side does.
#[rstest]
#[case::or_row_addresses(false, Operator::Or)]
#[case::or_stable_row_ids(true, Operator::Or)]
#[case::and_row_addresses(false, Operator::And)]
#[case::and_stable_row_ids(true, Operator::And)]
#[tokio::test]
async fn test_fts_combined_fields_per_column_index_skew(
    #[case] stable_row_ids: bool,
    #[case] operator: Operator,
) {
    // Columns indexed at different dataset versions: `title` covers every
    // fragment, `body` only the first. A fragment indexed for some target columns
    // but not others cannot be scored by the indexed scan at all, `dl'` sums each
    // column's document length and a row missing from a column's DocSet
    // contributes 0, so those fragments must be routed to the flat scan whole,
    // not emitted with a partial `tf'`/`dl'`.
    let params = combined_fields_test_params();
    // Fragment 0 (rows 0-1) ends up indexed for both columns. Fragment 1 (rows
    // 2-3) is indexed for `title` only: row 2 carries the term in `title`, which a
    // partial score would rank wrongly, and row 3 carries it only in `body`, which
    // a partial score would miss entirely.
    let titles = vec!["aa bb", "cc", "aa aa", "dd"];
    let bodies = vec!["cc dd", "aa bb", "dd", "aa bb bb"];
    let write_params = |mode: WriteMode| WriteParams {
        mode,
        max_rows_per_file: 2,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };

    let first = combined_fields_batch(
        vec![0, 1],
        vec![titles[0], titles[1]],
        vec![bodies[0], bodies[1]],
    );
    let test_uri = TempStrDir::default();
    let mut dataset =
        write_fts_dataset(&test_uri, first, Some(write_params(WriteMode::Create))).await;
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;

    let second = combined_fields_batch(
        vec![2, 3],
        vec![titles[2], titles[3]],
        vec![bodies[2], bodies[3]],
    );
    let mut dataset =
        write_fts_dataset(&test_uri, second, Some(write_params(WriteMode::Append))).await;
    // Re-index `title` only, so the two columns disagree on fragment coverage.
    create_inverted_indices(&mut dataset, &["title"], &params).await;
    assert_eq!(
        dataset.manifest.uses_stable_row_ids(),
        stable_row_ids,
        "row-id scheme precondition"
    );

    // Non-unit weights so `tf'`/`dl'` actually depend on `w_f` on the flat path.
    // Two terms so `And` differs from `Or`: row 2 carries only "aa", so it drops out
    // under `And` while every other matching row keeps both terms somewhere.
    let weights = [3.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[(weights[0], titles.clone()), (weights[1], bodies.clone())],
        "aa bb",
        operator == Operator::And,
    );
    let expected_ids = brute_force_ids(&expected);

    let actual = fts_result_id_scores(
        &dataset,
        combined_query_with_boosts("aa bb", operator, Some(weights.to_vec())),
        None,
    )
    .await;
    let actual_ids: HashSet<i32> = actual.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        actual.len(),
        expected_ids.len(),
        "row emitted twice by both sides of the union: {actual:?}"
    );
    // Row 3 has "aa" only in `body`, whose index is missing fragment 1; an
    // index-only plan cannot see it at all.
    assert!(
        actual_ids.contains(&3),
        "row matching only through the column with stale index coverage was dropped: {actual_ids:?}"
    );
    assert_eq!(actual_ids, expected_ids);

    // Rows 2 and 3 are scored by the flat side, which folds `body`'s missing
    // fragment into the blended statistics, so it reaches the exact BM25F score.
    // A partial `dl'` (missing `body`) would inflate row 2's score instead.
    let scores: HashMap<i32, f32> = actual.into_iter().collect();
    for id in [2, 3] {
        match expected[id as usize] {
            Some(want) => {
                let got = scores[&id];
                assert!(
                    (got - want).abs() < 1e-3,
                    "id {id} scored with partial cross-field data: scan={got}, brute force={want}"
                );
            }
            None => assert!(
                !scores.contains_key(&id),
                "id {id} does not carry every term but {operator:?} returned it"
            ),
        }
    }
}

#[tokio::test]
async fn test_fts_combined_fields_partially_indexed_columns() {
    // Only `title` is indexed. Every fragment is then uncovered for `body`, so the
    // whole scan takes the flat-only planner branch, with no index child at all. That
    // branch is the only one that builds a `CombinedFieldColumn` with no segments,
    // and the only one where a column contributes zero index statistics and its
    // entire contribution comes from the flat scan.
    let params = combined_fields_test_params();
    let titles = vec!["aa bb", "cc", "aa aa", "dd"];
    let bodies = vec!["cc dd", "aa bb", "dd", "aa bb bb"];
    let batch = combined_fields_batch(vec![0, 1, 2, 3], titles.clone(), bodies.clone());
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(
        &test_uri,
        batch,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut dataset, &["title"], &params).await;

    let weights = [2.0f32, 1.0f32];
    let mut plan_scan = dataset.scan();
    plan_scan
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query_with_boosts(
            "aa",
            Operator::Or,
            Some(weights.to_vec()),
        )))
        .unwrap();
    let plan = plan_scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("FlatCombinedFields"),
        "the flat-only branch must carry a flat child:\n{plan}"
    );
    assert!(
        !plan.contains("CombinedFieldsQuery"),
        "no fragment is covered for `body`, so nothing can be scored by an index \
         child:\n{plan}"
    );

    let expected = brute_force_bm25f(
        &[(weights[0], titles.clone()), (weights[1], bodies.clone())],
        "aa",
        false,
    );
    let actual = fts_result_id_scores(
        &dataset,
        combined_query_with_boosts("aa", Operator::Or, Some(weights.to_vec())),
        None,
    )
    .await;
    // The flat scan owns the entire corpus for `body` and reads `title` from its
    // index, so the blended statistics are exact.
    assert_matches_brute_force(
        &actual,
        &expected,
        "the flat-only plan must score against the blend of its own corpus and \
         `title`'s index",
    );

    // The flat exec emits in scan order and applies no limit, so this branch needs
    // its own score sort: without one the rows come back unordered and `limit`
    // truncates positionally instead of taking the top-k.
    let scores: Vec<f32> = actual.iter().map(|(_, score)| *score).collect();
    assert!(
        scores.windows(2).all(|w| w[0] >= w[1]),
        "flat-only plan is not score-ordered: {actual:?}"
    );

    let best = actual
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .map(|(id, _)| *id)
        .unwrap();
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query_with_boosts(
            "aa",
            Operator::Or,
            Some(weights.to_vec()),
        )))
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let top = batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(
        top,
        vec![best],
        "limit=1 on the flat-only plan did not return the top-scoring row"
    );
    assert_zero_candidate_is_empty(
        &dataset,
        combined_query_with_boosts("aa", Operator::Or, Some(weights.to_vec())),
    )
    .await;
}

/// Every row scores identically, so the whole result is one tie and
/// `(score DESC, row_id ASC)` fixes the answer completely: the top-5 is the five
/// lowest row ids.
///
/// Both plan shapes are covered because they settle ties in different places, and
/// only one of them has a sort at all:
///
/// - **mixed coverage** unions an indexed child with a flat scan, so ties would
///   otherwise break by fragment arrival order. The plan's `row_id ASC` second
///   sort key decides them.
/// - **fully indexed** returns `CombinedFieldsQueryExec` directly with no
///   `SortExec` above it, so nothing downstream can reorder or recover a row.
///   `combined_fields_search`'s own `(score, row_id)` heap ordering has to be
///   right, and its bounded heap must not evict a tied row that belongs in the
///   top-k.
///
/// Without either, `limit`/`offset` pagination could skip and repeat rows.
#[rstest]
#[case::fully_indexed(true)]
#[case::mixed_coverage(false)]
#[tokio::test]
async fn test_fts_combined_fields_tied_scores_are_deterministic(#[case] fully_indexed: bool) {
    let rows = 24usize;
    // Spread the rows over several fragments either way: on the mixed plan that
    // makes the flat scan's arrival order genuinely nondeterministic, and on the
    // fully indexed one it spreads the postings over several index partitions.
    let (_test_uri, dataset) = if fully_indexed {
        indexed_two_column_dataset(&vec!["aa"; rows], &vec!["aa"; rows], Some(3)).await
    } else {
        let (test_uri, _indexed) =
            indexed_two_column_dataset(&["aa", "aa"], &["aa", "aa"], None).await;
        let second = combined_fields_batch(
            (2..rows as i32).collect(),
            vec!["aa"; rows - 2],
            vec!["aa"; rows - 2],
        );
        let dataset = append_fts_dataset(&test_uri, second, Some(3)).await;
        (test_uri, dataset)
    };

    // The two shapes must really be the two shapes, or the fully indexed case
    // silently gains a sort that would mask the heap's own ordering.
    let mut plan_scan = dataset.scan();
    plan_scan
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .limit(Some(5), None)
        .unwrap();
    let plan = plan_scan.explain_plan(true).await.unwrap();
    assert_eq!(
        plan.contains("FlatCombinedFields"),
        !fully_indexed,
        "wrong plan shape for fully_indexed={fully_indexed}:\n{plan}"
    );
    assert_eq!(
        plan.contains("SortExec"),
        !fully_indexed,
        "fully indexed plan must settle ties in the search, not in a sort:\n{plan}"
    );

    // Rows were written in id order across fragments, so row-id order is id order.
    // Asserting the five lowest ids pins the specification, rather than observing
    // that repeated runs happen to agree.
    let expected_top: Vec<i32> = (0..5).collect();
    let mut seen = HashSet::new();
    for _ in 0..8 {
        let batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(combined_query(
                "aa",
                Operator::Or,
            )))
            .unwrap()
            .limit(Some(5), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        assert_eq!(
            ids, expected_top,
            "tied scores must break by ascending row id"
        );
        seen.insert(ids);
    }
    assert_eq!(
        seen.len(),
        1,
        "top-k over tied scores is nondeterministic across runs: {seen:?}"
    );
}

#[tokio::test]
async fn test_fts_combined_fields_fast_search_without_full_coverage_is_empty() {
    // `fast_search` is index-only. When a target column has no index at all no
    // fragment is fully covered, so the answer is definitionally empty, and the
    // indexed exec must not be built, because it requires every target column to
    // have segments. Mirrors `plan_match_query`, which returns `EmptyExec` here.
    let params = combined_fields_test_params();
    let batch = combined_fields_batch(vec![0, 1], vec!["aa", "bb"], vec!["bb", "aa"]);
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
    create_inverted_indices(&mut dataset, &["title"], &params).await;

    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .fast_search()
        .try_into_batch()
        .await
        .expect("fast_search without full coverage should be empty, not an error");
    assert_eq!(batch.num_rows(), 0);
}

#[tokio::test]
async fn test_fts_combined_fields_unindexed_row_wins_topk() {
    // The union applies the top-k limit after re-sorting both sides, so a row in an
    // unindexed fragment must be able to take the single top slot. A plan that pushed
    // the limit into the indexed side only would return the best row the index holds
    // instead.
    let titles = ["filler", "filler", "aa aa aa"];
    let bodies = ["aa", "filler", "aa aa aa"];

    let (test_uri, _indexed) = indexed_two_column_dataset(&titles[..2], &bodies[..2], None).await;

    // Row 2 is the strongest match for "aa" but lands in an unindexed fragment.
    let second = combined_fields_batch(vec![2], vec![titles[2]], vec![bodies[2]]);
    let dataset = append_fts_dataset(&test_uri, second, None).await;

    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(ids, vec![2], "top-1 was taken from the indexed side only");
}

#[tokio::test]
async fn test_fts_combined_fields_fast_search_skips_uncovered_fragments() {
    // `fast_search` is index-only by contract, so appended rows stay invisible. It
    // must still exclude a fragment that not every target column indexes, otherwise
    // those rows come back with a partial `tf'`/`dl'`.
    let params = combined_fields_test_params();
    let (test_uri, _indexed) = indexed_two_column_dataset(&["aa"], &["aa"], None).await;

    let second = combined_fields_batch(vec![1], vec!["aa"], vec!["aa"]);
    let mut dataset = append_fts_dataset(&test_uri, second, None).await;
    // `title` now covers both fragments, `body` only the first.
    create_inverted_indices(&mut dataset, &["title"], &params).await;

    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .fast_search()
        .try_into_batch()
        .await
        .unwrap();
    let ids = batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    assert_eq!(
        ids,
        vec![0],
        "fast_search returned a row whose cross-field data is only partly indexed"
    );
}

#[tokio::test]
async fn test_fts_combined_fields_empty_fragment_list_is_empty() {
    // An explicitly empty fragment list selects no rows. The fully indexed plan
    // carries no fragment restriction, so without an explicit short circuit the
    // indexed scan answers from every fragment the index holds.
    let (_test_uri, dataset) = indexed_two_column_dataset(&["aa", "bb"], &["bb", "aa"], None).await;

    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .with_fragments(vec![]);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("EmptyExec"), "unexpected plan: {plan}");
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 0);
}

#[tokio::test]
async fn test_fts_combined_fields_requires_an_index() {
    // BM25F reads its shared tokenizer configuration off an index, so a query
    // whose target columns are all unindexed is rejected rather than scored with a
    // default tokenizer that may not match how the data would be indexed.
    let batch = combined_fields_batch(vec![0, 1], vec!["aa", "bb"], vec!["bb", "aa"]);
    let test_uri = TempStrDir::default();
    let dataset = write_fts_dataset(&test_uri, batch, None).await;

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(combined_query(
            "aa",
            Operator::Or,
        )))
        .unwrap()
        .try_into_batch()
        .await;
    let message = result.expect_err("expected an error").to_string();
    assert!(
        message.contains("combined_fields") && message.contains("inverted index"),
        "unexpected error: {message}"
    );
}

/// Like [`combined_fields_batch`] but with optional text values, so a row can be
/// NULL in one target column or in every one of them.
fn nullable_combined_fields_batch(
    ids: Vec<i32>,
    titles: Vec<Option<&str>>,
    bodies: Vec<Option<&str>>,
) -> RecordBatch {
    record_batch!(
        ("id", Int32, ids),
        ("title", Utf8, titles),
        ("body", Utf8, bodies)
    )
    .unwrap()
}

#[tokio::test]
async fn test_fts_combined_fields_flat_nulls_and_empty_strings() {
    // NULL / empty-string handling on the flat path, which has its own counting
    // code: `count_column_into` leaves a row's slots at zero for a NULL,
    // `tokenize_and_blend_multi` drops a row that is empty in all target columns,
    // and `FlatFieldStats::fold_row` skips a column whose `dl_f == 0` so the row
    // raises neither that column's `docCount_f` nor its `docFreq_f`. Unlike
    // `test_fts_combined_fields_nulls`, which covers the fully-indexed path, this
    // one also pins the exact scores, where a miscounted `docCount'` shows up.
    let params = combined_fields_test_params();
    // Rows 0-1 are indexed for both columns and carry no query term, so the indexed
    // child emits nothing and every returned row comes from the flat scan, whose
    // blended statistics must still fold in the indexed rows.
    let titles = vec![
        Some("zz zz"),
        Some("zz"),
        None,          // NULL in one column
        Some("aa aa"), // paired with an empty string in the other column
        None,          // NULL in every column: never scored
        Some(""),      // empty in every column: never scored
        Some("aa"),
        None, // NULL in one column, and no query term anywhere
    ];
    let bodies = vec![
        Some("zz"),
        Some("zz zz"),
        Some("aa"),
        Some(""),
        None,
        Some(""),
        Some("aa zz"),
        Some("zz"),
    ];

    let first =
        nullable_combined_fields_batch(vec![0, 1], titles[..2].to_vec(), bodies[..2].to_vec());
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, first, None).await;
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;

    // Spread the appended rows over several fragments, one of which holds only
    // rows that tokenize to nothing at all.
    let second = nullable_combined_fields_batch(
        (2..titles.len() as i32).collect(),
        titles[2..].to_vec(),
        bodies[2..].to_vec(),
    );
    let dataset = append_fts_dataset(&test_uri, second, Some(2)).await;

    // A NULL and an empty string both tokenize to nothing, so the reference models
    // either as `""`.
    fn as_text<'a>(values: &[Option<&'a str>]) -> Vec<&'a str> {
        values.iter().map(|v| v.unwrap_or("")).collect()
    }
    let weights = [2.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[
            (weights[0], as_text(&titles)),
            (weights[1], as_text(&bodies)),
        ],
        "aa",
        false,
    );
    assert_eq!(
        brute_force_ids(&expected),
        HashSet::from([2, 3, 6]),
        "reference corpus changed; the null rows must stay unmatched"
    );

    let actual = fts_result_id_scores(
        &dataset,
        combined_query_with_boosts("aa", Operator::Or, Some(weights.to_vec())),
        None,
    )
    .await;
    assert_matches_brute_force(
        &actual,
        &expected,
        "a row empty in every target column must not be scored, and docCount' must \
         count only rows with tokens in that column",
    );
}

/// An `id` + `tags` (a list of strings) + `body` batch, for the list-valued target
/// column cases. `ListOffset` picks `List` vs `LargeList` and `StringOffset` picks
/// `Utf8` vs `LargeUtf8`, both for the list elements and for `body`. A `None` entry
/// in `tags` is a NULL list, an empty `Vec` an empty one.
fn list_column_batch<
    ListOffset: arrow::array::OffsetSizeTrait,
    StringOffset: arrow::array::OffsetSizeTrait,
>(
    ids: &[i32],
    tags: &[Option<Vec<&str>>],
    bodies: &[&str],
) -> RecordBatch {
    let mut builder =
        GenericListBuilder::<ListOffset, _>::new(GenericStringBuilder::<StringOffset>::new());
    for row in tags {
        match row {
            Some(elements) => {
                for element in elements {
                    builder.values().append_value(element);
                }
                builder.append(true);
            }
            None => builder.append(false),
        }
    }
    let tags_col = Arc::new(builder.finish()) as ArrayRef;
    let bodies_col =
        Arc::new(GenericStringArray::<StringOffset>::from(bodies.to_vec())) as ArrayRef;
    RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("tags", tags_col.data_type().clone(), true),
            ArrowField::new("body", bodies_col.data_type().clone(), false),
        ])),
        vec![
            Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
            tags_col,
            bodies_col,
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn test_fts_combined_fields_flat_list_column() {
    assert_combined_fields_flat_list_column::<i32, i32>().await;
}

#[tokio::test]
async fn test_fts_combined_fields_flat_large_list_column() {
    assert_combined_fields_flat_list_column::<i64, i64>().await;
}

/// The flat scan must reduce a list column to a row's document text the same way
/// the index builder does, which is to join the elements with a space.
///
/// Under `simple` the two readings agree, because counting each element on its own
/// yields the same tokens as counting them joined; only a tokenizer that is
/// sensitive to the element boundary can tell them apart. `raw` emits one token
/// per document, so a 2-element list is `dl_f = 1` when joined and `dl_f = 2` when
/// counted per element.
///
/// Scoring the same rows once through each side pins the agreement down without a
/// hand-computed reference: with `tags` indexed the statistics come from the
/// index, and with only `body` indexed they come from the flat fold instead.
#[tokio::test]
async fn test_fts_combined_fields_flat_list_matches_index_under_raw_tokenizer() {
    let params = InvertedIndexParams::new("raw".to_string(), Language::English)
        .lower_case(false)
        .stem(false)
        .remove_stop_words(false);

    // Row 1 is the discriminator: joined, its tags are the single token
    // "alpha beta gamma", which does not match, but counted per element it holds
    // the token "alpha beta", which does. Rows 0 and 2 match either way and pin
    // down the scores.
    let tags: Vec<Option<Vec<&str>>> = vec![
        Some(vec!["alpha beta"]),
        Some(vec!["alpha beta", "gamma"]),
        Some(vec!["gamma", "delta"]),
    ];
    let bodies = vec!["alpha beta", "gamma", "alpha beta"];

    let build = |indexed_columns: &'static [&'static str]| {
        let params = params.clone();
        let tags = tags.clone();
        let bodies = bodies.clone();
        async move {
            let batch = list_column_batch::<i32, i32>(
                &(0..tags.len() as i32).collect::<Vec<_>>(),
                &tags,
                &bodies,
            );
            let test_uri = TempStrDir::default();
            let mut dataset = write_fts_dataset(&test_uri, batch, None).await;
            create_inverted_indices(&mut dataset, indexed_columns, &params).await;
            let scored = fts_result_id_scores(
                &dataset,
                combined_query_over(&["tags", "body"], "alpha beta", Operator::Or, None),
                None,
            )
            .await;
            // Keep the temporary directory alive until the scan has finished.
            drop(test_uri);
            scored
        }
    };

    // `tags` indexed: its statistics and per-row lengths come from the index.
    let indexed = build(&["tags", "body"]).await;
    // `tags` unindexed: every fragment is uncovered for it, so the flat scan reads
    // the raw list and folds its own statistics in.
    let flat = build(&["body"]).await;

    assert_eq!(
        indexed.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![0, 2],
        "row 1 only matches when its tag elements are counted separately"
    );
    assert_eq!(
        indexed.len(),
        flat.len(),
        "flat={flat:?} indexed={indexed:?}"
    );
    for ((indexed_id, indexed_score), (flat_id, flat_score)) in indexed.iter().zip(&flat) {
        assert_eq!(indexed_id, flat_id, "flat={flat:?} indexed={indexed:?}");
        assert!(
            (indexed_score - flat_score).abs() < 1e-5,
            "id {indexed_id}: indexed={indexed_score}, flat={flat_score}; the flat scan must \
             join a row's list elements the way the index builder does"
        );
    }
}

/// A list-valued target column on the flat path: the scan reduces the list to the
/// row's document text and counts it as one document, so every element lands in
/// the row's single `dl_f`/`tf_f`.
async fn assert_combined_fields_flat_list_column<
    ListOffset: arrow::array::OffsetSizeTrait,
    StringOffset: arrow::array::OffsetSizeTrait,
>() {
    let params = combined_fields_test_params();
    // `tags` is the list column. Row 2 spreads one term over two elements of
    // differing length and row 3 repeats the term in two elements, so a reader that
    // took only the first element, or treated each element as its own document,
    // lands on a different `dl_f`/`tf_f` and a different score.
    let tags: Vec<Option<Vec<&str>>> = vec![
        Some(vec!["zz"]),
        Some(vec!["zz", "zz"]),
        Some(vec!["aa", "bb cc"]),
        Some(vec!["aa", "aa"]),
        None,         // NULL list
        Some(vec![]), // empty list
        Some(vec!["zz"]),
    ];
    let bodies = vec!["zz", "zz zz", "zz", "zz zz", "aa", "aa aa", "zz"];

    // Rows 0-1 are indexed for both columns and match nothing, so every returned
    // row is scored by the flat scan.
    let first = list_column_batch::<ListOffset, StringOffset>(&[0, 1], &tags[..2], &bodies[..2]);
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, first, None).await;
    create_inverted_indices(&mut dataset, &["tags", "body"], &params).await;

    let second = list_column_batch::<ListOffset, StringOffset>(
        &(2..tags.len() as i32).collect::<Vec<_>>(),
        &tags[2..],
        &bodies[2..],
    );
    let dataset = append_fts_dataset(&test_uri, second, Some(2)).await;

    // The index joins list elements with a space before tokenizing, so the
    // reference sees the same token counts either way.
    let flattened: Vec<String> = tags
        .iter()
        .map(|row| row.as_ref().map(|e| e.join(" ")).unwrap_or_default())
        .collect();
    let weights = [2.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[
            (weights[0], flattened.iter().map(|s| s.as_str()).collect()),
            (weights[1], bodies.clone()),
        ],
        "aa",
        false,
    );
    assert_eq!(brute_force_ids(&expected), HashSet::from([2, 3, 4, 5]));

    let actual = fts_result_id_scores(
        &dataset,
        combined_query_over(
            &["tags", "body"],
            "aa",
            Operator::Or,
            Some(weights.to_vec()),
        ),
        None,
    )
    .await;
    assert_matches_brute_force(
        &actual,
        &expected,
        "a row's list elements must sum into one dl_f",
    );
}

/// A target column reached through a list (`List<Struct<Utf8>>`) is a shape a Lance
/// projection cannot address by its public path, so the flat side scans the list
/// root and walks down to the leaf itself.
#[rstest]
#[tokio::test]
async fn test_fts_combined_fields_column_under_a_list(
    #[values(false, true)] is_reconstructed: bool,
) {
    let params = combined_fields_test_params();
    // Rows 0-1 are indexed and match "aa" nowhere, so every "aa" hit comes from
    // the flat side and its score is the exact blended BM25F. Row 2 spreads the
    // term over two struct elements and row 4 pairs an empty list with a matching
    // title, so a reader that stopped at the first element, treated each element
    // as its own document, or skipped empty lists lands on a different score.
    let docs: Vec<Vec<&str>> = vec![
        vec!["zz"],
        vec!["zz zz"],
        vec!["aa", "bb aa"],
        vec!["aa aa"],
        vec![],
    ];
    let titles = vec!["zz", "zz", "zz", "aa", "aa aa"];

    let nested_batch = |ids: &[i32], docs: &[Vec<&str>], titles: &[&str]| {
        let content_field = Arc::new(ArrowField::new("content", DataType::Utf8, true));
        let struct_fields = ArrowFields::from(vec![content_field]);
        let contents = docs.iter().flatten().copied().collect::<Vec<_>>();
        let struct_values = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(StringArray::from(contents)) as ArrayRef],
            None,
        );
        let item = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields),
            true,
        ));
        let mut offsets = Vec::with_capacity(docs.len() + 1);
        offsets.push(0i32);
        for row in docs {
            offsets.push(offsets.last().unwrap() + row.len() as i32);
        }
        let docs_col = Arc::new(ListArray::new(
            item,
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Arc::new(struct_values),
            None,
        )) as ArrayRef;
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("docs", docs_col.data_type().clone(), true),
                ArrowField::new("title", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
                docs_col,
                Arc::new(StringArray::from(titles.to_vec())) as ArrayRef,
            ],
        )
        .unwrap()
    };

    let first = nested_batch(&[0, 1], &docs[..2], &titles[..2]);
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, first, None).await;
    create_inverted_indices(&mut dataset, &["docs.content", "title"], &params).await;

    let weights = [2.0f32, 1.0f32];
    // The index joins a row's list elements with a space before tokenizing, so the
    // reference counts the same tokens either way.
    let joined: Vec<String> = docs.iter().map(|row| row.join(" ")).collect();
    let assert_scored_like_reference = |dataset: Dataset, terms: &'static str, rows: usize| {
        let joined = joined.clone();
        let titles = titles.clone();
        async move {
            let expected = brute_force_bm25f(
                &[
                    (
                        weights[0],
                        joined[..rows].iter().map(|s| s.as_str()).collect(),
                    ),
                    (weights[1], titles[..rows].to_vec()),
                ],
                terms,
                false,
            );
            assert!(
                !brute_force_ids(&expected).is_empty(),
                "the reference must match something"
            );
            let query = combined_query_over(
                &["docs.content", "title"],
                terms,
                Operator::Or,
                Some(weights.to_vec()),
            );
            let actual = if is_reconstructed {
                let mut scanner = dataset.scan();
                scanner
                    .project(&["id"])
                    .unwrap()
                    .full_text_search(FullTextSearchQuery::new_query(query))
                    .unwrap();
                reconstruction::id_scores(reconstruction::reconstruct_plan(
                    scanner.create_plan().await.unwrap(),
                ))
                .await
            } else {
                fts_result_id_scores(&dataset, query, None).await
            };
            assert_matches_brute_force(
                &actual,
                &expected,
                "a target column reached through a list must be walked down to its leaf",
            );
        }
    };

    // Fully indexed, so the indexed child owns every hit.
    assert_scored_like_reference(dataset.clone(), "zz", 2).await;

    // Appending fragments no index covers routes the new rows to the flat sibling,
    // which has to reach `docs.content` without projecting it.
    let second = nested_batch(
        &(2..docs.len() as i32).collect::<Vec<_>>(),
        &docs[2..],
        &titles[2..],
    );
    let dataset = append_fts_dataset(&test_uri, second, Some(2)).await;

    assert_scored_like_reference(dataset, "aa", docs.len()).await;
}

/// A `title`/`body`/`tags` batch, for the three-column stride case.
fn three_column_batch(
    ids: Vec<i32>,
    titles: Vec<&str>,
    bodies: Vec<&str>,
    tags: Vec<&str>,
) -> RecordBatch {
    record_batch!(
        ("id", Int32, ids),
        ("title", Utf8, titles),
        ("body", Utf8, bodies),
        ("tags", Utf8, tags)
    )
    .unwrap()
}

/// Three columns and two terms, with distinct per-column weights.
///
/// Every per-row count is addressed as `(row * num_columns + column) * num_terms +
/// term`. With two columns and two terms that stride is symmetric enough for a
/// transposition to survive. The corpus places each term in a different column per
/// row, so swapping the column and term strides permutes `tf'` and changes the
/// scores.
///
/// Both cases share one corpus and one expected answer: the `flat_side` case only
/// moves where the rows are scored, which also asserts that the flat scan
/// reproduces the fully-indexed scores exactly.
#[rstest]
#[case::fully_indexed(false)]
#[case::flat_side(true)]
#[tokio::test]
async fn test_fts_combined_fields_three_columns_two_terms(#[case] append_unindexed: bool) {
    let params = combined_fields_test_params();
    // Rows 0-1 carry no query term, so they are never returned and the `flat_side`
    // case can be compared against the same exact scores as the indexed one.
    let titles = vec!["zz", "zz zz", "aa", "bb bb", "zz", "aa aa"];
    let bodies = vec!["zz zz", "zz", "bb", "zz", "aa bb", "zz zz"];
    let tags = vec!["zz", "zz zz", "zz", "aa", "bb", "aa bb"];
    let columns = ["title", "body", "tags"];
    let weights = [3.0f32, 2.0f32, 1.0f32];

    let test_uri = TempStrDir::default();
    let write_params = |mode: WriteMode| WriteParams {
        mode,
        max_rows_per_file: 2,
        ..Default::default()
    };
    let indexed_rows = if append_unindexed { 2 } else { titles.len() };
    let first = three_column_batch(
        (0..indexed_rows as i32).collect(),
        titles[..indexed_rows].to_vec(),
        bodies[..indexed_rows].to_vec(),
        tags[..indexed_rows].to_vec(),
    );
    let mut dataset =
        write_fts_dataset(&test_uri, first, Some(write_params(WriteMode::Create))).await;
    create_inverted_indices(&mut dataset, &columns, &params).await;

    let dataset = if append_unindexed {
        let second = three_column_batch(
            (indexed_rows as i32..titles.len() as i32).collect(),
            titles[indexed_rows..].to_vec(),
            bodies[indexed_rows..].to_vec(),
            tags[indexed_rows..].to_vec(),
        );
        write_fts_dataset(&test_uri, second, Some(write_params(WriteMode::Append))).await
    } else {
        dataset
    };

    for operator in [Operator::Or, Operator::And] {
        let expected = brute_force_bm25f(
            &[
                (weights[0], titles.clone()),
                (weights[1], bodies.clone()),
                (weights[2], tags.clone()),
            ],
            "aa bb",
            operator == Operator::And,
        );
        assert_eq!(
            brute_force_ids(&expected),
            HashSet::from([2, 3, 4, 5]),
            "reference corpus changed; rows 0-1 must stay unmatched"
        );

        let actual = fts_result_id_scores(
            &dataset,
            combined_query_over(&columns, "aa bb", operator, Some(weights.to_vec())),
            None,
        )
        .await;
        assert_matches_brute_force(
            &actual,
            &expected,
            &format!("op={operator:?}: the three-column, two-term stride must not transpose"),
        );
    }
}

/// A `combined_fields` query with a filter, over a mixed-coverage dataset.
///
/// The filter restricts which rows are returned, not the corpus they are scored
/// against: the flat scan reads every row of the unindexed fragments and the
/// filter is applied only to the rows it emits, just as the index statistics
/// count the filtered-out indexed rows.
///
/// Both cases filter to the same rows through different plan shapes: `id >= 4`
/// resolves entirely through the scalar index (no refine), while `category` has no
/// index so the whole predicate becomes a refine expression.
#[rstest]
#[case::scalar_index_prefilter("id >= 4", true)]
#[case::refine_expression("category = 'keep'", false)]
#[tokio::test]
async fn test_fts_combined_fields_with_filter(
    #[case] filter: &str,
    #[case] index_filter_column: bool,
) {
    let params = combined_fields_test_params();
    // Rows 0-1 are indexed for both text columns and match nothing, so every
    // returned row comes from the flat side and its score can be checked exactly.
    // Rows 2-3 match but are filtered out. They are not returned, but still count
    // toward the corpus statistics.
    let titles = vec!["zz zz", "zz", "aa", "zz", "aa aa", "zz"];
    let bodies = vec!["zz", "zz zz", "zz", "aa aa", "zz", "aa"];
    let categories = ["keep", "keep", "drop", "drop", "keep", "keep"];
    // `category` is placed ahead of the document columns, so the refine expression
    // pulling it into the projection shifts their positions.
    let batch = |ids: Vec<i32>, rows: std::ops::Range<usize>| {
        record_batch!(
            ("id", Int32, ids),
            ("category", Utf8, categories[rows.clone()].to_vec()),
            ("title", Utf8, titles[rows.clone()].to_vec()),
            ("body", Utf8, bodies[rows].to_vec())
        )
        .unwrap()
    };

    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, batch(vec![0, 1], 0..2), None).await;
    create_inverted_indices(&mut dataset, &["title", "body"], &params).await;
    if index_filter_column {
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }

    let dataset = append_fts_dataset(&test_uri, batch((2..6).collect(), 2..6), Some(2)).await;

    // The corpus is every row, filtered out or not. Only the kept rows are returned.
    let weights = [2.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[(weights[0], titles.clone()), (weights[1], bodies.clone())],
        "aa",
        false,
    );
    assert_eq!(
        expected
            .iter()
            .enumerate()
            .filter_map(|(row, score)| score.map(|_| row))
            .collect::<Vec<_>>(),
        vec![2, 3, 4, 5],
        "reference corpus changed; the filtered-out rows 2-3 must match too, or \
         counting them would not change the kept rows' scores"
    );
    let expected_scores: HashMap<i32, f32> = [4usize, 5]
        .into_iter()
        .map(|row| (row as i32, expected[row].unwrap()))
        .collect();

    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .prefilter(true)
        .full_text_search(FullTextSearchQuery::new_query(combined_query_with_boosts(
            "aa",
            Operator::Or,
            Some(weights.to_vec()),
        )))
        .unwrap()
        .filter(filter)
        .unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("FlatCombinedFields"),
        "filtered plan lost its flat child:\n{plan}"
    );
    assert!(
        plan.lines()
            .any(|line| line.contains("projection=[title, body]")
                && line.contains("full_filter=--, refine_filter=--")),
        "the flat scan must read its fragments unfiltered:\n{plan}"
    );
    // Confirm the two cases really took the two different branches, rather than
    // both landing on the same one.
    if index_filter_column {
        assert!(
            plan.contains("ScalarIndexQuery") && !plan.contains("category"),
            "expected the filter to resolve entirely through the scalar index:\n{plan}"
        );
    } else {
        assert!(
            plan.contains("refine_filter=category"),
            "expected the filter to become a refine expression:\n{plan}"
        );
        assert!(
            !plan.contains("FilterExec"),
            "the prefilter already applies the refine expression, so no second \
             filter:\n{plan}"
        );
    }

    let scan_batch = scan.try_into_batch().await.unwrap();
    let ids = scan_batch
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>();
    let scores = scan_batch
        .column_by_name("_score")
        .unwrap()
        .as_primitive::<Float32Type>();
    let actual: Vec<(i32, f32)> = (0..scan_batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i)))
        .collect();

    assert_eq!(
        actual.len(),
        expected_scores.len(),
        "filter did not restrict the result set:\n{plan}\n{actual:?}"
    );
    for (id, score) in actual {
        let want = *expected_scores
            .get(&id)
            .unwrap_or_else(|| panic!("filtered-out row {id} was returned:\n{plan}"));
        assert!(
            (score - want).abs() < 1e-3,
            "id {id}: scan={score}, brute force={want}"
        );
    }
}

#[tokio::test]
async fn test_fts_combined_fields_deletions_then_optimize() {
    // Deleted rows must disappear from both sides of the union: the indexed child
    // sees them through the restricted deletion mask, and the flat child through
    // its filtered read. The surviving scores must then be unchanged by
    // `optimize_indices`, because folding a fragment's flat statistics in has to
    // produce exactly the totals that indexing it produces.
    let titles = vec!["aa", "aa aa", "zz", "aa aa aa", "aa", "zz zz"];
    let bodies = vec!["zz", "zz", "aa aa", "zz", "aa aa", "aa"];

    let (test_uri, _indexed) = indexed_two_column_dataset(&titles[..3], &bodies[..3], None).await;
    let second = combined_fields_batch(vec![3, 4, 5], titles[3..].to_vec(), bodies[3..].to_vec());
    let mut dataset = append_fts_dataset(&test_uri, second, None).await;

    // One deletion in the indexed fragment, one in the appended (flat) fragment.
    dataset.delete("id in (1, 4)").await.unwrap();

    // Row 1 stays in the index's own statistics, because a delete does not rewrite
    // the `DocSet`, while row 4 never reaches the flat counter, so it drops out of
    // the corpus entirely.
    let stats_rows = [0usize, 1, 2, 3, 5];
    let pick = |values: &[&'static str]| {
        stats_rows
            .iter()
            .map(|&row| values[row])
            .collect::<Vec<_>>()
    };
    let weights = [2.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[(weights[0], pick(&titles)), (weights[1], pick(&bodies))],
        "aa",
        false,
    );
    let expected_scores: HashMap<i32, f32> = stats_rows
        .iter()
        .enumerate()
        .filter_map(|(slot, &row)| expected[slot].map(|score| (row as i32, score)))
        .collect();

    let query = || combined_query_with_boosts("aa", Operator::Or, Some(weights.to_vec()));
    let live_ids = HashSet::from([0, 2, 3, 5]);
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query()))
        .unwrap();
    let mixed_plan = scan.explain_plan(true).await.unwrap();
    assert!(
        mixed_plan.contains("FlatCombinedFields"),
        "the appended fragment is unindexed, so the plan must have a flat child:\n{mixed_plan}"
    );

    let mixed = fts_result_id_scores(&dataset, query(), None).await;
    assert_eq!(
        mixed.iter().map(|(id, _)| *id).collect::<HashSet<_>>(),
        live_ids,
        "deleted rows leaked into the mixed index/flat plan: {mixed:?}"
    );
    assert_eq!(mixed.len(), live_ids.len(), "duplicate row: {mixed:?}");
    // Rows 3 and 5 are the ones the flat child scores, so they see the blended
    // statistics in full. Rows 0 and 2 come from the indexed child, which still
    // scores against index-only statistics (a known gap documented at the union).
    let mixed_scores: HashMap<i32, f32> = mixed.into_iter().collect();
    for id in [3, 5] {
        let want = expected_scores[&id];
        let got = mixed_scores[&id];
        assert!(
            (got - want).abs() < 1e-3,
            "id {id} after delete: scan={got}, brute force={want}"
        );
    }

    // Indexing the appended fragment must leave those scores untouched, and the
    // plan must collapse back to a single indexed scan.
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query()))
        .unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("CombinedFieldsQuery"),
        "expected an indexed combined-fields scan:\n{plan}"
    );
    assert!(
        !plan.contains("FlatCombinedFields"),
        "every fragment is indexed but the plan still has a flat child:\n{plan}"
    );

    let optimized = fts_result_id_scores(&dataset, query(), None).await;
    assert_eq!(
        optimized.iter().map(|(id, _)| *id).collect::<HashSet<_>>(),
        live_ids,
        "deleted rows came back after optimize: {optimized:?}"
    );
    // Now that every row is indexed there is a single corpus, so every score has to
    // match the reference, including the rows the mixed plan scored from the index
    // only.
    for (id, score) in optimized {
        let want = expected_scores[&id];
        assert!(
            (score - want).abs() < 1e-3,
            "id {id} after optimize: scan={score}, brute force={want}"
        );
    }
}

#[tokio::test]
async fn test_fts_combined_fields_nested_columns() {
    // Nested target columns: the flat plan projects the struct column from storage,
    // so it calls `ensure_column_alias` once per target column to expose `s.a` and
    // `s.b` as top-level names the exec can resolve. Both aliases survive only
    // because one projection is nested inside the other.
    let params = combined_fields_test_params();
    let a_values = [
        Some("zz zz"),
        Some("zz"),
        Some("aa"),
        Some("zz"),
        Some("aa aa"),
    ];
    let b_values = [
        Some("zz"),
        Some("zz zz"),
        Some("zz"),
        Some("aa aa"),
        Some("aa"),
    ];

    let first = nested_fts_batch(vec![0, 1], a_values[..2].to_vec(), b_values[..2].to_vec());
    let test_uri = TempStrDir::default();
    let mut dataset = write_fts_dataset(&test_uri, first, None).await;
    create_inverted_indices(&mut dataset, &["s.a", "s.b"], &params).await;
    // Rows 0-1 are indexed and match nothing, so the appended rows are the ones
    // returned and the flat path owns every score.
    let second = nested_fts_batch(
        vec![2, 3, 4],
        a_values[2..].to_vec(),
        b_values[2..].to_vec(),
    );
    let schema = second.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![second].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();

    let weights = [2.0f32, 1.0f32];
    let expected = brute_force_bm25f(
        &[
            (
                weights[0],
                a_values.iter().map(|v| v.unwrap_or("")).collect(),
            ),
            (
                weights[1],
                b_values.iter().map(|v| v.unwrap_or("")).collect(),
            ),
        ],
        "aa",
        false,
    );
    let expected_ids: HashSet<u64> = (0..expected.len())
        .filter(|&i| expected[i].is_some())
        .map(|i| i as u64)
        .collect();
    assert_eq!(expected_ids, HashSet::from([2, 3, 4]));

    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(combined_query_over(
        &["s.a", "s.b"],
        "aa",
        Operator::Or,
        Some(weights.to_vec()),
    )))
    .unwrap();
    let plan = scan.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("FlatCombinedFields"),
        "the appended fragment is unindexed, so the nested columns must be aliased \
         for a flat child:\n{plan}"
    );

    let batch = scan.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<UInt64Type>();
    let scores = batch["_score"].as_primitive::<Float32Type>();
    let actual: Vec<(u64, f32)> = (0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i)))
        .collect();
    assert_eq!(
        actual.len(),
        expected_ids.len(),
        "duplicate row: {actual:?}"
    );
    assert_eq!(
        actual.iter().map(|(id, _)| *id).collect::<HashSet<_>>(),
        expected_ids
    );
    for (id, score) in actual {
        let want = expected[id as usize].expect("scan returned an unmatched doc");
        assert!(
            (score - want).abs() < 1e-3,
            "id {id}: scan={score}, brute force={want}"
        );
    }
}

/// Rebuild `index_name`'s single committed segment the way a pre-
/// `INVERTED_ROW_ADDR_DOMAIN_VERSION` writer would have written it: its stored
/// identities are remapped from row addresses back to row ids, and its
/// `index_version` is relabeled down to match. `addr_to_row_id` supplies that
/// remapping for every row whose address differs from its id.
///
/// Unlike the relabel-only pattern the migration guard tests use, the returned
/// segment's contents really are row-id domain, so a query reading it is
/// reading the same bytes an index written before the migration holds.
async fn legacy_row_id_segment(
    ds: &Dataset,
    index_name: &str,
    column: &str,
    addr_to_row_id: HashMap<u64, Option<u64>>,
) -> lance_table::format::IndexMetadata {
    use crate::dataset::index::LanceIndexStoreExt;
    use crate::index::DatasetIndexInternalExt;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::{IndexStore, index_files_to_table};

    let meta = ds.load_index_by_name(index_name).await.unwrap().unwrap();
    let index = ds
        .open_scalar_index(column, &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let uuid = uuid::Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(ds, &uuid).unwrap();
    let created = index
        .remap(&RowAddrRemap::direct(addr_to_row_id), &store)
        .await
        .unwrap();
    // The remap inherits the source segment's identity column along with its
    // version; relabelling to 3 also means naming that version's column, or
    // the segment is rejected at load for contradicting itself.
    crate::utils::test::rewrite_fts_docs_to_row_id_column(ds, &uuid)
        .await
        .unwrap();
    // The rewrite changed the files, so refresh their recorded sizes.
    lance_table::format::IndexMetadata {
        uuid,
        index_version: 3,
        index_details: Some(Arc::new(created.index_details)),
        files: Some(index_files_to_table(
            store.list_files_with_sizes().await.unwrap(),
        )),
        ..meta
    }
}

/// Two fragments of two rows each under stable row ids, both text columns
/// indexed. Row id 2 lives at the head of fragment 1, so its row address
/// (`1 << 32`) differs from its row id -- the gap the identity domain has to
/// agree about.
async fn two_fragment_domain_fixture(dir: &TempStrDir) -> Dataset {
    let mut ds = write_fts_dataset(
        dir,
        combined_fields_batch(
            vec![0, 1, 2, 3],
            vec!["other", "other", "alpha", "other"],
            vec!["other", "other", "beta", "other"],
        ),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;
    ds
}

/// The second fragment's address -> row id remapping for the fixture above.
fn second_fragment_addr_to_row_id() -> HashMap<u64, Option<u64>> {
    HashMap::from([(1u64 << 32, Some(2)), ((1u64 << 32) | 1, Some(3))])
}

async fn fts_query_error(ds: &Dataset, query: FtsQuery) -> String {
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(Some(10), None)
        .unwrap()
        .try_into_batch()
        .await;
    match result {
        Ok(batch) => panic!(
            "expected a mixed-domain query to be rejected, got {} rows",
            batch.num_rows()
        ),
        Err(err) => err.to_string(),
    }
}

/// Rebuilding one column's FTS index after the row-address migration leaves
/// its sibling column on the older domain. The whole FTS path ranks and pages
/// on the identifier the postings store, so a row-id-domain segment cannot
/// answer at all under stable row ids -- and a multi-column query merges two
/// columns' postings on that identifier alone, so row id `2` from one index and
/// row address `1 << 32` from the other would score as two unrelated documents
/// and an AND query would silently return nothing. Both query shapes that span
/// columns have to reject the stale index instead.
#[rstest]
#[case::combined_fields(false)]
#[case::cross_column_compound(true)]
#[tokio::test]
async fn test_fts_mixed_domain_across_columns_is_rejected(#[case] compound: bool) {
    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    let legacy =
        legacy_row_id_segment(&ds, "title_idx", "title", second_fragment_addr_to_row_id()).await;
    ds.commit_existing_index_segments("title_idx", "title", vec![legacy])
        .await
        .unwrap();

    let query = if compound {
        use lance_index::scalar::inverted::query::{BooleanQuery, Occur};
        BooleanQuery::new([
            (
                Occur::Must,
                MatchQuery::new("alpha".into())
                    .with_column(Some("title".into()))
                    .into(),
            ),
            (
                Occur::Must,
                MatchQuery::new("beta".into())
                    .with_column(Some("body".into()))
                    .into(),
            ),
        ])
        .into()
    } else {
        combined_query("alpha beta", Operator::And)
    };

    let err = fts_query_error(&ds, query).await;
    assert!(err.contains("stores row ids"), "unexpected error: {err}");
    assert!(
        err.contains("title_idx"),
        "error should name the index to rebuild: {err}"
    );
    assert!(
        err.contains("create_index"),
        "error should say how to fix it: {err}"
    );
}

/// **Legacy.** An index written wholly before the row-address migration still
/// answers queries on a dataset with stable row ids: its hits are translated
/// from row ids to row addresses once they are selected, which is bounded by
/// the search's limit rather than the match set.
///
/// The fixture is two fragments with stable row ids on purpose: on one
/// fragment, or without stable row ids, a row id *is* a row address and there
/// would be no translation to exercise. Row id 2 is the only "alpha", and it
/// lives in the second fragment, whose address (`1 << 32`) differs from its row
/// id -- so a plan that skipped the translation would fetch the wrong row.
#[tokio::test]
async fn test_fts_row_id_domain_segment_is_queryable_under_stable_row_ids() {
    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    let legacy =
        legacy_row_id_segment(&ds, "title_idx", "title", second_fragment_addr_to_row_id()).await;
    ds.commit_existing_index_segments("title_idx", "title", vec![legacy])
        .await
        .unwrap();

    let query: FtsQuery = MatchQuery::new("alpha".into())
        .with_column(Some("title".into()))
        .into();
    let batch = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(Some(10), None)
        .unwrap()
        .try_into_batch()
        .await
        .expect("a wholly row-id-domain index should still answer queries");
    let ids = batch["id"]
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    assert_eq!(ids, vec![2]);
}

/// Paging a tie over a *legacy* index has to visit each row once, the same as
/// over an address-domain one.
///
/// A legacy segment cuts its top-k on the row ids it stores, and its hits are
/// converted to addresses before they leave the node, so the order it selected
/// in is not the order the plan sorts by. Without tie completion and the
/// address re-rank, widening a page admits a hit that sorts ahead of one
/// already returned: the four tied rows below came back as `[0, 0, 0, 3]`.
///
/// The update moves row id 0's address to the end while leaving its row id
/// first, which is what pulls the two orders apart; the appended fourth row
/// gives the plan a flat arm to merge against the indexed one.
#[rstest]
#[case::combined_fields(false)]
#[case::multi_match(true)]
#[tokio::test]
async fn test_fts_legacy_segment_tie_pagination_visits_each_row_once(#[case] multi_match: bool) {
    let dir = TempStrDir::default();
    let ds = write_fts_dataset(
        &dir,
        combined_fields_batch(vec![0, 1, 2], vec!["alpha"; 3], vec!["beta"; 3]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await;
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("title", "'alpha'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();
    let params = combined_fields_test_params().format_version(InvertedListFormatVersion::V3);
    create_inverted_indices(&mut ds, &["title", "body"], &params).await;

    // Remap each column's index back into the row ids it would have stored
    // before `INVERTED_ROW_ADDR_DOMAIN_VERSION`.
    let batch = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let addrs = batch[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
    let row_ids = batch[ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
    let mapping: HashMap<u64, Option<u64>> = (0..batch.num_rows())
        .map(|row| (addrs.value(row), Some(row_ids.value(row))))
        .collect();
    assert!(
        mapping.iter().any(|(addr, id)| Some(*addr) != *id),
        "the fixture must make at least one address differ from its row id, \
         or the two orders cannot disagree and this proves nothing"
    );
    for column in ["title", "body"] {
        let name = format!("{column}_idx");
        let legacy = legacy_row_id_segment(&ds, &name, column, mapping.clone()).await;
        ds.commit_existing_index_segments(&name, column, vec![legacy])
            .await
            .unwrap();
    }

    let ds = append_fts_dataset(
        &dir,
        combined_fields_batch(vec![3], vec!["alpha"], vec!["beta"]),
        None,
    )
    .await;
    let query: FtsQuery = if multi_match {
        MultiMatchQuery::try_new("alpha".into(), vec!["title".into(), "body".into()])
            .unwrap()
            .into()
    } else {
        combined_query("alpha beta", Operator::And)
    };
    assert_tied_pages_visit_each_row_once(&ds, query, 4, "legacy stored row IDs").await;
}

/// Make every target column of the two-fragment fixture a legacy row-id-domain
/// segment. Each column's index is replaced in place, so a query spanning them
/// sees one agreed (legacy) domain rather than a mixed one.
async fn commit_legacy_segments_for(ds: &mut Dataset, columns: &[&str]) {
    for column in columns {
        let index_name = format!("{column}_idx");
        let legacy =
            legacy_row_id_segment(ds, &index_name, column, second_fragment_addr_to_row_id()).await;
        ds.commit_existing_index_segments(&index_name, column, vec![legacy])
            .await
            .unwrap();
    }
}

/// A `combined_fields` query over legacy segments has to leave the node in the
/// row addresses the plan fetches by.
///
/// `combined_fields_search` returns the identifiers its segments store, which
/// for a legacy index are row ids. Emitting those under `FTS_SCHEMA`'s
/// `_rowaddr` would have the take read row id 2 as a physical address, and the
/// only matching row -- which lives at `1 << 32` -- would vanish.
#[tokio::test]
async fn test_fts_combined_fields_legacy_segments_return_their_rows() {
    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    commit_legacy_segments_for(&mut ds, &["title", "body"]).await;

    let hits =
        fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), Some(10)).await;
    assert_eq!(
        hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![2],
        "a legacy combined_fields query lost its only matching row"
    );
}

/// The WAND exactness certificate must not convert a legacy segment's hits on
/// its own: every outcome of that branch leaves through the node's single
/// conversion boundary, and converting twice looks a row address up as a row
/// id and drops the hit.
#[tokio::test]
async fn test_fts_multi_match_legacy_segments_return_their_rows() {
    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    commit_legacy_segments_for(&mut ds, &["title", "body"]).await;

    let query: FtsQuery =
        MultiMatchQuery::try_new("alpha".into(), vec!["title".into(), "body".into()])
            .unwrap()
            .into();
    // Bounded, so the certificate path runs; it is the path that used to
    // convert early.
    let hits = fts_result_id_scores(&ds, query, Some(1)).await;
    assert_eq!(
        hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![2],
        "a bounded legacy MultiMatch query lost its only matching row"
    );
}

/// An overlay that rewrites a row with the same text must not move anyone's
/// score: the index subtracts the row's pre-overlay statistics and the flat arm
/// folds its current ones back in, so it counts once either way.
///
/// The subtraction set reaches a legacy index in the row ids it stores. Handing
/// it row addresses instead would miss every lookup, subtract nothing, and
/// leave the flat arm's copy double-counted.
#[tokio::test]
async fn test_fts_combined_fields_legacy_overlay_stats_subtract_once() {
    use super::dataset_overlay_index_masking::commit_overlay;
    use lance_table::format::overlay::OverlayCoverage;

    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    let before = fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), None).await;
    commit_legacy_segments_for(&mut ds, &["title", "body"]).await;

    // Fragment 1, row offset 0 (id = 2): rewritten with the text it already
    // has. Fields 1 and 2 are `title` and `body`.
    let ds = commit_overlay(
        ds,
        "legacy_same_value_overlay",
        1,
        &[1, 2],
        OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0])),
        vec![
            Arc::new(StringArray::from(vec!["alpha"])),
            Arc::new(StringArray::from(vec!["beta"])),
        ],
    )
    .await;

    let after = fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), None).await;
    assert_eq!(
        after, before,
        "an overlay that changed no searchable value moved the BM25F scores"
    );
}

/// Even when intervening metadata commits exceed the legacy provenance history
/// lookup budget and conservatively withdraw a legacy FTS segment's fragment,
/// `combined_fields` must preserve exact BM25F corpus accounting (never
/// double-counting the withdrawn fragment between immutable index stats and
/// flat stats).
#[tokio::test]
async fn test_fts_combined_fields_legacy_overlay_beyond_history_budget_preserves_scores() {
    use super::dataset_overlay_index_masking::commit_overlay;
    use lance_table::format::overlay::OverlayCoverage;

    let dir = TempStrDir::default();
    let mut ds = two_fragment_domain_fixture(&dir).await;
    let before = fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), None).await;
    commit_legacy_segments_for(&mut ds, &["title", "body"]).await;

    // Exceed the Step 5 prefix walk budget (64 versions) with harmless config updates.
    for step in 0..70 {
        let value = step.to_string();
        ds.update_config([("test_budget_step", value.as_str())])
            .await
            .unwrap();
    }

    let ds = commit_overlay(
        ds,
        "legacy_same_value_overlay_beyond_budget",
        1,
        &[1, 2],
        OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0])),
        vec![
            Arc::new(StringArray::from(vec!["alpha"])),
            Arc::new(StringArray::from(vec!["beta"])),
        ],
    )
    .await;

    let after = fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), None).await;
    assert_eq!(
        after, before,
        "a same-value overlay beyond the history lookup budget moved the BM25F scores"
    );
}

/// Selecting a fragment subset with `with_fragments` under `!fast_search` still
/// scores against the whole corpus, so overlay-stale rows outside the selection
/// must be taken by `corpus_scanner` to replace their subtracted index stats.
/// Otherwise those rows vanish from `docCount'`/`avgdl'`/`docFreq'` and can flip
/// the ranking of hits inside the selected fragment.
#[rstest]
#[case::outside_title_only(false, &[1])]
#[case::outside_both_columns(false, &[1, 2])]
#[case::target_and_outside(true, &[1, 2])]
#[tokio::test]
async fn test_fts_combined_fields_with_fragments_keeps_outside_overlay_stale_stats(
    #[case] overlay_target: bool,
    #[case] outside_fields: &[i32],
) {
    use super::dataset_overlay_index_masking::commit_overlay;
    use lance_table::format::overlay::OverlayCoverage;

    let dir = TempStrDir::default();
    let mut ds = write_fts_dataset(
        &dir,
        combined_fields_batch(
            vec![0, 1, 2],
            vec!["rust rust", "java", "rust"],
            vec!["x", "x", "x"],
        ),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    assert_eq!(ds.get_fragments().len(), 2);
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;

    let target_fragment = ds.get_fragments()[0].metadata().clone();
    let query = combined_query("rust java", Operator::Or);
    let scan_target = |dataset: Dataset, target: lance_table::format::Fragment| {
        let query = query.clone();
        async move {
            let mut scanner = dataset.scan();
            scanner
                .project(&["id"])
                .unwrap()
                .with_fragments(vec![target])
                .full_text_search(FullTextSearchQuery::new_query(query))
                .unwrap();
            let batch = scanner.try_into_batch().await.unwrap();
            let ids = batch["id"].as_primitive::<Int32Type>();
            let scores = batch["_score"].as_primitive::<Float32Type>();
            (0..batch.num_rows())
                .map(|i| (ids.value(i), scores.value(i)))
                .collect::<Vec<_>>()
        }
    };

    let before = scan_target(ds.clone(), target_fragment.clone()).await;
    assert_eq!(
        before.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec![1, 0],
        "expected rare term 'java' (id=1) to outrank repeated 'rust' (id=0): {before:?}"
    );

    let outside_columns: Vec<ArrayRef> = outside_fields
        .iter()
        .map(|field_id| match field_id {
            1 => Arc::new(StringArray::from(vec!["rust"])) as ArrayRef,
            2 => Arc::new(StringArray::from(vec!["x"])) as ArrayRef,
            other => panic!("unexpected field id {other}"),
        })
        .collect();
    let mut ds = commit_overlay(
        ds,
        "outside_same_value_overlay",
        1,
        outside_fields,
        OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0])),
        outside_columns,
    )
    .await;
    if overlay_target {
        ds = commit_overlay(
            ds,
            "target_same_value_overlay",
            0,
            &[1, 2],
            OverlayCoverage::dense(roaring::RoaringBitmap::from_iter([0])),
            vec![
                Arc::new(StringArray::from(vec!["rust rust"])),
                Arc::new(StringArray::from(vec!["x"])),
            ],
        )
        .await;
    }

    let target_fragment = ds.get_fragments()[0].metadata().clone();
    let after = scan_target(ds, target_fragment).await;
    assert_eq!(
        after, before,
        "an overlay outside with_fragments moved BM25F scores/ranking"
    );
}

/// `optimize_indices` refuses to merge segments whose domains disagree. This
/// pins the other half: publishing one named index that holds both is refused
/// at commit time too, so a mixed *within-index* set is not a state Lance's
/// own writer can leave behind for a reader to puzzle over.
#[tokio::test]
async fn test_fts_mixed_domain_within_one_index_is_rejected_at_commit() {
    let dir = TempStrDir::default();
    let ds = two_fragment_domain_fixture(&dir).await;
    let current = ds.load_index_by_name("title_idx").await.unwrap().unwrap();
    let legacy =
        legacy_row_id_segment(&ds, "title_idx", "title", second_fragment_addr_to_row_id()).await;

    // Segments in one index must cover disjoint fragments, so split the
    // fixture's two fragments between the address-domain original and the
    // row-id-domain copy.
    let address_segment = lance_table::format::IndexMetadata {
        fragment_bitmap: Some(roaring::RoaringBitmap::from_iter([0u32])),
        ..current
    };
    let row_id_segment = lance_table::format::IndexMetadata {
        fragment_bitmap: Some(roaring::RoaringBitmap::from_iter([1u32])),
        ..legacy
    };
    let mut ds = ds;
    let error = ds
        .commit_existing_index_segments("title_idx", "title", vec![address_segment, row_id_segment])
        .await
        .expect_err("a mixed-domain index should not be committable");
    assert!(
        error.to_string().contains("mixes row-ID and row-address"),
        "unexpected error: {error}"
    );
}

#[rstest]
#[case::single_segment(false)]
#[case::multiple_partitions_and_segments(true)]
#[tokio::test]
async fn covering_match_pages_preserve_tied_rows_across_projections(
    #[values(false, true)] stable_row_ids: bool,
    #[case] multiple_segments: bool,
) -> crate::Result<()> {
    use crate::index::scalar::{load_segments, open_inverted_index_partitions};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::inverted::DocumentGranularity;

    let dir = TempStrDir::default();
    let first_rows: usize = if multiple_segments { 128 } else { 2 };
    let total = first_rows + if multiple_segments { 2 } else { 0 };
    let is_hit = |row: usize| !multiple_segments || row.is_multiple_of(16) || row >= first_rows - 1;
    // The first fragment has 128 * 64 distinct filler terms. Their 256-byte
    // prefixes alone occupy 2 MiB in the builder's token buffer, so the single
    // 1 MiB worker must flush between the first and last tied hits.
    let prefix = "x".repeat(256);
    let titles: Vec<_> = (0..total)
        .map(|row| {
            let mut title = if is_hit(row) { "needle" } else { "absent" }.to_owned();
            if multiple_segments {
                use std::fmt::Write;
                for term in 0..64 {
                    write!(title, " {prefix}{row:03}x{term:02}").unwrap();
                }
            }
            title
        })
        .collect();
    let batch = combined_fields_batch(
        (10..10 + total as i32).collect(),
        titles.iter().map(String::as_str).collect(),
        vec!["extra"; total],
    );
    let mut ds = write_fts_dataset(
        &dir,
        batch.slice(0, first_rows),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await;
    let params = combined_fields_test_params()
        .num_workers(1)
        .memory_limit_mb(1)
        .with_covering_columns(vec!["id".into()]);
    create_inverted_indices(&mut ds, &["title"], &params).await;
    if multiple_segments {
        let first = load_segments(&ds, "title", DocumentGranularity::Row)
            .await?
            .unwrap();
        let [first] = first.as_slice() else {
            panic!("expected one initial segment")
        };
        let index =
            open_inverted_index_partitions(&ds, "title", &first.uuid, None, &NoOpMetricsCollector)
                .await?;
        let partitions = index.partition_ids();
        assert!(
            partitions.len() > 1,
            "expected multiple partitions, got {partitions:?}"
        );
        ds = append_fts_dataset(&dir, batch.slice(first_rows, total - first_rows), None).await;
        ds.optimize_indices(&OptimizeOptions::append()).await?;
        assert_eq!(
            load_segments(&ds, "title", DocumentGranularity::Row)
                .await?
                .unwrap()
                .len(),
            2
        );
    }
    // Exercise both a fixed candidate set and a top-k that grows with the page offset.
    let query = FullTextSearchQuery::new("needle".into())
        .with_column("title".into())?
        .limit((!multiple_segments).then_some(2));
    let page = async |offset, covered| -> crate::Result<_> {
        let fields: &[&str] = if covered {
            &["id", "_score"]
        } else {
            &["id", "body", "_score"]
        };
        let mut scan = ds.scan();
        scan.full_text_search(query.clone())?
            .project(fields)?
            .with_row_id()
            .limit(Some(1), Some(offset))?;
        let plan = scan.explain_plan(false).await?;
        assert_eq!(plan.contains("FtsCoveringExec"), covered, "{plan}");
        let batch = scan.try_into_batch().await?;
        assert_eq!(batch.num_rows(), 1);
        Ok((
            batch[ROW_ID].as_primitive::<UInt64Type>().value(0),
            batch["id"].as_primitive::<Int32Type>().value(0),
            batch["_score"]
                .as_primitive::<Float32Type>()
                .value(0)
                .to_bits(),
        ))
    };
    let expected: Vec<_> = (0..total)
        .filter(|&row| is_hit(row))
        .map(|row| {
            let row_id = if row >= first_rows && !stable_row_ids {
                (1u64 << 32) + (row - first_rows) as u64
            } else {
                row as u64
            };
            (row_id, 10 + row as i32)
        })
        .collect();
    let mut rows = Vec::new();
    let mut score_bits = None;
    for offset in 0..expected.len() {
        let ordinary = page(offset as i64, false).await?;
        let covering = page(offset as i64, true).await?;
        assert_eq!(covering, ordinary, "offset {offset}");
        let (row_id, payload, score) = if offset.is_multiple_of(2) {
            covering
        } else {
            ordinary
        };
        assert_eq!(
            *score_bits.get_or_insert(score),
            score,
            "expected a score tie"
        );
        rows.push((row_id, payload));
    }
    rows.sort_unstable();
    assert_eq!(rows, expected);
    let mut scan = ds.scan();
    scan.full_text_search(query)?
        .project(&["id"])?
        .limit(Some(expected.len() as i64), None)?;
    let metrics = scan.analyze_plan().await?;
    assert!(metrics.contains("covering_take_rows=0"), "{metrics}");
    Ok(())
}

/// The same pagination guarantee for a large tie. Equal scores across many
/// short documents are an ordinary FTS case, not a corner one, so the
/// guarantee cannot rest on holding a bounded number of tied candidates: 131
/// identical rows would exceed any fixed margin. It holds instead because
/// top-k selection and the plan's sort rank on the same identifier, so no tie
/// group has to be held at all.
#[rstest]
#[case::small_tie(8, 1.0)]
#[case::large_tie(131, 1.0)]
#[case::large_tie_zero_boost(131, 0.0)]
#[tokio::test]
async fn test_fts_combined_fields_tied_pagination_completes_large_ties(
    #[case] rows: i32,
    #[case] boost: f32,
) {
    let dir = TempStrDir::default();
    let ds = write_fts_dataset(
        &dir,
        combined_fields_batch(
            (0..rows).collect(),
            vec!["alpha"; rows as usize],
            vec!["beta"; rows as usize],
        ),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await;
    // Moves row id 0's address behind every other row's, while its row id
    // still sorts first.
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("title", "'alpha'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;
    let ds = append_fts_dataset(
        &dir,
        combined_fields_batch(vec![rows], vec!["alpha"], vec!["beta"]),
        None,
    )
    .await;

    let query: FtsQuery =
        CombinedFieldsQuery::try_new("alpha beta".into(), vec!["title".into(), "body".into()])
            .unwrap()
            .with_operator(Operator::And)
            .try_with_boost(boost)
            .unwrap()
            .into();
    if boost == 0.0 {
        // A zero boost scores every match 0.0, so the tie spans the whole match
        // set and the order rests entirely on the ranked identifier.
        for (id, score) in fts_result_id_scores(&ds, query.clone(), Some(i64::from(rows) + 1)).await
        {
            assert_eq!(
                score.to_bits(),
                0.0_f32.to_bits(),
                "row {id} scored {score} under a zero boost"
            );
        }
    }

    // Page through every matching row, not just the first few: a tie that
    // straddles the cutoff is only visible at the page boundary it crosses.
    assert_tied_pages_visit_each_row_once(
        &ds,
        query,
        i64::from(rows) + 1,
        &format!("{rows}-row tie, boost {boost}"),
    )
    .await;
}

/// Paging a tie on a dataset whose row ids and row addresses deliberately
/// disagree: the update below rewrites row id 0 into a new fragment, so its
/// address sorts after row id 1's while its row id still sorts before. A
/// single-fragment fixture would pass under either domain and prove nothing.
#[tokio::test]
async fn test_fts_combined_fields_tied_pagination_visits_each_row_once() {
    let dir = TempStrDir::default();
    let ds = write_fts_dataset(
        &dir,
        combined_fields_batch(vec![0, 1], vec!["alpha", "alpha"], vec!["beta", "beta"]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await;
    // Rewrites row id 0 into a new fragment, so its address now sorts after
    // row id 1's while its row id still sorts before.
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("title", "'alpha'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;
    let ds = append_fts_dataset(
        &dir,
        combined_fields_batch(vec![2], vec!["alpha"], vec!["beta"]),
        None,
    )
    .await;

    assert_tied_pages_visit_each_row_once(
        &ds,
        combined_query("alpha beta", Operator::And),
        3,
        "moved row address",
    )
    .await;

    // The same three rows come back whichever order they are in, so a reader
    // that pages the whole tie sees the whole tie.
    let all = fts_result_id_scores(&ds, combined_query("alpha beta", Operator::And), Some(10))
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect::<HashSet<_>>();
    assert_eq!(all, HashSet::from([0, 1, 2]));
}

/// The same large-tie guarantee for the query shapes that do not go through
/// `combined_fields`: a cross-column MUST query, a single-column boolean, and
/// a bare Match. Each reaches a different collector, so each needs its own
/// check that selection and the sort above it rank on the same identifier.
#[rstest]
#[case::cross_column_must(true, false)]
#[case::single_column_boolean(false, true)]
#[case::bare_match(false, false)]
#[tokio::test]
async fn test_fts_large_tie_pagination_across_query_shapes(
    #[case] cross_column: bool,
    #[case] single_boolean: bool,
) {
    use lance_index::scalar::inverted::query::{BooleanQuery, Occur};
    let dir = TempStrDir::default();
    let ds = write_fts_dataset(
        &dir,
        combined_fields_batch((0..131).collect(), vec!["alpha"; 131], vec!["beta"; 131]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await;
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("title", "'alpha'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;

    let title: FtsQuery = MatchQuery::new("alpha".into())
        .with_column(Some("title".into()))
        .into();
    let query: FtsQuery = if cross_column {
        BooleanQuery::new([
            (Occur::Must, title),
            (
                Occur::Must,
                MatchQuery::new("beta".into())
                    .with_column(Some("body".into()))
                    .into(),
            ),
        ])
        .into()
    } else if single_boolean {
        BooleanQuery::new([(Occur::Must, title.clone()), (Occur::Should, title)]).into()
    } else {
        title
    };
    assert_tied_pages_visit_each_row_once(&ds, query, 131, "131-row tie").await;
}

/// Every row here ties on score, so the plan's second sort key alone decides
/// the order -- and that key is now `_rowaddr`, the identifier the postings
/// store and selection cuts on, not `_rowid`.
///
/// The update below rewrites row id 0, which moves its address to the end
/// without touching its score, so the two orders genuinely disagree: paging
/// visits it last rather than first. What the test pins is that paging follows
/// one total order and visits each row once, whichever order that is, so the
/// expected ids are read back in address order rather than assumed.
#[tokio::test]
async fn test_fts_v3_multi_match_tie_pagination_follows_row_addr_order() {
    let dir = TempStrDir::default();
    let ds = write_fts_dataset(
        &dir,
        combined_fields_batch((0..300).collect(), vec!["alpha"; 300], vec!["beta"; 300]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await;
    // Move row id 0 to the end of address order without changing its score.
    let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 0")
        .unwrap()
        .set("title", "'alpha'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();
    let params = combined_fields_test_params().format_version(InvertedListFormatVersion::V3);
    create_inverted_indices(&mut ds, &["title", "body"], &params).await;

    let query =
        MultiMatchQuery::try_new("alpha".into(), vec!["title".into(), "body".into()]).unwrap();
    // Exercise page depths where a bounded WAND completion can or cannot see
    // the whole tie before truncating its candidates.
    let offsets = [0u32, 1, 2, 170, 171, 172];

    // The ids of every row, in ascending `_rowaddr` -- the order the paged
    // scan has to walk.
    let by_address = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let mut address_order: Vec<(u64, i32)> = {
        let addrs = by_address[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
        let ids = by_address["id"].as_primitive::<Int32Type>();
        (0..by_address.num_rows())
            .map(|row| (addrs.value(row), ids.value(row)))
            .collect()
    };
    address_order.sort_unstable();
    let expected: Vec<i32> = offsets
        .iter()
        .map(|offset| address_order[*offset as usize].1)
        .collect();
    // The update really did pull the two orders apart; without that this test
    // would pass whether or not paging keyed on the address.
    assert_ne!(
        expected,
        offsets
            .iter()
            .map(|offset| *offset as i32)
            .collect::<Vec<_>>(),
        "row-id order and address order agree, so this fixture proves nothing"
    );

    let mut pages = Vec::with_capacity(offsets.len());
    for offset in offsets {
        let batch = ds
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query.clone().into()))
            .unwrap()
            .limit(Some(1), Some(i64::from(offset)))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1, "page at offset {offset}");
        pages.push(batch["id"].as_primitive::<Int32Type>().value(0));
    }
    assert_eq!(pages, expected);
}

/// The identity column in `docs.lance` has to be named for the domain the
/// segment is committed with: `_rowaddr` when it keeps
/// `INVERTED_ROW_ADDR_DOMAIN_VERSION`, `_rowid` when `build_scalar_index`
/// relabels it down for older readers. The reader resolves whichever name is
/// present, so only an assertion on the written file catches a build path that
/// was never told which to write.
#[rstest]
#[case::stable_row_ids(true, "_rowaddr")]
#[case::without_stable_row_ids(false, "_rowid")]
#[tokio::test]
async fn test_fts_docs_identity_column_matches_index_version(
    #[case] stable_row_ids: bool,
    #[case] expected_column: &str,
) {
    use crate::dataset::index::LanceIndexStoreExt;
    use lance_index::scalar::IndexStore;
    use lance_index::scalar::lance_format::LanceIndexStore;

    let dir = TempStrDir::default();
    let mut ds = write_fts_dataset(
        &dir,
        combined_fields_batch(vec![0, 1, 2, 3], vec!["alpha"; 4], vec!["beta"; 4]),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut ds, &["title"], &combined_fields_test_params()).await;

    let meta = ds.load_index_by_name("title_idx").await.unwrap().unwrap();
    // With stable row ids the segment keeps the row-address-domain version;
    // without them `build_scalar_index` relabels it down to whichever legacy
    // version its posting format implies.
    assert_eq!(
        meta.results_are_row_addrs(),
        stable_row_ids,
        "index_version {} does not match the expected domain",
        meta.index_version
    );

    // Read the committed docs file's schema straight off disk.
    let store = LanceIndexStore::from_dataset_for_existing(&ds, &meta)
        .await
        .unwrap();
    let mut docs = None;
    let mut tried = Vec::new();
    for id in 0..4u64 {
        for candidate in [format!("part_{id}_docs.lance"), "docs.lance".to_string()] {
            match store.open_index_file(&candidate).await {
                Ok(reader) => {
                    docs = Some(reader);
                    break;
                }
                Err(err) => tried.push(format!("{candidate}: {err}")),
            }
        }
        if docs.is_some() {
            break;
        }
    }
    let docs = docs.unwrap_or_else(|| panic!("no docs file; tried:\n{}", tried.join("\n")));
    let columns = docs
        .schema()
        .fields
        .iter()
        .map(|field| field.name.clone())
        .collect::<Vec<_>>();
    assert!(
        columns.iter().any(|name| name == expected_column),
        "docs.lance for index_version {} must name its identity column \
         {expected_column}, got {columns:?}",
        meta.index_version
    );
    let unexpected = if expected_column == "_rowaddr" {
        "_rowid"
    } else {
        "_rowaddr"
    };
    assert!(
        !columns.iter().any(|name| name == unexpected),
        "docs.lance must not also carry {unexpected}: {columns:?}"
    );

    // Optimizing rewrites the segment but keeps its version, so the column has
    // to survive a merge too.
    ds.append(
        RecordBatchIterator::new(
            vec![Ok(combined_fields_batch(
                vec![4, 5],
                vec!["alpha"; 2],
                vec!["beta"; 2],
            ))],
            combined_fields_batch(vec![4], vec!["alpha"], vec!["beta"]).schema(),
        ),
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let merged = ds.load_index_by_name("title_idx").await.unwrap().unwrap();
    let merged_store = LanceIndexStore::from_dataset_for_existing(&ds, &merged)
        .await
        .unwrap();
    let mut merged_docs = None;
    for id in 0..6u64 {
        if let Ok(reader) = merged_store
            .open_index_file(&format!("part_{id}_docs.lance"))
            .await
        {
            merged_docs = Some(reader);
            break;
        }
    }
    let merged_columns = merged_docs
        .expect("merged index must have a docs file")
        .schema()
        .fields
        .iter()
        .map(|field| field.name.clone())
        .collect::<Vec<_>>();
    assert!(
        merged_columns.iter().any(|name| name == expected_column)
            && !merged_columns.iter().any(|name| name == unexpected),
        "a merge must keep the identity column name, got {merged_columns:?} \
         (merged index_version {}, addr-domain {})",
        merged.index_version,
        merged.results_are_row_addrs()
    );

    // And the index still answers, read back through the resolved name.
    let ids = fts_result_ids(
        &ds,
        MatchQuery::new("alpha".into())
            .with_column(Some("title".into()))
            .into(),
    )
    .await;
    assert_eq!(unique_ids(ids), HashSet::from([0, 1, 2, 3, 4, 5]));
}

/// Without stable row ids a logical row id *is* a physical row address, so a
/// whole-fragment (`Full`) allow or block mask is a legitimate shape rather
/// than the mislabelled one `translate_row_id_treemap_to_row_addrs` reports.
/// Forcing it through translation regressed these queries, which pass on the
/// base commit.
#[rstest]
#[case::allow_list(true)]
#[case::block_list(false)]
#[tokio::test]
async fn test_fts_whole_fragment_mask_without_stable_row_ids(#[case] allow: bool) {
    let dir = TempStrDir::default();
    let mut ds = write_fts_dataset(
        &dir,
        combined_fields_batch(vec![0, 1, 2, 3], vec!["alpha"; 4], vec!["beta"; 4]),
        Some(WriteParams {
            enable_stable_row_ids: false,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut ds, &["title"], &combined_fields_test_params()).await;

    // A mask naming whole fragments, not individual rows.
    let mut fragments = RowAddrTreeMap::new();
    fragments.insert_fragment(0);
    let mask = if allow {
        RowAddrMask::from_allowed(fragments)
    } else {
        RowAddrMask::from_block(fragments)
    };

    let mut scan = ds.scan();
    scan.project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            MatchQuery::new("alpha".into())
                .with_column(Some("title".into()))
                .into(),
        ))
        .unwrap()
        .with_row_id_prefilter(mask);
    let batch = scan
        .try_into_batch()
        .await
        .expect("a whole-fragment mask must not fail the query");
    let ids = batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    // Fragment 0 holds ids 0 and 1 (two rows per file).
    let expected: HashSet<i32> = if allow {
        HashSet::from([0, 1])
    } else {
        HashSet::from([2, 3])
    };
    assert_eq!(ids, expected);
}

/// `HybridCompoundQueryExec` merges an indexed arm with a residual one, each
/// holding up to `k` rows, so its own truncation is the only thing bounding the
/// result when there is no outer scanner limit: without it a `k = 1` query
/// returns both arms' candidates.
#[tokio::test]
async fn test_fts_hybrid_compound_respects_requested_limit() {
    use lance_index::scalar::inverted::query::{BooleanQuery, Occur};

    let dir = TempStrDir::default();
    let mut ds = write_fts_dataset(
        &dir,
        combined_fields_batch((0..40).collect(), vec!["alpha"; 40], vec!["beta"; 40]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut ds, &["title", "body"], &combined_fields_test_params()).await;
    // Unindexed rows force the residual side, making this the hybrid plan.
    let ds = append_fts_dataset(
        &dir,
        combined_fields_batch((40..45).collect(), vec!["alpha"; 5], vec!["beta"; 5]),
        None,
    )
    .await;

    let query: FtsQuery = BooleanQuery::new([(
        Occur::Must,
        MatchQuery::new("alpha".into())
            .with_column(Some("title".into()))
            .into(),
    )])
    .into();
    // No outer scanner limit: the FTS node's own `k` is the only bound.
    let batch = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query).limit(Some(1)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch.num_rows(),
        1,
        "a k=1 hybrid query must return one row, got {}",
        batch.num_rows()
    );
}

/// A rewrite keeps its source's `index_version`, so it has to keep the column
/// that version names. `DocSet::load_with_remapping` detected the column but
/// dropped it on the returned set, so a batch-remapped merge wrote `_rowid`
/// while still committing version 4 -- readable only because the reader
/// resolves either name, and unreadable to a strict v4 reader.
#[tokio::test]
async fn test_fts_identity_column_survives_a_batch_remapped_merge() {
    use crate::dataset::index::LanceIndexStoreExt;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use lance_core::cache::LanceCache;
    use lance_index::progress::noop_progress;
    use lance_index::scalar::BatchRowIdRemapper;
    use lance_index::scalar::IndexStore;
    use lance_index::scalar::inverted::{InvertedIndex, InvertedIndexPlugin};
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::registry::ScalarIndexPlugin;

    #[derive(Debug)]
    struct IdentityRemapper;
    #[lance_derive::async_trait]
    impl BatchRowIdRemapper for IdentityRemapper {
        async fn remap_row_ids(&self, ids: &[u64]) -> lance_core::Result<Vec<Option<u64>>> {
            Ok(ids.iter().copied().map(Some).collect())
        }
    }

    /// Every `docs.lance` file an index committed, by name.
    async fn docs_columns(ds: &Dataset, meta: &lance_table::format::IndexMetadata) -> Vec<String> {
        let store = LanceIndexStore::from_dataset_for_existing(ds, meta)
            .await
            .unwrap();
        let mut columns = Vec::new();
        for file in meta
            .files
            .as_ref()
            .expect("committed index records its files")
            .iter()
            .filter(|file| file.path.ends_with("docs.lance"))
        {
            let reader = store.open_index_file(&file.path).await.unwrap();
            columns.extend(reader.schema().fields.iter().map(|f| f.name.clone()));
        }
        columns
    }

    let dir = TempStrDir::default();
    let mut ds = write_fts_dataset(
        &dir,
        combined_fields_batch(vec![0, 1, 2, 3], vec!["alpha"; 4], vec!["beta"; 4]),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await;
    create_inverted_indices(&mut ds, &["title"], &combined_fields_test_params()).await;
    let meta = ds.load_index_by_name("title_idx").await.unwrap().unwrap();
    assert!(
        docs_columns(&ds, &meta)
            .await
            .iter()
            .any(|c| c == "_rowaddr"),
        "the source index should already be _rowaddr"
    );

    // Open through the batch-remapping loader, then rewrite via a merge.
    let store = LanceIndexStore::from_dataset_for_existing(&ds, &meta)
        .await
        .unwrap();
    let opened = InvertedIndexPlugin
        .load_index_with_remapping(
            Arc::new(store),
            meta.index_details.as_ref().unwrap().as_ref(),
            meta.index_version as u32,
            Some(Arc::new(IdentityRemapper)),
            &LanceCache::no_cache(),
        )
        .await
        .unwrap();
    let source = Arc::new(
        opened
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .unwrap()
            .clone(),
    );

    let uuid = uuid::Uuid::new_v4();
    let dest = LanceIndexStore::from_dataset_for_new(&ds, &uuid).unwrap();
    let empty = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("title", DataType::Utf8, false),
        ArrowField::new("_rowaddr", DataType::UInt64, false),
    ]));
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        empty,
        futures::stream::empty(),
    ));
    let created = InvertedIndex::merge_segments(&[source], stream, &dest, &[None], noop_progress())
        .await
        .unwrap();
    assert_eq!(
        created.index_version, 4,
        "the rewrite keeps the source's version"
    );

    let rewritten = lance_table::format::IndexMetadata {
        uuid,
        index_details: Some(Arc::new(created.index_details)),
        files: Some(lance_index::scalar::index_files_to_table(created.files)),
        ..meta
    };
    let columns = docs_columns(&ds, &rewritten).await;
    assert!(
        columns.iter().any(|c| c == "_rowaddr") && !columns.iter().any(|c| c == "_rowid"),
        "a version-4 rewrite must write _rowaddr, got {columns:?}"
    );
}
