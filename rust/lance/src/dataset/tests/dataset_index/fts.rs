// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Full-text matching, phrase queries, and corpus statistics across index coverage levels.

use super::*;
use crate::dataset::tests::dataset_transactions::{assert_results, execute_sql};
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use lance_datafusion::exec::{LanceExecutionOptions, get_session_context};
use lance_select::IndexExprResult;
use std::time::Duration;

#[tokio::test]
async fn test_create_fts_index_with_empty_table() {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "text",
        DataType::Utf8,
        false,
    )]));

    let batches: Vec<RecordBatch> = vec![];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, &test_uri, None)
        .await
        .expect("write dataset");

    let params = InvertedIndexParams::default();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let batch = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("lance".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 0);
}

#[tokio::test]
async fn test_create_fts_index_with_empty_strings() {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "text",
        DataType::Utf8,
        false,
    )]));

    let batches: Vec<RecordBatch> = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(StringArray::from(vec!["", "", ""]))],
        )
        .unwrap(),
    ];
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(reader, &test_uri, None)
        .await
        .expect("write dataset");

    let params = InvertedIndexParams::default();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let batch = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("lance".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 0);
}

#[tokio::test]
async fn test_fts_fuzzy_query() {
    let params = InvertedIndexParams::default();
    let text_col = GenericStringArray::<i32>::from(vec![
        "fa", "fo", "fob", "focus", "foo", "food", "foul", // # spellchecker:disable-line
    ]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            text_col.data_type().to_owned(),
            false,
        )])
        .into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_fuzzy("foo".to_owned(), Some(1)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 4);
    let texts = results["text"]
        .as_string::<i32>()
        .iter()
        .map(|s| s.unwrap().to_owned())
        .collect::<HashSet<_>>();
    assert_eq!(
        texts,
        vec![
            "foo".to_owned(),  // 0 edits
            "fo".to_owned(),   // 1 deletion        # spellchecker:disable-line
            "fob".to_owned(),  // 1 substitution    # spellchecker:disable-line
            "food".to_owned(), // 1 insertion       # spellchecker:disable-line
        ]
        .into_iter()
        .collect::<HashSet<_>>()
    );
}

#[rstest]
#[case::fuzzy(Some(1), false)]
#[case::prefix(Some(0), true)]
#[tokio::test]
async fn test_fts_expanded_scores_and_pages_are_deterministic(
    #[case] fuzziness: Option<u32>,
    #[case] last_as_prefix: bool,
    #[values(0, 1)] indexed_fragments: usize,
) {
    let text = "cat cats cats catt catt catt cata cata cata cata cate cate cate cate cate";
    let fragments = (0..4)
        .map(|fragment| {
            (fragment * 10..(fragment + 1) * 10)
                .map(|id| (id, Some(text)))
                .collect()
        })
        .collect::<Vec<_>>();
    let dataset = restricted_match_dataset(&fragments, indexed_fragments, false).await;
    let query = MatchQuery::new("cat".to_owned())
        .with_column(Some("text".to_owned()))
        .with_fuzziness(fuzziness)
        .with_last_as_prefix(last_as_prefix);
    // All queried rows use flat scoring, including residual fragments when an
    // index exists. The indexed fragment still contributes corpus statistics.
    let mut expected_score = None;
    for _ in 0..4 {
        let mut ids = Vec::with_capacity(30);
        for offset in (0..30).step_by(10) {
            let batch = dataset
                .scan()
                .project(&["id"])
                .unwrap()
                .full_text_search(FullTextSearchQuery::new_query(query.clone().into()))
                .unwrap()
                .prefilter(true)
                .filter("id >= 10")
                .unwrap()
                .limit(Some(10), Some(offset))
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
            for score in batch[SCORE_COL].as_primitive::<Float32Type>().values() {
                assert_eq!(
                    score.to_bits(),
                    *expected_score.get_or_insert(score.to_bits())
                );
            }
        }
        assert_eq!(ids, (10..40).collect::<Vec<_>>());
    }
}

#[tokio::test]
async fn test_fts_on_multiple_columns() {
    let params = InvertedIndexParams::default();
    let title_col =
        GenericStringArray::<i32>::from(vec!["title common", "title hello", "title lance"]);
    let content_col = GenericStringArray::<i32>::from(vec![
        "content world",
        "content database",
        "content common",
    ]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("title", title_col.data_type().to_owned(), false),
            arrow_schema::Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();
    dataset
        .create_index(&["title"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    dataset
        .create_index(&["content"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("title".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("content".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("common".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 2);

    let results = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("common".to_owned())
                .with_column("title".to_owned())
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 1);

    let results = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("common".to_owned())
                .with_column("content".to_owned())
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 1);
}

async fn nested_fts_result_ids(dataset: &Dataset, query: FullTextSearchQuery) -> Vec<u64> {
    let batch = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = batch["id"].as_primitive::<UInt64Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn test_fts_on_nested_fields() {
    let batch = nested_fts_batch(
        vec![0, 1, 2, 3],
        vec![
            Some("lance nested alpha"),
            Some("plain text"),
            None,
            Some("phrase target here"),
        ],
        vec![
            Some("metadata only"),
            Some("database nested beta"),
            Some("lance beta"),
            Some("other"),
        ],
    );
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();

    dataset
        .create_index(
            &["s.a"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["s.b"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    let indexed_fields = indices
        .iter()
        .map(|index| dataset.schema().field_path(index.fields[0]).unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(
        indexed_fields,
        HashSet::from(["s.a".to_string(), "s.b".to_string()])
    );

    let query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new("alpha".to_owned()).with_column(Some("s.a".to_owned())),
    ));
    assert_eq!(nested_fts_result_ids(&dataset, query).await, vec![0]);

    let query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new("beta".to_owned()).with_column(Some("s.b".to_owned())),
    ));
    assert_eq!(nested_fts_result_ids(&dataset, query).await, vec![1, 2]);

    assert_eq!(
        nested_fts_result_ids(&dataset, FullTextSearchQuery::new("lance".to_owned())).await,
        vec![0, 2]
    );

    let query = FullTextSearchQuery::new_query(FtsQuery::MultiMatch(MultiMatchQuery {
        match_queries: vec![
            MatchQuery::new("nested".to_owned()).with_column(Some("s.a".to_owned())),
            MatchQuery::new("nested".to_owned()).with_column(Some("s.b".to_owned())),
        ],
    }));
    assert_eq!(nested_fts_result_ids(&dataset, query).await, vec![0, 1]);

    let query = FullTextSearchQuery::new_query(
        PhraseQuery::new("phrase target".to_owned())
            .with_column(Some("s.a".to_owned()))
            .into(),
    );
    assert_eq!(nested_fts_result_ids(&dataset, query).await, vec![3]);

    let append_batch = nested_fts_batch(
        vec![4, 5],
        vec![Some("fresh lance append"), Some("plain append")],
        vec![Some("other"), Some("fresh beta append")],
    );
    let schema = append_batch.schema();
    let batches = RecordBatchIterator::new(vec![append_batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();

    assert_eq!(
        nested_fts_result_ids(&dataset, FullTextSearchQuery::new("fresh".to_owned())).await,
        vec![4, 5]
    );
}

#[tokio::test]
async fn test_fts_unindexed_data() {
    let params = InvertedIndexParams::default();
    let title_col = StringArray::from(vec!["title hello", "title lance", "title common"]);
    let content_col =
        StringArray::from(vec!["content world", "content database", "content common"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://test.lance", None)
        .await
        .unwrap();
    dataset
        .create_index(&["title"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("title".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);

    // write new data
    let title_col = StringArray::from(vec!["new title"]);
    let content_col = StringArray::from(vec!["new content"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("title".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 4);

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("new".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 1);
}

#[derive(Clone, Copy, Debug)]
enum RestrictedMatchDomain {
    Unrestricted,
    Prefilter,
    IndexedFragment,
    Filter(&'static str),
    Fragments(&'static [usize]),
}

#[derive(Debug, serde::Serialize)]
struct RawMatchCorpus {
    documents: usize,
    total_tokens: usize,
    average_length: f64,
    document_lengths: Vec<usize>,
    document_frequencies: Vec<usize>,
    query_terms: Vec<String>,
}

fn raw_match_oracle(corpus: &[(i32, &str)], query: &str) -> (RawMatchCorpus, Vec<(i32, f64)>) {
    // Derive every statistic from raw strings, without calling a production
    // tokenizer or scorer. Fixture words need no stemming or normalization.
    let documents: Vec<_> = corpus
        .iter()
        .map(|(id, text)| (*id, text.split_whitespace().collect::<Vec<_>>()))
        // Empty analyzed documents do not contribute to BM25 corpus statistics.
        .filter(|(_, tokens)| !tokens.is_empty())
        .collect();
    let query_terms: Vec<_> = query.split_whitespace().map(str::to_owned).collect();
    let document_frequencies: Vec<_> = query_terms
        .iter()
        .map(|term| {
            documents
                .iter()
                .filter(|(_, document)| document.contains(&term.as_str()))
                .count()
        })
        .collect();
    let total_tokens: usize = documents.iter().map(|(_, tokens)| tokens.len()).sum();
    let average_length = if documents.is_empty() {
        0.0
    } else {
        total_tokens as f64 / documents.len() as f64
    };
    let mut scores: Vec<(i32, f64)> = documents
        .iter()
        .filter_map(|(id, document)| {
            let score = query_terms
                .iter()
                .zip(&document_frequencies)
                .filter_map(|(term, document_frequency)| {
                    let frequency = document
                        .iter()
                        .filter(|token| **token == term.as_str())
                        .count() as f64;
                    if frequency == 0.0 {
                        return None;
                    }
                    let inverse_document_frequency =
                        ((documents.len() as f64 - *document_frequency as f64 + 0.5)
                            / (*document_frequency as f64 + 0.5)
                            + 1.0)
                            .ln();
                    Some(
                        inverse_document_frequency * frequency * (1.2 + 1.0)
                            / (frequency
                                + 1.2
                                    * (1.0 - 0.75 + 0.75 * document.len() as f64 / average_length)),
                    )
                })
                .sum::<f64>();
            (score > 0.0).then_some((*id, score))
        })
        .collect();
    scores.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    (
        RawMatchCorpus {
            documents: documents.len(),
            total_tokens,
            average_length,
            document_lengths: documents.iter().map(|(_, tokens)| tokens.len()).collect(),
            document_frequencies,
            query_terms,
        },
        scores,
    )
}

/// A phrase scores as the Match of its terms, so the oracle keeps the Match scores
/// of the rows that hold the terms adjacently and in order.
fn raw_phrase_oracle(corpus: &[(i32, &str)], phrase: &str) -> (RawMatchCorpus, Vec<(i32, f64)>) {
    let terms: Vec<_> = phrase.split_whitespace().collect();
    let (corpus_stats, mut scores) = raw_match_oracle(corpus, phrase);
    scores.retain(|(id, _)| {
        corpus.iter().any(|(row, text)| {
            row == id
                && text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .windows(terms.len())
                    .any(|window| window == terms.as_slice())
        })
    });
    (corpus_stats, scores)
}

#[derive(Debug, serde::Serialize)]
struct RestrictedMatchObservation {
    stage: &'static str,
    limit: Option<i64>,
    plan: std::result::Result<String, String>,
    rows: std::result::Result<Vec<(i32, f32)>, String>,
    scan_stats: Option<serde_json::Value>,
}

async fn restricted_match_observation(
    dataset: &Dataset,
    domain: RestrictedMatchDomain,
    stage: &'static str,
    limit: Option<i64>,
    terms: &str,
) -> RestrictedMatchObservation {
    let query = MatchQuery::new(terms.to_owned())
        .with_column(Some("text".to_owned()))
        .with_fuzziness(Some(0))
        .with_operator(Operator::Or)
        .with_document_granularity(DocumentGranularity::Row);
    restricted_fts_observation(dataset, domain, stage, limit, query.into()).await
}

async fn restricted_fts_observation(
    dataset: &Dataset,
    domain: RestrictedMatchDomain,
    stage: &'static str,
    limit: Option<i64>,
    query: FtsQuery,
) -> RestrictedMatchObservation {
    let collected_stats = Arc::new(Mutex::new(None::<ExecutionSummaryCounts>));
    let stats_setter = collected_stats.clone();
    let mut scanner = dataset.scan();
    scanner
        .scan_stats_callback(Arc::new(move |stats| {
            *stats_setter.lock().unwrap() = Some(stats.clone());
        }))
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(limit, None)
        .unwrap();
    match domain {
        RestrictedMatchDomain::Unrestricted => {}
        RestrictedMatchDomain::Prefilter => {
            scanner.prefilter(true).filter("id < 2").unwrap();
        }
        RestrictedMatchDomain::IndexedFragment => {
            scanner.with_fragments(vec![dataset.get_fragments()[0].clone().into()]);
        }
        RestrictedMatchDomain::Filter(filter) => {
            scanner.prefilter(true).filter(filter).unwrap();
        }
        RestrictedMatchDomain::Fragments(positions) => {
            let fragments = dataset.get_fragments();
            scanner.with_fragments(
                positions
                    .iter()
                    .map(|position| fragments[*position].clone().into())
                    .collect(),
            );
        }
    }
    let plan = tokio::time::timeout(Duration::from_secs(10), scanner.explain_plan(false))
        .await
        .map_err(|_| "restricted Match planning timed out after 10 seconds".to_owned())
        .and_then(|result| result.map_err(|error| error.to_string()));
    let batch = tokio::time::timeout(Duration::from_secs(10), scanner.try_into_batch())
        .await
        .map_err(|_| "restricted Match execution timed out after 10 seconds".to_owned())
        .and_then(|result| result.map_err(|error| error.to_string()));
    let rows = batch.and_then(|batch| {
        let ids = batch
            .column_by_name("id")
            .and_then(|column| column.as_primitive_opt::<Int32Type>())
            .ok_or_else(|| "restricted Match result is missing an Int32 id column".to_owned())?;
        let scores = batch
            .column_by_name(SCORE_COL)
            .and_then(|column| column.as_primitive_opt::<Float32Type>())
            .ok_or_else(|| {
                "restricted Match result is missing a Float32 score column".to_owned()
            })?;
        Ok(ids
            .values()
            .iter()
            .copied()
            .zip(scores.values().iter().copied())
            .collect())
    });
    let scan_stats = collected_stats.lock().unwrap().take().map(|stats| {
        serde_json::json!({
            "iops": stats.iops,
            "requests": stats.requests,
            "bytes_read": stats.bytes_read,
            "all_counts": stats.all_counts,
            "all_times": stats.all_times,
        })
    });
    RestrictedMatchObservation {
        stage,
        limit,
        plan,
        rows,
        scan_stats,
    }
}

const RESTRICTED_MATCH_CORPUS: [(i32, &str); 8] = [
    (0, "alpha"),
    (1, "beta"),
    (2, "beta gamma delta"),
    (3, "alpha"),
    (4, "alpha alpha"),
    (5, "epsilon"),
    (6, "alpha beta"),
    (7, "alpha"),
];

fn restricted_match_fragments(layout: &[&[usize]]) -> Vec<Vec<(i32, Option<&'static str>)>> {
    layout
        .iter()
        .map(|positions| {
            positions
                .iter()
                .map(|position| {
                    let (id, text) = RESTRICTED_MATCH_CORPUS[*position];
                    (id, Some(text))
                })
                .collect()
        })
        .collect()
}

async fn restricted_match_maintenance_observations(
    dataset: &mut Dataset,
    domain: RestrictedMatchDomain,
    terms: &str,
    limits: &[Option<i64>],
) -> Vec<RestrictedMatchObservation> {
    let mut observations = Vec::with_capacity(limits.len() * 2);
    for stage in ["before_optimize", "after_optimize"] {
        if stage == "after_optimize" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        for limit in limits {
            observations
                .push(restricted_match_observation(dataset, domain, stage, *limit, terms).await);
        }
    }
    observations
}

fn assert_restricted_match_oracle(
    name: &str,
    corpus: &[(i32, &str)],
    domain: RestrictedMatchDomain,
    candidate_ids: &[i32],
    observations: &[RestrictedMatchObservation],
) {
    assert_restricted_oracle(
        name,
        corpus,
        raw_match_oracle(corpus, "alpha beta"),
        domain,
        candidate_ids,
        observations,
    );
}

fn assert_restricted_oracle(
    name: &str,
    corpus: &[(i32, &str)],
    (corpus_stats, mut expected): (RawMatchCorpus, Vec<(i32, f64)>),
    domain: RestrictedMatchDomain,
    candidate_ids: &[i32],
    observations: &[RestrictedMatchObservation],
) {
    expected.retain(|(id, _)| candidate_ids.contains(id));
    let evidence = serde_json::json!({
        "case": name,
        "raw_rows": corpus,
        "domain": format!("{domain:?}"),
        "candidate_ids": candidate_ids,
        "corpus": corpus_stats,
        "expected": expected,
        "observations": observations,
    });
    for observation in observations {
        assert!(observation.plan.is_ok(), "planning failed: {evidence:#}");
        let mut actual = observation
            .rows
            .as_ref()
            .unwrap_or_else(|error| panic!("execution failed: {error}; {evidence:#}"))
            .clone();
        let mut expected = expected.clone();
        if let Some(limit) = observation.limit {
            expected.truncate(limit as usize);
        }
        // Append ordering can change physical row IDs of tied residual rows.
        // All-hit assertions compare the requested logical IDs and their scores.
        actual.sort_by_key(|(id, _)| *id);
        expected.sort_by_key(|(id, _)| *id);
        assert_eq!(actual.len(), expected.len(), "wrong hits: {evidence:#}");
        for ((actual_id, actual_score), (expected_id, expected_score)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(actual_id, expected_id, "wrong candidate: {evidence:#}");
            assert!(
                (f64::from(*actual_score) - expected_score).abs() < 1e-5,
                "wrong global corpus score: {evidence:#}"
            );
        }
    }
}

fn assert_restricted_match_membership(
    name: &str,
    expected_ids: &[i32],
    observations: &[RestrictedMatchObservation],
) {
    let evidence = serde_json::json!({
        "case": name,
        "expected_ids": expected_ids,
        "observations": observations,
    });
    let mut expected_ids = expected_ids.to_vec();
    expected_ids.sort_unstable();
    for observation in observations {
        assert!(observation.plan.is_ok(), "planning failed: {evidence:#}");
        let rows = observation
            .rows
            .as_ref()
            .unwrap_or_else(|error| panic!("execution failed: {error}; {evidence:#}"));
        let mut actual_ids: Vec<_> = rows.iter().map(|(id, _)| *id).collect();
        actual_ids.sort_unstable();
        assert_eq!(actual_ids, expected_ids, "wrong candidates: {evidence:#}");
        assert!(
            rows.iter().all(|(_, score)| score.is_finite()),
            "non-finite score: {evidence:#}"
        );
    }
}

#[rstest]
#[case::reported(&["alpha", "beta"])]
#[case::non_tie(&["alpha", "beta", "beta gamma delta"])]
#[tokio::test]
async fn test_fts_9058_restricted_match_corpus_stability(
    #[case] indexed_texts: &[&str],
    #[values(
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::IndexedFragment
    )]
    domain: RestrictedMatchDomain,
    #[values(false, true)] use_stable_row_id: bool,
) {
    // Based on the filter and fragment cases reported by sbrunk and
    // lance-gatekeeper[bot] in https://github.com/lance-format/lance/issues/9058.
    let initial = arrow_array::record_batch!(
        ("text", Utf8, indexed_texts.to_vec()),
        (
            "id",
            Int32,
            (0..indexed_texts.len() as i32).collect::<Vec<_>>()
        )
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: use_stable_row_id,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default()
        .base_tokenizer("whitespace".to_owned())
        .stem(false)
        .remove_stop_words(false);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let first_appended_id = indexed_texts.len() as i32;
    let appended = arrow_array::record_batch!(
        ("text", Utf8, vec!["alpha"; 10]),
        (
            "id",
            Int32,
            (first_appended_id..first_appended_id + 10).collect::<Vec<_>>()
        )
    )
    .unwrap();
    let schema = appended.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let mut corpus = indexed_texts.to_vec();
    corpus.extend(["alpha"; 10]);
    let raw_rows: Vec<_> = corpus
        .iter()
        .enumerate()
        .map(|(id, text)| (id as i32, *text))
        .collect();
    let (corpus_stats, mut expected) = raw_match_oracle(&raw_rows, "alpha beta");
    let candidate_count = match domain {
        RestrictedMatchDomain::Prefilter => 2,
        RestrictedMatchDomain::IndexedFragment => indexed_texts.len(),
        _ => unreachable!("initial fixtures only use the two reported restrictions"),
    };
    expected.retain(|(id, _)| (*id as usize) < candidate_count);
    assert_eq!(expected[0].0, 1, "the full corpus must prefer beta");

    // Collect both sides of maintenance before comparing scores, so a failing
    // baseline still records both plans and the actual change in results.
    let mut observations = Vec::with_capacity(4);
    for stage in ["before_optimize", "after_optimize"] {
        if stage == "after_optimize" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        for limit in [Some(1), None] {
            observations.push(
                restricted_match_observation(&dataset, domain, stage, limit, "alpha beta").await,
            );
        }
    }
    let evidence = serde_json::json!({
        "indexed_texts": indexed_texts,
        "appended_texts": vec!["alpha"; 10],
        "domain": format!("{domain:?}"),
        "stable_row_ids": use_stable_row_id,
        "corpus": corpus_stats,
        "expected": expected,
        "observations": observations,
    });
    for observation in &observations {
        assert!(
            observation.plan.is_ok(),
            "restricted Match planning failed: {evidence:#}"
        );
        let rows = observation.rows.as_ref().unwrap_or_else(|error| {
            panic!("restricted Match execution failed: {error}; {evidence:#}")
        });
        let expected = match observation.limit {
            Some(limit) => &expected[..limit as usize],
            None => &expected,
        };
        assert_eq!(
            rows.len(),
            expected.len(),
            "candidate membership changed: {evidence:#}"
        );
        for ((actual_id, actual_score), (expected_id, expected_score)) in rows.iter().zip(expected)
        {
            assert_eq!(
                actual_id, expected_id,
                "wrong ranked candidate: {evidence:#}"
            );
            assert!(
                (f64::from(*actual_score) - expected_score).abs() < 1e-5,
                "score differs from the global corpus oracle: {evidence:#}"
            );
        }
        if observation.stage == "before_optimize" && observation.limit == Some(1) {
            // GlobalLimit can finish before its child reaches EOF. The scanner's
            // completion callback must still see the residual corpus read metrics.
            let rows_scanned = observation
                .scan_stats
                .as_ref()
                .and_then(|stats| stats["all_counts"]["rows_scanned"].as_u64())
                .expect("restricted Match callback is missing row-read metrics");
            assert!(
                rows_scanned >= 10,
                "residual corpus reads were hidden: {evidence:#}"
            );
        }
    }
}

#[tokio::test]
async fn test_fts_9058_restricted_match_with_multiple_segments_and_residual() {
    let fragments = restricted_match_fragments(&[&[0, 1], &[2, 3], &[4, 5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 0, true).await;
    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "text",
        false,
        fragment_ids[..2]
            .iter()
            .map(|fragment_id| vec![*fragment_id])
            .collect(),
    )
    .await;

    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        RestrictedMatchDomain::Prefilter,
        "alpha beta",
        &[None],
    )
    .await;
    assert_contains!(observations[0].plan.as_ref().unwrap(), "MatchCorpus");
    assert_restricted_match_oracle(
        "9058-multiple-segments-with-residual.json",
        &RESTRICTED_MATCH_CORPUS,
        RestrictedMatchDomain::Prefilter,
        &[0, 1],
        &observations,
    );
}

#[rstest]
#[case::top(0)]
#[case::offset(1)]
#[tokio::test]
async fn test_fts_9058_default_match_uses_global_corpus(#[case] offset: i64) {
    let raw_rows: Vec<_> = [(0, "alpha"), (1, "beta")]
        .into_iter()
        .chain((2..12).map(|id| (id, "alpha")))
        .collect();
    let fragments = [&raw_rows[..2], &raw_rows[2..]]
        .map(|rows| rows.iter().map(|(id, text)| (*id, Some(*text))).collect());
    let mut dataset = restricted_match_dataset(&fragments, 1, false).await;
    let (_, mut expected) = raw_match_oracle(&raw_rows, "alpha beta");
    expected.retain(|(id, _)| *id < 2);
    let mut observations = Vec::with_capacity(2);
    for stage in ["before_optimize", "after_optimize"] {
        if stage == "after_optimize" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        // Exercise the reported query without explicitly resolving fuzziness
        // or document granularity, including the scanner's top-k offset.
        let query = MatchQuery::new("alpha beta".to_owned()).with_column(Some("text".to_owned()));
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query.into()))
            .unwrap()
            .prefilter(true)
            .filter("id < 2")
            .unwrap()
            .limit(Some(1), Some(offset))
            .unwrap();
        let plan = tokio::time::timeout(Duration::from_secs(10), scanner.explain_plan(false))
            .await
            .unwrap()
            .unwrap();
        let batch = tokio::time::timeout(Duration::from_secs(10), scanner.try_into_batch())
            .await
            .unwrap()
            .unwrap();
        observations.push((stage, plan, batch));
    }
    for (stage, plan, batch) in observations {
        if stage == "before_optimize" {
            assert_contains!(&plan, "MatchCorpus");
        }
        assert_eq!(batch.num_rows(), 1, "{stage}: {plan}");
        let (expected_id, expected_score) = expected[offset as usize];
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().value(0),
            expected_id
        );
        let score = batch[SCORE_COL].as_primitive::<Float32Type>().value(0);
        assert!(
            (f64::from(score) - expected_score).abs() < 1e-5,
            "{stage}: score {score} differs from {expected_score}; {plan}"
        );
    }
}

#[rstest]
#[case::mixed_fragments(RestrictedMatchDomain::Fragments(&[0, 1]), &[0, 1, 2, 3, 4])]
#[case::residual_fragment(RestrictedMatchDomain::Fragments(&[2]), &[5, 6, 7])]
#[case::empty_fragments(RestrictedMatchDomain::Fragments(&[]), &[])]
#[case::one_filtered_hit(RestrictedMatchDomain::Filter("id = 1"), &[1])]
#[case::no_filtered_hits(RestrictedMatchDomain::Filter("id < 0"), &[])]
#[case::residual_filtered_hits(RestrictedMatchDomain::Filter("id >= 3"), &[3, 4, 5, 6, 7])]
#[tokio::test]
async fn test_fts_9058_candidate_domains(
    #[case] domain: RestrictedMatchDomain,
    #[case] candidate_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        domain,
        "alpha beta",
        &[Some(1), None],
    )
    .await;
    assert_restricted_match_oracle(
        &format!("9058-domain-{domain:?}.json"),
        &RESTRICTED_MATCH_CORPUS,
        domain,
        candidate_ids,
        &observations,
    );
}

#[rstest]
#[case::allow("id = 6", &[6])]
#[case::block("id != 1", &[0, 2, 3, 4, 5, 6, 7])]
#[tokio::test]
async fn test_fts_9058_scalar_index_candidates(
    #[case] filter: &'static str,
    #[case] candidate_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    // Build the candidate index after every append so it covers the two
    // residual fragments as well as the fragment with the text index.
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

    let query = MatchQuery::new("alpha beta".to_owned()).with_column(Some("text".to_owned()));
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(query.into()))
        .unwrap()
        .prefilter(true)
        .filter(filter)
        .unwrap();
    let plan = tokio::time::timeout(Duration::from_secs(10), scanner.create_plan())
        .await
        .unwrap()
        .unwrap();
    let mut pending = vec![plan];
    let mut candidate_indices = Vec::new();
    while let Some(node) = pending.pop() {
        if node.name() == "FlatMatchQueryExec" {
            let children = node.children();
            assert_eq!(children.len(), 2);
            assert_eq!(children[1].name(), "ScalarIndexExec");
            candidate_indices.push(children[1].clone());
        }
        pending.extend(node.children().into_iter().cloned());
    }
    assert_eq!(candidate_indices.len(), 1);
    let batches = tokio::time::timeout(
        Duration::from_secs(10),
        datafusion::physical_plan::collect(
            candidate_indices.pop().unwrap(),
            get_session_context(&LanceExecutionOptions::default()).task_ctx(),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(batches.len(), 1);
    let (selection, covered_fragments) = IndexExprResult::deserialize(&batches[0]).unwrap();
    assert!(selection.is_exact());
    // Scalar prefilters are scoped to the flat branch's two residual fragments.
    assert_eq!(covered_fragments.iter().collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(selection.upper.block_list().is_some(), filter == "id != 1");

    let domain = RestrictedMatchDomain::Filter(filter);
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        domain,
        "alpha beta",
        &[Some(1), None],
    )
    .await;
    for observation in &observations {
        let plan = observation.plan.as_ref().unwrap();
        if observation.stage == "before_optimize" {
            assert_contains!(plan, "MatchCorpus");
        }
        assert_contains!(plan, "ScalarIndexQuery:");
        assert_contains!(plan, "@id_idx(BTree)");
    }
    assert_restricted_match_oracle(
        filter,
        &RESTRICTED_MATCH_CORPUS,
        domain,
        candidate_ids,
        &observations,
    );
}

#[rstest]
#[case::forward("forward", &[&[0_usize, 1, 2] as &[usize], &[3, 4], &[5, 6, 7]])]
#[case::reversed("reversed", &[&[0_usize, 1, 2] as &[usize], &[5, 6, 7], &[3, 4]])]
#[case::three_residuals("three-residuals", &[&[0_usize, 1, 2] as &[usize], &[3], &[4, 5], &[6, 7]])]
#[tokio::test]
async fn test_fts_9058_residual_layout(#[case] name: &str, #[case] layout: &[&[usize]]) {
    let fragments = restricted_match_fragments(layout);
    let mut dataset = restricted_match_dataset(&fragments, 1, false).await;
    let domain = RestrictedMatchDomain::Prefilter;
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        domain,
        "alpha beta",
        &[Some(1), None],
    )
    .await;
    assert_restricted_match_oracle(
        &format!("9058-layout-{name}.json"),
        &RESTRICTED_MATCH_CORPUS,
        domain,
        &[0, 1],
        &observations,
    );
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_no_index_matches_complete_index(
    #[values(
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::IndexedFragment
    )]
    domain: RestrictedMatchDomain,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 0, false).await;
    let mut observations = Vec::with_capacity(4);
    for stage in ["without_index", "complete_index"] {
        if stage == "complete_index" {
            create_restricted_match_index(&mut dataset).await;
        }
        for limit in [Some(1), None] {
            observations.push(
                restricted_match_observation(&dataset, domain, stage, limit, "alpha beta").await,
            );
        }
    }
    let candidate_ids: &[i32] = match domain {
        RestrictedMatchDomain::Prefilter => &[0, 1],
        RestrictedMatchDomain::IndexedFragment => &[0, 1, 2],
        _ => unreachable!("coverage comparison uses the two reported restrictions"),
    };
    assert_restricted_match_oracle(
        &format!("9058-no-index-{domain:?}.json"),
        &RESTRICTED_MATCH_CORPUS,
        domain,
        candidate_ids,
        &observations,
    );
}

#[rstest]
#[case::zero_limit("zero-limit", "alpha beta", Some(0))]
#[case::no_matches("no-matches", "absent", Some(1))]
#[case::empty_query("empty-query", "", Some(1))]
#[tokio::test]
async fn test_fts_9058_empty_results_complete(
    #[case] name: &str,
    #[case] terms: &str,
    #[case] limit: Option<i64>,
    #[values(
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::IndexedFragment
    )]
    domain: RestrictedMatchDomain,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, false).await;
    let observations =
        restricted_match_maintenance_observations(&mut dataset, domain, terms, &[limit]).await;
    assert_restricted_match_membership(
        &format!("9058-empty-{name}-{domain:?}.json"),
        &[],
        &observations,
    );
}

#[rstest]
#[case::all_null("all-null", &[None, None], &[None, None], &[])]
#[case::all_empty("all-empty", &[Some(""), Some("")], &[Some(""), Some("")], &[])]
#[case::empty_index("empty-index", &[None, Some("")], &[Some("alpha"), None], &[2])]
#[case::empty_residual("empty-residual", &[Some("alpha"), None], &[None, Some("")], &[0])]
#[tokio::test]
async fn test_fts_9058_empty_text_corpus(
    #[case] name: &str,
    #[case] initial: &[Option<&str>],
    #[case] residual: &[Option<&str>],
    #[case] expected_ids: &[i32],
) {
    let fragments = vec![
        initial
            .iter()
            .enumerate()
            .map(|(id, text)| (id as i32, *text))
            .collect(),
        residual
            .iter()
            .enumerate()
            .map(|(id, text)| ((initial.len() + id) as i32, *text))
            .collect(),
    ];
    let mut dataset = restricted_match_dataset(&fragments, 1, false).await;
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        RestrictedMatchDomain::Filter("id >= 0"),
        "alpha beta",
        &[None],
    )
    .await;
    // These controls check empty/null handling without imposing a different
    // null-document counting convention on existing index formats.
    assert_restricted_match_membership(
        &format!("9058-text-{name}.json"),
        expected_ids,
        &observations,
    );
}

#[rstest]
#[case::indexed_row("indexed-row", "id = 1", &[0, 2, 3, 4, 6, 7])]
#[case::residual_row("residual-row", "id = 6", &[0, 1, 2, 3, 4, 7])]
#[case::all_rows("all-rows", "true", &[])]
#[tokio::test]
async fn test_fts_9058_deleted_candidates_stay_excluded(
    #[case] name: &str,
    #[case] deletion: &str,
    #[case] expected_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    dataset.delete(deletion).await.unwrap();
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        RestrictedMatchDomain::Filter("id >= 0"),
        "alpha beta",
        &[None],
    )
    .await;
    // The shared-corpus plan also runs on tables with deletions; it must keep
    // deleted rows out of the results.
    assert_restricted_match_membership(
        &format!("9058-deleted-{name}-stable-{stable_row_ids}.json"),
        expected_ids,
        &observations,
    );
}

/// Deletes one row from the indexed fragment and one from the residual tail.
async fn restricted_match_dataset_with_deletions(stable_row_ids: bool) -> Dataset {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    dataset.delete("id = 1 OR id = 6").await.unwrap();
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 3);
    assert!(fragments[0].metadata().deletion_file.is_some());
    assert!(fragments[2].metadata().deletion_file.is_some());
    dataset
}

#[rstest]
#[case::unrestricted(RestrictedMatchDomain::Unrestricted, &[0, 2, 3, 4, 5, 7])]
#[case::prefilter(RestrictedMatchDomain::Prefilter, &[0])]
#[case::filter(RestrictedMatchDomain::Filter("id != 3"), &[0, 2, 4, 5, 7])]
#[tokio::test]
async fn test_fts_9058_deletions_corpus_scores(
    #[case] domain: RestrictedMatchDomain,
    #[case] candidate_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = restricted_match_dataset_with_deletions(stable_row_ids).await;
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        domain,
        "alpha beta",
        &[Some(1), None],
    )
    .await;
    for observation in observations
        .iter()
        .filter(|observation| observation.stage == "before_optimize")
    {
        assert_contains!(observation.plan.as_ref().unwrap(), "MatchCorpus");
    }
    // Indexed statistics are those stored at index time, so they still count
    // deleted row 1, and the append optimize leaves them in place; the residual
    // scan and the new segment are deletion-aware and omit row 6.
    let corpus: Vec<_> = RESTRICTED_MATCH_CORPUS
        .iter()
        .copied()
        .filter(|(id, _)| *id != 6)
        .collect();
    assert_restricted_match_oracle(
        &format!("9058-deletions-scores-{domain:?}-stable-{stable_row_ids}.json"),
        &corpus,
        domain,
        candidate_ids,
        &observations,
    );
}

#[rstest]
#[case::indexed_fragment("indexed-fragment", "id <= 2 OR id = 6", &[3, 4, 7])]
#[case::residual_fragment("residual-fragment", "id >= 5 OR id = 1", &[0, 2, 3, 4])]
#[tokio::test]
async fn test_fts_9058_fully_deleted_fragment(
    #[case] name: &str,
    #[case] deletion: &str,
    #[case] expected_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let mut dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    dataset.delete(deletion).await.unwrap();
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        RestrictedMatchDomain::Filter("id >= 0"),
        "alpha beta",
        &[None],
    )
    .await;
    assert_restricted_match_membership(
        &format!("9058-fully-deleted-{name}-stable-{stable_row_ids}.json"),
        expected_ids,
        &observations,
    );
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_modest_indexed_corpus_with_tail(
    #[values(
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::IndexedFragment
    )]
    domain: RestrictedMatchDomain,
) {
    let raw_rows: Vec<_> = (0..1100)
        .map(|id| {
            let text = match id {
                0 | 1000.. => "alpha",
                1 => "beta",
                2 => "beta gamma delta",
                _ => "gamma delta",
            };
            (id, text)
        })
        .collect();
    let fragments = [&raw_rows[..1000], &raw_rows[1000..]]
        .map(|rows| rows.iter().map(|(id, text)| (*id, Some(*text))).collect());
    let mut dataset = restricted_match_dataset(&fragments, 1, false).await;
    let observations = restricted_match_maintenance_observations(
        &mut dataset,
        domain,
        "alpha beta",
        &[Some(1), None],
    )
    .await;
    let candidate_ids: Vec<_> = match domain {
        RestrictedMatchDomain::Prefilter => vec![0, 1],
        RestrictedMatchDomain::IndexedFragment => (0..1000).collect(),
        _ => unreachable!("modest corpus uses the two reported restrictions"),
    };
    assert_restricted_match_oracle(
        &format!("9058-modest-{domain:?}.json"),
        &raw_rows,
        domain,
        &candidate_ids,
        &observations,
    );
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_reuses_optimized_physical_plan(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] select_fragment: bool,
    #[values(false, true)] combined: bool,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let dataset = restricted_match_dataset(&fragments, 1, stable_row_ids).await;
    let query = if combined {
        FtsQuery::CombinedFields(
            CombinedFieldsQuery::try_new("alpha beta".to_owned(), vec!["text".to_owned()]).unwrap(),
        )
    } else {
        MatchQuery::new("alpha beta".to_owned())
            .with_column(Some("text".to_owned()))
            .with_fuzziness(Some(0))
            .with_document_granularity(DocumentGranularity::Row)
            .into()
    };
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(Some(1), None)
        .unwrap();
    if select_fragment {
        scanner.with_fragments(vec![dataset.get_fragments()[0].clone().into()]);
    } else {
        scanner.prefilter(true).filter("id < 2").unwrap();
    }
    // Reusing the Scanner alone would create a fresh plan and miss scorer state
    // retained by the physical executors. Reuse the same plan and context here.
    let plan = tokio::time::timeout(Duration::from_secs(10), scanner.create_plan())
        .await
        .expect("restricted Match planning timed out")
        .unwrap();
    let explanation = DisplayableExecutionPlan::new(plan.as_ref())
        .indent(false)
        .to_string();
    if combined {
        assert!(
            explanation.contains("CombinedFieldsCorpus"),
            "{explanation}"
        );
        assert!(explanation.contains("FlatCombinedFields:"), "{explanation}");
    } else {
        assert!(explanation.contains("MatchCorpus"), "{explanation}");
        assert!(
            explanation
                .lines()
                .any(|line| line.trim_start().starts_with("MatchQuery:")),
            "{explanation}"
        );
        assert!(explanation.contains("FlatMatchQuery:"), "{explanation}");
    }
    let context = get_session_context(&LanceExecutionOptions::default()).task_ctx();
    let (_, mut expected) = raw_match_oracle(&RESTRICTED_MATCH_CORPUS, "alpha beta");
    expected.retain(|(id, _)| *id < if select_fragment { 3 } else { 2 });
    let expected = expected[0];
    let assert_top_result = |batches: Vec<RecordBatch>| {
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int32Type>();
            let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
            for (id, score) in ids.values().iter().zip(scores.values()) {
                assert_eq!(*id, expected.0);
                assert!((f64::from(*score) - expected.1).abs() < 1e-5);
            }
        }
    };
    for _ in 0..2 {
        let batches = tokio::time::timeout(
            Duration::from_secs(10),
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
        )
        .await
        .expect("reused restricted Match physical plan timed out")
        .unwrap();
        assert_top_result(batches);
    }
    let (left, right) = tokio::time::timeout(
        Duration::from_secs(10),
        futures::future::try_join(
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
        ),
    )
    .await
    .expect("concurrent restricted Match physical plan executions timed out")
    .unwrap();
    assert_top_result(left);
    assert_top_result(right);
}

#[derive(Clone, Copy, Debug)]
enum RestrictedMatchControl {
    Unfiltered,
    Postfilter,
    Fuzzy,
    Boolean,
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_match_planner_domains(
    #[values(
        RestrictedMatchControl::Unfiltered,
        RestrictedMatchControl::Postfilter,
        RestrictedMatchControl::Fuzzy,
        RestrictedMatchControl::Boolean
    )]
    control: RestrictedMatchControl,
) {
    let fragments = restricted_match_fragments(&[&[0, 1, 2], &[3, 4], &[5, 6, 7]]);
    let dataset = restricted_match_dataset(&fragments, 1, false).await;
    let match_query = |terms: &str| {
        MatchQuery::new(terms.to_owned())
            .with_column(Some("text".to_owned()))
            .with_document_granularity(DocumentGranularity::Row)
    };
    let query: FtsQuery = match control {
        RestrictedMatchControl::Fuzzy => match_query("alpha beta").with_fuzziness(Some(1)).into(),
        RestrictedMatchControl::Boolean => BooleanQuery::new([
            (Occur::Should, match_query("alpha").into()),
            (Occur::Should, match_query("beta").into()),
        ])
        .into(),
        _ => match_query("alpha beta").into(),
    };
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(Some(1), None)
        .unwrap();
    match control {
        RestrictedMatchControl::Unfiltered => {}
        RestrictedMatchControl::Postfilter => {
            scanner.prefilter(false).filter("id < 2").unwrap();
        }
        RestrictedMatchControl::Fuzzy | RestrictedMatchControl::Boolean => {
            scanner.prefilter(true).filter("id < 2").unwrap();
        }
    }
    let explanation = tokio::time::timeout(Duration::from_secs(10), scanner.explain_plan(false))
        .await
        .unwrap()
        .unwrap();
    let plan = tokio::time::timeout(Duration::from_secs(10), scanner.create_plan())
        .await
        .unwrap()
        .unwrap();
    let mut pending = vec![plan];
    let mut flat_child_counts = Vec::new();
    while let Some(node) = pending.pop() {
        if node.name() == "FlatMatchQueryExec" {
            flat_child_counts.push(node.children().len());
        }
        pending.extend(node.children().into_iter().cloned());
    }
    let batch = tokio::time::timeout(Duration::from_secs(10), scanner.try_into_batch())
        .await
        .unwrap()
        .unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>().values();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
    let evidence = serde_json::json!({
        "control": format!("{control:?}"),
        "plan": explanation,
        "flat_child_counts": flat_child_counts,
        "ids": ids.as_ref(),
        "scores": scores.as_ref(),
    });
    if matches!(
        control,
        RestrictedMatchControl::Unfiltered | RestrictedMatchControl::Postfilter
    ) {
        assert!(explanation.contains("MatchCorpus"), "{evidence:#}");
        let (_, mut expected) = raw_match_oracle(&RESTRICTED_MATCH_CORPUS, "alpha beta");
        expected.truncate(1);
        if matches!(control, RestrictedMatchControl::Postfilter) {
            expected.retain(|(id, _)| *id < 2);
        }
        assert_eq!(batch.num_rows(), expected.len(), "{evidence:#}");
        for ((id, score), (expected_id, expected_score)) in ids.iter().zip(scores).zip(expected) {
            assert_eq!(*id, expected_id, "{evidence:#}");
            assert!(
                (f64::from(*score) - expected_score).abs() < 1e-5,
                "{evidence:#}"
            );
        }
        return;
    }
    if matches!(control, RestrictedMatchControl::Fuzzy) {
        // Fuzzy queries share one corpus-wide prepared vocabulary/scorer across
        // indexed and flat arms and defer candidate filters to emission so
        // prefilters never shift the capped expansion budget.
        assert!(explanation.contains("MatchCorpus"), "{evidence:#}");
        assert!(
            !flat_child_counts.is_empty(),
            "missing flat path: {evidence:#}"
        );
        assert!(
            flat_child_counts.iter().all(|count| *count == 2),
            "fuzzy flat path must defer candidate filtering to emission: {evidence:#}"
        );
        assert_eq!(batch.num_rows(), 1, "wrong candidates: {evidence:#}");
        assert!(scores.iter().all(|score| score.is_finite()), "{evidence:#}");
        assert!(ids.iter().all(|id| *id < 2), "filter leaked: {evidence:#}");
        return;
    }
    assert!(
        !explanation.contains("MatchCorpus"),
        "unrelated query acquired restricted corpus execution: {evidence:#}"
    );
    // Boolean queries keep their existing candidate filtering paths.
    assert!(
        !flat_child_counts.is_empty(),
        "missing flat path: {evidence:#}"
    );
    assert!(
        flat_child_counts.iter().all(|count| *count == 1),
        "unrelated query acquired corpus emission filtering: {evidence:#}"
    );
    assert_eq!(batch.num_rows(), 1, "wrong candidates: {evidence:#}");
    assert!(scores.iter().all(|score| score.is_finite()), "{evidence:#}");
    assert!(ids.iter().all(|id| *id < 2), "filter leaked: {evidence:#}");
}

/// Over the whole corpus "beta" is the more common term, so for the phrase
/// "alpha beta" row 0 ("alpha" twice) outranks row 1 ("beta" twice). Over the
/// first fragment alone the order flips.
const PHRASE_CORPUS: [(i32, &str); 10] = [
    (0, "alpha beta alpha"),
    (1, "alpha beta beta"),
    (2, "alpha"),
    (3, "alpha gamma"),
    (4, "beta"),
    (5, "alpha beta"),
    (6, "beta delta"),
    (7, "beta gamma"),
    (8, "gamma alpha beta"),
    (9, "beta"),
];

/// `PHRASE_CORPUS` in three fragments.
fn phrase_corpus_fragments() -> Vec<Vec<(i32, Option<&'static str>)>> {
    [
        &PHRASE_CORPUS[..4],
        &PHRASE_CORPUS[4..7],
        &PHRASE_CORPUS[7..],
    ]
    .iter()
    .map(|rows| rows.iter().map(|(id, text)| (*id, Some(*text))).collect())
    .collect()
}

/// One fragment per entry of `fragments`. The first `indexed_fragments` are indexed,
/// one segment each, and the rest form the unindexed tail. With none indexed the
/// dataset has no FTS index.
async fn phrase_dataset(
    fragments: &[Vec<(i32, Option<&str>)>],
    indexed_fragments: usize,
    with_position: bool,
    stable_row_ids: bool,
) -> Dataset {
    let mut dataset = restricted_match_dataset(fragments, 0, stable_row_ids).await;
    if indexed_fragments > 0 {
        let fragment_groups = dataset.get_fragments()[..indexed_fragments]
            .iter()
            .map(|fragment| vec![fragment.id() as u32])
            .collect();
        create_fragmented_fts_index_with_groups(
            &mut dataset,
            "text",
            with_position,
            fragment_groups,
        )
        .await;
    }
    dataset
}

fn phrase_corpus_query() -> FtsQuery {
    PhraseQuery::new("alpha beta".to_owned())
        .with_column(Some("text".to_owned()))
        .into()
}

#[rstest]
#[case::unrestricted(RestrictedMatchDomain::Unrestricted, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])]
#[case::prefilter(RestrictedMatchDomain::Prefilter, &[0, 1])]
#[case::indexed_fragment(RestrictedMatchDomain::IndexedFragment, &[0, 1, 2, 3])]
#[case::residual_filter(RestrictedMatchDomain::Filter("id >= 5"), &[5, 6, 7, 8, 9])]
#[case::residual_fragment(RestrictedMatchDomain::Fragments(&[2]), &[7, 8, 9])]
#[case::mixed_fragments(RestrictedMatchDomain::Fragments(&[0, 2]), &[0, 1, 2, 3, 7, 8, 9])]
#[tokio::test]
async fn test_fts_9058_phrase_corpus(
    #[case] domain: RestrictedMatchDomain,
    #[case] candidate_ids: &[i32],
    #[values(0, 1, 2)] indexed_fragments: usize,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] with_position: bool,
) {
    let mut dataset = phrase_dataset(
        &phrase_corpus_fragments(),
        indexed_fragments,
        with_position,
        stable_row_ids,
    )
    .await;
    let query = PhraseQuery::new("alpha beta".to_owned())
        .with_column(Some("text".to_owned()))
        .with_allow_text_fallback(!with_position);
    let mut observations = Vec::with_capacity(4);
    for stage in ["partial_index", "complete_index"] {
        if stage == "complete_index" {
            if indexed_fragments == 0 {
                let fragment_ids = dataset
                    .get_fragments()
                    .iter()
                    .map(|fragment| fragment.id() as u32)
                    .collect();
                create_fragmented_fts_index_with_groups(
                    &mut dataset,
                    "text",
                    with_position,
                    vec![fragment_ids],
                )
                .await;
            } else {
                dataset
                    .optimize_indices(&OptimizeOptions::append())
                    .await
                    .unwrap();
            }
        }
        for limit in [Some(1), None] {
            observations.push(
                restricted_fts_observation(&dataset, domain, stage, limit, query.clone().into())
                    .await,
            );
        }
    }
    assert_restricted_oracle(
        &format!(
            "9058-phrase-{domain:?}-indexed-{indexed_fragments}-positions-{with_position}.json"
        ),
        &PHRASE_CORPUS,
        raw_phrase_oracle(&PHRASE_CORPUS, "alpha beta"),
        domain,
        candidate_ids,
        &observations,
    );
    for observation in &observations[..2] {
        let plan = observation.plan.as_ref().unwrap();
        if indexed_fragments == 0 {
            assert_contains!(plan, "FlatMatchQuery:");
        } else {
            assert_contains!(plan, "MatchCorpus");
            assert_contains!(plan, "PhraseQuery:");
        }
    }
}

/// The phrase matches rows 0 and 1 in the indexed fragment and rows 5 and 8 in
/// the unindexed tail; one of each is deleted.
#[rstest]
#[case::unrestricted(RestrictedMatchDomain::Unrestricted, &[0, 2, 3, 4, 6, 7, 8, 9])]
#[case::prefilter(RestrictedMatchDomain::Prefilter, &[0])]
#[case::residual_filter(RestrictedMatchDomain::Filter("id >= 5"), &[6, 7, 8, 9])]
#[case::mixed_fragments(RestrictedMatchDomain::Fragments(&[0, 2]), &[0, 2, 3, 7, 8, 9])]
#[tokio::test]
async fn test_fts_9058_phrase_deletions_corpus_scores(
    #[case] domain: RestrictedMatchDomain,
    #[case] candidate_ids: &[i32],
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = phrase_dataset(&phrase_corpus_fragments(), 1, true, stable_row_ids).await;
    dataset.delete("id = 1 OR id = 5").await.unwrap();
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 3);
    assert!(fragments[0].metadata().deletion_file.is_some());
    assert!(fragments[1].metadata().deletion_file.is_some());
    let mut observations = Vec::with_capacity(4);
    for stage in ["before_optimize", "after_optimize"] {
        if stage == "after_optimize" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        for limit in [Some(1), None] {
            observations.push(
                restricted_fts_observation(&dataset, domain, stage, limit, phrase_corpus_query())
                    .await,
            );
        }
    }
    for observation in &observations[..2] {
        let plan = observation.plan.as_ref().unwrap();
        assert_contains!(plan, "MatchCorpus");
        assert_contains!(plan, "PhraseQuery:");
    }
    // Indexed statistics are those stored at index time, so they still count
    // deleted row 1, and the append optimize leaves them in place; the
    // unindexed scan and the new segment are deletion-aware and omit row 5.
    let corpus: Vec<_> = PHRASE_CORPUS
        .iter()
        .copied()
        .filter(|(id, _)| *id != 5)
        .collect();
    assert_restricted_oracle(
        &format!("9058-phrase-deletions-{domain:?}-stable-{stable_row_ids}.json"),
        &corpus,
        raw_phrase_oracle(&corpus, "alpha beta"),
        domain,
        candidate_ids,
        &observations,
    );
}

#[tokio::test]
async fn test_fts_9058_phrase_corpus_requires_positions() {
    let dataset = phrase_dataset(&phrase_corpus_fragments(), 1, false, false).await;
    let observation = restricted_fts_observation(
        &dataset,
        RestrictedMatchDomain::Unrestricted,
        "without_positions",
        None,
        phrase_corpus_query(),
    )
    .await;
    let error = observation.rows.unwrap_err();
    assert!(
        error.contains("position is not found but required for phrase queries"),
        "{error}"
    );
    // Only the indexed fragments need positions.
    let observation = restricted_fts_observation(
        &dataset,
        RestrictedMatchDomain::Fragments(&[2]),
        "without_positions",
        None,
        phrase_corpus_query(),
    )
    .await;
    assert_restricted_match_membership("9058-phrase-without-positions", &[8], &[observation]);
    // Like Match, a zero limit returns no rows, before positions are checked.
    let observation = restricted_fts_observation(
        &dataset,
        RestrictedMatchDomain::Unrestricted,
        "without_positions",
        Some(0),
        phrase_corpus_query(),
    )
    .await;
    assert_restricted_match_membership(
        "9058-phrase-without-positions-zero-limit",
        &[],
        &[observation],
    );
}

#[rstest]
#[case::all_null("all-null", &[None, None], &[None, None], &[])]
#[case::all_empty("all-empty", &[Some(""), Some("")], &[Some(""), Some("")], &[])]
#[case::empty_index("empty-index", &[None, Some("")], &[Some("alpha beta"), None], &[2])]
#[case::empty_residual("empty-residual", &[Some("alpha beta"), None], &[None, Some("")], &[0])]
#[tokio::test]
async fn test_fts_9058_phrase_empty_text_corpus(
    #[case] name: &str,
    #[case] initial: &[Option<&str>],
    #[case] residual: &[Option<&str>],
    #[case] expected_ids: &[i32],
) {
    let fragments = vec![
        initial
            .iter()
            .enumerate()
            .map(|(id, text)| (id as i32, *text))
            .collect(),
        residual
            .iter()
            .enumerate()
            .map(|(id, text)| ((initial.len() + id) as i32, *text))
            .collect(),
    ];
    let mut dataset = phrase_dataset(&fragments, 1, true, false).await;
    let mut observations = Vec::with_capacity(2);
    for stage in ["partial_index", "complete_index"] {
        if stage == "complete_index" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        observations.push(
            restricted_fts_observation(
                &dataset,
                RestrictedMatchDomain::Filter("id >= 0"),
                stage,
                None,
                phrase_corpus_query(),
            )
            .await,
        );
    }
    // Membership only, as in `test_fts_9058_empty_text_corpus`.
    assert_restricted_match_membership(
        &format!("9058-phrase-text-{name}.json"),
        expected_ids,
        &observations,
    );
}

#[rstest]
#[case::zero_limit("zero-limit", "alpha beta", Some(0))]
#[case::no_matches("no-matches", "gamma beta", Some(1))]
#[tokio::test]
async fn test_fts_9058_phrase_empty_results_complete(
    #[case] name: &str,
    #[case] phrase: &str,
    #[case] limit: Option<i64>,
    #[values(
        RestrictedMatchDomain::Unrestricted,
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::IndexedFragment
    )]
    domain: RestrictedMatchDomain,
) {
    let mut dataset = phrase_dataset(&phrase_corpus_fragments(), 1, true, false).await;
    let query: FtsQuery = PhraseQuery::new(phrase.to_owned())
        .with_column(Some("text".to_owned()))
        .into();
    let mut observations = Vec::with_capacity(2);
    for stage in ["partial_index", "complete_index"] {
        if stage == "complete_index" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        observations
            .push(restricted_fts_observation(&dataset, domain, stage, limit, query.clone()).await);
    }
    assert_restricted_match_membership(
        &format!("9058-phrase-empty-{name}-{domain:?}.json"),
        &[],
        &observations,
    );
}

/// Slop, a removed stop word and a repeated term change how a phrase matches and
/// counts. Scores while the tail is unindexed must equal those once it is indexed,
/// also when the filter drops an appended row that holds the phrase terms.
#[rstest]
#[case::slop("alpha delta", 1)]
#[case::stop_word("alpha the beta", 0)]
#[case::repeated_term("beta beta", 0)]
#[tokio::test]
async fn test_fts_9058_phrase_corpus_matches_complete_index(
    #[case] phrase: &str,
    #[case] slop: u32,
    #[values(
        RestrictedMatchDomain::Unrestricted,
        RestrictedMatchDomain::Prefilter,
        RestrictedMatchDomain::Filter("id != 4")
    )]
    domain: RestrictedMatchDomain,
) {
    let fragments: Vec<Vec<_>> = [
        &[
            (0, "alpha beta delta"),
            (1, "alpha the beta beta"),
            (2, "alpha delta gamma"),
            (3, "beta beta"),
        ][..],
        &[
            (4, "alpha the beta"),
            (5, "beta beta gamma delta"),
            (6, "alpha gamma delta"),
        ],
        &[
            (7, "delta alpha beta delta"),
            (8, "gamma beta beta alpha"),
            (9, "alpha delta"),
        ],
    ]
    .iter()
    .map(|rows| rows.iter().map(|(id, text)| (*id, Some(*text))).collect())
    .collect();
    let mut dataset = phrase_dataset(&fragments, 1, true, false).await;
    let query: FtsQuery = PhraseQuery::new(phrase.to_owned())
        .with_column(Some("text".to_owned()))
        .with_slop(slop)
        .into();
    let mut observations = Vec::with_capacity(4);
    for stage in ["partial_index", "complete_index"] {
        if stage == "complete_index" {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        for limit in [Some(1), None] {
            observations.push(
                restricted_fts_observation(&dataset, domain, stage, limit, query.clone()).await,
            );
        }
    }
    let evidence = serde_json::json!({
        "phrase": phrase,
        "slop": slop,
        "domain": format!("{domain:?}"),
        "observations": observations,
    });
    let rows = |observation: &RestrictedMatchObservation| {
        let mut rows = observation
            .rows
            .clone()
            .unwrap_or_else(|error| panic!("execution failed: {error}; {evidence:#}"));
        rows.sort_by_key(|(id, _)| *id);
        rows
    };
    let (partial, complete) = observations.split_at(2);
    let expected = rows(&complete[1]);
    assert!(!expected.is_empty(), "no row matches: {evidence:#}");
    let top_score = expected
        .iter()
        .map(|(_, score)| *score)
        .fold(f32::MIN, f32::max);
    for observation in observations.iter().filter(|o| o.limit.is_none()) {
        let actual = rows(observation);
        assert_eq!(actual.len(), expected.len(), "wrong hits: {evidence:#}");
        for ((actual_id, actual_score), (expected_id, expected_score)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(actual_id, expected_id, "wrong candidate: {evidence:#}");
            assert!(
                (actual_score - expected_score).abs() < 1e-5,
                "score depends on index coverage: {evidence:#}"
            );
        }
    }
    // Ties may pick either row for the top-1, so compare its score.
    for observation in observations.iter().filter(|o| o.limit == Some(1)) {
        let actual = rows(observation);
        assert_eq!(actual.len(), 1, "wrong top-1: {evidence:#}");
        assert!(
            (actual[0].1 - top_score).abs() < 1e-5,
            "top-1 score depends on index coverage: {evidence:#}"
        );
    }
    assert_contains!(partial[0].plan.as_ref().unwrap(), "MatchCorpus");
}

#[rstest]
#[tokio::test]
async fn test_fts_9058_phrase_corpus_reuses_physical_plan(
    #[values(false, true)] stable_row_ids: bool,
) {
    let dataset = phrase_dataset(&phrase_corpus_fragments(), 1, true, stable_row_ids).await;
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(phrase_corpus_query()))
        .unwrap()
        .prefilter(true)
        .filter("id < 2")
        .unwrap()
        .limit(Some(1), None)
        .unwrap();
    // Each execution of the same physical plan needs its own scorer.
    let plan = tokio::time::timeout(Duration::from_secs(10), scanner.create_plan())
        .await
        .expect("phrase planning timed out")
        .unwrap();
    let context = get_session_context(&LanceExecutionOptions::default()).task_ctx();
    let (_, mut expected) = raw_phrase_oracle(&PHRASE_CORPUS, "alpha beta");
    expected.retain(|(id, _)| *id < 2);
    let expected = expected[0];
    let assert_top_result = |batches: Vec<RecordBatch>| {
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int32Type>();
            let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
            for (id, score) in ids.values().iter().zip(scores.values()) {
                assert_eq!(*id, expected.0);
                assert!((f64::from(*score) - expected.1).abs() < 1e-5);
            }
        }
    };
    for _ in 0..2 {
        let batches = tokio::time::timeout(
            Duration::from_secs(10),
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
        )
        .await
        .expect("reused phrase physical plan timed out")
        .unwrap();
        assert_top_result(batches);
    }
    let (left, right) = tokio::time::timeout(
        Duration::from_secs(10),
        futures::future::try_join(
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
            datafusion::physical_plan::collect(plan.clone(), context.clone()),
        ),
    )
    .await
    .expect("concurrent phrase physical plan executions timed out")
    .unwrap();
    assert_top_result(left);
    assert_top_result(right);
}

#[tokio::test]
async fn test_fts_v1_remains_queryable_after_append_optimize() {
    let params = InvertedIndexParams::default().format_version(InvertedListFormatVersion::V1);
    let text_col = StringArray::from(vec!["alpha original", "beta original"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new(
            "text",
            text_col.data_type().to_owned(),
            false,
        )])
        .into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://test.lance", None)
        .await
        .unwrap();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    assert_eq!(dataset.load_indices().await.unwrap()[0].index_version, 1);

    let appended = StringArray::from(vec!["alpha appended"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new(
            "text",
            appended.data_type().to_owned(),
            false,
        )])
        .into(),
        vec![Arc::new(appended) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("alpha".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 2);
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .all(|index| index.index_version == 1)
    );
}

#[tokio::test]
async fn test_fts_unindexed_data_with_stop_words() {
    // When indexed data has avg_doc_length < 1.0 (e.g. single-word stop words
    // that get filtered), the BM25 scorer must still produce non-zero scores
    // for unindexed rows. Regression test for #5871.
    let params = InvertedIndexParams::default();
    let text_col = StringArray::from(vec!["a", "is", "the", "bug"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new("text", DataType::Utf8, false)]).into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://stop_words.lance", None)
        .await
        .unwrap();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    // Append unindexed rows with a term not in the index
    let unindexed: Vec<String> = (0..10).map(|i| format!("hello_{i}")).collect();
    let text_col = StringArray::from(unindexed);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new("text", DataType::Utf8, false)]).into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 10);
}

#[tokio::test]
async fn test_fts_unindexed_data_on_empty_index() {
    // Empty dataset with fts index
    let params = InvertedIndexParams::default();
    let title_col = StringArray::from(Vec::<&str>::new());
    let content_col = StringArray::from(Vec::<&str>::new());
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://test.lance", None)
        .await
        .unwrap();
    dataset
        .create_index(&["title"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    // Test fts search
    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("title".to_owned()).with_column(Some("title".to_owned())),
        )))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 0);

    // write new data
    let title_col = StringArray::from(vec!["title hello", "title lance", "title common"]);
    let content_col =
        StringArray::from(vec!["content world", "content database", "content common"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();

    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("title".to_owned()).with_column(Some("title".to_owned())),
        )))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);
}

#[tokio::test]
async fn test_fts_without_index() {
    // create table without index
    let title_col = StringArray::from(vec!["title hello", "title lance", "title common"]);
    let content_col =
        StringArray::from(vec!["content world", "content database", "content common"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://test.lance", None)
        .await
        .unwrap();

    // match query on title and content
    let results = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("title".to_owned())
                .with_columns(&["title".to_string(), "content".to_string()])
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);

    // write new data
    let title_col = StringArray::from(vec!["new title"]);
    let content_col = StringArray::from(vec!["new content"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("title", title_col.data_type().to_owned(), false),
            Field::new("content", title_col.data_type().to_owned(), false),
        ])
        .into(),
        vec![
            Arc::new(title_col) as ArrayRef,
            Arc::new(content_col) as ArrayRef,
        ],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    dataset.append(batches, None).await.unwrap();

    // match query on title and content
    let results = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("title".to_owned())
                .with_columns(&["title".to_string(), "content".to_string()])
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 4);

    let results = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("new".to_owned())
                .with_columns(&["title".to_string(), "content".to_string()])
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 1);
}

#[tokio::test]
async fn test_fts_without_index_uses_scalar_index_for_prefilter() {
    // Flat FTS must use the scalar index for candidates while keeping all six
    // rows in the scoring corpus. The id=1 candidates contain two alpha matches.
    let text = StringArray::from(vec![
        "alpha bravo",
        "charlie delta",
        "alpha echo",
        "foxtrot",
        "alpha golf",
        "hotel india",
    ]);
    let ids = Int32Array::from(vec![1, 1, 1, 2, 2, 2]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            Field::new("text", text.data_type().to_owned(), false),
            Field::new("id", ids.data_type().to_owned(), false),
        ])
        .into(),
        vec![Arc::new(text) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();

    // Scalar index on `id` only — no FTS index on `text`.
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

    let mut scan = dataset.scan();
    scan.prefilter(true)
        .full_text_search(
            FullTextSearchQuery::new("alpha".to_owned())
                .with_columns(&["text".to_string()])
                .unwrap(),
        )
        .unwrap()
        .filter("id = 1")
        .unwrap();

    let plan = scan.analyze_plan().await.unwrap();
    // The text read supplies the global corpus. The scalar index independently
    // supplies the candidate mask, which is applied when matches are emitted.
    assert_contains!(&plan, "FlatMatchQuery");
    let corpus_read = plan
        .lines()
        .find(|line| line.contains("LanceRead:") && line.contains("projection=[text]"))
        .unwrap_or_else(|| panic!("missing text corpus read: {plan}"));
    assert_contains!(corpus_read, "full_filter=--, refine_filter=--");
    assert_contains!(corpus_read, "rows_scanned=6");
    let candidate_index = plan
        .lines()
        .find(|line| line.contains("ScalarIndexQuery:"))
        .unwrap_or_else(|| panic!("missing scalar candidate index: {plan}"));
    assert_contains!(candidate_index, "query=[id = 1]@id_idx(BTree)");
    assert_contains!(candidate_index, "indices_loaded=1");
    // The legacy plan ran a `LanceScan` wrapped in a manual `LanceFilterExec`;
    // make sure we did not regress to that shape.
    assert_not_contains!(&plan, "LanceScan:");

    let results = scan.try_into_batch().await.unwrap();
    // Only rows with id=1 AND text matching "alpha": rows 0 ("alpha bravo")
    // and 2 ("alpha echo"). Row 4 ("alpha golf") has id=2 and must be excluded.
    assert_eq!(
        results.num_rows(),
        2,
        "expected the two id=1 rows that match `alpha`, got plan:\n{plan}"
    );
    assert_eq!(results["id"].as_primitive::<Int32Type>().values(), &[1, 1]);
    let mut matched_text = results["text"].as_string::<i32>().iter().collect_vec();
    matched_text.sort_unstable();
    assert_eq!(matched_text, [Some("alpha bravo"), Some("alpha echo")]);
}

#[tokio::test]
async fn test_fts_rank() {
    let params = InvertedIndexParams::default();
    let text_col =
        GenericStringArray::<i32>::from(vec!["score", "find score", "try to find score"]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            text_col.data_type().to_owned(),
            false,
        )])
        .into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let results = dataset
        .scan()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new("score".to_owned()))
        .unwrap()
        .limit(Some(3), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 3);
    let row_ids = results[ROW_ID].as_primitive::<UInt64Type>().values();
    assert_eq!(row_ids, &[0, 1, 2]);

    let results = dataset
        .scan()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new("score".to_owned()))
        .unwrap()
        .limit(Some(2), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 2);
    let row_ids = results[ROW_ID].as_primitive::<UInt64Type>().values();
    assert_eq!(row_ids, &[0, 1]);

    let results = dataset
        .scan()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new("score".to_owned()))
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 1);
    let row_ids = results[ROW_ID].as_primitive::<UInt64Type>().values();
    assert_eq!(row_ids, &[0]);
}

#[tokio::test]
async fn test_fts_unfiltered_after_filtered_returns_real_row_ids() {
    // After a filtered FTS scan populates the per-partition cache,
    // the next unfiltered scan must still return real row_ids, not
    // partition-local doc_ids. Needs >1 fragment so the two differ
    // (fragment N's row_ids start at N << 32).
    let text_col = GenericStringArray::<i32>::from(vec![
        "alpha first",
        "alpha second",
        "alpha third",
        "alpha fourth",
    ]);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "text",
            text_col.data_type().to_owned(),
            false,
        )])
        .into(),
        vec![Arc::new(text_col) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 1,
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

    let fts = |ds: &Dataset, filter: Option<&str>| {
        let mut s = ds.scan();
        s.with_row_id()
            .full_text_search(FullTextSearchQuery::new("alpha".to_owned()))
            .unwrap();
        if let Some(f) = filter {
            s.prefilter(true).filter(f).unwrap();
        }
        s
    };
    let sorted_row_ids = |b: &RecordBatch| {
        let mut v: Vec<u64> = b[ROW_ID].as_primitive::<UInt64Type>().values().to_vec();
        v.sort();
        v
    };

    let fresh = sorted_row_ids(&fts(&dataset, None).try_into_batch().await.unwrap());
    assert_eq!(fresh.len(), 4);

    // Reopen so the baseline scan's cached LazyDocSet doesn't mask
    // the regression -- the filtered scan needs to be the first
    // thing that touches the DocSet.
    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    fts(&dataset, Some("text LIKE 'alpha first%'"))
        .try_into_batch()
        .await
        .unwrap();

    let after = sorted_row_ids(&fts(&dataset, None).try_into_batch().await.unwrap());
    assert_eq!(after, fresh);
}

async fn create_fts_dataset<
    Offset: arrow::array::OffsetSizeTrait,
    ListOffset: arrow::array::OffsetSizeTrait,
>(
    is_list: bool,
    with_position: bool,
    params: InvertedIndexParams,
) -> Dataset {
    let tempdir = TempStrDir::default();
    let uri = tempdir.to_owned();
    drop(tempdir);

    let params = params.with_position(with_position);
    let doc_col: Arc<dyn Array> = if is_list {
        let string_builder = GenericStringBuilder::<Offset>::new();
        let mut list_col = GenericListBuilder::<ListOffset, _>::new(string_builder);
        // Create a list of strings
        list_col.values().append_value("lance database the search"); // for testing phrase query
        list_col.append(true);
        list_col.values().append_value("lance database"); // for testing phrase query
        list_col.append(true);
        list_col.values().append_value("lance search");
        list_col.append(true);
        list_col.values().append_value("database");
        list_col.values().append_value("search");
        list_col.append(true);
        list_col.values().append_value("unrelated doc");
        list_col.append(true);
        list_col.values().append_value("unrelated");
        list_col.append(true);
        list_col.values().append_value("mots");
        list_col.values().append_value("accentués");
        list_col.append(true);
        list_col
            .values()
            .append_value("lance database full text search");
        list_col.append(true);

        // for testing null
        list_col.append(false);

        Arc::new(list_col.finish())
    } else {
        Arc::new(GenericStringArray::<Offset>::from(vec![
            "lance database the search",
            "lance database",
            "lance search",
            "database search",
            "unrelated doc",
            "unrelated",
            "mots accentués",
            "lance database full text search",
        ]))
    };
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();

    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    dataset
}

async fn test_fts_index<
    Offset: arrow::array::OffsetSizeTrait,
    ListOffset: arrow::array::OffsetSizeTrait,
>(
    is_list: bool,
) {
    let ds =
        create_fts_dataset::<Offset, ListOffset>(is_list, false, InvertedIndexParams::default())
            .await;
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("lance".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 3, "{:?}", result);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0), "{:?}", result);
    assert!(ids.contains(&1), "{:?}", result);
    assert!(ids.contains(&2), "{:?}", result);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("database".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 3);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0), "{:?}", result);
    assert!(ids.contains(&1), "{:?}", result);
    assert!(ids.contains(&3), "{:?}", result);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(
                MatchQuery::new("lance database".to_owned())
                    .with_operator(Operator::And)
                    .into(),
            )
            .limit(Some(5)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 3, "{:?}", result);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0), "{:?}", result);
    assert!(ids.contains(&1), "{:?}", result);
    assert!(ids.contains(&7), "{:?}", result);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("unknown null".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    // test phrase query
    // for non-phrasal query, the order of the tokens doesn't matter
    // so there should be 4 documents that contain "database" or "lance"

    // we built the index without position, so the phrase query will not work
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("lance database".to_owned()).into())
                .limit(Some(10)),
        )
        .unwrap()
        .try_into_batch()
        .await;
    let err = result.unwrap_err().to_string();
    assert!(err.contains("position is not found but required for phrase queries, try recreating the index with position"),"{}",err);

    // recreate the index with position
    let ds =
        create_fts_dataset::<Offset, ListOffset>(is_list, true, InvertedIndexParams::default())
            .await;
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("lance database".to_owned()).limit(Some(10)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 5, "{:?}", result);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0));
    assert!(ids.contains(&1));
    assert!(ids.contains(&2));
    assert!(ids.contains(&3));
    assert!(ids.contains(&7));

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("lance database".to_owned()).into())
                .limit(Some(10)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert_eq!(result.num_rows(), 3, "{:?}", ids);
    assert!(ids.contains(&0));
    assert!(ids.contains(&1));
    assert!(ids.contains(&7));

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("database lance".to_owned()).into())
                .limit(Some(10)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("lance unknown".to_owned()).into())
                .limit(Some(10)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("unknown null".to_owned()).into())
                .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(PhraseQuery::new("lance search".to_owned()).into())
                .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(
                PhraseQuery::new("lance search".to_owned())
                    .with_slop(2)
                    .into(),
            )
            .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(
                PhraseQuery::new("search lance".to_owned())
                    .with_slop(2)
                    .into(),
            )
            .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            // must contain "lance" and "database", and may contain "search"
            FullTextSearchQuery::new_query(
                BooleanQuery::new([
                    (
                        Occur::Should,
                        MatchQuery::new("search".to_owned())
                            .with_operator(Operator::And)
                            .into(),
                    ),
                    (
                        Occur::Must,
                        MatchQuery::new("lance database".to_owned())
                            .with_operator(Operator::And)
                            .into(),
                    ),
                ])
                .into(),
            )
            .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 3, "{:?}", result);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0), "{:?}", result);
    assert!(ids.contains(&1), "{:?}", result);
    assert!(ids.contains(&7), "{:?}", result);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            // must contain "lance" and "database", and may contain "search"
            FullTextSearchQuery::new_query(
                BooleanQuery::new([
                    (
                        Occur::Should,
                        MatchQuery::new("search".to_owned())
                            .with_operator(Operator::And)
                            .into(),
                    ),
                    (
                        Occur::Must,
                        MatchQuery::new("lance database".to_owned())
                            .with_operator(Operator::And)
                            .into(),
                    ),
                    (
                        Occur::MustNot,
                        MatchQuery::new("full text".to_owned()).into(),
                    ),
                ])
                .into(),
            )
            .limit(Some(3)),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 2, "{:?}", result);
    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert!(ids.contains(&0), "{:?}", result);
    assert!(ids.contains(&1), "{:?}", result);
}

#[tokio::test]
async fn test_fts_index_with_string() {
    test_fts_index::<i32, i32>(false).await;
    test_fts_index::<i32, i32>(true).await;
    test_fts_index::<i32, i64>(true).await;
}

#[tokio::test]
async fn test_fts_index_with_large_string() {
    test_fts_index::<i64, i32>(false).await;
    test_fts_index::<i64, i32>(true).await;
    test_fts_index::<i64, i64>(true).await;
}

#[tokio::test]
async fn test_fts_list_index_uses_row_level_documents() {
    let tempdir = TempStrDir::default();
    let uri = tempdir.to_owned();
    drop(tempdir);

    let mut list_col = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    list_col.values().append_value("lance");
    list_col.values().append_value("lance database");
    list_col.append(true);
    list_col.values().append_value("database");
    list_col.append(true);
    list_col.append(true);
    list_col.values().append_null();
    list_col.append(true);
    list_col.append(false);

    let docs = Arc::new(list_col.finish()) as ArrayRef;
    let ids = Arc::new(UInt64Array::from_iter_values(0..docs.len() as u64)) as ArrayRef;
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("doc", docs.data_type().clone(), true),
            ArrowField::new("id", DataType::UInt64, false),
        ])),
        vec![docs, ids],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();

    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("lance".to_owned()).limit(Some(10)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result["id"].as_primitive::<UInt64Type>().values(), &[0]);

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("database".to_owned()).limit(Some(10)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = result["id"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 1], "{:?}", result);
}

#[tokio::test]
async fn test_fts_list_phrase_query_can_cross_elements() {
    assert_fts_list_phrase_query_can_cross_elements::<i32>().await;
}

#[tokio::test]
async fn test_fts_large_list_phrase_query_can_cross_elements() {
    assert_fts_list_phrase_query_can_cross_elements::<i64>().await;
}

async fn assert_fts_list_phrase_query_can_cross_elements<Offset: arrow::array::OffsetSizeTrait>() {
    let tempdir = TempStrDir::default();
    let uri = tempdir.to_owned();
    drop(tempdir);

    let mut list_col = GenericListBuilder::<Offset, _>::new(GenericStringBuilder::<Offset>::new());
    let rows: &[&[&str]] = &[
        &["alpha", "beta"],
        &["want the", "apple"],
        &["want", "apple"],
    ];
    for values in rows.iter().copied() {
        for value in values {
            list_col.values().append_value(value);
        }
        list_col.append(true);
    }

    let docs = Arc::new(list_col.finish()) as ArrayRef;
    let ids = Arc::new(UInt64Array::from(vec![0u64, 1, 2])) as ArrayRef;
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("doc", docs.data_type().clone(), true),
            ArrowField::new("id", DataType::UInt64, false),
        ])),
        vec![docs, ids],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();

    let cases: [(&str, &[u64]); 3] = [
        ("alpha beta", &[0]),
        ("want the apple", &[1]),
        ("want apple", &[2]),
    ];
    let mut flat_results = Vec::with_capacity(cases.len());
    for (terms, expected) in cases {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(
                FullTextSearchQuery::new_query(
                    PhraseQuery::new(terms.to_owned())
                        .with_column(Some("doc".to_owned()))
                        .into(),
                )
                .limit(Some(10)),
            )
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result["id"].as_primitive::<UInt64Type>().values(), expected);
        flat_results.push(result);
    }

    let params = InvertedIndexParams::default()
        .with_position(true)
        .remove_stop_words(true);
    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    for ((terms, expected), flat_result) in cases.into_iter().zip(flat_results) {
        let indexed_result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(
                FullTextSearchQuery::new_query(
                    PhraseQuery::new(terms.to_owned())
                        .with_column(Some("doc".to_owned()))
                        .into(),
                )
                .limit(Some(10)),
            )
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            indexed_result["id"].as_primitive::<UInt64Type>().values(),
            expected
        );
        assert_eq!(
            indexed_result["id"].as_primitive::<UInt64Type>().values(),
            flat_result["id"].as_primitive::<UInt64Type>().values(),
            "query={terms}"
        );
    }
}

#[tokio::test]
async fn test_fts_accented_chars() {
    let ds = create_fts_dataset::<i32, i32>(false, false, InvertedIndexParams::default()).await;
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("accentués".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("accentues".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);

    // with ascii folding enabled, the search should be accent-insensitive
    let ds = create_fts_dataset::<i32, i32>(
        false,
        false,
        InvertedIndexParams::default()
            .stem(false)
            .ascii_folding(true),
    )
    .await;
    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("accentués".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);

    let result = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("accentues".to_owned()).limit(Some(3)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);
}

#[tokio::test]
async fn test_fts_phrase_query() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let words = ["lance", "full", "text", "search"];
    let mut lance_search_count = 0;
    let mut full_text_count = 0;
    let mut doc_array = (0..256)
        .map(|_| {
            let mut rng = rand::rng();
            let mut text = String::with_capacity(128);
            let len = rng.random_range(31..128);
            for i in 0..len {
                if i > 0 {
                    text.push(' ');
                }
                text.push_str(words[rng.random_range(0..words.len())]);
            }
            if text.contains("lance search") {
                lance_search_count += 1;
            }
            if text.contains("full text") {
                full_text_count += 1;
            }
            text
        })
        .collect_vec();
    // Ensure at least one doc matches each phrase deterministically
    doc_array.push("lance search".to_owned());
    lance_search_count += 1;
    doc_array.push("full text".to_owned());
    full_text_count += 1;
    doc_array.push("position for phrase query".to_owned());

    // 1) Build index without positions and assert phrase query errors
    let params_no_pos = InvertedIndexParams::default().with_position(false);
    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(doc_array.clone()));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();
    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &params_no_pos, true)
        .await
        .unwrap();

    let err = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("lance search".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("position is not found but required for phrase queries, try recreating the index with position"), "{}", err);
    assert!(err.starts_with("Invalid user input: "), "{}", err);

    // 2) Recreate index with positions and assert phrase query works
    let params_with_pos = InvertedIndexParams::default().with_position(true);
    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &params_with_pos, true)
        .await
        .unwrap();

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("lance search".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), lance_search_count);

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("full text".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), full_text_count);

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("phrase query".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 1);

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);
}

#[tokio::test]
async fn test_fts_phrase_query_with_removed_stop_words() {
    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(vec![
        "want the apple",
        "want an apple",
        "want green apple",
        "apple want the",
    ]));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, "memory://", None).await.unwrap();

    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(true)
                .remove_stop_words(true),
            true,
        )
        .await
        .unwrap();

    for query in ["want the apple", "want an apple"] {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(
                PhraseQuery::new(query.to_owned()).into(),
            ))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let ids = result["id"].as_primitive::<UInt64Type>().values();
        assert_eq!(result.num_rows(), 3, "query={query}, ids={ids:?}");
        assert!(ids.contains(&0), "query={query}, ids={ids:?}");
        assert!(ids.contains(&1), "query={query}, ids={ids:?}");
        assert!(ids.contains(&2), "query={query}, ids={ids:?}");
    }
}

#[tokio::test]
async fn test_fts_without_index_on_zero_fragment_dataset_is_empty() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::UInt64, false),
        ArrowField::new("doc", DataType::Utf8, true),
    ]));
    let empty_reader = RecordBatchIterator::new(vec![], schema);
    let dataset = Dataset::write(empty_reader, "memory://", None)
        .await
        .unwrap();
    assert!(dataset.fragments().is_empty());

    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    scan.full_text_search(FullTextSearchQuery::new_query(
        MatchQuery::new("alpha".to_owned())
            .with_column(Some("doc".to_owned()))
            .into(),
    ))
    .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("EmptyExec"), "unexpected plan: {plan}");
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 0);

    let mut phrase_scan = dataset.scan();
    phrase_scan.project(&["id"]).unwrap();
    phrase_scan
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("alpha beta".to_owned())
                .with_column(Some("doc".to_owned()))
                .into(),
        ))
        .unwrap();
    let phrase_plan = phrase_scan.explain_plan(false).await.unwrap();
    assert!(
        phrase_plan.contains("EmptyExec"),
        "unexpected phrase plan: {phrase_plan}"
    );
    assert_eq!(phrase_scan.try_into_batch().await.unwrap().num_rows(), 0);
}

#[tokio::test]
async fn test_fts_phrase_query_normalizes_leading_stop_word_position() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let initial = RecordBatch::try_from_iter(vec![
        ("id", Arc::new(UInt64Array::from(vec![99])) as ArrayRef),
        (
            "doc",
            Arc::new(StringArray::from(vec!["placeholder"])) as ArrayRef,
        ),
    ])
    .unwrap();
    let initial_reader = RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema());
    let mut dataset = Dataset::write(initial_reader, &uri, None).await.unwrap();
    let index_params = InvertedIndexParams::default()
        .with_position(true)
        .remove_stop_words(true);
    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &index_params, true)
        .await
        .unwrap();

    let appended = RecordBatch::try_from_iter(vec![
        ("id", Arc::new(UInt64Array::from(vec![0, 1, 2])) as ArrayRef),
        (
            "doc",
            Arc::new(StringArray::from(vec![
                "alpha beta",
                "the alpha beta",
                "alpha gap beta",
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let appended_reader = RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema());
    dataset = Dataset::write(
        appended_reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let appended_fragment = dataset.fragments().last().unwrap().clone();
    let query = FullTextSearchQuery::new_query(
        PhraseQuery::new("the alpha beta".to_owned())
            .with_column(Some("doc".to_owned()))
            .into(),
    );

    let mut flat_scan = dataset.scan();
    flat_scan.with_fragments(vec![appended_fragment.clone()]);
    flat_scan.project(&["id"]).unwrap();
    flat_scan.full_text_search(query.clone()).unwrap();
    let flat_result = flat_scan.try_into_batch().await.unwrap();
    let mut flat_ids = flat_result["id"]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    flat_ids.sort_unstable();
    assert_eq!(flat_ids, vec![0, 1]);

    dataset
        .create_index(&["doc"], IndexType::Inverted, None, &index_params, true)
        .await
        .unwrap();
    let mut indexed_scan = dataset.scan();
    indexed_scan.with_fragments(vec![appended_fragment]);
    indexed_scan.project(&["id"]).unwrap();
    indexed_scan.full_text_search(query).unwrap();
    let indexed_result = indexed_scan.try_into_batch().await.unwrap();
    let mut indexed_ids = indexed_result["id"]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    indexed_ids.sort_unstable();
    assert_eq!(indexed_ids, flat_ids);
}

#[tokio::test]
async fn test_fts_phrase_query_preserves_stop_word_gaps() {
    let tmpdir = TempStrDir::default();
    let uri = tmpdir.to_owned();
    drop(tmpdir);

    let doc_col: Arc<dyn Array> = Arc::new(GenericStringArray::<i32>::from(vec![
        "the united states of america",
        "the united states and america",
        "united states america",
        "the united states of north america",
    ]));
    let ids = UInt64Array::from_iter_values(0..doc_col.len() as u64);
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("doc", doc_col.data_type().to_owned(), true),
            arrow_schema::Field::new("id", DataType::UInt64, false),
        ])
        .into(),
        vec![Arc::new(doc_col) as ArrayRef, Arc::new(ids) as ArrayRef],
    )
    .unwrap();
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(batches, &uri, None).await.unwrap();

    dataset
        .create_index(
            &["doc"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(true)
                .remove_stop_words(true),
            true,
        )
        .await
        .unwrap();

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("the united states of america".to_owned()).into(),
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    let ids = result["id"].as_primitive::<UInt64Type>().values();
    assert_eq!(result.num_rows(), 2, "ids={ids:?}");
    assert!(ids.contains(&0), "ids={ids:?}");
    assert!(ids.contains(&1), "ids={ids:?}");
    assert!(!ids.contains(&2), "ids={ids:?}");
    assert!(!ids.contains(&3), "ids={ids:?}");
}

#[tokio::test]
async fn test_sql_contains_tokens() {
    let text_col = Arc::new(StringArray::from(vec![
        "a cat catch a fish",
        "a fish catch a cat",
        "a white cat catch a big fish",
        "cat catchup fish",
        "cat fish catch",
    ]));

    // Prepare dataset
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new("text", DataType::Utf8, false)]).into(),
        vec![text_col.clone()],
    )
    .unwrap();
    let schema = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(stream, "memory://test/table", None)
        .await
        .unwrap();

    // A NULL query matches no row, with or without an index.
    let count_null_query_matches = |dataset: Dataset| async move {
        execute_sql(
            "select * from foo where contains_tokens(text, NULL)",
            "foo".to_string(),
            Arc::new(dataset),
        )
        .await
        .unwrap()
        .iter()
        .map(|batch| batch.num_rows())
        .sum::<usize>()
    };
    assert_eq!(count_null_query_matches(dataset.clone()).await, 0);

    // Test without fts index
    let results = execute_sql(
        "select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();

    assert_results(
        results,
        &StringArray::from(vec![
            "a cat catch a fish",
            "a fish catch a cat",
            "a white cat catch a big fish",
            "cat fish catch",
        ]),
    );

    // Verify plan, should not contain ScalarIndexQuery.
    let results = execute_sql(
        "explain select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();
    let plan = format!("{:?}", results);
    assert_not_contains!(&plan, "ScalarIndexQuery");

    // Test with unsuitable fts index
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().base_tokenizer("raw".to_string()),
            true,
        )
        .await
        .unwrap();

    let results = execute_sql(
        "select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();

    assert_results(
        results,
        &StringArray::from(vec![
            "a cat catch a fish",
            "a fish catch a cat",
            "a white cat catch a big fish",
            "cat fish catch",
        ]),
    );

    // Verify plan, should not contain ScalarIndexQuery because fts index is not unsuitable.
    let results = execute_sql(
        "explain select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();
    let plan = format!("{:?}", results);
    assert_not_contains!(&plan, "ScalarIndexQuery");

    // Test with suitable fts index
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .max_token_length(None)
                .stem(false),
            true,
        )
        .await
        .unwrap();

    let results = execute_sql(
        "select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();

    assert_results(
        results,
        &StringArray::from(vec![
            "a cat catch a fish",
            "a fish catch a cat",
            "a white cat catch a big fish",
            "cat fish catch",
        ]),
    );

    // Verify plan, should contain ScalarIndexQuery.
    let results = execute_sql(
        "explain select * from foo where contains_tokens(text, 'cat catch fish')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();
    let plan = format!("{:?}", results);
    assert_contains!(&plan, "ScalarIndexQuery");
    assert_eq!(count_null_query_matches(dataset.clone()).await, 0);

    // The index drops stop words, and a query with no tokens left must still
    // match the rows the scan matches.
    for (query, expected) in [
        (
            "a",
            vec![
                "a cat catch a fish",
                "a fish catch a cat",
                "a white cat catch a big fish",
            ],
        ),
        (
            "",
            vec![
                "a cat catch a fish",
                "a fish catch a cat",
                "a white cat catch a big fish",
                "cat catchup fish",
                "cat fish catch",
            ],
        ),
    ] {
        let results = execute_sql(
            &format!("select * from foo where contains_tokens(text, '{query}')"),
            "foo".to_string(),
            Arc::new(dataset.clone()),
        )
        .await
        .unwrap();
        assert_results(results, &StringArray::from(expected));

        // The index cannot narrow such a query, so the plan leaves it to the scan.
        let results = execute_sql(
            &format!("explain select * from foo where contains_tokens(text, '{query}')"),
            "foo".to_string(),
            Arc::new(dataset.clone()),
        )
        .await
        .unwrap();
        let plan = format!("{:?}", results);
        assert_not_contains!(&plan, "ScalarIndexQuery");
    }

    // Counting reads the index result directly unless it needs a recheck, and
    // the index lowercases and drops stop words.
    for (query, expected) in [("a cat", 3), ("A", 0), ("cat catch fish", 4)] {
        let count = dataset
            .count_rows(Some(format!("contains_tokens(text, '{query}')")))
            .await
            .unwrap();
        assert_eq!(
            count, expected,
            "count_rows of contains_tokens(text, '{query}')"
        );
    }

    let appended = arrow_array::record_batch!(("text", Utf8, ["cat catch fish", "dog"])).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema());
    dataset.append(reader, None).await.unwrap();

    let index_name = dataset.load_indices().await.unwrap()[0].name.clone();
    let mut scanner = dataset.scan();
    scanner
        .filter("contains_tokens(text, 'cat catch fish')")
        .unwrap()
        .with_ignored_scalar_indices([index_name]);
    let plan = scanner.explain_plan(true).await.unwrap();
    assert_not_contains!(&plan, "ScalarIndexQuery");
    let batch = scanner.try_into_batch().await.unwrap();
    assert_results(
        vec![batch],
        &StringArray::from(vec![
            "a cat catch a fish",
            "a fish catch a cat",
            "a white cat catch a big fish",
            "cat fish catch",
            "cat catch fish",
        ]),
    );
}

/// An ngram FTS index with positions, which 13.0.0 could create and current
/// versions refuse to, still loads, takes appended rows and answers queries.
#[rstest]
#[tokio::test]
async fn test_existing_ngram_index_with_positions_keeps_working(
    #[values(false, true)] merge: bool,
) {
    let test_dir =
        copy_test_data_to_tmp("v13.0.0/ngram_with_position/ngram_with_position.lance").unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let schema = Arc::new(dataset.schema().into());
    let batch =
        RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(vec!["yellow"]))]).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let options = if merge {
        OptimizeOptions::merge(2)
    } else {
        OptimizeOptions::append()
    };
    dataset.optimize_indices(&options).await.unwrap();

    let results = dataset
        .scan()
        .project(&["text"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("ello".to_owned()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut texts = results["text"]
        .as_string::<i32>()
        .iter()
        .flatten()
        .collect::<Vec<_>>();
    texts.sort_unstable();
    assert_eq!(texts, ["hello world", "world hello", "yellow"]);

    // Copying the index to another dataset keeps its settings.
    let target_dir = TempStrDir::default();
    let rows = dataset
        .scan()
        .project(&["text"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema());
    let mut target = Dataset::write(reader, &target_dir, None).await.unwrap();
    target.initialize_indices(&dataset).await.unwrap();
    let copied = target.load_indices().await.unwrap();
    assert_eq!(copied.len(), 1);
    let copied_params = load_scalar_segment_params(&target, &copied[0])
        .await
        .unwrap();
    let copied_params: serde_json::Value =
        serde_json::from_str(copied_params.params.as_deref().unwrap()).unwrap();
    assert_eq!(copied_params["base_tokenizer"], "ngram");
    assert_eq!(copied_params["with_position"], true);

    // Creating such an index anew is rejected.
    let params = InvertedIndexParams::default()
        .base_tokenizer("ngram".to_string())
        .with_position(true);
    let err = dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("with_position is not supported with base_tokenizer='ngram'"),
        "{err}"
    );
}

/// On legacy storage the index result is materialized before the recheck. The
/// query parser does not see the index's custom stop words: 'cat' reaches the
/// index, which drops it, and 'a' is dropped by the parser but not the index.
/// Both must match the rows the scan matches.
#[tokio::test]
async fn test_sql_contains_tokens_custom_stop_words_on_legacy_storage() {
    let text_col = Arc::new(StringArray::from(vec![
        "a cat catch a fish",
        "a fish catch a cat",
        "dog fish",
    ]));
    let batch = RecordBatch::try_new(
        arrow_schema::Schema::new(vec![Field::new("text", DataType::Utf8, false)]).into(),
        vec![text_col],
    )
    .unwrap();
    let schema = batch.schema();
    let stream = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::Legacy),
        ..Default::default()
    };
    let mut dataset = Dataset::write(stream, "memory://", Some(params))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .max_token_length(None)
                .stem(false)
                // Not a built-in stop word, so only the index's own list drops it.
                .custom_stop_words(Some(vec!["cat".to_string()])),
            true,
        )
        .await
        .unwrap();

    for query in ["cat", "a"] {
        let results = execute_sql(
            &format!("select * from foo where contains_tokens(text, '{query}')"),
            "foo".to_string(),
            Arc::new(dataset.clone()),
        )
        .await
        .unwrap();
        assert_results(
            results,
            &StringArray::from(vec!["a cat catch a fish", "a fish catch a cat"]),
        );
    }

    // 'cat' reaches the index because the parser cannot see the custom stop
    // words, so this covers the rechecked AtLeast materialization path.
    let results = execute_sql(
        "explain select * from foo where contains_tokens(text, 'cat')",
        "foo".to_string(),
        Arc::new(dataset.clone()),
    )
    .await
    .unwrap();
    let plan = format!("{:?}", results);
    assert_contains!(&plan, "MaterializeIndex");
}
