// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compound full-text scoring, prefiltering, pruning, and top-k results.

use super::*;
use crate::dataset::WriteDestination;
use crate::dataset::transaction::DataReplacementGroup;
use lance_datafusion::utils::PARTITIONS_SEARCHED_METRIC;
use lance_table::format::BasePath;

/// Three fragments over two indexed text columns, each column indexed as one
/// segment per fragment.
///
/// Rows 3 and 4 carry the same text in both columns, so any query that scores
/// them symmetrically produces an exact score tie and exposes tie ordering.
async fn compound_fts_dataset() -> Dataset {
    let batch = arrow_array::record_batch!(
        (
            "title",
            Utf8,
            [
                "common",
                "common filler filler filler filler filler filler filler",
                "irrelevant",
                "common tie",
                "common tie",
                "irrelevant"
            ]
        ),
        (
            "body",
            Utf8,
            [
                "penalty",
                "special",
                "common",
                "neutral",
                "neutral",
                "common filler filler filler penalty"
            ]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    create_fragmented_fts_index(&mut dataset, "title", false).await;
    create_fragmented_fts_index(&mut dataset, "body", false).await;
    dataset
}

fn compound_multimatch_query() -> FtsQuery {
    MultiMatchQuery::try_new(
        "common".to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .try_with_boosts(vec![10.0, 1.0])
    .unwrap()
    .into()
}

fn compound_combined_fields_query() -> FtsQuery {
    CombinedFieldsQuery::try_new(
        "common".to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .try_with_boosts(vec![10.0, 1.0])
    .unwrap()
    .into()
}

fn scored_row_bits(rows: &[(u64, f32)]) -> Vec<(u64, u32)> {
    rows.iter()
        .map(|(row_id, score)| (*row_id, score.to_bits()))
        .collect()
}

fn compound_fts_result_bits(batch: &RecordBatch) -> Vec<(u64, u32)> {
    let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
    row_ids
        .iter()
        .copied()
        .zip(scores.iter().map(|score| score.to_bits()))
        .collect()
}

async fn assert_compound_fts_top_k(dataset: &Dataset, query: FtsQuery, limit: usize) {
    let exhaustive = compound_fts_results(dataset, query.clone(), None).await;
    assert!(
        exhaustive.len() > limit,
        "the exhaustive result must contain candidates beyond k"
    );
    let limited = compound_fts_results(dataset, query, Some(limit as i64)).await;
    assert_eq!(limited, exhaustive[..limit]);
}

fn expected_must_score_sum(left: Vec<(u64, f32)>, right: Vec<(u64, f32)>) -> Vec<(u64, f32)> {
    let right = right.into_iter().collect::<HashMap<_, _>>();
    let mut expected = left
        .into_iter()
        .filter_map(|(row_id, left_score)| {
            right
                .get(&row_id)
                .map(|right_score| (row_id, left_score + right_score))
        })
        .collect::<Vec<_>>();
    expected.sort_unstable_by(|(left_row_id, left_score), (right_row_id, right_score)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| left_row_id.cmp(right_row_id))
    });
    expected
}

const CROSS_COLUMN_COMPOUND_FTS_SCORER: &str = "CrossColumnCompoundFtsScorer";

async fn assert_compound_matches_independent_oracle(
    dataset: &Dataset,
    case_name: &str,
    query: &FtsQuery,
    limit: usize,
) -> Vec<(u64, f32)> {
    let mut expected =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(dataset, query).await);
    assert!(
        expected.len() > limit,
        "{case_name} must have candidates beyond k"
    );
    expected.truncate(limit);
    let actual = compound_fts_results(dataset, query.clone(), Some(limit as i64)).await;
    assert_scored_rows_close(case_name, &actual, &expected);
    actual
}

async fn compound_fts_plan(dataset: &Dataset, query: FtsQuery, limit: usize) -> String {
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scanner.limit(Some(limit as i64), None).unwrap();
    scanner.explain_plan(false).await.unwrap()
}

#[tokio::test]
async fn test_cross_column_compound_scorer_matches_independent_leaf_oracle() {
    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;

    let phrase = || {
        PhraseQuery::new("quick brown".to_owned())
            .with_column(Some("title".to_owned()))
            .into()
    };
    let phrase_approximation: FtsQuery = MatchQuery::new("quick brown".to_owned())
        .with_column(Some("title".to_owned()))
        .with_operator(Operator::And)
        .into();
    let phrase_query = phrase();
    let phrase_matches = independent_compound_fts_oracle(&dataset, &phrase_query).await;
    let approximation_matches =
        independent_compound_fts_oracle(&dataset, &phrase_approximation).await;
    assert!(
        approximation_matches.len() > phrase_matches.len(),
        "the fixture must include an approximation hit rejected by phrase confirmation"
    );

    let nested_required: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("alpha", "title", 2.0)),
        (Occur::Should, compound_match_query("gamma", "body", 3.0)),
    ])
    .into();
    let staged_required_optional: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("alpha", "title", 1.0)),
        (Occur::Should, compound_match_query("optional", "body", 4.0)),
    ])
    .into();
    let cases: Vec<(&str, FtsQuery, usize)> = vec![
        (
            "must_sum",
            BooleanQuery::new([
                (Occur::Must, compound_match_query("alpha", "title", 2.0)),
                (Occur::Must, compound_match_query("gamma", "body", 3.0)),
            ])
            .into(),
            2,
        ),
        (
            "should_sum",
            BooleanQuery::new([
                (Occur::Should, compound_match_query("alpha", "title", 2.0)),
                (Occur::Should, compound_match_query("gamma", "body", 3.0)),
            ])
            .into(),
            3,
        ),
        ("required_optional", staged_required_optional.clone(), 3),
        (
            "must_not",
            BooleanQuery::new([
                (Occur::Must, compound_match_query("gamma", "body", 3.0)),
                (
                    Occur::MustNot,
                    compound_match_query("blocked", "title", 1_000_000.0),
                ),
            ])
            .into(),
            3,
        ),
        (
            "phrase_two_phase",
            BooleanQuery::new([
                (Occur::Must, phrase()),
                (Occur::Must, compound_match_query("gamma", "body", 1.0)),
            ])
            .into(),
            1,
        ),
        (
            "boost",
            BoostQuery::new(
                compound_match_query("gamma", "body", 3.0),
                compound_match_query("alpha", "title", 2.0),
                Some(0.5),
            )
            .into(),
            3,
        ),
        (
            "nested",
            BooleanQuery::new([
                (Occur::Must, nested_required),
                (Occur::Should, phrase()),
                (Occur::MustNot, compound_match_query("blocked", "body", 1.0)),
            ])
            .into(),
            3,
        ),
    ];

    let mut plans = Vec::with_capacity(cases.len());
    for (case_name, query, limit) in cases {
        assert_compound_matches_independent_oracle(&dataset, case_name, &query, limit).await;
        plans.push((case_name, compound_fts_plan(&dataset, query, limit).await));
    }

    for (case_name, plan) in plans {
        assert!(
            plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
            "{case_name} should use the cross-column scorer:\n{plan}"
        );
        assert!(
            !plan.contains("HashJoinExec"),
            "{case_name} should not materialize an intermediate hash join:\n{plan}"
        );
    }

    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(
            staged_required_optional.clone(),
        ))
        .unwrap();
    scanner.limit(Some(3), None).unwrap();
    let staged_results = compound_fts_result_bits(&scanner.try_into_batch().await.unwrap());

    dataset
        .prewarm_index_with_options(
            "title_idx",
            &PrewarmOptions::Fts(FtsPrewarmOptions::default()),
        )
        .await
        .unwrap();
    dataset
        .prewarm_index_with_options(
            "body_idx",
            &PrewarmOptions::Fts(FtsPrewarmOptions::default()),
        )
        .await
        .unwrap();

    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(staged_required_optional))
        .unwrap();
    scanner.limit(Some(3), None).unwrap();
    let resident_results = compound_fts_result_bits(&scanner.try_into_batch().await.unwrap());
    assert_eq!(
        resident_results, staged_results,
        "resident and staged cross-column scans must return identical ordered row ids and score bits"
    );
}

#[tokio::test]
async fn test_top_level_cross_column_multimatch_uses_field_local_compound_scorers() {
    const LIMIT: usize = 2;

    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;

    let explicit_query: FtsQuery = MultiMatchQuery::try_new(
        "noise".to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .into();
    let explicit_oracle = sorted_compound_fts_oracle(
        independent_compound_fts_oracle(&dataset, &explicit_query).await,
    );
    assert_eq!(
        explicit_oracle[1].1, explicit_oracle[2].1,
        "the fixture should exercise an equal-score tie at the top-k boundary"
    );
    assert!(explicit_oracle[1].0 < explicit_oracle[2].0);
    let explicit_results = assert_compound_matches_independent_oracle(
        &dataset,
        "top_level_cross_column_multimatch",
        &explicit_query,
        LIMIT,
    )
    .await;
    let explicit_plan = compound_fts_plan(&dataset, explicit_query.clone(), LIMIT).await;
    assert!(
        !explicit_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "top-level MultiMatch should keep field scoring independent:\n{explicit_plan}"
    );
    assert!(
        explicit_plan.matches("CompoundFtsScorer").count() >= 2,
        "each indexed field should use its own bounded compound scorer:\n{explicit_plan}"
    );
    let inferred_query = FtsQuery::Match(MatchQuery::new("noise".to_owned()));
    let inferred_results =
        compound_fts_results(&dataset, inferred_query.clone(), Some(LIMIT as i64)).await;
    assert_eq!(
        inferred_results, explicit_results,
        "a fieldless Match expanded across all FTS columns should match an explicit MultiMatch"
    );
    let inferred_plan = compound_fts_plan(&dataset, inferred_query, LIMIT).await;
    assert!(
        !inferred_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "a fieldless Match expanded to MultiMatch should keep field scoring independent:\n{inferred_plan}"
    );
    assert!(
        inferred_plan.matches("CompoundFtsScorer").count() >= 2,
        "each inferred field should use its own bounded compound scorer:\n{inferred_plan}"
    );

    let blocked_query = |boosts: Vec<f32>| -> FtsQuery {
        MultiMatchQuery::try_new(
            "blocked".to_owned(),
            vec!["title".to_owned(), "body".to_owned()],
        )
        .unwrap()
        .try_with_boosts(boosts)
        .unwrap()
        .into()
    };
    let signed_zero = compound_fts_results(&dataset, blocked_query(vec![-0.0, 0.0]), Some(1)).await;
    let normalized = compound_fts_results(&dataset, blocked_query(vec![0.0, 0.0]), None).await;
    assert_eq!(signed_zero, normalized[..1]);
    assert_eq!(signed_zero[0].0, 4);
    assert_eq!(signed_zero[0].1.to_bits(), 0.0_f32.to_bits());

    let unbounded_results = compound_fts_results(&dataset, explicit_query.clone(), None).await;
    assert_scored_rows_close(
        "unbounded_top_level_cross_column_multimatch",
        &unbounded_results,
        &explicit_oracle,
    );
    let mut unbounded_scanner = dataset.scan();
    unbounded_scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(explicit_query.clone()))
        .unwrap();
    let unbounded_plan = unbounded_scanner.explain_plan(false).await.unwrap();
    assert!(
        !unbounded_plan.contains("CompoundFtsScorer"),
        "an unbounded MultiMatch should retain exhaustive leaf planning:\n{unbounded_plan}"
    );

    let mut partial_dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut partial_dataset, "body", true).await;
    let appended = arrow_array::record_batch!(
        ("title", Utf8, ["noise"]),
        ("body", Utf8, ["noise"]),
        ("id", Int32, [10])
    )
    .unwrap();
    let schema = appended.schema();
    partial_dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();
    // Index only the title after the append so it can retain a bounded plan
    // while the partially covered body uses a query-local hybrid scorer.
    create_fragmented_fts_index(&mut partial_dataset, "title", true).await;
    partial_dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let partial_results =
        compound_fts_results(&partial_dataset, explicit_query.clone(), Some(LIMIT as i64)).await;
    let partial_plan = compound_fts_plan(&partial_dataset, explicit_query.clone(), LIMIT).await;
    assert!(
        !partial_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "top-level MultiMatch should keep field scoring independent:\n{partial_plan}"
    );
    assert_eq!(
        partial_plan.matches("CompoundFtsScorer").count(),
        2,
        "both fields should retain field-local bounded compound scorers:\n{partial_plan}"
    );
    assert_eq!(
        partial_plan.matches("HybridCompoundFtsScorer").count(),
        1,
        "only the partially covered body should use a query-local hybrid scorer:\n{partial_plan}"
    );
    assert!(
        !partial_plan.contains("FlatMatchQuery"),
        "the hybrid body scorer should replace the indexed-plus-flat fallback:\n{partial_plan}"
    );

    let mut fast_scanner = partial_dataset.scan();
    fast_scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(explicit_query.clone()))
        .unwrap()
        .fast_search();
    fast_scanner.limit(Some(LIMIT as i64), None).unwrap();
    let fast_plan = fast_scanner.explain_plan(false).await.unwrap();
    assert!(
        !fast_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "top-level MultiMatch should keep field scoring independent:\n{fast_plan}"
    );
    assert_eq!(
        fast_plan.matches("CompoundFtsScorer").count(),
        2,
        "fast search should use a field-local compound scorer for both fields:\n{fast_plan}"
    );
    assert!(
        !fast_plan.contains("FlatMatchQuery"),
        "fast search must skip the partially covered body's flat path:\n{fast_plan}"
    );

    assert_eq!(
        partial_results.len(),
        LIMIT,
        "the approximate residual path must still return a bounded top-k"
    );
    assert!(
        partial_results.iter().all(|(_, score)| score.is_finite()),
        "committed-index statistics must produce finite residual scores"
    );
}

#[rstest]
#[case::full(false)]
#[case::hybrid(true)]
#[tokio::test]
async fn test_multimatch_shared_prefilter(
    #[values(false, true)] use_scalar_index: bool,
    #[case] partial_scalar_coverage: bool,
) {
    const FILTER: &str = "id IN (0, 2, 5, 6, 8)";
    const LIMIT: usize = 3;

    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;
    let covered = if partial_scalar_coverage {
        1
    } else {
        dataset.fragments().len()
    };
    let fragments = dataset.fragments()[..covered]
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let segment = dataset
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .name("id_idx".to_owned())
        .fragments(fragments)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("id_idx", "id", vec![segment])
        .await
        .unwrap();
    let query: FtsQuery = MultiMatchQuery::try_new(
        "noise".to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .into();

    let mut allowed_scan = dataset.scan();
    allowed_scan.use_scalar_index(false);
    allowed_scan.with_row_id().filter(FILTER).unwrap();
    let allowed = allowed_scan.try_into_batch().await.unwrap();
    let allowed_row_ids = allowed[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    let mut expected = independent_compound_fts_oracle(&dataset, &query).await;
    expected.retain(|row_id, _| allowed_row_ids.contains(row_id));
    let mut expected = sorted_compound_fts_oracle(expected);
    expected.truncate(LIMIT);

    let mut scanner = dataset.scan();
    scanner
        .prefilter(true)
        .use_scalar_index(use_scalar_index)
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .filter(FILTER)
        .unwrap()
        .limit(Some(LIMIT as i64), None)
        .unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.matches("CompoundFtsScorer").count(),
        2,
        "both fields should keep their bounded scorer:\n{plan}"
    );
    assert_eq!(
        plan.matches("ScalarIndexQuery").count(),
        usize::from(use_scalar_index) * 2,
        "each field should declare the shared prefilter dependency:\n{plan}"
    );
    if use_scalar_index && partial_scalar_coverage {
        assert_eq!(plan.matches("PrefilterUnion:").count(), 2, "{plan}");
        let analyzed = scanner.analyze_plan().await.unwrap();
        let unions = analyzed
            .lines()
            .filter(|line| line.trim_start().starts_with("PrefilterUnion:"))
            .collect::<Vec<_>>();
        assert_eq!(unions.len(), 2, "{analyzed}");
        assert_eq!(
            unions
                .iter()
                .filter(|line| line.contains("prefilter_loads=1,"))
                .count(),
            1,
            "the shared source must load missing-fragment row IDs once: {analyzed}"
        );
    }

    let batch = scanner.try_into_batch().await.unwrap();
    let actual = batch[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(
            batch[SCORE_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>();
    assert_scored_rows_close("shared_multimatch_prefilter", &actual, &expected);
}

#[rstest]
#[case::boolean(BooleanQuery::new([
    (Occur::Must, compound_match_query("red", "t", 1.0)),
    (Occur::MustNot, compound_match_query("blue", "t", 1.0)),
]).into())]
#[case::boost(BoostQuery::new(
    compound_match_query("red", "t", 1.0),
    compound_match_query("blue", "t", 1.0),
    None,
).into())]
#[case::nested_boolean(BooleanQuery::new([
    (Occur::Must, BooleanQuery::new([
        (Occur::Should, compound_match_query("red", "t", 1.0)),
        (Occur::Should, compound_match_query("green", "t", 1.0)),
    ]).into()),
    (Occur::MustNot, BoostQuery::new(
        compound_match_query("blue", "t", 1.0),
        compound_match_query("green", "t", 1.0),
        None,
    ).into()),
]).into())]
#[tokio::test]
async fn test_compound_fts_leaves_share_prefilter(
    #[case] query: FtsQuery,
    // Only the mixed filter plans the prefilter as one `FilteredReadExec`
    // with an index input, which splits its row IDs when executed twice.
    #[values("g = 0 AND id < 100", "g = 0", "id < 100")] filter: &str,
) {
    let test_uri = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("t", Utf8, ["red blue", "red", "red green", "blue"]),
        ("g", Int32, [0, 0, 0, 0])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema.clone()),
        &test_uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["t"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["g"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    // An unindexed fragment keeps the boolean and boost leaves off the
    // compound scorer, so each leaf consumes the prefilter on its own.
    let appended = arrow_array::record_batch!(
        ("id", Int32, [10, 11]),
        ("t", Utf8, ["red blue", "red"]),
        ("g", Int32, [0, 0])
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();

    async fn search(
        dataset: &Dataset,
        query: &FtsQuery,
        filter: &str,
        prefilter: bool,
    ) -> Vec<(i32, f32)> {
        let mut scanner = dataset.scan();
        scanner
            .prefilter(prefilter)
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .filter(filter)
            .unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .zip(
                batch[SCORE_COL]
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .sorted_by_key(|(id, _)| *id)
            .collect()
    }

    let expected = search(&dataset, &query, filter, false).await;
    assert!(!expected.is_empty());
    // The split depended on scheduling, so a single run could pass by chance.
    for _ in 0..20 {
        let actual = search(&dataset, &query, filter, true).await;
        assert_eq!(
            actual.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        );
        for ((id, actual), (_, expected)) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                "row {id}: score {actual} != {expected}"
            );
        }
    }
}

#[tokio::test]
async fn test_multimatch_shared_prefilter_preserves_deletes() {
    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;
    dataset.delete("id = 1").await.unwrap();
    let query: FtsQuery = MultiMatchQuery::try_new(
        "noise".to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .into();
    let mut expected =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &query).await);
    expected.truncate(3);

    let mut scanner = dataset.scan();
    scanner
        .prefilter(true)
        .use_scalar_index(false)
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .filter("id >= 0")
        .unwrap()
        .limit(Some(3), None)
        .unwrap();
    let actual = scanner.try_into_batch().await.unwrap();
    let actual = actual[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(
            actual[SCORE_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>();
    assert_scored_rows_close("shared_prefilter_deletes", &actual, &expected);
}

#[tokio::test]
async fn test_multimatch_shared_prefilter_when_first_field_is_flat_only() {
    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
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
    let query: FtsQuery = MultiMatchQuery::try_new(
        "noise".to_owned(),
        vec!["body".to_owned(), "title".to_owned()],
    )
    .unwrap()
    .into();
    let mut scanner = dataset.scan();
    scanner
        .prefilter(true)
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .filter("id >= 0")
        .unwrap()
        .limit(Some(3), None)
        .unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("FlatMatchQuery") && plan.contains("SharedPrefilter"),
        "the later indexed field must retain the declared shared source:\n{plan}"
    );
    scanner.try_into_batch().await.unwrap();
}

#[tokio::test]
async fn test_fuzzy_and_budget_preserves_exact_groups_across_index_coverage() {
    // All neighbors sort before "alpa", which occurs only in the indexed fragment.
    let indexed = arrow_array::record_batch!(
        ("body", Utf8, ["alpa beta", "aapa", "abpa", "acpa"]),
        ("title", Utf8, ["target", "other", "other", "other"])
    )
    .unwrap();
    let batch_reader = |batch: RecordBatch| {
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)].into_iter(), schema)
    };
    let mut dataset = Dataset::write(batch_reader(indexed), "memory://", None)
        .await
        .unwrap();
    create_fragmented_fts_index(&mut dataset, "body", true).await;
    let tail =
        arrow_array::record_batch!(("body", Utf8, ["adpa"]), ("title", Utf8, ["other"])).unwrap();
    dataset.append(batch_reader(tail), None).await.unwrap();
    create_fragmented_fts_index(&mut dataset, "title", true).await;

    let mut previous = Vec::new();
    for full in [false, true] {
        if full {
            dataset
                .optimize_indices(&OptimizeOptions::default())
                .await
                .unwrap();
        }
        for terms in ["alpa beta", "beta alpa"] {
            let query: FtsQuery = MatchQuery::new(terms.into())
                .with_column(Some("body".into()))
                .with_operator(Operator::And)
                .with_fuzziness(Some(1))
                .with_max_expansions(2)
                .into();
            let plan = compound_fts_plan(&dataset, query.clone(), 10).await;
            assert_eq!(plan.contains("FlatMatchQuery"), !full, "{plan}");
            let hits = compound_fts_results(&dataset, query.clone(), Some(10)).await;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, 0);
            assert!(hits[0].1 > 0.0);
            if previous.is_empty() {
                previous = hits;
            } else {
                assert_scored_rows_close("fair_fuzzy_budget", &hits, &previous);
            }
            let title: FtsQuery = MatchQuery::new("target".into())
                .with_column(Some("title".into()))
                .into();
            let nested: FtsQuery =
                BooleanQuery::new([(Occur::Must, query), (Occur::Must, title)]).into();
            let hits = compound_fts_results(&dataset, nested, Some(10)).await;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, 0);
        }
    }
}

#[tokio::test]
async fn test_multimatch_fields_have_independent_fuzzy_expansion_budgets() {
    let batch = arrow_array::record_batch!(
        ("title", Utf8, ["alpha", "nothing"]),
        ("body", Utf8, ["nothing", "alphi"]),
        ("id", Int32, [0, 1])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;

    let fuzzy_multimatch = || {
        let mut query = MultiMatchQuery::try_new(
            "alphx".to_owned(),
            vec!["title".to_owned(), "body".to_owned()],
        )
        .unwrap();
        for field in &mut query.match_queries {
            field.fuzziness = Some(1);
            field.max_expansions = 1;
        }
        query
    };

    let top_level: FtsQuery = fuzzy_multimatch().into();
    let top_level_plan = compound_fts_plan(&dataset, top_level.clone(), 10).await;
    assert!(top_level_plan.matches("CompoundFtsScorer").count() >= 2);
    assert!(!top_level_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER));
    let top_level_results = compound_fts_results(&dataset, top_level, Some(10)).await;
    assert_eq!(top_level_results.len(), 2);

    let nested: FtsQuery =
        BooleanQuery::new([(Occur::Must, FtsQuery::MultiMatch(fuzzy_multimatch()))]).into();
    let nested_plan = compound_fts_plan(&dataset, nested.clone(), 10).await;
    assert!(nested_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER));
    let nested_results = compound_fts_results(&dataset, nested, Some(10)).await;
    assert_scored_rows_close(
        "multimatch_independent_fuzzy_budgets",
        &nested_results,
        &top_level_results,
    );
}

#[tokio::test]
async fn test_auto_fuzziness_for_partial_indices() {
    let indexed = arrow_array::record_batch!(
        ("title", Utf8, ["alpha"]),
        ("body", Utf8, ["alpha"]),
        ("id", Int32, [0])
    )
    .unwrap();
    let schema = indexed.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![indexed].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;

    let unindexed = arrow_array::record_batch!(
        ("title", Utf8, ["alpha"]),
        ("body", Utf8, ["alpha"]),
        ("id", Int32, [1])
    )
    .unwrap();
    let schema = unindexed.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![unindexed].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();

    let auto_match = |terms: &str| -> FtsQuery {
        MatchQuery::new(terms.to_owned())
            .with_column(Some("title".to_owned()))
            .with_fuzziness(None)
            .into()
    };
    let auto_multimatch = |terms: &str| {
        let mut query = MultiMatchQuery::try_new(
            terms.to_owned(),
            vec!["title".to_owned(), "body".to_owned()],
        )
        .unwrap();
        for match_query in &mut query.match_queries {
            match_query.fuzziness = None;
        }
        query
    };

    for (case_name, query, expected_ids) in [
        ("match_exact", auto_match("ALPHA"), &[0, 1][..]),
        ("match_typo", auto_match("alphx"), &[0, 1][..]),
        (
            "multimatch_exact",
            FtsQuery::MultiMatch(auto_multimatch("ALPHA")),
            &[0, 1][..],
        ),
        (
            "multimatch_typo",
            FtsQuery::MultiMatch(auto_multimatch("alphx")),
            &[0, 1][..],
        ),
        (
            "nested_multimatch_exact",
            BooleanQuery::new([(Occur::Must, FtsQuery::MultiMatch(auto_multimatch("ALPHA")))])
                .into(),
            &[0, 1][..],
        ),
        (
            "nested_multimatch_typo",
            BooleanQuery::new([(Occur::Must, FtsQuery::MultiMatch(auto_multimatch("alphx")))])
                .into(),
            &[0, 1][..],
        ),
    ] {
        let batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query).limit(Some(10)))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values(),
            expected_ids,
            "indexed and unindexed rows diverged for {case_name}"
        );
    }
}

#[rstest]
#[case::empty(0)]
#[case::underfilled(5)]
#[case::high_hits(544)]
#[tokio::test]
async fn test_root_match_and_modern_bulk(
    #[values(4, 16)] num_terms: usize,
    #[case] expected_matches: usize,
) {
    const NUM_DOCS: usize = 544;
    const ROWS_PER_FRAGMENT: usize = NUM_DOCS / 2;
    const DOC_LENGTH: usize = 64;
    const LIMIT: usize = 10;
    const TERMS: [&str; 16] = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    ];
    let terms = &TERMS[..num_terms];
    let is_high_hits = expected_matches == NUM_DOCS;
    let matching_rows = [
        0,
        ROWS_PER_FRAGMENT - 1,
        ROWS_PER_FRAGMENT,
        NUM_DOCS - 2,
        NUM_DOCS - 1,
    ];
    let frequencies = (0..NUM_DOCS)
        .map(|row| {
            let is_match = is_high_hits || (expected_matches == 5 && matching_rows.contains(&row));
            (0..num_terms)
                .map(|term| {
                    if !is_match && row % num_terms == term {
                        0_usize
                    } else if is_high_hits && row >= NUM_DOCS - LIMIT {
                        2
                    } else {
                        1
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let documents = frequencies
        .iter()
        .map(|frequencies| {
            let mut tokens = terms
                .iter()
                .zip(frequencies)
                .flat_map(|(&term, &frequency)| std::iter::repeat_n(term, frequency))
                .collect::<Vec<_>>();
            assert!(tokens.len() <= DOC_LENGTH);
            tokens.resize(DOC_LENGTH, "padding");
            tokens.join(" ")
        })
        .collect::<Vec<_>>();
    let batch = arrow_array::record_batch!(
        ("text", Utf8, documents),
        ("id", UInt64, (0..NUM_DOCS as u64).collect::<Vec<_>>())
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .remove_stop_words(false)
        .block_size(256)
        .unwrap()
        .format_version(InvertedListFormatVersion::V3);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    let row_mapping = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let ids = row_mapping["id"].as_primitive::<UInt64Type>();
    let row_ids = row_mapping[ROW_ID].as_primitive::<UInt64Type>();

    // Every document has the same exactly representable byte-norm length.
    // Compute BM25 independently from the fixture's corpus-wide term counts.
    let weights = (0..num_terms)
        .map(|term| {
            let document_frequency = frequencies.iter().filter(|row| row[term] > 0).count() as f32;
            ((NUM_DOCS as f32 - document_frequency + 0.5) / (document_frequency + 0.5) + 1.0).ln()
        })
        .collect::<Vec<_>>();
    let mut expected = ids
        .values()
        .iter()
        .zip(row_ids.values())
        .filter_map(|(&id, &row_id)| {
            let frequencies = &frequencies[id as usize];
            if frequencies.contains(&0) {
                return None;
            }
            let score = weights
                .iter()
                .zip(frequencies)
                .fold(0.0_f32, |sum, (&weight, &freq)| {
                    let freq = freq as f32;
                    sum + weight * ((1.2_f32 + 1.0) * freq / (freq + 1.2))
                });
            Some((row_id, score))
        })
        .collect::<Vec<_>>();
    let rank = |left: &(u64, f32), right: &(u64, f32)| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    };
    expected.sort_unstable_by(rank);
    assert_eq!(expected.len(), expected_matches);
    if is_high_hits {
        assert!(expected[LIMIT - 1].1 > expected[LIMIT].1);
    }
    expected.truncate(LIMIT);

    let query: FtsQuery = MatchQuery::new(terms.join(" "))
        .with_column(Some("text".to_owned()))
        .with_operator(Operator::And)
        .with_fuzziness(Some(0))
        .into();
    let plan = compound_fts_plan(&dataset, query.clone(), LIMIT).await;
    assert!(plan.contains("MatchQuery: column=text"), "{plan}");
    assert!(
        !plan.contains("FlatMatchQuery") && !plan.contains("CompoundFtsScorer"),
        "{plan}"
    );
    let mut actual = compound_fts_results(&dataset, query, Some(LIMIT as i64)).await;
    actual.sort_unstable_by(rank);
    assert_eq!(scored_row_bits(&actual), scored_row_bits(&expected));
}

#[tokio::test]
async fn test_field_local_match_wand_exactness_certificates() {
    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index_with_order(&mut dataset, "title", true, true).await;
    create_fragmented_fts_index_with_order(&mut dataset, "body", true, true).await;

    let field_local_query = |term: &str| -> FtsQuery {
        MultiMatchQuery::try_new(term.to_owned(), vec!["title".to_owned(), "body".to_owned()])
            .unwrap()
            .into()
    };

    let strict_query = field_local_query("alpha");
    let strict_plan = compound_fts_plan(&dataset, strict_query.clone(), 1).await;
    assert!(
        strict_plan.matches("CompoundFtsScorer").count() >= 2
            && !strict_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "certificate coverage must execute through field-local compound children:\n{strict_plan}"
    );
    let strict_oracle =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &strict_query).await);
    assert!(strict_oracle[0].1.total_cmp(&strict_oracle[1].1).is_gt());
    let strict = compound_fts_results(&dataset, strict_query, Some(1)).await;
    assert_scored_rows_close("wand_certificate_strict", &strict, &strict_oracle[..1]);

    let exhaustive_query = field_local_query("tiebody");
    let exhaustive_oracle = sorted_compound_fts_oracle(
        independent_compound_fts_oracle(&dataset, &exhaustive_query).await,
    );
    let exhaustive = compound_fts_results(&dataset, exhaustive_query, Some(3)).await;
    assert_scored_rows_close(
        "wand_certificate_exhaustive",
        &exhaustive,
        &exhaustive_oracle,
    );

    let tied_query = field_local_query("tie");
    let tied_oracle =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &tied_query).await);
    assert_eq!(tied_oracle.len(), 2);
    assert_eq!(tied_oracle[0].1, tied_oracle[1].1);
    assert!(tied_oracle[0].0 < tied_oracle[1].0);
    let tied = compound_fts_results(&dataset, tied_query, Some(1)).await;
    assert_scored_rows_close("wand_certificate_tie_completion", &tied, &tied_oracle[..1]);

    let mixed_query = field_local_query("noise");
    let mixed_oracle =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &mixed_query).await);
    let mixed = compound_fts_results(&dataset, mixed_query, Some(1)).await;
    assert_scored_rows_close("wand_certificate_mixed_fields", &mixed, &mixed_oracle[..1]);

    for (case_name, exact_term, fuzzy_term, limit) in [
        ("strict", "alpha", "alphx", 1),
        ("exhaustive", "tiebody", "tiebodx", 3),
        ("ambiguous", "tie", "tix", 1),
    ] {
        let exact =
            compound_fts_results(&dataset, field_local_query(exact_term), Some(limit)).await;
        let mut fuzzy = MultiMatchQuery::try_new(
            fuzzy_term.to_owned(),
            vec!["title".to_owned(), "body".to_owned()],
        )
        .unwrap();
        for query in &mut fuzzy.match_queries {
            query.fuzziness = Some(1);
        }
        let actual = compound_fts_results(&dataset, fuzzy.into(), Some(limit)).await;
        assert_scored_rows_close(
            &format!("fuzzy_wand_certificate_{case_name}"),
            &actual,
            &exact,
        );
    }
}

async fn write_wand_tie_dataset(num_ties: usize) -> Dataset {
    let reader = gen_batch()
        .col("title", array::fill_utf8("token".to_owned()))
        .col("body", array::fill_utf8("unrelated".to_owned()))
        .into_reader_rows(
            RowCount::from(u64::try_from(num_ties).unwrap()),
            BatchCount::from(1),
        );
    let dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: num_ties.div_ceil(2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
}

fn wand_tie_multimatch(terms: &str, boost: f32, fuzziness: Option<u32>) -> FtsQuery {
    let mut query = MultiMatchQuery::try_new(
        terms.to_owned(),
        vec!["title".to_owned(), "body".to_owned()],
    )
    .unwrap()
    .try_with_boosts(vec![boost, 1.0])
    .unwrap();
    for match_query in &mut query.match_queries {
        match_query.fuzziness = fuzziness;
    }
    query.into()
}

#[tokio::test]
async fn test_wand_tie_completion_recovers_reversed_segment_row_id() {
    let mut dataset = write_wand_tie_dataset(6).await;
    create_fragmented_fts_index_with_order(&mut dataset, "title", true, true).await;
    create_fragmented_fts_index_with_order(&mut dataset, "body", true, true).await;
    let query = wand_tie_multimatch("token", 1.0, Some(0));
    let oracle = compound_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(oracle.len(), 6);
    assert_eq!(oracle[0].0, 0);

    let actual = compound_fts_results(&dataset, query, Some(1)).await;

    assert_scored_rows_close(
        "wand_tie_completion_reversed_segments",
        &actual,
        &oracle[..1],
    );
}

#[rstest]
#[case::small_limit(10, 139)]
#[case::large_limit(100, 229)]
#[tokio::test]
async fn test_wand_resident_multimatch_tie_at_completion_boundary(
    #[case] k: usize,
    #[case] ties: usize,
) {
    // The equal scores fill the widened probe for k but leave one slot at k + 1.
    let mut dataset = write_wand_tie_dataset(ties).await;
    for column in ["title", "body"] {
        create_fragmented_fts_index_with_groups(&mut dataset, column, false, vec![vec![0, 1]])
            .await;
        dataset
            .prewarm_index(&format!("{column}_idx"))
            .await
            .unwrap();
    }
    let query = wand_tie_multimatch("token", 1.0, Some(0));
    let oracle = scored_row_bits(&compound_fts_results(&dataset, query.clone(), None).await);
    assert_eq!(oracle.len(), ties);

    for limit in [k, k + 1] {
        let comparisons = Arc::new(AtomicUsize::new(0));
        let captured = comparisons.clone();
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(Some(limit as i64), None)
            .unwrap()
            .scan_stats_callback(Arc::new(move |summary| {
                captured.store(summary.index_comparisons, Ordering::Relaxed);
            }));
        let actual = compound_fts_result_bits(&scan.try_into_batch().await.unwrap());
        assert_eq!(actual, oracle[..limit]);
        // Only title matches. At most one probe and one pass to resolve its ties.
        let work = comparisons.load(Ordering::Relaxed);
        assert!(
            (1..=2 * ties).contains(&work),
            "limit={limit}, comparisons={work}"
        );
    }
}

#[tokio::test]
async fn test_wand_tie_overflow_uses_seeded_fuzzy_boosted_fallback() {
    const NUM_TIES: usize = 131;
    let mut dataset = write_wand_tie_dataset(NUM_TIES).await;
    create_fragmented_fts_index_with_order(&mut dataset, "title", true, true).await;
    create_fragmented_fts_index_with_order(&mut dataset, "body", true, true).await;
    let query = wand_tie_multimatch("tiken", 2.5, Some(1));
    let oracle = compound_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(oracle.len(), NUM_TIES);
    assert_eq!(oracle[0].0, 0);

    let actual = compound_fts_results(&dataset, query, Some(1)).await;

    assert_scored_rows_close("wand_tie_seeded_fuzzy_boost", &actual, &oracle[..1]);
}

#[tokio::test]
async fn test_cross_column_compound_uses_one_scalar_prefilter_mask() {
    const FILTER: &str = "id IN (0, 2, 5, 6, 8)";
    const LIMIT: usize = 3;

    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index(&mut dataset, "title", true).await;
    create_fragmented_fts_index(&mut dataset, "body", true).await;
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

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_match_query("alpha", "title", 2.0)),
        (Occur::Should, compound_match_query("gamma", "body", 3.0)),
    ])
    .into();
    let mut allowed_scan = dataset.scan();
    allowed_scan.use_scalar_index(false);
    allowed_scan.with_row_id().filter(FILTER).unwrap();
    let allowed_batch = allowed_scan.try_into_batch().await.unwrap();
    let allowed_row_ids = allowed_batch[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .collect::<HashSet<_>>();
    let mut expected = independent_compound_fts_oracle(&dataset, &query).await;
    expected.retain(|row_id, _| allowed_row_ids.contains(row_id));
    let mut expected = sorted_compound_fts_oracle(expected);
    assert!(expected.len() > LIMIT);
    expected.truncate(LIMIT);

    let mut scanner = dataset.scan();
    scanner
        .prefilter(true)
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .filter(FILTER)
        .unwrap()
        .limit(Some(LIMIT as i64), None)
        .unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "filtered cross-column search should use the cross-column scorer:\n{plan}"
    );
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("BTree"),
        "the shared prefilter should be built from the BTree scalar index:\n{plan}"
    );
    assert_eq!(
        plan.matches("ScalarIndexQuery").count(),
        1,
        "the cross-column scorer should have one shared scalar prefilter:\n{plan}"
    );

    let actual = scanner.try_into_batch().await.unwrap();
    let actual = actual[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(
            actual[SCORE_COL]
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>();
    assert_scored_rows_close("scalar_prefilter", &actual, &expected);
}

#[tokio::test]
async fn test_cross_column_compound_tie_uses_final_row_id() {
    let mut dataset = write_cross_column_compound_dataset().await;
    create_fragmented_fts_index_with_order(&mut dataset, "title", true, true).await;
    create_fragmented_fts_index_with_order(&mut dataset, "body", true, true).await;

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("tie", "title", 1.0)),
        (Occur::Must, compound_match_query("tiebody", "body", 1.0)),
    ])
    .into();
    let expected =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &query).await);
    assert_eq!(expected.len(), 2);
    assert_eq!(expected[0].1, expected[1].1);
    assert!(expected[0].0 < expected[1].0);

    let actual = compound_fts_results(&dataset, query.clone(), Some(1)).await;
    assert_scored_rows_close("equal_score_row_id_tie", &actual, &expected[..1]);
    let plan = compound_fts_plan(&dataset, query, 1).await;
    assert!(
        plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "equal-score cross-column search should use the cross-column scorer:\n{plan}"
    );
}

async fn assert_cross_column_layout_uses_fast_path(dataset: &Dataset, case_name: &str) {
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("alpha", "title", 2.0)),
        (Occur::Must, compound_match_query("gamma", "body", 3.0)),
    ])
    .into();
    assert_compound_matches_independent_oracle(dataset, case_name, &query, 2).await;
    let plan = compound_fts_plan(dataset, query, 2).await;
    assert!(
        plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "{case_name} should align independent segment layouts by row address:\n{plan}"
    );
}

#[tokio::test]
async fn test_cross_column_compound_handles_independent_segment_layouts() {
    let mut reordered = write_cross_column_compound_dataset().await;
    let fragment_ids = reordered
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut reordered,
        "title",
        true,
        vec![vec![fragment_ids[0]], vec![fragment_ids[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut reordered,
        "body",
        true,
        vec![vec![fragment_ids[1]], vec![fragment_ids[0]]],
    )
    .await;
    assert_cross_column_layout_uses_fast_path(&reordered, "reordered_segments").await;

    let mut differently_split = write_cross_column_compound_dataset().await;
    let fragment_ids = differently_split
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut differently_split,
        "title",
        true,
        vec![vec![fragment_ids[0]], vec![fragment_ids[1]]],
    )
    .await;
    create_fragmented_fts_index_with_groups(
        &mut differently_split,
        "body",
        true,
        vec![fragment_ids],
    )
    .await;
    assert_cross_column_layout_uses_fast_path(&differently_split, "differently_split_segments")
        .await;
}

#[tokio::test]
async fn test_cross_column_compound_incomplete_coverage_uses_exact_fallback() {
    let initial = arrow_array::record_batch!(
        ("title", Utf8, ["old alpha", "old noise"]),
        ("body", Utf8, ["old gamma", "old noise"])
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "body", true).await;

    let appended = arrow_array::record_batch!(
        ("title", Utf8, ["fresh alpha"]),
        ("body", Utf8, ["fresh gamma"])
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
    create_fragmented_fts_index(&mut dataset, "title", true).await;

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("fresh", "title", 1.0)),
        (Occur::Must, compound_match_query("fresh", "body", 1.0)),
    ])
    .into();
    let expected =
        sorted_compound_fts_oracle(independent_compound_fts_oracle(&dataset, &query).await);
    assert_eq!(expected.len(), 1, "the appended row must be the only hit");
    let actual = compound_fts_results(&dataset, query.clone(), Some(1)).await;
    assert_scored_rows_close("incomplete_coverage", &actual, &expected);

    let plan = compound_fts_plan(&dataset, query.clone(), 1).await;
    assert!(
        !plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "incomplete column coverage must not use the cross-column scorer:\n{plan}"
    );
    assert!(
        plan.contains("BooleanQuery"),
        "incomplete column coverage should retain the exact fallback:\n{plan}"
    );

    let mut fast_scanner = dataset.scan();
    fast_scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .fast_search();
    fast_scanner.limit(Some(1), None).unwrap();
    let fast_plan = fast_scanner.explain_plan(false).await.unwrap();
    assert!(
        !fast_plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "different per-column coverage must retain field-local masking:\n{fast_plan}"
    );
    assert!(
        fast_plan.contains("BooleanQuery"),
        "different per-column coverage should retain the field-local fallback:\n{fast_plan}"
    );
    assert_eq!(
        fast_scanner.try_into_batch().await.unwrap().num_rows(),
        0,
        "the only hit is unindexed in body and must be excluded by fast search"
    );
}

#[tokio::test]
async fn test_same_column_compound_fast_search_excludes_unindexed_rows() {
    let initial = arrow_array::record_batch!(
        ("text", Utf8, ["fresh alpha", "old noise"]),
        ("id", Int32, [0, 1])
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", true).await;

    let appended =
        arrow_array::record_batch!(("text", Utf8, ["fresh alpha"]), ("id", Int32, [2])).unwrap();
    let schema = appended.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("fresh", "text", 1.0)),
        (Occur::Must, compound_match_query("alpha", "text", 1.0)),
    ])
    .into();

    let mut hybrid_scanner = dataset.scan();
    hybrid_scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    hybrid_scanner.limit(Some(2), None).unwrap();
    let hybrid_plan = hybrid_scanner.explain_plan(false).await.unwrap();
    assert!(
        hybrid_plan.contains("HybridCompoundFtsScorer"),
        "partial coverage should build one indexed-statistics query-local residual index:\n{hybrid_plan}"
    );
    assert!(
        !hybrid_plan.contains("FlatMatchQuery"),
        "hybrid compound scoring must not scan the residual once per leaf:\n{hybrid_plan}"
    );
    let hybrid = hybrid_scanner.try_into_batch().await.unwrap();
    assert_eq!(
        hybrid["id"].as_primitive::<Int32Type>().values(),
        &[0, 2],
        "approximate residual search should include the appended hit"
    );

    let empty_terms_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("", "text", 1.0)),
        (Occur::Should, compound_match_query("   ", "text", 1.0)),
    ])
    .into();
    let empty_terms_plan = compound_fts_plan(&dataset, empty_terms_query.clone(), 2).await;
    assert!(
        empty_terms_plan.contains("HybridCompoundFtsScorer"),
        "the empty analyzed-term case must exercise the hybrid short circuit:\n{empty_terms_plan}"
    );
    let empty_results = compound_fts_results(&dataset, empty_terms_query, Some(2)).await;
    assert!(empty_results.is_empty());

    let mut filtered_scanner = dataset.scan();
    filtered_scanner
        .with_row_id()
        .filter("id >= 0")
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    filtered_scanner.prefilter(true);
    filtered_scanner.limit(Some(2), None).unwrap();
    let filtered_plan = filtered_scanner.explain_plan(false).await.unwrap();
    assert!(
        !filtered_plan.contains("HybridCompoundFtsScorer"),
        "prefiltered residual scoring must retain the exact fallback:\n{filtered_plan}"
    );

    let phrase_query: FtsQuery = BooleanQuery::new([
        (
            Occur::Must,
            PhraseQuery::new("fresh alpha".to_string())
                .with_column(Some("text".to_string()))
                .into(),
        ),
        (Occur::Must, compound_match_query("fresh", "text", 1.0)),
    ])
    .into();
    let phrase_plan = compound_fts_plan(&dataset, phrase_query, 2).await;
    assert!(
        !phrase_plan.contains("HybridCompoundFtsScorer"),
        "phrase position gaps are not yet supported by the residual index:\n{phrase_plan}"
    );

    let mut fast_scanner = dataset.scan();
    fast_scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap()
        .fast_search();
    fast_scanner.limit(Some(2), None).unwrap();
    let fast_plan = fast_scanner.explain_plan(false).await.unwrap();
    assert!(
        fast_plan.contains("CompoundFtsScorer"),
        "fast search should keep the same-column compound scorer:\n{fast_plan}"
    );
    assert!(
        !fast_plan.contains("FlatMatchQuery"),
        "fast search must not plan a flat scan for unindexed rows:\n{fast_plan}"
    );
    let fast = fast_scanner.try_into_batch().await.unwrap();
    assert_eq!(
        fast["id"].as_primitive::<Int32Type>().values(),
        &[0],
        "fast search should return only the indexed hit"
    );

    let unindexed_fragment = dataset.get_fragments().last().unwrap().clone();
    let mut unindexed_only_scanner = dataset.scan();
    unindexed_only_scanner
        .with_fragments(vec![unindexed_fragment.into()])
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .fast_search();
    unindexed_only_scanner.limit(Some(2), None).unwrap();
    let unindexed_only_plan = unindexed_only_scanner.explain_plan(false).await.unwrap();
    assert!(
        !unindexed_only_plan.contains("CompoundFtsScorer"),
        "an entirely unindexed target must not build a compound scorer:\n{unindexed_only_plan}"
    );
    assert_eq!(
        unindexed_only_scanner
            .try_into_batch()
            .await
            .unwrap()
            .num_rows(),
        0
    );
}

#[tokio::test]
async fn test_partial_compound_hybrid_prunes_same_path_different_base_rewrite() {
    let primary = TempStrDir::default();
    let base_one = TempStrDir::default();
    let base_two = TempStrDir::default();
    let initial = arrow_array::record_batch!(
        ("text", Utf8, ["stable alpha", "stale alpha"]),
        ("id", Int32, [0, 1])
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema.clone()),
        &primary,
        Some(WriteParams {
            max_rows_per_file: 1,
            initial_bases: Some(vec![
                BasePath::new(1, base_one.to_string(), None, false),
                BasePath::new(2, base_two.to_string(), None, false),
            ]),
            target_bases: Some(vec![1]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    assert!(
        dataset
            .get_fragments()
            .iter()
            .all(|fragment| { fragment.metadata().files[0].base_id == Some(1) })
    );
    let segment = dataset
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default().with_position(true),
        )
        .name("text_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();

    let relative_path = dataset.get_fragment(1).unwrap().metadata().files[0]
        .path
        .clone();
    let replacement =
        arrow_array::record_batch!(("text", Utf8, ["current beta"]), ("id", Int32, [1])).unwrap();
    let replacement_path = dataset
        .data_file_dir_for_base(Some(2))
        .unwrap()
        .join(relative_path.as_str());
    let object_writer = dataset
        .storage(Some(2))
        .await
        .unwrap()
        .create(&replacement_path)
        .await
        .unwrap();
    let mut writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        schema.as_ref().try_into().unwrap(),
        Default::default(),
    )
    .unwrap();
    writer.write_batch(&replacement).await.unwrap();
    writer.finish().await.unwrap();
    let replacement_file = dataset
        .create_data_file(&relative_path, Some(2))
        .await
        .unwrap();
    assert_eq!(replacement_file.path, relative_path);
    assert_eq!(replacement_file.base_id, Some(2));

    let read_version = dataset.manifest.version;
    let mut dataset = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(1, replacement_file)],
            data_change: true,
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap();
    let committed = dataset
        .load_index_by_name("text_idx")
        .await
        .unwrap()
        .unwrap();
    let coverage = committed.fragment_bitmap.as_ref().unwrap();
    assert!(
        coverage.contains(0),
        "the unchanged physical file must remain covered"
    );
    assert!(
        !coverage.contains(1),
        "the same path on a different registered base must be pruned"
    );

    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("beta", "text", 1.0)),
        (Occur::MustNot, compound_match_query("alpha", "text", 1.0)),
    ])
    .into();
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("HybridCompoundFtsScorer"),
        "the physically pruned fragment should use hybrid residual scoring:\n{plan}"
    );
    let results = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        results["id"].as_primitive::<Int32Type>().values(),
        &[1],
        "the current beta row must be visible without leaking stale alpha membership"
    );
    assert!(
        results[SCORE_COL]
            .as_primitive::<Float32Type>()
            .values()
            .iter()
            .all(|score| score.is_finite())
    );
}

#[tokio::test]
async fn test_partial_compound_hybrid_uses_mixed_approximate_statistics() {
    let initial = arrow_array::record_batch!(
        ("text", Utf8, ["fresh alpha", "blocked fresh alpha"]),
        ("id", Int32, [0, 1])
    )
    .unwrap();
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![initial].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", true).await;

    let appended = arrow_array::record_batch!(
        (
            "text",
            Utf8,
            [
                "fresh alpha",
                "fresh beta",
                "fresh alpha",
                "fresh beta beta",
                "fresh beta blocked"
            ]
        ),
        ("id", Int32, [2, 3, 4, 5, 6])
    )
    .unwrap();
    let schema = appended.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            Some(WriteParams {
                // Keep the residual rows in separate fragments; execution may
                // rechunk their scan batches before query-local indexing.
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let positive: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("fresh", "text", 1.0)),
        (Occur::Should, compound_match_query("alpha", "text", 1.0)),
        (Occur::MustNot, compound_match_query("blocked", "text", 1.0)),
    ])
    .into();
    let boost_query: FtsQuery = BoostQuery::new(
        positive,
        compound_match_query("alpha", "text", 1.0),
        Some(0.25),
    )
    .into();
    let partial_boost = compound_fts_results(&dataset, boost_query.clone(), Some(10)).await;
    assert_eq!(
        partial_boost.len(),
        5,
        "MUST_NOT must exclude the blocked row"
    );
    let multimatch_query: FtsQuery = MultiMatchQuery::try_new(
        "fresh alpha".to_string(),
        vec!["text".to_string(), "text".to_string()],
    )
    .unwrap()
    .try_with_boosts(vec![1.0, 2.0])
    .unwrap()
    .into();
    for (query_name, query) in [
        ("Boost", boost_query.clone()),
        ("MultiMatch", multimatch_query.clone()),
    ] {
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(FullTextSearchQuery::new_query(query))
            .unwrap();
        scanner.limit(Some(10), None).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
        let score_bits = ids
            .iter()
            .copied()
            .zip(scores.iter().map(|score| score.to_bits()))
            .collect::<HashMap<_, _>>();
        let positions = ids
            .iter()
            .enumerate()
            .map(|(position, row_id)| (*row_id, position))
            .collect::<HashMap<_, _>>();
        assert_eq!(
            score_bits.get(&2),
            score_bits.get(&4),
            "{query_name} must preserve equal scores within the residual arm"
        );
        assert!(
            positions[&2] < positions[&4],
            "{query_name} must preserve the row-id tie break within the residual arm"
        );
    }

    let mut indexed_only_scanner = dataset.scan();
    indexed_only_scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(boost_query.clone()))
        .unwrap()
        .fast_search();
    indexed_only_scanner.limit(Some(10), None).unwrap();
    let indexed_only =
        compound_fts_result_bits(&indexed_only_scanner.try_into_batch().await.unwrap())
            .into_iter()
            .collect::<HashMap<_, _>>();
    let partial_boost_bits = scored_row_bits(&partial_boost)
        .into_iter()
        .collect::<HashMap<_, _>>();
    for (row_id, score) in indexed_only {
        assert_eq!(
            partial_boost_bits.get(&row_id),
            Some(&score),
            "hybrid scoring must preserve committed-index scores for indexed row {row_id}"
        );
    }
    // The residual arm intentionally uses committed + query-local statistics,
    // so its scores are not expected to equal either indexed-arm scores or a
    // fully rebuilt index's exact global scores.

    let residual_only_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_match_query("beta", "text", 1.0)),
        (Occur::MustNot, compound_match_query("blocked", "text", 1.0)),
    ])
    .into();
    let mut residual_only_scanner = dataset.scan();
    residual_only_scanner
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new_query(residual_only_query))
        .unwrap();
    residual_only_scanner.limit(Some(10), None).unwrap();
    let residual_only_plan = residual_only_scanner.explain_plan(false).await.unwrap();
    assert!(
        residual_only_plan.contains("HybridCompoundFtsScorer"),
        "residual-only term membership must use the indexed-statistics hybrid path:\n{residual_only_plan}"
    );
    let residual_only = residual_only_scanner.try_into_batch().await.unwrap();
    assert_eq!(
        residual_only["id"].as_primitive::<Int32Type>().values(),
        &[5, 3],
        "residual beta TF must rank id=5 first while MUST_NOT excludes id=6"
    );
    let residual_only_scores = residual_only[SCORE_COL]
        .as_primitive::<Float32Type>()
        .values();
    assert!(
        residual_only_scores.iter().all(|score| score.is_finite())
            && residual_only_scores[0] > residual_only_scores[1],
        "residual-only terms must retain membership and use query-local TF/DF scoring"
    );
}

#[tokio::test]
async fn test_boolean_must_scores_sum_across_execution_paths() {
    let batch = arrow_array::record_batch!(
        (
            "title",
            Utf8,
            [
                "alpha beta delta",
                "alpha alpha beta delta delta",
                "alpha delta",
                "beta delta",
                "alpha beta beta delta delta delta"
            ]
        ),
        (
            "body",
            Utf8,
            ["gamma", "gamma gamma", "gamma", "gamma", "other"]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    create_fragmented_fts_index(&mut dataset, "title", false).await;
    create_fragmented_fts_index(&mut dataset, "body", false).await;
    const LIMIT: usize = 2;

    let match_query = |term: &str, column: &str, boost: f32| -> FtsQuery {
        MatchQuery::new(term.to_owned())
            .with_column(Some(column.to_owned()))
            .with_boost(boost)
            .into()
    };

    let same_column_left = match_query("alpha", "title", 2.0);
    let same_column_right = match_query("beta", "title", 3.0);
    let expected = expected_must_score_sum(
        compound_fts_results(&dataset, same_column_left.clone(), None).await,
        compound_fts_results(&dataset, same_column_right.clone(), None).await,
    );
    assert!(expected.len() > LIMIT);
    let same_column_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, same_column_left.clone()),
        (Occur::Must, same_column_right.clone()),
    ])
    .into();
    let actual =
        compound_fts_results(&dataset, same_column_query.clone(), Some(LIMIT as i64)).await;
    assert_eq!(actual, expected[..LIMIT]);
    let reversed_same_column_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, same_column_right),
        (Occur::Must, same_column_left),
    ])
    .into();
    assert_eq!(
        compound_fts_results(&dataset, reversed_same_column_query, Some(LIMIT as i64)).await,
        expected[..LIMIT]
    );

    let nested_left = match_query("alpha", "title", 2.0);
    let nested_middle = match_query("beta", "title", 3.0);
    let nested_right = match_query("delta", "title", 5.0);
    let expected = expected_must_score_sum(
        expected_must_score_sum(
            compound_fts_results(&dataset, nested_left.clone(), None).await,
            compound_fts_results(&dataset, nested_middle.clone(), None).await,
        ),
        compound_fts_results(&dataset, nested_right.clone(), None).await,
    );
    assert!(expected.len() > LIMIT);
    let nested_pair: FtsQuery =
        BooleanQuery::new([(Occur::Must, nested_left), (Occur::Must, nested_middle)]).into();
    let nested_query: FtsQuery =
        BooleanQuery::new([(Occur::Must, nested_pair), (Occur::Must, nested_right)]).into();
    assert_eq!(
        compound_fts_results(&dataset, nested_query, Some(LIMIT as i64)).await,
        expected[..LIMIT]
    );
    let reversed_nested_pair: FtsQuery = BooleanQuery::new([
        (Occur::Must, match_query("beta", "title", 3.0)),
        (Occur::Must, match_query("alpha", "title", 2.0)),
    ])
    .into();
    let reversed_nested_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, match_query("delta", "title", 5.0)),
        (Occur::Must, reversed_nested_pair),
    ])
    .into();
    assert_eq!(
        compound_fts_results(&dataset, reversed_nested_query, Some(LIMIT as i64)).await,
        expected[..LIMIT]
    );

    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(same_column_query))
        .unwrap();
    scanner.limit(Some(LIMIT as i64), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("CompoundFtsScorer"),
        "same-column MUST should exercise the composable scorer:\n{plan}"
    );

    let cross_column_left = match_query("alpha", "title", 2.0);
    let cross_column_right = match_query("gamma", "body", 3.0);
    let expected = expected_must_score_sum(
        compound_fts_results(&dataset, cross_column_left.clone(), None).await,
        compound_fts_results(&dataset, cross_column_right.clone(), None).await,
    );
    assert!(expected.len() > LIMIT);
    let cross_column_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, cross_column_left.clone()),
        (Occur::Must, cross_column_right.clone()),
    ])
    .into();
    let actual =
        compound_fts_results(&dataset, cross_column_query.clone(), Some(LIMIT as i64)).await;
    assert_eq!(actual, expected[..LIMIT]);
    let reversed_cross_column_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, cross_column_right),
        (Occur::Must, cross_column_left),
    ])
    .into();
    assert_eq!(
        compound_fts_results(&dataset, reversed_cross_column_query, Some(LIMIT as i64)).await,
        expected[..LIMIT]
    );

    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(cross_column_query))
        .unwrap();
    scanner.limit(Some(LIMIT as i64), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "cross-column MUST should exercise the cross-column scorer:\n{plan}"
    );
    assert!(
        !plan.contains("HashJoinExec"),
        "cross-column MUST should not materialize an intermediate hash join:\n{plan}"
    );
}

#[tokio::test]
async fn test_nested_multimatch_limit_propagation() {
    let dataset = compound_fts_dataset().await;

    let must_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_multimatch_query()),
        (
            Occur::Should,
            compound_match_query("special", "body", 100.0),
        ),
    ])
    .into();
    let must_results = compound_fts_results(&dataset, must_query.clone(), None).await;
    assert!(
        must_results
            .windows(2)
            .any(|rows| rows[0].1 == rows[1].1 && rows[0].0 < rows[1].0),
        "the exhaustive result should include a deterministic score tie"
    );
    assert_compound_matches_independent_oracle(&dataset, "nested_multimatch_must", &must_query, 2)
        .await;
    let mut staged_scanner = dataset.scan();
    staged_scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(must_query.clone()))
        .unwrap();
    staged_scanner.limit(Some(2), None).unwrap();
    staged_scanner.try_into_batch().await.unwrap();

    let should_query: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_multimatch_query()),
        (
            Occur::Should,
            compound_match_query("special", "body", 100.0),
        ),
    ])
    .into();
    assert_compound_matches_independent_oracle(
        &dataset,
        "nested_multimatch_should",
        &should_query,
        2,
    )
    .await;
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(should_query))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(CROSS_COLUMN_COMPOUND_FTS_SCORER),
        "cross-column compound FTS should use the cross-column scorer:\n{plan}"
    );
    assert!(
        !plan.contains("HashJoinExec"),
        "cross-column compound FTS should not materialize intermediate joins:\n{plan}"
    );

    let boost_query: FtsQuery = BoostQuery::new(
        compound_multimatch_query(),
        compound_match_query("penalty", "body", 100.0),
        Some(1.0),
    )
    .into();
    assert_compound_matches_independent_oracle(
        &dataset,
        "nested_multimatch_boost",
        &boost_query,
        2,
    )
    .await;

    let multimatch_query = compound_multimatch_query();
    assert_compound_matches_independent_oracle(
        &dataset,
        "cross_column_multimatch",
        &multimatch_query,
        1,
    )
    .await;
}

/// `combined_fields` is planned recursively like every other FTS node, so it owes
/// a compound parent the same contract a nested `MultiMatch` does (see
/// `test_nested_multimatch_limit_propagation`): `FtsSearchParams::limit` decides
/// completeness, and the ambient scanner limit must not reach the child. A child
/// that applied the scanner limit itself would drop candidates before the parent
/// finished composing scores.
#[tokio::test]
async fn test_nested_combined_fields_limit_propagation() {
    let dataset = compound_fts_dataset().await;

    let must_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, compound_combined_fields_query()),
        (
            Occur::Should,
            compound_match_query("special", "body", 100.0),
        ),
    ])
    .into();
    let must_results = compound_fts_results(&dataset, must_query.clone(), None).await;
    assert!(
        must_results
            .windows(2)
            .any(|rows| rows[0].1 == rows[1].1 && rows[0].0 < rows[1].0),
        "the exhaustive result should include a deterministic score tie"
    );
    assert_compound_fts_top_k(&dataset, must_query, 2).await;

    let should_query: FtsQuery = BooleanQuery::new([
        (Occur::Should, compound_combined_fields_query()),
        (
            Occur::Should,
            compound_match_query("special", "body", 100.0),
        ),
    ])
    .into();
    assert_compound_fts_top_k(&dataset, should_query, 2).await;

    let boost_query: FtsQuery = BoostQuery::new(
        compound_combined_fields_query(),
        compound_match_query("penalty", "body", 100.0),
        Some(1.0),
    )
    .into();
    assert_compound_fts_top_k(&dataset, boost_query, 2).await;

    assert_compound_fts_top_k(&dataset, compound_combined_fields_query(), 1).await;
}

#[tokio::test]
async fn test_same_column_compound_scorer_is_exact_and_bounded() {
    let batch = arrow_array::record_batch!((
        "text",
        Utf8,
        [
            "common",
            "common filler filler filler",
            "irrelevant",
            "common tie",
            "common tie",
            "common filler"
        ]
    ))
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", true).await;

    let match_query = |term: &str| {
        MatchQuery::new(term.to_owned())
            .with_column(Some("text".to_owned()))
            .into()
    };
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, match_query("common")),
        (
            Occur::Should,
            BoostQuery::new(match_query("tie"), match_query("filler"), Some(0.5)).into(),
        ),
        (
            Occur::Should,
            PhraseQuery::new("common tie".to_owned())
                .with_column(Some("text".to_owned()))
                .into(),
        ),
        (Occur::MustNot, match_query("irrelevant")),
    ])
    .into();

    assert_compound_fts_top_k(&dataset, query.clone(), 2).await;

    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("CompoundFtsScorer"),
        "same-column compound FTS should use the scorer tree:\n{plan}"
    );
    assert!(
        !plan.contains("HashJoinExec"),
        "same-column compound FTS should not materialize intermediate joins:\n{plan}"
    );

    let same_column_multimatch: FtsQuery = MultiMatchQuery::try_new(
        "common".to_owned(),
        vec!["text".to_owned(), "text".to_owned()],
    )
    .unwrap()
    .try_with_boosts(vec![1.0, 0.5])
    .unwrap()
    .into();
    assert_compound_fts_top_k(&dataset, same_column_multimatch.clone(), 2).await;
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(same_column_multimatch))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("CompoundFtsScorer"),
        "bounded same-column MultiMatch should use posting-backed scorers:\n{plan}"
    );
}

#[tokio::test]
async fn test_pure_should_maxscore_is_exact_across_fragments() {
    let batch = arrow_array::record_batch!((
        "text",
        Utf8,
        [
            "alpha beta rare blocked",
            "alpha beta rare",
            "alpha beta",
            "alpha gamma",
            "beta gamma",
            "alpha beta rare",
            "alpha beta",
            "gamma",
            "alpha beta rare",
            "alpha beta",
            "beta",
            "alpha"
        ]
    ))
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 4);
    create_fragmented_fts_index_with_order(&mut dataset, "text", true, true).await;

    let match_query = |term: &str, boost: f32| {
        MatchQuery::new(term.to_owned())
            .with_column(Some("text".to_owned()))
            .with_boost(boost)
            .into()
    };
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Should, match_query("alpha", 0.25)),
        (Occur::Should, match_query("beta", 0.25)),
        (Occur::Should, match_query("rare", 4.0)),
        (
            Occur::Should,
            PhraseQuery::new("alpha beta".to_owned())
                .with_column(Some("text".to_owned()))
                .into(),
        ),
        (Occur::MustNot, match_query("blocked", 1.0)),
    ])
    .into();

    let exhaustive = compound_fts_results(&dataset, query.clone(), None).await;
    assert!(!exhaustive.iter().any(|(row_id, _)| *row_id == 0));
    assert!(exhaustive.len() >= 3);
    assert!(
        exhaustive[..3]
            .iter()
            .all(|(_, score)| *score == exhaustive[0].1)
            && exhaustive[..3].windows(2).all(|rows| rows[0].0 < rows[1].0),
        "the top three identical rows should tie in ascending row-id order"
    );
    let limited = compound_fts_results(&dataset, query.clone(), Some(2)).await;
    assert_eq!(limited, exhaustive[..2]);

    let collected_stats = Arc::new(Mutex::new(None::<ExecutionSummaryCounts>));
    let stats_setter = collected_stats.clone();
    let mut scanner = dataset.scan();
    scanner
        .scan_stats_callback(Arc::new(move |stats| {
            *stats_setter.lock().unwrap() = Some(stats.clone());
        }))
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    scanner.try_into_batch().await.unwrap();
    let stats = collected_stats.lock().unwrap().take().unwrap();
    assert_eq!(
        stats.all_counts.get(PARTITIONS_SEARCHED_METRIC),
        Some(&(4 * 5)),
        "four index partitions should be searched once for each of five query leaves"
    );

    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    scanner.limit(Some(2), None).unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("CompoundFtsScorer"),
        "same-column pure SHOULD should use the compound scorer:\n{plan}"
    );
}

#[tokio::test]
async fn test_compound_phrase_confirmation_short_circuit_is_exact() {
    let texts = (0..100)
        .map(|row| {
            if row % 10 == 0 {
                "high cost phrase check cheap reject bonus"
            } else if row % 5 == 0 {
                "high cost phrase check cheap reject"
            } else {
                "high cost phrase check cheap filler reject"
            }
        })
        .collect::<Vec<_>>();
    let batch = arrow_array::record_batch!(("text", Utf8, texts)).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 25,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 4);
    create_fragmented_fts_index(&mut dataset, "text", true).await;

    let phrase_query = |terms: &str| -> FtsQuery {
        PhraseQuery::new(terms.to_owned())
            .with_column(Some("text".to_owned()))
            .into()
    };
    let query: FtsQuery = BooleanQuery::new([
        (Occur::Must, phrase_query("high cost phrase check")),
        (Occur::Must, phrase_query("cheap reject")),
    ])
    .into();
    assert_compound_fts_top_k(&dataset, query.clone(), 10).await;

    let nested: FtsQuery = BooleanQuery::new([
        (Occur::Must, query.clone()),
        (Occur::Should, compound_match_query("bonus", "text", 1.0)),
    ])
    .into();
    assert_compound_fts_top_k(&dataset, nested, 10).await;
}

#[tokio::test]
async fn test_compound_tie_uses_resolved_row_id() {
    let batch = arrow_array::record_batch!(("text", Utf8, vec!["common"; 384])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 256,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_fragmented_fts_index_with_order(&mut dataset, "text", false, true).await;

    let query: FtsQuery = MultiMatchQuery::try_new(
        "common".to_owned(),
        vec!["text".to_owned(), "text".to_owned()],
    )
    .unwrap()
    .into();
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    scanner.limit(Some(1), None).unwrap();
    let limited = scanner.try_into_batch().await.unwrap();
    let limited_row_id = limited[ROW_ID].as_primitive::<UInt64Type>().value(0);

    let exhaustive = compound_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(limited_row_id, exhaustive[0].0);
    assert_eq!(exhaustive.len(), 384);
}

/// The path of a text field inside list elements has no single projectable field,
/// so rows an append left uncovered must be read through the FTS traversal.
#[tokio::test]
async fn test_list_struct_compound_fts_with_unindexed_rows() {
    let texts: ArrayRef = Arc::new(StringArray::from(vec!["alpha", "beta", "alpha", "beta"]));
    let elements = StructArray::from(vec![
        (
            Arc::new(Field::new("n", DataType::Int32, true)),
            Arc::new(Int32Array::from_iter_values(0..4)) as ArrayRef,
        ),
        (Arc::new(Field::new("text", DataType::Utf8, true)), texts),
    ]);
    // Rows: [alpha, beta], [alpha], [], [beta].
    let docs = ListArray::new(
        Arc::new(Field::new("item", elements.data_type().clone(), true)),
        arrow_buffer::OffsetBuffer::from_lengths([2, 1, 0, 1]),
        Arc::new(elements),
        None,
    );
    let batch = RecordBatch::try_from_iter([("docs", Arc::new(docs) as ArrayRef)]).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["docs.text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();

    let appended = 1_u64 << 32;
    let queries: [(FtsQuery, Vec<u64>); 2] = [
        (
            MultiMatchQuery::try_new("alpha".to_owned(), vec!["docs.text".to_owned()])
                .unwrap()
                .into(),
            vec![0, 1, appended, appended + 1],
        ),
        (
            BooleanQuery::new([
                (Occur::Must, compound_match_query("alpha", "docs.text", 1.0)),
                (
                    Occur::MustNot,
                    compound_match_query("beta", "docs.text", 1.0),
                ),
            ])
            .into(),
            vec![1, appended + 1],
        ),
    ];
    for (query, expected) in queries {
        let plan = compound_fts_plan(&dataset, query.clone(), 10).await;
        assert_contains!(&plan, "HybridCompoundFtsScorer");
        let mut row_ids = compound_fts_results(&dataset, query, Some(10))
            .await
            .into_iter()
            .map(|(row_id, _)| row_id)
            .collect::<Vec<_>>();
        row_ids.sort_unstable();
        assert_eq!(row_ids, expected, "{plan}");
    }
}

/// Compound queries index the rows an append left uncovered at query time; for a
/// JSON column those rows arrive as JSONB, not text.
#[rstest]
#[case::top_level("doc")]
#[case::nested("info.doc")]
#[tokio::test]
async fn test_json_compound_fts_with_unindexed_rows(#[case] column: &str) {
    fn batch() -> RecordBatch {
        let field = Field::new("doc", DataType::Utf8, true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]));
        let docs: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"t":"alpha beta"}"#),
            Some(r#"{"t":"alpha"}"#),
            Some(r#"{"t":"beta"}"#),
            None,
        ]));
        let info = StructArray::from(vec![(Arc::new(field.clone()), docs.clone())]);
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                field,
                Field::new("info", info.data_type().clone(), true),
            ])),
            vec![docs, Arc::new(info)],
        )
        .unwrap()
    }

    let batch = batch();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &[column],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .lance_tokenizer("json".to_string())
                .stem(false),
            true,
        )
        .await
        .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();

    let alpha = || compound_match_query("t,str,alpha", column, 1.0);
    let beta = || compound_match_query("t,str,beta", column, 1.0);
    let appended = 1_u64 << 32;
    let with_alpha = vec![0, 1, appended, appended + 1];
    let queries: [(FtsQuery, Vec<u64>); 3] = [
        (
            MultiMatchQuery::try_new("t,str,alpha".to_owned(), vec![column.to_owned()])
                .unwrap()
                .into(),
            with_alpha.clone(),
        ),
        (
            BooleanQuery::new([(Occur::Must, alpha()), (Occur::MustNot, beta())]).into(),
            vec![1, appended + 1],
        ),
        (
            BoostQuery::new(alpha(), beta(), Some(0.5)).into(),
            with_alpha,
        ),
    ];
    for (query, expected) in queries {
        let plan = compound_fts_plan(&dataset, query.clone(), 10).await;
        assert_contains!(&plan, "HybridCompoundFtsScorer");
        let mut row_ids = compound_fts_results(&dataset, query, Some(10))
            .await
            .into_iter()
            .map(|(row_id, _)| row_id)
            .collect::<Vec<_>>();
        row_ids.sort_unstable();
        assert_eq!(row_ids, expected, "{plan}");
    }
}
